"""1-Pass Inkling 2 Mini Trunk + CopyTikTok + SystemBodyMacro + Group D SM90 Kernels.

Spec 8.2 interface:
  load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.

Pure static parametric causal language model:
  - Fixed frozen parameters after training; zero test-time state updates or external lookup tables.
  - Strictly causal within each <eos>-delimited document and stateless at 32,768 context.
  - Bit-exact CPU parity (`max_diff == 0.0`) with `/opt/start/arch/inkling_2_mini/model.py` when
    optional single-factor extensions (`use_subscale`, `use_canon_d`, `lexmix_mode`, `indep_head`,
    `use_head_bias`, `use_dual_surface`) are disabled.
  - When `loop_num_passes == 1`, skips registering dead `MessageGate` and `message_queries` parameters
    so every parameter receives gradients on every training step.
"""
import base64
import json
import math
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

if "LOCAL_RANK" not in os.environ and os.environ.get("_NANOTB_MODEL_JIT_PID") != str(os.getpid()):
    _m_jit = f"/tmp/nanotb_score_jit_{os.getpid()}"
    os.makedirs(f"{_m_jit}/triton", exist_ok=True)
    os.makedirs(f"{_m_jit}/inductor", exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = f"{_m_jit}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_m_jit}/inductor"
    os.environ["_NANOTB_MODEL_JIT_PID"] = str(os.getpid())

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_holo_ema as _IHE
import inkling_sconv as _ISC
import inkling_static_sconv as _ISS
import lexical as _LEX
from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj
from short_decode import decode as _short_decode

try:
    import triton  # noqa: F401
    import inkling_attnres_v2 as _IAR2
    import inkling_attn_fused as _IAF
    from inkling_attn_fourier import inkling_attn_fourier as _inkling_attn_fourier
    _IAF.InklingAttnFused.SPLIT_FAR = True
    _IAF.InklingAttnFused.BIAS_MODE = "hyb"
    _HAS_TRITON = True
except ImportError:
    _IAR2 = None
    _IAF = None
    _inkling_attn_fourier = None
    _HAS_TRITON = False

try:
    from inkling_canon_swiglu import (
        canon_swiglu as _cuda_canon_swiglu,
        self_check as _canon_swiglu_self_check,
    )
    _HAS_CANON_SWIGLU = True
except Exception:
    _cuda_canon_swiglu = None
    _canon_swiglu_self_check = None
    _HAS_CANON_SWIGLU = False

USE_FUSED_CANON_SWIGLU = _HAS_CANON_SWIGLU


def verify_cuda_custom_ops(device) -> tuple[bool, str]:
    """Collective-free per-rank self-check for fused `sr71::canon_swiglu`."""
    if not _HAS_CANON_SWIGLU:
        return False, "canon_swiglu unavailable"
    if torch.device(device).type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        return False, "canon_swiglu non-CUDA"
    return _canon_swiglu_self_check(device)


def set_fused_canon_swiglu(enabled: bool):
    global USE_FUSED_CANON_SWIGLU
    USE_FUSED_CANON_SWIGLU = bool(enabled) and _HAS_CANON_SWIGLU

BOS_ID, EOS_ID = 128000, 128001
SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/data/tokenizer",
    "/opt/nanotb/tokenizer",
    "/workspace/tokenizer",
)

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    hidden=1536,
    inter=4608,
    layers=12,
    heads=24,
    kv_heads=4,
    head_dim=64,
    d_rel=16,
    rel_extent=1024,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    sliding_window_size=1024,
    full_attn_every=6,
    full_attn_offset=5,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    log_scaling_n_floor=8192.0,
    log_scaling_alpha=0.1,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=6,
    ar_reset_boundary=False,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=0,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=False,
    split_checkpoint_loop=True,
    ckpt_above_nloc=32768,
    indep_head=True,
    emb_sqrtD=True,
    use_subscale=True,
    attn_out_scale_init=2.0,
    mlp_out_scale_init=0.5,
    use_canon_d=True,
    use_holo_dual=True,
    use_x0_mlp=True,
    x0_mlp_init=0.08,
    use_pack_gemm=True,
    lexmix_mode="none",
    blex_every=6,
    lexmix_gate_dim=32,
    lexmix_gate_bias=-4.0,
    use_head_bias=True,
    use_id_inv_tau=True,
    use_dual_surface=False,
    use_smear=True,
    emb_drop=0.0,
)

_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_SQRT5_M1 = math.sqrt(5.0) - 1.0
_INV_SQRT9 = 1.0 / 3.0


# ==============================================================================
# Lossless Byte-Level BPE Tokenizer (`CopyTikTok` + `system_bodies`) & Tables
# ==============================================================================
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {k: int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s_dec = b.decode("utf-8")
                char_len[idx] = len(s_dec)
                ps[idx] = s_dec
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = ps

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_to_numpy(self, text: str, allowed_special="all") -> np.ndarray:
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special=allowed_special)
                if not prefix:
                    return tail
                out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
                out[:len(prefix)] = prefix
                out[len(prefix):] = tail
                return out
            except UnicodeEncodeError:
                pass
        return np.asarray(prefix + self._enc.encode(rest, allowed_special=allowed_special), dtype=np.uint32)

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not texts:
            return []
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    decode = _short_decode

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "system_bodies": self.system_bodies,
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Construct static RFC-8259 escape conjugate and canonicalization tables over `CopyTikTok`:
      - `phi_train[V]` (`int64`): auxiliary HomoConj-CE target (`-1` if none).
      - `bij_lut[V]` (`int64`): strictly 1-to-1 bijective `raw <-> single-escaped` lookup.
      - `canon_lut[V]` (`int64`): canonical surface collapse (`escaped -> raw` and `cat -n` gutter `-> \\n`).
      - `stats` (`dict`): diagnostic counts (`n_bij_pairs`, `n_sec_escape`, `n_gutter_trans`).
    """
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(getattr(tok, "system_bodies", {}).values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_id = mr.get(b"\n", -1)
    esc_nl_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if _RE_GUTTER_BYTES.match(b_seq) is not None:
            if 0 <= nl_id < vocab_size and nl_id not in specials_set:
                canon_lut[tid_i] = int(nl_id)
            if (
                phi_train[tid_i] < 0
                and 0 <= esc_nl_id < vocab_size
                and esc_nl_id not in specials_set
                and tid_i != esc_nl_id
            ):
                phi_train[tid_i] = int(esc_nl_id)
                n_gut += 1

    stats["n_bij_pairs"] = n_bij
    stats["n_sec_escape"] = n_sec
    stats["n_gutter_trans"] = n_gut
    return phi_train, bij_lut, canon_lut, stats


def build_rfc8259_conjugate_table(tok, vocab_size: int):
    phi_train, bij_lut, _, _ = build_transducer_conjugate_tables(tok, vocab_size)
    src_list = [i for i in range(vocab_size) if bij_lut[i] > i]
    dst_list = [int(bij_lut[i]) for i in src_list]
    return phi_train, src_list, dst_list


def resolve_tokenizer_path(*extra_candidates) -> str:
    """Resolve `tokenizer.json` strictly via `os.path.isfile` without ever listing or scanning parent directories."""
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        cand = p if p.endswith(".json") else os.path.join(p, "tokenizer.json")
        if os.path.isfile(cand):
            return cand
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Exact Inkling 2 Mini Reference Primitives & Document Boundary Packing
# ==============================================================================
def rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=weight.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=weight.float(), eps=eps).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def l2_clip(x: torch.Tensor, tau: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (tau / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, tau: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (tau / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def doc_boundaries(ids: torch.Tensor, eos_id: int = EOS_ID):
    """Pack `[B, T]` into 1D `cu_seqlens` splitting at row boundaries AND after every `eos_id`."""
    B, T = ids.shape
    N = B * T
    flat = ids.reshape(-1)
    if N <= 1:
        cu = torch.tensor([0, N], dtype=torch.int32, device=ids.device)
        return cu, N
    pos = torch.arange(1, N, device=ids.device, dtype=torch.int32)
    is_split = (flat[:-1] == eos_id) | ((pos % T) == 0)
    splits = pos[is_split]
    z = torch.zeros(1, dtype=torch.int32, device=ids.device)
    e = torch.full((1,), N, dtype=torch.int32, device=ids.device)
    cu = torch.cat([z, splits, e])
    max_seq = int((cu[1:] - cu[:-1]).max().item())
    return cu, max_seq


def build_doc_meta(cu_seqlens: torch.Tensor, total_len: int, n_floor: float = 8192.0, alpha: float = 0.1):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    dev = cu_seqlens.device
    if total_len == 0:
        z_i = torch.zeros(0, dtype=torch.int32, device=dev)
        z_f = torch.zeros(0, dtype=torch.float32, device=dev)
        return z_i, z_i, z_f, z_f.view(0, 1), z_f.view(0, 1), z_f.view(0, 1)
    idx = torch.arange(total_len, device=dev, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if total_len > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if total_len > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if total_len > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    doc_start._sr48_pack = {}
    doc_start._split_band_pack = {}
    return doc_start, doc_end, log_scale, same1, same2, same3


def static_sconv_ref(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Exact `<eos>`-isolated 4-tap causal depthwise short conv `(conv(x) + x) / sqrt(5)`."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * _INV_SQRT5).to(x.dtype)


def unit_sconv_ref(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    """Zero-init identity `<eos>`-isolated 4-tap Canon-D conv `x + conv(x) / sqrt(5)`."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (xf + y * _INV_SQRT5).to(x.dtype)


def static_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    if _HAS_TRITON and x.is_cuda:
        return _ISS.static_sconv(x, w3, same1, same2, same3)
    return static_sconv_ref(x, w3, same1, same2, same3)


def unit_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    if _HAS_TRITON and x.is_cuda:
        e0 = torch.zeros_like(w3, dtype=torch.float32)
        e0[0] = _SQRT5_M1
        return _ISS.static_sconv(x, w3.float() + e0, same1, same2, same3)
    return unit_sconv_ref(x, w3, same1, same2, same3)


def dynamic_sconv_ref(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Exact dynamic + static 4-tap causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)`."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * _INV_SQRT9).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    if x.is_cuda:
        return _ISC.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
    return dynamic_sconv_ref(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)


def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int = 1024,
    rel_ext: int = 1024,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference (per-segment strided Toeplitz `bmm`, `0` `int64` gather)."""
    assert not q.is_cuda, "Dense inkling_attn_ref called on CUDA (64 GiB OOM guard; RECENT_FAILURES N2b)"
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_all = F.linear(rel_states.float(), rel_proj_w.float())
    outs = []
    cu_list = cu_seqlens.tolist()
    for s_i in range(len(cu_list) - 1):
        lo, hi = int(cu_list[s_i]), int(cu_list[s_i + 1])
        L = hi - lo
        if L <= 0:
            continue
        qs = q[lo:hi].float().permute(1, 0, 2).contiguous()
        ks = k[lo:hi].float().repeat_interleave(rep, dim=1).permute(1, 2, 0).contiguous()
        vs = v[lo:hi].float().repeat_interleave(rep, dim=1).permute(1, 0, 2).contiguous()
        scores = torch.bmm(qs, ks) * scale
        eff_r = min(L, rel_ext)
        rl = rel_all[lo:hi, :, :eff_r].permute(1, 0, 2).flip(-1)
        padded = F.pad(rl, (L - eff_r, L - 1))
        s0, s1, s2 = padded.stride()
        pos_bias = padded.as_strided((H, L, L), (s0, s1 - s2, s2), storage_offset=padded.storage_offset() + (L - 1) * s2)
        scores = scores + pos_bias
        idx = torch.arange(L, device=q.device)
        dist = idx[:, None] - idx[None, :]
        invalid = (dist < 0) | (dist >= window) if is_sliding else (dist < 0)
        scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
        s_col = sinks[lo:hi].float().transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        outs.append(torch.bmm(probs, vs).permute(1, 0, 2).to(q.dtype))
    if not outs:
        return q.new_empty((0, H, hd))
    return torch.cat(outs, dim=0) if len(outs) > 1 else outs[0]


# ==============================================================================
# Block Attention Residuals & Cross-Pass Message Gates
# ==============================================================================
def _block_attn_res_ref(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k : k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k : k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all_ref(
    prev_normed_blocks: list,
    prev_hidden: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k : k + 1] * states[k].float().unsqueeze(1)
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def block_attn_res(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6):
    if _HAS_TRITON and _IAR2 is not None and partial.is_cuda:
        return _IAR2.block_attn_res(normed_blocks, partial, query, eps)
    return _block_attn_res_ref(normed_blocks, partial, query, eps)


def message_attn_res_all(
    prev_normed_blocks: list,
    prev_hidden: torch.Tensor,
    queries: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if _HAS_TRITON and _IAR2 is not None and prev_hidden.is_cuda:
        return _IAR2.message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps)
    return message_attn_res_all_ref(prev_normed_blocks, prev_hidden, queries, eps)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(torch.bfloat16)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(torch.bfloat16)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(torch.bfloat16)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: `(1 - tanh(W_forget(g))) * h + tanh(W_msg(g)) * m` with rank-`gate_rank` bottleneck."""

    def __init__(self, hidden: int, rank: int = 32, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, rank, bias=False)
        self.forget_gate_proj = nn.Linear(rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(rank, hidden, bias=False)

    def forward(self, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            hidden,
            message,
            self.down_proj.weight,
            self.forget_gate_proj.weight,
            self.message_gate_proj.weight,
            self.eps,
        )


# ==============================================================================
# Dense Sublayer Kernels (Compile-Friendly Fixed-Shape Stages)
# ==============================================================================
def _norm_bf16_or_f32(x: torch.Tensor, w: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    if _HAS_TRITON and _IAR2 is not None and x.is_cuda:
        return _IAR2.rms_norm_bf16(x, w, eps, dtype)
    return rms_norm_f32(x, w, eps).to(dtype)


def _unweighted_norm_to(x: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    if _HAS_TRITON and _IAR2 is not None and x.is_cuda:
        return _IAR2.unweighted_rms_norm_bf16(x, eps, dtype)
    return unweighted_rms_norm_f32(x, eps).to(dtype)


def _sliding_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _sliding_attn_pre_lex(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    gd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
    logits_g = F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = static_sconv(v_in_sc, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _full_attn_pre_lex(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    x0: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wve: torch.Tensor,
    ve_gate_1d: torch.Tensor,
    ve_bias_1d: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    gd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt)).view(N, KV, hd)
    ve = F.linear(x0, wve.to(dt)).view(N, KV, hd)
    logits_g = F.linear(v_in[:, :gd].float(), ve_gate_1d.view(KV, gd).float(), ve_bias_1d.float())
    sig = torch.sigmoid(logits_g)
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
    v_in_sc = (g_vr * v_raw + g_ve * ve).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_in_sc, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wg: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    pa_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wg.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


def _mlp_normed_and_sconv(
    h_norm: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    gate_sconv_w,
    up_sconv_w,
    pm_sconv_w: torch.Tensor,
    pm_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    dt = h_norm.dtype
    gate_raw = F.linear(h_norm, wg.to(dt))
    up_raw = F.linear(h_norm, wu.to(dt))
    if gate_sconv_w is not None:
        gate_raw = unit_sconv(gate_raw, gate_sconv_w, same1, same2, same3)
    if up_sconv_w is not None:
        up_raw = unit_sconv(up_raw, up_sconv_w, same1, same2, same3)
    gate = gate_raw.float()
    up = up_raw.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def _x0_rms_norm_fn(
    mlp_in: torch.Tensor,
    x0_f32: torch.Tensor,
    xg: torch.Tensor,
    ln_w: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    u = mlp_in.float() + xg.float() * x0_f32
    inv = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + eps)
    return (u * inv * ln_w.float()).to(dtype)


def _sliding_attn_pre_packed(
    q_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_sconv_w: torch.Tensor,
    wv: torch.Tensor,
    v_sconv_w: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    eval_qkv_cat,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    w_cat = (
        eval_qkv_cat
        if (eval_qkv_cat is not None and not torch.is_grad_enabled() and eval_qkv_cat.dtype == dt)
        else torch.cat((wq.to(dt), wk.to(dt), wv.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
    )
    q_raw_2d, kv_raw, sinks_bf16, rel_raw_2d = F.linear(q_in, w_cat).split(
        (H * hd, 2 * KV * hd, H, H * d_rel), dim=-1
    )
    q = scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip)

    kv_conv = static_sconv(
        kv_raw.contiguous(), torch.cat((k_sconv_w, v_sconv_w), dim=-1), same1, same2, same3
    )
    k_c, v_c = kv_conv.split((KV * hd, KV * hd), dim=-1)
    k = l2_clip(k_c.view(N, KV, hd), qk_clip)
    v = unweighted_rms_norm_f32(v_c.view(N, KV, hd), eps).to(dt)

    sinks = sinks_bf16.float()
    rel_states = scaled_l2_clip(rel_raw_2d.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre_packed(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_scale: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    wsink: torch.Tensor,
    wrel: torch.Tensor,
    rel_scale: torch.Tensor,
    eval_qsr_cat,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    qk_clip: float,
    rel_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    ls = log_scale[:, None, None]
    w_qsr = (
        eval_qsr_cat
        if (eval_qsr_cat is not None and not torch.is_grad_enabled() and eval_qsr_cat.dtype == dt)
        else torch.cat((wq.to(dt), wsink.to(dt), wrel.to(dt)), dim=0)
    )
    q_raw_2d, sinks_bf16, rel_raw_2d = F.linear(q_in, w_qsr).split((H * hd, H, H * d_rel), dim=-1)
    q = (scaled_l2_clip(q_raw_2d.view(N, H, hd), q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = sinks_bf16.float()
    rel_states = (scaled_l2_clip(rel_raw_2d.view(N, H, d_rel), rel_scale.view(H, d_rel), rel_clip).float() * ls).to(dt)
    return q, k, v, rel_states, sinks


def _mlp_normed_and_sconv_packed(
    h_norm: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    eval_gu_cat,
    gate_sconv_w,
    up_sconv_w,
    pm_sconv_w: torch.Tensor,
    pm_scale,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    dt = h_norm.dtype
    I = wg.shape[0]
    w_gu = (
        eval_gu_cat
        if (eval_gu_cat is not None and not torch.is_grad_enabled() and eval_gu_cat.dtype == dt)
        else torch.cat((wg.to(dt), wu.to(dt)), dim=0)
    )
    gu_raw = F.linear(h_norm, w_gu)
    if gate_sconv_w is not None and up_sconv_w is not None:
        w_sc = torch.cat((gate_sconv_w, up_sconv_w), dim=-1)
        if USE_FUSED_CANON_SWIGLU and (gu_raw.is_cuda or os.environ.get("TRITON_INTERPRET") == "1"):
            act = _cuda_canon_swiglu(gu_raw, w_sc * _INV_SQRT5, same1, same2, same3, gate_cap, up_cap).to(dt)
            out = F.linear(act, wd.to(dt))
            res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
            return res * pm_scale.float() if pm_scale is not None else res
        gu_raw = unit_sconv(gu_raw, w_sc, same1, same2, same3)
        gate_raw, up_raw = gu_raw.split((I, I), dim=-1)
    else:
        gate_raw, up_raw = gu_raw.split((I, I), dim=-1)
        if gate_sconv_w is not None:
            gate_raw = unit_sconv(gate_raw.contiguous(), gate_sconv_w, same1, same2, same3)
        if up_sconv_w is not None:
            up_raw = unit_sconv(up_raw.contiguous(), up_sconv_w, same1, same2, same3)
    gate = gate_raw.float()
    up = up_raw.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


_SLIDE_PRE = _sliding_attn_pre
_SLIDE_PRE_PACKED = _sliding_attn_pre_packed
_SLIDE_PRE_LEX = _sliding_attn_pre_lex
_FULL_PRE = _full_attn_pre
_FULL_PRE_PACKED = _full_attn_pre_packed
_FULL_PRE_LEX = _full_attn_pre_lex
_ATTN_POST = _attn_out_and_sconv
_MLP_NORMED_POST = _mlp_normed_and_sconv
_MLP_NORMED_POST_PACKED = _mlp_normed_and_sconv_packed
_X0_RMS_NORM = _x0_rms_norm_fn
_MSG_GATE = _msg_gate_fn


def compile_blocks(**kw):
    """Compile fixed-shape projection/norm/short-conv/gate stages; Triton attention & AttnRes run directly."""
    global _SLIDE_PRE, _SLIDE_PRE_PACKED, _SLIDE_PRE_LEX, _FULL_PRE, _FULL_PRE_PACKED, _FULL_PRE_LEX
    global _ATTN_POST, _MLP_NORMED_POST, _MLP_NORMED_POST_PACKED, _X0_RMS_NORM, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _SLIDE_PRE_PACKED = torch.compile(_sliding_attn_pre_packed, **kw)
    _SLIDE_PRE_LEX = torch.compile(_sliding_attn_pre_lex, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _FULL_PRE_PACKED = torch.compile(_full_attn_pre_packed, **kw)
    _FULL_PRE_LEX = torch.compile(_full_attn_pre_lex, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_NORMED_POST = torch.compile(_mlp_normed_and_sconv, **kw)
    _MLP_NORMED_POST_PACKED = torch.compile(_mlp_normed_and_sconv_packed, **kw)
    _X0_RMS_NORM = torch.compile(_x0_rms_norm_fn, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def uncompile_blocks():
    global _SLIDE_PRE, _SLIDE_PRE_PACKED, _SLIDE_PRE_LEX, _FULL_PRE, _FULL_PRE_PACKED, _FULL_PRE_LEX
    global _ATTN_POST, _MLP_NORMED_POST, _MLP_NORMED_POST_PACKED, _X0_RMS_NORM, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _SLIDE_PRE_PACKED = _sliding_attn_pre_packed
    _SLIDE_PRE_LEX = _sliding_attn_pre_lex
    _FULL_PRE = _full_attn_pre
    _FULL_PRE_PACKED = _full_attn_pre_packed
    _FULL_PRE_LEX = _full_attn_pre_lex
    _ATTN_POST = _attn_out_and_sconv
    _MLP_NORMED_POST = _mlp_normed_and_sconv
    _MLP_NORMED_POST_PACKED = _mlp_normed_and_sconv_packed
    _X0_RMS_NORM = _x0_rms_norm_fn
    _MSG_GATE = _msg_gate_fn


# ==============================================================================
# Inkling 2 Mini Decoder Block & Trunk
# ==============================================================================
class Block(nn.Module):
    """Inkling 2 Mini decoder block (sliding-window or full-32K document-masked attention)."""

    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        fa_every = int(c.get("full_attn_every", 6))
        fa_offset = int(c.get("full_attn_offset", fa_every - 1))
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx - fa_offset) % fa_every != 0)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", True))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.fourier_rel_near = int(c.get("fourier_rel_near", 0))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_subscale = bool(c.get("use_subscale", False))
        self.use_canon_d = bool(c.get("use_canon_d", False))
        self.use_pack_gemm = bool(c.get("use_pack_gemm", False))
        self._eval_qkv_cat = None
        self._eval_qsr_cat = None
        self._eval_gu_cat = None
        self._eval_holo_cat = None

        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        self.q_proj = nn.Linear(D, H * hd, bias=False)
        self.q_scale = nn.Parameter(torch.ones(H * hd))
        self.k_proj = nn.Linear(D, KV * hd, bias=False)
        self.v_proj = nn.Linear(D, KV * hd, bias=False)
        if self.is_sliding:
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
        else:
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        if self.use_subscale:
            self.post_attn_scale = nn.Parameter(torch.ones(D))
            self.post_mlp_scale = nn.Parameter(torch.ones(D))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        if self.use_canon_d:
            self.gate_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
            self.up_sconv = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("gate_sconv", None)
            self.register_parameter("up_sconv", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        x0: torch.Tensor = None,
        wve: torch.Tensor = None,
        ve_gate_1d: torch.Tensor = None,
        ve_bias_1d: torch.Tensor = None,
        gd: int = 32,
        x0_f32: torch.Tensor = None,
        x0_gate: torch.Tensor = None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        if messages is None:
            qm = km = vm = mm = None
        else:
            qm, km, vm, mm = messages
        q_in, q, k, v, rel_states, sinks = _block_pre(
            self,
            hidden_states,
            normed_blocks,
            qm,
            km,
            vm,
            log_scale,
            same1,
            same2,
            same3,
            x0,
            wve,
            ve_gate_1d,
            ve_bias_1d,
            gd,
        )
        attn_out = _block_attn(self, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens)
        return _block_post(self, attn_out, q_in, hidden_states, normed_blocks, mm, same1, same2, same3, x0_f32, x0_gate)


def _block_pre(
    blk: Block,
    hidden_states: torch.Tensor,
    normed_blocks: list,
    qm,
    km,
    vm,
    log_scale,
    same1,
    same2,
    same3,
    x0=None,
    wve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
    gd: int = 32,
):
    dtype = hidden_states.dtype
    use_fused_ar = _HAS_TRITON and _IAR2 is not None and hidden_states.is_cuda
    if blk.is_sliding:
        if qm is None:
            if use_fused_ar:
                q_in = _IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm, blk.eps, dtype
                )
            else:
                h_in = (
                    hidden_states
                    if blk.attn_res_query is None
                    else block_attn_res(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
                )
                q_in = rms_norm_f32(h_in, blk.input_layernorm, blk.eps).to(dtype)
            k_in = v_in = q_in
        else:
            h_in = (
                hidden_states
                if blk.attn_res_query is None
                else block_attn_res(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            )
            q_in = _norm_bf16_or_f32(blk.q_msg_gate(h_in, qm), blk.input_layernorm, blk.eps, dtype)
            k_in = _norm_bf16_or_f32(blk.k_msg_gate(h_in, km), blk.input_layernorm, blk.eps, dtype)
            v_in = _norm_bf16_or_f32(blk.v_msg_gate(h_in, vm), blk.input_layernorm, blk.eps, dtype)

        if wve is None:
            if blk.use_pack_gemm and qm is None:
                q, k, v, rel_states, sinks = _SLIDE_PRE_PACKED(
                    q_in,
                    blk.q_proj.weight,
                    blk.q_scale,
                    blk.k_proj.weight,
                    blk.k_sconv,
                    blk.v_proj.weight,
                    blk.v_sconv,
                    blk.sink_proj.weight,
                    blk.rel_linear.weight,
                    blk.rel_scale,
                    blk._eval_qkv_cat,
                    same1,
                    same2,
                    same3,
                    blk.H,
                    blk.KV,
                    blk.hd,
                    blk.d_rel,
                    blk.qk_clip,
                    blk.rel_clip,
                    blk.eps,
                )
            else:
                q, k, v, rel_states, sinks = _SLIDE_PRE(
                    q_in,
                    k_in,
                    v_in,
                    blk.q_proj.weight,
                    blk.q_scale,
                    blk.k_proj.weight,
                    blk.k_sconv,
                    blk.v_proj.weight,
                    blk.v_sconv,
                    blk.sink_proj.weight,
                    blk.rel_linear.weight,
                    blk.rel_scale,
                    same1,
                    same2,
                    same3,
                    blk.H,
                    blk.KV,
                    blk.hd,
                    blk.d_rel,
                    blk.qk_clip,
                    blk.rel_clip,
                    blk.eps,
                )
        else:
            q, k, v, rel_states, sinks = _SLIDE_PRE_LEX(
                q_in,
                k_in,
                v_in,
                x0,
                blk.q_proj.weight,
                blk.q_scale,
                blk.k_proj.weight,
                blk.k_sconv,
                blk.v_proj.weight,
                blk.v_sconv,
                wve,
                ve_gate_1d,
                ve_bias_1d,
                blk.sink_proj.weight,
                blk.rel_linear.weight,
                blk.rel_scale,
                same1,
                same2,
                same3,
                blk.H,
                blk.KV,
                blk.hd,
                gd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
                blk.eps,
            )
    else:
        if qm is None and use_fused_ar:
            q_in, k_in, v_in = _IAR2.block_attn_res_rms_norm_3way(
                normed_blocks,
                hidden_states,
                blk.attn_res_query,
                blk.q_input_layernorm,
                blk.k_input_layernorm,
                blk.v_input_layernorm,
                blk.eps,
                dtype,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = block_attn_res(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
            if qm is not None:
                qh = blk.q_msg_gate(qh, qm)
                kh = blk.k_msg_gate(kh, km)
                vh = blk.v_msg_gate(vh, vm)
            q_in = _norm_bf16_or_f32(qh, blk.q_input_layernorm, blk.eps, dtype)
            k_in = _norm_bf16_or_f32(kh, blk.k_input_layernorm, blk.eps, dtype)
            v_in = _norm_bf16_or_f32(vh, blk.v_input_layernorm, blk.eps, dtype)

        if wve is None:
            if blk.use_pack_gemm:
                q, k, v, rel_states, sinks = _FULL_PRE_PACKED(
                    q_in,
                    k_in,
                    v_in,
                    blk.q_proj.weight,
                    blk.q_scale,
                    blk.k_proj.weight,
                    blk.k_sconv_static,
                    blk.k_sconv_proj.weight,
                    blk.v_proj.weight,
                    blk.v_sconv_static,
                    blk.v_sconv_proj.weight,
                    blk.sink_proj.weight,
                    blk.rel_linear.weight,
                    blk.rel_scale,
                    blk._eval_qsr_cat,
                    log_scale,
                    same1,
                    same2,
                    same3,
                    blk.H,
                    blk.KV,
                    blk.hd,
                    blk.d_rel,
                    blk.qk_clip,
                    blk.rel_clip,
                    blk.eps,
                )
            else:
                q, k, v, rel_states, sinks = _FULL_PRE(
                    q_in,
                    k_in,
                    v_in,
                    blk.q_proj.weight,
                    blk.q_scale,
                    blk.k_proj.weight,
                    blk.k_sconv_static,
                    blk.k_sconv_proj.weight,
                    blk.v_proj.weight,
                    blk.v_sconv_static,
                    blk.v_sconv_proj.weight,
                    blk.sink_proj.weight,
                    blk.rel_linear.weight,
                    blk.rel_scale,
                    log_scale,
                    same1,
                    same2,
                    same3,
                    blk.H,
                    blk.KV,
                    blk.hd,
                    blk.d_rel,
                    blk.qk_clip,
                    blk.rel_clip,
                    blk.eps,
                )
        else:
            q, k, v, rel_states, sinks = _FULL_PRE_LEX(
                q_in,
                k_in,
                v_in,
                x0,
                blk.q_proj.weight,
                blk.q_scale,
                blk.k_proj.weight,
                blk.k_sconv_static,
                blk.k_sconv_proj.weight,
                blk.v_proj.weight,
                blk.v_sconv_static,
                blk.v_sconv_proj.weight,
                wve,
                ve_gate_1d,
                ve_bias_1d,
                blk.sink_proj.weight,
                blk.rel_linear.weight,
                blk.rel_scale,
                log_scale,
                same1,
                same2,
                same3,
                blk.H,
                blk.KV,
                blk.hd,
                gd,
                blk.d_rel,
                blk.qk_clip,
                blk.rel_clip,
                blk.eps,
            )
    return q_in, q, k, v, rel_states, sinks


def _block_attn(blk: Block, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens):
    if _HAS_TRITON and q.is_cuda and q.shape[0] > 0:
        if blk.fourier_rel_near > 0 and _inkling_attn_fourier is not None:
            return _inkling_attn_fourier(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
                blk.fourier_rel_near, blk.fourier_rel_freqs,
            )
        if _IAF is not None:
            return _IAF.inkling_attn_fused(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,
            )
    w_rel = (
        _projected_rel_proj(blk.rel_proj.weight, blk.fourier_rel_near, blk.fourier_rel_freqs)
        if blk.fourier_rel_near > 0
        else blk.rel_proj.weight
    )
    return inkling_attn_ref(
        q, k, v, rel_states, w_rel, sinks,
        cu_seqlens, blk.is_sliding, blk.window, blk.rel_ext,
    )


def _block_post(
    blk: Block,
    attn_out,
    q_in,
    hidden_states,
    normed_blocks: list,
    mm,
    same1,
    same2,
    same3,
    x0_f32=None,
    x0_gate=None,
):
    dtype = hidden_states.dtype
    use_fused_ar = _HAS_TRITON and _IAR2 is not None and hidden_states.is_cuda
    a_f32 = _ATTN_POST(
        attn_out,
        q_in,
        blk.o_gate_proj.weight,
        blk.o_proj.weight,
        blk.post_attn_sconv,
        blk.post_attn_scale,
        same1,
        same2,
        same3,
    )
    if blk.is_block_boundary:
        normed_br = _unweighted_norm_to(hidden_states, blk.eps, dtype)
        normed_blocks_for_mlp = [*normed_blocks, normed_br]
        residual = a_f32 if blk.ar_reset_boundary else (hidden_states.float() + a_f32)
    else:
        normed_br = None
        normed_blocks_for_mlp = normed_blocks
        residual = hidden_states.float() + a_f32

    has_x0 = (x0_f32 is not None) and (x0_gate is not None)
    if mm is None and (not has_x0) and use_fused_ar:
        h_mlp = _IAR2.block_attn_res_rms_norm(
            normed_blocks_for_mlp, residual, blk.mlp_res_query, blk.post_attention_layernorm, blk.eps, dtype
        )
    else:
        mlp_in = (
            _IAR2.block_attn_res(normed_blocks_for_mlp, residual, blk.mlp_res_query, blk.eps)
            if use_fused_ar
            else block_attn_res(normed_blocks_for_mlp, residual, blk.mlp_res_query, blk.eps)
        )
        if mm is not None:
            mlp_in = blk.mlp_msg_gate(mlp_in, mm)
        if has_x0:
            h_mlp = _X0_RMS_NORM(mlp_in, x0_f32, x0_gate, blk.post_attention_layernorm, blk.eps, dtype)
        else:
            h_mlp = _norm_bf16_or_f32(mlp_in, blk.post_attention_layernorm, blk.eps, dtype)

    if blk.use_pack_gemm:
        m_f32 = _MLP_NORMED_POST_PACKED(
            h_mlp,
            blk.gate_proj.weight,
            blk.up_proj.weight,
            blk.down_proj.weight,
            blk._eval_gu_cat,
            blk.gate_sconv,
            blk.up_sconv,
            blk.post_mlp_sconv,
            blk.post_mlp_scale,
            same1,
            same2,
            same3,
            blk.gate_cap,
            blk.up_cap,
        )
    else:
        m_f32 = _MLP_NORMED_POST(
            h_mlp,
            blk.gate_proj.weight,
            blk.up_proj.weight,
            blk.down_proj.weight,
            blk.gate_sconv,
            blk.up_sconv,
            blk.post_mlp_sconv,
            blk.post_mlp_scale,
            same1,
            same2,
            same3,
            blk.gate_cap,
            blk.up_cap,
        )
    return (residual + m_f32).to(dtype), normed_br


def split_checkpoint_block(
    blk: Block,
    hidden_states: torch.Tensor,
    normed_blocks: list,
    messages,
    meta,
    x0=None,
    wve=None,
    ve_gate_1d=None,
    ve_bias_1d=None,
    gd: int = 32,
    x0_f32=None,
    x0_gate=None,
):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    if messages is None:
        qm = km = vm = mm = None
    else:
        qm, km, vm, mm = messages
    q_in, q, k, v, rel_states, sinks = grad_ckpt(
        _block_pre,
        blk,
        hidden_states,
        normed_blocks,
        qm,
        km,
        vm,
        log_scale,
        same1,
        same2,
        same3,
        x0,
        wve,
        ve_gate_1d,
        ve_bias_1d,
        gd,
        use_reentrant=False,
    )
    attn_out = _block_attn(blk, q, k, v, rel_states, sinks, doc_start, doc_end, cu_seqlens)
    return grad_ckpt(
        _block_post,
        blk,
        attn_out,
        q_in,
        hidden_states,
        normed_blocks,
        mm,
        same1,
        same2,
        same3,
        x0_f32,
        x0_gate,
        use_reentrant=False,
    )


class Inkling2Mini(nn.Module):
    """Inkling 2 Mini causal LM trunk (1-pass default with optional looped core & single-factor extensions)."""

    def __init__(self, c: dict = CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        L = int(self.c["layers"])
        D = int(self.c["hidden"])
        KV, hd = int(self.c["kv_heads"]), int(self.c["head_dim"])
        EKV = KV * hd
        bsz = int(self.c["n_layers_per_attn_res_block"])
        np_ = int(self.c["loop_num_passes"])
        if np_ == 1:
            ls, le = 0, L
            self.c["loop_start"] = ls
            self.c["loop_end"] = le
        else:
            ls = int(self.c["loop_start"])
            le = int(self.c["loop_end"])
        assert np_ >= 1
        assert 0 <= ls <= le <= L
        if np_ > 1:
            assert ls % bsz == 0
            assert le % bsz == 0
        num_loop = le - ls

        self.embed = nn.Embedding(int(self.c["vocab"]), D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(L)])
        if np_ > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, int(self.c["vocab"]), bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

        self.use_head_bias = bool(self.c.get("use_head_bias", False))
        if self.use_head_bias:
            self.register_buffer("head_bias", torch.zeros(int(self.c["vocab"]), dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("head_bias", None, persistent=False)

        self.use_id_inv_tau = bool(self.c.get("use_id_inv_tau", True))
        if self.use_id_inv_tau:
            self.register_buffer("id_inv_tau", torch.ones(int(self.c["vocab"]), dtype=torch.float32), persistent=True)
        else:
            self.register_buffer("id_inv_tau", None, persistent=False)

        self.use_dual_surface = bool(self.c.get("use_dual_surface", False))
        self.register_buffer("surface_rows", None, persistent=False)

        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        self.use_pack_gemm = bool(self.c.get("use_pack_gemm", False))
        self.use_holo_dual = bool(self.c.get("use_holo_dual", False))
        if self.use_holo_dual and L > 0:
            self.layers[0].holo_projs = nn.ModuleList([nn.Linear(D, D, bias=False) for _ in range(4)])
            self.layers[0].holo_gate = nn.Parameter(torch.zeros(D, dtype=torch.float32))
        elif L > 0:
            self.layers[0].holo_projs = None
            self.layers[0].register_parameter("holo_gate", None)

        self.use_x0_mlp = bool(self.c.get("use_x0_mlp", False))
        self.x0_mlp_init = float(self.c.get("x0_mlp_init", 0.08))
        total_visits = ls + num_loop * np_ + (L - le)
        if self.use_x0_mlp and total_visits > 0:
            self.x0_mlp_gates = nn.Parameter(torch.full((total_visits,), self.x0_mlp_init, dtype=torch.float32))
        else:
            self.register_parameter("x0_mlp_gates", None)

        # Optional dense `BoundaryLexMixV` (`lexmix_mode` in {"none", "boundary", "full"})
        self.lexmix_mode = str(self.c.get("lexmix_mode", "none"))
        self.lexmix_gd = min(int(self.c.get("lexmix_gate_dim", 32)), D)
        self.lexmix_gate_bias = float(self.c.get("lexmix_gate_bias", -1.5))
        fa_every = int(self.c.get("full_attn_every", 6))
        fa_offset = int(self.c.get("full_attn_offset", fa_every - 1))

        self.pre_ve_map = [-1] * ls
        self.core_ve_map = [[-1] * num_loop for _ in range(np_)]
        self.post_ve_map = [-1] * (L - le)
        nxt = 0
        blex_ev = int(self.c.get("blex_every", 0)) or bsz
        if self.lexmix_mode in ("boundary", "boundary8"):
            for li in range(ls):
                if (li + 1) % blex_ev == 0:
                    self.pre_ve_map[li] = nxt
                    nxt += 1
            for p_i in range(np_):
                for li in range(num_loop):
                    if (ls + li + 1) % blex_ev == 0:
                        self.core_ve_map[p_i][li] = nxt
                        nxt += 1
            for li in range(L - le):
                if (le + li + 1) % blex_ev == 0:
                    self.post_ve_map[li] = nxt
                    nxt += 1
        elif self.lexmix_mode in ("full", "full4"):
            for li in range(ls):
                if (li - fa_offset) % fa_every == 0:
                    self.pre_ve_map[li] = nxt
                    nxt += 1
            for p_i in range(np_):
                for li in range(num_loop):
                    if (ls + li - fa_offset) % fa_every == 0:
                        self.core_ve_map[p_i][li] = nxt
                        nxt += 1
            for li in range(L - le):
                if (le + li - fa_offset) % fa_every == 0:
                    self.post_ve_map[li] = nxt
                    nxt += 1
        elif self.lexmix_mode not in ("none", "", "off", "0"):
            raise ValueError(f"Unknown lexmix_mode: {self.lexmix_mode!r}")

        self.num_ve = nxt
        if nxt > 0:
            self.ve_projs = nn.ModuleList([nn.Linear(D, EKV, bias=False) for _ in range(nxt)])
            self.ve_gates_1d = nn.ParameterList(
                [nn.Parameter(torch.zeros(KV * self.lexmix_gd)) for _ in range(nxt)]
            )
            self.ve_biases_1d = nn.ParameterList(
                [nn.Parameter(torch.full((KV,), self.lexmix_gate_bias)) for _ in range(nxt)]
            )
        else:
            self.ve_projs = None
            self.ve_gates_1d = None
            self.ve_biases_1d = None

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_surface_rows(self, rows: torch.Tensor):
        if rows is None:
            self.surface_rows = None
            self.use_dual_surface = False
        else:
            self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.int64)
            self.use_dual_surface = True

    @torch.no_grad()
    def fold_dual_surface_for_inference_(self):
        """Fold 4-channel surface composition in-place into `embed` & `lm_head` (`0.0` diff, `0.0 s` scoring cost)."""
        if self.use_dual_surface and self.surface_rows is not None:
            _LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
            _LEX.fold_surface_rows_(self.lm_head.weight, self.surface_rows)
            self.surface_rows = None
            self.use_dual_surface = False
            self.c["use_dual_surface"] = False

    @torch.no_grad()
    def init_weights(self, seed: int = 42):
        """Official Inkling 2 Mini initialization using CPU Generator for exact cross-rank / CPU-CUDA parity."""
        D = int(self.c["hidden"])
        sconv_std = float(self.c["sconv_init_std"])
        indep_head = bool(self.c.get("indep_head", False))
        a_scale_init = float(self.c.get("attn_out_scale_init", 2.0))
        m_scale_init = float(self.c.get("mlp_out_scale_init", 0.5))
        dev = self.embed.weight.device
        g = torch.Generator(device="cpu").manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, dtype=torch.float32, device="cpu")
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            return t.to(device=dev)

        def init_lin(lin: nn.Linear):
            fan_in = lin.weight.shape[1]
            lin.weight.copy_(tn(lin.weight.shape) / math.sqrt(fan_in))

        z = tn(self.embed.weight.shape)
        emb_div = math.sqrt(D) if bool(self.c.get("emb_sqrtD", False)) else float(D)
        self.embed.weight.copy_(z / emb_div)
        if indep_head:
            g_h = torch.Generator(device="cpu").manual_seed(int(seed) + 104729)
            zh = torch.empty(self.lm_head.weight.shape, dtype=torch.float32, device="cpu")
            nn.init.trunc_normal_(zh, 0.0, 1.0, -3.0, 3.0, generator=g_h)
            self.lm_head.weight.copy_(zh.to(device=dev) / math.sqrt(D))
        else:
            self.lm_head.weight.copy_(z / math.sqrt(D))

        if self.use_dual_surface and self.surface_rows is not None:
            _LEX.zero_non_owner_(self.embed.weight, self.surface_rows)
            _LEX.zero_non_owner_(self.lm_head.weight, self.surface_rows)

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.head_bias is not None:
            self.head_bias.zero_()
        if self.id_inv_tau is not None:
            self.id_inv_tau.fill_(1.0)
        if self.use_smear:
            self.smear_proj.zero_()
            self.smear_bias.fill_(-2.0)

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    init_lin(m)
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.use_subscale:
                blk.post_attn_scale.fill_(a_scale_init)
                blk.post_mlp_scale.fill_(m_scale_init)
            if blk.use_canon_d:
                blk.gate_sconv.zero_()
                blk.up_sconv.zero_()

        if len(self.layers) > 0 and getattr(self.layers[0], "holo_projs", None) is not None:
            b0 = self.layers[0]
            g_holo = torch.Generator(device="cpu").manual_seed(int(seed) + 9091)
            for hm in b0.holo_projs:
                ht = torch.empty(hm.weight.shape, dtype=torch.float32, device="cpu")
                nn.init.trunc_normal_(ht, 0.0, 1.0, -3.0, 3.0, generator=g_holo)
                hm.weight.copy_(ht.to(device=dev) / math.sqrt(4.0 * hm.weight.shape[1]))
            b0.holo_gate.zero_()

        if self.x0_mlp_gates is not None:
            self.x0_mlp_gates.fill_(self.x0_mlp_init)

        if self.ve_projs is not None:
            g2 = torch.Generator(device="cpu").manual_seed(int(seed) + 77777)
            for lin in self.ve_projs:
                t = torch.empty(lin.weight.shape, dtype=torch.float32, device="cpu")
                nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g2)
                lin.weight.copy_(t.to(device=dev) / math.sqrt(lin.weight.shape[1]))
            for gp in self.ve_gates_1d:
                gp.zero_()
            for bp in self.ve_biases_1d:
                bp.fill_(self.lexmix_gate_bias)

        self.clear_eval_caches()

    def clear_eval_caches(self):
        for blk in self.layers:
            blk._eval_qkv_cat = None
            blk._eval_qsr_cat = None
            blk._eval_gu_cat = None
            blk._eval_holo_cat = None

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self.clear_eval_caches()
        return self

    @torch.no_grad()
    def prepare_cuda_eval(self, dev: torch.device):
        """Match `ShardedInklingMuonH` parameter precision at score time and pre-concatenate WGMMA eval weights."""
        self.clear_eval_caches()
        for pname, p in self.named_parameters():
            use_bf16 = (pname == "lm_head.weight") or (
                p.ndim == 2 and pname != "embed.weight" and min(p.shape) > 16
            )
            p.data = p.data.to(device=dev, dtype=(torch.bfloat16 if use_bf16 else torch.float32))
        for bname, buf in self.named_buffers():
            if buf is not None:
                if bname in ("head_bias", "id_inv_tau"):
                    buf.data = buf.data.to(device=dev, dtype=torch.float32)
                else:
                    buf.data = buf.data.to(device=dev)
        if self.use_pack_gemm:
            for blk in self.layers:
                blk._eval_gu_cat = torch.cat(
                    (blk.gate_proj.weight.to(torch.bfloat16), blk.up_proj.weight.to(torch.bfloat16)), dim=0
                ).contiguous()
                if blk.is_sliding:
                    blk._eval_qkv_cat = torch.cat(
                        (
                            blk.q_proj.weight.to(torch.bfloat16),
                            blk.k_proj.weight.to(torch.bfloat16),
                            blk.v_proj.weight.to(torch.bfloat16),
                            blk.sink_proj.weight.to(torch.bfloat16),
                            blk.rel_linear.weight.to(torch.bfloat16),
                        ),
                        dim=0,
                    ).contiguous()
                else:
                    blk._eval_qsr_cat = torch.cat(
                        (
                            blk.q_proj.weight.to(torch.bfloat16),
                            blk.sink_proj.weight.to(torch.bfloat16),
                            blk.rel_linear.weight.to(torch.bfloat16),
                        ),
                        dim=0,
                    ).contiguous()
        if len(self.layers) > 0 and getattr(self.layers[0], "holo_projs", None) is not None:
            b0 = self.layers[0]
            b0._eval_holo_cat = torch.cat(
                [hm.weight.to(torch.bfloat16) for hm in b0.holo_projs], dim=1
            ).contiguous()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        ls, le, np_ = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        pre_p = sum(p.numel() for b in self.layers[:ls] for p in b.parameters())
        loop_p = sum(p.numel() for b in self.layers[ls:le] for p in b.parameters())
        post_p = sum(p.numel() for b in self.layers[le:] for p in b.parameters())
        mq_p = self.message_queries.numel() if self.message_queries is not None else 0
        sm_p = (self.smear_proj.numel() + self.smear_bias.numel()) if self.use_smear else 0
        x0_p = self.x0_mlp_gates.numel() if self.x0_mlp_gates is not None else 0
        logical_non_emb = (
            pre_p
            + np_ * loop_p
            + post_p
            + self.embed_norm.numel()
            + sm_p
            + x0_p
            + max(0, np_ - 1) * mq_p
            + self.final_input_query.numel()
            + self.norm.numel()
        )
        if self.ve_projs is not None:
            logical_non_emb += (
                sum(p.numel() for p in self.ve_projs.parameters())
                + sum(p.numel() for p in self.ve_gates_1d.parameters())
                + sum(p.numel() for p in self.ve_biases_1d.parameters())
            )
        return dict(
            total_params=total,
            embed_params=emb,
            head_params=head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
            num_lexmix_visits=int(self.num_ve),
        )

    def _ve_args(self, ve_idx: int, x0: torch.Tensor):
        if ve_idx < 0 or self.ve_projs is None:
            return None, None, None, None, self.lexmix_gd
        return (
            x0,
            self.ve_projs[ve_idx].weight,
            self.ve_gates_1d[ve_idx],
            self.ve_biases_1d[ve_idx],
            self.lexmix_gd,
        )

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.use_dual_surface and self.surface_rows is not None:
            return _LEX.embed(ids, self.embed.weight, self.surface_rows)
        return self.embed(ids)

    def composed_head_weight(self) -> torch.Tensor:
        if self.use_dual_surface and self.surface_rows is not None:
            return _LEX.compose_vocab(self.lm_head.weight, self.surface_rows)
        return self.lm_head.weight

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """Compute final normalized hidden states `[N, D]` in `bfloat16`."""
        n_passes = int(self.c["loop_num_passes"] if num_passes is None else num_passes)
        assert n_passes >= 1
        if n_passes > 1 and self.message_queries is None:
            raise ValueError("Cannot run n_passes > 1 on a 1-pass model constructed without MessageGate parameters.")
        eps = float(self.c["eps"])
        n_toks = ids.shape[0]
        act_dtype = torch.bfloat16
        if n_toks == 0:
            return torch.empty((0, int(self.c["hidden"])), dtype=act_dtype, device=ids.device)

        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, float(self.c["log_scaling_n_floor"]), float(self.c["log_scaling_alpha"])
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        try:
            x_emb = self.embed_tokens(ids)
            if self.training and self.emb_drop_p > 0.0:
                x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
            h_tok = _norm_bf16_or_f32(x_emb, self.embed_norm, eps, act_dtype)
            x0_f32 = h_tok.float() if self.x0_mlp_gates is not None else None
            hidden_states = h_tok
            if self.use_smear and n_toks > 1:
                g_sm = 0.20 * torch.sigmoid(
                    (hidden_states.float() * self.smear_proj.float()).sum(dim=-1, keepdim=True)
                    + self.smear_bias.float()
                )
                prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
                hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dtype)
            x0 = hidden_states
            if len(self.layers) > 0 and getattr(self.layers[0], "holo_projs", None) is not None:
                b0 = self.layers[0]
                hb = _IHE.holo_ema_bank(hidden_states, doc_start, doc_end, cu_seqlens)
                w_holo = (
                    b0._eval_holo_cat
                    if (b0._eval_holo_cat is not None and not torch.is_grad_enabled() and b0._eval_holo_cat.dtype == hb.dtype)
                    else torch.cat([hm.weight.to(hb.dtype) for hm in b0.holo_projs], dim=1)
                )
                hp = F.linear(hb, w_holo).float()
                hidden_states = (hidden_states.float() + b0.holo_gate.float() * hp).to(act_dtype)
                normed_blocks: list = [_unweighted_norm_to(hp, eps, act_dtype)]
            else:
                normed_blocks = []

            loop_start, loop_end = int(self.c["loop_start"]), int(self.c["loop_end"])
            ckpt_above = int(self.c.get("ckpt_above_nloc", 0))
            use_ckpt = (
                torch.is_grad_enabled()
                and bool(self.c.get("checkpoint_loop", False))
                and (ckpt_above <= 0 or n_toks > ckpt_above)
            )
            use_split_ckpt = use_ckpt and bool(self.c.get("split_checkpoint_loop", True))
            visit_idx = 0

            for li, blk in enumerate(self.layers[:loop_start]):
                x0_a, wve, g1d, b1d, gd = self._ve_args(self.pre_ve_map[li], x0)
                xg = self.x0_mlp_gates[visit_idx] if x0_f32 is not None else None
                visit_idx += 1
                if use_split_ckpt and n_passes == 1:
                    new_h, nbr = split_checkpoint_block(
                        blk, hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)

            p0_map = self.core_ve_map[0] if len(self.core_ve_map) > 0 else None
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                ve_idx = p0_map[li] if p0_map is not None else -1
                x0_a, wve, g1d, b1d, gd = self._ve_args(ve_idx, x0)
                xg = self.x0_mlp_gates[visit_idx] if x0_f32 is not None else None
                visit_idx += 1
                if use_split_ckpt:
                    new_h, nbr = split_checkpoint_block(
                        blk, hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg
                    )
                elif use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg,
                        use_reentrant=False,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            for p_idx in range(1, n_passes):
                prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
                prev_hidden = hidden_states
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
                pmap = self.core_ve_map[min(p_idx, len(self.core_ve_map) - 1)] if len(self.core_ve_map) > 0 else None
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    msgs_i = all_msgs[li].unbind(0)
                    ve_idx = pmap[li] if pmap is not None else -1
                    x0_a, wve, g1d, b1d, gd = self._ve_args(ve_idx, x0)
                    xg = self.x0_mlp_gates[min(visit_idx, len(self.x0_mlp_gates) - 1)] if x0_f32 is not None else None
                    visit_idx += 1
                    if use_split_ckpt:
                        new_h, nbr = split_checkpoint_block(
                            blk, hidden_states, normed_blocks, msgs_i, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg
                        )
                    elif use_ckpt:
                        new_h, nbr = grad_ckpt(
                            blk, hidden_states, normed_blocks, msgs_i, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg,
                            use_reentrant=False,
                        )
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h

            for li, blk in enumerate(self.layers[loop_end:]):
                x0_a, wve, g1d, b1d, gd = self._ve_args(self.post_ve_map[li], x0)
                xg = self.x0_mlp_gates[min(visit_idx, len(self.x0_mlp_gates) - 1)] if x0_f32 is not None else None
                visit_idx += 1
                if use_split_ckpt and n_passes == 1:
                    new_h, nbr = split_checkpoint_block(
                        blk, hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, x0_a, wve, g1d, b1d, gd, x0_f32, xg)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

            if _HAS_TRITON and _IAR2 is not None and ids.is_cuda:
                return _IAR2.block_attn_res_rms_norm(
                    normed_blocks, hidden_states, self.final_input_query, self.norm, eps, act_dtype
                )
            final_in = block_attn_res(normed_blocks, hidden_states, self.final_input_query, eps)
            return rms_norm_f32(final_in, self.norm, eps).to(act_dtype)
        finally:
            if hasattr(doc_start, "_sr48_pack"):
                doc_start._sr48_pack = None
            if hasattr(doc_start, "_split_band_pack"):
                doc_start._split_band_pack = None

    def forward(self, ids: torch.Tensor, num_passes=None):
        cu, mx = doc_boundaries(ids, eos_id=int(self.c.get("eos_id", EOS_ID)))
        ids_flat = ids.reshape(-1)
        h = self.hidden(ids_flat, cu, mx, num_passes=num_passes)
        W = self.composed_head_weight()
        logits = F.linear(h, W.to(h.dtype)).float()
        if self.use_head_bias and self.head_bias is not None:
            logits = logits + self.head_bias.float()
        if (
            self.use_id_inv_tau
            and self.id_inv_tau is not None
            and bool(((self.id_inv_tau.float() - 1.0).abs().max() > 1e-7).item())
        ):
            logits = logits * self.id_inv_tau.float().index_select(0, ids_flat).unsqueeze(-1)
        return logits.view(*ids.shape, -1)


# ==============================================================================
# Spec 8.2 Submission Scorer Interface (`load(out_dir, device) -> _M`)
# ==============================================================================
class _M:
    def __init__(self, model: Inkling2Mini, tok, device, bos_id: int, eos_id: int, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(eos_id)
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._w_t_cache = None
        self._w_t_key = None
        self._mm_fp32_out = None

    def _get_head_t(self, dtype: torch.dtype) -> torch.Tensor:
        W = self.model.composed_head_weight()
        ver_w = -1 if W.is_inference() else W._version
        key = (W.data_ptr(), ver_w, dtype, W.device)
        if self._w_t_cache is None or self._w_t_key != key:
            self._w_t_cache = W.detach().to(dtype).t().contiguous()
            self._w_t_key = key
        return self._w_t_cache

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, s: str) -> list:
        return self.tok.encode(s) if self._is_custom else self.tok.encode(s, add_special_tokens=False).ids

    def detokenize(self, ids: list) -> str:
        return self.tok.decode(ids) if self._is_custom else self.tok.decode(ids, skip_special_tokens=False)

    def token_offsets(self, s: str, ids=None) -> list:
        if self._is_custom:
            offs = self.tok.token_offsets(s)
        else:
            offs = self.tok.encode(s, add_special_tokens=False).offsets
        if ids is not None:
            assert len(offs) == len(ids)
        return offs

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        V = int(self.model.c["vocab"])
        if B * T == 0:
            return torch.empty((B, T, V), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        ids_flat = ids.reshape(-1)
        h = self.model.hidden(ids_flat, cu, mx, num_passes=self.num_passes)
        W_t = self._get_head_t(h.dtype)
        out = torch.empty((B * T, W_t.shape[1]), dtype=torch.float32, device=self.device)
        if self._mm_fp32_out is None:
            if h.is_cuda and h.dtype == torch.bfloat16:
                try:
                    torch.mm(h[:1], W_t, out=out[:1], out_dtype=torch.float32)
                    self._mm_fp32_out = True
                except Exception:
                    self._mm_fp32_out = False
            else:
                self._mm_fp32_out = False
        hb = (
            self.model.head_bias.float()
            if (self.model.use_head_bias and self.model.head_bias is not None)
            else None
        )
        id_tau = self.model.id_inv_tau
        use_id_tau = (
            bool(self.model.use_id_inv_tau)
            and id_tau is not None
            and id_tau.numel() == V
            and bool(((id_tau.float() - 1.0).abs().max() > 1e-7).item())
        )
        post_tau = id_tau.float().index_select(0, ids_flat).unsqueeze(-1) if use_id_tau else None
        for i in range(0, B * T, 4096):
            j = min(B * T, i + 4096)
            if self._mm_fp32_out:
                torch.mm(h[i:j], W_t, out=out[i:j], out_dtype=torch.float32)
            else:
                out[i:j] = (h[i:j] @ W_t).float()
            if hb is not None:
                out[i:j].add_(hb)
            if post_tau is not None:
                out[i:j].mul_(post_tau[i:j])
        return out.view(B, T, V)


def load(out_dir: str, device, num_passes=None):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        c = json.load(f)
    c["checkpoint_loop"] = False
    c["emb_drop"] = 0.0
    custom_bpe_path = os.path.join(out_dir, "custom_bpe.json")
    if os.path.isfile(custom_bpe_path):
        tok = CopyTikTok.load(custom_bpe_path)
        bos_id, eos_id = tok.bos_id, tok.eos_id
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), c.get("tokenizer_dir"))
        tok = Tokenizer.from_file(tok_path)
        bos_id = int(c.get("bos_id", BOS_ID))
        eos_id = int(c.get("eos_id", EOS_ID))
    c["eos_id"] = int(eos_id)

    dev = torch.device(device)
    model = Inkling2Mini(c)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location="cpu", weights_only=True)
    if model.id_inv_tau is not None and "id_inv_tau" not in sd:
        sd = dict(sd)
        sd["id_inv_tau"] = torch.ones_like(model.id_inv_tau)
    model.load_state_dict(sd, strict=True)
    model.fold_dual_surface_for_inference_()
    if dev.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1":
        ok_cs, _ = verify_cuda_custom_ops(dev)
        set_fused_canon_swiglu(ok_cs)
    else:
        set_fused_canon_swiglu(False)
    if dev.type == "cuda":
        model.prepare_cuda_eval(dev)
    else:
        model.to(dev)
    model.eval()
    m = _M(model, tok, dev, bos_id, eos_id, int(c.get("seq_len", 32768)), num_passes=num_passes)
    act_dt = torch.bfloat16 if bool(c.get("bf16", True)) else torch.float32
    m._get_head_t(act_dt)
    return m
