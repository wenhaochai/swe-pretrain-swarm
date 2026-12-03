"""Pure-Static Unlooped 16-Layer `Inkling 2 Mini` (`D=1024, loop_num_passes=1`) + All-Layer Orthonormal DCT-II `Fourier-FA3` + `HydraMSConv` (`sr-05/exp11`).

Group A (`sr-05/exp11-inkling2-16l-dctfourier-hydra-60m`) 2-seed ablation-validated stack (`S2_9c` `CAL=2.56852` vs `2.65916` base, `-0.09064` BPB, `0` eval-split reads):
  1. Pure-Static Unlooped `16L x 1` `Inkling 2 Mini` (`/opt/start/arch/inkling_2_mini`, `loop_num_passes=1`, `0` dead cross-pass `MessageGate` params), `n_layers_per_attn_res_block=4`.
  2. Block-Boundary Residual Reset (`ar_reset_boundary=True`) + `SublayerScale(2.0, 0.5)` (`nanotb/426` `-0.00164` BPB & `nanotb/399`/`423` `#709459b` `16L-18L` depth-variance & `-11ms` guard).
  3. CODA End-of-Block 3:1 Hybrid Attention (`swa_period=4, full_attn_offset=3`): layers `3, 7, 11, 15` run Full-32K document-masked causal attention; the other 12 layers run SWA-1024.
  4. All-16-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier`, `fourier_rel_near=64, fourier_rel_freqs=32`): exact 64-tap input-conditioned relative lag bias on `[0, 64)` via Triton + 32-frequency orthonormal DCT-II low-rank Q·K^T on `[64, 1024)` via SM90 FA3 (+ `[1024, 32768)` via SM90 FA3 on `L3/L7/L11/L15`), `-0.00470` BPB at equal steps and `-0.03299` BPB at `1.24x` iso-wall steps (`2/2` seeds).
  5. `<eos>`-isolated `TokenSmear` + `Post-Smear Canon-Emb(k=4)` + `<eos>`-isolated `{4, 8, 12}` `HydraMSConv` `source0` into `BlockAttnRes` (`max nb = 5 -> kp = 8` zero-spill `inkling_attnres`) + `Canon-D` 4-tap convs on SwiGLU `gate` & `up`.
  6. `Dual-x0` Lexical Anchoring: `16` scalar pre-SwiGLU `x0_mlp_gates(0.08)` + `pair8` odd-half `B-LexMixV` (`8` layers `{2, 3, 6, 7, 10, 11, 14, 15}`, `0.0000%` ZeRO-1 MuonH padding across all 4 canonical buckets).
  7. Compile-away `CopyTikTok` (`system_bodies` + vectorized `token_offsets`), `DualSurface`, `Sqrt-Prop ArgsOnly-LSE0` `head_prior` + `effective_bias()`, and `1/tau*` fold (`0.000s` score overhead, strictly stateless causal LM).
"""
import atexit
import base64
import json
import math
import os
import re
import shutil
import sys

# Mandatory per-UID, per-LOCAL_RANK, per-PID writable /tmp JIT cache isolation BEFORE importing torch/triton (`sr-60@d6d8e916`)
_local_rank = os.environ.get("LOCAL_RANK") or os.environ.get("RANK") or "0"
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank}_p{os.getpid()}"
os.makedirs(_jit_root, exist_ok=True)
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(_jit_root, "inductor")
os.environ["TRITON_CACHE_DIR"] = os.path.join(_jit_root, "triton")
os.environ.setdefault("CUDA_CACHE_PATH", os.path.join(_jit_root, "nv"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
atexit.register(shutil.rmtree, _jit_root, True)

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR and _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_sconv as _SCONV_MOD
import inkling_static_sconv as _STATIC_SCONV_MOD
import lexical as LEX
from inkling_attn_fourier import projected_rel_proj as _projected_rel_proj
from ordered_mix import message_attn_res_all
from short_decode import decode as _short_decode

try:
    import triton
    import triton.language as tl  # noqa: F401
    from inkling_attn_fourier import inkling_attn_fourier
    from inkling_attnres import block_attn_res as _triton_block_attn_res
    from inkling_hydra_msconv import hydra_msconv as _triton_hydra_msconv
    from inkling_split_band_attn import inkling_split_band_attn

    _HAS_TRITON = True
except Exception:
    triton = None
    inkling_attn_fourier = None
    _triton_block_attn_res = None
    _triton_hydra_msconv = None
    inkling_split_band_attn = None
    _HAS_TRITON = False

BOS_ID, EOS_ID = 2, 3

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
    "/task/tokenizer/tokenizer.json",
    "/opt/start/tokenizer",
    "/opt/starter/tokenizer",
)

_SYS_HEADER = "<|start_header_id|>system<|end_header_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOT_STR = "<|eot_id|>"

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=16,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    swa_period=4,
    full_attn_offset=3,
    d_rel=16,
    rel_extent=1024,
    use_fourier_attn=True,
    fourier_rel_near=64,
    fourier_rel_freqs=32,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=4,
    ar_reset_boundary=True,
    sublayer_scale=True,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=4,
    loop_end=12,
    loop_num_passes=1,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    unckpt_max_toks=32768,
    checkpoint_loop=False,
    use_static_sconv=True,
    use_split_band=True,
    cumul_loop_blocks=0,
    emb_drop=0.0,
    use_dualsurf=False,
    pass_norms_ar=False,
    use_smear=True,
    smear_max=0.20,
    smear_bias_init=-2.0,
    use_canon_emb=True,
    use_hydra_msconv=True,
    hydra_gate_init=-1.5,
    use_canon_d=True,
    x0_mlp_anchor=True,
    x0_mlp_init=0.08,
    lexmix_mode="pair8",
    lexmix_gate_init=-1.5,
    head_bias=True,
    o_init_mult=1.0,
)


# ==============================================================================
# Fast Custom Byte-Level BPE (`CopyTikTok` + Runtime `system_bodies`)
# ==============================================================================
class CopyTikTok:
    """Lossless byte-level BPE wrapper around `tiktoken.Encoding` with O(N) vectorized `token_offsets`."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: dict = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                s = b.decode("utf-8")
                char_len[idx] = len(s)
                ps[idx] = s
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.char_len_np = np.asarray(char_len, dtype=np.int32)
        self.ps = ps
        self._eot_id = self.special_tokens.get(_EOT_STR)
        if self.system_bodies and self._eot_id is not None:
            self._sys_hdr_ids = list(self._enc.encode(_SYS_HEADER, allowed_special="all"))
            self._bos_sys_hdr_ids = [self.bos_id] + self._sys_hdr_ids
            self._max_sys_body_chars = max(len(k) for k in self.system_bodies)
        else:
            self._sys_hdr_ids = []
            self._bos_sys_hdr_ids = []
            self._max_sys_body_chars = 0

    def _split_system(self, text: str):
        if not self.system_bodies or self._eot_id is None or not text:
            return (), text
        if text.startswith(_SYS_HEADER):
            b0 = len(_SYS_HEADER)
            pre = self._sys_hdr_ids
        elif text.startswith(_BOS_STR) and text.startswith(_SYS_HEADER, len(_BOS_STR)):
            b0 = len(_BOS_STR) + len(_SYS_HEADER)
            pre = self._bos_sys_hdr_ids
        else:
            return (), text
        eot = text.find(_EOT_STR, b0, b0 + self._max_sys_body_chars + 16)
        if eot <= b0:
            return (), text
        tid = self.system_bodies.get(text[b0:eot])
        if tid is None:
            return (), text
        return pre + [tid, int(self._eot_id)], text[eot + len(_EOT_STR):]

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        if not prefix:
            return self._enc.encode(text, allowed_special="all")
        return list(prefix) + (self._enc.encode(rest, allowed_special="all") if rest else [])

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        if not self.system_bodies:
            return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")
        split = [self._split_system(t) for t in texts]
        tails = self._enc.encode_batch(
            [r for _, r in split], num_threads=max(1, int(num_threads)), allowed_special="all"
        )
        return [(list(p) + t) if p else t for (p, _), t in zip(split, tails)]

    decode = _short_decode

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def _encode_ids_u32(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                tail = enc_np(rest, allowed_special="all") if rest else np.empty(0, dtype=np.uint32)
                if not prefix:
                    return tail
                p_arr = np.asarray(prefix, dtype=np.uint32)
                return np.concatenate((p_arr, tail)) if tail.shape[0] > 0 else p_arr
            except UnicodeEncodeError:
                pass
        return np.asarray(self.encode(text), dtype=np.uint32)

    encode_to_numpy = _encode_ids_u32

    def token_offsets(self, text: str):
        if not text:
            return np.zeros((0, 2), dtype=np.int64)
        ids_arr = self._encode_ids_u32(text)
        n = int(ids_arr.shape[0])
        if n == 0:
            return np.zeros((0, 2), dtype=np.int64)
        cl = self.char_len_np[ids_arr]
        out = np.empty((n, 2), dtype=np.int64)
        if int(cl.min()) >= 0:
            np.cumsum(cl, dtype=np.int64, out=out[:, 1])
            out[0, 0] = 0
            if n > 1:
                out[1:, 0] = out[:-1, 1]
            return out
        pb = self.pb
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids_arr.tolist()):
            if not buf:
                c = int(cl[i])
                if c >= 0:
                    end = pos + c
                    out[i, 0] = pos
                    out[i, 1] = end
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            out[read:i + 1, 0] = pos
            out[read:i + 1, 1] = end
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            out[read:n, 0] = pos
            out[read:n, 1] = pos
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "system_bodies": self.system_bodies,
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
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies={k: int(v) for k, v in d.get("system_bodies", {}).items()},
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
    """Constructs escape-conjugate and canonical surface tables over `CopyTikTok`."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(tok.system_bodies.values()) | {tok.bos_id, tok.eos_id}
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
            if phi_train[tid_i] < 0 and 0 <= esc_nl_id < vocab_size and esc_nl_id not in specials_set and tid_i != esc_nl_id:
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
    candidates = list(extra_candidates)
    env_tok = os.environ.get("NANOTB_TOKENIZER")
    if env_tok:
        candidates.append(env_tok)
    candidates.extend(DEFAULT_TOKENIZER_PATHS)
    for p in candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find tokenizer.json in candidates: {candidates}")


# ==============================================================================
# Norms, Activations & Document Indexing (Inkling 2 Mini)
# ==============================================================================
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps)


def unweighted_rms_norm_f32(x: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps)


def l2_clip(x: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def scaled_l2_clip(x: torch.Tensor, scale: torch.Tensor, threshold: float) -> torch.Tensor:
    xf = x.float() * scale.float()
    norm = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return (xf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(x.dtype)


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return torch.tanh(x / cap) * cap


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.reshape(-1)).reshape(-1).to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL pure-NumPy causal document boundary builder bit-identical to `doc_boundaries`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return (
            np.zeros(1, dtype=np.int32),
            0,
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=bool),
        )
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = np.flatnonzero(s_flat)
    cu = np.empty(len(pos_starts) + 1, dtype=np.int32)
    cu[:-1] = pos_starts
    cu[-1] = N
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = np.cumsum(s_flat, dtype=np.int64) - 1
    pos_ids = np.arange(N, dtype=np.int64) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    doc_end = cu_seqlens[seg + 1]
    doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


# ==============================================================================
# Causal Short Convolutions (`static_sconv`, `canon_d_sconv`, `dynamic_sconv`, `hydra_msconv`)
# ==============================================================================
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    return _STATIC_SCONV_MOD.static_sconv(x, w3, same1, same2, same3)


def canon_d_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    return _STATIC_SCONV_MOD.canon_d_sconv(x, w3, same1, same2, same3)


def _hydra_msconv_ref(x: torch.Tensor, w24: torch.Tensor, gates3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)
    xf = x.float()
    wf = w24.reshape(24, C).float()
    gf = torch.sigmoid(gates3.reshape(3, C).float())
    idx = torch.arange(N, device=x.device, dtype=torch.int64)
    ds = doc_start.to(torch.int64)
    acc4 = xf + xf * wf[0]
    acc8 = xf + xf * wf[4]
    acc12 = xf + xf * wf[12]
    for k in range(1, 12):
        if N > k:
            same_k = (idx[:-k] >= ds[k:]).float().unsqueeze(-1)
            xk = torch.cat([torch.zeros((k, C), dtype=torch.float32, device=x.device), xf[:-k] * same_k], dim=0)
            if k < 4:
                acc4 = acc4 + xk * wf[k]
            if k < 8:
                acc8 = acc8 + xk * wf[4 + k]
            acc12 = acc12 + xk * wf[12 + k]
    y = (2.0 / 3.0) * (
        gf[0] * (acc4 * (1.0 / math.sqrt(5.0)))
        + gf[1] * (acc8 * (1.0 / 3.0))
        + gf[2] * (acc12 * (1.0 / math.sqrt(13.0)))
    )
    return y.to(x.dtype).contiguous()


def hydra_msconv(x: torch.Tensor, w24: torch.Tensor, gates3: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and _triton_hydra_msconv is not None and x.is_cuda:
        return _triton_hydra_msconv(x, w24, gates3, doc_start)
    return _hydra_msconv_ref(x, w24, gates3, doc_start)


def _dynamic_sconv_ref(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    act_dt = torch.bfloat16 if x.is_cuda else torch.float32
    dyn_w = F.linear(dyn_in.to(act_dt), w_proj.to(act_dt)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    if x.is_cuda:
        return _SCONV_MOD.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
    return _dynamic_sconv_ref(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)


# ==============================================================================
# Reference CPU Attention + Orthonormal DCT-II Split-Band FlashAttention-3
# ==============================================================================
def inkling_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    use_fourier: bool = False,
    near_win: int = 64,
    nfreq: int = 32,
):
    """Exact FP32 document-isolated reference (with exact DCT-II projection when `use_fourier=True`)."""
    N, H, hd = q.shape
    if N == 0:
        return torch.empty(q.shape, dtype=q.dtype, device=q.device)
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    w_eff = _projected_rel_proj(rel_proj_w.float(), near_win, nfreq) if use_fourier else rel_proj_w.float()
    rel_logits_all = F.linear(rel_states.float(), w_eff)
    qs_all = q.float()
    ks_all = k.float().repeat_interleave(rep, dim=1)
    vs_all = v.float().repeat_interleave(rep, dim=1)
    sinks_f = sinks.float()
    cu_list = cu_seqlens.tolist()
    outs = []
    for d_i in range(len(cu_list) - 1):
        s, e = int(cu_list[d_i]), int(cu_list[d_i + 1])
        L = e - s
        if L <= 0:
            continue
        qs = qs_all[s:e]
        ks = ks_all[s:e]
        vs = vs_all[s:e]
        idx = torch.arange(L, device=q.device)
        dist = idx[:, None] - idx[None, :]
        scores = torch.matmul(qs.permute(1, 0, 2), ks.permute(1, 2, 0)) * scale
        rl = rel_logits_all[s:e].permute(1, 0, 2)
        gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, L, L)
        pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
        scores = scores + pos_bias
        invalid = dist < 0
        if is_sliding:
            invalid = invalid | (dist >= window)
        scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
        s_col = sinks_f[s:e].transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        out_d = torch.matmul(probs, vs.permute(1, 0, 2)).permute(1, 0, 2)
        outs.append(out_d)
    return torch.cat(outs, dim=0).to(q.dtype)


def dispatch_cuda_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    use_fourier: bool = True,
    near_win: int = 64,
    nfreq: int = 32,
    use_split_band: bool = True,
):
    if use_fourier and inkling_attn_fourier is not None and rel_ext > near_win and near_win in (64, 128):
        return inkling_attn_fourier(
            q, k, v, rel_states, rel_proj_w, sinks,
            doc_start, doc_end, is_sliding, window, rel_ext,
            near_win=near_win, nfreq=nfreq,
        )
    if use_split_band and inkling_split_band_attn is not None:
        return inkling_split_band_attn(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )
    return inkling_attn_ref(
        q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens,
        is_sliding, window, rel_ext, use_fourier=use_fourier, near_win=near_win, nfreq=nfreq,
    )


# ==============================================================================
# Block Attention Residuals, Cross-Pass Message Gates & Inkling2Mini Trunk
# ==============================================================================
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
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
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def _block_attn_res_dispatch(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    if _HAS_TRITON and _triton_block_attn_res is not None and partial.is_cuda:
        return _triton_block_attn_res(normed_blocks, partial, query, eps)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    act_dt = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(act_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(act_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(act_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_dispatch
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    def __init__(self, hidden: int, gate_rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Linear(2 * hidden, gate_rank, bias=False)
        self.forget_gate_proj = nn.Linear(gate_rank, hidden, bias=False)
        self.message_gate_proj = nn.Linear(gate_rank, hidden, bias=False)

    def forward(self, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        return _MSG_GATE(
            h, m, self.down_proj.weight, self.forget_gate_proj.weight, self.message_gate_proj.weight, self.eps
        )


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
    x0_act=None,
    w_ve=None,
    ve_gate=None,
):
    N = q_in.shape[0]
    act_dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(act_dt)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(act_dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(act_dt))
    if w_ve is not None and ve_gate is not None and x0_act is not None:
        ve_raw = F.linear(x0_act.to(act_dt), w_ve.to(act_dt))
        sig = torch.sigmoid(ve_gate.float())
        v_raw = (
            (2.0 * (1.0 - sig)) * v_raw.view(N, KV, hd).float()
            + (2.0 * sig) * ve_raw.view(N, KV, hd).float()
        ).to(act_dt).reshape(N, KV * hd)
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(act_dt)

    sinks = F.linear(q_in, wsink.to(act_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(act_dt)).view(N, H, d_rel)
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
    x0_act=None,
    w_ve=None,
    ve_gate=None,
):
    N = q_in.shape[0]
    act_dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(act_dt)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(act_dt)

    k_raw = F.linear(k_in, wk.to(act_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(act_dt))
    if w_ve is not None and ve_gate is not None and x0_act is not None:
        ve_raw = F.linear(x0_act.to(act_dt), w_ve.to(act_dt))
        sig = torch.sigmoid(ve_gate.float())
        v_raw = (
            (2.0 * (1.0 - sig)) * v_raw.view(N, KV, hd).float()
            + (2.0 * sig) * ve_raw.view(N, KV, hd).float()
        ).to(act_dt).reshape(N, KV * hd)
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(act_dt)

    sinks = F.linear(q_in, wsink.to(act_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(act_dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(act_dt)
    return q, k, v, rel_states, sinks


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    pa_scale=None,
):
    N = q_in.shape[0]
    act_dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(act_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(act_dt)
    proj = F.linear(gated, wo.to(act_dt))
    out_f32 = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    if pa_scale is not None:
        out_f32 = out_f32 * pa_scale.float()
    return out_f32


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor,
    ln_w: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    eps: float,
    act_dt: torch.dtype,
    x0_act=None,
    x0_gate=None,
    canon_d_gate=None,
    canon_d_up=None,
    pm_scale=None,
):
    if x0_act is not None and x0_gate is not None:
        mlp_in_f32 = mlp_in_f32 + x0_gate.float() * x0_act.float()
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    gate = F.linear(h, wg.to(act_dt))
    up = F.linear(h, wu.to(act_dt))
    if canon_d_gate is not None and canon_d_up is not None:
        gate = canon_d_sconv(gate, canon_d_gate, same1, same2, same3)
        up = canon_d_sconv(up, canon_d_up, same1, same2, same3)
    gf = gate.float()
    uf = up.float()
    act = (softcap(gf, gate_cap) * torch.sigmoid(gf) * softcap(uf, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    out_f32 = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    if pm_scale is not None:
        out_f32 = out_f32 * pm_scale.float()
    return out_f32


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        swa_period = int(c.get("swa_period", 6))
        full_off = int(c.get("full_attn_offset", swa_period - 1)) % swa_period
        block_sz = int(c["n_layers_per_attn_res_block"])

        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx % swa_period) != full_off)
        self.in_loop_range = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_loop_layer = (int(c.get("loop_num_passes", 1)) > 1) and self.in_loop_range
        self.is_block_boundary = (layer_idx % block_sz == 0)
        self.ar_reset_boundary = bool(c.get("ar_reset_boundary", False))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.use_fourier_attn = bool(c.get("use_fourier_attn", True))
        self.fourier_rel_near = int(c.get("fourier_rel_near", 64))
        self.fourier_rel_freqs = int(c.get("fourier_rel_freqs", 32))
        self.use_split_band = bool(c.get("use_split_band", True))

        has_l0_ar = bool(c.get("use_hydra_msconv", False))
        if layer_idx > 0 or has_l0_ar:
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

        lexmix_mode = str(c.get("lexmix_mode", "none"))
        if lexmix_mode == "pair8":
            use_ve = (layer_idx % block_sz) >= max(1, block_sz // 2)
        elif lexmix_mode == "all":
            use_ve = True
        else:
            use_ve = False
        if use_ve:
            self.lexmix_v_proj = nn.Linear(D, KV * hd, bias=False)
            self.lexmix_gate_v = nn.Parameter(torch.full((1, KV, 1), float(c.get("lexmix_gate_init", -1.5))))
        else:
            self.lexmix_v_proj = None
            self.register_parameter("lexmix_gate_v", None)

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)
        self.sink_proj = nn.Linear(D, H, bias=False)
        self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
        self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
        self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if bool(c.get("use_canon_d", False)):
            self.canon_d_gate = nn.Parameter(torch.zeros(sconv, 1, I))
            self.canon_d_up = nn.Parameter(torch.zeros(sconv, 1, I))
        else:
            self.register_parameter("canon_d_gate", None)
            self.register_parameter("canon_d_up", None)

        if bool(c.get("sublayer_scale", True)):
            self.pa_scale = nn.Parameter(torch.full((D,), float(c.get("attn_scale_init", 1.0))))
            self.pm_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_scale_init", 1.0))))
        else:
            self.register_parameter("pa_scale", None)
            self.register_parameter("pm_scale", None)

        if self.is_loop_layer:
            gr = c.get("loop_gate_rank", c.get("message_gate_rank", 32))
            self.q_msg_gate = MessageGate(D, gr, self.eps)
            self.k_msg_gate = MessageGate(D, gr, self.eps)
            self.v_msg_gate = MessageGate(D, gr, self.eps)
            self.mlp_msg_gate = MessageGate(D, gr, self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list,
        messages,
        meta,
        pass_idx: int = 0,
        x0_act=None,
        x0_gate=None,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        ar_q = self.attn_res_query if len(normed_blocks) > 0 else None
        w_ve = self.lexmix_v_proj.weight if self.lexmix_v_proj is not None else None
        ve_g = self.lexmix_gate_v

        if self.is_sliding:
            h_in = hidden_states if ar_q is None else _BLOCK_AR(normed_blocks, hidden_states, ar_q, self.eps)
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, _ = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _SLIDE_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv,
                self.v_proj.weight, self.v_sconv,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                x0_act, w_ve, ve_g,
            )
        else:
            if ar_q is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, ar_q, self.eps)
            if messages is not None:
                qm, km, vm, _ = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                x0_act, w_ve, ve_g,
            )

        if _HAS_TRITON and q.is_cuda:
            attn_out = dispatch_cuda_attn(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                use_fourier=self.use_fourier_attn,
                near_win=self.fourier_rel_near,
                nfreq=self.fourier_rel_freqs,
                use_split_band=self.use_split_band,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
                use_fourier=self.use_fourier_attn,
                near_win=self.fourier_rel_near,
                nfreq=self.fourier_rel_freqs,
            )

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3, self.pa_scale,
        )

        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            if self.ar_reset_boundary:
                mlp_blocks = [*normed_blocks, normed_br]
                residual = a_f32
            else:
                mlp_blocks = normed_blocks
                residual = block_residual.float() + a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if len(mlp_blocks) > 0:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        else:
            m_in = unweighted_rms_norm_f32(residual, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            dtype, x0_act, x0_gate, self.canon_d_gate, self.canon_d_up, self.pm_scale,
        )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG, surface_rows=None):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        sconv = self.c["sconv_kernel_size"]
        num_loop = max(0, self.c["loop_end"] - self.c["loop_start"])

        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))

        self.use_smear = bool(self.c.get("use_smear", True))
        self.smear_max = float(self.c.get("smear_max", 0.20))
        if self.use_smear:
            self.smear_proj = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.full((1,), float(self.c.get("smear_bias_init", -2.0))))
        else:
            self.register_parameter("smear_proj", None)
            self.register_parameter("smear_bias", None)

        if bool(self.c.get("use_canon_emb", True)):
            self.canon_emb = nn.Parameter(torch.zeros(sconv, 1, D))
        else:
            self.register_parameter("canon_emb", None)

        if bool(self.c.get("use_hydra_msconv", True)):
            self.hydra_w24 = nn.Parameter(torch.zeros(24, 1, D))
            self.hydra_gates = nn.Parameter(torch.full((3, 1, D), float(self.c.get("hydra_gate_init", -1.5))))
        else:
            self.register_parameter("hydra_w24", None)
            self.register_parameter("hydra_gates", None)

        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if int(self.c["loop_num_passes"]) > 1 and num_loop > 0:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=bool(self.c.get("head_bias", True)))
        self.register_buffer("head_prior", None, persistent=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

        if surface_rows is not None and bool(self.c.get("use_dualsurf", False)):
            sr = surface_rows.long().contiguous()
            self.register_buffer("surface_rows", sr, persistent=False)
            self.register_buffer("head_surface_rows", sr.clone(), persistent=False)
        else:
            self.surface_rows = None
            self.head_surface_rows = None

        total_visits = (
            self.c["layers"]
            if int(self.c["loop_num_passes"]) == 1
            else (self.c["loop_start"] + num_loop * self.c["loop_num_passes"] + (self.c["layers"] - self.c["loop_end"]))
        )
        if bool(self.c.get("x0_mlp_anchor", True)):
            init_g = float(self.c.get("x0_mlp_init", 0.08))
            self.x0_mlp_gates = nn.Parameter(torch.full((total_visits,), init_g, dtype=torch.float32))
        else:
            self.register_parameter("x0_mlp_gates", None)

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    def set_head_prior(self, prior: torch.Tensor | None):
        if prior is None:
            self.head_prior = None
        else:
            self.head_prior = prior.detach().to(device=self.lm_head.weight.device, dtype=torch.float32).contiguous()

    def effective_bias(self) -> torch.Tensor | None:
        b = self.lm_head.bias
        p = self.head_prior
        if b is None and p is None:
            return None
        if b is None:
            return p
        if p is None or p.numel() == 0:
            return b
        return b + p.to(device=b.device, dtype=b.dtype)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        o_init_mult = float(self.c.get("o_init_mult", 1.0))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))
        if self.lm_head.bias is not None:
            self.lm_head.bias.zero_()
        if self.surface_rows is not None:
            LEX.zero_non_owner_(self.embed.weight, self.surface_rows)
        if self.head_surface_rows is not None:
            LEX.zero_non_owner_(self.lm_head.weight, self.head_surface_rows)

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.smear_proj is not None:
            self.smear_proj.zero_()
            self.smear_bias.fill_(float(self.c.get("smear_bias_init", -2.0)))
        if self.canon_emb is not None:
            self.canon_emb.zero_()
        if self.hydra_w24 is not None:
            self.hydra_w24.copy_(tn(self.hydra_w24.shape) * sconv_std)
            self.hydra_gates.fill_(float(self.c.get("hydra_gate_init", -1.5)))
        if self.message_queries is not None:
            self.message_queries.zero_()
        if self.x0_mlp_gates is not None:
            self.x0_mlp_gates.fill_(float(self.c.get("x0_mlp_init", 0.08)))

        lexmix_init = float(self.c.get("lexmix_gate_init", -1.5))
        a_sc_init = float(self.c.get("attn_scale_init", 1.0))
        m_sc_init = float(self.c.get("mlp_scale_init", 1.0))

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if o_init_mult != 1.0:
                blk.o_proj.weight.mul_(o_init_mult)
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
            if blk.lexmix_gate_v is not None:
                blk.lexmix_gate_v.fill_(lexmix_init)
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.rel_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.canon_d_gate is not None:
                blk.canon_d_gate.zero_()
                blk.canon_d_up.zero_()
            if blk.pa_scale is not None:
                blk.pa_scale.fill_(a_sc_init)
                blk.pm_scale.fill_(m_sc_init)

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel() + (self.lm_head.bias.numel() if self.lm_head.bias is not None else 0)
        non_emb = total - emb - head
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_tok = ids.numel()
        act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if _HAS_TRITON and ids.is_cuda and n_tok > 0:
            doc_start._sr48_pack = {}
            doc_start._fourier_pack = {}
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        if self.surface_rows is not None:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)

        h0 = rms_norm_f32(x_emb, self.embed_norm, eps)
        if self.use_smear and self.smear_proj is not None:
            g_sm = self.smear_max * torch.sigmoid(
                F.linear(h0, self.smear_proj.float().unsqueeze(0), self.smear_bias.float())
            )
            if n_tok > 1:
                prev_h = F.pad(h0[:-1] * same1, (0, 0, 1, 0))
            else:
                prev_h = torch.zeros_like(h0)
            h0 = (1.0 - g_sm) * h0 + g_sm * prev_h
        if self.canon_emb is not None:
            h0 = canon_d_sconv(h0.to(act_dt), self.canon_emb, same1, same2, same3).float()

        hidden_states = h0.to(act_dt)
        x0_act = hidden_states
        normed_blocks: list = []
        if self.hydra_w24 is not None and self.hydra_gates is not None:
            h_hydra = hydra_msconv(hidden_states, self.hydra_w24, self.hydra_gates, doc_start)
            src0 = unweighted_rms_norm_f32(hidden_states.float() + h_hydra.float(), eps).to(act_dt)
            normed_blocks.append(src0)

        unckpt_max = int(self.c.get("unckpt_max_toks", 32768))
        use_ckpt_all = torch.is_grad_enabled() and (n_tok > unckpt_max)

        if n_passes == 1:
            for li, blk in enumerate(self.layers):
                x0_gate = self.x0_mlp_gates[li] if self.x0_mlp_gates is not None else None
                if use_ckpt_all:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, 0, x0_act, x0_gate, use_reentrant=False
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, x0_act, x0_gate)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
        else:
            loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
            use_ckpt = torch.is_grad_enabled() and (bool(self.c.get("checkpoint_loop", True)) or use_ckpt_all)
            visit_idx = 0
            for blk in self.layers[:loop_start]:
                x0_gate = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
                visit_idx += 1
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, x0_act, x0_gate)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
            pre_loop_hidden = hidden_states
            pre_loop_blocks = list(normed_blocks)
            num_pre_loop_blocks = len(pre_loop_blocks)
            for blk in self.layers[loop_start:loop_end]:
                x0_gate = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
                visit_idx += 1
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, None, meta, 0, x0_act, x0_gate, use_reentrant=False
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, x0_act, x0_gate)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
            for pass_idx in range(1, n_passes):
                just_finished_core = normed_blocks[num_pre_loop_blocks + 1:]
                all_msgs = message_attn_res_all(just_finished_core, hidden_states, self.message_queries, eps)
                hidden_states = pre_loop_hidden
                normed_blocks = list(pre_loop_blocks)
                for li, blk in enumerate(self.layers[loop_start:loop_end]):
                    x0_gate = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
                    visit_idx += 1
                    msgs = all_msgs[li]
                    if use_ckpt:
                        new_h, nbr = grad_ckpt(
                            blk, hidden_states, normed_blocks, msgs, meta, pass_idx, x0_act, x0_gate, use_reentrant=False
                        )
                    else:
                        new_h, nbr = blk(hidden_states, normed_blocks, msgs, meta, pass_idx, x0_act, x0_gate)
                    if nbr is not None:
                        normed_blocks = [*normed_blocks, nbr]
                    hidden_states = new_h
            for blk in self.layers[loop_end:]:
                x0_gate = self.x0_mlp_gates[visit_idx] if self.x0_mlp_gates is not None else None
                visit_idx += 1
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0, x0_act, x0_gate)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        final_in = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return rms_norm_f32(final_in, self.norm, eps).to(out_dt)

    def forward(self, ids: torch.Tensor):
        B, T = ids.shape
        eos_id = int(self.c.get("eos_id", EOS_ID))
        cu, max_len = doc_boundaries(ids, eos_id)
        h = self.hidden(ids.reshape(-1), cu, max_len).view(B, T, -1)
        w_head = (
            LEX.compose_vocab(self.lm_head.weight, self.head_surface_rows)
            if self.head_surface_rows is not None
            else self.lm_head.weight
        )
        b_eff = self.effective_bias()
        b_cast = b_eff.to(h.dtype) if b_eff is not None else None
        return F.linear(h, w_head.to(h.dtype), b_cast).float()


Model = Inkling2Mini


# ==============================================================================
# Spec 8.2 Pure Static Causal LM Wrapper & Checkpoint Loader (`test_time_adaptation = False`)
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    test_time_adaptation = False

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_bf16 = None
        self._bias_bf16 = None
        if self.device.type == "cuda" and model.head_surface_rows is None:
            if model.lm_head.weight.dtype == torch.bfloat16:
                self._head_bf16 = model.lm_head.weight
            else:
                self._head_bf16 = model.lm_head.weight.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()
            b_eff = model.effective_bias()
            if b_eff is not None:
                self._bias_bf16 = b_eff.detach().to(device=self.device, dtype=torch.bfloat16).contiguous()

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        h = self.model.hidden(ids.reshape(-1), cu, mx, num_passes=self.num_passes)
        if self.model.head_surface_rows is not None:
            W = LEX.compose_vocab(self.model.lm_head.weight, self.model.head_surface_rows).to(h.dtype)
            b_eff = self.model.effective_bias()
            b = b_eff.to(h.dtype) if b_eff is not None else None
        elif self._head_bf16 is not None and h.dtype == torch.bfloat16:
            W = self._head_bf16
            b = self._bias_bf16
        else:
            W = self.model.lm_head.weight.to(h.dtype)
            b_eff = self.model.effective_bias()
            b = b_eff.to(h.dtype) if b_eff is not None else None
        return F.linear(h, W, b).view(B, T, -1)


# Exclude FP32 `.rel_proj.weight` (`sr-63@c577e13d`) and `lm_head.bias` from BF16 score-time precast
_CUDA_BF16_LINEAR_SUFFIXES = (
    ".q_proj.weight",
    ".k_proj.weight",
    ".v_proj.weight",
    ".lexmix_v_proj.weight",
    ".k_sconv_proj.weight",
    ".v_sconv_proj.weight",
    ".sink_proj.weight",
    ".rel_linear.weight",
    ".o_gate_proj.weight",
    ".o_proj.weight",
    ".gate_proj.weight",
    ".up_proj.weight",
    ".down_proj.weight",
)


def _is_bf16_precast_key(k: str) -> bool:
    return k == "lm_head.weight" or k.endswith(_CUDA_BF16_LINEAR_SUFFIXES)


def load(out_dir: str, device, num_passes=None):
    dev = torch.device(device)
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer

        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    mcfg = dict(cfg["model"])
    model_pt = os.path.join(out_dir, "model.pt")
    if not bool(mcfg.get("use_dualsurf", False)):
        with torch.device("meta"):
            model = Inkling2Mini(mcfg)
        sd = torch.load(model_pt, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        if dev.type == "cuda":
            sd = {
                k: (
                    v.to(
                        device=dev,
                        dtype=torch.bfloat16 if _is_bf16_precast_key(k) else v.dtype,
                        non_blocking=True,
                    ).contiguous()
                    if torch.is_tensor(v)
                    else v
                )
                for k, v in sd.items()
            }
        model.load_state_dict(sd, strict=True, assign=True)
        if dev.type != "cuda":
            model.to(dev)
    else:
        _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, int(mcfg.get("vocab", 32768)))
        specials = (
            (*tok.special_tokens.values(), *tok.system_bodies.values(), tok.bos_id, tok.eos_id)
            if isinstance(tok, CopyTikTok)
            else (BOS_ID, EOS_ID)
        )
        srows = LEX.surface_rows(tok.pb, canon_lut, specials=specials) if isinstance(tok, CopyTikTok) else None
        model = Inkling2Mini(mcfg, surface_rows=srows).to(dev)
        sd = torch.load(model_pt, map_location=dev, weights_only=True)
        if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
            sd = sd["model"]
        model.load_state_dict(sd, strict=True)
    model.eval()
    return _M(model, tok, dev, int(mcfg["seq_len"]), num_passes=num_passes)
