"""Unlooped 16L (`3:1` Hybrid, `4` Full-32K, `D=1024`, `2:1` GQA `H=16, KV=8`) Inkling 2 Mini + `FA3SinkAttn` + `SublayerScale` + `AsymPreBias` Softcap + `Hydra-Src0` + `x0_ve` + `AtomBridge` + `MSAR-12` + `Canon-D` + `<tool_args>` `lse=0` Prior.

Group A (`sr-15/exp11-a60m-inkling2-16l-fa3carrier-kv8-subscale-asymsc-hydrasrc0-ve-prop`):
  Scaled 1-pass Inkling 2 Mini (`/opt/start/arch/inkling_2_mini`, Apache-2.0) integrated with 4-seed unseen-repo CRN winners (`R3 + R4 + R5 + R6 + R6C`):
    1. Native SM90 `FA3SinkAttn` (`fa3_carrier`, single Hopper `_flash_attn_forward` at `HD=64`) at `16L x 1024D x 3072, H=16, KV=8` (`2:1` GQA, `0.0%` 8-GPU ZeRO-1 MuonH bucket padding, `<= 1.3x` plain-TF step time target) + `SublayerScale(2.0, 0.5)` (`-0.01455` BPB `4/4` seeds in `R6C_1`, `-0.00164` BPB in `nanotb/426`).
    2. `<eos>`-isolated `Carrier-RoPE` on `[0:32]` SWA-1024 / `NoPE` on Full-32K, `x0_ve` (`-0.01350` BPB, `4/4` seeds), `(2,3)`-gram `AtomBridge` induction prior, `{2, 3}`-gram `HydraLexicalMemory` Depth Source 0 (`-0.01620` BPB, `4/4` seeds), Boundary `MSAR-12` (`-0.01944` BPB, `4/4` seeds), and `Canon-D@3.0x` (`-0.01310` + `-0.00495` BPB, `4/4` seeds).
    3. Static `<tool_args>` `lse=0` Laplace log-marginal `head_bias` + fused `asym_prebias` logit softcap (`23 * sigmoid((u + 5) / 7.5) - sc0` on `u = z + head_bias`; `-0.04664` raw / `-0.01576` cal `4/4` seeds in `R6_4b`, `-0.02077` cal `4/4` seeds on top of `prop_exact` in `R6C_4`) + scalar `head_out_scale` (`inv_tau`).
"""
import base64
import json
import math
import os
import re
import sys
import tempfile

# Per-process /tmp JIT + TMPDIR isolation before importing torch/triton (Cause N2 & N3 scorer /tmp EPERM guard)
if not os.environ.get("_NANOTB_JIT_INIT"):
    _rk = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    _jr = f"/tmp/nanotb_jit_{os.getpid()}_r{_rk}"
    for _sd in ("tmp", "triton", "inductor", "torch_ext"):
        try:
            os.makedirs(f"{_jr}/{_sd}", mode=0o755, exist_ok=True)
        except OSError:
            pass
    os.environ["TMPDIR"] = f"{_jr}/tmp"
    tempfile.tempdir = f"{_jr}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_jr}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jr}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jr}/torch_ext"
    os.environ["_NANOTB_JIT_INIT"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import lexical as LEX

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001

# IsoHomoCopyTikTok regex (`cat -n` gutter absorption + RFC-8259 JSON escape isolation)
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
)

CONFIG = dict(
    arch="inkling_2_mini",
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    eot_id=-1,
    hidden=1024,
    inter=3072,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,     # 2 * sqrt(head_dim=64)
    rel_l2_clip_threshold=8.0,     # 2 * sqrt(d_rel=16)
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    full_attn_every=6,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    emb_drop=0.0,
    use_head_bias=False,
    indep_head_init=True,
    use_smear=False,
    use_boundary_msar=True,
    msar_init_mode="mono05",
    use_canon_d=True,
    mlp_down_radius_scale=1.0,
    attn_o_radius_scale=1.0,
    use_sublayer_scale=False,
    attn_scale_init=2.0,
    mlp_scale_init=0.5,
    use_xsa_full=False,
    logit_softcap_mode="none",
)

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"


# ==============================================================================
# Custom Lossless BPE Tokenizer (CopyTikTok) & Transducer Conjugate Tables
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
        self.system_bodies = dict(system_bodies or {})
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
                s = b.decode("utf-8")
                ps[idx] = s
                char_len[idx] = len(s)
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

    def decode(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        ps = self.ps
        if n == 1:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                return s0
        elif n == 2:
            s0 = ps[int(ids[0])]
            if s0 is not None:
                s1 = ps[int(ids[1])]
                if s1 is not None:
                    return s0 + s1
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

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
            system_bodies={k: int(v) for k, v in (d.get("system_bodies") or {}).items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


CustomTikTok = CopyTikTok
ISO_HOMO_BPE_PAT = ISO_HOMO_COPY_BPE_PAT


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

    specials_set = set(tok.special_tokens.values())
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
# Norms, Activations & Document Indexing (Faithful Owner 7-Tuple Meta)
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


_ASYM_SC_ZERO = 23.0 / (1.0 + math.exp(-5.0 / 7.5))


def apply_logit_head(raw_logits: torch.Tensor, head_bias=None, mode: str = "none", out_scale=None) -> torch.Tensor:
    """Apply optional logit softcap + `head_bias` + scalar post-softcap `out_scale` (`inv_tau`)."""
    z = raw_logits.float()
    if mode == "asym_prebias":
        if head_bias is not None:
            z = z + head_bias.float()
        z = 23.0 * torch.sigmoid((z + 5.0) * (1.0 / 7.5)) - _ASYM_SC_ZERO
    elif mode == "asym_postbias":
        z = 23.0 * torch.sigmoid((z + 5.0) * (1.0 / 7.5)) - _ASYM_SC_ZERO
        if head_bias is not None:
            z = z + head_bias.float()
    elif mode == "tanh30_postbias":
        z = 30.0 * torch.tanh(z * (1.0 / 30.0))
        if head_bias is not None:
            z = z + head_bias.float()
    elif head_bias is not None:
        z = z + head_bias.float()
    if out_scale is not None:
        sc = float(out_scale.item()) if torch.is_tensor(out_scale) else float(out_scale)
        if sc != 1.0:
            z = z * sc
    return z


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
# Causal Short Convolutions (k = 4, <eos>-isolated; patched by Group D kernels)
# ==============================================================================
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y1 = F.pad(xf[:-1] * same1, (0, 0, 1, 0))
        y = y + y1 * wf[1]
    if xf.shape[0] > 2:
        y2 = F.pad(xf[:-2] * same2, (0, 0, 2, 0))
        y = y + y2 * wf[2]
    if xf.shape[0] > 3:
        y3 = F.pad(xf[:-3] * same3, (0, 0, 3, 0))
        y = y + y3 * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def unit_sconv(x: torch.Tensor, w4: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """Unit-gain zero-init 4-tap causal depthwise conv `x + conv4(x)` (`NextTransformer` `Canon-D`), <eos>-isolated."""
    xf = x.float()
    wf = w4.squeeze(1).float()
    y = xf + xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return y.to(x.dtype)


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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    in_dt = torch.bfloat16 if x.is_cuda else x.dtype
    dyn_w = F.linear(dyn_in.to(in_dt), w_proj.to(in_dt)).float().view(N, num_heads, 1, 4)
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


# ==============================================================================
# Triton & Reference Attention (Patched by `inkling_split_band_attn` on GPU)
# ==============================================================================
if _HAS_TRITON:
    @triton.jit
    def _inkling_attn_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, SINKS_ptr,
        DOC_START_ptr,
        OUT_ptr, LSE_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        H: tl.constexpr,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        s_ptrs = SINKS_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        m_i = tl.load(s_ptrs, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            if start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij

        lse = m_i + tl.log(l_i)
        out = acc / l_i[:, None]

        out_ptrs = OUT_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        lse_ptrs = LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h
        tl.store(out_ptrs, out.to(q.dtype), mask=mask_m[:, None])
        tl.store(lse_ptrs, lse, mask=mask_m)

    @triton.jit
    def _inkling_attn_bwd_dq_drel_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_START_ptr,
        DQ_ptr, DREL_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kv_h = pid_h // GQA_GROUPS

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N

        ds_m = tl.load(DOC_START_ptr + offs_m, mask=mask_m, other=N)
        if IS_SLIDING:
            row_min = tl.where(mask_m, tl.maximum(ds_m, offs_m - (WINDOW - 1)), N)
            kv_start_tok = tl.min(row_min, axis=0)
        else:
            kv_start_tok = tl.min(ds_m, axis=0)
        kv_end_tok = tl.minimum(N, (pid_m + 1) * BLOCK_M)
        n_block_start = (kv_start_tok // BLOCK_N) * BLOCK_N

        q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)

        lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + pid_h, mask=mask_m, other=0.0)
        dq_acc = tl.zeros([BLOCK_M, HD], dtype=tl.float32)

        q_min_idx = pid_m * BLOCK_M
        for start_n in range(n_block_start, kv_end_tok, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < kv_end_tok

            k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + kv_h * stride_kh + offs_d[None, :]
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)

            has_rel = start_n + BLOCK_N > q_min_idx - REL_EXTENT + 1
            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                qk = qk + rel_b

            p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta_m[:, None])

            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                dr_ptrs = DREL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                tl.store(dr_ptrs, ds, mask=in_rel)

            dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_ptrs = DQ_ptr + offs_m[:, None].to(tl.int64) * stride_qn + pid_h * stride_qh + offs_d[None, :]
        tl.store(dq_ptrs, (dq_acc * sm_scale).to(q.dtype), mask=mask_m[:, None])

    @triton.jit
    def _inkling_attn_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, REL_ptr, DO_ptr, LSE_ptr, DELTA_ptr,
        DOC_END_ptr,
        DK_ptr, DV_ptr,
        stride_qn, stride_qh,
        stride_kn, stride_kh,
        stride_rn, stride_rh,
        stride_sn,
        N,
        sm_scale,
        GQA_GROUPS: tl.constexpr,
        HD: tl.constexpr,
        REL_EXTENT: tl.constexpr,
        WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HD)
        mask_n = offs_n < N

        de_n = tl.load(DOC_END_ptr + offs_n, mask=mask_n, other=0)
        if IS_SLIDING:
            row_max = tl.where(mask_n, tl.minimum(de_n, offs_n + WINDOW), 0)
            q_end_tok = tl.max(row_max, axis=0)
        else:
            q_end_tok = tl.max(de_n, axis=0)
        q_end_tok = tl.minimum(N, q_end_tok)
        m_block_start = pid_n * BLOCK_N

        k_ptrs = K_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        v_ptrs = V_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        dk_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, HD], dtype=tl.float32)

        k_max_idx = (pid_n + 1) * BLOCK_N - 1
        for start_m in range(m_block_start, q_end_tok, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            mask_m = offs_m < q_end_tok
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            has_rel = start_m < k_max_idx + REL_EXTENT

            for g in tl.static_range(0, GQA_GROUPS):
                h = pid_kv * GQA_GROUPS + g
                q_ptrs = Q_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                do_ptrs = DO_ptr + offs_m[:, None].to(tl.int64) * stride_qn + h * stride_qh + offs_d[None, :]
                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                lse_m = tl.load(LSE_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)
                delta_m = tl.load(DELTA_ptr + offs_m.to(tl.int64) * stride_sn + h, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if has_rel:
                    in_rel = valid & (dist < REL_EXTENT)
                    d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                    r_ptrs = REL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + h * stride_rh + d_clamp
                    rel_b = tl.load(r_ptrs, mask=in_rel, other=0.0).to(tl.float32)
                    qk = qk + rel_b

                p = tl.where(valid, tl.exp(qk - lse_m[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta_m[:, None])

                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_ptrs = DK_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        dv_ptrs = DV_ptr + offs_n[:, None].to(tl.int64) * stride_kn + pid_kv * stride_kh + offs_d[None, :]
        tl.store(dk_ptrs, (dk_acc * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv_acc.to(v.dtype), mask=mask_n[:, None])


class _InklingTritonAttn(torch.autograd.Function):
    """Fused Triton attention with GQA, per-document bounds, sliding/full masking, relative position bias, and sinks."""

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()

        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        BLOCK_M, BLOCK_N = 64, 64
        grid = (triton.cdiv(N, BLOCK_M), H)
        _inkling_attn_fwd_kernel[grid](
            q, k, v, rel_logits, sinks_f,
            doc_start,
            out, lse,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            sinks_f.stride(0),
            N,
            sm_scale,
            H=H, GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        del rel_logits
        ctx.save_for_backward(q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end)
        ctx.is_sliding = is_sliding
        ctx.window = window
        ctx.rel_ext = rel_ext
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, rel_states, rel_proj_w, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        N, H, HD = q.shape
        KV = k.shape[1]
        gqa_groups = H // KV
        sm_scale = HD ** -0.5
        do = dout.to(q.dtype).contiguous()

        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(sinks_f.dtype)

        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()
        d_rel_logits = torch.zeros((N, H, ctx.rel_ext), dtype=torch.float32, device=q.device)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        BLOCK_M, BLOCK_N = 64, 64
        _inkling_attn_bwd_dq_drel_kernel[(triton.cdiv(N, BLOCK_M), H)](
            q, k, v, rel_logits, do, lse, delta,
            doc_start,
            dq, d_rel_logits,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BLOCK_N), KV)](
            q, k, v, rel_logits, do, lse, delta,
            doc_end,
            dk, dv,
            q.stride(0), q.stride(1),
            k.stride(0), k.stride(1),
            rel_logits.stride(0), rel_logits.stride(1),
            lse.stride(0),
            N,
            sm_scale,
            GQA_GROUPS=gqa_groups, HD=HD,
            REL_EXTENT=ctx.rel_ext, WINDOW=ctx.window, IS_SLIDING=ctx.is_sliding,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=2,
        )
        del rel_logits
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        d_rel_proj_w = torch.einsum("nhd,nhr->dr", d_rel_logits, rel_states.float()).to(rel_proj_w.dtype)
        del d_rel_logits
        return dq, dk, dv, d_rel_states, d_rel_proj_w, dsinks, None, None, None, None, None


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
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `modeling_inkling2_loop.eager_attention_forward`."""
    assert not q.is_cuda, "inkling_attn_ref is CPU-only; GPU requires FA3 or Triton (_HAS_TRITON)"
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    doc_start = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits_all.permute(1, 0, 2)
    gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gather_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < doc_start[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs).to(q.dtype)


# ==============================================================================
# Block Attention Residual & Cross-Pass Message Gate (`sr-55` in-place `out.add_`)
# ==============================================================================
def _block_attn_res_impl(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    """`Inkling2LoopBlockAttentionResidual` reference (overridden on GPU by `inkling_attnres.block_attn_res`)."""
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


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass (`sr-55` in-place accumulation)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)) if not torch.is_grad_enabled() else (
            out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
        )
    out_dt = torch.bfloat16 if prev_hidden.is_cuda else prev_hidden.dtype
    return out.to(out_dt).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    in_dt = torch.bfloat16 if h.is_cuda else h.dtype
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(in_dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(in_dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(in_dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


_BLOCK_AR = _block_attn_res_impl
_MSG_GATE = _msg_gate_fn


class MessageGate(nn.Module):
    """`Inkling2LoopMessageGate`: `(1 - tanh(W_forget(g))) * h + tanh(W_msg(g)) * m` with rank-`gate_rank` bottleneck."""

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


# ==============================================================================
# Block Pre/Post Sublayers & Looped Decoder
# ==============================================================================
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
    ve_l=None,
    ve_gw=None,
    ve_gb=None,
    atom_pack=None,
    atom_q_vp=None,
    atom_k_vp=None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(in_dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(in_dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = _mix_ve_v(v_conv, v_in, ve_l, ve_gw, ve_gb, eps, in_dt)

    sinks = F.linear(q_in, wsink.to(in_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(in_dt)).view(N, H, d_rel)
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
    ve_l=None,
    ve_gw=None,
    ve_gb=None,
    atom_pack=None,
    atom_q_vp=None,
    atom_k_vp=None,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(in_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(in_dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = _mix_ve_v(v_conv, v_in, ve_l, ve_gw, ve_gb, eps, in_dt)

    sinks = F.linear(q_in, wsink.to(in_dt)).float()
    rel_raw = F.linear(q_in, wrel.to(in_dt)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(in_dt)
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
    in_dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(in_dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(in_dt)
    proj = F.linear(gated, wo.to(in_dt))
    res = static_sconv(proj, pa_sconv_w, same1, same2, same3).float()
    return res * pa_scale.float() if pa_scale is not None else res


from inkling_packed_mlp_control import _GateUp, _GateUpCombined
from inkling_msar12 import unit_msar_12tap
from inkling_fa3_attn import fa3_sink_attn, get_doc_rope_cos_sin, apply_partial_rope_carrier


_HYDRA_MULTIPLIERS = (
    (1000003, 1000033, 1000037),
    (1000039, 1000081, 1000099),
    (1000117, 1000121, 1000133),
    (1000151, 1000159, 1000171),
    (1000183, 1000187, 1000193),
    (1000199, 1000211, 1000213),
    (1000231, 1000249, 1000253),
    (1000273, 1000289, 1000291),
)


def _primes_below(n: int, k: int) -> list:
    out = []
    cand = max(2, int(n) - 1)
    while len(out) < k and cand >= 2:
        is_p = True
        d = 2
        while d * d <= cand:
            if cand % d == 0:
                is_p = False
                break
            d += 1
        if is_p:
            out.append(cand)
        cand -= 1
    return out


def _hydra_mem_fn(
    ids: torch.Tensor,
    doc_start: torch.Tensor,
    tables: list,
    norm_w: torch.Tensor,
    proj_w: torch.Tensor,
    scale,
    orders: tuple,
    heads: int,
    sizes: tuple,
    pad_id: int,
    eps: float,
) -> torch.Tensor:
    N = ids.shape[0]
    act_dt = torch.bfloat16 if ids.is_cuda else torch.float32
    n_idx = torch.arange(N, device=ids.device, dtype=torch.int32)
    p1 = (n_idx - 1).clamp_min(0).long()
    p2 = (n_idx - 2).clamp_min(0).long()
    idx0 = ids.long()
    idx1 = torch.where((n_idx - 1) >= doc_start, idx0.index_select(0, p1), pad_id)
    idx2 = torch.where((n_idx - 2) >= doc_start, idx0.index_select(0, p2), pad_id)
    i1p = idx1 + 1
    i2p = idx2 + 1
    parts = []
    slot = 0
    for n_ord in orders:
        for _ in range(heads):
            m0, m1, m2 = _HYDRA_MULTIPLIERS[slot % len(_HYDRA_MULTIPLIERS)]
            code = idx0 * m0 + i1p * m1
            if n_ord >= 3:
                code = code + i2p * m2
            parts.append(F.embedding(torch.remainder(code, sizes[slot]), tables[slot]))
            slot += 1
    cat = torch.cat(parts, dim=-1)
    normed = rms_norm_f32(cat, norm_w, eps).to(act_dt)
    proj_out = F.linear(normed, proj_w.to(act_dt))
    if scale is None:
        return unweighted_rms_norm_f32(proj_out, eps).to(act_dt)
    return (proj_out.float() * scale.float()).to(act_dt)


def build_atom_pack(ve_l: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor) -> torch.Tensor:
    """Build `<eos>`-isolated `[5, N, KV, hd // 4]` unit-normalized `(a0, a_{t-1}, b0, b_{t-1}, b_{t-2})` induction pack."""
    N, KV, hd = ve_l.shape
    q4 = hd // 4
    a0 = F.normalize(ve_l[..., 2 * q4 : 3 * q4].float(), dim=-1, eps=1e-6)
    b0 = F.normalize(ve_l[..., 3 * q4 : 4 * q4].float(), dim=-1, eps=1e-6)
    if N > 1:
        s1 = same1.unsqueeze(-1)
        a_m1 = F.pad(a0[:-1] * s1, (0, 0, 0, 0, 1, 0))
        b_m1 = F.pad(b0[:-1] * s1, (0, 0, 0, 0, 1, 0))
    else:
        a_m1 = torch.zeros_like(a0)
        b_m1 = torch.zeros_like(b0)
    if N > 2:
        b_m2 = F.pad(b0[:-2] * same2.unsqueeze(-1), (0, 0, 0, 0, 2, 0))
    else:
        b_m2 = torch.zeros_like(b0)
    return torch.stack((a0, a_m1, b0, b_m1, b_m2), dim=0).to(ve_l.dtype)


def _apply_atom_bridge_qk(
    q_raw: torch.Tensor,
    k_conv: torch.Tensor,
    atom_pack,
    atom_q_vp,
    atom_k_vp,
    H: int,
    KV: int,
    hd: int,
):
    if atom_pack is None or atom_q_vp is None or atom_k_vp is None:
        return q_raw, k_conv
    N = q_raw.shape[0]
    G = H // KV
    q4 = hd // 4
    r0, r1, r2 = 2 * q4, 3 * q4, 4 * q4
    a0, a_m1, b0, b_m1, b_m2 = atom_pack.float().unbind(0)
    aq = atom_q_vp.float().view(1, KV, G, 3, 1)
    dq_a = (aq[..., 0, :] * a0.unsqueeze(2)).reshape(N, H, q4)
    dq_b = (aq[..., 1, :] * b_m1.unsqueeze(2) + aq[..., 2, :] * b0.unsqueeze(2)).reshape(N, H, q4)
    q_out = torch.cat(
        (
            q_raw[..., :r0],
            (q_raw[..., r0:r1].float() + dq_a).to(q_raw.dtype),
            (q_raw[..., r1:r2].float() + dq_b).to(q_raw.dtype),
        ),
        dim=-1,
    )
    ak = atom_k_vp.float().view(1, KV, 4, 1)
    dk_a = ak[..., 0, :] * a_m1 + ak[..., 1, :] * a0
    dk_b = ak[..., 2, :] * b_m2 + ak[..., 3, :] * b0
    k_out = torch.cat(
        (
            k_conv[..., :r0],
            (k_conv[..., r0:r1].float() + dk_a).to(k_conv.dtype),
            (k_conv[..., r1:r2].float() + dk_b).to(k_conv.dtype),
        ),
        dim=-1,
    )
    return q_out, k_out


def _mix_ve_v(v_conv: torch.Tensor, v_in: torch.Tensor, ve_l, ve_gw, ve_gb, eps: float, out_dt: torch.dtype):
    v_base = unweighted_rms_norm_f32(v_conv, eps)
    if ve_l is None or ve_gw is None or ve_gb is None:
        return v_base.to(out_dt)
    ve_h = unweighted_rms_norm_f32(ve_l, eps)
    g_logit = F.linear(v_in, ve_gw.squeeze(0).to(v_in.dtype)).float().unsqueeze(-1) + ve_gb.float()
    return unweighted_rms_norm_f32(v_base + torch.tanh(g_logit) * ve_h, eps).to(out_dt)


def _sliding_attn_pre_fa3(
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
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_carrier,
    ve_l,
    ve_gw,
    ve_gb,
    atom_pack,
    atom_q_vp,
    atom_k_vp,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(in_dt))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV, hd)
    q_clip = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)
    k_clip = l2_clip(k_conv, qk_clip)
    q, k = apply_partial_rope_carrier(q_clip, k_clip, cos, sin, k_carrier)

    v_raw = F.linear(v_in, wv.to(in_dt))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = _mix_ve_v(v_conv, v_in, ve_l, ve_gw, ve_gb, eps, in_dt)
    sinks = F.linear(q_in, wsink.to(in_dt)).float()
    return q, k, v, sinks


def _full_attn_pre_fa3(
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
    ve_l,
    ve_gw,
    ve_gb,
    atom_pack,
    atom_q_vp,
    atom_k_vp,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    qk_clip: float,
    eps: float,
):
    N = q_in.shape[0]
    in_dt = q_in.dtype
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(in_dt)).view(N, H, hd)
    k_raw = F.linear(k_in, wk.to(in_dt))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    q_raw, k_conv = _apply_atom_bridge_qk(q_raw, k_conv, atom_pack, atom_q_vp, atom_k_vp, H, KV, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(in_dt)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(in_dt))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = _mix_ve_v(v_conv, v_in, ve_l, ve_gw, ve_gb, eps, in_dt)
    sinks = F.linear(q_in, wsink.to(in_dt)).float()
    return q, k, v, sinks


def _mlp_and_sconv_prenormed(
    h: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    pm_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    canon_d_w=None,
    pm_scale=None,
):
    act_dt = h.dtype
    if canon_d_w is not None:
        gu = _GateUpCombined.apply(h, wg.to(act_dt), wu.to(act_dt))
        gu = unit_sconv(gu, canon_d_w, same1, same2, same3)
        I = wg.size(0)
        g, u = gu[:, :I], gu[:, I:]
    else:
        g, u = _GateUp.apply(h, wg.to(act_dt), wu.to(act_dt))
    gate, up = g.float(), u.float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(act_dt)
    out = F.linear(act, wd.to(act_dt))
    res = static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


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
    canon_d_w=None,
    pm_scale=None,
):
    act_dt = torch.bfloat16 if mlp_in_f32.is_cuda else mlp_in_f32.dtype
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(act_dt)
    return _mlp_and_sconv_prenormed(
        h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, canon_d_w, pm_scale
    )


def _block_ar_ln_fallback(normed_blocks, partial, query, ln_w, eps, out_dt):
    if query is None:
        return rms_norm_f32(partial, ln_w, eps).to(out_dt)
    h = _BLOCK_AR(normed_blocks, partial, query, eps)
    return rms_norm_f32(h, ln_w, eps).to(out_dt)


def _block_ar_ln3_fallback(normed_blocks, partial, query_3, q_ln, k_ln, v_ln, eps, out_dt):
    if query_3 is None:
        qh = kh = vh = partial
    else:
        qh, kh, vh = _BLOCK_AR(normed_blocks, partial, query_3, eps)
    return (
        rms_norm_f32(qh, q_ln, eps).to(out_dt),
        rms_norm_f32(kh, k_ln, eps).to(out_dt),
        rms_norm_f32(vh, v_ln, eps).to(out_dt),
    )


def _rms_norm_act_fallback(x, w, eps, out_dt):
    return rms_norm_f32(x, w, eps).to(out_dt)


def _unweighted_rms_act_fallback(x, eps, out_dt):
    return unweighted_rms_norm_f32(x, eps).to(out_dt)


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_SLIDE_PRE_FA3 = _sliding_attn_pre_fa3
_FULL_PRE_FA3 = _full_attn_pre_fa3
_HYDRA_MEM = _hydra_mem_fn
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MLP_POST_NORMED = _mlp_and_sconv_prenormed
_BLOCK_AR_LN = _block_ar_ln_fallback
_BLOCK_AR_LN3 = _block_ar_ln3_fallback
_RMS_NORM_ACT = _rms_norm_act_fallback
_UNWEIGHTED_RMS_ACT = _unweighted_rms_act_fallback

class _ModuleGlobalsProxy:
    """Attribute proxy over `globals()` so kernel `patch(M)` helpers work under scorer
    `importlib.util.spec_from_file_location` without touching `sys.modules`.
    """

    def __init__(self, g: dict):
        object.__setattr__(self, "_g", g)

    def __getattr__(self, name: str):
        g = object.__getattribute__(self, "_g")
        if name in g:
            return g[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, val):
        object.__getattribute__(self, "_g")[name] = val


_SELF_MOD = _ModuleGlobalsProxy(globals())

# Apply all Group D/A H100 exact-equivalence SM90 kernel patches before `compile_blocks()`
if _HAS_TRITON:
    import inkling_attnres_v2 as _inkling_attnres_v2
    import inkling_dyn_sconv as _inkling_dyn_sconv
    import inkling_static_sconv as _inkling_static_sconv
    import inkling_split_band_attn as _inkling_split_band_attn
    import inkling_ckpt as _inkling_ckpt

    _BLOCK_AR = _inkling_attnres_v2.block_attn_res
    _BLOCK_AR_LN = _inkling_attnres_v2.block_attn_res_rms_norm
    _BLOCK_AR_LN3 = _inkling_attnres_v2.block_attn_res_rms_norm_3way
    _RMS_NORM_ACT = _inkling_attnres_v2.rms_norm_bf16
    _UNWEIGHTED_RMS_ACT = _inkling_attnres_v2.unweighted_rms_norm_bf16
    message_attn_res_all = _inkling_attnres_v2.message_attn_res_all
    _inkling_dyn_sconv.patch(_SELF_MOD)
    _inkling_static_sconv.patch(_SELF_MOD)
    _inkling_split_band_attn.patch(_SELF_MOD)
    _inkling_ckpt.patch(_SELF_MOD)
else:
    _inkling_ckpt = None


def unpatch_split_ckpt():
    """Restores standard full-block loop checkpointing if `run_peak_gpu_preflight` needs extra VRAM margin."""
    if _inkling_ckpt is not None:
        _inkling_ckpt.unpatch(_SELF_MOD)


def compile_blocks(**kw):
    """Compile the fixed-shape dense projection/norm/short-conv/gate stages; FA3/Triton attention & AttnRes-v2 run directly."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_FA3, _FULL_PRE_FA3, _HYDRA_MEM, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _SLIDE_PRE_FA3 = torch.compile(_sliding_attn_pre_fa3, **kw)
    _FULL_PRE_FA3 = torch.compile(_full_attn_pre_fa3, **kw)
    _HYDRA_MEM = torch.compile(_hydra_mem_fn, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MLP_POST_NORMED = torch.compile(_mlp_and_sconv_prenormed, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def uncompile_blocks():
    """Restore eager pre/post/Hydra functions before eval/calibration or on Inductor fallback (`sr-63@c1423291` guard)."""
    global _SLIDE_PRE, _FULL_PRE, _SLIDE_PRE_FA3, _FULL_PRE_FA3, _HYDRA_MEM, _ATTN_POST, _MLP_POST, _MLP_POST_NORMED, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _SLIDE_PRE_FA3 = _sliding_attn_pre_fa3
    _FULL_PRE_FA3 = _full_attn_pre_fa3
    _HYDRA_MEM = _hydra_mem_fn
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MLP_POST_NORMED = _mlp_and_sconv_prenormed
    _MSG_GATE = _msg_gate_fn


class HydraLexicalMemory(nn.Module):
    """`<eos>`-isolated hashed `{2, 3}`-gram input memory (`NextTransformer Hydra`) as BlockAttnRes Depth Source 0."""

    def __init__(self, c: dict):
        super().__init__()
        D = int(c["hidden"])
        rows = max(64, int(c.get("hydra_rows", 8192)))
        hd = max(8, int(c.get("hydra_head_dim", 64)))
        heads = max(1, int(c.get("hydra_heads", 2)))
        self.orders = (2, 3)
        self.heads = heads
        n_tables = len(self.orders) * heads
        self.sizes = tuple(_primes_below(rows, n_tables))
        self.pad_id = int(c["vocab"])
        self.eps = float(c.get("eps", 1e-6))
        self.tables = nn.ModuleList([nn.Embedding(sz, hd) for sz in self.sizes])
        cat_dim = n_tables * hd
        self.norm = nn.Parameter(torch.ones(cat_dim))
        self.proj = nn.Linear(cat_dim, D, bias=False)
        self.source0 = bool(c.get("hydra_source0", True))
        if self.source0:
            self.register_parameter("scale", None)
        else:
            self.scale = nn.Parameter(torch.zeros(D))

    def forward(self, ids: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
        return _HYDRA_MEM(
            ids,
            doc_start,
            [t.weight for t in self.tables],
            self.norm,
            self.proj.weight,
            self.scale,
            self.orders,
            self.heads,
            self.sizes,
            self.pad_id,
            self.eps,
        )


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        full_every = max(1, int(c.get("full_attn_every", 6)))
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % full_every != 0)
        self.is_loop_layer = (int(c["loop_num_passes"]) > 1) and (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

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
        self.attn_mode = str(c.get("attn_mode", "rel_bias"))
        self.use_fa3 = self.attn_mode in ("fa3_p_rope", "fa3_carrier")
        if self.use_fa3:
            self.register_module("rel_linear", None)
            self.register_parameter("rel_scale", None)
            self.register_module("rel_proj", None)
            if self.is_sliding and self.attn_mode == "fa3_carrier":
                self.k_carrier = nn.Parameter(torch.zeros(KV, 1, hd // 2))
            else:
                self.register_parameter("k_carrier", None)
        else:
            self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
            self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
            self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)
            self.register_parameter("k_carrier", None)

        self.use_x0_ve = bool(c.get("use_x0_ve", False))
        if self.use_x0_ve:
            self.w_ve = nn.Linear(D, KV * hd, bias=False)
            self.ve_gate_w = nn.Parameter(torch.zeros(1, KV, D))
            self.ve_gate_b = nn.Parameter(torch.zeros(1, KV, hd))
        else:
            self.register_module("w_ve", None)
            self.register_parameter("ve_gate_w", None)
            self.register_parameter("ve_gate_b", None)

        self.use_atom_bridge = bool(c.get("use_atom_bridge", False)) and self.use_x0_ve
        if self.use_atom_bridge:
            self.atom_q_vp = nn.Parameter(torch.zeros(1, H, 3))
            self.atom_k_vp = nn.Parameter(torch.zeros(1, KV, 4))
        else:
            self.register_parameter("atom_q_vp", None)
            self.register_parameter("atom_k_vp", None)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)
        self.use_canon_d = bool(c.get("use_canon_d", False))
        if self.use_canon_d:
            self.canon_d = nn.Parameter(torch.zeros(sconv, 1, 2 * I))
        else:
            self.register_parameter("canon_d", None)

        self.use_canon_ac = bool(c.get("use_canon_ac", False))
        if self.use_canon_ac:
            self.canon_a = nn.Parameter(torch.zeros(sconv, 1, D))
            self.canon_c = nn.Parameter(torch.zeros(sconv, 1, D))
        else:
            self.register_parameter("canon_a", None)
            self.register_parameter("canon_c", None)

        self.use_boundary_msar = bool(c.get("use_boundary_msar", False)) and self.is_block_boundary
        if self.use_boundary_msar:
            self.msar_w12 = nn.Parameter(torch.zeros(12, 1, D))
        else:
            self.register_parameter("msar_w12", None)

        self.use_xsa = bool(c.get("use_xsa_full", False)) and (not self.is_sliding)
        self.use_sublayer_scale = bool(c.get("use_sublayer_scale", False))
        if self.use_sublayer_scale:
            self.post_attn_scale = nn.Parameter(torch.full((D,), float(c.get("attn_scale_init", 2.0))))
            self.post_mlp_scale = nn.Parameter(torch.full((D,), float(c.get("mlp_scale_init", 0.5))))
        else:
            self.register_parameter("post_attn_scale", None)
            self.register_parameter("post_mlp_scale", None)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    @staticmethod
    def _unpack_meta(meta):
        if len(meta) == 7:
            doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
            return doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, 0, None, None, None, None
        return meta

    def _forward_pre(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        (
            doc_start, doc_end, log_scale, same1, same2, same3,
            cu_seqlens, max_seqlen, rope_cos, rope_sin, ve_l, atom_pack,
        ) = self._unpack_meta(meta)
        dtype = hidden_states.dtype

        if self.is_sliding:
            if messages is None:
                q_in = _BLOCK_AR_LN(
                    normed_blocks, hidden_states, self.attn_res_query, self.input_layernorm, self.eps, dtype
                )
                if self.canon_a is not None:
                    q_in = unit_sconv(q_in, self.canon_a, same1, same2, same3)
                k_in = v_in = q_in
            else:
                h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps
                )
                qm, km, vm, mm = messages
                q_in = _RMS_NORM_ACT(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps, dtype)
                if self.canon_a is not None:
                    q_in = unit_sconv(q_in, self.canon_a, same1, same2, same3)
                k_in = _RMS_NORM_ACT(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps, dtype)
                v_in = _RMS_NORM_ACT(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps, dtype)
            if self.use_fa3:
                q, k, v, sinks = _SLIDE_PRE_FA3(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, rope_cos, rope_sin, self.k_carrier,
                    ve_l, self.ve_gate_w, self.ve_gate_b,
                    atom_pack, self.atom_q_vp, self.atom_k_vp,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                )
                rel_states = q.new_empty((0,))
            else:
                q, k, v, rel_states, sinks = _SLIDE_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv,
                    self.v_proj.weight, self.v_sconv,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    ve_l, self.ve_gate_w, self.ve_gate_b,
                    atom_pack, self.atom_q_vp, self.atom_k_vp,
                )
        else:
            if messages is None:
                q_in, k_in, v_in = _BLOCK_AR_LN3(
                    normed_blocks, hidden_states, self.attn_res_query,
                    self.q_input_layernorm, self.k_input_layernorm, self.v_input_layernorm, self.eps, dtype,
                )
            else:
                if self.attn_res_query is None:
                    qh = kh = vh = hidden_states
                else:
                    qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
                qm, km, vm, mm = messages
                q_in = _RMS_NORM_ACT(self.q_msg_gate(qh, qm), self.q_input_layernorm, self.eps, dtype)
                k_in = _RMS_NORM_ACT(self.k_msg_gate(kh, km), self.k_input_layernorm, self.eps, dtype)
                v_in = _RMS_NORM_ACT(self.v_msg_gate(vh, vm), self.v_input_layernorm, self.eps, dtype)
            if self.canon_a is not None:
                q_in = unit_sconv(q_in, self.canon_a, same1, same2, same3)
            if self.use_fa3:
                q, k, v, sinks = _FULL_PRE_FA3(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight,
                    ve_l, self.ve_gate_w, self.ve_gate_b,
                    atom_pack, self.atom_q_vp, self.atom_k_vp,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.qk_clip, self.eps,
                )
                rel_states = q.new_empty((0,))
            else:
                q, k, v, rel_states, sinks = _FULL_PRE(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                    ve_l, self.ve_gate_w, self.ve_gate_b,
                    atom_pack, self.atom_q_vp, self.atom_k_vp,
                )
        return q, k, v, rel_states, sinks, q_in

    def _forward_attn(self, q, k, v, rel_states, sinks, meta):
        (
            doc_start, doc_end, log_scale, same1, same2, same3,
            cu_seqlens, max_seqlen, rope_cos, rope_sin, ve_l, atom_pack,
        ) = self._unpack_meta(meta)
        if self.use_fa3:
            attn_out = fa3_sink_attn(q, k, v, sinks, cu_seqlens, max_seqlen, self.is_sliding, self.window)
        elif _HAS_TRITON and q.is_cuda:
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        if self.use_xsa:
            g_xsa = self.H // self.KV
            y_g = attn_out.float().view(-1, self.KV, g_xsa, self.hd)
            vn = F.normalize(v.float(), dim=-1, eps=1e-6).unsqueeze(2)
            attn_out = (y_g - (y_g * vn).sum(dim=-1, keepdim=True) * vn).view_as(attn_out).to(attn_out.dtype)
        return attn_out

    def _forward_post(self, attn_out, q_in, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        (
            doc_start, doc_end, log_scale, same1, same2, same3,
            cu_seqlens, max_seqlen, rope_cos, rope_sin, ve_l, atom_pack,
        ) = self._unpack_meta(meta)
        dtype = hidden_states.dtype
        block_residual = hidden_states

        a_f32 = _ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                           self.post_attn_sconv, same1, same2, same3, self.post_attn_scale)
        if self.is_block_boundary:
            normed_br = _UNWEIGHTED_RMS_ACT(block_residual, self.eps, dtype)
            if self.use_boundary_msar:
                u_msar = unit_msar_12tap(normed_br, self.msar_w12, doc_start)
                normed_br_msar = _UNWEIGHTED_RMS_ACT(u_msar, self.eps, dtype)
                mlp_blocks = [*normed_blocks, normed_br, normed_br_msar]
                nbr_out = (normed_br, normed_br_msar)
            else:
                mlp_blocks = [*normed_blocks, normed_br]
                nbr_out = normed_br
            residual = a_f32
        else:
            nbr_out = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        if messages is None:
            m_h = _BLOCK_AR_LN(
                mlp_blocks, residual, self.mlp_res_query, self.post_attention_layernorm, self.eps, dtype
            )
            if self.canon_c is not None:
                m_h = unit_sconv(m_h, self.canon_c, same1, same2, same3)
            m_f32 = _MLP_POST_NORMED(
                m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
                self.canon_d, self.post_mlp_scale,
            )
        else:
            m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
            m_in = self.mlp_msg_gate(m_in, messages[3])
            if self.canon_c is not None:
                m_h = _RMS_NORM_ACT(m_in, self.post_attention_layernorm, self.eps, dtype)
                m_h = unit_sconv(m_h, self.canon_c, same1, same2, same3)
                m_f32 = _MLP_POST_NORMED(
                    m_h, self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap,
                    self.canon_d, self.post_mlp_scale,
                )
            else:
                m_f32 = _MLP_POST(
                    m_in, self.post_attention_layernorm,
                    self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                    self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                    self.canon_d, self.post_mlp_scale,
                )
        return (residual + m_f32).to(dtype), nbr_out

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list, messages, meta):
        q, k, v, rel_states, sinks, q_in = self._forward_pre(hidden_states, normed_blocks, messages, meta)
        attn_out = self._forward_attn(q, k, v, rel_states, sinks, meta)
        return self._forward_post(attn_out, q_in, hidden_states, normed_blocks, messages, meta)


class Inkling2Mini(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(c)
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = self.c["hidden"]
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.use_smear = bool(self.c.get("use_smear", False))
        if self.use_smear:
            self.smear_weight = nn.Parameter(torch.zeros(D))
            self.smear_bias = nn.Parameter(torch.tensor([-2.0]))
        else:
            self.register_parameter("smear_weight", None)
            self.register_parameter("smear_bias", None)
        self.use_hydra_mem = bool(self.c.get("use_hydra_mem", False))
        if self.use_hydra_mem:
            self.hydra_mem = HydraLexicalMemory(self.c)
        else:
            self.register_module("hydra_mem", None)
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        if int(self.c["loop_num_passes"]) > 1:
            self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        else:
            self.register_parameter("message_queries", None)
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.emb_drop_p = float(self.c.get("emb_drop", 0.0))

        # Training-only compile-away DualSurface row tables (cleared to None after save-time fold)
        self.surface_rows = None
        self.in_surface_rows = None
        self.head_surface_rows = None
        self._eval_w_ve_cat = None
        if bool(self.c.get("use_head_bias", False)):
            self.register_buffer("head_bias", torch.zeros(self.c["vocab"], dtype=torch.float32))
        else:
            self.head_bias = None
        self.register_buffer("head_out_scale", torch.ones((), dtype=torch.float32))

    def train(self, mode: bool = True):
        if mode:
            self._eval_w_ve_cat = None
        return super().train(mode)

    @torch.no_grad()
    def precast_eval_bf16_(self):
        """Pre-cast 2D `F.linear` projection weights to BF16 on CUDA eval() while keeping FP32 norms/scales/sconv/rel_proj/head_bias."""
        for blk in self.layers:
            for mod_name in (
                "q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj", "sink_proj",
                "k_sconv_proj", "v_sconv_proj", "rel_linear", "w_ve",
                "gate_proj", "up_proj", "down_proj",
            ):
                mod = getattr(blk, mod_name, None)
                if mod is not None and getattr(mod, "weight", None) is not None and mod.weight.is_cuda:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16).contiguous()
        if self.hydra_mem is not None and self.hydra_mem.proj.weight.is_cuda:
            self.hydra_mem.proj.weight.data = self.hydra_mem.proj.weight.data.to(torch.bfloat16).contiguous()
        if self.head_surface_rows is None and self.lm_head.weight.is_cuda:
            self.lm_head.weight.data = self.lm_head.weight.data.to(torch.bfloat16).contiguous()
        if bool(self.c.get("use_x0_ve", False)) and self.layers and self.layers[0].w_ve.weight.is_cuda:
            self._eval_w_ve_cat = torch.cat(
                [b.w_ve.weight.data.to(torch.bfloat16) for b in self.layers], dim=0
            ).contiguous()
        return self

    def set_surface_rows(self, in_rows=None, head_rows=None):
        self.surface_rows = in_rows
        self.in_surface_rows = in_rows
        self.head_surface_rows = head_rows
        if in_rows is not None:
            LEX.zero_non_owner_(self.embed.weight, in_rows)
        if head_rows is not None:
            LEX.zero_non_owner_(self.lm_head.weight, head_rows)

    @torch.no_grad()
    def fold_surface_into_weights(self):
        if self.surface_rows is not None:
            LEX.fold_surface_rows_(self.embed.weight, self.surface_rows)
        if self.head_surface_rows is not None:
            LEX.fold_surface_rows_(self.lm_head.weight, self.head_surface_rows)
        self.surface_rows = None
        self.in_surface_rows = None
        self.head_surface_rows = None

    def set_dropout(self, emb_p: float = 0.0):
        self.emb_drop_p = max(0.0, float(emb_p))

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z_emb = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z_emb / D)
        z_head = tn(self.lm_head.weight.shape) if bool(self.c.get("indep_head_init", True)) else z_emb
        self.lm_head.weight.copy_(z_head / math.sqrt(D))
        if self.head_bias is not None:
            self.head_bias.zero_()
        self.head_out_scale.fill_(1.0)

        self.embed_norm.fill_(1.0)
        if self.use_smear:
            self.smear_weight.zero_()
            self.smear_bias.fill_(-2.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        if self.message_queries is not None:
            self.message_queries.zero_()

        attn_o_r = float(self.c.get("attn_o_radius_scale", 1.0))
        mlp_down_r = float(self.c.get("mlp_down_radius_scale", 1.0))
        msar_mode = str(self.c.get("msar_init_mode", "mono05"))
        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if attn_o_r != 1.0:
                blk.o_proj.weight.mul_(attn_o_r)
            if mlp_down_r != 1.0:
                blk.down_proj.weight.mul_(mlp_down_r)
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
            if blk.rel_scale is not None:
                blk.rel_scale.fill_(1.0)
            if blk.k_carrier is not None:
                blk.k_carrier.zero_()
            if blk.ve_gate_w is not None:
                blk.ve_gate_w.zero_()
            if blk.ve_gate_b is not None:
                blk.ve_gate_b.zero_()
            if blk.atom_q_vp is not None and blk.atom_k_vp is not None:
                blk.atom_q_vp.zero_()
                blk.atom_k_vp.zero_()
                G = blk.H // blk.KV
                aq_v = blk.atom_q_vp.view(1, blk.KV, G, 3)
                aq_v[:, :, 0, 0] = 0.35
                aq_v[:, :, 0, 1] = 0.25
                if G >= 2:
                    aq_v[:, :, 1, 0] = 0.35
                    aq_v[:, :, 1, 1] = 0.25
                if G >= 3:
                    aq_v[:, :, 2, 0] = 0.35
                blk.atom_k_vp[:, :, 0] = 0.35
                blk.atom_k_vp[:, :, 2] = 0.25
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.post_attn_scale is not None:
                blk.post_attn_scale.fill_(float(self.c.get("attn_scale_init", 2.0)))
            if blk.post_mlp_scale is not None:
                blk.post_mlp_scale.fill_(float(self.c.get("mlp_scale_init", 0.5)))
            if blk.canon_d is not None:
                blk.canon_d.zero_()
            if blk.canon_a is not None:
                blk.canon_a.zero_()
            if blk.canon_c is not None:
                blk.canon_c.zero_()
            if blk.msar_w12 is not None:
                blk.msar_w12.zero_()
                T_taps = blk.msar_w12.shape[0]
                if msar_mode == "multiscale4" and T_taps > 1:
                    gammas = (0.35, 0.58, 0.76, 0.90)
                    dc_ref = 1.0 - (0.5 ** (T_taps - 1))
                    band = D // len(gammas)
                    for bi, gm in enumerate(gammas):
                        c0 = bi * band
                        c1 = D if bi == len(gammas) - 1 else (bi + 1) * band
                        sc_g = dc_ref * (1.0 - gm) / (1.0 - (gm ** (T_taps - 1)))
                        for r in range(1, T_taps):
                            blk.msar_w12[r, 0, c0:c1].fill_(sc_g * (gm ** (r - 1)))
                else:
                    for r in range(1, T_taps):
                        blk.msar_w12[r].fill_(0.5 ** r)
        if self.hydra_mem is not None:
            hm = self.hydra_mem
            cat_d = hm.proj.weight.shape[1]
            for tbl in hm.tables:
                tbl.weight.copy_(tn(tbl.weight.shape) / float(cat_d))
            hm.norm.fill_(1.0)
            hm.proj.weight.copy_(tn(hm.proj.weight.shape) / math.sqrt(cat_d))
            if hm.scale is not None:
                hm.scale.zero_()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        hydra_tbl = sum(t.weight.numel() for t in self.hydra_mem.tables) if self.hydra_mem is not None else 0
        head = self.lm_head.weight.numel()
        non_emb = total - emb - hydra_tbl - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], int(self.c["loop_num_passes"])
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            if blk.is_loop_layer
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        mq_numel = self.message_queries.numel() if self.message_queries is not None else 0
        logical_non_emb = (
            (non_emb - msg_gate_params - mq_numel)
            + max(0, n_passes - 1) * (loop_layer_params + mq_numel)
        )
        return dict(
            total_params=total,
            embed_params=emb,
            hydra_table_params=hydra_tbl,
            lm_head_params=head,
            embed_plus_head_params=emb + hydra_tbl + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = int(self.c["loop_num_passes"]) if num_passes is None else int(num_passes)
        n_toks = ids.numel()
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_toks, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if any(b.use_fa3 and b.is_sliding for b in self.layers):
            doc_pos = torch.arange(n_toks, device=ids.device, dtype=torch.int32) - doc_start
            rope_cos, rope_sin = get_doc_rope_cos_sin(
                doc_pos, int(self.c["head_dim"]) // 2, float(self.c.get("rope_theta", 10000.0))
            )
        else:
            rope_cos = rope_sin = None

        if self.surface_rows is not None:
            x_emb = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            x_emb = self.embed(ids)
        if self.training and self.emb_drop_p > 0.0:
            x_emb = F.dropout(x_emb, p=self.emb_drop_p, training=True)
        act_dt = torch.bfloat16 if x_emb.is_cuda else torch.float32
        hidden_states = _RMS_NORM_ACT(x_emb, self.embed_norm, eps, act_dt)
        if self.use_smear and n_toks > 1:
            g_sm = 0.20 * torch.sigmoid(
                (hidden_states.float() * self.smear_weight.float()).sum(-1, keepdim=True) + self.smear_bias.float()
            )
            prev_h = F.pad(hidden_states[:-1].float() * same1, (0, 0, 1, 0))
            hidden_states = ((1.0 - g_sm) * hidden_states.float() + g_sm * prev_h).to(act_dt)

        x0 = hidden_states
        if bool(self.c.get("use_x0_ve", False)):
            if (not self.training) and (self._eval_w_ve_cat is not None) and (self._eval_w_ve_cat.device == x0.device):
                w_ve_cat = self._eval_w_ve_cat
            else:
                w_ve_cat = torch.cat([b.w_ve.weight for b in self.layers], dim=0)
            ve_all = F.linear(x0, w_ve_cat.to(x0.dtype)).view(
                n_toks, len(self.layers), int(self.c["kv_heads"]), int(self.c["head_dim"])
            )
        else:
            ve_all = None

        if self.hydra_mem is not None:
            h_hydra = self.hydra_mem(ids, doc_start)
            if self.hydra_mem.source0:
                normed_blocks: list = [h_hydra]
            else:
                hidden_states = (hidden_states.float() + h_hydra.float()).to(act_dt)
                normed_blocks = []
        else:
            normed_blocks = []

        max_s = int(max_seqlen)
        layer_metas = []
        for li, blk in enumerate(self.layers):
            ve_i = ve_all[:, li] if ve_all is not None else None
            atom_i = build_atom_pack(ve_i, same1, same2) if (ve_i is not None and blk.use_atom_bridge) else None
            layer_metas.append(
                (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, max_s, rope_cos, rope_sin, ve_i, atom_i)
            )

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for li in range(0, loop_start):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, layer_metas[li])
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        for li in range(loop_start, loop_end):
            blk = self.layers[li]
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, layer_metas[li], use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, layer_metas[li])
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + (2 if bool(self.c.get("use_boundary_msar", False)) else 1):]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for off_i, li in enumerate(range(loop_start, loop_end)):
                blk = self.layers[li]
                msgs_i = all_msgs[off_i].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, layer_metas[li], use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, layer_metas[li])
                if nbr is not None:
                    normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
                hidden_states = new_h

        for li in range(loop_end, len(self.layers)):
            blk = self.layers[li]
            new_h, nbr = blk(hidden_states, normed_blocks, None, layer_metas[li])
            if nbr is not None:
                normed_blocks = [*normed_blocks, *nbr] if isinstance(nbr, tuple) else [*normed_blocks, nbr]
            hidden_states = new_h

        out_dt = torch.bfloat16 if hidden_states.is_cuda else torch.float32
        return _BLOCK_AR_LN(normed_blocks, hidden_states, self.final_input_query, self.norm, eps, out_dt)


# ==============================================================================
# Spec 8.2 Pure Static Inference Wrapper & Meta-Device Checkpoint Loader
# ==============================================================================
class _M:
    """Spec 8.2 pure static causal LM wrapper (zero cross-window or cross-session state)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes=None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._head_cast = None
        self._head_cast_key = None
        self._out_scale = 1.0
        self._hos_ver = -1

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
        w = self.model.lm_head.weight
        hsr = getattr(self.model, "head_surface_rows", None)
        if hsr is not None:
            W = LEX.compose_vocab(w, hsr).to(h.dtype)
        elif w.dtype == h.dtype:
            W = w
        else:
            key = (w.data_ptr(), w._version, h.dtype)
            if self._head_cast_key != key:
                self._head_cast = w.to(h.dtype)
                self._head_cast_key = key
            W = self._head_cast
        hb = getattr(self.model, "head_bias", None)
        sc_mode = str(self.model.c.get("logit_softcap_mode", "none"))
        hos = getattr(self.model, "head_out_scale", None)
        if hos is not None and self._hos_ver != hos._version:
            self._out_scale = float(hos.detach().cpu().item())
            self._hos_ver = hos._version
        out_sc = self._out_scale
        V = W.shape[0]
        if hb is None and sc_mode == "none" and out_sc == 1.0:
            return F.linear(h, W).view(B, T, V)
        N = B * T
        hb_f32 = hb.float() if hb is not None else None
        out = torch.empty((N, V), device=h.device, dtype=torch.float32)
        tile = 4096
        for s in range(0, N, tile):
            e = min(N, s + tile)
            out[s:e] = apply_logit_head(F.linear(h[s:e], W), hb_f32, sc_mode, out_sc)
        return out.view(B, T, V)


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

    with torch.device("meta"):
        model = Inkling2Mini(cfg["model"])
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    if "head_out_scale" not in sd:
        sd["head_out_scale"] = torch.ones((), device=dev, dtype=torch.float32)
    for k, v in list(sd.items()):
        if torch.is_tensor(v) and (v.device != dev or v.dtype != torch.float32 or not v.is_contiguous()):
            sd[k] = v.to(device=dev, dtype=torch.float32).contiguous()
    model.load_state_dict(sd, strict=True, assign=True)
    model.eval()
    if dev.type == "cuda":
        model.precast_eval_bf16_()
    return _M(model, tok, dev, int(cfg["model"]["seq_len"]), num_passes=num_passes)
