"""HybridRelFA3-Inkling (`sr-08`, Group A):
Pure-trunk split-kernel looped Prelude-Core-Coda decoder combining:
  1. 20 local `sliding-1024` visits (`layers 0..2`, `3,4,6,7,8 x3`, `9..10`):
     Exact Inkling 2 Mini `_InklingTritonAttn(IS_SLIDING=True, WINDOW=1024, REL_EXTENT=1024)` with
     input-conditioned relative lag bias (`q_rel @ w_rel[0..1023]`, `d_rel=16`, L2-clip `8.0`),
     per-token `sink_proj`, `<eos>`-isolated static 4-tap K/V short conv, Q/K L2-clip (`16.0`),
     unweighted FP32 V-RMSNorm, and post-SDPA sigmoid output gate.
  2. 4 global `full-32K` visits (`layer 5 x3` in core + `layer 11 x1` in coda):
     Hopper SM90 `FlashAttention-3` (`flash_attn_varlen_func`) preserving Inkling's `<eos>`-isolated
     4-tap `dynamic_sconv` on K/V + separate Q/K/V RMSNorms + 3-query `BlockAttentionResidual` +
     Q learned scale/L2-clip + log-position Q scaling + V-RMSNorm + post-SDPA sigmoid gate,
     while solving `>1,024`-lag positional blindness via Half-RoPE (`rot=32`, `theta=500K`) +
     1-step `<eos>`-isolated `KeyShift` (`shift=8`) + exact shift-invariant dual-horizon (`4K` & `32K`)
     linear recency dot-product channels (`rec=4`).
  3. Compile-away `SurfaceEmbedding` (`lexical.py`) folded algebraically into `embed.weight` before save.
  4. Zero pointer, zero copy-mixer, zero TTA (`Rule 1` — fast static 32K scoring in native BF16 head precision).
"""
import base64
import inspect
import json
import math
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 32757, 32758

# IsoHomoCopyTikTok regex (`cat -n` line-number gutter + homomorphic RFC-8259 JSON escape isolation)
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
    vocab=32768,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    hidden=1024,
    inter=2560,
    layers=12,
    heads=16,
    kv_heads=4,
    head_dim=64,
    rope_dim=32,
    key_shift_dim=8,
    recency_dim=4,
    rope_theta=500000.0,
    d_rel=16,
    rel_extent=1024,
    sliding_window_size=1024,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    n_layers_per_attn_res_block=3,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    checkpoint_loop=False,
    eps=1e-6,
    seq_len=32768,
)

_FA3_CAPS = {}


# -------------------------------------------------------------------------------------- CopyTikTok & Conjugate Tables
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
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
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
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                char_len[idx] = len(b.decode("utf-8"))
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_native(self, text: str):
        enc_np = getattr(self._enc, "encode_to_numpy", None)
        if enc_np is not None:
            try:
                return enc_np(text, allowed_special="all")
            except UnicodeEncodeError:
                pass
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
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
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


def rfc8259_escape_bytes(b: bytes) -> bytes:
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


# -------------------------------------------------------------------------------------- Norms, Clips, RoPE & Doc Meta
def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return (F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()).to(x.dtype)


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), eps=eps) * w.float()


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


def rope_tables(T: int, rope_dim: int, theta: float, device):
    assert rope_dim % 2 == 0
    if rope_dim == 0:
        z = torch.empty((T, 0), dtype=torch.float32, device=device)
        return z, z
    half = rope_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim))
    freqs = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv_freq)
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int), splitting at window starts and after `eos_id`."""
    B, T = ids_2d.shape
    N = B * T
    if N == 0:
        return torch.zeros(1, dtype=torch.int32, device=ids_2d.device), 0
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([N], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max())
    return cu, max_len


def doc_boundaries_and_pos(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] -> (cu_seqlens int32, max_len int, pos_ids long [B*T], doc_keep bool [B*T])."""
    B, T = ids_2d.shape
    N = B * T
    dev = ids_2d.device
    if N == 0:
        return (
            torch.zeros(1, dtype=torch.int32, device=dev),
            0,
            torch.zeros(0, dtype=torch.long, device=dev),
            torch.zeros(0, dtype=torch.bool, device=dev),
        )
    starts = torch.zeros(B, T, dtype=torch.bool, device=dev)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    s_flat = starts.reshape(-1)
    pos_starts = torch.nonzero(s_flat).reshape(-1)
    cu = torch.cat([pos_starts.to(torch.int32), torch.tensor([N], dtype=torch.int32, device=dev)])
    max_len = int((cu[1:] - cu[:-1]).max())
    seg_id = torch.cumsum(s_flat.to(torch.long), dim=0) - 1
    pos_ids = torch.arange(N, dtype=torch.long, device=dev) - pos_starts[seg_id]
    doc_keep = ~s_flat
    return cu, max_len, pos_ids, doc_keep


def doc_boundaries_and_pos_np(ids_2d: np.ndarray, eos_id: int = EOS_ID):
    """Zero-GIL NumPy causal document boundary builder bit-identical to `doc_boundaries_and_pos`."""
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
    """Linear-work per-token document bounds, intra-doc position, log-position scale, and 3-lag masks (`0` host sync)."""
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    if n_tokens == 0:
        z = idx.new_zeros((0,), dtype=torch.float32)
        zm = idx.new_zeros((0, 1), dtype=torch.float32)
        return idx, idx, idx, z, zm, zm, zm
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        doc_pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        doc_start = cu_seqlens[seg]
        doc_end = cu_seqlens[seg + 1]
        doc_pos = (idx - doc_start).clamp(min=0)
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (doc_pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (doc_pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (doc_pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, doc_pos, log_scale, same1, same2, same3


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / 3`, isolated per document (`Sieberling et al. 2026`)."""
    N, C = x.shape
    hd = C // num_heads
    xf_flat = x.float()
    xf = xf_flat.view(N, num_heads, hd)
    dyn_w = (
        F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16))
        .float()
        .view(N, num_heads, 4)
        .permute(2, 0, 1)
        .contiguous()
        .unsqueeze(-1)
    )
    st_w = static_w3.float().view(4, 1, num_heads, hd)
    y = xf * (st_w[0] + dyn_w[0])
    if N > 1:
        y = y + F.pad(xf[:-1] * same1.unsqueeze(-1), (0, 0, 0, 0, 1, 0)) * (st_w[1] + dyn_w[1])
    if N > 2:
        y = y + F.pad(xf[:-2] * same2.unsqueeze(-1), (0, 0, 0, 0, 2, 0)) * (st_w[2] + dyn_w[2])
    if N > 3:
        y = y + F.pad(xf[:-3] * same3.unsqueeze(-1), (0, 0, 0, 0, 3, 0)) * (st_w[3] + dyn_w[3])
    return ((y.view(N, C) + xf_flat) * (1.0 / 3.0)).to(x.dtype)


# ------------------------------------------------------------ Hopper SM90 FlashAttention-3 for Global 32K Visits
class _EnsureContigGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, dout):
        return dout if dout.is_contiguous() else dout.contiguous()


def get_fa3_caps(H: int = 12, KV: int = 4, hd: int = 64):
    key = (H, KV, hd)
    if key in _FA3_CAPS:
        return _FA3_CAPS[key]
    if not torch.cuda.is_available():
        _FA3_CAPS[key] = (None, False)
        return _FA3_CAPS[key]
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            _FA3_CAPS[key] = (None, False)
            return _FA3_CAPS[key]
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel
        try:
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        except Exception:
            if "HF_HOME" not in os.environ:
                for cand in (
                    "<root>/cache/huggingface",
                    "/root/.cache/huggingface",
                    "/tmp/huggingface",
                ):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
            mod = get_kernel("kernels-community/flash-attn3", version=1)
        dev = torch.device("cuda", torch.cuda.current_device())
        import inspect
        sig = inspect.signature(mod.flash_attn_varlen_func)
        has_ns = "num_splits" in sig.parameters
        with torch.enable_grad():
            qp = torch.randn(128, H, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            kp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            vp = torch.randn(128, KV, hd, device=dev, dtype=torch.bfloat16, requires_grad=True)
            cu = torch.tensor([0, 64, 128], device=dev, dtype=torch.int32)
            o = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True)
            o = o[0] if isinstance(o, tuple) else o
            torch.autograd.grad(o, (qp, kp, vp), grad_outputs=torch.ones_like(o))
        if has_ns:
            try:
                with torch.no_grad():
                    _ = mod.flash_attn_varlen_func(qp, kp, vp, cu, cu, 64, 64, causal=True, num_splits=1)
            except Exception:
                has_ns = False
        mod._nanotb_has_num_splits = has_ns
        _FA3_CAPS[key] = (mod, True)
    except Exception:
        _FA3_CAPS[key] = (None, False)
    return _FA3_CAPS[key]


class _FA2VarlenFallback(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_seqlens, max_seqlen: int):
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen,
            0.0, True, False, window_size_left=None, window_size_right=None,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, rng_state)
        ctx.max_seqlen = max_seqlen
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_seqlens, rng_state = ctx.saved_tensors
        unused = torch.empty(0, device=q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse,
            cu_seqlens, cu_seqlens, ctx.max_seqlen, ctx.max_seqlen,
            0.0, True, rng_state, unused,
            window_size_left=None, window_size_right=None,
        )
        return dq, dk, dv, None, None


def _sdpa_varlen_fallback(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor):
    outs = []
    enable_gqa = q.shape[1] != k.shape[1]
    cu = cu_seqlens.tolist()
    for i in range(len(cu) - 1):
        a, b = cu[i], cu[i + 1]
        L = b - a
        if L == 0:
            continue
        qi = q[a:b].transpose(0, 1).unsqueeze(0).float()
        ki = k[a:b].transpose(0, 1).unsqueeze(0).float()
        vi = v[a:b].transpose(0, 1).unsqueeze(0).float()
        yi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=enable_gqa)
        outs.append(yi.squeeze(0).transpose(0, 1).to(q.dtype))
    return torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], q.shape[2]))


def global_varlen_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int):
    if q.is_cuda:
        fa3, glob_ok = get_fa3_caps(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None and glob_ok:
            if (not torch.is_grad_enabled()) and getattr(fa3, "_nanotb_has_num_splits", False):
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True, num_splits=1
                )
            else:
                o = fa3.flash_attn_varlen_func(
                    q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, causal=True
                )
            return _EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenFallback.apply(q, k, v, cu_seqlens, max_seqlen)
    return _sdpa_varlen_fallback(q, k, v, cu_seqlens)


# -------------------------------------------------------- Local Sliding-1024 Triton Attention (RelLag + Sinks + GQA)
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
            dq_acc += tl.dot(ds.to(k.dtype), k)

            if has_rel:
                in_rel = valid & (dist < REL_EXTENT)
                d_clamp = tl.minimum(tl.maximum(dist, 0), REL_EXTENT - 1)
                dr_ptrs = DREL_ptr + offs_m[:, None].to(tl.int64) * stride_rn + pid_h * stride_rh + d_clamp
                tl.atomic_add(dr_ptrs, ds, mask=in_rel)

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
        m_block_start = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M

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

            for g in range(0, GQA_GROUPS):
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
            num_warps=8, num_stages=2,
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
            num_warps=8, num_stages=2,
        )
        BM_KV, BN_KV = 32, 64
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BN_KV), KV)](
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
            BLOCK_M=BM_KV, BLOCK_N=BN_KV,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        d_rel_proj_w = (
            d_rel_logits.view(N * H, ctx.rel_ext).t() @ rel_states.reshape(N * H, -1).float()
        ).to(rel_proj_w.dtype)
        del d_rel_logits
        return dq, dk, dv, d_rel_states, d_rel_proj_w, dsinks, None, None, None, None, None


try:
    import inkling_attn_fused as _iaf
    _HAS_FUSED_ATTN = bool(_HAS_TRITON)
except Exception:
    _iaf = None
    _HAS_FUSED_ATTN = False

# Sliding-attention dispatch mode:
#   0 = "stock" (rolled-GQA zero-spill _InklingTritonAttn)
#   1 = "fused_32x64" (InklingAttnFused FWD=(64,64,8,2), BWD=(32,64,8,2))
#   2 = "fused_32x32" (InklingAttnFused FWD=(64,64,8,2), BWD=(32,32,8,2))
_SLIDING_ATTN_MODES = {
    0: ("stock", None, None),
    1: ("fused_32x64", (64, 64, 8, 2), (32, 64, 8, 2)),
    2: ("fused_32x32", (64, 64, 8, 2), (32, 32, 8, 2)),
}
_SLIDING_ATTN_MODE_ID = 1 if _HAS_FUSED_ATTN else 0


def set_sliding_attn_mode(mode_id: int) -> str:
    global _SLIDING_ATTN_MODE_ID
    mid = int(mode_id) if (int(mode_id) in _SLIDING_ATTN_MODES and (_HAS_FUSED_ATTN or int(mode_id) == 0)) else 0
    _SLIDING_ATTN_MODE_ID = mid
    name, fwd_t, bwd_t = _SLIDING_ATTN_MODES[mid]
    if mid != 0 and _iaf is not None:
        _iaf.InklingAttnFused.FWD_TILE = fwd_t
        _iaf.InklingAttnFused.BWD_TILE = bwd_t
    return name


def get_sliding_attn_mode() -> tuple[int, str]:
    mid = _SLIDING_ATTN_MODE_ID
    return mid, _SLIDING_ATTN_MODES[mid][0]


def autotune_sliding_attn(device: torch.device, c: dict, N_bench: int = 32768) -> tuple[int, str, dict]:
    """Verify BF16 fwd+6-grad equivalence on live CUDA and pick fastest sliding-attn kernel."""
    if device.type != "cuda" or not _HAS_TRITON or not _HAS_FUSED_ATTN:
        set_sliding_attn_mode(0)
        return 0, "stock", {}
    H, KV, hd = int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"])
    d_rel, win, rel_ext = int(c["d_rel"]), int(c["sliding_window_size"]), int(c["rel_extent"])
    try:
        # 1. Fast BF16 fwd + 6-grad equivalence check at N=2048 across multi-doc boundaries
        N_eq = 2048
        g = torch.Generator(device=device).manual_seed(2026)
        cu_eq = torch.tensor([0, 410, 1190, N_eq], device=device, dtype=torch.int32)
        ds_eq, de_eq, *_ = build_doc_meta(cu_eq, N_eq, 2048.0, 1.0)
        q0 = (torch.randn((N_eq, H, hd), device=device, generator=g) * 0.7).to(torch.bfloat16)
        k0 = (torch.randn((N_eq, KV, hd), device=device, generator=g) * 0.7).to(torch.bfloat16)
        v0 = torch.randn((N_eq, KV, hd), device=device, generator=g).to(torch.bfloat16)
        r0 = (torch.randn((N_eq, H, d_rel), device=device, generator=g) * 0.5).to(torch.bfloat16)
        p0 = torch.randn((rel_ext, d_rel), device=device, generator=g, dtype=torch.float32) * 0.25
        s0 = torch.randn((N_eq, H), device=device, generator=g, dtype=torch.float32) * 0.5
        do0 = torch.randn((N_eq, H, hd), device=device, generator=g).to(torch.bfloat16)

        def _run_one(mid: int):
            set_sliding_attn_mode(mid)
            ins = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
            if mid == 0:
                o = _InklingTritonAttn.apply(*ins, ds_eq, de_eq, True, win, rel_ext)
            else:
                sb = _iaf.build_slide_bounds(ds_eq, de_eq, N_eq, win, need_bwd=True)
                o = _iaf.inkling_attn_fused(*ins, ds_eq, de_eq, True, win, rel_ext, slide_bounds=sb)
            o.backward(do0)
            return [o.detach().float()] + [t.grad.detach().float() for t in ins]

        ref_ts = _run_one(0)
        valid_modes = [0]
        for mid in (1, 2):
            cand_ts = _run_one(mid)
            ok_m = True
            for a, b in zip(ref_ts, cand_ts):
                if not torch.isfinite(b).all():
                    ok_m = False
                    break
                cos = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
                rel = float(((a - b).abs().max() / (a.abs().max() + 1e-8)).item())
                if cos < 0.998 or rel > 0.08:
                    ok_m = False
                    break
            if ok_m:
                valid_modes.append(mid)

        # 2. Micro-benchmark fwd+bwd at exact training N_bench
        cu_b = torch.tensor([0, N_bench // 3, (2 * N_bench) // 3, N_bench], device=device, dtype=torch.int32)
        ds_b, de_b, *_ = build_doc_meta(cu_b, N_bench, 2048.0, 1.0)
        qb = torch.randn((N_bench, H, hd), device=device, dtype=torch.bfloat16, requires_grad=True)
        kb = torch.randn((N_bench, KV, hd), device=device, dtype=torch.bfloat16, requires_grad=True)
        vb = torch.randn((N_bench, KV, hd), device=device, dtype=torch.bfloat16, requires_grad=True)
        rb = torch.randn((N_bench, H, d_rel), device=device, dtype=torch.bfloat16, requires_grad=True)
        pb = torch.randn((rel_ext, d_rel), device=device, dtype=torch.float32, requires_grad=True)
        sb_s = torch.randn((N_bench, H), device=device, dtype=torch.float32, requires_grad=True)
        dob = torch.randn((N_bench, H, hd), device=device, dtype=torch.bfloat16)

        timings_ms = {}
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for mid in valid_modes:
            mname = set_sliding_attn_mode(mid)
            sbounds = None if mid == 0 else _iaf.build_slide_bounds(ds_b, de_b, N_bench, win, need_bwd=True)
            for _ in range(2):
                for t in (qb, kb, vb, rb, pb, sb_s):
                    t.grad = None
                o = (
                    _InklingTritonAttn.apply(qb, kb, vb, rb, pb, sb_s, ds_b, de_b, True, win, rel_ext)
                    if mid == 0 else
                    _iaf.inkling_attn_fused(qb, kb, vb, rb, pb, sb_s, ds_b, de_b, True, win, rel_ext, slide_bounds=sbounds)
                )
                o.backward(dob)
            torch.cuda.synchronize(device)
            ev0.record()
            n_rep = 3
            for _ in range(n_rep):
                for t in (qb, kb, vb, rb, pb, sb_s):
                    t.grad = None
                o = (
                    _InklingTritonAttn.apply(qb, kb, vb, rb, pb, sb_s, ds_b, de_b, True, win, rel_ext)
                    if mid == 0 else
                    _iaf.inkling_attn_fused(qb, kb, vb, rb, pb, sb_s, ds_b, de_b, True, win, rel_ext, slide_bounds=sbounds)
                )
                o.backward(dob)
            ev1.record()
            torch.cuda.synchronize(device)
            timings_ms[mname] = round(ev0.elapsed_time(ev1) / n_rep, 3)

        best_mid = min(valid_modes, key=lambda m: timings_ms[_SLIDING_ATTN_MODES[m][0]])
        best_name = set_sliding_attn_mode(best_mid)
        return best_mid, best_name, timings_ms
    except Exception:
        set_sliding_attn_mode(0)
        return 0, "stock", {}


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
    """Exact differentiable FP32 PyTorch reference for CPU smoke/preflight."""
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


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def _block_attn_res_impl(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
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


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    V = torch.stack([s.float() for s in prev_normed_blocks] + [p_norm.float()], dim=1)
    N, K, D = V.shape
    L_loop, Q_num, _ = queries.shape
    M_q = L_loop * Q_num
    qf = queries.float().reshape(M_q, D) * (D ** -0.5)
    if N == 0:
        return prev_hidden.new_empty((L_loop, Q_num, 0, D), dtype=torch.bfloat16)
    scores = torch.matmul(V.view(N * K, D), qf.t()).view(N, K, M_q).transpose(1, 2)
    probs = F.softmax(scores, dim=-1)
    out = torch.bmm(probs, V)
    return out.to(torch.bfloat16).permute(1, 0, 2).contiguous().view(L_loop, Q_num, N, D)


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


try:
    import inkling_attnres as _iar
    _BLOCK_AR = _iar.block_attn_res
except Exception:
    _BLOCK_AR = _block_attn_res_impl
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


# ------------------------------------------------------------------------------------------ Block pre/post & Decoder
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
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = static_sconv(k_raw, k_sconv_w, same1, same2, same3).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = static_sconv(v_raw, v_sconv_w, same1, same2, same3).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _global_fa3_pre(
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
    wrec: torch.Tensor,
    rec_bias: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    doc_pos: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    H: int,
    KV: int,
    hd: int,
    r_dim: int,
    shift_dim: int,
    rec_dim: int,
    qk_clip: float,
    eps: float,
):
    """Global 32K Q/K/V prep:
      - Inkling dynamic 4-tap `<eos>`-isolated K/V short conv + Q/K L2-clip + log-position Q scaling + FP32 V-RMSNorm
      - Half-RoPE (`0..r_dim`) + 1-Step `<eos>`-Isolated KeyShift (`r_dim..r_dim+shift_dim`)
      - Shift-invariant dual-horizon (`4K` & `32K`) linear recency dot-product channels (`hd-4..hd`)
    """
    N = q_in.shape[0]
    base_dim = hd - rec_dim
    ls = log_scale[:, None, None]

    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, base_dim)
    q_base = scaled_l2_clip(q_raw, q_scale.view(H, base_dim), qk_clip).float() * ls

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, base_dim)
    k_base = l2_clip(k_conv, qk_clip).float()

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    # Half-RoPE on [0..r_dim) reset per document via doc_pos
    half_r = r_dim // 2
    c_pos = rope_cos.index_select(0, doc_pos)[:, None, :]
    s_pos = rope_sin.index_select(0, doc_pos)[:, None, :]
    q0, q1 = q_base[:, :, :half_r], q_base[:, :, half_r:r_dim]
    q_rot = torch.cat([q0 * c_pos - q1 * s_pos, q1 * c_pos + q0 * s_pos], dim=-1)
    k0, k1 = k_base[:, :, :half_r], k_base[:, :, half_r:r_dim]
    k_rot = torch.cat([k0 * c_pos - k1 * s_pos, k1 * c_pos + k0 * s_pos], dim=-1)

    # 1-step <eos>-isolated KeyShift on [r_dim .. r_dim + shift_dim) for 1-hop 32K induction
    s_hi = r_dim + shift_dim
    if N > 1:
        k_shift = F.pad(k_base[:-1, :, r_dim:s_hi] * same1[:, :, None], (0, 0, 0, 0, 1, 0))
    else:
        k_shift = torch.zeros_like(k_base[:, :, r_dim:s_hi])

    # Shift-invariant dual-horizon (32K long + 4K medium) linear recency channels
    rec_raw = F.linear(q_in, wrec.to(torch.bfloat16)).float() + rec_bias.float()   # [N, 2*H]
    alpha_long = 6.0 * torch.sigmoid(rec_raw[:, :H])
    alpha_med = 2.0 * torch.sigmoid(rec_raw[:, H:])
    pos_f = doc_pos.float()
    u_long = pos_f * (1.0 / 32768.0)
    u_med = pos_f * (1.0 / 4096.0)

    q_rec = torch.stack(
        [
            -2.0 * alpha_long * u_long[:, None],
            2.0 * alpha_long,
            -1.0 * alpha_med * u_med[:, None],
            8.0 * alpha_med,
        ],
        dim=-1,
    )
    ones_f = torch.ones_like(pos_f)
    k_rec_1 = torch.stack([4.0 * ones_f, 4.0 * u_long, 8.0 * ones_f, 1.0 * u_med], dim=-1)
    k_rec = k_rec_1[:, None, :].expand(N, KV, 4)

    q = torch.cat([q_rot, q_base[:, :, r_dim:], q_rec], dim=-1).to(q_in.dtype)
    k = torch.cat([k_rot, k_shift, k_base[:, :, s_hi:], k_rec], dim=-1).to(q_in.dtype)
    return q.contiguous(), k.contiguous(), v.contiguous()


def _attn_out_and_sconv(
    attn_out: torch.Tensor,
    q_in: torch.Tensor,
    wo_gate: torch.Tensor,
    wo: torch.Tensor,
    pa_sconv_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
):
    N = q_in.shape[0]
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(torch.bfloat16)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(q_in.dtype)
    proj = F.linear(gated, wo.to(torch.bfloat16))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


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
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.bfloat16)
    gate = F.linear(h, wg.to(torch.bfloat16)).float()
    up = F.linear(h, wu.to(torch.bfloat16)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(torch.bfloat16)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _global_fa3_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile leaf fixed-shape dense/norm/short-conv/gate stages; Triton sliding & SM90 FA3 global run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, global_varlen_attn
    global_varlen_attn = torch._dynamo.disable(global_varlen_attn)
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_global_fa3_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        r_dim = int(c.get("rope_dim", 32))
        shift_dim = int(c.get("key_shift_dim", 8))
        rec_dim = int(c.get("recency_dim", 4))
        assert rec_dim == 4 and r_dim + shift_dim <= hd - rec_dim

        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.r_dim, self.shift_dim, self.rec_dim = r_dim, shift_dim, rec_dim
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

        if self.is_sliding:
            self.q_proj = nn.Linear(D, H * hd, bias=False)
            self.q_scale = nn.Parameter(torch.ones(H * hd))
            self.k_proj = nn.Linear(D, KV * hd, bias=False)
            self.v_proj = nn.Linear(D, KV * hd, bias=False)
            self.k_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.sink_proj = nn.Linear(D, H, bias=False)
            self.rel_linear = nn.Linear(D, H * d_rel, bias=False)
            self.rel_scale = nn.Parameter(torch.ones(H * d_rel))
            self.rel_proj = nn.Linear(d_rel, rel_ext, bias=False)
        else:
            base_dim = hd - rec_dim
            self.q_proj = nn.Linear(D, H * base_dim, bias=False)
            self.q_scale = nn.Parameter(torch.ones(H * base_dim))
            self.k_proj = nn.Linear(D, KV * base_dim, bias=False)
            self.v_proj = nn.Linear(D, KV * hd, bias=False)
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * base_dim))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.rec_proj = nn.Linear(D, 2 * H, bias=False)
            self.rec_bias = nn.Parameter(torch.zeros(2 * H))

        self.o_gate_proj = nn.Linear(D, H * hd, bias=False)
        self.o_proj = nn.Linear(H * hd, D, bias=False)

        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, doc_pos, log_scale, same1, same2, same3, cu_seqlens, max_seqlen, rope_cos, rope_sin, slide_bounds = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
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
            )
            if _HAS_TRITON and q.is_cuda:
                if _SLIDING_ATTN_MODE_ID != 0 and _HAS_FUSED_ATTN:
                    attn_out = _iaf.inkling_attn_fused(
                        q, k, v, rel_states, self.rel_proj.weight, sinks,
                        doc_start, doc_end, True, self.window, self.rel_ext,
                        slide_bounds=slide_bounds,
                    )
                else:
                    attn_out = _InklingTritonAttn.apply(
                        q, k, v, rel_states, self.rel_proj.weight, sinks,
                        doc_start, doc_end, True, self.window, self.rel_ext,
                    )
            else:
                attn_out = inkling_attn_ref(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    cu_seqlens, True, self.window, self.rel_ext,
                )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            q, k, v = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.rec_proj.weight, self.rec_bias,
                rope_cos, rope_sin, doc_pos, log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.r_dim, self.shift_dim, self.rec_dim,
                self.qk_clip, self.eps,
            )
            attn_out = global_varlen_attn(q, k, v, cu_seqlens, max_seqlen)

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if self.is_block_boundary:
            normed_br = unweighted_rms_norm_f32(block_residual, self.eps).to(dtype)
            mlp_blocks = [*normed_blocks, normed_br]
            residual = a_f32
        else:
            normed_br = None
            mlp_blocks = normed_blocks
            residual = block_residual.float() + a_f32

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
        )
        return (residual + m_f32).to(dtype), normed_br


class HybridRelFA3Inkling(nn.Module):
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
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.surface_rows = None
        self._rope_cache = {}

    def _get_rope(self, max_pos: int, device: torch.device):
        cap = max(int(self.c.get("seq_len", 32768)), int(max_pos))
        key = (device, cap)
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_tables(
                cap, int(self.c.get("rope_dim", 32)), float(self.c.get("rope_theta", 500000.0)), device
            )
        return self._rope_cache[key]

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.surface_rows
        if rows is None:
            return self.embed(ids)
        import lexical
        return lexical.embed(ids, self.embed.weight, rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is None:
            return
        ids = torch.arange(len(self.embed.weight), device=self.embed.weight.device)
        self.embed.weight.copy_(self.embed_tokens(ids))
        self.surface_rows = None

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(int(seed))

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
        H = self.c["heads"]
        sconv_std = self.c.get("sconv_init_std", 0.02)
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            blk.post_attention_layernorm.fill_(1.0)
            blk.q_scale.fill_(1.0)
            blk.post_attn_sconv.copy_(tn(blk.post_attn_sconv.shape) * sconv_std)
            blk.post_mlp_sconv.copy_(tn(blk.post_mlp_sconv.shape) * sconv_std)
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                blk.rel_scale.fill_(1.0)
                blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                blk.k_sconv_static.zero_()
                blk.v_sconv_static.zero_()
                blk.rec_proj.weight.mul_(0.5)
                # Multi-scale ALiBi-like recency initialization across heads (long 32K + medium 4K)
                b_long = torch.linspace(-3.5, 0.5, H, device=blk.rec_bias.device)
                b_med = torch.linspace(-3.5, 0.2, H, device=blk.rec_bias.device)
                blk.rec_bias.copy_(torch.cat([b_long, b_med], dim=0))

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb,
            logical_non_embed_activations=logical_non_emb,
        )

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        n_tok = ids.numel()
        if n_tok == 0:
            return torch.empty((0, self.c["hidden"]), dtype=torch.bfloat16, device=ids.device)
        mx = int(max_seqlen) if max_seqlen > 0 else n_tok
        doc_start, doc_end, doc_pos, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, n_tok, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        rope_cos, rope_sin = self._get_rope(mx, ids.device)
        if _HAS_TRITON and ids.is_cuda and _SLIDING_ATTN_MODE_ID != 0 and _HAS_FUSED_ATTN:
            slide_bounds = _iaf.build_slide_bounds(
                doc_start, doc_end, n_tok, int(self.c["sliding_window_size"]), need_bwd=torch.is_grad_enabled()
            )
        else:
            slide_bounds = None
        meta = (
            doc_start, doc_end, doc_pos, log_scale, same1, same2, same3,
            cu_seqlens, mx, rope_cos, rope_sin, slide_bounds,
        )

        hidden_states = rms_norm(self.embed_tokens(ids), self.embed_norm, eps).to(torch.bfloat16)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)


# Backwards-compatible alias
Inkling2Mini = HybridRelFA3Inkling


@torch.no_grad()
def score_head(h: torch.Tensor, weight: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """Stateless native-BF16 projection (`sr-53/inkling-score-head`): exact judge bits, half HBM buffer."""
    W = weight.to(h.dtype)
    if h.shape[0] <= chunk:
        return h @ W.t()
    out = h.new_empty(h.shape[0], W.shape[0])
    for i in range(0, h.shape[0], chunk):
        out[i:i + chunk] = h[i:i + chunk] @ W.t()
    return out


class _M:
    """Spec 8.2 strictly stateless model wrapper."""

    def __init__(self, model: HybridRelFA3Inkling, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model, self.tok, self.device = model, tok, torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = num_passes
        self._is_custom = isinstance(tok, CopyTikTok)
        self._w_score = (
            self.model.lm_head.weight.detach().to(torch.bfloat16)
            if self.device.type == "cuda"
            else self.model.lm_head.weight
        )

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        B, T = ids.shape
        assert T <= self.context
        if ids.is_cuda:
            ids_dev = ids.to(self.device, dtype=torch.long)
            cu, mx = doc_boundaries(ids_dev, self.eos_id)
        else:
            cu_np, mx, _, _ = doc_boundaries_and_pos_np(np.asarray(ids.cpu(), dtype=np.int64), self.eos_id)
            ids_dev = ids.to(self.device, dtype=torch.long)
            cu = torch.from_numpy(cu_np).to(self.device)
        h = self.model.hidden(ids_dev.reshape(-1), cu, mx, num_passes=self.num_passes)
        out = score_head(h, self._w_score)
        if not self.device.type == "cuda":
            out = out.float()
        return out.view(B, T, -1)


@torch.no_grad()
def prepare_eval_bf16(model: HybridRelFA3Inkling) -> HybridRelFA3Inkling:
    """Pre-cast immutable eval-only trunk Linear weights consumed exclusively as BF16."""
    if model.training:
        raise ValueError("prepare_eval_bf16 requires a dedicated static eval model")
    targets = []
    for b in model.layers:
        targets.extend(
            getattr(b, k) for k in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
        )
        if b.is_sliding:
            targets.extend((b.sink_proj, b.rel_linear))
        else:
            targets.extend((b.k_sconv_proj, b.v_sconv_proj, b.rec_proj))
        if b.is_loop_layer:
            targets.extend(getattr(b, k).down_proj for k in ("q_msg_gate", "k_msg_gate", "v_msg_gate", "mlp_msg_gate"))
    for m in targets:
        if isinstance(m, nn.Linear) and m.bias is None and m.weight.dtype != torch.bfloat16:
            m.weight = nn.Parameter(m.weight.detach().to(torch.bfloat16), requires_grad=False)
    return model


def load(out_dir: str, device, num_passes: int | None = None):
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mcfg = cfg["model"]
    dev = torch.device(device)
    if "sliding_attn_mode_id" in cfg:
        set_sliding_attn_mode(int(cfg["sliding_attn_mode_id"]))
    model = HybridRelFA3Inkling(mcfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    if dev.type == "cuda":
        prepare_eval_bf16(model)
    custom_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)
    return _M(model, tok, dev, int(mcfg["seq_len"]), num_passes=num_passes)
