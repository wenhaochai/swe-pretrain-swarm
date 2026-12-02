"""Inkling Variable-Loop (TML-d24-varloop-research, dense variant), scaled to the nanotb ~130M iso-parameter protocol
(non-embedding 22.77M), sharing exact block code with inkling_2_mini so only the pass-count schedule differs.

Official architecture sources (Thinking Machines Lab Inkling 2 Mini, Apache-2.0):
  - Hugging Face checkpoint & config: thinkingmachines/Inkling-2-Mini (c9d028302cd0f035fdf8e7e91f089a4ce94d2195)
  - Hugging Face transformers modeling: src/transformers/models/inkling2_loop/{configuration,modeling}_inkling2_loop.py
    (commit b62646bbda836d467060b7e3d64028202079b77d; initial PR #51050 at 046bdb8cc2cee29d233964bb77fe6fd37cfe4aa3)
  - Technical blog posts: thinkingmachines.ai/news/inkling-2-mini/ and huggingface.co/blog/inkling2mini

Architecture (dense language-backbone variant of Inkling 2 Mini):
  - Looped decoder: 12 physical layers = 3 prelude (0..2, 1 pass) + 6 middle core (3..8, 3 passes) + 3 post-loop
    (9..11, 1 pass) = 24 logical layer visits per token (2.0x physical depth, matching official 6 + 3*12 + 6 = 48).
  - Hybrid 5:1 sliding/full attention: layers 5 and 11 use full 32K causal attention; the remaining 10 physical layers
    use 1,024-token sliding-window causal attention (5:1 ratio both physically 10:2 and logically 20:4).
  - Attention: 6 query heads, 2 KV heads (3:1 GQA), head_dim 64, learned scale + L2-norm clip (2*sqrt(hd) = 16.0) on Q
    (plus logarithmic position scaling above 8,192 on full layers), short causal conv (k=4, dynamic on full layers and
    static on sliding layers) + L2 clip on K and unweighted RMSNorm on V, input-conditioned relative position bias
    (d_rel = 16, L2 clip 8.0, rel_extent = 1,024; no RoPE), per-token attention sink logit, sigmoid output gate, and
    post-attention / post-MLP static causal short convs (k=4).
  - Block Attention Residuals (block size 3 -> 4 blocks = 1 + 2 + 1) + cross-pass rank-16 message gates (q, k, v, mlp)
    attending over the 2 core residual blocks of the previous loop pass.
  - Dense Softcapped SwiGLU FFN (gate softcap 4.0, up softcap 25.0, inter = 672) replacing the 128-expert MoE per
    protocol; normed token embedding (embed + RMSNorm); untied linear lm_head; vocab 128,256; context 32,768.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import base64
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
    import lexical as _LEX
except ImportError:
    _LEX = None

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

BOS_ID, EOS_ID = 128000, 128001

# IsoHomoCopyTikTok regex: collapses cat -n gutters & isolates RFC-8259 JSON escapes
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

# Variable-loop pass tables:
#   - Official: 1:2:6:2:1 (mean=3.0)
#   - Plateau:  1:3:5:2:1 (mean=2.917, faster token throughput while training all depths 1..5)
#   - Cooldown: 0:2:5:3:2 (mean=3.417, concentrates final capacity on p=3,4,5 for depth scaling & p=3+5 self-ensemble)
VARLOOP_PASS_TABLE = (1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5)
VARLOOP_PLATEAU_TABLE = (1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 5)
VARLOOP_COOLDOWN_TABLE = (2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 5, 5)

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
    hidden=1024,
    inter=2560,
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
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    is_varloop=True,
    eps=1e-6,
    seq_len=32768,
)


def sample_num_passes(seed: int, step: int, frac: float = 0.0, cooldown_start: float = 0.75) -> int:
    """Deterministic per-step draw from {1..5}, efficiency-weighted in plateau and depth-weighted in cooldown."""
    table = VARLOOP_COOLDOWN_TABLE if frac >= cooldown_start else VARLOOP_PLATEAU_TABLE
    rng = np.random.default_rng((int(seed) * 1_000_003 + int(step) * 97_409 + 17_389) & 0xFFFFFFFFFFFFFFFF)
    return table[int(rng.integers(0, len(table)))]


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets."""

    def __init__(self, pat_str: str, mergeable_ranks: dict, special_tokens: dict, vocab_size: int, bos_id: int, eos_id: int):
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

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def decode(self, ids) -> str:
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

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


def build_canonical_lut(tok, vocab_size: int) -> np.ndarray:
    """Maps RFC-8259 single/double-escaped tokens -> raw AND cat -n gutters -> newline for role tagging & SurfaceEmb."""
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    if not hasattr(tok, "mergeable_ranks"):
        return canon_lut
    ranks = tok.mergeable_ranks
    nl_id = ranks.get(b"\n")
    for b_raw, tid in ranks.items():
        if tid >= vocab_size:
            continue
        if nl_id is not None and _RE_GUTTER_BYTES.match(b_raw):
            canon_lut[tid] = nl_id
            continue
        b_esc = rfc8259_escape_bytes(b_raw)
        if b_esc != b_raw:
            eid = ranks.get(b_esc)
            if eid is not None and eid < vocab_size:
                canon_lut[eid] = tid
                b_esc2 = rfc8259_escape_bytes(b_esc)
                e2 = ranks.get(b_esc2)
                if e2 is not None and e2 < vocab_size:
                    canon_lut[e2] = tid
    return canon_lut


# --------------------------------------------------------------------------------------------- norms & activations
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


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after EOS)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1 and eos_id >= 0:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max()) if cu.numel() > 1 else 0
    return cu, max_len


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


# --------------------------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries.
    x: [N, C], w3: [4, 1, C] where w3[lag] weights token `t - lag` (lag 0 is current token)."""
    xf = x.float()
    wf = w3.squeeze(1).float()   # [4, C]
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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / sqrt(9)` for full-attention K/V, isolated per doc.
    x: [N, KV*hd], dyn_in: [N, D], static_w3: [4, 1, KV*hd], w_proj: [KV*4, D]."""
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)   # [1, KV, hd, 4]
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)           # [4, N, C]
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


# ----------------------------------------------------------------------- Triton attention (rel-pos bias + sinks + GQA)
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
    """Fused Triton attention with GQA, per-document bounds, sliding/full masking, relative position bias (recomputed
    from `rel_states @ rel_proj.T` in backward to save ~19 GB VRAM across 24 visits), and per-token attention sinks."""

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int):
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        sinks_f = sinks.float().contiguous()
        rel_logits = F.linear(rel_states.to(q.dtype), rel_proj_w.to(q.dtype)).contiguous()   # [N, H, rel_ext]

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
        # Group-D verified cuBLAS SGEMM replacing einsum("nhd,nhr->dr")
        d_rel_proj_w = d_rel_logits.reshape(-1, ctx.rel_ext).mT.mm(
            rel_states.float().reshape(-1, rel_states.shape[-1])
        ).to(rel_proj_w.dtype)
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
    N, H, hd = q.shape
    if N == 0:
        return q.new_empty((0, H, hd))
    KV = k.shape[1]
    rep = H // KV
    scale = hd ** -0.5
    rel_logits_all = F.linear(rel_states.float(), rel_proj_w.float())   # [N, H, rel_ext]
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
    """`Inkling2LoopBlockAttentionResidual` without materializing `[N, K, D]` FP32 stacks on every sublayer.
    `normed_blocks` holds already unweighted-RMSNormed completed block states (in bf16/f32)."""
    p_norm = unweighted_rms_norm_f32(partial, eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)   # [N, K]
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale   # [Q, D]
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)            # [N, Q, K]
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass (computed once per pass).
    Returns `[L_loop, 4, N, D]` in bf16 (MessageGate re-normalizes in FP32)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)            # [N, L*4, K]
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.to(torch.bfloat16).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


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
    ls = log_scale[:, None, None]
    q_raw = F.linear(q_in, wq.to(torch.bfloat16)).view(N, H, hd)
    q = (scaled_l2_clip(q_raw, q_scale.view(H, hd), qk_clip).float() * ls).to(q_in.dtype)

    k_raw = F.linear(k_in, wk.to(torch.bfloat16))
    k_conv = dynamic_sconv(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(torch.bfloat16))
    v_conv = dynamic_sconv(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(q_in.dtype)

    sinks = F.linear(q_in, wsink.to(torch.bfloat16)).float()
    rel_raw = F.linear(q_in, wrel.to(torch.bfloat16)).view(N, H, d_rel)
    rel_states = (scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip).float() * ls).to(q_in.dtype)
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


class eval_eager_blocks:
    """Temporarily restore eager block ops for variable-length eval windows (zero torch.compile recompiles)."""

    def __enter__(self):
        global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
        self._saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
        _SLIDE_PRE = _sliding_attn_pre
        _FULL_PRE = _full_attn_pre
        _ATTN_POST = _attn_out_and_sconv
        _MLP_POST = _mlp_and_sconv
        _MSG_GATE = _msg_gate_fn
        return self

    def __exit__(self, *exc):
        global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = self._saved
        return False


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        # Block Attention Residual queries (1-D or 3-D so Adam updates them from 0.0)
        if layer_idx > 0:
            if self.is_sliding:
                self.attn_res_query = nn.Parameter(torch.zeros(D))
            else:
                self.attn_res_query = nn.Parameter(torch.zeros(3, 1, D))
        else:
            self.register_parameter("attn_res_query", None)
        self.mlp_res_query = nn.Parameter(torch.zeros(D))

        # Pre-attention & pre-MLP RMSNorm weights
        if self.is_sliding:
            self.input_layernorm = nn.Parameter(torch.ones(D))
        else:
            self.q_input_layernorm = nn.Parameter(torch.ones(D))
            self.k_input_layernorm = nn.Parameter(torch.ones(D))
            self.v_input_layernorm = nn.Parameter(torch.ones(D))
        self.post_attention_layernorm = nn.Parameter(torch.ones(D))

        # Attention projections & short causal convolutions (conv filter taps are 3-D -> Adam)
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

        # Post-sublayer short causal convolutions (3-D -> Adam)
        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        # Dense Softcapped SwiGLU FFN (replacing SparseMoeBlock per protocol)
        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        # Cross-pass message gates on looped core layers
        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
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
            q, k, v, rel_states, sinks = _FULL_PRE(
                q_in, k_in, v_in,
                self.q_proj.weight, self.q_scale,
                self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                log_scale, same1, same2, same3,
                self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
            )

        if _HAS_TRITON and q.is_cuda:
            attn_out = _InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )

        a_f32 = _ATTN_POST(attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
                           self.post_attn_sconv, same1, same2, same3)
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
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)
        self.surf_rows = None   # non-persistent train-only SurfaceEmbedding map; folded before export

    def set_surface_rows(self, rows: torch.Tensor | None):
        if rows is None:
            self.surf_rows = None
        else:
            self.surf_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)

    def embed_lookup(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surf_rows is not None and _LEX is not None:
            return _LEX.embed(ids, self.embed.weight, self.surf_rows)
        return self.embed(ids)

    @torch.no_grad()
    def fold_surface_rows(self):
        """Folds compile-away SurfaceEmbedding channels into `embed.weight` (zero inference cost)."""
        if self.surf_rows is None:
            return
        w = self.embed.weight.data
        rows = self.surf_rows.to(w.device)
        d = w.shape[1]
        c1, c2, c3 = d // 2, (3 * d) // 4, (7 * d) // 8
        folded = torch.cat([
            w[:, :c1],
            w[rows[:, 0], c1:c2],
            w[rows[:, 1], c2:c3],
            w[rows[:, 2], c3:],
        ], dim=-1).contiguous()
        self.embed.weight.data.copy_(folded)
        self.surf_rows = None

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = self.c["hidden"]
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
        # Pass 1 executes loop layers without msg_gates; passes 2..n_passes execute full loop layers + message_queries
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
            logical_non_embed_passes_1=non_emb - msg_gate_params - self.message_queries.numel(),
            logical_non_embed_passes_3=(non_emb - msg_gate_params - self.message_queries.numel()) + 2 * (loop_layer_params + self.message_queries.numel()),
            logical_non_embed_passes_5=(non_emb - msg_gate_params - self.message_queries.numel()) + 4 * (loop_layer_params + self.message_queries.numel()),
        )

    def _run_coda(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], meta, use_ckpt: bool) -> torch.Tensor:
        eps = self.c["eps"]
        loop_end = self.c["loop_end"]
        for blk in self.layers[loop_end:]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        emb_drop: float = 0.0,
    ):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        hidden_states = rms_norm(self.embed_lookup(ids), self.embed_norm, eps).to(torch.bfloat16)
        if emb_drop > 0.0 and torch.is_grad_enabled():
            hidden_states = F.dropout(hidden_states, p=emb_drop, training=True)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        use_ckpt = torch.is_grad_enabled() and self.c.get("checkpoint_loop", True)

        # Prelude layers (executed once)
        for blk in self.layers[:loop_start]:
            new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False) if use_ckpt else blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        # First pass over looped core layers
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Subsequent passes restart from prelude output and receive cross-pass messages from previous pass
        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)   # [L_loop, 4, N, D]
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)   # (q_msg, k_msg, v_msg, mlp_msg) each [N, D]
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, use_reentrant=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        out = self._run_coda(hidden_states, normed_blocks, meta, use_ckpt)
        # nanotb: on 1-pass training steps, attach a zero-valued graph link so DDP hooks & MuonH see valid 0.0 grads
        if n_passes == 1 and torch.is_grad_enabled():
            z = self.message_queries.sum() * 0.0
            for blk in self.layers[loop_start:loop_end]:
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    for p in g.parameters():
                        z = z + p.sum() * 0.0
            out = out + z.to(out.dtype)
        return out

    @torch.no_grad()
    def hidden_multi(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, pass_list=(3, 5)):
        """Shared-prefix multi-depth forward: runs Prelude + Core passes 1..max(pass_list) ONCE,
        and executes Coda at each requested pass count in `pass_list`. Returns `{p: h_p}` in bf16.
        """
        req = sorted(set(int(p) for p in pass_list))
        assert req and req[0] >= 1
        max_p = req[-1]
        req_set = set(req)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        hidden_states = rms_norm(self.embed_lookup(ids), self.embed_norm, eps).to(torch.bfloat16)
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

        outs = {}
        # Pass 1
        for blk in self.layers[loop_start:loop_end]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h
        if 1 in req_set:
            outs[1] = self._run_coda(hidden_states, list(normed_blocks), meta, False)

        # Passes 2..max_p
        for p_idx in range(2, max_p + 1):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
            if p_idx in req_set:
                outs[p_idx] = self._run_coda(hidden_states, list(normed_blocks), meta, False)

        return outs


InklingVarLoop = Inkling2Mini


class _M:
    """Spec 8.2 model object (stateless, strictly causal, zero pointer/copy-mixer/TTT overhead)."""

    def __init__(
        self,
        model: Inkling2Mini,
        tok,
        device: torch.device,
        context: int,
        num_passes: int | None = None,
        pass_weights: dict | None = None,
        eos_id: int | None = None,
    ):
        self.model, self.tok, self.device = model, tok, device
        self.bos_id = None   # training windows start anywhere in a session without an added BOS
        self.eos_id = int(eos_id) if eos_id is not None else int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self.num_passes = int(num_passes) if num_passes is not None else int(model.c.get("loop_num_passes", 3))
        self.test_time_adaptation = False
        self._is_custom_tok = isinstance(tok, CopyTikTok)
        # Normalize optional multi-depth recurrent self-ensemble weights {pass_int: weight_float}
        if pass_weights:
            pw = {int(k): float(v) for k, v in pass_weights.items() if float(v) > 1e-6}
            s = sum(pw.values())
            if s > 0 and len(pw) >= 2:
                self.pass_weights = {k: v / s for k, v in sorted(pw.items())}
            elif s > 0 and len(pw) == 1:
                self.num_passes = next(iter(pw.keys()))
                self.pass_weights = None
            else:
                self.pass_weights = None
        else:
            self.pass_weights = None

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self._is_custom_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self._is_custom_tok:
            return self.tok.decode(ids)
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self._is_custom_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        W = self.model.lm_head.weight.to(torch.bfloat16)
        N = B * T
        V = W.shape[0]

        if not self.pass_weights:
            # Fast single-depth BF16 output (sr-53 #f4dc703 verified bit-identical judge bits)
            h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
            out = torch.empty(N, V, dtype=torch.bfloat16, device=self.device)
            for i in range(0, N, 4096):
                out[i:i + 4096] = h[i:i + 4096] @ W.t()
            return out.view(B, T, V)

        # Shared-prefix multi-depth recurrent probability self-ensemble (strictly causal & stateless)
        pass_list = sorted(self.pass_weights.keys())
        h_map = self.model.hidden_multi(ids.flatten(), cu, mx, pass_list=pass_list)
        log_ws = [math.log(self.pass_weights[p]) for p in pass_list]
        out = torch.empty(N, V, dtype=torch.float32, device=self.device)
        for i in range(0, N, 2048):
            j = min(N, i + 2048)
            acc = None
            for p, lw in zip(pass_list, log_ws):
                lg = (h_map[p][i:j] @ W.t()).float()
                term = F.log_softmax(lg, dim=-1) + lw
                acc = term if acc is None else torch.logaddexp(acc, term)
            out[i:j] = acc
        return out.view(B, T, V)


def load(out_dir: str, device, passes: int | None = None, num_passes: int | None = None):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    mc = cfg["model"]
    dev = torch.device(device)
    chosen = passes if passes is not None else num_passes
    pass_weights = None
    if chosen is None:
        env_p = os.environ.get("INKLING_PASSES", "").strip()
        if env_p:
            chosen = int(env_p)
        else:
            pass_weights = cfg.get("inference", {}).get("pass_weights")
            chosen = int(cfg.get("inference", {}).get("num_passes", mc.get("loop_num_passes", 3)))

    ckpt_path = os.path.join(out_dir, "model.pt")
    sd = torch.load(ckpt_path, map_location=dev, weights_only=True)
    try:
        with torch.device("meta"):
            model = InklingVarLoop(mc)
        model.load_state_dict(sd, assign=True)
        model = model.to(dev)
    except Exception:
        model = InklingVarLoop(mc).to(dev)
        model.load_state_dict(sd)
    model.eval()

    custom_tok_path = os.path.join(out_dir, "custom_tok.json")
    if os.path.isfile(custom_tok_path):
        tok = CopyTikTok.load(custom_tok_path)
        eos_id = tok.eos_id
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))
        eos_id = int(mc.get("eos_id", EOS_ID))
    return _M(model, tok, dev, int(mc["seq_len"]), num_passes=int(chosen), pass_weights=pass_weights, eos_id=eos_id)
