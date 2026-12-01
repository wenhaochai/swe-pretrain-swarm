"""Causal Segment `EMO-Inkling-2` (`sr-14`, Group A).

Pure static causal trunk combining:
  1. Thinking Machines Lab's looped `Inkling 2 Mini` architecture (`/opt/start/arch/inkling_2_mini`):
     - 12 physical layers = 3 prelude (`0..2`, 1 pass) + 6 looped core (`3..8`, 3 passes) + 3 post-loop (`9..11`, 1 pass)
       = 24 logical layer visits per token (`5:1` sliding-1024 / full-32K attention),
     - Group D's verified SM90 fused Block Attention Residual (`inkling_attnres`) and fused Relative-Lag-Bias + Sink
       Attention (`inkling_attn_fused`, `0` register spills on `sm_90`),
     - Causal 4-tap static & dynamic short convolutions (`sconv`), `scaled_l2_clip` on Q & relative states,
       logarithmic length scaling on full-attention layers, sigmoid attention output gate, and cross-pass rank-16
       `MessageGate`s restarting each loop pass from prelude states.
  2. Causal Document-Segment `EMO` Mixture-of-Experts (`Wang, Bhagia & Min 2026`, `arXiv:2605.06663`):
     - `first_k_dense = 3` prelude layers use dense Softcapped SwiGLU (`inter`),
     - Physical layers `3..11` (`9` physical MoE layers = `21` logical MoE visits) use `1` shared Softcapped SwiGLU
       expert + `Top-2 / E = 8` routed Softcapped SwiGLU specialists via PyTorch 2.10 native `torch._grouped_mm`,
     - Zero-sync, cumsum-free, strictly causal `B_emo = 256`-token completed-segment prefix-mean router isolated at
       `<|endoftext|>` document boundaries, with pass-specific router heads on looped core layers and auxiliary-loss-free
       `expert_bias` load balancing.
  3. Lossless `CopyTikTok` (`IsoHomoCopyTikTok V=32,768`) + Spec 8.2 `load(out_dir, device)` returning 3D `(B, T, V)`
     float32 logits with exact `0.0` `causal_check` and `stateless_probe_check` invariance (`0` pointer / copy / TTA).
"""
import base64
import json
import math
import os

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import inkling_attn_fused as AF
import inkling_attnres as AR

# IsoHomoCopyTikTok regex (`sr-30/noptr-trunk`):
#   1. Collapses `cat -n` / `nl` line-number gutters (`\n    43\t`) into single tokens without absorbing code indent.
#   2. Isolates RFC-8259 JSON single/double escapes (`\n`, `\"`, `\\`) so tool_args escape boundaries align with code.
ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

CONFIG = dict(
    arch="emo_inkling2",
    vocab=32768,
    bos_id=32756,
    eos_id=32757,
    hidden=768,
    inter=1536,
    layers=12,
    heads=12,
    kv_heads=4,
    head_dim=64,
    sliding_window_size=1024,
    sliding_rel_extent=256,
    d_rel=16,
    rel_extent=1024,
    log_scaling_n_floor=8192,
    log_scaling_alpha=0.1,
    qk_l2_clip_threshold=16.0,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    sconv_init_std=0.02,
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=16,
    checkpoint_loop=True,
    eps=1e-6,
    seq_len=32768,
    # Causal Segment EMO (`emo_experts = 0` recovers pure Dense Inkling-2 ablation)
    first_k_dense=3,
    emo_experts=8,
    emo_top_k=2,
    emo_shared_inter=512,
    emo_expert_inter=512,
    emo_seg_len=256,
    emo_route_scale=1.0,
    emo_dropout=0.0,
)


# --------------------------------------------------------------------------------------------- lossless BPE tokenizer
class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) UTF-8 character offsets."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
    ):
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
            name="iso_homo_copy_tiktok",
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


# ---------------------------------------------------------------------------- document & causal EMO segment indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and strictly after eos_id)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max()) if B * T > 0 else 0
    return cu, max_len


def doc_boundaries_np(ids_2d: np.ndarray, eos_id: int):
    """Pure NumPy `cu_seqlens` (`int32`) + `max_len` for zero-CUDA-call background CPU prefetching."""
    B, T = ids_2d.shape
    if B * T == 0:
        return np.zeros(1, dtype=np.int32), 0
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = np.flatnonzero(starts.reshape(-1)).astype(np.int32)
    cu = np.empty(len(pos) + 1, dtype=np.int32)
    cu[:-1] = pos
    cu[-1] = B * T
    max_len = int(np.max(cu[1:] - cu[:-1])) if len(cu) > 1 else 0
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float, emo_seg_len: int):
    """Precompute per-token document bounds, log-position scale, 3-lag conv masks, and zero-sync causal EMO metadata."""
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

    # Zero-sync, static-shape, strictly causal completed-segment metadata (`K1 = max(1, N // B_emo) + 1`).
    # By Pigeonhole Principle, completed disjoint `B_emo`-token single-document intervals inside `[0, N)` number <= N // B_emo.
    idx64 = idx.to(torch.int64)
    ds64 = doc_start.to(torch.int64)
    pos64 = idx64 - ds64
    B_emo = int(emo_seg_len)
    K_pad = max(1, n_tokens // B_emo)
    K1 = K_pad + 1
    if n_tokens >= B_emo:
        end_tok = (idx64 + (B_emo - 1)).clamp(max=max(0, n_tokens - 1))
        is_comp_start = ((pos64 % B_emo) == 0) & ((idx64 + B_emo) <= n_tokens) & (ds64[end_tok] == ds64)
        cum_comp = torch.cumsum(is_comp_start.to(torch.int64), dim=0)
        scatter_slot = torch.where(is_comp_start, cum_comp, torch.zeros_like(cum_comp))
        chunk_starts = torch.zeros(K1, device=device, dtype=torch.int64)
        chunk_starts.scatter_(0, scatter_slot, idx64)
        chunk_doc = torch.full((K1,), -1, device=device, dtype=torch.int64)
        chunk_doc.scatter_(0, scatter_slot, ds64)
        chunk_doc[0] = -2
        gather_idx = (
            chunk_starts[:, None] + torch.arange(B_emo, device=device, dtype=torch.int64)[None, :]
        ).clamp(max=max(0, n_tokens - 1))
        k_idx = torch.arange(K1, device=device, dtype=torch.int64)
        same_doc_mk = (
            (chunk_doc[:, None] == chunk_doc[None, :])
            & (chunk_doc[:, None] >= 0)
            & (k_idx[None, :] <= k_idx[:, None])
            & (k_idx[None, :] >= 1)
        )
        w_prefix = same_doc_mk.float()
        w_prefix = w_prefix / w_prefix.sum(dim=-1, keepdim=True).clamp(min=1.0)
        c_idx = pos64 // B_emo
        prev_chunk_start = (ds64 + (c_idx - 1) * B_emo).clamp(min=0, max=max(0, n_tokens - 1))
        tok_slot = torch.where(pos64 >= B_emo, cum_comp[prev_chunk_start], torch.zeros_like(pos64))
    else:
        gather_idx = torch.zeros((K1, B_emo), device=device, dtype=torch.int64)
        w_prefix = torch.zeros((K1, K1), device=device, dtype=torch.float32)
        tok_slot = torch.zeros((n_tokens,), device=device, dtype=torch.int64)

    emo_meta = (tok_slot, gather_idx, w_prefix)
    return doc_start, doc_end, log_scale, same1, same2, same3, emo_meta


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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / 3` for full-attention K/V, isolated per doc."""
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
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


# ---------------------------------------------------------------------------- Block AttnRes & Cross-Pass Message Gate
def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """`Inkling2LoopMessageAttentionResidual` across all loop layers for one pass (computed once per pass)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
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


# ------------------------------------------------------------------------------------------ Sublayer stages & EMO MoE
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


class _ContigGrad(torch.autograd.Function):
    """Guarantees contiguous `grad_output` into ATen `torch._grouped_mm` C++ backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad.contiguous()


def _grouped_mm_safe(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _ContigGrad.apply(torch._grouped_mm(x.contiguous(), w.contiguous(), offs=offs))


def _softcap_swiglu_fn(gate_bf16: torch.Tensor, up_bf16: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g = gate_bf16.float()
    u = up_bf16.float()
    return (softcap(g, gate_cap) * torch.sigmoid(g) * softcap(u, up_cap)).to(torch.bfloat16)


def _emo_grouped_experts_fn(
    h_bf16: torch.Tensor,
    top_e: torch.Tensor,
    top_w: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    gate_cap: float,
    up_cap: float,
    dropout_p: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatches `N * K` token-expert pairs via SM90 `torch._grouped_mm` with contiguous 16B-aligned strides."""
    N, D = h_bf16.shape
    E = w_gate.shape[0]
    K = top_e.shape[1]
    flat_e = top_e.reshape(-1)
    flat_w = top_w.reshape(-1)
    perm = torch.argsort(flat_e, stable=True)
    tok_idx = torch.div(perm, K, rounding_mode="floor")
    x_perm = h_bf16.index_select(0, tok_idx).contiguous()
    counts = torch.bincount(flat_e, minlength=E)
    offs = counts.cumsum(0).to(torch.int32)

    gate_b = _grouped_mm_safe(x_perm, w_gate.to(torch.bfloat16), offs)
    up_b = _grouped_mm_safe(x_perm, w_up.to(torch.bfloat16), offs)
    act = _SOFTCAP_SWIGLU(gate_b, up_b, gate_cap, up_cap)
    if training and dropout_p > 0.0:
        act = F.dropout(act, p=dropout_p, training=True)
    y_perm = _grouped_mm_safe(act, w_down.to(torch.bfloat16), offs)
    w_perm = flat_w.index_select(0, perm).unsqueeze(-1)
    y_weighted = (y_perm.float() * w_perm).to(torch.bfloat16).contiguous()

    out = torch.zeros((N, D), device=h_bf16.device, dtype=torch.bfloat16)
    out.index_add_(0, tok_idx, y_weighted)
    return out, counts


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MSG_GATE = _msg_gate_fn
_SOFTCAP_SWIGLU = _softcap_swiglu_fn


def compile_blocks(**kw):
    """Compile fixed-shape projection/norm/short-conv/gate/SwiGLU stages on CUDA; Triton & grouped_mm run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU
    for _attr, _lim in (
        ("cache_size_limit", 64),
        ("recompile_limit", 64),
        ("accumulated_cache_size_limit", 512),
        ("accumulated_recompile_limit", 512),
    ):
        if hasattr(torch._dynamo.config, _attr):
            setattr(torch._dynamo.config, _attr, max(_lim, int(getattr(torch._dynamo.config, _attr))))
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _SOFTCAP_SWIGLU = torch.compile(_softcap_swiglu_fn, **kw)


class CausalSegmentEMOMLP(nn.Module):
    """Causal Document-Segment `EMO` (`1` shared Softcapped SwiGLU + `Top-K / E` Softcapped SwiGLU specialists)."""

    def __init__(self, c: dict, num_passes: int):
        super().__init__()
        D = c["hidden"]
        E = int(c["emo_experts"])
        K = int(c["emo_top_k"])
        I_sh = int(c["emo_shared_inter"])
        I_exp = int(c["emo_expert_inter"])
        self.D, self.E, self.K = D, E, K
        self.I_sh, self.I_exp = I_sh, I_exp
        self.num_passes = int(num_passes)
        self.route_scale = float(c.get("emo_route_scale", 1.0))
        self.dropout_p = float(c.get("emo_dropout", 0.0))
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])

        # Shared always-on Softcapped SwiGLU expert (2D -> MuonH)
        self.sh_gate = nn.Linear(D, I_sh, bias=False)
        self.sh_up = nn.Linear(D, I_sh, bias=False)
        self.sh_down = nn.Linear(I_sh, D, bias=False)

        # Specialist experts (3D [E, r, c] -> batched orthogonalized MuonH with specialist WD)
        self.w_gate = nn.Parameter(torch.empty(E, D, I_exp))
        self.w_up = nn.Parameter(torch.empty(E, D, I_exp))
        self.w_down = nn.Parameter(torch.empty(E, I_exp, D))

        # Pass-specific Causal-Segment router (3D / 2D tagged -> AdamW) + auxiliary-loss-free bias buffer
        self.router_w = nn.Parameter(torch.empty(self.num_passes, E, D))
        self.bos_router_logits = nn.Parameter(torch.zeros(self.num_passes, E))
        self.register_buffer("expert_bias", torch.zeros(self.num_passes, E, dtype=torch.float32))
        self.register_buffer("_last_counts", torch.zeros(self.num_passes, E, dtype=torch.int64), persistent=False)

    def forward(
        self,
        mlp_in_f32: torch.Tensor,
        ln_w: torch.Tensor,
        pm_sconv_w: torch.Tensor,
        same1: torch.Tensor,
        same2: torch.Tensor,
        same3: torch.Tensor,
        emo_meta: tuple,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        p = min(int(pass_idx), self.num_passes - 1)
        h = rms_norm_f32(mlp_in_f32, ln_w, self.eps).to(torch.bfloat16)
        tok_slot, gather_idx, w_prefix = emo_meta

        # Shared expert branch
        sh_g = F.linear(h, self.sh_gate.weight.to(torch.bfloat16))
        sh_u = F.linear(h, self.sh_up.weight.to(torch.bfloat16))
        sh_act = _SOFTCAP_SWIGLU(sh_g, sh_u, self.gate_cap, self.up_cap)
        sh_out = F.linear(sh_act, self.sh_down.weight.to(torch.bfloat16))

        # Strictly causal completed-segment prefix-mean router (`K1 = (N // 256) + 1 <= 129` rows -> tiny GEMM!)
        chunk_means = h[gather_idx].float().mean(dim=1)                  # [K1, D]
        prefix_means = torch.matmul(w_prefix, chunk_means)               # [K1, D]
        prefix_normed = F.rms_norm(prefix_means, (self.D,), eps=self.eps)
        seg_logits = F.linear(prefix_normed, self.router_w[p].float())   # [K1, E]
        seg_logits = torch.cat([self.bos_router_logits[p : p + 1].float(), seg_logits[1:]], dim=0)

        scores = torch.sigmoid(seg_logits)                               # [K1, E]
        sel_scores = scores + self.expert_bias[p].unsqueeze(0)
        _, seg_top_e = torch.topk(sel_scores, k=self.K, dim=-1)          # [K1, K]
        seg_top_w = torch.gather(scores, dim=-1, index=seg_top_e)        # [K1, K]
        seg_top_w = (seg_top_w / (seg_top_w.sum(dim=-1, keepdim=True) + 1e-9)) * self.route_scale

        top_e = seg_top_e.index_select(0, tok_slot)                      # [N, K]
        top_w = seg_top_w.index_select(0, tok_slot)                      # [N, K]

        if self.training:
            routed_out, counts = _emo_grouped_experts_fn(
                h, top_e, top_w, self.w_gate, self.w_up, self.w_down,
                self.gate_cap, self.up_cap, self.dropout_p, True,
            )
            self._last_counts[p].copy_(counts.detach())
        else:
            # Row-independent FP32/BF16 evaluation guarantees bitwise `0.0` `causal_check` & `stateless_probe_check`
            N = h.shape[0]
            tok_w_full = torch.zeros((N, self.E), device=h.device, dtype=torch.float32)
            tok_w_full.scatter_add_(1, top_e, top_w)
            acc = torch.zeros((N, self.D), device=h.device, dtype=torch.float32)
            wg_b = self.w_gate.to(torch.bfloat16)
            wu_b = self.w_up.to(torch.bfloat16)
            wd_b = self.w_down.to(torch.bfloat16)
            for e in range(self.E):
                ge = torch.matmul(h, wg_b[e]).float()
                ue = torch.matmul(h, wu_b[e]).float()
                ae = (softcap(ge, self.gate_cap) * torch.sigmoid(ge) * softcap(ue, self.up_cap)).to(torch.bfloat16)
                ye = torch.matmul(ae, wd_b[e]).float()
                acc = acc + tok_w_full[:, e : e + 1] * ye
            routed_out = acc.to(torch.bfloat16)

        total_out = (sh_out.float() + routed_out.float()).to(torch.bfloat16)
        return static_sconv(total_out, pm_sconv_w, same1, same2, same3).float()


# --------------------------------------------------------------------------------------------- Decoder Block & Trunk
class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.use_emo = (int(c.get("emo_experts", 0)) > 0) and (layer_idx >= int(c.get("first_k_dense", 3)))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = int(c.get("sliding_rel_extent", rel_ext)) if self.is_sliding else int(rel_ext)
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]

        # Block Attention Residual queries (1D or 3D -> AdamW updates them cleanly from 0.0)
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

        # Attention projections & short causal convolutions (conv filter taps are 3D -> AdamW)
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
        self.rel_proj = nn.Linear(d_rel, self.rel_ext, bias=False)

        # Post-sublayer short causal convolutions (3D -> AdamW)
        self.post_attn_sconv = nn.Parameter(torch.zeros(sconv, 1, D))
        self.post_mlp_sconv = nn.Parameter(torch.zeros(sconv, 1, D))

        # FFN: Prelude uses dense Softcapped SwiGLU; Core + Post-loop use Causal-Segment EMO MoE
        if self.use_emo:
            n_router_passes = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.emo = CausalSegmentEMOMLP(c, num_passes=n_router_passes)
        else:
            self.gate_proj = nn.Linear(D, I, bias=False)
            self.up_proj = nn.Linear(D, I, bias=False)
            self.down_proj = nn.Linear(I, D, bias=False)

        # Cross-pass message gates on looped core layers
        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        normed_blocks: list[torch.Tensor],
        messages,
        meta,
        pass_idx: int = 0,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, emo_meta = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else AR.block_attn_res(
                normed_blocks, hidden_states, self.attn_res_query, self.eps
            )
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
            )
        else:
            if self.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = AR.block_attn_res(normed_blocks, hidden_states, self.attn_res_query, self.eps)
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
            )

        attn_out = AF.inkling_attn_fused(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
        )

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

        m_in = AR.block_attn_res(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])

        if self.use_emo:
            m_f32 = self.emo(
                m_in, self.post_attention_layernorm, self.post_mlp_sconv,
                same1, same2, same3, emo_meta, pass_idx=pass_idx,
            )
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            )
        return (residual + m_f32).to(dtype), normed_br


class EMOInkling2(nn.Module):
    def __init__(self, c=CONFIG):
        super().__init__()
        self.c = dict(CONFIG)
        self.c.update(c)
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
            if blk.use_emo:
                emo = blk.emo
                emo.w_gate.copy_(tn(emo.w_gate.shape) / math.sqrt(emo.D))
                emo.w_up.copy_(tn(emo.w_up.shape) / math.sqrt(emo.D))
                emo.w_down.copy_(tn(emo.w_down.shape) / math.sqrt(emo.I_exp))
                emo.router_w.copy_(tn(emo.router_w.shape) * (0.5 / math.sqrt(emo.D)))
                emo.bos_router_logits.zero_()
                emo.expert_bias.zero_()
                emo._last_counts.zero_()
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

    def param_counts(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        inactive_per_emo = 0
        for blk in self.layers:
            if blk.use_emo:
                emo = blk.emo
                inactive_per_emo += (emo.E - emo.K) * 3 * emo.D * emo.I_exp
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            non_embed_params=non_emb,
            active_non_embed_params=non_emb - inactive_per_emo,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int = 0,
        num_passes: int | None = None,
    ) -> torch.Tensor:
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        doc_start, doc_end, log_scale, same1, same2, same3, emo_meta = build_doc_meta(
            cu_seqlens,
            ids.numel(),
            self.c["log_scaling_n_floor"],
            self.c["log_scaling_alpha"],
            self.c.get("emo_seg_len", 256),
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, emo_meta)

        hidden_states = rms_norm(self.embed(ids), self.embed_norm, eps).to(torch.bfloat16)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        # Prelude layers (executed once)
        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        # Pass 0 over looped core layers
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Passes 1..n_passes-1 restart from prelude output and receive cross-pass messages from previous pass
        for pass_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta, pass_idx, use_reentrant=False
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, pass_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop layers (executed once)
        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = AR.block_attn_res(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(torch.bfloat16)


# --------------------------------------------------------------------------------------------- Spec 8.2 Model Wrapper
class _M:
    """Spec 8.2 strictly causal, stateless pure-trunk scorer."""

    def __init__(self, model: EMOInkling2, tok: CopyTikTok, device: torch.device, context: int, num_passes: int | None = None):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = None  # training windows begin anywhere in a trajectory without prepending BOS
        self.eos_id = int(model.c["eos_id"])
        self.context = int(context)
        self.num_passes = num_passes

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str) -> list:
        return self.tok.encode(text)

    def detokenize(self, ids) -> str:
        return self.tok.decode(ids)

    def token_offsets(self, text: str) -> list:
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context
        if B * T == 0:
            return torch.empty((B, T, self.model.c["vocab"]), dtype=torch.float32, device=self.device)
        cu, mx = doc_boundaries(ids, self.eos_id)
        if self.device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
        else:
            h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
        W = self.model.lm_head.weight.to(torch.bfloat16)
        out = torch.empty((B * T, W.shape[0]), dtype=torch.float32, device=self.device)
        for i in range(0, B * T, 4096):
            out[i : i + 4096] = (h[i : i + 4096].to(torch.bfloat16) @ W.t()).float()
        return out.view(B, T, -1)


def load(out_dir: str, device="cuda", num_passes: int | None = None) -> _M:
    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    m_cfg = cfg["model"]
    dev = torch.device(device)
    model = EMOInkling2(m_cfg).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd, strict=True)
    model.eval()
    tok = CopyTikTok.load(os.path.join(out_dir, "tokenizer.json"))
    return _M(model, tok, dev, m_cfg["seq_len"], num_passes=num_passes)
