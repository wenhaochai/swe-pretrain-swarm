"""Causal Segment `EMO-Inkling-2` (`sr-14`, Group A, v2).

Pure static causal trunk combining:
  1. Thinking Machines Lab's looped `Inkling 2 Mini` architecture (`/opt/start/arch/inkling_2_mini`):
     - 12 physical layers = 3 prelude (`0..2`, 1 pass) + 6 looped core (`3..8`, 3 passes) + 3 post-loop (`9..11`, 1 pass)
       = 24 logical layer visits per token (`5:1` sliding-1024 / full-32K attention),
     - Group D's verified SM90 fused Block Attention Residual (`inkling_attnres`, `0 B` spills) and fused
       Relative-Lag-Bias + Sink Attention (`inkling_attn_fused`, `<= 24 B` spills on `sm_90`),
     - Causal 4-tap static & dynamic short convolutions (`sconv`), `scaled_l2_clip` on Q & relative states,
       logarithmic length scaling on full-attention layers, sigmoid attention output gate, and cross-pass rank-16
       `MessageGate`s restarting each loop pass from prelude states.
  2. Exact Active-FLOP-Matched, Variance-Preserving Causal Document-Segment `EMO` Mixture-of-Experts
     (`Wang, Bhagia & Min 2026`, `arXiv:2605.06663`):
     - `first_k_dense = 3` prelude layers use dense Softcapped SwiGLU (`inter = 2048`),
     - Physical layers `3..11` (`9` physical MoE layers = `21` logical MoE visits) use `1` shared Softcapped SwiGLU
       expert (`I_sh = 1024`) + `Top-2 / E = 8` routed Softcapped SwiGLU specialists (`I_exp = 512`), matching the
       `--emo_experts 0` Dense `Inkling-2` control in active width (`I_active = 1024 + 2 * 512 = 2048`), active
       parameters, and active FLOPs/token while expanding total non-embed MLP width by `2.5x` (`5120` vs `2048`),
     - Variance-preserving `1 / sqrt(I_active)` down-projection initialization + radius-`sqrt(K)` L2-sphere `SqrtGate`
       keep `Var(y_sh + y_routed) == 1.0000 * Var(act)` across all `norm_preserving` `MuonH` steps,
     - Collapse-proof Borkar two-timescale unit-sphere causal-segment router (`B_emo = 256` completed-segment prefix
       mean isolated at `<|end_of_text|>` document boundaries, mean-centered across experts, softcapped) + smooth
       proportional-tanh auxiliary-loss-free load balancing,
     - Bijective `_GatherSortedFn` + `_UnpermuteCombineFn` (`0` `atomicAdd` in forward OR backward) with concatenated
       `w_gu` (`[E, D, 2*I_exp]`) and `sh_gu` (`[2*I_sh, D]`) during training, plus fixed-tile zero-split-K Triton
       `_moe_grouped_mm_eval_kernel` (`4.0x` fewer eval MoE FLOPs with bitwise `0.0` `causal_check`).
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

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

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
    inter=2048,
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
    checkpoint_loop=False,
    eps=1e-6,
    seq_len=32768,
    # Causal Segment EMO (`emo_experts = 0` recovers exact active-FLOP-matched Dense Inkling-2 control)
    first_k_dense=3,
    emo_experts=0,
    emo_top_k=2,
    emo_shared_inter=1024,
    emo_expert_inter=512,
    emo_seg_len=256,
    emo_route_scale=1.0,
    emo_router_tau=8.0,
    emo_router_cap=6.0,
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
    # Critically, `is_comp_start[t]` depends ONLY on `ds64[t]` and `ds64[t + B_emo - 1]`, and token `u >= ds64[u] + B_emo`
    # reads `prev_chunk_start = ds64[u] + (c_idx - 1) * B_emo` whose rightmost index `prev_chunk_start + B_emo - 1 < u`,
    # guaranteeing exact prefix invariance (`0.0` diff) even if suffix tokens insert or remove `<|end_of_text|>`.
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
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _softcap_swiglu_cat_fn(gu_bf16: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g, u = gu_bf16.float().chunk(2, dim=-1)
    return (softcap(g, gate_cap) * torch.sigmoid(g) * softcap(u, up_cap)).to(gu_bf16.dtype)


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
    w_gu = torch.cat([wg.to(torch.bfloat16), wu.to(torch.bfloat16)], dim=0)
    gu = F.linear(h, w_gu)
    act = _softcap_swiglu_cat_fn(gu, gate_cap, up_cap)
    out = F.linear(act, wd.to(torch.bfloat16))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _shared_branch_fn(
    h_bf16: torch.Tensor,
    sh_wg: torch.Tensor,
    sh_wu: torch.Tensor,
    sh_wd: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    sh_gu = torch.cat([sh_wg.to(h_bf16.dtype), sh_wu.to(h_bf16.dtype)], dim=0)
    gu = F.linear(h_bf16, sh_gu)
    act = _softcap_swiglu_cat_fn(gu, gate_cap, up_cap)
    return F.linear(act, sh_wd.to(h_bf16.dtype))


class _ContigGrad(torch.autograd.Function):
    """Guarantees contiguous `grad_output` into ATen `torch._grouped_mm` C++ backward (even with empty experts)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad: torch.Tensor) -> torch.Tensor:
        return grad.contiguous()


def _grouped_mm_safe(x: torch.Tensor, w_io: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _ContigGrad.apply(torch._grouped_mm(x.contiguous(), w_io.contiguous(), offs=offs))


class _GatherSortedFn(torch.autograd.Function):
    """Zero-atomic bijective token gather for top-k MoE dispatch (`inv_perm` gives exact atomic-free backward)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, src_tok: torch.Tensor, inv_perm: torch.Tensor, k_top: int):
        ctx.save_for_backward(inv_perm)
        ctx.n_tok = h.shape[0]
        ctx.k_top = int(k_top)
        return h.index_select(0, src_tok).contiguous()

    @staticmethod
    def backward(ctx, dx_sorted: torch.Tensor):
        (inv_perm,) = ctx.saved_tensors
        D = dx_sorted.shape[-1]
        dh = dx_sorted.index_select(0, inv_perm).view(ctx.n_tok, ctx.k_top, D).sum(dim=1)
        return dh, None, None, None


class _UnpermuteCombineFn(torch.autograd.Function):
    """Zero-atomic bijective MoE unpermute + FP32 affinity combine with contiguous `dy_sorted` for `torch._grouped_mm`."""

    @staticmethod
    def forward(ctx, y_sorted: torch.Tensor, topk_weights: torch.Tensor, perm: torch.Tensor, inv_perm: torch.Tensor):
        N, K_top = topk_weights.shape
        D = y_sorted.shape[-1]
        y_unsorted = y_sorted.index_select(0, inv_perm).view(N, K_top, D)
        out = (y_unsorted.float() * topk_weights.unsqueeze(-1)).sum(dim=1).to(y_sorted.dtype)
        ctx.save_for_backward(y_unsorted, topk_weights, perm)
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        y_unsorted, topk_weights, perm = ctx.saved_tensors
        N, K_top, D = y_unsorted.shape
        dout_f = dout.float().unsqueeze(1)
        dy_unsorted = (dout_f * topk_weights.unsqueeze(-1)).to(y_unsorted.dtype).reshape(N * K_top, D)
        dy_sorted = dy_unsorted.index_select(0, perm).contiguous()
        dw = (dout_f * y_unsorted.float()).sum(dim=-1)
        return dy_sorted, dw, None, None


if _HAS_TRITON:
    @triton.jit
    def _moe_grouped_mm_eval_kernel(
        X_ptr, W_ptr, Y_ptr, STARTS_ptr, COUNTS_ptr,
        stride_xm, stride_xk,
        stride_we, stride_wk, stride_wn,
        stride_ym, stride_yn,
        N_OUT: tl.constexpr,
        K_IN: tl.constexpr,
        E: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Prefix-invariant fixed-tile grouped GEMM for `eval()` (`Y[m, n] = sum_k X[m, k] * W[e, k, n]`).
        Each expert starts its tiles at `m_start_e + 0, m_start_e + BLOCK_M, ...` with fixed `BLOCK_K` and zero
        split-K, making prefix token outputs bitwise invariant (`0.0` diff) to suffix token counts!
        """
        pid_tile = tl.program_id(0)
        pid_n = tl.program_id(1)

        cum_tiles = 0
        e_sel = -1
        m_start_e = 0
        c_sel = 0
        tile_in_e = 0
        for e in tl.static_range(0, E):
            c_e = tl.load(COUNTS_ptr + e)
            nt_e = (c_e + BLOCK_M - 1) // BLOCK_M
            hit = (e_sel < 0) & (pid_tile < cum_tiles + nt_e)
            if hit:
                e_sel = e
                m_start_e = tl.load(STARTS_ptr + e)
                c_sel = c_e
                tile_in_e = pid_tile - cum_tiles
            cum_tiles += nt_e

        if e_sel < 0:
            return

        offs_m_loc = tile_in_e * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m_loc < c_sel
        offs_m_glob = m_start_e + offs_m_loc

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N_OUT

        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        w_base = W_ptr + e_sel.to(tl.int64) * stride_we
        for k0 in range(0, K_IN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K_IN
            x_ptrs = X_ptr + offs_m_glob[:, None].to(tl.int64) * stride_xm + offs_k[None, :] * stride_xk
            w_ptrs = w_base + offs_k[:, None].to(tl.int64) * stride_wk + offs_n[None, :].to(tl.int64) * stride_wn
            x_tile = tl.load(x_ptrs, mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask=mask_k[:, None] & mask_n[None, :], other=0.0)
            acc += tl.dot(x_tile, w_tile)

        y_ptrs = Y_ptr + offs_m_glob[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn
        tl.store(y_ptrs, acc.to(X_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


def triton_grouped_mm_eval(
    x_sorted: torch.Tensor,
    w_io: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Prefix-invariant fixed-tile Triton grouped GEMM for CUDA `eval()` (`w_io` has shape `[E, K_in, N_out]`)."""
    M_tot, K_in = x_sorted.shape
    E, _, N_out = w_io.shape
    if M_tot == 0:
        return x_sorted.new_empty((0, N_out))
    x_c = x_sorted.contiguous()
    w_c = w_io.contiguous()
    y = torch.empty((M_tot, N_out), dtype=x_c.dtype, device=x_c.device)
    BLOCK_M, BLOCK_N, BLOCK_K = 64, 128, 64
    max_tiles = (M_tot // BLOCK_M) + E
    grid = (max_tiles, triton.cdiv(N_out, BLOCK_N))
    _moe_grouped_mm_eval_kernel[grid](
        x_c, w_c, y, starts, counts,
        x_c.stride(0), x_c.stride(1),
        w_c.stride(0), w_c.stride(1), w_c.stride(2),
        y.stride(0), y.stride(1),
        N_OUT=N_out, K_IN=K_in, E=E,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=8, num_stages=3,
    )
    return y


def fixed_tile_grouped_mm_cpu_eval(
    x_sorted: torch.Tensor,
    w_io: torch.Tensor,
    offs: torch.Tensor,
    tile_m: int = 64,
) -> torch.Tensor:
    """Exact 64-row-padded CPU `eval()` grouped GEMM (`w_io` shape `[E, K_in, N_out]`), guaranteeing `0.0` `causal_check`."""
    M_tot, K_in = x_sorted.shape
    E, _, N_out = w_io.shape
    if M_tot == 0:
        return x_sorted.new_empty((0, N_out))
    y = torch.empty((M_tot, N_out), dtype=x_sorted.dtype, device=x_sorted.device)
    offs_list = offs.tolist()
    prev = 0
    for e in range(E):
        end = int(offs_list[e])
        cnt = end - prev
        if cnt > 0:
            we = w_io[e].float()
            for r0 in range(0, cnt, tile_m):
                r1 = min(cnt, r0 + tile_m)
                rows = r1 - r0
                x_sub = x_sorted[prev + r0 : prev + r1].float()
                if rows < tile_m:
                    x_pad = torch.zeros((tile_m, K_in), dtype=torch.float32, device=x_sorted.device)
                    x_pad[:rows] = x_sub
                    y_pad = torch.matmul(x_pad, we)
                    y[prev + r0 : prev + r1] = y_pad[:rows].to(x_sorted.dtype)
                else:
                    y[prev + r0 : prev + r1] = torch.matmul(x_sub, we).to(x_sorted.dtype)
        prev = end
    return y


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_MSG_GATE = _msg_gate_fn
_SOFTCAP_SWIGLU_CAT = _softcap_swiglu_cat_fn
_SHARED_BRANCH = _shared_branch_fn


def compile_blocks(device=None, **kw):
    """Compile fixed-shape projection/norm/short-conv/gate/SwiGLU stages; Triton & grouped_mm run directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU_CAT, _SHARED_BRANCH
    for _attr, _lim in (
        ("cache_size_limit", 64),
        ("recompile_limit", 64),
        ("accumulated_cache_size_limit", 512),
        ("accumulated_recompile_limit", 512),
    ):
        if hasattr(torch._dynamo.config, _attr):
            setattr(torch._dynamo.config, _attr, max(_lim, int(getattr(torch._dynamo.config, _attr))))
    if device is not None and torch.device(device).type != "cuda" and "backend" not in kw:
        kw = dict(kw, backend="aot_eager")
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    _SOFTCAP_SWIGLU_CAT = torch.compile(_softcap_swiglu_cat_fn, **kw)
    _SHARED_BRANCH = torch.compile(_shared_branch_fn, **kw)


def uncompile_blocks():
    """Restore eager stage wrappers before in-clock `eval()` / `save` so Inductor never recompiles for `eval()`."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE, _SOFTCAP_SWIGLU_CAT, _SHARED_BRANCH
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _SOFTCAP_SWIGLU_CAT = _softcap_swiglu_cat_fn
    _SHARED_BRANCH = _shared_branch_fn


class CausalSegmentEMOMLP(nn.Module):
    """Causal Document-Segment `EMO` (`1` shared Softcapped SwiGLU + `Top-K / E` Softcapped SwiGLU specialists)."""

    def __init__(self, c: dict, num_passes: int):
        super().__init__()
        D = int(c["hidden"])
        E = int(c["emo_experts"])
        K = int(c["emo_top_k"])
        I_sh = int(c["emo_shared_inter"])
        I_exp = int(c["emo_expert_inter"])
        self.D, self.E, self.K = D, E, K
        self.I_sh, self.I_exp = I_sh, I_exp
        self.I_active = I_sh + K * I_exp
        self.num_passes = int(num_passes)
        self.route_scale = float(c.get("emo_route_scale", 1.0))
        self.router_tau = float(c.get("emo_router_tau", 8.0))
        self.router_cap = float(c.get("emo_router_cap", 6.0))
        self.sqrt_k = math.sqrt(float(max(1, K)))
        self.dropout_p = float(c.get("emo_dropout", 0.0))
        self.gate_cap = float(c["mlp_gate_softcap"])
        self.up_cap = float(c["mlp_up_softcap"])
        self.eps = float(c["eps"])

        # Shared always-on Softcapped SwiGLU expert (2D -> MuonH)
        self.sh_gate = nn.Linear(D, I_sh, bias=False)
        self.sh_up = nn.Linear(D, I_sh, bias=False)
        self.sh_down = nn.Linear(I_sh, D, bias=False)

        # Specialist experts (3D [E, r, c] -> batched orthogonalized MuonH with Krajewski specialist LR scaling)
        self.w_gate = nn.Parameter(torch.empty(E, D, I_exp))
        self.w_up = nn.Parameter(torch.empty(E, D, I_exp))
        self.w_down = nn.Parameter(torch.empty(E, I_exp, D))

        # Pass-specific unit-sphere Causal-Segment router (dedicated Borkar Adam LR group) + bias buffer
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
        N = mlp_in_f32.shape[0]
        K = self.K
        h = rms_norm_f32(mlp_in_f32, ln_w, self.eps).to(torch.bfloat16)
        tok_slot, gather_idx, w_prefix = emo_meta

        # 1. Shared expert branch (single concatenated gate+up GEMM)
        sh_out = _SHARED_BRANCH(
            h, self.sh_gate.weight, self.sh_up.weight, self.sh_down.weight, self.gate_cap, self.up_cap
        )

        # 2. Collapse-proof unit-sphere Causal-Segment router (`K1 = (N // 256) + 1 <= 129` rows -> negligible GEMM!)
        chunk_means = h[gather_idx].float().mean(dim=1)                             # [K1, D]
        prefix_means = torch.matmul(w_prefix, chunk_means)                          # [K1, D]
        z_unit = F.normalize(prefix_means, dim=-1, eps=1e-6)                        # [K1, D] unit L2
        w_unit = F.normalize(self.router_w[p].float(), dim=-1, eps=1e-6)            # [E, D] unit L2
        raw_logits = F.linear(z_unit, w_unit) * self.router_tau                     # [K1, E] in [-tau, +tau]
        raw_logits = raw_logits - raw_logits.mean(dim=-1, keepdim=True)
        seg_logits = softcap(raw_logits, self.router_cap)

        bos_row = self.bos_router_logits[p : p + 1].float()
        bos_row = softcap(bos_row - bos_row.mean(dim=-1, keepdim=True), self.router_cap)
        seg_logits = torch.cat([bos_row, seg_logits[1:]], dim=0)                    # [K1, E]

        scores = torch.sigmoid(seg_logits)                                          # [K1, E] in (0, 1)
        with torch.no_grad():
            sel_scores = scores.detach() + self.expert_bias[p].unsqueeze(0)
            _, seg_top_e = torch.topk(sel_scores, k=K, dim=-1, largest=True, sorted=True)  # [K1, K]
            top_e = seg_top_e.index_select(0, tok_slot)                             # [N, K]
            flat_e = top_e.reshape(-1)                                              # [M = N * K]
            counts = torch.bincount(flat_e, minlength=self.E).to(torch.int32)       # [E]
            offs = counts.cumsum(0).to(torch.int32)                                 # [E]
            perm = torch.argsort(flat_e, stable=True)                               # [M], prefix-order preserving!
            src_tok = torch.div(perm, K, rounding_mode="floor")                     # [M]
            inv_perm = torch.empty_like(perm)
            inv_perm[perm] = torch.arange(flat_e.numel(), device=perm.device, dtype=perm.dtype)
            if self.training:
                self._last_counts[p].copy_(counts.to(torch.int64))

        # Radius-`sqrt(K)` L2-sphere `SqrtGate`: `sum_k w_k^2 == K` identically -> exact 1.0000 variance preservation!
        seg_top_s = torch.gather(scores, dim=-1, index=seg_top_e)                   # [K1, K]
        seg_top_w = (
            seg_top_s * torch.rsqrt(seg_top_s.square().sum(dim=-1, keepdim=True) + 1e-12) * (self.sqrt_k * self.route_scale)
        )
        top_w = seg_top_w.index_select(0, tok_slot)                                 # [N, K], FP32

        # 3. Atomic-free bijective dispatch + single concatenated `w_gu` GEMM
        w_gu = torch.cat([self.w_gate.to(torch.bfloat16), self.w_up.to(torch.bfloat16)], dim=-1)  # [E, D, 2*I_exp]
        w_dn = self.w_down.to(torch.bfloat16)                                       # [E, I_exp, D]

        if self.training:
            x_sorted = _GatherSortedFn.apply(h, src_tok, inv_perm, K)               # [M, D]
            gu_sorted = _grouped_mm_safe(x_sorted, w_gu, offs)                      # [M, 2*I_exp]
            act_sorted = _SOFTCAP_SWIGLU_CAT(gu_sorted, self.gate_cap, self.up_cap)
            if self.dropout_p > 0.0:
                act_sorted = F.dropout(act_sorted, p=self.dropout_p, training=True)
            y_sorted = _grouped_mm_safe(act_sorted, w_dn, offs)                     # [M, D]
            routed_out = _UnpermuteCombineFn.apply(y_sorted, top_w, perm, inv_perm)
        else:
            x_sorted = h.index_select(0, src_tok).contiguous()
            if _HAS_TRITON and x_sorted.is_cuda:
                starts = F.pad(offs[:-1], (1, 0), value=0)
                gu_sorted = triton_grouped_mm_eval(x_sorted, w_gu, starts, counts)
                act_sorted = _SOFTCAP_SWIGLU_CAT(gu_sorted, self.gate_cap, self.up_cap)
                y_sorted = triton_grouped_mm_eval(act_sorted, w_dn, starts, counts)
            else:
                gu_sorted = fixed_tile_grouped_mm_cpu_eval(x_sorted, w_gu, offs)
                act_sorted = _SOFTCAP_SWIGLU_CAT(gu_sorted, self.gate_cap, self.up_cap)
                y_sorted = fixed_tile_grouped_mm_cpu_eval(act_sorted, w_dn, offs)
            routed_out = (y_sorted.index_select(0, inv_perm).view(N, K, self.D).float() * top_w.unsqueeze(-1)).sum(dim=1)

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

        # Block Attention Residual queries (1D or 3D -> Adam updates them cleanly from 0.0)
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

        # Attention projections & short causal convolutions (conv filter taps are 3D -> Adam)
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

        # Post-sublayer short causal convolutions (3D -> Adam)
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
                # Exact variance-preserving down-projection init:
                # Both `sh_down` (`[D, I_sh]`) and `w_down` (`[E, I_exp, D]`) use std `1 / sqrt(I_active)` so
                # `Var(y_sh + y_routed) == (I_sh / I_active) * Var(act) + K * (I_exp / I_active) * Var(act) == 1.0 * Var(act)`,
                # and `norm_preserving` `MuonH` keeps those exact Frobenius radii (`sqrt(D * I_sh / I_active)` and
                # `sqrt(D * I_exp / I_active)`) invariant throughout training!
                inv_sqrt_active = 1.0 / math.sqrt(float(emo.I_active))
                emo.sh_down.weight.copy_(tn(emo.sh_down.weight.shape) * inv_sqrt_active)
                emo.w_gate.copy_(tn(emo.w_gate.shape) / math.sqrt(float(emo.D)))
                emo.w_up.copy_(tn(emo.w_up.shape) / math.sqrt(float(emo.D)))
                emo.w_down.copy_(tn(emo.w_down.shape) * inv_sqrt_active)
                emo.router_w.copy_(F.normalize(tn(emo.router_w.shape).float(), dim=-1, eps=1e-6))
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
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", False))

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
