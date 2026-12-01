"""Inkling-VarLoop Self-Ensemble (`exp04-inkling-varloop-selfens`, TML-d24-varloop-research dense variant)
+ CopyTikTok 32K + Fold-Away FullRankSurfaceEmb + Free Multi-Depth Recurrent Self-Ensemble (`p=(3,5)`)
+ Zero-Stale Pure-FP32 Coda-SwiGLU TTT + 2TS/3TS Spherical Head DynEval
+ Dual-Depth SessionPointerV3.1 (Multi-Token `cat -n` Gutter Jump) + Rival-Margin RenderCopyV2+user.

Spec 8.2 interface: load(out_dir, device) -> M with tokenize / detokenize / token_offsets / bos_id / context / logits.
"""
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from inkling_triton import inkling_attn, precompute_fused_bounds
from lexical import FullRankSurfaceEmb
from tok_utils import (
    BOS_ID,
    COPY_BPE_PAT,
    EOS_ID,
    HOMO_COPY_BPE_PAT,
    ISO_HOMO_COPY_BPE_PAT,
    LINE_INDENT_BPE_PAT,
    CopyTikTok,
    build_transducer_conjugate_tables,
    build_vocab_role_tables,
    compute_causal_role_and_reset,
    doc_boundaries_and_pos,
    doc_boundaries_and_pos_np,
    resolve_tokenizer_path,
    rfc8259_escape_bytes,
)

test_time_adaptation = False

# Variable-loop pass-count tables
VARLOOP_PASS_TABLE_OFFICIAL = (1, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 5)   # E[p] = 3.00
VARLOOP_PASS_TABLE_ASYM_P1 = (1, 1, 2, 2, 2, 3, 3, 4)                # E[p] = 2.25 (first 55% wall: faster tok/s)
VARLOOP_PASS_TABLE_ASYM_P2 = (1, 2, 2, 3, 3, 3, 4, 4, 5, 5)          # E[p] = 3.20 (final 45% wall: sharpen 4/5-pass)

CONFIG = dict(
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
    n_layers_per_attn_res_block=3,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    loop_start=3,
    loop_end=9,
    loop_num_passes=3,
    loop_gate_rank=32,
    moe_enable=True,
    moe_num_experts=8,
    moe_top_k=2,
    moe_shared_inter=1024,
    moe_expert_inter=1024,
    moe_max_passes=5,
    moe_router_tau=4.0,
    is_varloop=True,
    checkpoint_loop=True,
    eps=1e-6,
    seq_len=32768,
)


def sample_num_passes(
    seed: int,
    step: int,
    frac: float = 0.0,
    mode: str = "asymmetric",
    t_frac: float = None,
    switch_frac: float = 0.55,
) -> int:
    """Deterministic per-step draw identical across all DDP ranks."""
    if mode == "fixed3":
        return 3
    if mode == "official":
        tbl = VARLOOP_PASS_TABLE_OFFICIAL
    else:
        f = float(frac if t_frac is None else t_frac)
        tbl = VARLOOP_PASS_TABLE_ASYM_P1 if f < float(switch_frac) else VARLOOP_PASS_TABLE_ASYM_P2
    rng = np.random.default_rng((int(seed) * 1_000_003 + int(step) * 97_409 + 17_389) & 0xFFFFFFFFFFFFFFFF)
    return int(tbl[int(rng.integers(0, len(tbl)))])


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
    """ids [B, T] -> (cu_seqlens int32, max_len int) with dynamic `eos_id` (0 cross-doc bleed)."""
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


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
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
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dt = dyn_in.dtype
    dyn_w = F.linear(dyn_in, w_proj.to(dt)).float().view(N, num_heads, 1, 4)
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
            out = out + probs[:, k : k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k : k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list, prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    # Group-D ordered in-place FP32 accumulation (sr-55/inkling-message-mix@b83f1eda)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k : k + 1] * states[k].float().unsqueeze(1))
    return out.to(prev_hidden.dtype).permute(1, 0, 2).reshape(L_loop, Q_num, -1, D)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    dt = m.dtype
    hf, mf = h.float(), m.float()
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


try:
    from inkling_attnres import block_attn_res as _triton_block_attn_res
    _HAS_TRITON_AR = True
except Exception:
    _triton_block_attn_res = None
    _HAS_TRITON_AR = False

_BLOCK_AR = _triton_block_attn_res if _HAS_TRITON_AR else _block_attn_res_impl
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
    q_in, k_in, v_in, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wsink, wrel, rel_scale,
    same1, same2, same3, H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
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
    q_in, k_in, v_in, wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj, wsink, wrel, rel_scale,
    log_scale, same1, same2, same3, H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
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


def _attn_out_and_sconv(attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, eps: float,
    compute_dtype: torch.dtype = torch.bfloat16,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(compute_dtype)
    gate = F.linear(h, wg.to(compute_dtype)).float()
    up = F.linear(h, wu.to(compute_dtype)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(compute_dtype)
    out = F.linear(act, wd.to(compute_dtype))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


def _shared_swiglu(h, wg, wu, wd, gate_cap: float, up_cap: float):
    dt = h.dtype
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    return F.linear(act, wd.to(dt)).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv
_SHARED_MLP = _shared_swiglu


_COMPILED_CACHE = None


def compile_blocks(**kw):
    """Compile fixed-shape per-sublayer primitives; Triton Block AttnRes (sr-71), MoE grouped_mm & Triton attn stay eager."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SHARED_MLP, _MSG_GATE, _BLOCK_AR, _COMPILED_CACHE
    _COMPILED_CACHE = (
        torch.compile(_sliding_attn_pre, **kw),
        torch.compile(_full_attn_pre, **kw),
        torch.compile(_attn_out_and_sconv, **kw),
        torch.compile(_mlp_and_sconv, **kw),
        torch.compile(_shared_swiglu, **kw),
        torch.compile(_msg_gate_fn, **kw),
        _triton_block_attn_res if _HAS_TRITON_AR else torch.compile(_block_attn_res_impl, **kw),
    )
    set_compiled_blocks(True)


def set_compiled_blocks(enabled: bool):
    """Zero-cost toggle between cached compiled primitives (fixed-shape train) and eager primitives (variable-len eval)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SHARED_MLP, _MSG_GATE, _BLOCK_AR
    if enabled and _COMPILED_CACHE is not None:
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SHARED_MLP, _MSG_GATE, _BLOCK_AR = _COMPILED_CACHE
    else:
        _SLIDE_PRE = _sliding_attn_pre
        _FULL_PRE = _full_attn_pre
        _ATTN_POST = _attn_out_and_sconv
        _MLP_POST = _mlp_and_sconv
        _SHARED_MLP = _shared_swiglu
        _MSG_GATE = _msg_gate_fn
        _BLOCK_AR = _triton_block_attn_res if _HAS_TRITON_AR else _block_attn_res_impl


def uncompile_blocks():
    """Restore eager sublayer primitives before variable-length holdout SWA eval (avoids Dynamo recompiles)."""
    set_compiled_blocks(False)


try:
    import triton
    import triton.language as tl
    _HAS_CAUSAL_TRITON = True
except Exception:
    _HAS_CAUSAL_TRITON = False

if _HAS_CAUSAL_TRITON:
    @triton.jit
    def _causal_linear_bf16_kernel(
        X_ptr, W_ptr, Y_ptr,
        M, N,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fixed-tile zero-split-K BF16 matmul Y[M,N] = X[M,K] @ W[N,K]^T (0.00e+00 bitwise prefix invariance)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            x = tl.load(
                X_ptr + offs_m[:, None].to(tl.int64) * stride_xm + offs_k[None, :].to(tl.int64) * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w = tl.load(
                W_ptr + offs_n[:, None].to(tl.int64) * stride_wn + offs_k[None, :].to(tl.int64) * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            )
            acc = tl.dot(x, tl.trans(w), acc)
        tl.store(
            Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn,
            acc.to(tl.bfloat16),
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _causal_linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Prefix-invariant fixed-tile BF16 linear on CUDA (credit sr-65); exact F.linear fallback on CPU/FP32."""
    M, K = x.shape
    N = w.shape[0]
    if M == 0:
        return x.new_empty((0, N), dtype=x.dtype)
    if _HAS_CAUSAL_TRITON and x.is_cuda and x.dtype == torch.bfloat16:
        xc = x.contiguous()
        wc = w.to(torch.bfloat16).contiguous()
        y = torch.empty((M, N), device=xc.device, dtype=torch.bfloat16)
        BM, BN, BK = 32, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _causal_linear_bf16_kernel[grid](
            xc, wc, y,
            M, N,
            xc.stride(0), xc.stride(1),
            wc.stride(0), wc.stride(1),
            y.stride(0), y.stride(1),
            K=K, BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=3,
        )
        return y
    return F.linear(x, w.to(x.dtype))


class _ContigGradFn(torch.autograd.Function):
    """Guarantees contiguous `grad_output` for Hopper SM90 `F.grouped_mm` C++ autograd backward."""

    @staticmethod
    def forward(ctx, x: torch.Tensor):
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out.contiguous()


class _GatherSortedFn(torch.autograd.Function):
    """Zero-atomic bijective token gather for top-K MoE dispatch (coalesced `index_select` fwd & bwd)."""

    @staticmethod
    def forward(ctx, h: torch.Tensor, src_tok: torch.Tensor, inv_perm: torch.Tensor, k_top: int):
        ctx.save_for_backward(inv_perm)
        ctx.n_tok = h.shape[0]
        ctx.k_top = int(k_top)
        ctx.h_dtype = h.dtype
        return h.index_select(0, src_tok).contiguous()

    @staticmethod
    def backward(ctx, dx_sorted: torch.Tensor):
        (inv_perm,) = ctx.saved_tensors
        D = dx_sorted.shape[-1]
        dh = dx_sorted.contiguous().index_select(0, inv_perm).view(ctx.n_tok, ctx.k_top, D).float().sum(dim=1)
        return dh.to(ctx.h_dtype), None, None, None


class _UnpermuteCombineFn(torch.autograd.Function):
    """Zero-atomic bijective MoE unpermute + FP32 weighted combine with contiguous `dy_sorted` for SM90 `F.grouped_mm`."""

    @staticmethod
    def forward(ctx, y_sorted: torch.Tensor, topk_weights: torch.Tensor, perm: torch.Tensor, inv_perm: torch.Tensor):
        N, K_top = topk_weights.shape
        D = y_sorted.shape[-1]
        y_unsorted = y_sorted.index_select(0, inv_perm).view(N, K_top, D)
        out = (y_unsorted.float() * topk_weights.unsqueeze(-1)).sum(dim=1)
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


class PassConditionedCoreMoE(nn.Module):
    """Pass-Conditioned Shared + Top-K Bounded Cosine-Sigmoid SqrtGate Softcapped-SwiGLU MoE.
    - Training: zero-sync zero-atomic bijective dispatch + Hopper SM90 BF16 `F.grouped_mm` (2 grouped GEMMs/layer).
    - Eval: exact token-wise per-expert F.linear (causal_diff == 0.0, stateless == 0.0).
    - Separate [E, I_r, D] gate/up and [E, D, I_r] down tensors for exact per-expert MuonH orthogonalization.
    """

    def __init__(
        self,
        hidden: int,
        shared_inter: int,
        expert_inter: int,
        num_experts: int = 8,
        top_k: int = 2,
        max_passes: int = 5,
        router_tau: float = 4.0,
        gate_cap: float = 4.0,
        up_cap: float = 25.0,
    ):
        super().__init__()
        self.D = int(hidden)
        self.I_s = int(shared_inter)
        self.I_r = int(expert_inter)
        self.E = int(num_experts)
        self.K = int(top_k)
        self.max_passes = int(max_passes)
        self.router_tau = float(router_tau)
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self._sqrt_k = math.sqrt(float(self.K))

        self.shared_gate = nn.Linear(self.D, self.I_s, bias=False)
        self.shared_up = nn.Linear(self.D, self.I_s, bias=False)
        self.shared_down = nn.Linear(self.I_s, self.D, bias=False)

        self.expert_gate = nn.Parameter(torch.empty(self.E, self.I_r, self.D))
        self.expert_up = nn.Parameter(torch.empty(self.E, self.I_r, self.D))
        self.expert_down = nn.Parameter(torch.empty(self.E, self.D, self.I_r))

        self.router_w = nn.Parameter(torch.empty(self.max_passes, self.E, self.D))
        self.register_buffer("load_bias", torch.zeros(self.max_passes, self.E, dtype=torch.float32))
        self._pass_counts = None

    def forward(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        N, D = h.shape
        dt = h.dtype
        pi = min(max(int(pass_idx), 0), self.max_passes - 1)

        # Always-active shared expert
        y_shared = _SHARED_MLP(
            h, self.shared_gate.weight, self.shared_up.weight, self.shared_down.weight,
            self.gate_cap, self.up_cap,
        )

        # Pass-conditioned bounded cosine-sigmoid router + unbiased SqrtGate weights
        h_n = F.normalize(h.float(), dim=-1, eps=1e-6)
        w_n = F.normalize(self.router_w[pi].float(), dim=-1, eps=1e-6)
        z = self.router_tau * F.linear(h_n, w_n)
        s = torch.sigmoid(z)
        sel_scores = s + self.load_bias[pi].unsqueeze(0)
        _, top_idx = torch.topk(sel_scores, k=self.K, dim=-1)
        s_top = s.gather(1, top_idx)
        w_top = (self._sqrt_k * s_top) / torch.sqrt(s_top.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

        if self.training:
            # Zero-sync zero-atomic bijective dispatch (proven on H100 PyTorch 2.10 SM90 `F.grouped_mm`)
            M = N * self.K
            flat_e = top_idx.reshape(M)
            counts = torch.bincount(flat_e, minlength=self.E)
            with torch.no_grad():
                if self._pass_counts is None or self._pass_counts.device != h.device:
                    self._pass_counts = torch.zeros((self.max_passes, self.E), dtype=torch.int64, device=h.device)
                # Overwrite slot `pi` so activation-checkpoint recompute never double-counts!
                self._pass_counts[pi] = counts.to(torch.int64)

            offs_i32 = counts.cumsum(0, dtype=torch.int32)
            perm = torch.argsort(flat_e, stable=True)
            inv_perm = torch.empty_like(perm)
            inv_perm.scatter_(0, perm, torch.arange(M, device=perm.device, dtype=perm.dtype))
            src_tok = (perm >> 1) if self.K == 2 else torch.div(perm, self.K, rounding_mode="floor")
            x_sorted = _GatherSortedFn.apply(h, src_tok, inv_perm, self.K)

            if x_sorted.is_cuda and dt == torch.bfloat16:
                w_gu = torch.cat([self.expert_gate, self.expert_up], dim=1).to(dt)
                gu_sorted = _ContigGradFn.apply(F.grouped_mm(x_sorted, w_gu.transpose(-2, -1), offs=offs_i32))
                g_s, u_s = gu_sorted.float().chunk(2, dim=-1)
                a_sorted = (softcap(g_s, self.gate_cap) * torch.sigmoid(g_s) * softcap(u_s, self.up_cap)).to(dt).contiguous()
                o_sorted = _ContigGradFn.apply(F.grouped_mm(a_sorted, self.expert_down.to(dt).transpose(-2, -1), offs=offs_i32))
            else:
                offs_list = offs_i32.tolist()
                wg_e = self.expert_gate.to(dt)
                wu_e = self.expert_up.to(dt)
                wd_e = self.expert_down.to(dt)
                chunks = []
                s0 = 0
                for e in range(self.E):
                    s1 = int(offs_list[e])
                    if s1 > s0:
                        xe = x_sorted[s0:s1]
                        ge = F.linear(xe, wg_e[e]).float()
                        ue = F.linear(xe, wu_e[e]).float()
                        ae = (softcap(ge, self.gate_cap) * torch.sigmoid(ge) * softcap(ue, self.up_cap)).to(dt)
                        chunks.append(F.linear(ae, wd_e[e]))
                    s0 = s1
                o_sorted = torch.cat(chunks, dim=0) if chunks else torch.zeros((0, D), dtype=dt, device=h.device)

            y_routed = _UnpermuteCombineFn.apply(o_sorted, w_top, perm, inv_perm)
        else:
            # Eval path: prefix-invariant fixed-tile Triton BF16 linear on CUDA (0.00e+00 bitwise causal_check!)
            y_routed = torch.zeros((N, D), dtype=torch.float32, device=h.device)
            wg_e = self.expert_gate.to(dt)
            wu_e = self.expert_up.to(dt)
            wd_e = self.expert_down.to(dt)
            for e in range(self.E):
                mask = (top_idx == e)
                tok_i, slot_i = torch.nonzero(mask, as_tuple=True)
                if tok_i.numel() == 0:
                    continue
                xe = h[tok_i]
                ge = _causal_linear_bf16(xe, wg_e[e]).float()
                ue = _causal_linear_bf16(xe, wu_e[e]).float()
                ae = (softcap(ge, self.gate_cap) * torch.sigmoid(ge) * softcap(ue, self.up_cap)).to(dt)
                oe = _causal_linear_bf16(ae, wd_e[e]).float() * w_top[tok_i, slot_i].unsqueeze(-1)
                y_routed.index_add_(0, tok_i, oe)

        return (y_shared + y_routed).to(dt)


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

        self.use_moe = bool(c.get("moe_enable", False)) and self.is_loop_layer
        if self.use_moe:
            self.moe = PassConditionedCoreMoE(
                hidden=D,
                shared_inter=int(c.get("moe_shared_inter", 1024)),
                expert_inter=int(c.get("moe_expert_inter", 1024)),
                num_experts=int(c.get("moe_num_experts", 8)),
                top_k=int(c.get("moe_top_k", 2)),
                max_passes=int(c.get("moe_max_passes", 5)),
                router_tau=float(c.get("moe_router_tau", 4.0)),
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
            )
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
        else:
            self.moe = None
            self.gate_proj = nn.Linear(D, I, bias=False)
            self.up_proj = nn.Linear(D, I, bias=False)
            self.down_proj = nn.Linear(I, D, bias=False)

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
        pass_idx: int = 0,
        return_coda_ctx: bool = False,
    ):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, attn_bounds = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _BLOCK_AR(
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
                qh, kh, vh = _BLOCK_AR(normed_blocks, hidden_states, self.attn_res_query, self.eps)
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

        attn_out = inkling_attn(
            q, k, v, rel_states, self.rel_proj.weight, sinks,
            doc_start, doc_end, cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            attn_bounds=attn_bounds,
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

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        if self.use_moe:
            h_mlp = rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dtype)
            moe_out = self.moe(h_mlp, pass_idx=pass_idx)
            m_f32 = static_sconv(moe_out, self.post_mlp_sconv, same1, same2, same3).float()
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
                dtype,
            )
        out_h = (residual + m_f32).to(dtype)
        if return_coda_ctx:
            coda_ctx = {
                "h_mlp_in": rms_norm_f32(m_in, self.post_attention_layernorm, self.eps),
                "residual": residual,
                "normed_blocks": mlp_blocks,
                "same1": same1,
                "same2": same2,
                "same3": same3,
            }
            return out_h, normed_br, coda_ctx
        return out_h, normed_br


class InklingVarLoop(nn.Module):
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
        self.surf_emb = None

    def attach_surface_emb(self, pieces, canonical, specials=(), alpha: float = 0.25):
        self.surf_emb = FullRankSurfaceEmb(
            pieces, canonical, self.c["hidden"], specials=specials, alpha=alpha
        ).to(self.embed.weight.device)
        return self.surf_emb

    @torch.no_grad()
    def fold_surface_emb(self):
        if self.surf_emb is not None:
            self.surf_emb.fold_into(self.embed.weight)
            self.surf_emb = None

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
            if blk.use_moe:
                blk.moe.expert_gate.copy_(tn(blk.moe.expert_gate.shape) / math.sqrt(blk.moe.D))
                blk.moe.expert_up.copy_(tn(blk.moe.expert_up.shape) / math.sqrt(blk.moe.D))
                blk.moe.expert_down.copy_(tn(blk.moe.expert_down.shape) / math.sqrt(blk.moe.I_r))
                # Shared base + small pass-specific break so passes start aligned and specialize smoothly
                base_r = tn((blk.moe.E, blk.moe.D)) / math.sqrt(blk.moe.D)
                delta_r = tn((blk.moe.max_passes, blk.moe.E, blk.moe.D)) * (0.10 / math.sqrt(blk.moe.D))
                blk.moe.router_w.copy_(base_r.unsqueeze(0) + delta_r)
                blk.moe.load_bias.zero_()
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

    @torch.no_grad()
    def reset_moe_counts(self):
        for blk in self.layers:
            if blk.use_moe and blk.moe._pass_counts is not None:
                blk.moe._pass_counts.zero_()

    @torch.no_grad()
    def update_moe_load_bias(self, gamma: float, use_ddp: bool = False):
        """DDP-synchronized loss-free dynamic bias update (DeepSeek-V3) per core layer & pass."""
        moes = [blk.moe for blk in self.layers if blk.use_moe and blk.moe._pass_counts is not None]
        if not moes:
            return {"max_ratio": 1.0, "min_ratio": 1.0}
        stacked = torch.stack([m._pass_counts for m in moes], dim=0)  # [L_moe, max_passes, E]
        if use_ddp and torch.distributed.is_initialized():
            torch.distributed.all_reduce(stacked, op=torch.distributed.ReduceOp.SUM)
        max_r, min_r = 1.0, 1.0
        has_any = False
        for li, m in enumerate(moes):
            c_mat = stacked[li].float()  # [max_passes, E]
            totals = c_mat.sum(dim=-1)   # [max_passes]
            for pi in range(m.max_passes):
                tot = float(totals[pi].item())
                if tot <= 0.0:
                    continue
                target = tot / float(m.E)
                ratios = c_mat[pi] / max(target, 1e-6)
                r_hi = float(ratios.max().item())
                r_lo = float(ratios.min().item())
                if not has_any:
                    max_r, min_r, has_any = r_hi, r_lo, True
                else:
                    max_r = max(max_r, r_hi)
                    min_r = min(min_r, r_lo)
                if gamma > 0.0:
                    err = target - c_mat[pi]
                    # Dead-zone of 1% around target prevents limit-cycle oscillation
                    step_dir = torch.where(err.abs() > 0.01 * target, torch.sign(err), torch.zeros_like(err))
                    m.load_bias[pi].add_(step_dir * float(gamma)).clamp_(-2.5, 2.5)
            m._pass_counts.zero_()
        return {"max_ratio": max_r, "min_ratio": min_r}

    def param_counts(self):
        # Count core model parameters (excluding fold-away surf_emb)
        surf_n = sum(p.numel() for p in self.surf_emb.parameters()) if self.surf_emb is not None else 0
        total = sum(p.numel() for p in self.parameters()) - surf_n
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        non_emb = total - emb - head
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        inactive_moe = 0
        for blk in self.layers[loop_s:loop_e]:
            if blk.use_moe:
                # Inactive routed experts per pass: (E - K) / E of expert_gate/up/down + (max_passes - 1)/max_passes of router_w
                routed_p = blk.moe.expert_gate.numel() + blk.moe.expert_up.numel() + blk.moe.expert_down.numel()
                inactive_moe += int(round(routed_p * (blk.moe.E - blk.moe.K) / float(blk.moe.E)))
                inactive_moe += int(round(blk.moe.router_w.numel() * (blk.moe.max_passes - 1) / float(blk.moe.max_passes)))
        msg_gate_params = sum(
            p.numel()
            for blk in self.layers[loop_s:loop_e]
            for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate)
            for p in g.parameters()
        )
        base_1 = non_emb - msg_gate_params - self.message_queries.numel()
        step_p = loop_layer_params + self.message_queries.numel()
        active_base_1 = base_1 - inactive_moe
        active_step_p = step_p - inactive_moe
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            non_embed_params=non_emb,
            active_non_embed_p1=active_base_1,
            active_non_embed_p3=active_base_1 + 2 * active_step_p,
            logical_non_embed_passes_1=base_1,
            logical_non_embed_passes_3=base_1 + 2 * step_p,
            logical_non_embed_passes_5=base_1 + 4 * step_p,
            logical_non_embed_activations=base_1 + max(0, n_passes - 1) * step_p,
        )

    def _embed_tokens(self, ids: torch.Tensor):
        x = self.embed(ids)
        if self.surf_emb is not None:
            x = self.surf_emb(ids, x)
        cdtype = torch.bfloat16 if ids.is_cuda else torch.float32
        return rms_norm(x, self.embed_norm, self.c["eps"]).to(cdtype)

    def _run_coda(self, hidden_states: torch.Tensor, normed_blocks: list, meta, use_ckpt: bool, return_coda_ctx: bool):
        loop_end = self.c["loop_end"]
        eps = self.c["eps"]
        coda_layers = self.layers[loop_end:]
        coda_ctx = None
        for idx, blk in enumerate(coda_layers):
            is_last = (idx == len(coda_layers) - 1)
            if is_last and return_coda_ctx and not use_ckpt:
                new_h, nbr, coda_ctx = blk(hidden_states, normed_blocks, None, meta, return_coda_ctx=True)
            elif use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h
        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        out = rms_norm_f32(final_h, self.norm, eps).to(hidden_states.dtype)
        return out, coda_ctx

    @torch.no_grad()
    def prepare_bf16_eval(self):
        """Group-D one-shot BF16 weight cast at CUDA eval load (`sr-56/inkling-score-cast`):
        bitwise-exact (`0.00e+00`), ~45% less eval VRAM, eliminates per-doc FP32->BF16 weight copies."""
        for blk in self.layers:
            for name in ("q_proj", "k_proj", "v_proj", "o_gate_proj", "o_proj", "sink_proj", "rel_linear"):
                mod = getattr(blk, name, None)
                if mod is not None and mod.weight.dtype != torch.bfloat16:
                    mod.weight.data = mod.weight.data.to(torch.bfloat16)
            if blk.use_moe and blk.moe is not None:
                m = blk.moe
                for name in ("shared_gate", "shared_up", "shared_down"):
                    mod = getattr(m, name)
                    if mod.weight.dtype != torch.bfloat16:
                        mod.weight.data = mod.weight.data.to(torch.bfloat16)
                for p in (m.expert_gate, m.expert_up, m.expert_down):
                    if p.dtype != torch.bfloat16:
                        p.data = p.data.to(torch.bfloat16)
            else:
                for name in ("gate_proj", "up_proj", "down_proj"):
                    mod = getattr(blk, name, None)
                    if mod is not None and mod.weight.dtype != torch.bfloat16:
                        mod.weight.data = mod.weight.data.to(torch.bfloat16)
        if self.lm_head.weight.dtype != torch.bfloat16:
            self.lm_head.weight.data = self.lm_head.weight.data.to(torch.bfloat16)
        return self

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0,
               num_passes: int = None, return_mid: bool = False):
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        N = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        attn_bounds = precompute_fused_bounds(doc_start, doc_end, N, self.c["sliding_window_size"])
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, attn_bounds)
        hidden_states = self._embed_tokens(ids)
        normed_blocks = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        for blk in self.layers[:loop_start]:
            new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, use_reentrant=False) if use_ckpt else blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        for blk in self.layers[loop_start:loop_end]:
            new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, use_reentrant=False) if use_ckpt else blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, p_idx, use_reentrant=False) if use_ckpt else blk(hidden_states, normed_blocks, msgs_i, meta, p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        h_mid = hidden_states if return_mid else None
        out, _ = self._run_coda(hidden_states, normed_blocks, meta, use_ckpt, return_coda_ctx=False)

        if n_passes == 1 and torch.is_grad_enabled():
            z = self.message_queries.sum() * 0.0
            for blk in self.layers[loop_start:loop_end]:
                for g in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                    for p in g.parameters():
                        z = z + p.sum() * 0.0
            out = out + z.to(out.dtype)
        return (out, h_mid) if return_mid else out

    @torch.no_grad()
    def hidden_multi_pass(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor,
        pass_list=(3, 5),
        return_mid: bool = False,
        return_coda_ctx: bool = False,
    ):
        """Free Multi-Depth Recurrent Self-Ensemble: shares Prelude + Core passes 1..max(pass_list),
        snapshotting `(hidden_states, list(normed_blocks))` at each requested pass `p` and running Coda per snapshot.
        Returns dict `{p: {"h": h_p, "h_mid": h_mid_p, "coda_ctx": coda_ctx_p}}`.
        """
        want = sorted(set(int(p) for p in pass_list))
        max_p = want[-1]
        want_set = set(want)
        eps = self.c["eps"]
        N = ids.numel()
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, N, self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        attn_bounds = precompute_fused_bounds(doc_start, doc_end, N, self.c["sliding_window_size"])
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, attn_bounds)
        hidden_states = self._embed_tokens(ids)
        normed_blocks = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        snaps = {}
        for blk in self.layers[loop_start:loop_end]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta, 0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h
        if 1 in want_set:
            snaps[1] = (hidden_states, list(normed_blocks))

        for cur_p in range(2, max_p + 1):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1 :]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, cur_p - 1)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h
            if cur_p in want_set:
                snaps[cur_p] = (hidden_states, list(normed_blocks))

        out = {}
        for p in want:
            hp_in, bp_in = snaps[p]
            hp, coda_ctx = self._run_coda(hp_in, bp_in, meta, use_ckpt=False, return_coda_ctx=return_coda_ctx)
            out[p] = {
                "h": hp,
                "h_mid": hp_in if return_mid else None,
                "coda_ctx": coda_ctx,
            }
        return out


class _M:
    """Spec 8.2 model wrapper supporting Free Multi-Depth Self-Ensemble, Zero-Stale Coda-SwiGLU TTT,
    2TS/3TS Spherical Head DynEval, SessionPointerV3.1, and Rival-Margin RenderCopyV2+user."""

    def __init__(
        self,
        model: InklingVarLoop,
        tok,
        device,
        context: int,
        eval_plan=None,
        dyn_cfg=None,
        head_fisher=None,
        ttt_cfg=None,
        pointer=None,
        rendercopy_net=None,
    ):
        self.model, self.tok, self.device = model, tok, torch.device(device)
        self.bos_id = None
        self.eos_id = int(model.c.get("eos_id", EOS_ID))
        self.context = int(context)
        self._is_custom = isinstance(tok, CopyTikTok)

        plan = dict(eval_plan) if eval_plan else {}
        passes = plan.get("passes", [int(model.c.get("loop_num_passes", 3))])
        weights = plan.get("weights", [1.0] * len(passes))
        temps = plan.get("temps", [1.0] * len(passes))
        self.eval_passes = [int(p) for p in passes]
        w_np = np.maximum(np.asarray(weights, dtype=np.float64), 1e-8)
        w_np = w_np / w_np.sum()
        self.eval_log_weights = [float(math.log(x)) for x in w_np]
        self.eval_temps = [max(0.25, float(t)) for t in temps]
        self.primary_pass = max(self.eval_passes)

        self.dyn_cfg = dict(dyn_cfg) if dyn_cfg else {"enabled": False, "lr_head": 0.0}
        self.ttt_cfg = dict(ttt_cfg) if ttt_cfg else {"enabled": False}
        self.head_fisher = head_fisher.to(device=self.device, dtype=torch.float32) if head_fisher is not None else None
        self.pointer = pointer
        self.rendercopy_net = rendercopy_net

        V = int(model.c["vocab"])
        self._role_tbl = build_vocab_role_tables(tok, V, model.c.get("bos_id", BOS_ID), self.eos_id)
        cfg_eot = int(model.c.get("eot_id", -1))
        self.eot_id = cfg_eot if cfg_eot >= 0 else int(self._role_tbl.get("eot_id", -1))
        _, bij_np, canon_np, _ = build_transducer_conjugate_tables(tok, V)
        self._canon_np = canon_np
        self._bij_lut = torch.from_numpy(bij_np).to(device=self.device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

        self._flush_ids = [
            tok.token_to_id(s) for s in ("<tool_call>", "</tool_call>", "</think>", "</tool_response>")
            if tok.token_to_id(s) is not None
        ]
        self._call_open = tok.token_to_id("<tool_call>")
        self._call_close = tok.token_to_id("</tool_call>")
        self._rc_ready = (
            self.rendercopy_net is not None
            and self._is_custom
            and all(k in tok.special_tokens for k in ("<tool_response>", "</tool_response>", "<think>", "</think>", "<tool_call>", "</tool_call>"))
        )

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

    def _apply_pointer_and_rc(self, ids_1d: torch.Tensor, h: torch.Tensor, out_logits: torch.Tensor, h_mid=None):
        if self.pointer is not None and self._call_open is not None and self._call_close is not None:
            from pointer import call_positions
            pos = call_positions(ids_1d, int(self._call_open), int(self._call_close), self.eot_id)
            if len(pos) > 0:
                state = self.pointer.prepare(ids_1d, h, h_mid, eos_id=self.eos_id)
                for n in range(0, len(pos), 512):
                    p = pos[n : n + 512]
                    out_logits[p] = self.pointer(ids_1d, h, p, out_logits[p], state)
        if self._rc_ready:
            import rendercopy
            out_logits = rendercopy.apply_bonus(ids_1d.tolist(), self.tok, out_logits, self.rendercopy_net)
        return out_logits

    def _branch_logits(self, entry, ids_1d, w_tgt, w_np, reset_np, ids_list, Wh0, use_ttt: bool, use_dyn: bool):
        h_p = entry["h"]
        if use_ttt or use_dyn:
            from ttt import coda_swiglu_dyn_logits, dyn_logits_from_h_static
        if use_ttt and use_dyn:
            h_adapt, _ = coda_swiglu_dyn_logits(
                self.model, entry["coda_ctx"], ids_1d, w_tgt, w_np, reset_np, self.ttt_cfg,
                ids_list=ids_list, flush_ids=self._flush_ids, return_logits=False,
            )
            return dyn_logits_from_h_static(
                Wh0, h_adapt, ids_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg, bij_lut=self._bij_lut
            )
        if use_ttt:
            _, lg = coda_swiglu_dyn_logits(
                self.model, entry["coda_ctx"], ids_1d, w_tgt, w_np, reset_np, self.ttt_cfg,
                ids_list=ids_list, flush_ids=self._flush_ids, return_logits=True,
            )
            return lg
        if use_dyn:
            return dyn_logits_from_h_static(
                Wh0, h_p, ids_1d, w_tgt, w_np, reset_np, self.head_fisher, self.dyn_cfg, bij_lut=self._bij_lut
            )
        W = self.model.lm_head.weight.to(h_p.dtype)
        T = h_p.shape[0]
        V = W.shape[0]
        out = torch.empty((T, V), dtype=torch.float32, device=self.device)
        for i in range(0, T, 4096):
            out[i : i + 4096] = (h_p[i : i + 4096] @ W.t()).float()
        return out

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids_cpu = ids if not ids.is_cuda else ids.cpu()
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context

        use_ttt = (
            bool(self.ttt_cfg.get("enabled", False))
            and (float(self.ttt_cfg.get("eta_mlp", 0.0)) + float(self.ttt_cfg.get("eta_head", 0.0)) > 0.0)
        )
        eta_dyn_sum = (
            float(self.dyn_cfg.get("eta_ultra", 0.0))
            + float(self.dyn_cfg.get("eta_fast", 0.0))
            + float(self.dyn_cfg.get("eta_slow", 0.0))
            + float(self.dyn_cfg.get("lr_head", 0.0))
        )
        use_dyn = bool(self.dyn_cfg.get("enabled", False)) and eta_dyn_sum > 0.0
        V = self.model.lm_head.weight.shape[0]

        # Fast batched path when single-pass & no TTA/pointer/rc (with zero-FLOP lm_head inverse-temp scaling)
        if (
            len(self.eval_passes) == 1
            and not use_ttt and not use_dyn and self.pointer is None and not self._rc_ready
        ):
            cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
            h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.eval_passes[0])
            W = self.model.lm_head.weight
            if abs(self.eval_temps[0] - 1.0) > 1e-5:
                W = (W.float() * (1.0 / self.eval_temps[0])).to(h.dtype)
            else:
                W = W.to(h.dtype)
            # Group-D BF16 score head (sr-53/inkling-score-head@050bb12): byte-identical judge bits, half output memory
            out = torch.empty(B * T, V, dtype=h.dtype, device=self.device)
            for i in range(0, B * T, 4096):
                out[i : i + 4096] = h[i : i + 4096] @ W.t()
            return out.view(B, T, V)

        Wh0 = self.model.lm_head.weight.detach().float() if use_dyn else None
        w_think_ident = float(self.ttt_cfg.get("w_think_ident", self.dyn_cfg.get("w_think_ident", 0.12)))
        need_mid = self.pointer is not None
        outs = []
        for r in range(B):
            ids_r_2d = ids[r : r + 1]
            cu_r, _ = doc_boundaries(ids_r_2d, eos_id=self.eos_id)
            ids_r_1d = ids_r_2d.reshape(-1)
            mp = self.model.hidden_multi_pass(
                ids_r_1d, cu_r, pass_list=self.eval_passes, return_mid=need_mid, return_coda_ctx=use_ttt
            )
            w_tgt = w_np = reset_np = ids_list = None
            if use_ttt or use_dyn:
                ids_list = ids_cpu[r].tolist()
                w_np, reset_np = compute_causal_role_and_reset(ids_list, self._role_tbl, w_think_ident=w_think_ident)
                w_tgt = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)

            if len(self.eval_passes) == 1:
                p0 = self.eval_passes[0]
                out_r = self._branch_logits(mp[p0], ids_r_1d, w_tgt, w_np, reset_np, ids_list, Wh0, use_ttt, use_dyn)
                if abs(self.eval_temps[0] - 1.0) > 1e-5:
                    out_r = out_r * (1.0 / self.eval_temps[0])
            elif (not use_ttt) and (not use_dyn):
                # Memory-lean chunked multi-depth self-ensemble (avoids materializing multiple [T, V] FP32 buffers)
                W = self.model.lm_head.weight.to(mp[self.primary_pass]["h"].dtype)
                out_r = torch.empty((T, V), dtype=torch.float32, device=self.device)
                for i0 in range(0, T, 4096):
                    i1 = min(T, i0 + 4096)
                    acc = None
                    for p, lw, temp in zip(self.eval_passes, self.eval_log_weights, self.eval_temps):
                        lg = (mp[p]["h"][i0:i1] @ W.t()).float()
                        if abs(temp - 1.0) > 1e-5:
                            lg = lg * (1.0 / temp)
                        lp = F.log_softmax(lg, dim=-1) + lw
                        acc = lp if acc is None else torch.logaddexp(acc, lp)
                    out_r[i0:i1] = acc
            else:
                out_r = None
                for p, lw, temp in zip(self.eval_passes, self.eval_log_weights, self.eval_temps):
                    lg = self._branch_logits(mp[p], ids_r_1d, w_tgt, w_np, reset_np, ids_list, Wh0, use_ttt, use_dyn)
                    if abs(temp - 1.0) > 1e-5:
                        lg = lg * (1.0 / temp)
                    lp = F.log_softmax(lg, dim=-1) + lw
                    out_r = lp if out_r is None else torch.logaddexp(out_r, lp)

            prim = mp[self.primary_pass]
            out_r = self._apply_pointer_and_rc(ids_r_1d, prim["h"], out_r, h_mid=prim["h_mid"])
            outs.append(out_r.view(1, T, V))
        return torch.cat(outs, dim=0)


def load(out_dir: str, device):
    cfg = json.load(open(os.path.join(out_dir, "config.json")))
    mcfg = cfg["model"] if isinstance(cfg.get("model"), dict) else cfg
    model = InklingVarLoop(mcfg).to(device)
    wt_path = os.path.join(out_dir, "model.pt")
    if not os.path.isfile(wt_path):
        wt_path = os.path.join(out_dir, "weights.pt")
    sd = torch.load(wt_path, map_location=device, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    dyn_cfg = cfg.get("dyn_eval", cfg.get("dyn_cfg", {"enabled": False, "lr_head": 0.0}))
    ttt_cfg = cfg.get("deep_ttt", cfg.get("ttt_cfg", {"enabled": False}))
    if (
        torch.device(device).type == "cuda"
        and not bool(dyn_cfg.get("enabled", False))
        and not bool(ttt_cfg.get("enabled", False))
    ):
        model.prepare_bf16_eval()

    custom_path = os.path.join(out_dir, "custom_tok.json")
    if not os.path.isfile(custom_path):
        custom_path = os.path.join(out_dir, "copy_tokenizer.json")
    if os.path.isfile(custom_path):
        tok = CopyTikTok.load(custom_path)
    else:
        from tokenizers import Tokenizer
        tok_path = resolve_tokenizer_path(os.path.join(out_dir, "tokenizer.json"), cfg.get("tokenizer_path", ""))
        tok = Tokenizer.from_file(tok_path)

    eval_plan = cfg.get("eval_plan", {"passes": [int(mcfg.get("loop_num_passes", 3))], "weights": [1.0], "temps": [1.0]})
    dyn_cfg = cfg.get("dyn_eval", cfg.get("dyn_cfg", {"enabled": False, "lr_head": 0.0}))
    ttt_cfg = cfg.get("deep_ttt", cfg.get("ttt_cfg", {"enabled": False}))
    fisher_path = os.path.join(out_dir, "head_fisher.pt")
    head_fisher = torch.load(fisher_path, map_location=device, weights_only=True) if os.path.isfile(fisher_path) else None

    pointer = None
    ptr_path = os.path.join(out_dir, "pointer.pt")
    if os.path.isfile(ptr_path) and bool(cfg.get("use_pointer", False)) and isinstance(tok, CopyTikTok):
        from pointer import SessionPointer, tables
        _, _, canon_np, _ = build_transducer_conjugate_tables(tok, int(mcfg["vocab"]))
        pointer = SessionPointer(int(mcfg["hidden"]), *tables(tok, canon_np)).to(device)
        pointer.load_state_dict(torch.load(ptr_path, map_location=device, weights_only=True))
        pointer.eval()

    rc_net = None
    rc_path = os.path.join(out_dir, "rendercopy.pt")
    if os.path.isfile(rc_path) and bool(cfg.get("use_rendercopy", False)):
        import rendercopy
        rc_net = rendercopy.Bonus().to(device)
        rc_net.load_state_dict(torch.load(rc_path, map_location=device, weights_only=True))
        rc_net.eval()

    return _M(
        model, tok, device, int(mcfg["seq_len"]),
        eval_plan=eval_plan, dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        ttt_cfg=ttt_cfg, pointer=pointer, rendercopy_net=rc_net,
    )
