"""DynQKV-Inkling 2 Mini (Group A Pure-Trunk Architecture — Zero Pointer / Copy-Mixer / TTT).

Single-component Group A upgrade (`use_dyn_qkv=True` vs `False` stock Inkling 2 Mini, #e0d2c15):
  - Replaces Inkling 2 Mini's KV-only / mostly-static short convolutions with `<eos>`-isolated 4-tap
    Input-Conditioned Dynamic Short Convolutions (`Sieberling et al. 2026`, `So et al. 2021`) applied
    symmetrically to `Q`, `K`, and `V` across ALL 12 physical layers (`24` logical visits: `3` prelude +
    `3x6` weight-shared looped core + `3` coda), using Group D's contiguous tap-major broadcast
    (`sr-56/inkling-tap-major`, `#6964d31`).
  - Gives every sliding and full visit token-adaptive AND pass-adaptive (`p = 0, 1, 2` via MessageGate)
    4-tap Q/K/V phrase filters for `8-31B` session-repeat induction matching (+0.69M physical params at D=768,
    240 trunk 2D Muon matrices = 0 mod 8).
  - Preserves IsoHomoCopyTikTok 32K + compile-away SurfaceEmbedding + training-only detached-head TF-MTP-2,
    Group D fused Triton lag-bias attention + hoisted per-forward block bounds (`sr-72/d-inkling-attn@43e02d31`),
    Group D fused Triton Block AttnRes across all depths `nb=0..16` (`sr-71/d-inkling-attnres@9ec3e13f`),
    strictly causal `<eos>` isolation, and chunked 3D `[B, T, V]` Spec 8.2 `logits()`.
"""
import contextlib
import json
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

import lexical as LEX
from tokenizer_util import CopyTikTok, ISO_HOMO_COPY_BPE_PAT, build_transducer_conjugate_tables

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

try:
    from inkling_attn_fused import inkling_attn_fused, precompute_attn_bounds
    _HAS_FUSED_INKLING_ATTN = _HAS_TRITON
except Exception:
    inkling_attn_fused = None
    precompute_attn_bounds = None
    _HAS_FUSED_INKLING_ATTN = False

try:
    from inkling_attnres import block_attn_res as fused_block_attn_res
    _HAS_FUSED_INKLING_ATTNRES = _HAS_TRITON
except Exception:
    fused_block_attn_res = None
    _HAS_FUSED_INKLING_ATTNRES = False

BOS_ID, EOS_ID = 32757, 32758

CONFIG = dict(
    vocab=32768,
    bos_id=32757,
    eos_id=32758,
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
    eval_num_passes=3,
    loop_gate_rank=32,
    eps=1e-6,
    seq_len=32768,
    checkpoint_loop=True,
    use_fused_attn=False,
    use_fused_attnres=False,
    use_dyn_qkv=True,
    use_surface_emb=True,
    use_mtp2=True,
)


@contextlib.contextmanager
def _strict_fp32_mm(dev):
    """Disable TF32 on CUDA so FP32 GEMMs are strictly prefix-length-invariant across tile sizes."""
    _is_cuda = (dev is not None) and (torch.device(dev).type == "cuda")
    _prev = torch.backends.cuda.matmul.allow_tf32 if _is_cuda else None
    if _prev is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        if _prev is not None:
            torch.backends.cuda.matmul.allow_tf32 = _prev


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
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID, compute_max: bool = False):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and strictly after eos_id)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max()) if (compute_max and B * T > 0) else 0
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
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
    xf = x.float()
    wf = w3.squeeze(1).float()   # [4, C]
    y = xf * wf[0]
    if xf.shape[0] > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if xf.shape[0] > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if xf.shape[0] > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)


def dynamic_sconv_tap_major(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
):
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / 3` using contiguous tap-major broadcast
    (Group D `sr-56/inkling-tap-major`, #6964d31), strictly isolated across `<eos>` document boundaries.
    """
    n, c = x.shape
    hd = c // num_heads
    dt = x.dtype
    xf = x.float()
    dw = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(n, num_heads, 4)
    dw = dw.permute(2, 0, 1).contiguous().unsqueeze(-1)
    w = (static_w3.float().reshape(4, 1, num_heads, hd) + dw).reshape(4, n, c)
    y = xf * w[0]
    if n > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if n > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if n > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(dt)


dynamic_sconv = dynamic_sconv_tap_major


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
    """Fused Triton attention with GQA, per-document bounds, sliding/full masking, relative position bias, and sinks.

    Group D optimization: replaces `torch.einsum("nhd,nhr->dr", d_rel_logits, rel_states.float())` in backward
    with a single zero-copy cuBLAS SGEMM `[rel_ext, N*H] @ [N*H, d_rel]`.
    """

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
        BLOCK_M_DKV = 32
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
            BLOCK_M=BLOCK_M_DKV, BLOCK_N=BLOCK_N,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        # Exact cuBLAS SGEMM replacing `torch.einsum("nhd,nhr->dr", ...)`: [rel_ext, N*H] @ [N*H, d_rel]
        d_rel_proj_w = torch.mm(
            d_rel_logits.reshape(-1, ctx.rel_ext).t(),
            rel_states.float().reshape(-1, rel_states.shape[-1]),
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
    """Exact differentiable FP32 PyTorch reference (used on CPU and unit tests)."""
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


# ------------------------------------------------------------ Fixed-K Compiled Block AttnRes & Ordered Message AttnRes
def _block_attn_res_general(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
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


def _bar_1d_k1(b0, partial, query, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    qf = query.float() * (p_norm.shape[-1] ** -0.5)
    s0 = b0.float()
    scores = torch.stack([(s0 * qf).sum(dim=-1), (p_norm * qf).sum(dim=-1)], dim=-1)
    probs = F.softmax(scores, dim=-1)
    return probs[:, 0:1] * s0 + probs[:, 1:2] * p_norm


def _bar_1d_k2(b0, b1, partial, query, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    qf = query.float() * (p_norm.shape[-1] ** -0.5)
    s0, s1 = b0.float(), b1.float()
    scores = torch.stack([(s0 * qf).sum(dim=-1), (s1 * qf).sum(dim=-1), (p_norm * qf).sum(dim=-1)], dim=-1)
    probs = F.softmax(scores, dim=-1)
    return probs[:, 0:1] * s0 + probs[:, 1:2] * s1 + probs[:, 2:3] * p_norm


def _bar_1d_k3(b0, b1, b2, partial, query, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    qf = query.float() * (p_norm.shape[-1] ** -0.5)
    s0, s1, s2 = b0.float(), b1.float(), b2.float()
    scores = torch.stack(
        [(s0 * qf).sum(dim=-1), (s1 * qf).sum(dim=-1), (s2 * qf).sum(dim=-1), (p_norm * qf).sum(dim=-1)],
        dim=-1,
    )
    probs = F.softmax(scores, dim=-1)
    return probs[:, 0:1] * s0 + probs[:, 1:2] * s1 + probs[:, 2:3] * s2 + probs[:, 3:4] * p_norm


def _bar_1d_k4(b0, b1, b2, b3, partial, query, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    qf = query.float() * (p_norm.shape[-1] ** -0.5)
    s0, s1, s2, s3 = b0.float(), b1.float(), b2.float(), b3.float()
    scores = torch.stack(
        [
            (s0 * qf).sum(dim=-1), (s1 * qf).sum(dim=-1), (s2 * qf).sum(dim=-1),
            (s3 * qf).sum(dim=-1), (p_norm * qf).sum(dim=-1),
        ],
        dim=-1,
    )
    probs = F.softmax(scores, dim=-1)
    return probs[:, 0:1] * s0 + probs[:, 1:2] * s1 + probs[:, 2:3] * s2 + probs[:, 3:4] * s3 + probs[:, 4:5] * p_norm


def _bar_3d_k2(b0, b1, partial, query, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    q2 = query.squeeze(1).float() * (p_norm.shape[-1] ** -0.5)
    s0, s1 = b0.float(), b1.float()
    scores = torch.stack([F.linear(s0, q2), F.linear(s1, q2), F.linear(p_norm, q2)], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = (
        probs[:, :, 0:1] * s0.unsqueeze(1)
        + probs[:, :, 1:2] * s1.unsqueeze(1)
        + probs[:, :, 2:3] * p_norm.unsqueeze(1)
    )
    return out[:, 0], out[:, 1], out[:, 2]


def _bar_3d_k4(b0, b1, b2, b3, partial, query, eps: float):
    p_norm = unweighted_rms_norm_f32(partial, eps)
    q2 = query.squeeze(1).float() * (p_norm.shape[-1] ** -0.5)
    s0, s1, s2, s3 = b0.float(), b1.float(), b2.float(), b3.float()
    scores = torch.stack(
        [F.linear(s0, q2), F.linear(s1, q2), F.linear(s2, q2), F.linear(s3, q2), F.linear(p_norm, q2)],
        dim=-1,
    )
    probs = F.softmax(scores, dim=-1)
    out = (
        probs[:, :, 0:1] * s0.unsqueeze(1)
        + probs[:, :, 1:2] * s1.unsqueeze(1)
        + probs[:, :, 2:3] * s2.unsqueeze(1)
        + probs[:, :, 3:4] * s3.unsqueeze(1)
        + probs[:, :, 4:5] * p_norm.unsqueeze(1)
    )
    return out[:, 0], out[:, 1], out[:, 2]


_BAR_1D = {1: _bar_1d_k1, 2: _bar_1d_k2, 3: _bar_1d_k3, 4: _bar_1d_k4}
_BAR_3D = {2: _bar_3d_k2, 4: _bar_3d_k4}


def _block_attn_res(
    normed_blocks: list[torch.Tensor],
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float,
    use_fused: bool = False,
):
    if use_fused and _HAS_FUSED_INKLING_ATTNRES and partial.is_cuda:
        return fused_block_attn_res(normed_blocks, partial, query, eps)
    nb = len(normed_blocks)
    if query.ndim == 1:
        fn = _BAR_1D.get(nb)
        if fn is not None:
            return fn(*normed_blocks, partial, query, eps)
    else:
        fn = _BAR_3D.get(nb)
        if fn is not None:
            return fn(*normed_blocks, partial, query, eps)
    return _block_attn_res_general(normed_blocks, partial, query, eps)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
    """Exact ordered-accumulator cross-pass message AttnRes (adapted from sr-55/inkling-message-mix #0c3e47b)."""
    p_norm = unweighted_rms_norm_f32(prev_hidden, eps)
    states = [*prev_normed_blocks, p_norm]
    D = p_norm.shape[-1]
    L_loop, Q_num, _ = queries.shape
    qf = queries.float().reshape(L_loop * Q_num, D) * (D ** -0.5)
    scores = torch.stack([F.linear(s.float(), qf) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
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


def _sliding_attn_pre_dynqkv(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_static_w: torch.Tensor,
    q_wproj: torch.Tensor,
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
    q_raw = F.linear(q_in, wq.to(dt))
    q_conv = dynamic_sconv_tap_major(q_raw, q_in, q_static_w, q_wproj, same1, same2, same3, H).view(N, H, hd)
    q = scaled_l2_clip(q_conv, q_scale.view(H, hd), qk_clip)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv_tap_major(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv_tap_major(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
    v = unweighted_rms_norm_f32(v_conv, eps).to(dt)

    sinks = F.linear(q_in, wsink.to(dt)).float()
    rel_raw = F.linear(q_in, wrel.to(dt)).view(N, H, d_rel)
    rel_states = scaled_l2_clip(rel_raw, rel_scale.view(H, d_rel), rel_clip)
    return q, k, v, rel_states, sinks


def _full_attn_pre_dynqkv(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wq: torch.Tensor,
    q_static_w: torch.Tensor,
    q_wproj: torch.Tensor,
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
    q_raw = F.linear(q_in, wq.to(dt))
    q_conv = dynamic_sconv_tap_major(q_raw, q_in, q_static_w, q_wproj, same1, same2, same3, H).view(N, H, hd)
    q = (scaled_l2_clip(q_conv, q_scale.view(H, hd), qk_clip).float() * ls).to(dt)

    k_raw = F.linear(k_in, wk.to(dt))
    k_conv = dynamic_sconv_tap_major(k_raw, k_in, k_static_w, k_wproj, same1, same2, same3, KV).view(N, KV, hd)
    k = l2_clip(k_conv, qk_clip)

    v_raw = F.linear(v_in, wv.to(dt))
    v_conv = dynamic_sconv_tap_major(v_raw, v_in, v_static_w, v_wproj, same1, same2, same3, KV).view(N, KV, hd)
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
    act_is_bf16: bool,
):
    dt = torch.bfloat16 if act_is_bf16 else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_SLIDE_PRE_DYN = _sliding_attn_pre_dynqkv
_FULL_PRE = _full_attn_pre
_FULL_PRE_DYN = _full_attn_pre_dynqkv
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


_BAR_1D_EAGER = {1: _bar_1d_k1, 2: _bar_1d_k2, 3: _bar_1d_k3, 4: _bar_1d_k4}
_BAR_3D_EAGER = {2: _bar_3d_k2, 4: _bar_3d_k4}


def reset_compiled_blocks():
    """Reset compiled block functions back to eager (used between K=2 ensemble members before Dynamo reset)."""
    global _SLIDE_PRE, _SLIDE_PRE_DYN, _FULL_PRE, _FULL_PRE_DYN, _ATTN_POST, _MLP_POST, _MSG_GATE, _BAR_1D, _BAR_3D
    _SLIDE_PRE = _sliding_attn_pre
    _SLIDE_PRE_DYN = _sliding_attn_pre_dynqkv
    _FULL_PRE = _full_attn_pre
    _FULL_PRE_DYN = _full_attn_pre_dynqkv
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _BAR_1D = _BAR_1D_EAGER
    _BAR_3D = _BAR_3D_EAGER


def compile_blocks(compile_bar: bool = True, **kw):
    """Compile all fixed-shape dense stages (+ fixed-K Block AttnRes when Triton AttnRes is off)."""
    global _SLIDE_PRE, _SLIDE_PRE_DYN, _FULL_PRE, _FULL_PRE_DYN, _ATTN_POST, _MLP_POST, _MSG_GATE, _BAR_1D, _BAR_3D
    try:
        torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
    except Exception:
        pass
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _SLIDE_PRE_DYN = torch.compile(_sliding_attn_pre_dynqkv, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _FULL_PRE_DYN = torch.compile(_full_attn_pre_dynqkv, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    if compile_bar:
        _BAR_1D = {k: torch.compile(fn, **kw) for k, fn in _BAR_1D_EAGER.items()}
        _BAR_3D = {k: torch.compile(fn, **kw) for k, fn in _BAR_3D_EAGER.items()}


@contextlib.contextmanager
def eager_blocks():
    """Temporarily swaps compiled fixed-shape stages to eager for variable-length eval without Dynamo recompiles."""
    global _SLIDE_PRE, _SLIDE_PRE_DYN, _FULL_PRE, _FULL_PRE_DYN, _ATTN_POST, _MLP_POST, _MSG_GATE, _BAR_1D, _BAR_3D
    saved = (_SLIDE_PRE, _SLIDE_PRE_DYN, _FULL_PRE, _FULL_PRE_DYN, _ATTN_POST, _MLP_POST, _MSG_GATE, _BAR_1D, _BAR_3D)
    _SLIDE_PRE = _sliding_attn_pre
    _SLIDE_PRE_DYN = _sliding_attn_pre_dynqkv
    _FULL_PRE = _full_attn_pre
    _FULL_PRE_DYN = _full_attn_pre_dynqkv
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn
    _BAR_1D = _BAR_1D_EAGER
    _BAR_3D = _BAR_3D_EAGER
    try:
        yield
    finally:
        _SLIDE_PRE, _SLIDE_PRE_DYN, _FULL_PRE, _FULL_PRE_DYN, _ATTN_POST, _MLP_POST, _MSG_GATE, _BAR_1D, _BAR_3D = saved


class Block(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.is_sliding = ((layer_idx + 1) % 6 != 0)
        self.is_loop_layer = (c["loop_start"] <= layer_idx < c["loop_end"])
        self.is_block_boundary = (layer_idx % c["n_layers_per_attn_res_block"] == 0)
        self.use_dyn_qkv = bool(c.get("use_dyn_qkv", True))
        self.use_fused_attn = bool(c.get("use_fused_attn", False))
        self.use_fused_attnres = bool(c.get("use_fused_attnres", False))
        self.H, self.KV, self.hd, self.d_rel = H, KV, hd, d_rel
        self.window = c["sliding_window_size"]
        self.rel_ext = rel_ext
        self.qk_clip = c["qk_l2_clip_threshold"]
        self.rel_clip = c["rel_l2_clip_threshold"]
        self.gate_cap = c["mlp_gate_softcap"]
        self.up_cap = c["mlp_up_softcap"]
        self.eps = c["eps"]
        self.drop_mlp = 0.0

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
        if self.use_dyn_qkv:
            self.q_sconv_static = nn.Parameter(torch.zeros(sconv, 1, H * hd))
            self.q_sconv_proj = nn.Linear(D, H * sconv, bias=False)
            self.k_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.k_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
            self.v_sconv_static = nn.Parameter(torch.zeros(sconv, 1, KV * hd))
            self.v_sconv_proj = nn.Linear(D, KV * sconv, bias=False)
        elif self.is_sliding:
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

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sliding, bounds_full = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states

        if self.is_sliding:
            h_in = hidden_states if self.attn_res_query is None else _block_attn_res(
                normed_blocks, hidden_states, self.attn_res_query, self.eps, self.use_fused_attnres
            )
            if messages is None:
                q_in = k_in = v_in = rms_norm_f32(h_in, self.input_layernorm, self.eps).to(dtype)
            else:
                qm, km, vm, mm = messages
                q_in = rms_norm_f32(self.q_msg_gate(h_in, qm), self.input_layernorm, self.eps).to(dtype)
                k_in = rms_norm_f32(self.k_msg_gate(h_in, km), self.input_layernorm, self.eps).to(dtype)
                v_in = rms_norm_f32(self.v_msg_gate(h_in, vm), self.input_layernorm, self.eps).to(dtype)
            if self.use_dyn_qkv:
                q, k, v, rel_states, sinks = _SLIDE_PRE_DYN(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_sconv_static, self.q_sconv_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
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
                qh, kh, vh = _block_attn_res(
                    normed_blocks, hidden_states, self.attn_res_query, self.eps, self.use_fused_attnres
                )
            if messages is not None:
                qm, km, vm, mm = messages
                qh = self.q_msg_gate(qh, qm)
                kh = self.k_msg_gate(kh, km)
                vh = self.v_msg_gate(vh, vm)
            q_in = rms_norm_f32(qh, self.q_input_layernorm, self.eps).to(dtype)
            k_in = rms_norm_f32(kh, self.k_input_layernorm, self.eps).to(dtype)
            v_in = rms_norm_f32(vh, self.v_input_layernorm, self.eps).to(dtype)
            if self.use_dyn_qkv:
                q, k, v, rel_states, sinks = _FULL_PRE_DYN(
                    q_in, k_in, v_in,
                    self.q_proj.weight, self.q_sconv_static, self.q_sconv_proj.weight, self.q_scale,
                    self.k_proj.weight, self.k_sconv_static, self.k_sconv_proj.weight,
                    self.v_proj.weight, self.v_sconv_static, self.v_sconv_proj.weight,
                    self.sink_proj.weight, self.rel_linear.weight, self.rel_scale,
                    log_scale, same1, same2, same3,
                    self.H, self.KV, self.hd, self.d_rel, self.qk_clip, self.rel_clip, self.eps,
                )
            else:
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
            if self.use_fused_attn and _HAS_FUSED_INKLING_ATTN:
                attn_out = inkling_attn_fused(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    bounds=(bounds_sliding if self.is_sliding else bounds_full),
                )
            else:
                attn_out = _InklingTritonAttn.apply(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                )
        else:
            attn_out = inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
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

        m_in = _block_attn_res(mlp_blocks, residual, self.mlp_res_query, self.eps, self.use_fused_attnres)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        m_f32 = _MLP_POST(
            m_in, self.post_attention_layernorm,
            self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            dtype == torch.bfloat16,
        )
        if self.training and self.drop_mlp > 0.0:
            m_f32 = F.dropout(m_f32, p=self.drop_mlp, training=True)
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

        # Training-only detached-head TF-MTP-2 (stripped at save -> zero inference cost)
        self.use_mtp2 = bool(self.c.get("use_mtp2", False))
        if self.use_mtp2:
            self.mtp2_proj = nn.Linear(D, D, bias=False)
            self.mtp2_norm = nn.Parameter(torch.ones(D))
        else:
            self.mtp2_proj = None
            self.register_parameter("mtp2_norm", None)

        # Compile-away SurfaceEmbedding index table (folded into embed.weight at save -> zero inference cost)
        self.register_buffer("surface_rows", None, persistent=False)

        # Cooldown-annealed dropout rates (outside compiled kernels -> zero recompiles)
        self.drop_emb = 0.0
        self.drop_head = 0.0

    def set_dropout(self, drop_emb: float = 0.0, drop_mlp: float = 0.0, drop_head: float = 0.0):
        self.drop_emb = float(drop_emb)
        self.drop_head = float(drop_head)
        for blk in self.layers:
            blk.drop_mlp = float(drop_mlp)

    def set_use_fused_attn(self, flag: bool):
        use_f = bool(flag) and _HAS_FUSED_INKLING_ATTN
        self.c["use_fused_attn"] = use_f
        for blk in self.layers:
            blk.use_fused_attn = use_f

    def set_use_fused_attnres(self, flag: bool):
        use_f = bool(flag) and _HAS_FUSED_INKLING_ATTNRES
        self.c["use_fused_attnres"] = use_f
        for blk in self.layers:
            blk.use_fused_attnres = use_f

    def attach_surface_rows(self, tok):
        """Attaches compile-away lexical surface_rows table (zero extra params)."""
        if not self.c.get("use_surface_emb", False) or not isinstance(tok, CopyTikTok):
            self.surface_rows = None
            return
        _, _, canon_lut, _ = build_transducer_conjugate_tables(tok, self.c["vocab"])
        rows = LEX.surface_rows(tok.pb[:self.c["vocab"]], canon_lut, specials=tok.special_tokens.values())
        self.surface_rows = rows.to(self.embed.weight.device)

    @torch.no_grad()
    def fold_surface_rows(self):
        """Materializes shared SurfaceEmbedding channels into `embed.weight` permanently (zero scoring cost)."""
        if self.surface_rows is None:
            return
        rows = self.surface_rows.to(self.embed.weight.device)
        w = self.embed.weight.data
        d = w.shape[1]
        c1 = d // 2
        c2 = (3 * d) // 4
        c3 = (7 * d) // 8
        w[:, c1:c2].copy_(w[rows[:, 0], c1:c2])
        w[:, c2:c3].copy_(w[rows[:, 1], c2:c3])
        w[:, c3:].copy_(w[rows[:, 2], c3:])
        self.surface_rows = None
        self.c["use_surface_emb"] = False

    def export_inference_state_dict(self):
        """Returns clean FP32/BF16 inference state_dict with SurfaceEmbedding folded and training-only MTP stripped."""
        sd = {}
        rows = self.surface_rows
        for k, v in self.state_dict().items():
            if k.startswith("mtp2_") or k == "surface_rows":
                continue
            t = v.detach().clone()
            if k == "embed.weight" and rows is not None:
                r = rows.to(t.device)
                d = t.shape[1]
                c1, c2, c3 = d // 2, (3 * d) // 4, (7 * d) // 8
                t[:, c1:c2].copy_(t[r[:, 0], c1:c2])
                t[:, c2:c3].copy_(t[r[:, 1], c2:c3])
                t[:, c3:].copy_(t[r[:, 2], c3:])
            sd[k] = t
        return sd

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

        if self.mtp2_proj is not None:
            self.mtp2_proj.weight.copy_(tn(self.mtp2_proj.weight.shape) / math.sqrt(D))
            self.mtp2_norm.fill_(1.0)

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.attn_res_query is not None:
                blk.attn_res_query.zero_()
            blk.mlp_res_query.zero_()
            if blk.is_sliding:
                blk.input_layernorm.fill_(1.0)
                if blk.use_dyn_qkv:
                    blk.q_sconv_static.zero_()
                    blk.k_sconv_static.zero_()
                    blk.v_sconv_static.zero_()
                else:
                    blk.k_sconv.copy_(tn(blk.k_sconv.shape) * sconv_std)
                    blk.v_sconv.copy_(tn(blk.v_sconv.shape) * sconv_std)
            else:
                blk.q_input_layernorm.fill_(1.0)
                blk.k_input_layernorm.fill_(1.0)
                blk.v_input_layernorm.fill_(1.0)
                if blk.use_dyn_qkv:
                    blk.q_sconv_static.zero_()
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
        mtp = sum(p.numel() for n, p in self.named_parameters() if n.startswith("mtp2_"))
        non_emb = total - emb - head - mtp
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
            inference_params=total - mtp,
            embed_params=emb,
            lm_head_params=head,
            mtp_params=mtp,
            non_embed_params=non_emb,
            logical_non_embed_params=logical_non_emb,
        )

    def mtp2_hidden(self, h: torch.Tensor) -> torch.Tensor:
        """Projects final hidden state `h` -> `t+2` prediction hidden state (training-only detached head)."""
        assert self.mtp2_proj is not None
        dt = h.dtype
        z = F.linear(h, self.mtp2_proj.weight.to(dt))
        return rms_norm_f32(h.float() + z.float(), self.mtp2_norm, self.c["eps"]).to(dt)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or fp32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        act_dtype = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if (
            ids.is_cuda
            and bool(self.c.get("use_fused_attn", False))
            and _HAS_FUSED_INKLING_ATTN
            and precompute_attn_bounds is not None
        ):
            N_tot = ids.numel()
            win = int(self.c["sliding_window_size"])
            bounds_sliding = precompute_attn_bounds(doc_start, doc_end, N_tot, True, win)
            bounds_full = precompute_attn_bounds(doc_start, doc_end, N_tot, False, win)
        else:
            bounds_sliding = None
            bounds_full = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, bounds_sliding, bounds_full)

        if self.surface_rows is not None:
            emb_raw = LEX.embed(ids, self.embed.weight, self.surface_rows)
        else:
            emb_raw = self.embed(ids)
        hidden_states = rms_norm(emb_raw, self.embed_norm, eps).to(act_dtype)
        if self.training and self.drop_emb > 0.0:
            hidden_states = F.dropout(hidden_states, p=self.drop_emb, training=True)

        normed_blocks: list[torch.Tensor] = []
        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]

        # Prelude layers
        for blk in self.layers[:loop_start]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        preserve_rng = bool(self.training and any(blk.drop_mlp > 0.0 for blk in self.layers[loop_start:loop_end]))

        # Pass 1 over looped core layers
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(
                    blk, hidden_states, normed_blocks, None, meta,
                    use_reentrant=False, preserve_rng_state=preserve_rng,
                )
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Subsequent passes over looped core with cross-pass messages
        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, msgs_i, meta,
                        use_reentrant=False, preserve_rng_state=preserve_rng,
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Post-loop coda layers
        for blk in self.layers[loop_end:]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _block_attn_res(
            normed_blocks, hidden_states, self.final_input_query, eps,
            bool(self.c.get("use_fused_attnres", False)),
        )
        out = rms_norm_f32(final_h, self.norm, eps).to(act_dtype)
        if self.training and self.drop_head > 0.0:
            out = F.dropout(out, p=self.drop_head, training=True)
        return out


# --------------------------------------------------------------------------------------------- Spec 8.2 Interface
class _M:
    """Strictly causal, strictly stateless Spec 8.2 model wrapper (single model or K-member Hybrid Linear+PoE ensemble)."""

    def __init__(
        self,
        models: list[Inkling2Mini],
        weights: list[float],
        tok: CopyTikTok,
        device: torch.device,
        context: int,
        beta_geo: float = 0.0,
        inv_temp: float = 1.0,
    ):
        self.models = models
        w_sum = sum(weights)
        self.weights = [float(w) / w_sum for w in weights]
        self.beta_geo = float(beta_geo)
        self.inv_temp = float(inv_temp)
        self.tok = tok
        self.device = torch.device(device)
        self.bos_id = int(tok.bos_id)
        self.eos_id = int(tok.eos_id)
        self.context = int(context)
        head_dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self._head_weights = [m.lm_head.weight.detach().to(device=self.device, dtype=head_dt).contiguous() for m in self.models]

    def tokenize(self, text: str) -> list[int]:
        return self.tok.encode(text)

    def detokenize(self, tokens) -> str:
        return self.tok.decode(tokens)

    def token_offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tok.token_offsets(text)

    @torch.no_grad()
    def logits(self, tokens) -> torch.Tensor:
        ids = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        was_1d = (ids.ndim == 1)
        if was_1d:
            ids = ids.unsqueeze(0)
        B, T = ids.shape
        V = self.models[0].c["vocab"]
        if B * T == 0:
            return torch.empty((0, V) if was_1d else (B, 0, V), dtype=torch.float32, device=self.device)

        cu, mx = doc_boundaries(ids, eos_id=self.eos_id)
        flat_ids = ids.reshape(-1)
        N = B * T
        chunk = 4096

        if len(self.models) == 1:
            m = self.models[0]
            n_passes = int(m.c.get("eval_num_passes", m.c["loop_num_passes"]))
            h = m.hidden(flat_ids, cu, mx, num_passes=n_passes)
            W = self._head_weights[0].to(h.dtype)
            out = torch.empty((N, V), dtype=torch.float32, device=self.device)
            it = self.inv_temp
            for i in range(0, N, chunk):
                lg = F.linear(h[i:i + chunk], W).float()
                out[i:i + chunk] = lg * it if it != 1.0 else lg
            return out if was_1d else out.view(B, T, V)

        # K-member Hybrid Linear + PoE log-score mixture in 4096-token chunks (bounded peak VRAM, strictly causal & stateless)
        h_list = []
        w_list = []
        for idx_m, (m, w) in enumerate(zip(self.models, self.weights)):
            n_passes = int(m.c.get("eval_num_passes", m.c["loop_num_passes"]))
            hm = m.hidden(flat_ids, cu, mx, num_passes=n_passes)
            h_list.append(hm)
            w_list.append((self._head_weights[idx_m].to(hm.dtype), float(w), math.log(max(w, 1e-12))))
        out = torch.empty((N, V), dtype=torch.float32, device=self.device)
        bg = self.beta_geo
        it = self.inv_temp
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            log_lin = None
            log_poe = None
            for hm, (Wm, wf, log_w) in zip(h_list, w_list):
                lp = F.log_softmax(F.linear(hm[i:j], Wm).float(), dim=-1)
                lp_w = lp + log_w
                log_lin = lp_w if log_lin is None else torch.logaddexp(log_lin, lp_w)
                if bg != 0.0:
                    log_poe = lp * wf if log_poe is None else (log_poe + lp * wf)
            mix = ((1.0 - bg) * log_lin + bg * log_poe) if (bg != 0.0 and log_poe is not None) else log_lin
            out[i:j] = mix * it if it != 1.0 else mix
        return out if was_1d else out.view(B, T, V)


def _load_single_member(cfg_path: str, w_path: str, device: torch.device) -> Inkling2Mini:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg = dict(CONFIG, **cfg)
    cfg["use_mtp2"] = False
    cfg["use_surface_emb"] = False
    m = Inkling2Mini(cfg)
    sd = torch.load(w_path, map_location="cpu", weights_only=True)
    # Strip any legacy training-only keys gracefully
    sd = {k: v for k, v in sd.items() if not k.startswith("mtp2_") and k != "surface_rows"}
    m.load_state_dict(sd, strict=True)
    m.to(device=device, dtype=torch.float32)
    m.eval()
    return m


def load(out_dir: str, device="cuda"):
    """Spec 8.2 loader: returns `_M` ready for `nanotb.score`."""
    dev = torch.device(device)
    tok = CopyTikTok.load(os.path.join(out_dir, "copy_tiktok.json"))

    ens_path = os.path.join(out_dir, "models.json")
    if os.path.isfile(ens_path):
        with open(ens_path, "r", encoding="utf-8") as f:
            spec = json.load(f)
        models, weights = [], []
        ctx = int(spec.get("context", 32768))
        beta_geo = float(spec.get("beta_geo", 0.0))
        inv_temp = float(spec.get("inv_temp", 1.0))
        for item in spec["members"]:
            m = _load_single_member(
                os.path.join(out_dir, item["config"]),
                os.path.join(out_dir, item["weights"]),
                dev,
            )
            models.append(m)
            weights.append(float(item.get("weight", 1.0)))
        return _M(models, weights, tok, dev, ctx, beta_geo=beta_geo, inv_temp=inv_temp)

    cfg_path = os.path.join(out_dir, "config.json")
    w_path = os.path.join(out_dir, "weights.pt")
    m = _load_single_member(cfg_path, w_path, dev)
    return _M([m], [1.0], tok, dev, int(m.c.get("seq_len", 32768)), inv_temp=float(m.c.get("eval_inv_temp", 1.0)))
