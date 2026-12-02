"""Pure-Trunk Scaled Inkling-2-Mini (Group C, zero pointer/copy/TTT modules).

Architecture & verified Group A / B / D upgrades:
  - Group A (`inkling_2_mini`): Looped hybrid 5:1 sliding/full decoder with k=4 causal short convolutions
    (static on sliding layers, dynamic on full layers), input-conditioned relative position bias (d_rel=16,
    rel_extent=1024), per-token attention sinks, sigmoid output gate, Block Attention Residuals, and rank-R
    cross-pass message gates (`loop_num_passes=3`, 2.0x logical depth).
  - Bug fix: dynamic `eos_id` in `doc_boundaries` (supports fitted `CopyTikTok` vocabularies cleanly).
  - Group B anti-memorization: cooldown-annealable `emb_drop`, `mlp_drop`, and token-level stochastic depth
    (`loop_drop_path`) on loop passes >= 1 (pass 0 always runs so every DDP parameter receives grads).
  - Compile-away `SurfaceEmbedding` (`lexical.py`, sr-51/layout-surface@1ab97d7): algebraically folded into
    `embed.weight` before SWA/save (0ms eval cost, 0.0 numerical diff).
  - Group D fast & memory-optimal kernels:
    (1) Single FP32 cuBLAS GEMM for `d_rel_proj_w` in `_InklingTritonAttn.backward` (replaces `einsum`),
    (2) Per-layer `bmm` cross-pass `message_attn_res_layer` inside `grad_ckpt` (cuts cross-pass activation
        VRAM from 6.4 GB -> 0.2 GB on 24L while mathematically equivalent to `message_attn_res_all`).

Spec 8.2 interface: `load(out_dir, device) -> _M` with `tokenize / detokenize / token_offsets / bos_id / context / logits`.
"""
import json
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import lexical
import tok_utils as TU

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

try:
    import inkling_attn_fused as _IAF
    _HAS_FUSED_ATTN = _HAS_TRITON
except ImportError:
    _IAF = None
    _HAS_FUSED_ATTN = False

BOS_ID = TU.BOS_ID
EOS_ID = TU.EOS_ID

CONFIG = dict(
    vocab=32768,
    hidden=768,
    inter=2048,
    layers=12,
    heads=12,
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
    loop_gate_rank=24,
    eps=1e-6,
    seq_len=32768,
    bos_id=BOS_ID,
    eos_id=EOS_ID,
    checkpoint_loop=True,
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


# --------------------------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int = EOS_ID):
    """ids [B, T] (CPU or GPU) -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after EOS)."""
    B, T = ids_2d.shape
    starts = torch.zeros(B, T, dtype=torch.bool, device=ids_2d.device)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = torch.nonzero(starts.flatten()).flatten().to(torch.int32)
    cu = torch.cat([pos, torch.tensor([B * T], dtype=torch.int32, device=ids_2d.device)])
    max_len = int((cu[1:] - cu[:-1]).max()) if cu.numel() > 1 else 0
    return cu, max_len


def build_doc_meta(cu_seqlens: torch.Tensor, n_tokens: int, n_floor: int, alpha: float):
    """Precompute per-token document bounds, log-position scale, and 3-lag same-document masks without host sync.

    Integrates Group D linear expansion (`sr-54/inkling-docmeta@6f05c06`) + single-doc fast path
    (`sr-56/inkling-linear-docmeta@181f88f6`): avoids searchsorted and builds contiguous bounds.
    """
    device = cu_seqlens.device
    idx = torch.arange(n_tokens, device=device, dtype=torch.int32)
    if cu_seqlens.numel() == 2:
        doc_start = torch.zeros_like(idx)
        doc_end = torch.full_like(idx, n_tokens)
        doc_pos = idx
    else:
        lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).long()
        seg = torch.repeat_interleave(lengths, output_size=n_tokens)
        doc_start = cu_seqlens[seg]
        doc_end = cu_seqlens[seg + 1]
        doc_pos = idx - doc_start
    log_scale = 1.0 + alpha * torch.log(((doc_pos + 1).float() / float(n_floor)).clamp(min=1.0))
    same1 = (doc_pos[1:] >= 1).float().unsqueeze(-1) if n_tokens > 1 else idx.new_zeros((0, 1), dtype=torch.float32)
    same2 = (doc_pos[2:] >= 2).float().unsqueeze(-1) if n_tokens > 2 else idx.new_zeros((0, 1), dtype=torch.float32)
    same3 = (doc_pos[3:] >= 3).float().unsqueeze(-1) if n_tokens > 3 else idx.new_zeros((0, 1), dtype=torch.float32)
    return doc_start, doc_end, log_scale, same1, same2, same3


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
    """4-tap dynamic causal short conv `(dyn_conv(x, dyn_in) + x) / 3` for full-attention K/V, isolated per doc.

    Uses Group D tap-major layout (`sr-56/inkling-tap-major@82fddd10`) to materialize `[4, N, C]` directly
    without an intermediate `[N, H, hd, 4]` broadcast + permute.
    """
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dt = x.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 4).permute(2, 0, 1).contiguous().unsqueeze(-1)
    st_w = static_w3.squeeze(1).float().view(4, 1, num_heads, hd)
    w = (st_w + dyn_w).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(dt)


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
    """Fused Triton attention with Group D cuBLAS FP32 GEMM for `d_rel_proj_w`."""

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
        BLOCK_M_DKV, BLOCK_N_DKV = 32, 64
        _inkling_attn_bwd_dkv_kernel[(triton.cdiv(N, BLOCK_N_DKV), KV)](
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
            BLOCK_M=BLOCK_M_DKV, BLOCK_N=BLOCK_N_DKV,
            num_warps=8, num_stages=2,
        )
        del rel_logits
        d_rel_states = (d_rel_logits @ rel_proj_w.float()).to(rel_states.dtype)
        # Group D cuBLAS FP32 GEMM replacing `torch.einsum("nhd,nhr->dr", ...)`
        d_rel_proj_w = (
            d_rel_logits.reshape(-1, ctx.rel_ext).t()
            @ rel_states.reshape(-1, rel_states.shape[-1]).float()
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
    """Exact differentiable FP32 PyTorch reference (used on CPU and in equivalence tests)."""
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


def message_attn_res_layer(prev_states_stack: torch.Tensor, msg_q: torch.Tensor):
    """Per-layer `bmm` cross-pass message attention (mathematically equal to `message_attn_res_all[li]`,
    saves 32x VRAM on 24L by avoiding `[L_loop, 4, N, D]` materialization outside `grad_ckpt`).

    prev_states_stack: [N, K, D] (already unweighted-RMSNormed in bf16/f32)
    msg_q: [4, D]
    returns: tuple of 4 tensors (qm, km, vm, mm) each [N, D] in `prev_states_stack.dtype`.
    """
    D = prev_states_stack.shape[-1]
    qf = msg_q.float() * (D ** -0.5)
    st_f = prev_states_stack.float()
    scores = F.linear(st_f, qf).transpose(1, 2)          # [N, 4, K]
    probs = F.softmax(scores, dim=-1)                    # [N, 4, K]
    out = torch.bmm(probs, st_f).to(prev_states_stack.dtype)
    return out.unbind(1)


def _msg_gate_fn(
    h: torch.Tensor,
    m: torch.Tensor,
    w_down: torch.Tensor,
    w_forget: torch.Tensor,
    w_msg: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hf, mf = h.float(), m.float()
    dt = m.dtype
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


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
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
    wq: torch.Tensor, q_scale: torch.Tensor,
    wk: torch.Tensor, k_sconv_w: torch.Tensor,
    wv: torch.Tensor, v_sconv_w: torch.Tensor,
    wsink: torch.Tensor, wrel: torch.Tensor, rel_scale: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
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
    q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor,
    wq: torch.Tensor, q_scale: torch.Tensor,
    wk: torch.Tensor, k_static_w: torch.Tensor, k_wproj: torch.Tensor,
    wv: torch.Tensor, v_static_w: torch.Tensor, v_wproj: torch.Tensor,
    wsink: torch.Tensor, wrel: torch.Tensor, rel_scale: torch.Tensor,
    log_scale: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    H: int, KV: int, hd: int, d_rel: int, qk_clip: float, rel_clip: float, eps: float,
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
    attn_out: torch.Tensor, q_in: torch.Tensor,
    wo_gate: torch.Tensor, wo: torch.Tensor, pa_sconv_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(
    mlp_in_f32: torch.Tensor, ln_w: torch.Tensor,
    wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, pm_sconv_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    gate_cap: float, up_cap: float, eps: float, out_dtype: torch.dtype,
):
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(out_dtype)
    gate = F.linear(h, wg.to(out_dtype)).float()
    up = F.linear(h, wu.to(out_dtype)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(out_dtype)
    out = F.linear(act, wd.to(out_dtype))
    return static_sconv(out, pm_sconv_w, same1, same2, same3).float()


_SLIDE_PRE = _sliding_attn_pre
_FULL_PRE = _full_attn_pre
_ATTN_POST = _attn_out_and_sconv
_MLP_POST = _mlp_and_sconv


def compile_blocks(**kw):
    """Compile fixed-shape projection/norm/short-conv/gate stages; Triton attention runs directly."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)


def uncompile_blocks():
    """Restore eager stage callables so variable-length eval/SWA windows never trigger Inductor recompiles."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _MSG_GATE = _msg_gate_fn


class _EagerBlocksCtx:
    def __enter__(self):
        global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
        self._saved = (_SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE)
        uncompile_blocks()
        return self

    def __exit__(self, exc_type, exc, tb):
        global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE
        _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _MSG_GATE = self._saved
        return False


def eager_blocks():
    """Context manager: temporarily bypass compiled block stages for variable-length probe evaluation."""
    return _EagerBlocksCtx()


def _token_drop_path(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Token-level stochastic depth: drops residual update on fraction `p` of tokens while keeping all grads active."""
    if not training or p <= 0.0:
        return x
    keep = 1.0 - p
    mask = (torch.rand((x.shape[0], 1), device=x.device, dtype=x.dtype) < keep).to(x.dtype)
    return x * (mask * (1.0 / keep))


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
        self.mlp_drop = 0.0
        self.loop_drop_path = 0.0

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

        self.gate_proj = nn.Linear(D, I, bias=False)
        self.up_proj = nn.Linear(D, I, bias=False)
        self.down_proj = nn.Linear(I, D, bias=False)

        if self.is_loop_layer:
            self.q_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.k_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.v_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)
            self.mlp_msg_gate = MessageGate(D, c["loop_gate_rank"], self.eps)

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], prev_states_stack, msg_q, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        dtype = hidden_states.dtype
        block_residual = hidden_states
        messages = None if (prev_states_stack is None or msg_q is None) else message_attn_res_layer(prev_states_stack, msg_q)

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

        if _HAS_FUSED_ATTN and q.is_cuda and self.hd >= 16 and self.d_rel >= 16:
            attn_out = _IAF.inkling_attn_fused(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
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

        a_f32 = _ATTN_POST(
            attn_out, q_in, self.o_gate_proj.weight, self.o_proj.weight,
            self.post_attn_sconv, same1, same2, same3,
        )
        if messages is not None and self.loop_drop_path > 0.0 and self.training:
            a_f32 = _token_drop_path(a_f32, self.loop_drop_path, True)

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
            self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps, dtype,
        )
        if self.training:
            if self.mlp_drop > 0.0:
                m_f32 = F.dropout(m_f32, p=self.mlp_drop, training=True)
            if messages is not None and self.loop_drop_path > 0.0:
                m_f32 = _token_drop_path(m_f32, self.loop_drop_path, True)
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
        self.bos_id = int(self.c.get("bos_id", BOS_ID))
        self.eos_id = int(self.c.get("eos_id", EOS_ID))
        self.emb_drop = 0.0
        self.surface_rows = None
        self.head_surface_rows = None

        self.embed = nn.Embedding(self.c["vocab"], D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([Block(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, self.c["vocab"], bias=False)

    def attach_surface_rows(self, rows: torch.Tensor, zero_dead: bool = True):
        self.surface_rows = rows.to(device=self.embed.weight.device, dtype=torch.long)
        if zero_dead:
            lexical.zero_non_owner_(self.embed.weight.data, self.surface_rows)

    def attach_head_surface_rows(self, rows: torch.Tensor, zero_dead: bool = True):
        self.head_surface_rows = rows.to(device=self.lm_head.weight.device, dtype=torch.long)
        if zero_dead:
            lexical.zero_non_owner_(self.lm_head.weight.data, self.head_surface_rows)

    def effective_lm_head_weight(self) -> torch.Tensor:
        if self.head_surface_rows is None:
            return self.lm_head.weight
        return lexical.compose_vocab(self.lm_head.weight, self.head_surface_rows)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_rows is not None:
            lexical.fold_surface_into_embed(self.embed.weight, self.surface_rows)
            self.surface_rows = None
        if self.head_surface_rows is not None:
            lexical.fold_surface_into_embed(self.lm_head.weight, self.head_surface_rows)
            self.head_surface_rows = None

    def set_drop_rates(self, emb_drop: float = 0.0, mlp_drop: float = 0.0, loop_drop_path: float = 0.0):
        self.emb_drop = float(emb_drop)
        for blk in self.layers:
            blk.mlp_drop = float(mlp_drop)
            blk.loop_drop_path = float(loop_drop_path)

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
        logical_non_emb = (
            (non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_params + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            non_embed_params=non_emb,
            logical_non_embed_params=logical_non_emb,
        )

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_rows is None:
            return self.embed(ids)
        return lexical.embed(ids, self.embed.weight, self.surface_rows)

    def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes: int | None = None):
        """ids [N] (flattened windows) -> final-normed hidden states [N, D] in bf16 (CUDA) or f32 (CPU)."""
        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        dt = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens)

        hidden_states = rms_norm(self.embed_tokens(ids), self.embed_norm, eps).to(dt)
        if self.training and self.emb_drop > 0.0:
            hidden_states = F.dropout(hidden_states, p=self.emb_drop, training=True)
        normed_blocks: list[torch.Tensor] = []

        loop_start, loop_end = self.c["loop_start"], self.c["loop_end"]
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))
        use_ckpt_ends = torch.is_grad_enabled() and bool(self.c.get("checkpoint_ends", False))

        for blk in self.layers[:loop_start]:
            if use_ckpt_ends:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        pre_loop_hidden = hidden_states
        pre_loop_blocks = list(normed_blocks)
        num_pre_loop_blocks = len(pre_loop_blocks)

        # Pass 0 over looped core (no cross-pass messages)
        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        # Passes 1..n_passes-1 restart from prelude output and receive per-layer cross-pass messages
        for _ in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            p_norm = unweighted_rms_norm_f32(hidden_states, eps).to(dt)
            prev_states_stack = torch.stack([*prev_blocks, p_norm], dim=1)   # [N, K, D]
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                mq_i = self.message_queries[li]
                if use_ckpt:
                    new_h, nbr = grad_ckpt(
                        blk, hidden_states, normed_blocks, prev_states_stack, mq_i, meta, use_reentrant=False
                    )
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, prev_states_stack, mq_i, meta)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        for blk in self.layers[loop_end:]:
            if use_ckpt_ends:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, None, meta, use_reentrant=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        return rms_norm_f32(final_h, self.norm, eps).to(dt)


def flops_per_token(c: dict, seq_len: int | None = None) -> dict:
    """Analytical forward FLOPs/token for Inkling2Mini at context `seq_len`."""
    T = int(c["seq_len"] if seq_len is None else seq_len)
    D, I, H, KV, hd, d_rel, rel_ext, W = (
        c["hidden"], c["inter"], c["heads"], c["kv_heads"], c["head_dim"],
        c["d_rel"], c["rel_extent"], c["sliding_window_size"],
    )
    L, ls, le, npass = c["layers"], c["loop_start"], c["loop_end"], c["loop_num_passes"]
    R = c["loop_gate_rank"]
    linear_f = 0
    attn_f = 0
    for idx in range(L):
        visits = npass if (ls <= idx < le) else 1
        is_slide = ((idx + 1) % 6 != 0)
        qkv_o = D * (H * hd + 2 * KV * hd + H * hd + H * hd) + D * (H + H * d_rel) + H * d_rel * rel_ext
        ffn = 3 * D * I
        per_visit_lin = 2 * (qkv_o + ffn)
        linear_f += visits * per_visit_lin
        if ls <= idx < le and npass > 1:
            linear_f += (npass - 1) * 4 * 2 * (2 * D * R + 2 * R * D)
        win_eff = min(T, W) if is_slide else T
        attn_f += visits * 2 * H * hd * win_eff
    head_f = 2 * D * c["vocab"]
    tot = linear_f + attn_f + head_f
    return dict(
        forward_gflops_per_tok=round(tot / 1e9, 4),
        linear_gflops=round(linear_f / 1e9, 4),
        attn_gflops=round(attn_f / 1e9, 4),
        head_gflops=round(head_f / 1e9, 4),
    )


class _M:
    """Spec 8.2 model object (stateless, causal, zero test-time adaptation)."""

    def __init__(self, model: Inkling2Mini, tok, device: torch.device, context: int, num_passes: int | None = None):
        self.model, self.tok, self.device = model, tok, device
        self.is_copy_tok = isinstance(tok, TU.CopyTikTok)
        self.bos_id = int(tok.bos_id) if self.is_copy_tok else None
        self.context = int(context)
        self.num_passes = num_passes

    def eval(self):
        self.model.eval()
        return self

    def tokenize(self, text: str):
        if self.is_copy_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self.is_copy_tok:
            return self.tok.decode([int(i) for i in ids])
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self.is_copy_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"Input length {T} exceeds context {self.context}"
        cu, mx = doc_boundaries(ids, eos_id=self.model.eos_id)
        h = self.model.hidden(ids.flatten(), cu, mx, num_passes=self.num_passes)
        dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        W = self.model.lm_head.weight
        if W.dtype != dt:
            W = W.to(dt)
        # Group D (sr-53/inkling-score-head@a73df506+80824f66): immutable pre-cast BF16 head +
        # native-precision logits output; nanotb.bpb casts 2048-row chunks to FP32 (bitwise-identical).
        out = torch.empty(B * T, W.shape[0], dtype=dt, device=self.device)
        for i in range(0, B * T, 4096):
            out[i:i + 4096] = h[i:i + 4096].to(dt) @ W.t()
        return out.view(B, T, -1)


class _MEnsemble:
    """Spec 8.2 pure-static K-member heterogeneous Inkling2Mini ensemble (stateless, causal, 0% TTA).

    Computes each member's hidden states `h_k: [N, D_k]` (~67-100 MB each in BF16 on 32K windows)
    and streams 4096-row chunks through each `lm_head` in FP32 to form exact:
      - Linear probability mixture (`beta_geo == 0.0`): log(sum_k w_k * softmax(z_k / tau_k))
      - Geometric / Product-of-Experts (`beta_geo == 1.0`): sum_k (w_k / tau_k) * z_k
      - Hybrid Linear + PoE (`0 < beta_geo < 1`): (1 - beta_geo) * lp_lin + beta_geo * sum_k w_k * lp_k
    Returns FP32 `[B, T, V]` (4.29 GB on 80 GB H100) for zero BF16 log-prob quantization loss.
    """

    def __init__(
        self,
        models: list[Inkling2Mini],
        weights: list[float],
        taus: list[float],
        beta_geo: float,
        tok,
        device: torch.device,
        context: int,
    ):
        self.models = models
        w_sum = sum(max(float(w), 1e-8) for w in weights)
        self.weights = [max(float(w), 1e-8) / w_sum for w in weights]
        self.log_weights = [math.log(w) for w in self.weights]
        self.inv_taus = [1.0 / max(float(t), 1e-4) for t in taus]
        self.beta_geo = float(min(max(beta_geo, 0.0), 1.0))
        self.tok = tok
        self.device = device
        self.is_copy_tok = isinstance(tok, TU.CopyTikTok)
        self.bos_id = int(tok.bos_id) if self.is_copy_tok else None
        self.context = int(context)

    def eval(self):
        for m in self.models:
            m.eval()
        return self

    def tokenize(self, text: str):
        if self.is_copy_tok:
            return self.tok.encode(text)
        return self.tok.encode(text, add_special_tokens=False).ids

    def detokenize(self, ids):
        if self.is_copy_tok:
            return self.tok.decode([int(i) for i in ids])
        return self.tok.decode([int(i) for i in ids], skip_special_tokens=False)

    def token_offsets(self, text: str):
        if self.is_copy_tok:
            return self.tok.token_offsets(text)
        return self.tok.encode(text, add_special_tokens=False).offsets

    @torch.no_grad()
    def logits(self, ids: torch.Tensor):
        ids = ids.to(self.device, dtype=torch.long)
        B, T = ids.shape
        assert T <= self.context, f"Input length {T} exceeds context {self.context}"
        N = B * T
        cu, mx = doc_boundaries(ids, eos_id=self.models[0].eos_id)
        flat_ids = ids.flatten()
        dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        hs = [m.hidden(flat_ids, cu, mx).to(dt) for m in self.models]
        Ws = [m.lm_head.weight if m.lm_head.weight.dtype == dt else m.lm_head.weight.to(dt) for m in self.models]
        V = Ws[0].shape[0]
        K = len(self.models)
        out = torch.empty(N, V, dtype=torch.float32, device=self.device)
        b_geo = self.beta_geo
        for i in range(0, N, 4096):
            j = min(N, i + 4096)
            if b_geo <= 0.0:
                z0 = (hs[0][i:j] @ Ws[0].t()).float().mul_(self.inv_taus[0])
                lp = F.log_softmax(z0, dim=-1).add_(self.log_weights[0])
                for k in range(1, K):
                    zk = (hs[k][i:j] @ Ws[k].t()).float().mul_(self.inv_taus[k])
                    lp = torch.logaddexp(lp, F.log_softmax(zk, dim=-1).add_(self.log_weights[k]))
                out[i:j] = lp
            elif b_geo >= 1.0:
                acc = (hs[0][i:j] @ Ws[0].t()).float().mul_(self.weights[0] * self.inv_taus[0])
                for k in range(1, K):
                    acc.add_((hs[k][i:j] @ Ws[k].t()).float(), alpha=self.weights[k] * self.inv_taus[k])
                out[i:j] = acc
            else:
                z0 = (hs[0][i:j] @ Ws[0].t()).float().mul_(self.inv_taus[0])
                lp0 = F.log_softmax(z0, dim=-1)
                lp_lin = lp0 + self.log_weights[0]
                lp_geo = lp0 * self.weights[0]
                for k in range(1, K):
                    zk = (hs[k][i:j] @ Ws[k].t()).float().mul_(self.inv_taus[k])
                    lpk = F.log_softmax(zk, dim=-1)
                    lp_lin = torch.logaddexp(lp_lin, lpk + self.log_weights[k])
                    lp_geo.add_(lpk, alpha=self.weights[k])
                out[i:j] = lp_lin.mul_(1.0 - b_geo).add_(lp_geo, alpha=b_geo)
        return out.view(B, T, V)


@torch.no_grad()
def _precast_eval_weights_bf16(model: Inkling2Mini):
    """Pre-casts linear weights that are unconditionally cast `.to(bf16)` during CUDA eval (bit-identical, zero cast overhead)."""
    if model.embed.weight is not model.lm_head.weight:
        model.lm_head.to(dtype=torch.bfloat16)
    for blk in model.layers:
        for attr in (
            "q_proj", "k_proj", "v_proj", "k_sconv_proj", "v_sconv_proj",
            "o_gate_proj", "o_proj", "sink_proj", "rel_linear",
            "gate_proj", "up_proj", "down_proj",
        ):
            mod = getattr(blk, attr, None)
            if mod is not None:
                mod.weight.data = mod.weight.data.to(torch.bfloat16)


def load(out_dir: str, device, num_passes: int | None = None):
    global _BLOCK_AR
    dev = torch.device(device)
    if dev.type == "cuda" and _HAS_TRITON:
        try:
            import inkling_attnres as _IAR
            _BLOCK_AR = _IAR.block_attn_res
        except ImportError:
            pass
    cfg = json.load(open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8"))
    ctok_path = os.path.join(out_dir, "copy_tokenizer.json")
    if os.path.isfile(ctok_path):
        tok = TU.CopyTikTok.load(ctok_path)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(out_dir, "tokenizer.json"))

    if "ensemble" in cfg:
        ens = cfg["ensemble"]
        models, weights, taus = [], [], []
        for entry in ens["members"]:
            m = Inkling2Mini(entry["model"]).to(dev)
            sd = torch.load(os.path.join(out_dir, entry["ckpt"]), map_location=dev, weights_only=True)
            m.load_state_dict(sd)
            m.eval()
            if dev.type == "cuda":
                _precast_eval_weights_bf16(m)
            m.lm_head.requires_grad_(False)
            models.append(m)
            weights.append(float(entry.get("weight", 1.0)))
            taus.append(float(entry.get("tau", 1.0)))
        ctx = int(ens.get("seq_len", ens["members"][0]["model"]["seq_len"]))
        beta_geo = float(ens.get("beta_geo", 0.0))
        return _MEnsemble(models, weights, taus, beta_geo, tok, dev, ctx)

    model = Inkling2Mini(cfg["model"]).to(dev)
    sd = torch.load(os.path.join(out_dir, "model.pt"), map_location=dev, weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    if dev.type == "cuda":
        _precast_eval_weights_bf16(model)
    model.lm_head.requires_grad_(False)
    return _M(model, tok, dev, cfg["model"]["seq_len"], num_passes=num_passes)
