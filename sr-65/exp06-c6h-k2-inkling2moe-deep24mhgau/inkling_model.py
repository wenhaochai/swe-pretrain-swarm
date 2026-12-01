"""Scaled Inkling 2 Mini backbone with fold-away SurfaceEmbedding, dynamic EOS isolation,
dual-depth (`h_mid`, `h_final`) extraction, and zero-KV-staleness last-layer Softcapped SwiGLU tap.

Adapted from `/opt/start/arch/inkling_2_mini/model.py` (Thinking Machines Lab, Apache-2.0)
for custom 32K `PAT_TRUE_SYM` BPE, role-weighted multi-epoch training, Frobenius-Sphere SWA,
OOF Dual-Depth `SessionPointerV3`, Pure-FP32 SwiGLU+2TS/3TS Causal TTT, and `RenderCopy`.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

try:
    import inkling_attnres as _FUSED_ATTNRES_MOD
except Exception:
    _FUSED_ATTNRES_MOD = None

try:
    from inkling_attn_fused import (
        inkling_attn_fused as _FUSED_ATTN_FN,
        precompute_block_bounds as _PRECOMPUTE_BOUNDS,
    )
except Exception:
    _FUSED_ATTN_FN = None
    _PRECOMPUTE_BOUNDS = None

_USE_FUSED_ATTNRES = True
_USE_FUSED_ATTN = True


DEFAULT_INKLING_CONFIG = dict(
    arch="inkling2",
    vocab=32768,
    bos_id=0,
    eos_id=1,
    eot_id=-1,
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
    checkpoint_loop=True,
    moe_experts=0,
    moe_top_k=2,
    moe_shared_inter=0,
    moe_exp_inter=0,
    moe_scope="core",
    moe_balance_gamma=0.002,
    surface_buckets=0,
    surface_dim=0,
    surface_k=0,
    eps=1e-6,
    seq_len=32768,
)


# ----------------------------------------------------------------------------- norms & activations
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


# ----------------------------------------------------------------------------- document indexing
def doc_boundaries(ids_2d: torch.Tensor, eos_id: int):
    """ids [B, T] -> cu_seqlens int32 over flattened B*T tokens (new doc at window start and after eos_id)."""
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


# ----------------------------------------------------------------------------- causal short convs
def static_sconv(x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor):
    """4-tap causal depthwise conv + scaled residual `(conv(x) + x) / sqrt(5)`, isolated at document boundaries."""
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


def static_sconv_chunk_f32(
    x_c: torch.Tensor,
    prev3: torch.Tensor,
    w3_f32: torch.Tensor,
    same1_c: torch.Tensor,
    same2_c: torch.Tensor,
    same3_c: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Streaming FP32 4-tap causal depthwise conv on chunk `x_c` `[m, C]` with 3-token detached history `prev3` `[3, C]`.

    `samek_c` `[m, 1]` holds `1.0` iff global position `t` shares the same document as `t - k` (0 for `t < k`).
    Returns `(out_f32 [m, C], next_prev3_detached [3, C])`.
    """
    m = x_c.shape[0]
    wf = w3_f32.squeeze(1)  # [4, C]
    buf = torch.cat([prev3, x_c], dim=0)  # [m + 3, C]
    y = x_c * wf[0]
    y = y + (buf[2 : 2 + m] * same1_c) * wf[1]
    y = y + (buf[1 : 1 + m] * same2_c) * wf[2]
    y = y + (buf[0 : m] * same3_c) * wf[3]
    out = (y + x_c) * (1.0 / math.sqrt(5.0))
    next_prev3 = buf[-3:].detach()
    return out, next_prev3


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
    dt_mm = dyn_in.dtype if dyn_in.dtype in (torch.bfloat16, torch.float16) else torch.float32
    dyn_w = F.linear(dyn_in.to(dt_mm), w_proj.to(dt_mm)).float().view(N, num_heads, 1, 4)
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


# ----------------------------------------------------------------------------- Triton attention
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
        d_rel_2d = d_rel_logits.reshape(-1, ctx.rel_ext)
        d_rel_states = torch.mm(d_rel_2d, rel_proj_w.float()).view_as(rel_states).to(rel_states.dtype)
        d_rel_proj_w = torch.mm(d_rel_2d.t(), rel_states.reshape(-1, rel_states.shape[-1]).float()).to(rel_proj_w.dtype)
        del d_rel_logits, d_rel_2d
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
    """Exact differentiable FP32 PyTorch reference."""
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


# ----------------------------------------------------------------------------- Block AttnRes & MessageGate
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
            out.add_(probs[:, k:k + 1] * states[k].float())
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out.add_(probs[:, :, k:k + 1] * states[k].float().unsqueeze(1))
    return out.unbind(1)


def message_attn_res_all(prev_normed_blocks: list[torch.Tensor], prev_hidden: torch.Tensor, queries: torch.Tensor, eps: float):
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
    out_dt = prev_hidden.dtype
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
    dt_mm = torch.bfloat16 if h.is_cuda else torch.float32
    nh = F.rms_norm(hf, (hf.shape[-1],), eps=eps).to(dt_mm)
    nm = F.rms_norm(mf, (mf.shape[-1],), eps=eps).to(dt_mm)
    g = F.linear(torch.cat([nh, nm], dim=-1), w_down.to(dt_mm)).float()
    fg = torch.tanh(F.linear(g, w_forget.float()))
    mg = torch.tanh(F.linear(g, w_msg.float()))
    return (1.0 - fg) * hf + mg * mf


def _block_attn_res_dispatch(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    if (
        _HAS_TRITON
        and _FUSED_ATTNRES_MOD is not None
        and _USE_FUSED_ATTNRES
        and partial.is_cuda
        and partial.shape[0] > 0
    ):
        return _FUSED_ATTNRES_MOD.block_attn_res(normed_blocks, partial, query, eps)
    return _block_attn_res_impl(normed_blocks, partial, query, eps)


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


# ----------------------------------------------------------------------------- Block pre/post
def _sliding_attn_pre(
    q_in, k_in, v_in, wq, q_scale, wk, k_sconv_w, wv, v_sconv_w,
    wsink, wrel, rel_scale, same1, same2, same3,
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
    q_in, k_in, v_in, wq, q_scale, wk, k_static_w, k_wproj, wv, v_static_w, v_wproj,
    wsink, wrel, rel_scale, log_scale, same1, same2, same3,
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


def _attn_out_and_sconv(attn_out, q_in, wo_gate, wo, pa_sconv_w, same1, same2, same3):
    N = q_in.shape[0]
    dt = q_in.dtype
    gate = torch.sigmoid(F.linear(q_in, wo_gate.to(dt)).float())
    gated = (attn_out.reshape(N, -1).float() * gate).to(dt)
    proj = F.linear(gated, wo.to(dt))
    return static_sconv(proj, pa_sconv_w, same1, same2, same3).float()


def _mlp_and_sconv(mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, eps: float):
    dt = torch.bfloat16 if mlp_in_f32.is_cuda else torch.float32
    h = rms_norm_f32(mlp_in_f32, ln_w, eps).to(dt)
    gate = F.linear(h, wg.to(dt)).float()
    up = F.linear(h, wu.to(dt)).float()
    act = (softcap(gate, gate_cap) * torch.sigmoid(gate) * softcap(up, up_cap)).to(dt)
    out = F.linear(act, wd.to(dt))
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


def compile_inkling_blocks(**kw):
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SHARED_MLP, _MSG_GATE, _BLOCK_AR
    _SLIDE_PRE = torch.compile(_sliding_attn_pre, **kw)
    _FULL_PRE = torch.compile(_full_attn_pre, **kw)
    _ATTN_POST = torch.compile(_attn_out_and_sconv, **kw)
    _MLP_POST = torch.compile(_mlp_and_sconv, **kw)
    _SHARED_MLP = torch.compile(_shared_swiglu, **kw)
    _MSG_GATE = torch.compile(_msg_gate_fn, **kw)
    if _HAS_TRITON and _FUSED_ATTNRES_MOD is not None and _USE_FUSED_ATTNRES:
        _BLOCK_AR = _block_attn_res_dispatch
    else:
        _BLOCK_AR = torch.compile(_block_attn_res_impl, **kw)


def uncompile_inkling_blocks():
    """Restore eager block functions before variable-length holdout/SWA eval (avoids Inductor recompiles)."""
    global _SLIDE_PRE, _FULL_PRE, _ATTN_POST, _MLP_POST, _SHARED_MLP, _MSG_GATE, _BLOCK_AR
    _SLIDE_PRE = _sliding_attn_pre
    _FULL_PRE = _full_attn_pre
    _ATTN_POST = _attn_out_and_sconv
    _MLP_POST = _mlp_and_sconv
    _SHARED_MLP = _shared_swiglu
    _MSG_GATE = _msg_gate_fn
    _BLOCK_AR = _block_attn_res_dispatch


def autotune_inkling_attn(
    device,
    H: int,
    KV: int,
    hd: int,
    d_rel: int,
    rel_ext: int,
    window: int,
    use_ddp: bool = False,
    rank: int = 0,
) -> dict:
    """Step-0 live CUDA equivalence & speed check: sr-72 fused Inkling attn vs stock Triton attn."""
    global _USE_FUSED_ATTN
    dev = torch.device(device)
    if not (_HAS_TRITON and _FUSED_ATTN_FN is not None and dev.type == "cuda"):
        _USE_FUSED_ATTN = False
        return {"mode": "ref_or_stock", "fused": False}

    info = {"mode": "stock", "fused": False}
    decision = 0
    if rank == 0:
        try:
            N = 2048
            g = torch.Generator(device=dev).manual_seed(1234)
            q0 = torch.randn((N, H, hd), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
            k0 = torch.randn((N, KV, hd), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
            v0 = torch.randn((N, KV, hd), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
            r0 = torch.randn((N, H, d_rel), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
            p0 = torch.randn((rel_ext, d_rel), device=dev, dtype=torch.float32, generator=g) * 0.2
            s0 = torch.randn((N, H), device=dev, dtype=torch.float32, generator=g) * 0.1
            do = torch.randn((N, H, hd), device=dev, dtype=torch.bfloat16, generator=g) * 0.5
            ds = torch.zeros(N, device=dev, dtype=torch.int32)
            de = torch.full((N,), N, device=dev, dtype=torch.int32)

            def _run(fn, is_sl):
                q = q0.clone().requires_grad_(True)
                k = k0.clone().requires_grad_(True)
                v = v0.clone().requires_grad_(True)
                r = r0.clone().requires_grad_(True)
                p = p0.clone().requires_grad_(True)
                s = s0.clone().requires_grad_(True)
                out = fn(q, k, v, r, p, s, ds, de, is_sl, window, rel_ext)
                out.backward(do)
                return out.detach(), [x.grad.detach() for x in (q, k, v, r, p, s)]

            max_out_err = 0.0
            max_grad_err = 0.0
            for is_sl in (True, False):
                o_ref, g_ref = _run(_InklingTritonAttn.apply, is_sl)
                o_fus, g_fus = _run(_FUSED_ATTN_FN, is_sl)
                max_out_err = max(max_out_err, float((o_ref.float() - o_fus.float()).abs().max().item()))
                for a, b in zip(g_ref, g_fus):
                    max_grad_err = max(max_grad_err, float((a.float() - b.float()).abs().max().item()))

            ok = (max_out_err < 0.05) and (max_grad_err < 0.25)
            def _time(fn):
                torch.cuda.synchronize(dev)
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(3):
                    _run(fn, True)
                    _run(fn, False)
                e1.record()
                torch.cuda.synchronize(dev)
                return float(e0.elapsed_time(e1)) / 3.0

            stock_ms = _time(_InklingTritonAttn.apply)
            fused_ms = _time(_FUSED_ATTN_FN)
            use_f = bool(ok and fused_ms <= stock_ms * 1.05)
            decision = 1 if use_f else 0
            info = {
                "mode": "fused_sr72" if use_f else "stock",
                "fused": use_f,
                "stock_ms": round(stock_ms, 2),
                "fused_ms": round(fused_ms, 2),
                "speedup": round(stock_ms / max(1e-6, fused_ms), 3),
                "max_out_err": round(max_out_err, 5),
                "max_grad_err": round(max_grad_err, 5),
            }
        except Exception as e:
            decision = 0
            info = {"mode": "stock", "fused": False, "err": repr(e)}

    if use_ddp:
        import torch.distributed as dist
        t_dec = torch.tensor([decision], dtype=torch.int32, device=dev)
        dist.broadcast(t_dec, src=0)
        decision = int(t_dec.item())
    _USE_FUSED_ATTN = bool(decision == 1)
    return info


if _HAS_TRITON:
    @triton.jit
    def _causal_linear_bf16_kernel(
        X_ptr, W_ptr, Y_ptr,
        M, N, K,
        stride_xm, stride_xk,
        stride_wn, stride_wk,
        stride_ym, stride_yn,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Fixed-tile, zero-split-K BF16 matmul Y[M, N] = X[M, K] @ W[N, K]^T.
        Every output row depends ONLY on its own input row with identical K-reduction order,
        guaranteeing 0.00e+00 bitwise prefix invariance regardless of M during eval."""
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
        y = acc.to(tl.bfloat16)
        tl.store(
            Y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn,
            y,
            mask=mask_m[:, None] & mask_n[None, :],
        )


def _causal_linear_bf16(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Prefix-invariant fixed-tile BF16 linear on CUDA (exact F.linear fallback on CPU)."""
    M, K = x.shape
    N = w.shape[0]
    if M == 0:
        return x.new_empty((0, N), dtype=torch.bfloat16)
    if _HAS_TRITON and x.is_cuda:
        xc = x.to(torch.bfloat16).contiguous()
        wc = w.to(torch.bfloat16).contiguous()
        y = torch.empty((M, N), device=xc.device, dtype=torch.bfloat16)
        BM, BN, BK = 32, 64, 64
        grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
        _causal_linear_bf16_kernel[grid](
            xc, wc, y,
            M, N, K,
            xc.stride(0), xc.stride(1),
            wc.stride(0), wc.stride(1),
            y.stride(0), y.stride(1),
            BLOCK_M=BM, BLOCK_N=BN, BLOCK_K=BK,
            num_warps=4, num_stages=3,
        )
        return y
    return F.linear(x, w.to(x.dtype))


class _ContiguousGrad(torch.autograd.Function):
    """Identity in forward; guarantees contiguous grad_output in backward for F.grouped_mm."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        return grad_out.contiguous()


class PassConditionedMoEMLP(nn.Module):
    """Pass-Conditioned Looped-Core Fine-Grained MoE with Shared Softcapped-SwiGLU Expert.

    - 1 always-active Shared Expert (`I_shared`) + `E` top-`K` Routed Experts (`I_exp` each),
      exact `1.000x` variance match to dense `I_active = I_shared + K * I_exp` via
      `W_down ~ N(0, 1/I_active)` and `routed_scaling = float(K)`.
    - Pass-indexed unit-RMS Sigmoid router `router_w: [n_passes, E, D]` + aux-loss-free
      load-balancing bias `router_bias: [n_passes, E]` (DeepSeek-V3 style, frozen in SWA cooldown).
    - Separate 3D banks (`routed_gate`, `routed_up`, `routed_down`) so each routed expert matrix
      `[e, :, :]` stays on its own Frobenius sphere in `MuonH` and per-expert Frobenius-Sphere SWA.
    - CUDA training uses native PyTorch 2.10 Hopper CUTLASS `F.grouped_mm`; CUDA eval uses
      fixed-tile Triton `_causal_linear_bf16` for 0.00e+00 bitwise prefix invariance.
    """

    def __init__(
        self,
        hidden: int,
        shared_inter: int,
        exp_inter: int,
        n_experts: int,
        top_k: int,
        n_passes: int,
        gate_cap: float,
        up_cap: float,
        eps: float,
    ):
        super().__init__()
        D = int(hidden)
        I_s = int(shared_inter)
        I_e = int(exp_inter)
        E = int(n_experts)
        K = int(top_k)
        P = max(1, int(n_passes))
        assert E >= K >= 1 and I_e > 0
        assert (D % 8 == 0) and (I_e % 8 == 0), f"MoE grouped_mm requires D, I_e % 8 == 0, got D={D}, I_e={I_e}"

        self.D = D
        self.I_s = I_s
        self.I_e = I_e
        self.E = E
        self.K = K
        self.n_passes = P
        self.I_active = I_s + K * I_e
        self.gate_cap = float(gate_cap)
        self.up_cap = float(up_cap)
        self.eps = float(eps)

        if I_s > 0:
            self.shared_gate_proj = nn.Linear(D, I_s, bias=False)
            self.shared_up_proj = nn.Linear(D, I_s, bias=False)
            self.shared_down_proj = nn.Linear(I_s, D, bias=False)
        else:
            self.shared_gate_proj = None
            self.shared_up_proj = None
            self.shared_down_proj = None

        self.router_w = nn.Parameter(torch.empty(P, E, D))
        self.register_buffer("router_bias", torch.zeros(P, E, dtype=torch.float32))
        self.register_buffer("router_load_ema", torch.full((P, E), 1.0 / float(E), dtype=torch.float32))

        self.routed_gate = nn.Parameter(torch.empty(E, I_e, D))
        self.routed_up = nn.Parameter(torch.empty(E, I_e, D))
        self.routed_down = nn.Parameter(torch.empty(E, D, I_e))

        self._step_counts: list[torch.Tensor | None] = [None] * P

    @torch.no_grad()
    def init_weights(self, tn):
        inv_d = 1.0 / math.sqrt(self.D)
        inv_act = 1.0 / math.sqrt(self.I_active)
        if self.shared_gate_proj is not None:
            self.shared_gate_proj.weight.copy_(tn(self.shared_gate_proj.weight.shape) * inv_d)
            self.shared_up_proj.weight.copy_(tn(self.shared_up_proj.weight.shape) * inv_d)
            self.shared_down_proj.weight.copy_(tn(self.shared_down_proj.weight.shape) * inv_act)
        self.router_w.copy_(tn(self.router_w.shape) * (0.5 * inv_d))
        self.router_bias.zero_()
        self.router_load_ema.fill_(1.0 / float(self.E))
        self.routed_gate.copy_(tn(self.routed_gate.shape) * inv_d)
        self.routed_up.copy_(tn(self.routed_up.shape) * inv_d)
        self.routed_down.copy_(tn(self.routed_down.shape) * inv_act)

    def _softcap_swiglu(self, gate: torch.Tensor, up: torch.Tensor, out_dt: torch.dtype) -> torch.Tensor:
        gf = gate.float()
        uf = up.float()
        return (softcap(gf, self.gate_cap) * torch.sigmoid(gf) * softcap(uf, self.up_cap)).to(out_dt)

    def forward(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        N, D = h.shape
        dt = h.dtype
        p = min(max(0, int(pass_idx)), self.n_passes - 1)
        E, K = self.E, self.K

        # 1) Always-active Shared Expert
        if self.shared_gate_proj is not None:
            y_acc = _SHARED_MLP(
                h,
                self.shared_gate_proj.weight,
                self.shared_up_proj.weight,
                self.shared_down_proj.weight,
                self.gate_cap,
                self.up_cap,
            )
        else:
            y_acc = torch.zeros((N, D), device=h.device, dtype=torch.float32)

        # 2) Unit-RMS Pass-Indexed Sigmoid Router (FP32 for exact routing stability)
        u_r = unweighted_rms_norm_f32(h, self.eps)
        scores = torch.sigmoid(F.linear(u_r, self.router_w[p].float()))  # [N, E]
        sel = scores + self.router_bias[p].float()
        _, top_idx = torch.topk(sel, k=K, dim=-1)                         # [N, K]
        top_s = scores.gather(-1, top_idx)
        top_w = (top_s / top_s.sum(dim=-1, keepdim=True).clamp_min(1e-6)) * float(K)

        flat_eid = top_idx.reshape(-1)
        counts = torch.zeros(E, device=h.device, dtype=torch.int64)
        counts.scatter_add_(0, flat_eid, torch.ones_like(flat_eid))
        if self.training:
            self._step_counts[p] = counts.detach().float()

        # 3) Routed Experts: 16-row-aligned Hopper CUTLASS grouped_mm (CUDA train) / fixed-tile Triton (CUDA eval) / F.linear (CPU)
        use_grouped_mm = (
            self.training
            and (h.is_cuda or h.device.type == "meta")
            and hasattr(F, "grouped_mm")
        )
        if use_grouped_mm:
            M = N * K
            flat_tok = torch.arange(N, device=h.device, dtype=torch.long).unsqueeze(1).expand(N, K).reshape(M)
            flat_w = top_w.reshape(M)

            counts_i32 = counts.to(torch.int32)
            pad_counts = ((counts_i32 + 15) // 16) * 16
            pad_offs = torch.cumsum(pad_counts, dim=0, dtype=torch.int32)
            pad_starts = pad_offs - pad_counts
            raw_offs = torch.cumsum(counts_i32, dim=0, dtype=torch.int32)
            raw_starts = raw_offs - counts_i32

            order = torch.argsort(flat_eid, stable=True)
            sorted_eid = flat_eid[order]
            sorted_tok = flat_tok[order]
            sorted_w = flat_w[order]
            in_grp = torch.arange(M, device=h.device, dtype=torch.int32) - raw_starts[sorted_eid]
            dst_pos = (pad_starts[sorted_eid] + in_grp).to(torch.long)

            M_buf = M + 16 * E + 16
            x_pad = torch.zeros((M_buf, D), dtype=torch.bfloat16, device=h.device)
            x_pad.index_copy_(0, dst_pos, h.index_select(0, sorted_tok).to(torch.bfloat16))

            w_gu = torch.cat([self.routed_gate, self.routed_up], dim=1).to(torch.bfloat16).contiguous()
            gu_pad = _ContiguousGrad.apply(F.grouped_mm(x_pad, w_gu.transpose(-1, -2), offs=pad_offs))
            valid_mask = (torch.arange(M_buf, device=h.device, dtype=torch.int32) < pad_offs[-1]).unsqueeze(1)
            gu_pad = torch.where(valid_mask, gu_pad, torch.zeros_like(gu_pad))
            g_part, u_part = gu_pad.chunk(2, dim=-1)
            act_pad = self._softcap_swiglu(g_part, u_part, torch.bfloat16).contiguous()
            w_down = self.routed_down.to(torch.bfloat16).contiguous()
            y_pad = _ContiguousGrad.apply(F.grouped_mm(act_pad, w_down.transpose(-1, -2), offs=pad_offs))
            y_valid = y_pad.index_select(0, dst_pos).float() * sorted_w.unsqueeze(-1)
            y_acc.index_add_(0, sorted_tok, y_valid)
        else:
            flat_tok = torch.arange(N, device=h.device).unsqueeze(1).expand(N, K).reshape(-1)
            flat_w = top_w.reshape(-1)
            order = torch.argsort(flat_eid, stable=True)
            sorted_tok = flat_tok[order]
            sorted_w = flat_w[order]
            counts_list = counts.tolist()
            use_causal_triton = (not self.training) and h.is_cuda and _HAS_TRITON
            pos = 0
            for e in range(E):
                cnt = counts_list[e]
                if cnt == 0:
                    continue
                tok_e = sorted_tok[pos : pos + cnt]
                w_e = sorted_w[pos : pos + cnt]
                pos += cnt
                x_e = h.index_select(0, tok_e)
                if use_causal_triton:
                    g_e = _causal_linear_bf16(x_e, self.routed_gate[e])
                    u_e = _causal_linear_bf16(x_e, self.routed_up[e])
                    a_e = self._softcap_swiglu(g_e, u_e, torch.bfloat16)
                    y_e = _causal_linear_bf16(a_e, self.routed_down[e])
                else:
                    g_e = F.linear(x_e, self.routed_gate[e].to(dt))
                    u_e = F.linear(x_e, self.routed_up[e].to(dt))
                    a_e = self._softcap_swiglu(g_e, u_e, dt)
                    y_e = F.linear(a_e, self.routed_down[e].to(dt))
                y_acc.index_add_(0, tok_e, y_e.float() * w_e.unsqueeze(-1))

        return y_acc.to(dt)


class InklingBlock(nn.Module):
    def __init__(self, c: dict, layer_idx: int):
        super().__init__()
        D, H, KV, hd, I = c["hidden"], c["heads"], c["kv_heads"], c["head_dim"], c["inter"]
        d_rel, rel_ext, sconv = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"]
        self.layer_idx = layer_idx
        self.mlp_dim = int(I)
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

        moe_e = int(c.get("moe_experts", 0))
        moe_scope = str(c.get("moe_scope", "core"))
        self.use_moe = (moe_e > 0) and (moe_scope == "all" or self.is_loop_layer)
        if self.use_moe:
            moe_k = int(c.get("moe_top_k", 2))
            moe_is = int(c.get("moe_shared_inter", 0))
            moe_ie = int(c.get("moe_exp_inter", 0))
            if moe_ie <= 0:
                moe_ie = max(64, (I // max(1, moe_k + (1 if moe_is > 0 else 0))) // 8 * 8)
            n_p = int(c["loop_num_passes"]) if self.is_loop_layer else 1
            self.moe = PassConditionedMoEMLP(
                hidden=D,
                shared_inter=moe_is,
                exp_inter=moe_ie,
                n_experts=moe_e,
                top_k=moe_k,
                n_passes=n_p,
                gate_cap=self.gate_cap,
                up_cap=self.up_cap,
                eps=self.eps,
            )
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
            self.mlp_dim = int(self.moe.I_active)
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

    def forward_pre_mlp(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta):
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, kv_lo_sl, q_hi_sl, kv_lo_full, q_hi_full = meta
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
            if _USE_FUSED_ATTN and _FUSED_ATTN_FN is not None:
                kv_lo = kv_lo_sl if self.is_sliding else kv_lo_full
                q_hi = q_hi_sl if self.is_sliding else q_hi_full
                attn_out = _FUSED_ATTN_FN(
                    q, k, v, rel_states, self.rel_proj.weight, sinks,
                    doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
                    kv_lo, q_hi,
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

        m_in = _BLOCK_AR(mlp_blocks, residual, self.mlp_res_query, self.eps)
        if messages is not None:
            m_in = self.mlp_msg_gate(m_in, messages[3])
        return residual, m_in, mlp_blocks, normed_br

    def forward(self, hidden_states: torch.Tensor, normed_blocks: list[torch.Tensor], messages, meta, pass_idx: int = 0):
        same1, same2, same3 = meta[3], meta[4], meta[5]
        dtype = hidden_states.dtype
        residual, m_in, _, normed_br = self.forward_pre_mlp(hidden_states, normed_blocks, messages, meta)
        if self.use_moe:
            dt = torch.bfloat16 if m_in.is_cuda else torch.float32
            h_mlp = rms_norm_f32(m_in, self.post_attention_layernorm, self.eps).to(dt)
            out = self.moe(h_mlp, pass_idx=pass_idx)
            m_f32 = static_sconv(out, self.post_mlp_sconv, same1, same2, same3).float()
        else:
            m_f32 = _MLP_POST(
                m_in, self.post_attention_layernorm,
                self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight,
                self.post_mlp_sconv, same1, same2, same3, self.gate_cap, self.up_cap, self.eps,
            )
        return (residual + m_f32).to(dtype), normed_br


class Inkling2Mini(nn.Module):
    def __init__(self, c=None):
        super().__init__()
        cfg = dict(DEFAULT_INKLING_CONFIG)
        if c is not None:
            cfg.update(c)
        self.c = cfg
        assert self.c["loop_start"] > 0 and self.c["loop_start"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_end"] % self.c["n_layers_per_attn_res_block"] == 0
        assert self.c["loop_num_passes"] >= 1
        D = int(self.c["hidden"])
        V = int(self.c["vocab"])
        num_loop = self.c["loop_end"] - self.c["loop_start"]
        self.embed = nn.Embedding(V, D)
        self.embed_norm = nn.Parameter(torch.ones(D))
        self.layers = nn.ModuleList([InklingBlock(self.c, i) for i in range(self.c["layers"])])
        self.message_queries = nn.Parameter(torch.zeros(num_loop, 4, D))
        self.final_input_query = nn.Parameter(torch.zeros(D))
        self.norm = nn.Parameter(torch.ones(D))
        self.lm_head = nn.Linear(D, V, bias=False)

        # Optional fold-away SurfaceEmbedding (Bojanowski et al. 2017; sr-51)
        sb = int(self.c.get("surface_buckets", 0))
        sd = int(self.c.get("surface_dim", 0))
        sk = int(self.c.get("surface_k", 0))
        self.surface_active = (sb > 0 and sd > 0 and sk > 0)
        if self.surface_active:
            self.register_buffer("surface_rows", torch.zeros(V, sk, dtype=torch.long))
            self.register_buffer("surface_inv_cnt", torch.zeros(V, 1, dtype=torch.float32))
            self.surface_emb = nn.Embedding(sb + 1, sd, padding_idx=0)
            self.surface_proj = nn.Linear(sd, D, bias=False)
        else:
            self.surface_rows = None
            self.surface_inv_cnt = None
            self.surface_emb = None
            self.surface_proj = None

        self._head_drop_p = 0.0
        self.emb_dropout = float(self.c.get("emb_dropout", 0.0))

    def set_head_drop(self, p: float):
        self._head_drop_p = float(max(0.0, min(0.5, p)))

    def embed_tokens(self, ids: torch.Tensor) -> torch.Tensor:
        if self.surface_active and self.surface_emb is not None:
            x = self.embed(ids)
            return x + self._surface_delta(ids).to(x.dtype)
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return self.embed(ids)
        w = self.embed.weight
        d = w.shape[1]
        cuts = (0, d // 2, (3 * d) // 4, (7 * d) // 8, d)
        maps = (ids, *rows[ids].unbind(-1))
        return torch.cat([F.embedding(x, w[:, a:b]) for x, a, b in zip(maps, cuts, cuts[1:])], dim=-1)

    @torch.no_grad()
    def fold_surface_rows(self):
        if self.surface_active and self.surface_emb is not None:
            self.fold_surface_into_embed()
            return
        rows = getattr(self, "surface_rows", None)
        if rows is None:
            return
        ids = torch.arange(self.embed.weight.shape[0], device=self.embed.weight.device)
        self.embed.weight.copy_(self.embed_tokens(ids))
        self.surface_rows = None

    def set_surface_rows(self, rows_t: torch.Tensor):
        if not self.surface_active:
            return
        dev = self.embed.weight.device
        rows = rows_t.to(device=dev, dtype=torch.long)
        self.surface_rows.copy_(rows)
        cnt = (rows > 0).sum(dim=1, keepdim=True).float()
        self.surface_inv_cnt.copy_(torch.where(cnt > 0, 1.0 / cnt.clamp_min(1.0), torch.zeros_like(cnt)))

    def _surface_delta(self, ids: torch.Tensor) -> torch.Tensor:
        rows = self.surface_rows[ids]                    # [N, K]
        inv_c = self.surface_inv_cnt[ids]                # [N, 1]
        s_vec = self.surface_emb(rows).sum(dim=1) * inv_c
        return self.surface_proj(s_vec)

    @torch.no_grad()
    def fold_surface_into_embed(self):
        """Permanently fold SurfaceEmbedding into `self.embed.weight` (zero inference overhead)."""
        if not self.surface_active or self.surface_emb is None:
            return
        V = self.embed.weight.shape[0]
        dev = self.embed.weight.device
        dt = self.embed.weight.dtype
        all_ids = torch.arange(V, device=dev, dtype=torch.long)
        for i in range(0, V, 4096):
            sl = all_ids[i : i + 4096]
            delta = self._surface_delta(sl).to(dt)
            self.embed.weight.data[sl].add_(delta)
        self.surface_proj.weight.data.zero_()
        self.surface_active = False

    def reset_parameters(self, seed: int):
        return self.init_weights(seed)

    @torch.no_grad()
    def init_weights(self, seed: int):
        g = torch.Generator(device=self.embed.weight.device).manual_seed(seed)

        def tn(shape):
            t = torch.empty(shape, device=self.embed.weight.device)
            return nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)

        D = int(self.c["hidden"])
        sconv_std = float(self.c.get("sconv_init_std", 0.02))
        z = tn(self.embed.weight.shape)
        self.embed.weight.copy_(z / D)
        self.lm_head.weight.copy_(z / math.sqrt(D))

        self.embed_norm.fill_(1.0)
        self.norm.fill_(1.0)
        self.final_input_query.zero_()
        self.message_queries.zero_()

        if self.surface_emb is not None:
            self.surface_emb.weight.copy_(tn(self.surface_emb.weight.shape) * (0.5 / math.sqrt(self.surface_emb.embedding_dim)))
            self.surface_emb.weight[0].zero_()
            self.surface_proj.weight.zero_()

        for blk in self.layers:
            for m in blk.modules():
                if isinstance(m, nn.Linear):
                    m.weight.copy_(tn(m.weight.shape) / math.sqrt(m.weight.shape[1]))
            if blk.use_moe and blk.moe is not None:
                blk.moe.init_weights(tn)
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
    def update_moe_biases(self, gamma: float = 0.002, freeze_bias: bool = False, world: int = 1) -> dict:
        """DDP-synced aux-loss-free load-balancing update for all PassConditionedMoEMLP layers.

        All-reduces token counts across ranks so `router_bias` stays bit-identical across GPUs.
        Freezes `router_bias` updates during SWA cooldown (`freeze_bias=True`) to avoid routing drift.
        """
        moe_blks = [blk.moe for blk in self.layers if getattr(blk, "use_moe", False) and blk.moe is not None]
        if not moe_blks:
            return {}
        dev = self.embed.weight.device
        P_max = max(m.n_passes for m in moe_blks)
        E_max = max(m.E for m in moe_blks)
        counts_t = torch.zeros((len(moe_blks), P_max, E_max), device=dev, dtype=torch.float32)
        has_data = False
        for bi, m in enumerate(moe_blks):
            for pi in range(m.n_passes):
                c = m._step_counts[pi]
                if c is not None:
                    counts_t[bi, pi, : m.E].copy_(c)
                    m._step_counts[pi] = None
                    has_data = True
        if not has_data:
            return {}
        if world > 1 and torch.distributed.is_initialized():
            torch.distributed.all_reduce(counts_t, op=torch.distributed.ReduceOp.SUM)

        max_imb = 1.0
        min_load = 1.0
        max_load = 0.0
        for bi, m in enumerate(moe_blks):
            target = 1.0 / float(m.E)
            for pi in range(m.n_passes):
                c_e = counts_t[bi, pi, : m.E]
                tot = c_e.sum()
                if float(tot.item()) <= 0.0:
                    continue
                load = c_e / tot
                m.router_load_ema[pi].lerp_(load, 0.1)
                if (not freeze_bias) and gamma > 0.0:
                    delta = torch.sign(target - load) * float(gamma)
                    m.router_bias[pi].add_(delta).clamp_(-0.25, 0.25)
                mx = float(load.max().item())
                mn = float(load.min().item())
                max_load = max(max_load, mx)
                min_load = min(min_load, mn)
                max_imb = max(max_imb, mx * float(m.E))
        return {
            "moe_max_load": max_load,
            "moe_min_load": min_load,
            "moe_imbalance": max_imb,
        }

    @torch.no_grad()
    def prepare_bf16_eval(self):
        """Pre-cast CUDA-BF16 projection & MoE bank weights once at eval load (sr-56/inkling-score-cast).
        Preserves exact FP32 precision on norms, scales, sconv, queries, MessageGate, router_w, embed, and lm_head."""
        for blk in self.layers:
            for attr in (
                "q_proj", "k_proj", "v_proj", "o_proj", "o_gate_proj",
                "sink_proj", "rel_linear",
                "k_sconv_proj", "v_sconv_proj",
                "gate_proj", "up_proj", "down_proj",
            ):
                m = getattr(blk, attr, None)
                if m is not None and isinstance(m, nn.Linear):
                    m.weight.data = m.weight.data.to(torch.bfloat16).contiguous()
            if getattr(blk, "use_moe", False) and blk.moe is not None:
                moe = blk.moe
                for attr in ("shared_gate_proj", "shared_up_proj", "shared_down_proj"):
                    m = getattr(moe, attr, None)
                    if m is not None and isinstance(m, nn.Linear):
                        m.weight.data = m.weight.data.to(torch.bfloat16).contiguous()
                moe.routed_gate.data = moe.routed_gate.data.to(torch.bfloat16).contiguous()
                moe.routed_up.data = moe.routed_up.data.to(torch.bfloat16).contiguous()
                moe.routed_down.data = moe.routed_down.data.to(torch.bfloat16).contiguous()

    def param_counts(self):
        total = sum(p.numel() for p in self.parameters())
        emb = self.embed.weight.numel()
        head = self.lm_head.weight.numel()
        surf = (
            (self.surface_emb.weight.numel() + self.surface_proj.weight.numel())
            if self.surface_emb is not None
            else 0
        )
        non_emb = total - emb - head - surf
        loop_s, loop_e, n_passes = self.c["loop_start"], self.c["loop_end"], self.c["loop_num_passes"]

        def _blk_active_params(blk):
            n = sum(p.numel() for p in blk.parameters())
            if getattr(blk, "use_moe", False) and blk.moe is not None:
                m = blk.moe
                routed_all = m.routed_gate.numel() + m.routed_up.numel() + m.routed_down.numel()
                routed_active = int(routed_all * m.K // m.E)
                router_inactive = (m.n_passes - 1) * m.E * m.D
                n = n - routed_all + routed_active - router_inactive
            return n

        active_non_emb = sum(_blk_active_params(blk) for blk in self.layers) + self.embed_norm.numel() + self.norm.numel() + self.final_input_query.numel() + self.message_queries.numel()
        loop_layer_params = sum(p.numel() for blk in self.layers[loop_s:loop_e] for p in blk.parameters())
        loop_layer_active = sum(_blk_active_params(blk) for blk in self.layers[loop_s:loop_e])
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
        logical_active_non_emb = (
            (active_non_emb - msg_gate_params - self.message_queries.numel())
            + max(0, n_passes - 1) * (loop_layer_active + self.message_queries.numel())
        )
        return dict(
            total_params=total,
            embed_params=emb,
            lm_head_params=head,
            surface_params=surf,
            embed_plus_head_params=emb + head,
            non_embed_params=non_emb,
            active_non_embed_params=active_non_emb,
            logical_non_embed_activations=logical_non_emb,
            logical_active_non_embed=logical_active_non_emb,
        )

    def hidden(
        self,
        ids: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: int = 0,
        num_passes: int | None = None,
        return_mid: bool = False,
        return_last_mlp: bool = False,
    ):
        """ids [N] or [B, T] -> final-normed hidden states matching ids shape + [D] (bf16 on CUDA, fp32 on CPU).
        Optional `return_mid=True` returns `(h_final, h_mid)` where `h_mid` is the post-loop-core state.
        Optional `return_last_mlp=True` stops before `layers[-1]`'s Softcapped SwiGLU for zero-KV-staleness TTT.
        """
        orig_2d = (ids.ndim == 2)
        if orig_2d:
            B_in, T_in = ids.shape
            if cu_seqlens is None:
                cu_seqlens, max_seqlen = doc_boundaries(ids, int(self.c.get("eos_id", 2)))
            ids = ids.reshape(-1)
        elif cu_seqlens is None:
            cu_seqlens, max_seqlen = doc_boundaries(ids.unsqueeze(0), int(self.c.get("eos_id", 2)))

        n_passes = self.c["loop_num_passes"] if num_passes is None else int(num_passes)
        eps = self.c["eps"]
        comp_dt = torch.bfloat16 if ids.is_cuda else torch.float32
        doc_start, doc_end, log_scale, same1, same2, same3 = build_doc_meta(
            cu_seqlens, ids.numel(), self.c["log_scaling_n_floor"], self.c["log_scaling_alpha"]
        )
        if _HAS_TRITON and ids.is_cuda and _USE_FUSED_ATTN and _PRECOMPUTE_BOUNDS is not None:
            kv_lo_sl, q_hi_sl, kv_lo_full, q_hi_full = _PRECOMPUTE_BOUNDS(
                doc_start, doc_end, ids.numel(), int(self.c["sliding_window"])
            )
        else:
            kv_lo_sl = q_hi_sl = kv_lo_full = q_hi_full = None
        meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, kv_lo_sl, q_hi_sl, kv_lo_full, q_hi_full)

        x_emb = self.embed_tokens(ids)
        if self.emb_dropout > 0.0 and self.training:
            x_emb = F.dropout(x_emb, p=self.emb_dropout, training=True)
        hidden_states = rms_norm(x_emb, self.embed_norm, eps).to(comp_dt)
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
        use_ckpt = torch.is_grad_enabled() and bool(self.c.get("checkpoint_loop", True))

        for blk in self.layers[loop_start:loop_end]:
            if use_ckpt:
                new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, None, meta, 0, use_reentrant=False, preserve_rng_state=False)
            else:
                new_h, nbr = blk(hidden_states, normed_blocks, None, meta, pass_idx=0)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        for p_idx in range(1, n_passes):
            prev_blocks = normed_blocks[num_pre_loop_blocks + 1:]
            prev_hidden = hidden_states
            hidden_states = pre_loop_hidden
            normed_blocks = list(pre_loop_blocks)
            all_msgs = message_attn_res_all(prev_blocks, prev_hidden, self.message_queries, eps)
            for li, blk in enumerate(self.layers[loop_start:loop_end]):
                msgs_i = all_msgs[li].unbind(0)
                if use_ckpt:
                    new_h, nbr = grad_ckpt(blk, hidden_states, normed_blocks, msgs_i, meta, p_idx, use_reentrant=False, preserve_rng_state=False)
                else:
                    new_h, nbr = blk(hidden_states, normed_blocks, msgs_i, meta, pass_idx=p_idx)
                if nbr is not None:
                    normed_blocks = [*normed_blocks, nbr]
                hidden_states = new_h

        # Capture post-loop-core deep induction state for Dual-Depth SessionPointerV3
        h_mid = unweighted_rms_norm_f32(hidden_states, eps).to(comp_dt) if return_mid else None

        # Post-loop coda layers (all except final layer)
        for blk in self.layers[loop_end:-1]:
            new_h, nbr = blk(hidden_states, normed_blocks, None, meta)
            if nbr is not None:
                normed_blocks = [*normed_blocks, nbr]
            hidden_states = new_h

        last_blk = self.layers[-1]
        if return_last_mlp:
            residual_last, m_in_last, mlp_blocks_last, _ = last_blk.forward_pre_mlp(
                hidden_states, normed_blocks, None, meta
            )
            h_mlp_last = rms_norm_f32(m_in_last, last_blk.post_attention_layernorm, eps)
            lctx = (
                "inkling2",
                residual_last,
                h_mlp_last,
                mlp_blocks_last,
                same1,
                same2,
                same3,
                last_blk,
                self.final_input_query,
                self.norm,
                eps,
            )
            return (lctx, h_mid) if return_mid else lctx

        new_h, nbr = last_blk(hidden_states, normed_blocks, None, meta)
        if nbr is not None:
            normed_blocks = [*normed_blocks, nbr]
        hidden_states = new_h

        final_h = _BLOCK_AR(normed_blocks, hidden_states, self.final_input_query, eps)
        h_out = rms_norm_f32(final_h, self.norm, eps).to(comp_dt)
        if self.training and self._head_drop_p > 0.0:
            h_out = F.dropout(h_out, p=self._head_drop_p, training=True)
        if orig_2d:
            h_out = h_out.view(B_in, T_in, -1)
            if h_mid is not None:
                h_mid = h_mid.view(B_in, T_in, -1)
        return (h_out, h_mid) if return_mid else h_out


def flops_per_token(c: dict, T: int, num_passes=None):
    """Forward FLOPs/token for Inkling2Mini at context T: (full-map, exact causal + sliding)."""
    D, I, L, H, KV, hd, V = c["hidden"], c["inter"], c["layers"], c["heads"], c["kv_heads"], c["head_dim"], c["vocab"]
    d_rel, rel_ext, sconv, gr = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"], c["loop_gate_rank"]
    loop_s, loop_e = c["loop_start"], c["loop_end"]
    n_passes = c["loop_num_passes"] if num_passes is None else int(num_passes)
    W = min(int(c["sliding_window_size"]), T)

    visit_indices = list(range(0, loop_s)) + list(range(loop_s, loop_e)) * n_passes + list(range(loop_e, L))
    n_full = sum(1 for i in visit_indices if (i + 1) % 6 == 0)
    n_slide = len(visit_indices) - n_full
    n_msg_visits = max(0, n_passes - 1) * (loop_e - loop_s)

    attn_proj = 2 * D * (H * hd + 2 * KV * hd + 2 * H * hd + H + H * d_rel) + 2 * H * d_rel * rel_ext
    sconv_post = 2 * sconv * (2 * D)
    sconv_kv_static = 2 * sconv * (2 * KV * hd)
    sconv_kv_dyn = sconv_kv_static + 2 * 2 * D * (KV * sconv)
    moe_e = int(c.get("moe_experts", 0))
    moe_scope = str(c.get("moe_scope", "core"))
    moe_k = int(c.get("moe_top_k", 2))
    moe_is = int(c.get("moe_shared_inter", 0))
    moe_ie = int(c.get("moe_exp_inter", 0))
    if moe_e > 0 and moe_ie <= 0:
        moe_ie = max(64, (I // max(1, moe_k + (1 if moe_is > 0 else 0))) // 8 * 8)
    mlp_dense = 2 * 3 * D * I
    mlp_moe = 2 * 3 * D * (moe_is + moe_k * moe_ie) + 2 * D * moe_e
    msg_gate = 4 * 2 * (2 * D * gr + 2 * gr * D)

    w_eff = W - W * (W - 1) / (2.0 * T)
    attn_full_lev = 4 * T * (H * hd) + 3 * T * H
    attn_slide_lev = 4 * w_eff * (H * hd) + 3 * w_eff * H
    attn_full_causal = 4 * (T / 2.0) * (H * hd)
    attn_slide_causal = 4 * w_eff * (H * hd)

    backbone_dense = n_msg_visits * msg_gate
    for li in visit_indices:
        is_full_l = ((li + 1) % 6 == 0)
        is_loop_l = (loop_s <= li < loop_e)
        use_moe_l = (moe_e > 0) and (moe_scope == "all" or is_loop_l)
        mlp_l = mlp_moe if use_moe_l else mlp_dense
        backbone_dense += attn_proj + (sconv_kv_dyn if is_full_l else sconv_kv_static) + sconv_post + mlp_l
    head = 2 * D * V
    lev = backbone_dense + n_full * attn_full_lev + n_slide * attn_slide_lev + head
    causal = backbone_dense + n_full * attn_full_causal + n_slide * attn_slide_causal + head
    return lev, causal


def inkling_dyn_logits_from_last_mlp(
    Wh0: torch.Tensor,
    inkling_lctx: tuple,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np,
    reset_np,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
    return_h: bool = False,
):
    """Pure-FP32 (`allow_tf32=False`) Zero-KV-Staleness Causal TTT for Inkling 2's final coda layer:
    jointly adapts `layers[-1]` Softcapped SwiGLU (`gate_proj`, `up_proj`, `down_proj`) with exact
    streaming 3-token `post_mlp_sconv` causal buffer + `_BLOCK_AR` + `lm_head` (2TS/3TS spherical).
    """
    from model import _precompute_chunk_sched

    (
        _tag,
        residual_last,
        h_mlp_last,
        mlp_blocks_last,
        same1,
        same2,
        same3,
        last_blk,
        final_input_query,
        final_norm_w,
        eps_m,
    ) = inkling_lctx

    T, D = residual_last.shape
    dev = residual_last.device
    V = Wh0.shape[0]
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=torch.float32, device=dev) if return_h else None
    if T == 0:
        return (out, h_out) if return_h else out

    # Pad same1/2/3 to full length T so index t holds same(seg[t], seg[t - k])
    z1 = torch.zeros((1, 1), dtype=torch.float32, device=dev)
    z2 = torch.zeros((min(2, T), 1), dtype=torch.float32, device=dev)
    z3 = torch.zeros((min(3, T), 1), dtype=torch.float32, device=dev)
    same1_full = torch.cat([z1, same1], dim=0)[:T]
    same2_full = torch.cat([z2, same2], dim=0)[:T]
    same3_full = torch.cat([z3, same3], dim=0)[:T]

    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    chunk = max(1, int(dyn_cfg.get("chunk", 256)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))
    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    dec_mlp = float(dyn_cfg.get("dec_mlp", 0.05))
    max_rel_mlp = float(dyn_cfg.get("max_rel_mlp", 0.04))

    active_sph = (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)
    active_mlp = lr_mlp > 0.0

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    _prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)
        use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0 / r0_head
        W_cur = Wh0.clone()

        use_u = active_sph and (eta_u > 0.0)
        use_f = active_sph and (eta_f > 0.0)
        use_s = active_sph and (eta_s > 0.0)
        delta_u = torch.zeros_like(Wh0) if use_u else None
        delta_f = torch.zeros_like(Wh0) if use_f else None
        delta_s = torch.zeros_like(Wh0) if use_s else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev) if active_sph else None
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

        pm_sconv_f32 = last_blk.post_mlp_sconv.detach().float()
        fiq_f32 = final_input_query.detach().float()
        fn_w = final_norm_w.detach().float()
        gate_cap = float(last_blk.gate_cap)
        up_cap = float(last_blk.up_cap)

        wg0 = last_blk.gate_proj.weight.detach().float().clone()
        wu0 = last_blk.up_proj.weight.detach().float().clone()
        wd0 = last_blk.down_proj.weight.detach().float().clone()
        wg_cur, wu_cur, wd_cur = wg0.clone(), wu0.clone(), wd0.clone()
        dg_m = torch.zeros_like(wg0)
        du_m = torch.zeros_like(wu0)
        dd_m = torch.zeros_like(wd0)
        acc_g_m = torch.zeros((), dtype=torch.float32, device=dev)
        acc_u_m = torch.zeros((), dtype=torch.float32, device=dev)
        acc_d_m = torch.zeros((), dtype=torch.float32, device=dev)
        n0_g = torch.linalg.matrix_norm(wg0).clamp(min=1e-8)
        n0_u = torch.linalg.matrix_norm(wu0).clamp(min=1e-8)
        n0_d = torch.linalg.matrix_norm(wd0).clamp(min=1e-8)
        rms0_g = wg0.square().mean().sqrt().clamp(min=1e-6)
        rms0_u = wu0.square().mean().sqrt().clamp(min=1e-6)
        rms0_d = wd0.square().mean().sqrt().clamp(min=1e-6)

        prev3_mlp_raw = torch.zeros((3, D), dtype=torch.float32, device=dev)

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            res_c = residual_last[a:b].float()
            h_mlp_c = h_mlp_last[a:b].float()
            nb_c = [nb[a:b].float() for nb in mlp_blocks_last]
            s1_c = same1_full[a:b]
            s2_c = same2_full[a:b]
            s3_c = same3_full[a:b]

            if active_mlp and b < T and do_upd:
                with torch.enable_grad():
                    wg_p = wg_cur.detach().requires_grad_(True)
                    wu_p = wu_cur.detach().requires_grad_(True)
                    wd_p = wd_cur.detach().requires_grad_(True)
                    g_pre = F.linear(h_mlp_c, wg_p)
                    u_pre = F.linear(h_mlp_c, wu_p)
                    act_c = softcap(g_pre, gate_cap) * torch.sigmoid(g_pre) * softcap(u_pre, up_cap)
                    mlp_raw = F.linear(act_c, wd_p)
                    m_conv, next_prev3 = static_sconv_chunk_f32(mlp_raw, prev3_mlp_raw, pm_sconv_f32, s1_c, s2_c, s3_c)
                    h_last_c = res_c + m_conv
                    fin_c = _block_attn_res_impl(nb_c, h_last_c, fiq_f32, eps_m)
                    h_c_grad = rms_norm_f32(fin_c, fn_w, eps_m)
                    h_c = h_c_grad.detach()
            else:
                g_pre = F.linear(h_mlp_c, wg_cur)
                u_pre = F.linear(h_mlp_c, wu_cur)
                act_c = softcap(g_pre, gate_cap) * torch.sigmoid(g_pre) * softcap(u_pre, up_cap)
                mlp_raw = F.linear(act_c, wd_cur)
                m_conv, next_prev3 = static_sconv_chunk_f32(mlp_raw, prev3_mlp_raw, pm_sconv_f32, s1_c, s2_c, s3_c)
                h_last_c = res_c + m_conv
                fin_c = _block_attn_res_impl(nb_c, h_last_c, fiq_f32, eps_m)
                h_c = rms_norm_f32(fin_c, fn_w, eps_m)
                h_c_grad = None

            prev3_mlp_raw = next_prev3
            if return_h:
                h_out[a:b] = h_c
            logits_c = h_c @ W_cur.t()
            out[a:b] = logits_c

            if b < T:
                if has_rst:
                    W_cur.copy_(Wh0)
                    if use_u:
                        delta_u.zero_()
                    if use_f:
                        delta_f.zero_()
                    if use_s:
                        delta_s.zero_()
                    if active_sph:
                        acc_g2.zero_()
                    if active_mlp:
                        wg_cur.copy_(wg0)
                        wu_cur.copy_(wu0)
                        wd_cur.copy_(wd0)
                        dg_m.zero_()
                        du_m.zero_()
                        dd_m.zero_()
                        acc_g_m.zero_()
                        acc_u_m.zero_()
                        acc_d_m.zero_()

                if do_upd:
                    tgt_c = ids_1d[a + 1 : b + 1]
                    wc = w_tgt[a + 1 : b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    dl = torch.softmax(logits_c, dim=-1)
                    dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    dl.mul_(wc[:, None])

                    if active_mlp and h_c_grad is not None:
                        w_sum_m = wc.sum().clamp(min=8.0)
                        g_hc = (dl @ W_cur) / w_sum_m
                        gg, gu, gd = torch.autograd.grad(h_c_grad, (wg_p, wu_p, wd_p), g_hc, retain_graph=False)
                        for W0_m, Wc_m, d_m, acc_m, g_m, n0_m, rms0_m in (
                            (wg0, wg_cur, dg_m, acc_g_m, gg, n0_g, rms0_g),
                            (wu0, wu_cur, du_m, acc_u_m, gu, n0_u, rms0_u),
                            (wd0, wd_cur, dd_m, acc_d_m, gd, n0_d, rms0_d),
                        ):
                            g_rms2 = g_m.square().mean()
                            acc_m.add_(g_rms2)
                            denom_m = torch.sqrt(acc_m + 1e-4)
                            step_m = (lr_mlp * eff_gate * rms0_m / denom_m) * g_m
                            d_m.mul_(1.0 - dec_mlp).sub_(step_m)
                            d_norm = torch.linalg.matrix_norm(d_m)
                            cap_m = max_rel_mlp * n0_m
                            if d_norm > cap_m:
                                d_m.mul_(cap_m / (d_norm + 1e-12))
                            Wc_m.copy_(W0_m + d_m)
                            Wc_m.mul_(n0_m / torch.linalg.matrix_norm(Wc_m).clamp(min=1e-8))

                    if active_sph:
                        if gamma_neg != 1.0:
                            dl_pos = torch.zeros_like(dl)
                            dl_pos.scatter_add_(1, tgt_c[:, None], -wc[:, None])
                            dl_head = dl_pos + gamma_neg * (dl - dl_pos)
                        else:
                            dl_head = dl
                        g_W = torch.mm(dl_head.t(), h_c)
                        if use_conj:
                            bij_t = bij_lut[tgt_c]
                            valid_b = bij_t >= 0
                            if bool(valid_b.any()):
                                p_tgt = dl.gather(1, tgt_c[:, None]).squeeze(1) + wc
                                w_c = (gamma_conj * p_tgt.clamp(min=0.0) * valid_b.float())[:, None]
                                g_W.index_add_(0, bij_t.clamp_min(0), -w_c * h_c)

                        row_g2 = g_W.square().sum(dim=-1) * inv_D
                        acc_g2.add_(row_g2)
                        rms = torch.sqrt(phi_prior + acc_g2).unsqueeze(-1)
                        g_n = g_W / rms
                        step_norm = torch.linalg.vector_norm(g_n, dim=-1, keepdim=True)
                        g_n = g_n * (step_clip_rel / (step_norm + 1e-8)).clamp(max=1.0)
                        g_tan = g_n - (g_n * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
                        g_tan = g_tan * (eff_gate * r0_step)

                        if use_u:
                            delta_u.mul_(1.0 - dec_u).sub_(g_tan, alpha=eta_u)
                        if use_f:
                            delta_f.mul_(1.0 - dec_f).sub_(g_tan, alpha=eta_f)
                        if use_s:
                            delta_s.mul_(1.0 - dec_s).sub_(g_tan, alpha=eta_s)

                        delta_tot = None
                        for d_comp in (delta_u, delta_f, delta_s):
                            if d_comp is not None:
                                delta_tot = d_comp if delta_tot is None else (delta_tot + d_comp)
                        if delta_tot is not None:
                            d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                            max_d = max_rel_tan * r0_head
                            scale_d = max_d / (d_norm + 1e-10)
                            delta_tot = delta_tot * torch.tanh(1.0 / scale_d.clamp(min=1e-6)) * scale_d
                            W_prop = Wh0 + delta_tot
                            W_cur.copy_(W_prop * (r0_head / torch.linalg.vector_norm(W_prop, dim=-1, keepdim=True).clamp(min=1e-10)))
        return (out, h_out) if return_h else out
    finally:
        if dev.type == "cuda" and _prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = _prev_tf32
