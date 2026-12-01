"""cuSOLVER-Free Negative-Eigenvalue Gated DeltaNet (`GDN-2`) Operators.

Implements:
1. `inv_unit_lower_64`: 5-step out-of-place Tensor-Core block-triangular recursive doubling
   (Bischof & Van Loan 1987) computing `(I + A_strict)^{-1}` with zero cuSOLVER calls.
2. `_TritonChunkScan`: SM90 chunkwise WY state recurrence (`BT = 64`) with exact arbitrary
   mid-chunk & cross-chunk `<eos>` document isolation (`causal_max_diff == 0.0`) and pure
   PyTorch CPU fallback.
3. `GDN2Mixer` & `ClampedSwiGLU`: Stateful Householder / negative-eigenvalue (`beta in (0, 2)`)
   state-tracking mixer (Yang et al. 2024/2025; Grazzi et al. 2025) and clamped SwiGLU synthesis
   FFN compatible with zero-copy BF16 `ShardedSplitMuonH` leaves.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

import triton_kernels as TK

CHUNK_SIZE = 64


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    if x.ndim == 2 and TK._use_triton(x) and x.dtype == torch.bfloat16:
        return TK.fused_rms_norm(x, w, eps)
    return F.rms_norm(x.float(), (x.shape[-1],), weight=w.float(), eps=eps).to(x.dtype)


def inv_unit_lower_64(A_strict: torch.Tensor) -> torch.Tensor:
    """Exact `(I + A_strict)^{-1}` for strictly lower-triangular `[..., 64, 64]` float32 matrices.
    Uses 5 out-of-place block-recursive Tensor-Core matmul steps (`b = 2, 4, 8, 16, 32`) with zero
    cuSOLVER launches and full autograd / `torch.compile` compatibility.
    """
    orig_shape = A_strict.shape
    B = A_strict.numel() // (64 * 64)
    if B == 0:
        return A_strict.clone()
    A = A_strict.reshape(B, 64, 64)
    idx32 = torch.arange(32, device=A.device)
    a2 = A.view(B, 32, 2, 32, 2)
    a10_1 = a2[:, idx32, 1, idx32, 0]
    z = torch.zeros_like(a10_1)
    o = torch.ones_like(a10_1)
    D_cur = torch.stack(
        [torch.stack([o, z], dim=-1), torch.stack([-a10_1, o], dim=-1)],
        dim=-2,
    )
    for b in (2, 4, 8, 16, 32):
        nb = 64 // (2 * b)
        D_pair = D_cur.view(B, nb, 2, b, b)
        T00 = D_pair[:, :, 0]
        T11 = D_pair[:, :, 1]
        Av = A.view(B, nb, 2, b, nb, 2, b)
        di = torch.arange(nb, device=A.device)
        A10 = Av[:, di, 1, :, di, 0, :].permute(1, 0, 2, 3)
        T10 = -torch.matmul(torch.matmul(T11, A10), T00)
        Z01 = torch.zeros_like(T10)
        D_cur = torch.cat(
            [torch.cat([T00, Z01], dim=-1), torch.cat([T10, T11], dim=-1)],
            dim=-2,
        )
    return D_cur.reshape(orig_shape)


if _HAS_TRITON:
    @triton.jit
    def _gdn_scan_fwd_kernel(
        q_ptr, k_ptr, w_ptr, u_ptr,
        keep_prev_ptr, decay_end_ptr,
        o_ptr, vnew_ptr, h_ptr,
        NC: tl.constexpr, H: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr,
        BT: tl.constexpr, BV: tl.constexpr,
        NV_TILES: tl.constexpr,
    ):
        i_v = tl.program_id(0)
        i_bh = tl.program_id(1)
        i_b = i_bh // H
        i_h = i_bh % H

        b_h = tl.zeros([DK, BV], dtype=tl.float32)
        qk_base = ((i_b * NC * BT) * H + i_h) * DK
        vu_base = ((i_b * NC * BT) * H + i_h) * DV
        s_qk_c = BT * H * DK
        s_qk_t = H * DK
        s_vu_c = BT * H * DV
        s_vu_t = H * DV
        h_base = ((i_b * NC * H + i_h) * NV_TILES + i_v) * DK * BV
        s_h_c = H * NV_TILES * DK * BV

        offs_k = tl.arange(0, DK)
        offs_v = i_v * BV + tl.arange(0, BV)
        offs_t = tl.arange(0, BT)

        for c in range(NC):
            kp = tl.load(keep_prev_ptr + i_b * NC + c).to(tl.float32)
            b_h = b_h * kp

            p_h = h_ptr + h_base + c * s_h_c + offs_k[:, None] * BV + tl.arange(0, BV)[None, :]
            tl.store(p_h, b_h.to(h_ptr.dtype.element_ty))

            p_w = w_ptr + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            p_u = u_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]
            b_w = tl.load(p_w)
            b_u = tl.load(p_u)
            b_v = b_u.to(tl.float32) - tl.dot(b_w, b_h.to(b_w.dtype))

            p_vn = vnew_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]
            tl.store(p_vn, b_v.to(vnew_ptr.dtype.element_ty))

            p_q = q_ptr + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            b_q = tl.load(p_q)
            b_o = tl.dot(b_q, b_h.to(b_q.dtype))
            p_o = o_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]
            tl.store(p_o, b_o.to(o_ptr.dtype.element_ty))

            p_k = k_ptr + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            b_k = tl.load(p_k)
            de = tl.load(decay_end_ptr + (i_b * NC + c) * H + i_h).to(tl.float32)
            b_h = b_h * de + tl.dot(tl.trans(b_k), b_v.to(b_k.dtype))

    @triton.jit
    def _gdn_scan_bwd_kernel(
        q_ptr, k_ptr, w_ptr, vnew_ptr, h_ptr,
        keep_prev_ptr, decay_end_ptr,
        do_ptr, dv_local_ptr,
        dq_ptr, dk_ptr, dw_ptr, du_ptr, ddecay_part_ptr,
        NC: tl.constexpr, H: tl.constexpr, B_TOT: tl.constexpr,
        DK: tl.constexpr, DV: tl.constexpr,
        BT: tl.constexpr, BV: tl.constexpr,
        NV_TILES: tl.constexpr,
    ):
        i_v = tl.program_id(0)
        i_bh = tl.program_id(1)
        i_b = i_bh // H
        i_h = i_bh % H

        b_dh = tl.zeros([DK, BV], dtype=tl.float32)
        qk_base = ((i_b * NC * BT) * H + i_h) * DK
        vu_base = ((i_b * NC * BT) * H + i_h) * DV
        s_qk_c = BT * H * DK
        s_qk_t = H * DK
        s_vu_c = BT * H * DV
        s_vu_t = H * DV
        h_base = ((i_b * NC * H + i_h) * NV_TILES + i_v) * DK * BV
        s_h_c = H * NV_TILES * DK * BV
        tile_stride = B_TOT * NC * BT * H * DK

        offs_k = tl.arange(0, DK)
        offs_v = i_v * BV + tl.arange(0, BV)
        offs_t = tl.arange(0, BT)

        for c_rev in range(NC):
            c = NC - 1 - c_rev
            p_h = h_ptr + h_base + c * s_h_c + offs_k[:, None] * BV + tl.arange(0, BV)[None, :]
            b_h = tl.load(p_h)

            p_q = q_ptr + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            p_k = k_ptr + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            p_w = w_ptr + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            p_vn = vnew_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]
            p_do = do_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]
            p_dvl = dv_local_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]

            b_q = tl.load(p_q)
            b_k = tl.load(p_k)
            b_w = tl.load(p_w)
            b_vn = tl.load(p_vn)
            b_do = tl.load(p_do)
            b_dvl = tl.load(p_dvl)

            de = tl.load(decay_end_ptr + (i_b * NC + c) * H + i_h).to(tl.float32)
            kp = tl.load(keep_prev_ptr + i_b * NC + c).to(tl.float32)

            b_dv = b_dvl.to(tl.float32) + tl.dot(b_k, b_dh.to(b_k.dtype))
            p_du = du_ptr + vu_base + c * s_vu_c + offs_t[:, None] * s_vu_t + offs_v[None, :]
            tl.store(p_du, b_dv.to(du_ptr.dtype.element_ty))

            b_dh_cast = b_dh.to(b_do.dtype)
            b_dq = tl.dot(b_do, tl.trans(b_dh_cast))
            b_dv_cast = b_dv.to(b_vn.dtype)
            b_dk = tl.dot(b_dv_cast, tl.trans(b_dh_cast))
            b_dw = -tl.dot(b_dv_cast, tl.trans(b_h))

            t_base = i_v * tile_stride + qk_base + c * s_qk_c + offs_t[:, None] * s_qk_t + offs_k[None, :]
            tl.store(dq_ptr + t_base, b_dq.to(dq_ptr.dtype.element_ty))
            tl.store(dk_ptr + t_base, b_dk.to(dk_ptr.dtype.element_ty))
            tl.store(dw_ptr + t_base, b_dw.to(dw_ptr.dtype.element_ty))

            d_de = tl.sum(b_h.to(tl.float32) * b_dh)
            tl.store(ddecay_part_ptr + ((i_v * B_TOT + i_b) * NC + c) * H + i_h, d_de)

            b_dh = (
                b_dh * de
                + tl.dot(tl.trans(b_q), b_do)
                - tl.dot(tl.trans(b_w), b_dv_cast)
            ) * kp


class _TritonChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, w, u, keep_prev, decay_end):
        B, NC, BT, H, DK = q.shape
        DV = u.shape[-1]
        BV = 32 if (DV % 32 == 0 and DV >= 32) else DV
        NV_TILES = DV // BV
        o = torch.empty_like(u)
        v_new = torch.empty_like(u)
        h_states = torch.empty((B, NC, H, NV_TILES, DK, BV), device=q.device, dtype=q.dtype)
        _gdn_scan_fwd_kernel[(NV_TILES, B * H)](
            q, k, w, u, keep_prev, decay_end,
            o, v_new, h_states,
            NC=NC, H=H, DK=DK, DV=DV, BT=BT, BV=BV, NV_TILES=NV_TILES,
            num_warps=4,
        )
        ctx.save_for_backward(q, k, w, v_new, h_states, keep_prev, decay_end)
        ctx.BV = BV
        ctx.NV_TILES = NV_TILES
        return o, v_new

    @staticmethod
    def backward(ctx, do, dv_local):
        q, k, w, v_new, h_states, keep_prev, decay_end = ctx.saved_tensors
        B, NC, BT, H, DK = q.shape
        DV = v_new.shape[-1]
        BV, NV_TILES = ctx.BV, ctx.NV_TILES
        do_c = do.contiguous()
        dvl_c = dv_local.contiguous()
        du = torch.empty_like(v_new)
        dq_p = torch.empty((NV_TILES, B, NC, BT, H, DK), device=q.device, dtype=q.dtype)
        dk_p = torch.empty((NV_TILES, B, NC, BT, H, DK), device=q.device, dtype=q.dtype)
        dw_p = torch.empty((NV_TILES, B, NC, BT, H, DK), device=q.device, dtype=q.dtype)
        dde_p = torch.empty((NV_TILES, B, NC, H), device=q.device, dtype=torch.float32)
        _gdn_scan_bwd_kernel[(NV_TILES, B * H)](
            q, k, w, v_new, h_states,
            keep_prev, decay_end,
            do_c, dvl_c,
            dq_p, dk_p, dw_p, du, dde_p,
            NC=NC, H=H, B_TOT=B, DK=DK, DV=DV, BT=BT, BV=BV, NV_TILES=NV_TILES,
            num_warps=4,
        )
        dq = dq_p.sum(dim=0) if NV_TILES > 1 else dq_p.squeeze(0)
        dk = dk_p.sum(dim=0) if NV_TILES > 1 else dk_p.squeeze(0)
        dw = dw_p.sum(dim=0) if NV_TILES > 1 else dw_p.squeeze(0)
        dde = dde_p.sum(dim=0) if NV_TILES > 1 else dde_p.squeeze(0)
        return dq, dk, dw, du, None, dde


def _chunk_scan_ref(q, k, w, u, keep_prev, decay_end):
    """Exact differentiable PyTorch CPU/eager reference matching `_TritonChunkScan`."""
    B, NC, BT, H, DK = q.shape
    DV = u.shape[-1]
    dt = q.dtype
    h = torch.zeros((B, H, DK, DV), device=q.device, dtype=torch.float32)
    o_list, v_list = [], []
    qf, kf, wf, uf = q.float(), k.float(), w.float(), u.float()
    for c in range(NC):
        kp = keep_prev[:, c].view(B, 1, 1, 1).float()
        h = h * kp
        wc = wf[:, c].permute(0, 2, 1, 3)  # [B, H, BT, DK]
        uc = uf[:, c].permute(0, 2, 1, 3)  # [B, H, BT, DV]
        qc = qf[:, c].permute(0, 2, 1, 3)
        kc = kf[:, c].permute(0, 2, 1, 3)
        vc = uc - torch.matmul(wc, h)      # [B, H, BT, DV]
        oc = torch.matmul(qc, h)           # [B, H, BT, DV]
        o_list.append(oc.permute(0, 2, 1, 3).to(dt))
        v_list.append(vc.permute(0, 2, 1, 3).to(dt))
        de = decay_end[:, c].view(B, H, 1, 1).float()
        h = h * de + torch.matmul(kc.transpose(-1, -2), vc)
    return torch.stack(o_list, dim=1), torch.stack(v_list, dim=1)


def causal_conv1d_4_doc(x_3d: torch.Tensor, w_2d: torch.Tensor, doc_id_2d: torch.Tensor) -> torch.Tensor:
    """Strictly causal 4-tap depthwise conv1d + SiLU with `<eos>` document boundary masking.
    `x_3d`: `[B, T, C]`, `w_2d`: `[C, 4]` (`w[:, 3]` = current token `t`, `w[:, 0..2]` = lags `3, 2, 1`),
    `doc_id_2d`: `[B, T]` int32.
    """
    B, T, C = x_3d.shape
    if T == 0:
        return x_3d
    w = w_2d.to(x_3d.dtype)
    y = x_3d * w[:, 3].view(1, 1, C)
    z1 = torch.zeros((B, 1, C), dtype=x_3d.dtype, device=x_3d.device)
    if T > 1:
        m1 = (doc_id_2d[:, 1:] == doc_id_2d[:, :-1]).unsqueeze(-1).to(x_3d.dtype)
        x1 = torch.cat([z1, x_3d[:, :-1] * m1], dim=1)
    else:
        x1 = z1[:, :T]
    y = y + x1 * w[:, 2].view(1, 1, C)
    if T > 2:
        z2 = torch.zeros((B, 2, C), dtype=x_3d.dtype, device=x_3d.device)
        m2 = (doc_id_2d[:, 2:] == doc_id_2d[:, :-2]).unsqueeze(-1).to(x_3d.dtype)
        x2 = torch.cat([z2, x_3d[:, :-2] * m2], dim=1)
    else:
        x2 = torch.zeros_like(x_3d)
    y = y + x2 * w[:, 1].view(1, 1, C)
    if T > 3:
        z3 = torch.zeros((B, 3, C), dtype=x_3d.dtype, device=x_3d.device)
        m3 = (doc_id_2d[:, 3:] == doc_id_2d[:, :-3]).unsqueeze(-1).to(x_3d.dtype)
        x3 = torch.cat([z3, x_3d[:, :-3] * m3], dim=1)
    else:
        x3 = torch.zeros_like(x_3d)
    y = y + x3 * w[:, 0].view(1, 1, C)
    return F.silu(y)


def gdn2_chunk_core(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    doc_id: torch.Tensor,
) -> torch.Tensor:
    """Chunkwise WY Negative-Eigenvalue Gated DeltaNet (`BT = 64`) with arbitrary `<eos>` isolation.
    Inputs:
      `q, k`: `[B, T_pad, nk, 64]` (`T_pad` divisible by `64`)
      `v`:    `[B, T_pad, nv, 64]` (`nv % nk == 0`)
      `g`:    `[B, T_pad, nv]` float32 (`<= 0`)
      `beta`: `[B, T_pad, nv]` float32 (`in (0, 2)`)
      `doc_id`: `[B, T_pad]` int32
    """
    orig_dtype = v.dtype
    work_dtype = torch.bfloat16 if (v.is_cuda and orig_dtype == torch.bfloat16) else torch.float32
    B, T, nk, DK = q.shape
    nv = v.shape[2]
    DV = v.shape[3]
    BT = CHUNK_SIZE
    NC = T // BT
    if NC == 0:
        return torch.zeros_like(v)

    q = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
    k = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)
    if nv != nk:
        rep = nv // nk
        q = q.repeat_interleave(rep, dim=2)
        k = k.repeat_interleave(rep, dim=2)

    scale = DK ** -0.5
    q = q.reshape(B, NC, BT, nv, DK)
    k = k.reshape(B, NC, BT, nv, DK)
    v_f = v.float().reshape(B, NC, BT, nv, DV)
    g_c = g.float().clamp(min=-30.0, max=0.0).reshape(B, NC, BT, nv)
    beta_c = beta.float().reshape(B, NC, BT, nv)
    doc_c = doc_id.reshape(B, NC, BT)

    idx = torch.arange(BT, device=q.device)
    causal_le = idx[:, None] >= idx[None, :]
    strict_lt = idx[:, None] > idx[None, :]
    same_doc = (doc_c[:, :, :, None] == doc_c[:, :, None, :])  # [B, NC, BT, BT]
    mask_le = causal_le[None, None, :, :] & same_doc
    mask_lt = strict_lt[None, None, :, :] & same_doc

    # Per-segment cumulative log-decay within each 64-token chunk:
    # g_cum[b, c, i, h] = sum_{j <= i, doc[j] == doc[i]} g_c[b, c, j, h]
    g_cum = torch.matmul(mask_le.to(torch.float32), g_c)  # [B, NC, BT, nv]

    k_h = k.permute(0, 1, 3, 2, 4)        # [B, NC, nv, BT, DK]
    q_h = q.permute(0, 1, 3, 2, 4)
    v_h = v_f.permute(0, 1, 3, 2, 4)      # [B, NC, nv, BT, DV]
    g_h = g_cum.permute(0, 1, 3, 2)       # [B, NC, nv, BT]
    b_h = beta_c.permute(0, 1, 3, 2)      # [B, NC, nv, BT]

    g_diff_lt = (g_h.unsqueeze(-1) - g_h.unsqueeze(-2)).masked_fill(~mask_lt.unsqueeze(2), -1e30)
    decay_lt = torch.exp(g_diff_lt) * mask_lt.unsqueeze(2).to(torch.float32)

    k_beta = k_h * b_h.unsqueeze(-1)
    A_strict = torch.matmul(k_beta, k_h.transpose(-1, -2)) * decay_lt  # [B, NC, nv, 64, 64]
    T_inv = inv_unit_lower_64(A_strict)

    is_first_doc = (doc_c == doc_c[:, :, :1]).unsqueeze(2).to(torch.float32)  # [B, NC, 1, BT]
    is_last_doc = (doc_c == doc_c[:, :, -1:]).unsqueeze(2).to(torch.float32)  # [B, NC, 1, BT]

    w_in = k_beta * (torch.exp(g_h) * is_first_doc).unsqueeze(-1)
    w_h = torch.matmul(T_inv.to(work_dtype), w_in.to(work_dtype))
    u_h = torch.matmul(T_inv.to(work_dtype), (v_h * b_h.unsqueeze(-1)).to(work_dtype))

    q_state = (q_h * scale * (torch.exp(g_h) * is_first_doc).unsqueeze(-1)).to(work_dtype).permute(0, 1, 3, 2, 4).contiguous()
    g_last = g_h[:, :, :, -1:]  # [B, NC, nv, 1]
    k_adj = (k_h * (torch.exp((g_last - g_h).clamp(max=0.0)) * is_last_doc).unsqueeze(-1)).to(work_dtype).permute(0, 1, 3, 2, 4).contiguous()
    w_scan = w_h.permute(0, 1, 3, 2, 4).contiguous()
    u_scan = u_h.permute(0, 1, 3, 2, 4).contiguous()

    # Cross-chunk state carry flags:
    # keep_prev[b, c] = 1 iff c > 0 and chunk c starts in the same document that chunk c-1 ended in.
    keep_prev = torch.zeros((B, NC), dtype=torch.float32, device=q.device)
    if NC > 1:
        keep_prev[:, 1:] = (doc_c[:, 1:, 0] == doc_c[:, :-1, -1]).to(torch.float32)
    no_mid_reset = (doc_c[:, :, 0] == doc_c[:, :, -1]).unsqueeze(-1).to(torch.float32)  # [B, NC, 1]
    decay_end = (no_mid_reset * torch.exp(g_last.squeeze(-1))).contiguous()            # [B, NC, nv]

    if _HAS_TRITON and q.is_cuda:
        o_inter, v_new = _TritonChunkScan.apply(q_state, k_adj, w_scan, u_scan, keep_prev, decay_end)
    else:
        o_inter, v_new = _chunk_scan_ref(q_state, k_adj, w_scan, u_scan, keep_prev, decay_end)

    g_diff_le = (g_h.unsqueeze(-1) - g_h.unsqueeze(-2)).masked_fill(~mask_le.unsqueeze(2), -1e30)
    decay_le = torch.exp(g_diff_le) * mask_le.unsqueeze(2).to(torch.float32)
    attn = (torch.matmul(q_h * scale, k_h.transpose(-1, -2)) * decay_le).to(work_dtype)
    v_new_h = v_new.permute(0, 1, 3, 2, 4)
    o_intra = torch.matmul(attn, v_new_h).permute(0, 1, 3, 2, 4)
    return (o_inter + o_intra).reshape(B, T, nv, DV).to(orig_dtype)


class GDN2Mixer(nn.Module):
    """Negative-Eigenvalue Gated DeltaNet (`GDN-2`, `beta = 2 * sigmoid(b) in (0, 2)`) State-Tracking Sublayer.
    At `D = 1024, nk = 8, nv = 16, dk = 64, dv = 64`, all 4 dense projections (`qk_proj, v_proj, g_proj, o_proj`)
    are exact `[1024, 1024]` Muon matrices (`0%` padding across 8 GPUs).
    """

    def __init__(self, hidden: int, nk: int = 8, nv: int = 16, dk: int = 64, dv: int = 64, eps: float = 1e-5):
        super().__init__()
        assert nv % nk == 0 and dk == 64
        self.hidden = hidden
        self.nk, self.nv, self.dk, self.dv = nk, nv, dk, dv
        self.k_dim = nk * dk
        self.v_dim = nv * dv
        self.qkv_dim = 2 * self.k_dim + self.v_dim
        self.eps = eps

        self.pre_norm = nn.Parameter(torch.ones(hidden))
        self.post_norm = nn.Parameter(torch.full((hidden,), 0.5))

        self.qk_proj = nn.Linear(hidden, 2 * self.k_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.v_dim, bias=False)
        self.g_proj = nn.Linear(hidden, self.v_dim, bias=False)
        self.o_proj = nn.Linear(self.v_dim, hidden, bias=False)

        self.a_proj = nn.Linear(hidden, nv, bias=False)
        self.b_proj = nn.Linear(hidden, nv, bias=False)
        self.qkv_conv = nn.Parameter(torch.zeros(self.qkv_dim, 4))
        self.A_log = nn.Parameter(torch.zeros(nv))
        self.dt_bias = nn.Parameter(torch.zeros(nv))
        self.o_norm = nn.Parameter(torch.ones(dv))

    @torch.no_grad()
    def reset_parameters(self, tn_fn, gen):
        for lin in (self.qk_proj, self.v_proj, self.g_proj, self.o_proj, self.a_proj, self.b_proj):
            lin.weight.copy_(tn_fn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        self.pre_norm.fill_(1.0)
        self.post_norm.fill_(0.5)
        self.o_norm.fill_(1.0)
        conv_noise = torch.empty((self.qkv_dim, 4), dtype=torch.float32)
        nn.init.trunc_normal_(conv_noise, std=0.05, a=-0.1, b=0.1, generator=gen)
        conv_noise[:, 3] = 1.0
        self.qkv_conv.copy_(conv_noise.to(self.qkv_conv.device))

        a_init = torch.empty(self.nv, dtype=torch.float32).uniform_(0.5, 16.0, generator=gen).log()
        self.A_log.copy_(a_init.to(self.A_log.device))
        dt = torch.exp(
            torch.empty(self.nv, dtype=torch.float32).uniform_(math.log(0.001), math.log(0.1), generator=gen)
        )
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias.copy_(inv_dt.to(self.dt_bias.device))

    def forward(self, x_flat: torch.Tensor, dk_flat: torch.Tensor, n_seqs: int = 1, gdn_view=None) -> torch.Tensor:
        N, D = x_flat.shape
        if N == 0:
            return x_flat
        dt = x_flat.dtype
        B = max(1, int(n_seqs)) if (n_seqs > 1 and N % int(n_seqs) == 0) else 1
        T_row = N // B

        h = rms_norm_f32(x_flat, self.pre_norm, self.eps)
        if gdn_view is not None:
            w_qkvg_leaf, wo_leaf = gdn_view
            qkvg = F.linear(h, w_qkvg_leaf)
            qkv_raw = qkvg[:, :self.qkv_dim]
            g_gate = qkvg[:, self.qkv_dim:]
        else:
            qk_raw = F.linear(h, self.qk_proj.weight.to(dt))
            v_raw = F.linear(h, self.v_proj.weight.to(dt))
            qkv_raw = torch.cat([qk_raw, v_raw], dim=-1)
            g_gate = F.linear(h, self.g_proj.weight.to(dt))

        a_raw = F.linear(h, self.a_proj.weight.to(dt))
        b_raw = F.linear(h, self.b_proj.weight.to(dt))

        # Per-row causal document IDs strictly from `dk_flat[:, :t]`:
        s_2d = (~dk_flat.reshape(B, T_row)).clone()
        s_2d[:, 0] = True
        doc_2d = torch.cumsum(s_2d.to(torch.int32), dim=1)

        qkv_act = causal_conv1d_4_doc(qkv_raw.view(B, T_row, self.qkv_dim), self.qkv_conv, doc_2d)
        q = qkv_act[:, :, :self.k_dim].reshape(B, T_row, self.nk, self.dk)
        k = qkv_act[:, :, self.k_dim:2 * self.k_dim].reshape(B, T_row, self.nk, self.dk)
        v = qkv_act[:, :, 2 * self.k_dim:].reshape(B, T_row, self.nv, self.dv)

        beta = 2.0 * torch.sigmoid(b_raw.float()).view(B, T_row, self.nv)
        g_dec = (-F.softplus(a_raw.float() + self.dt_bias.float()) * self.A_log.float().exp()).view(B, T_row, self.nv)

        rem = (CHUNK_SIZE - (T_row % CHUNK_SIZE)) % CHUNK_SIZE
        if rem > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, rem))
            k = F.pad(k, (0, 0, 0, 0, 0, rem))
            v = F.pad(v, (0, 0, 0, 0, 0, rem))
            beta = F.pad(beta, (0, 0, 0, rem), value=0.0)
            g_dec = F.pad(g_dec, (0, 0, 0, rem), value=0.0)
            pad_doc = doc_2d[:, -1:] + 1 + torch.arange(rem, dtype=torch.int32, device=x_flat.device).view(1, rem)
            doc_pad = torch.cat([doc_2d, pad_doc.expand(B, rem)], dim=1)
        else:
            doc_pad = doc_2d

        y = gdn2_chunk_core(q, k, v, g_dec, beta, doc_pad)
        if rem > 0:
            y = y[:, :T_row]
        y_flat = y.reshape(N, self.nv, self.dv)
        y_gated = (rms_norm_f32(y_flat, self.o_norm, self.eps) * F.silu(g_gate.view(N, self.nv, self.dv).float()).to(dt)).reshape(N, self.v_dim)

        wo = wo_leaf if gdn_view is not None else self.o_proj.weight.to(dt)
        out = F.linear(y_gated, wo)
        return x_flat + rms_norm_f32(out, self.post_norm, self.eps)


class ClampedSwiGLU(nn.Module):
    """Clamped SwiGLU Synthesis FFN (`clamp(-7, 7)`) with zero-copy BF16 `ShardedSplitMuonH` leaves."""

    def __init__(self, hidden: int, inter: int = 2048, clamp_val: float = 7.0, eps: float = 1e-5):
        super().__init__()
        self.hidden = hidden
        self.inter = inter
        self.clamp_val = float(clamp_val)
        self.eps = eps
        self.pre_norm = nn.Parameter(torch.ones(hidden))
        self.post_norm = nn.Parameter(torch.full((hidden,), 0.5))
        self.mlp_gate = nn.Linear(hidden, inter, bias=False)
        self.mlp_up = nn.Linear(hidden, inter, bias=False)
        self.mlp_down = nn.Linear(inter, hidden, bias=False)

    @torch.no_grad()
    def reset_parameters(self, tn_fn):
        for lin in (self.mlp_gate, self.mlp_up, self.mlp_down):
            lin.weight.copy_(tn_fn(lin.weight.shape) / math.sqrt(lin.weight.shape[1]))
        self.pre_norm.fill_(1.0)
        self.post_norm.fill_(0.5)

    def forward(self, x_flat: torch.Tensor, mlp_view=None) -> torch.Tensor:
        if x_flat.shape[0] == 0:
            return x_flat
        dt = x_flat.dtype
        h = rms_norm_f32(x_flat, self.pre_norm, self.eps)
        if mlp_view is not None:
            w_gate_t_leaf, w_up_t_leaf, w_down_leaf = mlp_view
            g = torch.mm(h, w_gate_t_leaf)
            u = torch.mm(h, w_up_t_leaf)
            wd = w_down_leaf
        else:
            g = F.linear(h, self.mlp_gate.weight.to(dt))
            u = F.linear(h, self.mlp_up.weight.to(dt))
            wd = self.mlp_down.weight.to(dt)
        c = self.clamp_val
        act = (F.silu(g.float().clamp(-c, c)) * u.float().clamp(-c, c)).to(dt)
        m = F.linear(act, wd)
        return x_flat + rms_norm_f32(m, self.post_norm, self.eps)
