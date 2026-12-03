"""Fused Zero-Extra-VRAM Hopper SM90 Triton Canon-D + Softcap-SwiGLU Kernel (0B SM90 .local spills).

Computes exact <eos>-isolated 4-tap unit-anchor causal depthwise conv (Canon-D, NextTransformer)
fused directly into Inkling 2 Mini's Softcap-SwiGLU activation:
    g_c[n] = g_raw[n] + sum_{r=0..3} w_g[r] * g_raw[n - r] * 1[n - r >= doc_start[n]]
    u_c[n] = u_raw[n] + sum_{r=0..3} w_u[r] * u_raw[n - r] * 1[n - r >= doc_start[n]]
    act[n] = softcap(g_c[n], gate_cap) * sigmoid(g_c[n]) * softcap(u_c[n], up_cap)

Supports row-strided `gu_raw.split(I, dim=-1)` views directly (`stride(1) == 1`) with zero
`.contiguous()` HBM copy, and emits contiguous `(N, I)` outputs in both real and fake ops.
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _tanh_f32(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _canond_swiglu_fwd_kernel(
        G_ptr, U_ptr, WG_ptr, WU_ptr, DS_ptr, ACT_ptr,
        stride_g0, stride_u0,
        N, I,
        GATE_CAP: tl.constexpr,
        UP_CAP: tl.constexpr,
        CHUNK_N: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_i = tl.program_id(1)
        n0 = pid_n * CHUNK_N
        i_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        i_mask = i_offs < I
        i64 = i_offs.to(tl.int64)
        I64 = tl.full([], I, dtype=tl.int64)
        sg0 = tl.full([], stride_g0, dtype=tl.int64)
        su0 = tl.full([], stride_u0, dtype=tl.int64)

        wg0 = tl.load(WG_ptr + 0 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wg3 = tl.load(WG_ptr + 3 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu0 = tl.load(WU_ptr + 0 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu3 = tl.load(WU_ptr + 3 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)

        inv_gc = 1.0 / GATE_CAP
        inv_uc = 1.0 / UP_CAP

        gp3 = tl.load(G_ptr + (n0 - 3) * sg0 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        gp2 = tl.load(G_ptr + (n0 - 2) * sg0 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        gp1 = tl.load(G_ptr + (n0 - 1) * sg0 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)
        up3 = tl.load(U_ptr + (n0 - 3) * su0 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        up2 = tl.load(U_ptr + (n0 - 2) * su0 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        up1 = tl.load(U_ptr + (n0 - 1) * su0 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

        for k in range(CHUNK_N):
            m = n0 + k
            if m < N:
                ds = tl.load(DS_ptr + m)
                g0 = tl.load(G_ptr + m * sg0 + i64, mask=i_mask, other=0.0).to(tl.float32)
                u0 = tl.load(U_ptr + m * su0 + i64, mask=i_mask, other=0.0).to(tl.float32)

                s1 = ((m - 1) >= ds).to(tl.float32)
                s2 = ((m - 2) >= ds).to(tl.float32)
                s3 = ((m - 3) >= ds).to(tl.float32)

                gc = g0 * (1.0 + wg0) + (s1 * wg1) * gp1 + (s2 * wg2) * gp2 + (s3 * wg3) * gp3
                uc = u0 * (1.0 + wu0) + (s1 * wu1) * up1 + (s2 * wu2) * up2 + (s3 * wu3) * up3

                tg = _tanh_f32(gc * inv_gc)
                tu = _tanh_f32(uc * inv_uc)
                sig = tl.sigmoid(gc)
                act = (GATE_CAP * tg) * sig * (UP_CAP * tu)

                tl.store(ACT_ptr + m * I64 + i64, act.to(ACT_ptr.dtype.element_ty), mask=i_mask)

                gp3 = gp2
                gp2 = gp1
                gp1 = g0
                up3 = up2
                up2 = up1
                up1 = u0

    @triton.jit
    def _canond_swiglu_bwd_kernel(
        G_ptr, U_ptr, WG_ptr, WU_ptr, DS_ptr, DA_ptr,
        DG_ptr, DU_ptr, DWG_PART_ptr, DWU_PART_ptr,
        stride_g0, stride_u0, stride_da0,
        N, I,
        GATE_CAP: tl.constexpr,
        UP_CAP: tl.constexpr,
        CHUNK_N: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_i = tl.program_id(1)
        n0 = pid_n * CHUNK_N
        i_offs = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        i_mask = i_offs < I
        i64 = i_offs.to(tl.int64)
        I64 = tl.full([], I, dtype=tl.int64)
        sg0 = tl.full([], stride_g0, dtype=tl.int64)
        su0 = tl.full([], stride_u0, dtype=tl.int64)
        sda0 = tl.full([], stride_da0, dtype=tl.int64)

        wg0 = tl.load(WG_ptr + 0 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wg3 = tl.load(WG_ptr + 3 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu0 = tl.load(WU_ptr + 0 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
        wu3 = tl.load(WU_ptr + 3 * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)

        inv_gc = 1.0 / GATE_CAP
        inv_uc = 1.0 / UP_CAP

        gp3 = tl.load(G_ptr + (n0 - 3) * sg0 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        gp2 = tl.load(G_ptr + (n0 - 2) * sg0 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        gp1 = tl.load(G_ptr + (n0 - 1) * sg0 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)
        up3 = tl.load(U_ptr + (n0 - 3) * su0 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        up2 = tl.load(U_ptr + (n0 - 2) * su0 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        up1 = tl.load(U_ptr + (n0 - 1) * su0 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

        og1 = tl.zeros([BLOCK_I], dtype=tl.float32)
        og2 = tl.zeros([BLOCK_I], dtype=tl.float32)
        og3 = tl.zeros([BLOCK_I], dtype=tl.float32)
        ou1 = tl.zeros([BLOCK_I], dtype=tl.float32)
        ou2 = tl.zeros([BLOCK_I], dtype=tl.float32)
        ou3 = tl.zeros([BLOCK_I], dtype=tl.float32)

        dwg0 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwg1 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwg2 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwg3 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwu0 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwu1 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwu2 = tl.zeros([BLOCK_I], dtype=tl.float32)
        dwu3 = tl.zeros([BLOCK_I], dtype=tl.float32)

        for k in range(CHUNK_N + 3):
            m = n0 + k
            in_bounds = m < N
            if in_bounds:
                ds = tl.load(DS_ptr + m)
                g0 = tl.load(G_ptr + m * sg0 + i64, mask=i_mask, other=0.0).to(tl.float32)
                u0 = tl.load(U_ptr + m * su0 + i64, mask=i_mask, other=0.0).to(tl.float32)
                da = tl.load(DA_ptr + m * sda0 + i64, mask=i_mask, other=0.0).to(tl.float32)

                s1 = ((m - 1) >= ds).to(tl.float32)
                s2 = ((m - 2) >= ds).to(tl.float32)
                s3 = ((m - 3) >= ds).to(tl.float32)

                gc = g0 * (1.0 + wg0) + (s1 * wg1) * gp1 + (s2 * wg2) * gp2 + (s3 * wg3) * gp3
                uc = u0 * (1.0 + wu0) + (s1 * wu1) * up1 + (s2 * wu2) * up2 + (s3 * wu3) * up3

                tg = _tanh_f32(gc * inv_gc)
                tu = _tanh_f32(uc * inv_uc)
                sig = tl.sigmoid(gc)
                sg = GATE_CAP * tg
                su = UP_CAP * tu

                dgc = da * su * ((1.0 - tg * tg) * sig + sg * sig * (1.0 - sig))
                duc = da * (sg * sig) * (1.0 - tu * tu)

                if k < CHUNK_N:
                    dwg0 += dgc * g0
                    dwg1 += dgc * (s1 * gp1)
                    dwg2 += dgc * (s2 * gp2)
                    dwg3 += dgc * (s3 * gp3)
                    dwu0 += duc * u0
                    dwu1 += duc * (s1 * up1)
                    dwu2 += duc * (s2 * up2)
                    dwu3 += duc * (s3 * up3)

                og3_done = og3 + dgc * (s3 * wg3)
                og2_next = og2 + dgc * (s2 * wg2)
                og1_next = og1 + dgc * (s1 * wg1)
                og0_new = dgc * (1.0 + wg0)

                ou3_done = ou3 + duc * (s3 * wu3)
                ou2_next = ou2 + duc * (s2 * wu2)
                ou1_next = ou1 + duc * (s1 * wu1)
                ou0_new = duc * (1.0 + wu0)

                gp3 = gp2
                gp2 = gp1
                gp1 = g0
                up3 = up2
                up2 = up1
                up1 = u0
            else:
                og3_done = og3
                og2_next = og2
                og1_next = og1
                og0_new = tl.zeros([BLOCK_I], dtype=tl.float32)

                ou3_done = ou3
                ou2_next = ou2
                ou1_next = ou1
                ou0_new = tl.zeros([BLOCK_I], dtype=tl.float32)

            if k >= 3:
                m_out = m - 3
                if m_out < N:
                    tl.store(DG_ptr + m_out * I64 + i64, og3_done.to(DG_ptr.dtype.element_ty), mask=i_mask)
                    tl.store(DU_ptr + m_out * I64 + i64, ou3_done.to(DU_ptr.dtype.element_ty), mask=i_mask)

            og3 = og2_next
            og2 = og1_next
            og1 = og0_new
            ou3 = ou2_next
            ou2 = ou1_next
            ou1 = ou0_new

        base = pid_n.to(tl.int64) * (4 * I64) + i64
        tl.store(DWG_PART_ptr + base + 0 * I64, dwg0, mask=i_mask)
        tl.store(DWG_PART_ptr + base + 1 * I64, dwg1, mask=i_mask)
        tl.store(DWG_PART_ptr + base + 2 * I64, dwg2, mask=i_mask)
        tl.store(DWG_PART_ptr + base + 3 * I64, dwg3, mask=i_mask)
        tl.store(DWU_PART_ptr + base + 0 * I64, dwu0, mask=i_mask)
        tl.store(DWU_PART_ptr + base + 1 * I64, dwu1, mask=i_mask)
        tl.store(DWU_PART_ptr + base + 2 * I64, dwu2, mask=i_mask)
        tl.store(DWU_PART_ptr + base + 3 * I64, dwu3, mask=i_mask)


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _prep_rowmajor(x: torch.Tensor) -> torch.Tensor:
    return x if x.stride(1) == 1 else x.contiguous()


def canond_swiglu_ref(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Exact pure-functional FP32 reference for CPU/testing."""
    gf = g_raw.float()
    uf = u_raw.float()
    wg = w_g.float().reshape(4, -1)
    wu = w_u.float().reshape(4, -1)
    N = gf.shape[0]
    pos = torch.arange(N, device=gf.device, dtype=doc_start.dtype)

    gc = gf * (1.0 + wg[0])
    uc = uf * (1.0 + wu[0])
    for r in (1, 2, 3):
        if r >= N:
            break
        valid = ((pos[r:] - r) >= doc_start[r:]).to(torch.float32).unsqueeze(-1)
        gc = gc + F.pad(gf[:-r] * valid, (0, 0, r, 0)) * wg[r]
        uc = uc + F.pad(uf[:-r] * valid, (0, 0, r, 0)) * wu[r]

    sg = torch.tanh(gc / gate_cap) * gate_cap
    su = torch.tanh(uc / up_cap) * up_cap
    return (sg * torch.sigmoid(gc) * su).to(g_raw.dtype).contiguous()


@torch.library.custom_op("nanotb_inkling::canond_swiglu_fwd", mutates_args=())
def _canond_swiglu_fwd_op(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N, I = g_raw.shape
    act = torch.empty((N, I), dtype=g_raw.dtype, device=g_raw.device)
    if N == 0 or I == 0:
        return act
    if not _use_triton(g_raw):
        return canond_swiglu_ref(g_raw, u_raw, w_g, w_u, doc_start, gate_cap, up_cap).contiguous()
    g_c = _prep_rowmajor(g_raw)
    u_c = _prep_rowmajor(u_raw)
    wg_c = w_g.reshape(4, -1).to(torch.float32).contiguous()
    wu_c = w_u.reshape(4, -1).to(torch.float32).contiguous()
    ds_c = doc_start if (doc_start.dtype == torch.int32 and doc_start.is_contiguous()) else doc_start.to(torch.int32).contiguous()
    CHUNK_N = 128
    BLOCK_I = 64
    grid = (triton.cdiv(N, CHUNK_N), triton.cdiv(I, BLOCK_I))
    _canond_swiglu_fwd_kernel[grid](
        g_c, u_c, wg_c, wu_c, ds_c, act,
        g_c.stride(0), u_c.stride(0),
        N, I,
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        CHUNK_N=CHUNK_N,
        BLOCK_I=BLOCK_I,
        num_warps=4,
    )
    return act


@_canond_swiglu_fwd_op.register_fake
def _canond_swiglu_fwd_fake(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return torch.empty((g_raw.shape[0], g_raw.shape[1]), dtype=g_raw.dtype, device=g_raw.device)


@torch.library.custom_op("nanotb_inkling::canond_swiglu_bwd", mutates_args=())
def _canond_swiglu_bwd_op(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    d_act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, I = g_raw.shape
    dg = torch.empty((N, I), dtype=g_raw.dtype, device=g_raw.device)
    du = torch.empty((N, I), dtype=u_raw.dtype, device=u_raw.device)
    if N == 0 or I == 0:
        return dg, du, torch.zeros_like(w_g).contiguous(), torch.zeros_like(w_u).contiguous()
    if not _use_triton(g_raw):
        with torch.enable_grad():
            g_tmp = g_raw.detach().clone().requires_grad_(True)
            u_tmp = u_raw.detach().clone().requires_grad_(True)
            wg_tmp = w_g.detach().clone().requires_grad_(True)
            wu_tmp = w_u.detach().clone().requires_grad_(True)
            y_tmp = canond_swiglu_ref(g_tmp, u_tmp, wg_tmp, wu_tmp, doc_start, gate_cap, up_cap)
            dg_r, du_r, dwg_r, dwu_r = torch.autograd.grad(
                y_tmp, (g_tmp, u_tmp, wg_tmp, wu_tmp), d_act, allow_unused=False
            )
        return dg_r.contiguous(), du_r.contiguous(), dwg_r.contiguous(), dwu_r.contiguous()
    g_c = _prep_rowmajor(g_raw)
    u_c = _prep_rowmajor(u_raw)
    da_c = _prep_rowmajor(d_act)
    wg_c = w_g.reshape(4, -1).to(torch.float32).contiguous()
    wu_c = w_u.reshape(4, -1).to(torch.float32).contiguous()
    ds_c = doc_start if (doc_start.dtype == torch.int32 and doc_start.is_contiguous()) else doc_start.to(torch.int32).contiguous()
    CHUNK_N = 128
    BLOCK_I = 64
    gn = triton.cdiv(N, CHUNK_N)
    dwg_part = torch.empty((gn, 4, I), dtype=torch.float32, device=g_c.device)
    dwu_part = torch.empty((gn, 4, I), dtype=torch.float32, device=g_c.device)
    grid = (gn, triton.cdiv(I, BLOCK_I))
    _canond_swiglu_bwd_kernel[grid](
        g_c, u_c, wg_c, wu_c, ds_c, da_c,
        dg, du, dwg_part, dwu_part,
        g_c.stride(0), u_c.stride(0), da_c.stride(0),
        N, I,
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        CHUNK_N=CHUNK_N,
        BLOCK_I=BLOCK_I,
        num_warps=4,
    )
    dwg = dwg_part.sum(dim=0).reshape_as(w_g).to(w_g.dtype).contiguous()
    dwu = dwu_part.sum(dim=0).reshape_as(w_u).to(w_u.dtype).contiguous()
    return dg, du, dwg, dwu


@_canond_swiglu_bwd_op.register_fake
def _canond_swiglu_bwd_fake(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    d_act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty((g_raw.shape[0], g_raw.shape[1]), dtype=g_raw.dtype, device=g_raw.device),
        torch.empty((u_raw.shape[0], u_raw.shape[1]), dtype=u_raw.dtype, device=u_raw.device),
        torch.empty(w_g.shape, dtype=w_g.dtype, device=w_g.device),
        torch.empty(w_u.shape, dtype=w_u.dtype, device=w_u.device),
    )


def _setup_ctx(ctx, inputs, output):
    g_raw, u_raw, w_g, w_u, doc_start, gate_cap, up_cap = inputs
    ctx.save_for_backward(g_raw, u_raw, w_g, w_u, doc_start)
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)


def _backward(ctx, d_act):
    g_raw, u_raw, w_g, w_u, doc_start = ctx.saved_tensors
    dg, du, dwg, dwu = _canond_swiglu_bwd_op(
        g_raw, u_raw, w_g, w_u, doc_start, d_act, ctx.gate_cap, ctx.up_cap
    )
    return dg, du, dwg, dwu, None, None, None


_canond_swiglu_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


def canond_swiglu(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Drop-in fused Canon-D + Softcap-SwiGLU (CUDA SM90 Triton, exact FP32 ref on CPU)."""
    if _use_triton(g_raw):
        return _canond_swiglu_fwd_op(g_raw, u_raw, w_g, w_u, doc_start, float(gate_cap), float(up_cap))
    return canond_swiglu_ref(g_raw, u_raw, w_g, w_u, doc_start, float(gate_cap), float(up_cap))
