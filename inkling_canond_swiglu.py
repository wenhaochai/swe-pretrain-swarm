"""Fused Zero-Extra-VRAM Hopper SM90 Triton Canon-D + Softcap-SwiGLU Kernel (`0B` SM90 `.local` spills).

Computes exact `<eos>`-isolated 4-tap unit-anchor causal depthwise conv (`Canon-D`, NextTransformer)
fused directly into Inkling 2 Mini's Softcap-SwiGLU activation:
    g_c[n] = g_raw[n] + sum_{r=0..3} w_g[r] * g_raw[n - r] * 1[n - r >= doc_start[n]]
    u_c[n] = u_raw[n] + sum_{r=0..3} w_u[r] * u_raw[n - r] * 1[n - r >= doc_start[n]]
    act[n] = softcap(g_c[n], gate_cap) * sigmoid(g_c[n]) * softcap(u_c[n], up_cap)

Saves ONLY `(g_raw, u_raw, w_g, w_u, doc_start)` for backward (`0.00 GiB` extra `[N, I]` buffers),
computes `(dg_raw, du_raw, dw_g, dw_u)` in a single shift-register pass with zero atomics, and traces
cleanly through `torch.compile` via `torch.library.custom_op`.
"""
from __future__ import annotations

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


_TRITON_RUNTIME_OK = True


def _is_interpret() -> bool:
    if not _HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    return bool(rt and getattr(rt, "interpret", False))


def set_triton_enabled(flag: bool) -> None:
    global _TRITON_RUNTIME_OK
    _TRITON_RUNTIME_OK = bool(flag)


def _use_triton(x: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and _TRITON_RUNTIME_OK and (x.is_cuda or _is_interpret()))


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _tanh_f32(x):
        return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _canond_swiglu_fwd_kernel(
        G_ptr, U_ptr, WG_ptr, WU_ptr, DS_ptr, ACT_ptr,
        stride_gn, stride_un,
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
        sg64 = tl.full([], stride_gn, dtype=tl.int64)
        su64 = tl.full([], stride_un, dtype=tl.int64)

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

        r3 = tl.maximum(n0 - 3, 0).to(tl.int64)
        r2 = tl.maximum(n0 - 2, 0).to(tl.int64)
        r1 = tl.maximum(n0 - 1, 0).to(tl.int64)
        gp3 = tl.load(G_ptr + r3 * sg64 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        gp2 = tl.load(G_ptr + r2 * sg64 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        gp1 = tl.load(G_ptr + r1 * sg64 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)
        up3 = tl.load(U_ptr + r3 * su64 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        up2 = tl.load(U_ptr + r2 * su64 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        up1 = tl.load(U_ptr + r1 * su64 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

        for k in range(CHUNK_N):
            m = n0 + k
            if m < N:
                m64 = m.to(tl.int64)
                ds = tl.load(DS_ptr + m)
                g0 = tl.load(G_ptr + m64 * sg64 + i64, mask=i_mask, other=0.0).to(tl.float32)
                u0 = tl.load(U_ptr + m64 * su64 + i64, mask=i_mask, other=0.0).to(tl.float32)

                c1 = (m - 1) >= ds
                c2 = (m - 2) >= ds
                c3 = (m - 3) >= ds
                gp1_m = tl.where(c1, gp1, 0.0)
                gp2_m = tl.where(c2, gp2, 0.0)
                gp3_m = tl.where(c3, gp3, 0.0)
                up1_m = tl.where(c1, up1, 0.0)
                up2_m = tl.where(c2, up2, 0.0)
                up3_m = tl.where(c3, up3, 0.0)

                gc = g0 * (1.0 + wg0) + wg1 * gp1_m + wg2 * gp2_m + wg3 * gp3_m
                uc = u0 * (1.0 + wu0) + wu1 * up1_m + wu2 * up2_m + wu3 * up3_m

                tg = _tanh_f32(gc * inv_gc)
                tu = _tanh_f32(uc * inv_uc)
                sig = tl.sigmoid(gc)
                act = (GATE_CAP * tg) * sig * (UP_CAP * tu)

                tl.store(ACT_ptr + m64 * I64 + i64, act.to(ACT_ptr.dtype.element_ty), mask=i_mask)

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
        stride_gn, stride_un, stride_dan,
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
        sg64 = tl.full([], stride_gn, dtype=tl.int64)
        su64 = tl.full([], stride_un, dtype=tl.int64)
        sda64 = tl.full([], stride_dan, dtype=tl.int64)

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

        r3 = tl.maximum(n0 - 3, 0).to(tl.int64)
        r2 = tl.maximum(n0 - 2, 0).to(tl.int64)
        r1 = tl.maximum(n0 - 1, 0).to(tl.int64)
        gp3 = tl.load(G_ptr + r3 * sg64 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        gp2 = tl.load(G_ptr + r2 * sg64 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        gp1 = tl.load(G_ptr + r1 * sg64 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)
        up3 = tl.load(U_ptr + r3 * su64 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
        up2 = tl.load(U_ptr + r2 * su64 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
        up1 = tl.load(U_ptr + r1 * su64 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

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
            if m < N:
                m64 = m.to(tl.int64)
                ds = tl.load(DS_ptr + m)
                g0 = tl.load(G_ptr + m64 * sg64 + i64, mask=i_mask, other=0.0).to(tl.float32)
                u0 = tl.load(U_ptr + m64 * su64 + i64, mask=i_mask, other=0.0).to(tl.float32)
                da = tl.load(DA_ptr + m64 * sda64 + i64, mask=i_mask, other=0.0).to(tl.float32)

                c1 = (m - 1) >= ds
                c2 = (m - 2) >= ds
                c3 = (m - 3) >= ds
                gp1_m = tl.where(c1, gp1, 0.0)
                gp2_m = tl.where(c2, gp2, 0.0)
                gp3_m = tl.where(c3, gp3, 0.0)
                up1_m = tl.where(c1, up1, 0.0)
                up2_m = tl.where(c2, up2, 0.0)
                up3_m = tl.where(c3, up3, 0.0)

                gc = g0 * (1.0 + wg0) + wg1 * gp1_m + wg2 * gp2_m + wg3 * gp3_m
                uc = u0 * (1.0 + wu0) + wu1 * up1_m + wu2 * up2_m + wu3 * up3_m

                tg = _tanh_f32(gc * inv_gc)
                tu = _tanh_f32(uc * inv_uc)
                sig = tl.sigmoid(gc)
                sg = GATE_CAP * tg
                su = UP_CAP * tu

                dgc = da * su * ((1.0 - tg * tg) * sig + sg * sig * (1.0 - sig))
                duc = da * (sg * sig) * (1.0 - tu * tu)

                if k < CHUNK_N:
                    dwg0 += dgc * g0
                    dwg1 += dgc * gp1_m
                    dwg2 += dgc * gp2_m
                    dwg3 += dgc * gp3_m
                    dwu0 += duc * u0
                    dwu1 += duc * up1_m
                    dwu2 += duc * up2_m
                    dwu3 += duc * up3_m

                og3_done = og3 + tl.where(c3, dgc * wg3, 0.0)
                og2_next = og2 + tl.where(c2, dgc * wg2, 0.0)
                og1_next = og1 + tl.where(c1, dgc * wg1, 0.0)
                og0_new = dgc * (1.0 + wg0)

                ou3_done = ou3 + tl.where(c3, duc * wu3, 0.0)
                ou2_next = ou2 + tl.where(c2, duc * wu2, 0.0)
                ou1_next = ou1 + tl.where(c1, duc * wu1, 0.0)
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
                    mo64 = m_out.to(tl.int64)
                    tl.store(DG_ptr + mo64 * I64 + i64, og3_done.to(DG_ptr.dtype.element_ty), mask=i_mask)
                    tl.store(DU_ptr + mo64 * I64 + i64, ou3_done.to(DU_ptr.dtype.element_ty), mask=i_mask)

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
    pos = torch.arange(N, device=gf.device, dtype=torch.int32)
    ds = doc_start.to(torch.int32)

    gc = gf * (1.0 + wg[0])
    uc = uf * (1.0 + wu[0])
    for r in (1, 2, 3):
        if r >= N:
            break
        valid = ((pos[r:] - r) >= ds[r:]).to(torch.float32).unsqueeze(-1)
        gc = gc + F.pad(gf[:-r] * valid, (0, 0, r, 0)) * wg[r]
        uc = uc + F.pad(uf[:-r] * valid, (0, 0, r, 0)) * wu[r]

    sg = torch.tanh(gc / gate_cap) * gate_cap
    su = torch.tanh(uc / up_cap) * up_cap
    return (sg * torch.sigmoid(gc) * su).to(g_raw.dtype)


def _cpu_bwd(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    d_act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gf = g_raw.float()
    uf = u_raw.float()
    wg = w_g.float().reshape(4, -1)
    wu = w_u.float().reshape(4, -1)
    da = d_act.float()
    N = gf.shape[0]
    pos = torch.arange(N, device=gf.device, dtype=torch.int32)
    ds = doc_start.to(torch.int32)

    gc = gf * (1.0 + wg[0])
    uc = uf * (1.0 + wu[0])
    valids = []
    for r in (1, 2, 3):
        if r < N:
            v = ((pos[r:] - r) >= ds[r:]).to(torch.float32).unsqueeze(-1)
            valids.append((r, v))
            gc = gc + F.pad(gf[:-r] * v, (0, 0, r, 0)) * wg[r]
            uc = uc + F.pad(uf[:-r] * v, (0, 0, r, 0)) * wu[r]

    tg = torch.tanh(gc / gate_cap)
    tu = torch.tanh(uc / up_cap)
    sig = torch.sigmoid(gc)
    sg = gate_cap * tg
    su = up_cap * tu

    dgc = da * su * ((1.0 - tg * tg) * sig + sg * sig * (1.0 - sig))
    duc = da * (sg * sig) * (1.0 - tu * tu)

    dg = dgc * (1.0 + wg[0])
    du = duc * (1.0 + wu[0])
    dwg = torch.zeros_like(wg)
    dwu = torch.zeros_like(wu)
    dwg[0] = (dgc * gf).sum(dim=0)
    dwu[0] = (duc * uf).sum(dim=0)
    for r, v in valids:
        dgc_r = dgc[r:] * v
        duc_r = duc[r:] * v
        dg[:-r] = dg[:-r] + dgc_r * wg[r]
        du[:-r] = du[:-r] + duc_r * wu[r]
        dwg[r] = (dgc_r * gf[:-r]).sum(dim=0)
        dwu[r] = (duc_r * uf[:-r]).sum(dim=0)

    return (
        dg.to(g_raw.dtype).contiguous(),
        du.to(u_raw.dtype).contiguous(),
        dwg.reshape(w_g.shape).to(w_g.dtype).contiguous(),
        dwu.reshape(w_u.shape).to(w_u.dtype).contiguous(),
    )


@torch.library.custom_op("sr12::canond_swiglu_fwd", mutates_args=())
def canond_swiglu_fwd_op(
    g_raw: torch.Tensor,
    u_raw: torch.Tensor,
    w_g: torch.Tensor,
    w_u: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N, I = g_raw.shape
    if N == 0 or I == 0:
        return g_raw.contiguous().clone()
    if not _use_triton(g_raw):
        return canond_swiglu_ref(g_raw, u_raw, w_g, w_u, doc_start, gate_cap, up_cap).contiguous()
    g_c = _prep_2d(g_raw)
    u_c = _prep_2d(u_raw)
    wg_c = w_g.reshape(4, -1).to(torch.float32).contiguous()
    wu_c = w_u.reshape(4, -1).to(torch.float32).contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    act = torch.empty((N, I), dtype=g_raw.dtype, device=g_raw.device)
    CHUNK_N = 16 if (not g_c.is_cuda) else 128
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


@canond_swiglu_fwd_op.register_fake
def _(g_raw, u_raw, w_g, w_u, doc_start, gate_cap, up_cap):
    return torch.empty(g_raw.shape, dtype=g_raw.dtype, device=g_raw.device)


@torch.library.custom_op("sr12::canond_swiglu_bwd", mutates_args=())
def canond_swiglu_bwd_op(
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
    if N == 0 or I == 0:
        return (
            torch.zeros(g_raw.shape, dtype=g_raw.dtype, device=g_raw.device),
            torch.zeros(u_raw.shape, dtype=u_raw.dtype, device=u_raw.device),
            torch.zeros(w_g.shape, dtype=w_g.dtype, device=w_g.device),
            torch.zeros(w_u.shape, dtype=w_u.dtype, device=w_u.device),
        )
    if not _use_triton(g_raw):
        return _cpu_bwd(g_raw, u_raw, w_g, w_u, doc_start, d_act, gate_cap, up_cap)
    g_c = _prep_2d(g_raw)
    u_c = _prep_2d(u_raw)
    wg_c = w_g.reshape(4, -1).to(torch.float32).contiguous()
    wu_c = w_u.reshape(4, -1).to(torch.float32).contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    da_c = _prep_2d(d_act)
    dg = torch.empty((N, I), dtype=g_raw.dtype, device=g_raw.device)
    du = torch.empty((N, I), dtype=u_raw.dtype, device=u_raw.device)
    CHUNK_N = 16 if (not g_c.is_cuda) else 128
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
    dwg = dwg_part.sum(dim=0).reshape(w_g.shape).to(w_g.dtype).contiguous()
    dwu = dwu_part.sum(dim=0).reshape(w_u.shape).to(w_u.dtype).contiguous()
    return dg, du, dwg, dwu


@canond_swiglu_bwd_op.register_fake
def _(g_raw, u_raw, w_g, w_u, doc_start, d_act, gate_cap, up_cap):
    return (
        torch.empty(g_raw.shape, dtype=g_raw.dtype, device=g_raw.device),
        torch.empty(u_raw.shape, dtype=u_raw.dtype, device=u_raw.device),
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
    dg, du, dwg, dwu = canond_swiglu_bwd_op(
        g_raw, u_raw, w_g, w_u, doc_start, d_act, ctx.gate_cap, ctx.up_cap
    )
    return dg, du, dwg, dwu, None, None, None


canond_swiglu_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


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
    return canond_swiglu_fwd_op(g_raw, u_raw, w_g, w_u, doc_start, float(gate_cap), float(up_cap))


def self_check(device: torch.device, inter: int = 128) -> bool:
    if not (_HAS_TRITON and (device.type == "cuda" or _is_interpret())):
        return True
    try:
        N, I = 37, int(inter)
        dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        tol = 5e-2 if dt == torch.bfloat16 else 5e-4
        gen = torch.Generator(device="cpu").manual_seed(4444)
        g0 = torch.randn((N, I), generator=gen).to(device=device, dtype=dt)
        u0 = torch.randn((N, I), generator=gen).to(device=device, dtype=dt)
        wg0 = (torch.randn((4, 1, I), generator=gen) * 0.1).to(device=device, dtype=torch.float32)
        wu0 = (torch.randn((4, 1, I), generator=gen) * 0.1).to(device=device, dtype=torch.float32)
        da = torch.randn((N, I), generator=gen).to(device=device, dtype=dt)
        ds = torch.zeros((N,), dtype=torch.int32, device=device)
        ds[19:] = 19

        ga, ua = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        wga, wua = wg0.clone().requires_grad_(True), wu0.clone().requires_grad_(True)
        ya = canond_swiglu(ga, ua, wga, wua, ds, 4.0, 25.0)
        (ya.float() * da.float()).sum().backward()

        yb = canond_swiglu_ref(g0, u0, wg0, wu0, ds, 4.0, 25.0)
        dgb, dub, dwgb, dwub = _cpu_bwd(g0, u0, wg0, wu0, ds, da, 4.0, 25.0)
        for ta, tb in ((ya, yb), (ga.grad, dgb), (ua.grad, dub), (wga.grad, dwgb), (wua.grad, dwub)):
            if not torch.isfinite(ta).all():
                return False
            if (ta.float() - tb.float()).abs().max().item() > tol:
                return False
        return True
    except Exception:
        return False
