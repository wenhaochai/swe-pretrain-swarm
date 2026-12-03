"""Fused Zero-Copy, Zero-Extra-VRAM Hopper SM90 Triton Canon-D + Softcap-SwiGLU Kernel.

Adapted from `sr-10/exp09` (`223161b8`) & `sr-66@659590a9`, sanitized for `KERNELS.md` / `RECENT_FAILURES.md` Rule N5:
- Zero `torch.empty_like` / `torch.zeros_like` in `@custom_op` or `@register_fake` (contiguous `torch.empty`/`torch.zeros` only).
- `self_check` wrapped in `with torch.inference_mode(False), torch.enable_grad():`.
- Operates directly on packed `gu_raw` (`[N, 2*I]` from `F.linear(h_bf16, cat([wg, wu]))`) and `3D` `gu_sconv_w` (`(4, 1, 2*I)`, keeping `p.ndim == 3` so `ShardedInklingMuonH` routes `mlp_gu_sconv` to `canon_d_params` AdamW `3x` LR instead of `norm_preserving` NorMuon!):
    g_c[n, i] = gu_raw[n, i]     * (1 + w[0, i])     + sum_{r=1..3} w[r, i]     * gu_raw[n - r, i]     * 1[n - r >= doc_start[n]]
    u_c[n, i] = gu_raw[n, I + i] * (1 + w[0, I + i]) + sum_{r=1..3} w[r, I + i] * gu_raw[n - r, I + i] * 1[n - r >= doc_start[n]]
    act[n, i] = softcap(g_c[n, i], gate_cap) * sigmoid(g_c[n, i]) * softcap(u_c[n, i], up_cap)
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
    _triton_jit = triton.jit
except Exception:
    triton = None

    class _TLStub:
        constexpr = int

    tl = _TLStub()
    _HAS_TRITON = False
    _triton_jit = lambda fn: fn


def _is_interpret() -> bool:
    if not _HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    return bool(rt and getattr(rt, "interpret", False))


@_triton_jit
def _tanh_f32(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@_triton_jit
def _canond_swiglu_packed_fwd_kernel(
    GU_ptr, W_ptr, DS_ptr, ACT_ptr,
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
    I2 = 2 * I64

    wg0 = tl.load(W_ptr + 0 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wg1 = tl.load(W_ptr + 1 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wg2 = tl.load(W_ptr + 2 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wg3 = tl.load(W_ptr + 3 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu0 = tl.load(W_ptr + 0 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu1 = tl.load(W_ptr + 1 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu2 = tl.load(W_ptr + 2 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu3 = tl.load(W_ptr + 3 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)

    inv_gc = 1.0 / GATE_CAP
    inv_uc = 1.0 / UP_CAP

    gp3 = tl.load(GU_ptr + (n0 - 3) * I2 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
    gp2 = tl.load(GU_ptr + (n0 - 2) * I2 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
    gp1 = tl.load(GU_ptr + (n0 - 1) * I2 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)
    up3 = tl.load(GU_ptr + (n0 - 3) * I2 + I64 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
    up2 = tl.load(GU_ptr + (n0 - 2) * I2 + I64 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
    up1 = tl.load(GU_ptr + (n0 - 1) * I2 + I64 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

    for k in range(CHUNK_N):
        m = n0 + k
        if m < N:
            ds = tl.load(DS_ptr + m)
            g0 = tl.load(GU_ptr + m * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
            u0 = tl.load(GU_ptr + m * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)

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


@_triton_jit
def _canond_swiglu_packed_bwd_kernel(
    GU_ptr, W_ptr, DS_ptr, DA_ptr,
    DGU_ptr, DW_PART_ptr,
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
    I2 = 2 * I64

    wg0 = tl.load(W_ptr + 0 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wg1 = tl.load(W_ptr + 1 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wg2 = tl.load(W_ptr + 2 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wg3 = tl.load(W_ptr + 3 * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu0 = tl.load(W_ptr + 0 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu1 = tl.load(W_ptr + 1 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu2 = tl.load(W_ptr + 2 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
    wu3 = tl.load(W_ptr + 3 * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)

    inv_gc = 1.0 / GATE_CAP
    inv_uc = 1.0 / UP_CAP

    gp3 = tl.load(GU_ptr + (n0 - 3) * I2 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
    gp2 = tl.load(GU_ptr + (n0 - 2) * I2 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
    gp1 = tl.load(GU_ptr + (n0 - 1) * I2 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)
    up3 = tl.load(GU_ptr + (n0 - 3) * I2 + I64 + i64, mask=i_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
    up2 = tl.load(GU_ptr + (n0 - 2) * I2 + I64 + i64, mask=i_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
    up1 = tl.load(GU_ptr + (n0 - 1) * I2 + I64 + i64, mask=i_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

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
            ds = tl.load(DS_ptr + m)
            g0 = tl.load(GU_ptr + m * I2 + i64, mask=i_mask, other=0.0).to(tl.float32)
            u0 = tl.load(GU_ptr + m * I2 + I64 + i64, mask=i_mask, other=0.0).to(tl.float32)
            da = tl.load(DA_ptr + m * I64 + i64, mask=i_mask, other=0.0).to(tl.float32)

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
                tl.store(DGU_ptr + m_out * I2 + i64, og3_done.to(DGU_ptr.dtype.element_ty), mask=i_mask)
                tl.store(DGU_ptr + m_out * I2 + I64 + i64, ou3_done.to(DGU_ptr.dtype.element_ty), mask=i_mask)

        og3 = og2_next
        og2 = og1_next
        og1 = og0_new
        ou3 = ou2_next
        ou2 = ou1_next
        ou1 = ou0_new

    base = pid_n.to(tl.int64) * (4 * I2)
    tl.store(DW_PART_ptr + base + 0 * I2 + i64, dwg0, mask=i_mask)
    tl.store(DW_PART_ptr + base + 1 * I2 + i64, dwg1, mask=i_mask)
    tl.store(DW_PART_ptr + base + 2 * I2 + i64, dwg2, mask=i_mask)
    tl.store(DW_PART_ptr + base + 3 * I2 + i64, dwg3, mask=i_mask)
    tl.store(DW_PART_ptr + base + 0 * I2 + I64 + i64, dwu0, mask=i_mask)
    tl.store(DW_PART_ptr + base + 1 * I2 + I64 + i64, dwu1, mask=i_mask)
    tl.store(DW_PART_ptr + base + 2 * I2 + I64 + i64, dwu2, mask=i_mask)
    tl.store(DW_PART_ptr + base + 3 * I2 + I64 + i64, dwu3, mask=i_mask)


def canond_swiglu_packed_ref(
    gu_raw: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Exact pure-functional FP32 reference for CPU/testing."""
    N, I2 = gu_raw.shape
    I = I2 // 2
    if N == 0 or I == 0:
        return torch.empty((N, I), dtype=gu_raw.dtype, device=gu_raw.device)
    guf = gu_raw.float()
    wf = gu_sconv_w.float().reshape(4, -1)
    pos = torch.arange(N, device=guf.device, dtype=doc_start.dtype)
    y = guf * (1.0 + wf[0])
    for r in (1, 2, 3):
        if r >= N:
            break
        valid = ((pos[r:] - r) >= doc_start[r:]).to(torch.float32).unsqueeze(-1)
        y = y + F.pad(guf[:-r] * valid, (0, 0, r, 0)) * wf[r]
    gc, uc = y.chunk(2, dim=-1)
    sg = torch.tanh(gc / gate_cap) * gate_cap
    su = torch.tanh(uc / up_cap) * up_cap
    return (sg * torch.sigmoid(gc) * su).to(gu_raw.dtype)


@torch.library.custom_op("sr31::canond_swiglu_packed_fwd", mutates_args=())
def _canond_swiglu_packed_fwd_op(
    gu_raw: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    gu_c = gu_raw.contiguous()
    w_c = gu_sconv_w.reshape(4, -1).to(torch.float32).contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    N, I2 = gu_c.shape
    I = I2 // 2
    act = torch.empty((N, I), dtype=gu_c.dtype, device=gu_c.device)
    if N == 0 or I == 0:
        return act
    CHUNK_N = 32 if _is_interpret() else 128
    BLOCK_I = 64
    grid = (triton.cdiv(N, CHUNK_N), triton.cdiv(I, BLOCK_I))
    _canond_swiglu_packed_fwd_kernel[grid](
        gu_c, w_c, ds_c, act,
        N, I,
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        CHUNK_N=CHUNK_N,
        BLOCK_I=BLOCK_I,
        num_warps=4,
        num_stages=1,
    )
    return act


@_canond_swiglu_packed_fwd_op.register_fake
def _(gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap):
    N, I2 = gu_raw.shape
    return torch.empty((N, I2 // 2), dtype=gu_raw.dtype, device=gu_raw.device)


@torch.library.custom_op("sr31::canond_swiglu_packed_bwd", mutates_args=())
def _canond_swiglu_packed_bwd_op(
    gu_raw: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    d_act: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    gu_c = gu_raw.contiguous()
    w_c = gu_sconv_w.reshape(4, -1).to(torch.float32).contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    da_c = d_act.contiguous()
    N, I2 = gu_c.shape
    I = I2 // 2
    dgu = torch.empty((N, I2), dtype=gu_c.dtype, device=gu_c.device)
    if N == 0 or I == 0:
        return dgu, torch.zeros(gu_sconv_w.shape, dtype=gu_sconv_w.dtype, device=gu_sconv_w.device)
    CHUNK_N = 32 if _is_interpret() else 128
    BLOCK_I = 64
    gn = triton.cdiv(N, CHUNK_N)
    dw_part = torch.empty((gn, 4, I2), dtype=torch.float32, device=gu_c.device)
    grid = (gn, triton.cdiv(I, BLOCK_I))
    _canond_swiglu_packed_bwd_kernel[grid](
        gu_c, w_c, ds_c, da_c,
        dgu, dw_part,
        N, I,
        GATE_CAP=float(gate_cap),
        UP_CAP=float(up_cap),
        CHUNK_N=CHUNK_N,
        BLOCK_I=BLOCK_I,
        num_warps=4,
        num_stages=1,
    )
    dw = dw_part.sum(dim=0).reshape(gu_sconv_w.shape).to(gu_sconv_w.dtype).contiguous()
    return dgu, dw


@_canond_swiglu_packed_bwd_op.register_fake
def _(gu_raw, gu_sconv_w, doc_start, d_act, gate_cap, up_cap):
    return (
        torch.empty(gu_raw.shape, dtype=gu_raw.dtype, device=gu_raw.device),
        torch.empty(gu_sconv_w.shape, dtype=gu_sconv_w.dtype, device=gu_sconv_w.device),
    )


def _setup_ctx(ctx, inputs, output):
    gu_raw, gu_sconv_w, doc_start, gate_cap, up_cap = inputs
    ctx.save_for_backward(gu_raw, gu_sconv_w, doc_start)
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)


def _backward(ctx, d_act):
    gu_raw, gu_sconv_w, doc_start = ctx.saved_tensors
    dgu, dw = _canond_swiglu_packed_bwd_op(
        gu_raw, gu_sconv_w, doc_start, d_act, ctx.gate_cap, ctx.up_cap
    )
    return dgu, dw, None, None, None


_canond_swiglu_packed_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


_TRITON_OK = True


def self_check(device: torch.device | str) -> bool:
    """Collective-safe startup parity check for `sr31::canond_swiglu_packed_{fwd,bwd}` before `torch.compile`."""
    global _TRITON_OK
    dev = torch.device(device)
    local_ok = 1
    if _HAS_TRITON and (dev.type == "cuda" or _is_interpret()):
        try:
            with torch.inference_mode(False), torch.enable_grad():
                g = torch.Generator(device="cpu").manual_seed(20261203)
                N, I = 160 if _is_interpret() else 300, 128
                dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
                gu0 = torch.randn((N, 2 * I), generator=g, dtype=torch.float32).to(device=dev, dtype=dt)
                w0 = (0.15 * torch.randn((4, 1, 2 * I), generator=g, dtype=torch.float32)).to(device=dev)
                ds = torch.zeros(N, dtype=torch.int32, device=dev)
                ds[75:140] = 75
                ds[140:] = 140
                dy = torch.randn((N, I), generator=g, dtype=torch.float32).to(device=dev, dtype=dt)

                gu_t = gu0.detach().clone().requires_grad_(True)
                w_t = w0.detach().clone().requires_grad_(True)
                y_t = _canond_swiglu_packed_fwd_op(gu_t, w_t, ds, 4.0, 25.0)
                (y_t.float() * dy.float()).sum().backward()

                gu_r = gu0.detach().clone().requires_grad_(True)
                w_r = w0.detach().clone().requires_grad_(True)
                y_r = canond_swiglu_packed_ref(gu_r, w_r, ds, 4.0, 25.0)
                (y_r.float() * dy.float()).sum().backward()

                tol_act = 3.5e-2 if dt == torch.bfloat16 else 1e-4
                tol_dw = 8.0e-2 if dt == torch.bfloat16 else 1e-4
                err_y = float((y_t.float() - y_r.float()).abs().max().item())
                err_dgu = float((gu_t.grad.float() - gu_r.grad.float()).abs().max().item())
                err_dw = float((w_t.grad.float() - w_r.grad.float()).abs().max().item())
                if not (err_y <= tol_act and err_dgu <= tol_act and err_dw <= tol_dw):
                    local_ok = 0
        except Exception:
            local_ok = 0
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        flag = torch.tensor([local_ok], dtype=torch.int32, device=dev if dev.type == "cuda" else "cpu")
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        local_ok = int(flag.item())
    _TRITON_OK = bool(local_ok)
    return _TRITON_OK


def canond_swiglu_packed(
    gu_raw: torch.Tensor,
    gu_sconv_w: torch.Tensor,
    doc_start: torch.Tensor,
    gate_cap: float = 4.0,
    up_cap: float = 25.0,
) -> torch.Tensor:
    """Drop-in zero-copy packed Canon-D + Softcap-SwiGLU (CUDA SM90 Triton, exact FP32 ref fallback)."""
    if _HAS_TRITON and _TRITON_OK and (gu_raw.is_cuda or _is_interpret()):
        return _canond_swiglu_packed_fwd_op(gu_raw, gu_sconv_w, doc_start, float(gate_cap), float(up_cap))
    return canond_swiglu_packed_ref(gu_raw, gu_sconv_w, doc_start, float(gate_cap), float(up_cap))
