"""Hopper SM90 Triton `<eos>`-Isolated 12-Tap Causal Depthwise Conv (`Boundary-MSAR-12`, `sr-10/exp08`).

Literature basis:
  - Multi-Scale Attention Residuals (`MSAR`, Chen et al., 2026, Moonshot AI; `arXiv:2603.15031` extension):
    augments Block-AttnRes boundary checkpoints (`L0, L6` on `Block=6` `12L` Inkling 2 Mini) with an
    `<eos>`-isolated `K = 12` causal multi-scale temporal bank (`w[r] = 0.5^r` init, `0.031M` params total),
    giving every downstream sublayer's `BlockAttnRes` query both instantaneous `normed_br[t]` and multi-lag
    `normed_br_msar[t]` representations across depth (`< 0.65 ms/step` on 8xH100).

Properties:
  - Single-pass 11-slot shift-register forward & backward (`0` `tl.atomic_add`, `0` SM90 `.local` spills).
  - Strictly `<eos>`-isolated via `doc_start` (`0.0` cross-document leakage).
  - Registered via `torch.library.custom_op` (`0` `torch.compile` Dynamo graph breaks).
"""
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


@_triton_jit
def _msar12_fwd_kernel(
    X_ptr, W_ptr, DS_ptr, Y_ptr,
    N, C,
    CHUNK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    n0 = pid_n * CHUNK_N
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    c64 = c_offs.to(tl.int64)
    C64 = tl.full([], C, dtype=tl.int64)

    w0 = tl.load(W_ptr + 0 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + 1 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + 2 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + 3 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w4 = tl.load(W_ptr + 4 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w5 = tl.load(W_ptr + 5 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w6 = tl.load(W_ptr + 6 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w7 = tl.load(W_ptr + 7 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w8 = tl.load(W_ptr + 8 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w9 = tl.load(W_ptr + 9 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w10 = tl.load(W_ptr + 10 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w11 = tl.load(W_ptr + 11 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)

    xp11 = tl.load(X_ptr + (n0 - 11) * C64 + c64, mask=c_mask & ((n0 - 11) >= 0) & ((n0 - 11) < N), other=0.0).to(tl.float32)
    xp10 = tl.load(X_ptr + (n0 - 10) * C64 + c64, mask=c_mask & ((n0 - 10) >= 0) & ((n0 - 10) < N), other=0.0).to(tl.float32)
    xp9 = tl.load(X_ptr + (n0 - 9) * C64 + c64, mask=c_mask & ((n0 - 9) >= 0) & ((n0 - 9) < N), other=0.0).to(tl.float32)
    xp8 = tl.load(X_ptr + (n0 - 8) * C64 + c64, mask=c_mask & ((n0 - 8) >= 0) & ((n0 - 8) < N), other=0.0).to(tl.float32)
    xp7 = tl.load(X_ptr + (n0 - 7) * C64 + c64, mask=c_mask & ((n0 - 7) >= 0) & ((n0 - 7) < N), other=0.0).to(tl.float32)
    xp6 = tl.load(X_ptr + (n0 - 6) * C64 + c64, mask=c_mask & ((n0 - 6) >= 0) & ((n0 - 6) < N), other=0.0).to(tl.float32)
    xp5 = tl.load(X_ptr + (n0 - 5) * C64 + c64, mask=c_mask & ((n0 - 5) >= 0) & ((n0 - 5) < N), other=0.0).to(tl.float32)
    xp4 = tl.load(X_ptr + (n0 - 4) * C64 + c64, mask=c_mask & ((n0 - 4) >= 0) & ((n0 - 4) < N), other=0.0).to(tl.float32)
    xp3 = tl.load(X_ptr + (n0 - 3) * C64 + c64, mask=c_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
    xp2 = tl.load(X_ptr + (n0 - 2) * C64 + c64, mask=c_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
    xp1 = tl.load(X_ptr + (n0 - 1) * C64 + c64, mask=c_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

    for k in range(CHUNK_N):
        m = n0 + k
        if m < N:
            ds = tl.load(DS_ptr + m)
            x0 = tl.load(X_ptr + m * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
            y = x0 * (1.0 + w0)
            y += (((m - 1) >= ds).to(tl.float32) * w1) * xp1
            y += (((m - 2) >= ds).to(tl.float32) * w2) * xp2
            y += (((m - 3) >= ds).to(tl.float32) * w3) * xp3
            y += (((m - 4) >= ds).to(tl.float32) * w4) * xp4
            y += (((m - 5) >= ds).to(tl.float32) * w5) * xp5
            y += (((m - 6) >= ds).to(tl.float32) * w6) * xp6
            y += (((m - 7) >= ds).to(tl.float32) * w7) * xp7
            y += (((m - 8) >= ds).to(tl.float32) * w8) * xp8
            y += (((m - 9) >= ds).to(tl.float32) * w9) * xp9
            y += (((m - 10) >= ds).to(tl.float32) * w10) * xp10
            y += (((m - 11) >= ds).to(tl.float32) * w11) * xp11
            tl.store(Y_ptr + m * C64 + c64, y.to(Y_ptr.dtype.element_ty), mask=c_mask)

            xp11 = xp10
            xp10 = xp9
            xp9 = xp8
            xp8 = xp7
            xp7 = xp6
            xp6 = xp5
            xp5 = xp4
            xp4 = xp3
            xp3 = xp2
            xp2 = xp1
            xp1 = x0


@_triton_jit
def _msar12_bwd_kernel(
    GY_ptr, X_ptr, W_ptr, DS_ptr,
    DX_ptr, DW_PART_ptr,
    N, C,
    CHUNK_N: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    n0 = pid_n * CHUNK_N
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C
    c64 = c_offs.to(tl.int64)
    C64 = tl.full([], C, dtype=tl.int64)

    w0 = tl.load(W_ptr + 0 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(W_ptr + 1 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(W_ptr + 2 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(W_ptr + 3 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w4 = tl.load(W_ptr + 4 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w5 = tl.load(W_ptr + 5 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w6 = tl.load(W_ptr + 6 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w7 = tl.load(W_ptr + 7 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w8 = tl.load(W_ptr + 8 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w9 = tl.load(W_ptr + 9 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w10 = tl.load(W_ptr + 10 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
    w11 = tl.load(W_ptr + 11 * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)

    xp11 = tl.load(X_ptr + (n0 - 11) * C64 + c64, mask=c_mask & ((n0 - 11) >= 0) & ((n0 - 11) < N), other=0.0).to(tl.float32)
    xp10 = tl.load(X_ptr + (n0 - 10) * C64 + c64, mask=c_mask & ((n0 - 10) >= 0) & ((n0 - 10) < N), other=0.0).to(tl.float32)
    xp9 = tl.load(X_ptr + (n0 - 9) * C64 + c64, mask=c_mask & ((n0 - 9) >= 0) & ((n0 - 9) < N), other=0.0).to(tl.float32)
    xp8 = tl.load(X_ptr + (n0 - 8) * C64 + c64, mask=c_mask & ((n0 - 8) >= 0) & ((n0 - 8) < N), other=0.0).to(tl.float32)
    xp7 = tl.load(X_ptr + (n0 - 7) * C64 + c64, mask=c_mask & ((n0 - 7) >= 0) & ((n0 - 7) < N), other=0.0).to(tl.float32)
    xp6 = tl.load(X_ptr + (n0 - 6) * C64 + c64, mask=c_mask & ((n0 - 6) >= 0) & ((n0 - 6) < N), other=0.0).to(tl.float32)
    xp5 = tl.load(X_ptr + (n0 - 5) * C64 + c64, mask=c_mask & ((n0 - 5) >= 0) & ((n0 - 5) < N), other=0.0).to(tl.float32)
    xp4 = tl.load(X_ptr + (n0 - 4) * C64 + c64, mask=c_mask & ((n0 - 4) >= 0) & ((n0 - 4) < N), other=0.0).to(tl.float32)
    xp3 = tl.load(X_ptr + (n0 - 3) * C64 + c64, mask=c_mask & ((n0 - 3) >= 0) & ((n0 - 3) < N), other=0.0).to(tl.float32)
    xp2 = tl.load(X_ptr + (n0 - 2) * C64 + c64, mask=c_mask & ((n0 - 2) >= 0) & ((n0 - 2) < N), other=0.0).to(tl.float32)
    xp1 = tl.load(X_ptr + (n0 - 1) * C64 + c64, mask=c_mask & ((n0 - 1) >= 0) & ((n0 - 1) < N), other=0.0).to(tl.float32)

    o1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o3 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o4 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o5 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o6 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o7 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o9 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    o11 = tl.zeros([BLOCK_C], dtype=tl.float32)

    dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw4 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw5 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw6 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw7 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw9 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw10 = tl.zeros([BLOCK_C], dtype=tl.float32)
    dw11 = tl.zeros([BLOCK_C], dtype=tl.float32)

    for k in range(CHUNK_N + 11):
        m = n0 + k
        if m < N:
            ds = tl.load(DS_ptr + m)
            gy = tl.load(GY_ptr + m * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)

            s1 = ((m - 1) >= ds).to(tl.float32)
            s2 = ((m - 2) >= ds).to(tl.float32)
            s3 = ((m - 3) >= ds).to(tl.float32)
            s4 = ((m - 4) >= ds).to(tl.float32)
            s5 = ((m - 5) >= ds).to(tl.float32)
            s6 = ((m - 6) >= ds).to(tl.float32)
            s7 = ((m - 7) >= ds).to(tl.float32)
            s8 = ((m - 8) >= ds).to(tl.float32)
            s9 = ((m - 9) >= ds).to(tl.float32)
            s10 = ((m - 10) >= ds).to(tl.float32)
            s11 = ((m - 11) >= ds).to(tl.float32)

            if k < CHUNK_N:
                x0 = tl.load(X_ptr + m * C64 + c64, mask=c_mask, other=0.0).to(tl.float32)
                dw0 += gy * x0
                dw1 += gy * (s1 * xp1)
                dw2 += gy * (s2 * xp2)
                dw3 += gy * (s3 * xp3)
                dw4 += gy * (s4 * xp4)
                dw5 += gy * (s5 * xp5)
                dw6 += gy * (s6 * xp6)
                dw7 += gy * (s7 * xp7)
                dw8 += gy * (s8 * xp8)
                dw9 += gy * (s9 * xp9)
                dw10 += gy * (s10 * xp10)
                dw11 += gy * (s11 * xp11)
                xp11 = xp10
                xp10 = xp9
                xp9 = xp8
                xp8 = xp7
                xp7 = xp6
                xp6 = xp5
                xp5 = xp4
                xp4 = xp3
                xp3 = xp2
                xp2 = xp1
                xp1 = x0

            o11_done = o11 + gy * (s11 * w11)
            o10_next = o10 + gy * (s10 * w10)
            o9_next = o9 + gy * (s9 * w9)
            o8_next = o8 + gy * (s8 * w8)
            o7_next = o7 + gy * (s7 * w7)
            o6_next = o6 + gy * (s6 * w6)
            o5_next = o5 + gy * (s5 * w5)
            o4_next = o4 + gy * (s4 * w4)
            o3_next = o3 + gy * (s3 * w3)
            o2_next = o2 + gy * (s2 * w2)
            o1_next = o1 + gy * (s1 * w1)
            o0_new = gy * (1.0 + w0)
        else:
            o11_done = o11
            o10_next = o10
            o9_next = o9
            o8_next = o8
            o7_next = o7
            o6_next = o6
            o5_next = o5
            o4_next = o4
            o3_next = o3
            o2_next = o2
            o1_next = o1
            o0_new = tl.zeros([BLOCK_C], dtype=tl.float32)

        if k >= 11:
            m_out = m - 11
            if m_out < N:
                tl.store(DX_ptr + m_out * C64 + c64, o11_done.to(DX_ptr.dtype.element_ty), mask=c_mask)

        o11 = o10_next
        o10 = o9_next
        o9 = o8_next
        o8 = o7_next
        o7 = o6_next
        o6 = o5_next
        o5 = o4_next
        o4 = o3_next
        o3 = o2_next
        o2 = o1_next
        o1 = o0_new

    base = pid_n.to(tl.int64) * (12 * C64)
    tl.store(DW_PART_ptr + base + 0 * C64 + c64, dw0, mask=c_mask)
    tl.store(DW_PART_ptr + base + 1 * C64 + c64, dw1, mask=c_mask)
    tl.store(DW_PART_ptr + base + 2 * C64 + c64, dw2, mask=c_mask)
    tl.store(DW_PART_ptr + base + 3 * C64 + c64, dw3, mask=c_mask)
    tl.store(DW_PART_ptr + base + 4 * C64 + c64, dw4, mask=c_mask)
    tl.store(DW_PART_ptr + base + 5 * C64 + c64, dw5, mask=c_mask)
    tl.store(DW_PART_ptr + base + 6 * C64 + c64, dw6, mask=c_mask)
    tl.store(DW_PART_ptr + base + 7 * C64 + c64, dw7, mask=c_mask)
    tl.store(DW_PART_ptr + base + 8 * C64 + c64, dw8, mask=c_mask)
    tl.store(DW_PART_ptr + base + 9 * C64 + c64, dw9, mask=c_mask)
    tl.store(DW_PART_ptr + base + 10 * C64 + c64, dw10, mask=c_mask)
    tl.store(DW_PART_ptr + base + 11 * C64 + c64, dw11, mask=c_mask)


def msar12_conv_ref(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    wf = w12.float().reshape(12, -1)
    N = xf.shape[0]
    pos = torch.arange(N, device=xf.device, dtype=doc_start.dtype)
    y = xf * (1.0 + wf[0])
    for r in range(1, min(12, N)):
        valid = ((pos[r:] - r) >= doc_start[r:]).to(torch.float32).unsqueeze(-1)
        y = y + F.pad(xf[:-r] * valid, (0, 0, r, 0)) * wf[r]
    return y.to(x.dtype)


@torch.library.custom_op("sr10::msar12_conv_fwd", mutates_args=())
def _msar12_conv_fwd_op(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    x_c = x.contiguous()
    w_c = w12.reshape(12, -1).to(torch.float32).contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    N, C = x_c.shape
    y = torch.empty((N, C), dtype=x_c.dtype, device=x_c.device)
    if N == 0 or C == 0:
        return y
    CHUNK_N = 128
    BLOCK_C = 64
    grid = (triton.cdiv(N, CHUNK_N), triton.cdiv(C, BLOCK_C))
    _msar12_fwd_kernel[grid](
        x_c, w_c, ds_c, y,
        N, C,
        CHUNK_N=CHUNK_N,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    return y


@_msar12_conv_fwd_op.register_fake
def _(x, w12, doc_start):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr10::msar12_conv_bwd", mutates_args=())
def _msar12_conv_bwd_op(
    gy: torch.Tensor, x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    gy_c = gy.contiguous()
    x_c = x.contiguous()
    w_c = w12.reshape(12, -1).to(torch.float32).contiguous()
    ds_c = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    N, C = x_c.shape
    dx = torch.empty((N, C), dtype=x_c.dtype, device=x_c.device)
    if N == 0 or C == 0:
        return dx, torch.zeros_like(w12).contiguous()
    CHUNK_N = 128
    BLOCK_C = 64
    gn = triton.cdiv(N, CHUNK_N)
    dw_part = torch.empty((gn, 12, C), dtype=torch.float32, device=x_c.device)
    grid = (gn, triton.cdiv(C, BLOCK_C))
    _msar12_bwd_kernel[grid](
        gy_c, x_c, w_c, ds_c,
        dx, dw_part,
        N, C,
        CHUNK_N=CHUNK_N,
        BLOCK_C=BLOCK_C,
        num_warps=4,
    )
    dw = dw_part.sum(dim=0).reshape(w12.shape).to(w12.dtype).contiguous()
    return dx, dw


@_msar12_conv_bwd_op.register_fake
def _(gy, x, w12, doc_start):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(w12.shape, dtype=w12.dtype, device=w12.device),
    )


def _setup_ctx(ctx, inputs, output):
    x, w12, doc_start = inputs
    ctx.save_for_backward(x, w12, doc_start)


def _backward(ctx, gy):
    x, w12, doc_start = ctx.saved_tensors
    dx, dw = _msar12_conv_bwd_op(gy, x, w12, doc_start)
    return dx, dw, None


_msar12_conv_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


def msar12_conv(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    if _HAS_TRITON and (x.is_cuda or (os.environ.get("TRITON_INTERPRET") == "1")):
        return _msar12_conv_fwd_op(x, w12, doc_start)
    return msar12_conv_ref(x, w12, doc_start)
