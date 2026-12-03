"""Fused SM90 Triton `<eos>`-Isolated `K=12` Unit-Anchor Multi-Scale Causal Conv (`Boundary MSAR-12`).

Synthesizes an `<eos>`-isolated multi-scale depth source at `BlockAttnRes(block=6)` boundaries (`L0, L6, L12`):
    y[t, c] = x[t, c] * (1.0 + w12[0, 0, c]) + sum_{r=1}^{11} w12[r, 0, c] * x[t - r, c] * 1_{t - r >= doc_start[t]}
Initialized with `w12[0] = 0.0` (unit anchor = exact `1.0` self-tap at step 0) and `w12[r] = 2^{-r}` (`r = 1..11`),
so `Boundary MSAR-12` injects local multi-scale context directly into the `BlockAttnRes` depth bank (`NB <= 6 <= 10`)
in `3` zero-spill SM90 Triton launches/step (`BLOCK_N=16, BLOCK_C=64, warps=4, stages=2`, `local_spill=0B`).
"""
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

N_SLOTS_MSAR = 32


if HAS_TRITON:
    @triton.jit
    def _msar12_fwd_kernel(
        X_ptr, W_ptr, DS_ptr, Y_ptr,
        stride_xn, C, N,
        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C
        m_nc = mask_n[:, None] & mask_c[None, :]

        ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=0).to(tl.int32)
        w0 = tl.load(W_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        x0 = tl.load(
            X_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_nc, other=0.0,
        ).to(tl.float32)
        acc = x0 * (1.0 + w0[None, :])

        for lag in tl.static_range(1, 12):
            idx = offs_n - lag
            valid = mask_n & (idx >= ds) & (idx >= 0)
            idx_safe = tl.maximum(idx, 0)
            wl = tl.load(W_ptr + lag * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            xl = tl.load(
                X_ptr + idx_safe[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
                mask=valid[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            acc += xl * wl[None, :]

        tl.store(
            Y_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            acc.to(Y_ptr.dtype.element_ty),
            mask=m_nc,
        )

    @triton.jit
    def _msar12_bwd_kernel(
        GY_ptr, X_ptr, W_ptr, DS_ptr, DE_ptr, DX_ptr, DW_SLOTS_ptr,
        stride_xn, C, N, n_slots,
        BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C
        m_nc = mask_n[:, None] & mask_c[None, :]

        ds = tl.load(DS_ptr + offs_n, mask=mask_n, other=0).to(tl.int32)
        de = tl.load(DE_ptr + offs_n, mask=mask_n, other=0).to(tl.int32)
        g0 = tl.load(
            GY_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_nc, other=0.0,
        ).to(tl.float32)
        x0 = tl.load(
            X_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            mask=m_nc, other=0.0,
        ).to(tl.float32)

        w0 = tl.load(W_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        dx = g0 * (1.0 + w0[None, :])

        slot = pid_n % n_slots
        slot_base = DW_SLOTS_ptr + slot * (12 * C)
        dw0 = tl.sum(g0 * x0, axis=0)
        tl.atomic_add(slot_base + 0 * C + offs_c, dw0, mask=mask_c)

        for lag in tl.static_range(1, 12):
            im = offs_n - lag
            vm = mask_n & (im >= ds) & (im >= 0)
            im_safe = tl.maximum(im, 0)
            xm = tl.load(
                X_ptr + im_safe[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
                mask=vm[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            dwl = tl.sum(g0 * xm, axis=0)
            tl.atomic_add(slot_base + lag * C + offs_c, dwl, mask=mask_c)

            ip = offs_n + lag
            vp = mask_n & (ip < de) & (ip < N)
            ip_safe = tl.minimum(ip, tl.maximum(N - 1, 0))
            wl = tl.load(W_ptr + lag * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            gp = tl.load(
                GY_ptr + ip_safe[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
                mask=vp[:, None] & mask_c[None, :], other=0.0,
            ).to(tl.float32)
            dx += gp * wl[None, :]

        tl.store(
            DX_ptr + offs_n[:, None].to(tl.int64) * stride_xn + offs_c[None, :],
            dx.to(DX_ptr.dtype.element_ty),
            mask=m_nc,
        )


def _use_triton(x: torch.Tensor) -> bool:
    if not HAS_TRITON:
        return False
    if x.is_cuda:
        return True
    return type(_msar12_fwd_kernel).__name__ == "InterpretedFunction"


def _msar12_ref_fwd(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return torch.empty_like(x)
    xf = x.float()
    wf = w12.reshape(12, C).float()
    y = xf * (1.0 + wf[0])
    pos = torch.arange(N, device=x.device, dtype=torch.int64)
    ds = doc_start.reshape(-1).to(torch.int64)
    for lag in range(1, 12):
        if N > lag:
            same = ((pos[lag:] - lag) >= ds[lag:]).to(torch.float32).unsqueeze(-1)
            y[lag:] = y[lag:] + (xf[:-lag] * same) * wf[lag]
    return y.to(x.dtype)


class _UnitMSAR12Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor):
        xc = x.contiguous()
        wf = w12.reshape(12, x.shape[1]).float().contiguous()
        ds = doc_start.reshape(-1).to(torch.int32).contiguous()
        de = doc_end.reshape(-1).to(torch.int32).contiguous()
        N, C = xc.shape
        y = torch.empty_like(xc)
        if N > 0:
            BM, BC = 16, 64
            grid = (triton.cdiv(N, BM), triton.cdiv(C, BC))
            _msar12_fwd_kernel[grid](
                xc, wf, ds, y,
                xc.stride(0), C, N,
                BLOCK_N=BM, BLOCK_C=BC, num_warps=4, num_stages=2,
            )
        ctx.save_for_backward(xc, w12, ds, de)
        return y

    @staticmethod
    def backward(ctx, gy: torch.Tensor):
        xc, w12, ds, de = ctx.saved_tensors
        N, C = xc.shape
        if N == 0:
            return torch.zeros_like(xc), torch.zeros_like(w12), None, None
        gyc = gy.contiguous()
        wf = w12.reshape(12, C).float().contiguous()
        dx = torch.empty_like(xc)
        BM, BC = 16, 64
        n_tiles = triton.cdiv(N, BM)
        ns = min(N_SLOTS_MSAR, max(1, n_tiles))
        dw_slots = torch.zeros((ns, 12, C), dtype=torch.float32, device=xc.device)
        grid = (n_tiles, triton.cdiv(C, BC))
        _msar12_bwd_kernel[grid](
            gyc, xc, wf, ds, de, dx, dw_slots,
            xc.stride(0), C, N, ns,
            BLOCK_N=BM, BLOCK_C=BC, num_warps=4, num_stages=2,
        )
        dw = dw_slots.sum(dim=0).reshape_as(w12).to(w12.dtype)
        return dx, dw, None, None


@torch.compiler.disable
def unit_msar12(x: torch.Tensor, w12: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor) -> torch.Tensor:
    if _use_triton(x):
        return _UnitMSAR12Fn.apply(x, w12, doc_start, doc_end)
    return _msar12_ref_fwd(x, w12, doc_start)
