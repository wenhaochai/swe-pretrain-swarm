"""Fused `<eos>`-isolated dual-rate strict-predecessor causal EMA (`HoloDual`) for Inkling 2 Mini.

Computes exact two-horizon predecessor state `out[t, k, d]` (`k in {0, 1}`, `gammas = (0.85, 0.96)`)
resetting strictly at `<eos>` document boundaries (`t == doc_start[t]`):
    out[t, k, d] = 0                                                     if t == doc_start[t]
    out[t, k, d] = gamma_k * out[t - 1, k, d] + (1 - gamma_k) * x[t-1,d] if t >  doc_start[t]

Output shape: `[N, 2 * D]` (`out.view(N, 2, D)` flattened along `(k, d)` so `k=0` is `[:, :D]`
and `k=1` is `[:, D:2*D]`). Pure-static causal linear recurrence; zero test-time state.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False

HOLO_GAMMAS = (0.85, 0.96)
BLOCK_D = 64

_TOEPLITZ_CACHE: dict = {}


def _is_interpret() -> bool:
    if not _HAS_TRITON:
        return False
    if os.environ.get("TRITON_INTERPRET") == "1":
        return True
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    return bool(rt and getattr(rt, "interpret", False))


def _use_triton(x: torch.Tensor) -> bool:
    return bool(_HAS_TRITON and (x.is_cuda or _is_interpret()))


def _chunk_n() -> int:
    return 64 if _is_interpret() else 256


def _get_ema_toeplitz(max_m: int, gammas, device: torch.device) -> torch.Tensor:
    key = (max_m, tuple(gammas), str(device))
    cached = _TOEPLITZ_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(max_m, device=device)
    diff = idx[:, None] - idx[None, :]
    mask = diff >= 0
    mats = []
    for g in gammas:
        gf = float(g)
        p = torch.where(mask, diff.float(), torch.zeros_like(diff, dtype=torch.float32))
        mats.append(torch.where(mask, (1.0 - gf) * (gf ** p), torch.zeros_like(p)))
    t_mat = torch.stack(mats, dim=0)
    _TOEPLITZ_CACHE[key] = t_mat
    return t_mat


def holo_ema_dual_ref(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    gammas=HOLO_GAMMAS,
) -> torch.Tensor:
    """Differentiable FP32 segment-isolated reference returning `[N, 2 * D]` in `(k, d)` order."""
    n, d = x.shape
    k_g = len(gammas)
    if n == 0:
        return x.new_zeros((0, k_g * d))
    xf = x.float()
    cu = cu_seqlens.tolist()
    max_seg = max((int(cu[i + 1]) - int(cu[i]) for i in range(len(cu) - 1)), default=1)
    t_mat = _get_ema_toeplitz(max(1, max_seg - 1), gammas, x.device)
    pieces = []
    z1 = xf.new_zeros((1, k_g, d)) + (xf[:1, :1].sum() * 0.0)
    for b_i in range(len(cu) - 1):
        s, e = int(cu[b_i]), int(cu[b_i + 1])
        seg_len = e - s
        if seg_len <= 0:
            continue
        if seg_len == 1:
            pieces.append(z1)
        else:
            m = seg_len - 1
            seg_ema = torch.einsum("kij,jd->ikd", t_mat[:, :m, :m], xf[s:e - 1])
            pieces.append(torch.cat([z1, seg_ema], dim=0))
    out = torch.cat(pieces, dim=0) if pieces else xf.new_zeros((0, k_g, d))
    return out.reshape(n, k_g * d).to(x.dtype)


if _HAS_TRITON:
    @triton.jit
    def _holo2_fwd_chunk_end_kernel(
        X_ptr, DS_ptr, END_ptr,
        stride_xn, stride_ec, stride_ek,
        N, D,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D
        t0 = pid_c * CHUNK_N

        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for m in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            t = t0 + m
            if (t + 1) < N:
                ds_next = tl.load(DS_ptr + (t + 1))
                if (t + 1) > ds_next:
                    xt = tl.load(X_ptr + t.to(tl.int64) * stride_xn + cols, mask=mask_d, other=0.0).to(tl.float32)
                    s0 = 0.85 * s0 + 0.15 * xt
                    s1 = 0.96 * s1 + 0.04 * xt
                else:
                    s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    s1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        base = pid_c.to(tl.int64) * stride_ec + cols
        tl.store(END_ptr + base + 0 * stride_ek, s0, mask=mask_d)
        tl.store(END_ptr + base + 1 * stride_ek, s1, mask=mask_d)

    @triton.jit
    def _holo2_fwd_scan_kernel(
        END_ptr, DS_ptr, INIT_ptr,
        stride_ec, stride_ek,
        D,
        G0_POW, G1_POW,
        NUM_CHUNKS: tl.constexpr,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D

        i0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        i1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        tl.store(INIT_ptr + cols + 0 * stride_ek, i0, mask=mask_d)
        tl.store(INIT_ptr + cols + 1 * stride_ek, i1, mask=mask_d)

        for c in tl.range(0, NUM_CHUNKS - 1, loop_unroll_factor=1):
            t0 = c * CHUNK_N
            t1 = (c + 1) * CHUNK_N
            ds0 = tl.load(DS_ptr + t0)
            ds1 = tl.load(DS_ptr + t1)
            ebase = c * stride_ec + cols
            e0 = tl.load(END_ptr + ebase + 0 * stride_ek, mask=mask_d, other=0.0)
            e1 = tl.load(END_ptr + ebase + 1 * stride_ek, mask=mask_d, other=0.0)
            if ds1 == ds0:
                i0 = e0 + G0_POW * i0
                i1 = e1 + G1_POW * i1
            else:
                i0 = e0
                i1 = e1
            ibase = (c + 1) * stride_ec + cols
            tl.store(INIT_ptr + ibase + 0 * stride_ek, i0, mask=mask_d)
            tl.store(INIT_ptr + ibase + 1 * stride_ek, i1, mask=mask_d)

    @triton.jit
    def _holo2_fwd_write_kernel(
        X_ptr, DS_ptr, INIT_ptr, OUT_ptr,
        stride_xn, stride_ec, stride_ek, stride_on,
        N, D,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D
        t0 = pid_c * CHUNK_N
        t1 = tl.minimum(N, t0 + CHUNK_N)

        ibase = pid_c.to(tl.int64) * stride_ec + cols
        s0 = tl.load(INIT_ptr + ibase + 0 * stride_ek, mask=mask_d, other=0.0)
        s1 = tl.load(INIT_ptr + ibase + 1 * stride_ek, mask=mask_d, other=0.0)

        for m in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            t = t0 + m
            if t < t1:
                obase = t.to(tl.int64) * stride_on + cols
                tl.store(OUT_ptr + obase + 0 * D, s0.to(OUT_ptr.dtype.element_ty), mask=mask_d)
                tl.store(OUT_ptr + obase + 1 * D, s1.to(OUT_ptr.dtype.element_ty), mask=mask_d)
                if (t + 1) < t1:
                    ds_next = tl.load(DS_ptr + (t + 1))
                    if (t + 1) > ds_next:
                        xt = tl.load(X_ptr + t.to(tl.int64) * stride_xn + cols, mask=mask_d, other=0.0).to(tl.float32)
                        s0 = 0.85 * s0 + 0.15 * xt
                        s1 = 0.96 * s1 + 0.04 * xt
                    else:
                        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)

    @triton.jit
    def _holo2_bwd_chunk_end_kernel(
        DY_ptr, DE_ptr, REND_ptr,
        stride_yn, stride_ec, stride_ek,
        N, D,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D
        t0 = pid_c * CHUNK_N
        t1 = tl.minimum(N, t0 + CHUNK_N)
        len_c = t1 - t0

        r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        r1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for step in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            if step < len_c:
                tau = (t1 - 1) - step
                de_t = tl.load(DE_ptr + tau)
                if (tau + 1) >= de_t:
                    r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                ybase = tau.to(tl.int64) * stride_yn + cols
                dy0 = tl.load(DY_ptr + ybase + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + ybase + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
                r0 = dy0 + 0.85 * r0
                r1 = dy1 + 0.96 * r1

        ebase = pid_c.to(tl.int64) * stride_ec + cols
        tl.store(REND_ptr + ebase + 0 * stride_ek, r0, mask=mask_d)
        tl.store(REND_ptr + ebase + 1 * stride_ek, r1, mask=mask_d)

    @triton.jit
    def _holo2_bwd_scan_kernel(
        REND_ptr, DE_ptr, RINIT_ptr,
        stride_ec, stride_ek,
        N, D,
        G0_POW, G1_POW,
        NUM_CHUNKS: tl.constexpr,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D

        r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        r1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        last_base = (NUM_CHUNKS - 1) * stride_ec + cols
        tl.store(RINIT_ptr + last_base + 0 * stride_ek, r0, mask=mask_d)
        tl.store(RINIT_ptr + last_base + 1 * stride_ek, r1, mask=mask_d)

        for step in tl.range(0, NUM_CHUNKS - 1, loop_unroll_factor=1):
            c = (NUM_CHUNKS - 1) - step
            t0 = c * CHUNK_N
            t1 = tl.minimum(N, t0 + CHUNK_N)
            de_start = tl.load(DE_ptr + t0)
            ebase = c * stride_ec + cols
            e0 = tl.load(REND_ptr + ebase + 0 * stride_ek, mask=mask_d, other=0.0)
            e1 = tl.load(REND_ptr + ebase + 1 * stride_ek, mask=mask_d, other=0.0)
            if de_start > t1:
                r0 = e0 + G0_POW * r0
                r1 = e1 + G1_POW * r1
            else:
                r0 = e0
                r1 = e1
            pbase = (c - 1) * stride_ec + cols
            tl.store(RINIT_ptr + pbase + 0 * stride_ek, r0, mask=mask_d)
            tl.store(RINIT_ptr + pbase + 1 * stride_ek, r1, mask=mask_d)

    @triton.jit
    def _holo2_bwd_write_kernel(
        DY_ptr, DE_ptr, RINIT_ptr, DX_ptr,
        stride_yn, stride_ec, stride_ek, stride_xn,
        N, D,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_d = tl.program_id(1)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D
        t0 = pid_c * CHUNK_N
        t1 = tl.minimum(N, t0 + CHUNK_N)
        len_c = t1 - t0

        ibase = pid_c.to(tl.int64) * stride_ec + cols
        r0 = tl.load(RINIT_ptr + ibase + 0 * stride_ek, mask=mask_d, other=0.0)
        r1 = tl.load(RINIT_ptr + ibase + 1 * stride_ek, mask=mask_d, other=0.0)

        for step in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            if step < len_c:
                t = (t1 - 1) - step
                de_t = tl.load(DE_ptr + t)
                if (t + 1) >= de_t:
                    dx = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                else:
                    dx = 0.15 * r0 + 0.04 * r1
                tl.store(DX_ptr + t.to(tl.int64) * stride_xn + cols, dx.to(DX_ptr.dtype.element_ty), mask=mask_d)
                ybase = t.to(tl.int64) * stride_yn + cols
                dy0 = tl.load(DY_ptr + ybase + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + ybase + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
                r0 = dy0 + 0.85 * r0
                r1 = dy1 + 0.96 * r1


def _triton_fwd(x: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    n, d = x.shape
    if n == 0:
        return x.new_zeros((0, 2 * d))
    xc = x.contiguous()
    ds = doc_start.contiguous().to(torch.int32)
    chunk_n = _chunk_n()
    num_chunks = (n + chunk_n - 1) // chunk_n
    grid_d = (d + BLOCK_D - 1) // BLOCK_D
    end_buf = torch.empty((num_chunks, 2, d), dtype=torch.float32, device=x.device)
    init_buf = torch.empty((num_chunks, 2, d), dtype=torch.float32, device=x.device)
    out = torch.empty((n, 2 * d), dtype=x.dtype, device=x.device)
    _holo2_fwd_chunk_end_kernel[(num_chunks, grid_d)](
        xc, ds, end_buf,
        xc.stride(0), end_buf.stride(0), end_buf.stride(1),
        n, d, CHUNK_N=chunk_n, BLOCK_C=BLOCK_D,
    )
    _holo2_fwd_scan_kernel[(grid_d,)](
        end_buf, ds, init_buf,
        end_buf.stride(0), end_buf.stride(1),
        d,
        float(0.85 ** chunk_n), float(0.96 ** chunk_n),
        NUM_CHUNKS=num_chunks, CHUNK_N=chunk_n, BLOCK_C=BLOCK_D,
    )
    _holo2_fwd_write_kernel[(num_chunks, grid_d)](
        xc, ds, init_buf, out,
        xc.stride(0), init_buf.stride(0), init_buf.stride(1), out.stride(0),
        n, d, CHUNK_N=chunk_n, BLOCK_C=BLOCK_D,
    )
    return out


def _triton_bwd(dy: torch.Tensor, doc_end: torch.Tensor, x_dtype: torch.dtype) -> torch.Tensor:
    n, two_d = dy.shape
    d = two_d // 2
    if n == 0:
        return dy.new_zeros((0, d), dtype=x_dtype)
    dyc = dy.contiguous()
    de = doc_end.contiguous().to(torch.int32)
    chunk_n = _chunk_n()
    num_chunks = (n + chunk_n - 1) // chunk_n
    grid_d = (d + BLOCK_D - 1) // BLOCK_D
    rend_buf = torch.empty((num_chunks, 2, d), dtype=torch.float32, device=dy.device)
    rinit_buf = torch.empty((num_chunks, 2, d), dtype=torch.float32, device=dy.device)
    dx = torch.empty((n, d), dtype=x_dtype, device=dy.device)
    _holo2_bwd_chunk_end_kernel[(num_chunks, grid_d)](
        dyc, de, rend_buf,
        dyc.stride(0), rend_buf.stride(0), rend_buf.stride(1),
        n, d, CHUNK_N=chunk_n, BLOCK_C=BLOCK_D,
    )
    _holo2_bwd_scan_kernel[(grid_d,)](
        rend_buf, de, rinit_buf,
        rend_buf.stride(0), rend_buf.stride(1),
        n, d,
        float(0.85 ** chunk_n), float(0.96 ** chunk_n),
        NUM_CHUNKS=num_chunks, CHUNK_N=chunk_n, BLOCK_C=BLOCK_D,
    )
    _holo2_bwd_write_kernel[(num_chunks, grid_d)](
        dyc, de, rinit_buf, dx,
        dyc.stride(0), rinit_buf.stride(0), rinit_buf.stride(1), dx.stride(0),
        n, d, CHUNK_N=chunk_n, BLOCK_C=BLOCK_D,
    )
    return dx


class _HoloDualFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor):
        ctx.save_for_backward(doc_end)
        ctx.x_dtype = x.dtype
        return _triton_fwd(x, doc_start)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (doc_end,) = ctx.saved_tensors
        dx = _triton_bwd(grad_out, doc_end, ctx.x_dtype)
        return dx, None, None


def holo_ema_dual(
    x: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """Compute `<eos>`-isolated dual-rate `(0.85, 0.96)` predecessor EMA `[N, 2*D]`."""
    if _use_triton(x):
        return _HoloDualFn.apply(x, doc_start, doc_end)
    return holo_ema_dual_ref(x, cu_seqlens)
