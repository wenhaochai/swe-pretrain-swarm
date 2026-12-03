"""Fused `<eos>`-isolated 4-rate strict-predecessor causal EMA bank (`HoloDual`) for Inkling 2 Mini.

Computes exact multi-horizon predecessor state `out[t, k, d]` (`k in 0..3`, `gammas = (0.0, 0.50, 0.85, 0.96)`)
resetting strictly at `<eos>` document boundaries (`t == doc_start[t]`):
    out[t, k, d] = 0                                                     if t == doc_start[t]
    out[t, 0, d] = x[t - 1, d]                                           if t >  doc_start[t]  (gamma = 0.0)
    out[t, k, d] = gamma_k * out[t - 1, k, d] + (1 - gamma_k) * x[t-1,d] if t >  doc_start[t]  (k in 1..3)

Output shape: `[N, 4 * D]` (`out.view(N, 4, D)` flattened along the last two axes so each `k` occupies `[k*D:(k+1)*D]`).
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

HOLO_GAMMAS = (0.0, 0.50, 0.85, 0.96)
BLOCK_D = 64

_TOEPLITZ_CACHE: dict = {}
_GPOW_CACHE: dict = {}
_REF_CHUNK = 256
_VERIFIED_DEVICES: set = set()
_FORCE_REF: bool = False


def _is_interpret() -> bool:
    if not _HAS_TRITON:
        return False
    rt = getattr(getattr(triton, "knobs", None), "runtime", None)
    if rt is not None:
        return bool(getattr(rt, "interpret", False))
    return os.environ.get("TRITON_INTERPRET") == "1"


def _use_triton(x: torch.Tensor) -> bool:
    return bool((not _FORCE_REF) and _HAS_TRITON and (x.is_cuda or _is_interpret()))


def _chunk_n() -> int:
    return 16 if _is_interpret() else 256


def _get_ema_toeplitz(max_m: int, gammas, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    key = (max_m, tuple(gammas), str(device))
    cached = _TOEPLITZ_CACHE.get(key)
    if cached is not None:
        return cached, _GPOW_CACHE[key]
    idx = torch.arange(max_m, device=device)
    diff = idx[:, None] - idx[None, :]
    mask = diff >= 0
    j_p1 = (idx + 1).float()
    mats = []
    gpows = []
    for g in gammas:
        gf = float(g)
        if gf == 0.0:
            mats.append(torch.eye(max_m, dtype=torch.float32, device=device))
            gpows.append(torch.zeros(max_m, dtype=torch.float32, device=device))
        else:
            p = torch.where(mask, diff.float(), torch.zeros_like(diff, dtype=torch.float32))
            mats.append(torch.where(mask, (1.0 - gf) * (gf ** p), torch.zeros_like(p)))
            gpows.append(gf ** j_p1)
    t_mat = torch.stack(mats, dim=0)
    g_pow = torch.stack(gpows, dim=0)
    _TOEPLITZ_CACHE[key] = t_mat
    _GPOW_CACHE[key] = g_pow
    return t_mat, g_pow


def holo_ema_bank_ref(
    x: torch.Tensor,
    cu_seqlens: torch.Tensor,
    gammas=HOLO_GAMMAS,
) -> torch.Tensor:
    """Differentiable O(N*B*D) chunked FP32 segment-isolated reference (`1 MiB` Toeplitz even at `32K`)."""
    n, d = x.shape
    k_g = len(gammas)
    if n == 0:
        return x.new_zeros((0, k_g * d))
    xf = x.float()
    cu = cu_seqlens.tolist()
    max_seg = max((int(cu[i + 1]) - int(cu[i]) for i in range(len(cu) - 1)), default=1)
    blk = min(_REF_CHUNK, max(1, max_seg - 1))
    t_mat, g_pow = _get_ema_toeplitz(blk, gammas, x.device)
    pieces = []
    z1 = xf.new_zeros((1, k_g, d))
    for b_i in range(len(cu) - 1):
        s, e = int(cu[b_i]), int(cu[b_i + 1])
        seg_len = e - s
        if seg_len <= 0:
            continue
        pieces.append(z1)
        m = seg_len - 1
        if m <= 0:
            continue
        if m <= blk:
            pieces.append(torch.einsum("kij,jd->ikd", t_mat[:, :m, :m], xf[s : e - 1]))
        else:
            state = xf.new_zeros((k_g, d))
            u_seg = xf[s : e - 1]
            for c0 in range(0, m, blk):
                u_c = u_seg[c0 : min(m, c0 + blk)]
                lc = u_c.shape[0]
                yc = (
                    g_pow[:, :lc, None].transpose(0, 1) * state[None, :, :]
                    + torch.einsum("kij,jd->ikd", t_mat[:, :lc, :lc], u_c)
                )
                pieces.append(yc)
                state = yc[-1]
    out = torch.cat(pieces, dim=0) if pieces else xf.new_zeros((0, k_g, d))
    return out.reshape(n, k_g * d).to(x.dtype)


if _HAS_TRITON:
    @triton.jit
    def _holo_fwd_chunk_end_kernel(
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
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for m in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            t = t0 + m
            if t + 1 < N:
                ds_next = tl.load(DS_ptr + (t + 1))
                if (t + 1) > ds_next:
                    xt = tl.load(X_ptr + t.to(tl.int64) * stride_xn + cols, mask=mask_d, other=0.0).to(tl.float32)
                    s0 = xt
                    s1 = 0.50 * s1 + 0.50 * xt
                    s2 = 0.85 * s2 + 0.15 * xt
                    s3 = 0.96 * s3 + 0.04 * xt
                else:
                    s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    s3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        base = pid_c.to(tl.int64) * stride_ec + cols
        tl.store(END_ptr + base + 0 * stride_ek, s0, mask=mask_d)
        tl.store(END_ptr + base + 1 * stride_ek, s1, mask=mask_d)
        tl.store(END_ptr + base + 2 * stride_ek, s2, mask=mask_d)
        tl.store(END_ptr + base + 3 * stride_ek, s3, mask=mask_d)

    @triton.jit
    def _holo_fwd_scan_kernel(
        END_ptr, DS_ptr, INIT_ptr,
        stride_ec, stride_ek,
        D,
        G1_POW, G2_POW, G3_POW,
        NUM_CHUNKS: tl.constexpr,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D

        i0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        i1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        i2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        i3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        tl.store(INIT_ptr + cols + 0 * stride_ek, i0, mask=mask_d)
        tl.store(INIT_ptr + cols + 1 * stride_ek, i1, mask=mask_d)
        tl.store(INIT_ptr + cols + 2 * stride_ek, i2, mask=mask_d)
        tl.store(INIT_ptr + cols + 3 * stride_ek, i3, mask=mask_d)

        for c in tl.range(0, NUM_CHUNKS - 1, loop_unroll_factor=1):
            t0 = c * CHUNK_N
            t1 = (c + 1) * CHUNK_N
            ds0 = tl.load(DS_ptr + t0)
            ds1 = tl.load(DS_ptr + t1)
            ebase = c * stride_ec + cols
            e0 = tl.load(END_ptr + ebase + 0 * stride_ek, mask=mask_d, other=0.0)
            e1 = tl.load(END_ptr + ebase + 1 * stride_ek, mask=mask_d, other=0.0)
            e2 = tl.load(END_ptr + ebase + 2 * stride_ek, mask=mask_d, other=0.0)
            e3 = tl.load(END_ptr + ebase + 3 * stride_ek, mask=mask_d, other=0.0)
            if ds1 == ds0:
                i0 = e0
                i1 = e1 + G1_POW * i1
                i2 = e2 + G2_POW * i2
                i3 = e3 + G3_POW * i3
            else:
                i0 = e0
                i1 = e1
                i2 = e2
                i3 = e3
            ibase = (c + 1) * stride_ec + cols
            tl.store(INIT_ptr + ibase + 0 * stride_ek, i0, mask=mask_d)
            tl.store(INIT_ptr + ibase + 1 * stride_ek, i1, mask=mask_d)
            tl.store(INIT_ptr + ibase + 2 * stride_ek, i2, mask=mask_d)
            tl.store(INIT_ptr + ibase + 3 * stride_ek, i3, mask=mask_d)

    @triton.jit
    def _holo_fwd_write_kernel(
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
        s2 = tl.load(INIT_ptr + ibase + 2 * stride_ek, mask=mask_d, other=0.0)
        s3 = tl.load(INIT_ptr + ibase + 3 * stride_ek, mask=mask_d, other=0.0)

        for m in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            t = t0 + m
            if t < t1:
                obase = t.to(tl.int64) * stride_on + cols
                tl.store(OUT_ptr + obase + 0 * D, s0.to(OUT_ptr.dtype.element_ty), mask=mask_d)
                tl.store(OUT_ptr + obase + 1 * D, s1.to(OUT_ptr.dtype.element_ty), mask=mask_d)
                tl.store(OUT_ptr + obase + 2 * D, s2.to(OUT_ptr.dtype.element_ty), mask=mask_d)
                tl.store(OUT_ptr + obase + 3 * D, s3.to(OUT_ptr.dtype.element_ty), mask=mask_d)
                if (t + 1) < t1:
                    ds_next = tl.load(DS_ptr + (t + 1))
                    if (t + 1) > ds_next:
                        xt = tl.load(X_ptr + t.to(tl.int64) * stride_xn + cols, mask=mask_d, other=0.0).to(tl.float32)
                        s0 = xt
                        s1 = 0.50 * s1 + 0.50 * xt
                        s2 = 0.85 * s2 + 0.15 * xt
                        s3 = 0.96 * s3 + 0.04 * xt
                    else:
                        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)

    @triton.jit
    def _holo_bwd_chunk_end_kernel(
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
        r2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        r3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for step in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            if step < len_c:
                tau = (t1 - 1) - step
                de_t = tl.load(DE_ptr + tau)
                if (tau + 1) >= de_t:
                    r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r3 = tl.zeros([BLOCK_C], dtype=tl.float32)
                ybase = tau.to(tl.int64) * stride_yn + cols
                dy0 = tl.load(DY_ptr + ybase + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
                dy1 = tl.load(DY_ptr + ybase + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
                dy2 = tl.load(DY_ptr + ybase + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
                dy3 = tl.load(DY_ptr + ybase + 3 * D, mask=mask_d, other=0.0).to(tl.float32)
                r0 = dy0
                r1 = dy1 + 0.50 * r1
                r2 = dy2 + 0.85 * r2
                r3 = dy3 + 0.96 * r3

        ebase = pid_c.to(tl.int64) * stride_ec + cols
        tl.store(REND_ptr + ebase + 0 * stride_ek, r0, mask=mask_d)
        tl.store(REND_ptr + ebase + 1 * stride_ek, r1, mask=mask_d)
        tl.store(REND_ptr + ebase + 2 * stride_ek, r2, mask=mask_d)
        tl.store(REND_ptr + ebase + 3 * stride_ek, r3, mask=mask_d)

    @triton.jit
    def _holo_bwd_scan_kernel(
        REND_ptr, DE_ptr, RINIT_ptr,
        stride_ec, stride_ek,
        N, D,
        G1_POW, G2_POW, G3_POW,
        NUM_CHUNKS: tl.constexpr,
        CHUNK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_d = tl.program_id(0)
        cols = pid_d * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_d = cols < D

        r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        r1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        r2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        r3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        last_c = NUM_CHUNKS - 1
        lbase = last_c * stride_ec + cols
        tl.store(RINIT_ptr + lbase + 0 * stride_ek, r0, mask=mask_d)
        tl.store(RINIT_ptr + lbase + 1 * stride_ek, r1, mask=mask_d)
        tl.store(RINIT_ptr + lbase + 2 * stride_ek, r2, mask=mask_d)
        tl.store(RINIT_ptr + lbase + 3 * stride_ek, r3, mask=mask_d)

        for s in tl.range(0, NUM_CHUNKS - 1, loop_unroll_factor=1):
            idx = (NUM_CHUNKS - 1) - s
            t0_idx = idx * CHUNK_N
            t1_idx = tl.minimum(N, (idx + 1) * CHUNK_N)
            de0 = tl.load(DE_ptr + t0_idx)
            ebase = idx * stride_ec + cols
            e0 = tl.load(REND_ptr + ebase + 0 * stride_ek, mask=mask_d, other=0.0)
            e1 = tl.load(REND_ptr + ebase + 1 * stride_ek, mask=mask_d, other=0.0)
            e2 = tl.load(REND_ptr + ebase + 2 * stride_ek, mask=mask_d, other=0.0)
            e3 = tl.load(REND_ptr + ebase + 3 * stride_ek, mask=mask_d, other=0.0)
            if (t1_idx < N) and (t1_idx < de0):
                r0 = e0
                r1 = e1 + G1_POW * r1
                r2 = e2 + G2_POW * r2
                r3 = e3 + G3_POW * r3
            else:
                r0 = e0
                r1 = e1
                r2 = e2
                r3 = e3
            obase = (idx - 1) * stride_ec + cols
            tl.store(RINIT_ptr + obase + 0 * stride_ek, r0, mask=mask_d)
            tl.store(RINIT_ptr + obase + 1 * stride_ek, r1, mask=mask_d)
            tl.store(RINIT_ptr + obase + 2 * stride_ek, r2, mask=mask_d)
            tl.store(RINIT_ptr + obase + 3 * stride_ek, r3, mask=mask_d)

    @triton.jit
    def _holo_bwd_write_kernel(
        DY_ptr, DE_ptr, RINIT_ptr, DX_ptr,
        stride_yn, stride_ec, stride_ek, stride_dxn,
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
        r2 = tl.load(RINIT_ptr + ibase + 2 * stride_ek, mask=mask_d, other=0.0)
        r3 = tl.load(RINIT_ptr + ibase + 3 * stride_ek, mask=mask_d, other=0.0)

        for step in tl.range(0, CHUNK_N, loop_unroll_factor=1):
            if step < len_c:
                tau = (t1 - 1) - step
                de_t = tl.load(DE_ptr + tau)
                if (tau + 1) >= de_t:
                    r0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r2 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    r3 = tl.zeros([BLOCK_C], dtype=tl.float32)
                    dx_val = tl.zeros([BLOCK_C], dtype=tl.float32)
                else:
                    dx_val = r0 + 0.50 * r1 + 0.15 * r2 + 0.04 * r3
                tl.store(
                    DX_ptr + tau.to(tl.int64) * stride_dxn + cols,
                    dx_val.to(DX_ptr.dtype.element_ty),
                    mask=mask_d,
                )
                if tau > t0:
                    ybase = tau.to(tl.int64) * stride_yn + cols
                    dy0 = tl.load(DY_ptr + ybase + 0 * D, mask=mask_d, other=0.0).to(tl.float32)
                    dy1 = tl.load(DY_ptr + ybase + 1 * D, mask=mask_d, other=0.0).to(tl.float32)
                    dy2 = tl.load(DY_ptr + ybase + 2 * D, mask=mask_d, other=0.0).to(tl.float32)
                    dy3 = tl.load(DY_ptr + ybase + 3 * D, mask=mask_d, other=0.0).to(tl.float32)
                    r0 = dy0
                    r1 = dy1 + 0.50 * r1
                    r2 = dy2 + 0.85 * r2
                    r3 = dy3 + 0.96 * r3


def _holo_ema_fwd_impl(x: torch.Tensor, doc_start: torch.Tensor) -> torch.Tensor:
    N, D = x.shape
    if N == 0:
        return x.new_empty((0, 4 * D))
    x_c = x if x.stride(-1) == 1 else x.contiguous()
    ds = doc_start.contiguous() if doc_start.dtype == torch.int32 else doc_start.to(torch.int32).contiguous()
    cn = _chunk_n()
    num_chunks = triton.cdiv(N, cn)
    num_d = triton.cdiv(D, BLOCK_D)

    local_end = torch.empty((num_chunks, 4, D), dtype=torch.float32, device=x.device)
    init_state = torch.empty((num_chunks, 4, D), dtype=torch.float32, device=x.device)
    out = torch.empty((N, 4 * D), dtype=x.dtype, device=x.device)

    _holo_fwd_chunk_end_kernel[(num_chunks, num_d)](
        x_c, ds, local_end,
        x_c.stride(0), local_end.stride(0), local_end.stride(1),
        N, D,
        CHUNK_N=cn, BLOCK_C=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    _holo_fwd_scan_kernel[(num_d,)](
        local_end, ds, init_state,
        local_end.stride(0), local_end.stride(1),
        D,
        0.50 ** cn, 0.85 ** cn, 0.96 ** cn,
        NUM_CHUNKS=num_chunks, CHUNK_N=cn, BLOCK_C=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    _holo_fwd_write_kernel[(num_chunks, num_d)](
        x_c, ds, init_state, out,
        x_c.stride(0), init_state.stride(0), init_state.stride(1), out.stride(0),
        N, D,
        CHUNK_N=cn, BLOCK_C=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    return out


def _holo_ema_bwd_impl(dy: torch.Tensor, doc_end: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    N, four_d = dy.shape
    D = four_d // 4
    if N == 0:
        return dy.new_empty((0, D), dtype=out_dtype)
    dy_c = dy if dy.stride(-1) == 1 else dy.contiguous()
    de = doc_end.contiguous() if doc_end.dtype == torch.int32 else doc_end.to(torch.int32).contiguous()
    cn = _chunk_n()
    num_chunks = triton.cdiv(N, cn)
    num_d = triton.cdiv(D, BLOCK_D)

    rend = torch.empty((num_chunks, 4, D), dtype=torch.float32, device=dy.device)
    rinit = torch.empty((num_chunks, 4, D), dtype=torch.float32, device=dy.device)
    dx = torch.empty((N, D), dtype=out_dtype, device=dy.device)

    _holo_bwd_chunk_end_kernel[(num_chunks, num_d)](
        dy_c, de, rend,
        dy_c.stride(0), rend.stride(0), rend.stride(1),
        N, D,
        CHUNK_N=cn, BLOCK_C=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    _holo_bwd_scan_kernel[(num_d,)](
        rend, de, rinit,
        rend.stride(0), rend.stride(1),
        N, D,
        0.50 ** cn, 0.85 ** cn, 0.96 ** cn,
        NUM_CHUNKS=num_chunks, CHUNK_N=cn, BLOCK_C=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    _holo_bwd_write_kernel[(num_chunks, num_d)](
        dy_c, de, rinit, dx,
        dy_c.stride(0), rinit.stride(0), rinit.stride(1), dx.stride(0),
        N, D,
        CHUNK_N=cn, BLOCK_C=BLOCK_D,
        num_warps=4, num_stages=2,
    )
    return dx


class _HoloEmaFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, doc_start: torch.Tensor, doc_end: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(doc_end)
        ctx.x_dtype = x.dtype
        return _holo_ema_fwd_impl(x, doc_start)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        (doc_end,) = ctx.saved_tensors
        dx = _holo_ema_bwd_impl(dy, doc_end, ctx.x_dtype)
        return dx, None, None


def holo_ema_bank(
    x: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """`<eos>`-isolated 4-rate strict-predecessor causal EMA bank `[N, 4 * D]`."""
    if _use_triton(x):
        return _HoloEmaFn.apply(x, doc_start, doc_end)
    return holo_ema_bank_ref(x, cu_seqlens, gammas=HOLO_GAMMAS)


def verify_holo_ema_parity(device: torch.device) -> bool:
    """Startup fwd+bwd VJP parity check for `_HoloEmaFn` across chunk boundaries & singleton docs (`RECENT_FAILURES` N2)."""
    global _FORCE_REF
    key = str(device)
    if key in _VERIFIED_DEVICES:
        return not _FORCE_REF
    if not _HAS_TRITON or (device.type != "cuda" and not _is_interpret()):
        return True
    try:
        if _is_interpret():
            n_test, d_test = 53, 96
            cu = torch.tensor([0, 1, 18, 19, 41, n_test], device=device, dtype=torch.int32)
        else:
            n_test, d_test = 533, 96
            cu = torch.tensor([0, 1, 130, 131, 410, n_test], device=device, dtype=torch.int32)
        seg_lens = (cu[1:] - cu[:-1]).to(torch.long)
        doc_id = torch.repeat_interleave(torch.arange(len(seg_lens), device=device, dtype=torch.long), seg_lens)
        ds = cu[doc_id]
        de = cu[doc_id + 1]
        g = torch.Generator(device="cpu").manual_seed(20261203)
        x_cpu = torch.randn((n_test, d_test), generator=g, dtype=torch.float32)
        dy_cpu = torch.randn((n_test, 4 * d_test), generator=g, dtype=torch.float32)
        for dt, rtol, atol in ((torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-2, 4e-2)):
            x1 = x_cpu.to(device=device, dtype=dt).requires_grad_(True)
            x2 = x_cpu.to(device=device, dtype=dt).requires_grad_(True)
            dy = dy_cpu.to(device=device, dtype=dt)
            y1 = _HoloEmaFn.apply(x1, ds, de)
            y2 = holo_ema_bank_ref(x2, cu)
            (y1 * dy).sum().backward()
            (y2 * dy).sum().backward()
            torch.testing.assert_close(y1, y2, rtol=rtol, atol=atol)
            torch.testing.assert_close(x1.grad, x2.grad, rtol=rtol, atol=atol)
        _VERIFIED_DEVICES.add(key)
        return True
    except Exception:
        _FORCE_REF = True
        return False
