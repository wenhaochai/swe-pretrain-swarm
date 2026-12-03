"""Single-kernel SM90 Triton 4-tap dynamic short convolution for Inkling 2 Mini (Group D, sr-56, #b0ac77a / #8081b9c).

Replaces the owner's `dynamic_sconv` (`model.py:149-175`) and the 4-lag Python `F.pad` + `[4, N, C]` HBM temporary
sequence inside `sr71::dyn_sconv` with:
  1. BF16 Tensor-Core `dyn_in @ w_proj.T` projection producing `dyn_w: fp32[N, KV, 4]`.
  2. One SM90 Triton forward kernel (`_dyn_sconv_fwd_kernel`) computing
     `((sum_{lag=0..3} (static_w3[lag, c] + dyn_w[n, h, lag]) * x[n - lag, c] * valid_lag + x[n, c]) / 3).to(x.dtype)`
     with zero `[4, N, C]` or `F.pad` intermediate allocations.
  3. One SM90 Triton backward kernel (`_dyn_sconv_bwd_kernel`) computing `dx`, `d_dyn` (exact intra-CTA channel sum
     when `hd <= 128`), and deterministic per-CTA partial sums `d_st_part` reduced via `.sum(0)` (zero atomics).

Supports both:
  - `inkling_dyn_sconv.patch(M)` — zero-signature-change drop-in for `M.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)` (safe before or after `M.compile_blocks()`).
  - `inkling_dyn_sconv.dyn_sconv_triton(x, dyn_in, static_w3, w_proj, doc_start, num_heads)` — direct `doc_start: int32[N]` entry point (`#8081b9c` Item 1b, zero `same1..3` tensors).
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
    _HAS_TRITON = False


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


_DUMMY_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _dummy_1(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    t = _DUMMY_CACHE.get(key)
    if t is None:
        t = torch.zeros(1, device=device, dtype=dtype)
        _DUMMY_CACHE[key] = t
    return t


def _safe_vec(t: torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
    if t.numel() == 0:
        return _dummy_1(t.device, dtype or t.dtype)
    out = t.reshape(-1)
    if dtype is not None and out.dtype != dtype:
        out = out.to(dtype)
    return out.contiguous()


if _HAS_TRITON:
    @triton.jit
    def _dyn_sconv_fwd_kernel(
        X,
        DYN_W,
        ST_W,
        SAME1,
        SAME2,
        SAME3,
        DOC_START,
        OUT,
        N,
        KV: tl.constexpr,
        HD: tl.constexpr,
        HAS_DOC_START: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        pid_d = tl.program_id(2)

        C: tl.constexpr = KV * HD
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_n = offs_n < N
        mask_d = offs_d < HD
        cols = pid_kv * HD + offs_d

        st0 = tl.load(ST_W + 0 * C + cols, mask=mask_d, other=0.0).to(tl.float32)
        st1 = tl.load(ST_W + 1 * C + cols, mask=mask_d, other=0.0).to(tl.float32)
        st2 = tl.load(ST_W + 2 * C + cols, mask=mask_d, other=0.0).to(tl.float32)
        st3 = tl.load(ST_W + 3 * C + cols, mask=mask_d, other=0.0).to(tl.float32)

        dw_base = (offs_n * KV + pid_kv) * 4
        dw0 = tl.load(DYN_W + dw_base + 0, mask=mask_n, other=0.0).to(tl.float32)
        dw1 = tl.load(DYN_W + dw_base + 1, mask=mask_n, other=0.0).to(tl.float32)
        dw2 = tl.load(DYN_W + dw_base + 2, mask=mask_n, other=0.0).to(tl.float32)
        dw3 = tl.load(DYN_W + dw_base + 3, mask=mask_n, other=0.0).to(tl.float32)

        if HAS_DOC_START:
            ds = tl.load(DOC_START + offs_n, mask=mask_n, other=N).to(tl.int32)
            m1 = tl.where(mask_n & ((offs_n - 1) >= ds), 1.0, 0.0)
            m2 = tl.where(mask_n & ((offs_n - 2) >= ds), 1.0, 0.0)
            m3 = tl.where(mask_n & ((offs_n - 3) >= ds), 1.0, 0.0)
        else:
            m1 = tl.load(SAME1 + (offs_n - 1), mask=mask_n & (offs_n >= 1), other=0.0).to(tl.float32)
            m2 = tl.load(SAME2 + (offs_n - 2), mask=mask_n & (offs_n >= 2), other=0.0).to(tl.float32)
            m3 = tl.load(SAME3 + (offs_n - 3), mask=mask_n & (offs_n >= 3), other=0.0).to(tl.float32)

        mask_0 = mask_n[:, None] & mask_d[None, :]
        x0 = tl.load(X + offs_n[:, None] * C + cols[None, :], mask=mask_0, other=0.0).to(tl.float32)
        y = x0 * (st0[None, :] + dw0[:, None])

        mask_1 = (mask_n & (offs_n >= 1))[:, None] & mask_d[None, :]
        x1 = tl.load(X + (offs_n - 1)[:, None] * C + cols[None, :], mask=mask_1, other=0.0).to(tl.float32)
        y = y + (x1 * m1[:, None]) * (st1[None, :] + dw1[:, None])

        mask_2 = (mask_n & (offs_n >= 2))[:, None] & mask_d[None, :]
        x2 = tl.load(X + (offs_n - 2)[:, None] * C + cols[None, :], mask=mask_2, other=0.0).to(tl.float32)
        y = y + (x2 * m2[:, None]) * (st2[None, :] + dw2[:, None])

        mask_3 = (mask_n & (offs_n >= 3))[:, None] & mask_d[None, :]
        x3 = tl.load(X + (offs_n - 3)[:, None] * C + cols[None, :], mask=mask_3, other=0.0).to(tl.float32)
        y = y + (x3 * m3[:, None]) * (st3[None, :] + dw3[:, None])

        out = (y + x0) * (1.0 / 3.0)
        tl.store(OUT + offs_n[:, None] * C + cols[None, :], out.to(OUT.dtype.element_ty), mask=mask_0)

    @triton.jit
    def _dyn_sconv_bwd_kernel(
        GY,
        X,
        DYN_W,
        ST_W,
        SAME1,
        SAME2,
        SAME3,
        DOC_START,
        DX,
        D_DYN_PART,
        D_ST_PART,
        N,
        KV: tl.constexpr,
        HD: tl.constexpr,
        HAS_DOC_START: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        pid_d = tl.program_id(2)

        C: tl.constexpr = KV * HD
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_n = offs_n < N
        mask_d = offs_d < HD
        cols = pid_kv * HD + offs_d
        mask_0 = mask_n[:, None] & mask_d[None, :]

        st0 = tl.load(ST_W + 0 * C + cols, mask=mask_d, other=0.0).to(tl.float32)
        st1 = tl.load(ST_W + 1 * C + cols, mask=mask_d, other=0.0).to(tl.float32)
        st2 = tl.load(ST_W + 2 * C + cols, mask=mask_d, other=0.0).to(tl.float32)
        st3 = tl.load(ST_W + 3 * C + cols, mask=mask_d, other=0.0).to(tl.float32)

        # --- Part A: output-row n reductions for d_dyn and d_st_part (sequential lag lifetimes -> low REG) ---
        g0 = tl.load(GY + offs_n[:, None] * C + cols[None, :], mask=mask_0, other=0.0).to(tl.float32) * (1.0 / 3.0)
        x0 = tl.load(X + offs_n[:, None] * C + cols[None, :], mask=mask_0, other=0.0).to(tl.float32)
        p0 = g0 * x0
        dd_base = ((pid_d * N + offs_n) * KV + pid_kv) * 4
        st_part_base = pid_n * (4 * C)
        tl.store(D_DYN_PART + dd_base + 0, tl.sum(p0, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 0 * C + cols, tl.sum(p0, axis=0), mask=mask_d)

        if HAS_DOC_START:
            ds_n = tl.load(DOC_START + offs_n, mask=mask_n, other=N).to(tl.int32)
            mf1 = tl.where(mask_n & ((offs_n - 1) >= ds_n), 1.0, 0.0)
            mf2 = tl.where(mask_n & ((offs_n - 2) >= ds_n), 1.0, 0.0)
            mf3 = tl.where(mask_n & ((offs_n - 3) >= ds_n), 1.0, 0.0)
        else:
            mf1 = tl.load(SAME1 + (offs_n - 1), mask=mask_n & (offs_n >= 1), other=0.0).to(tl.float32)
            mf2 = tl.load(SAME2 + (offs_n - 2), mask=mask_n & (offs_n >= 2), other=0.0).to(tl.float32)
            mf3 = tl.load(SAME3 + (offs_n - 3), mask=mask_n & (offs_n >= 3), other=0.0).to(tl.float32)

        x_m1 = tl.load(X + (offs_n - 1)[:, None] * C + cols[None, :], mask=(mask_n & (offs_n >= 1))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        p1 = g0 * (x_m1 * mf1[:, None])
        tl.store(D_DYN_PART + dd_base + 1, tl.sum(p1, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 1 * C + cols, tl.sum(p1, axis=0), mask=mask_d)

        x_m2 = tl.load(X + (offs_n - 2)[:, None] * C + cols[None, :], mask=(mask_n & (offs_n >= 2))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        p2 = g0 * (x_m2 * mf2[:, None])
        tl.store(D_DYN_PART + dd_base + 2, tl.sum(p2, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 2 * C + cols, tl.sum(p2, axis=0), mask=mask_d)

        x_m3 = tl.load(X + (offs_n - 3)[:, None] * C + cols[None, :], mask=(mask_n & (offs_n >= 3))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        p3 = g0 * (x_m3 * mf3[:, None])
        tl.store(D_DYN_PART + dd_base + 3, tl.sum(p3, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 3 * C + cols, tl.sum(p3, axis=0), mask=mask_d)

        # --- Part B: input-row n gradient dx ---
        dw0 = tl.load(DYN_W + (offs_n * KV + pid_kv) * 4 + 0, mask=mask_n, other=0.0).to(tl.float32)
        dx = g0 + g0 * (st0[None, :] + dw0[:, None])

        v1 = mask_n & ((offs_n + 1) < N)
        v2 = mask_n & ((offs_n + 2) < N)
        v3 = mask_n & ((offs_n + 3) < N)

        if HAS_DOC_START:
            ds_p1 = tl.load(DOC_START + (offs_n + 1), mask=v1, other=N).to(tl.int32)
            ds_p2 = tl.load(DOC_START + (offs_n + 2), mask=v2, other=N).to(tl.int32)
            ds_p3 = tl.load(DOC_START + (offs_n + 3), mask=v3, other=N).to(tl.int32)
            mb1 = tl.where(v1 & (offs_n >= ds_p1), 1.0, 0.0)
            mb2 = tl.where(v2 & (offs_n >= ds_p2), 1.0, 0.0)
            mb3 = tl.where(v3 & (offs_n >= ds_p3), 1.0, 0.0)
        else:
            mb1 = tl.load(SAME1 + offs_n, mask=v1, other=0.0).to(tl.float32)
            mb2 = tl.load(SAME2 + offs_n, mask=v2, other=0.0).to(tl.float32)
            mb3 = tl.load(SAME3 + offs_n, mask=v3, other=0.0).to(tl.float32)

        g_p1 = tl.load(GY + (offs_n + 1)[:, None] * C + cols[None, :], mask=v1[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * (1.0 / 3.0)
        dw_p1 = tl.load(DYN_W + ((offs_n + 1) * KV + pid_kv) * 4 + 1, mask=v1, other=0.0).to(tl.float32)
        dx = dx + (g_p1 * (st1[None, :] + dw_p1[:, None])) * mb1[:, None]

        g_p2 = tl.load(GY + (offs_n + 2)[:, None] * C + cols[None, :], mask=v2[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * (1.0 / 3.0)
        dw_p2 = tl.load(DYN_W + ((offs_n + 2) * KV + pid_kv) * 4 + 2, mask=v2, other=0.0).to(tl.float32)
        dx = dx + (g_p2 * (st2[None, :] + dw_p2[:, None])) * mb2[:, None]

        g_p3 = tl.load(GY + (offs_n + 3)[:, None] * C + cols[None, :], mask=v3[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * (1.0 / 3.0)
        dw_p3 = tl.load(DYN_W + ((offs_n + 3) * KV + pid_kv) * 4 + 3, mask=v3, other=0.0).to(tl.float32)
        dx = dx + (g_p3 * (st3[None, :] + dw_p3[:, None])) * mb3[:, None]

        tl.store(DX + offs_n[:, None] * C + cols[None, :], dx.to(DX.dtype.element_ty), mask=mask_0)


def _cpu_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
             same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return torch.empty((N, C), dtype=x.dtype, device=x.device)
    hd = C // num_heads
    xf = x.float()
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w.float().view(N, num_heads, 1, 4)).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1.float().view(-1, 1), (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2.float().view(-1, 1), (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3.float().view(-1, 1), (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def _cpu_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
             same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int):
    N, C = x.shape
    if N == 0:
        return (
            torch.zeros((N, C), dtype=x.dtype, device=x.device),
            torch.zeros(tuple(dyn_w.shape), dtype=dyn_w.dtype, device=dyn_w.device),
            torch.zeros(tuple(static_w3.shape), dtype=static_w3.dtype, device=static_w3.device),
        )
    hd = C // num_heads
    xf = x.float()
    g = gy.float() * (1.0 / 3.0)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w.float().view(N, num_heads, 1, 4)).permute(3, 0, 1, 2).reshape(4, N, C)
    dx = g + g * w[0]
    dw = torch.empty(4, N, C, dtype=torch.float32, device=x.device)
    torch.mul(g, xf, out=dw[0])
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            s = same.float().view(-1, 1)
            dx[:-lag] += (g[lag:] * w[lag, lag:]) * s
            dw[lag, :lag] = 0.0
            torch.mul(g[lag:], xf[:-lag] * s, out=dw[lag, lag:])
        else:
            dw[lag] = 0.0
    d_dyn = dw.view(4, N, num_heads, hd).sum(-1).permute(1, 2, 0).reshape(dyn_w.shape)
    d_st = dw.sum(1).view(static_w3.shape).to(static_w3.dtype)
    return dx.to(x.dtype), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()


def _launch_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                same1: torch.Tensor | None, same2: torch.Tensor | None, same3: torch.Tensor | None,
                doc_start: torch.Tensor | None, num_heads: int) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return torch.empty((N, C), dtype=x.dtype, device=x.device)
    hd = C // num_heads
    xc = x.contiguous()
    dwc = dyn_w.float().contiguous()
    stc = static_w3.float().reshape(4, C).contiguous()
    out = torch.empty((N, C), dtype=x.dtype, device=x.device)
    BLOCK_N = 32
    BLOCK_HD = min(64, max(16, triton.next_power_of_2(hd)))
    grid = (triton.cdiv(N, BLOCK_N), num_heads, triton.cdiv(hd, BLOCK_HD))
    has_ds = doc_start is not None
    if has_ds:
        s1 = s2 = s3 = _dummy_1(x.device, torch.float32)
        ds = _safe_vec(doc_start, torch.int32)
    else:
        assert same1 is not None and same2 is not None and same3 is not None
        s1 = _safe_vec(same1, torch.float32)
        s2 = _safe_vec(same2, torch.float32)
        s3 = _safe_vec(same3, torch.float32)
        ds = _dummy_1(x.device, torch.int32)
    _dyn_sconv_fwd_kernel[grid](
        xc, dwc, stc, s1, s2, s3, ds, out,
        N, KV=num_heads, HD=hd, HAS_DOC_START=has_ds,
        BLOCK_N=BLOCK_N, BLOCK_HD=BLOCK_HD,
        num_warps=8, num_stages=1,
    )
    return out


def _launch_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                same1: torch.Tensor | None, same2: torch.Tensor | None, same3: torch.Tensor | None,
                doc_start: torch.Tensor | None, num_heads: int):
    N, C = x.shape
    if N == 0:
        return (
            torch.zeros((N, C), dtype=x.dtype, device=x.device),
            torch.zeros(tuple(dyn_w.shape), dtype=dyn_w.dtype, device=dyn_w.device),
            torch.zeros(tuple(static_w3.shape), dtype=static_w3.dtype, device=static_w3.device),
        )
    hd = C // num_heads
    gyc = gy.contiguous()
    xc = x.contiguous()
    dwc = dyn_w.float().contiguous()
    stc = static_w3.float().reshape(4, C).contiguous()
    BLOCK_N = 32
    BLOCK_HD = min(64, max(16, triton.next_power_of_2(hd)))
    num_n = triton.cdiv(N, BLOCK_N)
    num_d = triton.cdiv(hd, BLOCK_HD)
    dx = torch.empty((N, C), dtype=x.dtype, device=x.device)
    d_dyn_part = torch.empty((num_d, N, num_heads, 4), dtype=torch.float32, device=x.device)
    d_st_part = torch.empty((num_n, 4, C), dtype=torch.float32, device=x.device)
    has_ds = doc_start is not None
    if has_ds:
        s1 = s2 = s3 = _dummy_1(x.device, torch.float32)
        ds = _safe_vec(doc_start, torch.int32)
    else:
        assert same1 is not None and same2 is not None and same3 is not None
        s1 = _safe_vec(same1, torch.float32)
        s2 = _safe_vec(same2, torch.float32)
        s3 = _safe_vec(same3, torch.float32)
        ds = _dummy_1(x.device, torch.int32)
    _dyn_sconv_bwd_kernel[(num_n, num_heads, num_d)](
        gyc, xc, dwc, stc, s1, s2, s3, ds, dx, d_dyn_part, d_st_part,
        N, KV=num_heads, HD=hd, HAS_DOC_START=has_ds,
        BLOCK_N=BLOCK_N, BLOCK_HD=BLOCK_HD,
        num_warps=8, num_stages=1,
    )
    d_dyn = d_dyn_part[0] if num_d == 1 else d_dyn_part.sum(0)
    d_st = d_st_part.sum(0).view(static_w3.shape).to(static_w3.dtype)
    return dx, d_dyn.reshape(dyn_w.shape).to(dyn_w.dtype).contiguous(), d_st.contiguous()


@torch.library.custom_op("sr56::dyn_sconv_fwd", mutates_args=())
def dyn_sconv_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                  same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int) -> torch.Tensor:
    if _use_triton(x):
        return _launch_fwd(x, dyn_w, static_w3, same1, same2, same3, None, num_heads)
    return _cpu_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads).contiguous()


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr56::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                  same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
                  num_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_triton(x):
        return _launch_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, None, num_heads)
    dx_c, dd_c, ds_c = _cpu_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads)
    return dx_c.contiguous(), dd_c.contiguous(), ds_c.contiguous()


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return (
        torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device),
        torch.empty(tuple(dyn_w.shape), dtype=dyn_w.dtype, device=dyn_w.device),
        torch.empty(tuple(static_w3.shape), dtype=static_w3.dtype, device=static_w3.device),
    )


def _setup_same(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _bwd_same(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_bwd_same, setup_context=_setup_same)


@torch.library.custom_op("sr56::dyn_sconv_doc_fwd", mutates_args=())
def dyn_sconv_doc_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                      doc_start: torch.Tensor, num_heads: int) -> torch.Tensor:
    if _use_triton(x):
        return _launch_fwd(x, dyn_w, static_w3, None, None, None, doc_start, num_heads)
    N = x.shape[0]
    idx = torch.arange(N, device=x.device, dtype=torch.int64)
    ds = doc_start.to(torch.int64).reshape(-1)
    s1 = ((idx[1:] - 1) >= ds[1:]).to(torch.float32).unsqueeze(1) if N > 1 else x.new_zeros((0, 1), dtype=torch.float32)
    s2 = ((idx[2:] - 2) >= ds[2:]).to(torch.float32).unsqueeze(1) if N > 2 else x.new_zeros((0, 1), dtype=torch.float32)
    s3 = ((idx[3:] - 3) >= ds[3:]).to(torch.float32).unsqueeze(1) if N > 3 else x.new_zeros((0, 1), dtype=torch.float32)
    return _cpu_fwd(x, dyn_w, static_w3, s1, s2, s3, num_heads).contiguous()


@dyn_sconv_doc_fwd.register_fake
def _(x, dyn_w, static_w3, doc_start, num_heads):
    return torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr56::dyn_sconv_doc_bwd", mutates_args=())
def dyn_sconv_doc_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                      doc_start: torch.Tensor, num_heads: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_triton(x):
        return _launch_bwd(gy, x, dyn_w, static_w3, None, None, None, doc_start, num_heads)
    N = x.shape[0]
    idx = torch.arange(N, device=x.device, dtype=torch.int64)
    ds = doc_start.to(torch.int64).reshape(-1)
    s1 = ((idx[1:] - 1) >= ds[1:]).to(torch.float32).unsqueeze(1) if N > 1 else x.new_zeros((0, 1), dtype=torch.float32)
    s2 = ((idx[2:] - 2) >= ds[2:]).to(torch.float32).unsqueeze(1) if N > 2 else x.new_zeros((0, 1), dtype=torch.float32)
    s3 = ((idx[3:] - 3) >= ds[3:]).to(torch.float32).unsqueeze(1) if N > 3 else x.new_zeros((0, 1), dtype=torch.float32)
    dx_c, dd_c, ds_c = _cpu_bwd(gy, x, dyn_w, static_w3, s1, s2, s3, num_heads)
    return dx_c.contiguous(), dd_c.contiguous(), ds_c.contiguous()


@dyn_sconv_doc_bwd.register_fake
def _(gy, x, dyn_w, static_w3, doc_start, num_heads):
    return (
        torch.empty((x.shape[0], x.shape[1]), dtype=x.dtype, device=x.device),
        torch.empty(tuple(dyn_w.shape), dtype=dyn_w.dtype, device=dyn_w.device),
        torch.empty(tuple(static_w3.shape), dtype=static_w3.dtype, device=static_w3.device),
    )


def _setup_doc(ctx, inputs, output):
    x, dyn_w, static_w3, doc_start, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, doc_start)
    ctx.num_heads = num_heads


def _bwd_doc(ctx, gy):
    x, dyn_w, static_w3, doc_start = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_doc_bwd(gy.contiguous(), x, dyn_w, static_w3, doc_start, ctx.num_heads)
    return dx, d_dyn, d_st, None, None


dyn_sconv_doc_fwd.register_autograd(_bwd_doc, setup_context=_setup_doc)


def dynamic_sconv(
    x: torch.Tensor, dyn_in: torch.Tensor, static_w3: torch.Tensor, w_proj: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    """Drop-in replacement for owner `dynamic_sconv` (`(dyn_conv(x, dyn_in) + x) / 3`)."""
    N = x.shape[0]
    work_dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = F.linear(dyn_in.to(work_dt), w_proj.to(work_dt)).float().view(N, num_heads, 1, 4)
    return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)


def dyn_sconv_triton(
    x: torch.Tensor, dyn_in: torch.Tensor, static_w3: torch.Tensor, w_proj: torch.Tensor,
    doc_start: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    """Direct `doc_start: int32[N]` entry point (`#8081b9c` Item 1b; zero `same1..3` tensors)."""
    N = x.shape[0]
    work_dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = F.linear(dyn_in.to(work_dt), w_proj.to(work_dt)).float().view(N, num_heads, 1, 4)
    return dyn_sconv_doc_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, doc_start, num_heads)


def patch(M):
    """Replace `M.dynamic_sconv` with the fused single-kernel SM90 Triton custom op."""
    M.dynamic_sconv = dynamic_sconv
    return M
