"""Single-kernel SM90 Triton 4-tap dynamic short convolution for Inkling 2 Mini (Group D `sr-56`, `#b0ac77a` / `#8081b9c`).

Replaces the 4-lag Python `F.pad` + `[4, N, C]` HBM temporary sequence on Full-32K K/V with:
  1. BF16 Tensor-Core `dyn_in @ w_proj.T` projection producing `dyn_w: fp32[N, KV, 4]`.
  2. Single SM90 Triton forward kernel (`_dyn_sconv_fwd_kernel`, zero `[4, N, C]` or `F.pad` temporaries).
  3. Single SM90 Triton backward kernel (`_dyn_sconv_bwd_kernel`, zero atomics, int64 row indexing) + `self_check`.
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
        X, DYN_W, ST_W, SAME1, SAME2, SAME3, DOC_START, OUT,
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
        C64 = tl.full([], C, dtype=tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_n = offs_n < N
        mask_d = offs_d < HD
        cols64 = (pid_kv * HD + offs_d).to(tl.int64)
        offs_n64 = offs_n.to(tl.int64)

        st0 = tl.load(ST_W + 0 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)
        st1 = tl.load(ST_W + 1 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)
        st2 = tl.load(ST_W + 2 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)
        st3 = tl.load(ST_W + 3 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)

        dw_base = (offs_n64 * KV + pid_kv) * 4
        dw0 = tl.load(DYN_W + dw_base + 0, mask=mask_n, other=0.0).to(tl.float32)
        dw1 = tl.load(DYN_W + dw_base + 1, mask=mask_n, other=0.0).to(tl.float32)
        dw2 = tl.load(DYN_W + dw_base + 2, mask=mask_n, other=0.0).to(tl.float32)
        dw3 = tl.load(DYN_W + dw_base + 3, mask=mask_n, other=0.0).to(tl.float32)

        if HAS_DOC_START:
            ds = tl.load(DOC_START + offs_n64, mask=mask_n, other=N).to(tl.int32)
            m1 = tl.where(mask_n & ((offs_n - 1) >= ds), 1.0, 0.0)
            m2 = tl.where(mask_n & ((offs_n - 2) >= ds), 1.0, 0.0)
            m3 = tl.where(mask_n & ((offs_n - 3) >= ds), 1.0, 0.0)
        else:
            m1 = tl.load(SAME1 + tl.maximum(offs_n - 1, 0), mask=mask_n & (offs_n >= 1), other=0.0).to(tl.float32)
            m2 = tl.load(SAME2 + tl.maximum(offs_n - 2, 0), mask=mask_n & (offs_n >= 2), other=0.0).to(tl.float32)
            m3 = tl.load(SAME3 + tl.maximum(offs_n - 3, 0), mask=mask_n & (offs_n >= 3), other=0.0).to(tl.float32)

        mask_0 = mask_n[:, None] & mask_d[None, :]
        x0 = tl.load(X + offs_n64[:, None] * C64 + cols64[None, :], mask=mask_0, other=0.0).to(tl.float32)
        y = x0 * (st0[None, :] + dw0[:, None])

        p1 = tl.maximum(offs_n - 1, 0).to(tl.int64)
        x1 = tl.load(X + p1[:, None] * C64 + cols64[None, :], mask=(mask_n & (offs_n >= 1))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        y = y + (x1 * m1[:, None]) * (st1[None, :] + dw1[:, None])

        p2 = tl.maximum(offs_n - 2, 0).to(tl.int64)
        x2 = tl.load(X + p2[:, None] * C64 + cols64[None, :], mask=(mask_n & (offs_n >= 2))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        y = y + (x2 * m2[:, None]) * (st2[None, :] + dw2[:, None])

        p3 = tl.maximum(offs_n - 3, 0).to(tl.int64)
        x3 = tl.load(X + p3[:, None] * C64 + cols64[None, :], mask=(mask_n & (offs_n >= 3))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        y = y + (x3 * m3[:, None]) * (st3[None, :] + dw3[:, None])

        out = (y + x0) * (1.0 / 3.0)
        tl.store(OUT + offs_n64[:, None] * C64 + cols64[None, :], out.to(OUT.dtype.element_ty), mask=mask_0)

    @triton.jit
    def _dyn_sconv_bwd_kernel(
        GY, X, DYN_W, ST_W, SAME1, SAME2, SAME3, DOC_START,
        DX, D_DYN_PART, D_ST_PART,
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
        C64 = tl.full([], C, dtype=tl.int64)
        N64 = tl.full([], N, dtype=tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_n = offs_n < N
        mask_d = offs_d < HD
        cols64 = (pid_kv * HD + offs_d).to(tl.int64)
        offs_n64 = offs_n.to(tl.int64)
        mask_0 = mask_n[:, None] & mask_d[None, :]

        st0 = tl.load(ST_W + 0 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)
        st1 = tl.load(ST_W + 1 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)
        st2 = tl.load(ST_W + 2 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)
        st3 = tl.load(ST_W + 3 * C + cols64, mask=mask_d, other=0.0).to(tl.float32)

        g0 = tl.load(GY + offs_n64[:, None] * C64 + cols64[None, :], mask=mask_0, other=0.0).to(tl.float32) * (1.0 / 3.0)
        x0 = tl.load(X + offs_n64[:, None] * C64 + cols64[None, :], mask=mask_0, other=0.0).to(tl.float32)
        p0 = g0 * x0
        dd_base = ((pid_d.to(tl.int64) * N64 + offs_n64) * KV + pid_kv) * 4
        st_part_base = pid_n.to(tl.int64) * (4 * C64)
        tl.store(D_DYN_PART + dd_base + 0, tl.sum(p0, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 0 * C64 + cols64, tl.sum(p0, axis=0), mask=mask_d)

        if HAS_DOC_START:
            ds_n = tl.load(DOC_START + offs_n64, mask=mask_n, other=N).to(tl.int32)
            mf1 = tl.where(mask_n & ((offs_n - 1) >= ds_n), 1.0, 0.0)
            mf2 = tl.where(mask_n & ((offs_n - 2) >= ds_n), 1.0, 0.0)
            mf3 = tl.where(mask_n & ((offs_n - 3) >= ds_n), 1.0, 0.0)
        else:
            mf1 = tl.load(SAME1 + tl.maximum(offs_n - 1, 0), mask=mask_n & (offs_n >= 1), other=0.0).to(tl.float32)
            mf2 = tl.load(SAME2 + tl.maximum(offs_n - 2, 0), mask=mask_n & (offs_n >= 2), other=0.0).to(tl.float32)
            mf3 = tl.load(SAME3 + tl.maximum(offs_n - 3, 0), mask=mask_n & (offs_n >= 3), other=0.0).to(tl.float32)

        pm1 = tl.maximum(offs_n - 1, 0).to(tl.int64)
        x_m1 = tl.load(X + pm1[:, None] * C64 + cols64[None, :], mask=(mask_n & (offs_n >= 1))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        p1 = g0 * (x_m1 * mf1[:, None])
        tl.store(D_DYN_PART + dd_base + 1, tl.sum(p1, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 1 * C64 + cols64, tl.sum(p1, axis=0), mask=mask_d)

        pm2 = tl.maximum(offs_n - 2, 0).to(tl.int64)
        x_m2 = tl.load(X + pm2[:, None] * C64 + cols64[None, :], mask=(mask_n & (offs_n >= 2))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        p2 = g0 * (x_m2 * mf2[:, None])
        tl.store(D_DYN_PART + dd_base + 2, tl.sum(p2, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 2 * C64 + cols64, tl.sum(p2, axis=0), mask=mask_d)

        pm3 = tl.maximum(offs_n - 3, 0).to(tl.int64)
        x_m3 = tl.load(X + pm3[:, None] * C64 + cols64[None, :], mask=(mask_n & (offs_n >= 3))[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
        p3 = g0 * (x_m3 * mf3[:, None])
        tl.store(D_DYN_PART + dd_base + 3, tl.sum(p3, axis=1), mask=mask_n)
        tl.store(D_ST_PART + st_part_base + 3 * C64 + cols64, tl.sum(p3, axis=0), mask=mask_d)

        dw0 = tl.load(DYN_W + (offs_n64 * KV + pid_kv) * 4 + 0, mask=mask_n, other=0.0).to(tl.float32)
        dx = g0 + g0 * (st0[None, :] + dw0[:, None])

        v1 = mask_n & ((offs_n + 1) < N)
        v2 = mask_n & ((offs_n + 2) < N)
        v3 = mask_n & ((offs_n + 3) < N)
        pp1 = tl.minimum(offs_n + 1, N - 1).to(tl.int64)
        pp2 = tl.minimum(offs_n + 2, N - 1).to(tl.int64)
        pp3 = tl.minimum(offs_n + 3, N - 1).to(tl.int64)

        if HAS_DOC_START:
            ds_p1 = tl.load(DOC_START + pp1, mask=v1, other=N).to(tl.int32)
            ds_p2 = tl.load(DOC_START + pp2, mask=v2, other=N).to(tl.int32)
            ds_p3 = tl.load(DOC_START + pp3, mask=v3, other=N).to(tl.int32)
            mb1 = tl.where(v1 & (offs_n >= ds_p1), 1.0, 0.0)
            mb2 = tl.where(v2 & (offs_n >= ds_p2), 1.0, 0.0)
            mb3 = tl.where(v3 & (offs_n >= ds_p3), 1.0, 0.0)
        else:
            mb1 = tl.load(SAME1 + offs_n64, mask=v1, other=0.0).to(tl.float32)
            mb2 = tl.load(SAME2 + offs_n64, mask=v2, other=0.0).to(tl.float32)
            mb3 = tl.load(SAME3 + offs_n64, mask=v3, other=0.0).to(tl.float32)

        g_p1 = tl.load(GY + pp1[:, None] * C64 + cols64[None, :], mask=v1[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * (1.0 / 3.0)
        dw_p1 = tl.load(DYN_W + (pp1 * KV + pid_kv) * 4 + 1, mask=v1, other=0.0).to(tl.float32)
        dx = dx + (g_p1 * (st1[None, :] + dw_p1[:, None])) * mb1[:, None]

        g_p2 = tl.load(GY + pp2[:, None] * C64 + cols64[None, :], mask=v2[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * (1.0 / 3.0)
        dw_p2 = tl.load(DYN_W + (pp2 * KV + pid_kv) * 4 + 2, mask=v2, other=0.0).to(tl.float32)
        dx = dx + (g_p2 * (st2[None, :] + dw_p2[:, None])) * mb2[:, None]

        g_p3 = tl.load(GY + pp3[:, None] * C64 + cols64[None, :], mask=v3[:, None] & mask_d[None, :], other=0.0).to(tl.float32) * (1.0 / 3.0)
        dw_p3 = tl.load(DYN_W + (pp3 * KV + pid_kv) * 4 + 3, mask=v3, other=0.0).to(tl.float32)
        dx = dx + (g_p3 * (st3[None, :] + dw_p3[:, None])) * mb3[:, None]

        tl.store(DX + offs_n64[:, None] * C64 + cols64[None, :], dx.to(DX.dtype.element_ty), mask=mask_0)


def _cpu_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
             same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return x.clone()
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
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype).contiguous()


def _cpu_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
             same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int):
    N, C = x.shape
    if N == 0:
        return torch.zeros_like(x), torch.zeros_like(dyn_w), torch.zeros_like(static_w3)
    hd = C // num_heads
    xf = x.float()
    g = gy.float() * (1.0 / 3.0)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w.float().view(N, num_heads, 1, 4)).permute(3, 0, 1, 4).reshape(4, N, C) if False else (
        st_w + dyn_w.float().view(N, num_heads, 1, 4)
    ).permute(3, 0, 1, 2).reshape(4, N, C)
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
    return dx.to(x.dtype).contiguous(), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()


def _launch_fwd(x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                same1: torch.Tensor | None, same2: torch.Tensor | None, same3: torch.Tensor | None,
                doc_start: torch.Tensor | None, num_heads: int) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return x.clone()
    hd = C // num_heads
    xc = x.contiguous()
    dwc = dyn_w.float().contiguous()
    stc = static_w3.float().reshape(4, C).contiguous()
    out = torch.empty_like(xc)
    BLOCK_N = 16 if (not x.is_cuda) else 32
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
        num_warps=4 if (not x.is_cuda) else 8, num_stages=1,
    )
    return out


def _launch_bwd(gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
                same1: torch.Tensor | None, same2: torch.Tensor | None, same3: torch.Tensor | None,
                doc_start: torch.Tensor | None, num_heads: int):
    N, C = x.shape
    if N == 0:
        return torch.zeros_like(x), torch.zeros_like(dyn_w), torch.zeros_like(static_w3)
    hd = C // num_heads
    gyc = gy.contiguous()
    xc = x.contiguous()
    dwc = dyn_w.float().contiguous()
    stc = static_w3.float().reshape(4, C).contiguous()
    BLOCK_N = 16 if (not x.is_cuda) else 32
    BLOCK_HD = min(64, max(16, triton.next_power_of_2(hd)))
    num_n = triton.cdiv(N, BLOCK_N)
    num_d = triton.cdiv(hd, BLOCK_HD)
    dx = torch.empty_like(xc)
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
        num_warps=4 if (not x.is_cuda) else 8, num_stages=1,
    )
    d_dyn = d_dyn_part[0] if num_d == 1 else d_dyn_part.sum(0)
    d_st = d_st_part.sum(0).view(static_w3.shape).to(static_w3.dtype)
    return dx, d_dyn.reshape(dyn_w.shape).to(dyn_w.dtype).contiguous(), d_st.contiguous()


@torch.library.custom_op("sr56::dyn_sconv_fwd", mutates_args=())
def dyn_sconv_fwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    if _use_triton(x):
        return _launch_fwd(x, dyn_w, static_w3, same1, same2, same3, None, num_heads)
    return _cpu_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr56::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if _use_triton(x):
        return _launch_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, None, num_heads)
    return _cpu_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads)


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(dyn_w.shape, dtype=dyn_w.dtype, device=dyn_w.device),
        torch.empty(static_w3.shape, dtype=static_w3.dtype, device=static_w3.device),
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


def dynamic_sconv(
    x: torch.Tensor,
    dyn_in: torch.Tensor,
    static_w3: torch.Tensor,
    w_proj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    """Drop-in replacement for `dynamic_sconv`: `(dyn_conv(x, dyn_in) + x) / 3`."""
    N = x.shape[0]
    dt = torch.bfloat16 if (x.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else dyn_in.dtype
    w_dt = w_proj if w_proj.dtype == dt else w_proj.to(dt)
    in_dt = dyn_in if dyn_in.dtype == dt else dyn_in.to(dt)
    dyn_w = F.linear(in_dt, w_dt).float().view(N, num_heads, 1, 4)
    return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)


def patch(M):
    M.dynamic_sconv = dynamic_sconv
    return M


def self_check(device: torch.device, num_heads: int = 4, head_dim: int = 64) -> bool:
    if not (_HAS_TRITON and (device.type == "cuda" or _is_interpret())):
        return True
    try:
        N, KV, hd = 35, int(num_heads), int(head_dim)
        C = KV * hd
        dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        tol = 3e-2 if dt == torch.bfloat16 else 2e-4
        g = torch.Generator(device="cpu").manual_seed(4646)
        x0 = torch.randn((N, C), generator=g).to(device=device, dtype=dt)
        dw0 = (torch.randn((N, KV, 1, 4), generator=g) * 0.2).to(device=device, dtype=torch.float32)
        st0 = (torch.randn((4, 1, C), generator=g) * 0.2).to(device=device, dtype=torch.float32)
        dy = torch.randn((N, C), generator=g).to(device=device, dtype=dt)
        ds = torch.zeros((N,), dtype=torch.int32, device=device)
        ds[16:] = 16
        pos = torch.arange(N, dtype=torch.int32, device=device)
        s1 = ((pos[1:] - 1) >= ds[1:]).to(torch.float32).unsqueeze(-1)
        s2 = ((pos[2:] - 2) >= ds[2:]).to(torch.float32).unsqueeze(-1)
        s3 = ((pos[3:] - 3) >= ds[3:]).to(torch.float32).unsqueeze(-1)

        xa = x0.clone().requires_grad_(True)
        dwa = dw0.clone().requires_grad_(True)
        sta = st0.clone().requires_grad_(True)
        ya = dyn_sconv_fwd(xa, dwa, sta, s1, s2, s3, KV)
        (ya.float() * dy.float()).sum().backward()

        yb = _cpu_fwd(x0, dw0, st0, s1, s2, s3, KV)
        dxb, ddynb, dstb = _cpu_bwd(dy, x0, dw0, st0, s1, s2, s3, KV)
        for ta, tb in ((ya, yb), (xa.grad, dxb), (dwa.grad, ddynb), (sta.grad, dstb)):
            if not torch.isfinite(ta).all():
                return False
            if (ta.float() - tb.float()).abs().max().item() > tol:
                return False
        return True
    except Exception:
        return False
