"""SM90 Hopper Register-Halo 4-Tap Dynamic Short Convolution (`dynamic_sconv`, Area A4 Part B, sr-24).

Drop-in replacement for `model.dynamic_sconv` (`sr71::dyn_sconv` / `sr71::dyn_sconv_bwd`):
  - Exact same math and IEEE-754 precision (`enable_fp_fusion=False`, 0 ULP forward & `dx`, exact FP32 `d_static_w3`).
  - Forward (`_dyn_sconv_fwd_scan_kernel`): register-halo row scan with 3 preloaded lookback rows (`~1.03x` `X` HBM
    loads vs `4.0x` naive), fused `st_w + dyn_w` without `[4, N, C]` materialization or `dyn_w.float()` wrapper cast.
  - Backward (`_dyn_sconv_bwd_scan_kernel`): unified 6-tap register-halo scan (`X[r-3..r]` lookback + `GY[r..r+3]`
    and `DYN[r..r+3]` lookahead in registers -> `~1.03x` HBM reads vs `4.0x`, zero `[4, N, C]` workspace, warp-shuffle
    `DDYN[r, 0..3]` reduction with `0 B` shared memory at `num_warps=1`, single coalesced 4-tap `DDYN` row store, and
    per-CTA `DSW_PART[grid_n, 4, C]` static-tap reduction).
  - `torch.inference_mode()` safe (zero autograd context / zero saved tensors under `inference_mode` or `no_grad`).
  - Automatic works inside `1.2B` `inkling_ckpt._FULL_PRE` (`M.dynamic_sconv` patched before `M.compile_blocks()`).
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

_INV_SQRT9 = 1.0 / 3.0

# Runtime mode: 1 = SM90 Triton register-halo kernels (default), 0 = stock eager reference (for in-run parity / ABBA).
MODE = 1

# Candidate (ROWS, TILE_N, num_warps, num_stages) variants, all verified 0-spill on sm_90a ptxas.
FWD_VARIANTS = {
    "scan_r16_u4_w1":  (16, 4, 1, 2),
    "scan_r16_u4_w2":  (16, 4, 2, 2),
    "scan_r32_u4_w1":  (32, 4, 1, 2),
    "scan_r32_u8_w1":  (32, 8, 1, 2),
    "scan_r32_u4_w2":  (32, 4, 2, 2),
    "scan_r64_u4_w1":  (64, 4, 1, 2),
    "scan_r64_u8_w1":  (64, 8, 1, 2),
    "scan_r64_u4_w2":  (64, 4, 2, 2),
    "scan_r128_u4_w1": (128, 4, 1, 2),
    "scan_r128_u4_w2": (128, 4, 2, 2),
}

BWD_VARIANTS = {
    "scan_r16_u1_w1":  (16, 1, 1, 2),
    "scan_r16_u2_w2":  (16, 2, 2, 2),
    "scan_r32_u1_w1":  (32, 1, 1, 2),
    "scan_r32_u2_w1":  (32, 2, 1, 2),
    "scan_r32_u2_w2":  (32, 2, 2, 2),
    "scan_r64_u1_w1":  (64, 1, 1, 2),
    "scan_r64_u2_w1":  (64, 2, 1, 2),
    "scan_r64_u2_w2":  (64, 2, 2, 2),
    "scan_r128_u1_w1": (128, 1, 1, 2),
    "scan_r128_u2_w1": (128, 2, 1, 2),
    "scan_r128_u2_w2": (128, 2, 2, 2),
    "scan_r256_u1_w1": (256, 1, 1, 2),
    "scan_r256_u2_w2": (256, 2, 2, 2),
}

# Per-(N, num_heads, hd) or (num_heads, hd) selected variant names (populated by select_impl() before clock.init()).
FWD_IMPL: dict[tuple, str] = {}
BWD_IMPL: dict[tuple, str] = {}


def set_mode(mode: int) -> int:
    """Set `MODE` (`1` = SM90 Triton halo scan, `0` = stock eager custom_op reference)."""
    global MODE
    MODE = int(mode)
    return MODE


def _is_interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def _use_triton(x: torch.Tensor, hd: int) -> bool:
    if MODE == 0 or not _HAS_TRITON:
        return False
    if not (x.is_cuda or _is_interpret()):
        return False
    return hd in (16, 32, 64, 128, 256)


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _safe_mask_ptr(same: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if same.numel() == 0:
        return fallback, 0
    s = same if same.dtype == torch.float32 else same.float()
    return s, int(s.stride(0))


def _default_fwd_cfg(N: int, num_heads: int, hd: int) -> tuple[int, int, int, int]:
    nm = FWD_IMPL.get((int(N), int(num_heads), int(hd))) or FWD_IMPL.get((int(num_heads), int(hd)))
    if nm in FWD_VARIANTS:
        return FWD_VARIANTS[nm]
    return FWD_VARIANTS["scan_r64_u4_w1" if hd <= 64 else "scan_r64_u4_w2"]


def _default_bwd_cfg(N: int, num_heads: int, hd: int) -> tuple[int, int, int, int]:
    nm = BWD_IMPL.get((int(N), int(num_heads), int(hd))) or BWD_IMPL.get((int(num_heads), int(hd)))
    if nm in BWD_VARIANTS:
        return BWD_VARIANTS[nm]
    return BWD_VARIANTS["scan_r128_u2_w1" if hd <= 64 else "scan_r128_u2_w2"]


if _HAS_TRITON:
    @triton.jit
    def _load_vec(Ptr, row, stride_n, cols, N):
        v = (row >= 0) & (row < N)
        rc = tl.maximum(row, 0).to(tl.int64)
        return tl.load(Ptr + rc * stride_n + cols, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _load_same(S_ptr, idx, stride_s, lag: tl.constexpr, N):
        # same_lag[idx] is valid when 0 <= idx and idx + lag < N
        v = (idx >= 0) & (idx + lag < N)
        ic = tl.maximum(idx, 0).to(tl.int64)
        return tl.load(S_ptr + ic * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _load_dyn_tap(DYN_ptr, row, stride_dn, h_base, tap: tl.constexpr, N):
        v = (row >= 0) & (row < N)
        rc = tl.maximum(row, 0).to(tl.int64)
        return tl.load(DYN_ptr + rc * stride_dn + h_base + tap, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _dyn_sconv_fwd_scan_kernel(
        X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_dn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        cols = pid_h * HD + tl.arange(0, HD)
        h_base = pid_h * 4

        st0 = tl.load(SW_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(SW_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(SW_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(SW_ptr + 3 * C + cols).to(tl.float32)

        r0 = pid_n * ROWS
        xm3 = _load_vec(X_ptr, r0 - 3, stride_xn, cols, N)
        xm2 = _load_vec(X_ptr, r0 - 2, stride_xn, cols, N)
        xm1 = _load_vec(X_ptr, r0 - 1, stride_xn, cols, N)

        for blk in tl.range(0, ROWS // TILE_N):
            base_r = r0 + blk * TILE_N
            for sub in tl.static_range(0, TILE_N):
                r = base_r + sub
                vr = r < N
                x0 = _load_vec(X_ptr, r, stride_xn, cols, N)
                d0 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 0, N)
                d1 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 1, N)
                d2 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 2, N)
                d3 = _load_dyn_tap(DYN_ptr, r, stride_dn, h_base, 3, N)

                s1 = _load_same(S1_ptr, r - 1, stride_s1, 1, N)
                s2 = _load_same(S2_ptr, r - 2, stride_s2, 2, N)
                s3 = _load_same(S3_ptr, r - 3, stride_s3, 3, N)

                y = x0 * (st0 + d0)
                y = y + (xm1 * s1) * (st1 + d1)
                y = y + (xm2 * s2) * (st2 + d2)
                y = y + (xm3 * s3) * (st3 + d3)
                out = (y + x0) * inv_sqrt9
                tl.store(
                    OUT_ptr + r.to(tl.int64) * stride_on + cols,
                    out.to(OUT_ptr.dtype.element_ty),
                    mask=vr,
                )
                xm3 = xm2
                xm2 = xm1
                xm1 = x0

    @triton.jit
    def _dyn_sconv_bwd_scan_kernel(
        GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DDYN_ptr, DSW_PART_ptr,
        stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
        stride_dxn, stride_ddn,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        cols = pid_h * HD + tl.arange(0, HD)
        h_base = pid_h * 4
        k4 = tl.arange(0, 4)

        st0 = tl.load(SW_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(SW_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(SW_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(SW_ptr + 3 * C + cols).to(tl.float32)

        r0 = pid_n * ROWS
        # Lookback X halo (r0 - 3 .. r0 - 1)
        xm3 = _load_vec(X_ptr, r0 - 3, stride_xn, cols, N)
        xm2 = _load_vec(X_ptr, r0 - 2, stride_xn, cols, N)
        xm1 = _load_vec(X_ptr, r0 - 1, stride_xn, cols, N)

        # Lookahead GY halo (r0 .. r0 + 2), pre-scaled by 1/3
        g0 = _load_vec(GY_ptr, r0 + 0, stride_gn, cols, N) * inv_sqrt9
        gp1 = _load_vec(GY_ptr, r0 + 1, stride_gn, cols, N) * inv_sqrt9
        gp2 = _load_vec(GY_ptr, r0 + 2, stride_gn, cols, N) * inv_sqrt9

        # Lookahead DYN halo taps needed by future steps
        d0_0 = _load_dyn_tap(DYN_ptr, r0 + 0, stride_dn, h_base, 0, N)
        dp1_0 = _load_dyn_tap(DYN_ptr, r0 + 1, stride_dn, h_base, 0, N)
        dp1_1 = _load_dyn_tap(DYN_ptr, r0 + 1, stride_dn, h_base, 1, N)
        dp2_0 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 0, N)
        dp2_1 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 1, N)
        dp2_2 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 2, N)

        # Lookback SAME masks for dw1..dw3
        s1_m1 = _load_same(S1_ptr, r0 - 1, stride_s1, 1, N)
        s2_m2 = _load_same(S2_ptr, r0 - 2, stride_s2, 2, N)
        s2_m1 = _load_same(S2_ptr, r0 - 1, stride_s2, 2, N)
        s3_m3 = _load_same(S3_ptr, r0 - 3, stride_s3, 3, N)
        s3_m2 = _load_same(S3_ptr, r0 - 2, stride_s3, 3, N)
        s3_m1 = _load_same(S3_ptr, r0 - 1, stride_s3, 3, N)

        dst0 = tl.zeros([HD], dtype=tl.float32)
        dst1 = tl.zeros([HD], dtype=tl.float32)
        dst2 = tl.zeros([HD], dtype=tl.float32)
        dst3 = tl.zeros([HD], dtype=tl.float32)

        for blk in tl.range(0, ROWS // TILE_N):
            base_r = r0 + blk * TILE_N
            for sub in tl.static_range(0, TILE_N):
                r = base_r + sub
                vr = r < N

                x0 = _load_vec(X_ptr, r, stride_xn, cols, N)
                gp3 = _load_vec(GY_ptr, r + 3, stride_gn, cols, N) * inv_sqrt9
                dp3_0 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 0, N)
                dp3_1 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 1, N)
                dp3_2 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 2, N)
                dp3_3 = _load_dyn_tap(DYN_ptr, r + 3, stride_dn, h_base, 3, N)

                s1_0 = _load_same(S1_ptr, r, stride_s1, 1, N)
                s2_0 = _load_same(S2_ptr, r, stride_s2, 2, N)
                s3_0 = _load_same(S3_ptr, r, stride_s3, 3, N)

                dx = g0 + g0 * (st0 + d0_0)
                dx = dx + (gp1 * (st1 + dp1_1)) * s1_0
                dx = dx + (gp2 * (st2 + dp2_2)) * s2_0
                dx = dx + (gp3 * (st3 + dp3_3)) * s3_0
                tl.store(
                    DX_ptr + r.to(tl.int64) * stride_dxn + cols,
                    dx.to(DX_ptr.dtype.element_ty),
                    mask=vr,
                )

                dw0 = g0 * x0
                dw1 = g0 * (xm1 * s1_m1)
                dw2 = g0 * (xm2 * s2_m2)
                dw3 = g0 * (xm3 * s3_m3)

                dst0 += dw0
                dst1 += dw1
                dst2 += dw2
                dst3 += dw3

                if JOIN_SUM:
                    dw4 = tl.reshape(tl.join(tl.join(dw0, dw2), tl.join(dw1, dw3)), [HD, 4])
                    dd_row = tl.sum(dw4, axis=0)
                else:
                    dd_row = tl.where(
                        k4 == 0, tl.sum(dw0, axis=0),
                        tl.where(
                            k4 == 1, tl.sum(dw1, axis=0),
                            tl.where(k4 == 2, tl.sum(dw2, axis=0), tl.sum(dw3, axis=0)),
                        ),
                    )
                tl.store(
                    DDYN_ptr + r.to(tl.int64) * stride_ddn + h_base + k4,
                    dd_row.to(DDYN_ptr.dtype.element_ty),
                    mask=vr,
                )

                xm3 = xm2
                xm2 = xm1
                xm1 = x0
                g0 = gp1
                gp1 = gp2
                gp2 = gp3
                d0_0 = dp1_0
                dp1_0 = dp2_0
                dp1_1 = dp2_1
                dp2_0 = dp3_0
                dp2_1 = dp3_1
                dp2_2 = dp3_2
                s1_m1 = s1_0
                s2_m2 = s2_m1
                s2_m1 = s2_0
                s3_m3 = s3_m2
                s3_m2 = s3_m1
                s3_m1 = s3_0

        base_dsw = pid_n.to(tl.int64) * (4 * C) + cols
        tl.store(DSW_PART_ptr + base_dsw + 0 * C, dst0)
        tl.store(DSW_PART_ptr + base_dsw + 1 * C, dst1)
        tl.store(DSW_PART_ptr + base_dsw + 2 * C, dst2)
        tl.store(DSW_PART_ptr + base_dsw + 3 * C, dst3)

    PTX_AUDIT_CONFIGS = (
        [
            (f"dyn_fwd_{nm}_hd{hd}", _dyn_sconv_fwd_scan_kernel, {"ROWS": r, "TILE_N": tn, "HD": hd}, nw, ns)
            for hd in (64, 128)
            for nm, (r, tn, nw, ns) in FWD_VARIANTS.items()
        ]
        + [
            (
                f"dyn_bwd_{nm}_hd{hd}",
                _dyn_sconv_bwd_scan_kernel,
                {"ROWS": r, "TILE_N": tn, "HD": hd, "JOIN_SUM": 1 if nw > 1 else 0},
                nw,
                ns,
            )
            for hd in (64, 128)
            for nm, (r, tn, nw, ns) in BWD_VARIANTS.items()
        ]
    )


def _taps_eager(dyn_w: torch.Tensor, static_w3: torch.Tensor, N: int, C: int, KV: int) -> torch.Tensor:
    hd = C // KV
    st_w = static_w3.squeeze(1).float().T.view(1, KV, hd, 4)
    dw4 = dyn_w.float().view(N, KV, 1, 4)
    return (st_w + dw4).permute(3, 0, 1, 2).reshape(4, N, C)


def _eager_fwd(
    x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    xf = x.float()
    w = _taps_eager(dyn_w, static_w3, N, C, num_heads)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * _INV_SQRT9).to(x.dtype)


def _eager_bwd(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    g = gy.float() * _INV_SQRT9
    w = _taps_eager(dyn_w, static_w3, N, C, num_heads)
    dx = g + g * w[0]
    dw = torch.empty(4, N, C, dtype=torch.float32, device=x.device)
    torch.mul(g, xf, out=dw[0])
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] += (g[lag:] * w[lag, lag:]) * same
            dw[lag, :lag] = 0
            torch.mul(g[lag:], xf[:-lag] * same, out=dw[lag, lag:])
        else:
            dw[lag] = 0
    d_dyn = dw.view(4, N, num_heads, C // num_heads).sum(-1).permute(1, 2, 0).reshape(dyn_w.shape)
    d_st = dw.sum(1).view(static_w3.shape).to(static_w3.dtype)
    return dx.to(x.dtype), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()


def _triton_fwd_launch(
    x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    num_heads: int, cfg: tuple[int, int, int, int] | None = None,
) -> torch.Tensor:
    N, C = x.shape
    hd = C // num_heads
    x2 = _prep_2d(x)
    d2 = _prep_2d(dyn_w.reshape(N, num_heads * 4))
    sw = static_w3.reshape(4, C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    out = torch.empty_like(x2)
    rows, tile_n, nw, ns = cfg if cfg is not None else _default_fwd_cfg(N, num_heads, hd)
    grid = (triton.cdiv(N, rows), num_heads)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    _dyn_sconv_fwd_scan_kernel[grid](
        x2, d2, sw, s1_p, s2_p, s3_p, out,
        x2.stride(0), d2.stride(0), st1, st2, st3, out.stride(0),
        N, C, _INV_SQRT9,
        ROWS=rows, TILE_N=tile_n, HD=hd,
        num_warps=nw, num_stages=ns,
        **extra,
    )
    return out


def _triton_bwd_launch(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    num_heads: int, cfg: tuple[int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    hd = C // num_heads
    g2 = _prep_2d(gy)
    x2 = _prep_2d(x)
    d2 = _prep_2d(dyn_w.reshape(N, num_heads * 4))
    sw = static_w3.reshape(4, C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    rows, tile_n, nw, ns = cfg if cfg is not None else _default_bwd_cfg(N, num_heads, hd)
    n_chunks = triton.cdiv(N, rows)
    dx = torch.empty_like(x2)
    ddyn = torch.empty((N, num_heads * 4), dtype=dyn_w.dtype, device=x.device)
    dsw_part = torch.empty((n_chunks, 4, C), dtype=torch.float32, device=x.device)
    grid = (n_chunks, num_heads)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    _dyn_sconv_bwd_scan_kernel[grid](
        g2, x2, d2, sw, s1_p, s2_p, s3_p,
        dx, ddyn, dsw_part,
        g2.stride(0), x2.stride(0), d2.stride(0), st1, st2, st3,
        dx.stride(0), ddyn.stride(0),
        N, C, _INV_SQRT9,
        ROWS=rows, TILE_N=tile_n, HD=hd, JOIN_SUM=(1 if nw > 1 else 0),
        num_warps=nw, num_stages=ns,
        **extra,
    )
    d_st = dsw_part.sum(dim=0).reshape(static_w3.shape).to(static_w3.dtype).contiguous()
    return dx, ddyn.reshape(dyn_w.shape), d_st


@torch.library.custom_op("sr71::dyn_sconv", mutates_args=())
def dyn_sconv_fwd(
    x: torch.Tensor,
    dyn_w: torch.Tensor,
    static_w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0 or C == 0:
        return x.clone()
    hd = C // num_heads
    if not _use_triton(x, hd):
        return _eager_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)
    return _triton_fwd_launch(x, dyn_w, static_w3, same1, same2, same3, num_heads)


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


@torch.library.custom_op("sr71::dyn_sconv_bwd", mutates_args=())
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
    N, C = x.shape
    if N == 0 or C == 0:
        return (
            torch.zeros_like(x),
            torch.zeros_like(dyn_w).contiguous(),
            torch.zeros_like(static_w3).contiguous(),
        )
    hd = C // num_heads
    if not _use_triton(x, hd):
        return _eager_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads)
    return _triton_bwd_launch(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads)


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return (
        torch.empty_like(x),
        torch.empty_like(dyn_w).contiguous(),
        torch.empty_like(static_w3).contiguous(),
    )


def _setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_backward, setup_context=_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in for `model.dynamic_sconv`: `(dyn_conv(x, dyn_in) + x) / sqrt(9)`, isolated per document."""
    N, C = x.shape
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    if MODE == 0:
        dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
        return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt))
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        if N == 0 or C == 0:
            return x.clone()
        hd = C // num_heads
        if not _use_triton(x, hd):
            return _eager_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)
        return _triton_fwd_launch(x, dyn_w, static_w3, same1, same2, same3, num_heads)
    return dyn_sconv_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)


def select_impl(
    device: torch.device,
    shapes: list[tuple],
    N: int = 65536,
    iters: int = 20,
) -> tuple[dict[tuple, str], dict[tuple, str], list[str]]:
    """Micro-benchmark FWD_VARIANTS & BWD_VARIANTS vs stock eager on `device` before `clock.init()`.

    `shapes` accepts either `(num_heads, hd)` (using `N`) or `(N_i, num_heads, hd)` tuples.
    """
    fwd_choice: dict[tuple, str] = {}
    bwd_choice: dict[tuple, str] = {}
    lines: list[str] = []
    if not (_HAS_TRITON and device.type == "cuda"):
        return fwd_choice, bwd_choice, lines

    gen = torch.Generator(device="cpu").manual_seed(20261204)
    for item in shapes:
        if len(item) == 3:
            N_cur, num_heads, hd = int(item[0]), int(item[1]), int(item[2])
        else:
            N_cur, num_heads, hd = int(N), int(item[0]), int(item[1])
        key3 = (N_cur, num_heads, hd)
        key2 = (num_heads, hd)
        C = num_heads * hd
        try:
            x = torch.randn(N_cur, C, generator=gen).to(device=device, dtype=torch.bfloat16)
            gy = torch.randn(N_cur, C, generator=gen).to(device=device, dtype=torch.bfloat16)
            dyn_w = torch.randn(N_cur, num_heads * 4, generator=gen).to(device=device, dtype=torch.bfloat16)
            dyn_w_f = dyn_w.float().view(N_cur, num_heads, 1, 4).contiguous()
            sw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)
            seg = torch.cumsum((torch.rand(N_cur, generator=gen) < 1.0 / 512.0).long(), dim=0).to(device)
            s1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1)
            s2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1)
            s3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1)

            # Reference outputs & eager timing
            y_ref = _eager_fwd(x, dyn_w_f, sw, s1, s2, s3, num_heads)
            dx_ref, dd_ref_f, ds_ref = _eager_bwd(gy, x, dyn_w_f, sw, s1, s2, s3, num_heads)
            dd_ref = dd_ref_f.to(torch.bfloat16).reshape(N_cur, num_heads * 4)

            def _bench(fn):
                for _ in range(3):
                    fn()
                torch.cuda.synchronize(device)
                st_ev, en_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ts = []
                for _ in range(iters):
                    st_ev.record()
                    fn()
                    en_ev.record()
                    en_ev.synchronize()
                    ts.append(st_ev.elapsed_time(en_ev))
                ts.sort()
                return ts[len(ts) // 2]

            t_fwd_eager = _bench(lambda: _eager_fwd(x, dyn_w.float().view(N_cur, num_heads, 1, 4), sw, s1, s2, s3, num_heads))
            t_bwd_eager = _bench(lambda: _eager_bwd(gy, x, dyn_w_f, sw, s1, s2, s3, num_heads))

            fwd_res = []
            for nm, cfg in FWD_VARIANTS.items():
                y_c = _triton_fwd_launch(x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)
                nbad = int((y_c != y_ref).sum().item())
                ok = (nbad == 0)
                t_ms = _bench(lambda cfg=cfg: _triton_fwd_launch(x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg))
                fwd_res.append((t_ms, nm, ok, nbad))
            ok_fwd = sorted(r for r in fwd_res if r[2])
            if ok_fwd:
                fwd_choice[key3] = ok_fwd[0][1]
                fwd_choice.setdefault(key2, ok_fwd[0][1])
                best_f = ok_fwd[0][0]
            else:
                best_f = float("nan")
            lines.append(
                f"[dyn_sconv_fwd] N={N_cur} KV={num_heads} hd={hd} pick={fwd_choice.get(key3, 'FALLBACK')} "
                f"{best_f:.3f}ms vs eager {t_fwd_eager:.3f}ms ({t_fwd_eager / max(best_f, 1e-6):.2f}x) | "
                + " ".join(f"{nm}={t:.3f}" + ("" if ok else f"(BAD:{nb})") for t, nm, ok, nb in fwd_res)
            )

            bwd_res = []
            for nm, cfg in BWD_VARIANTS.items():
                dx_c, dd_c, ds_c = _triton_bwd_launch(gy, x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)
                nbad_dx = int((dx_c != dx_ref).sum().item())
                e_dd = ((dd_c.float() - dd_ref.float()).norm() / dd_ref.float().norm().clamp(min=1e-12)).item()
                e_ds = ((ds_c.float() - ds_ref.float()).norm() / ds_ref.float().norm().clamp(min=1e-12)).item()
                ok = (nbad_dx == 0) and (e_dd < 1e-3) and (e_ds < 1e-5)
                t_ms = _bench(lambda cfg=cfg: _triton_bwd_launch(gy, x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg))
                bwd_res.append((t_ms, nm, ok, nbad_dx, e_dd, e_ds))
            ok_bwd = sorted(r for r in bwd_res if r[2])
            if ok_bwd:
                bwd_choice[key3] = ok_bwd[0][1]
                bwd_choice.setdefault(key2, ok_bwd[0][1])
                best_b = ok_bwd[0][0]
            else:
                best_b = float("nan")
            lines.append(
                f"[dyn_sconv_bwd] N={N_cur} KV={num_heads} hd={hd} pick={bwd_choice.get(key3, 'FALLBACK')} "
                f"{best_b:.3f}ms vs eager {t_bwd_eager:.3f}ms ({t_bwd_eager / max(best_b, 1e-6):.2f}x) | "
                + " ".join(
                    f"{nm}={t:.3f}" + ("" if ok else f"(BAD dx={nb} dd={edd:.0e} ds={eds:.0e})")
                    for t, nm, ok, nb, edd, eds in bwd_res
                )
            )
            del x, gy, dyn_w, dyn_w_f, sw, seg, s1, s2, s3, y_ref, dx_ref, dd_ref_f, dd_ref, ds_ref
        except Exception as e:
            lines.append(f"[dyn_sconv] N={N_cur} KV={num_heads} hd={hd} bench error {type(e).__name__}: {str(e)[:200]}")
    return fwd_choice, bwd_choice, lines


def patch(M):
    """Swap `M.dynamic_sconv` before `M.compile_blocks()`."""
    M.dynamic_sconv = dynamic_sconv
    return M
