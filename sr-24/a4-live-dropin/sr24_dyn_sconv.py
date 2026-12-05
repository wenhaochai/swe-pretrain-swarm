"""Standalone Unified Area A4 Part B dynamic short convolution (`sr-24`, zero collision with `inkling_sconv`).

Fixes all `@nanotb-host` `#dbc99fe #25` review items:
1. `MODE = 0` (`ENABLED = False`) at import: importing `sr24_dyn_sconv` never alters `dynamic_sconv` for other sizes or
   kernel sets unless `set_enabled(True)` (or `MODE = 1`) is explicitly called. When `MODE == 0`, `dynamic_sconv`
   delegates directly to stock `inkling_sconv.dynamic_sconv` if loaded (or the exact stock eager/custom_op fallback).
2. Registers ONLY `sr24::dyn_sconv*` custom ops (`sr24::dyn_sconv`, `sr24::dyn_sconv_bwd`, `sr24::dyn_sconv_kv`,
   `sr24::dyn_sconv_kv_bwd`, `sr24::dyn_sconv_kv_packed`, `sr24::dyn_sconv_kv_packed_bwd`) — zero collision with
   stock `inkling_sconv`'s `sr71::dyn_sconv`, so both modules load cleanly in one Python process.
3. 100% deterministic backward (`0` `tl.atomic_add` anywhere): 2-launch architecture pairing 0-spill SM90a scan/pipe
   chunk kernels (`ROWS in {32, 64, 128, 256}`, `nw=1` `SHFL`-only `u1`/`u2_mr128` + `nw=2/4` `mr80`/`mr64`) with a
   fused L2 Triton deterministic pairwise reduction kernel (`_reduce_dsw_kv_kernel` / `_reduce_dsw_single_kernel`,
   zero `torch.zeros` memsets, zero `aten::sum`, zero `.clone()`).
4. Strict `select_impl`: verifies bitwise run-to-run determinism (`0` ULP across all outputs), `0`-ULP `y` & `dx`,
   `<= 1` BF16 ULP `ddyn`, `< 1e-5` `d_static_w`, checks defaults explicitly, and raises `RuntimeError` rather than
   falling back to an unchecked default if checks fail or raise.
"""
from __future__ import annotations

import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    import inkling_sconv as _STOCK_ISCONV
except ImportError:
    _STOCK_ISCONV = None

_INV_SQRT9 = 1.0 / 3.0

# Disabled at import (#dbc99fe #25 item 2): must be explicitly enabled via set_enabled(True) / MODE = 1.
MODE: int = 0
ENABLED: bool = False
USE_PAIRED_KV: bool = True
PACKED_KV_PROJ: int = -1
PACKED_MIN_N: int = 8192
USE_FUSED_DSW_REDUCE: bool = True


def set_enabled(flag: bool = True) -> None:
    """Explicitly enable (`MODE=1`) or disable (`MODE=0`) Area A4 Part B Triton kernels."""
    global MODE, ENABLED
    ENABLED = bool(flag)
    MODE = 1 if ENABLED else 0


FWD_VARIANTS: dict[str, tuple[int, int, int, int]] = {
    "scan_r16_u2_w1":  (16,  2, 1, 1),
    "scan_r16_u4_w1":  (16,  4, 1, 1),
    "scan_r32_u2_w1":  (32,  2, 1, 1),
    "scan_r32_u4_w1":  (32,  4, 1, 1),
    "scan_r32_u4_w2":  (32,  4, 2, 1),
    "scan_r32_u4_w4":  (32,  4, 4, 1),
    "scan_r64_u2_w1":  (64,  2, 1, 1),
    "scan_r64_u4_w1":  (64,  4, 1, 1),
    "scan_r64_u4_w2":  (64,  4, 2, 1),
    "scan_r64_u4_w4":  (64,  4, 4, 1),
    "scan_r128_u4_w1": (128, 4, 1, 1),
    "scan_r128_u4_w2": (128, 4, 2, 1),
    "scan_r128_u4_w4": (128, 4, 4, 1),
}

# Deterministic-only backward variants: (kind, ROWS, TILE_N, num_warps, num_stages, maxnreg)
# Zero atomics anywhere (#dbc99fe #25 item 4); every spec verified 0-spill on SM90a via cuobjdump + nvdisasm.
BWD_VARIANTS: dict[str, tuple[str, int, int, int, int, int]] = {
    "scan_r32_u1_w1":        ("scan", 32,  1, 1, 1, 0),
    "scan_r32_u1_w1_s2":     ("scan", 32,  1, 1, 2, 0),
    "scan_r64_u1_w1":        ("scan", 64,  1, 1, 1, 0),
    "scan_r128_u1_w1":       ("scan", 128, 1, 1, 1, 0),
    "scan_r256_u1_w1":       ("scan", 256, 1, 1, 1, 0),
    "scan_r64_u2_w1_mr128":  ("scan", 64,  2, 1, 1, 128),
    "scan_r128_u2_w1_mr128": ("scan", 128, 2, 1, 1, 128),
    "scan_r256_u2_w1_mr128": ("scan", 256, 2, 1, 1, 128),
    "scan_r64_u2_w2":        ("scan", 64,  2, 2, 1, 0),
    "scan_r64_u2_w2_mr80":   ("scan", 64,  2, 2, 1, 80),
    "scan_r128_u2_w2_mr80":  ("scan", 128, 2, 2, 1, 80),
    "scan_r256_u2_w2_mr80":  ("scan", 256, 2, 2, 1, 80),
    "scan_r64_u2_w4_mr64":   ("scan", 64,  2, 4, 1, 64),
    "scan_r128_u2_w4_mr64":  ("scan", 128, 2, 4, 1, 64),
    "scan_r256_u2_w4_mr64":  ("scan", 256, 2, 4, 1, 64),
    "pipe_r32_u1_w1":        ("pipe", 32,  1, 1, 1, 0),
    "pipe_r64_u1_w1":        ("pipe", 64,  1, 1, 1, 0),
    "pipe_r128_u1_w1":       ("pipe", 128, 1, 1, 1, 0),
    "pipe_r64_u1_w2_mr64":   ("pipe", 64,  1, 2, 2, 64),
    "pipe_r128_u1_w2_mr64":  ("pipe", 128, 1, 2, 2, 64),
    "pipe_r64_u1_w4_mr64":   ("pipe", 64,  1, 4, 2, 64),
    "pipe_r128_u1_w4_mr64":  ("pipe", 128, 1, 4, 2, 64),
    "pipe_r256_u1_w4_mr64":  ("pipe", 256, 1, 4, 2, 64),
}


def _unpack_bwd_cfg(cfg: tuple) -> tuple[str, int, int, int, int, int]:
    if len(cfg) == 6:
        kind, rows, tile_n, nw, ns, mr = cfg
        return str(kind), int(rows), int(tile_n), int(nw), int(ns), int(mr)
    raise ValueError(f"Invalid BWD_VARIANTS tuple {cfg!r}")


def _bwd_cfg_valid_for_hd(nw: int, mr: int, hd: int) -> bool:
    if nw * 32 > hd:
        return False
    if mr and mr <= 64 and nw * 32 != hd:
        return False
    return True


FWD_IMPL: dict[tuple, str] = {}
BWD_IMPL: dict[tuple, str] = {}

_DUMMY_MASKS: dict[tuple[str, int], torch.Tensor] = {}


def _is_interpret() -> bool:
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _dummy_mask(dev: torch.device) -> torch.Tensor:
    key = (dev.type, dev.index if dev.index is not None else -1)
    buf = _DUMMY_MASKS.get(key)
    if buf is None:
        buf = torch.zeros(1, dtype=torch.float32, device=dev)
        _DUMMY_MASKS[key] = buf
    return buf


def _safe_mask_ptr(same: torch.Tensor, ref: torch.Tensor) -> tuple[torch.Tensor, int]:
    if same.numel() == 0:
        return _dummy_mask(ref.device), 0
    s = same if same.dtype == torch.float32 else same.float()
    if s.ndim == 2 and s.shape[1] == 1:
        return s, s.stride(0)
    s = s.reshape(-1)
    return s, s.stride(0)


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _use_triton(x: torch.Tensor, hd: int) -> bool:
    if not _HAS_TRITON or MODE == 0:
        return False
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if hd not in (16, 32, 64, 128, 256):
        return False
    return x.is_cuda or _is_interpret()


def use_packed_kv_proj(N: int, num_heads: int, hd: int) -> bool:
    if MODE == 0 or not USE_PAIRED_KV or PACKED_KV_PROJ == 0:
        return False
    if PACKED_KV_PROJ == 1:
        return True
    sel = FWD_IMPL.get(("packed", int(N), int(num_heads), int(hd))) or FWD_IMPL.get(("packed", int(num_heads), int(hd)))
    if sel is not None:
        return sel == "1"
    return int(N) >= int(PACKED_MIN_N)


def _default_fwd_name(N: int, num_heads: int, hd: int, paired: bool = False) -> str:
    if paired:
        nm = (
            FWD_IMPL.get(("kv", int(N), int(num_heads), int(hd)))
            or FWD_IMPL.get(("kv", int(num_heads), int(hd)))
            or FWD_IMPL.get((int(N), int(num_heads), int(hd)))
            or FWD_IMPL.get((int(num_heads), int(hd)))
        )
    else:
        nm = FWD_IMPL.get((int(N), int(num_heads), int(hd))) or FWD_IMPL.get((int(num_heads), int(hd)))
    if nm is not None:
        if nm not in FWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv forward variant {nm!r}; expected one of {tuple(FWD_VARIANTS)}")
        return nm
    if paired:
        if hd >= 128:
            return "scan_r16_u4_w1" if int(N) <= 32768 else "scan_r32_u4_w1"
        return "scan_r16_u4_w1" if int(N) * int(num_heads) <= 131072 else "scan_r32_u4_w1"
    if hd >= 128:
        return "scan_r32_u4_w2" if int(N) >= 65536 else "scan_r16_u4_w1"
    return "scan_r32_u4_w1" if int(N) * int(num_heads) >= 200000 else "scan_r16_u4_w1"


def _default_fwd_cfg(N: int, num_heads: int, hd: int, paired: bool = False) -> tuple[int, int, int, int]:
    return FWD_VARIANTS[_default_fwd_name(N, num_heads, hd, paired=paired)]


def _default_bwd_name(N: int, num_heads: int, hd: int, paired: bool = False) -> str:
    if paired:
        nm = (
            BWD_IMPL.get(("kv", int(N), int(num_heads), int(hd)))
            or BWD_IMPL.get(("kv", int(num_heads), int(hd)))
            or BWD_IMPL.get((int(N), int(num_heads), int(hd)))
            or BWD_IMPL.get((int(num_heads), int(hd)))
        )
    else:
        nm = BWD_IMPL.get((int(N), int(num_heads), int(hd))) or BWD_IMPL.get((int(num_heads), int(hd)))
    if nm is not None:
        if nm not in BWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv backward variant {nm!r}; expected one of {tuple(BWD_VARIANTS)}")
        return nm
    # 100% deterministic default (zero atomics)
    if paired:
        if hd >= 128:
            return "scan_r128_u1_w1" if int(N) >= 16384 else "scan_r32_u1_w1"
        return "scan_r64_u1_w1" if int(N) * int(num_heads) >= 200000 else "scan_r32_u1_w1"
    if hd >= 128:
        return "scan_r64_u1_w1" if int(N) >= 16384 else "scan_r32_u1_w1"
    return "pipe_r64_u1_w1" if int(N) >= 65536 else "pipe_r32_u1_w1"


def _default_bwd_cfg(N: int, num_heads: int, hd: int, paired: bool = False) -> tuple:
    return BWD_VARIANTS[_default_bwd_name(N, num_heads, hd, paired=paired)]


_SUPPORTED_HDS = (16, 32, 64, 128, 256)


def _check_launch_shape(C: int, num_heads: int) -> int:
    if num_heads <= 0 or C <= 0 or C % num_heads != 0:
        raise ValueError(f"Unsupported dynamic_sconv shape C={C}, num_heads={num_heads}")
    hd = C // num_heads
    if hd not in _SUPPORTED_HDS:
        raise ValueError(f"Unsupported dynamic_sconv head_dim={hd}; expected one of {_SUPPORTED_HDS}")
    return hd


if _HAS_TRITON:
    @triton.jit
    def _load_vec(Ptr, row, stride_n, cols, N):
        v = (row >= 0) & (row < N)
        rc = tl.maximum(row, 0).to(tl.int64)
        return tl.load(Ptr + rc * stride_n + cols, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _load_same(S_ptr, idx, stride_s, lag: tl.constexpr, N):
        v = (idx >= 0) & (idx + lag < N)
        ic = tl.maximum(idx, 0).to(tl.int64)
        return tl.load(S_ptr + ic * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _load_dyn_tap(DYN_ptr, row, stride_dn, h_base, tap: tl.constexpr, N):
        v = (row >= 0) & (row < N)
        rc = tl.maximum(row, 0).to(tl.int64)
        return tl.load(DYN_ptr + rc * stride_dn + h_base + tap, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _emit_dw_ddyn(
        g, x0, xm1, xm2, xm3, s1, s2, s3,
        dst0, dst1, dst2, dst3,
        DDYN_ptr, row, stride_ddn, h_base, k4, vr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
    ):
        dw0 = g * x0
        dw1 = g * (xm1 * s1)
        dw2 = g * (xm2 * s2)
        dw3 = g * (xm3 * s3)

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
            DDYN_ptr + row.to(tl.int64) * stride_ddn + h_base + k4,
            dd_row.to(DDYN_ptr.dtype.element_ty),
            mask=vr,
        )
        return dst0, dst1, dst2, dst3

    @triton.jit
    def _write_dsw(
        DSW_ptr, pid_n, tap_base: tl.constexpr, n_taps_total: tl.constexpr,
        C, cols, dst0, dst1, dst2, dst3,
    ):
        p_base = DSW_ptr + pid_n.to(tl.int64) * (n_taps_total * C) + tap_base * C + cols
        tl.store(p_base + 0 * C, dst0)
        tl.store(p_base + 1 * C, dst1)
        tl.store(p_base + 2 * C, dst2)
        tl.store(p_base + 3 * C, dst3)

    @triton.jit
    def _reduce_dsw_single_kernel(
        DSW_PART_ptr, OUT_ptr,
        n_chunks, C,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m_c = cols < C
        stride_chunk = 4 * C
        base = DSW_PART_ptr + pid_t * C + cols
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        idx = 0
        while idx + 4 <= n_chunks:
            v0 = tl.load(base + (idx + 0) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            v1 = tl.load(base + (idx + 1) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            v2 = tl.load(base + (idx + 2) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            v3 = tl.load(base + (idx + 3) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            acc += (v0 + v1) + (v2 + v3)
            idx += 4
        while idx < n_chunks:
            acc += tl.load(base + idx * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            idx += 1
        tl.store(OUT_ptr + pid_t * C + cols, acc.to(OUT_ptr.dtype.element_ty), mask=m_c)

    @triton.jit
    def _reduce_dsw_kv_kernel(
        DSW_PART_ptr, KOUT_ptr, VOUT_ptr,
        n_chunks, C,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m_c = cols < C
        stride_chunk = 8 * C
        base = DSW_PART_ptr + pid_t * C + cols
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        idx = 0
        while idx + 4 <= n_chunks:
            v0 = tl.load(base + (idx + 0) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            v1 = tl.load(base + (idx + 1) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            v2 = tl.load(base + (idx + 2) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            v3 = tl.load(base + (idx + 3) * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            acc += (v0 + v1) + (v2 + v3)
            idx += 4
        while idx < n_chunks:
            acc += tl.load(base + idx * stride_chunk, mask=m_c, other=0.0).to(tl.float32)
            idx += 1
        if pid_t < 4:
            tl.store(KOUT_ptr + pid_t * C + cols, acc.to(KOUT_ptr.dtype.element_ty), mask=m_c)
        else:
            tl.store(VOUT_ptr + (pid_t - 4) * C + cols, acc.to(VOUT_ptr.dtype.element_ty), mask=m_c)

    @triton.jit
    def _dyn_sconv_fwd_scan_body(
        pid_n, pid_h,
        X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_dn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
    ):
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
    def _dyn_sconv_fwd_scan_kernel(
        X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_xn, stride_dn, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
    ):
        _dyn_sconv_fwd_scan_body(
            tl.program_id(0), tl.program_id(1),
            X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
            stride_xn, stride_dn, stride_s1, stride_s2, stride_s3, stride_on,
            N, C, inv_sqrt9, ROWS=ROWS, TILE_N=TILE_N, HD=HD,
        )

    @triton.jit
    def _dyn_sconv_kv_fwd_scan_kernel(
        KX_ptr, KDYN_ptr, KSW_ptr, KOUT_ptr,
        VX_ptr, VDYN_ptr, VSW_ptr, VOUT_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        stride_kxn, stride_kdn, stride_kon,
        stride_vxn, stride_vdn, stride_von,
        stride_s1, stride_s2, stride_s3,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_kv = tl.program_id(2)
        if pid_kv == 0:
            _dyn_sconv_fwd_scan_body(
                pid_n, pid_h,
                KX_ptr, KDYN_ptr, KSW_ptr, S1_ptr, S2_ptr, S3_ptr, KOUT_ptr,
                stride_kxn, stride_kdn, stride_s1, stride_s2, stride_s3, stride_kon,
                N, C, inv_sqrt9, ROWS=ROWS, TILE_N=TILE_N, HD=HD,
            )
        else:
            _dyn_sconv_fwd_scan_body(
                pid_n, pid_h,
                VX_ptr, VDYN_ptr, VSW_ptr, S1_ptr, S2_ptr, S3_ptr, VOUT_ptr,
                stride_vxn, stride_vdn, stride_s1, stride_s2, stride_s3, stride_von,
                N, C, inv_sqrt9, ROWS=ROWS, TILE_N=TILE_N, HD=HD,
            )

    @triton.jit
    def _dyn_sconv_bwd_scan_body(
        pid_n, pid_h,
        GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DDYN_ptr, DSW_PART_ptr,
        stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
        stride_dxn, stride_ddn,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
        TAP_BASE: tl.constexpr,
        N_TAPS_TOTAL: tl.constexpr,
    ):
        cols = pid_h * HD + tl.arange(0, HD)
        h_base = pid_h * 4
        k4 = tl.arange(0, 4)

        st0 = tl.load(SW_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(SW_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(SW_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(SW_ptr + 3 * C + cols).to(tl.float32)

        r0 = pid_n * ROWS
        xm3 = _load_vec(X_ptr, r0 - 3, stride_xn, cols, N)
        xm2 = _load_vec(X_ptr, r0 - 2, stride_xn, cols, N)
        xm1 = _load_vec(X_ptr, r0 - 1, stride_xn, cols, N)

        g0 = _load_vec(GY_ptr, r0 + 0, stride_gn, cols, N) * inv_sqrt9
        gp1 = _load_vec(GY_ptr, r0 + 1, stride_gn, cols, N) * inv_sqrt9
        gp2 = _load_vec(GY_ptr, r0 + 2, stride_gn, cols, N) * inv_sqrt9

        d0_0 = _load_dyn_tap(DYN_ptr, r0 + 0, stride_dn, h_base, 0, N)
        dp1_0 = _load_dyn_tap(DYN_ptr, r0 + 1, stride_dn, h_base, 0, N)
        dp1_1 = _load_dyn_tap(DYN_ptr, r0 + 1, stride_dn, h_base, 1, N)
        dp2_0 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 0, N)
        dp2_1 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 1, N)
        dp2_2 = _load_dyn_tap(DYN_ptr, r0 + 2, stride_dn, h_base, 2, N)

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

                dst0, dst1, dst2, dst3 = _emit_dw_ddyn(
                    g0, x0, xm1, xm2, xm3, s1_m1, s2_m2, s3_m3,
                    dst0, dst1, dst2, dst3,
                    DDYN_ptr, r, stride_ddn, h_base, k4, vr,
                    HD=HD, JOIN_SUM=JOIN_SUM,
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

        _write_dsw(
            DSW_PART_ptr, pid_n, TAP_BASE, N_TAPS_TOTAL,
            C, cols, dst0, dst1, dst2, dst3,
        )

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
        _dyn_sconv_bwd_scan_body(
            tl.program_id(0), tl.program_id(1),
            GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
            DX_ptr, DDYN_ptr, DSW_PART_ptr,
            stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
            stride_dxn, stride_ddn,
            N, C, inv_sqrt9,
            ROWS=ROWS, TILE_N=TILE_N, HD=HD, JOIN_SUM=JOIN_SUM,
            TAP_BASE=0, N_TAPS_TOTAL=4,
        )

    @triton.jit
    def _dyn_sconv_kv_bwd_scan_kernel(
        KGY_ptr, KX_ptr, KDYN_ptr, KSW_ptr, KDX_ptr, KDDYN_ptr, KDSW_ptr,
        VGY_ptr, VX_ptr, VDYN_ptr, VSW_ptr, VDX_ptr, VDDYN_ptr, VDSW_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        stride_kgn, stride_kxn, stride_kdn, stride_kdxn, stride_kddn,
        stride_vgn, stride_vxn, stride_vdn, stride_vdxn, stride_vddn,
        stride_s1, stride_s2, stride_s3,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        TILE_N: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_kv = tl.program_id(2)
        if pid_kv == 0:
            _dyn_sconv_bwd_scan_body(
                pid_n, pid_h,
                KGY_ptr, KX_ptr, KDYN_ptr, KSW_ptr, S1_ptr, S2_ptr, S3_ptr,
                KDX_ptr, KDDYN_ptr, KDSW_ptr,
                stride_kgn, stride_kxn, stride_kdn, stride_s1, stride_s2, stride_s3,
                stride_kdxn, stride_kddn,
                N, C, inv_sqrt9,
                ROWS=ROWS, TILE_N=TILE_N, HD=HD, JOIN_SUM=JOIN_SUM,
                TAP_BASE=0, N_TAPS_TOTAL=8,
            )
        else:
            _dyn_sconv_bwd_scan_body(
                pid_n, pid_h,
                VGY_ptr, VX_ptr, VDYN_ptr, VSW_ptr, S1_ptr, S2_ptr, S3_ptr,
                VDX_ptr, VDDYN_ptr, VDSW_ptr,
                stride_vgn, stride_vxn, stride_vdn, stride_s1, stride_s2, stride_s3,
                stride_vdxn, stride_vddn,
                N, C, inv_sqrt9,
                ROWS=ROWS, TILE_N=TILE_N, HD=HD, JOIN_SUM=JOIN_SUM,
                TAP_BASE=4, N_TAPS_TOTAL=8,
            )

    @triton.jit
    def _dyn_sconv_bwd_pipe_body(
        pid_n, pid_h,
        GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DDYN_ptr, DSW_PART_ptr,
        stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
        stride_dxn, stride_ddn,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
        TAP_BASE: tl.constexpr,
        N_TAPS_TOTAL: tl.constexpr,
    ):
        cols = pid_h * HD + tl.arange(0, HD)
        h_base = pid_h * 4
        k4 = tl.arange(0, 4)

        st0 = tl.load(SW_ptr + 0 * C + cols).to(tl.float32)
        st1 = tl.load(SW_ptr + 1 * C + cols).to(tl.float32)
        st2 = tl.load(SW_ptr + 2 * C + cols).to(tl.float32)
        st3 = tl.load(SW_ptr + 3 * C + cols).to(tl.float32)

        r0 = pid_n * ROWS
        xm3 = _load_vec(X_ptr, r0 - 3, stride_xn, cols, N)
        xm2 = _load_vec(X_ptr, r0 - 2, stride_xn, cols, N)
        xm1 = _load_vec(X_ptr, r0 - 1, stride_xn, cols, N)

        dst0 = tl.zeros([HD], dtype=tl.float32)
        dst1 = tl.zeros([HD], dtype=tl.float32)
        dst2 = tl.zeros([HD], dtype=tl.float32)
        dst3 = tl.zeros([HD], dtype=tl.float32)

        # Prologue step 0 (t = r0)
        t0 = r0
        x0 = _load_vec(X_ptr, t0, stride_xn, cols, N)
        g = _load_vec(GY_ptr, t0, stride_gn, cols, N) * inv_sqrt9
        d0 = _load_dyn_tap(DYN_ptr, t0, stride_dn, h_base, 0, N)
        s1 = _load_same(S1_ptr, t0 - 1, stride_s1, 1, N)
        s2 = _load_same(S2_ptr, t0 - 2, stride_s2, 2, N)
        s3 = _load_same(S3_ptr, t0 - 3, stride_s3, 3, N)
        p0 = g + g * (st0 + d0)
        dst0, dst1, dst2, dst3 = _emit_dw_ddyn(
            g, x0, xm1, xm2, xm3, s1, s2, s3, dst0, dst1, dst2, dst3,
            DDYN_ptr, t0, stride_ddn, h_base, k4, t0 < N, HD=HD, JOIN_SUM=JOIN_SUM,
        )
        xm3, xm2, xm1 = xm2, xm1, x0

        # Prologue step 1 (t = r0 + 1)
        t1 = r0 + 1
        x0 = _load_vec(X_ptr, t1, stride_xn, cols, N)
        g = _load_vec(GY_ptr, t1, stride_gn, cols, N) * inv_sqrt9
        d0 = _load_dyn_tap(DYN_ptr, t1, stride_dn, h_base, 0, N)
        d1 = _load_dyn_tap(DYN_ptr, t1, stride_dn, h_base, 1, N)
        s1 = _load_same(S1_ptr, t1 - 1, stride_s1, 1, N)
        s2 = _load_same(S2_ptr, t1 - 2, stride_s2, 2, N)
        s3 = _load_same(S3_ptr, t1 - 3, stride_s3, 3, N)
        p1 = p0 + (g * (st1 + d1)) * s1
        p0 = g + g * (st0 + d0)
        dst0, dst1, dst2, dst3 = _emit_dw_ddyn(
            g, x0, xm1, xm2, xm3, s1, s2, s3, dst0, dst1, dst2, dst3,
            DDYN_ptr, t1, stride_ddn, h_base, k4, t1 < N, HD=HD, JOIN_SUM=JOIN_SUM,
        )
        xm3, xm2, xm1 = xm2, xm1, x0

        # Prologue step 2 (t = r0 + 2)
        t2 = r0 + 2
        x0 = _load_vec(X_ptr, t2, stride_xn, cols, N)
        g = _load_vec(GY_ptr, t2, stride_gn, cols, N) * inv_sqrt9
        d0 = _load_dyn_tap(DYN_ptr, t2, stride_dn, h_base, 0, N)
        d1 = _load_dyn_tap(DYN_ptr, t2, stride_dn, h_base, 1, N)
        d2 = _load_dyn_tap(DYN_ptr, t2, stride_dn, h_base, 2, N)
        s1 = _load_same(S1_ptr, t2 - 1, stride_s1, 1, N)
        s2 = _load_same(S2_ptr, t2 - 2, stride_s2, 2, N)
        s3 = _load_same(S3_ptr, t2 - 3, stride_s3, 3, N)
        p2 = p1 + (g * (st2 + d2)) * s2
        p1 = p0 + (g * (st1 + d1)) * s1
        p0 = g + g * (st0 + d0)
        dst0, dst1, dst2, dst3 = _emit_dw_ddyn(
            g, x0, xm1, xm2, xm3, s1, s2, s3, dst0, dst1, dst2, dst3,
            DDYN_ptr, t2, stride_ddn, h_base, k4, t2 < N, HD=HD, JOIN_SUM=JOIN_SUM,
        )
        xm3, xm2, xm1 = xm2, xm1, x0

        # Steady-state loop: t = r0 + 3 .. r0 + ROWS - 1
        for off in tl.range(3, ROWS):
            t = r0 + off
            r_dx = t - 3
            x0 = _load_vec(X_ptr, t, stride_xn, cols, N)
            g = _load_vec(GY_ptr, t, stride_gn, cols, N) * inv_sqrt9
            d0 = _load_dyn_tap(DYN_ptr, t, stride_dn, h_base, 0, N)
            d1 = _load_dyn_tap(DYN_ptr, t, stride_dn, h_base, 1, N)
            d2 = _load_dyn_tap(DYN_ptr, t, stride_dn, h_base, 2, N)
            d3 = _load_dyn_tap(DYN_ptr, t, stride_dn, h_base, 3, N)
            s1 = _load_same(S1_ptr, t - 1, stride_s1, 1, N)
            s2 = _load_same(S2_ptr, t - 2, stride_s2, 2, N)
            s3 = _load_same(S3_ptr, t - 3, stride_s3, 3, N)

            dx_out = p2 + (g * (st3 + d3)) * s3
            tl.store(
                DX_ptr + r_dx.to(tl.int64) * stride_dxn + cols,
                dx_out.to(DX_ptr.dtype.element_ty),
                mask=(r_dx < N),
            )
            p2 = p1 + (g * (st2 + d2)) * s2
            p1 = p0 + (g * (st1 + d1)) * s1
            p0 = g + g * (st0 + d0)

            dst0, dst1, dst2, dst3 = _emit_dw_ddyn(
                g, x0, xm1, xm2, xm3, s1, s2, s3, dst0, dst1, dst2, dst3,
                DDYN_ptr, t, stride_ddn, h_base, k4, t < N, HD=HD, JOIN_SUM=JOIN_SUM,
            )
            xm3, xm2, xm1 = xm2, xm1, x0

        # Epilogue drain 0: t = r0 + ROWS -> emits DX[r0 + ROWS - 3]
        te0 = r0 + ROWS
        re0 = te0 - 3
        g = _load_vec(GY_ptr, te0, stride_gn, cols, N) * inv_sqrt9
        d1 = _load_dyn_tap(DYN_ptr, te0, stride_dn, h_base, 1, N)
        d2 = _load_dyn_tap(DYN_ptr, te0, stride_dn, h_base, 2, N)
        d3 = _load_dyn_tap(DYN_ptr, te0, stride_dn, h_base, 3, N)
        s1 = _load_same(S1_ptr, te0 - 1, stride_s1, 1, N)
        s2 = _load_same(S2_ptr, te0 - 2, stride_s2, 2, N)
        s3 = _load_same(S3_ptr, te0 - 3, stride_s3, 3, N)
        dx_out = p2 + (g * (st3 + d3)) * s3
        tl.store(DX_ptr + re0.to(tl.int64) * stride_dxn + cols, dx_out.to(DX_ptr.dtype.element_ty), mask=(re0 < N))
        p2 = p1 + (g * (st2 + d2)) * s2
        p1 = p0 + (g * (st1 + d1)) * s1

        # Epilogue drain 1: t = r0 + ROWS + 1 -> emits DX[r0 + ROWS - 2]
        te1 = r0 + ROWS + 1
        re1 = te1 - 3
        g = _load_vec(GY_ptr, te1, stride_gn, cols, N) * inv_sqrt9
        d2 = _load_dyn_tap(DYN_ptr, te1, stride_dn, h_base, 2, N)
        d3 = _load_dyn_tap(DYN_ptr, te1, stride_dn, h_base, 3, N)
        s2 = _load_same(S2_ptr, te1 - 2, stride_s2, 2, N)
        s3 = _load_same(S3_ptr, te1 - 3, stride_s3, 3, N)
        dx_out = p2 + (g * (st3 + d3)) * s3
        tl.store(DX_ptr + re1.to(tl.int64) * stride_dxn + cols, dx_out.to(DX_ptr.dtype.element_ty), mask=(re1 < N))
        p2 = p1 + (g * (st2 + d2)) * s2

        # Epilogue drain 2: t = r0 + ROWS + 2 -> emits DX[r0 + ROWS - 1]
        te2 = r0 + ROWS + 2
        re2 = te2 - 3
        g = _load_vec(GY_ptr, te2, stride_gn, cols, N) * inv_sqrt9
        d3 = _load_dyn_tap(DYN_ptr, te2, stride_dn, h_base, 3, N)
        s3 = _load_same(S3_ptr, te2 - 3, stride_s3, 3, N)
        dx_out = p2 + (g * (st3 + d3)) * s3
        tl.store(DX_ptr + re2.to(tl.int64) * stride_dxn + cols, dx_out.to(DX_ptr.dtype.element_ty), mask=(re2 < N))

        _write_dsw(
            DSW_PART_ptr, pid_n, TAP_BASE, N_TAPS_TOTAL,
            C, cols, dst0, dst1, dst2, dst3,
        )

    @triton.jit
    def _dyn_sconv_bwd_pipe_kernel(
        GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
        DX_ptr, DDYN_ptr, DSW_PART_ptr,
        stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
        stride_dxn, stride_ddn,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
    ):
        _dyn_sconv_bwd_pipe_body(
            tl.program_id(0), tl.program_id(1),
            GY_ptr, X_ptr, DYN_ptr, SW_ptr, S1_ptr, S2_ptr, S3_ptr,
            DX_ptr, DDYN_ptr, DSW_PART_ptr,
            stride_gn, stride_xn, stride_dn, stride_s1, stride_s2, stride_s3,
            stride_dxn, stride_ddn,
            N, C, inv_sqrt9,
            ROWS=ROWS, HD=HD, JOIN_SUM=JOIN_SUM,
            TAP_BASE=0, N_TAPS_TOTAL=4,
        )

    @triton.jit
    def _dyn_sconv_kv_bwd_pipe_kernel(
        KGY_ptr, KX_ptr, KDYN_ptr, KSW_ptr, KDX_ptr, KDDYN_ptr, KDSW_ptr,
        VGY_ptr, VX_ptr, VDYN_ptr, VSW_ptr, VDX_ptr, VDDYN_ptr, VDSW_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        stride_kgn, stride_kxn, stride_kdn, stride_kdxn, stride_kddn,
        stride_vgn, stride_vxn, stride_vdn, stride_vdxn, stride_vddn,
        stride_s1, stride_s2, stride_s3,
        N, C, inv_sqrt9,
        ROWS: tl.constexpr,
        HD: tl.constexpr,
        JOIN_SUM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_kv = tl.program_id(2)
        if pid_kv == 0:
            _dyn_sconv_bwd_pipe_body(
                pid_n, pid_h,
                KGY_ptr, KX_ptr, KDYN_ptr, KSW_ptr, S1_ptr, S2_ptr, S3_ptr,
                KDX_ptr, KDDYN_ptr, KDSW_ptr,
                stride_kgn, stride_kxn, stride_kdn, stride_s1, stride_s2, stride_s3,
                stride_kdxn, stride_kddn,
                N, C, inv_sqrt9,
                ROWS=ROWS, HD=HD, JOIN_SUM=JOIN_SUM,
                TAP_BASE=0, N_TAPS_TOTAL=8,
            )
        else:
            _dyn_sconv_bwd_pipe_body(
                pid_n, pid_h,
                VGY_ptr, VX_ptr, VDYN_ptr, VSW_ptr, S1_ptr, S2_ptr, S3_ptr,
                VDX_ptr, VDDYN_ptr, VDSW_ptr,
                stride_vgn, stride_vxn, stride_vdn, stride_s1, stride_s2, stride_s3,
                stride_vdxn, stride_vddn,
                N, C, inv_sqrt9,
                ROWS=ROWS, HD=HD, JOIN_SUM=JOIN_SUM,
                TAP_BASE=4, N_TAPS_TOTAL=8,
            )

    PTX_AUDIT_CONFIGS = (
        [
            (f"dyn_fwd_{nm}_hd{hd}", _dyn_sconv_fwd_scan_kernel, {"ROWS": r, "TILE_N": tn, "HD": hd}, nw, ns, 0)
            for hd in (64, 128)
            for nm, (r, tn, nw, ns) in FWD_VARIANTS.items()
            if nw * 32 <= hd
        ]
        + [
            (f"dyn_kv_fwd_{nm}_hd{hd}", _dyn_sconv_kv_fwd_scan_kernel, {"ROWS": r, "TILE_N": tn, "HD": hd}, nw, ns, 0)
            for hd in (64, 128)
            for nm, (r, tn, nw, ns) in FWD_VARIANTS.items()
            if nw * 32 <= hd
        ]
        + [
            (
                f"dyn_bwd_{nm}_hd{hd}",
                _dyn_sconv_bwd_pipe_kernel if kind == "pipe" else _dyn_sconv_bwd_scan_kernel,
                (
                    {"ROWS": r, "HD": hd, "JOIN_SUM": 1 if nw > 1 else 0}
                    if kind == "pipe"
                    else {"ROWS": r, "TILE_N": tn, "HD": hd, "JOIN_SUM": 1 if nw > 1 else 0}
                ),
                nw,
                ns,
                _mr,
            )
            for hd in (64, 128)
            for nm, bcfg_ in BWD_VARIANTS.items()
            for kind, r, tn, nw, ns, _mr in (_unpack_bwd_cfg(bcfg_),)
            if _bwd_cfg_valid_for_hd(nw, _mr, hd)
        ]
        + [
            (
                f"dyn_kv_bwd_{nm}_hd{hd}",
                _dyn_sconv_kv_bwd_pipe_kernel if kind == "pipe" else _dyn_sconv_kv_bwd_scan_kernel,
                (
                    {"ROWS": r, "HD": hd, "JOIN_SUM": 1 if nw > 1 else 0}
                    if kind == "pipe"
                    else {"ROWS": r, "TILE_N": tn, "HD": hd, "JOIN_SUM": 1 if nw > 1 else 0}
                ),
                nw,
                ns,
                _mr,
            )
            for hd in (64, 128)
            for nm, bcfg_ in BWD_VARIANTS.items()
            for kind, r, tn, nw, ns, _mr in (_unpack_bwd_cfg(bcfg_),)
            if _bwd_cfg_valid_for_hd(nw, _mr, hd)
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
    num_heads: int, cfg: tuple[int, int, int, int] | str | None = None,
) -> torch.Tensor:
    N, C = x.shape
    hd = _check_launch_shape(C, num_heads)
    if isinstance(cfg, str):
        if cfg not in FWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv forward variant {cfg!r}; expected one of {tuple(FWD_VARIANTS)}")
        cfg = FWD_VARIANTS[cfg]
    x2 = _prep_2d(x)
    d2 = _prep_2d(dyn_w.reshape(N, num_heads * 4))
    sw = static_w3.reshape(4, C)
    if not sw.is_contiguous():
        sw = sw.contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    out = torch.empty((N, C), dtype=x2.dtype, device=x2.device)
    rows, tile_n, nw, ns = cfg if cfg is not None else _default_fwd_cfg(N, num_heads, hd, paired=False)
    if nw * 32 > hd:
        raise ValueError(f"Unsupported dynamic_sconv forward num_warps={nw} for head_dim={hd} (requires nw * 32 <= hd)")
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


def _triton_kv_fwd_launch(
    kx: torch.Tensor, k_dyn_w: torch.Tensor, k_static_w: torch.Tensor,
    vx: torch.Tensor, v_dyn_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    num_heads: int, cfg: tuple[int, int, int, int] | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = kx.shape
    if vx.shape != kx.shape:
        raise ValueError(f"Mismatched dynamic_sconv_kv shapes kx={tuple(kx.shape)}, vx={tuple(vx.shape)}")
    hd = _check_launch_shape(C, num_heads)
    if isinstance(cfg, str):
        if cfg not in FWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv forward variant {cfg!r}; expected one of {tuple(FWD_VARIANTS)}")
        cfg = FWD_VARIANTS[cfg]
    kx2 = _prep_2d(kx)
    kd2 = _prep_2d(k_dyn_w.reshape(N, num_heads * 4))
    ksw = k_static_w.reshape(4, C)
    if not ksw.is_contiguous():
        ksw = ksw.contiguous()
    vx2 = _prep_2d(vx)
    vd2 = _prep_2d(v_dyn_w.reshape(N, num_heads * 4))
    vsw = v_static_w.reshape(4, C)
    if not vsw.is_contiguous():
        vsw = vsw.contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, kx2)
    s2_p, st2 = _safe_mask_ptr(same2, kx2)
    s3_p, st3 = _safe_mask_ptr(same3, kx2)
    kout = torch.empty((N, C), dtype=kx2.dtype, device=kx2.device)
    vout = torch.empty((N, C), dtype=vx2.dtype, device=vx2.device)
    rows, tile_n, nw, ns = cfg if cfg is not None else _default_fwd_cfg(N, num_heads, hd, paired=True)
    if nw * 32 > hd:
        raise ValueError(f"Unsupported dynamic_sconv_kv forward num_warps={nw} for head_dim={hd} (requires nw * 32 <= hd)")
    grid = (triton.cdiv(N, rows), num_heads, 2)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    _dyn_sconv_kv_fwd_scan_kernel[grid](
        kx2, kd2, ksw, kout,
        vx2, vd2, vsw, vout,
        s1_p, s2_p, s3_p,
        kx2.stride(0), kd2.stride(0), kout.stride(0),
        vx2.stride(0), vd2.stride(0), vout.stride(0),
        st1, st2, st3,
        N, C, _INV_SQRT9,
        ROWS=rows, TILE_N=tile_n, HD=hd,
        num_warps=nw, num_stages=ns,
        **extra,
    )
    return kout, vout


def _launch_reduce_single(dsw_part: torch.Tensor, out_shape: torch.Size, out_dtype: torch.dtype, n_chunks: int, C: int) -> torch.Tensor:
    if not USE_FUSED_DSW_REDUCE:
        d_st = dsw_part.sum(dim=0).reshape(out_shape)
        if d_st.dtype != out_dtype:
            d_st = d_st.to(out_dtype)
        return d_st.contiguous()
    d_st = torch.empty(out_shape, dtype=out_dtype, device=dsw_part.device)
    block_c = 64
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    _reduce_dsw_single_kernel[(triton.cdiv(C, block_c), 4)](
        dsw_part, d_st, int(n_chunks), int(C),
        BLOCK_C=block_c, num_warps=2, num_stages=1,
        **extra,
    )
    return d_st


def _launch_reduce_kv(
    dsw_part: torch.Tensor,
    k_shape: torch.Size, k_dtype: torch.dtype,
    v_shape: torch.Size, v_dtype: torch.dtype,
    n_chunks: int, C: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not USE_FUSED_DSW_REDUCE:
        dsw_sum = dsw_part.sum(dim=0)
        dk_st = dsw_sum[:4].reshape(k_shape)
        dv_st = dsw_sum[4:].reshape(v_shape)
        if dk_st.dtype != k_dtype:
            dk_st = dk_st.to(k_dtype)
        if dv_st.dtype != v_dtype:
            dv_st = dv_st.to(v_dtype)
        return dk_st.clone(), dv_st.clone()
    dk_st = torch.empty(k_shape, dtype=k_dtype, device=dsw_part.device)
    dv_st = torch.empty(v_shape, dtype=v_dtype, device=dsw_part.device)
    block_c = 64
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    _reduce_dsw_kv_kernel[(triton.cdiv(C, block_c), 8)](
        dsw_part, dk_st, dv_st, int(n_chunks), int(C),
        BLOCK_C=block_c, num_warps=2, num_stages=1,
        **extra,
    )
    return dk_st, dv_st


def _triton_bwd_launch(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    num_heads: int, cfg: tuple | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    hd = _check_launch_shape(C, num_heads)
    if isinstance(cfg, str):
        if cfg not in BWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv backward variant {cfg!r}; expected one of {tuple(BWD_VARIANTS)}")
        cfg = BWD_VARIANTS[cfg]
    g2 = _prep_2d(gy)
    x2 = _prep_2d(x)
    d2 = _prep_2d(dyn_w.reshape(N, num_heads * 4))
    sw = static_w3.reshape(4, C)
    if not sw.is_contiguous():
        sw = sw.contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, x2)
    s2_p, st2 = _safe_mask_ptr(same2, x2)
    s3_p, st3 = _safe_mask_ptr(same3, x2)
    bcfg = cfg if cfg is not None else _default_bwd_cfg(N, num_heads, hd, paired=False)
    kind, rows, tile_n, nw, ns, mr = _unpack_bwd_cfg(bcfg)
    if nw * 32 > hd:
        raise ValueError(f"Unsupported dynamic_sconv backward num_warps={nw} for head_dim={hd} (requires nw * 32 <= hd)")
    if mr and mr <= 64 and nw * 32 != hd:
        raise ValueError(f"Unsupported dynamic_sconv backward maxnreg={mr} with num_warps={nw} for head_dim={hd} (requires nw * 32 == hd)")
    n_chunks = triton.cdiv(N, rows)
    dx = torch.empty((N, C), dtype=x2.dtype, device=x.device)
    ddyn = torch.empty((N, num_heads * 4), dtype=dyn_w.dtype, device=x.device)
    dsw_part = torch.empty((n_chunks, 4, C), dtype=torch.float32, device=x.device)
    grid = (n_chunks, num_heads)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    if mr and not _is_interpret():
        extra["maxnreg"] = mr
    join_sum = 1 if nw > 1 else 0
    if kind == "pipe":
        _dyn_sconv_bwd_pipe_kernel[grid](
            g2, x2, d2, sw, s1_p, s2_p, s3_p,
            dx, ddyn, dsw_part,
            g2.stride(0), x2.stride(0), d2.stride(0), st1, st2, st3,
            dx.stride(0), ddyn.stride(0),
            N, C, _INV_SQRT9,
            ROWS=rows, HD=hd, JOIN_SUM=join_sum,
            num_warps=nw, num_stages=ns,
            **extra,
        )
    else:
        _dyn_sconv_bwd_scan_kernel[grid](
            g2, x2, d2, sw, s1_p, s2_p, s3_p,
            dx, ddyn, dsw_part,
            g2.stride(0), x2.stride(0), d2.stride(0), st1, st2, st3,
            dx.stride(0), ddyn.stride(0),
            N, C, _INV_SQRT9,
            ROWS=rows, TILE_N=tile_n, HD=hd, JOIN_SUM=join_sum,
            num_warps=nw, num_stages=ns,
            **extra,
        )
    d_st = _launch_reduce_single(dsw_part, static_w3.shape, static_w3.dtype, n_chunks, C)
    return dx, ddyn.reshape(dyn_w.shape), d_st


def _triton_kv_bwd_launch(
    kgy: torch.Tensor, kx: torch.Tensor, k_dyn_w: torch.Tensor, k_static_w: torch.Tensor,
    vgy: torch.Tensor, vx: torch.Tensor, v_dyn_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    num_heads: int, cfg: tuple | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = kx.shape
    if vx.shape != kx.shape:
        raise ValueError(f"Mismatched dynamic_sconv_kv shapes kx={tuple(kx.shape)}, vx={tuple(vx.shape)}")
    hd = _check_launch_shape(C, num_heads)
    if isinstance(cfg, str):
        if cfg not in BWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv backward variant {cfg!r}; expected one of {tuple(BWD_VARIANTS)}")
        cfg = BWD_VARIANTS[cfg]
    kg2 = _prep_2d(kgy)
    kx2 = _prep_2d(kx)
    kd2 = _prep_2d(k_dyn_w.reshape(N, num_heads * 4))
    ksw = k_static_w.reshape(4, C)
    if not ksw.is_contiguous():
        ksw = ksw.contiguous()
    vg2 = _prep_2d(vgy)
    vx2 = _prep_2d(vx)
    vd2 = _prep_2d(v_dyn_w.reshape(N, num_heads * 4))
    vsw = v_static_w.reshape(4, C)
    if not vsw.is_contiguous():
        vsw = vsw.contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, kx2)
    s2_p, st2 = _safe_mask_ptr(same2, kx2)
    s3_p, st3 = _safe_mask_ptr(same3, kx2)
    bcfg = cfg if cfg is not None else _default_bwd_cfg(N, num_heads, hd, paired=True)
    kind, rows, tile_n, nw, ns, mr = _unpack_bwd_cfg(bcfg)
    if nw * 32 > hd:
        raise ValueError(f"Unsupported dynamic_sconv_kv backward num_warps={nw} for head_dim={hd} (requires nw * 32 <= hd)")
    if mr and mr <= 64 and nw * 32 != hd:
        raise ValueError(f"Unsupported dynamic_sconv_kv backward maxnreg={mr} with num_warps={nw} for head_dim={hd} (requires nw * 32 == hd)")
    n_chunks = triton.cdiv(N, rows)
    kdx = torch.empty((N, C), dtype=kx2.dtype, device=kx.device)
    vdx = torch.empty((N, C), dtype=vx2.dtype, device=vx.device)
    kddyn = torch.empty((N, num_heads * 4), dtype=k_dyn_w.dtype, device=kx.device)
    vddyn = torch.empty((N, num_heads * 4), dtype=v_dyn_w.dtype, device=vx.device)
    dsw_part = torch.empty((n_chunks, 8, C), dtype=torch.float32, device=kx.device)
    grid = (n_chunks, num_heads, 2)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    if mr and not _is_interpret():
        extra["maxnreg"] = mr
    join_sum = 1 if nw > 1 else 0
    if kind == "pipe":
        _dyn_sconv_kv_bwd_pipe_kernel[grid](
            kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
            vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
            s1_p, s2_p, s3_p,
            kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
            vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
            st1, st2, st3,
            N, C, _INV_SQRT9,
            ROWS=rows, HD=hd, JOIN_SUM=join_sum,
            num_warps=nw, num_stages=ns,
            **extra,
        )
    else:
        _dyn_sconv_kv_bwd_scan_kernel[grid](
            kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
            vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
            s1_p, s2_p, s3_p,
            kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
            vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
            st1, st2, st3,
            N, C, _INV_SQRT9,
            ROWS=rows, TILE_N=tile_n, HD=hd, JOIN_SUM=join_sum,
            num_warps=nw, num_stages=ns,
            **extra,
        )
    dk_st, dv_st = _launch_reduce_kv(
        dsw_part, k_static_w.shape, k_static_w.dtype, v_static_w.shape, v_static_w.dtype, n_chunks, C
    )
    return (
        kdx, kddyn.reshape(k_dyn_w.shape), dk_st,
        vdx, vddyn.reshape(v_dyn_w.shape), dv_st,
    )


def _triton_kv_packed_bwd_launch(
    kgy: torch.Tensor, k_all: torch.Tensor, k_static_w: torch.Tensor,
    vgy: torch.Tensor, v_all: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    num_heads: int, cfg: tuple | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-copy strided paired `(K, V)` backward writing `[dx | ddyn]` directly into contiguous `[N, C + 4*KV]`."""
    N, tot = k_all.shape
    if v_all.shape != k_all.shape:
        raise ValueError(f"Mismatched dynamic_sconv_kv_packed shapes k_all={tuple(k_all.shape)}, v_all={tuple(v_all.shape)}")
    C = tot - 4 * num_heads
    hd = _check_launch_shape(C, num_heads)
    if isinstance(cfg, str):
        if cfg not in BWD_VARIANTS:
            raise ValueError(f"Unknown dynamic_sconv backward variant {cfg!r}; expected one of {tuple(BWD_VARIANTS)}")
        cfg = BWD_VARIANTS[cfg]
    kg2 = _prep_2d(kgy)
    vg2 = _prep_2d(vgy)
    ka2 = _prep_2d(k_all)
    va2 = _prep_2d(v_all)
    kx2, kd2 = ka2[:, :C], ka2[:, C:]
    vx2, vd2 = va2[:, :C], va2[:, C:]
    ksw = k_static_w.reshape(4, C)
    if not ksw.is_contiguous():
        ksw = ksw.contiguous()
    vsw = v_static_w.reshape(4, C)
    if not vsw.is_contiguous():
        vsw = vsw.contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, kx2)
    s2_p, st2 = _safe_mask_ptr(same2, kx2)
    s3_p, st3 = _safe_mask_ptr(same3, kx2)
    bcfg = cfg if cfg is not None else _default_bwd_cfg(N, num_heads, hd, paired=True)
    kind, rows, tile_n, nw, ns, mr = _unpack_bwd_cfg(bcfg)
    if nw * 32 > hd:
        raise ValueError(f"Unsupported dynamic_sconv_kv_packed backward num_warps={nw} for head_dim={hd} (requires nw * 32 <= hd)")
    if mr and mr <= 64 and nw * 32 != hd:
        raise ValueError(f"Unsupported dynamic_sconv_kv_packed backward maxnreg={mr} with num_warps={nw} for head_dim={hd} (requires nw * 32 == hd)")
    n_chunks = triton.cdiv(N, rows)
    dk_all = torch.empty((N, tot), dtype=ka2.dtype, device=ka2.device)
    dv_all = torch.empty((N, tot), dtype=va2.dtype, device=va2.device)
    kdx, kddyn = dk_all[:, :C], dk_all[:, C:]
    vdx, vddyn = dv_all[:, :C], dv_all[:, C:]
    dsw_part = torch.empty((n_chunks, 8, C), dtype=torch.float32, device=ka2.device)
    grid = (n_chunks, num_heads, 2)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    if mr and not _is_interpret():
        extra["maxnreg"] = mr
    join_sum = 1 if nw > 1 else 0
    if kind == "pipe":
        _dyn_sconv_kv_bwd_pipe_kernel[grid](
            kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
            vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
            s1_p, s2_p, s3_p,
            kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
            vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
            st1, st2, st3,
            N, C, _INV_SQRT9,
            ROWS=rows, HD=hd, JOIN_SUM=join_sum,
            num_warps=nw, num_stages=ns,
            **extra,
        )
    else:
        _dyn_sconv_kv_bwd_scan_kernel[grid](
            kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
            vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
            s1_p, s2_p, s3_p,
            kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
            vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
            st1, st2, st3,
            N, C, _INV_SQRT9,
            ROWS=rows, TILE_N=tile_n, HD=hd, JOIN_SUM=join_sum,
            num_warps=nw, num_stages=ns,
            **extra,
        )
    dk_st, dv_st = _launch_reduce_kv(
        dsw_part, k_static_w.shape, k_static_w.dtype, v_static_w.shape, v_static_w.dtype, n_chunks, C
    )
    return dk_all, dk_st, dv_all, dv_st


# ==============================================================================
# Zero-Collision `sr24::*` Custom Ops (coexists in-process with `inkling_sconv`'s `sr71::dyn_sconv`)
# ==============================================================================
@torch.library.custom_op("sr24::dyn_sconv", mutates_args=())
def dyn_sconv_fwd(
    x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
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


@torch.library.custom_op("sr24::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0 or C == 0:
        return (
            torch.zeros_like(x).contiguous(),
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
        torch.empty_like(x).contiguous(),
        torch.empty_like(dyn_w).contiguous(),
        torch.empty_like(static_w3).contiguous(),
    )


def _setup(ctx, inputs, output):
    """Unconditionally save backward inputs whenever PyTorch autograd invokes `setup_context`."""
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_backward, setup_context=_setup)


@torch.library.custom_op("sr24::dyn_sconv_kv", mutates_args=())
def dyn_sconv_kv_fwd(
    kx: torch.Tensor, k_dyn_w: torch.Tensor, k_static_w: torch.Tensor,
    vx: torch.Tensor, v_dyn_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = kx.shape
    if N == 0 or C == 0:
        return kx.clone(), vx.clone()
    hd = C // num_heads
    if not _use_triton(kx, hd):
        return (
            _eager_fwd(kx, k_dyn_w, k_static_w, same1, same2, same3, num_heads),
            _eager_fwd(vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads),
        )
    return _triton_kv_fwd_launch(
        kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads
    )


@dyn_sconv_kv_fwd.register_fake
def _(kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads):
    return torch.empty_like(kx).contiguous(), torch.empty_like(vx).contiguous()


@torch.library.custom_op("sr24::dyn_sconv_kv_bwd", mutates_args=())
def dyn_sconv_kv_bwd(
    kgy: torch.Tensor, kx: torch.Tensor, k_dyn_w: torch.Tensor, k_static_w: torch.Tensor,
    vgy: torch.Tensor, vx: torch.Tensor, v_dyn_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = kx.shape
    if N == 0 or C == 0:
        return (
            torch.zeros_like(kx).contiguous(),
            torch.zeros_like(k_dyn_w).contiguous(),
            torch.zeros_like(k_static_w).contiguous(),
            torch.zeros_like(vx).contiguous(),
            torch.zeros_like(v_dyn_w).contiguous(),
            torch.zeros_like(v_static_w).contiguous(),
        )
    hd = C // num_heads
    if not _use_triton(kx, hd):
        kdx, kdd, kds = _eager_bwd(kgy, kx, k_dyn_w, k_static_w, same1, same2, same3, num_heads)
        vdx, vdd, vds = _eager_bwd(vgy, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads)
        return kdx, kdd, kds, vdx, vdd, vds
    return _triton_kv_bwd_launch(
        kgy, kx, k_dyn_w, k_static_w, vgy, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads
    )


@dyn_sconv_kv_bwd.register_fake
def _(kgy, kx, k_dyn_w, k_static_w, vgy, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads):
    return (
        torch.empty_like(kx).contiguous(),
        torch.empty_like(k_dyn_w).contiguous(),
        torch.empty_like(k_static_w).contiguous(),
        torch.empty_like(vx).contiguous(),
        torch.empty_like(v_dyn_w).contiguous(),
        torch.empty_like(v_static_w).contiguous(),
    )


def _kv_setup(ctx, inputs, output):
    """Unconditionally save backward inputs whenever PyTorch autograd invokes `setup_context`."""
    kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3)
    ctx.num_heads = num_heads


def _kv_backward(ctx, kgy, vgy):
    kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3 = ctx.saved_tensors
    kdx, kdd, kds, vdx, vdd, vds = dyn_sconv_kv_bwd(
        kgy, kx, k_dyn_w, k_static_w, vgy, vx, v_dyn_w, v_static_w, same1, same2, same3, ctx.num_heads
    )
    return kdx, kdd, kds, vdx, vdd, vds, None, None, None, None


dyn_sconv_kv_fwd.register_autograd(_kv_backward, setup_context=_kv_setup)


@torch.library.custom_op("sr24::dyn_sconv_kv_packed", mutates_args=())
def dyn_sconv_kv_packed_fwd(
    k_all: torch.Tensor, k_static_w: torch.Tensor,
    v_all: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, tot = k_all.shape
    C = tot - 4 * num_heads
    if N == 0 or C <= 0:
        return (
            torch.empty((N, max(C, 0)), dtype=k_all.dtype, device=k_all.device),
            torch.empty((N, max(C, 0)), dtype=v_all.dtype, device=v_all.device),
        )
    hd = C // num_heads
    kx, k_dyn_w = k_all[:, :C], k_all[:, C:]
    vx, v_dyn_w = v_all[:, :C], v_all[:, C:]
    if not _use_triton(k_all, hd):
        return (
            _eager_fwd(kx, k_dyn_w, k_static_w, same1, same2, same3, num_heads),
            _eager_fwd(vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads),
        )
    return _triton_kv_fwd_launch(
        kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads
    )


@dyn_sconv_kv_packed_fwd.register_fake
def _(k_all, k_static_w, v_all, v_static_w, same1, same2, same3, num_heads):
    N, tot = k_all.shape
    C = tot - 4 * num_heads
    return (
        k_all.new_empty((N, C)).contiguous(),
        v_all.new_empty((N, C)).contiguous(),
    )


@torch.library.custom_op("sr24::dyn_sconv_kv_packed_bwd", mutates_args=())
def dyn_sconv_kv_packed_bwd(
    kgy: torch.Tensor, k_all: torch.Tensor, k_static_w: torch.Tensor,
    vgy: torch.Tensor, v_all: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, tot = k_all.shape
    C = tot - 4 * num_heads
    if N == 0 or C <= 0:
        return (
            torch.zeros_like(k_all).contiguous(),
            torch.zeros_like(k_static_w).contiguous(),
            torch.zeros_like(v_all).contiguous(),
            torch.zeros_like(v_static_w).contiguous(),
        )
    hd = C // num_heads
    if not _use_triton(k_all, hd):
        kdx, kdd, kds = _eager_bwd(kgy, k_all[:, :C], k_all[:, C:], k_static_w, same1, same2, same3, num_heads)
        vdx, vdd, vds = _eager_bwd(vgy, v_all[:, :C], v_all[:, C:], v_static_w, same1, same2, same3, num_heads)
        return torch.cat((kdx, kdd), dim=1).contiguous(), kds, torch.cat((vdx, vdd), dim=1).contiguous(), vds
    return _triton_kv_packed_bwd_launch(
        kgy, k_all, k_static_w, vgy, v_all, v_static_w, same1, same2, same3, num_heads
    )


@dyn_sconv_kv_packed_bwd.register_fake
def _(kgy, k_all, k_static_w, vgy, v_all, v_static_w, same1, same2, same3, num_heads):
    return (
        torch.empty_like(k_all).contiguous(),
        torch.empty_like(k_static_w).contiguous(),
        torch.empty_like(v_all).contiguous(),
        torch.empty_like(v_static_w).contiguous(),
    )


def _kv_packed_setup(ctx, inputs, output):
    """Unconditionally save backward inputs whenever PyTorch autograd invokes `setup_context`."""
    k_all, k_static_w, v_all, v_static_w, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(k_all, k_static_w, v_all, v_static_w, same1, same2, same3)
    ctx.num_heads = num_heads


def _kv_packed_backward(ctx, kgy, vgy):
    k_all, k_static_w, v_all, v_static_w, same1, same2, same3 = ctx.saved_tensors
    dk_all, kds, dv_all, vds = dyn_sconv_kv_packed_bwd(
        kgy, k_all, k_static_w, vgy, v_all, v_static_w, same1, same2, same3, ctx.num_heads
    )
    return dk_all, kds, dv_all, vds, None, None, None, None


dyn_sconv_kv_packed_fwd.register_autograd(_kv_packed_backward, setup_context=_kv_packed_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    """Drop-in for `model.dynamic_sconv`. When `MODE == 0`, delegates untouched to stock `inkling_sconv`."""
    if MODE == 0:
        if _STOCK_ISCONV is not None:
            return _STOCK_ISCONV.dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads)
        N, C = x.shape
        dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
        dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
        return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)
    N, C = x.shape
    dt = torch.bfloat16 if dyn_in.is_cuda else dyn_in.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt))
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        if N == 0 or C == 0:
            return x.clone()
        hd = C // num_heads
        if not _use_triton(x, hd):
            return _eager_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)
        return _triton_fwd_launch(x, dyn_w, static_w3, same1, same2, same3, num_heads)
    return dyn_sconv_fwd(x, dyn_w, static_w3, same1, same2, same3, num_heads)


def dynamic_sconv_kv(
    kx, k_in, k_static_w, k_wproj,
    vx, v_in, v_static_w, v_wproj,
    same1, same2, same3, num_heads,
):
    """Paired `(K, V)` `dynamic_sconv` for `model._full_attn_pre` (`MODE=0` delegates untouched to stock 2-op path)."""
    if MODE == 0 or not USE_PAIRED_KV:
        return (
            dynamic_sconv(kx, k_in, k_static_w, k_wproj, same1, same2, same3, num_heads),
            dynamic_sconv(vx, v_in, v_static_w, v_wproj, same1, same2, same3, num_heads),
        )
    N, C = kx.shape
    dt = torch.bfloat16 if k_in.is_cuda else k_in.dtype
    k_dyn_w = F.linear(k_in.to(dt), k_wproj.to(dt))
    v_dyn_w = F.linear(v_in.to(dt), v_wproj.to(dt))
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        if N == 0 or C == 0:
            return kx.clone(), vx.clone()
        hd = C // num_heads
        if not _use_triton(kx, hd):
            return (
                _eager_fwd(kx, k_dyn_w, k_static_w, same1, same2, same3, num_heads),
                _eager_fwd(vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads),
            )
        return _triton_kv_fwd_launch(
            kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads
        )
    return dyn_sconv_kv_fwd(
        kx, k_dyn_w, k_static_w, vx, v_dyn_w, v_static_w, same1, same2, same3, num_heads
    )


def dynamic_sconv_kv_proj(
    k_in: torch.Tensor,
    wk: torch.Tensor,
    k_static_w: torch.Tensor,
    k_wproj: torch.Tensor,
    v_in: torch.Tensor,
    wv: torch.Tensor,
    v_static_w: torch.Tensor,
    v_wproj: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Horizontal `[wk; k_wproj]` + `[wv; v_wproj]` single-GEMM + zero-copy strided `dyn_sconv_kv_packed`."""
    dt = torch.bfloat16 if k_in.is_cuda else k_in.dtype
    ki = k_in if k_in.dtype == dt else k_in.to(dt)
    vi = v_in if v_in.dtype == dt else v_in.to(dt)
    if MODE == 0 or not USE_PAIRED_KV:
        kx = F.linear(ki, wk.to(dt))
        vx = F.linear(vi, wv.to(dt))
        return (
            dynamic_sconv(kx, ki, k_static_w, k_wproj, same1, same2, same3, num_heads),
            dynamic_sconv(vx, vi, v_static_w, v_wproj, same1, same2, same3, num_heads),
        )
    N = ki.shape[0]
    C = wk.shape[0]
    if not use_packed_kv_proj(N, num_heads, C // num_heads):
        kx = F.linear(ki, wk.to(dt))
        vx = F.linear(vi, wv.to(dt))
        return dynamic_sconv_kv(
            kx, ki, k_static_w, k_wproj, vx, vi, v_static_w, v_wproj, same1, same2, same3, num_heads
        )
    wk_all = torch.cat((wk.to(dt), k_wproj.to(dt)), dim=0)
    wv_all = torch.cat((wv.to(dt), v_wproj.to(dt)), dim=0)
    k_all = F.linear(ki, wk_all)
    v_all = F.linear(vi, wv_all)
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        if N == 0 or C == 0:
            return (
                torch.empty((N, C), dtype=k_all.dtype, device=k_all.device),
                torch.empty((N, C), dtype=v_all.dtype, device=v_all.device),
            )
        hd = C // num_heads
        if not _use_triton(k_all, hd):
            return (
                _eager_fwd(k_all[:, :C], k_all[:, C:], k_static_w, same1, same2, same3, num_heads),
                _eager_fwd(v_all[:, :C], v_all[:, C:], v_static_w, same1, same2, same3, num_heads),
            )
        return _triton_kv_fwd_launch(
            k_all[:, :C], k_all[:, C:], k_static_w,
            v_all[:, :C], v_all[:, C:], v_static_w,
            same1, same2, same3, num_heads,
        )
    return dyn_sconv_kv_packed_fwd(
        k_all, k_static_w, v_all, v_static_w, same1, same2, same3, num_heads
    )


def _bf16_max_ulp(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.numel() == 0:
        return 0
    if a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16:
        ia = a.view(torch.int16).to(torch.int32)
        ib = b.view(torch.int16).to(torch.int32)
        la = torch.where(ia < 0, 0x8000 - ia, ia)
        lb = torch.where(ib < 0, 0x8000 - ib, ib)
        return int((la - lb).abs().max().item())
    return 0 if torch.equal(a, b) else 999999


def _legacy_host_pin_4launch_kv_bwd(
    kgy: torch.Tensor, kx: torch.Tensor, k_dyn_w: torch.Tensor, k_static_w: torch.Tensor,
    vgy: torch.Tensor, vx: torch.Tensor, v_dyn_w: torch.Tensor, v_static_w: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference 4-launch `scan_r32_u1_w1` (`aten::sum` + `2x clone`) matching host's `#dbc99fe #25` live pin for H100 timing comparison."""
    N, C = kx.shape
    hd = C // num_heads
    rows = 32
    n_chunks = triton.cdiv(N, rows)
    kg2, kx2, kd2 = _prep_2d(kgy), _prep_2d(kx), _prep_2d(k_dyn_w.reshape(N, num_heads * 4))
    vg2, vx2, vd2 = _prep_2d(vgy), _prep_2d(vx), _prep_2d(v_dyn_w.reshape(N, num_heads * 4))
    ksw = k_static_w.reshape(4, C).contiguous()
    vsw = v_static_w.reshape(4, C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, kx2)
    s2_p, st2 = _safe_mask_ptr(same2, kx2)
    s3_p, st3 = _safe_mask_ptr(same3, kx2)
    kdx = torch.empty((N, C), dtype=kx2.dtype, device=kx.device)
    vdx = torch.empty((N, C), dtype=vx2.dtype, device=vx.device)
    kddyn = torch.empty((N, num_heads * 4), dtype=k_dyn_w.dtype, device=kx.device)
    vddyn = torch.empty((N, num_heads * 4), dtype=v_dyn_w.dtype, device=vx.device)
    dsw_part = torch.empty((n_chunks, 8, C), dtype=torch.float32, device=kx.device)
    extra = {} if _is_interpret() else {"enable_fp_fusion": False}
    _dyn_sconv_kv_bwd_scan_kernel[(n_chunks, num_heads, 2)](
        kg2, kx2, kd2, ksw, kdx, kddyn, dsw_part,
        vg2, vx2, vd2, vsw, vdx, vddyn, dsw_part,
        s1_p, s2_p, s3_p,
        kg2.stride(0), kx2.stride(0), kd2.stride(0), kdx.stride(0), kddyn.stride(0),
        vg2.stride(0), vx2.stride(0), vd2.stride(0), vdx.stride(0), vddyn.stride(0),
        st1, st2, st3,
        N, C, _INV_SQRT9,
        ROWS=rows, TILE_N=1, HD=hd, JOIN_SUM=0,
        num_warps=1, num_stages=1,
        **extra,
    )
    dsw_sum = dsw_part.sum(dim=0)
    dk_st = dsw_sum[:4].reshape(k_static_w.shape).clone()
    dv_st = dsw_sum[4:].reshape(v_static_w.shape).clone()
    return kdx, kddyn.reshape(k_dyn_w.shape), dk_st, vdx, vddyn.reshape(v_dyn_w.shape), dv_st


def select_impl(
    device: torch.device,
    shapes: list[tuple],
    N: int = 65536,
    iters: int = 20,
) -> tuple[dict[tuple, str], dict[tuple, str], list[str]]:
    """Strict checked selector (`#dbc99fe #25` item 4): verifies 0-ULP bitwise run-to-run determinism,
    0-ULP `y` & `dx`, `<= 1` BF16 ULP `ddyn`, `< 1e-5` `d_static_w`, checks defaults explicitly, and raises
    `RuntimeError` rather than silently keeping an unchecked default when checks fail or raise."""
    fwd_choice: dict[tuple, str] = {}
    bwd_choice: dict[tuple, str] = {}
    lines: list[str] = []
    device = torch.device(device)
    if not (_HAS_TRITON and (device.type == "cuda" or _is_interpret())):
        return fwd_choice, bwd_choice, lines

    is_cuda = (device.type == "cuda")
    gen = torch.Generator(device="cpu").manual_seed(20261204)
    for item in shapes:
        if len(item) >= 3:
            N_cur, num_heads, hd = int(item[0]), int(item[1]), int(item[2])
        else:
            N_cur, num_heads, hd = int(N), int(item[0]), int(item[1])
        key3 = (N_cur, num_heads, hd)
        key2 = (num_heads, hd)
        kv_key3 = ("kv", N_cur, num_heads, hd)
        kv_key2 = ("kv", num_heads, hd)
        C = num_heads * hd

        x = torch.randn(N_cur, C, generator=gen).to(device=device, dtype=torch.bfloat16)
        gy = torch.randn(N_cur, C, generator=gen).to(device=device, dtype=torch.bfloat16)
        dyn_w = torch.randn(N_cur, num_heads * 4, generator=gen).to(device=device, dtype=torch.bfloat16)
        dyn_w_f = dyn_w.float().view(N_cur, num_heads, 1, 4).contiguous()
        sw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)

        vx = torch.randn(N_cur, C, generator=gen).to(device=device, dtype=torch.bfloat16)
        vgy = torch.randn(N_cur, C, generator=gen).to(device=device, dtype=torch.bfloat16)
        vdyn_w = torch.randn(N_cur, num_heads * 4, generator=gen).to(device=device, dtype=torch.bfloat16)
        vdyn_w_f = vdyn_w.float().view(N_cur, num_heads, 1, 4).contiguous()
        vsw = (torch.randn(4, 1, C, generator=gen) * 0.25).to(device=device, dtype=torch.float32)

        seg = torch.cumsum((torch.rand(N_cur, generator=gen) < 1.0 / 512.0).long(), dim=0).to(device)
        s1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1)
        s2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1)
        s3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1)

        y_ref = _eager_fwd(x, dyn_w_f, sw, s1, s2, s3, num_heads)
        dx_ref, dd_ref_f, ds_ref = _eager_bwd(gy, x, dyn_w_f, sw, s1, s2, s3, num_heads)
        dd_ref = dd_ref_f.to(torch.bfloat16).reshape(N_cur, num_heads * 4)

        vy_ref = _eager_fwd(vx, vdyn_w_f, vsw, s1, s2, s3, num_heads)
        vdx_ref, vdd_ref_f, vds_ref = _eager_bwd(vgy, vx, vdyn_w_f, vsw, s1, s2, s3, num_heads)
        vdd_ref = vdd_ref_f.to(torch.bfloat16).reshape(N_cur, num_heads * 4)

        def _bench(fn):
            if not is_cuda:
                return 0.0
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

        def_fwd_s = _default_fwd_name(N_cur, num_heads, hd, paired=False)
        def_fwd_kv = _default_fwd_name(N_cur, num_heads, hd, paired=True)
        def_bwd_s = _default_bwd_name(N_cur, num_heads, hd, paired=False)
        def_bwd_kv = _default_bwd_name(N_cur, num_heads, hd, paired=True)

        max_yx_ulp = 0 if is_cuda else 1  # Triton's CPU numpy interpreter truncates bf16 instead of round-to-nearest-even
        fwd_res = []
        kv_fwd_res = []
        for nm, cfg in FWD_VARIANTS.items():
            if int(cfg[2]) * 32 > hd:
                continue
            try:
                y1 = _triton_fwd_launch(x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)
                y2 = _triton_fwd_launch(x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)
                det_s = bool(torch.equal(y1, y2))
                ok_s = det_s and (_bf16_max_ulp(y1, y_ref) <= max_yx_ulp)
                t_ms = _bench(lambda cfg=cfg: _triton_fwd_launch(x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)) if ok_s else float("inf")
                fwd_res.append((t_ms, nm, ok_s))

                ky1, vy1 = _triton_kv_fwd_launch(x, dyn_w, sw, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg=cfg)
                ky2, vy2 = _triton_kv_fwd_launch(x, dyn_w, sw, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg=cfg)
                det_kv = bool(torch.equal(ky1, ky2) and torch.equal(vy1, vy2))
                ok_kv = det_kv and (max(_bf16_max_ulp(ky1, y_ref), _bf16_max_ulp(vy1, vy_ref)) <= max_yx_ulp)
                kv_t_ms = _bench(lambda cfg=cfg: _triton_kv_fwd_launch(x, dyn_w, sw, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg=cfg)) if ok_kv else float("inf")
                kv_fwd_res.append((kv_t_ms, nm, ok_kv))
            except Exception as exc:
                if nm in (def_fwd_s, def_fwd_kv):
                    raise RuntimeError(f"Default dynamic_sconv forward variant {nm!r} raised on shape {(N_cur, num_heads, hd)}: {exc}") from exc
                fwd_res.append((float("inf"), nm, False))
                kv_fwd_res.append((float("inf"), nm, False))

        ok_fwd = sorted(r for r in fwd_res if r[2])
        ok_kv_fwd = sorted(r for r in kv_fwd_res if r[2])
        if not ok_fwd or not ok_kv_fwd:
            raise RuntimeError(f"No valid deterministic dynamic_sconv forward variant passed checks on shape {(N_cur, num_heads, hd)}")
        if not any(nm == def_fwd_s for _, nm, _ in ok_fwd):
            raise RuntimeError(f"Default dynamic_sconv forward variant {def_fwd_s!r} failed checks on shape {(N_cur, num_heads, hd)}")
        if not any(nm == def_fwd_kv for _, nm, _ in ok_kv_fwd):
            raise RuntimeError(f"Default dynamic_sconv_kv forward variant {def_fwd_kv!r} failed checks on shape {(N_cur, num_heads, hd)}")

        fwd_choice[key3] = ok_fwd[0][1]
        fwd_choice.setdefault(key2, ok_fwd[0][1])
        best_f = ok_fwd[0][0]
        fwd_choice[kv_key3] = ok_kv_fwd[0][1]
        fwd_choice.setdefault(kv_key2, ok_kv_fwd[0][1])
        best_kv_f = ok_kv_fwd[0][0]
        lines.append(
            f"[dyn_sconv_fwd] N={N_cur} KV={num_heads} hd={hd} pick={fwd_choice[key3]} "
            f"{best_f:.3f}ms | kv_pick={fwd_choice[kv_key3]} {best_kv_f:.3f}ms vs 2x_eager {2*t_fwd_eager:.3f}ms "
            f"({2*t_fwd_eager / max(best_kv_f, 1e-6):.2f}x) | "
            + " ".join(f"{nm}={t:.3f}" for t, nm, _ in ok_kv_fwd[:5])
        )

        bwd_res = []
        kv_bwd_res = []
        for nm, cfg in BWD_VARIANTS.items():
            _, _, _, _nw_b, _, _mr_b = _unpack_bwd_cfg(cfg)
            if not _bwd_cfg_valid_for_hd(_nw_b, _mr_b, hd):
                continue
            try:
                dx1, dd1, ds1 = _triton_bwd_launch(gy, x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)
                dx2, dd2, ds2 = _triton_bwd_launch(gy, x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)
                det_b = bool(torch.equal(dx1, dx2) and torch.equal(dd1, dd2) and torch.equal(ds1, ds2))
                ulp_dd = _bf16_max_ulp(dd1, dd_ref)
                e_ds = ((ds1.float() - ds_ref.float()).norm() / ds_ref.float().norm().clamp(min=1e-12)).item()
                ok_b = det_b and (_bf16_max_ulp(dx1, dx_ref) <= max_yx_ulp) and (ulp_dd <= 1) and (e_ds < 1e-5)
                t_ms = _bench(lambda cfg=cfg: _triton_bwd_launch(gy, x, dyn_w, sw, s1, s2, s3, num_heads, cfg=cfg)) if ok_b else float("inf")
                bwd_res.append((t_ms, nm, ok_b))

                kdx1, kdd1, kds1, vdx1, vdd1, vds1 = _triton_kv_bwd_launch(
                    gy, x, dyn_w, sw, vgy, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg=cfg
                )
                kdx2, kdd2, kds2, vdx2, vdd2, vds2 = _triton_kv_bwd_launch(
                    gy, x, dyn_w, sw, vgy, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg=cfg
                )
                det_kvb = bool(
                    torch.equal(kdx1, kdx2) and torch.equal(kdd1, kdd2) and torch.equal(kds1, kds2)
                    and torch.equal(vdx1, vdx2) and torch.equal(vdd1, vdd2) and torch.equal(vds1, vds2)
                )
                kv_ulp_dd = max(_bf16_max_ulp(kdd1, dd_ref), _bf16_max_ulp(vdd1, vdd_ref))
                ke_ds = ((kds1.float() - ds_ref.float()).norm() / ds_ref.float().norm().clamp(min=1e-12)).item()
                ve_ds = ((vds1.float() - vds_ref.float()).norm() / vds_ref.float().norm().clamp(min=1e-12)).item()
                kv_ok_b = (
                    det_kvb
                    and (max(_bf16_max_ulp(kdx1, dx_ref), _bf16_max_ulp(vdx1, vdx_ref)) <= max_yx_ulp)
                    and (kv_ulp_dd <= 1)
                    and (max(ke_ds, ve_ds) < 1e-5)
                )
                kv_t_ms = _bench(lambda cfg=cfg: _triton_kv_bwd_launch(
                    gy, x, dyn_w, sw, vgy, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg=cfg
                )) if kv_ok_b else float("inf")
                kv_bwd_res.append((kv_t_ms, nm, kv_ok_b))
            except Exception as exc:
                if nm in (def_bwd_s, def_bwd_kv):
                    raise RuntimeError(f"Default dynamic_sconv backward variant {nm!r} raised on shape {(N_cur, num_heads, hd)}: {exc}") from exc
                bwd_res.append((float("inf"), nm, False))
                kv_bwd_res.append((float("inf"), nm, False))

        ok_bwd = sorted(r for r in bwd_res if r[2])
        ok_kv_bwd = sorted(r for r in kv_bwd_res if r[2])
        if not ok_bwd or not ok_kv_bwd:
            raise RuntimeError(f"No valid deterministic dynamic_sconv backward variant passed checks on shape {(N_cur, num_heads, hd)}")
        if not any(nm == def_bwd_s for _, nm, _ in ok_bwd):
            raise RuntimeError(f"Default dynamic_sconv backward variant {def_bwd_s!r} failed checks on shape {(N_cur, num_heads, hd)}")
        if not any(nm == def_bwd_kv for _, nm, _ in ok_kv_bwd):
            raise RuntimeError(f"Default dynamic_sconv_kv backward variant {def_bwd_kv!r} failed checks on shape {(N_cur, num_heads, hd)}")

        bwd_choice[key3] = ok_bwd[0][1]
        bwd_choice.setdefault(key2, ok_bwd[0][1])
        best_b = ok_bwd[0][0]
        bwd_choice[kv_key3] = ok_kv_bwd[0][1]
        bwd_choice.setdefault(kv_key2, ok_kv_bwd[0][1])
        best_kv_b = ok_kv_bwd[0][0]
        t_host_pin = _bench(lambda: _legacy_host_pin_4launch_kv_bwd(
            gy, x, dyn_w, sw, vgy, vx, vdyn_w, vsw, s1, s2, s3, num_heads
        ))
        def _live_ea0_pin_bwd():
            global USE_FUSED_DSW_REDUCE
            prev = USE_FUSED_DSW_REDUCE
            USE_FUSED_DSW_REDUCE = False
            try:
                return _triton_kv_bwd_launch(
                    gy, x, dyn_w, sw, vgy, vx, vdyn_w, vsw, s1, s2, s3, num_heads, cfg="scan_r32_u1_w1_s2"
                )
            finally:
                USE_FUSED_DSW_REDUCE = prev
        t_live_pin = _bench(_live_ea0_pin_bwd)
        lines.append(
            f"[dyn_sconv_bwd] N={N_cur} KV={num_heads} hd={hd} pick={bwd_choice[key3]} "
            f"{best_b:.3f}ms | kv_pick={bwd_choice[kv_key3]} {best_kv_b:.3f}ms "
            f"(live_ea0_r32_sum0={t_live_pin:.3f}ms, {t_live_pin / max(best_kv_b, 1e-6):.3f}x; "
            f"host_pin_r32_4launch={t_host_pin:.3f}ms, {t_host_pin / max(best_kv_b, 1e-6):.3f}x; det=0-ULP) "
            f"vs 2x_eager {2*t_bwd_eager:.3f}ms ({2*t_bwd_eager / max(best_kv_b, 1e-6):.2f}x) | "
            + " ".join(f"{nm}={t:.3f}" for t, nm, _ in ok_kv_bwd[:5])
        )

        # Benchmark Gen-5 packed [wk; k_wproj] + [wv; v_wproj] single-GEMM + zero-copy strided dyn_sconv_kv_packed (fwd + bwd)
        D_cur = (
            int(item[3]) if len(item) >= 4
            else (512 if num_heads == 2 else (2048 if hd == 128 else (768 if N_cur >= 65536 else 1024)))
        )
        f_cfg_best = FWD_VARIANTS[fwd_choice[kv_key3]]
        b_cfg_best = BWD_VARIANTS[bwd_choice[kv_key3]]
        k_all_t = torch.cat((x, dyn_w), dim=1).contiguous()
        v_all_t = torch.cat((vx, vdyn_w), dim=1).contiguous()
        pk_ky, pk_vy = _triton_kv_fwd_launch(
            k_all_t[:, :C], k_all_t[:, C:], sw,
            v_all_t[:, :C], v_all_t[:, C:], vsw,
            s1, s2, s3, num_heads, cfg=f_cfg_best,
        )
        pk_dk, pk_kds, pk_dv, pk_vds = _triton_kv_packed_bwd_launch(
            gy, k_all_t, sw, vgy, v_all_t, vsw, s1, s2, s3, num_heads, cfg=b_cfg_best
        )
        pk_dk2, pk_kds2, pk_dv2, pk_vds2 = _triton_kv_packed_bwd_launch(
            gy, k_all_t, sw, vgy, v_all_t, vsw, s1, s2, s3, num_heads, cfg=b_cfg_best
        )
        pk_det = bool(
            torch.equal(pk_dk, pk_dk2) and torch.equal(pk_kds, pk_kds2)
            and torch.equal(pk_dv, pk_dv2) and torch.equal(pk_vds, pk_vds2)
        )
        pk_exact_y_dx = (
            max(
                _bf16_max_ulp(pk_ky, y_ref),
                _bf16_max_ulp(pk_vy, vy_ref),
                _bf16_max_ulp(pk_dk[:, :C].contiguous(), dx_ref),
                _bf16_max_ulp(pk_dv[:, :C].contiguous(), vdx_ref),
            )
            <= max_yx_ulp
        )
        pk_ulp_dd = max(_bf16_max_ulp(pk_dk[:, C:].contiguous(), dd_ref), _bf16_max_ulp(pk_dv[:, C:].contiguous(), vdd_ref))
        pk_eds = max(
            ((pk_kds.float() - ds_ref.float()).norm() / ds_ref.float().norm().clamp(min=1e-12)).item(),
            ((pk_vds.float() - vds_ref.float()).norm() / vds_ref.float().norm().clamp(min=1e-12)).item(),
        )
        pk_kern_ok = pk_det and pk_exact_y_dx and (pk_ulp_dd <= 1) and (pk_eds < 1e-5)
        if not pk_kern_ok:
            raise RuntimeError(
                f"Packed dynamic_sconv_kv_packed kernel check failed on shape {(N_cur, num_heads, hd)}: "
                f"det={pk_det} exact_y_dx={pk_exact_y_dx} ulp_dd={pk_ulp_dd} eds={pk_eds:.2e}"
            )

        ki = torch.randn(N_cur, D_cur, generator=gen).to(device=device, dtype=torch.bfloat16)
        vi = torch.randn(N_cur, D_cur, generator=gen).to(device=device, dtype=torch.bfloat16)
        wk_f = (torch.randn(C, D_cur, generator=gen) * 0.02).to(device=device, dtype=torch.float32)
        kwp_f = (torch.randn(num_heads * 4, D_cur, generator=gen) * 0.02).to(device=device, dtype=torch.float32)
        wv_f = (torch.randn(C, D_cur, generator=gen) * 0.02).to(device=device, dtype=torch.float32)
        vwp_f = (torch.randn(num_heads * 4, D_cur, generator=gen) * 0.02).to(device=device, dtype=torch.float32)

        def _e2e_unpacked():
            wk_b, kwp_b = wk_f.bfloat16(), kwp_f.bfloat16()
            wv_b, vwp_b = wv_f.bfloat16(), vwp_f.bfloat16()
            kr = F.linear(ki, wk_b)
            kd = F.linear(ki, kwp_b)
            vr = F.linear(vi, wv_b)
            vd = F.linear(vi, vwp_b)
            ky, vy = _triton_kv_fwd_launch(kr, kd, sw, vr, vd, vsw, s1, s2, s3, num_heads, cfg=f_cfg_best)
            kdx, kdd, kds, vdx, vdd, vds = _triton_kv_bwd_launch(
                gy, kr, kd, sw, vgy, vr, vd, vsw, s1, s2, s3, num_heads, cfg=b_cfg_best
            )
            dki = F.linear(kdx, wk_b.t()) + F.linear(kdd, kwp_b.t())
            dvi = F.linear(vdx, wv_b.t()) + F.linear(vdd, vwp_b.t())
            dwk = F.linear(kdx.t(), ki.t())
            dkwp = F.linear(kdd.t(), ki.t())
            dwv = F.linear(vdx.t(), vi.t())
            dvwp = F.linear(vdd.t(), vi.t())
            return ky, vy, dki, dvi, dwk, dkwp, dwv, dvwp

        def _e2e_packed():
            wk_all = torch.cat((wk_f.bfloat16(), kwp_f.bfloat16()), dim=0)
            wv_all = torch.cat((wv_f.bfloat16(), vwp_f.bfloat16()), dim=0)
            ka = F.linear(ki, wk_all)
            va = F.linear(vi, wv_all)
            ky, vy = _triton_kv_fwd_launch(
                ka[:, :C], ka[:, C:], sw, va[:, :C], va[:, C:], vsw, s1, s2, s3, num_heads, cfg=f_cfg_best
            )
            dka, kds, dva, vds = _triton_kv_packed_bwd_launch(
                gy, ka, sw, vgy, va, vsw, s1, s2, s3, num_heads, cfg=b_cfg_best
            )
            dki = F.linear(dka, wk_all.t())
            dvi = F.linear(dva, wv_all.t())
            dwk_all = F.linear(dka.t(), ki.t())
            dwv_all = F.linear(dva.t(), vi.t())
            return ky, vy, dki, dvi, dwk_all[:C], dwk_all[C:], dwv_all[:C], dwv_all[C:]

        u_out = _e2e_unpacked()
        p_out = _e2e_packed()
        pk_rel = max(
            ((a.float() - b.float()).norm() / a.float().norm().clamp(min=1e-12)).item()
            for a, b in zip(u_out, p_out)
        )
        wk_all_b = torch.cat((wk_f.bfloat16(), kwp_f.bfloat16()), dim=0)
        wv_all_b = torch.cat((wv_f.bfloat16(), vwp_f.bfloat16()), dim=0)
        ka_chk = F.linear(ki, wk_all_b)
        va_chk = F.linear(vi, wv_all_b)
        dka_chk, _, dva_chk, _ = _triton_kv_packed_bwd_launch(
            gy, ka_chk, sw, vgy, va_chk, vsw, s1, s2, s3, num_heads, cfg=b_cfg_best
        )
        dki_f32 = F.linear(dka_chk.float(), wk_all_b.float().t())
        dvi_f32 = F.linear(dva_chk.float(), wv_all_b.float().t())
        pk_rel_f32 = max(
            ((p_out[2].float() - dki_f32).norm() / dki_f32.norm().clamp(min=1e-12)).item(),
            ((p_out[3].float() - dvi_f32).norm() / dvi_f32.norm().clamp(min=1e-12)).item(),
        )
        del wk_all_b, wv_all_b, ka_chk, va_chk, dka_chk, dva_chk, dki_f32, dvi_f32
        pk_y_ulp = int((u_out[0] != p_out[0]).sum().item()) + int((u_out[1] != p_out[1]).sum().item())
        t_unpacked = _bench(_e2e_unpacked)
        t_packed = _bench(_e2e_packed)
        use_pk = bool(
            pk_kern_ok and (pk_y_ulp == 0) and (pk_rel_f32 < 2.5e-3) and (pk_rel < 5e-3)
            and ((not is_cuda) or (t_packed < 0.985 * t_unpacked))
        )
        fwd_choice[("packed", N_cur, num_heads, hd)] = "1" if use_pk else "0"
        fwd_choice.setdefault(("packed", num_heads, hd), "1" if use_pk else "0")
        lines.append(
            f"[dyn_sconv_kv_proj] N={N_cur} D={D_cur} KV={num_heads} hd={hd} packed={'ON' if use_pk else 'OFF'} "
            f"e2e_unpacked={t_unpacked:.3f}ms -> e2e_packed={t_packed:.3f}ms ({t_unpacked / max(t_packed, 1e-6):.2f}x) "
            f"det={int(pk_det)} y_diff={pk_y_ulp} ulp_dd={pk_ulp_dd} rel_f32={pk_rel_f32:.2e} max_rel={pk_rel:.2e}"
        )
        del k_all_t, v_all_t, pk_ky, pk_vy, pk_dk, pk_kds, pk_dv, pk_vds, pk_dk2, pk_kds2, pk_dv2, pk_vds2
        del ki, vi, wk_f, kwp_f, wv_f, vwp_f, u_out, p_out
        del x, gy, dyn_w, dyn_w_f, sw, vx, vgy, vdyn_w, vdyn_w_f, vsw
        del seg, s1, s2, s3, y_ref, dx_ref, dd_ref_f, dd_ref, ds_ref, vy_ref, vdx_ref, vdd_ref_f, vdd_ref, vds_ref
    return fwd_choice, bwd_choice, lines


def patch(M, enable: bool = False):
    """Install `dynamic_sconv`, `dynamic_sconv_kv`, and `dynamic_sconv_kv_proj` onto `M` (keeps `MODE` unchanged unless `enable=True`)."""
    if enable:
        set_enabled(True)
    M.dynamic_sconv = dynamic_sconv
    M.dynamic_sconv_kv = dynamic_sconv_kv
    M.dynamic_sconv_kv_proj = dynamic_sconv_kv_proj
    return M
