"""Fused paired (K, V) 4-tap causal depthwise short-convolution for sliding-attention layers.

Area A4 Part C (sr-35): sliding-attention K/V static_sconv pair (`sr35_static_sconv_kv.py`).
Exact same math and precision as two calls to `inkling_static_sconv.static_sconv`:
  - Forward:
      y = ((x0*w0 + (x1*s1)*w1) + (x2*s2)*w2) + (x3*s3)*w3
      out = ((y + x0) * (1 / sqrt(5))).to(x.dtype)
    computed in FP32 (bit-identical instruction sequence to stock `inkling_static_sconv`).
  - Backward:
      g = dy.float() * (1 / sqrt(5))
      dx = ((((g + (g3*w3)*s3) + (g2*w2)*s2) + (g1*w1)*s1) + g*w0).to(x.dtype)
      dw0 = sum_n (g * x),  dw_k = sum_n (g_k * (x * s_k))  (k = 1, 2, 3)
    computed in FP32 (`dk, dv` bit-identical to stock `inkling_static_sconv`; `dwk, dwv` reduced
    in FP32 with zero atomics from a single L2-resident `(grid_n, 8, C)` strip partial buffer).
  - Inference-mode / no-grad fast path: eager `static_sconv_kv` / `static_sconv_kv_packed` bypass
    the custom op when `not torch.is_grad_enabled() and not torch.compiler.is_compiling()`; under
    `torch.compile`, PyTorch skips `setup_context` (`_setup_kv` / `_setup_kv_packed`, which always
    call `ctx.save_for_backward` when invoked) whenever autograd is not recording.
"""
from __future__ import annotations

import math
import os

import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False

_INV_SQRT5 = 1.0 / math.sqrt(5.0)

FWD_KV_IMPL = "split_u4_r128_bc128_w4"
BWD_KV_IMPL = "split_u4_r128_bc128_w4"
FWD_KV_BY_C: dict[int, str] = {}
BWD_KV_BY_C: dict[int, str] = {}
FWD_KV_BY_NC: dict[tuple[int, int], str] = {
    (65536, 128): "split_u4_r128_bc128_w2",
    (65536, 256): "dual_u4_r128_bc64_w4",
    (32768, 256): "split_u4_r128_bc128_w2",
    (32768, 512): "dual_u4_r128_bc64_w4",
}
BWD_KV_BY_NC: dict[tuple[int, int], str] = {
    (65536, 128): "split_u4_r128_bc128_w2",
    (65536, 256): "split_u4_r256_bc128_w4",
    (32768, 256): "split_u4_r128_bc128_w2",
    (32768, 512): "split_u4_r256_bc128_w4",
}
MODE: int = 0
ENABLED: bool = False
USE_PACKED_KV_PROJ: bool = True
USE_FUSED_DW_KV_REDUCE: bool = True
PACKED_KV_BY_C: dict[int, bool] = {}
PACKED_KV_BY_CD: dict[tuple[int, int], bool] = {}


def set_enabled(enabled: bool = True) -> None:
    """Enable or disable Area A4 Part C (`sr35::*`) kernels. Disabled (`False`) at import."""
    global MODE, ENABLED
    ENABLED = bool(enabled)
    MODE = 1 if ENABLED else 0


def set_mode(mode_val: int) -> None:
    set_enabled(bool(mode_val != 0))

# Candidate tables: name -> (mode, ROWS, BLOCK_C, num_warps)
FWD_KV_VARIANTS: dict[str, tuple[str, int, int, int]] = {
    "split_s1_r64_bc64_w4": ("split_s1", 64, 64, 4),
    "split_s1_r128_bc128_w4": ("split_s1", 128, 128, 4),
    "split_u4_r64_bc64_w4": ("split_u4", 64, 64, 4),
    "split_u4_r128_bc64_w4": ("split_u4", 128, 64, 4),
    "split_u4_r64_bc128_w2": ("split_u4", 64, 128, 2),
    "split_u4_r64_bc128_w1": ("split_u4", 64, 128, 1),
    "split_u4_r128_bc128_w4": ("split_u4", 128, 128, 4),
    "split_u4_r128_bc128_w2": ("split_u4", 128, 128, 2),
    "split_u4_r128_bc128_w1": ("split_u4", 128, 128, 1),
    "split_u4_r256_bc128_w4": ("split_u4", 256, 128, 4),
    "split_u4_r256_bc128_w2": ("split_u4", 256, 128, 2),
    "split_u4_r64_bc256_w2": ("split_u4", 64, 256, 2),
    "split_u4_r64_bc256_w1": ("split_u4", 64, 256, 1),
    "split_u4_r128_bc256_w4": ("split_u4", 128, 256, 4),
    "split_u4_r128_bc256_w2": ("split_u4", 128, 256, 2),
    "split_u4_r128_bc256_w1": ("split_u4", 128, 256, 1),
    "split_u4_r256_bc256_w4": ("split_u4", 256, 256, 4),
    "split_u4_r256_bc256_w2": ("split_u4", 256, 256, 2),
    "split_u4_r64_bc512_w4": ("split_u4", 64, 512, 4),
    "split_u4_r64_bc512_w2": ("split_u4", 64, 512, 2),
    "split_u4_r128_bc512_w4": ("split_u4", 128, 512, 4),
    "split_u4_r128_bc512_w2": ("split_u4", 128, 512, 2),
    "split_u4_r256_bc512_w4": ("split_u4", 256, 512, 4),
    "dual_u4_r64_bc64_w4": ("dual_u4", 64, 64, 4),
    "dual_u4_r128_bc64_w4": ("dual_u4", 128, 64, 4),
    "dual_u4_r128_bc128_w4": ("dual_u4", 128, 128, 4),
    "dual_u4_r128_bc128_w2": ("dual_u4", 128, 128, 2),
    "dual_u4_r128_bc128_w8": ("dual_u4", 128, 128, 8),
    "dual_u4_r256_bc128_w4": ("dual_u4", 256, 128, 4),
    "dual_u4_r128_bc256_w4": ("dual_u4", 128, 256, 4),
    "dual_u4_r128_bc256_w2": ("dual_u4", 128, 256, 2),
}

BWD_KV_VARIANTS: dict[str, tuple[str, int, int, int]] = {
    "split_s1_r64_bc64_w4": ("split_s1", 64, 64, 4),
    "split_s1_r128_bc128_w4": ("split_s1", 128, 128, 4),
    "split_u4_r64_bc64_w4": ("split_u4", 64, 64, 4),
    "split_u4_r128_bc64_w4": ("split_u4", 128, 64, 4),
    "split_u4_r64_bc128_w2": ("split_u4", 64, 128, 2),
    "split_u4_r64_bc128_w1": ("split_u4", 64, 128, 1),
    "split_u4_r128_bc128_w4": ("split_u4", 128, 128, 4),
    "split_u4_r128_bc128_w2": ("split_u4", 128, 128, 2),
    "split_u4_r128_bc128_w1": ("split_u4", 128, 128, 1),
    "split_u4_r256_bc128_w4": ("split_u4", 256, 128, 4),
    "split_u4_r256_bc128_w2": ("split_u4", 256, 128, 2),
    "split_u4_r64_bc256_w2": ("split_u4", 64, 256, 2),
    "split_u4_r64_bc256_w1": ("split_u4", 64, 256, 1),
    "split_u4_r128_bc256_w4": ("split_u4", 128, 256, 4),
    "split_u4_r128_bc256_w2": ("split_u4", 128, 256, 2),
    "split_u4_r128_bc256_w1": ("split_u4", 128, 256, 1),
    "split_u4_r256_bc256_w4": ("split_u4", 256, 256, 4),
    "split_u4_r256_bc256_w2": ("split_u4", 256, 256, 2),
    "split_u4_r64_bc512_w4": ("split_u4", 64, 512, 4),
    "split_u4_r64_bc512_w2": ("split_u4", 64, 512, 2),
    "split_u4_r128_bc512_w4": ("split_u4", 128, 512, 4),
    "split_u4_r128_bc512_w2": ("split_u4", 128, 512, 2),
    "split_u4_r256_bc512_w4": ("split_u4", 256, 512, 4),
    "dual_u4_r64_bc64_w4": ("dual_u4", 64, 64, 4),
    "dual_u4_r128_bc64_w4": ("dual_u4", 128, 64, 4),
    "dual_u4_r128_bc128_w4": ("dual_u4", 128, 128, 4),
    "dual_u4_r128_bc128_w2": ("dual_u4", 128, 128, 2),
    "dual_u4_r128_bc128_w8": ("dual_u4", 128, 128, 8),
    "dual_u4_r256_bc128_w4": ("dual_u4", 256, 128, 4),
    "dual_u4_r128_bc256_w4": ("dual_u4", 128, 256, 4),
    "dual_u4_r128_bc256_w2": ("dual_u4", 128, 256, 2),
}


if HAS_TRITON:

    @triton.jit
    def _sconv_kv_fwd_split_s1_kernel(
        K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        OK_ptr, OV_ptr,
        stride_kn, stride_vn, stride_s1, stride_s2, stride_s3, stride_okn, stride_ovn,
        N, C, grid_c, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_cb = tl.program_id(1)
        is_v = pid_cb >= grid_c
        pid_c = tl.where(is_v, pid_cb - grid_c, pid_cb)

        X_ptr = tl.where(is_v, V_ptr, K_ptr)
        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        OUT_ptr = tl.where(is_v, OV_ptr, OK_ptr)
        stride_xn = tl.where(is_v, stride_vn, stride_kn)
        stride_on = tl.where(is_v, stride_ovn, stride_okn)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        start_n = pid_n * ROWS

        hm3 = start_n - 3
        vh3 = (start_n >= 3) & (hm3 < N)
        xm3 = tl.load(
            X_ptr + tl.maximum(hm3, 0).to(tl.int64) * stride_xn + cols,
            mask=vh3 & mask_c, other=0.0,
        ).to(tl.float32)

        hm2 = start_n - 2
        vh2 = (start_n >= 2) & (hm2 < N)
        xm2 = tl.load(
            X_ptr + tl.maximum(hm2, 0).to(tl.int64) * stride_xn + cols,
            mask=vh2 & mask_c, other=0.0,
        ).to(tl.float32)

        hm1 = start_n - 1
        vh1 = (start_n >= 1) & (hm1 < N)
        xm1 = tl.load(
            X_ptr + tl.maximum(hm1, 0).to(tl.int64) * stride_xn + cols,
            mask=vh1 & mask_c, other=0.0,
        ).to(tl.float32)

        for r in range(0, ROWS):
            m = start_n + r
            vm = m < N
            pm = tl.minimum(m, N - 1).to(tl.int64)
            xm0 = tl.load(X_ptr + pm * stride_xn + cols, mask=vm & mask_c, other=0.0).to(tl.float32)

            s1 = tl.load(S1_ptr + tl.maximum(m - 1, 0).to(tl.int64) * stride_s1, mask=vm & (m >= 1), other=0.0).to(tl.float32)
            s2 = tl.load(S2_ptr + tl.maximum(m - 2, 0).to(tl.int64) * stride_s2, mask=vm & (m >= 2), other=0.0).to(tl.float32)
            s3 = tl.load(S3_ptr + tl.maximum(m - 3, 0).to(tl.int64) * stride_s3, mask=vm & (m >= 3), other=0.0).to(tl.float32)

            y = xm0 * w0
            y = y + (xm1 * s1) * w1
            y = y + (xm2 * s2) * w2
            y = y + (xm3 * s3) * w3
            out = (y + xm0) * inv_sqrt5

            tl.store(OUT_ptr + pm * stride_on + cols, out.to(OUT_ptr.dtype.element_ty), mask=vm & mask_c)
            xm3 = xm2
            xm2 = xm1
            xm1 = xm0

    @triton.jit
    def _sconv_kv_fwd_split_u4_kernel(
        K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        OK_ptr, OV_ptr,
        stride_kn, stride_vn, stride_s1, stride_s2, stride_s3, stride_okn, stride_ovn,
        N, C, grid_c, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_cb = tl.program_id(1)
        is_v = pid_cb >= grid_c
        pid_c = tl.where(is_v, pid_cb - grid_c, pid_cb)

        X_ptr = tl.where(is_v, V_ptr, K_ptr)
        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        OUT_ptr = tl.where(is_v, OV_ptr, OK_ptr)
        stride_xn = tl.where(is_v, stride_vn, stride_kn)
        stride_on = tl.where(is_v, stride_ovn, stride_okn)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        start_n = pid_n * ROWS

        hm3 = start_n - 3
        vh3 = (start_n >= 3) & (hm3 < N)
        xm3 = tl.load(
            X_ptr + tl.maximum(hm3, 0).to(tl.int64) * stride_xn + cols,
            mask=vh3 & mask_c, other=0.0,
        ).to(tl.float32)

        hm2 = start_n - 2
        vh2 = (start_n >= 2) & (hm2 < N)
        xm2 = tl.load(
            X_ptr + tl.maximum(hm2, 0).to(tl.int64) * stride_xn + cols,
            mask=vh2 & mask_c, other=0.0,
        ).to(tl.float32)

        hm1 = start_n - 1
        vh1 = (start_n >= 1) & (hm1 < N)
        xm1 = tl.load(
            X_ptr + tl.maximum(hm1, 0).to(tl.int64) * stride_xn + cols,
            mask=vh1 & mask_c, other=0.0,
        ).to(tl.float32)

        for r in range(0, ROWS, 4):
            m0 = start_n + r
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            vm0 = m0 < N
            vm1 = m1 < N
            vm2 = m2 < N
            vm3 = m3 < N
            p0 = tl.minimum(m0, N - 1).to(tl.int64)
            p1 = tl.minimum(m1, N - 1).to(tl.int64)
            p2 = tl.minimum(m2, N - 1).to(tl.int64)
            p3 = tl.minimum(m3, N - 1).to(tl.int64)

            x0 = tl.load(X_ptr + p0 * stride_xn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + p1 * stride_xn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + p2 * stride_xn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + p3 * stride_xn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            s1_0 = tl.load(S1_ptr + tl.maximum(m0 - 1, 0).to(tl.int64) * stride_s1, mask=vm0 & (m0 >= 1), other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_ptr + tl.maximum(m0 - 2, 0).to(tl.int64) * stride_s2, mask=vm0 & (m0 >= 2), other=0.0).to(tl.float32)
            s3_0 = tl.load(S3_ptr + tl.maximum(m0 - 3, 0).to(tl.int64) * stride_s3, mask=vm0 & (m0 >= 3), other=0.0).to(tl.float32)

            s1_1 = tl.load(S1_ptr + tl.maximum(m1 - 1, 0).to(tl.int64) * stride_s1, mask=vm1 & (m1 >= 1), other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_ptr + tl.maximum(m1 - 2, 0).to(tl.int64) * stride_s2, mask=vm1 & (m1 >= 2), other=0.0).to(tl.float32)
            s3_1 = tl.load(S3_ptr + tl.maximum(m1 - 3, 0).to(tl.int64) * stride_s3, mask=vm1 & (m1 >= 3), other=0.0).to(tl.float32)

            s1_2 = tl.load(S1_ptr + tl.maximum(m2 - 1, 0).to(tl.int64) * stride_s1, mask=vm2 & (m2 >= 1), other=0.0).to(tl.float32)
            s2_2 = tl.load(S2_ptr + tl.maximum(m2 - 2, 0).to(tl.int64) * stride_s2, mask=vm2 & (m2 >= 2), other=0.0).to(tl.float32)
            s3_2 = tl.load(S3_ptr + tl.maximum(m2 - 3, 0).to(tl.int64) * stride_s3, mask=vm2 & (m2 >= 3), other=0.0).to(tl.float32)

            s1_3 = tl.load(S1_ptr + tl.maximum(m3 - 1, 0).to(tl.int64) * stride_s1, mask=vm3 & (m3 >= 1), other=0.0).to(tl.float32)
            s2_3 = tl.load(S2_ptr + tl.maximum(m3 - 2, 0).to(tl.int64) * stride_s2, mask=vm3 & (m3 >= 2), other=0.0).to(tl.float32)
            s3_3 = tl.load(S3_ptr + tl.maximum(m3 - 3, 0).to(tl.int64) * stride_s3, mask=vm3 & (m3 >= 3), other=0.0).to(tl.float32)

            y0 = x0 * w0
            y0 = y0 + (xm1 * s1_0) * w1
            y0 = y0 + (xm2 * s2_0) * w2
            y0 = y0 + (xm3 * s3_0) * w3
            out0 = (y0 + x0) * inv_sqrt5

            y1 = x1 * w0
            y1 = y1 + (x0 * s1_1) * w1
            y1 = y1 + (xm1 * s2_1) * w2
            y1 = y1 + (xm2 * s3_1) * w3
            out1 = (y1 + x1) * inv_sqrt5

            y2 = x2 * w0
            y2 = y2 + (x1 * s1_2) * w1
            y2 = y2 + (x0 * s2_2) * w2
            y2 = y2 + (xm1 * s3_2) * w3
            out2 = (y2 + x2) * inv_sqrt5

            y3 = x3 * w0
            y3 = y3 + (x2 * s1_3) * w1
            y3 = y3 + (x1 * s2_3) * w2
            y3 = y3 + (x0 * s3_3) * w3
            out3 = (y3 + x3) * inv_sqrt5

            tl.store(OUT_ptr + p0 * stride_on + cols, out0.to(OUT_ptr.dtype.element_ty), mask=vm0 & mask_c)
            tl.store(OUT_ptr + p1 * stride_on + cols, out1.to(OUT_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(OUT_ptr + p2 * stride_on + cols, out2.to(OUT_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(OUT_ptr + p3 * stride_on + cols, out3.to(OUT_ptr.dtype.element_ty), mask=vm3 & mask_c)

            xm3 = x1
            xm2 = x2
            xm1 = x3

    @triton.jit
    def _sconv_kv_fwd_dual_u4_kernel(
        K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        OK_ptr, OV_ptr,
        stride_kn, stride_vn, stride_s1, stride_s2, stride_s3, stride_okn, stride_ovn,
        N, C, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        wk0 = tl.load(WK_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk1 = tl.load(WK_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk2 = tl.load(WK_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk3 = tl.load(WK_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        wv0 = tl.load(WV_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv1 = tl.load(WV_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv2 = tl.load(WV_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv3 = tl.load(WV_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        start_n = pid_n * ROWS

        hm3 = start_n - 3
        vh3 = (start_n >= 3) & (hm3 < N)
        pm3 = tl.maximum(hm3, 0).to(tl.int64)
        km3 = tl.load(K_ptr + pm3 * stride_kn + cols, mask=vh3 & mask_c, other=0.0).to(tl.float32)
        vm3_h = tl.load(V_ptr + pm3 * stride_vn + cols, mask=vh3 & mask_c, other=0.0).to(tl.float32)

        hm2 = start_n - 2
        vh2 = (start_n >= 2) & (hm2 < N)
        pm2 = tl.maximum(hm2, 0).to(tl.int64)
        km2 = tl.load(K_ptr + pm2 * stride_kn + cols, mask=vh2 & mask_c, other=0.0).to(tl.float32)
        vm2_h = tl.load(V_ptr + pm2 * stride_vn + cols, mask=vh2 & mask_c, other=0.0).to(tl.float32)

        hm1 = start_n - 1
        vh1 = (start_n >= 1) & (hm1 < N)
        pm1 = tl.maximum(hm1, 0).to(tl.int64)
        km1 = tl.load(K_ptr + pm1 * stride_kn + cols, mask=vh1 & mask_c, other=0.0).to(tl.float32)
        vm1_h = tl.load(V_ptr + pm1 * stride_vn + cols, mask=vh1 & mask_c, other=0.0).to(tl.float32)

        for r in range(0, ROWS, 4):
            m0 = start_n + r
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            vm0 = m0 < N
            vm1 = m1 < N
            vm2 = m2 < N
            vm3 = m3 < N
            p0 = tl.minimum(m0, N - 1).to(tl.int64)
            p1 = tl.minimum(m1, N - 1).to(tl.int64)
            p2 = tl.minimum(m2, N - 1).to(tl.int64)
            p3 = tl.minimum(m3, N - 1).to(tl.int64)

            k0 = tl.load(K_ptr + p0 * stride_kn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            k1 = tl.load(K_ptr + p1 * stride_kn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            k2 = tl.load(K_ptr + p2 * stride_kn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            k3 = tl.load(K_ptr + p3 * stride_kn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            v0 = tl.load(V_ptr + p0 * stride_vn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            v1 = tl.load(V_ptr + p1 * stride_vn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            v2 = tl.load(V_ptr + p2 * stride_vn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            v3 = tl.load(V_ptr + p3 * stride_vn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            s1_0 = tl.load(S1_ptr + tl.maximum(m0 - 1, 0).to(tl.int64) * stride_s1, mask=vm0 & (m0 >= 1), other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_ptr + tl.maximum(m0 - 2, 0).to(tl.int64) * stride_s2, mask=vm0 & (m0 >= 2), other=0.0).to(tl.float32)
            s3_0 = tl.load(S3_ptr + tl.maximum(m0 - 3, 0).to(tl.int64) * stride_s3, mask=vm0 & (m0 >= 3), other=0.0).to(tl.float32)

            s1_1 = tl.load(S1_ptr + tl.maximum(m1 - 1, 0).to(tl.int64) * stride_s1, mask=vm1 & (m1 >= 1), other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_ptr + tl.maximum(m1 - 2, 0).to(tl.int64) * stride_s2, mask=vm1 & (m1 >= 2), other=0.0).to(tl.float32)
            s3_1 = tl.load(S3_ptr + tl.maximum(m1 - 3, 0).to(tl.int64) * stride_s3, mask=vm1 & (m1 >= 3), other=0.0).to(tl.float32)

            s1_2 = tl.load(S1_ptr + tl.maximum(m2 - 1, 0).to(tl.int64) * stride_s1, mask=vm2 & (m2 >= 1), other=0.0).to(tl.float32)
            s2_2 = tl.load(S2_ptr + tl.maximum(m2 - 2, 0).to(tl.int64) * stride_s2, mask=vm2 & (m2 >= 2), other=0.0).to(tl.float32)
            s3_2 = tl.load(S3_ptr + tl.maximum(m2 - 3, 0).to(tl.int64) * stride_s3, mask=vm2 & (m2 >= 3), other=0.0).to(tl.float32)

            s1_3 = tl.load(S1_ptr + tl.maximum(m3 - 1, 0).to(tl.int64) * stride_s1, mask=vm3 & (m3 >= 1), other=0.0).to(tl.float32)
            s2_3 = tl.load(S2_ptr + tl.maximum(m3 - 2, 0).to(tl.int64) * stride_s2, mask=vm3 & (m3 >= 2), other=0.0).to(tl.float32)
            s3_3 = tl.load(S3_ptr + tl.maximum(m3 - 3, 0).to(tl.int64) * stride_s3, mask=vm3 & (m3 >= 3), other=0.0).to(tl.float32)

            yk0 = k0 * wk0
            yk0 = yk0 + (km1 * s1_0) * wk1
            yk0 = yk0 + (km2 * s2_0) * wk2
            yk0 = yk0 + (km3 * s3_0) * wk3
            ok0 = (yk0 + k0) * inv_sqrt5

            yk1 = k1 * wk0
            yk1 = yk1 + (k0 * s1_1) * wk1
            yk1 = yk1 + (km1 * s2_1) * wk2
            yk1 = yk1 + (km2 * s3_1) * wk3
            ok1 = (yk1 + k1) * inv_sqrt5

            yk2 = k2 * wk0
            yk2 = yk2 + (k1 * s1_2) * wk1
            yk2 = yk2 + (k0 * s2_2) * wk2
            yk2 = yk2 + (km1 * s3_2) * wk3
            ok2 = (yk2 + k2) * inv_sqrt5

            yk3 = k3 * wk0
            yk3 = yk3 + (k2 * s1_3) * wk1
            yk3 = yk3 + (k1 * s2_3) * wk2
            yk3 = yk3 + (k0 * s3_3) * wk3
            ok3 = (yk3 + k3) * inv_sqrt5

            yv0 = v0 * wv0
            yv0 = yv0 + (vm1_h * s1_0) * wv1
            yv0 = yv0 + (vm2_h * s2_0) * wv2
            yv0 = yv0 + (vm3_h * s3_0) * wv3
            ov0 = (yv0 + v0) * inv_sqrt5

            yv1 = v1 * wv0
            yv1 = yv1 + (v0 * s1_1) * wv1
            yv1 = yv1 + (vm1_h * s2_1) * wv2
            yv1 = yv1 + (vm2_h * s3_1) * wv3
            ov1 = (yv1 + v1) * inv_sqrt5

            yv2 = v2 * wv0
            yv2 = yv2 + (v1 * s1_2) * wv1
            yv2 = yv2 + (v0 * s2_2) * wv2
            yv2 = yv2 + (vm1_h * s3_2) * wv3
            ov2 = (yv2 + v2) * inv_sqrt5

            yv3 = v3 * wv0
            yv3 = yv3 + (v2 * s1_3) * wv1
            yv3 = yv3 + (v1 * s2_3) * wv2
            yv3 = yv3 + (v0 * s3_3) * wv3
            ov3 = (yv3 + v3) * inv_sqrt5

            tl.store(OK_ptr + p0 * stride_okn + cols, ok0.to(OK_ptr.dtype.element_ty), mask=vm0 & mask_c)
            tl.store(OK_ptr + p1 * stride_okn + cols, ok1.to(OK_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(OK_ptr + p2 * stride_okn + cols, ok2.to(OK_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(OK_ptr + p3 * stride_okn + cols, ok3.to(OK_ptr.dtype.element_ty), mask=vm3 & mask_c)

            tl.store(OV_ptr + p0 * stride_ovn + cols, ov0.to(OV_ptr.dtype.element_ty), mask=vm0 & mask_c)
            tl.store(OV_ptr + p1 * stride_ovn + cols, ov1.to(OV_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(OV_ptr + p2 * stride_ovn + cols, ov2.to(OV_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(OV_ptr + p3 * stride_ovn + cols, ov3.to(OV_ptr.dtype.element_ty), mask=vm3 & mask_c)

            km3 = k1
            km2 = k2
            km1 = k3
            vm3_h = v1
            vm2_h = v2
            vm1_h = v3

    # ---- Backward kernels: single DW_KV_PART[grid_n, 8, C] buffer (0..3 = K, 4..7 = V) ----

    @triton.jit
    def _sconv_kv_bwd_split_s1_kernel(
        DKY_ptr, DVY_ptr, K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        DK_ptr, DV_ptr, DW_KV_PART_ptr,
        stride_gkn, stride_gvn, stride_kn, stride_vn,
        stride_s1, stride_s2, stride_s3, stride_dkn, stride_dvn,
        N, C, grid_c, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_cb = tl.program_id(1)
        is_v = pid_cb >= grid_c
        pid_c = tl.where(is_v, pid_cb - grid_c, pid_cb)

        DY_ptr = tl.where(is_v, DVY_ptr, DKY_ptr)
        X_ptr = tl.where(is_v, V_ptr, K_ptr)
        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        DX_ptr = tl.where(is_v, DV_ptr, DK_ptr)
        stride_gn = tl.where(is_v, stride_gvn, stride_gkn)
        stride_xn = tl.where(is_v, stride_vn, stride_kn)
        stride_dxn = tl.where(is_v, stride_dvn, stride_dkn)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        start_n = pid_n * ROWS
        end_n = start_n + ROWS

        h1 = end_n
        vh1 = h1 < N
        gp1 = tl.load(
            DY_ptr + tl.minimum(h1, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh1 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        h2 = end_n + 1
        vh2 = h2 < N
        gp2 = tl.load(
            DY_ptr + tl.minimum(h2, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh2 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        h3 = end_n + 2
        vh3 = h3 < N
        gp3 = tl.load(
            DY_ptr + tl.minimum(h3, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh3 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        for idx in range(0, ROWS):
            m = end_n - 1 - idx
            vm = m < N
            pm = tl.minimum(m, N - 1).to(tl.int64)
            xm = tl.load(X_ptr + pm * stride_xn + cols, mask=vm & mask_c, other=0.0).to(tl.float32)
            gm = tl.load(DY_ptr + pm * stride_gn + cols, mask=vm & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

            s1 = tl.load(S1_ptr + pm * stride_s1, mask=vm & ((m + 1) < N), other=0.0).to(tl.float32)
            s2 = tl.load(S2_ptr + pm * stride_s2, mask=vm & ((m + 2) < N), other=0.0).to(tl.float32)
            s3 = tl.load(S3_ptr + pm * stride_s3, mask=vm & ((m + 3) < N), other=0.0).to(tl.float32)

            t1 = gp1 * s1
            t2 = gp2 * s2
            t3 = gp3 * s3

            dx = gm + gm * w0 + t1 * w1 + t2 * w2 + t3 * w3
            dw0 += gm * xm
            dw1 += t1 * xm
            dw2 += t2 * xm
            dw3 += t3 * xm

            tl.store(DX_ptr + pm * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=vm & mask_c)
            gp3 = gp2
            gp2 = gp1
            gp1 = gm

        slot_off = tl.where(is_v, 4, 0)
        base_dw = (pid_n.to(tl.int64) * 8 + slot_off) * C + cols
        tl.store(DW_KV_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)

    @triton.jit
    def _sconv_kv_bwd_split_u4_kernel(
        DKY_ptr, DVY_ptr, K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        DK_ptr, DV_ptr, DW_KV_PART_ptr,
        stride_gkn, stride_gvn, stride_kn, stride_vn,
        stride_s1, stride_s2, stride_s3, stride_dkn, stride_dvn,
        N, C, grid_c, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_cb = tl.program_id(1)
        is_v = pid_cb >= grid_c
        pid_c = tl.where(is_v, pid_cb - grid_c, pid_cb)

        DY_ptr = tl.where(is_v, DVY_ptr, DKY_ptr)
        X_ptr = tl.where(is_v, V_ptr, K_ptr)
        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        DX_ptr = tl.where(is_v, DV_ptr, DK_ptr)
        stride_gn = tl.where(is_v, stride_gvn, stride_gkn)
        stride_xn = tl.where(is_v, stride_vn, stride_kn)
        stride_dxn = tl.where(is_v, stride_dvn, stride_dkn)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        w0 = tl.load(W_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dw3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        start_n = pid_n * ROWS
        top_base = start_n + (ROWS - 4)

        h1 = start_n + ROWS
        vh1 = h1 < N
        gp1 = tl.load(
            DY_ptr + tl.minimum(h1, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh1 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        h2 = start_n + ROWS + 1
        vh2 = h2 < N
        gp2 = tl.load(
            DY_ptr + tl.minimum(h2, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh2 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        h3 = start_n + ROWS + 2
        vh3 = h3 < N
        gp3 = tl.load(
            DY_ptr + tl.minimum(h3, N - 1).to(tl.int64) * stride_gn + cols,
            mask=vh3 & mask_c, other=0.0,
        ).to(tl.float32) * inv_sqrt5

        for b in range(0, ROWS // 4):
            m0 = top_base - b * 4
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            vm0 = m0 < N
            vm1 = m1 < N
            vm2 = m2 < N
            vm3 = m3 < N
            p0 = tl.minimum(m0, N - 1).to(tl.int64)
            p1 = tl.minimum(m1, N - 1).to(tl.int64)
            p2 = tl.minimum(m2, N - 1).to(tl.int64)
            p3 = tl.minimum(m3, N - 1).to(tl.int64)

            x0 = tl.load(X_ptr + p0 * stride_xn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            x1 = tl.load(X_ptr + p1 * stride_xn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            x2 = tl.load(X_ptr + p2 * stride_xn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            x3 = tl.load(X_ptr + p3 * stride_xn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            g0 = tl.load(DY_ptr + p0 * stride_gn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            g1 = tl.load(DY_ptr + p1 * stride_gn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            g2 = tl.load(DY_ptr + p2 * stride_gn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            g3 = tl.load(DY_ptr + p3 * stride_gn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

            s1_3 = tl.load(S1_ptr + p3 * stride_s1, mask=vm3 & ((m3 + 1) < N), other=0.0).to(tl.float32)
            s2_3 = tl.load(S2_ptr + p3 * stride_s2, mask=vm3 & ((m3 + 2) < N), other=0.0).to(tl.float32)
            s3_3 = tl.load(S3_ptr + p3 * stride_s3, mask=vm3 & ((m3 + 3) < N), other=0.0).to(tl.float32)

            s1_2 = tl.load(S1_ptr + p2 * stride_s1, mask=vm2 & ((m2 + 1) < N), other=0.0).to(tl.float32)
            s2_2 = tl.load(S2_ptr + p2 * stride_s2, mask=vm2 & ((m2 + 2) < N), other=0.0).to(tl.float32)
            s3_2 = tl.load(S3_ptr + p2 * stride_s3, mask=vm2 & ((m2 + 3) < N), other=0.0).to(tl.float32)

            s1_1 = tl.load(S1_ptr + p1 * stride_s1, mask=vm1 & ((m1 + 1) < N), other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_ptr + p1 * stride_s2, mask=vm1 & ((m1 + 2) < N), other=0.0).to(tl.float32)
            s3_1 = tl.load(S3_ptr + p1 * stride_s3, mask=vm1 & ((m1 + 3) < N), other=0.0).to(tl.float32)

            s1_0 = tl.load(S1_ptr + p0 * stride_s1, mask=vm0 & ((m0 + 1) < N), other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_ptr + p0 * stride_s2, mask=vm0 & ((m0 + 2) < N), other=0.0).to(tl.float32)
            s3_0 = tl.load(S3_ptr + p0 * stride_s3, mask=vm0 & ((m0 + 3) < N), other=0.0).to(tl.float32)

            t1_3 = gp1 * s1_3
            t2_3 = gp2 * s2_3
            t3_3 = gp3 * s3_3
            dx3 = g3 + g3 * w0 + t1_3 * w1 + t2_3 * w2 + t3_3 * w3
            dw0 += g3 * x3
            dw1 += t1_3 * x3
            dw2 += t2_3 * x3
            dw3 += t3_3 * x3

            t1_2 = g3 * s1_2
            t2_2 = gp1 * s2_2
            t3_2 = gp2 * s3_2
            dx2 = g2 + g2 * w0 + t1_2 * w1 + t2_2 * w2 + t3_2 * w3
            dw0 += g2 * x2
            dw1 += t1_2 * x2
            dw2 += t2_2 * x2
            dw3 += t3_2 * x2

            t1_1 = g2 * s1_1
            t2_1 = g3 * s2_1
            t3_1 = gp1 * s3_1
            dx1 = g1 + g1 * w0 + t1_1 * w1 + t2_1 * w2 + t3_1 * w3
            dw0 += g1 * x1
            dw1 += t1_1 * x1
            dw2 += t2_1 * x1
            dw3 += t3_1 * x1

            t1_0 = g1 * s1_0
            t2_0 = g2 * s2_0
            t3_0 = g3 * s3_0
            dx0 = g0 + g0 * w0 + t1_0 * w1 + t2_0 * w2 + t3_0 * w3
            dw0 += g0 * x0
            dw1 += t1_0 * x0
            dw2 += t2_0 * x0
            dw3 += t3_0 * x0

            tl.store(DX_ptr + p3 * stride_dxn + cols, dx3.to(DX_ptr.dtype.element_ty), mask=vm3 & mask_c)
            tl.store(DX_ptr + p2 * stride_dxn + cols, dx2.to(DX_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(DX_ptr + p1 * stride_dxn + cols, dx1.to(DX_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(DX_ptr + p0 * stride_dxn + cols, dx0.to(DX_ptr.dtype.element_ty), mask=vm0 & mask_c)

            gp1 = g0
            gp2 = g1
            gp3 = g2

        slot_off = tl.where(is_v, 4, 0)
        base_dw = (pid_n.to(tl.int64) * 8 + slot_off) * C + cols
        tl.store(DW_KV_PART_ptr + base_dw + 0 * C, dw0, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 1 * C, dw1, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 2 * C, dw2, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 3 * C, dw3, mask=mask_c)

    @triton.jit
    def _sconv_kv_bwd_dual_u4_kernel(
        DKY_ptr, DVY_ptr, K_ptr, V_ptr, WK_ptr, WV_ptr, S1_ptr, S2_ptr, S3_ptr,
        DK_ptr, DV_ptr, DW_KV_PART_ptr,
        stride_gkn, stride_gvn, stride_kn, stride_vn,
        stride_s1, stride_s2, stride_s3, stride_dkn, stride_dvn,
        N, C, inv_sqrt5,
        ROWS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)

        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        wk0 = tl.load(WK_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk1 = tl.load(WK_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk2 = tl.load(WK_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wk3 = tl.load(WK_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        wv0 = tl.load(WV_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv1 = tl.load(WV_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv2 = tl.load(WV_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wv3 = tl.load(WV_ptr + 3 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dwk0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwk1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwk2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwk3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        dwv0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwv1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwv2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwv3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        start_n = pid_n * ROWS
        top_base = start_n + (ROWS - 4)

        h1 = start_n + ROWS
        vh1 = h1 < N
        ph1 = tl.minimum(h1, N - 1).to(tl.int64)
        gkp1 = tl.load(DKY_ptr + ph1 * stride_gkn + cols, mask=vh1 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
        gvp1 = tl.load(DVY_ptr + ph1 * stride_gvn + cols, mask=vh1 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

        h2 = start_n + ROWS + 1
        vh2 = h2 < N
        ph2 = tl.minimum(h2, N - 1).to(tl.int64)
        gkp2 = tl.load(DKY_ptr + ph2 * stride_gkn + cols, mask=vh2 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
        gvp2 = tl.load(DVY_ptr + ph2 * stride_gvn + cols, mask=vh2 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

        h3 = start_n + ROWS + 2
        vh3 = h3 < N
        ph3 = tl.minimum(h3, N - 1).to(tl.int64)
        gkp3 = tl.load(DKY_ptr + ph3 * stride_gkn + cols, mask=vh3 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
        gvp3 = tl.load(DVY_ptr + ph3 * stride_gvn + cols, mask=vh3 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

        for b in range(0, ROWS // 4):
            m0 = top_base - b * 4
            m1 = m0 + 1
            m2 = m0 + 2
            m3 = m0 + 3
            vm0 = m0 < N
            vm1 = m1 < N
            vm2 = m2 < N
            vm3 = m3 < N
            p0 = tl.minimum(m0, N - 1).to(tl.int64)
            p1 = tl.minimum(m1, N - 1).to(tl.int64)
            p2 = tl.minimum(m2, N - 1).to(tl.int64)
            p3 = tl.minimum(m3, N - 1).to(tl.int64)

            k0 = tl.load(K_ptr + p0 * stride_kn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            k1 = tl.load(K_ptr + p1 * stride_kn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            k2 = tl.load(K_ptr + p2 * stride_kn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            k3 = tl.load(K_ptr + p3 * stride_kn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            v0 = tl.load(V_ptr + p0 * stride_vn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32)
            v1 = tl.load(V_ptr + p1 * stride_vn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32)
            v2 = tl.load(V_ptr + p2 * stride_vn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32)
            v3 = tl.load(V_ptr + p3 * stride_vn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32)

            gk0 = tl.load(DKY_ptr + p0 * stride_gkn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            gk1 = tl.load(DKY_ptr + p1 * stride_gkn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            gk2 = tl.load(DKY_ptr + p2 * stride_gkn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            gk3 = tl.load(DKY_ptr + p3 * stride_gkn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

            gv0 = tl.load(DVY_ptr + p0 * stride_gvn + cols, mask=vm0 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            gv1 = tl.load(DVY_ptr + p1 * stride_gvn + cols, mask=vm1 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            gv2 = tl.load(DVY_ptr + p2 * stride_gvn + cols, mask=vm2 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5
            gv3 = tl.load(DVY_ptr + p3 * stride_gvn + cols, mask=vm3 & mask_c, other=0.0).to(tl.float32) * inv_sqrt5

            s1_3 = tl.load(S1_ptr + p3 * stride_s1, mask=vm3 & ((m3 + 1) < N), other=0.0).to(tl.float32)
            s2_3 = tl.load(S2_ptr + p3 * stride_s2, mask=vm3 & ((m3 + 2) < N), other=0.0).to(tl.float32)
            s3_3 = tl.load(S3_ptr + p3 * stride_s3, mask=vm3 & ((m3 + 3) < N), other=0.0).to(tl.float32)

            s1_2 = tl.load(S1_ptr + p2 * stride_s1, mask=vm2 & ((m2 + 1) < N), other=0.0).to(tl.float32)
            s2_2 = tl.load(S2_ptr + p2 * stride_s2, mask=vm2 & ((m2 + 2) < N), other=0.0).to(tl.float32)
            s3_2 = tl.load(S3_ptr + p2 * stride_s3, mask=vm2 & ((m2 + 3) < N), other=0.0).to(tl.float32)

            s1_1 = tl.load(S1_ptr + p1 * stride_s1, mask=vm1 & ((m1 + 1) < N), other=0.0).to(tl.float32)
            s2_1 = tl.load(S2_ptr + p1 * stride_s2, mask=vm1 & ((m1 + 2) < N), other=0.0).to(tl.float32)
            s3_1 = tl.load(S3_ptr + p1 * stride_s3, mask=vm1 & ((m1 + 3) < N), other=0.0).to(tl.float32)

            s1_0 = tl.load(S1_ptr + p0 * stride_s1, mask=vm0 & ((m0 + 1) < N), other=0.0).to(tl.float32)
            s2_0 = tl.load(S2_ptr + p0 * stride_s2, mask=vm0 & ((m0 + 2) < N), other=0.0).to(tl.float32)
            s3_0 = tl.load(S3_ptr + p0 * stride_s3, mask=vm0 & ((m0 + 3) < N), other=0.0).to(tl.float32)

            tk1_3 = gkp1 * s1_3
            tk2_3 = gkp2 * s2_3
            tk3_3 = gkp3 * s3_3
            dk3 = gk3 + gk3 * wk0 + tk1_3 * wk1 + tk2_3 * wk2 + tk3_3 * wk3
            dwk0 += gk3 * k3
            dwk1 += tk1_3 * k3
            dwk2 += tk2_3 * k3
            dwk3 += tk3_3 * k3

            tk1_2 = gk3 * s1_2
            tk2_2 = gkp1 * s2_2
            tk3_2 = gkp2 * s3_2
            dk2 = gk2 + gk2 * wk0 + tk1_2 * wk1 + tk2_2 * wk2 + tk3_2 * wk3
            dwk0 += gk2 * k2
            dwk1 += tk1_2 * k2
            dwk2 += tk2_2 * k2
            dwk3 += tk3_2 * k2

            tk1_1 = gk2 * s1_1
            tk2_1 = gk3 * s2_1
            tk3_1 = gkp1 * s3_1
            dk1 = gk1 + gk1 * wk0 + tk1_1 * wk1 + tk2_1 * wk2 + tk3_1 * wk3
            dwk0 += gk1 * k1
            dwk1 += tk1_1 * k1
            dwk2 += tk2_1 * k1
            dwk3 += tk3_1 * k1

            tk1_0 = gk1 * s1_0
            tk2_0 = gk2 * s2_0
            tk3_0 = gk3 * s3_0
            dk0 = gk0 + gk0 * wk0 + tk1_0 * wk1 + tk2_0 * wk2 + tk3_0 * wk3
            dwk0 += gk0 * k0
            dwk1 += tk1_0 * k0
            dwk2 += tk2_0 * k0
            dwk3 += tk3_0 * k0

            tv1_3 = gvp1 * s1_3
            tv2_3 = gvp2 * s2_3
            tv3_3 = gvp3 * s3_3
            dv3 = gv3 + gv3 * wv0 + tv1_3 * wv1 + tv2_3 * wv2 + tv3_3 * wv3
            dwv0 += gv3 * v3
            dwv1 += tv1_3 * v3
            dwv2 += tv2_3 * v3
            dwv3 += tv3_3 * v3

            tv1_2 = gv3 * s1_2
            tv2_2 = gvp1 * s2_2
            tv3_2 = gvp2 * s3_2
            dv2 = gv2 + gv2 * wv0 + tv1_2 * wv1 + tv2_2 * wv2 + tv3_2 * wv3
            dwv0 += gv2 * v2
            dwv1 += tv1_2 * v2
            dwv2 += tv2_2 * v2
            dwv3 += tv3_2 * v2

            tv1_1 = gv2 * s1_1
            tv2_1 = gv3 * s2_1
            tv3_1 = gvp1 * s3_1
            dv1 = gv1 + gv1 * wv0 + tv1_1 * wv1 + tv2_1 * wv2 + tv3_1 * wv3
            dwv0 += gv1 * v1
            dwv1 += tv1_1 * v1
            dwv2 += tv2_1 * v1
            dwv3 += tv3_1 * v1

            tv1_0 = gv1 * s1_0
            tv2_0 = gv2 * s2_0
            tv3_0 = gv3 * s3_0
            dv0 = gv0 + gv0 * wv0 + tv1_0 * wv1 + tv2_0 * wv2 + tv3_0 * wv3
            dwv0 += gv0 * v0
            dwv1 += tv1_0 * v0
            dwv2 += tv2_0 * v0
            dwv3 += tv3_0 * v0

            tl.store(DK_ptr + p3 * stride_dkn + cols, dk3.to(DK_ptr.dtype.element_ty), mask=vm3 & mask_c)
            tl.store(DK_ptr + p2 * stride_dkn + cols, dk2.to(DK_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(DK_ptr + p1 * stride_dkn + cols, dk1.to(DK_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(DK_ptr + p0 * stride_dkn + cols, dk0.to(DK_ptr.dtype.element_ty), mask=vm0 & mask_c)

            tl.store(DV_ptr + p3 * stride_dvn + cols, dv3.to(DV_ptr.dtype.element_ty), mask=vm3 & mask_c)
            tl.store(DV_ptr + p2 * stride_dvn + cols, dv2.to(DV_ptr.dtype.element_ty), mask=vm2 & mask_c)
            tl.store(DV_ptr + p1 * stride_dvn + cols, dv1.to(DV_ptr.dtype.element_ty), mask=vm1 & mask_c)
            tl.store(DV_ptr + p0 * stride_dvn + cols, dv0.to(DV_ptr.dtype.element_ty), mask=vm0 & mask_c)

            gkp1 = gk0
            gkp2 = gk1
            gkp3 = gk2
            gvp1 = gv0
            gvp2 = gv1
            gvp3 = gv2

        base_dw = (pid_n.to(tl.int64) * 8) * C + cols
        tl.store(DW_KV_PART_ptr + base_dw + 0 * C, dwk0, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 1 * C, dwk1, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 2 * C, dwk2, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 3 * C, dwk3, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 4 * C, dwv0, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 5 * C, dwv1, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 6 * C, dwv2, mask=mask_c)
        tl.store(DW_KV_PART_ptr + base_dw + 7 * C, dwv3, mask=mask_c)

    @triton.jit
    def _reduce_dw_kv_kernel(
        PART_ptr,
        DWK_ptr,
        DWV_ptr,
        grid_n,
        C,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_t = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        offs_r = tl.arange(0, BLOCK_R)
        stride_gn = 8 * C
        base_tc = pid_t.to(tl.int64) * C + offs_c
        acc = tl.zeros([BLOCK_R, BLOCK_C], dtype=tl.float32)
        gn0 = 0
        while gn0 < grid_n:
            r = gn0 + offs_r
            mask = (r[:, None] < grid_n) & mask_c[None, :]
            ptrs = PART_ptr + r[:, None].to(tl.int64) * stride_gn + base_tc[None, :]
            acc += tl.load(ptrs, mask=mask, other=0.0).to(tl.float32)
            gn0 += BLOCK_R
        s = tl.sum(acc, axis=0)
        if pid_t < 4:
            out_ptrs = DWK_ptr + pid_t.to(tl.int64) * C + offs_c
            tl.store(out_ptrs, s.to(DWK_ptr.dtype.element_ty), mask=mask_c)
        else:
            out_ptrs = DWV_ptr + (pid_t - 4).to(tl.int64) * C + offs_c
            tl.store(out_ptrs, s.to(DWV_ptr.dtype.element_ty), mask=mask_c)


def _reduce_dw_kv(
    dw_kv_part: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch Triton reduction of `(grid_n, 8, C)` FP32 partials directly into `(dwk, dwv)`."""
    if not USE_FUSED_DW_KV_REDUCE or not _use_triton(dw_kv_part):
        dw8 = dw_kv_part.sum(dim=0)
        return (
            dw8[:4].reshape_as(wk).to(wk.dtype).clone(),
            dw8[4:].reshape_as(wv).to(wv.dtype).clone(),
        )
    grid_n, _, C = dw_kv_part.shape
    dwk = torch.empty(wk.shape, dtype=wk.dtype, device=wk.device)
    dwv = torch.empty(wv.shape, dtype=wv.dtype, device=wv.device)
    block_c = 64 if C >= 64 else 32
    block_r = 8 if grid_n >= 16 else 4
    num_warps = 4 if (block_r * block_c) >= 128 else 2
    grid_c = triton.cdiv(C, block_c)
    _reduce_dw_kv_kernel[(grid_c, 8)](
        dw_kv_part,
        dwk,
        dwv,
        grid_n,
        C,
        BLOCK_R=block_r,
        BLOCK_C=block_c,
        num_warps=num_warps,
        num_stages=1,
    )
    return dwk, dwv


def _use_triton(x: torch.Tensor) -> bool:
    if not HAS_TRITON:
        return False
    if x.is_cuda:
        return True
    import os
    return os.environ.get("TRITON_INTERPRET", "0") == "1"


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if (t.ndim == 2 and t.stride(1) == 1) else t.contiguous()


def _prep_w(w: torch.Tensor, C: int) -> torch.Tensor:
    return w.view(4, C) if w.is_contiguous() else w.reshape(4, C).contiguous()


def _safe_mask_ptr(same: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if same.numel() == 0:
        return fallback, 0
    return same, same.stride(0)


def _cpu_fwd_one(
    x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> torch.Tensor:
    N = x.shape[0]
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if N > 1:
        y[1:].add_((xf[:-1] * same1) * wf[1])
    if N > 2:
        y[2:].add_((xf[:-2] * same2) * wf[2])
    if N > 3:
        y[3:].add_((xf[:-3] * same3) * wf[3])
    return ((y + xf) * _INV_SQRT5).to(x.dtype)


def bf16_ulp_max(a: torch.Tensor, b: torch.Tensor) -> int:
    """Exact max ULP distance across all elements of two BF16 tensors (`+0.0` and `-0.0` have 0 distance)."""
    if a.numel() == 0:
        return 0
    ua = a.contiguous().view(torch.int16).to(torch.int32)
    ub = b.contiguous().view(torch.int16).to(torch.int32)
    oa = torch.where(ua < 0, -(ua + 32768), ua)
    ob = torch.where(ub < 0, -(ub + 32768), ub)
    return int((oa - ob).abs().max().item())


def _cpu_bwd_one(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * _INV_SQRT5
    dx = g + g * wf[0]
    dw = torch.empty((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            tlag = g[lag:] * same
            dx[:-lag].add_(tlag * wf[lag])
            dw[lag] = (tlag * xf[:-lag]).sum(dim=0)
        else:
            dw[lag].zero_()
    return dx.to(x.dtype), dw.view_as(w3).to(w3.dtype).contiguous()


def _default_fwd_kv_impl(N: int, C: int) -> str:
    impl = FWD_KV_BY_NC.get((N, C), FWD_KV_BY_C.get(C))
    if impl is not None:
        if impl not in FWD_KV_VARIANTS:
            raise ValueError(f"Unknown FWD_KV_IMPL variant {impl!r}; expected one of {tuple(FWD_KV_VARIANTS)}")
        return impl
    if FWD_KV_IMPL not in FWD_KV_VARIANTS:
        raise ValueError(f"Unknown FWD_KV_IMPL variant {FWD_KV_IMPL!r}; expected one of {tuple(FWD_KV_VARIANTS)}")
    _, _, bc, _ = FWD_KV_VARIANTS[FWD_KV_IMPL]
    if C < bc:
        return "split_u4_r128_bc64_w4"
    return FWD_KV_IMPL


def _default_bwd_kv_impl(N: int, C: int) -> str:
    impl = BWD_KV_BY_NC.get((N, C), BWD_KV_BY_C.get(C))
    if impl is not None:
        if impl not in BWD_KV_VARIANTS:
            raise ValueError(f"Unknown BWD_KV_IMPL variant {impl!r}; expected one of {tuple(BWD_KV_VARIANTS)}")
        return impl
    if BWD_KV_IMPL not in BWD_KV_VARIANTS:
        raise ValueError(f"Unknown BWD_KV_IMPL variant {BWD_KV_IMPL!r}; expected one of {tuple(BWD_KV_VARIANTS)}")
    _, _, bc, _ = BWD_KV_VARIANTS[BWD_KV_IMPL]
    if C < bc:
        return "split_u4_r128_bc64_w4"
    return BWD_KV_IMPL


def _launch_fwd_kv(
    k2: torch.Tensor, v2: torch.Tensor, wk_c: torch.Tensor, wv_c: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    ok: torch.Tensor, ov: torch.Tensor, impl: str,
) -> None:
    N, C = k2.shape
    if C <= 0 or k2.shape != v2.shape:
        raise ValueError(f"Unsupported static_sconv_kv shapes k={tuple(k2.shape)}, v={tuple(v2.shape)}")
    if impl not in FWD_KV_VARIANTS:
        raise ValueError(f"Unknown FWD_KV_IMPL variant {impl!r}; expected one of {tuple(FWD_KV_VARIANTS)}")
    if C < 16 or C % 16 != 0:
        raise ValueError(f"Unsupported static_sconv_kv channel count C={C}; expected positive multiple of 16")
    s1_p, st1 = _safe_mask_ptr(same1, k2)
    s2_p, st2 = _safe_mask_ptr(same2, k2)
    s3_p, st3 = _safe_mask_ptr(same3, k2)
    mode, rows, bc, nw = FWD_KV_VARIANTS[impl]
    if bc > C and bc > 64:
        raise ValueError(f"FWD_KV_IMPL {impl!r} (BLOCK_C={bc}) requires C >= {bc}, got C={C}")
    grid_n = triton.cdiv(N, rows)
    grid_c = triton.cdiv(C, bc)
    if mode == "dual_u4":
        _sconv_kv_fwd_dual_u4_kernel[(grid_n, grid_c)](
            k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, ok, ov,
            k2.stride(0), v2.stride(0), st1, st2, st3, ok.stride(0), ov.stride(0),
            N, C, _INV_SQRT5,
            ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
        )
    elif mode == "split_u4":
        _sconv_kv_fwd_split_u4_kernel[(grid_n, 2 * grid_c)](
            k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, ok, ov,
            k2.stride(0), v2.stride(0), st1, st2, st3, ok.stride(0), ov.stride(0),
            N, C, grid_c, _INV_SQRT5,
            ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
        )
    elif mode == "split_s1":
        _sconv_kv_fwd_split_s1_kernel[(grid_n, 2 * grid_c)](
            k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, ok, ov,
            k2.stride(0), v2.stride(0), st1, st2, st3, ok.stride(0), ov.stride(0),
            N, C, grid_c, _INV_SQRT5,
            ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
        )
    else:
        raise ValueError(f"Unknown FWD_KV_IMPL mode: {mode}")


def _launch_bwd_kv(
    gk2: torch.Tensor, gv2: torch.Tensor, k2: torch.Tensor, v2: torch.Tensor,
    wk_c: torch.Tensor, wv_c: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    dk: torch.Tensor, dv: torch.Tensor, impl: str,
) -> torch.Tensor:
    N, C = k2.shape
    if C <= 0 or k2.shape != v2.shape or gk2.shape != k2.shape or gv2.shape != v2.shape:
        raise ValueError(f"Unsupported static_sconv_kv shapes k={tuple(k2.shape)}, v={tuple(v2.shape)}")
    if impl not in BWD_KV_VARIANTS:
        raise ValueError(f"Unknown BWD_KV_IMPL variant {impl!r}; expected one of {tuple(BWD_KV_VARIANTS)}")
    if C < 16 or C % 16 != 0:
        raise ValueError(f"Unsupported static_sconv_kv channel count C={C}; expected positive multiple of 16")
    s1_p, st1 = _safe_mask_ptr(same1, k2)
    s2_p, st2 = _safe_mask_ptr(same2, k2)
    s3_p, st3 = _safe_mask_ptr(same3, k2)
    mode, rows, bc, nw = BWD_KV_VARIANTS[impl]
    if bc > C and bc > 64:
        raise ValueError(f"BWD_KV_IMPL {impl!r} (BLOCK_C={bc}) requires C >= {bc}, got C={C}")
    grid_n = triton.cdiv(N, rows)
    grid_c = triton.cdiv(C, bc)
    dw_kv_part = torch.empty((grid_n, 8, C), dtype=torch.float32, device=k2.device)
    if mode == "dual_u4":
        _sconv_kv_bwd_dual_u4_kernel[(grid_n, grid_c)](
            gk2, gv2, k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, dk, dv, dw_kv_part,
            gk2.stride(0), gv2.stride(0), k2.stride(0), v2.stride(0),
            st1, st2, st3, dk.stride(0), dv.stride(0),
            N, C, _INV_SQRT5,
            ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
        )
    elif mode == "split_u4":
        _sconv_kv_bwd_split_u4_kernel[(grid_n, 2 * grid_c)](
            gk2, gv2, k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, dk, dv, dw_kv_part,
            gk2.stride(0), gv2.stride(0), k2.stride(0), v2.stride(0),
            st1, st2, st3, dk.stride(0), dv.stride(0),
            N, C, grid_c, _INV_SQRT5,
            ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
        )
    elif mode == "split_s1":
        _sconv_kv_bwd_split_s1_kernel[(grid_n, 2 * grid_c)](
            gk2, gv2, k2, v2, wk_c, wv_c, s1_p, s2_p, s3_p, dk, dv, dw_kv_part,
            gk2.stride(0), gv2.stride(0), k2.stride(0), v2.stride(0),
            st1, st2, st3, dk.stride(0), dv.stride(0),
            N, C, grid_c, _INV_SQRT5,
            ROWS=rows, BLOCK_C=bc, num_warps=nw, num_stages=2,
        )
    else:
        raise ValueError(f"Unknown BWD_KV_IMPL mode: {mode}")
    return dw_kv_part


def _fwd_kv_impl(
    k: torch.Tensor,
    v: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = k.shape
    if N == 0 or C == 0:
        return k.clone(), v.clone()
    if not _use_triton(k):
        return (
            _cpu_fwd_one(k, wk, same1, same2, same3),
            _cpu_fwd_one(v, wv, same1, same2, same3),
        )
    k2 = _prep_2d(k)
    v2 = _prep_2d(v)
    wk_c = _prep_w(wk, C)
    wv_c = _prep_w(wv, C)
    ok = torch.empty((N, C), dtype=k2.dtype, device=k2.device)
    ov = torch.empty((N, C), dtype=v2.dtype, device=v2.device)
    impl = _default_fwd_kv_impl(N, C)
    _launch_fwd_kv(k2, v2, wk_c, wv_c, same1, same2, same3, ok, ov, impl)
    return ok, ov


@torch.library.custom_op("sr35::static_sconv_kv", mutates_args=())
def static_sconv_kv_fwd_op(
    k: torch.Tensor,
    v: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fwd_kv_impl(k, v, wk, wv, same1, same2, same3)


@static_sconv_kv_fwd_op.register_fake
def _(k, v, wk, wv, same1, same2, same3):
    return torch.empty_like(k), torch.empty_like(v)


@torch.library.custom_op("sr35::static_sconv_kv_bwd", mutates_args=())
def static_sconv_kv_bwd_op(
    gy_k: torch.Tensor,
    gy_v: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = k.shape
    if N == 0 or C == 0:
        return (
            torch.zeros_like(k),
            torch.zeros_like(v),
            torch.zeros_like(wk),
            torch.zeros_like(wv),
        )
    if not _use_triton(k):
        dk, dwk = _cpu_bwd_one(gy_k, k, wk, same1, same2, same3)
        dv, dwv = _cpu_bwd_one(gy_v, v, wv, same1, same2, same3)
        return dk, dv, dwk, dwv
    gk2 = _prep_2d(gy_k)
    gv2 = _prep_2d(gy_v)
    k2 = _prep_2d(k)
    v2 = _prep_2d(v)
    wk_c = _prep_w(wk, C)
    wv_c = _prep_w(wv, C)
    dk = torch.empty((N, C), dtype=k2.dtype, device=k2.device)
    dv = torch.empty((N, C), dtype=v2.dtype, device=v2.device)
    impl = _default_bwd_kv_impl(N, C)
    dw_kv_part = _launch_bwd_kv(
        gk2, gv2, k2, v2, wk_c, wv_c, same1, same2, same3, dk, dv, impl
    )
    dwk, dwv = _reduce_dw_kv(dw_kv_part, wk, wv)
    return dk, dv, dwk, dwv


@static_sconv_kv_bwd_op.register_fake
def _(gy_k, gy_v, k, v, wk, wv, same1, same2, same3):
    return (
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(wk),
        torch.empty_like(wv),
    )


def _setup_kv(ctx, inputs, output):
    """Save backward inputs when PyTorch autograd invokes `setup_context`."""
    k, v, wk, wv, same1, same2, same3 = inputs
    ctx.save_for_backward(k, v, wk, wv, same1, same2, same3)


def _bwd_kv(ctx, gy_k, gy_v):
    k, v, wk, wv, same1, same2, same3 = ctx.saved_tensors
    dk, dv, dwk, dwv = static_sconv_kv_bwd_op(
        gy_k, gy_v, k, v, wk, wv, same1, same2, same3
    )
    return dk, dv, dwk, dwv, None, None, None


static_sconv_kv_fwd_op.register_autograd(_bwd_kv, setup_context=_setup_kv)


def static_sconv_kv(
    k: torch.Tensor,
    v: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Paired 4-tap causal depthwise short-conv on `(k, v)` with identical math to two `static_sconv` calls."""
    if MODE == 0:
        from inkling_static_sconv import static_sconv
        return (
            static_sconv(k, wk, same1, same2, same3),
            static_sconv(v, wv, same1, same2, same3),
        )
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        return _fwd_kv_impl(k, v, wk, wv, same1, same2, same3)
    return static_sconv_kv_fwd_op(k, v, wk, wv, same1, same2, same3)


def _fwd_kv_packed_impl(
    kv: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N = kv.shape[0]
    C = wk.shape[-1]
    if N == 0 or C == 0:
        return kv.new_zeros((N, C)), kv.new_zeros((N, C))
    k_s = kv[:, :C]
    v_s = kv[:, C:]
    if not _use_triton(kv):
        return (
            _cpu_fwd_one(k_s, wk, same1, same2, same3),
            _cpu_fwd_one(v_s, wv, same1, same2, same3),
        )
    k2 = _prep_2d(k_s)
    v2 = _prep_2d(v_s)
    wk_c = _prep_w(wk, C)
    wv_c = _prep_w(wv, C)
    ok = torch.empty((N, C), dtype=kv.dtype, device=kv.device)
    ov = torch.empty((N, C), dtype=kv.dtype, device=kv.device)
    impl = _default_fwd_kv_impl(N, C)
    _launch_fwd_kv(k2, v2, wk_c, wv_c, same1, same2, same3, ok, ov, impl)
    return ok, ov


@torch.library.custom_op("sr35::static_sconv_kv_packed", mutates_args=())
def static_sconv_kv_packed_fwd_op(
    kv: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fwd_kv_packed_impl(kv, wk, wv, same1, same2, same3)


@static_sconv_kv_packed_fwd_op.register_fake
def _(kv, wk, wv, same1, same2, same3):
    N = kv.shape[0]
    C = wk.shape[-1]
    return kv.new_empty((N, C)), kv.new_empty((N, C))


@torch.library.custom_op("sr35::static_sconv_kv_packed_bwd", mutates_args=())
def static_sconv_kv_packed_bwd_op(
    gy_k: torch.Tensor,
    gy_v: torch.Tensor,
    kv: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N = kv.shape[0]
    C = wk.shape[-1]
    if N == 0 or C == 0:
        return (
            torch.zeros_like(kv),
            torch.zeros_like(wk),
            torch.zeros_like(wv),
        )
    if not _use_triton(kv):
        dk, dwk = _cpu_bwd_one(gy_k, kv[:, :C], wk, same1, same2, same3)
        dv, dwv = _cpu_bwd_one(gy_v, kv[:, C:], wv, same1, same2, same3)
        return torch.cat((dk, dv), dim=-1), dwk, dwv
    gk2 = _prep_2d(gy_k)
    gv2 = _prep_2d(gy_v)
    k2 = _prep_2d(kv[:, :C])
    v2 = _prep_2d(kv[:, C:])
    wk_c = _prep_w(wk, C)
    wv_c = _prep_w(wv, C)
    dkv = torch.empty((N, 2 * C), dtype=kv.dtype, device=kv.device)
    dk_view = dkv[:, :C]
    dv_view = dkv[:, C:]
    impl = _default_bwd_kv_impl(N, C)
    dw_kv_part = _launch_bwd_kv(
        gk2, gv2, k2, v2, wk_c, wv_c, same1, same2, same3, dk_view, dv_view, impl
    )
    dwk, dwv = _reduce_dw_kv(dw_kv_part, wk, wv)
    return dkv, dwk, dwv


@static_sconv_kv_packed_bwd_op.register_fake
def _(gy_k, gy_v, kv, wk, wv, same1, same2, same3):
    return (
        torch.empty_like(kv),
        torch.empty_like(wk),
        torch.empty_like(wv),
    )


def _setup_kv_packed(ctx, inputs, output):
    """Save backward inputs when PyTorch autograd invokes `setup_context`."""
    kv, wk, wv, same1, same2, same3 = inputs
    ctx.save_for_backward(kv, wk, wv, same1, same2, same3)


def _bwd_kv_packed(ctx, gy_k, gy_v):
    kv, wk, wv, same1, same2, same3 = ctx.saved_tensors
    dkv, dwk, dwv = static_sconv_kv_packed_bwd_op(
        gy_k, gy_v, kv, wk, wv, same1, same2, same3
    )
    return dkv, dwk, dwv, None, None, None


static_sconv_kv_packed_fwd_op.register_autograd(_bwd_kv_packed, setup_context=_setup_kv_packed)


def static_sconv_kv_packed(
    kv: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Paired 4-tap causal depthwise short-conv on packed `kv = [k, v]` of shape `(N, 2*C)`."""
    if MODE == 0:
        from inkling_static_sconv import static_sconv
        C = wk.shape[-1]
        return (
            static_sconv(kv[:, :C].contiguous(), wk, same1, same2, same3),
            static_sconv(kv[:, C:].contiguous(), wv, same1, same2, same3),
        )
    if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
        return _fwd_kv_packed_impl(kv, wk, wv, same1, same2, same3)
    return static_sconv_kv_packed_fwd_op(kv, wk, wv, same1, same2, same3)


def static_sconv_kv_proj(
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    wk: torch.Tensor,
    kw: torch.Tensor,
    wv: torch.Tensor,
    vw: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused `(wk, wv)` linear projection + paired `(K, V)` 4-tap causal short-conv.

    When `k_in is v_in` (`messages is None` across all 4 ladder shapes, including `1.2B`
    `inkling_ckpt._pre`), packs `wkv = cat([wk, wv], dim=0)` so forward runs 1 GEMM
    `kv_raw = k_in @ wkv.T` and backward runs 1 dgrad + 1 wgrad GEMM with zero-copy
    strided `sr35::static_sconv_kv_packed` / `sr35::static_sconv_kv_packed_bwd`.
    """
    dt = k_in.dtype
    if MODE == 0:
        from inkling_static_sconv import static_sconv
        k_raw = torch.nn.functional.linear(k_in, wk.to(dt))
        v_raw = torch.nn.functional.linear(v_in, wv.to(dt))
        return (
            static_sconv(k_raw, kw, same1, same2, same3),
            static_sconv(v_raw, vw, same1, same2, same3),
        )
    C, D = wk.shape
    use_packed = (
        (k_in is v_in)
        and USE_PACKED_KV_PROJ
        and C > 0
        and (C % 8 == 0)
        and PACKED_KV_BY_CD.get((C, D), PACKED_KV_BY_C.get(C, True))
    )
    if use_packed:
        wkv = torch.cat((wk.to(dt), wv.to(dt)), dim=0)
        kv_raw = torch.nn.functional.linear(k_in, wkv)
        return static_sconv_kv_packed(kv_raw, kw, vw, same1, same2, same3)
    k_raw = torch.nn.functional.linear(k_in, wk.to(dt))
    v_raw = torch.nn.functional.linear(v_in, wv.to(dt))
    return static_sconv_kv(k_raw, v_raw, kw, vw, same1, same2, same3)


def static_sconv_kv_ref(
    k: torch.Tensor,
    v: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    from inkling_static_sconv import static_sconv_ref
    return (
        static_sconv_ref(k, wk, same1, same2, same3),
        static_sconv_ref(v, wv, same1, same2, same3),
    )


def select_kv_impl(
    N: int,
    C: int,
    device: torch.device | str = "cuda",
    warmup: int = 8,
    iters: int = 40,
    D: int | None = None,
) -> tuple[str, str, dict[str, dict[str, float]]]:
    """Benchmark candidate forward and backward paired-KV kernels on `(N, C)` and set active winners."""
    global FWD_KV_IMPL, BWD_KV_IMPL
    dev = torch.device(device)
    is_cuda = (dev.type == "cuda")
    is_interp = os.environ.get("TRITON_INTERPRET") == "1"
    if not HAS_TRITON or (not is_cuda and not is_interp):
        raise RuntimeError("select_kv_impl requires Triton + CUDA (or TRITON_INTERPRET=1)")

    FWD_KV_BY_C.pop(C, None)
    FWD_KV_BY_NC.pop((N, C), None)
    BWD_KV_BY_C.pop(C, None)
    BWD_KV_BY_NC.pop((N, C), None)

    from inkling_static_sconv import static_sconv, static_sconv_ref

    gen = torch.Generator(device=dev if is_cuda else "cpu").manual_seed(20261204)
    g_dev = dev if is_cuda else "cpu"
    k = torch.randn((N, C), dtype=torch.bfloat16, device=g_dev, generator=gen).to(dev)
    v = torch.randn((N, C), dtype=torch.bfloat16, device=g_dev, generator=gen).to(dev)
    gk = torch.randn((N, C), dtype=torch.bfloat16, device=g_dev, generator=gen).to(dev)
    gv = torch.randn((N, C), dtype=torch.bfloat16, device=g_dev, generator=gen).to(dev)
    wk = (torch.randn((4, 1, C), dtype=torch.float32, device=g_dev, generator=gen) * 0.2).to(dev)
    wv = (torch.randn((4, 1, C), dtype=torch.float32, device=g_dev, generator=gen) * 0.2).to(dev)

    seg = torch.zeros(N, dtype=torch.int32, device=device)
    for pos in range(2048, N, 2048):
        seg[pos:] += 1
    same1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1)
    same2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1)
    same3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1)

    with torch.no_grad():
        ok_stock = static_sconv(k, wk, same1, same2, same3)
        ov_stock = static_sconv(v, wv, same1, same2, same3)

    # Exact FP64 reference for backward (1-ULP elementwise BF16 bound + FP64 dW check)
    k_r64 = k.double().requires_grad_(True)
    v_r64 = v.double().requires_grad_(True)
    wk_r64 = wk.double().requires_grad_(True)
    wv_r64 = wv.double().requires_grad_(True)
    ok_r64 = static_sconv_ref(k_r64, wk_r64, same1.double(), same2.double(), same3.double())
    ov_r64 = static_sconv_ref(v_r64, wv_r64, same1.double(), same2.double(), same3.double())
    torch.autograd.backward((ok_r64, ov_r64), (gk.double(), gv.double()))
    dk_ref64, dv_ref64 = k_r64.grad.detach(), v_r64.grad.detach()
    dwk_ref64, dwv_ref64 = wk_r64.grad.detach(), wv_r64.grad.detach()
    _, exp_dk = torch.frexp(dk_ref64.abs())
    _, exp_dv = torch.frexp(dv_ref64.abs())
    dk_bound64 = torch.ldexp(torch.ones_like(dk_ref64), exp_dk - 8) + 1e-6
    dv_bound64 = torch.ldexp(torch.ones_like(dv_ref64), exp_dv - 8) + 1e-6

    wk_c = _prep_w(wk, C)
    wv_c = _prep_w(wv, C)
    ok = torch.empty_like(k)
    ov = torch.empty_like(v)
    ok2 = torch.empty_like(k)
    ov2 = torch.empty_like(v)
    if USE_PACKED_KV_PROJ and C > 0 and (C % 8 == 0):
        kv_bench = torch.cat((k, v), dim=1)
        dkv_bench = torch.empty_like(kv_bench)
        dkv_bench2 = torch.empty_like(kv_bench)
        k_in_b = kv_bench[:, :C]
        v_in_b = kv_bench[:, C:]
        dk_b = dkv_bench[:, :C]
        dv_b = dkv_bench[:, C:]
        dk_b2 = dkv_bench2[:, :C]
        dv_b2 = dkv_bench2[:, C:]
    else:
        k_in_b, v_in_b = k, v
        dk_b = torch.empty_like(k)
        dv_b = torch.empty_like(v)
        dk_b2 = torch.empty_like(k)
        dv_b2 = torch.empty_like(v)

    s_ev = torch.cuda.Event(enable_timing=True) if is_cuda else None
    e_ev = torch.cuda.Event(enable_timing=True) if is_cuda else None

    fwd_times: dict[str, float] = {}
    for name, (_, _, bc_v, _) in FWD_KV_VARIANTS.items():
        if bc_v > C or (C % 16 != 0 and bc_v > 64):
            continue
        try:
            _launch_fwd_kv(k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, ok, ov, name)
            _launch_fwd_kv(k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, ok2, ov2, name)
            if is_cuda:
                torch.cuda.synchronize()
        except Exception:
            continue
        if not (torch.equal(ok, ok2) and torch.equal(ov, ov2)):
            continue
        if is_cuda:
            if not (torch.equal(ok, ok_stock) and torch.equal(ov, ov_stock)):
                continue
        else:
            if int((ok.view(torch.int16) - ok_stock.view(torch.int16)).abs().max().item()) > 1:
                continue
            if int((ov.view(torch.int16) - ov_stock.view(torch.int16)).abs().max().item()) > 1:
                continue
        if is_cuda:
            for _ in range(warmup):
                _launch_fwd_kv(k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, ok, ov, name)
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(iters):
                _launch_fwd_kv(k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, ok, ov, name)
            e_ev.record()
            torch.cuda.synchronize()
            fwd_times[name] = s_ev.elapsed_time(e_ev) * 1000.0 / iters
        else:
            fwd_times[name] = 0.0

    if not fwd_times:
        raise RuntimeError(f"select_kv_impl: no 0-ULP deterministic forward variant passed for (N={N}, C={C})")
    FWD_KV_IMPL = min(fwd_times, key=fwd_times.get)
    FWD_KV_BY_C[C] = FWD_KV_IMPL
    FWD_KV_BY_NC[(N, C)] = FWD_KV_IMPL

    bwd_times: dict[str, float] = {}
    dwk_norm = max(dwk_ref64.norm().item(), 1e-12)
    dwv_norm = max(dwv_ref64.norm().item(), 1e-12)
    for name, (_, _, bc_v, _) in BWD_KV_VARIANTS.items():
        if bc_v > C or (C % 16 != 0 and bc_v > 64):
            continue
        try:
            dw_part = _launch_bwd_kv(gk, gv, k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, dk_b, dv_b, name)
            dwk, dwv = _reduce_dw_kv(dw_part, wk, wv)
            dw_part2 = _launch_bwd_kv(gk, gv, k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, dk_b2, dv_b2, name)
            dwk2, dwv2 = _reduce_dw_kv(dw_part2, wk, wv)
            if is_cuda:
                torch.cuda.synchronize()
        except Exception:
            continue
        if not (
            torch.equal(dk_b, dk_b2)
            and torch.equal(dv_b, dv_b2)
            and torch.equal(dwk, dwk2)
            and torch.equal(dwv, dwv2)
        ):
            continue
        if bool(((dk_b.double() - dk_ref64).abs() > dk_bound64).any().item()):
            continue
        if bool(((dv_b.double() - dv_ref64).abs() > dv_bound64).any().item()):
            continue
        dw_rel = max(
            (dwk.double() - dwk_ref64).norm().item() / dwk_norm,
            (dwv.double() - dwv_ref64).norm().item() / dwv_norm,
        )
        if dw_rel > 1e-5:
            continue
        if is_cuda:
            for _ in range(warmup):
                dw_part = _launch_bwd_kv(gk, gv, k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, dk_b, dv_b, name)
                _reduce_dw_kv(dw_part, wk, wv)
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(iters):
                dw_part = _launch_bwd_kv(gk, gv, k_in_b, v_in_b, wk_c, wv_c, same1, same2, same3, dk_b, dv_b, name)
                _reduce_dw_kv(dw_part, wk, wv)
            e_ev.record()
            torch.cuda.synchronize()
            bwd_times[name] = s_ev.elapsed_time(e_ev) * 1000.0 / iters
        else:
            bwd_times[name] = 0.0

    if not bwd_times:
        raise RuntimeError(f"select_kv_impl: no 1-ULP deterministic backward variant passed for (N={N}, C={C})")
    BWD_KV_IMPL = min(bwd_times, key=bwd_times.get)
    BWD_KV_BY_C[C] = BWD_KV_IMPL
    BWD_KV_BY_NC[(N, C)] = BWD_KV_IMPL

    e2e_stats: dict[str, float] = {}
    prev_mode = MODE
    if is_cuda and C > 0 and (C % 8 == 0):
        set_enabled(True)
        try:
            D_eff = (
                {128: 512, 256: (768 if N >= 65536 else 1024), 512: 2048}.get(C, 4 * C)
                if D is None
                else int(D)
            )
            kv_chk = torch.randn((N, 2 * C), dtype=torch.bfloat16, device=device, generator=gen)
            kv_a = kv_chk.detach().requires_grad_(True)
            wk_a = wk.detach().requires_grad_(True)
            wv_a = wv.detach().requires_grad_(True)
            ok_pk0, ov_pk0 = static_sconv_kv_packed(kv_a, wk_a, wv_a, same1, same2, same3)
            torch.autograd.backward((ok_pk0, ov_pk0), (gk, gv))

            k_b = kv_chk[:, :C].contiguous().detach().requires_grad_(True)
            v_b = kv_chk[:, C:].contiguous().detach().requires_grad_(True)
            wk_b = wk.detach().requires_grad_(True)
            wv_b = wv.detach().requires_grad_(True)
            ok_un0, ov_un0 = static_sconv_kv(k_b, v_b, wk_b, wv_b, same1, same2, same3)
            torch.autograd.backward((ok_un0, ov_un0), (gk, gv))

            pk_kern_err = max(
                (ok_pk0.float() - ok_un0.float()).abs().max().item(),
                (ov_pk0.float() - ov_un0.float()).abs().max().item(),
                (kv_a.grad[:, :C].float() - k_b.grad.float()).abs().max().item(),
                (kv_a.grad[:, C:].float() - v_b.grad.float()).abs().max().item(),
                (wk_a.grad.float() - wk_b.grad.float()).abs().max().item(),
                (wv_a.grad.float() - wv_b.grad.float()).abs().max().item(),
            )

            N_chk = min(N, 8192)
            s1_c = same1[: max(N_chk - 1, 0)]
            s2_c = same2[: max(N_chk - 2, 0)]
            s3_c = same3[: max(N_chk - 3, 0)]
            x_c = torch.randn((N_chk, D_eff), dtype=torch.bfloat16, device=device, generator=gen)
            w_k_c = torch.randn((C, D_eff), dtype=torch.float32, device=device, generator=gen) * (D_eff ** -0.5)
            w_v_c = torch.randn((C, D_eff), dtype=torch.float32, device=device, generator=gen) * (D_eff ** -0.5)
            gk_c = gk[:N_chk]
            gv_c = gv[:N_chk]

            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                x_f = x_c.float().detach().requires_grad_(True)
                wk_lin_f = w_k_c.float().detach().requires_grad_(True)
                wv_lin_f = w_v_c.float().detach().requires_grad_(True)
                kw_f = wk.float().detach().requires_grad_(True)
                vw_f = wv.float().detach().requires_grad_(True)
                ok_f = static_sconv_ref(
                    torch.nn.functional.linear(x_f, wk_lin_f), kw_f, s1_c, s2_c, s3_c
                )
                ov_f = static_sconv_ref(
                    torch.nn.functional.linear(x_f, wv_lin_f), vw_f, s1_c, s2_c, s3_c
                )
                torch.autograd.backward((ok_f, ov_f), (gk_c.float(), gv_c.float()))
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            x_u = x_c.detach().requires_grad_(True)
            wk_lin_u = w_k_c.detach().requires_grad_(True)
            wv_lin_u = w_v_c.detach().requires_grad_(True)
            kw_u = wk.detach().requires_grad_(True)
            vw_u = wv.detach().requires_grad_(True)
            ok_u, ov_u = static_sconv_kv(
                torch.nn.functional.linear(x_u, wk_lin_u.to(torch.bfloat16)),
                torch.nn.functional.linear(x_u, wv_lin_u.to(torch.bfloat16)),
                kw_u, vw_u, s1_c, s2_c, s3_c,
            )
            torch.autograd.backward((ok_u, ov_u), (gk_c, gv_c))

            x_p = x_c.detach().requires_grad_(True)
            wk_lin_p = w_k_c.detach().requires_grad_(True)
            wv_lin_p = w_v_c.detach().requires_grad_(True)
            kw_p = wk.detach().requires_grad_(True)
            vw_p = wv.detach().requires_grad_(True)
            wkv_p = torch.cat((wk_lin_p.to(torch.bfloat16), wv_lin_p.to(torch.bfloat16)), dim=0)
            ok_p, ov_p = static_sconv_kv_packed(
                torch.nn.functional.linear(x_p, wkv_p), kw_p, vw_p, s1_c, s2_c, s3_c
            )
            torch.autograd.backward((ok_p, ov_p), (gk_c, gv_c))

            def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
                return (a.float() - b.float()).norm().item() / max(b.float().norm().item(), 1e-12)

            unp_rel_f32 = max(
                _rel_err(ok_u, ok_f),
                _rel_err(ov_u, ov_f),
                _rel_err(x_u.grad, x_f.grad),
                _rel_err(wk_lin_u.grad, wk_lin_f.grad),
                _rel_err(wv_lin_u.grad, wv_lin_f.grad),
                _rel_err(kw_u.grad, kw_f.grad),
                _rel_err(vw_u.grad, vw_f.grad),
            )
            pk_rel_f32 = max(
                _rel_err(ok_p, ok_f),
                _rel_err(ov_p, ov_f),
                _rel_err(x_p.grad, x_f.grad),
                _rel_err(wk_lin_p.grad, wk_lin_f.grad),
                _rel_err(wv_lin_p.grad, wv_lin_f.grad),
                _rel_err(kw_p.grad, kw_f.grad),
                _rel_err(vw_p.grad, vw_f.grad),
            )

            x_b = torch.randn((N, D_eff), dtype=torch.bfloat16, device=device, generator=gen)
            wk_lin_b = w_k_c.detach().requires_grad_(True)
            wv_lin_b = w_v_c.detach().requires_grad_(True)
            kw_t = wk.detach().requires_grad_(True)
            vw_t = wv.detach().requires_grad_(True)
            e2e_iters = max(12, iters // 2)

            def _step_unp():
                wk_lin_b.grad = None
                wv_lin_b.grad = None
                kw_t.grad = None
                vw_t.grad = None
                xi = x_b.detach().requires_grad_(True)
                kr = torch.nn.functional.linear(xi, wk_lin_b.to(torch.bfloat16))
                vr = torch.nn.functional.linear(xi, wv_lin_b.to(torch.bfloat16))
                ok_i, ov_i = static_sconv_kv(kr, vr, kw_t, vw_t, same1, same2, same3)
                torch.autograd.backward((ok_i, ov_i), (gk, gv))

            def _step_pk():
                wk_lin_b.grad = None
                wv_lin_b.grad = None
                kw_t.grad = None
                vw_t.grad = None
                xi = x_b.detach().requires_grad_(True)
                wkv_i = torch.cat((wk_lin_b.to(torch.bfloat16), wv_lin_b.to(torch.bfloat16)), dim=0)
                kvr = torch.nn.functional.linear(xi, wkv_i)
                ok_i, ov_i = static_sconv_kv_packed(kvr, kw_t, vw_t, same1, same2, same3)
                torch.autograd.backward((ok_i, ov_i), (gk, gv))

            for _ in range(warmup):
                _step_unp()
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(e2e_iters):
                _step_unp()
            e_ev.record()
            torch.cuda.synchronize()
            t_unp = s_ev.elapsed_time(e_ev) * 1000.0 / e2e_iters

            for _ in range(warmup):
                _step_pk()
            torch.cuda.synchronize()
            s_ev.record()
            for _ in range(e2e_iters):
                _step_pk()
            e_ev.record()
            torch.cuda.synchronize()
            t_pk = s_ev.elapsed_time(e_ev) * 1000.0 / e2e_iters

            use_pk = bool(
                USE_PACKED_KV_PROJ
                and pk_kern_err == 0.0
                and pk_rel_f32 <= max(4.5e-3, 1.05 * unp_rel_f32)
                and t_pk < 0.995 * t_unp
            )
            PACKED_KV_BY_CD[(C, D_eff)] = use_pk
            PACKED_KV_BY_C[C] = use_pk
            e2e_stats = {
                "unpacked_us": t_unp,
                "packed_us": t_pk,
                "pk_kern_err": pk_kern_err,
                "unp_rel_f32": unp_rel_f32,
                "pk_rel_f32": pk_rel_f32,
                "packed": float(use_pk),
            }
        finally:
            set_enabled(bool(prev_mode != 0))

    return FWD_KV_IMPL, BWD_KV_IMPL, {"fwd": fwd_times, "bwd": bwd_times, "e2e": e2e_stats}


def select_kv_impl_map(
    device: torch.device | str,
    cs_list: list[int],
    N: int = 65536,
    iters: int = 30,
    D: int | None = None,
) -> tuple[dict[int, tuple[str, str]], list[str]]:
    """`inkling_static_sconv.select_bwd_impl`-compatible selector returning `({C: (fwd, bwd)}, lines)`."""
    choice: dict[int, tuple[str, str]] = {}
    lines: list[str] = []
    for C in cs_list:
        f_kv, b_kv, kv_t = select_kv_impl(N, int(C), device=device, warmup=6, iters=iters, D=D)
        choice[int(C)] = (f_kv, b_kv)
        f_us = kv_t["fwd"].get(f_kv, float("nan"))
        b_us = kv_t["bwd"].get(b_kv, float("nan"))
        e2e = kv_t.get("e2e", {})
        if e2e:
            pk_flag = "ON" if e2e.get("packed", 0.0) > 0.5 else "OFF"
            lines.append(
                f"[sconv_kv] N={N} C_kv={int(C)} fwd={f_kv}({f_us:.1f}us) bwd={b_kv}({b_us:.1f}us) "
                f"e2e_unp={e2e['unpacked_us']:.1f}us e2e_pk={e2e['packed_us']:.1f}us "
                f"pk_rel_f32={e2e['pk_rel_f32']:.2e} packed={pk_flag}"
            )
        else:
            lines.append(f"[sconv_kv] N={N} C_kv={int(C)} fwd={f_kv}({f_us:.1f}us) bwd={b_kv}({b_us:.1f}us)")
    return choice, lines
