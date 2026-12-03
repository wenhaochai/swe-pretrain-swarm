"""Opaque `torch.library.custom_op` + Fused 2-D Triton Short-Conv Kernels for `Inkling2Mini`.

Eliminates TorchInductor's catastrophic `[4, C]` serial `N=32,768` column-reduction fusion across all `96`
short-conv calls per step (`88` `static_sconv` + `8` `dynamic_sconv`, `sr-71/d-inkling-sconv` #7226495 & #ee427b6):
  1. Both `static_sconv` and `dynamic_sconv` are registered as opaque `torch.library.custom_op` pairs
     (`sr03::static_sconv` / `sr03::static_sconv_bwd`, `sr03::dyn_sconv` / `sr03::dyn_sconv_bwd`), preventing
     Inductor from fusing `unweighted_rms_norm_f32` / `l2_clip` backward into `[4, N, C].sum(1)`.
  2. On CUDA (and `TRITON_INTERPRET=1`), executes single-pass 2-D (`BLOCK_N=128 x BLOCK_C=64`) Triton forward
     and deterministic tile-partial-sum backward kernels (`0` `atomic_add`, `0` `[4, N, C]` temporary HBM tensors).
  3. Includes pre-clock `verify_cuda(device)` self-check with automatic fallback to analytic eager inside the
     same opaque `custom_op` boundary if needed.
"""
import math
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

_USE_TRITON_SCONV = True
_INV_SQRT5 = 1.0 / math.sqrt(5.0)
_INV_3 = 1.0 / 3.0


if _HAS_TRITON:
    @triton.jit
    def _static_sconv_fwd_kernel(
        x_ptr,
        w_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        y_ptr,
        N,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C

        w0 = tl.load(w_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        x0 = tl.load(
            x_ptr + offs_n[:, None] * C + offs_c[None, :],
            mask=mask_n[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        m1 = (offs_n >= 1) & mask_n
        s1 = tl.load(s1_ptr + (offs_n - 1), mask=m1, other=0.0).to(tl.float32)
        xm1 = tl.load(
            x_ptr + (offs_n - 1)[:, None] * C + offs_c[None, :],
            mask=m1[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        m2 = (offs_n >= 2) & mask_n
        s2 = tl.load(s2_ptr + (offs_n - 2), mask=m2, other=0.0).to(tl.float32)
        xm2 = tl.load(
            x_ptr + (offs_n - 2)[:, None] * C + offs_c[None, :],
            mask=m2[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        m3 = (offs_n >= 3) & mask_n
        s3 = tl.load(s3_ptr + (offs_n - 3), mask=m3, other=0.0).to(tl.float32)
        xm3 = tl.load(
            x_ptr + (offs_n - 3)[:, None] * C + offs_c[None, :],
            mask=m3[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        y = (
            x0 * w0[None, :]
            + (xm1 * s1[:, None]) * w1[None, :]
            + (xm2 * s2[:, None]) * w2[None, :]
            + (xm3 * s3[:, None]) * w3[None, :]
        )
        out = (y + x0) * 0.4472135954999579
        tl.store(
            y_ptr + offs_n[:, None] * C + offs_c[None, :],
            out.to(y_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_c[None, :],
        )

    @triton.jit
    def _static_sconv_bwd_kernel(
        gy_ptr,
        x_ptr,
        w_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        dx_ptr,
        dw_tiles_ptr,
        N,
        C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = offs_n < N
        mask_c = offs_c < C

        w0 = tl.load(w_ptr + 0 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * C + offs_c, mask=mask_c, other=0.0).to(tl.float32)

        g0 = tl.load(
            gy_ptr + offs_n[:, None] * C + offs_c[None, :],
            mask=mask_n[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32) * 0.4472135954999579

        mp1 = (offs_n + 1) < N
        sp1 = tl.load(s1_ptr + offs_n, mask=mp1, other=0.0).to(tl.float32)
        gp1 = tl.load(
            gy_ptr + (offs_n + 1)[:, None] * C + offs_c[None, :],
            mask=mp1[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32) * 0.4472135954999579

        mp2 = (offs_n + 2) < N
        sp2 = tl.load(s2_ptr + offs_n, mask=mp2, other=0.0).to(tl.float32)
        gp2 = tl.load(
            gy_ptr + (offs_n + 2)[:, None] * C + offs_c[None, :],
            mask=mp2[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32) * 0.4472135954999579

        mp3 = (offs_n + 3) < N
        sp3 = tl.load(s3_ptr + offs_n, mask=mp3, other=0.0).to(tl.float32)
        gp3 = tl.load(
            gy_ptr + (offs_n + 3)[:, None] * C + offs_c[None, :],
            mask=mp3[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32) * 0.4472135954999579

        dx = (
            g0 * (1.0 + w0[None, :])
            + (gp1 * sp1[:, None]) * w1[None, :]
            + (gp2 * sp2[:, None]) * w2[None, :]
            + (gp3 * sp3[:, None]) * w3[None, :]
        )
        tl.store(
            dx_ptr + offs_n[:, None] * C + offs_c[None, :],
            dx.to(dx_ptr.dtype.element_ty),
            mask=mask_n[:, None] & mask_c[None, :],
        )

        x0 = tl.load(
            x_ptr + offs_n[:, None] * C + offs_c[None, :],
            mask=mask_n[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        mm1 = (offs_n >= 1) & mask_n
        sm1 = tl.load(s1_ptr + (offs_n - 1), mask=mm1, other=0.0).to(tl.float32)
        xm1 = tl.load(
            x_ptr + (offs_n - 1)[:, None] * C + offs_c[None, :],
            mask=mm1[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        mm2 = (offs_n >= 2) & mask_n
        sm2 = tl.load(s2_ptr + (offs_n - 2), mask=mm2, other=0.0).to(tl.float32)
        xm2 = tl.load(
            x_ptr + (offs_n - 2)[:, None] * C + offs_c[None, :],
            mask=mm2[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        mm3 = (offs_n >= 3) & mask_n
        sm3 = tl.load(s3_ptr + (offs_n - 3), mask=mm3, other=0.0).to(tl.float32)
        xm3 = tl.load(
            x_ptr + (offs_n - 3)[:, None] * C + offs_c[None, :],
            mask=mm3[:, None] & mask_c[None, :],
            other=0.0,
        ).to(tl.float32)

        dw0 = tl.sum(g0 * x0, axis=0)
        dw1 = tl.sum(g0 * (xm1 * sm1[:, None]), axis=0)
        dw2 = tl.sum(g0 * (xm2 * sm2[:, None]), axis=0)
        dw3 = tl.sum(g0 * (xm3 * sm3[:, None]), axis=0)

        tile_base = pid_n * (4 * C)
        tl.store(dw_tiles_ptr + tile_base + 0 * C + offs_c, dw0, mask=mask_c)
        tl.store(dw_tiles_ptr + tile_base + 1 * C + offs_c, dw1, mask=mask_c)
        tl.store(dw_tiles_ptr + tile_base + 2 * C + offs_c, dw2, mask=mask_c)
        tl.store(dw_tiles_ptr + tile_base + 3 * C + offs_c, dw3, mask=mask_c)

    @triton.jit
    def _dyn_sconv_fwd_kernel(
        x_ptr,
        dyn_w_ptr,
        st_w_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        y_ptr,
        N,
        C,
        NUM_HEADS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_h * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_n = offs_n < N

        st0 = tl.load(st_w_ptr + 0 * C + offs_c).to(tl.float32)
        st1 = tl.load(st_w_ptr + 1 * C + offs_c).to(tl.float32)
        st2 = tl.load(st_w_ptr + 2 * C + offs_c).to(tl.float32)
        st3 = tl.load(st_w_ptr + 3 * C + offs_c).to(tl.float32)

        dw_base = (offs_n * NUM_HEADS + pid_h) * 4
        dw0 = tl.load(dyn_w_ptr + dw_base + 0, mask=mask_n, other=0.0).to(tl.float32)
        dw1 = tl.load(dyn_w_ptr + dw_base + 1, mask=mask_n, other=0.0).to(tl.float32)
        dw2 = tl.load(dyn_w_ptr + dw_base + 2, mask=mask_n, other=0.0).to(tl.float32)
        dw3 = tl.load(dyn_w_ptr + dw_base + 3, mask=mask_n, other=0.0).to(tl.float32)

        x0 = tl.load(x_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

        m1 = (offs_n >= 1) & mask_n
        s1 = tl.load(s1_ptr + (offs_n - 1), mask=m1, other=0.0).to(tl.float32)
        xm1 = tl.load(x_ptr + (offs_n - 1)[:, None] * C + offs_c[None, :], mask=m1[:, None], other=0.0).to(tl.float32)

        m2 = (offs_n >= 2) & mask_n
        s2 = tl.load(s2_ptr + (offs_n - 2), mask=m2, other=0.0).to(tl.float32)
        xm2 = tl.load(x_ptr + (offs_n - 2)[:, None] * C + offs_c[None, :], mask=m2[:, None], other=0.0).to(tl.float32)

        m3 = (offs_n >= 3) & mask_n
        s3 = tl.load(s3_ptr + (offs_n - 3), mask=m3, other=0.0).to(tl.float32)
        xm3 = tl.load(x_ptr + (offs_n - 3)[:, None] * C + offs_c[None, :], mask=m3[:, None], other=0.0).to(tl.float32)

        y = (
            x0 * (st0[None, :] + dw0[:, None])
            + (xm1 * s1[:, None]) * (st1[None, :] + dw1[:, None])
            + (xm2 * s2[:, None]) * (st2[None, :] + dw2[:, None])
            + (xm3 * s3[:, None]) * (st3[None, :] + dw3[:, None])
        )
        out = (y + x0) * (1.0 / 3.0)
        tl.store(y_ptr + offs_n[:, None] * C + offs_c[None, :], out.to(y_ptr.dtype.element_ty), mask=mask_n[:, None])

    @triton.jit
    def _dyn_sconv_bwd_kernel(
        gy_ptr,
        x_ptr,
        dyn_w_ptr,
        st_w_ptr,
        s1_ptr,
        s2_ptr,
        s3_ptr,
        dx_ptr,
        d_dyn_ptr,
        d_st_tiles_ptr,
        N,
        C,
        NUM_HEADS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_h * BLOCK_HD + tl.arange(0, BLOCK_HD)
        mask_n = offs_n < N

        st0 = tl.load(st_w_ptr + 0 * C + offs_c).to(tl.float32)
        st1 = tl.load(st_w_ptr + 1 * C + offs_c).to(tl.float32)
        st2 = tl.load(st_w_ptr + 2 * C + offs_c).to(tl.float32)
        st3 = tl.load(st_w_ptr + 3 * C + offs_c).to(tl.float32)

        g0 = tl.load(
            gy_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0
        ).to(tl.float32) * (1.0 / 3.0)
        dw0 = tl.load(dyn_w_ptr + (offs_n * NUM_HEADS + pid_h) * 4 + 0, mask=mask_n, other=0.0).to(tl.float32)

        mp1 = (offs_n + 1) < N
        sp1 = tl.load(s1_ptr + offs_n, mask=mp1, other=0.0).to(tl.float32)
        gp1 = tl.load(
            gy_ptr + (offs_n + 1)[:, None] * C + offs_c[None, :], mask=mp1[:, None], other=0.0
        ).to(tl.float32) * (1.0 / 3.0)
        dw1_p1 = tl.load(dyn_w_ptr + ((offs_n + 1) * NUM_HEADS + pid_h) * 4 + 1, mask=mp1, other=0.0).to(tl.float32)

        mp2 = (offs_n + 2) < N
        sp2 = tl.load(s2_ptr + offs_n, mask=mp2, other=0.0).to(tl.float32)
        gp2 = tl.load(
            gy_ptr + (offs_n + 2)[:, None] * C + offs_c[None, :], mask=mp2[:, None], other=0.0
        ).to(tl.float32) * (1.0 / 3.0)
        dw2_p2 = tl.load(dyn_w_ptr + ((offs_n + 2) * NUM_HEADS + pid_h) * 4 + 2, mask=mp2, other=0.0).to(tl.float32)

        mp3 = (offs_n + 3) < N
        sp3 = tl.load(s3_ptr + offs_n, mask=mp3, other=0.0).to(tl.float32)
        gp3 = tl.load(
            gy_ptr + (offs_n + 3)[:, None] * C + offs_c[None, :], mask=mp3[:, None], other=0.0
        ).to(tl.float32) * (1.0 / 3.0)
        dw3_p3 = tl.load(dyn_w_ptr + ((offs_n + 3) * NUM_HEADS + pid_h) * 4 + 3, mask=mp3, other=0.0).to(tl.float32)

        dx = (
            g0 * (1.0 + st0[None, :] + dw0[:, None])
            + (gp1 * sp1[:, None]) * (st1[None, :] + dw1_p1[:, None])
            + (gp2 * sp2[:, None]) * (st2[None, :] + dw2_p2[:, None])
            + (gp3 * sp3[:, None]) * (st3[None, :] + dw3_p3[:, None])
        )
        tl.store(dx_ptr + offs_n[:, None] * C + offs_c[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask_n[:, None])

        x0 = tl.load(x_ptr + offs_n[:, None] * C + offs_c[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)

        mm1 = (offs_n >= 1) & mask_n
        sm1 = tl.load(s1_ptr + (offs_n - 1), mask=mm1, other=0.0).to(tl.float32)
        xm1 = tl.load(x_ptr + (offs_n - 1)[:, None] * C + offs_c[None, :], mask=mm1[:, None], other=0.0).to(tl.float32)

        mm2 = (offs_n >= 2) & mask_n
        sm2 = tl.load(s2_ptr + (offs_n - 2), mask=mm2, other=0.0).to(tl.float32)
        xm2 = tl.load(x_ptr + (offs_n - 2)[:, None] * C + offs_c[None, :], mask=mm2[:, None], other=0.0).to(tl.float32)

        mm3 = (offs_n >= 3) & mask_n
        sm3 = tl.load(s3_ptr + (offs_n - 3), mask=mm3, other=0.0).to(tl.float32)
        xm3 = tl.load(x_ptr + (offs_n - 3)[:, None] * C + offs_c[None, :], mask=mm3[:, None], other=0.0).to(tl.float32)

        dd0 = tl.sum(g0 * x0, axis=1)
        dd1 = tl.sum(g0 * (xm1 * sm1[:, None]), axis=1)
        dd2 = tl.sum(g0 * (xm2 * sm2[:, None]), axis=1)
        dd3 = tl.sum(g0 * (xm3 * sm3[:, None]), axis=1)
        dd_base = (offs_n * NUM_HEADS + pid_h) * 4
        tl.store(d_dyn_ptr + dd_base + 0, dd0.to(d_dyn_ptr.dtype.element_ty), mask=mask_n)
        tl.store(d_dyn_ptr + dd_base + 1, dd1.to(d_dyn_ptr.dtype.element_ty), mask=mask_n)
        tl.store(d_dyn_ptr + dd_base + 2, dd2.to(d_dyn_ptr.dtype.element_ty), mask=mask_n)
        tl.store(d_dyn_ptr + dd_base + 3, dd3.to(d_dyn_ptr.dtype.element_ty), mask=mask_n)

        ds0 = tl.sum(g0 * x0, axis=0)
        ds1 = tl.sum(g0 * (xm1 * sm1[:, None]), axis=0)
        ds2 = tl.sum(g0 * (xm2 * sm2[:, None]), axis=0)
        ds3 = tl.sum(g0 * (xm3 * sm3[:, None]), axis=0)
        tile_base = pid_n * (4 * C)
        tl.store(d_st_tiles_ptr + tile_base + 0 * C + offs_c, ds0)
        tl.store(d_st_tiles_ptr + tile_base + 1 * C + offs_c, ds1)
        tl.store(d_st_tiles_ptr + tile_base + 2 * C + offs_c, ds2)
        tl.store(d_st_tiles_ptr + tile_base + 3 * C + offs_c, ds3)


def _can_use_triton(x: torch.Tensor) -> bool:
    if not (_HAS_TRITON and _USE_TRITON_SCONV):
        return False
    if x.is_cuda:
        return True
    return os.environ.get("TRITON_INTERPRET") == "1"


def _static_sconv_eager_fwd(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> torch.Tensor:
    N = x.shape[0]
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return ((y + xf) * _INV_SQRT5).to(x.dtype)


def _static_sconv_eager_bwd(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * _INV_SQRT5
    dx = g * (1.0 + wf[0])
    dw = torch.zeros((4, C), dtype=torch.float32, device=x.device)
    if N > 0:
        dw[0] = (g * xf).sum(dim=0)
    if N > 1:
        s1 = same1.float()
        dx[:-1] = dx[:-1] + (g[1:] * s1) * wf[1]
        dw[1] = (g[1:] * (xf[:-1] * s1)).sum(dim=0)
    if N > 2:
        s2 = same2.float()
        dx[:-2] = dx[:-2] + (g[2:] * s2) * wf[2]
        dw[2] = (g[2:] * (xf[:-2] * s2)).sum(dim=0)
    if N > 3:
        s3 = same3.float()
        dx[:-3] = dx[:-3] + (g[3:] * s3) * wf[3]
        dw[3] = (g[3:] * (xf[:-3] * s3)).sum(dim=0)
    return dx.to(x.dtype).contiguous(), dw.view_as(w3).to(w3.dtype).contiguous()


@torch.library.custom_op("sr03::static_sconv", mutates_args=())
def static_sconv_fwd(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> torch.Tensor:
    N, C = x.shape
    if N >= 4 and _can_use_triton(x):
        xc = x.contiguous()
        wc = w3.squeeze(1).float().contiguous()
        y = torch.empty_like(xc)
        BLOCK_N, BLOCK_C = 128, 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C))
        _static_sconv_fwd_kernel[grid](
            xc, wc, same1.contiguous(), same2.contiguous(), same3.contiguous(), y,
            N, C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return y
    return _static_sconv_eager_fwd(x, w3, same1, same2, same3).contiguous()


@static_sconv_fwd.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty_like(x)


@torch.library.custom_op("sr03::static_sconv_bwd", mutates_args=())
def static_sconv_bwd(
    gy: torch.Tensor, x: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N >= 4 and _can_use_triton(x):
        gyc = gy.contiguous()
        xc = x.contiguous()
        wc = w3.squeeze(1).float().contiguous()
        dx = torch.empty_like(xc)
        BLOCK_N, BLOCK_C = 128, 64
        n_tiles = triton.cdiv(N, BLOCK_N)
        dw_tiles = torch.empty((n_tiles, 4, C), dtype=torch.float32, device=x.device)
        grid = (n_tiles, triton.cdiv(C, BLOCK_C))
        _static_sconv_bwd_kernel[grid](
            gyc, xc, wc, same1.contiguous(), same2.contiguous(), same3.contiguous(),
            dx, dw_tiles, N, C, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, num_warps=4,
        )
        dw = dw_tiles.sum(dim=0).view_as(w3).to(w3.dtype).contiguous()
        return dx, dw
    return _static_sconv_eager_bwd(gy, x, w3, same1, same2, same3)


@static_sconv_bwd.register_fake
def _(gy, x, w3, same1, same2, same3):
    return torch.empty_like(x), torch.empty_like(w3)


def _static_setup(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _static_backward(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = static_sconv_bwd(gy.contiguous(), x, w3, same1, same2, same3)
    return dx, dw, None, None, None


static_sconv_fwd.register_autograd(_static_backward, setup_context=_static_setup)


def _taps_eager(dyn_w: torch.Tensor, static_w3: torch.Tensor, N: int, C: int, num_heads: int) -> torch.Tensor:
    hd = C // num_heads
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    return (st_w + dyn_w.float()).permute(3, 0, 1, 2).reshape(4, N, C)


def _dyn_sconv_eager_fwd(
    x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return x.clone()
    xf = x.float()
    w = _taps_eager(dyn_w, static_w3, N, C, num_heads)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * _INV_3).to(x.dtype)


def _dyn_sconv_eager_bwd(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0:
        return torch.zeros_like(x), torch.zeros_like(dyn_w), torch.zeros_like(static_w3)
    xf = x.float()
    g = gy.float() * _INV_3
    w = _taps_eager(dyn_w, static_w3, N, C, num_heads)
    dx = g + g * w[0]
    dw = torch.empty((4, N, C), dtype=torch.float32, device=x.device)
    torch.mul(g, xf, out=dw[0])
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] += (g[lag:] * w[lag, lag:]) * same
            dw[lag, :lag] = 0.0
            torch.mul(g[lag:], xf[:-lag] * same, out=dw[lag, lag:])
        else:
            dw[lag] = 0.0
    d_dyn = dw.view(4, N, num_heads, C // num_heads).sum(-1).permute(1, 2, 0).reshape(dyn_w.shape)
    d_st = dw.sum(1).view(static_w3.shape).to(static_w3.dtype)
    return dx.to(x.dtype).contiguous(), d_dyn.to(dyn_w.dtype).contiguous(), d_st.contiguous()


@torch.library.custom_op("sr03::dyn_sconv", mutates_args=())
def dyn_sconv_fwd(
    x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    N, C = x.shape
    hd = C // max(1, int(num_heads))
    if N >= 4 and _can_use_triton(x) and C == int(num_heads) * hd and hd in (16, 32, 64, 128):
        xc = x.contiguous()
        dwc = dyn_w.contiguous()
        stc = static_w3.squeeze(1).float().contiguous()
        y = torch.empty_like(xc)
        BLOCK_N = 128
        grid = (triton.cdiv(N, BLOCK_N), int(num_heads))
        _dyn_sconv_fwd_kernel[grid](
            xc, dwc, stc, same1.contiguous(), same2.contiguous(), same3.contiguous(), y,
            N, C, NUM_HEADS=int(num_heads), BLOCK_N=BLOCK_N, BLOCK_HD=hd, num_warps=4,
        )
        return y
    return _dyn_sconv_eager_fwd(x, dyn_w, static_w3, same1, same2, same3, int(num_heads)).contiguous()


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x)


@torch.library.custom_op("sr03::dyn_sconv_bwd", mutates_args=())
def dyn_sconv_bwd(
    gy: torch.Tensor, x: torch.Tensor, dyn_w: torch.Tensor, static_w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = x.shape
    hd = C // max(1, int(num_heads))
    if N >= 4 and _can_use_triton(x) and C == int(num_heads) * hd and hd in (16, 32, 64, 128):
        gyc = gy.contiguous()
        xc = x.contiguous()
        dwc = dyn_w.contiguous()
        stc = static_w3.squeeze(1).float().contiguous()
        dx = torch.empty_like(xc)
        d_dyn = torch.empty_like(dwc)
        BLOCK_N = 128
        n_tiles = triton.cdiv(N, BLOCK_N)
        d_st_tiles = torch.empty((n_tiles, 4, C), dtype=torch.float32, device=x.device)
        grid = (n_tiles, int(num_heads))
        _dyn_sconv_bwd_kernel[grid](
            gyc, xc, dwc, stc, same1.contiguous(), same2.contiguous(), same3.contiguous(),
            dx, d_dyn, d_st_tiles, N, C, NUM_HEADS=int(num_heads), BLOCK_N=BLOCK_N, BLOCK_HD=hd, num_warps=4,
        )
        d_st = d_st_tiles.sum(dim=0).view_as(static_w3).to(static_w3.dtype).contiguous()
        return dx, d_dyn, d_st
    return _dyn_sconv_eager_bwd(gy, x, dyn_w, static_w3, same1, same2, same3, int(num_heads))


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty_like(x), torch.empty_like(dyn_w), torch.empty_like(static_w3)


def _dyn_setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = int(num_heads)


def _dyn_backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_dyn_backward, setup_context=_dyn_setup)


def static_sconv(
    x: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor
) -> torch.Tensor:
    """Drop-in opaque + Triton 4-tap causal static short-conv `(conv(x) + x) / sqrt(5)`."""
    if x.shape[0] == 0:
        return x.clone()
    return static_sconv_fwd(x.contiguous(), w3, same1, same2, same3)


def dynamic_sconv(
    x: torch.Tensor, dyn_in: torch.Tensor, static_w3: torch.Tensor, w_proj: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor, num_heads: int,
) -> torch.Tensor:
    """Drop-in opaque + Triton 4-tap causal dynamic short-conv `(dyn_conv(x, dyn_in) + x) / 3`."""
    N = x.shape[0]
    if N == 0:
        return x.clone()
    dyn_w = F.linear(dyn_in.to(torch.bfloat16), w_proj.to(torch.bfloat16)).float().view(N, int(num_heads), 1, 4)
    return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, int(num_heads))


def verify_sconv(device: torch.device, kv_heads: int = 4, head_dim: int = 64, hidden: int = 1024) -> dict:
    """Pre-clock numerical equivalence verification of `static_sconv` & `dynamic_sconv` against autograd."""
    global _USE_TRITON_SCONV
    if not (_HAS_TRITON and (device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1")):
        return {"triton": False, "reason": "no_cuda"}
    try:
        g = torch.Generator(device=device).manual_seed(4242)
        N = 263
        C_kv = kv_heads * head_dim
        seg = torch.zeros(N, dtype=torch.long, device=device)
        seg[70:] += 1
        seg[129:] += 1
        seg[260:] += 1
        s1 = (seg[1:] == seg[:-1]).float().unsqueeze(-1)
        s2 = (seg[2:] == seg[:-2]).float().unsqueeze(-1)
        s3 = (seg[3:] == seg[:-3]).float().unsqueeze(-1)

        # 1. Static sconv FP32 exact check
        x_ref = torch.randn((N, hidden), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        w_ref = torch.randn((4, 1, hidden), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        gy = torch.randn((N, hidden), generator=g, device=device, dtype=torch.float32)
        y_ref = _static_sconv_eager_fwd(x_ref, w_ref, s1, s2, s3)
        (y_ref * gy).sum().backward()

        x_op = x_ref.detach().clone().requires_grad_(True)
        w_op = w_ref.detach().clone().requires_grad_(True)
        y_op = static_sconv(x_op, w_op, s1, s2, s3)
        (y_op * gy).sum().backward()

        st_fwd_err = float((y_op - y_ref).abs().max().item())
        st_dx_err = float((x_op.grad - x_ref.grad).abs().max().item())
        st_dw_err = float((w_op.grad - w_ref.grad).abs().max().item())

        # 2. Dynamic sconv FP32 exact check
        xd_ref = torch.randn((N, C_kv), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        dw_ref = torch.randn((N, kv_heads, 1, 4), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        sw_ref = torch.randn((4, 1, C_kv), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        gyd = torch.randn((N, C_kv), generator=g, device=device, dtype=torch.float32)
        yd_ref = _dyn_sconv_eager_fwd(xd_ref, dw_ref, sw_ref, s1, s2, s3, kv_heads)
        (yd_ref * gyd).sum().backward()

        xd_op = xd_ref.detach().clone().requires_grad_(True)
        dw_op = dw_ref.detach().clone().requires_grad_(True)
        sw_op = sw_ref.detach().clone().requires_grad_(True)
        yd_op = dyn_sconv_fwd(xd_op, dw_op, sw_op, s1, s2, s3, kv_heads)
        (yd_op * gyd).sum().backward()

        dy_fwd_err = float((yd_op - yd_ref).abs().max().item())
        dy_dx_err = float((xd_op.grad - xd_ref.grad).abs().max().item())
        dy_ddw_err = float((dw_op.grad - dw_ref.grad).abs().max().item())
        dy_dsw_err = float((sw_op.grad - sw_ref.grad).abs().max().item())

        max_err = max(st_fwd_err, st_dx_err, st_dw_err, dy_fwd_err, dy_dx_err, dy_ddw_err, dy_dsw_err)
        if not math.isfinite(max_err) or max_err > 1e-3:
            _USE_TRITON_SCONV = False
            return {"triton": False, "fallback": "eager_custom_op", "max_err": max_err}
        return {"triton": True, "max_err": round(max_err, 8)}
    except Exception as exc:
        _USE_TRITON_SCONV = False
        return {"triton": False, "fallback": "eager_custom_op", "err": repr(exc)}


def patch(M):
    """Hook both `static_sconv` and `dynamic_sconv` on module `M` to opaque fused 2-D Triton custom ops."""
    M.static_sconv = static_sconv
    M.dynamic_sconv = dynamic_sconv
    return M

