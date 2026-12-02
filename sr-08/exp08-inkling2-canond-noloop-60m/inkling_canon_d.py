"""Fused Pre-SwiGLU Canon-D + Softcapped SwiGLU for Inkling 2 Mini (Group A, sr-08, issue #45e5edb).

Implements <eos>-isolated 4-tap causal residual depthwise mixing on `(gate_raw, up_raw)` immediately
prior to Inkling 2 Mini's Softcapped SwiGLU activation (`Allen-Zhu 2025, arXiv:2512.17351`, Canon-D):

    g[n, c] = gate_raw[n, c] + sum_{k=1..3} same_k(n) * gate_raw[n - k, c] * w_gate[k - 1, 0, c]
    u[n, c] = up_raw[n, c]   + sum_{k=1..3} same_k(n) * up_raw[n - k, c]   * w_up[k - 1, 0, c]
    act[n, c] = (softcap(g[n, c], gate_cap) * sigmoid(g[n, c]) * softcap(u[n, c], up_cap)).to(gate_raw.dtype)

Wrapped as opaque `torch.library.custom_op`s (`sr08::canon_d_swiglu` / `sr08::canon_d_swiglu_bwd`) so:
1. Forward saves ONLY `(gate_raw, up_raw, w_gate, w_up, same1..3)` (zero extra HBM activation buffers
   beyond stock SwiGLU, and inside `split_checkpoint_block` `_block_post` saves zero extra tensors).
2. `compile_blocks()` traces `_mlp_and_sconv` with zero graph breaks and prevents Inductor from fusing
   multi-lag N-reductions into pathological slow backward kernels on Hopper SM90.
3. Zero-initialized `(w_gate, w_up)` give exact `0.0` forward output difference vs stock Inkling 2 Mini at step 0.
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

# Tuned for Hopper SM90 (verified via offline_compile + cuobjdump -res-usage: zero stack spills).
FWD_CFG = (16, 64, 4, 2)       # (BLOCK_N, BLOCK_C, num_warps, num_stages)
BWD1_CFG = (16, 64, 4, 2)      # Stage-1 recompute + dg/du + deterministic dw_part
BWD1_TILES = 16
BWD2_CFG = (16, 64, 4, 2)      # Stage-2 causal transpose gather -> d_gate_raw, d_up_raw


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _safe_mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


if _HAS_TRITON:
    @triton.jit
    def _canon_d_swiglu_fwd_kernel(
        G_ptr, U_ptr, WG_ptr, WU_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        OUT_ptr,
        stride_gn, stride_un, stride_s1, stride_s2, stride_s3, stride_on,
        N, C,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        wg0 = tl.load(WG_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        wu0 = tl.load(WU_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        r64 = rows[:, None].to(tl.int64)
        g = tl.load(G_ptr + r64 * stride_gn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + r64 * stride_un + cols[None, :], mask=mc2, other=0.0).to(tl.float32)

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0).to(tl.int64)
        s1 = tl.load(S1_ptr + p1 * stride_s1, mask=v1, other=0.0).to(tl.float32)
        m1 = v1[:, None] & mask_c[None, :]
        g1 = tl.load(G_ptr + p1[:, None] * stride_gn + cols[None, :], mask=m1, other=0.0).to(tl.float32)
        u1 = tl.load(U_ptr + p1[:, None] * stride_un + cols[None, :], mask=m1, other=0.0).to(tl.float32)
        g = g + (g1 * s1[:, None]) * wg0[None, :]
        u = u + (u1 * s1[:, None]) * wu0[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0).to(tl.int64)
        s2 = tl.load(S2_ptr + p2 * stride_s2, mask=v2, other=0.0).to(tl.float32)
        m2 = v2[:, None] & mask_c[None, :]
        g2 = tl.load(G_ptr + p2[:, None] * stride_gn + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + p2[:, None] * stride_un + cols[None, :], mask=m2, other=0.0).to(tl.float32)
        g = g + (g2 * s2[:, None]) * wg1[None, :]
        u = u + (u2 * s2[:, None]) * wu1[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0).to(tl.int64)
        s3 = tl.load(S3_ptr + p3 * stride_s3, mask=v3, other=0.0).to(tl.float32)
        m3 = v3[:, None] & mask_c[None, :]
        g3 = tl.load(G_ptr + p3[:, None] * stride_gn + cols[None, :], mask=m3, other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + p3[:, None] * stride_un + cols[None, :], mask=m3, other=0.0).to(tl.float32)
        g = g + (g3 * s3[:, None]) * wg2[None, :]
        u = u + (u3 * s3[:, None]) * wu2[None, :]

        tg = 2.0 * tl.sigmoid(2.0 * g * inv_gate_cap) - 1.0
        tu = 2.0 * tl.sigmoid(2.0 * u * inv_up_cap) - 1.0
        sig_g = tl.sigmoid(g)
        act = (gate_cap * tg) * sig_g * (up_cap * tu)

        tl.store(
            OUT_ptr + r64 * stride_on + cols[None, :],
            act.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _canon_d_swiglu_bwd_stage1_kernel(
        DY_ptr, G_ptr, U_ptr, WG_ptr, WU_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        DG_ptr, DU_ptr, DWG_PART_ptr, DWU_PART_ptr,
        stride_dyn, stride_gn, stride_un, stride_s1, stride_s2, stride_s3,
        N, C,
        gate_cap, inv_gate_cap, up_cap, inv_up_cap,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < C

        wg0 = tl.load(WG_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        wu0 = tl.load(WU_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dwg0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwg1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwg2 = tl.zeros([BLOCK_C], dtype=tl.float32)

        dwu0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwu1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwu2 = tl.zeros([BLOCK_C], dtype=tl.float32)

        c64 = cols[None, :].to(tl.int64)
        C64 = tl.full([], C, tl.int64)

        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            mask_m = rows < N
            mc2 = mask_m[:, None] & mask_c[None, :]
            r64 = rows[:, None].to(tl.int64)

            g = tl.load(G_ptr + r64 * stride_gn + c64, mask=mc2, other=0.0).to(tl.float32)
            u = tl.load(U_ptr + r64 * stride_un + c64, mask=mc2, other=0.0).to(tl.float32)
            gy = tl.load(DY_ptr + r64 * stride_dyn + c64, mask=mc2, other=0.0).to(tl.float32)

            v1 = mask_m & (rows >= 1)
            p1 = tl.maximum(rows - 1, 0).to(tl.int64)
            s1 = tl.load(S1_ptr + p1 * stride_s1, mask=v1, other=0.0).to(tl.float32)
            m1 = v1[:, None] & mask_c[None, :]
            g1s = tl.load(G_ptr + p1[:, None] * stride_gn + c64, mask=m1, other=0.0).to(tl.float32) * s1[:, None]
            u1s = tl.load(U_ptr + p1[:, None] * stride_un + c64, mask=m1, other=0.0).to(tl.float32) * s1[:, None]
            g = g + g1s * wg0[None, :]
            u = u + u1s * wu0[None, :]

            v2 = mask_m & (rows >= 2)
            p2 = tl.maximum(rows - 2, 0).to(tl.int64)
            s2 = tl.load(S2_ptr + p2 * stride_s2, mask=v2, other=0.0).to(tl.float32)
            m2 = v2[:, None] & mask_c[None, :]
            g2s = tl.load(G_ptr + p2[:, None] * stride_gn + c64, mask=m2, other=0.0).to(tl.float32) * s2[:, None]
            u2s = tl.load(U_ptr + p2[:, None] * stride_un + c64, mask=m2, other=0.0).to(tl.float32) * s2[:, None]
            g = g + g2s * wg1[None, :]
            u = u + u2s * wu1[None, :]

            v3 = mask_m & (rows >= 3)
            p3 = tl.maximum(rows - 3, 0).to(tl.int64)
            s3 = tl.load(S3_ptr + p3 * stride_s3, mask=v3, other=0.0).to(tl.float32)
            m3 = v3[:, None] & mask_c[None, :]
            g3s = tl.load(G_ptr + p3[:, None] * stride_gn + c64, mask=m3, other=0.0).to(tl.float32) * s3[:, None]
            u3s = tl.load(U_ptr + p3[:, None] * stride_un + c64, mask=m3, other=0.0).to(tl.float32) * s3[:, None]
            g = g + g3s * wg2[None, :]
            u = u + u3s * wu2[None, :]

            tg = 2.0 * tl.sigmoid(2.0 * g * inv_gate_cap) - 1.0
            tu = 2.0 * tl.sigmoid(2.0 * u * inv_up_cap) - 1.0
            sig_g = tl.sigmoid(g)
            scg = gate_cap * tg
            scu = up_cap * tu

            dfg = sig_g * ((1.0 - tg * tg) + scg * (1.0 - sig_g))
            dg = gy * dfg * scu
            du = gy * (scg * sig_g) * (1.0 - tu * tu)

            dwg0 += tl.sum(dg * g1s, axis=0)
            dwg1 += tl.sum(dg * g2s, axis=0)
            dwg2 += tl.sum(dg * g3s, axis=0)

            dwu0 += tl.sum(du * u1s, axis=0)
            dwu1 += tl.sum(du * u2s, axis=0)
            dwu2 += tl.sum(du * u3s, axis=0)

            tl.store(DG_ptr + r64 * C64 + c64, dg, mask=mc2)
            tl.store(DU_ptr + r64 * C64 + c64, du, mask=mc2)

        base_dw = pid_g.to(tl.int64) * (3 * C) + cols
        tl.store(DWG_PART_ptr + base_dw + 0 * C, dwg0, mask=mask_c)
        tl.store(DWG_PART_ptr + base_dw + 1 * C, dwg1, mask=mask_c)
        tl.store(DWG_PART_ptr + base_dw + 2 * C, dwg2, mask=mask_c)

        tl.store(DWU_PART_ptr + base_dw + 0 * C, dwu0, mask=mask_c)
        tl.store(DWU_PART_ptr + base_dw + 1 * C, dwu1, mask=mask_c)
        tl.store(DWU_PART_ptr + base_dw + 2 * C, dwu2, mask=mask_c)

    @triton.jit
    def _canon_d_swiglu_bwd_stage2_kernel(
        DG_ptr, DU_ptr, WG_ptr, WU_ptr,
        S1_ptr, S2_ptr, S3_ptr,
        DG_RAW_ptr, DU_RAW_ptr,
        stride_s1, stride_s2, stride_s3, stride_dgn, stride_dun,
        N, C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        wg0 = tl.load(WG_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg1 = tl.load(WG_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(WG_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        wu0 = tl.load(WU_ptr + 0 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(WU_ptr + 1 * C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(WU_ptr + 2 * C + cols, mask=mask_c, other=0.0).to(tl.float32)

        r64 = rows.to(tl.int64)
        c64 = cols[None, :].to(tl.int64)
        C64 = tl.full([], C, tl.int64)

        dgr = tl.load(DG_ptr + r64[:, None] * C64 + c64, mask=mc2, other=0.0).to(tl.float32)
        dur = tl.load(DU_ptr + r64[:, None] * C64 + c64, mask=mc2, other=0.0).to(tl.float32)

        v1 = (rows + 1) < N
        n1 = tl.minimum(rows + 1, N - 1).to(tl.int64)
        s1 = tl.load(S1_ptr + r64 * stride_s1, mask=v1, other=0.0).to(tl.float32)
        m1 = v1[:, None] & mask_c[None, :]
        dg1 = tl.load(DG_ptr + n1[:, None] * C64 + c64, mask=m1, other=0.0).to(tl.float32)
        du1 = tl.load(DU_ptr + n1[:, None] * C64 + c64, mask=m1, other=0.0).to(tl.float32)
        dgr = dgr + (dg1 * wg0[None, :]) * s1[:, None]
        dur = dur + (du1 * wu0[None, :]) * s1[:, None]

        v2 = (rows + 2) < N
        n2 = tl.minimum(rows + 2, N - 1).to(tl.int64)
        s2 = tl.load(S2_ptr + r64 * stride_s2, mask=v2, other=0.0).to(tl.float32)
        m2 = v2[:, None] & mask_c[None, :]
        dg2 = tl.load(DG_ptr + n2[:, None] * C64 + c64, mask=m2, other=0.0).to(tl.float32)
        du2 = tl.load(DU_ptr + n2[:, None] * C64 + c64, mask=m2, other=0.0).to(tl.float32)
        dgr = dgr + (dg2 * wg1[None, :]) * s2[:, None]
        dur = dur + (du2 * wu1[None, :]) * s2[:, None]

        v3 = (rows + 3) < N
        n3 = tl.minimum(rows + 3, N - 1).to(tl.int64)
        s3 = tl.load(S3_ptr + r64 * stride_s3, mask=v3, other=0.0).to(tl.float32)
        m3 = v3[:, None] & mask_c[None, :]
        dg3 = tl.load(DG_ptr + n3[:, None] * C64 + c64, mask=m3, other=0.0).to(tl.float32)
        du3 = tl.load(DU_ptr + n3[:, None] * C64 + c64, mask=m3, other=0.0).to(tl.float32)
        dgr = dgr + (dg3 * wg2[None, :]) * s3[:, None]
        dur = dur + (du3 * wu2[None, :]) * s3[:, None]

        tl.store(
            DG_RAW_ptr + r64[:, None] * stride_dgn + c64,
            dgr.to(DG_RAW_ptr.dtype.element_ty),
            mask=mc2,
        )
        tl.store(
            DU_RAW_ptr + r64[:, None] * stride_dun + c64,
            dur.to(DU_RAW_ptr.dtype.element_ty),
            mask=mc2,
        )


def _cpu_fwd(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N, _ = gate_raw.shape
    gf = gate_raw.float()
    uf = up_raw.float()
    wg = w_gate.squeeze(1).float()
    wu = w_up.squeeze(1).float()
    g = gf.clone()
    u = uf.clone()
    if N > 1:
        g[1:] = g[1:] + (gf[:-1] * same1) * wg[0]
        u[1:] = u[1:] + (uf[:-1] * same1) * wu[0]
    if N > 2:
        g[2:] = g[2:] + (gf[:-2] * same2) * wg[1]
        u[2:] = u[2:] + (uf[:-2] * same2) * wu[1]
    if N > 3:
        g[3:] = g[3:] + (gf[:-3] * same3) * wg[2]
        u[3:] = u[3:] + (uf[:-3] * same3) * wu[2]
    act = (torch.tanh(g / gate_cap) * gate_cap) * torch.sigmoid(g) * (torch.tanh(u / up_cap) * up_cap)
    return act.to(gate_raw.dtype)


def _cpu_bwd(
    gy: torch.Tensor,
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = gate_raw.shape
    gf = gate_raw.float()
    uf = up_raw.float()
    wg = w_gate.squeeze(1).float()
    wu = w_up.squeeze(1).float()
    g = gf.clone()
    u = uf.clone()
    if N > 1:
        g[1:] = g[1:] + (gf[:-1] * same1) * wg[0]
        u[1:] = u[1:] + (uf[:-1] * same1) * wu[0]
    if N > 2:
        g[2:] = g[2:] + (gf[:-2] * same2) * wg[1]
        u[2:] = u[2:] + (uf[:-2] * same2) * wu[1]
    if N > 3:
        g[3:] = g[3:] + (gf[:-3] * same3) * wg[2]
        u[3:] = u[3:] + (uf[:-3] * same3) * wu[2]

    gyf = gy.float()
    tg = torch.tanh(g / gate_cap)
    tu = torch.tanh(u / up_cap)
    sig_g = torch.sigmoid(g)
    scg = gate_cap * tg
    scu = up_cap * tu

    dfg = sig_g * ((1.0 - tg * tg) + scg * (1.0 - sig_g))
    dg = gyf * dfg * scu
    du = gyf * (scg * sig_g) * (1.0 - tu * tu)

    dgr = dg.clone()
    dur = du.clone()
    dwg = torch.empty((3, C), dtype=torch.float32, device=gate_raw.device)
    dwu = torch.empty((3, C), dtype=torch.float32, device=gate_raw.device)
    for idx_k, (lag, same) in enumerate(((1, same1), (2, same2), (3, same3))):
        if N > lag:
            dgr[:-lag] = dgr[:-lag] + (dg[lag:] * wg[idx_k]) * same
            dur[:-lag] = dur[:-lag] + (du[lag:] * wu[idx_k]) * same
            dwg[idx_k] = (dg[lag:] * (gf[:-lag] * same)).sum(dim=0)
            dwu[idx_k] = (du[lag:] * (uf[:-lag] * same)).sum(dim=0)
        else:
            dwg[idx_k].zero_()
            dwu[idx_k].zero_()

    return (
        dgr.to(gate_raw.dtype).contiguous(),
        dur.to(up_raw.dtype).contiguous(),
        dwg.view_as(w_gate).to(w_gate.dtype).contiguous(),
        dwu.view_as(w_up).to(w_up.dtype).contiguous(),
    )


@torch.library.custom_op("sr08::canon_d_swiglu", mutates_args=())
def canon_d_swiglu_fwd_op(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N, C = gate_raw.shape
    if N == 0 or C == 0:
        return gate_raw.clone()
    if not _use_triton(gate_raw):
        return _cpu_fwd(gate_raw, up_raw, w_gate, w_up, same1, same2, same3, gate_cap, up_cap)

    g2 = _prep_2d(gate_raw)
    u2 = _prep_2d(up_raw)
    wg_c = w_gate.reshape(3, C).contiguous()
    wu_c = w_up.reshape(3, C).contiguous()
    out = torch.empty_like(g2)
    s1_p, st1 = _safe_mask_ptr(same1, g2)
    s2_p, st2 = _safe_mask_ptr(same2, g2)
    s3_p, st3 = _safe_mask_ptr(same3, g2)
    bn, bc, nw, ns = FWD_CFG
    grid = (triton.cdiv(N, bn), triton.cdiv(C, bc))
    _canon_d_swiglu_fwd_kernel[grid](
        g2, u2, wg_c, wu_c,
        s1_p, s2_p, s3_p,
        out,
        g2.stride(0), u2.stride(0), st1, st2, st3, out.stride(0),
        N, C,
        float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
        BLOCK_N=bn, BLOCK_C=bc, num_warps=nw, num_stages=ns,
    )
    return out


@canon_d_swiglu_fwd_op.register_fake
def _(gate_raw, up_raw, w_gate, w_up, same1, same2, same3, gate_cap, up_cap):
    return torch.empty_like(gate_raw)


@torch.library.custom_op("sr08::canon_d_swiglu_bwd", mutates_args=())
def canon_d_swiglu_bwd_op(
    gy: torch.Tensor,
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C = gate_raw.shape
    if N == 0 or C == 0:
        return (
            torch.zeros_like(gate_raw),
            torch.zeros_like(up_raw),
            torch.zeros_like(w_gate).contiguous(),
            torch.zeros_like(w_up).contiguous(),
        )
    if not _use_triton(gate_raw):
        return _cpu_bwd(gy, gate_raw, up_raw, w_gate, w_up, same1, same2, same3, gate_cap, up_cap)

    g2 = _prep_2d(gate_raw)
    u2 = _prep_2d(up_raw)
    dy2 = _prep_2d(gy)
    wg_c = w_gate.reshape(3, C).contiguous()
    wu_c = w_up.reshape(3, C).contiguous()
    s1_p, st1 = _safe_mask_ptr(same1, g2)
    s2_p, st2 = _safe_mask_ptr(same2, g2)
    s3_p, st3 = _safe_mask_ptr(same3, g2)

    bn1, bc1, nw1, ns1 = BWD1_CFG
    tiles_eff = 2 if (not gate_raw.is_cuda) else BWD1_TILES
    grid_n1 = triton.cdiv(N, bn1 * tiles_eff)

    dg_buf = torch.empty((N, C), dtype=torch.float32, device=gate_raw.device)
    du_buf = torch.empty((N, C), dtype=torch.float32, device=gate_raw.device)
    dwg_part = torch.empty((grid_n1, 3, C), dtype=torch.float32, device=gate_raw.device)
    dwu_part = torch.empty((grid_n1, 3, C), dtype=torch.float32, device=gate_raw.device)

    _canon_d_swiglu_bwd_stage1_kernel[(grid_n1, triton.cdiv(C, bc1))](
        dy2, g2, u2, wg_c, wu_c,
        s1_p, s2_p, s3_p,
        dg_buf, du_buf, dwg_part, dwu_part,
        dy2.stride(0), g2.stride(0), u2.stride(0), st1, st2, st3,
        N, C,
        float(gate_cap), 1.0 / float(gate_cap), float(up_cap), 1.0 / float(up_cap),
        BLOCK_N=bn1, BLOCK_C=bc1, TILES=tiles_eff, num_warps=nw1, num_stages=ns1,
    )

    dw_gate = dwg_part.sum(dim=0).reshape(w_gate.shape).to(w_gate.dtype).contiguous()
    dw_up = dwu_part.sum(dim=0).reshape(w_up.shape).to(w_up.dtype).contiguous()

    d_gate_raw = torch.empty((N, C), dtype=gate_raw.dtype, device=gate_raw.device)
    d_up_raw = torch.empty((N, C), dtype=up_raw.dtype, device=up_raw.device)
    bn2, bc2, nw2, ns2 = BWD2_CFG
    _canon_d_swiglu_bwd_stage2_kernel[(triton.cdiv(N, bn2), triton.cdiv(C, bc2))](
        dg_buf, du_buf, wg_c, wu_c,
        s1_p, s2_p, s3_p,
        d_gate_raw, d_up_raw,
        st1, st2, st3, d_gate_raw.stride(0), d_up_raw.stride(0),
        N, C,
        BLOCK_N=bn2, BLOCK_C=bc2, num_warps=nw2, num_stages=ns2,
    )
    del dg_buf, du_buf
    return d_gate_raw, d_up_raw, dw_gate, dw_up


@canon_d_swiglu_bwd_op.register_fake
def _(gy, gate_raw, up_raw, w_gate, w_up, same1, same2, same3, gate_cap, up_cap):
    return (
        torch.empty_like(gate_raw),
        torch.empty_like(up_raw),
        torch.empty_like(w_gate).contiguous(),
        torch.empty_like(w_up).contiguous(),
    )


def _setup_ctx(ctx, inputs, output):
    gate_raw, up_raw, w_gate, w_up, same1, same2, same3, gate_cap, up_cap = inputs
    ctx.save_for_backward(gate_raw, up_raw, w_gate, w_up, same1, same2, same3)
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)


def _backward(ctx, gy):
    gate_raw, up_raw, w_gate, w_up, same1, same2, same3 = ctx.saved_tensors
    d_gate_raw, d_up_raw, dw_gate, dw_up = canon_d_swiglu_bwd_op(
        gy.contiguous(), gate_raw, up_raw, w_gate, w_up, same1, same2, same3, ctx.gate_cap, ctx.up_cap
    )
    return d_gate_raw, d_up_raw, dw_gate, dw_up, None, None, None, None, None


canon_d_swiglu_fwd_op.register_autograd(_backward, setup_context=_setup_ctx)


def canon_d_swiglu(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Drop-in fused Canon-D + Softcapped SwiGLU activation."""
    return canon_d_swiglu_fwd_op(gate_raw, up_raw, w_gate, w_up, same1, same2, same3, gate_cap, up_cap)


def canon_d_swiglu_ref(
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `ablate_exp08_inkling2.py`."""
    N = gate_raw.shape[0]
    gf = gate_raw.float()
    uf = up_raw.float()
    wg = w_gate.squeeze(1).float()
    wu = w_up.squeeze(1).float()
    g = gf
    u = uf
    if N > 1:
        g = g + F.pad(gf[:-1] * same1, (0, 0, 1, 0)) * wg[0]
        u = u + F.pad(uf[:-1] * same1, (0, 0, 1, 0)) * wu[0]
    if N > 2:
        g = g + F.pad(gf[:-2] * same2, (0, 0, 2, 0)) * wg[1]
        u = u + F.pad(uf[:-2] * same2, (0, 0, 2, 0)) * wu[1]
    if N > 3:
        g = g + F.pad(gf[:-3] * same3, (0, 0, 3, 0)) * wg[2]
        u = u + F.pad(uf[:-3] * same3, (0, 0, 3, 0)) * wu[2]
    act = (torch.tanh(g / gate_cap) * gate_cap) * torch.sigmoid(g) * (torch.tanh(u / up_cap) * up_cap)
    return act.to(gate_raw.dtype)
