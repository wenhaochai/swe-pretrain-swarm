"""Fused `<eos>`-isolated `Canon-D` + Softcap-SwiGLU activation (`sr-08`, `ablate_exp09_l1.py`).

Fuses the 4-tap depthwise causal residual short convolution on `(gate, up)` (`canon_d_w` of shape `[1, 3, 2 * I]`,
zero-initialized so step 0 is bitwise identical to stock Inkling 2 Mini) directly with Inkling 2 Mini's
`softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)`:

    g_c[n, c] = gate[n, c] + sum_{k=1..3} canon_d_w[0, k-1, c]     * same_k[n] * gate[n-k, c]
    u_c[n, c] = up[n, c]   + sum_{k=1..3} canon_d_w[0, k-1, I + c] * same_k[n] * up[n-k, c]
    act[n, c] = (tanh(g_c / gate_cap) * gate_cap * sigmoid(g_c) * tanh(u_c / up_cap) * up_cap).to(gate.dtype)

Wrapped as an opaque `torch.library.custom_op` so `torch.compile(_mlp_and_sconv)` traces with zero graph breaks,
saves zero extra persistent activation tensors beyond `(gate, up)`, and compiles to SM90 with `0B` register spills.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

BLOCK_N = 16
BLOCK_C = 64
BWD_TILES = 16


_INTERPRET = bool(
    _HAS_TRITON and getattr(getattr(triton, "knobs", None), "runtime", None) and triton.knobs.runtime.interpret
)


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or _INTERPRET)


def _prep_2d(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def canon_d_swiglu_ref(
    gate: torch.Tensor,
    up: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Exact differentiable FP32 PyTorch reference matching `ablate_exp08_inkling2.py`."""
    n, inter = gate.shape
    w3 = canon_d_w.reshape(3, 2 * inter).float()
    wg = w3[:, :inter]
    wu = w3[:, inter:]
    gf = gate.float()
    uf = up.float()
    gc = gf
    uc = uf
    if n > 1:
        s1 = same1.to(torch.float32)
        gc = gc + torch.nn.functional.pad(gf[:-1] * s1, (0, 0, 1, 0)) * wg[0]
        uc = uc + torch.nn.functional.pad(uf[:-1] * s1, (0, 0, 1, 0)) * wu[0]
    if n > 2:
        s2 = same2.to(torch.float32)
        gc = gc + torch.nn.functional.pad(gf[:-2] * s2, (0, 0, 2, 0)) * wg[1]
        uc = uc + torch.nn.functional.pad(uf[:-2] * s2, (0, 0, 2, 0)) * wu[1]
    if n > 3:
        s3 = same3.to(torch.float32)
        gc = gc + torch.nn.functional.pad(gf[:-3] * s3, (0, 0, 3, 0)) * wg[2]
        uc = uc + torch.nn.functional.pad(uf[:-3] * s3, (0, 0, 3, 0)) * wu[2]
    act = (torch.tanh(gc / gate_cap) * gate_cap) * torch.sigmoid(gc) * (torch.tanh(uc / up_cap) * up_cap)
    return act.to(gate.dtype)


if _HAS_TRITON:
    @triton.jit
    def _stable_tanh(z):
        ez = tl.exp(-2.0 * tl.abs(z))
        mag = (1.0 - ez) / (1.0 + ez)
        return tl.where(z >= 0.0, mag, -mag)

    @triton.jit
    def _canon_d_swiglu_fwd_kernel(
        G_ptr, U_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, OUT_ptr,
        stride_gn, stride_un, stride_s1, stride_s2, stride_s3, stride_on,
        N, C, inv_gate_cap, gate_cap, inv_up_cap, up_cap,
        BLOCK_N_C: tl.constexpr,
        BLOCK_C_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N_C + tl.arange(0, BLOCK_N_C)
        cols = pid_c * BLOCK_C_C + tl.arange(0, BLOCK_C_C)
        mask_n = rows < N
        mask_c = cols < C
        mc2 = mask_n[:, None] & mask_c[None, :]

        two_c = 2 * C
        wg1 = tl.load(W_ptr + 0 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(W_ptr + 1 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg3 = tl.load(W_ptr + 2 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(W_ptr + 0 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(W_ptr + 1 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu3 = tl.load(W_ptr + 2 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)

        gc = tl.load(G_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
        uc = tl.load(U_ptr + rows[:, None].to(tl.int64) * stride_un + cols[None, :], mask=mc2, other=0.0).to(tl.float32)

        v1 = mask_n & (rows >= 1)
        p1 = tl.maximum(rows - 1, 0)
        s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        g1 = tl.load(G_ptr + p1[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        u1 = tl.load(U_ptr + p1[:, None].to(tl.int64) * stride_un + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        gc = gc + (g1 * s1[:, None]) * wg1[None, :]
        uc = uc + (u1 * s1[:, None]) * wu1[None, :]

        v2 = mask_n & (rows >= 2)
        p2 = tl.maximum(rows - 2, 0)
        s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        g2 = tl.load(G_ptr + p2[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        u2 = tl.load(U_ptr + p2[:, None].to(tl.int64) * stride_un + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        gc = gc + (g2 * s2[:, None]) * wg2[None, :]
        uc = uc + (u2 * s2[:, None]) * wu2[None, :]

        v3 = mask_n & (rows >= 3)
        p3 = tl.maximum(rows - 3, 0)
        s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        g3 = tl.load(G_ptr + p3[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        u3 = tl.load(U_ptr + p3[:, None].to(tl.int64) * stride_un + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
        gc = gc + (g3 * s3[:, None]) * wg3[None, :]
        uc = uc + (u3 * s3[:, None]) * wu3[None, :]

        tg = _stable_tanh(gc * inv_gate_cap)
        sc_g = tg * gate_cap
        sig_g = tl.sigmoid(gc)
        tu = _stable_tanh(uc * inv_up_cap)
        sc_u = tu * up_cap
        act = (sc_g * sig_g) * sc_u

        tl.store(
            OUT_ptr + rows[:, None].to(tl.int64) * stride_on + cols[None, :],
            act.to(OUT_ptr.dtype.element_ty),
            mask=mc2,
        )

    @triton.jit
    def _canon_d_swiglu_bwd_dg_dw_kernel(
        DA_ptr, G_ptr, U_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr,
        DGC_ptr, DUC_ptr, DW_PART_ptr,
        stride_dan, stride_gn, stride_un, stride_s1, stride_s2, stride_s3, stride_dcn,
        N, C, inv_gate_cap, gate_cap, inv_up_cap, up_cap,
        BLOCK_N_C: tl.constexpr,
        BLOCK_C_C: tl.constexpr,
        TILES: tl.constexpr,
    ):
        pid_g = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C_C + tl.arange(0, BLOCK_C_C)
        mask_c = cols < C

        two_c = 2 * C
        wg1 = tl.load(W_ptr + 0 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(W_ptr + 1 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg3 = tl.load(W_ptr + 2 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(W_ptr + 0 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(W_ptr + 1 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu3 = tl.load(W_ptr + 2 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dwg1 = tl.zeros([BLOCK_C_C], dtype=tl.float32)
        dwg2 = tl.zeros([BLOCK_C_C], dtype=tl.float32)
        dwg3 = tl.zeros([BLOCK_C_C], dtype=tl.float32)
        dwu1 = tl.zeros([BLOCK_C_C], dtype=tl.float32)
        dwu2 = tl.zeros([BLOCK_C_C], dtype=tl.float32)
        dwu3 = tl.zeros([BLOCK_C_C], dtype=tl.float32)

        for tile in tl.range(0, TILES, loop_unroll_factor=1):
            rows = (pid_g * TILES + tile) * BLOCK_N_C + tl.arange(0, BLOCK_N_C)
            mask_n = rows < N
            mc2 = mask_n[:, None] & mask_c[None, :]

            gc = tl.load(G_ptr + rows[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
            uc = tl.load(U_ptr + rows[:, None].to(tl.int64) * stride_un + cols[None, :], mask=mc2, other=0.0).to(tl.float32)

            v1 = mask_n & (rows >= 1)
            p1 = tl.maximum(rows - 1, 0)
            s1 = tl.load(S1_ptr + p1.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
            g1 = tl.load(G_ptr + p1[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            u1 = tl.load(U_ptr + p1[:, None].to(tl.int64) * stride_un + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            g1s = g1 * s1[:, None]
            u1s = u1 * s1[:, None]
            gc = gc + g1s * wg1[None, :]
            uc = uc + u1s * wu1[None, :]

            v2 = mask_n & (rows >= 2)
            p2 = tl.maximum(rows - 2, 0)
            s2 = tl.load(S2_ptr + p2.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
            g2 = tl.load(G_ptr + p2[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            u2 = tl.load(U_ptr + p2[:, None].to(tl.int64) * stride_un + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            g2s = g2 * s2[:, None]
            u2s = u2 * s2[:, None]
            gc = gc + g2s * wg2[None, :]
            uc = uc + u2s * wu2[None, :]

            v3 = mask_n & (rows >= 3)
            p3 = tl.maximum(rows - 3, 0)
            s3 = tl.load(S3_ptr + p3.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
            g3 = tl.load(G_ptr + p3[:, None].to(tl.int64) * stride_gn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            u3 = tl.load(U_ptr + p3[:, None].to(tl.int64) * stride_un + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
            g3s = g3 * s3[:, None]
            u3s = u3 * s3[:, None]
            gc = gc + g3s * wg3[None, :]
            uc = uc + u3s * wu3[None, :]

            da = tl.load(DA_ptr + rows[:, None].to(tl.int64) * stride_dan + cols[None, :], mask=mc2, other=0.0).to(tl.float32)
            tg = _stable_tanh(gc * inv_gate_cap)
            sc_g = tg * gate_cap
            sig_g = tl.sigmoid(gc)
            fg = sc_g * sig_g
            tu = _stable_tanh(uc * inv_up_cap)
            sc_u = tu * up_cap

            dfg = (1.0 - tg * tg) * sig_g + fg * (1.0 - sig_g)
            dgc = da * sc_u * dfg
            duc = da * fg * (1.0 - tu * tu)

            tl.store(DGC_ptr + rows[:, None].to(tl.int64) * stride_dcn + cols[None, :], dgc, mask=mc2)
            tl.store(DUC_ptr + rows[:, None].to(tl.int64) * stride_dcn + cols[None, :], duc, mask=mc2)

            dwg1 += tl.sum(dgc * g1s, axis=0)
            dwg2 += tl.sum(dgc * g2s, axis=0)
            dwg3 += tl.sum(dgc * g3s, axis=0)
            dwu1 += tl.sum(duc * u1s, axis=0)
            dwu2 += tl.sum(duc * u2s, axis=0)
            dwu3 += tl.sum(duc * u3s, axis=0)

        pbase = pid_g.to(tl.int64) * (3 * two_c)
        tl.store(DW_PART_ptr + pbase + 0 * two_c + cols, dwg1, mask=mask_c)
        tl.store(DW_PART_ptr + pbase + 1 * two_c + cols, dwg2, mask=mask_c)
        tl.store(DW_PART_ptr + pbase + 2 * two_c + cols, dwg3, mask=mask_c)
        tl.store(DW_PART_ptr + pbase + 0 * two_c + C + cols, dwu1, mask=mask_c)
        tl.store(DW_PART_ptr + pbase + 1 * two_c + C + cols, dwu2, mask=mask_c)
        tl.store(DW_PART_ptr + pbase + 2 * two_c + C + cols, dwu3, mask=mask_c)

    @triton.jit
    def _canon_d_swiglu_bwd_dx_kernel(
        DGC_ptr, DUC_ptr, W_ptr, S1_ptr, S2_ptr, S3_ptr, DG_ptr, DU_ptr,
        stride_dcn, stride_s1, stride_s2, stride_s3, stride_dgn, stride_dun,
        N, C,
        BLOCK_N_C: tl.constexpr,
        BLOCK_C_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N_C + tl.arange(0, BLOCK_N_C)
        cols = pid_c * BLOCK_C_C + tl.arange(0, BLOCK_C_C)
        mask_m = rows < N
        mask_c = cols < C
        mc2 = mask_m[:, None] & mask_c[None, :]

        two_c = 2 * C
        wg1 = tl.load(W_ptr + 0 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(W_ptr + 1 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg3 = tl.load(W_ptr + 2 * two_c + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(W_ptr + 0 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(W_ptr + 1 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu3 = tl.load(W_ptr + 2 * two_c + C + cols, mask=mask_c, other=0.0).to(tl.float32)

        dg = tl.load(DGC_ptr + rows[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=mc2, other=0.0)
        du = tl.load(DUC_ptr + rows[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=mc2, other=0.0)

        v1 = mask_m & ((rows + 1) < N)
        n1 = tl.minimum(rows + 1, tl.maximum(N - 1, 0))
        s1 = tl.load(S1_ptr + rows.to(tl.int64) * stride_s1, mask=v1, other=0.0).to(tl.float32)
        dgc1 = tl.load(DGC_ptr + n1[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0)
        duc1 = tl.load(DUC_ptr + n1[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=v1[:, None] & mask_c[None, :], other=0.0)
        dg = dg + (dgc1 * wg1[None, :]) * s1[:, None]
        du = du + (duc1 * wu1[None, :]) * s1[:, None]

        v2 = mask_m & ((rows + 2) < N)
        n2 = tl.minimum(rows + 2, tl.maximum(N - 1, 0))
        s2 = tl.load(S2_ptr + rows.to(tl.int64) * stride_s2, mask=v2, other=0.0).to(tl.float32)
        dgc2 = tl.load(DGC_ptr + n2[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0)
        duc2 = tl.load(DUC_ptr + n2[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=v2[:, None] & mask_c[None, :], other=0.0)
        dg = dg + (dgc2 * wg2[None, :]) * s2[:, None]
        du = du + (duc2 * wu2[None, :]) * s2[:, None]

        v3 = mask_m & ((rows + 3) < N)
        n3 = tl.minimum(rows + 3, tl.maximum(N - 1, 0))
        s3 = tl.load(S3_ptr + rows.to(tl.int64) * stride_s3, mask=v3, other=0.0).to(tl.float32)
        dgc3 = tl.load(DGC_ptr + n3[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0)
        duc3 = tl.load(DUC_ptr + n3[:, None].to(tl.int64) * stride_dcn + cols[None, :], mask=v3[:, None] & mask_c[None, :], other=0.0)
        dg = dg + (dgc3 * wg3[None, :]) * s3[:, None]
        du = du + (duc3 * wu3[None, :]) * s3[:, None]

        tl.store(DG_ptr + rows[:, None].to(tl.int64) * stride_dgn + cols[None, :], dg.to(DG_ptr.dtype.element_ty), mask=mc2)
        tl.store(DU_ptr + rows[:, None].to(tl.int64) * stride_dun + cols[None, :], du.to(DU_ptr.dtype.element_ty), mask=mc2)


def _canon_fwd_triton(
    gate: torch.Tensor,
    up: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    N, C = gate.shape
    if N == 0:
        return torch.empty((N, C), dtype=gate.dtype, device=gate.device)
    g = _prep_2d(gate)
    u = _prep_2d(up)
    w = canon_d_w.contiguous()
    s1 = same1 if same1.numel() > 0 else g
    s2 = same2 if same2.numel() > 0 else g
    s3 = same3 if same3.numel() > 0 else g
    st1 = same1.stride(0) if same1.numel() > 0 else 0
    st2 = same2.stride(0) if same2.numel() > 0 else 0
    st3 = same3.stride(0) if same3.numel() > 0 else 0
    out = torch.empty((N, C), dtype=gate.dtype, device=gate.device)
    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C))
    _canon_d_swiglu_fwd_kernel[grid](
        g, u, w, s1, s2, s3, out,
        g.stride(0), u.stride(0), st1, st2, st3, out.stride(0),
        N, C, 1.0 / float(gate_cap), float(gate_cap), 1.0 / float(up_cap), float(up_cap),
        BLOCK_N_C=BLOCK_N, BLOCK_C_C=BLOCK_C,
        num_warps=4, num_stages=2,
    )
    return out


def _canon_bwd_triton(
    d_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    N, C = gate.shape
    if N == 0:
        return (
            torch.empty((N, C), dtype=gate.dtype, device=gate.device),
            torch.empty((N, C), dtype=up.dtype, device=up.device),
            torch.zeros(canon_d_w.shape, dtype=canon_d_w.dtype, device=canon_d_w.device),
        )
    da = _prep_2d(d_act)
    g = _prep_2d(gate)
    u = _prep_2d(up)
    w = canon_d_w.contiguous()
    s1 = same1 if same1.numel() > 0 else g
    s2 = same2 if same2.numel() > 0 else g
    s3 = same3 if same3.numel() > 0 else g
    st1 = same1.stride(0) if same1.numel() > 0 else 0
    st2 = same2.stride(0) if same2.numel() > 0 else 0
    st3 = same3.stride(0) if same3.numel() > 0 else 0

    tiles = 4 if os.environ.get("TRITON_INTERPRET") == "1" else BWD_TILES
    grid_g = triton.cdiv(N, BLOCK_N * tiles)
    grid_c = triton.cdiv(C, BLOCK_C)

    dgc = torch.empty((N, C), dtype=torch.float32, device=gate.device)
    duc = torch.empty((N, C), dtype=torch.float32, device=gate.device)
    dw_part = torch.empty((grid_g, 3, 2 * C), dtype=torch.float32, device=gate.device)

    _canon_d_swiglu_bwd_dg_dw_kernel[(grid_g, grid_c)](
        da, g, u, w, s1, s2, s3,
        dgc, duc, dw_part,
        da.stride(0), g.stride(0), u.stride(0), st1, st2, st3, dgc.stride(0),
        N, C, 1.0 / float(gate_cap), float(gate_cap), 1.0 / float(up_cap), float(up_cap),
        BLOCK_N_C=BLOCK_N, BLOCK_C_C=BLOCK_C, TILES=tiles,
        num_warps=4, num_stages=2,
    )
    dw = dw_part.sum(dim=0).reshape(canon_d_w.shape).to(canon_d_w.dtype).contiguous()

    dg = torch.empty((N, C), dtype=gate.dtype, device=gate.device)
    du = torch.empty((N, C), dtype=up.dtype, device=up.device)
    _canon_d_swiglu_bwd_dx_kernel[(triton.cdiv(N, BLOCK_N), grid_c)](
        dgc, duc, w, s1, s2, s3, dg, du,
        dgc.stride(0), st1, st2, st3, dg.stride(0), du.stride(0),
        N, C,
        BLOCK_N_C=BLOCK_N, BLOCK_C_C=BLOCK_C,
        num_warps=4, num_stages=2,
    )
    return dg, du, dw


@torch.library.custom_op("sr08::canon_d_swiglu_fwd", mutates_args=())
def _canon_d_swiglu_fwd_op(
    gate: torch.Tensor,
    up: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    return _canon_fwd_triton(gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap)


@_canon_d_swiglu_fwd_op.register_fake
def _(gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap):
    return torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)


@torch.library.custom_op("sr08::canon_d_swiglu_bwd", mutates_args=())
def _canon_d_swiglu_bwd_op(
    d_act: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _canon_bwd_triton(d_act, gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap)


@_canon_d_swiglu_bwd_op.register_fake
def _(d_act, gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap):
    return (
        torch.empty(gate.shape, dtype=gate.dtype, device=gate.device),
        torch.empty(up.shape, dtype=up.dtype, device=up.device),
        torch.empty(canon_d_w.shape, dtype=canon_d_w.dtype, device=canon_d_w.device),
    )


def _setup_ctx(ctx, inputs, output):
    gate, up, canon_d_w, same1, same2, same3, gate_cap, up_cap = inputs
    ctx.save_for_backward(gate, up, canon_d_w, same1, same2, same3)
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)


def _bwd_bridge(ctx, d_act):
    gate, up, canon_d_w, same1, same2, same3 = ctx.saved_tensors
    dg, du, dw = _canon_d_swiglu_bwd_op(d_act, gate, up, canon_d_w, same1, same2, same3, ctx.gate_cap, ctx.up_cap)
    return dg, du, dw, None, None, None, None, None


_canon_d_swiglu_fwd_op.register_autograd(_bwd_bridge, setup_context=_setup_ctx)


def canon_d_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Fused `<eos>`-isolated `Canon-D` + Softcap-SwiGLU (Triton custom_op on GPU, FP32 autograd ref on CPU)."""
    if _use_triton(gate):
        return _canon_d_swiglu_fwd_op(gate, up, canon_d_w, same1, same2, same3, float(gate_cap), float(up_cap))
    return canon_d_swiglu_ref(gate, up, canon_d_w, same1, same2, same3, float(gate_cap), float(up_cap))


def _canon_bwd_gu_triton(
    d_act: torch.Tensor,
    gu: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
):
    N, two_c = gu.shape
    C = two_c // 2
    if N == 0:
        return (
            torch.empty((N, two_c), dtype=gu.dtype, device=gu.device),
            torch.zeros(canon_d_w.shape, dtype=canon_d_w.dtype, device=canon_d_w.device),
        )
    da = _prep_2d(d_act)
    gu2 = _prep_2d(gu)
    g = gu2[:, :C]
    u = gu2[:, C:]
    w = canon_d_w.contiguous()
    s1 = same1 if same1.numel() > 0 else g
    s2 = same2 if same2.numel() > 0 else g
    s3 = same3 if same3.numel() > 0 else g
    st1 = same1.stride(0) if same1.numel() > 0 else 0
    st2 = same2.stride(0) if same2.numel() > 0 else 0
    st3 = same3.stride(0) if same3.numel() > 0 else 0

    tiles = 4 if os.environ.get("TRITON_INTERPRET") == "1" else BWD_TILES
    grid_g = triton.cdiv(N, BLOCK_N * tiles)
    grid_c = triton.cdiv(C, BLOCK_C)

    dgc = torch.empty((N, C), dtype=torch.float32, device=gu.device)
    duc = torch.empty((N, C), dtype=torch.float32, device=gu.device)
    dw_part = torch.empty((grid_g, 3, 2 * C), dtype=torch.float32, device=gu.device)

    _canon_d_swiglu_bwd_dg_dw_kernel[(grid_g, grid_c)](
        da, g, u, w, s1, s2, s3,
        dgc, duc, dw_part,
        da.stride(0), g.stride(0), u.stride(0), st1, st2, st3, dgc.stride(0),
        N, C, 1.0 / float(gate_cap), float(gate_cap), 1.0 / float(up_cap), float(up_cap),
        BLOCK_N_C=BLOCK_N, BLOCK_C_C=BLOCK_C, TILES=tiles,
        num_warps=4, num_stages=2,
    )
    dw = dw_part.sum(dim=0).reshape(canon_d_w.shape).to(canon_d_w.dtype).contiguous()

    dgu = torch.empty((N, two_c), dtype=gu.dtype, device=gu.device)
    dg = dgu[:, :C]
    du = dgu[:, C:]
    _canon_d_swiglu_bwd_dx_kernel[(triton.cdiv(N, BLOCK_N), grid_c)](
        dgc, duc, w, s1, s2, s3, dg, du,
        dgc.stride(0), st1, st2, st3, dg.stride(0), du.stride(0),
        N, C,
        BLOCK_N_C=BLOCK_N, BLOCK_C_C=BLOCK_C,
        num_warps=4, num_stages=2,
    )
    return dgu, dw


@torch.library.custom_op("sr08::canon_d_swiglu_gu_fwd", mutates_args=())
def _canon_d_swiglu_gu_fwd_op(
    gu: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    C = gu.shape[-1] // 2
    return _canon_fwd_triton(gu[:, :C], gu[:, C:], canon_d_w, same1, same2, same3, gate_cap, up_cap)


@_canon_d_swiglu_gu_fwd_op.register_fake
def _(gu, canon_d_w, same1, same2, same3, gate_cap, up_cap):
    return torch.empty((gu.shape[0], gu.shape[1] // 2), dtype=gu.dtype, device=gu.device)


@torch.library.custom_op("sr08::canon_d_swiglu_gu_bwd", mutates_args=())
def _canon_d_swiglu_gu_bwd_op(
    d_act: torch.Tensor,
    gu: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _canon_bwd_gu_triton(d_act, gu, canon_d_w, same1, same2, same3, gate_cap, up_cap)


@_canon_d_swiglu_gu_bwd_op.register_fake
def _(d_act, gu, canon_d_w, same1, same2, same3, gate_cap, up_cap):
    return (
        torch.empty(gu.shape, dtype=gu.dtype, device=gu.device),
        torch.empty(canon_d_w.shape, dtype=canon_d_w.dtype, device=canon_d_w.device),
    )


def _setup_gu_ctx(ctx, inputs, output):
    gu, canon_d_w, same1, same2, same3, gate_cap, up_cap = inputs
    ctx.save_for_backward(gu, canon_d_w, same1, same2, same3)
    ctx.gate_cap = float(gate_cap)
    ctx.up_cap = float(up_cap)


def _bwd_gu_bridge(ctx, d_act):
    gu, canon_d_w, same1, same2, same3 = ctx.saved_tensors
    dgu, dw = _canon_d_swiglu_gu_bwd_op(d_act, gu, canon_d_w, same1, same2, same3, ctx.gate_cap, ctx.up_cap)
    return dgu, dw, None, None, None, None, None


_canon_d_swiglu_gu_fwd_op.register_autograd(_bwd_gu_bridge, setup_context=_setup_gu_ctx)


def canon_d_swiglu_gu(
    gu: torch.Tensor,
    canon_d_w: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
    gate_cap: float,
    up_cap: float,
) -> torch.Tensor:
    """Zero-copy packed `[gate, up]` `[N, 2*I]` variant of `canon_d_swiglu` (writes contiguous `dgu` in backward)."""
    if _use_triton(gu):
        return _canon_d_swiglu_gu_fwd_op(gu, canon_d_w, same1, same2, same3, float(gate_cap), float(up_cap))
    C = gu.shape[-1] // 2
    return canon_d_swiglu_ref(gu[:, :C], gu[:, C:], canon_d_w, same1, same2, same3, float(gate_cap), float(up_cap))
