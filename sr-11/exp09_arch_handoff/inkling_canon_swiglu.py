"""Fused `Canon-D` 4-tap causal conv + softcapped SwiGLU for the Inkling 2 Mini MLP (Group D, sr-71).

Replaces, inside `model.py::_mlp_and_sconv` (pack_proj=True, Canon-D on):

    gu_bf = canon_d_sconv(gu_bf, cat(cd_gate_w, cd_up_w), same1, same2, same3)   # sr54 op, writes N x 2I
    gate_bf, up_bf = gu_bf.split(I, dim=-1)
    act = (softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)).to(bf16)

by one op `canon_swiglu(gu_bf, w_cat, same1, same2, same3, gate_cap, up_cap) -> act [N, I]`:

- forward reads `gu` (N x 2I) once and writes `act` (N x I): the conv output (N x 2I) is never stored, and
  autograd keeps only `gu` (saves 2 x N x I bf16 per layer vs. the unfused graph).
- backward is a reverse scan over rows per (row-chunk, column-block) program: it recomputes the conv and the
  SwiGLU derivative once per row, keeps dG/dU of the next 3 rows in registers (rolling window), and writes
  d_gu plus deterministic per-chunk dW partials. Reads ga + gu, writes d_gu (no N x 2I intermediate).

Semantics match the unfused path: conv in FP32 with `(x + sum_k w_k * x[n-k] * same_k)` (scale 1, `<eos>`
isolated via same1..3), rounded to BF16 before the activation; dG/dU are kept in FP32 in backward.
"""
from __future__ import annotations

import os
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
BWD_CHUNK = 128   # rows per backward program (3-row halo recompute = 2.3%)


def _use_triton(x: torch.Tensor) -> bool:
    return _HAS_TRITON and (x.is_cuda or _INTERPRET)


if _HAS_TRITON:
    @triton.jit
    def _tanh(x, ACCURATE: tl.constexpr):
        if ACCURATE:
            return libdevice.tanh(x)
        else:
            return 2.0 * tl.sigmoid(2.0 * x) - 1.0

    @triton.jit
    def _tap(GU, S, stride_g, stride_s, rows, cols, off_u, k: tl.constexpr, mask_n, mask_c, N):
        # x[n-k] * same_k[n-k] for the gate (cols) and up (off_u + cols) halves
        v = mask_n & (rows >= k)
        p = tl.maximum(rows - k, 0)
        s = tl.load(S + p.to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)
        m2 = v[:, None] & mask_c[None, :]
        base = GU + p[:, None].to(tl.int64) * stride_g + cols[None, :]
        xg = tl.load(base, mask=m2, other=0.0).to(tl.float32) * s[:, None]
        xu = tl.load(base + off_u, mask=m2, other=0.0).to(tl.float32) * s[:, None]
        return xg, xu

    @triton.jit
    def _canon_swiglu_fwd_kernel(
        GU, W, S1, S2, S3, ACT,
        stride_g, st1, st2, st3, stride_a,
        N, I, gate_cap, up_cap,
        ACCURATE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_n = rows < N
        mask_c = cols < I
        C2 = 2 * I
        wg0 = tl.load(W + 0 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg1 = tl.load(W + 1 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(W + 2 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg3 = tl.load(W + 3 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu0 = tl.load(W + 0 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(W + 1 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(W + 2 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu3 = tl.load(W + 3 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)

        m2 = mask_n[:, None] & mask_c[None, :]
        base = GU + rows[:, None].to(tl.int64) * stride_g + cols[None, :]
        xg0 = tl.load(base, mask=m2, other=0.0).to(tl.float32)
        xu0 = tl.load(base + I, mask=m2, other=0.0).to(tl.float32)
        g = xg0 * wg0[None, :]
        u = xu0 * wu0[None, :]
        xg, xu = _tap(GU, S1, stride_g, st1, rows, cols, I, 1, mask_n, mask_c, N)
        g += xg * wg1[None, :]
        u += xu * wu1[None, :]
        xg, xu = _tap(GU, S2, stride_g, st2, rows, cols, I, 2, mask_n, mask_c, N)
        g += xg * wg2[None, :]
        u += xu * wu2[None, :]
        xg, xu = _tap(GU, S3, stride_g, st3, rows, cols, I, 3, mask_n, mask_c, N)
        g += xg * wg3[None, :]
        u += xu * wu3[None, :]
        g = (g + xg0).to(GU.dtype.element_ty).to(tl.float32)
        u = (u + xu0).to(GU.dtype.element_ty).to(tl.float32)

        act = (gate_cap * _tanh(g / gate_cap, ACCURATE)) * tl.sigmoid(g) * (up_cap * _tanh(u / up_cap, ACCURATE))
        tl.store(
            ACT + rows[:, None].to(tl.int64) * stride_a + cols[None, :],
            act.to(ACT.dtype.element_ty), mask=m2,
        )

    @triton.jit
    def _row(GU, m, stride_g, cols, off, mask_c, N):
        v = (m >= 0) & (m < N)
        return tl.load(GU + m.to(tl.int64) * stride_g + off + cols, mask=mask_c & v, other=0.0).to(tl.float32)

    @triton.jit
    def _same(S, p, stride_s, k: tl.constexpr, N):
        # same_k[p] (length N - k), 0 outside
        v = (p >= 0) & (p + k < N)
        return tl.load(S + tl.maximum(p, 0).to(tl.int64) * stride_s, mask=v, other=0.0).to(tl.float32)

    @triton.jit
    def _canon_swiglu_bwd_kernel(
        GA, GU, W, S1, S2, S3, DGU, DW_PART,
        stride_ga, stride_g, st1, st2, st3, stride_d,
        N, I, gate_cap, up_cap,
        ACCURATE: tl.constexpr, CHUNK: tl.constexpr, BLOCK_C: tl.constexpr,
    ):
        pid_r = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = cols < I
        C2 = 2 * I
        wg0 = tl.load(W + 0 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg1 = tl.load(W + 1 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg2 = tl.load(W + 2 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wg3 = tl.load(W + 3 * C2 + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu0 = tl.load(W + 0 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu1 = tl.load(W + 1 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu2 = tl.load(W + 2 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)
        wu3 = tl.load(W + 3 * C2 + I + cols, mask=mask_c, other=0.0).to(tl.float32)

        m_start = pid_r * CHUNK
        m_end = m_start + CHUNK
        m0 = m_end + 2   # first (highest) row of the reverse scan: 3 halo rows feed dG[m+1..m+3]

        # rolling x window (rows m, m-1, m-2 before the first shift)
        xg1 = _row(GU, m0, stride_g, cols, 0, mask_c, N)
        xg2 = _row(GU, m0 - 1, stride_g, cols, 0, mask_c, N)
        xg3 = _row(GU, m0 - 2, stride_g, cols, 0, mask_c, N)
        xu1 = _row(GU, m0, stride_g, cols, I, mask_c, N)
        xu2 = _row(GU, m0 - 1, stride_g, cols, I, mask_c, N)
        xu3 = _row(GU, m0 - 2, stride_g, cols, I, mask_c, N)
        # rolling dG/dU of rows m+1, m+2, m+3. Each needs its own tl.zeros: Triton's frontend makes a name
        # loop-carried only if its IR handle changes in the body, so `dg3 = dg2` with dg2, dg3 sharing one
        # init handle would silently stay zero on GPU (TRITON_INTERPRET runs plain Python and cannot see this).
        dg1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dg2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dg3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        du1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        du2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        du3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwg0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwg1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwg2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwg3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwu0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwu1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwu2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        dwu3 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for it in range(0, CHUNK + 3):
            m = m0 - it
            xg0 = xg1
            xg1 = xg2
            xg2 = xg3
            xg3 = _row(GU, m - 3, stride_g, cols, 0, mask_c, N)
            xu0 = xu1
            xu1 = xu2
            xu2 = xu3
            xu3 = _row(GU, m - 3, stride_g, cols, I, mask_c, N)

            # forward recompute at row m (masks same_k[m-k])
            f1 = _same(S1, m - 1, st1, 1, N)
            f2 = _same(S2, m - 2, st2, 2, N)
            f3 = _same(S3, m - 3, st3, 3, N)
            g = xg0 * wg0 + (xg1 * f1) * wg1 + (xg2 * f2) * wg2 + (xg3 * f3) * wg3
            u = xu0 * wu0 + (xu1 * f1) * wu1 + (xu2 * f2) * wu2 + (xu3 * f3) * wu3
            g = (g + xg0).to(GU.dtype.element_ty).to(tl.float32)
            u = (u + xu0).to(GU.dtype.element_ty).to(tl.float32)

            tg = _tanh(g / gate_cap, ACCURATE)
            sg = tl.sigmoid(g)
            tu = _tanh(u / up_cap, ACCURATE)
            a_g = gate_cap * tg * sg
            b_u = up_cap * tu
            ga = _row(GA, m, stride_ga, cols, 0, mask_c, N)
            dg = ga * b_u * ((1.0 - tg * tg) * sg + a_g * (1.0 - sg))
            du = ga * a_g * (1.0 - tu * tu)

            # transpose conv at row m (masks same_k[m] pair row m with row m+k)
            t1 = _same(S1, m, st1, 1, N)
            t2 = _same(S2, m, st2, 2, N)
            t3 = _same(S3, m, st3, 3, N)
            dxg = dg * (1.0 + wg0) + (dg1 * t1) * wg1 + (dg2 * t2) * wg2 + (dg3 * t3) * wg3
            dxu = du * (1.0 + wu0) + (du1 * t1) * wu1 + (du2 * t2) * wu2 + (du3 * t3) * wu3
            own = (m < m_end) & (m < N)
            dbase = DGU + m.to(tl.int64) * stride_d + cols
            tl.store(dbase, dxg.to(DGU.dtype.element_ty), mask=mask_c & own)
            tl.store(dbase + I, dxu.to(DGU.dtype.element_ty), mask=mask_c & own)

            ow = tl.where(own, 1.0, 0.0)
            xgo = xg0 * ow
            xuo = xu0 * ow
            dwg0 += dg * xgo
            dwg1 += dg1 * (xgo * t1)
            dwg2 += dg2 * (xgo * t2)
            dwg3 += dg3 * (xgo * t3)
            dwu0 += du * xuo
            dwu1 += du1 * (xuo * t1)
            dwu2 += du2 * (xuo * t2)
            dwu3 += du3 * (xuo * t3)

            dg3 = dg2
            dg2 = dg1
            dg1 = dg
            du3 = du2
            du2 = du1
            du1 = du

        base = DW_PART + pid_r.to(tl.int64) * (4 * C2) + cols
        tl.store(base + 0 * C2, dwg0, mask=mask_c)
        tl.store(base + 1 * C2, dwg1, mask=mask_c)
        tl.store(base + 2 * C2, dwg2, mask=mask_c)
        tl.store(base + 3 * C2, dwg3, mask=mask_c)
        tl.store(base + 0 * C2 + I, dwu0, mask=mask_c)
        tl.store(base + 1 * C2 + I, dwu1, mask=mask_c)
        tl.store(base + 2 * C2 + I, dwu2, mask=mask_c)
        tl.store(base + 3 * C2 + I, dwu3, mask=mask_c)

    if _INTERPRET:
        _fwd_launch = _canon_swiglu_fwd_kernel
        _bwd_launch = _canon_swiglu_bwd_kernel
        _FWD_META = dict(BLOCK_N=8, BLOCK_C=32)
        _BWD_META = dict(BLOCK_C=32)
    else:
        _fwd_launch = triton.autotune(
            configs=[
                triton.Config(dict(BLOCK_N=bn, BLOCK_C=bc), num_warps=nw, num_stages=2)
                for bn, bc, nw in ((16, 64, 4), (16, 128, 4), (32, 64, 4), (8, 256, 4), (32, 128, 8))
            ],
            key=["I"],
        )(_canon_swiglu_fwd_kernel)
        _bwd_launch = triton.autotune(
            configs=[
                triton.Config(dict(BLOCK_C=bc), num_warps=nw, num_stages=ns)
                for bc, nw, ns in ((256, 2, 3), (512, 4, 3), (256, 4, 4), (1024, 8, 3), (128, 1, 4))
            ],
            key=["I"],
        )(_canon_swiglu_bwd_kernel)
        _FWD_META = {}
        _BWD_META = {}

    def use_fixed_configs():
        """Bypass the autotuner: one fixed, unpipelined launch config per kernel (self-check fallback)."""
        global _fwd_launch, _bwd_launch, _FWD_META, _BWD_META
        _fwd_launch = _canon_swiglu_fwd_kernel
        _bwd_launch = _canon_swiglu_bwd_kernel
        if _INTERPRET:
            return
        _FWD_META = dict(BLOCK_N=16, BLOCK_C=128, num_warps=4, num_stages=1)
        _BWD_META = dict(BLOCK_C=256, num_warps=4, num_stages=1)


def _mask_ptr(m: torch.Tensor, fallback: torch.Tensor) -> tuple[torch.Tensor, int]:
    if m.numel() == 0:
        return fallback, 0
    return m, m.stride(0)


def canon_swiglu_ref(gu, w3, same1, same2, same3, gate_cap: float, up_cap: float):
    """Unfused reference: `canon_d_sconv` (scale 1) -> split -> softcapped SwiGLU (as in `_mlp_and_sconv`)."""
    N, C2 = gu.shape
    I = C2 // 2
    xf = gu.float()
    wf = w3.reshape(4, C2).float()
    y = xf * wf[0]
    if N > 1:
        y = y + torch.nn.functional.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + torch.nn.functional.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + torch.nn.functional.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    gub = (y + xf).to(gu.dtype)
    gate = gub[:, :I].float()
    up = gub[:, I:].float()
    act = torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)
    return act.to(gu.dtype)


@torch.library.custom_op("sr71::canon_swiglu", mutates_args=())
def canon_swiglu_op(
    gu: torch.Tensor, w3: torch.Tensor, same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    gate_cap: float, up_cap: float,
) -> torch.Tensor:
    N, C2 = gu.shape
    I = C2 // 2
    if N == 0 or not _use_triton(gu):
        return canon_swiglu_ref(gu, w3, same1, same2, same3, gate_cap, up_cap)
    g2 = gu if gu.stride(-1) == 1 else gu.contiguous()
    w_c = w3.reshape(4, C2).contiguous()
    act = torch.empty((N, I), dtype=gu.dtype, device=gu.device)
    s1, t1 = _mask_ptr(same1, g2)
    s2, t2 = _mask_ptr(same2, g2)
    s3, t3 = _mask_ptr(same3, g2)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(I, meta["BLOCK_C"]))
    _fwd_launch[grid](
        g2, w_c, s1, s2, s3, act,
        g2.stride(0), t1, t2, t3, act.stride(0),
        N, I, float(gate_cap), float(up_cap),
        ACCURATE=not _INTERPRET, **_FWD_META,
    )
    return act


@canon_swiglu_op.register_fake
def _(gu, w3, same1, same2, same3, gate_cap, up_cap):
    return gu.new_empty((gu.shape[0], gu.shape[1] // 2))


@torch.library.custom_op("sr71::canon_swiglu_bwd", mutates_args=())
def canon_swiglu_bwd_op(
    ga: torch.Tensor, gu: torch.Tensor, w3: torch.Tensor,
    same1: torch.Tensor, same2: torch.Tensor, same3: torch.Tensor,
    gate_cap: float, up_cap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C2 = gu.shape
    I = C2 // 2
    if N == 0:
        return torch.zeros_like(gu), torch.zeros_like(w3)
    if not _use_triton(gu):
        with torch.enable_grad():
            gu_r = gu.detach().requires_grad_(True)
            w_r = w3.detach().requires_grad_(True)
            out = canon_swiglu_ref(gu_r, w_r, same1, same2, same3, gate_cap, up_cap)
            dgu, dw = torch.autograd.grad(out, (gu_r, w_r), ga)
        return dgu, dw.contiguous()
    g2 = gu if gu.stride(-1) == 1 else gu.contiguous()
    ga2 = ga if ga.stride(-1) == 1 else ga.contiguous()
    w_c = w3.reshape(4, C2).contiguous()
    dgu = torch.empty((N, C2), dtype=gu.dtype, device=gu.device)
    grid_r = triton.cdiv(N, BWD_CHUNK)
    dw_part = torch.empty((grid_r, 4, C2), dtype=torch.float32, device=gu.device)
    s1, t1 = _mask_ptr(same1, g2)
    s2, t2 = _mask_ptr(same2, g2)
    s3, t3 = _mask_ptr(same3, g2)
    grid = lambda meta: (grid_r, triton.cdiv(I, meta["BLOCK_C"]))
    _bwd_launch[grid](
        ga2, g2, w_c, s1, s2, s3, dgu, dw_part,
        ga2.stride(0), g2.stride(0), t1, t2, t3, dgu.stride(0),
        N, I, float(gate_cap), float(up_cap),
        ACCURATE=not _INTERPRET, CHUNK=BWD_CHUNK, **_BWD_META,
    )
    dw = dw_part.sum(dim=0).reshape(w3.shape).to(w3.dtype).contiguous()
    return dgu, dw


@canon_swiglu_bwd_op.register_fake
def _(ga, gu, w3, same1, same2, same3, gate_cap, up_cap):
    return (
        torch.empty(gu.shape, dtype=gu.dtype, device=gu.device),
        torch.empty(w3.shape, dtype=w3.dtype, device=w3.device),
    )


def _setup(ctx, inputs, output):
    gu, w3, same1, same2, same3, gate_cap, up_cap = inputs
    ctx.save_for_backward(gu, w3, same1, same2, same3)
    ctx.caps = (gate_cap, up_cap)


def _backward(ctx, ga):
    gu, w3, same1, same2, same3 = ctx.saved_tensors
    dgu, dw = canon_swiglu_bwd_op(ga, gu, w3, same1, same2, same3, *ctx.caps)
    return dgu, dw, None, None, None, None, None


canon_swiglu_op.register_autograd(_backward, setup_context=_setup)


def canon_swiglu(gu, w3, same1, same2, same3, gate_cap: float, up_cap: float) -> torch.Tensor:
    """`act[N, I]` = softcapped SwiGLU of `canon_d_sconv(gu[N, 2I], w3[4, 1, 2I])` split into (gate, up)."""
    return canon_swiglu_op(gu, w3, same1, same2, same3, float(gate_cap), float(up_cap))


def self_check(device, N: int = 1031, I: int = 192, gate_cap: float = 4.0, up_cap: float = 25.0):
    """Collective-free per-rank check of the fused op against `canon_swiglu_ref` (FP32 I/O, fwd + bwd).

    If the autotuned kernels fail, retries once with fixed launch configs (`use_fixed_configs`) and reports both.
    Returns (ok, message); never raises.
    """
    msgs = []
    for attempt in ("autotune", "fixed"):
        try:
            if attempt == "fixed":
                use_fixed_configs()
            with torch.inference_mode(False), torch.enable_grad():
                ok, msg = _self_check(device, N, I, gate_cap, up_cap)
        except Exception as e:
            ok, msg = False, f"raised {type(e).__name__}: {str(e)[:300]}"
        msgs.append(f"{attempt}: {msg}")
        if ok:
            break
    return ok, "canon_swiglu self-check " + " ; ".join(msgs)


def _self_check(device, N, I, gate_cap, up_cap):
    g = torch.Generator(device="cpu").manual_seed(1234)
    seg = torch.cumsum((torch.rand(N, generator=g) < 0.02).long(), 0).to(device)
    s1, s2, s3 = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
    gu = (torch.randn(N, 2 * I, generator=g) * 2.0).to(device).requires_grad_(True)
    w = (torch.randn(4, 1, 2 * I, generator=g) * 0.3).to(device).requires_grad_(True)
    ga = torch.randn(N, I, generator=g).to(device)
    out = canon_swiglu(gu, w, s1, s2, s3, gate_cap, up_cap)
    dgu, dw = torch.autograd.grad(out, (gu, w), ga)
    gu_r = gu.detach().double().requires_grad_(True)
    w_r = w.detach().double().requires_grad_(True)
    ref = canon_swiglu_ref(gu_r, w_r, s1.double(), s2.double(), s3.double(), gate_cap, up_cap)
    dgu_r, dw_r = torch.autograd.grad(ref, (gu_r, w_r), ga.double())
    errs = [((a.double() - b).norm() / b.norm().clamp_min(1e-30)).item()
            for a, b in ((out, ref), (dgu, dgu_r), (dw, dw_r))]
    # an indexing/mask bug gives >= 1e-2; FP32 rounding and fast-math exp give ~1e-7
    ok = all(e < 1e-4 for e in errs) and all(torch.isfinite(t).all().item() for t in (out, dgu, dw))
    return ok, f"rel err fwd={errs[0]:.2e} dgu={errs[1]:.2e} dw={errs[2]:.2e} ok={ok}"


def bench(device, canon_d_sconv, N: int = 32768, I: int = 3072, gate_cap: float = 4.0, up_cap: float = 25.0,
          iters: int = 20, extra=None):
    """Per-rank kernel timing at the training shape: unfused (sr54 canon_d op + compiled act) vs fused, fwd+bwd.

    `extra`: optional {name: fn(gu, w3, doc_start, gate_cap, up_cap) -> act} of other fused implementations to time
    on the same inputs. Returns a printable string; never raises.
    """
    try:
        def act_fn(gu_c):
            gate, up = gu_c.split(I, dim=-1)
            gate = gate.float()
            up = up.float()
            return (torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate)
                    * (torch.tanh(up / up_cap) * up_cap)).to(gu_c.dtype)

        act_c = torch.compile(act_fn)
        seg = torch.cumsum((torch.rand(N, device=device) < 2e-4).long(), 0)
        s1, s2, s3 = [(seg[k:] == seg[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
        gu = (torch.randn(N, 2 * I, device=device) * 2.0).to(torch.bfloat16).requires_grad_(True)
        w = (torch.randn(4, 1, 2 * I, device=device) * 0.1).requires_grad_(True)
        ga = torch.randn(N, I, device=device).to(torch.bfloat16)

        def unfused():
            return act_c(canon_d_sconv(gu, w, s1, s2, s3))

        def fused():
            return canon_swiglu(gu, w, s1, s2, s3, gate_cap, up_cap)

        idx = torch.arange(N, device=device)
        is_start = torch.ones_like(seg, dtype=torch.bool)
        is_start[1:] = seg[1:] != seg[:-1]
        doc_start = torch.cummax(torch.where(is_start, idx, torch.zeros_like(idx)), 0).values.to(torch.int32)
        arms = [("unfused", unfused), ("fused", fused)]
        for xname, xfn in (extra or {}).items():
            arms.append((xname, lambda xfn=xfn: xfn(gu, w, doc_start, gate_cap, up_cap)))

        def time_arm(fn):
            for _ in range(3):
                o = fn()
                torch.autograd.grad(o, (gu, w), ga)
            ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            tf = tb = 0.0
            for _ in range(iters):
                ev[0].record()
                o = fn()
                ev[1].record()
                d = torch.autograd.grad(o, (gu, w), ga)
                ev[2].record()
                torch.cuda.synchronize()
                tf += ev[0].elapsed_time(ev[1])
                tb += ev[1].elapsed_time(ev[2])
            return (tf / iters, tb / iters), (o.float(), d[0].float(), d[1].float())

        res = {}
        outs = {}
        for name, fn in arms:
            try:
                res[name], outs[name] = time_arm(fn)
            except Exception as e:
                res[name], outs[name] = None, f"{type(e).__name__}: {str(e)[:120]}"
        uf, ub = res["unfused"]
        parts = [f"canon_swiglu bench N={N} I={I}: unfused fwd {uf:.3f} bwd {ub:.3f} ms"]
        for name, _ in arms[1:]:
            if res[name] is None:
                parts.append(f"{name} failed ({outs[name]})")
                continue
            ff, fb = res[name]
            diff = [((a - b).norm() / b.norm().clamp_min(1e-30)).item() for a, b in zip(outs[name], outs["unfused"])]
            parts.append(f"{name} fwd {ff:.3f} bwd {fb:.3f} ms, saved {uf + ub - ff - fb:.3f} ms/layer, rel diff "
                         f"act={diff[0]:.2e} dgu={diff[1]:.2e} dw={diff[2]:.2e}")
        return " | ".join(parts)
    except Exception as e:
        return f"canon_swiglu bench failed: {type(e).__name__}: {str(e)[:200]}"
