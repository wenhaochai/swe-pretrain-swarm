"""Fused SM90 kernels for Inkling 2 Mini (Group D + Group A verified kernels).

Combines four exact drop-in speedups for looped `Inkling 2 Mini`:
  1. `block_attn_res` (`sr-71/d-inkling-attnres`): fused Triton Block Attention Residual
     (forward + deterministic tile-reduced backward, zero register spills on `sm_90`, exact CPU fallback).
  2. `dynamic_sconv` (`sr-71/d-inkling-sconv`): opaque `torch.library.custom_op` for 4-tap dynamic
     causal short conv on full-attention K/V, preventing Inductor's pathological cross-op reduction.
  3. `SplitBandInklingAttn` (`sr-48/inkling2-block-full32k` + `sr-72/d-inkling-attn`):
     - Near band (`dist < W` + attention sink): SM90 Triton kernel (`FWD=(64,64,8,2)`, `BWD=(32,64,8,2)`
       with rolled GQA loop and inside-tile `tl.dot` relative-lag bias).
     - Far band (`dist >= W` on `Full-32K` global visits, where `pos_bias == 0`): exact packed bijection
       to varlen causal `torch.ops.aten._flash_attention_{forward,backward}` merged in log-sum-exp space.
  4. Selective loop split-checkpointing (`sr-71/d-inkling-ckpt`, wired in `inkling_trunk.py`):
     checkpoints pre-attention and post-attention+MLP separately so attention is never replayed in backward.
"""
import math
import os
import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def use_triton_on(x: torch.Tensor) -> bool:
    if not HAS_TRITON:
        return False
    if os.environ.get("NANOTB_NO_TRITON") == "1":
        return False
    return bool(x.is_cuda or os.environ.get("TRITON_INTERPRET") == "1")


# ==============================================================================
# 1. Opaque 4-Tap Dynamic Causal Short Conv (`sr-71/d-inkling-sconv`)
# ==============================================================================
def _taps(dyn_w: torch.Tensor, static_w3: torch.Tensor, N: int, C: int, KV: int) -> torch.Tensor:
    hd = C // KV
    st_w = static_w3.squeeze(1).float().T.view(1, KV, hd, 4)
    return (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)


@torch.library.custom_op("sr43_ink::dyn_sconv", mutates_args=())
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
    xf = x.float()
    w = _taps(dyn_w, static_w3, N, C, num_heads)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


@dyn_sconv_fwd.register_fake
def _(x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr43_ink::dyn_sconv_bwd", mutates_args=())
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
    xf = x.float()
    g = gy.float() * (1.0 / 3.0)
    w = _taps(dyn_w, static_w3, N, C, num_heads)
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


@dyn_sconv_bwd.register_fake
def _(gy, x, dyn_w, static_w3, same1, same2, same3, num_heads):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(dyn_w.shape, dtype=dyn_w.dtype, device=dyn_w.device),
        torch.empty(static_w3.shape, dtype=static_w3.dtype, device=static_w3.device),
    )


def _dyn_sconv_setup(ctx, inputs, output):
    x, dyn_w, static_w3, same1, same2, same3, num_heads = inputs
    ctx.save_for_backward(x, dyn_w, static_w3, same1, same2, same3)
    ctx.num_heads = num_heads


def _dyn_sconv_backward(ctx, gy):
    x, dyn_w, static_w3, same1, same2, same3 = ctx.saved_tensors
    dx, d_dyn, d_st = dyn_sconv_bwd(gy.contiguous(), x, dyn_w, static_w3, same1, same2, same3, ctx.num_heads)
    return dx, d_dyn, d_st, None, None, None, None


dyn_sconv_fwd.register_autograd(_dyn_sconv_backward, setup_context=_dyn_sconv_setup)


def dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads):
    N, C = x.shape
    dt = torch.bfloat16 if x.is_cuda else x.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    return dyn_sconv_fwd(x.contiguous(), dyn_w.contiguous(), static_w3, same1, same2, same3, num_heads)


# ==============================================================================
# 2. Fused Block Attention Residual (`sr-71/d-inkling-attnres`)
# ==============================================================================
def block_attn_res_ref(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    p_norm = F.rms_norm(partial.float(), (partial.shape[-1],), eps=eps)
    D = p_norm.shape[-1]
    scale = D ** -0.5
    states = [*normed_blocks, p_norm]
    if query.ndim == 1:
        qf = query.float() * scale
        scores = torch.stack([(s.float() * qf).sum(dim=-1) for s in states], dim=-1)
        probs = F.softmax(scores, dim=-1)
        out = probs[:, 0:1] * states[0].float()
        for k in range(1, len(states)):
            out = out + probs[:, k:k + 1] * states[k].float()
        return out
    q2 = query.squeeze(1).float() * scale
    scores = torch.stack([F.linear(s.float(), q2) for s in states], dim=-1)
    probs = F.softmax(scores, dim=-1)
    out = probs[:, :, 0:1] * states[0].float().unsqueeze(1)
    for k in range(1, len(states)):
        out = out + probs[:, :, k:k + 1] * states[k].float().unsqueeze(1)
    return out.unbind(1)


if HAS_TRITON:
    @triton.jit
    def _col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)
            x = x.to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0)
                x = x.to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _col(pr, cw, KP + NB)[:, None] * x
                acc2 = _col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _col(pr, cw, KP + k)[:, None] * x
                    acc2 += _col(pr, cw, 2 * KP + k)[:, None] * x
            optr = Out + rbase[:, None] + cols[None, :]
            tl.store(optr, acc0, mask=m2)
            if NQ > 1:
                tl.store(optr + N * D, acc1, mask=m2)
                tl.store(optr + 2 * N * D, acc2, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D

            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sp += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                if NQ > 1:
                    dp += tl.where(cw[None, :] == KP + NB, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                    dp += tl.where(cw[None, :] == 2 * KP + NB, tl.sum(g2 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                    if NQ > 1:
                        dp += tl.where(cw[None, :] == KP + k, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                        dp += tl.where(cw[None, :] == 2 * KP + k, tl.sum(g2 * x, axis=1)[:, None], 0.0)

            t = tl.zeros([BLOCK_N, W], tl.float32)
            for q in tl.static_range(NQ):
                seg = (cw >= q * KP) & (cw < q * KP + KP)
                tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
                t += tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                    q1 = tl.load(Qw + D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Qw + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _col(ds, cw, NB)
                dx = _col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _col(ds, cw, KP + NB)
                    ds2 = _col(ds, cw, 2 * KP + NB)
                    dx += _col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _col(ds, cw, k)
                    dx = _col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _col(ds, cw, KP + k)
                        ds2 = _col(ds, cw, 2 * KP + k)
                        dx += _col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dq_dst = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dq_dst, mask=cmask & (tile > 0), other=0.0)
                tl.store(dq_dst, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dq_dst + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dq_dst + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dq_dst + D, dq1, mask=cmask)
                    tl.store(dq_dst + 2 * D, dq2, mask=cmask)

    _AR_FWD_CFG = (8, 64, 4)
    _AR_BWD_CFG = (8, 64, 4)
    _AR_BWD_TILES = 16

    class _BlockAttnRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, partial, eps, *blocks):
            nq = 1 if query.ndim == 1 else query.shape[0]
            D = partial.shape[-1]
            N = partial.numel() // D
            partial_c = partial.contiguous()
            blocks_c = tuple(b.contiguous() for b in blocks)
            qw = query.reshape(nq, D).contiguous()
            nb = len(blocks_c)
            assert nq in (1, 3), "Inkling Block AttnRes uses 1 or 3 queries"
            kp = max(2, triton.next_power_of_2(nb + 1))
            w = triton.next_power_of_2(nq * kp)
            out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
            rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
            probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
            bn, bd, nw = _AR_FWD_CFG
            scale = D ** -0.5
            _ar_fwd_kernel[(triton.cdiv(N, bn),)](
                blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
                D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
            )
            ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
            ctx.meta = (nq, kp, w, N, D, scale, query.shape)
            return out

        @staticmethod
        def backward(ctx, gout):
            qw, partial, rstd, probs, *blocks = ctx.saved_tensors
            nq, kp, w, N, D, scale, qshape = ctx.meta
            g = gout.contiguous()
            bn, bd, nw = _AR_BWD_CFG
            grid = triton.cdiv(N, bn * _AR_BWD_TILES)
            d_blocks = tuple(torch.empty_like(b) for b in blocks)
            d_partial = torch.empty_like(partial)
            dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
            _ar_bwd_kernel[(grid,)](
                tuple(blocks) or (partial,), partial, qw, g, rstd, probs, d_blocks or (d_partial,), d_partial, dq_part,
                N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, TILES=_AR_BWD_TILES, num_warps=nw,
            )
            dq = (dq_part.sum(0) * scale).reshape(qshape)
            return (dq, d_partial, None, *d_blocks)


def block_attn_res(normed_blocks: list, partial: torch.Tensor, query: torch.Tensor, eps: float):
    if not use_triton_on(partial):
        return block_attn_res_ref(normed_blocks, partial, query, eps)
    if len({b.dtype for b in normed_blocks}) > 1:
        return block_attn_res_ref(normed_blocks, partial, query, eps)
    out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
    if query.ndim == 1:
        return out.squeeze(0)
    return out.unbind(0)


# ==============================================================================
# 3. Exact Split-Band RelLag-1024 + Far-Band FlashAttention (`sr-48` + `sr-72`)
# ==============================================================================
def _block_bounds(doc_start, doc_end, N: int, is_sliding: bool, window: int, BM: int, BN: int):
    nb_m, nb_n = (N + BM - 1) // BM, (N + BN - 1) // BN
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


def _build_far_pack(doc_start, doc_end, N: int, rel_ext: int):
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    ds64 = doc_start.long()
    de64 = doc_end.long()
    starts = torch.nonzero((idx - ds64) == rel_ext, as_tuple=False).squeeze(-1)
    if starts.numel() == 0:
        return None
    far_q_idx = torch.nonzero((idx - ds64) >= rel_ext, as_tuple=False).squeeze(-1)
    far_kv_idx = torch.nonzero((de64 - idx) > rel_ext, as_tuple=False).squeeze(-1)
    far_lens = (de64.index_select(0, starts) - starts).to(torch.int32)
    cu_far = F.pad(far_lens.cumsum(0, dtype=torch.int32), (1, 0), value=0).contiguous()
    max_far = int(far_lens.amax().item())
    return far_q_idx, far_kv_idx, cu_far, max_far


def precompute_split_band_pack(doc_start, doc_end, N: int, window: int, rel_ext: int, need_bwd: bool):
    """Precompute near-band tile bounds and far-band FlashAttention index pack once per step."""
    BM_f, BN_f = 64, 64
    BM_b, BN_b = 32, 64
    kv_lo_sl_f, _ = _block_bounds(doc_start, doc_end, N, True, window, BM_f, BN_f)
    if rel_ext == window:
        kv_lo_fl_f = kv_lo_sl_f
    else:
        kv_lo_fl_f, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM_f, BN_f)
    if need_bwd:
        kv_lo_sl_b, q_hi_sl_b = _block_bounds(doc_start, doc_end, N, True, window, BM_b, BN_b)
        if rel_ext == window:
            kv_lo_fl_b, q_hi_fl_b = kv_lo_sl_b, q_hi_sl_b
        else:
            kv_lo_fl_b, q_hi_fl_b = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM_b, BN_b)
    else:
        kv_lo_sl_b = q_hi_sl_b = kv_lo_fl_b = q_hi_fl_b = None
    far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext)
    return (kv_lo_sl_f, kv_lo_sl_b, q_hi_sl_b, kv_lo_fl_f, kv_lo_fl_b, q_hi_fl_b, far_pack)


def _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale: float):
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    out_far = torch.empty_like(q_far)
    lse_far = torch.empty((N_far, H), dtype=torch.float32, device=q_far.device)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype == torch.float32)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten:
            q4 = q_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4, l3 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(
                q4, k4, v4, 0.0, True, scale=sm_scale
            )
            out_far[a:b] = o4.squeeze(0).permute(1, 0, 2)
            lse_far[a:b] = l3.squeeze(0).transpose(0, 1)
        else:
            qf = q_far[a:b].float()
            kf = ke.float()
            vf = ve.float()
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_m = torch.arange(M, device=q_far.device)
            sc = sc.masked_fill(idx_m[:, None] < idx_m[None, :], float("-inf"))
            lse_d = torch.logsumexp(sc, dim=-1)
            p_d = torch.exp(sc - lse_d.unsqueeze(-1)).to(q_far.dtype).float()
            out_d = torch.einsum("hmn,nhd->mhd", p_d, vf)
            out_far[a:b] = out_d.to(q_far.dtype)
            lse_far[a:b] = lse_d.transpose(0, 1)
    return out_far, lse_far


def _far_band_ref_bwd(do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale: float):
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    dq_far = torch.empty_like(q_far)
    dk_far = torch.empty_like(k_far)
    dv_far = torch.empty_like(v_far)
    use_cpu_aten = (not q_far.is_cuda) and (q_far.dtype == torch.float32)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        if use_cpu_aten:
            do4 = do_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            q4 = q_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            k4 = ke.permute(1, 0, 2).unsqueeze(0).contiguous()
            v4 = ve.permute(1, 0, 2).unsqueeze(0).contiguous()
            o4 = out_tot_far[a:b].permute(1, 0, 2).unsqueeze(0).contiguous()
            l3 = lse_tot_far[a:b].unsqueeze(0).transpose(1, 2)
            dq4, dk4, dv4 = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu_backward(
                do4, q4, k4, v4, o4, l3, 0.0, True, scale=sm_scale
            )
            dq_far[a:b] = dq4.squeeze(0).permute(1, 0, 2)
            dke = dk4.squeeze(0).permute(1, 0, 2)
            dve = dv4.squeeze(0).permute(1, 0, 2)
        else:
            qf = q_far[a:b].float()
            kf = ke.float()
            vf = ve.float()
            dof = do_far[a:b].float()
            lse_d = lse_tot_far[a:b].transpose(0, 1).unsqueeze(-1)
            del_d = delta_tot_far[a:b].transpose(0, 1).unsqueeze(-1)
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_m = torch.arange(M, device=q_far.device)
            valid = idx_m[:, None] >= idx_m[None, :]
            p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_d), 0.0)
            dp = torch.einsum("mhd,nhd->hmn", dof, vf)
            ds = p * (dp - del_d)
            dq_far[a:b] = (torch.einsum("hmn,nhd->mhd", ds.to(q_far.dtype).float(), kf) * sm_scale).to(q_far.dtype)
            dke = torch.einsum("hmn,mhd->nhd", ds.to(q_far.dtype).float(), qf) * sm_scale
            dve = torch.einsum("hmn,mhd->nhd", p.to(q_far.dtype).float(), dof)
        if gqa > 1:
            dk_far[a:b] = dke.view(M, KV, gqa, HD).sum(2).to(k_far.dtype)
            dv_far[a:b] = dve.view(M, KV, gqa, HD).sum(2).to(v_far.dtype)
        else:
            dk_far[a:b] = dke.to(k_far.dtype)
            dv_far[a:b] = dve.to(v_far.dtype)
    return dq_far, dk_far, dv_far


if HAS_TRITON:
    @triton.jit
    def _tile_bias(
        r, P_base, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr
    ):
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_base + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(
            R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        m_i = tl.load(SINK + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(tl.float32)
        l_i = tl.full([BM], 1.0, dtype=tl.float32)
        acc = tl.zeros([BM, HD], dtype=tl.float32)
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            if n0 + BN > m0 - REL + 1:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            qk = tl.where(valid, qk, -float("inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(
            OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (acc / l_i[:, None]).to(q.dtype),
            mask=mask_m[:, None],
        )
        tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)

    @triton.jit
    def _bwd_dq_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, DRL,
        sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
        DENSE_DRL: tl.constexpr = False,
    ):
        pid_m = tl.program_id(0)
        pid_h = tl.program_id(1)
        kvh = pid_h // GQA
        m0 = pid_m * BM
        offs_m = m0 + tl.arange(0, BM)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_m = offs_m < N
        ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
        q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
        lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
        dq = tl.zeros([BM, HD], dtype=tl.float32)
        dr = tl.zeros([BM, DR], dtype=tl.float32)
        inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]
        inv_ok = (inv >= 0) & (inv < BN)
        inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
        slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                if DENSE_DRL:
                    rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1)
                    tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=valid & (dist < REL))
                else:
                    dsb = tl.where(dist < REL, ds, 0.0)
                    dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)
                    dtc = dt.to(r.dtype)
                    dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))
                    dpseg = tl.dot(tl.trans(r), dtc)
                    lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                    tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            else:
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
        tl.store(
            DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (dq * sm_scale).to(q.dtype),
            mask=mask_m[:, None],
        )
        if not DENSE_DRL:
            tl.store(
                DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
                dr.to(r.dtype),
                mask=mask_m[:, None],
            )

    @triton.jit
    def _bwd_dkv_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        n0 = pid_n * BN
        offs_n = n0 + tl.arange(0, BN)
        offs_d = tl.arange(0, HD)
        offs_c = tl.arange(0, DR)
        mask_n = offs_n < N
        de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        dk = tl.zeros([BN, HD], dtype=tl.float32)
        dv = tl.zeros([BN, HD], dtype=tl.float32)
        lo = (n0 // BM) * BM
        hi = tl.load(QHI + pid_n)
        for m0 in range(lo, hi, BM):
            offs_m = m0 + tl.arange(0, BM)
            mask_m = offs_m < hi
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            band = n0 + BN > m0 - REL + 1
            for g in range(0, GQA):
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(
            DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            (dk * sm_scale).to(k.dtype),
            mask=mask_n[:, None],
        )
        tl.store(
            DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :],
            dv.to(v.dtype),
            mask=mask_n[:, None],
        )

    class SplitBandInklingAttn(torch.autograd.Function):
        FWD_TILE = (64, 64, 8, 2)
        BWD_TILE = (32, 64, 8, 2)
        N_SLOTS = 64

        @staticmethod
        def forward(
            ctx,
            q,
            k,
            v,
            rel_states,
            rel_proj_w,
            sinks,
            doc_start,
            doc_end,
            is_sliding: bool,
            window: int,
            rel_ext: int,
            step_pack=None,
        ):
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            r = rel_states.to(q.dtype).contiguous()
            P = rel_proj_w.float().contiguous()
            sinks_f = sinks.float().contiguous()
            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            sm_scale = HD ** -0.5
            near_win = window if is_sliding else rel_ext

            BM, BN, NW, NST = SplitBandInklingAttn.FWD_TILE
            BM_b, BN_b = SplitBandInklingAttn.BWD_TILE[:2]
            if step_pack is not None:
                kv_lo_sl_f, kv_lo_sl_b, q_hi_sl_b, kv_lo_fl_f, kv_lo_fl_b, q_hi_fl_b, far_pack = step_pack
                kv_lo_fwd = kv_lo_sl_f if is_sliding else kv_lo_fl_f
                kv_lo_bwd = kv_lo_sl_b if is_sliding else kv_lo_fl_b
                q_hi_bwd = q_hi_sl_b if is_sliding else q_hi_fl_b
                if is_sliding:
                    far_pack = None
            else:
                kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, near_win, BM, BN)
                if any(ctx.needs_input_grad[:6]):
                    kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM_b, BN_b)
                else:
                    kv_lo_bwd = q_hi_bwd = None
                far_pack = None if is_sliding else _build_far_pack(doc_start, doc_end, N, rel_ext)

            out_near = torch.empty_like(q)
            lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
            _fwd_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out_near, lse_near,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
                N, sm_scale,
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
            )

            if is_sliding or far_pack is None:
                ctx.has_far = False
                if kv_lo_bwd is not None:
                    ctx.save_for_backward(
                        q, k, v, r, P, sinks_f, out_near, lse_near, doc_start, doc_end, kv_lo_bwd, q_hi_bwd
                    )
                ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, False)
                ctx.tile = SplitBandInklingAttn.BWD_TILE
                return out_near

            far_q_idx, far_kv_idx, cu_far, max_far = far_pack
            q_far = q.index_select(0, far_q_idx)
            k_far = k.index_select(0, far_kv_idx)
            v_far = v.index_select(0, far_kv_idx)
            use_cuda_fa = q.is_cuda and (q.dtype in (torch.bfloat16, torch.float16))
            if use_cuda_fa:
                out_far, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                    q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=sm_scale
                )
                lse_far = lse_fa.transpose(0, 1)
            else:
                out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
                rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
                unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

            lse_near_sub = lse_near.index_select(0, far_q_idx)
            out_near_sub = out_near.index_select(0, far_q_idx).float()
            lse_sub = torch.logaddexp(lse_near_sub, lse_far)
            w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
            w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
            out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)

            out = out_near.clone()
            lse = lse_near.clone()
            out.index_copy_(0, far_q_idx, out_sub)
            lse.index_copy_(0, far_q_idx, lse_sub)

            ctx.has_far = True
            if kv_lo_bwd is not None:
                ctx.save_for_backward(
                    q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                    far_q_idx, far_kv_idx, cu_far, rng_state, unused,
                )
            ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_far, use_cuda_fa)
            ctx.tile = SplitBandInklingAttn.BWD_TILE
            return out

        @staticmethod
        def backward(ctx, dout):
            saved = ctx.saved_tensors
            near_win, rel_ext, r_dtype, p_dtype, s_dtype, max_far, use_cuda_fa = ctx.cfg
            if ctx.has_far:
                (
                    q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                    far_q_idx, far_kv_idx, cu_far, rng_state, unused,
                ) = saved
            else:
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd = saved

            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            sm_scale = HD ** -0.5
            BM, BN, NW, NST = ctx.tile
            NS = SplitBandInklingAttn.N_SLOTS
            LAGW = triton.next_power_of_2(BM + BN)

            do = dout.to(q.dtype).contiguous()
            delta = (do.float() * out.float()).sum(-1).contiguous()
            dsinks = -torch.exp(sinks_f - lse) * delta
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            dr = torch.empty_like(r)
            drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
            dps = dr
            common = dict(
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True,
                BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
            )
            _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr, dps, drl,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                drl.stride(0), drl.stride(1), N, sm_scale, NS, DENSE_DRL=True, **common,
            )
            _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
                q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, sm_scale, **common,
            )
            dr = torch.matmul(drl, P.to(drl.dtype))
            dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)
            del drl

            if ctx.has_far:
                q_far = q.index_select(0, far_q_idx)
                k_far = k.index_select(0, far_kv_idx)
                v_far = v.index_select(0, far_kv_idx)
                do_far = do.index_select(0, far_q_idx)
                out_tot_far = out.index_select(0, far_q_idx)
                if use_cuda_fa:
                    lse_tot_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
                    dq_far, dk_far, dv_far = torch.ops.aten._flash_attention_backward(
                        do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                        cu_far, cu_far, max_far, max_far, 0.0, True, rng_state, unused, scale=sm_scale,
                    )
                else:
                    lse_tot_far = lse.index_select(0, far_q_idx)
                    delta_tot_far = delta.index_select(0, far_q_idx)
                    dq_far, dk_far, dv_far = _far_band_ref_bwd(
                        do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale
                    )
                dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
                dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
                dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

            return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None


def inkling_split_band_attn(
    q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int, step_pack=None
):
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, step_pack
    )


# ==============================================================================
# 5. Fused SM90 4-Tap Static Causal Short Conv (`sr-54` zero-spill SM90 kernel)
# ==============================================================================
_INV_SQRT5 = 0.44721359549995793928  # 1.0 / math.sqrt(5.0)
_STATIC_SCONV_BWD_TILES = 16

if HAS_TRITON:
    @triton.jit
    def _static_sconv_fwd_kernel(
        x_ptr, w_ptr, s1_ptr, s2_ptr, s3_ptr, y_ptr,
        N, C, stride_xn, stride_yn,
        INV_SQRT5: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m_n = offs_n < N
        m_c = offs_c < C
        mask = m_n[:, None] & m_c[None, :]

        w0 = tl.load(w_ptr + 0 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)

        x0 = tl.load(x_ptr + offs_n[:, None] * stride_xn + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
        acc = x0 * (1.0 + w0[None, :])

        m1 = m_n & (offs_n >= 1)
        s1 = tl.load(s1_ptr + (offs_n - 1), mask=m1, other=0.0).to(tl.float32)
        x1 = tl.load(x_ptr + (offs_n - 1)[:, None] * stride_xn + offs_c[None, :], mask=m1[:, None] & m_c[None, :], other=0.0).to(tl.float32)
        acc += (x1 * s1[:, None]) * w1[None, :]

        m2 = m_n & (offs_n >= 2)
        s2 = tl.load(s2_ptr + (offs_n - 2), mask=m2, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + (offs_n - 2)[:, None] * stride_xn + offs_c[None, :], mask=m2[:, None] & m_c[None, :], other=0.0).to(tl.float32)
        acc += (x2 * s2[:, None]) * w2[None, :]

        m3 = m_n & (offs_n >= 3)
        s3 = tl.load(s3_ptr + (offs_n - 3), mask=m3, other=0.0).to(tl.float32)
        x3 = tl.load(x_ptr + (offs_n - 3)[:, None] * stride_xn + offs_c[None, :], mask=m3[:, None] & m_c[None, :], other=0.0).to(tl.float32)
        acc += (x3 * s3[:, None]) * w3[None, :]

        out = acc * INV_SQRT5
        tl.store(y_ptr + offs_n[:, None] * stride_yn + offs_c[None, :], out.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _static_sconv_bwd_kernel(
        gy_ptr, x_ptr, w_ptr, s1_ptr, s2_ptr, s3_ptr,
        dx_ptr, dw_part_ptr,
        N, C, stride_gyn, stride_xn, stride_dxn,
        num_tiles_n, grid_n,
        INV_SQRT5: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_c = tl.program_id(1)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m_c = offs_c < C

        w0 = tl.load(w_ptr + 0 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + 1 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        w2 = tl.load(w_ptr + 2 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)
        w3 = tl.load(w_ptr + 3 * C + offs_c, mask=m_c, other=0.0).to(tl.float32)

        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw3 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        tile_n = pid_n
        while tile_n < num_tiles_n:
            offs_n = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
            m_n = offs_n < N
            mask = m_n[:, None] & m_c[None, :]

            g0 = tl.load(gy_ptr + offs_n[:, None] * stride_gyn + offs_c[None, :], mask=mask, other=0.0).to(tl.float32) * INV_SQRT5
            x0 = tl.load(x_ptr + offs_n[:, None] * stride_xn + offs_c[None, :], mask=mask, other=0.0).to(tl.float32)
            dx = g0 * (1.0 + w0[None, :])
            dw0 += tl.sum(g0 * x0, axis=0)

            # Backward dx contributions from future positions t+1, t+2, t+3
            mf1 = m_n & ((offs_n + 1) < N)
            sf1 = tl.load(s1_ptr + offs_n, mask=mf1, other=0.0).to(tl.float32)
            gf1 = tl.load(gy_ptr + (offs_n + 1)[:, None] * stride_gyn + offs_c[None, :], mask=mf1[:, None] & m_c[None, :], other=0.0).to(tl.float32) * INV_SQRT5
            dx += (gf1 * sf1[:, None]) * w1[None, :]

            mf2 = m_n & ((offs_n + 2) < N)
            sf2 = tl.load(s2_ptr + offs_n, mask=mf2, other=0.0).to(tl.float32)
            gf2 = tl.load(gy_ptr + (offs_n + 2)[:, None] * stride_gyn + offs_c[None, :], mask=mf2[:, None] & m_c[None, :], other=0.0).to(tl.float32) * INV_SQRT5
            dx += (gf2 * sf2[:, None]) * w2[None, :]

            mf3 = m_n & ((offs_n + 3) < N)
            sf3 = tl.load(s3_ptr + offs_n, mask=mf3, other=0.0).to(tl.float32)
            gf3 = tl.load(gy_ptr + (offs_n + 3)[:, None] * stride_gyn + offs_c[None, :], mask=mf3[:, None] & m_c[None, :], other=0.0).to(tl.float32) * INV_SQRT5
            dx += (gf3 * sf3[:, None]) * w3[None, :]

            tl.store(dx_ptr + offs_n[:, None] * stride_dxn + offs_c[None, :], dx.to(dx_ptr.dtype.element_ty), mask=mask)

            # Backward dw contributions from past positions t-1, t-2, t-3
            mp1 = m_n & (offs_n >= 1)
            sp1 = tl.load(s1_ptr + (offs_n - 1), mask=mp1, other=0.0).to(tl.float32)
            xp1 = tl.load(x_ptr + (offs_n - 1)[:, None] * stride_xn + offs_c[None, :], mask=mp1[:, None] & m_c[None, :], other=0.0).to(tl.float32)
            dw1 += tl.sum((g0 * sp1[:, None]) * xp1, axis=0)

            mp2 = m_n & (offs_n >= 2)
            sp2 = tl.load(s2_ptr + (offs_n - 2), mask=mp2, other=0.0).to(tl.float32)
            xp2 = tl.load(x_ptr + (offs_n - 2)[:, None] * stride_xn + offs_c[None, :], mask=mp2[:, None] & m_c[None, :], other=0.0).to(tl.float32)
            dw2 += tl.sum((g0 * sp2[:, None]) * xp2, axis=0)

            mp3 = m_n & (offs_n >= 3)
            sp3 = tl.load(s3_ptr + (offs_n - 3), mask=mp3, other=0.0).to(tl.float32)
            xp3 = tl.load(x_ptr + (offs_n - 3)[:, None] * stride_xn + offs_c[None, :], mask=mp3[:, None] & m_c[None, :], other=0.0).to(tl.float32)
            dw3 += tl.sum((g0 * sp3[:, None]) * xp3, axis=0)

            tile_n += grid_n

        base_dw = pid_n * (4 * C)
        tl.store(dw_part_ptr + base_dw + 0 * C + offs_c, dw0, mask=m_c)
        tl.store(dw_part_ptr + base_dw + 1 * C + offs_c, dw1, mask=m_c)
        tl.store(dw_part_ptr + base_dw + 2 * C + offs_c, dw2, mask=m_c)
        tl.store(dw_part_ptr + base_dw + 3 * C + offs_c, dw3, mask=m_c)


@torch.library.custom_op("sr43_ink::static_sconv", mutates_args=())
def static_sconv_fwd(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return torch.empty_like(x)
    if use_triton_on(x) and N >= 4:
        xc = x if x.is_contiguous() else x.contiguous()
        wc = w3.squeeze(1).contiguous()
        s1 = same1 if same1.is_contiguous() else same1.contiguous()
        s2 = same2 if same2.is_contiguous() else same2.contiguous()
        s3 = same3 if same3.is_contiguous() else same3.contiguous()
        y = torch.empty_like(xc)
        BLOCK_N, BLOCK_C = 16, 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C))
        _static_sconv_fwd_kernel[grid](
            xc, wc, s1, s2, s3, y,
            N, C, xc.stride(0), y.stride(0),
            INV_SQRT5=_INV_SQRT5,
            BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            num_warps=4, num_stages=2,
        )
        return y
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


@static_sconv_fwd.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr43_ink::static_sconv_bwd", mutates_args=())
def static_sconv_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0:
        return torch.zeros_like(x), torch.zeros_like(w3)
    if use_triton_on(x) and N >= 4:
        gyc = gy if gy.is_contiguous() else gy.contiguous()
        xc = x if x.is_contiguous() else x.contiguous()
        wc = w3.squeeze(1).contiguous()
        s1 = same1 if same1.is_contiguous() else same1.contiguous()
        s2 = same2 if same2.is_contiguous() else same2.contiguous()
        s3 = same3 if same3.is_contiguous() else same3.contiguous()
        dx = torch.empty_like(xc)
        BLOCK_N, BLOCK_C = 16, 64
        num_tiles_n = triton.cdiv(N, BLOCK_N)
        grid_n = min(_STATIC_SCONV_BWD_TILES, num_tiles_n)
        dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x.device)
        _static_sconv_bwd_kernel[(grid_n, triton.cdiv(C, BLOCK_C))](
            gyc, xc, wc, s1, s2, s3, dx, dw_part,
            N, C, gyc.stride(0), xc.stride(0), dx.stride(0),
            num_tiles_n, grid_n,
            INV_SQRT5=_INV_SQRT5,
            BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            num_warps=4, num_stages=2,
        )
        dw = dw_part.sum(dim=0).unsqueeze(1).to(w3.dtype)
        return dx, dw
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float() * _INV_SQRT5
    dx = g * (1.0 + wf[0])
    dw = torch.zeros((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] += (g[lag:] * same) * wf[lag]
            dw[lag] = (g[lag:] * xf[:-lag] * same).sum(dim=0)
    return dx.to(x.dtype), dw.unsqueeze(1).to(w3.dtype)


@static_sconv_bwd.register_fake
def _(gy, x, w3, same1, same2, same3):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(w3.shape, dtype=w3.dtype, device=w3.device),
    )


def _setup_static_sconv_ctx(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _bwd_static_sconv(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = static_sconv_bwd(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


static_sconv_fwd.register_autograd(_bwd_static_sconv, setup_context=_setup_static_sconv_ctx)


def static_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return static_sconv_fwd(x, w3, same1, same2, same3)


@torch.library.custom_op("sr43_ink::unit_sconv", mutates_args=())
def unit_sconv_fwd(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    N, C = x.shape
    if N == 0:
        return torch.empty_like(x)
    if use_triton_on(x) and N >= 4:
        xc = x if x.is_contiguous() else x.contiguous()
        wc = w3.squeeze(1).contiguous()
        s1 = same1 if same1.is_contiguous() else same1.contiguous()
        s2 = same2 if same2.is_contiguous() else same2.contiguous()
        s3 = same3 if same3.is_contiguous() else same3.contiguous()
        y = torch.empty_like(xc)
        BLOCK_N, BLOCK_C = 16, 64
        grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(C, BLOCK_C))
        _static_sconv_fwd_kernel[grid](
            xc, wc, s1, s2, s3, y,
            N, C, xc.stride(0), y.stride(0),
            INV_SQRT5=1.0,
            BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            num_warps=4, num_stages=2,
        )
        return y
    xf = x.float()
    wf = w3.squeeze(1).float()
    y = xf * wf[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * wf[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * wf[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * wf[3]
    return (y + xf).to(x.dtype)


@unit_sconv_fwd.register_fake
def _(x, w3, same1, same2, same3):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


@torch.library.custom_op("sr43_ink::unit_sconv_bwd", mutates_args=())
def unit_sconv_bwd(
    gy: torch.Tensor,
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C = x.shape
    if N == 0:
        return torch.zeros_like(x), torch.zeros_like(w3)
    if use_triton_on(x) and N >= 4:
        gyc = gy if gy.is_contiguous() else gy.contiguous()
        xc = x if x.is_contiguous() else x.contiguous()
        wc = w3.squeeze(1).contiguous()
        s1 = same1 if same1.is_contiguous() else same1.contiguous()
        s2 = same2 if same2.is_contiguous() else same2.contiguous()
        s3 = same3 if same3.is_contiguous() else same3.contiguous()
        dx = torch.empty_like(xc)
        BLOCK_N, BLOCK_C = 16, 64
        num_tiles_n = triton.cdiv(N, BLOCK_N)
        grid_n = min(_STATIC_SCONV_BWD_TILES, num_tiles_n)
        dw_part = torch.empty((grid_n, 4, C), dtype=torch.float32, device=x.device)
        _static_sconv_bwd_kernel[(grid_n, triton.cdiv(C, BLOCK_C))](
            gyc, xc, wc, s1, s2, s3, dx, dw_part,
            N, C, gyc.stride(0), xc.stride(0), dx.stride(0),
            num_tiles_n, grid_n,
            INV_SQRT5=1.0,
            BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C,
            num_warps=4, num_stages=2,
        )
        dw = dw_part.sum(dim=0).unsqueeze(1).to(w3.dtype)
        return dx, dw
    xf = x.float()
    wf = w3.squeeze(1).float()
    g = gy.float()
    dx = g * (1.0 + wf[0])
    dw = torch.zeros((4, C), dtype=torch.float32, device=x.device)
    dw[0] = (g * xf).sum(dim=0)
    for lag, same in ((1, same1), (2, same2), (3, same3)):
        if N > lag:
            dx[:-lag] += (g[lag:] * same) * wf[lag]
            dw[lag] = (g[lag:] * xf[:-lag] * same).sum(dim=0)
    return dx.to(x.dtype), dw.unsqueeze(1).to(w3.dtype)


@unit_sconv_bwd.register_fake
def _(gy, x, w3, same1, same2, same3):
    return (
        torch.empty(x.shape, dtype=x.dtype, device=x.device),
        torch.empty(w3.shape, dtype=w3.dtype, device=w3.device),
    )


def _setup_unit_sconv_ctx(ctx, inputs, output):
    x, w3, same1, same2, same3 = inputs
    ctx.save_for_backward(x, w3, same1, same2, same3)


def _bwd_unit_sconv(ctx, gy):
    x, w3, same1, same2, same3 = ctx.saved_tensors
    dx, dw = unit_sconv_bwd(gy, x, w3, same1, same2, same3)
    return dx, dw, None, None, None


unit_sconv_fwd.register_autograd(_bwd_unit_sconv, setup_context=_setup_unit_sconv_ctx)


def unit_sconv(
    x: torch.Tensor,
    w3: torch.Tensor,
    same1: torch.Tensor,
    same2: torch.Tensor,
    same3: torch.Tensor,
) -> torch.Tensor:
    return unit_sconv_fwd(x, w3, same1, same2, same3)


# ==============================================================================
# 6. Exact Near-64 + DCT-II Mid-Band FA3 + Far-Field FA3 (`sr-72/d-inkling-fourier`)
# ==============================================================================
_FA3_IFACE = None
_DCT_BASIS_CACHE = {}
_FOURIER_IDX_CACHE = {}
_FOURIER_IDX_OWNER = (None, None, -1, -1)


def _fa3_iface():
    global _FA3_IFACE
    if _FA3_IFACE is None:
        _FA3_IFACE = False
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from kernels import get_kernel
            try:
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            except Exception:
                if "HF_HOME" not in os.environ:
                    for cand in (
                        "<root>/cache/huggingface",
                        "/root/.cache/huggingface",
                        "/tmp/huggingface",
                    ):
                        if os.path.isdir(cand):
                            os.environ["HF_HOME"] = cand
                            break
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            _FA3_IFACE = mod.flash_attn_interface
        except Exception:
            _FA3_IFACE = False
    return _FA3_IFACE or None


def _dct_basis(L: int, F_modes: int, device: torch.device):
    key = (int(L), int(F_modes), str(device))
    cached = _DCT_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    w = np.pi * np.arange(F_modes, dtype=np.float64) / float(L)
    B = np.cos(np.outer(np.arange(L, dtype=np.float64) + 0.5, w))
    Bp = np.linalg.pinv(B)
    res = (
        torch.tensor(B, dtype=torch.float32, device=device),
        torch.tensor(Bp, dtype=torch.float32, device=device),
        torch.tensor(w, dtype=torch.float64, device=device),
    )
    _DCT_BASIS_CACHE[key] = res
    return res


def projected_rel_proj(
    P: torch.Tensor,
    rel_ext: int,
    window: int,
    is_sliding: bool,
    near: int = 64,
    nfreq: int = 32,
) -> torch.Tensor:
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near_i = min(int(near), span)
    L = span - near_i
    if L <= 0:
        return P
    B, Bp, _ = _dct_basis(L, min(int(nfreq), L), P.device)
    Pm = B @ (Bp @ P[near_i:near_i + L].float())
    return torch.cat([P[:near_i].float(), Pm, P[near_i + L:].float()], dim=0).to(P.dtype)


def _angles_fp64(pos: torch.Tensor, w: torch.Tensor, offset: float):
    th = torch.remainder((pos.double() + float(offset))[:, None] * w[None, :], 2.0 * math.pi)
    return torch.cos(th).float(), torch.sin(th).float()


def _ensure_fourier_owner(doc_start: torch.Tensor, doc_end: torch.Tensor):
    global _FOURIER_IDX_OWNER
    vs, ve = doc_start._version, doc_end._version
    if not (
        _FOURIER_IDX_OWNER[0] is doc_start
        and _FOURIER_IDX_OWNER[1] is doc_end
        and _FOURIER_IDX_OWNER[2] == vs
        and _FOURIER_IDX_OWNER[3] == ve
    ):
        _FOURIER_IDX_CACHE.clear()
        _FOURIER_IDX_OWNER = (doc_start, doc_end, vs, ve)


def _shifted_index_cached(doc_start: torch.Tensor, doc_end: torch.Tensor, shift: int):
    _ensure_fourier_owner(doc_start, doc_end)
    key = ("shift", int(shift))
    if key in _FOURIER_IDX_CACHE:
        return _FOURIER_IDX_CACHE[key]
    cu = torch.unique(torch.cat([doc_start, doc_end]))
    s, e = cu[:-1].long(), cu[1:].long()
    lens = (e - s - int(shift)).clamp(min=0)
    cu_f = F.pad(torch.cumsum(lens, dim=0), (1, 0)).to(torch.int32)
    tot = int(cu_f[-1].item())
    mx = int(lens.max().item()) if lens.numel() > 0 else 0
    if tot == 0:
        _FOURIER_IDX_CACHE[key] = None
        return None
    pos = torch.arange(tot, device=doc_start.device, dtype=torch.long) - torch.repeat_interleave(
        cu_f[:-1].long(), lens, output_size=tot
    )
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    res = (idx_k + int(shift), idx_k, cu_f, mx)
    _FOURIER_IDX_CACHE[key] = res
    return res


def _bounds_cached(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, win: int, BM: int, BN: int):
    _ensure_fourier_owner(doc_start, doc_end)
    key = ("bounds", int(N), int(win), int(BM), int(BN))
    cached = _FOURIER_IDX_CACHE.get(key)
    if cached is not None:
        return cached
    res = _block_bounds(doc_start, doc_end, N, True, win, BM, BN)
    _FOURIER_IDX_CACHE[key] = res
    return res


def _fa_varlen_fwd_torch(qf, kf, vf, cu_f, win_left: int, scale: float):
    T, H, HD = qf.shape
    rep = H // kf.shape[1]
    out = torch.empty((T, H, HD), dtype=torch.float32, device=qf.device)
    lse = torch.empty((H, T), dtype=torch.float32, device=qf.device)
    bounds = cu_f.tolist()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        qs = qf[a:b].float()
        ks = kf[a:b].float().repeat_interleave(rep, dim=1)
        vs = vf[a:b].float().repeat_interleave(rep, dim=1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        idx = torch.arange(b - a, device=qf.device)
        lag = idx[:, None] - idx[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        sc = sc.masked_fill(bad.unsqueeze(0), float("-inf"))
        lse[:, a:b] = torch.logsumexp(sc, dim=-1)
        p = torch.exp(sc - lse[:, a:b, None])
        out[a:b] = torch.einsum("hqk,khd->qhd", p, vs)
    return out.to(qf.dtype), lse


def _fa_varlen_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, win_left: int, scale: float):
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    dq = torch.zeros((T, H, HD), dtype=torch.float32, device=qf.device)
    dk = torch.zeros((T, KV, HD), dtype=torch.float32, device=qf.device)
    dv = torch.zeros((T, KV, HD), dtype=torch.float32, device=qf.device)
    bounds = cu_f.tolist()
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        qs = qf[a:b].float()
        dos = do_f[a:b].float()
        ks = kf[a:b].float().repeat_interleave(rep, dim=1)
        vs = vf[a:b].float().repeat_interleave(rep, dim=1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        idx = torch.arange(b - a, device=qf.device)
        lag = idx[:, None] - idx[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        p = torch.exp(sc.masked_fill(bad.unsqueeze(0), float("-inf")) - lse_f[:, a:b, None])
        delta = (dos * out_f[a:b].float()).sum(dim=-1).transpose(0, 1)
        dp = torch.einsum("qhd,khd->hqk", dos, vs)
        ds = p * (dp - delta[..., None]) * scale
        dq[a:b] = torch.einsum("hqk,khd->qhd", ds, ks)
        dk[a:b] = torch.einsum("hqk,qhd->khd", ds, qs).view(b - a, KV, rep, HD).sum(dim=2)
        dv[a:b] = torch.einsum("hqk,qhd->khd", p, dos).view(b - a, KV, rep, HD).sum(dim=2)
    return dq.to(qf.dtype), dk.to(kf.dtype), dv.to(vf.dtype)


def _fa_varlen_fwd(qf, kf, vf, cu_f, mx: int, win_left: int, scale: float):
    ok = qf.is_cuda and qf.dtype in (torch.bfloat16, torch.float16) and qf.shape[-1] in (64, 96, 128, 192, 256)
    fa = _fa3_iface() if ok else None
    if fa is not None:
        o, lse = fa._flash_attn_forward(
            qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
            None, None, None, None, None, None, None, None, None, scale,
            causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
            num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        return o, lse, True
    o, lse = _fa_varlen_fwd_torch(qf, kf, vf, cu_f, win_left, scale)
    return o, lse, False


def _fa_varlen_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx: int, win_left: int, scale: float, used_fa3: bool):
    if used_fa3:
        fa = _fa3_iface()
        dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
        fa._flash_attn_backward(
            do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
            dq, dk, dv, scale, True, win_left, 0, 0.0, False, 0,
        )
        return dq, dk, dv
    return _fa_varlen_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, win_left, scale)


if HAS_TRITON:
    class _NearMidFarFourierAttn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q,
            k,
            v,
            q_e,
            k_e,
            r,
            P_near,
            sinks,
            doc_start,
            doc_end,
            nb_win: int,
            near: int,
            mid,
            far,
        ):
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            r = r.to(q.dtype).contiguous()
            Pn = P_near.float().contiguous()
            sinks_f = sinks.float().contiguous()
            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            scale = HD ** -0.5

            BM, BN, NW, NST = SplitBandInklingAttn.FWD_TILE
            BM_b, BN_b = SplitBandInklingAttn.BWD_TILE[:2]
            kv_lo_fwd, _ = _bounds_cached(doc_start, doc_end, N, nb_win, BM, BN)
            if any(ctx.needs_input_grad[:8]):
                kv_lo_bwd, q_hi_bwd = _bounds_cached(doc_start, doc_end, N, nb_win, BM_b, BN_b)
            else:
                kv_lo_bwd = q_hi_bwd = None

            out_near = torch.empty_like(q)
            lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
            _fwd_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, Pn, sinks_f, doc_start, kv_lo_fwd, out_near, lse,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
                N, scale,
                GQA=H // KV, HD=HD, DR=DR, REL=near, WINDOW=nb_win, IS_SLIDING=True,
                BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
            )

            o32 = out_near.float()
            saved = []
            for part, aug in ((mid, True), (far, False)):
                if part is None:
                    continue
                idx_q, idx_k, cu, mx, win = part
                qa, ka, va = q[idx_q], k[idx_k], v[idx_k]
                if aug:
                    E = q_e.shape[-1]
                    qa = torch.cat([qa, q_e.to(q.dtype)], dim=-1).contiguous()
                    ka = torch.cat([ka, k_e.to(k.dtype)], dim=-1).contiguous()
                    va = F.pad(va, (0, E)).contiguous()
                o_p, lse_p, used_fa3 = _fa_varlen_fwd(qa, ka, va, cu, mx, win, scale)
                lse_b = lse[idx_q]
                lse_p_t = lse_p.transpose(0, 1)
                lse_t = torch.logaddexp(lse_b, lse_p_t)
                o32[idx_q] = (
                    o32[idx_q] * torch.exp(lse_b - lse_t).unsqueeze(-1)
                    + o_p[..., :HD].float() * torch.exp(lse_p_t - lse_t).unsqueeze(-1)
                )
                lse[idx_q] = lse_t
                saved.append((qa, ka, va, cu, mx, win, idx_q, idx_k, used_fa3))

            out = o32.to(q.dtype)
            ctx.parts = [(s[3], s[4], s[5], s[8]) for s in saved]
            ctx.cfg = (
                nb_win, near, scale,
                q_e.dtype if q_e is not None else None,
                r.dtype, P_near.dtype, sinks.dtype,
            )
            ctx.tile = SplitBandInklingAttn.BWD_TILE
            if kv_lo_bwd is not None:
                flat = [t for s in saved for t in (s[0], s[1], s[2], s[6], s[7])]
                ctx.save_for_backward(
                    q, k, v, r, Pn, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd, *flat
                )
            return out

        @staticmethod
        def backward(ctx, dout):
            q, k, v, r, Pn, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd, *flat = ctx.saved_tensors
            nb_win, near, scale, qe_dtype, r_dtype, p_dtype, s_dtype = ctx.cfg
            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            BM, BN, NW, NST = ctx.tile
            NS = SplitBandInklingAttn.N_SLOTS
            LAGW = triton.next_power_of_2(BM + BN)

            do = dout.to(q.dtype).contiguous()
            delta = (do.float() * out.float()).sum(dim=-1).contiguous()
            dsinks = -torch.exp(sinks_f - lse) * delta
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            dr = torch.empty_like(r)
            drl = torch.zeros((N, H, near), dtype=r.dtype, device=q.device)
            common = dict(
                GQA=H // KV, HD=HD, DR=DR, REL=near, WINDOW=nb_win, IS_SLIDING=True,
                BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
            )
            _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, Pn, do, lse, delta, doc_start, kv_lo_bwd, dq, dr, dr, drl,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                drl.stride(0), drl.stride(1), N, scale, NS, DENSE_DRL=True, **common,
            )
            _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
                q, k, v, r, Pn, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, scale, **common,
            )
            dr = torch.matmul(drl, Pn.to(drl.dtype))
            dPn = torch.matmul(drl.reshape(-1, near).t(), r.reshape(-1, DR)).float()
            del drl

            dq_f, dk_f, dv_f = dq.float(), dk.float(), dv.float()
            dq_e = dk_e = None
            for i, (cu, mx, win, used_fa3) in enumerate(ctx.parts):
                qa, ka, va, idx_q, idx_k = flat[5 * i:5 * i + 5]
                E = qa.shape[-1] - HD
                do_p = do[idx_q]
                o_p = out[idx_q]
                if E > 0:
                    do_p = F.pad(do_p, (0, E)).contiguous()
                    o_p = F.pad(o_p, (0, E)).contiguous()
                lse_p = lse[idx_q].transpose(0, 1).contiguous()
                dqa, dka, dva = _fa_varlen_bwd(do_p, qa, ka, va, o_p, lse_p, cu, mx, win, scale, used_fa3)
                dq_f.index_add_(0, idx_q, dqa[..., :HD].float())
                dk_f.index_add_(0, idx_k, dka[..., :HD].float())
                dv_f.index_add_(0, idx_k, dva[..., :HD].float())
                if E > 0:
                    dq_e = dqa[..., HD:].to(qe_dtype)
                    dk_e = dka[..., HD:].to(qe_dtype)

            return (
                dq_f.to(q.dtype), dk_f.to(k.dtype), dv_f.to(v.dtype),
                dq_e, dk_e, dr.to(r_dtype), dPn.to(p_dtype), dsinks.to(s_dtype),
                None, None, None, None, None, None,
            )


def inkling_fourier_attn(
    q,
    k,
    v,
    rel_states,
    rel_proj_w,
    sinks,
    doc_start,
    doc_end,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    near: int = 64,
    nfreq: int = 32,
):
    span = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    near_i = min(int(near), span)
    nb_win = min(int(window), near_i) if is_sliding else near_i
    N, H, HD = q.shape
    mid = far = q_e = k_e = None
    L = span - near_i
    if L > 0:
        res_m = _shifted_index_cached(doc_start, doc_end, near_i)
        if res_m is not None:
            mid = (*res_m, L - 1)
    if mid is not None:
        idx_q, idx_k = mid[0], mid[1]
        F_modes = min(int(nfreq), L)
        _, Bp, w = _dct_basis(L, F_modes, q.device)
        C = Bp @ rel_proj_w[near_i:near_i + L].float()
        a = F.linear(rel_states[idx_q].float(), C) * (HD ** 0.5)
        cq, sq = _angles_fp64(idx_q - near_i, w, 0.5)
        ck, sk = _angles_fp64(idx_k, w, 0.0)
        q_e = torch.cat([a * cq[:, None, :], a * sq[:, None, :]], dim=-1)
        k_e = torch.cat([ck, sk], dim=-1)[:, None, :].expand(-1, k.shape[1], -1)
        if q.dtype != torch.float32:
            q_e = q_e.to(q.dtype)
            k_e = k_e.to(k.dtype)
    if (not is_sliding) or (int(window) > int(rel_ext)):
        res_f = _shifted_index_cached(doc_start, doc_end, int(rel_ext))
        if res_f is not None:
            far = (*res_f, -1 if not is_sliding else int(window) - int(rel_ext) - 1)
    return _NearMidFarFourierAttn.apply(
        q, k, v, q_e, k_e, rel_states, rel_proj_w[:near_i], sinks,
        doc_start, doc_end, nb_win, near_i, mid, far,
    )


