"""Fused Block Attention Residual (Inkling 2 `Inkling2LoopBlockAttentionResidual`) for CUDA via Triton.

Drop-in replacement for `model._block_attn_res_impl(normed_blocks, partial, query, eps)`:

    import inkling_attnres, model as M
    M._BLOCK_AR = inkling_attnres.block_attn_res        # before building / compiling the trainer

Semantics (identical to the reference, FP32 math):
    states = [*normed_blocks, rms_norm(partial)]                       # K = len(normed_blocks) + 1
    s[n, q, k] = <states[k][n], query[q]> * D**-0.5
    out[q][n]  = sum_k softmax_k(s[n, q, :]) * states[k][n]            # FP32
Query of shape [D] returns one [N, D] FP32 tensor; query [Q, 1, D] returns a Q-tuple of [N, D] FP32 tensors.

Forward reads each state twice (scores, then the weighted sum) and saves only the partial's rstd [N] and the
depth probabilities [N, Q, K]; the eager reference materializes several FP32 [N, D] copies per state and saves
them for backward. Backward reads the states and the output grads twice and writes one grad per state; the query
grad is reduced from per-program partial sums (deterministic, no atomics).
"""
import torch

import triton
import triton.language as tl


@triton.jit
def _col(m, cols, j):
    """Column j of a [BLOCK_N, W] tile as [BLOCK_N]."""
    return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)


@triton.jit
def _pick(T, k):
    """T[k] for a runtime k over a tuple of same-dtype block bases (a scalar select; keeps the depth loop rolled)."""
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
    # Score / probability tiles are [BLOCK_N, W] with column q * KP + k (state k = NB is the normed partial).
    pid = tl.program_id(0)
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rbase = rows.to(tl.int64) * D
    cw = tl.arange(0, W)

    # Pass A: sum of squares and raw <partial, q>, then <state_k, q> for every completed block.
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

    # Pass B: probability-weighted sum over depth (up to 3 queries share each state load).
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
    # Each program walks TILES row tiles and accumulates its query-grad partial sums in its own dQpart row.
    pid = tl.program_id(0)
    cw = tl.arange(0, W)
    kcol = cw % KP
    for tile in range(TILES):
        rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D

        r = tl.load(Rstd + rows, mask=rmask, other=0.0)
        pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

        # Pass A: dprob = <g_q, state_k>; sp = raw <q, normed partial> (for the RMSNorm backward).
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
        # mean(d_pnorm * pnorm) = sum_q (p_qK <g_q, pnorm> + ds_qK <q_q, pnorm> * scale) / D
        c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

        # Pass B: state grads sum_q (p_qk g_q + ds_qk q_q * scale); partial grad via RMSNorm backward; query grads.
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
            # normed partial (state NB)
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
            # completed blocks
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
            dqptr = dQpart + pid * NQ * D + cols
            dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
            tl.store(dqptr, dq0, mask=cmask)
            if NQ > 1:
                dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr + D, dq1, mask=cmask)
                tl.store(dqptr + 2 * D, dq2, mask=cmask)


# (BLOCK_N, BLOCK_D, num_warps) per kernel; small row tiles keep registers low (no spills on sm_90 up to 8 blocks
# and 3 queries, checked with offline_compile.py). The backward walks BWD_TILES row tiles per program.
FWD_CFG = (8, 64, 4)
BWD_CFG = (8, 64, 4)
BWD_TILES = 16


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
        bn, bd, nw = FWD_CFG
        scale = D ** -0.5
        _ar_fwd_kernel[(triton.cdiv(N, bn),)](
            blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
            D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
        )
        if not torch.is_inference_mode_enabled():
            ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
            ctx.meta = (nq, kp, w, N, D, scale, query.shape)
        return out

    @staticmethod
    def backward(ctx, gout):
        qw, partial, rstd, probs, *blocks = ctx.saved_tensors
        nq, kp, w, N, D, scale, qshape = ctx.meta
        g = gout.contiguous()
        bn, bd, nw = BWD_CFG
        grid = triton.cdiv(N, bn * BWD_TILES)
        d_blocks = tuple(torch.empty_like(b) for b in blocks)
        d_partial = torch.empty_like(partial)
        dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
        _ar_bwd_kernel[(grid,)](
            tuple(blocks) or (partial,), partial, qw, g, rstd, probs, d_blocks or (d_partial,), d_partial, dq_part,
            N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, TILES=BWD_TILES, num_warps=nw,
        )
        dq = (dq_part.sum(0) * scale).reshape(qshape)
        return (dq, d_partial, None, *d_blocks)


def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    """Fused `_block_attn_res_impl`: same arguments, same FP32 outputs ([N, D], or a Q-tuple for query [Q, 1, D])."""
    if (not partial.is_cuda) or (partial.shape[-1] % FWD_CFG[1] != 0) or len({b.dtype for b in normed_blocks}) > 1:
        return block_attn_res_ref(normed_blocks, partial, query, eps)
    if not torch.is_grad_enabled():
        nq = 1 if query.ndim == 1 else query.shape[0]
        D = partial.shape[-1]
        N = partial.numel() // D
        partial_c = partial.contiguous()
        blocks_c = tuple(b.contiguous() for b in blocks) if (blocks := normed_blocks) else ()
        qw = query.reshape(nq, D).contiguous()
        nb = len(blocks_c)
        kp = max(2, triton.next_power_of_2(nb + 1))
        w = triton.next_power_of_2(nq * kp)
        out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
        rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
        probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
        bn, bd, nw = FWD_CFG
        _ar_fwd_kernel[(triton.cdiv(N, bn),)](
            blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, D ** -0.5,
            D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
        )
        return out.squeeze(0) if query.ndim == 1 else out.unbind(0)
    out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
    if query.ndim == 1:
        return out.squeeze(0)
    return out.unbind(0)


def block_attn_res_ref(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float):
    """Verbatim copy of `/opt/start/arch/inkling_2_mini/model.py::_block_attn_res_impl` (equivalence reference)."""
    import torch.nn.functional as F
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
