"""sr-72 group D: Inkling attention with the relative lag bias computed inside the kernel.

Drop-in for inkling_2_mini/model.py `_InklingTritonAttn.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start,
doc_end, is_sliding, window, rel_ext)`. The reference kernel materializes `rel_logits = rel_states @ rel_proj_w.T` as a
dense [N, H, rel_ext] tensor (bf16 forward, recomputed in backward, plus an fp32 [N, H, rel_ext] gradient). Here each
tile computes its bias from the [BM, d_rel] rel states and the [d_rel, BM+BN] slice of rel_proj covering the tile's
lags (one small tl.dot), then picks bias[m, n] = T[m, (m - m0) - (n - n0) + BN - 1] with tl.gather. Backward
recovers dT from ds with the inverse gather, accumulates d_rel_states in registers and d_rel_proj through a
slot-striped fp32 buffer (atomic adds into `n_slots` copies, summed at the end).

Loop bounds per block are precomputed on the host (also lets the kernels run under TRITON_INTERPRET=1).
"""
import os
import torch
import triton
import triton.language as tl


@triton.jit
def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               LAGW: tl.constexpr):
    # lag of (row mi, col ni) = m0 - n0 + mi - ni = base + (mi - ni + BN - 1)
    base = m0 - n0 - (BN - 1)
    lag = base + tl.arange(0, LAGW)
    pm = (lag >= 0) & (lag < REL)
    offs_c = tl.arange(0, DR)
    pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)   # [DR, LAGW]
    t = tl.dot(r, pseg.to(r.dtype))                                                            # [BM, LAGW] fp32
    idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)                    # [BM, BN]
    return tl.gather(t, idx, axis=1), pseg, pm


@triton.jit
def _fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE, RL,
                sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
                GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                MAT: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    mask_m = offs_m < N
    ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
    q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :],
                mask=mask_m[:, None], other=0.0)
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
            if MAT:
                bias = tl.load(RL + offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1),
                               mask=valid & (dist < REL), other=0.0).to(tl.float32)
            else:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
            qk = qk + tl.where(dist < REL, bias, 0.0)
        qk = tl.where(valid, qk, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_ij)
        p = tl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
    tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype),
             mask=mask_m[:, None])
    tl.store(LSE + offs_m.to(tl.int64) * ssn + pid_h, m_i + tl.log(l_i), mask=mask_m)


@triton.jit
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, RL, DRL,
                   sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                   MAT: tl.constexpr, DENSE_DRL: tl.constexpr = False):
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
    # inverse gather: dT[mi, j] = ds[mi, mi + BN - 1 - j] when that column exists
    inv = tl.arange(0, BM)[:, None] + (BN - 1) - tl.arange(0, LAGW)[None, :]                 # [BM, LAGW]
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
        # one branch only: values bound in an `if` cannot be used in a later `if` (SSA dominance on real CUDA)
        if n0 + BN > m0 - REL + 1:
            if MAT:   # bias read from / its gradient written to dense [N, H, REL] tensors (each (row, lag) once)
                rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1)
                in_rel = valid & (dist < REL)
                qk = qk + tl.load(RL + rl_off, mask=in_rel, other=0.0).to(tl.float32)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=in_rel)
            else:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                if DENSE_DRL:   # "hyb": in-tile bias, but d_rel_logits stored densely (no gather back, no atomics)
                    rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1)
                    tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=valid & (dist < REL))
                else:
                    dsb = tl.where(dist < REL, ds, 0.0)
                    dt = tl.where(inv_ok & pm[None, :], tl.gather(dsb, inv_c, axis=1), 0.0)            # [BM, LAGW]
                    dtc = dt.to(r.dtype)                                                             # bf16 like ds -> dq
                    dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))                                    # [BM, DR]
                    dpseg = tl.dot(tl.trans(r), dtc)                                                 # [DR, LAGW] fp32
                    lag = m0 - n0 - (BN - 1) + tl.arange(0, LAGW)
                    tl.atomic_add(DPS + slot * (REL * DR) + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
        else:
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
    tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
             mask=mask_m[:, None])
    tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
             mask=mask_m[:, None])


@triton.jit
def _bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV, RL,
                    sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                    MAT: tl.constexpr):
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
        for g in range(0, GQA):   # rolled: static unrolling spills on sm_90 (sr-59)
            h = pid_kv * GQA + g
            q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if band:
                if MAT:
                    bias = tl.load(RL + offs_m[:, None].to(tl.int64) * sln + h * slh + tl.minimum(tl.maximum(dist, 0), REL - 1),
                                   mask=valid & (dist < REL), other=0.0).to(tl.float32)
                else:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None],
                                other=0.0)
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
             mask=mask_n[:, None])
    tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


# Bounds cache (from sr-58, d5f9820d): the model passes the same doc_start/doc_end tensors to every layer of a step,
# so the block bounds and the far-field index (two host syncs) are computed once per step. Keyed by tensor identity and
# _version; the strong references held here keep a freed address from ever matching a new tensor.
_BOUNDS_CACHE = {}
_BOUNDS_OWNER = (None, None, -1, -1)


def _ensure_bounds_owner(doc_start, doc_end):
    global _BOUNDS_OWNER
    ver_s = -1 if doc_start.is_inference() else doc_start._version
    ver_e = -1 if doc_end.is_inference() else doc_end._version
    if not (_BOUNDS_OWNER[0] is doc_start and _BOUNDS_OWNER[1] is doc_end
            and _BOUNDS_OWNER[2] == ver_s and _BOUNDS_OWNER[3] == ver_e):
        _BOUNDS_CACHE.clear()
        _BOUNDS_OWNER = (doc_start, doc_end, ver_s, ver_e)


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    """kv_lo[q block] (first kv token, floored to BN) and q_hi[kv block] (one past the last query token)."""
    _ensure_bounds_owner(doc_start, doc_end)
    key = (int(N), bool(is_sliding), int(window), int(BM), int(BN))
    cached = _BOUNDS_CACHE.get(key)
    if cached is not None:
        return cached
    nb_m, nb_n = triton.cdiv(N, BM), triton.cdiv(N, BN)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = doc_start.long()
    if is_sliding:
        lo_tok = torch.maximum(lo_tok, idx - (window - 1))
    lo_tok = torch.nn.functional.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = torch.nn.functional.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    _BOUNDS_CACHE[key] = (kv_lo, q_hi)
    return kv_lo, q_hi


def _rel_logits(r, P):
    """BIAS_MODE 'mat': dense [N, H, REL] bias in the input dtype (what the reference kernel materializes)."""
    return torch.nn.functional.linear(r, P.to(r.dtype)).contiguous()


def _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    rl = _rel_logits(r, P) if mat else r
    _fwd_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)
    return out, lse


def _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat):
    """Gradients of the band part given the softmax statistics of the whole row (lse, delta = rowsum(do * out))."""
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    NS = InklingAttnFused.N_SLOTS
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dr = torch.empty_like(r)
    dense = mat or InklingAttnFused.BIAS_MODE == "hyb"
    if mat:
        rl = _rel_logits(r, P)
        drl = torch.zeros_like(rl)            # (row, lag) pairs never visited (before the doc start) stay 0
        dps = dr
    elif dense:                               # hyb: bias in the tile, its gradient dense
        rl = drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
        dps = dr
    else:
        rl = drl = r
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
    common = dict(GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                  LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)
    _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, rl, drl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=dense and not mat, **common)
    if dense and not mat:
        rl = r
    _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, **common)
    if dense:
        del rl
        dr = torch.matmul(drl, P.to(drl.dtype))                                    # [N, H, DR]
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()   # [REL, DR]
        return dq, dk, dv, dr, dP
    return dq, dk, dv, dr, dps.sum(0)


# ------------------------------------------------------------------ far field: lags >= rel_ext have no bias and no sink
# so they are plain causal attention between q[s + REL : e] and k/v[s : e - REL] of every doc. Built-in PyTorch
# C++ FlashAttention (`torch.ops.aten._flash_attention_forward` / `_backward`) computes that part with zero external
# package or cache dependencies; its (out, lse) merge with the band's by log-sum-exp, and both backwards take the
# merged out and lse, so each returns its exact share of the gradient.

def _has_aten_fa() -> bool:
    return hasattr(torch.ops.aten, "_flash_attention_forward") and hasattr(
        torch.ops.aten, "_flash_attention_backward"
    )


def _far_index(doc_start, doc_end, rel_ext):
    """Token indices of the shifted far-field problem: q rows idx_k + REL attend causally to k rows idx_k."""
    _ensure_bounds_owner(doc_start, doc_end)
    key = ("far", int(rel_ext))
    if key in _BOUNDS_CACHE:
        return _BOUNDS_CACHE[key]
    cu = torch.unique(torch.cat([doc_start, doc_end]))
    s, e = cu[:-1].long(), cu[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    cu_f = torch.nn.functional.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32)
    tot, mx = cu_f[-1].item(), lens.max().item() if lens.numel() else 0
    if tot == 0:
        _BOUNDS_CACHE[key] = None
        return None
    pos = torch.arange(tot, device=doc_start.device) - torch.repeat_interleave(cu_f[:-1].long(), lens, output_size=tot)
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    _BOUNDS_CACHE[key] = res = (idx_k + rel_ext, idx_k, cu_f, int(mx))
    return res


def _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left):
    """Exact reference of the far part (fp32, dense per doc): out [T, H, HD], lse [H, T]."""
    T, H, HD = qf.shape
    rep = H // kf.shape[1]
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs = qf[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * HD ** -0.5
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        sc = sc.masked_fill(bad, float("-inf"))
        lse[:, a:b] = torch.logsumexp(sc, -1)
        out[a:b] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
    return out.to(qf.dtype), lse


def _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left):
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    dq = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    dk = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    dv = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    scale = HD ** -0.5
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        qs, dos = qf[a:b].float(), do_f[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        p = torch.exp(sc.masked_fill(bad, float("-inf")) - lse_f[:, a:b, None])
        delta = (dos * out_f[a:b].float()).sum(-1).transpose(0, 1)          # [H, q]
        dp = torch.einsum("qhd,khd->hqk", dos, vs)
        ds = p * (dp - delta[..., None]) * scale
        dq[a:b] = torch.einsum("hqk,khd->qhd", ds, ks)
        dk[a:b] = torch.einsum("hqk,qhd->khd", ds, qs).view(b - a, KV, rep, HD).sum(2)
        dv[a:b] = torch.einsum("hqk,qhd->khd", p, dos).view(b - a, KV, rep, HD).sum(2)
    return dq, dk, dv


_ATEN_FAR_SPEC: dict = {}


@torch.inference_mode(False)
def _probe_aten_far(device: torch.device, H: int, KV: int, HD: int):
    """Verify `aten::_flash_attention_{forward,backward}` once per `(device, H, KV, HD)` and detect LSE layout."""
    if os.environ.get("TRITON_INTERPRET") == "1" or device.type != "cuda" or not _has_aten_fa():
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), int(H), int(KV), int(HD))
    if key in _ATEN_FAR_SPEC:
        return _ATEN_FAR_SPEC[key]
    try:
        T_p = 64 if H != 64 else 96
        g = torch.Generator(device=device).manual_seed(20261202)
        qp = torch.randn((T_p, H, HD), device=device, dtype=torch.bfloat16, generator=g)
        kp = torch.randn((T_p, KV, HD), device=device, dtype=torch.bfloat16, generator=g)
        vp = torch.randn((T_p, KV, HD), device=device, dtype=torch.bfloat16, generator=g)
        on = torch.randn((T_p, H, HD), device=device, dtype=torch.bfloat16, generator=g)
        ln = torch.randn((T_p, H), device=device, dtype=torch.float32, generator=g) + 2.0
        do = torch.randn((T_p, H, HD), device=device, dtype=torch.bfloat16, generator=g)
        cu_p = torch.tensor([0, 29, T_p], device=device, dtype=torch.int32)
        mx_p = int(T_p - 29)
        sc = float(HD) ** -0.5

        o_ref, lse_ref = _far_fwd_torch(qp, kp, vp, cu_p, mx_p, -1)
        lt_ref = torch.logaddexp(ln, lse_ref.t())
        om_ref = (
            on.float() * torch.exp(ln - lt_ref)[..., None]
            + o_ref.float() * torch.exp(lse_ref.t() - lt_ref)[..., None]
        ).to(qp.dtype)
        dq_r, dk_r, dv_r = _far_bwd_torch(do, qp, kp, vp, om_ref, lt_ref.t().contiguous(), cu_p, mx_p, -1)

        o_a, lse_a, rng_a, unused_a, _ = torch.ops.aten._flash_attention_forward(
            qp, kp, vp, cu_p, cu_p, mx_p, mx_p, 0.0, True, False, scale=sc,
        )
        if lse_a.shape == (H, T_p):
            lse_hm = True
            lse_nh = lse_a.transpose(0, 1).float()
        elif lse_a.shape == (T_p, H):
            lse_hm = False
            lse_nh = lse_a.float()
        else:
            _ATEN_FAR_SPEC[key] = None
            return None
        lt_a = torch.logaddexp(ln, lse_nh)
        om_a = (
            on.float() * torch.exp(ln - lt_a)[..., None]
            + o_a.float() * torch.exp(lse_nh - lt_a)[..., None]
        ).to(qp.dtype)
        lse_bwd = lt_a.transpose(0, 1).contiguous() if lse_hm else lt_a.contiguous()
        dq_a, dk_a, dv_a = torch.ops.aten._flash_attention_backward(
            do, qp, kp, vp, om_a, lse_bwd, cu_p, cu_p, mx_p, mx_p,
            0.0, True, rng_a, unused_a, scale=sc,
        )
        err = max(
            float((om_a.float() - om_ref.float()).abs().max().item()),
            float((dq_a.float() - dq_r.float()).abs().max().item()),
            float((dk_a.float() - dk_r.float()).abs().max().item()),
            float((dv_a.float() - dv_r.float()).abs().max().item()),
        )
        spec = (lse_hm,) if err < 5e-2 else None
    except Exception:
        spec = None
    _ATEN_FAR_SPEC[key] = spec
    return spec


def _far_backend(qf, kf=None):
    if InklingAttnFused.FAR_BACKEND == "torch":
        return None
    kv_h = int(kf.shape[1]) if kf is not None else int(qf.shape[1])
    ok = (
        qf.is_cuda
        and qf.dtype in (torch.bfloat16, torch.float16)
        and qf.shape[-1] in (64, 96, 128, 192, 256)
        and _has_aten_fa()
    )
    spec = _probe_aten_far(qf.device, int(qf.shape[1]), kv_h, int(qf.shape[-1])) if ok else None
    if spec is None and InklingAttnFused.FAR_BACKEND == "aten":
        raise RuntimeError("FAR_BACKEND='aten' but aten._flash_attention_forward failed verification")
    return spec


def _far_fwd(qf, kf, vf, cu_f, mx, win_left):
    spec = _far_backend(qf, kf)
    if spec is None:
        o, lse = _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left)
        empty_u8 = torch.empty((0,), dtype=torch.uint8, device=qf.device)
        return o, lse.t().contiguous(), empty_u8, empty_u8, None
    lse_hm = spec[0]
    wl = None if int(win_left) < 0 else int(win_left)
    wr = 0 if wl is not None else None
    o, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
        qf, kf, vf, cu_f, cu_f, int(mx), int(mx), 0.0, True, False,
        scale=qf.shape[-1] ** -0.5, window_size_left=wl, window_size_right=wr,
    )
    lse_nh = lse.transpose(0, 1).float() if lse_hm else lse.float()
    return o, lse_nh, rng_state, unused, lse_hm


def _far_bwd(do_f, qf, kf, vf, out_f, lse_nh, cu_f, mx, win_left, rng_state, unused, lse_hm):
    if lse_hm is None:
        return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_nh.t().contiguous(), cu_f, mx, win_left)
    wl = None if int(win_left) < 0 else int(win_left)
    wr = 0 if wl is not None else None
    lse_arg = lse_nh.transpose(0, 1).contiguous() if lse_hm else lse_nh.contiguous()
    dq, dk, dv = torch.ops.aten._flash_attention_backward(
        do_f, qf, kf, vf, out_f, lse_arg, cu_f, cu_f, int(mx), int(mx), 0.0, True,
        rng_state, unused, scale=qf.shape[-1] ** -0.5, window_size_left=wl, window_size_right=wr,
    )
    return dq, dk, dv


class InklingAttnFused(torch.autograd.Function):
    # (BM, BN, num_warps, num_stages). sm_90 spills: fwd 64x64 w8 none (sr-68); bwd 32x64 w8 <= 24 B with the
    # rolled GQA loop vs 616-728 B at 64x64 w8 (sr-59). sm90_compile.py prints these. On H100 bwd BM=64 fails to
    # compile (TritonGPUPipeline), so keep the bwd BM at 32.
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    # far-field split for windows wider than rel_ext (full-attention layers): True | False; backend auto | fa3 | torch
    # ("auto" uses verified aten FlashAttention for bf16/fp16 CUDA inputs with a supported head dim, else exact torch)
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    # band bias: "tile" computes it per tile (dot + gather, zero [N, H, REL] allocation — saves 1.07 GiB VRAM at 32Kx8!)
    BIAS_MODE = "tile"

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int, bounds=None):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()                     # [REL, DR]
        sinks_f = sinks.float().contiguous()
        A = InklingAttnFused
        far = None
        b_sliding, b_window = is_sliding, window
        can_split = A.SPLIT_FAR and (not is_sliding or window > rel_ext) and (
            (_far_backend(q, k) is not None) or not q.is_cuda
        )
        if can_split:
            far = _far_index(doc_start, doc_end, rel_ext)
            b_sliding, b_window = True, rel_ext                 # band = lags < rel_ext (exact: bias is 0 beyond)
        mat = A.BIAS_MODE == "mat"
        out, lse = _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, A.FWD_TILE, mat)
        saved_far = ()
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f_nh, rng_state, unused, lse_hm = _far_fwd(q[idx_q], k[idx_k], v[idx_k], cu_f, mx, win_left)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_f_nh)
            o_m = out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None] + \
                o_f.float() * torch.exp(lse_f_nh - lse_t)[..., None]
            out[idx_q] = o_m.to(q.dtype)
            lse[idx_q] = lse_t
            saved_far = (idx_q, idx_k, cu_f, rng_state, unused)
            ctx.far = (mx, win_left, lse_hm)
        else:
            ctx.far = None
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
        ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = A.BWD_TILE
        ctx.mat = mat
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dP = _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window,
                                       rel_ext, ctx.tile, ctx.mat)
        if ctx.far is not None:
            idx_q, idx_k, cu_f, rng_state, unused = saved_far
            mx, win_left, lse_hm = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(
                do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                lse[idx_q], cu_f, mx, win_left, rng_state, unused, lse_hm,
            )
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None, None


def precompute_attn_bounds(doc_start, doc_end, N: int, window: int, need_bwd: bool = True, rel_ext: int = 1024,
                           dtype: torch.dtype = torch.bfloat16, hd: int = 64):
    """Compatibility no-op; `_block_bounds` and `_far_index` cache automatically per `(doc_start, doc_end, _version)`."""
    return None, None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       bounds=None):
    return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                                  rel_ext, bounds)
