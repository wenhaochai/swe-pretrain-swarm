"""sr-72 group D: Inkling sliding/near-band attention v2, same math as data_ref's inkling_attn_fused (v1).

Score s[m, n] = q_m.k_n * scale + r_m . P[m - n] (lag < REL; P = rel_proj weight [REL, DR]) with doc / causal / window
masks and a per-row sink logit, exactly as v1. Changes, all exact up to fp32 summation order:
  * dq kernel (DP_MODE=1): d rel_proj is carried between consecutive key tiles. With BM == BN and the tile's lag
    columns offset by BN, the upper half of a tile's [DR, 2*BN] partial dP is final once the tile is done (the next key
    tile only reaches lower lags), and the lower half becomes the next tile's upper half. One BN-wide atomic flush per
    tile instead of a 2*BN-wide one, and the dq tile can grow to 64x64: 16/64 instead of 16/32*2 fp32 atomics per
    score element (v1 bwd tile 32x64 issues one atomic per score element).
  * MASK_SPLIT: tiles that lie wholly inside one document, the causal triangle and the window skip all masking.
  * the `where(dist < REL, bias, 0)` selects are dropped: the lag columns >= REL are already zero (masked P load).
  * fwd, dq and dkv tiles are independent (bounds computed per tile).
NOBIAS=1 and DP_MODE=2 are attribution switches for benchmarks only (they change the math).
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
               LAGW: tl.constexpr, OFF: tl.constexpr):
    # column j of the tile's lag strip holds lag m0 - n0 - OFF + j; (row mi, col ni) reads column mi - ni + OFF
    lag = m0 - n0 - OFF + tl.arange(0, LAGW)
    pm = (lag >= 0) & (lag < REL)
    offs_c = tl.arange(0, DR)
    pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)   # [DR, LAGW]
    t = tl.dot(r, pseg.to(r.dtype))                                                            # [BM, LAGW] fp32
    idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + OFF                         # [BM, BN]
    return tl.gather(t, idx, axis=1), pseg, pm


@triton.jit
def _fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
                sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                MASK_SPLIT: tl.constexpr, NOBIAS: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    mask_m = offs_m < N
    ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
    ds_max = tl.max(ds_m, 0)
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
        if not NOBIAS:
            if n0 + BN > m0 - REL + 1:
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW, BN - 1)
                qk = qk + bias
        partial = (n0 < ds_max) | (n0 + BN - 1 > m0) | (m0 + BM > N)
        if IS_SLIDING:
            partial = partial | (m0 + BM - 1 - n0 >= WINDOW)
        if partial or (not MASK_SPLIT):
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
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
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                   sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                   OFF: tl.constexpr, MASK_SPLIT: tl.constexpr, NOBIAS: tl.constexpr, DP_MODE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM
    offs_m = m0 + tl.arange(0, BM)
    offs_d = tl.arange(0, HD)
    offs_c = tl.arange(0, DR)
    mask_m = offs_m < N
    ds_m = tl.load(DS + offs_m, mask=mask_m, other=N)
    ds_max = tl.max(ds_m, 0)
    q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
    lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    dq = tl.zeros([BM, HD], dtype=tl.float32)
    dr = tl.zeros([BM, DR], dtype=tl.float32)
    carry = tl.zeros([DR, BN], dtype=tl.float32)       # DP_MODE 1: lags m0 - n0 - OFF + [0, BN) of the last tile
    # inverse gather: dT[mi, j] = ds[mi, mi + OFF - j] when that column exists
    inv = tl.arange(0, BM)[:, None] + OFF - tl.arange(0, LAGW)[None, :]                       # [BM, LAGW]
    inv_ok = (inv >= 0) & (inv < BN)
    inv_c = tl.minimum(tl.maximum(inv, 0), BN - 1)
    slot = (pid_m * tl.num_programs(1) + pid_h) % n_slots
    dps_base = DPS + slot * (REL * DR)
    lo = tl.load(KVLO + pid_m)
    hi = tl.minimum(N, m0 + BM)
    for n0 in range(lo, hi, BN):
        offs_n = n0 + tl.arange(0, BN)
        mask_n = offs_n < hi
        k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        dp = tl.dot(do, tl.trans(v))
        partial = (n0 < ds_max) | (n0 + BN - 1 > m0) | (m0 + BM > N)
        if IS_SLIDING:
            partial = partial | (m0 + BM - 1 - n0 >= WINDOW)
        # one branch only: values bound in an `if` cannot be used in a later `if` (SSA dominance on real CUDA)
        if (n0 + BN > m0 - REL + 1) and (not NOBIAS):
            bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW, OFF)
            qk = qk + bias
            if partial or (not MASK_SPLIT):
                dist = offs_m[:, None] - offs_n[None, :]
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
                if IS_SLIDING:
                    valid = valid & (dist < WINDOW)
                qk = tl.where(valid, qk, -float("inf"))
            p = tl.exp(qk - lse[:, None])
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
            dt = tl.where(inv_ok & pm[None, :], tl.gather(ds, inv_c, axis=1), 0.0)                 # [BM, LAGW]
            dtc = dt.to(r.dtype)                                                                 # bf16 like ds -> dq
            dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))                                        # [BM, DR]
            if DP_MODE == 0:
                dpseg = tl.dot(tl.trans(r), dtc)                                                 # [DR, LAGW] fp32
                lag = m0 - n0 - OFF + tl.arange(0, LAGW)
                tl.atomic_add(dps_base + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
            elif DP_MODE == 1:
                dpseg = tl.dot(tl.trans(r), dtc)                                                 # [DR, 2*BN] fp32
                d_lo, d_hi = tl.split(tl.permute(tl.reshape(dpseg, [DR, 2, BN]), [0, 2, 1]))
                d_hi = d_hi + carry
                lag_hi = m0 - n0 - OFF + BN + tl.arange(0, BN)
                tl.atomic_add(dps_base + lag_hi[None, :] * DR + offs_c[:, None], d_hi,
                              mask=((lag_hi >= 0) & (lag_hi < REL))[None, :])
                carry = d_lo
        else:
            if partial or (not MASK_SPLIT):
                dist = offs_m[:, None] - offs_n[None, :]
                valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
                if IS_SLIDING:
                    valid = valid & (dist < WINDOW)
                qk = tl.where(valid, qk, -float("inf"))
            p = tl.exp(qk - lse[:, None])
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
    if DP_MODE == 1:
        # the last tile is the diagonal one (n0 == m0), whose lower half holds only negative lags; flush for safety
        lag_c = m0 - (hi - 1) // BN * BN - OFF + tl.arange(0, BN)
        tl.atomic_add(dps_base + lag_c[None, :] * DR + offs_c[:, None], carry,
                      mask=((lag_c >= 0) & (lag_c < REL))[None, :])
    tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
             mask=mask_m[:, None])
    tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
             mask=mask_m[:, None])


@triton.jit
def _bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
                    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                    MASK_SPLIT: tl.constexpr, NOBIAS: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_kv = tl.program_id(1)
    n0 = pid_n * BN
    offs_n = n0 + tl.arange(0, BN)
    offs_d = tl.arange(0, HD)
    offs_c = tl.arange(0, DR)
    mask_n = offs_n < N
    de_n = tl.load(DE + offs_n, mask=mask_n, other=0)
    de_min = tl.min(de_n, 0)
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
        partial = (m0 + BM > de_min) | (m0 < n0 + BN - 1) | (m0 + BM > hi) | (n0 + BN > N)
        if IS_SLIDING:
            partial = partial | (m0 + BM - 1 - n0 >= WINDOW)
        need_mask = partial or (not MASK_SPLIT)
        band = (n0 + BN > m0 - REL + 1) and (not NOBIAS)
        for g in range(0, GQA):   # rolled: static unrolling spills on sm_90 (sr-59)
            h = pid_kv * GQA + g
            q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
            lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            if band:
                r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW, BN - 1)
                qk = qk + bias
            if need_mask:
                qk = tl.where(valid, qk, -float("inf"))
            p = tl.exp(qk - lse[:, None])
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
             mask=mask_n[:, None])
    tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    """kv_lo[q block] (first kv token, floored to BN) and q_hi[kv block] (one past the last query token)."""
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
    return kv_lo, q_hi


def _bounds3(doc_start, doc_end, N, is_sliding, window, need_bwd):
    A = InklingAttnFused
    kv_lo_f, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, A.FWD_TILE[0], A.FWD_TILE[1])
    if not need_bwd:
        return kv_lo_f, None
    kv_lo_q, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, A.DQ_TILE[0], A.DQ_TILE[1])
    _, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, A.DKV_TILE[0], A.DKV_TILE[1])
    return kv_lo_f, (kv_lo_q, q_hi)


def precompute_sliding_bounds(doc_start, doc_end, N: int, window: int, need_bwd: bool):
    """(fwd kv_lo, (dq kv_lo, dkv q_hi) or None) for the sliding / near-band layers, once per packed sequence."""
    return _bounds3(doc_start, doc_end, N, True, window, need_bwd)


def precompute_attn_bounds(doc_start, doc_end, N: int, window: int, need_bwd: bool):
    return (_bounds3(doc_start, doc_end, N, True, window, need_bwd),
            _bounds3(doc_start, doc_end, N, False, window, need_bwd))


def launch_fwd(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext):
    """q,k,v,r contiguous (r in q's dtype), P fp32 [REL, DR], sinks_f fp32 [N, H] -> out, lse [N, H] fp32."""
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = A.FWD_TILE
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _fwd_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MASK_SPLIT=A.MASK_SPLIT, NOBIAS=A.NOBIAS,
        num_warps=NW, num_stages=NST)
    return out, lse


def launch_dq(q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dps, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = A.DQ_TILE
    dp_mode = A.DP_MODE if BM == BN else 0
    off = BN if dp_mode == 1 else BN - 1
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, dps.shape[0],
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + off), OFF=off, MASK_SPLIT=A.MASK_SPLIT, NOBIAS=A.NOBIAS,
        DP_MODE=dp_mode, num_warps=NW, num_stages=NST)
    return dq, dr


def launch_dkv(q, k, v, r, P, do, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = A.DKV_TILE
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MASK_SPLIT=A.MASK_SPLIT, NOBIAS=A.NOBIAS,
        num_warps=NW, num_stages=NST)
    return dk, dv


def launch_bwd(q, k, v, r, P, do, lse, delta, doc_start, doc_end, bwd_bounds, is_sliding, window, rel_ext):
    """-> dq, dk, dv, dr (r's dtype), dP fp32 [REL, DR]."""
    N = q.shape[0]
    if bwd_bounds is None:
        _, bwd_bounds = _bounds3(doc_start, doc_end, N, is_sliding, window, True)
    kv_lo_q, q_hi = bwd_bounds
    dps = torch.zeros((InklingAttnFused.N_SLOTS, rel_ext, r.shape[-1]), dtype=torch.float32, device=q.device)
    dq, dr = launch_dq(q, k, v, r, P, do, lse, delta, doc_start, kv_lo_q, dps, is_sliding, window, rel_ext)
    dk, dv = launch_dkv(q, k, v, r, P, do, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext)
    return dq, dk, dv, dr, dps.sum(0)


class InklingAttnFused(torch.autograd.Function):
    # (BM, BN, num_warps, num_stages)
    FWD_TILE = (64, 64, 8, 2)
    DQ_TILE = (32, 32, 4, 2)      # spill-free on sm_90; 64x64 spills ~400 B/thread in the bias path
    DKV_TILE = (32, 64, 8, 2)
    BWD_TILE = DKV_TILE          # v1 attribute name, kept for callers that read it
    N_SLOTS = 64
    DP_MODE = 1
    MASK_SPLIT = 1
    NOBIAS = 0

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int, bounds=None):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()                     # [REL, DR]
        sinks_f = sinks.float().contiguous()
        if bounds is None:
            bounds = _bounds3(doc_start, doc_end, q.shape[0], is_sliding, window, torch.is_grad_enabled())
        kv_lo, bwd_bounds = bounds
        out, lse = launch_fwd(q, k, v, r, P, sinks_f, doc_start, kv_lo, is_sliding, window, rel_ext)
        if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
            ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
            ctx.bwd_bounds = bwd_bounds
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dP = launch_bwd(q, k, v, r, P, do, lse, delta, doc_start, doc_end, ctx.bwd_bounds,
                                        is_sliding, window, rel_ext)
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None, None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       bounds=None):
    return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                                  rel_ext, bounds)
