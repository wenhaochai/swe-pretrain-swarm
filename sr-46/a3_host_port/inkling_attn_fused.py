"""sr-72 group D: data_ref_v2's inkling_attn_fused (nanotb/463 + inference-mode guards) with the band kernels of
sr72_attn_v2. Same math: score s[m, n] = q_m.k_n * scale + r_m . P[m - n] (lag < rel_ext, P = rel_proj weight
[REL, DR]) with doc / causal / window masks and a per-row sink logit; full-attention layers split exactly at
lag = rel_ext into this band and an FA3 varlen far field (no bias there), merged by log-sum-exp (SPLIT_FAR).

Changes against data_ref_v2, all exact up to fp32 summation order:
  * dq kernel, BIAS_MODE "tile" with DP_MODE=1: d rel_proj is carried between consecutive key tiles. With BM == BN and
    the tile's lag columns offset by BN, the upper half of a tile's [DR, 2*BN] partial dP is final once the tile is
    done and the lower half becomes the next tile's upper half: one BN-wide fp32 atomic flush per tile.
  * BIAS_MODE "hyb" (data_ref_v2's setting) is kept: the dq kernel stores d rel_logits densely instead.
  * MASK_SPLIT: tiles that lie wholly inside one document, the causal triangle and the window skip all masking.
  * the `where(dist < REL, bias, 0)` selects are dropped: the lag columns >= REL are already zero (masked P load).
  * fwd, dq and dkv tiles are independent (bounds per tile, cached per step as in data_ref_v2).
  * forward saves nothing under inference_mode (also when called through InklingAttnFused.apply).
  * the far-field gradients are added into the band's in place (index_add_ on unique rows: one rounding, as before).
  * [V2][130m] G1 (sr-72): the band fwd / dq / dkv run as the Gluon sm_90 kernels of sr72_attn_gl.py / sr72_attn_gl2.py
    (wgmma, rel-lag bias moved onto the score tile by a shared-memory address skew, cp.async double buffering, relaxed
    d rel_proj atomics). Each is checked against the v3 kernel on its first call's inputs and timed; v3 runs instead on a
    mismatch, an error, or if it is faster (_gl_pick). Same math as gd_joint_opt up to fp32 summation order.
  * G1 at head_dim 128 (sr-72): the same kernels are also tried at HD 128 (they fell back to v3 there), plus the
    sr72_attn_gl2h variants (score mask from one per-row bound; a dkv with one CTA for dK and one for dV per key tile),
    as the gl2 kernels sit at 255 registers and spill at HD 128.
"""
import contextlib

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
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, DRL,
                   sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                   OFF: tl.constexpr, MASK_SPLIT: tl.constexpr, NOBIAS: tl.constexpr, DP_MODE: tl.constexpr,
                   DENSE: tl.constexpr):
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
            if DENSE:   # "hyb": d rel_logits stored densely (each (row, lag) once), dr and dP by matmuls afterwards
                dist2 = offs_m[:, None] - offs_n[None, :]
                rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist2, 0), REL - 1)
                tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty),
                         mask=mask_m[:, None] & mask_n[None, :] & (dist2 >= 0) & (dist2 < REL))
            else:
                dt = tl.where(inv_ok & pm[None, :], tl.gather(ds, inv_c, axis=1), 0.0)             # [BM, LAGW]
                dtc = dt.to(r.dtype)                                                             # bf16 like ds -> dq
                dr += tl.dot(dtc, tl.trans(pseg.to(r.dtype)))                                    # [BM, DR]
                if DP_MODE == 0:
                    dpseg = tl.dot(tl.trans(r), dtc)                                             # [DR, LAGW] fp32
                    lag = m0 - n0 - OFF + tl.arange(0, LAGW)
                    tl.atomic_add(dps_base + lag[None, :] * DR + offs_c[:, None], dpseg, mask=pm[None, :])
                elif DP_MODE == 1:
                    dpseg = tl.dot(tl.trans(r), dtc)                                             # [DR, 2*BN] fp32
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
    if DP_MODE == 1 and not DENSE:
        # the last tile is the diagonal one (n0 == m0), whose lower half holds only negative lags; flush for safety
        lag_c = m0 - (hi - 1) // BN * BN - OFF + tl.arange(0, BN)
        tl.atomic_add(dps_base + lag_c[None, :] * DR + offs_c[:, None], carry,
                      mask=((lag_c >= 0) & (lag_c < REL))[None, :])
    tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
             mask=mask_m[:, None])
    if not DENSE:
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


# Bounds cache (from sr-58, d5f9820d): the model passes the same doc_start/doc_end tensors to every layer of a step,
# so the block bounds and the far-field index (two host syncs) are computed once per step. Keyed by tensor identity and
# _version; the strong references held here keep a freed address from ever matching a new tensor.
_BOUNDS_CACHE = {}
_BOUNDS_OWNER = (None, None, -1, -1)


def _ensure_bounds_owner(doc_start, doc_end):
    global _BOUNDS_OWNER
    if doc_start.is_inference() or doc_end.is_inference():
        # torch.inference_mode tensors carry no version counter (nanotb/463 died here in scoring). Key by identity
        # only: the model builds fresh doc_start/doc_end tensors on every forward, and the strong references held
        # in _BOUNDS_OWNER keep a freed address from matching a new tensor.
        ver_s = ver_e = -2
    else:
        ver_s, ver_e = doc_start._version, doc_end._version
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


def _band_fwd_v3(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = A.FWD_TILE
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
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


def _band_fwd_gl(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = InklingAttnFused.GL_TILE
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _GL._fwd_kernel_gl[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NOBIAS=0, PREFETCH=0, NW=NW, num_warps=NW)
    return out, lse


def _band_fwd_gl2(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, kern=None):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = InklingAttnFused.GL_TILE
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    (kern or _GL2._fwd_kernel_gl2)[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return out, lse


def _band_fwd_gl2p(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = InklingAttnFused.GL_TILE
    HP = InklingAttnFused.GL_HP
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _GL2._fwd_kernel_gl2p[(triton.cdiv(N, BM), H // HP)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW * HP, num_warps=NW * HP)
    return out, lse


def _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
    args = (q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext)
    return _gl_pick("fwd", args)(*args)


def _dq_v3(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    dense = A.BIAS_MODE == "hyb"
    BM, BN, NW, NST = A.DQ_TILE
    dp_mode = A.DP_MODE if (BM == BN and not dense) else 0
    off = BN if dp_mode == 1 else BN - 1
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    if dense:   # (row, lag) pairs never visited (before the doc start) stay 0
        drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
        dps = drl
    else:
        drl = r
        dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, drl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        drl.stride(0), drl.stride(1), N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + off), OFF=off, MASK_SPLIT=A.MASK_SPLIT, NOBIAS=A.NOBIAS,
        DP_MODE=dp_mode, DENSE=dense, num_warps=NW, num_stages=NST)
    if dense:
        dr = torch.matmul(drl, P.to(drl.dtype))                                    # [N, H, DR]
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()   # [REL, DR]
        return dq, dr, dP
    return dq, dr, dps.sum(0)


def _dq_gl(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = A.GL_TILE
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GL._bwd_dq_kernel_gl[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        PREFETCH=0, NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_gl2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, kern=None):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = A.GL_TILE
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    (kern or _GL2._bwd_dq_kernel_gl2)[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_gl2p(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = A.GL_TILE
    HP = A.GL_HP
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GL2._bwd_dq_kernel_gl2p[(triton.cdiv(N, BM), H // HP)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW * HP, num_warps=NW * HP)
    return dq, dr, dps.sum(0)


def _dkv_v3(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = A.DKV_TILE
    _, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MASK_SPLIT=A.MASK_SPLIT, NOBIAS=A.NOBIAS,
        num_warps=NW, num_stages=NST)
    return dk, dv


def _dkv_gl(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = InklingAttnFused.GL_TILE
    _, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _GL._bwd_dkv_kernel_gl[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NOBIAS=0, PREFETCH=0, NW=NW, num_warps=NW)
    return dk, dv


def _dkv_gl2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, kern=None):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = InklingAttnFused.GL_TILE
    _, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    (kern or _GL2._bwd_dkv_kernel_gl2)[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return dk, dv


def _band_fwd_gl2h(*args):
    return _band_fwd_gl2(*args, kern=_GL2H._fwd_kernel_gl2h)


def _dq_gl2h(*args):
    return _dq_gl2(*args, kern=_GL2H._bwd_dq_kernel_gl2h)


def _dkv_gl2h(*args):
    return _dkv_gl2(*args, kern=_GL2H._bwd_dkv_kernel_gl2h)


def _dkv_gl2s(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = InklingAttnFused.GL_TILE
    _, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _GL2H._bwd_dkv_kernel_gl2s[(triton.cdiv(N, BN), KV, 2)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, THALF=0, num_warps=NW)
    return dk, dv


def _band_fwd_gl2h_tf(*args):
    return _band_fwd_gl2(*args, kern=_GL128._fwd_kernel_gl2h_tf)


def _band_fwd_gl2p_tf(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, _ = InklingAttnFused.GL_TILE
    HP, NW = 2, 8
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    _GL128._fwd_kernel_gl2p_tf[(triton.cdiv(N, BM), H // HP)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), sinks_f, doc_start, kv_lo, out, lse,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=HP, NW=NW, num_warps=NW, maxnreg=240)
    return out, lse


def _dq_w8(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 8
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GL128._bwd_dq_kernel_w8[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW, maxnreg=240)
    return dq, dr, dps.sum(0)


def _dq_2cta_run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, hp):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64 // hp, 64, 4
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GLDQ128._bwd_dq_kernel_2cta_kvring[(triton.cdiv(N, BM), H // hp)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=hp, NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_2cta_hp1(*args):
    return _dq_2cta_run(*args, hp=1)


def _dq_2cta_hp2(*args):
    return _dq_2cta_run(*args, hp=2)


def _dq_2cta_hp4(*args):
    return _dq_2cta_run(*args, hp=4)


def _dq_pipe_run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, hp):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = (H // KV) // hp
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GLDQ128._bwd_dq_kernel_2cta_pipe[(triton.cdiv(N, BM) * g_pack, KV)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=hp, NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_pipe_hp1(*args):
    return _dq_pipe_run(*args, hp=1)


def _dq_pipe_hp2(*args):
    return _dq_pipe_run(*args, hp=2)


def _dq_pipe_hp4(*args):
    return _dq_pipe_run(*args, hp=4)


def _dq_tma_run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, hp):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 128 and DR == 16
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = (H // KV) // hp
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb = _GLDQ128._make_dq_tma_descs(k, v, P, BN, rel_ext)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GLDQ128._bwd_dq_kernel_2cta_tma[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=hp, NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_tma_hp1(*args):
    return _dq_tma_run(*args, hp=1)


def _dq_tma_hp2(*args):
    return _dq_tma_run(*args, hp=2)


def _dq_tma_hp4(*args):
    return _dq_tma_run(*args, hp=4)


def _dq_tmap_run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, hp):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 128 and DR == 16
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = (H // KV) // hp
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GLDQ128._bwd_dq_kernel_2cta_tma_pipe[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb0, desc_pb1, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=hp, NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_tmap_hp2(*args):
    return _dq_tmap_run(*args, hp=2)


def _dq_tmap_hp4(*args):
    return _dq_tmap_run(*args, hp=4)


def _dq_w8_tmap_run(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, hp):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    assert HD == 128 and DR == 16
    BM, BN, NW = 128 // hp, 64, 8
    g_pack = (H // KV) // hp
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((A.N_SLOTS, rel_ext, DR), dtype=torch.float32, device=q.device)
    _GLDQ128._bwd_dq_kernel_1cta_w8_tmap[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb0, desc_pb1, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, A.N_SLOTS,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        HP=hp, NW=NW, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_w8_tmap_hp2(*args):
    return _dq_w8_tmap_run(*args, hp=2)


def _dq_w8_tmap_hp4(*args):
    return _dq_w8_tmap_run(*args, hp=4)


def _dkv_w8(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW = 64, 64, 8
    _, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dk, dv = torch.empty_like(k), torch.empty_like(v)
    _GL128._bwd_dkv_kernel_w8[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_end, q_hi, dk, dv,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, num_warps=NW)
    return dk, dv


def _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    """Gradients of the band part given the softmax statistics of the whole row (lse, delta = rowsum(do * out))."""
    args = (do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext)
    dq, dr, dP = _gl_pick("dq", args)(*args)
    dk, dv = _gl_pick("dkv", args)(*args)
    return dq, dk, dv, dr, dP


# ------------------------------------------------------------------ Gluon (sm_90 wgmma) band kernels, sr72_attn_gl.
# Each kernel is checked once per process and band config against the v3 kernel on the first call's own inputs, with
# the rel bias scaled up so that it dominates the scores (a wrong bias would hide behind a small one at init); a
# mismatch or any exception falls back to v3 for good. The result and the per-op times go to stdout on rank 0, also
# again at exit (the end of the log).
try:
    import sr72_attn_gl as _GL
    _GL_IMPORT_ERR = None
except Exception as _e:  # noqa: BLE001
    _GL, _GL_IMPORT_ERR = None, repr(_e)[:200]
try:        # gl2: the same kernels with cp.async double buffering of the per-tile operands
    import sr72_attn_gl2 as _GL2
except Exception as _e:  # noqa: BLE001
    _GL2 = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " gl2: " + repr(_e)[:200]
try:        # gl2h / gl2s: head_dim 128 variants
    import sr72_attn_gl2h as _GL2H
except Exception as _e:  # noqa: BLE001
    _GL2H = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " gl2h: " + repr(_e)[:200]
try:        # sr-53 zero-spill 8-warp/SM head_dim 128 variants (gl2h_tf, gl2p_tf, dq_w8, dkv_w8)
    import sr53_attn_gl128 as _GL128
except Exception as _e:  # noqa: BLE001
    _GL128 = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " gl128: " + repr(_e)[:200]
try:        # Area A2 Part A (sr-53): 2-CTA/SM zero-spill kv-ring + GQA-packed backward dq kernels for head_dim 128
    import sr53_attn_dq128 as _GLDQ128
except Exception as _e:  # noqa: BLE001
    _GLDQ128 = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " gldq128: " + repr(_e)[:200]
_GL_STATE = {}
_GL_REPORT = []
_A2_EXTRA_CANDS = {"fwd": [], "dq": [], "dkv": []}


def register_a2_candidate(op: str, name: str, fn):
    """Register an Area A2 head_dim=128 candidate (`op` in `{'fwd', 'dq', 'dkv'}`) for `_gl_check`."""
    if op not in _A2_EXTRA_CANDS:
        raise ValueError(f"unknown op {op!r}")
    _A2_EXTRA_CANDS[op] = [(n, g) for n, g in _A2_EXTRA_CANDS[op] if n != name] + [(name, fn)]
    _GL_STATE.clear()


def set_a2_attn_mode(mode: str):
    """Switch HD=128 band-attention candidate set dynamically without recompiling model blocks."""
    A = InklingAttnFused
    A.A2_FORCE_DQ = None
    if mode == "gd_joint_opt":
        A.GL_FWD = False
        A.GL_DQ = False
        A.GL_DKV = False
    elif mode == "gd_g1h128":
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL2 = True
        A.GL2H = True
        A.GL2S = True
        A.GL128 = True
        A.GL_DQ128 = False
        A.GL_DKV_A2 = False
        A.GL_FWD_A2 = False
    elif mode == "a2":
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL2 = True
        A.GL2H = True
        A.GL2S = True
        A.GL128 = True
        A.GL_DQ128 = True
        A.GL_DKV_A2 = True
        A.GL_FWD_A2 = True
    elif mode in (
        "dq_2cta_hp1", "dq_2cta_hp2", "dq_2cta_hp4",
        "dq_pipe_hp1", "dq_pipe_hp2", "dq_pipe_hp4",
        "dq_tma_hp1", "dq_tma_hp2", "dq_tma_hp4",
        "dq_tmap_hp2", "dq_tmap_hp4",
        "dq_w8_tmap_hp2", "dq_w8_tmap_hp4",
    ):
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL2 = True
        A.GL2H = True
        A.GL2S = True
        A.GL128 = True
        A.GL_DQ128 = True
        A.GL_DKV_A2 = True
        A.GL_FWD_A2 = True
        A.A2_FORCE_DQ = mode
    else:
        raise ValueError(f"unknown A2 attn mode {mode!r}")
    _GL_STATE.clear()


def _gl_say(msg):
    import os
    if os.environ.get("RANK", "0") == "0":
        _GL_REPORT.append(msg)
        print(msg, flush=True)


def _gl_atexit():
    if _GL_REPORT:
        print("[gl summary] " + " | ".join(_GL_REPORT), flush=True)


import atexit as _atexit  # noqa: E402
_atexit.register(_gl_atexit)


def _cmp(a, b):
    a, b = a.float(), b.float()
    rms = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
    mx = ((a - b).abs().max() / b.abs().max().clamp_min(1e-12)).item()
    return rms, mx


def _ms(fn, reps):
    fn()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) / reps


_GL_IMPLS = {"fwd": (_band_fwd_v3, _band_fwd_gl, _band_fwd_gl2, _band_fwd_gl2p, _band_fwd_gl2h,
                     _band_fwd_gl2h_tf, _band_fwd_gl2p_tf),
             "dq": (_dq_v3, _dq_gl, _dq_gl2, _dq_gl2p, _dq_gl2h, _dq_w8,
                    _dq_2cta_hp1, _dq_2cta_hp2, _dq_2cta_hp4,
                    _dq_pipe_hp1, _dq_pipe_hp2, _dq_pipe_hp4,
                    _dq_tma_hp1, _dq_tma_hp2, _dq_tma_hp4,
                    _dq_tmap_hp2, _dq_tmap_hp4,
                    _dq_w8_tmap_hp2, _dq_w8_tmap_hp4),
             "dkv": (_dkv_v3, _dkv_gl, _dkv_gl2, None, _dkv_gl2h, _dkv_gl2s, _dkv_w8)}


def _gl_pick(op, args):
    """The fastest of the enabled Gluon versions that match v3 on this band config (v3 if none)."""
    q = args[1] if op != "fwd" else args[0]
    is_sliding, window, rel_ext = args[-3:]
    key = (op, bool(is_sliding), int(window), int(rel_ext), tuple(q.shape[1:]))
    fn = _GL_STATE.get(key)
    if fn is None:
        fn = _GL_STATE[key] = _gl_check(op, args)
    return fn


def _gl_check(op, args):
    A = InklingAttnFused
    impls = _GL_IMPLS[op]
    if not getattr(A, "GL_" + op.upper()):
        return impls[0]
    if _GL is None or _GL2 is None:
        _gl_say(f"[gl] {op}: import failed {_GL_IMPORT_ERR}")
    if not (args[0].is_cuda and torch.cuda.get_device_capability(args[0].device)[0] == 9):
        return impls[0]
    try:
        with torch.no_grad():
            if op == "fwd":
                q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext = args
            else:
                do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext = args
            N, H, HD = q.shape
            DR = r.shape[-1]
            if HD not in (64, 128) or DR % 16 or H % k.shape[1] or (H // k.shape[1]) % A.GL_HP:
                return impls[0]
            is128 = (HD == 128)
            gqa_even = ((H // k.shape[1]) % 2 == 0)
            cand_specs = [
                ("gl", impls[1], _GL, True),
                ("gl2", impls[2], _GL2, A.GL2),
                ("gl2p", impls[3] if len(impls) > 3 else None, _GL2, A.GL_HP > 1),
                ("gl2h", impls[4], _GL2H, is128 and A.GL2H),
            ]
            if op == "fwd":
                cand_specs += [
                    ("gl2h_tf", impls[5], _GL128, is128 and A.GL128 and DR == 16),
                    ("gl2p_tf", impls[6], _GL128, is128 and A.GL128 and DR == 16 and gqa_even),
                ]
                if is128 and A.GL_FWD_A2:
                    for _en, _ef in _A2_EXTRA_CANDS["fwd"]:
                        cand_specs.append((_en, _ef, True, True))
            elif op == "dq":
                gqa = H // k.shape[1]
                force_dq = getattr(A, "A2_FORCE_DQ", None)
                if force_dq is not None and is128:
                    cand_specs = [
                        ("dq_2cta_hp1", impls[6], _GLDQ128, force_dq == "dq_2cta_hp1" and A.GL_DQ128 and DR == 16),
                        ("dq_2cta_hp2", impls[7], _GLDQ128, force_dq == "dq_2cta_hp2" and A.GL_DQ128 and DR == 16 and gqa % 2 == 0),
                        ("dq_2cta_hp4", impls[8], _GLDQ128, force_dq == "dq_2cta_hp4" and A.GL_DQ128 and DR == 16 and gqa % 4 == 0),
                        ("dq_pipe_hp1", impls[9], _GLDQ128, force_dq == "dq_pipe_hp1" and A.GL_DQ128 and DR == 16),
                        ("dq_pipe_hp2", impls[10], _GLDQ128, force_dq == "dq_pipe_hp2" and A.GL_DQ128 and DR == 16 and gqa % 2 == 0),
                        ("dq_pipe_hp4", impls[11], _GLDQ128, force_dq == "dq_pipe_hp4" and A.GL_DQ128 and DR == 16 and gqa % 4 == 0),
                        ("dq_tma_hp1", impls[12], _GLDQ128, force_dq == "dq_tma_hp1" and A.GL_DQ128 and DR == 16),
                        ("dq_tma_hp2", impls[13], _GLDQ128, force_dq == "dq_tma_hp2" and A.GL_DQ128 and DR == 16 and gqa % 2 == 0),
                        ("dq_tma_hp4", impls[14], _GLDQ128, force_dq == "dq_tma_hp4" and A.GL_DQ128 and DR == 16 and gqa % 4 == 0),
                        ("dq_tmap_hp2", impls[15], _GLDQ128, force_dq == "dq_tmap_hp2" and A.GL_DQ128 and DR == 16 and gqa % 2 == 0),
                        ("dq_tmap_hp4", impls[16], _GLDQ128, force_dq == "dq_tmap_hp4" and A.GL_DQ128 and DR == 16 and gqa % 4 == 0),
                        ("dq_w8_tmap_hp2", impls[17], _GLDQ128, force_dq == "dq_w8_tmap_hp2" and A.GL_DQ128 and DR == 16 and gqa % 2 == 0),
                        ("dq_w8_tmap_hp4", impls[18], _GLDQ128, force_dq == "dq_w8_tmap_hp4" and A.GL_DQ128 and DR == 16 and gqa % 4 == 0),
                    ]
                else:
                    _lk = getattr(A, "A2_LOCKED_DQ_BY_GQA", {}).get(gqa)
                    def _dq_on(nm: str, ok_gqa: bool) -> bool:
                        return bool(is128 and A.GL_DQ128 and DR == 16 and ok_gqa and (_lk is None or nm == _lk))
                    cand_specs += [
                        ("dq_w8", impls[5], _GL128, is128 and A.GL128 and DR == 16),
                        ("dq_2cta_hp1", impls[6], _GLDQ128, _dq_on("dq_2cta_hp1", True)),
                        ("dq_2cta_hp2", impls[7], _GLDQ128, _dq_on("dq_2cta_hp2", gqa % 2 == 0)),
                        ("dq_2cta_hp4", impls[8], _GLDQ128, _dq_on("dq_2cta_hp4", gqa % 4 == 0)),
                        ("dq_pipe_hp1", impls[9], _GLDQ128, _dq_on("dq_pipe_hp1", True)),
                        ("dq_pipe_hp2", impls[10], _GLDQ128, _dq_on("dq_pipe_hp2", gqa % 2 == 0)),
                        ("dq_pipe_hp4", impls[11], _GLDQ128, _dq_on("dq_pipe_hp4", gqa % 4 == 0)),
                        ("dq_tma_hp1", impls[12], _GLDQ128, _dq_on("dq_tma_hp1", True)),
                        ("dq_tma_hp2", impls[13], _GLDQ128, _dq_on("dq_tma_hp2", gqa % 2 == 0)),
                        ("dq_tma_hp4", impls[14], _GLDQ128, _dq_on("dq_tma_hp4", gqa % 4 == 0)),
                        ("dq_tmap_hp2", impls[15], _GLDQ128, _dq_on("dq_tmap_hp2", gqa % 2 == 0)),
                        ("dq_tmap_hp4", impls[16], _GLDQ128, _dq_on("dq_tmap_hp4", gqa % 4 == 0)),
                        ("dq_w8_tmap_hp2", impls[17], _GLDQ128, _dq_on("dq_w8_tmap_hp2", gqa % 2 == 0)),
                        ("dq_w8_tmap_hp4", impls[18], _GLDQ128, _dq_on("dq_w8_tmap_hp4", gqa % 4 == 0)),
                    ]
                    if is128 and A.GL_DQ128:
                        for _en, _ef in _A2_EXTRA_CANDS["dq"]:
                            cand_specs.append((_en, _ef, True, True))
            else:
                cand_specs += [
                    ("gl2s", impls[5], _GL2H, is128 and A.GL2S),
                    ("dkv_w8", impls[6], _GL128, is128 and A.GL128 and DR == 16),
                ]
                if is128 and A.GL_DKV_A2:
                    for _en, _ef in _A2_EXTRA_CANDS["dkv"]:
                        cand_specs.append((_en, _ef, True, True))
            cands = [(name, f) for name, f, mod, on in cand_specs if mod is not None and on and f is not None]
            if not cands:
                return impls[0]
            # bias with std ~2 (the scores' scale) on these r
            rs = r[: min(N, 4096)].float().reshape(-1, r.shape[-1])
            sc = max(1.0, 2.0 / float((rs @ P.float().t()).std().clamp_min(1e-6)))
            Ps = (P * sc).contiguous()
            # the bwd check uses sink-free statistics of the scaled problem and a fixed random upstream gradient
            sinks_c = args[5] if op == "fwd" else torch.full((N, H), -30.0, device=q.device)
            fa = (q, k, v, r, Ps, sinks_c, doc_start, doc_end, is_sliding, window, rel_ext)
            out_r, lse_r = _band_fwd_v3(*fa)
            if op == "fwd":
                ca, ref, names = fa, (out_r, lse_r), ("out", "lse")
            else:
                gen = torch.Generator(device=q.device).manual_seed(0)
                dot = torch.randn(q.shape, generator=gen, device=q.device).to(q.dtype)
                dl = (dot.float() * out_r.float()).sum(-1).contiguous()
                ca = (dot, q, k, v, r, Ps, lse_r, dl, doc_start, doc_end, is_sliding, window, rel_ext)
                ref = impls[0](*ca)
                names = ("dq", "dr", "dP") if op == "dq" else ("dk", "dv")
            best, best_ms = impls[0], _ms(lambda: impls[0](*args), A.GL_REPS)
            msg = f"[gl] {op} sl={int(is_sliding)} w={window} N={N} bias_x{sc:.0f} ms v3={best_ms:.2f}"
            for name, f in cands:
                try:
                    errs = [_cmp(g, rr) for g, rr in zip(f(*ca), ref)]
                    ok = all(rms < A.GL_TOL[0] and mx < A.GL_TOL[1] for rms, mx in errs)
                    t = _ms(lambda: f(*args), A.GL_REPS)
                    es = " ".join(f"{n}={rms:.1e}/{mx:.1e}" for n, (rms, mx) in zip(names, errs))
                    msg += f" | {name} {'OK' if ok else 'MISMATCH'} {es} ms={t:.2f}"
                    if ok and t < best_ms:
                        best, best_ms = f, t
                except Exception as e:  # noqa: BLE001
                    msg += f" | {name} {type(e).__name__}: {str(e)[:200]}"
            _gl_say(msg + f" -> {best.__name__}")
            return best
    except Exception as e:  # noqa: BLE001
        _gl_say(f"[gl] {op}: {type(e).__name__}: {str(e)[:300]} -> v3")
        return impls[0]


# ------------------------------------------------------------------ far field: lags >= rel_ext have no bias and no sink
# so they are plain causal attention between q[s + REL : e] and k/v[s : e - REL] of every doc. A fast varlen kernel
# (FA3) does that part; its (out, lse) merge with the band's by log-sum-exp, and both backwards take the merged out
# and lse, so each returns its exact share of the gradient.

_FA3 = None


def _fa3_iface():
    global _FA3
    if _FA3 is None:
        _FA3 = False
        try:
            import os
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from kernels import get_kernel
            try:
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            except Exception:  # noqa: BLE001
                if "HF_HOME" in os.environ:
                    raise
                for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            _FA3 = mod.flash_attn_interface
        except Exception:  # noqa: BLE001
            _FA3 = False
    return _FA3 or None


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
    idx_q = idx_k + rel_ext
    if idx_k.is_inference():
        with torch.inference_mode(False):
            idx_q, idx_k, cu_f = idx_q.clone(), idx_k.clone(), cu_f.clone()
    _BOUNDS_CACHE[key] = res = (idx_q, idx_k, cu_f, int(mx))
    return res


import sr46_a3_inplace_fusions as _PBF
import sr20_full_attn_bwd as _SR20


def _far_desc(doc_start, doc_end, cu_seqlens, N, rel_ext, max_seqlen=None, need_bwd: bool = True):
    """In-place far field (FAR_INPLACE, sr-69 A3): FA3 varlen over the unpacked q/k/v. Doc i's far queries start at
    cu[i] + REL and attend causally to its keys from cu[i], seqused = len - REL (0 when len <= REL), so the far
    problem needs no index, gather or index_add, and no host sync (the doc count is cu_seqlens' shape). far_rows
    marks the rows whose output the far field changes. Exact: the same per-doc FA3 problem as _far_index's."""
    _ensure_bounds_owner(doc_start, doc_end)
    pb = bool(InklingAttnFused.A3_PARTB_FUSED)
    pc = bool(InklingAttnFused.A3_PARTC_BWD and _SR20.ENABLE_SR20_A3)
    # When not need_bwd (inference / causal_check), keep FA3's grid bound `mx` strictly a function of total length `N`
    # so future EOS tokens in `cu_seqlens` beyond query position `p` can never change `mx` or skip eligibility.
    pre = getattr(cu_seqlens, "_a11_preseed", None) if need_bwd else None
    pre_hit = bool(
        pre is not None
        and int(pre.get("rel_ext", -1)) == int(rel_ext)
        and int(pre.get("N", int(N))) == int(N)
        and (max_seqlen is None or int(pre.get("mx", int(max_seqlen))) == int(max_seqlen))
    )
    if pre_hit:
        mxs_key = (int(pre["far_mx"]) + int(rel_ext)) if int(pre.get("tot", 0)) > 0 else 0
    else:
        mxs_key = None if (max_seqlen is None or not need_bwd) else int(max_seqlen)
    key = ("far_inplace", int(N), int(rel_ext), mxs_key, pb, pc, bool(need_bwd))
    st = globals().get("CACHE_STATS")
    if key in _BOUNDS_CACHE:
        if st is not None:
            st["far_hits"] += 1
        return _BOUNDS_CACHE[key]
    if st is not None:
        st["far_hits" if pre_hit else "far_misses"] += 1
    if (pb or pc) and (int(N) <= int(rel_ext) or (mxs_key is not None and mxs_key <= int(rel_ext))):
        _BOUNDS_CACHE[key] = None
        return None
    mx = max(min(int(mxs_key if mxs_key is not None else N), int(N)) - int(rel_ext), 1)     # FA3 grid bound: no doc is longer than mxs_key
    if pb:
        cu_q, cu_k, used = _PBF.far_desc_cu(cu_seqlens, doc_start.device, int(N), int(rel_ext))
        _BOUNDS_CACHE[key] = res = (cu_q, cu_k, used, mx, None)
        return res
    with torch.inference_mode(False), torch.no_grad():
        src_cu = cu_seqlens.clone() if cu_seqlens.is_inference() else cu_seqlens
        src_ds = doc_start.clone() if doc_start.is_inference() else doc_start
        cu = src_cu.to(device=doc_start.device, dtype=torch.int32)
        cu_k = cu.clamp(max=N).contiguous()
        cu_q = (cu_k + rel_ext).clamp(max=N).contiguous()
        used = (cu_k[1:] - cu_k[:-1] - rel_ext).clamp(min=0).contiguous()
        idx = torch.arange(N, device=doc_start.device, dtype=torch.int32)
        far_rows = (idx - src_ds.to(torch.int32)) >= rel_ext
    _BOUNDS_CACHE[key] = res = (cu_q, cu_k, used, mx, far_rows)
    return res


def _far_fwd_inplace(q, k, v, cu_q, cu_k, used, mx, win_left, fa, need_bwd: bool = True):
    """out [N, H, HD] and lse [H, N]; rows outside the far field hold whatever FA3 left there (masked by far_rows)."""
    pack_gqa = False if (InklingAttnFused.FAR_PACK_GQA is None and not need_bwd) else InklingAttnFused.FAR_PACK_GQA
    o, lse = fa._flash_attn_forward(
        q, k, v, None, None, None, None, cu_q, cu_k, None, used, used, mx, mx,
        None, None, None, None, None, None, None, None, None, q.shape[-1] ** -0.5,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=pack_gqa, sm_margin=0)[:2]
    return o, lse[:, :q.shape[0]]


def _far_bwd_inplace(do, q, k, v, out, lse_t, cu_q, cu_k, used, mx, win_left, fa, empty_alloc=False):
    """Far-field grads at full size: rows outside the far field are either 0 (`zeros_like`) or masked out by
    `far_inplace_grad_add_3` (`empty_alloc=True`, avoiding 3 full-tensor HBM zero-fills)."""
    if empty_alloc:
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    else:
        dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
    fa._flash_attn_backward(do, q, k, v, out, lse_t, cu_q, cu_k, used, used, mx, mx,
                            dq, dk, dv, q.shape[-1] ** -0.5, True, win_left, 0, 0.0,
                            bool(_SR20.FA3_DETERMINISTIC), 0)
    return dq, dk, dv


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


def _far_backend(qf):
    if InklingAttnFused.FAR_BACKEND == "torch":
        return None
    ok = qf.is_cuda and qf.dtype in (torch.bfloat16, torch.float16) and qf.shape[-1] in (64, 96, 128, 192, 256)
    fa = _fa3_iface() if ok else None
    if fa is None and InklingAttnFused.FAR_BACKEND == "fa3":
        raise RuntimeError("FAR_BACKEND='fa3' but FA3 is unavailable for these inputs")
    return fa


def _far_fwd(qf, kf, vf, cu_f, mx, win_left):
    fa = _far_backend(qf)
    if fa is None:
        return _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left)
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, qf.shape[-1] ** -0.5,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=0)[:2]
    return o, lse


def _far_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left):
    fa = _far_backend(qf)
    if fa is None:
        return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left)
    dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    fa._flash_attn_backward(do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
                            dq, dk, dv, qf.shape[-1] ** -0.5, True, win_left, 0, 0.0, False, 0)
    return dq, dk, dv


_STOCK_BAND_FWD = _band_fwd


def _call_band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, need_lse: bool = True):
    args = (q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext)
    if not need_lse:
        if _band_fwd is not _STOCK_BAND_FWD:
            if (getattr(_band_fwd, "_accepts_need_lse", False)
                    or getattr(_band_fwd, "_supports_skip_lse", False)
                    or getattr(getattr(_band_fwd, "__code__", None), "co_argcount", 0) >= 12):
                return _band_fwd(*args, need_lse=False)
            return _band_fwd(*args)
        _pick = globals().get("_gl_pick")
        if _pick is not None:
            fn = _pick("fwd", args)
            if getattr(fn, "_accepts_need_lse", False) or getattr(fn, "_supports_skip_lse", False):
                return fn(*args, need_lse=False)
            return fn(*args)
    return _band_fwd(*args)


def _attn_fwd(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
              cu_seqlens=None, max_seqlen=None, need_bwd=True):
    """Forward of the band (+ far field). Returns out, lse, the tensors backward needs, and the band config."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    r = rel_states.to(q.dtype).contiguous()
    P = rel_proj_w.float().contiguous()                     # [REL, DR]
    sinks_f = sinks.float().contiguous()
    A = InklingAttnFused
    far = None
    fa = None
    b_sliding, b_window = is_sliding, window
    if A.SPLIT_FAR and (not is_sliding or window > rel_ext):
        if A.FAR_INPLACE and cu_seqlens is not None:
            fa = _far_backend(q)
        if fa is None:
            far = _far_index(doc_start, doc_end, rel_ext)
        b_sliding, b_window = True, rel_ext                 # band = lags < rel_ext (exact: bias is 0 beyond)
    if A.BIAS_MODE not in ("tile", "hyb"):
        raise ValueError(f"BIAS_MODE {A.BIAS_MODE!r}: this module has 'tile' and 'hyb' only")
    saved_far, far_cfg = (), None
    if fa is not None:
        desc = _far_desc(doc_start, doc_end, cu_seqlens, q.shape[0], rel_ext, max_seqlen, need_bwd=need_bwd)
        if desc is None:
            out, lse = _call_band_fwd(
                q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, need_lse=bool(need_bwd),
            )
        elif A.A3_PARTC_BWD and _SR20.ENABLE_SR20_A3:
            cu_q, cu_k, used, mx, far_rows = desc
            win_left = -1 if not is_sliding else window - rel_ext - 1
            out, lse, lse_hn, s1_used = _SR20.run_inplace_band_and_far_fwd(
                fa, _band_fwd, (q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext),
                q, k, v, cu_q, cu_k, used, far_rows, mx, win_left, rel_ext, A.FAR_PACK_GQA,
                part_b=bool(A.A3_PARTB_FUSED), doc_start=doc_start, need_bwd=bool(need_bwd),
            )
            if need_bwd:
                if A.A3_PARTB_FUSED and lse_hn is not None:
                    saved_far = (cu_q, cu_k, used, lse_hn)
                    far_cfg = (mx, win_left, bool(s1_used), "inplace_pbc")
                else:
                    saved_far = (cu_q, cu_k, used)
                    far_cfg = (mx, win_left, bool(s1_used), "inplace_pc")
        else:
            out, lse = _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext)
            cu_q, cu_k, used, mx, far_rows = desc
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f = _far_fwd_inplace(q, k, v, cu_q, cu_k, used, mx, win_left, fa, need_bwd=need_bwd)
            if A.A3_PARTB_FUSED:
                out, lse, lse_hn = _PBF.far_merge_inplace(
                    out, lse, o_f, lse_f, doc_start, rel_ext, save_lse_t=bool(need_bwd),
                )
                saved_far = (cu_q, cu_k, used, lse_hn) if need_bwd else ()
                far_cfg = (mx, win_left, "inplace_pb")
            else:
                lse_ft = lse_f.t()
                lse_t = torch.logaddexp(lse, lse_ft)
                o_m = out.float() * torch.exp(lse - lse_t)[..., None] + o_f.float() * torch.exp(lse_ft - lse_t)[..., None]
                out = torch.where(far_rows[:, None, None], o_m.to(q.dtype), out)
                lse = torch.where(far_rows[:, None], lse_t, lse)
                saved_far = (cu_q, cu_k, used)
                far_cfg = (mx, win_left, "inplace")
    else:
        out, lse = _call_band_fwd(
            q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext,
            need_lse=bool(need_bwd or (far is not None)),
        )
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f = _far_fwd(q[idx_q], k[idx_k], v[idx_k], cu_f, mx, win_left)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_f.t())
            o_m = out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None] + \
                o_f.float() * torch.exp(lse_f.t() - lse_t)[..., None]
            out[idx_q] = o_m.to(q.dtype)
            lse[idx_q] = lse_t
            saved_far = (idx_q, idx_k, cu_f)
            far_cfg = (mx, win_left)
    saved = (q, k, v, r, P, sinks_f, saved_far) if need_bwd else None
    return out, lse, saved, far_cfg, b_sliding, b_window


class InklingAttnFused(torch.autograd.Function):
    # (BM, BN, num_warps, num_stages), one tile per kernel. sm_90 spills (ptxas, sm90_check.py): fwd 64x64 w8 none;
    # dq 32x32 w4 none (64x64 spills ~400 B/thread in the bias path); dkv 32x64 w8 32 B (as data_ref_v2's bwd tile)
    FWD_TILE = (64, 64, 8, 2)
    DQ_TILE = (32, 32, 4, 2)
    DKV_TILE = (32, 64, 8, 2)
    BWD_TILE = DKV_TILE           # data_ref_v2 attribute name, not read here
    N_SLOTS = 64
    DP_MODE = 1                   # "tile" dq: 1 = d rel_proj carried between key tiles (needs BM == BN), 0 = v1 strips
    # 1 = skip all masking on tiles wholly inside one document, the causal triangle and window. Same math either way;
    # on H100 (job 3) 0 is faster: sliding-layer fwd 3.68 vs 4.27 ms, fwd+bwd 14.0 vs 14.6 ms at N 32768
    MASK_SPLIT = 0
    NOBIAS = 0                    # benchmark attribution only (drops the bias: different math)
    # far-field split for windows wider than rel_ext (full-attention layers): True | False; backend auto | fa3 | torch
    # ("auto" uses FA3 for bf16/fp16 CUDA inputs with a supported head dim when it loads, else the exact dense torch
    # reference, which is only meant for tests; "fa3" raises instead of falling back)
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    FAR_ADD_FP32 = False          # True: data_ref_v2's fp32 round trip for adding the far-field grads
    FAR_INPLACE = False           # Off at import; enabled via set_a3_enabled(True) / set_kernel_set('gd_a2_a3' | 'gd_a3')
    FAR_PACK_GQA = None           # FA3 forward pack_gqa for the in-place far field (None = FA3's heuristic)
    A3_PARTB_FUSED = False        # sr-46 A3 Part B v3: 0-atomic 4096-bf16/CTA far_merge + bwd_prep + far_grad_add3
    A3_BWD_EMPTY = False          # sr-46 A3 Part B: empty_like unzeroed buffers (masked by far_grad_add3)
    A3_PARTC_BWD = False          # sr-20 A3 Part C v3.1: 0-scratch Hopper single_slice b1_4d + short-doc skip
    # band bias, always computed in the tile; its gradient: "tile" = d rel_states in registers and d rel_proj through
    # slot-striped fp32 atomics, "hyb" = d rel_logits stored densely ([N, H, REL] in r's dtype), dr / dP by two matmuls
    BIAS_MODE = "tile"
    # Gluon band kernels (sr72_attn_gl: bias by a shared-memory address skew instead of tl.gather), each checked
    # against v3 at first use; GL_TILE = (BM, BN, num_warps), GL_TOL = (rms, max) relative error bounds of the check
    GL_FWD = True
    GL_DQ = True
    GL_DKV = True
    GL2 = True
    GL_HP = 1       # gl2p (query heads of one KV group per CTA): off, slower than gl2 on H100 (job 9)
    GL_TILE = (64, 64, 4)
    GL_TOL = (2e-2, 1e-1)
    GL2H = True     # gl2h candidates (gl2 with per-row mask bounds)
    GL2S = True     # gl2s dkv candidate (separate dK / dV CTAs)
    GL128 = True    # sr-53 zero-spill 8-warp/SM HD=128 candidates (gl2h_tf, gl2p_tf, dq_w8, dkv_w8)
    GL_DQ128 = True  # Area A2 Part A (sr-53): 2-CTA/SM zero-spill HD=128 dq candidates (dq_2cta_hp1/2/4)
    GL_DKV_A2 = True  # Area A2 Part B (sr-70): plug-in HD=128 dkv candidates via register_a2_candidate("dkv", ...)
    GL_FWD_A2 = True  # Area A2 Part C (sr-19): plug-in HD=128 fwd candidates via register_a2_candidate("fwd", ...)
    A2_FORCE_DQ = None
    A2_LOCKED_DQ_BY_GQA = {8: 'dq_tmap_hp4', 4: 'dq_tmap_hp4', 2: 'dq_tmap_hp2', 1: 'dq_tma_hp1'}
    GL_REPS = 5     # timed calls per candidate in _gl_check

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int, cu_seqlens=None, max_seqlen=None):
        need_bwd = (not torch.is_inference_mode_enabled()) and any(ctx.needs_input_grad[:6])
        out, lse, saved, far_cfg, b_sliding, b_window = _attn_fwd(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, cu_seqlens,
            max_seqlen, need_bwd=need_bwd)
        if need_bwd:
            q, k, v, r, P, sinks_f, saved_far = saved
            ctx.far = far_cfg
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
            ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        dev_ctx = torch.cuda.device(q.device) if q.is_cuda else contextlib.nullcontext()
        with dev_ctx:
            is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
            A = InklingAttnFused
            if A.A3_PARTB_FUSED:
                do, delta, dsinks = _PBF.bwd_prep_do_delta_dsinks(dout, out, sinks_f, lse, q.dtype, s_dtype)
            else:
                do = dout.to(q.dtype).contiguous()
                delta = (do.float() * out.float()).sum(-1).contiguous()
                dsinks = (-torch.exp(sinks_f - lse) * delta).to(s_dtype)
            if ctx.far is not None and ctx.far[-1] in ("inplace_pbc", "inplace_pc"):
                mx, win_left, s1_used, tag = ctx.far
                if tag == "inplace_pbc":
                    cu_q, cu_k, used, lse_hn = saved_far
                else:
                    cu_q, cu_k, used = saved_far
                    lse_hn = None
                dq, dk, dv, dr, dP = _SR20.run_inplace_band_and_far_bwd(
                    _far_backend(q), _band_bwd,
                    (do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext),
                    do, q, k, v, out, lse, cu_q, cu_k, used, mx, win_left, rel_ext,
                    part_b=bool(A.A3_PARTB_FUSED),
                    empty_alloc=bool(A.A3_BWD_EMPTY) and (not A.FAR_ADD_FP32),
                    far_add_fp32=bool(A.FAR_ADD_FP32),
                    lse_hn=lse_hn,
                    single_slice_fwd=s1_used,
                    doc_start=doc_start,
                    doc_end=doc_end,
                )
                return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks, None, None, None, None, None, None, None
            dq, dk, dv, dr, dP = _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window,
                                           rel_ext)
            if ctx.far is not None and ctx.far[-1] == "inplace_pb":
                cu_q, cu_k, used, lse_hn = saved_far
                mx, win_left, _ = ctx.far
                use_empty = bool(A.A3_BWD_EMPTY) and (not A.FAR_ADD_FP32)
                dq_f, dk_f, dv_f = _far_bwd_inplace(do, q, k, v, out, lse_hn, cu_q, cu_k, used, mx,
                                                    win_left, _far_backend(q), empty_alloc=use_empty)
                if A.FAR_ADD_FP32 or dq_f.dtype != dq.dtype:
                    N = q.shape[0]
                    idx = torch.arange(N, device=doc_start.device, dtype=torch.int32)
                    q_m = (idx - doc_start.to(torch.int32)) >= int(rel_ext)
                    kv_m = (doc_end.to(torch.int32).clamp(max=N) - idx) > int(rel_ext)
                    if bool(q_m.any()):
                        dq[q_m] = (dq[q_m].float() + dq_f[q_m].float()).to(q.dtype)
                    if bool(kv_m.any()):
                        dk[kv_m] = (dk[kv_m].float() + dk_f[kv_m].float()).to(k.dtype)
                        dv[kv_m] = (dv[kv_m].float() + dv_f[kv_m].float()).to(v.dtype)
                else:
                    dq, dk, dv = _PBF.far_inplace_grad_add_3(dq, dk, dv, dq_f, dk_f, dv_f, doc_start, doc_end, rel_ext)
            elif ctx.far is not None and ctx.far[-1] == "inplace":
                cu_q, cu_k, used = saved_far
                mx, win_left, _ = ctx.far
                dq_f, dk_f, dv_f = _far_bwd_inplace(do, q, k, v, out, lse.t().contiguous(), cu_q, cu_k, used, mx,
                                                    win_left, _far_backend(q))
                if A.FAR_ADD_FP32 or dq_f.dtype != dq.dtype:
                    dq = (dq.float() + dq_f.float()).to(q.dtype)
                    dk = (dk.float() + dk_f.float()).to(k.dtype)
                    dv = (dv.float() + dv_f.float()).to(v.dtype)
                else:
                    dq.add_(dq_f)
                    dk.add_(dk_f)
                    dv.add_(dv_f)
            elif ctx.far is not None:
                idx_q, idx_k, cu_f = saved_far
                mx, win_left = ctx.far
                dq_f, dk_f, dv_f = _far_bwd(do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                                            lse[idx_q].t().contiguous(), cu_f, mx, win_left)
                if A.FAR_ADD_FP32 or dq_f.dtype != dq.dtype:
                    dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
                    dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
                    dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
                else:   # idx_q / idx_k rows are unique, so each sum is rounded once either way
                    dq.index_add_(0, idx_q, dq_f.to(dq.dtype))
                    dk.index_add_(0, idx_k, dk_f.to(dk.dtype))
                    dv.index_add_(0, idx_k, dv_f.to(dv.dtype))
            return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks, None, None, None, None, None, None, None

# ------------------------------------------------------------------ selectable legacy v2_base (nanotb/463) attention

@triton.jit
def _v2_tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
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
def _v2_fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE, RL,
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
                bias, _, _ = _v2_tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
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
def _v2_bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, RL, DRL,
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
                bias, pseg, pm = _v2_tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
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
def _v2_bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV, RL,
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
                    bias, _, _ = _v2_tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
             mask=mask_n[:, None])
    tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


def _v2_rel_logits(r, P):
    """BIAS_MODE 'mat': dense [N, H, REL] bias in the input dtype (what the reference kernel materializes)."""
    return torch.nn.functional.linear(r, P.to(r.dtype)).contiguous()


def _v2_band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    out = torch.empty_like(q)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    rl = _v2_rel_logits(r, P) if mat else r
    _v2_fwd_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST)
    return out, lse


def _v2_band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat):
    """Gradients of the band part given the softmax statistics of the whole row (lse, delta = rowsum(do * out))."""
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    NS = InklingAttnFusedV2Base.N_SLOTS
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dr = torch.empty_like(r)
    dense = mat or InklingAttnFusedV2Base.BIAS_MODE == "hyb"
    if mat:
        rl = _v2_rel_logits(r, P)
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
    _v2_bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, rl, drl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=dense and not mat, **common)
    if dense and not mat:
        rl = r
    _v2_bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, **common)
    if dense:
        del rl
        dr = torch.matmul(drl, P.to(drl.dtype))                                    # [N, H, DR]
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()   # [REL, DR]
        return dq, dk, dv, dr, dP
    return dq, dk, dv, dr, dps.sum(0)


def _v2_attn_fwd(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
    """Exact data_ref_v2 (`nanotb/463`, sr-30) forward of the band (+ far field)."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    r = rel_states.to(q.dtype).contiguous()
    P = rel_proj_w.float().contiguous()
    sinks_f = sinks.float().contiguous()
    A = InklingAttnFusedV2Base
    far = None
    b_sliding, b_window = is_sliding, window
    if A.SPLIT_FAR and (not is_sliding or window > rel_ext):
        far = _far_index(doc_start, doc_end, rel_ext)
        b_sliding, b_window = True, rel_ext
    mat = A.BIAS_MODE == "mat"
    out, lse = _v2_band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, A.FWD_TILE, mat)
    saved_far, far_cfg = (), None
    if far is not None:
        idx_q, idx_k, cu_f, mx = far
        win_left = -1 if not is_sliding else window - rel_ext - 1
        o_f, lse_f = _far_fwd(q[idx_q], k[idx_k], v[idx_k], cu_f, mx, win_left)
        lse_b = lse[idx_q]
        lse_t = torch.logaddexp(lse_b, lse_f.t())
        o_m = out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None] + \
            o_f.float() * torch.exp(lse_f.t() - lse_t)[..., None]
        out[idx_q] = o_m.to(q.dtype)
        lse[idx_q] = lse_t
        saved_far = (idx_q, idx_k, cu_f)
        far_cfg = (mx, win_left)
    return out, lse, (q, k, v, r, P, sinks_f, saved_far), far_cfg, b_sliding, b_window, mat


class InklingAttnFusedV2Base(torch.autograd.Function):
    """Selectable legacy `v2_base` (`nanotb/463`, BIAS_MODE='hyb') attention kernel set."""
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    BIAS_MODE = "hyb"

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int):
        out, lse, saved, far_cfg, b_sliding, b_window, mat = _v2_attn_fwd(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext)
        if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():
            q, k, v, r, P, sinks_f, saved_far = saved
            ctx.far = far_cfg
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
            ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
            ctx.tile = InklingAttnFusedV2Base.BWD_TILE
            ctx.mat = mat
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dP = _v2_band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window,
                                          rel_ext, ctx.tile, ctx.mat)
        if ctx.far is not None:
            idx_q, idx_k, cu_f = saved_far
            mx, win_left = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                                        lse[idx_q].t().contiguous(), cu_f, mx, win_left)
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None


KERNEL_SET = "gd_joint_opt"
ACTIVE_ATTN_CLS = InklingAttnFused
A3_KERNEL_SETS = ("gd_a3", "gd_a2_a3", "gd_a2_a4_a3")
PRE_A3_KERNEL_SETS = ("gd_joint_opt", "gd_joint_opt_base", "gd_g1", "gd_g1h128", "gd_a2", "gd_a2_a4")


def set_a3_enabled(enabled: bool) -> None:
    """Toggle Area A3 (`Part A` unpacked FA3 + `Part B v3` 0-atomic Triton + `Part C v3.1` Hopper dispatch)."""
    global _BOUNDS_OWNER
    on = bool(enabled)
    InklingAttnFused.FAR_INPLACE = on
    InklingAttnFused.A3_PARTB_FUSED = on
    InklingAttnFused.A3_BWD_EMPTY = on
    InklingAttnFused.A3_PARTC_BWD = on
    _SR20.ENABLE_SR20_A3 = on
    _PBF.USE_V2 = True
    _PBF.USE_V3 = True
    _SR20.ENABLE_BWD_SCRATCH = False
    _SR20.ENABLE_DUAL_FWD = False
    _SR20.AUTOTUNE_HOPPER = False
    _BOUNDS_CACHE.clear()
    _BOUNDS_OWNER = (None, None, -1, -1)
    _SR20._BWD_PLAN_CACHE.clear()
    _SR20._FWD_PLAN_CACHE.clear()
    _SR20._BWD_SCRATCH.clear()


def set_kernel_set(kernel_set: str) -> str:
    """Switch kernel sets while keeping all pre-A3 sets untouched until an A3 set (`gd_a3`, `gd_a2_a3`, `gd_a2_a4_a3`) is selected."""
    global KERNEL_SET, ACTIVE_ATTN_CLS
    _set_a2 = globals().get("set_a2_attn_mode")
    if kernel_set in A3_KERNEL_SETS:
        InklingAttnFused.SPLIT_FAR = True
        InklingAttnFused.BIAS_MODE = "tile"
        InklingAttnFused.FAR_ADD_FP32 = False
        set_a3_enabled(True)
        if _set_a2 is not None:
            _set_a2("a2" if kernel_set in ("gd_a2_a3", "gd_a2_a4_a3") else "gd_g1h128")
        KERNEL_SET = kernel_set
        ACTIVE_ATTN_CLS = InklingAttnFused
    elif kernel_set in PRE_A3_KERNEL_SETS:
        InklingAttnFused.SPLIT_FAR = True
        InklingAttnFused.BIAS_MODE = "tile"
        InklingAttnFused.FAR_ADD_FP32 = False
        set_a3_enabled(False)
        if _set_a2 is not None:
            if kernel_set in ("gd_a2", "gd_a2_a4"):
                _set_a2("a2")
            elif kernel_set in ("gd_g1", "gd_g1h128", "gd_joint_opt"):
                _set_a2("gd_g1h128")
            else:
                _set_a2("gd_joint_opt")
        KERNEL_SET = kernel_set
        ACTIVE_ATTN_CLS = InklingAttnFused
    elif kernel_set == "v2_base":
        set_a3_enabled(False)
        InklingAttnFusedV2Base.SPLIT_FAR = True
        InklingAttnFusedV2Base.BIAS_MODE = "hyb"
        KERNEL_SET = "v2_base"
        ACTIVE_ATTN_CLS = InklingAttnFusedV2Base
    else:
        raise ValueError(
            f"Unknown kernel_set {kernel_set!r}; expected one of {A3_KERNEL_SETS + PRE_A3_KERNEL_SETS + ('v2_base',)}"
        )
    return KERNEL_SET


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       cu_seqlens=None, max_seqlen=None):
    if KERNEL_SET == "v2_base":
        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            return _v2_attn_fwd(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext)[0]
        return InklingAttnFusedV2Base.apply(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        # scoring / eval: no autograd node, nothing saved for backward (safe under torch.inference_mode)
        return _attn_fwd(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                         cu_seqlens, max_seqlen, need_bwd=False)[0]
    return InklingAttnFused.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, cu_seqlens,
        max_seqlen
    )


try:
    import sr70_a2_dkv as _SR70_A2_DKV  # noqa: F401
except ModuleNotFoundError as _e:
    if _e.name != "sr70_a2_dkv":
        raise
    _SR70_A2_DKV = None
try:
    import sr19_a2_fwd as _SR19_A2_FWD  # noqa: F401
except ModuleNotFoundError as _e:
    if _e.name != "sr19_a2_fwd":
        raise
    _SR19_A2_FWD = None
