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
CACHE_STATS = {"bounds_hits": 0, "bounds_misses": 0, "far_hits": 0, "far_misses": 0}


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


def preseed_bounds_cache(doc_start, doc_end, entries: dict):
    """Pre-populate `_BOUNDS_CACHE` for `(doc_start, doc_end)` (Area A11 zero-sync hook)."""
    _ensure_bounds_owner(doc_start, doc_end)
    _BOUNDS_CACHE.update(entries)


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    """kv_lo[q block] (first kv token, floored to BN) and q_hi[kv block] (one past the last query token)."""
    _ensure_bounds_owner(doc_start, doc_end)
    key = (int(N), bool(is_sliding), int(window), int(BM), int(BN))
    cached = _BOUNDS_CACHE.get(key)
    if cached is not None:
        CACHE_STATS["bounds_hits"] += 1
        return cached
    CACHE_STATS["bounds_misses"] += 1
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


@triton.jit
def _cast_flip_pb_bf16_k(P_ptr, Out_ptr, sp0, sp1, rel_ext, DR: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    offs_r = pid * BR + tl.arange(0, BR)
    offs_d = tl.arange(0, DR)
    mask = offs_r < rel_ext
    src_r = (rel_ext - 1) - offs_r
    vals = tl.load(P_ptr + src_r[:, None] * sp0 + offs_d[None, :] * sp1, mask=mask[:, None], other=0.0)
    tl.store(Out_ptr + offs_r[:, None] * DR + offs_d[None, :], vals.to(tl.bfloat16), mask=mask[:, None])


def _prep_pb_rev_bf16(P: torch.Tensor) -> torch.Tensor:
    """Unified 1-pass cast+reverse `P [REL, DR]` -> contiguous `pb_rev [REL, DR]` (bf16) shared across fwd/dq/dkv."""
    if (not P.is_cuda) or P.ndim != 2 or P.numel() == 0:
        return P.flip(0).to(torch.bfloat16).contiguous()
    rel_ext, dr = P.shape
    if dr != 16 or rel_ext <= 0:
        return P.flip(0).to(torch.bfloat16).contiguous()
    out = torch.empty((rel_ext, dr), dtype=torch.bfloat16, device=P.device)
    br = 256
    _cast_flip_pb_bf16_k[(triton.cdiv(rel_ext, br),)](
        P, out, P.stride(0), P.stride(1), rel_ext, DR=16, BR=br, num_warps=4, num_stages=1,
    )
    return out


# ------------------------------------------------------------------ band entry points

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


def _band_fwd_a1(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse=True):
    return _A1_FWD.band_fwd_a1(
        q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext,
        block_bounds_fn=_block_bounds, need_lse=need_lse)


_band_fwd_a1._accepts_need_lse = True
_band_fwd_a1._supports_skip_lse = True


def _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    args = (q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext)
    fn = _gl_pick("fwd", args)
    if not need_lse and (getattr(fn, "_accepts_need_lse", False) or getattr(fn, "_supports_skip_lse", False)):
        return fn(*args, need_lse=False)
    return fn(*args)


_band_fwd._accepts_need_lse = True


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


# ---- Area A1 (head_dim 64) dq candidates: a1, a2, and warp-specialized 2D-TMA ws ----

def _dq_a1(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, cfg=(0, 1, 64, 1)):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0:
        raise ValueError(f"dq_a1 requires HD=64, DR=16, H%KV==0; got HD={HD}, DR={DR}, H={H}, KV={KV}")
    BM, BN, NW = A.GL_TILE
    lim, asy, n_slots, dsb = cfg
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _A1._bwd_dq_kernel_a1[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, LIM=lim, ASYNC=asy, DPH=1, TB=1, DSB=dsb, num_warps=NW)
    return dq, dr, dps.sum(0)


_A1_FNS = {}


def _dq_a1_cfg(cfg):
    """the A1 dq at one (LIM, ASYNC, n_slots, DSB) config, named after it (the _gl_pick log and the A/B picks)"""
    fn = _A1_FNS.get(cfg)
    if fn is None:
        def fn(*args):
            return _dq_a1(*args, cfg=cfg)
        fn.__name__ = "_dq_a1_l%da%ds%dd%d" % cfg
        _A1_FNS[cfg] = fn
        globals()[fn.__name__] = fn
    return fn


def _dq_a2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, cfg=(1, 1, 0, 0)):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0:
        raise ValueError(f"dq_a2 requires HD=64, DR=16, H%KV==0; got HD={HD}, DR={DR}, H={H}, KV={KV}")
    BM, BN, NW = A.GL_TILE
    im, qov, dpa, dqa, dpv, n_slots = tuple(cfg) + (0, 64)[len(cfg) - 4:]
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _A1._bwd_dq_kernel_a2[(triton.cdiv(N, BM), H)](
        q, k, v, r, P.to(torch.bfloat16).contiguous(), do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, LAGW=2 * BN,
        NW=NW, IM=im, QOV=qov, DPA=dpa, DQA=dqa, DPV=dpv, num_warps=NW)
    return dq, dr, dps.sum(0)


def _dq_a2_cfg(cfg):
    """the A1 dq a2 kernel at one (IM, QOV, DPA, DQA) config, named after it"""
    fn = _A1_FNS.get(("a2",) + tuple(cfg))
    if fn is None:
        def fn(*args):
            return _dq_a2(*args, cfg=cfg)
        fn.__name__ = "_dq_a2_i%dq%dp%dd%d" % tuple(cfg[:4]) + ("v%ds%d" % tuple(cfg[4:]) if len(cfg) > 4 else "")
        _A1_FNS[("a2",) + tuple(cfg)] = fn
        globals()[fn.__name__] = fn
    return fn


_WS_PROBE = {}


def _ws_probe(dev, shape):
    """the WS dq's first launch per GPU and problem shape (H, KV, DR, REL, WINDOW, IS_SLIDING) runs in a child process
    (sr72_dqws_probe.py) with a timeout when WS_PROBE_S > 0; when WS_PROBE_S <= 0 (default for PTX-verified TMA=1 WS),
    runs directly in-process gated by _gl_check parity + GL_STRESS bitwise relaunch."""
    if InklingAttnFused.WS_PROBE_S <= 0:
        return (None, "in-process")
    key = (dev,) + tuple(shape)
    res = _WS_PROBE.get(key)
    if res is None:
        import os
        import subprocess
        import sys
        if os.environ.get("SR72_WS_PROBE_CHILD") == "1":
            res = (None, "child")
        else:
            here = os.path.dirname(os.path.abspath(__file__))
            probe_py = os.path.join(here, "sr72_dqws_probe.py")
            if not os.path.isfile(probe_py):
                res = (set(), "missing sr72_dqws_probe.py")
            else:
                try:
                    out = subprocess.run([sys.executable, probe_py, str(dev)]
                                         + [str(x) for x in shape], cwd=here,
                                         env=dict(os.environ, SR72_WS_PROBE_CHILD="1"), capture_output=True, text=True,
                                         timeout=InklingAttnFused.WS_PROBE_S)
                    ok = set()
                    for line in out.stdout.splitlines():
                        if line.startswith("WS_CFG_OK "):
                            ok.add(tuple(int(x) for x in line.split()[1:]))
                    msg = f"rc={out.returncode} " + " ".join((out.stdout + out.stderr).split())[-400:]
                    res = (ok, msg)
                except subprocess.TimeoutExpired as e:
                    part = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
                    res = (set(), f"timeout after {InklingAttnFused.WS_PROBE_S} s, last: " + " ".join(part.split())[-200:])
        _gl_say(f"[gl] dq ws probe cuda:{dev} {shape}: ok={sorted(res[0]) if res[0] is not None else 'child'} "
                f"({res[1]})")
        _WS_PROBE[key] = res
    return res


def _dq_ws(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, cfg=(2, 240)):
    A = InklingAttnFused
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 64 or DR != 16 or H % KV != 0 or N < 512:
        raise ValueError(f"dq_ws requires HD=64, DR=16, H%KV==0, N>=512; got HD={HD}, DR={DR}, H={H}, KV={KV}, N={N}")
    BM, BN, _ = A.GL_TILE
    nst, cregs, dpv, tm = tuple(cfg) + (0, 0)[len(cfg) - 2:]
    if not tm:
        raise ValueError(f"ws dq requires tm=1 (Hopper TMA producer); got cfg={cfg}")
    if H % 2 != 0:
        raise RuntimeError(f"ws dq: odd H {H}")
    odd_gqa = ((H // KV) % 2) != 0
    if odd_gqa and nst != 2:
        raise ValueError(f"ws dq odd GQA {H // KV} requires nst=2 (SMEM <= 227 KiB); got cfg={cfg}")
    if rel_ext % 64 or (is_sliding and window % 64):
        raise RuntimeError(f"ws dq: REL {rel_ext} / window {window} not a multiple of 64")
    ok, msg = _ws_probe(q.device.index, (H, KV, DR, rel_ext, window, int(bool(is_sliding))))
    if ok is not None and tuple(cfg) not in ok:
        raise RuntimeError(f"ws dq probe: {msg[-180:]}")
    n_slots = 64
    kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    dq, dr = torch.empty_like(q), torch.empty_like(r)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    kk, vv = k, v
    if tm:      # TMA producer: K / V as [N, KV * HD] views, rel_proj reversed in 1 fused Triton pass
        from triton.experimental.gluon.language import NVMMASharedLayout
        from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
        if k.stride(2) != 1 or k.stride(1) != HD or (k.stride(0) & 7) or (k.data_ptr() & 15):
            k = k.contiguous()
        if v.stride() != k.stride() or (v.data_ptr() & 15):
            v = v.contiguous()
            if v.stride() != k.stride():
                k = k.contiguous()
        lay = NVMMASharedLayout(128, 16)
        kk = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], lay)
        vv = TensorDescriptor(v, [N, KV * HD], [v.stride(0), 1], [BN, HD], lay)
        pb = TensorDescriptor(_prep_pb_rev_bf16(P), [rel_ext, DR], [DR, 1], [2 * BN, DR], NVMMASharedLayout(32, 16))
    else:
        pb = P if P.dtype == torch.bfloat16 and P.is_contiguous() else P.to(torch.bfloat16).contiguous()
    if odd_gqa:
        _A1_WS._ws_dq_anygqa_kernel[(triton.cdiv(N, BM), H // 2)](
            q, kk, vv, r, pb, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, n_slots,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window if is_sliding else 64, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=2 * BN, NST=nst, CREGS=cregs, DPV=dpv, num_warps=4)
    else:
        _A1_WS._ws_dq_kernel[(triton.cdiv(N, BM), H // 2)](
            q, kk, vv, r, pb, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, n_slots,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window if is_sliding else 64, IS_SLIDING=is_sliding,
            BM=BM, BN=BN, LAGW=2 * BN, NST=nst, CREGS=cregs, DPV=dpv, TMA=tm, num_warps=4)
    return dq, dr, dps.sum(0)


def _dq_ws_cfg(cfg):
    fn = _A1_FNS.get(("ws",) + tuple(cfg))
    if fn is None:
        def fn(*args):
            return _dq_ws(*args, cfg=cfg)
        fn.__name__ = "_dq_ws_s%dr%d" % tuple(cfg[:2]) + "".join("%s%d" % kv for kv in zip("vt", cfg[2:]))
        _A1_FNS[("ws",) + tuple(cfg)] = fn
        globals()[fn.__name__] = fn
    return fn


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


# ---- Area A2 (head_dim 128) wrappers (sr-72 gl2h/gl2s + sr-53 gl128/dq128) ----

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


# ------------------------------------------------------------------ Gluon (sm_90 wgmma) band kernels (A1 hd=64 & A2 hd=128)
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
try:        # A1 dq at head_dim 64 (sr72_attn_dq64): gl2's dq with a one-bound mask and overlapped wgmmas
    import sr72_attn_dq64 as _A1
except Exception as _e:  # noqa: BLE001
    _A1 = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " a1: " + repr(_e)[:200]
try:        # A1 dq at head_dim 64, warp-specialized (sr72_attn_dqws): two heads per CTA share a K / V / PB ring
    import sr72_attn_dqws as _A1_WS
except Exception as _e:  # noqa: BLE001
    _A1_WS = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " a1_ws: " + repr(_e)[:200]
try:        # A1 Part C (sr-08): HD=64 multi-head KV-sharing + 2D TMA / 2-CTA async wgmma forward kernels
    import sr08_attn_fwd64 as _A1_FWD
except Exception as _e:  # noqa: BLE001
    _A1_FWD = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " a1_fwd: " + repr(_e)[:200]
try:        # A1 Part B (sr-45): HD=64 SM90 Hopper dkv kernels (2-CTA s3, gqa4 ovlp, 2D TMA lag80, WS)
    import sr45_attn_dkv64 as _DKV64
except Exception as _e:  # noqa: BLE001
    _DKV64 = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " dkv64: " + repr(_e)[:200]
try:        # A2 gl2h / gl2s: head_dim 128 variants
    import sr72_attn_gl2h as _GL2H
except Exception as _e:  # noqa: BLE001
    _GL2H = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " gl2h: " + repr(_e)[:200]
try:        # A2 sr-53 zero-spill 8-warp/SM head_dim 128 variants (gl2h_tf, gl2p_tf, dq_w8, dkv_w8)
    import sr53_attn_gl128 as _GL128
except Exception as _e:  # noqa: BLE001
    _GL128 = None
    _GL_IMPORT_ERR = (_GL_IMPORT_ERR or "") + " gl128: " + repr(_e)[:200]
try:        # A2 Part A (sr-53): 2-CTA/SM zero-spill kv-ring + GQA-packed backward dq kernels for head_dim 128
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
    """Switch HD=128 / HD=64 band-attention candidate set dynamically without recompiling model blocks."""
    A = InklingAttnFused
    A.A2_FORCE_DQ = None
    A.A2_FORCE_FWD = None
    A.A2_FORCE_DKV = None
    A.A2_EXTRAS_DQ = True
    extra_dq_names = {n for n, _ in _A2_EXTRA_CANDS.get("dq", ())}
    if mode in ("gd_joint_opt", "v3", "gd_g1", "gd_a1", "a1", "gd_a1_a2", "a1_a2"):
        configure_named_kernel_set(mode)
        return
    elif mode == "gd_g1h128":
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL_HD128 = True
        A.GL2 = True
        A.GL2H = True
        A.GL2S = True
        A.GL128 = True
        A.GL_DQ128 = False
        A.GL_DKV_A2 = False
        A.GL_FWD_A2 = False
    elif mode == "gd_a2":
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL_HD128 = True
        A.GL2 = True
        A.GL2H = True
        A.GL2S = True
        A.GL128 = True
        A.GL_DQ128 = True
        A.A2_EXTRAS_DQ = False
        A.GL_DKV_A2 = True
        A.A2_FORCE_DKV = ("s70_n4m32",)
        A.GL_FWD_A2 = True
        A.A2_FORCE_FWD = ("sr19_tma_ss_pipe_lag80_gqa4_w4", "sr19_tma_ss_pipe_thalf_w4")
    elif mode == "a2":
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL_HD128 = True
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
    ) or mode in extra_dq_names:
        A.GL_FWD = True
        A.GL_DQ = True
        A.GL_DKV = True
        A.GL_HD128 = True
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
                     _band_fwd_gl2h_tf, _band_fwd_gl2p_tf, _band_fwd_a1),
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
    k = args[2] if op != "fwd" else args[1]
    r = args[4] if op != "fwd" else args[3]
    is_sliding, window, rel_ext = args[-3:]
    n_bucket = 0 if q.shape[0] < 512 else (1 if q.shape[0] < 16384 else 2)
    key = (op, bool(is_sliding), int(window), int(rel_ext), tuple(q.shape[1:]), int(k.shape[1]), int(r.shape[-1]), n_bucket)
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
    if torch.cuda.is_current_stream_capturing():
        return impls[2] if _GL2 is not None and A.GL2 else impls[0]
    try:
        with torch.no_grad():
            if op == "fwd":
                q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext = args
            else:
                do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext = args
            N, H, HD = q.shape
            DR = r.shape[-1]
            if HD not in (64, 128) or (HD == 128 and not getattr(A, "GL_HD128", True)) or DR % 16 or H % k.shape[1] or (H // k.shape[1]) % A.GL_HP:
                return impls[0]
            is128 = (HD == 128)
            gqa = H // k.shape[1]
            gqa_even = (gqa % 2 == 0)
            cand_specs = [
                ("gl", impls[1], _GL, True),
                ("gl2", impls[2], _GL2, A.GL2),
                ("gl2p", impls[3] if len(impls) > 3 else None, _GL2, A.GL_HP > 1),
                ("gl2h", impls[4], _GL2H, is128 and A.GL2H),
            ]
            if op == "fwd":
                if is128:
                    cand_specs += [
                        ("gl2h_tf", impls[5], _GL128, A.GL128 and DR == 16),
                        ("gl2p_tf", impls[6], _GL128, A.GL128 and DR == 16 and gqa_even),
                    ]
                    if A.GL_FWD_A2:
                        _ff = getattr(A, "A2_FORCE_FWD", None)
                        for _en, _ef in _A2_EXTRA_CANDS["fwd"]:
                            if _ff is None or _en in _ff:
                                cand_specs.append((_en, _ef, True, True))
                elif A.A1_FWD and _A1_FWD is not None and _A1_FWD.can_run_fwd64(q, k, r):
                    get_f64 = getattr(_A1_FWD, "get_fwd64_candidates", None)
                    if callable(get_f64):
                        for _fn_nm, _fn_cb in get_f64(q, k, v, r, is_sliding, window, rel_ext):
                            cand_specs.append((_fn_nm, _fn_cb, _A1_FWD, True))
                    else:
                        cand_specs.append(("a1_fwd", impls[7], _A1_FWD, True))
            elif op == "dq":
                if is128:
                    force_dq = getattr(A, "A2_FORCE_DQ", None)
                    if force_dq is not None:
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
                        for _en, _ef in _A2_EXTRA_CANDS["dq"]:
                            cand_specs.append((_en, _ef, True, force_dq == _en and A.GL_DQ128 and DR == 16))
                    else:
                        _lk = getattr(A, "A2_LOCKED_DQ_BY_GQA", {}).get(gqa)
                        def _dq_on(nm: str, ok_gqa: bool) -> bool:
                            _lk_ok = (_lk is None) or (nm in _lk if isinstance(_lk, tuple) else nm == _lk)
                            return bool(is128 and A.GL_DQ128 and DR == 16 and ok_gqa and _lk_ok)
                        cand_specs += [
                            ("dq_w8", impls[5], _GL128, A.GL128 and DR == 16),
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
                        if A.GL_DQ128 and getattr(A, "A2_EXTRAS_DQ", True):
                            for _en, _ef in _A2_EXTRA_CANDS["dq"]:
                                cand_specs.append((_en, _ef, True, True))
                else:
                    cand_specs += [("a1:%d%d/%d/%d" % c, _dq_a1_cfg(c), _A1, True) for c in (A.A1_DQ or ())]
                    cand_specs += [("a2:" + "".join(map(str, c[:5])) + ("/%d" % c[5] if len(c) > 5 else ""),
                                    _dq_a2_cfg(c), _A1, True) for c in (A.A2_DQ or ())]
                    if N >= 512:
                        cand_specs += [("ws:" + "/".join(map(str, c)), _dq_ws_cfg(c), _A1_WS, True)
                                       for c in (A.WS_DQ or ())]
            else:
                if is128:
                    cand_specs += [
                        ("gl2s", impls[5], _GL2H, A.GL2S),
                        ("dkv_w8", impls[6], _GL128, A.GL128 and DR == 16),
                    ]
                    if A.GL_DKV_A2:
                        _fd = getattr(A, "A2_FORCE_DKV", None)
                        for _en, _ef in _A2_EXTRA_CANDS["dkv"]:
                            if _fd is None or _en in _fd:
                                cand_specs.append((_en, _ef, True, True))
                elif A.A1_DKV and A.GL_DKV64 and _DKV64 is not None:
                    for _dn, _df in _DKV64.get_dkv64_candidates(H, k.shape[1], HD):
                        cand_specs.append((_dn, _df, _DKV64, True))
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
            reps = max(1, int(A.GL_REPS_A2 if is128 else A.GL_REPS))
            best, best_ms = impls[0], _ms(lambda: impls[0](*args), reps)
            msg = f"[gl] {op} sl={int(is_sliding)} w={window} N={N} bias_x{sc:.0f} ms v3={best_ms:.2f}"
            for name, f in cands:
                try:
                    got = f(*ca)
                    errs = [_cmp(g, rr) for g, rr in zip(got, ref)]
                    ok = all(rms < A.GL_TOL[0] and mx < A.GL_TOL[1] for rms, mx in errs)
                    if ok and op == "fwd" and (getattr(f, "_accepts_need_lse", False) or getattr(f, "_supports_skip_lse", False)):
                        nl_out, nl_lse = f(*ca, need_lse=False)
                        if nl_lse is not None or not torch.equal(got[0], nl_out):
                            ok = False
                    st = ""
                    if not is128 and A.GL_STRESS:
                        n_st = min(int(A.GL_STRESS), 16) if N < 512 else int(A.GL_STRESS)
                        bad, worst = 0, 0.0
                        for _ in range(n_st):
                            again = f(*ca)
                            for g0, g1 in zip(got[:2], again[:2]):
                                if not torch.equal(g0, g1):
                                    bad += 1
                                    worst = max(worst, (g1.float() - g0.float()).abs().nan_to_num(1e30).max().item())
                        st = f" st={bad}/{n_st}" + (f"/{worst:.1e}" if bad else "")
                        ok = ok and (bad == 0)
                    elif is128 and ok and op == "dq" and getattr(A, "GL_DQ_STRESS", 0) > 0:
                        bad = 0
                        for _ in range(A.GL_DQ_STRESS):
                            ag = f(*ca)
                            if (not torch.equal(got[0], ag[0])) or (not torch.equal(got[1], ag[1])):
                                bad += 1
                                break
                        st = f" det={bad}/{A.GL_DQ_STRESS}"
                        ok = ok and (bad == 0)
                    t = _ms(lambda: f(*args), reps)
                    es = " ".join(f"{n}={rms:.1e}/{mx:.1e}" for n, (rms, mx) in zip(names, errs))
                    msg += f" | {name} {'OK' if ok else 'MISMATCH'} {es}{st} ms={t:.2f}"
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
        CACHE_STATS["far_hits"] += 1
        return _BOUNDS_CACHE[key]
    CACHE_STATS["far_misses"] += 1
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



def _attn_fwd(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
              need_saved: bool = True):
    """Forward of the band (+ far field). Returns out, lse, the tensors backward needs, and the band config."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    r = rel_states.to(q.dtype).contiguous()
    P = rel_proj_w.float().contiguous()                     # [REL, DR]
    sinks_f = sinks.float().contiguous()
    A = InklingAttnFused
    far = None
    b_sliding, b_window = is_sliding, window
    if A.SPLIT_FAR and (not is_sliding or window > rel_ext):
        far = _far_index(doc_start, doc_end, rel_ext)
        b_sliding, b_window = True, rel_ext                 # band = lags < rel_ext (exact: bias is 0 beyond)
    if A.BIAS_MODE not in ("tile", "hyb"):
        raise ValueError(f"BIAS_MODE {A.BIAS_MODE!r}: this module has 'tile' and 'hyb' only")
    need_lse = bool((far is not None) or (need_saved and not torch.is_inference_mode_enabled()))
    out, lse = _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, need_lse=need_lse)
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
    saved = (q, k, v, r, P, sinks_f, saved_far) if need_saved else ()
    return out, lse, saved, far_cfg, b_sliding, b_window


class InklingAttnFused(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    DQ_TILE = (32, 32, 4, 2)
    DKV_TILE = (32, 64, 8, 2)
    BWD_TILE = DKV_TILE
    N_SLOTS = 64
    DP_MODE = 1
    MASK_SPLIT = 0
    NOBIAS = 0
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    FAR_ADD_FP32 = False
    BIAS_MODE = "tile"
    GL_FWD = True
    GL_DQ = True
    GL_DKV = True
    GL2 = True
    GL_HP = 1
    GL_TILE = (64, 64, 4)
    GL_TOL = (2e-2, 1e-1)
    # Area A1 (HD == 64: sr-45 lead, sr-08 Part C, sr-72 Part A handover)
    A1_DQ = ()
    A2_DQ = ((1, 1, 0, 1), (1, 1, 0, 1, 0, 128))
    WS_DQ = ((2, 240, 0, 1), (2, 240, 1, 1), (3, 240, 0, 1), (4, 240, 0, 1))
    GL_STRESS = 8
    WS_PROBE_S = 0
    GL_DKV64 = True
    A1_FWD = True
    A1_DKV = True
    GL_REPS = 8
    # Area A2 (HD == 128: sr-53 lead, sr-70 Part B, sr-19 Part C)
    GL_HD128 = True
    GL2H = True
    GL2S = True
    GL128 = True
    GL_DQ128 = True
    GL_DKV_A2 = True
    GL_FWD_A2 = True
    A2_FORCE_DQ = None
    A2_LOCKED_DQ_BY_GQA = {8: "dq_tmap_hp4", 4: "dq_tmap_hp4", 2: "dq_tmap_hp2", 1: "dq_tma_hp1"}
    GL_DQ_STRESS = 32
    GL_REPS_A2 = 5

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int):
        need_saved = bool(torch.is_grad_enabled() and not torch.is_inference_mode_enabled())
        out, lse, saved, far_cfg, b_sliding, b_window = _attn_fwd(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
            need_saved=need_saved)
        if need_saved:
            q, k, v, r, P, sinks_f, saved_far = saved
            ctx.far = far_cfg
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
            ctx.cfg = (b_sliding, b_window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dP = _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window,
                                       rel_ext)
        if ctx.far is not None:
            idx_q, idx_k, cu_f = saved_far
            mx, win_left = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                                        lse[idx_q].t().contiguous(), cu_f, mx, win_left)
            if InklingAttnFused.FAR_ADD_FP32 or dq_f.dtype != dq.dtype:
                dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
                dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
                dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
            else:
                dq.index_add_(0, idx_q, dq_f.to(dq.dtype))
                dk.index_add_(0, idx_k, dk_f.to(dk.dtype))
                dv.index_add_(0, idx_k, dv_f.to(dv.dtype))
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None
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

_DEFAULT_A1_DQ = ()
_DEFAULT_A2_DQ = ((1, 1, 0, 1), (1, 1, 0, 1, 0, 128))
_DEFAULT_WS_DQ = ((2, 240, 0, 1), (2, 240, 1, 1), (3, 240, 0, 1), (4, 240, 0, 1))

# Pre-register all A1 fwd / dq / dkv closures & candidate symbols at module scope so Area A11
# (`sr64_startup_compile.import_gl_state_names`) can resolve them via `getattr` on ranks 1..7.
for _c_init in ((0, 0, 64, 1),):
    _dq_a1_cfg(_c_init)
for _c_init in _DEFAULT_A2_DQ:
    _dq_a2_cfg(_c_init)
for _c_init in ((2, 240), (3, 240), *_DEFAULT_WS_DQ):
    _dq_ws_cfg(_c_init)
if _A1_FWD is not None:
    for _f_init in getattr(_A1_FWD, "_DIRECT_MAP", {}).values():
        globals()[_f_init.__name__] = _f_init
if _DKV64 is not None:
    for _h_init, _kv_init in ((8, 2), (12, 4)):
        for _, _f_init in _DKV64.get_dkv64_candidates(_h_init, _kv_init, 64):
            globals()[_f_init.__name__] = _f_init


def configure_named_kernel_set(name: str) -> str:
    """Explicit multi-kernel-set selector for ladder / A-B harnesses (`v2_base`, `v3`, `gd_g1`, `gd_g1h128`, `gd_a1`, `gd_a2`, `gd_a1_a2`)."""
    global KERNEL_SET, ACTIVE_ATTN_CLS
    A = InklingAttnFused
    ks = (name or "gd_a1_a2").strip()
    if ks == "v2_base":
        InklingAttnFusedV2Base.SPLIT_FAR = True
        InklingAttnFusedV2Base.BIAS_MODE = "hyb"
        KERNEL_SET = "v2_base"
        ACTIVE_ATTN_CLS = InklingAttnFusedV2Base
        _GL_STATE.clear()
        return KERNEL_SET
    A.SPLIT_FAR = True
    A.BIAS_MODE = "tile"
    A.FAR_ADD_FP32 = False
    ACTIVE_ATTN_CLS = A
    A.A2_FORCE_DQ = A.A2_FORCE_FWD = A.A2_FORCE_DKV = None
    A.A2_EXTRAS_DQ = True
    if ks in ("v3", "gd_joint_opt"):
        A.GL_FWD = A.GL_DQ = A.GL_DKV = False
    elif ks == "gd_g1":
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.GL2 = True
        A.GL_HD128 = False
        A.A1_FWD = A.A1_DKV = A.GL_DKV64 = False
        A.A1_DQ = A.A2_DQ = A.WS_DQ = ()
        A.GL_DQ128 = A.GL_DKV_A2 = A.GL_FWD_A2 = False
    elif ks == "gd_g1h128":
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.GL2 = A.GL_HD128 = A.GL2H = A.GL2S = A.GL128 = True
        A.A1_FWD = A.A1_DKV = A.GL_DKV64 = False
        A.A1_DQ = A.A2_DQ = A.WS_DQ = ()
        A.GL_DQ128 = A.GL_DKV_A2 = A.GL_FWD_A2 = False
    elif ks in ("gd_a1", "a1"):
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.GL2 = True
        A.GL_HD128 = False
        A.A1_FWD = A.A1_DKV = A.GL_DKV64 = True
        A.A1_DQ, A.A2_DQ, A.WS_DQ = _DEFAULT_A1_DQ, _DEFAULT_A2_DQ, _DEFAULT_WS_DQ
        A.GL_DQ128 = A.GL_DKV_A2 = A.GL_FWD_A2 = False
    elif ks in ("gd_a2", "a2"):
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.GL2 = A.GL_HD128 = A.GL2H = A.GL2S = A.GL128 = True
        A.A1_FWD = A.A1_DKV = A.GL_DKV64 = False
        A.A1_DQ = A.A2_DQ = A.WS_DQ = ()
        A.GL_DQ128 = A.GL_DKV_A2 = A.GL_FWD_A2 = True
    elif ks in ("gd_a1_a2", "a1_a2"):
        A.GL_FWD = A.GL_DQ = A.GL_DKV = True
        A.GL2 = A.GL_HD128 = A.GL2H = A.GL2S = A.GL128 = True
        A.A1_FWD = A.A1_DKV = A.GL_DKV64 = True
        A.A1_DQ, A.A2_DQ, A.WS_DQ = _DEFAULT_A1_DQ, _DEFAULT_A2_DQ, _DEFAULT_WS_DQ
        A.GL_DQ128 = A.GL_DKV_A2 = A.GL_FWD_A2 = True
    else:
        raise ValueError(f"Unknown named kernel_set {name!r}")
    KERNEL_SET = "gd_joint_opt"
    _GL_STATE.clear()
    return ks


def set_kernel_set(kernel_set: str) -> str:
    """Switch between `'gd_joint_opt'` (default, sr-72 v3 BIAS_MODE='tile') and `'v2_base'` (`nanotb/463`, 'hyb')."""
    global KERNEL_SET, ACTIVE_ATTN_CLS
    if kernel_set == "gd_joint_opt":
        InklingAttnFused.SPLIT_FAR = True
        InklingAttnFused.BIAS_MODE = "tile"
        InklingAttnFused.FAR_ADD_FP32 = False
        KERNEL_SET = "gd_joint_opt"
        ACTIVE_ATTN_CLS = InklingAttnFused
    elif kernel_set == "v2_base":
        InklingAttnFusedV2Base.SPLIT_FAR = True
        InklingAttnFusedV2Base.BIAS_MODE = "hyb"
        KERNEL_SET = "v2_base"
        ACTIVE_ATTN_CLS = InklingAttnFusedV2Base
    elif kernel_set in ("v3", "gd_g1", "gd_g1h128", "gd_a1", "a1", "gd_a2", "a2", "gd_a1_a2", "a1_a2"):
        configure_named_kernel_set(kernel_set)
    else:
        raise ValueError(f"Unknown kernel_set {kernel_set!r}; expected 'gd_joint_opt' or 'v2_base'")
    return KERNEL_SET


try:
    import a12_infer_attn as _A12_INFER
except Exception:  # noqa: BLE001
    _A12_INFER = None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       cu_seqlens=None, max_seqlen=None):
    if KERNEL_SET == "v2_base":
        if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
            return _v2_attn_fwd(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext)[0]
        return InklingAttnFusedV2Base.apply(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )
    if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():
        if _A12_INFER is not None and getattr(_A12_INFER, "ENABLE_A12_PARTB", False):
            return _A12_INFER.inkling_attn_infer_fwd(
                q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                InklingAttnFused,
                lambda *a: _attn_fwd(*a, need_saved=False),
                _far_index, _far_fwd,
            )
        return _attn_fwd(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, need_saved=False
        )[0]
    return InklingAttnFused.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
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
try:
    import sr53_a2_dq_w6 as _SR53_A2_DQ_W6  # noqa: F401
except ModuleNotFoundError as _e:
    if _e.name != "sr53_a2_dq_w6":
        raise
    _SR53_A2_DQ_W6 = None
