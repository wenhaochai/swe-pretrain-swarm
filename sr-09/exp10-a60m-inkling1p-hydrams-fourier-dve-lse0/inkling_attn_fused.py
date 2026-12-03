"""Inkling attention with in-tile relative-lag bias, zero-atomic `hyb` backward, and FA3 far-field split.

Builds on `sr-72/d-inkling-fourier@f8a32998` / `sr-72/d-inkling-attn@a3f0ccec` with:
  - Defaults `SPLIT_FAR = True` and `BIAS_MODE = "hyb"` (0 atomics, 0 inverse gather, cuBLAS Tensor-Core `dr`/`dP`)
  - Signature-inspected Hopper FlashAttention-3 wrapper supporting both `hd = 64` and `hd = 128`
  - Fast vectorized PyTorch reference fallback on CPU (`not q.is_cuda` and `TRITON_INTERPRET != "1"`)
  - `no_grad` fast path skipping backward tensor retention during dev scoring & SWA/PEMA tournament
"""
from __future__ import annotations

import builtins
import os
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

if HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1":
    try:
        import numpy as _np
        import triton.runtime.interpreter as _ti

        class _Int(builtins.int):
            def __new__(cls, x=0, *a):
                if isinstance(x, _np.ndarray):
                    x = x.reshape(-1)[0]
                return builtins.int(x, *a)

        _ti.int = _Int
    except Exception:
        pass


def inkling_attn_cpu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    rel_proj_w: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    """Exact per-document vectorized PyTorch reference for CPU training/scoring (`0` cross-doc leakage)."""
    N, H, HD = q.shape
    if N == 0:
        return torch.empty_like(q)
    KV = k.shape[1]
    rep = H // KV
    scale = HD ** -0.5
    out = torch.empty((N, H, HD), dtype=torch.float32, device=q.device)
    P_f = rel_proj_w.float()  # [REL, DR]
    cu = torch.unique(torch.cat([doc_start[:1], doc_end])).tolist()
    for a, b in zip(cu[:-1], cu[1:]):
        if b <= a:
            continue
        L = b - a
        qs = q[a:b].float()                                      # [L, H, HD]
        ks = k[a:b].float().repeat_interleave(rep, dim=1)        # [L, H, HD]
        vs = v[a:b].float().repeat_interleave(rep, dim=1)        # [L, H, HD]
        rs = rel_states[a:b].float()                             # [L, H, DR]
        sk = sinks[a:b].float().transpose(0, 1).unsqueeze(-1)    # [H, L, 1]

        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale    # [H, L, L]
        idx = torch.arange(L, device=q.device)
        lag = idx[:, None] - idx[None, :]                        # [L, L]
        in_rel = (lag >= 0) & (lag < rel_ext)
        max_lag = min(L, rel_ext)
        if max_lag > 0:
            # rel_logits: [L, H, max_lag] -> [H, L, max_lag]
            rl = torch.matmul(rs, P_f[:max_lag].t()).permute(1, 0, 2)
            lag_clamped = lag.clamp(min=0, max=max_lag - 1).unsqueeze(0).expand(H, L, L)
            bias = torch.gather(rl, 2, lag_clamped)
            scores = scores + torch.where(in_rel.unsqueeze(0), bias, torch.zeros_like(scores))

        valid = lag >= 0
        if is_sliding:
            valid = valid & (lag < window)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        scores_with_sink = torch.cat([scores, sk], dim=-1)       # [H, L, L + 1]
        probs = torch.softmax(scores_with_sink, dim=-1)[..., :L]
        out[a:b] = torch.einsum("hqk,khd->qhd", probs, vs)
    return out.to(q.dtype)


if HAS_TRITON:
    @triton.jit
    def _tile_bias(r, P_ptr, m0, n0, REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                   LAGW: tl.constexpr):
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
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
                if MAT:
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
            for g in range(0, GQA):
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


_BOUNDS_CACHE: dict = {}
_BOUNDS_OWNER = (None, None, -1, -1)


def _ensure_bounds_owner(doc_start: torch.Tensor, doc_end: torch.Tensor) -> None:
    global _BOUNDS_OWNER
    ver_s, ver_e = doc_start._version, doc_end._version
    if not (_BOUNDS_OWNER[0] is doc_start and _BOUNDS_OWNER[1] is doc_end
            and _BOUNDS_OWNER[2] == ver_s and _BOUNDS_OWNER[3] == ver_e):
        _BOUNDS_CACHE.clear()
        _BOUNDS_OWNER = (doc_start, doc_end, ver_s, ver_e)


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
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
        drl = torch.zeros_like(rl)
        dps = dr
    elif dense:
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
        dr = torch.matmul(drl, P.to(drl.dtype))
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()
        return dq, dk, dv, dr, dP
    return dq, dk, dv, dr, dps.sum(0)


_FA3_IFACE = None
_FLASH_SPEC_CACHE: dict = {}


def _fa3_iface():
    """Load Hopper `flash-attn3` (`kernels-community/flash-attn3` v1) once per process."""
    global _FA3_IFACE
    if _FA3_IFACE is not None:
        return _FA3_IFACE or None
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


def _exec_flash_fwd(kind: str, iface, qf, kf, vf, cu_f, mx: int, win_left: int, scale: float):
    if kind == "fa3":
        o, lse = iface._flash_attn_forward(
            qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None,
            int(mx), int(mx), None, None, None, None, None, None, None, None, None, float(scale),
            causal=True, window_size_left=int(win_left), window_size_right=0,
            attention_chunk=0, softcap=0.0, num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        return o, lse, None, None
    kw = {"scale": float(scale)}
    if int(win_left) >= 0:
        kw["window_size_left"] = int(win_left)
        kw["window_size_right"] = 0
    o, lse, rng_s, off_s, _ = torch.ops.aten._flash_attention_forward(
        qf, kf, vf, cu_f, cu_f, int(mx), int(mx), 0.0, True, False, **kw
    )
    return o, lse, rng_s, off_s


def _exec_flash_bwd(
    kind: str, iface, do_f, qf, kf, vf, out_f, lse_ht, lse_is_ht: bool,
    cu_f, mx: int, win_left: int, scale: float, rng_s, off_s,
):
    lse_arg = lse_ht.contiguous() if lse_is_ht else lse_ht.t().contiguous()
    if kind == "fa3":
        dq = torch.empty_like(qf)
        dk = torch.empty_like(kf)
        dv = torch.empty_like(vf)
        iface._flash_attn_backward(
            do_f, qf, kf, vf, out_f, lse_arg,
            cu_f, cu_f, None, None, int(mx), int(mx),
            dq, dk, dv, float(scale), True, int(win_left), 0, 0.0, False, 0,
        )
        return dq, dk, dv
    kw = {"scale": float(scale)}
    if int(win_left) >= 0:
        kw["window_size_left"] = int(win_left)
        kw["window_size_right"] = 0
    return torch.ops.aten._flash_attention_backward(
        do_f, qf, kf, vf, out_f, lse_arg,
        cu_f, cu_f, int(mx), int(mx), 0.0, True, rng_s, off_s, **kw
    )


def _get_verified_flash_spec(device: torch.device, H: int, KV: int, hd_qk: int, use_window: bool):
    """One-time cached numerical self-verification (`fwd` + merged-`LSE` `bwd`) of Hopper FA3 -> ATen Flash2."""
    if device.type != "cuda" or os.environ.get("TRITON_INTERPRET") == "1":
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), int(H), int(KV), int(hd_qk), bool(use_window))
    if key in _FLASH_SPEC_CACHE:
        return _FLASH_SPEC_CACHE[key]

    hd_val = 64 if hd_qk >= 64 else hd_qk
    sm_scale = float(hd_val) ** -0.5
    total_q = 64 if int(H) != 64 else 96
    test_win = 17 if use_window else -1
    g = torch.Generator(device=device).manual_seed(20261203)
    q_t = torch.randn((total_q, H, hd_qk), device=device, dtype=torch.bfloat16, generator=g)
    k_t = torch.randn((total_q, KV, hd_qk), device=device, dtype=torch.bfloat16, generator=g)
    v_hd = torch.randn((total_q, KV, hd_val), device=device, dtype=torch.bfloat16, generator=g)
    v_t = F.pad(v_hd, (0, hd_qk - hd_val)).contiguous() if hd_qk > hd_val else v_hd
    out_near = torch.randn((total_q, H, hd_val), device=device, dtype=torch.bfloat16, generator=g)
    lse_near_ht = (torch.randn((H, total_q), device=device, dtype=torch.float32, generator=g) * 1.5 + 2.0)
    dout_hd = torch.randn((total_q, H, hd_val), device=device, dtype=torch.bfloat16, generator=g)
    cu_t = torch.tensor([0, 29, total_q], device=device, dtype=torch.int32)
    max_t = total_q - 29

    with torch.enable_grad():
        qf = q_t.float().detach().requires_grad_(True)
        kf = k_t.float().detach().requires_grad_(True)
        vf = v_hd.float().detach().requires_grad_(True)
        gqa = H // KV
        outs, lses = [], []
        for a, b in ((0, 29), (29, total_q)):
            M_d = b - a
            ke = kf[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else kf[a:b]
            ve = vf[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else vf[a:b]
            sc = torch.einsum("mhd,nhd->hmn", qf[a:b], ke) * sm_scale
            idx = torch.arange(M_d, device=device)
            diff = idx[:, None] - idx[None, :]
            valid = (diff >= 0) & (diff <= test_win) if test_win >= 0 else (diff >= 0)
            sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
            lse_d = torch.logsumexp(sc, dim=-1)
            p_d = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_d.unsqueeze(-1)), 0.0)
            outs.append(torch.einsum("hmn,nhd->mhd", p_d, ve))
            lses.append(lse_d)
        out_band = torch.cat(outs, dim=0)
        lse_band_ht = torch.cat(lses, dim=1)
        lse_ref_ht = torch.logaddexp(lse_near_ht, lse_band_ht)
        w_n = torch.exp(lse_near_ht - lse_ref_ht).t().unsqueeze(-1)
        w_b = torch.exp(lse_band_ht - lse_ref_ht).t().unsqueeze(-1)
        out_ref = out_near.float() * w_n + out_band * w_b
        dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (qf, kf, vf), grad_outputs=dout_hd.float())

    iface = _fa3_iface() if hd_qk in (64, 96, 128, 192, 256) else None
    cands = ([("fa3", iface)] if iface is not None else []) + [("aten", None)]
    for kind, mod_iface in cands:
        try:
            out_f, lse_raw, rng_s, off_s = _exec_flash_fwd(
                kind, mod_iface, q_t, k_t, v_t, cu_t, max_t, test_win, sm_scale
            )
            if lse_raw.shape == (H, total_q):
                lse_is_ht = True
                lse_ht = lse_raw.float()
            elif lse_raw.shape == (total_q, H):
                lse_is_ht = False
                lse_ht = lse_raw.t().float()
            else:
                continue
            lse_tot_ht = torch.logaddexp(lse_near_ht, lse_ht)
            w_n = torch.exp(lse_near_ht - lse_tot_ht).t().unsqueeze(-1)
            w_b = torch.exp(lse_ht - lse_tot_ht).t().unsqueeze(-1)
            out_tot_hd = (out_near.float() * w_n + out_f[..., :hd_val].float() * w_b).to(torch.bfloat16)
            do_pad = F.pad(dout_hd, (0, hd_qk - hd_val)).contiguous() if hd_qk > hd_val else dout_hd.contiguous()
            out_pad = F.pad(out_tot_hd, (0, hd_qk - hd_val)).contiguous() if hd_qk > hd_val else out_tot_hd.contiguous()
            dq_b, dk_b, dv_b = _exec_flash_bwd(
                kind, mod_iface, do_pad, q_t, k_t, v_t, out_pad, lse_tot_ht, lse_is_ht,
                cu_t, max_t, test_win, sm_scale, rng_s, off_s,
            )
            err_out = float((out_tot_hd.float() - out_ref).abs().max().item())
            err_lse = float((lse_tot_ht - lse_ref_ht).abs().max().item())
            err_dq = float((dq_b.float() - dq_ref).abs().max().item())
            err_dk = float((dk_b.float() - dk_ref).abs().max().item())
            err_dv = float((dv_b[..., :hd_val].float() - dv_ref).abs().max().item())
            if err_out < 3e-2 and err_lse < 2e-2 and max(err_dq, err_dk, err_dv) < 8e-2:
                spec = (kind, mod_iface, bool(lse_is_ht), rng_s, off_s)
                _FLASH_SPEC_CACHE[key] = spec
                return spec
        except Exception:
            continue

    _FLASH_SPEC_CACHE[key] = None
    return None


def _far_index(doc_start, doc_end, rel_ext):
    _ensure_bounds_owner(doc_start, doc_end)
    key = ("far", int(rel_ext))
    if key in _BOUNDS_CACHE:
        return _BOUNDS_CACHE[key]
    cu = torch.unique(torch.cat([doc_start, doc_end]))
    s, e = cu[:-1].long(), cu[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    cu_f = torch.nn.functional.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32)
    tot = int(cu_f[-1].item())
    mx = int(lens.max().item()) if lens.numel() else 0
    if tot == 0:
        _BOUNDS_CACHE[key] = None
        return None
    pos = torch.arange(tot, device=doc_start.device) - torch.repeat_interleave(cu_f[:-1].long(), lens, output_size=tot)
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    _BOUNDS_CACHE[key] = res = (idx_k + rel_ext, idx_k, cu_f, mx)
    return res


def _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale=None):
    T, H, HD = qf.shape
    rep = H // kf.shape[1]
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    scale = HD ** -0.5 if scale is None else scale
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        if b <= a:
            continue
        qs = qf[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        sc = sc.masked_fill(bad, float("-inf"))
        lse[:, a:b] = torch.logsumexp(sc, -1)
        out[a:b] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
    return out.to(qf.dtype), lse


def _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale=None):
    T, H, HD = qf.shape
    KV = kf.shape[1]
    rep = H // KV
    dq = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    dk = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    dv = torch.zeros(T, KV, HD, dtype=torch.float32, device=qf.device)
    scale = HD ** -0.5 if scale is None else scale
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
        if b <= a:
            continue
        qs, dos = qf[a:b].float(), do_f[a:b].float()
        ks, vs = kf[a:b].float().repeat_interleave(rep, 1), vf[a:b].float().repeat_interleave(rep, 1)
        sc = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        lag = torch.arange(b - a, device=qf.device)[:, None] - torch.arange(b - a, device=qf.device)[None, :]
        bad = (lag < 0) | ((lag > win_left) if win_left >= 0 else torch.zeros_like(lag, dtype=torch.bool))
        p = torch.exp(sc.masked_fill(bad, float("-inf")) - lse_f[:, a:b, None])
        delta = (dos * out_f[a:b].float()).sum(-1).transpose(0, 1)
        dp = torch.einsum("qhd,khd->hqk", dos, vs)
        ds = p * (dp - delta[..., None]) * scale
        dq[a:b] = torch.einsum("hqk,khd->qhd", ds, ks)
        dk[a:b] = torch.einsum("hqk,qhd->khd", ds, qs).view(b - a, KV, rep, HD).sum(2)
        dv[a:b] = torch.einsum("hqk,qhd->khd", p, dos).view(b - a, KV, rep, HD).sum(2)
    return dq, dk, dv


def _far_backend(qf, kf, win_left: int):
    if InklingAttnFused.FAR_BACKEND == "torch":
        return None
    ok = qf.is_cuda and qf.dtype in (torch.bfloat16, torch.float16) and qf.shape[-1] in (64, 96, 128, 192, 256)
    spec = _get_verified_flash_spec(qf.device, qf.shape[1], kf.shape[1], qf.shape[-1], int(win_left) >= 0) if ok else None
    if spec is None and InklingAttnFused.FAR_BACKEND == "fa3":
        raise RuntimeError("FAR_BACKEND='fa3' but verified Flash backend is unavailable for these inputs")
    return spec


def _far_fwd(qf, kf, vf, cu_f, mx, win_left, scale=None):
    scale = qf.shape[-1] ** -0.5 if scale is None else scale
    spec = _far_backend(qf, kf, win_left)
    if spec is None:
        return _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale)
    kind, iface, lse_is_ht, _, _ = spec
    qf_c, kf_c, vf_c = qf.contiguous(), kf.contiguous(), vf.contiguous()
    o, lse_raw, _, _ = _exec_flash_fwd(kind, iface, qf_c, kf_c, vf_c, cu_f, mx, win_left, scale)
    lse_ht = lse_raw.float() if lse_is_ht else lse_raw.t().float().contiguous()
    return o, lse_ht


def _far_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale=None):
    scale = qf.shape[-1] ** -0.5 if scale is None else scale
    spec = _far_backend(qf, kf, win_left)
    if spec is None:
        return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale)
    kind, iface, lse_is_ht, rng_s, off_s = spec
    return _exec_flash_bwd(
        kind, iface, do_f.contiguous(), qf.contiguous(), kf.contiguous(), vf.contiguous(),
        out_f.contiguous(), lse_f, lse_is_ht, cu_f, mx, win_left, scale, rng_s, off_s,
    )


class InklingAttnFused(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    BIAS_MODE = "hyb"

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        A = InklingAttnFused
        far = None
        b_sliding, b_window = is_sliding, window
        if A.SPLIT_FAR and (not is_sliding or window > rel_ext):
            far = _far_index(doc_start, doc_end, rel_ext)
            b_sliding, b_window = True, rel_ext
        mat = A.BIAS_MODE == "mat"
        out, lse = _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, A.FWD_TILE, mat)
        saved_far = ()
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
            ctx.far = (mx, win_left)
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
            idx_q, idx_k, cu_f = saved_far
            mx, win_left = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                                        lse[idx_q].t().contiguous(), cu_f, mx, win_left)
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext):
    if not HAS_TRITON or (not q.is_cuda and os.environ.get("TRITON_INTERPRET") != "1"):
        return inkling_attn_cpu_ref(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
        )
    if not torch.is_grad_enabled():
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        r_c = rel_states.to(q_c.dtype).contiguous()
        P_c = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        A = InklingAttnFused
        far = None
        b_sliding, b_window = is_sliding, window
        if A.SPLIT_FAR and (not is_sliding or window > rel_ext):
            far = _far_index(doc_start, doc_end, rel_ext)
            b_sliding, b_window = True, rel_ext
        mat = A.BIAS_MODE == "mat"
        out, lse = _band_fwd(q_c, k_c, v_c, r_c, P_c, sinks_f, doc_start, doc_end, b_sliding, b_window, rel_ext, A.FWD_TILE, mat)
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else window - rel_ext - 1
            o_f, lse_f = _far_fwd(q_c[idx_q], k_c[idx_k], v_c[idx_k], cu_f, mx, win_left)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_f.t())
            o_m = out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None] + \
                o_f.float() * torch.exp(lse_f.t() - lse_t)[..., None]
            out[idx_q] = o_m.to(q_c.dtype)
        return out
    return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                                  rel_ext)
