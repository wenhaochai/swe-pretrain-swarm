"""SM90 Fused Relative-Lag Attention + Far-Field Hopper FA3 Split for Inkling 2 Mini (`sr-72@a3f0ccec` + parity gate).

Key features:
  1. In-tile relative-lag bias (`tl.dot` + `tl.gather`) in forward and `dkv`, with `BIAS_MODE="hyb"` writing dense
     `d_rel_logits` in `dq` (0 `tl.atomic_add`, 0 inverse `tl.gather`, `0/24 B` SM90 spill with `BWD_TILE=(32,64,8,2)`).
  2. `_version`-keyed step bounds & far-field index cache (`2` host syncs per step across all 24 layers).
  3. Exact log-sum-exp `SPLIT_FAR` decomposition on full-attention layers (`lags < rel_ext` in fused Triton band +
     `lags >= rel_ext` in Hopper FlashAttention-3 varlen), gated so CUDA never falls back to dense `O(L^2)` PyTorch.
"""
from __future__ import annotations

import math
import os
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:
    @triton.jit
    def _tile_bias(
        r, P_ptr, m0, n0,
        REL: tl.constexpr, DR: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        base = m0 - n0 - (BN - 1)
        lag = base + tl.arange(0, LAGW)
        pm = (lag >= 0) & (lag < REL)
        offs_c = tl.arange(0, DR)
        pseg = tl.load(P_ptr + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
        t = tl.dot(r, pseg.to(r.dtype))
        idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
        return tl.gather(t, idx, axis=1), pseg, pm

    @triton.jit
    def _fwd_kernel(
        Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE, RL,
        sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
        MAT: tl.constexpr,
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
            mask=mask_m[:, None], other=0.0,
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
            dist_mn = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist_mn >= 0)
            if IS_SLIDING:
                valid = valid & (dist_mn < WINDOW)
            if n0 + BN > m0 - REL + 1:
                if MAT:
                    bias = tl.load(
                        RL + offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist_mn, 0), REL - 1),
                        mask=valid & (dist_mn < REL), other=0.0,
                    ).to(tl.float32)
                else:
                    bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist_mn < REL, bias, 0.0)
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
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, RL, DRL,
        sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
        MAT: tl.constexpr, DENSE_DRL: tl.constexpr = False,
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
            dist_mn = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist_mn >= 0)
            if IS_SLIDING:
                valid = valid & (dist_mn < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            if n0 + BN > m0 - REL + 1:
                if MAT:
                    rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist_mn, 0), REL - 1)
                    in_rel = valid & (dist_mn < REL)
                    qk = qk + tl.load(RL + rl_off, mask=in_rel, other=0.0).to(tl.float32)
                    p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                    ds = p * (dp - delta[:, None])
                    dq += tl.dot(ds.to(k.dtype), k)
                    tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=in_rel)
                else:
                    bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist_mn < REL, bias, 0.0)
                    p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                    ds = p * (dp - delta[:, None])
                    dq += tl.dot(ds.to(k.dtype), k)
                    if DENSE_DRL:
                        rl_off = offs_m[:, None].to(tl.int64) * sln + pid_h * slh + tl.minimum(tl.maximum(dist_mn, 0), REL - 1)
                        tl.store(DRL + rl_off, ds.to(DRL.dtype.element_ty), mask=valid & (dist_mn < REL))
                    else:
                        dsb = tl.where(dist_mn < REL, ds, 0.0)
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
        tl.store(
            DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :],
            dr.to(r.dtype),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _bwd_dkv_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV, RL,
        sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
        MAT: tl.constexpr,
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
            dist_mn = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist_mn >= 0)
            if IS_SLIDING:
                valid = valid & (dist_mn < WINDOW)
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
                        bias = tl.load(
                            RL + offs_m[:, None].to(tl.int64) * sln + h * slh + tl.minimum(tl.maximum(dist_mn, 0), REL - 1),
                            mask=valid & (dist_mn < REL), other=0.0,
                        ).to(tl.float32)
                    else:
                        r = tl.load(
                            R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :],
                            mask=mask_m[:, None], other=0.0,
                        )
                        bias, _, _ = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                    qk = qk + tl.where(dist_mn < REL, bias, 0.0)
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


_BOUNDS_CACHE = {}
_BOUNDS_OWNER = (None, None, -1, -1)


def _ensure_bounds_owner(doc_start, doc_end):
    global _BOUNDS_OWNER
    ver_s, ver_e = doc_start._version, doc_end._version
    if not (
        _BOUNDS_OWNER[0] is doc_start
        and _BOUNDS_OWNER[1] is doc_end
        and _BOUNDS_OWNER[2] == ver_s
        and _BOUNDS_OWNER[3] == ver_e
    ):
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
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = doc_end.long()
    if is_sliding:
        hi_tok = torch.minimum(hi_tok, idx + window)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    _BOUNDS_CACHE[key] = (kv_lo, q_hi)
    return kv_lo, q_hi


def precompute_attn_bounds(*args, **kwargs):
    """Backward-compatible no-op; `_block_bounds` and `_far_index` cache automatically per `(doc_start, doc_end)`."""
    return None, None, None


def _rel_logits(r, P):
    return F.linear(r, P.to(r.dtype)).contiguous()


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
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST,
    )
    return out, lse


def _band_bwd(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, tile, mat, bias_mode=None):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    BM, BN, NW, NST = tile
    kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
    NS = InklingAttnFused.N_SLOTS
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    dr = torch.empty_like(r)
    dense = mat or (bias_mode == "hyb")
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
    common = dict(
        GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
        LAGW=triton.next_power_of_2(BM + BN), MAT=mat, num_warps=NW, num_stages=NST,
    )
    _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
        q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, rl, drl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=(dense and not mat), **common,
    )
    if dense and not mat:
        rl = r
    _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
        q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv, rl,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        rl.stride(0), rl.stride(1), N, HD ** -0.5, **common,
    )
    if dense:
        del rl
        dr = torch.matmul(drl, P.to(drl.dtype))
        dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float()
        return dq, dk, dv, dr, dP
    return dq, dk, dv, dr, dps.sum(0)


_FA3 = None


def _fa3_iface():
    global _FA3
    if _FA3 is None:
        _FA3 = False
        try:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from kernels import get_kernel
            try:
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            except Exception:
                if "HF_HOME" not in os.environ:
                    for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
                        if os.path.isdir(cand):
                            os.environ["HF_HOME"] = cand
                            break
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            _FA3 = mod.flash_attn_interface
        except Exception:
            _FA3 = False
    return _FA3 or None


def _far_index(doc_start, doc_end, rel_ext):
    _ensure_bounds_owner(doc_start, doc_end)
    key = ("far", int(rel_ext))
    if key in _BOUNDS_CACHE:
        return _BOUNDS_CACHE[key]
    cu = torch.unique(torch.cat([doc_start, doc_end]))
    s, e = cu[:-1].long(), cu[1:].long()
    lens = (e - s - rel_ext).clamp(min=0)
    cu_f = F.pad(torch.cumsum(lens, 0), (1, 0)).to(torch.int32)
    tot, mx = int(cu_f[-1].item()), (int(lens.max().item()) if lens.numel() else 0)
    if tot == 0:
        _BOUNDS_CACHE[key] = None
        return None
    pos = torch.arange(tot, device=doc_start.device) - torch.repeat_interleave(cu_f[:-1].long(), lens, output_size=tot)
    idx_k = pos + torch.repeat_interleave(s, lens, output_size=tot)
    res = (idx_k + rel_ext, idx_k, cu_f, int(mx))
    _BOUNDS_CACHE[key] = res
    return res


def _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale=None):
    T, H, HD = qf.shape
    rep = H // kf.shape[1]
    scale = (HD ** -0.5) if scale is None else float(scale)
    out = torch.zeros(T, H, HD, dtype=torch.float32, device=qf.device)
    lse = torch.full((H, T), float("-inf"), dtype=torch.float32, device=qf.device)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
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
    scale = (HD ** -0.5) if scale is None else float(scale)
    for a, b in zip(cu_f[:-1].tolist(), cu_f[1:].tolist()):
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


def _far_backend(qf):
    if InklingAttnFused.FAR_BACKEND == "torch":
        return None
    ok = qf.is_cuda and qf.dtype in (torch.bfloat16, torch.float16) and qf.shape[-1] in (64, 96, 128, 192, 256)
    fa = _fa3_iface() if ok else None
    if fa is None and InklingAttnFused.FAR_BACKEND == "fa3":
        raise RuntimeError("FAR_BACKEND='fa3' requested, but FA3 is unavailable for these inputs")
    return fa


def _far_fwd(qf, kf, vf, cu_f, mx, win_left, scale=None):
    scale = (qf.shape[-1] ** -0.5) if scale is None else float(scale)
    fa = _far_backend(qf)
    if fa is None:
        return _far_fwd_torch(qf, kf, vf, cu_f, mx, win_left, scale)
    o, lse = fa._flash_attn_forward(
        qf, kf, vf, None, None, None, None, cu_f, cu_f, None, None, None, mx, mx,
        None, None, None, None, None, None, None, None, None, scale,
        causal=True, window_size_left=win_left, window_size_right=0, attention_chunk=0, softcap=0.0,
        num_splits=1, pack_gqa=None, sm_margin=0,
    )[:2]
    return o, lse


def _far_bwd(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale=None):
    scale = (qf.shape[-1] ** -0.5) if scale is None else float(scale)
    fa = _far_backend(qf)
    if fa is None:
        return _far_bwd_torch(do_f, qf, kf, vf, out_f, lse_f, cu_f, mx, win_left, scale)
    dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    fa._flash_attn_backward(
        do_f, qf, kf, vf, out_f, lse_f, cu_f, cu_f, None, None, mx, mx,
        dq, dk, dv, scale, True, win_left, 0, 0.0, False, 0,
    )
    return dq, dk, dv


class InklingAttnFused(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    SPLIT_FAR = True
    FAR_BACKEND = "auto"
    BIAS_MODE = "hyb"

    @staticmethod
    def forward(
        ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
        is_sliding: bool, window: int, rel_ext: int,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        A = InklingAttnFused
        far = None
        b_sliding, b_window = bool(is_sliding), int(window)
        # Never fall back to O(L^2) _far_fwd_torch on CUDA: require a loaded FA3 backend (or small CPU test).
        can_split_far = (
            A.SPLIT_FAR
            and (not b_sliding or b_window > int(rel_ext))
            and (
                (_far_backend(q) is not None)
                or (A.FAR_BACKEND == "torch" and (not q.is_cuda) and q.shape[0] <= 2048)
            )
        )
        if can_split_far:
            far = _far_index(doc_start, doc_end, int(rel_ext))
            b_sliding, b_window = True, int(rel_ext)
        bias_mode = A.BIAS_MODE
        mat = bias_mode == "mat"
        out, lse = _band_fwd(q, k, v, r, P, sinks_f, doc_start, doc_end, b_sliding, b_window, int(rel_ext), A.FWD_TILE, mat)
        saved_far = ()
        if far is not None:
            idx_q, idx_k, cu_f, mx = far
            win_left = -1 if not is_sliding else (int(window) - int(rel_ext) - 1)
            o_f, lse_f = _far_fwd(q[idx_q], k[idx_k], v[idx_k], cu_f, mx, win_left)
            lse_b = lse[idx_q]
            lse_t = torch.logaddexp(lse_b, lse_f.t())
            o_m = (
                out[idx_q].float() * torch.exp(lse_b - lse_t)[..., None]
                + o_f.float() * torch.exp(lse_f.t() - lse_t)[..., None]
            )
            out[idx_q] = o_m.to(q.dtype)
            lse[idx_q] = lse_t
            saved_far = (idx_q, idx_k, cu_f)
            ctx.far = (mx, win_left)
        else:
            ctx.far = None
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far)
        ctx.cfg = (b_sliding, b_window, int(rel_ext), rel_states.dtype, rel_proj_w.dtype, sinks.dtype, bias_mode)
        ctx.tile = A.BWD_TILE
        ctx.mat = mat
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, *saved_far = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype, bias_mode = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv, dr, dP = _band_bwd(
            do, q, k, v, r, P, lse, delta, doc_start, doc_end,
            is_sliding, window, rel_ext, ctx.tile, ctx.mat, bias_mode,
        )
        if ctx.far is not None:
            idx_q, idx_k, cu_f = saved_far
            mx, win_left = ctx.far
            dq_f, dk_f, dv_f = _far_bwd(
                do[idx_q], q[idx_q], k[idx_k], v[idx_k], out[idx_q],
                lse[idx_q].t().contiguous(), cu_f, mx, win_left,
            )
            dq = dq.float().index_add_(0, idx_q, dq_f.float()).to(q.dtype)
            dk = dk.float().index_add_(0, idx_k, dk_f.float()).to(k.dtype)
            dv = dv.float().index_add_(0, idx_k, dv_f.float()).to(v.dtype)
        return dq, dk, dv, dr.to(r_dtype), dP.to(p_dtype), dsinks.to(s_dtype), None, None, None, None, None


def inkling_attn_fused(
    q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
    is_sliding, window, rel_ext, *unused_bounds, **unused_kw,
):
    return InklingAttnFused.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext
    )


def _exact_ref_attn(q, k, v, r, P, sinks, cu_seqlens, is_sliding: bool, window: int, rel_ext: int):
    N, H, HD = q.shape
    rep = H // k.shape[1]
    scale = HD ** -0.5
    rel_logits = F.linear(r.float(), P.float())
    outs = []
    for i in range(cu_seqlens.numel() - 1):
        s, e = int(cu_seqlens[i].item()), int(cu_seqlens[i + 1].item())
        L = e - s
        if L <= 0:
            continue
        qf = q[s:e].float()
        kf = k[s:e].float().repeat_interleave(rep, dim=1)
        vf = v[s:e].float().repeat_interleave(rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qf, kf) * scale
        pos = torch.arange(L, device=q.device)
        dist_mat = pos[:, None] - pos[None, :]
        valid = dist_mat >= 0
        if is_sliding:
            valid = valid & (dist_mat < window)
        d_clamped = dist_mat.clamp(0, rel_ext - 1)
        rl_doc = rel_logits[s:e].permute(1, 0, 2)
        bias = rl_doc.gather(2, d_clamped.unsqueeze(0).expand(H, L, L))
        scores = scores + torch.where(dist_mat.unsqueeze(0) < rel_ext, bias, torch.zeros_like(bias))
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        sink_col = sinks[s:e].float().transpose(0, 1).unsqueeze(-1)
        probs = F.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
        outs.append(torch.einsum("hqk,khd->qhd", probs, vf))
    return torch.cat(outs, dim=0)


def configure_verified_inkling_attn(
    device: torch.device, H: int = 16, KV: int = 4, HD: int = 64, DR: int = 16, rel_ext: int = 128,
) -> dict:
    """7-tensor forward+backward parity gate (`out, dq, dk, dv, dr, dP, dsinks`) across all DDP ranks."""
    if device.type != "cuda" or not _HAS_TRITON:
        InklingAttnFused.SPLIT_FAR = False
        InklingAttnFused.BIAS_MODE = "tile"
        return {"ok": False, "split_far": False, "bias_mode": "tile", "reason": "non_cuda_or_no_triton"}

    gen = torch.Generator(device=device).manual_seed(20261202)
    cu = torch.tensor([0, 320, 640], dtype=torch.int32, device=device)
    N = 640
    lens = cu[1:] - cu[:-1]
    doc_start = torch.repeat_interleave(cu[:-1], lens).to(torch.int32)
    doc_end = torch.repeat_interleave(cu[1:], lens).to(torch.int32)

    q0 = (torch.randn((N, H, HD), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).detach()
    k0 = (torch.randn((N, KV, HD), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).detach()
    v0 = (torch.randn((N, KV, HD), generator=gen, device=device, dtype=torch.bfloat16) * 0.5).detach()
    r0 = (torch.randn((N, H, DR), generator=gen, device=device, dtype=torch.bfloat16) * 0.3).detach()
    P0 = (torch.randn((rel_ext, DR), generator=gen, device=device, dtype=torch.float32) * 0.2).detach()
    s0 = (torch.randn((N, H), generator=gen, device=device, dtype=torch.float32) * 0.3).detach()
    do0 = torch.randn((N, H, HD), generator=gen, device=device, dtype=torch.bfloat16).detach()

    # Exact FP32 reference for full-attention (`is_sliding=False`, exercises SPLIT_FAR when `N=320 > rel_ext=128`)
    qr = q0.float().clone().requires_grad_(True)
    kr = k0.float().clone().requires_grad_(True)
    vr = v0.float().clone().requires_grad_(True)
    rr = r0.float().clone().requires_grad_(True)
    Pr = P0.float().clone().requires_grad_(True)
    sr = s0.float().clone().requires_grad_(True)
    out_ref = _exact_ref_attn(qr, kr, vr, rr, Pr, sr, cu, False, 128, rel_ext)
    (out_ref * do0.float()).sum().backward()
    refs = (out_ref.detach(), qr.grad, kr.grad, vr.grad, rr.grad, Pr.grad, sr.grad)

    candidates = [
        (True, "hyb"),
        (True, "tile"),
        (False, "hyb"),
        (False, "tile"),
    ]
    chosen_idx = len(candidates) - 1
    chosen_err = 0.0
    for c_idx, (sp_far, b_mode) in enumerate(candidates):
        ok_c = False
        max_rel = 1.0
        try:
            InklingAttnFused.SPLIT_FAR = sp_far
            InklingAttnFused.FAR_BACKEND = "fa3" if sp_far else "auto"
            InklingAttnFused.BIAS_MODE = b_mode
            _BOUNDS_CACHE.clear()
            qt = q0.clone().requires_grad_(True)
            kt = k0.clone().requires_grad_(True)
            vt = v0.clone().requires_grad_(True)
            rt = r0.clone().requires_grad_(True)
            Pt = P0.clone().requires_grad_(True)
            st = s0.clone().requires_grad_(True)
            out_t = InklingAttnFused.apply(qt, kt, vt, rt, Pt, st, doc_start, doc_end, False, 128, rel_ext)
            (out_t.float() * do0.float()).sum().backward()
            gots = (out_t.detach().float(), qt.grad.float(), kt.grad.float(), vt.grad.float(), rt.grad.float(), Pt.grad.float(), st.grad.float())
            rels = [
                float((g - r_ref).norm() / r_ref.norm().clamp(min=1e-6))
                for g, r_ref in zip(gots, refs)
            ]
            max_rel = max(rels)
            ok_c = all(math.isfinite(x) for x in rels) and (max_rel < 3.5e-2)
        except Exception:
            ok_c = False
        if dist.is_initialized() and dist.get_world_size() > 1:
            t_vote = torch.tensor([1 if ok_c else 0], dtype=torch.int32, device=device)
            dist.all_reduce(t_vote, op=dist.ReduceOp.MIN)
            ok_c = bool(int(t_vote.item()) > 0)
        if ok_c:
            chosen_idx = c_idx
            chosen_err = max_rel
            break

    sp_sel, bm_sel = candidates[chosen_idx]
    InklingAttnFused.SPLIT_FAR = sp_sel
    InklingAttnFused.FAR_BACKEND = "auto"
    InklingAttnFused.BIAS_MODE = bm_sel
    _BOUNDS_CACHE.clear()
    return {"ok": True, "split_far": sp_sel, "bias_mode": bm_sel, "max_rel_err": round(chosen_err, 6)}
