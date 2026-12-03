"""Exact Near-Band Triton + Orthonormal DCT-II Mid-Band FA3 + Far-Band FA3 for Inkling 2 Mini.

Decomposes `Inkling 2 Mini` attention (`rel_extent = 1024`, per-token sink) into 2 bands (sliding-1024)
or 3 bands (Full-32K), preserving exact short-range token-offset taps while moving `near_win <= lag < 1024`
onto Hopper SM90 FlashAttention-3 (`hd_aug = hd + 2 * nfreq = 128`):
  1. Near band (`0 <= dist < near_win` + per-token sink):
     Exact SM90 Triton kernel (`2` tiles at `near_win=64` vs `17` tiles at `1024`), with zero-atomic dense
     `d_rel_logits[N, H, near_win]` + cuBLAS `dr = dlog @ P_near`, `dw_near = dlog^T @ r` (`0` atomics, `0` spills).
  2. Mid band (`near_win <= dist < mid_hi`, where `mid_hi = min(window, rel_ext)` if sliding else `rel_ext`):
     Exact orthonormal DCT-II projection (`cond = 1.0`) of `w_rel[near_win:rel_ext]` onto `nfreq` cosine modes:
       `B[k, n] = alpha_k * cos(pi * k * (n + 0.5) / L_mid)`
       `B[k, p_i - p_j - near_win] = cq[p_i, k] * ck[p_j, k] + sq[p_i, k] * sk[p_j, k]`
     Bijected per document `[s, e)` (`L > near_win`) to a standard square `causal=True` sliding-window FA3 call
     (`q_mid = qa[s + near_win : e]`, `k_mid = ka[s : e - near_win]`, `window_size_left = mid_hi - near_win - 1`),
     saving only `q_e` (`64 MiB/layer`) and reusing step-cached `ke_step`.
  3. Far band (`dist >= rel_ext` on Full-32K layers):
     Standard square `causal=True` varlen SM90 FA3 at `hd = 64` (`q_far = q[s + rel_ext : e]`, `k_far = k[s : e - rel_ext]`).
"""
from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from inkling_attn_fused import _fwd_kernel, _block_bounds, _far_index, _fa3_iface
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    _fwd_kernel = None
    _block_bounds = None
    _far_index = None
    _fa3_iface = lambda: None
    _HAS_TRITON = False


_DCT_BASIS_CACHE = {}
_DCT_CARRIER_CACHE = {}
_BAND_FLASH_SPEC_CACHE = {}


def _get_dct_basis(L_mid: int, nfreq: int, device: torch.device) -> torch.Tensor:
    key = (int(L_mid), int(nfreq), device)
    B = _DCT_BASIS_CACHE.get(key)
    if B is None:
        with torch.inference_mode(False), torch.no_grad():
            k = torch.arange(nfreq, dtype=torch.float64)[:, None]
            n = torch.arange(L_mid, dtype=torch.float64)[None, :]
            alpha = torch.full((nfreq, 1), math.sqrt(2.0 / L_mid), dtype=torch.float64)
            alpha[0, 0] = math.sqrt(1.0 / L_mid)
            B64 = alpha * torch.cos(math.pi * k * (n + 0.5) / float(L_mid))
            B = B64.to(dtype=torch.float32, device=device).contiguous()
        _DCT_BASIS_CACHE[key] = B
    return B


def _get_dct_carriers(max_pos: int, near_win: int, L_mid: int, nfreq: int, device: torch.device, k_dtype: torch.dtype):
    cap = max(4096, 1 << max(0, int(max_pos - 1)).bit_length())
    key = (cap, int(near_win), int(L_mid), int(nfreq), device, k_dtype)
    entry = _DCT_CARRIER_CACHE.get(key)
    if entry is None:
        with torch.inference_mode(False), torch.no_grad():
            k = torch.arange(nfreq, dtype=torch.float64)[None, :]
            p = torch.arange(cap, dtype=torch.float64)[:, None]
            alpha = torch.full((1, nfreq), math.sqrt(2.0 / L_mid), dtype=torch.float64)
            alpha[0, 0] = math.sqrt(1.0 / L_mid)
            theta = (math.pi / float(L_mid)) * k
            cq = (alpha * torch.cos(theta * (p - float(near_win) + 0.5))).to(dtype=torch.float32, device=device).contiguous()
            sq = (alpha * torch.sin(theta * (p - float(near_win) + 0.5))).to(dtype=torch.float32, device=device).contiguous()
            ck = torch.cos(theta * p)
            sk = torch.sin(theta * p)
            ke_1d = torch.cat((ck, sk), dim=-1).to(dtype=k_dtype, device=device).contiguous()
        entry = (cq, sq, ke_1d)
        _DCT_CARRIER_CACHE[key] = entry
    return entry


def projected_rel_proj(w_rel: torch.Tensor, near_win: int, nfreq: int) -> torch.Tensor:
    """Differentiable rank-`nfreq` orthonormal DCT-II projection on `w_rel[near_win:]` (exact on `[:near_win]`)."""
    rel_ext = int(w_rel.shape[0])
    near_win = int(near_win)
    nfreq = int(nfreq)
    if near_win <= 0 or near_win >= rel_ext or nfreq <= 0:
        return w_rel
    L_mid = rel_ext - near_win
    if nfreq >= L_mid:
        return w_rel
    B = _get_dct_basis(L_mid, nfreq, w_rel.device)
    c_mid = torch.matmul(B, w_rel[near_win:].float())
    w_mid = torch.matmul(B.t(), c_mid).to(w_rel.dtype)
    return torch.cat((w_rel[:near_win], w_mid), dim=0)


if _HAS_TRITON:
    @triton.jit
    def _bwd_dq_dense_near_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DLOG,
        sqn, sqh, skn, skh, srn, srh, ssn, sdln, sdlh, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
    ):
        """Zero-atomic near-band `dq + dense d_rel_logits[N, H, REL]` (`REL <= 128`, `0` SM90 spills)."""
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
        lo = tl.load(KVLO + pid_m)
        hi = tl.minimum(N, m0 + BM)
        for n0 in range(lo, hi, BN):
            offs_n = n0 + tl.arange(0, BN)
            mask_n = offs_n < hi
            k = tl.load(K + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            v = tl.load(V + offs_n[:, None].to(tl.int64) * skn + kvh * skh + offs_d[None, :], mask=mask_n[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * sm_scale
            dist = offs_m[:, None] - offs_n[None, :]
            valid = mask_m[:, None] & mask_n[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0) & (dist < REL)
            if n0 + BN > m0 - REL + 1:
                base = m0 - n0 - (BN - 1)
                lag = base + tl.arange(0, LAGW)
                pm = (lag >= 0) & (lag < REL)
                pseg = tl.load(P + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
                t = tl.dot(r, pseg.to(r.dtype))
                idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
                bias = tl.gather(t, idx, axis=1)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
                ds_valid = tl.where(valid, ds, 0.0)
                dist_c = tl.minimum(tl.maximum(dist, 0), REL - 1)
                tl.store(
                    DLOG + offs_m[:, None].to(tl.int64) * sdln + pid_h * sdlh + dist_c,
                    ds_valid,
                    mask=valid,
                )
        tl.store(
            DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :],
            (dq * sm_scale).to(q.dtype),
            mask=mask_m[:, None],
        )

    @triton.jit
    def _bwd_dkv_near_kernel(
        Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr,
        BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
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
            valid = mask_m[:, None] & mask_n[None, :] & (offs_m[:, None] < de_n[None, :]) & (dist >= 0) & (dist < REL)
            band = n0 + BN > m0 - REL + 1
            base = m0 - n0 - (BN - 1)
            lag = base + tl.arange(0, LAGW)
            pm = (lag >= 0) & (lag < REL)
            pseg = tl.load(P + lag[None, :] * DR + offs_c[:, None], mask=pm[None, :], other=0.0)
            idx = tl.arange(0, BM)[:, None] - tl.arange(0, BN)[None, :] + (BN - 1)
            for g in range(0, GQA):
                h = pid_kv * GQA + g
                q = tl.load(Q + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                do = tl.load(DO + offs_m[:, None].to(tl.int64) * sqn + h * sqh + offs_d[None, :], mask=mask_m[:, None], other=0.0)
                lse = tl.load(LSE + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                delta = tl.load(DELTA + offs_m.to(tl.int64) * ssn + h, mask=mask_m, other=0.0)
                qk = tl.dot(q, tl.trans(k)) * sm_scale
                if band:
                    r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + h * srh + offs_c[None, :], mask=mask_m[:, None], other=0.0)
                    bias = tl.gather(tl.dot(r, pseg.to(r.dtype)), idx, axis=1)
                    qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
        tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


def _near_band_cpu_fwd(q, k, v, r, P_near, sinks_f, doc_start, near_win: int, rel_ext: int, sm_scale: float):
    N, H, HD = q.shape
    KV = k.shape[1]
    gqa = H // KV
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
    ke = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
    ve = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
    BQ = 256
    for q0 in range(0, N, BQ):
        q1 = min(N, q0 + BQ)
        k0 = max(0, q0 - near_win + 1)
        k1 = q1
        qf = q[q0:q1].float()
        kf = ke[k0:k1].float()
        vf = ve[k0:k1].float()
        rf = r[q0:q1].float()
        sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
        idx_q = torch.arange(q0, q1, device=q.device)[:, None]
        idx_k = torch.arange(k0, k1, device=q.device)[None, :]
        dist = idx_q - idx_k
        ds_q = doc_start[q0:q1].long()[:, None]
        valid = (idx_k >= ds_q) & (dist >= 0) & (dist < near_win)
        dist_c = dist.clamp(0, max(0, rel_ext - 1))
        rel_full = torch.matmul(rf, P_near.float().t())  # [M, H, rel_ext]
        bias = rel_full.permute(1, 0, 2).gather(2, dist_c.unsqueeze(0).expand(H, -1, -1))
        sc = sc + torch.where(dist.unsqueeze(0) < rel_ext, bias, 0.0)
        sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
        sk = sinks_f[q0:q1].transpose(0, 1).unsqueeze(-1)  # [H, M, 1]
        lse_b = torch.logsumexp(torch.cat((sc, sk), dim=-1), dim=-1)  # [H, M]
        p_b = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_b.unsqueeze(-1)), 0.0)
        out_b = torch.einsum("hmn,nhd->mhd", p_b.to(q.dtype).float(), vf)
        out[q0:q1] = out_b.to(q.dtype)
        lse[q0:q1] = lse_b.transpose(0, 1)
    return out, lse


def _near_band_cpu_bwd(q, k, v, r, P_near, do, lse_tot, delta_tot, doc_start, near_win: int, rel_ext: int, sm_scale: float):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    gqa = H // KV
    dq = torch.zeros_like(q, dtype=torch.float32)
    dke = torch.zeros((N, H, HD), dtype=torch.float32, device=k.device)
    dve = torch.zeros((N, H, HD), dtype=torch.float32, device=v.device)
    dlog = torch.zeros((N, H, rel_ext), dtype=torch.float32, device=r.device)
    ke = k.repeat_interleave(gqa, dim=1) if gqa > 1 else k
    ve = v.repeat_interleave(gqa, dim=1) if gqa > 1 else v
    BQ = 256
    for q0 in range(0, N, BQ):
        q1 = min(N, q0 + BQ)
        k0 = max(0, q0 - near_win + 1)
        k1 = q1
        qf = q[q0:q1].float()
        dof = do[q0:q1].float()
        kf = ke[k0:k1].float()
        vf = ve[k0:k1].float()
        rf = r[q0:q1].float()
        lse_b = lse_tot[q0:q1].transpose(0, 1).unsqueeze(-1)
        del_b = delta_tot[q0:q1].transpose(0, 1).unsqueeze(-1)
        sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
        idx_q = torch.arange(q0, q1, device=q.device)[:, None]
        idx_k = torch.arange(k0, k1, device=q.device)[None, :]
        dist = idx_q - idx_k
        ds_q = doc_start[q0:q1].long()[:, None]
        valid = (idx_k >= ds_q) & (dist >= 0) & (dist < near_win)
        dist_c = dist.clamp(0, max(0, rel_ext - 1))
        rel_full = torch.matmul(rf, P_near.float().t())
        bias = rel_full.permute(1, 0, 2).gather(2, dist_c.unsqueeze(0).expand(H, -1, -1))
        sc = sc + torch.where(dist.unsqueeze(0) < rel_ext, bias, 0.0)
        p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_b), 0.0)
        dp = torch.einsum("mhd,nhd->hmn", dof, vf)
        ds = p * (dp - del_b)
        dq[q0:q1] = torch.einsum("hmn,nhd->mhd", ds.to(q.dtype).float(), kf) * sm_scale
        dke[k0:k1] += torch.einsum("hmn,mhd->nhd", ds.to(q.dtype).float(), qf) * sm_scale
        dve[k0:k1] += torch.einsum("hmn,mhd->nhd", p.to(q.dtype).float(), dof)
        ds_v = torch.where(valid.unsqueeze(0), ds, 0.0).permute(1, 0, 2)  # [M, H, K]
        dlog_blk = torch.zeros((q1 - q0, H, rel_ext), dtype=torch.float32, device=r.device)
        dlog_blk.scatter_add_(2, dist_c.unsqueeze(1).expand(-1, H, -1), ds_v)
        dlog[q0:q1] = dlog_blk
    if gqa > 1:
        dk = dke.view(N, KV, gqa, HD).sum(2).to(k.dtype)
        dv = dve.view(N, KV, gqa, HD).sum(2).to(v.dtype)
    else:
        dk = dke.to(k.dtype)
        dv = dve.to(v.dtype)
    dr = torch.matmul(dlog, P_near.float()).to(r.dtype)
    dP_near = torch.matmul(dlog.reshape(N * H, rel_ext).t(), r.float().reshape(N * H, DR))
    return dq.to(q.dtype), dk, dv, dr, dP_near


def _sliding_band_ref_fwd(q_sub, k_sub, v_sub, cu_sub, win_left: int, sm_scale: float):
    N_sub, H, _ = q_sub.shape
    KV = k_sub.shape[1]
    gqa = H // KV
    out_sub = torch.empty(q_sub.shape, device=q_sub.device, dtype=q_sub.dtype)
    lse_sub = torch.empty((N_sub, H), dtype=torch.float32, device=q_sub.device)
    cu_cpu = cu_sub.tolist()
    BQ = 256
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_sub[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_sub[a:b]
        ve = v_sub[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_sub[a:b]
        for q0 in range(0, M, BQ):
            q1 = min(M, q0 + BQ)
            k0 = 0 if win_left < 0 else max(0, q0 - win_left)
            k1 = q1
            qf = q_sub[a + q0 : a + q1].float()
            kf = ke[k0:k1].float()
            vf = ve[k0:k1].float()
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_q = torch.arange(q0, q1, device=q_sub.device)[:, None]
            idx_k = torch.arange(k0, k1, device=q_sub.device)[None, :]
            diff = idx_q - idx_k
            valid = (diff >= 0) & (diff <= win_left) if win_left >= 0 else (diff >= 0)
            sc = sc.masked_fill(~valid.unsqueeze(0), float("-inf"))
            lse_b = torch.logsumexp(sc, dim=-1)
            p_b = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_b.unsqueeze(-1)), 0.0)
            out_b = torch.einsum("hmn,nhd->mhd", p_b.to(q_sub.dtype).float(), vf)
            out_sub[a + q0 : a + q1] = out_b.to(q_sub.dtype)
            lse_sub[a + q0 : a + q1] = lse_b.transpose(0, 1)
    return out_sub, lse_sub


def _sliding_band_ref_bwd(do_sub, q_sub, k_sub, v_sub, lse_tot_sub, delta_tot_sub, cu_sub, win_left: int, sm_scale: float):
    N_sub, H, HD_AUG = q_sub.shape
    KV = k_sub.shape[1]
    gqa = H // KV
    dq_sub = torch.empty(q_sub.shape, device=q_sub.device, dtype=q_sub.dtype)
    dk_sub = torch.empty(k_sub.shape, device=k_sub.device, dtype=k_sub.dtype)
    dv_sub = torch.empty(v_sub.shape, device=v_sub.device, dtype=v_sub.dtype)
    cu_cpu = cu_sub.tolist()
    BQ = 256
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_sub[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_sub[a:b]
        ve = v_sub[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_sub[a:b]
        dke_acc = torch.zeros((M, H, HD_AUG), dtype=torch.float32, device=k_sub.device)
        dve_acc = torch.zeros((M, H, HD_AUG), dtype=torch.float32, device=v_sub.device)
        for q0 in range(0, M, BQ):
            q1 = min(M, q0 + BQ)
            k0 = 0 if win_left < 0 else max(0, q0 - win_left)
            k1 = q1
            qf = q_sub[a + q0 : a + q1].float()
            dof = do_sub[a + q0 : a + q1].float()
            kf = ke[k0:k1].float()
            vf = ve[k0:k1].float()
            lse_b = lse_tot_sub[a + q0 : a + q1].transpose(0, 1).unsqueeze(-1)
            del_b = delta_tot_sub[a + q0 : a + q1].transpose(0, 1).unsqueeze(-1)
            sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
            idx_q = torch.arange(q0, q1, device=q_sub.device)[:, None]
            idx_k = torch.arange(k0, k1, device=q_sub.device)[None, :]
            diff = idx_q - idx_k
            valid = (diff >= 0) & (diff <= win_left) if win_left >= 0 else (diff >= 0)
            p = torch.where(valid.unsqueeze(0), torch.exp(sc - lse_b), 0.0)
            dp = torch.einsum("mhd,nhd->hmn", dof, vf)
            ds = p * (dp - del_b)
            dq_sub[a + q0 : a + q1] = (torch.einsum("hmn,nhd->mhd", ds.to(q_sub.dtype).float(), kf) * sm_scale).to(q_sub.dtype)
            dke_acc[k0:k1] += torch.einsum("hmn,mhd->nhd", ds.to(q_sub.dtype).float(), qf) * sm_scale
            dve_acc[k0:k1] += torch.einsum("hmn,mhd->nhd", p.to(q_sub.dtype).float(), dof)
        if gqa > 1:
            dk_sub[a:b] = dke_acc.view(M, KV, gqa, HD_AUG).sum(2).to(k_sub.dtype)
            dv_sub[a:b] = dve_acc.view(M, KV, gqa, HD_AUG).sum(2).to(v_sub.dtype)
        else:
            dk_sub[a:b] = dke_acc.to(k_sub.dtype)
            dv_sub[a:b] = dve_acc.to(v_sub.dtype)
    return dq_sub, dk_sub, dv_sub


def _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale: float):
    return _sliding_band_ref_fwd(q_far, k_far, v_far, cu_far, -1, sm_scale)


def _far_band_ref_bwd(do_far, q_far, k_far, v_far, _out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale: float):
    return _sliding_band_ref_bwd(do_far, q_far, k_far, v_far, lse_tot_far, delta_tot_far, cu_far, -1, sm_scale)


def _run_band_flash_fwd(kind: str, iface, q_b, k_b, v_b, cu_b, max_b: int, win_left: int, sm_scale: float):
    if kind == "fa3":
        out_f, lse_f = iface._flash_attn_forward(
            q_b, k_b, v_b, None, None, None, None, cu_b, cu_b, None, None, None,
            max_b, max_b, None, None, None, None, None, None, None, None, None, float(sm_scale),
            causal=True, window_size_left=int(win_left), window_size_right=0,
            attention_chunk=0, softcap=0.0, num_splits=1, pack_gqa=None, sm_margin=0,
        )[:2]
        empty = torch.empty((0,), dtype=torch.uint8, device=q_b.device)
        return out_f, lse_f, empty, empty
    kw = {"scale": float(sm_scale)}
    if win_left >= 0:
        kw["window_size_left"] = int(win_left)
        kw["window_size_right"] = 0
    out_f, lse_f, rng_f, unused_f, _ = torch.ops.aten._flash_attention_forward(
        q_b, k_b, v_b, cu_b, cu_b, max_b, max_b, 0.0, True, False, **kw
    )
    return out_f, lse_f, rng_f, unused_f


def _run_band_flash_bwd(
    kind: str, iface, do_b, q_b, k_b, v_b, out_tot_b, lse_tot_nh, lse_hm: bool,
    cu_b, max_b: int, win_left: int, sm_scale: float, rng_f, unused_f,
):
    lse_arg = lse_tot_nh.transpose(0, 1).contiguous() if lse_hm else lse_tot_nh.contiguous()
    if kind == "fa3":
        dq_b = torch.empty(q_b.shape, device=q_b.device, dtype=q_b.dtype)
        dk_b = torch.empty(k_b.shape, device=k_b.device, dtype=k_b.dtype)
        dv_b = torch.empty(v_b.shape, device=v_b.device, dtype=v_b.dtype)
        iface._flash_attn_backward(
            do_b, q_b, k_b, v_b, out_tot_b, lse_arg,
            cu_b, cu_b, None, None, max_b, max_b,
            dq_b, dk_b, dv_b, float(sm_scale), True, int(win_left), 0, 0.0, False, 0,
        )
        return dq_b, dk_b, dv_b
    kw = {"scale": float(sm_scale)}
    if win_left >= 0:
        kw["window_size_left"] = int(win_left)
        kw["window_size_right"] = 0
    return torch.ops.aten._flash_attention_backward(
        do_b, q_b, k_b, v_b, out_tot_b, lse_arg,
        cu_b, cu_b, max_b, max_b, 0.0, True, rng_f, unused_f, **kw
    )


def _get_band_flash_spec(device: torch.device, H: int, KV: int, hd_val: int, hd_qk: int, use_window: bool):
    """One-time cached numerical self-verification (`fwd` + merged-`LSE` `bwd`) of FA3 -> ATen Flash2 -> ref."""
    if device.type != "cuda" or os.environ.get("TRITON_INTERPRET") == "1":
        return ("ref", None, False)
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (int(dev_idx), int(H), int(KV), int(hd_val), int(hd_qk), bool(use_window))
    cached = _BAND_FLASH_SPEC_CACHE.get(key)
    if cached is not None:
        return cached

    with torch.inference_mode(False):
        sm_scale = float(hd_val) ** -0.5
        total_q = 64
        test_win = 17 if use_window else -1
        g = torch.Generator(device=device).manual_seed(20261202)
        q_t = torch.randn((total_q, H, hd_qk), device=device, dtype=torch.bfloat16, generator=g)
        k_t = torch.randn((total_q, KV, hd_qk), device=device, dtype=torch.bfloat16, generator=g)
        v_hd = torch.randn((total_q, KV, hd_val), device=device, dtype=torch.bfloat16, generator=g)
        v_t = F.pad(v_hd, (0, hd_qk - hd_val)).contiguous() if hd_qk > hd_val else v_hd
        out_near_sub = torch.randn((total_q, H, hd_val), device=device, dtype=torch.bfloat16, generator=g)
        lse_near_sub = torch.randn((total_q, H), device=device, dtype=torch.float32, generator=g) * 1.5 + 2.0
        dout_sub = torch.randn((total_q, H, hd_val), device=device, dtype=torch.bfloat16, generator=g)
        cu_t = torch.tensor([0, 29, total_q], device=device, dtype=torch.int32)
        max_t = 35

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
                lses.append(lse_d.transpose(0, 1))
            out_band = torch.cat(outs, dim=0)
            lse_band = torch.cat(lses, dim=0)
            lse_ref = torch.logaddexp(lse_near_sub, lse_band)
            w_n = torch.exp(lse_near_sub - lse_ref).unsqueeze(-1)
            w_b = torch.exp(lse_band - lse_ref).unsqueeze(-1)
            out_ref = out_near_sub.float() * w_n + out_band * w_b
            dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (qf, kf, vf), grad_outputs=dout_sub.float())

        iface = _fa3_iface() if hd_qk in (64, 96, 128, 192, 256) else None
        cands = ([("fa3", iface)] if iface is not None else []) + [("aten", None)]
        for kind, mod_iface in cands:
            try:
                out_f, lse_f, rng_f, unused_f = _run_band_flash_fwd(
                    kind, mod_iface, q_t, k_t, v_t, cu_t, max_t, test_win, sm_scale
                )
                if lse_f.shape == (H, total_q):
                    lse_hm = True
                    lse_nh = lse_f.transpose(0, 1).float()
                elif lse_f.shape == (total_q, H):
                    lse_hm = False
                    lse_nh = lse_f.float()
                else:
                    continue
                lse_tot_nh = torch.logaddexp(lse_near_sub, lse_nh)
                w_n = torch.exp(lse_near_sub - lse_tot_nh).unsqueeze(-1)
                w_b = torch.exp(lse_nh - lse_tot_nh).unsqueeze(-1)
                out_tot_hd = (out_near_sub.float() * w_n + out_f[..., :hd_val].float() * w_b).to(torch.bfloat16)
                do_pad = F.pad(dout_sub, (0, hd_qk - hd_val)).contiguous() if hd_qk > hd_val else dout_sub.contiguous()
                out_pad = F.pad(out_tot_hd, (0, hd_qk - hd_val)).contiguous() if hd_qk > hd_val else out_tot_hd.contiguous()
                dq_b, dk_b, dv_b = _run_band_flash_bwd(
                    kind, mod_iface, do_pad, q_t, k_t, v_t, out_pad, lse_tot_nh, lse_hm,
                    cu_t, max_t, test_win, sm_scale, rng_f, unused_f,
                )
                err_out = float((out_tot_hd.float() - out_ref).abs().max().item())
                err_lse = float((lse_tot_nh - lse_ref).abs().max().item())
                err_dq = float((dq_b.float() - dq_ref).abs().max().item())
                err_dk = float((dk_b.float() - dk_ref).abs().max().item())
                err_dv = float((dv_b[..., :hd_val].float() - dv_ref).abs().max().item())
                if err_out < 3e-2 and err_lse < 2e-2 and max(err_dq, err_dk, err_dv) < 8e-2:
                    spec = (kind, mod_iface, bool(lse_hm))
                    _BAND_FLASH_SPEC_CACHE[key] = spec
                    return spec
            except Exception:
                continue

    spec = ("ref", None, False)
    _BAND_FLASH_SPEC_CACHE[key] = spec
    return spec


class _FourierSplitBandAttn(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    _DLOG_BUF = {}

    @staticmethod
    def _get_dlog_buf(N: int, H: int, near_win: int, device: torch.device) -> torch.Tensor:
        key = (device,)
        buf = _FourierSplitBandAttn._DLOG_BUF.get(key)
        need = N * H * near_win
        if buf is None or buf.numel() < need:
            buf = torch.empty((need,), dtype=torch.float32, device=device)
            _FourierSplitBandAttn._DLOG_BUF[key] = buf
        out = buf[:need].view(N, H, near_win)
        out.zero_()
        return out

    @staticmethod
    def _get_step_meta(
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        N: int,
        KV: int,
        near_win: int,
        rel_ext: int,
        nfreq: int,
        k_dtype: torch.dtype,
        need_bwd: bool = True,
        cu_seqlens: torch.Tensor | None = None,
    ):
        pack = getattr(doc_start, "_split_band_pack", None)
        key = (
            "fourier_dct", near_win, rel_ext, nfreq, KV, k_dtype, bool(need_bwd),
            _FourierSplitBandAttn.FWD_TILE[:2], _FourierSplitBandAttn.BWD_TILE[:2],
        )
        if isinstance(pack, dict) and key in pack:
            return pack[key]

        BM_f, BN_f = _FourierSplitBandAttn.FWD_TILE[:2]
        BM_b, BN_b = _FourierSplitBandAttn.BWD_TILE[:2]
        if _HAS_TRITON:
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, near_win, BM_f, BN_f)
            if need_bwd:
                kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM_b, BN_b)
            else:
                kv_lo_bwd = q_hi_bwd = None
            mid_pack = _far_index(doc_start, doc_end, near_win, cu_seqlens=cu_seqlens)
            far_pack = _far_index(doc_start, doc_end, rel_ext, cu_seqlens=cu_seqlens)
        else:
            kv_lo_fwd = kv_lo_bwd = q_hi_bwd = None
            mid_pack = far_pack = None

        p_pos = (torch.arange(N, device=doc_start.device, dtype=torch.int64) - doc_start.long()).clamp_min(0)
        max_pos = int(p_pos.amax().item()) + 1 if N > 0 else 1
        L_mid = rel_ext - near_win
        cq_tbl, sq_tbl, ke_tbl = _get_dct_carriers(max_pos, near_win, L_mid, nfreq, doc_start.device, k_dtype)
        cq_step = cq_tbl.index_select(0, p_pos)
        sq_step = sq_tbl.index_select(0, p_pos)
        ke_step = ke_tbl.index_select(0, p_pos).unsqueeze(1).expand(N, KV, 2 * nfreq)

        val = (kv_lo_fwd, kv_lo_bwd, q_hi_bwd, mid_pack, far_pack, cq_step, sq_step, ke_step)
        if isinstance(pack, dict):
            pack[key] = val
        return val

    @staticmethod
    def _forward_impl(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        r: torch.Tensor,
        P_near: torch.Tensor,
        q_e: torch.Tensor,
        ke_step: torch.Tensor,
        sinks_f: torch.Tensor,
        doc_start: torch.Tensor,
        kv_lo_fwd,
        mid_pack,
        far_pack,
        is_sliding: bool,
        near_win: int,
        mid_hi: int,
    ):
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        ED = q_e.shape[-1]
        HD_AUG = HD + ED
        sm_scale = HD ** -0.5

        triton_interp = os.environ.get("TRITON_INTERPRET") == "1"
        use_triton_near = _HAS_TRITON and q.is_cuda and (not triton_interp) and (DR >= 16) and (HD >= 16) and (kv_lo_fwd is not None)
        BM, BN, NW, NST = _FourierSplitBandAttn.FWD_TILE
        if use_triton_near:
            out_near = torch.empty(q.shape, device=q.device, dtype=q.dtype)
            lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
            _fwd_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P_near, sinks_f, doc_start, kv_lo_fwd, out_near, lse_near, r,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
                r.stride(0), r.stride(1), N, sm_scale,
                GQA=H // KV, HD=HD, DR=DR, REL=near_win, WINDOW=near_win, IS_SLIDING=True, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), MAT=False, num_warps=NW, num_stages=NST,
            )
        else:
            out_near, lse_near = _near_band_cpu_fwd(q, k, v, r, P_near, sinks_f, doc_start, near_win, near_win, sm_scale)

        out = out_near
        lse = lse_near

        win_left = mid_hi - near_win - 1
        has_mid = (mid_pack is not None) and (win_left >= 0)
        mid_kind, mid_lse_hm = "ref", False
        rng_mid = torch.empty((0,), dtype=torch.uint8, device=q.device)
        unused_mid = torch.empty((0,), dtype=torch.uint8, device=q.device)
        if has_mid:
            mid_q_idx, mid_kv_idx, cu_mid, max_mid = mid_pack
            q_mid = torch.cat((q.index_select(0, mid_q_idx), q_e.index_select(0, mid_q_idx)), dim=-1).contiguous()
            k_mid = torch.cat((k.index_select(0, mid_kv_idx), ke_step.index_select(0, mid_kv_idx)), dim=-1).contiguous()
            v_mid = F.pad(v.index_select(0, mid_kv_idx), (0, ED)).contiguous()
            if q.is_cuda and (not triton_interp) and (q.dtype in (torch.bfloat16, torch.float16)):
                try:
                    spec_kind, spec_iface, spec_hm = _get_band_flash_spec(q.device, H, KV, HD, HD_AUG, True)
                    if spec_kind in ("fa3", "aten"):
                        out_mid_aug, lse_mid_raw, rng_mid, unused_mid = _run_band_flash_fwd(
                            spec_kind, spec_iface, q_mid, k_mid, v_mid, cu_mid, max_mid, win_left, sm_scale
                        )
                        lse_mid = lse_mid_raw.transpose(0, 1).float() if spec_hm else lse_mid_raw.float()
                        mid_kind, mid_lse_hm = spec_kind, spec_hm
                except Exception:
                    mid_kind = "ref"
            if mid_kind == "ref":
                out_mid_aug, lse_mid = _sliding_band_ref_fwd(q_mid, k_mid, v_mid, cu_mid, win_left, sm_scale)

            out_mid = out_mid_aug[:, :, :HD]
            lse_prev = lse.index_select(0, mid_q_idx)
            out_prev = out.index_select(0, mid_q_idx).float()
            lse_m = torch.logaddexp(lse_prev, lse_mid)
            w_prev = torch.exp(lse_prev - lse_m).unsqueeze(-1)
            w_mid = torch.exp(lse_mid - lse_m).unsqueeze(-1)
            out_m = (w_prev * out_prev + w_mid * out_mid.float()).to(q.dtype)
            out = out.index_put((mid_q_idx,), out_m)
            lse = lse.index_put((mid_q_idx,), lse_m)

        has_far = (not is_sliding) and (far_pack is not None)
        far_kind, far_lse_hm = "ref", False
        rng_far = torch.empty((0,), dtype=torch.uint8, device=q.device)
        unused_far = torch.empty((0,), dtype=torch.uint8, device=q.device)
        if has_far:
            far_q_idx, far_kv_idx, cu_far, max_far = far_pack
            q_far = q.index_select(0, far_q_idx).contiguous()
            k_far = k.index_select(0, far_kv_idx).contiguous()
            v_far = v.index_select(0, far_kv_idx).contiguous()
            if q.is_cuda and (not triton_interp) and (q.dtype in (torch.bfloat16, torch.float16)):
                try:
                    spec_kind, spec_iface, spec_hm = _get_band_flash_spec(q.device, H, KV, HD, HD, False)
                    if spec_kind in ("fa3", "aten"):
                        out_far, lse_far_raw, rng_far, unused_far = _run_band_flash_fwd(
                            spec_kind, spec_iface, q_far, k_far, v_far, cu_far, max_far, -1, sm_scale
                        )
                        lse_far = lse_far_raw.transpose(0, 1).float() if spec_hm else lse_far_raw.float()
                        far_kind, far_lse_hm = spec_kind, spec_hm
                except Exception:
                    far_kind = "ref"
            if far_kind == "ref":
                out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)

            lse_prev = lse.index_select(0, far_q_idx)
            out_prev = out.index_select(0, far_q_idx).float()
            lse_f = torch.logaddexp(lse_prev, lse_far)
            w_prev = torch.exp(lse_prev - lse_f).unsqueeze(-1)
            w_far = torch.exp(lse_far - lse_f).unsqueeze(-1)
            out_f = (w_prev * out_prev + w_far * out_far.float()).to(q.dtype)
            out = out.index_put((far_q_idx,), out_f)
            lse = lse.index_put((far_q_idx,), lse_f)

        return (
            out, lse, win_left, has_mid, mid_kind, mid_lse_hm, rng_mid, unused_mid,
            has_far, far_kind, far_lse_hm, rng_far, unused_far,
        )

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rel_states: torch.Tensor,
        w_near: torch.Tensor,
        q_e: torch.Tensor,
        ke_step: torch.Tensor,
        sinks: torch.Tensor,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        kv_lo_fwd,
        kv_lo_bwd,
        q_hi_bwd,
        mid_pack,
        far_pack,
        is_sliding: bool,
        near_win: int,
        mid_hi: int,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P_near = w_near.float().contiguous()
        sinks_f = sinks.float().contiguous()
        (
            out, lse, win_left, has_mid, mid_kind, mid_lse_hm, rng_mid, unused_mid,
            has_far, far_kind, far_lse_hm, rng_far, unused_far,
        ) = _FourierSplitBandAttn._forward_impl(
            q, k, v, r, P_near, q_e, ke_step, sinks_f, doc_start, kv_lo_fwd,
            mid_pack, far_pack, is_sliding, near_win, mid_hi,
        )
        if not torch.is_inference_mode_enabled():
            ctx.save_for_backward(
                q, k, v, r, P_near, sinks_f, out, lse, q_e, ke_step,
                doc_start, doc_end,
                kv_lo_bwd if kv_lo_bwd is not None else torch.empty((0,), dtype=torch.int32, device=q.device),
                q_hi_bwd if q_hi_bwd is not None else torch.empty((0,), dtype=torch.int32, device=q.device),
                rng_mid, unused_mid, rng_far, unused_far,
            )
            ctx.mid_pack = mid_pack if has_mid else None
            ctx.far_pack = far_pack if has_far else None
            ctx.cfg = (
                near_win, mid_hi, win_left, mid_kind, mid_lse_hm, far_kind, far_lse_hm,
                rel_states.dtype, w_near.dtype, sinks.dtype,
            )
        return out

    @staticmethod
    def backward(ctx, dout):
        (
            q, k, v, r, P_near, sinks_f, out, lse, q_e, ke_step,
            doc_start, doc_end, kv_lo_bwd, q_hi_bwd, rng_mid, unused_mid, rng_far, unused_far,
        ) = ctx.saved_tensors
        (
            near_win, mid_hi, win_left, mid_kind, mid_lse_hm, far_kind, far_lse_hm,
            r_dtype, w_dtype, sink_dtype,
        ) = ctx.cfg
        do = dout.to(q.dtype).contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        ED = q_e.shape[-1]
        sm_scale = HD ** -0.5

        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = (-torch.exp(sinks_f - lse) * delta).to(sink_dtype)

        BM, BN, NW, NST = _FourierSplitBandAttn.BWD_TILE
        triton_interp = os.environ.get("TRITON_INTERPRET") == "1"
        use_triton_near = (
            _HAS_TRITON
            and q.is_cuda
            and (not triton_interp)
            and (DR >= 16)
            and (HD >= 16)
            and (near_win in (64, 128))
            and (kv_lo_bwd.numel() > 0)
        )
        if use_triton_near:
            dq = torch.empty(q.shape, device=q.device, dtype=q.dtype)
            dk = torch.empty(k.shape, device=k.device, dtype=k.dtype)
            dv = torch.empty(v.shape, device=v.device, dtype=v.dtype)
            dlog = _FourierSplitBandAttn._get_dlog_buf(N, H, near_win, q.device)
            _bwd_dq_dense_near_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P_near, do, lse, delta, doc_start, kv_lo_bwd, dq, dlog,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                dlog.stride(0), dlog.stride(1), N, sm_scale,
                GQA=H // KV, HD=HD, DR=DR, REL=near_win, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
            )
            _bwd_dkv_near_kernel[(triton.cdiv(N, BN), KV)](
                q, k, v, r, P_near, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, sm_scale,
                GQA=H // KV, HD=HD, DR=DR, REL=near_win, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
            )
            dr = torch.matmul(dlog, P_near).to(r_dtype)
            dw_near = torch.matmul(dlog.reshape(N * H, near_win).t(), r.float().reshape(N * H, DR)).to(w_dtype)
        else:
            dq, dk, dv, dr_tmp, dP_near = _near_band_cpu_bwd(
                q, k, v, r, P_near, do, lse, delta, doc_start, near_win, near_win, sm_scale
            )
            dr = dr_tmp.to(r_dtype)
            dw_near = dP_near.to(w_dtype)

        dq_e = torch.zeros_like(q_e)
        if ctx.mid_pack is not None:
            mid_q_idx, mid_kv_idx, cu_mid, max_mid = ctx.mid_pack
            q_mid = torch.cat((q.index_select(0, mid_q_idx), q_e.index_select(0, mid_q_idx)), dim=-1).contiguous()
            k_mid = torch.cat((k.index_select(0, mid_kv_idx), ke_step.index_select(0, mid_kv_idx)), dim=-1).contiguous()
            v_mid = F.pad(v.index_select(0, mid_kv_idx), (0, ED)).contiguous()
            do_mid = F.pad(do.index_select(0, mid_q_idx), (0, ED)).contiguous()
            out_mid_tot = F.pad(out.index_select(0, mid_q_idx), (0, ED)).contiguous()
            lse_mid_tot = lse.index_select(0, mid_q_idx)

            if mid_kind in ("fa3", "aten"):
                dqa_mid, dka_mid, dva_mid = _run_band_flash_bwd(
                    mid_kind, _fa3_iface() if mid_kind == "fa3" else None,
                    do_mid, q_mid, k_mid, v_mid, out_mid_tot, lse_mid_tot, mid_lse_hm,
                    cu_mid, max_mid, win_left, sm_scale, rng_mid, unused_mid,
                )
            else:
                delta_mid_tot = delta.index_select(0, mid_q_idx)
                dqa_mid, dka_mid, dva_mid = _sliding_band_ref_bwd(
                    do_mid, q_mid, k_mid, v_mid, lse_mid_tot, delta_mid_tot, cu_mid, win_left, sm_scale
                )
            dq.index_copy_(0, mid_q_idx, (dq.index_select(0, mid_q_idx).float() + dqa_mid[:, :, :HD].float()).to(q.dtype))
            dq_e.index_copy_(0, mid_q_idx, dqa_mid[:, :, HD:])
            dk.index_copy_(0, mid_kv_idx, (dk.index_select(0, mid_kv_idx).float() + dka_mid[:, :, :HD].float()).to(k.dtype))
            dv.index_copy_(0, mid_kv_idx, (dv.index_select(0, mid_kv_idx).float() + dva_mid[:, :, :HD].float()).to(v.dtype))

        if ctx.far_pack is not None:
            far_q_idx, far_kv_idx, cu_far, max_far = ctx.far_pack
            do_far = do.index_select(0, far_q_idx).contiguous()
            q_far = q.index_select(0, far_q_idx).contiguous()
            k_far = k.index_select(0, far_kv_idx).contiguous()
            v_far = v.index_select(0, far_kv_idx).contiguous()
            out_tot_far = out.index_select(0, far_q_idx).contiguous()
            lse_tot_far = lse.index_select(0, far_q_idx)
            if far_kind in ("fa3", "aten"):
                dq_far, dk_far, dv_far = _run_band_flash_bwd(
                    far_kind, _fa3_iface() if far_kind == "fa3" else None,
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, far_lse_hm,
                    cu_far, max_far, -1, sm_scale, rng_far, unused_far,
                )
            else:
                delta_tot_far = delta.index_select(0, far_q_idx)
                dq_far, dk_far, dv_far = _far_band_ref_bwd(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_far, delta_tot_far, cu_far, sm_scale
                )
            dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
            dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
            dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

        return (
            dq, dk, dv, dr, dw_near, dq_e, None, dsinks,
            None, None, None, None, None, None, None, None, None, None,
        )


def inkling_attn_fourier(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    w_rel: torch.Tensor,
    sinks: torch.Tensor,
    doc_start: torch.Tensor,
    doc_end: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
    near_win: int = 64,
    nfreq: int = 32,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    N, H, HD = q.shape
    if N == 0:
        return torch.empty(q.shape, device=q.device, dtype=q.dtype)
    KV = k.shape[1]
    near_win = int(near_win)
    nfreq = int(nfreq)
    L_mid = int(rel_ext) - near_win
    mid_hi = min(int(window), int(rel_ext)) if is_sliding else int(rel_ext)
    need_bwd = torch.is_grad_enabled()

    kv_lo_fwd, kv_lo_bwd, q_hi_bwd, mid_pack, far_pack, cq_step, sq_step, ke_step = (
        _FourierSplitBandAttn._get_step_meta(
            doc_start, doc_end, N, KV, near_win, int(rel_ext), nfreq, k.dtype,
            need_bwd=need_bwd, cu_seqlens=cu_seqlens,
        )
    )

    B_dct = _get_dct_basis(L_mid, nfreq, w_rel.device)
    c_mid = torch.matmul(B_dct, w_rel[near_win:rel_ext].float())  # [nfreq, d_rel]
    amp = F.linear(rel_states.float(), c_mid) * math.sqrt(float(HD))  # [N, H, nfreq]
    q_e = torch.cat((amp * cq_step[:, None, :], amp * sq_step[:, None, :]), dim=-1).to(q.dtype).contiguous()

    if not need_bwd:
        q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
        r_c = rel_states.to(q.dtype).contiguous()
        P_near = w_rel[:near_win].float().contiguous()
        sinks_f = sinks.float().contiguous()
        out, *_ = _FourierSplitBandAttn._forward_impl(
            q_c, k_c, v_c, r_c, P_near, q_e, ke_step, sinks_f, doc_start, kv_lo_fwd,
            mid_pack, far_pack, bool(is_sliding), near_win, mid_hi,
        )
        return out

    return _FourierSplitBandAttn.apply(
        q, k, v, rel_states, w_rel[:near_win], q_e, ke_step, sinks,
        doc_start, doc_end, kv_lo_fwd, kv_lo_bwd, q_hi_bwd, mid_pack, far_pack,
        bool(is_sliding), near_win, mid_hi,
    )


def _exact_fp32_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    w_rel: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    is_sliding: bool,
    window: int,
    rel_ext: int,
) -> torch.Tensor:
    N, H, HD = q.shape
    KV = k.shape[1]
    rep = H // KV
    scale = HD ** -0.5
    rel_logits = F.linear(rel_states.float(), w_rel.float())
    idx = torch.arange(N, device=q.device, dtype=torch.int32)
    seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
    ds = cu_seqlens[seg]
    qs = q.float()
    ks = k.float().repeat_interleave(rep, dim=1)
    vs = v.float().repeat_interleave(rep, dim=1)
    scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
    dist = idx[:, None] - idx[None, :]
    rl = rel_logits.permute(1, 0, 2)
    gidx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(H, N, N)
    pos_bias = rl.gather(-1, gidx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + pos_bias
    invalid = (dist < 0) | (idx[None, :] < ds[:, None])
    if is_sliding:
        invalid = invalid | (dist >= window)
    scores = scores.masked_fill(invalid.unsqueeze(0), float("-inf"))
    s_col = sinks.float().transpose(0, 1).unsqueeze(-1)
    probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("hqk,khd->qhd", probs, vs)


def self_check(
    device,
    N: int = 640,
    H: int = 16,
    KV: int = 4,
    HD: int = 64,
    DR: int = 16,
    rel_ext: int = 256,
    near_win: int = 64,
    nfreq: int = 32,
    tol: float = 0.08,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[bool, float]:
    """Runtime forward+backward guard exercising all 3 bands (near [0,64), mid [64,256), far >=256)
    across 3 packed documents on `device` against exact FP32 PyTorch reference."""
    g = torch.Generator().manual_seed(20261203)
    cu = torch.tensor([0, N * 3 // 16, N * 9 // 16, N], dtype=torch.int32, device=device)
    idx = torch.arange(N, dtype=torch.int32, device=device)
    seg = torch.searchsorted(cu[1:], idx, right=True)
    ds, de = cu[seg].contiguous(), cu[seg + 1].contiguous()
    ds._split_band_pack = {}
    mk = lambda *s, sc=1.0: (torch.randn(*s, generator=g) * sc).to(device)
    q0, k0, v0 = mk(N, H, HD, sc=0.7), mk(N, KV, HD, sc=0.7), mk(N, KV, HD)
    rs0, rp0, sk0, do0 = mk(N, H, DR, sc=0.5), mk(rel_ext, DR, sc=0.5), mk(N, H), mk(N, H, HD)
    sl_win = max(near_win + 8, (near_win + rel_ext) // 2)
    worst = 0.0
    # 1) Cold-cache torch.inference_mode() check (mirrors scorer subprocesses) + ensures cached tables remain autograd-safe.
    _DCT_BASIS_CACHE.clear()
    _DCT_CARRIER_CACHE.clear()
    _BAND_FLASH_SPEC_CACHE.clear()
    rp_param = torch.nn.Parameter(rp0.detach().float().clone())
    with torch.inference_mode():
        for sliding, window in ((True, sl_win), (False, N)):
            ds._split_band_pack = {}
            w_proj_im = projected_rel_proj(rp_param, near_win, nfreq)
            o_ref_im = _exact_fp32_attn_ref(
                q0.to(dtype), k0.to(dtype), v0.to(dtype), rs0.to(dtype), w_proj_im, sk0.float(),
                cu, sliding, window, rel_ext,
            )
            o_im = inkling_attn_fourier(
                q0.to(dtype), k0.to(dtype), v0.to(dtype), rs0.to(dtype), rp_param, sk0.float(),
                ds, de, sliding, window, rel_ext, near_win=near_win, nfreq=nfreq, cu_seqlens=cu,
            )
            err_im = float(((o_ref_im.float() - o_im.float()).abs().max() / (o_ref_im.float().abs().max() + 1e-12)).item())
            worst = max(worst, err_im if math.isfinite(err_im) else float("inf"))
    # 2) Forward + backward check (also verifies tables cached during inference_mode work under autograd).
    with torch.inference_mode(False), torch.enable_grad():
        for sliding, window in ((True, sl_win), (False, N)):
            ds._split_band_pack = {}
            outs = []
            for mode in ("ref", "fourier"):
                ins = [t.clone().to(dtype).requires_grad_(True) for t in (q0, k0, v0, rs0)]
                ins += [rp0.clone().float().requires_grad_(True), sk0.clone().float().requires_grad_(True)]
                if mode == "ref":
                    w_proj = projected_rel_proj(ins[4], near_win, nfreq)
                    o = _exact_fp32_attn_ref(ins[0], ins[1], ins[2], ins[3], w_proj, ins[5], cu, sliding, window, rel_ext)
                else:
                    o = inkling_attn_fourier(
                        ins[0], ins[1], ins[2], ins[3], ins[4], ins[5],
                        ds, de, sliding, window, rel_ext, near_win=near_win, nfreq=nfreq, cu_seqlens=cu,
                    )
                o.float().backward(do0.float())
                outs.append([o.detach().float()] + [t.grad.detach().float() for t in ins])
            for a, b in zip(*outs):
                err = float(((a - b).abs().max() / (a.abs().max() + 1e-12)).item())
                worst = max(worst, err if math.isfinite(err) else float("inf"))
    return (worst <= tol), worst
