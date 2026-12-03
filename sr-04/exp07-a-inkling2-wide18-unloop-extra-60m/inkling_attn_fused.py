"""Fused SM90 Triton + Split-Band Hopper FA3/FA2 for Inkling 2 Mini (`sr-04/exp07`).

Combines:
  1. `sr-72/d-inkling-attn@e5a7bec9`: In-tile relative-lag bias (`[BM, DR] @ [DR, LAGW]` `tl.dot` + `tl.gather`) with
     SM90 spill-free tiles (`FWD_TILE=(64,64,8,2)`, `BWD_TILE=(32,64,8,2)` rolled GQA loop supporting arbitrary
     `GQA = H // KV`, including `20Q / 4KV = 5` at `D=1280`, `local_spill=0B`), PLUS `BIAS_MODE = "hyb"` (`DENSE_DRL=True`
     in `_bwd_dq_kernel`: eliminates inverse `tl.gather` and 64-slot `tl.atomic_add`, storing `d_rel_logits [N, H, REL]`
     densely and computing `dr = drl @ P` and `dP = drl.T @ r` via Hopper Tensor Core cuBLAS GEMMs).
  2. `SplitBandInklingAttn`: For Full-32K global visits (`is_sliding=False`), `pos_bias == 0` identically for
     `dist >= rel_ext` (`1024`). Partitions causal support per packed document `[s, e)` into:
       - Near band (`dist < rel_ext` + per-token sink): computed by `_fwd_kernel(..., IS_SLIDING=True, WINDOW=rel_ext)`.
       - Far band (`dist >= rel_ext` on docs with `L = e - s > rel_ext`): exact causal varlen bijection between
         `Q[s + rel_ext : e]` and `K[s : e - rel_ext], V[s : e - rel_ext]` (`96.9%` of Full-32K causal FLOPs),
         executed on Hopper FlashAttention-3 (`kernels-community/flash-attn3` offline cache if present, else
         `aten::_flash_attention_forward` / `_backward`) and merged via associative `logaddexp(lse_near, lse_far)`.
  3. Step-hoisted `precompute_attn_bounds`: computes near-band tile bounds + ragged far-pack indices ONCE per step in
     `build_doc_meta`, and skips backward buffer saves under `@torch.no_grad()` dev scoring.
"""
import os
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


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
                if "HF_HOME" in os.environ:
                    raise
                for cand in ("/root/.cache/huggingface", "/tmp/huggingface"):
                    if os.path.isdir(cand):
                        os.environ["HF_HOME"] = cand
                        break
                mod = get_kernel("kernels-community/flash-attn3", version=1)
            _FA3 = mod.flash_attn_interface
        except Exception:
            _FA3 = False
    return _FA3 or None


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
    def _fwd_kernel(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
                    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                    GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                    IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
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
    def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS, DRL,
                       sqn, sqh, skn, skh, srn, srh, ssn, sln, slh, N, sm_scale, n_slots,
                       GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                       IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
                       DENSE_DRL: tl.constexpr = False):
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
        tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
                 mask=mask_m[:, None])
        if not DENSE_DRL:
            tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype),
                     mask=mask_m[:, None])

    @triton.jit
    def _bwd_dkv_kernel(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
                        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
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
        tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype),
                 mask=mask_n[:, None])
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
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
    """Vectorized ragged far-band (`dist >= rel_ext`) index bijection across packed documents."""
    if N <= rel_ext:
        return None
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


def precompute_attn_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, window: int, rel_ext: int = 1024,
                           need_bwd: bool = True):
    """Precompute sliding near-band bounds + full split-band `(near_bounds + far_pack)` once per step."""
    N = int(doc_start.numel())
    if N == 0:
        z = torch.zeros((0,), dtype=torch.int32, device=doc_start.device)
        return (z, z, z), (z, z, z, None)
    bm_f, bn_f = SplitBandInklingAttn.FWD_TILE[:2]
    s_kv_f, _ = _block_bounds(doc_start, doc_end, N, True, window, bm_f, bn_f)
    if rel_ext == window:
        n_kv_f = s_kv_f
    else:
        n_kv_f, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, bm_f, bn_f)
    far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext)
    if not need_bwd:
        return (s_kv_f, None, None), (n_kv_f, None, None, far_pack)
    bm_b, bn_b = SplitBandInklingAttn.BWD_TILE[:2]
    s_kv_b, s_qh_b = _block_bounds(doc_start, doc_end, N, True, window, bm_b, bn_b)
    if rel_ext == window:
        n_kv_b, n_qh_b = s_kv_b, s_qh_b
    else:
        n_kv_b, n_qh_b = _block_bounds(doc_start, doc_end, N, True, rel_ext, bm_b, bn_b)
    return (s_kv_f, s_kv_b, s_qh_b), (n_kv_f, n_kv_b, n_qh_b, far_pack)


def _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale: float):
    """Exact CPU / FP32 far-band varlen causal FlashAttention fallback (for `TRITON_INTERPRET=1` & FP32 parity tests)."""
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
    """Exact CPU / FP32 far-band backward given merged total `out_tot_far`, `lse_tot_far`, `delta_tot_far`."""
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


class SplitBandInklingAttn(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64
    BIAS_MODE = "hyb"  # "hyb": in-tile fwd bias + dense zero-atomic d_rel_logits + cuBLAS dr/dP (0B SM90 spill)
    FAR_BACKEND = "auto"  # "auto" prefers FA3 if cached offline, else aten::_flash_attention_forward, else CPU ref

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int, kv_lo_fwd=None, kv_lo_bwd=None, q_hi_bwd=None, far_pack=None, has_bounds: bool = False):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        near_win = window if is_sliding else rel_ext
        need_grad = any(ctx.needs_input_grad[:6])

        BM, BN, NW, NST = SplitBandInklingAttn.FWD_TILE
        if kv_lo_fwd is None:
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, near_win, BM, BN)
        if (not is_sliding) and (not has_bounds):
            far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext)

        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )

        if is_sliding or far_pack is None:
            if need_grad:
                if kv_lo_bwd is None or q_hi_bwd is None:
                    BM_B, BN_B = SplitBandInklingAttn.BWD_TILE[:2]
                    kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM_B, BN_B)
                ctx.has_far = False
                ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd)
                ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, "none")
                ctx.tile = SplitBandInklingAttn.BWD_TILE
            return out

        far_q_idx, far_kv_idx, cu_far, max_far = far_pack
        q_far = q.index_select(0, far_q_idx)
        k_far = k.index_select(0, far_kv_idx)
        v_far = v.index_select(0, far_kv_idx)
        cuda_ok = q.is_cuda and (q.dtype in (torch.bfloat16, torch.float16))
        fa3 = _fa3_iface() if (cuda_ok and SplitBandInklingAttn.FAR_BACKEND == "auto" and HD in (64, 96, 128, 192, 256)) else None
        if fa3 is not None:
            far_mode = "fa3"
            out_far, lse_fa = fa3._flash_attn_forward(
                q_far, k_far, v_far, None, None, None, None, cu_far, cu_far, None, None, None, max_far, max_far,
                None, None, None, None, None, None, None, None, None, sm_scale,
                causal=True, window_size_left=-1, window_size_right=0, attention_chunk=0, softcap=0.0,
                num_splits=1, pack_gqa=None, sm_margin=0,
            )[:2]
            lse_far = lse_fa.transpose(0, 1)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)
        elif cuda_ok and SplitBandInklingAttn.FAR_BACKEND != "torch":
            far_mode = "aten"
            out_far, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=sm_scale
            )
            lse_far = lse_fa.transpose(0, 1)
        else:
            far_mode = "ref"
            out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

        lse_near_sub = lse.index_select(0, far_q_idx)
        out_near_sub = out.index_select(0, far_q_idx).float()
        lse_sub = torch.logaddexp(lse_near_sub, lse_far)
        w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
        w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
        out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)
        out.index_copy_(0, far_q_idx, out_sub)

        if need_grad:
            lse.index_copy_(0, far_q_idx, lse_sub)
            if kv_lo_bwd is None or q_hi_bwd is None:
                BM_B, BN_B = SplitBandInklingAttn.BWD_TILE[:2]
                kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, near_win, BM_B, BN_B)
            ctx.has_far = True
            ctx.save_for_backward(
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                far_q_idx, far_kv_idx, cu_far, rng_state, unused,
            )
            ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_far, far_mode)
            ctx.tile = SplitBandInklingAttn.BWD_TILE
        return out

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        near_win, rel_ext, r_dtype, p_dtype, s_dtype, max_far, far_mode = ctx.cfg
        if ctx.has_far:
            (q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
             far_q_idx, far_kv_idx, cu_far, rng_state, unused) = saved
        else:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd = saved

        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        BM, BN, NW, NST = ctx.tile
        NS = SplitBandInklingAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        dense_drl = SplitBandInklingAttn.BIAS_MODE == "hyb"

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        if dense_drl:
            drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
            dr_buf = r
            dps = r
            sln, slh = drl.stride(0), drl.stride(1)
        else:
            drl = r
            dr_buf = torch.empty_like(r)
            dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
            sln, slh = r.stride(0), r.stride(1)

        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr_buf, dps, drl,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            sln, slh, N, sm_scale, NS, DENSE_DRL=dense_drl, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, sm_scale, **common,
        )
        if dense_drl:
            dr = torch.matmul(drl, P.to(drl.dtype))
            dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)
            del drl
        else:
            dr = dr_buf
            dP = dps.sum(0).to(p_dtype)

        if ctx.has_far:
            q_far = q.index_select(0, far_q_idx)
            k_far = k.index_select(0, far_kv_idx)
            v_far = v.index_select(0, far_kv_idx)
            do_far = do.index_select(0, far_q_idx)
            out_tot_far = out.index_select(0, far_q_idx)
            if far_mode == "fa3":
                fa3 = _fa3_iface()
                lse_tot_fa = lse.index_select(0, far_q_idx).transpose(0, 1).contiguous()
                dq_far = torch.empty_like(q_far)
                dk_far = torch.empty_like(k_far)
                dv_far = torch.empty_like(v_far)
                fa3._flash_attn_backward(
                    do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                    cu_far, cu_far, None, None, max_far, max_far,
                    dq_far, dk_far, dv_far, sm_scale, True, -1, 0, 0.0, False, 0,
                )
            elif far_mode == "aten":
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

        return (
            dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype),
            None, None, None, None, None, None, None, None, None, None,
        )


InklingAttnFused = SplitBandInklingAttn


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       bounds=None):
    if bounds is not None:
        if len(bounds) == 4:
            kv_lo_f, kv_lo_b, q_hi_b, far_pack = bounds
        else:
            kv_lo_f, kv_lo_b, q_hi_b = bounds
            far_pack = None
        return SplitBandInklingAttn.apply(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
            kv_lo_f, kv_lo_b, q_hi_b, far_pack, True,
        )
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
    )
