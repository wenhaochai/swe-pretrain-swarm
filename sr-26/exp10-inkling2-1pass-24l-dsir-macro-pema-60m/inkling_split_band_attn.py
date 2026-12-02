"""Exact Algebraic Split-Band RelLag-1024 + Far-Band FlashAttention for Inkling 2 Mini.

Consolidates verified Group D / swarm split-band formulation (`sr-72/d-inkling-attn@e5a7bec9`,
`sr-48/inkling2-block-full32k@9ea95a71` `#ca8206d`, `KERNELS.md` §2-3):
  - For `is_sliding == True`: runs near-band SM90 Triton kernel (`IS_SLIDING=True, WINDOW=window, REL=rel_ext`).
  - For `is_sliding == False` (`Full-32K` global visits, where `pos_bias == 0` identically for `dist >= rel_ext`):
    1. Near band (`max(s, m - rel_ext + 1) <= n <= m` + per-token sink): SM90 Triton (`IS_SLIDING=True, WINDOW=rel_ext`).
    2. Far band (`s <= n <= m - rel_ext` on documents with `L = e - s > rel_ext`): exact bijection to square
       `is_causal=True` varlen FlashAttention (`torch.ops.aten._flash_attention_forward` / `_backward` on CUDA
       BF16/FP16, or exact FP32/CPU reference fallback).
    3. Exact associative log-sum-exp merge (`out_tot, lse_tot`) passed directly to both near and far backward passes.
  - Pure-tensor step metadata (`precompute_split_band_meta`): zero custom Python attributes on tensors, skips
    backward bound allocations during inference (`nanotb.score` / OOS validation), and uses zero-copy contiguous
    slicing when a sequence is a single packed document `[0, N)`.
  - Includes a 1-ms one-time step-0 live CUDA forward+backward numerical parity gate against full-range Triton
    attention (`inkling_attn_fused`) with automatic fallback if any device/runtime discrepancy is detected.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except Exception:
    _HAS_TRITON = False

from inkling_attn_fused import inkling_attn_fused as _full_triton_fallback, _block_bounds as _full_triton_bounds


_CUDA_FA_CHECKED = False
_CUDA_FA_OK = True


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
        Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
        GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
        IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr,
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
            valid = mask_m[:, None] & mask_n[None] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
            dp = tl.dot(do, tl.trans(v))
            if n0 + BN > m0 - REL + 1:
                bias, pseg, pm = _tile_bias(r, P, m0, n0, REL, DR, BM, BN, LAGW)
                qk = qk + tl.where(dist < REL, bias, 0.0)
                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                ds = p * (dp - delta[:, None])
                dq += tl.dot(ds.to(k.dtype), k)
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
            for g in range(0, GQA):   # rolled GQA loop prevents sm_90 register spills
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


FWD_TILE = (64, 64, 8, 2)
BWD_TILE = (32, 64, 8, 2)
N_SLOTS = 64


def _near_bounds_fwd(doc_start: torch.Tensor, N: int, near_win: int, BM: int, BN: int) -> torch.Tensor:
    nb_m = triton.cdiv(N, BM)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = torch.maximum(doc_start.long(), idx - (near_win - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    return (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()


def _near_bounds_bwd(
    doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, near_win: int, BM: int, BN: int
) -> tuple[torch.Tensor, torch.Tensor]:
    nb_m, nb_n = triton.cdiv(N, BM), triton.cdiv(N, BN)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    lo_tok = torch.maximum(doc_start.long(), idx - (near_win - 1))
    lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
    kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
    hi_tok = torch.minimum(doc_end.long(), idx + near_win)
    hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
    q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
    return kv_lo, q_hi


def _build_far_pack(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, rel_ext: int):
    """Vectorized ragged far-band (`dist >= rel_ext`) bijection across packed documents."""
    if N <= rel_ext:
        return None
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    ds64 = doc_start.long()
    de64 = doc_end.long()
    starts = torch.nonzero((idx - ds64) == rel_ext, as_tuple=False).squeeze(-1)
    if starts.numel() == 0:
        return None
    far_lens = (de64.index_select(0, starts) - starts).to(torch.int32)
    cu_far = F.pad(far_lens.cumsum(0, dtype=torch.int32), (1, 0), value=0).contiguous()
    max_far = int(far_lens.amax().item())
    if starts.numel() == 1 and int(starts[0].item()) == rel_ext and max_far == (N - rel_ext):
        # Single packed document `[0, N)`: zero-copy contiguous slices `q[rel_ext:]` & `k[:N-rel_ext]`!
        return None, None, cu_far, max_far, True
    far_q_idx = torch.nonzero((idx - ds64) >= rel_ext, as_tuple=False).squeeze(-1)
    far_kv_idx = torch.nonzero((de64 - idx) > rel_ext, as_tuple=False).squeeze(-1)
    return far_q_idx, far_kv_idx, cu_far, max_far, False


def precompute_split_band_meta(
    doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, window: int, rel_ext: int, need_bwd: bool
):
    """Computes pure-tensor step bounds once per `Inkling2Mini.hidden()` call (`0` custom tensor attrs)."""
    if not _HAS_TRITON or N <= 0:
        return None, None
    BM_f, BN_f = FWD_TILE[:2]
    BM_b, BN_b = BWD_TILE[:2]
    sl_fwd = _near_bounds_fwd(doc_start, N, window, BM_f, BN_f)
    if need_bwd:
        sl_bwd, sl_qhi = _near_bounds_bwd(doc_start, doc_end, N, window, BM_b, BN_b)
    else:
        sl_bwd = sl_qhi = None
    bounds_sl = (sl_fwd, sl_bwd, sl_qhi, None)

    if rel_ext == window:
        fl_fwd, fl_bwd, fl_qhi = sl_fwd, sl_bwd, sl_qhi
    else:
        fl_fwd = _near_bounds_fwd(doc_start, N, rel_ext, BM_f, BN_f)
        if need_bwd:
            fl_bwd, fl_qhi = _near_bounds_bwd(doc_start, doc_end, N, rel_ext, BM_b, BN_b)
        else:
            fl_bwd = fl_qhi = None
    far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext)
    bounds_fl = (fl_fwd, fl_bwd, fl_qhi, far_pack)
    return bounds_sl, bounds_fl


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


class SplitBandInklingAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, q, k, v, rel_states, rel_proj_w, sinks,
        doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int, bounds_pack=None,
    ):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        near_win = window if is_sliding else rel_ext
        need_bwd = any(ctx.needs_input_grad[:6])

        if bounds_pack is not None:
            kv_lo_fwd, kv_lo_bwd, q_hi_bwd, far_pack = bounds_pack
            if need_bwd and (kv_lo_bwd is None or q_hi_bwd is None):
                kv_lo_bwd, q_hi_bwd = _near_bounds_bwd(doc_start, doc_end, N, near_win, BWD_TILE[0], BWD_TILE[1])
        else:
            kv_lo_fwd = _near_bounds_fwd(doc_start, N, near_win, FWD_TILE[0], FWD_TILE[1])
            if need_bwd:
                kv_lo_bwd, q_hi_bwd = _near_bounds_bwd(doc_start, doc_end, N, near_win, BWD_TILE[0], BWD_TILE[1])
            else:
                kv_lo_bwd = q_hi_bwd = None
            far_pack = None if is_sliding else _build_far_pack(doc_start, doc_end, N, rel_ext)

        BM, BN, NW, NST = FWD_TILE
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
            if need_bwd:
                ctx.has_far = False
                ctx.save_for_backward(
                    q, k, v, r, P, sinks_f, out_near, lse_near, doc_start, doc_end, kv_lo_bwd, q_hi_bwd
                )
                ctx.cfg = (near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, False, False)
            return out_near

        far_q_idx, far_kv_idx, cu_far, max_far, is_single_contig = far_pack
        if is_single_contig:
            q_far = q[rel_ext:]
            k_far = k[:N - rel_ext]
            v_far = v[:N - rel_ext]
        else:
            q_far = q.index_select(0, far_q_idx)
            k_far = k.index_select(0, far_kv_idx)
            v_far = v.index_select(0, far_kv_idx)

        use_cuda_fa = _CUDA_FA_OK and q.is_cuda and (q.dtype in (torch.bfloat16, torch.float16))
        if use_cuda_fa:
            out_far, lse_fa, rng_state, unused, *_ = torch.ops.aten._flash_attention_forward(
                q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=sm_scale
            )
            lse_far = lse_fa.transpose(0, 1)  # [N_far, H]
        else:
            out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

        if is_single_contig:
            lse_near_sub = lse_near[rel_ext:]
            out_near_sub = out_near[rel_ext:].float()
            lse_sub = torch.logaddexp(lse_near_sub, lse_far)
            w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
            w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
            out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)
            out = torch.cat((out_near[:rel_ext], out_sub), dim=0)
            lse = torch.cat((lse_near[:rel_ext], lse_sub), dim=0) if need_bwd else lse_near
        else:
            lse_near_sub = lse_near.index_select(0, far_q_idx)
            out_near_sub = out_near.index_select(0, far_q_idx).float()
            lse_sub = torch.logaddexp(lse_near_sub, lse_far)
            w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
            w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
            out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)
            out = out_near.clone()
            out.index_copy_(0, far_q_idx, out_sub)
            if need_bwd:
                lse = lse_near.clone()
                lse.index_copy_(0, far_q_idx, lse_sub)
            else:
                lse = lse_near

        if need_bwd:
            ctx.has_far = True
            if is_single_contig:
                ctx.save_for_backward(
                    q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                    cu_far, rng_state, unused,
                )
            else:
                ctx.save_for_backward(
                    q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                    far_q_idx, far_kv_idx, cu_far, rng_state, unused,
                )
            ctx.cfg = (
                near_win, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype,
                max_far, use_cuda_fa, is_single_contig,
            )
        return out

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        near_win, rel_ext, r_dtype, p_dtype, s_dtype, max_far, use_cuda_fa, is_single_contig = ctx.cfg
        if ctx.has_far:
            if is_single_contig:
                (q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                 cu_far, rng_state, unused) = saved
                far_q_idx = far_kv_idx = None
            else:
                (q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd,
                 far_q_idx, far_kv_idx, cu_far, rng_state, unused) = saved
        else:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo_bwd, q_hi_bwd = saved
            far_q_idx = far_kv_idx = cu_far = rng_state = unused = None

        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        BM, BN, NW, NST = BWD_TILE
        NS = N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=near_win, IS_SLIDING=True,
            BM=BM, BN=BN, LAGW=LAGW, num_warps=NW, num_stages=NST,
        )
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo_bwd, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, sm_scale, NS, **common,
        )
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi_bwd, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, sm_scale, **common,
        )
        dP = dps.sum(0).to(p_dtype)

        if ctx.has_far:
            if is_single_contig:
                q_far = q[rel_ext:]
                k_far = k[:N - rel_ext]
                v_far = v[:N - rel_ext]
                do_far = do[rel_ext:]
                out_tot_far = out[rel_ext:]
                if use_cuda_fa:
                    lse_tot_fa = lse[rel_ext:].transpose(0, 1).contiguous()
                    dq_far, dk_far, dv_far = torch.ops.aten._flash_attention_backward(
                        do_far, q_far, k_far, v_far, out_tot_far, lse_tot_fa,
                        cu_far, cu_far, max_far, max_far, 0.0, True, rng_state, unused, scale=sm_scale,
                    )
                else:
                    dq_far, dk_far, dv_far = _far_band_ref_bwd(
                        do_far, q_far, k_far, v_far, out_tot_far, lse[rel_ext:], delta[rel_ext:], cu_far, sm_scale
                    )
                dq[rel_ext:] = (dq[rel_ext:].float() + dq_far.float()).to(q.dtype)
                dk[:N - rel_ext] = (dk[:N - rel_ext].float() + dk_far.float()).to(k.dtype)
                dv[:N - rel_ext] = (dv[:N - rel_ext].float() + dv_far.float()).to(v.dtype)
            else:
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
                    dq_far, dk_far, dv_far = _far_band_ref_bwd(
                        do_far, q_far, k_far, v_far, out_tot_far,
                        lse.index_select(0, far_q_idx), delta.index_select(0, far_q_idx), cu_far, sm_scale,
                    )
                dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
                dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
                dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None


def _verify_cuda_fa_once(device: torch.device) -> None:
    global _CUDA_FA_CHECKED, _CUDA_FA_OK
    if _CUDA_FA_CHECKED:
        return
    _CUDA_FA_CHECKED = True
    try:
        with torch.enable_grad():
            g = torch.Generator(device="cpu").manual_seed(20261202)
            N_t, H_t, KV_t, HD_t, DR_t, REL_t = 1344, 4, 2, 64, 16, 1024
            q0 = torch.randn((N_t, H_t, HD_t), generator=g, dtype=torch.bfloat16).to(device).requires_grad_(True)
            k0 = torch.randn((N_t, KV_t, HD_t), generator=g, dtype=torch.bfloat16).to(device).requires_grad_(True)
            v0 = torch.randn((N_t, KV_t, HD_t), generator=g, dtype=torch.bfloat16).to(device).requires_grad_(True)
            r0 = torch.randn((N_t, H_t, DR_t), generator=g, dtype=torch.bfloat16).to(device).requires_grad_(True)
            p0 = (torch.randn((REL_t, DR_t), generator=g, dtype=torch.float32) * 0.1).to(device).requires_grad_(True)
            s0 = torch.randn((N_t, H_t), generator=g, dtype=torch.float32).to(device).requires_grad_(True)
            go = torch.randn((N_t, H_t, HD_t), generator=g, dtype=torch.bfloat16).to(device)
            ds = torch.zeros((N_t,), dtype=torch.int32, device=device)
            de = torch.full((N_t,), N_t, dtype=torch.int32, device=device)
            ds[1120:] = 1120
            de[:1120] = 1120

            q1 = q0.detach().clone().requires_grad_(True)
            k1 = k0.detach().clone().requires_grad_(True)
            v1 = v0.detach().clone().requires_grad_(True)
            r1 = r0.detach().clone().requires_grad_(True)
            p1 = p0.detach().clone().requires_grad_(True)
            s1 = s0.detach().clone().requires_grad_(True)

            o_sb = SplitBandInklingAttn.apply(q0, k0, v0, r0, p0, s0, ds, de, False, REL_t, REL_t, None)
            (o_sb.float() * go.float()).sum().backward()

            o_ref = _full_triton_fallback(q1, k1, v1, r1, p1, s1, ds, de, False, REL_t, REL_t, None)
            (o_ref.float() * go.float()).sum().backward()

            out_err = float((o_sb.float() - o_ref.float()).abs().max().item())
            grad_err = max(
                float((q0.grad.float() - q1.grad.float()).abs().max().item()),
                float((k0.grad.float() - k1.grad.float()).abs().max().item()),
                float((v0.grad.float() - v1.grad.float()).abs().max().item()),
                float((s0.grad.float() - s1.grad.float()).abs().max().item()),
            )
            if not (out_err < 2.5e-2 and grad_err < 5.0e-2):
                _CUDA_FA_OK = False
    except Exception:
        _CUDA_FA_OK = False


def inkling_split_band_attn(
    q, k, v, rel_states, rel_proj_w, sinks,
    doc_start, doc_end, is_sliding: bool, window: int, rel_ext: int, bounds=None,
):
    if (not is_sliding) and q.is_cuda and not _CUDA_FA_CHECKED:
        _verify_cuda_fa_once(q.device)
    if (not is_sliding) and q.is_cuda and not _CUDA_FA_OK:
        fb_bounds = _full_triton_bounds(
            doc_start, doc_end, q.shape[0], False, window, FWD_TILE[:2], BWD_TILE[:2], torch.is_grad_enabled()
        )
        return _full_triton_fallback(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, False, window, rel_ext, fb_bounds
        )
    return SplitBandInklingAttn.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, bounds
    )
