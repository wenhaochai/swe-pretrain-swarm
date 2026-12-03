"""Group D SM90 Inkling attention (`sr-72` fused tile-lag Triton + self-tested `sr-48` Split-Band Full-32K FA).

- Sliding-1024 layers (`is_sliding=True`, 15 of 18 layers): run `InklingAttnFused` (`FWD_TILE=(64,64,8,2)`,
  `BWD_TILE=(32,64,8,2)` with rolled GQA loop so sm_90 backward spills <= 24 B vs 728 B at BM=64).
- Full-32K layers (`is_sliding=False`, 3 of 18 layers at L5/L11/L17): exact algebraic split-band decomposition
  (`SplitBandInklingAttn`) into near-band `[max(doc_start, m - rel_ext + 1), m]` (Triton `_fwd_kernel` with
  `rel_bias` + `sinks`) and far-band `[doc_start, m - rel_ext]` (varlen FlashAttention `aten::_flash_attention_forward`
  merged via associative `logaddexp`, and `aten::_flash_attention_backward` using merged `out_tot, lse_tot`).
- On first CUDA Full-32K invocation, `_probe_split_band_cuda` verifies 7-tensor forward+backward parity
  (`out, dq, dk, dv, dr, dP, dsinks`) against `InklingAttnFused` on multi-doc GQA inputs, falling back deterministically
  to `InklingAttnFused` if any tolerance or schema check fails.
"""
import os
import torch
import torch.nn.functional as F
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
def _bwd_dq_kernel(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                   sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                   GQA: tl.constexpr, HD: tl.constexpr, DR: tl.constexpr, REL: tl.constexpr, WINDOW: tl.constexpr,
                   IS_SLIDING: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, LAGW: tl.constexpr):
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
        # Single branch for SSA dominance on real CUDA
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
    tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype),
             mask=mask_m[:, None])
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
        for g in range(0, GQA):   # rolled GQA loop: prevents sm_90 register spills (sr-59 / sr-72)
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
    """kv_lo[q block] (first kv token, floored to BN) and q_hi[kv block] (one past the last query token)."""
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
    return kv_lo, q_hi


def _build_far_pack(doc_start, doc_end, N: int, rel_ext: int, max_seqlen: int = 0):
    """Vectorized ragged far-band (`dist >= rel_ext`) index bijection across packed documents."""
    if max_seqlen > 0 and max_seqlen <= rel_ext:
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
    max_far = int(max_seqlen - rel_ext) if max_seqlen > rel_ext else int(far_lens.amax().item())
    return far_q_idx, far_kv_idx, cu_far, max_far


def precompute_attn_bounds(doc_start, doc_end, N: int, window: int, need_bwd: bool, rel_ext: int = 1024,
                           max_seqlen: int = 0):
    """Precompute sliding, full, and split-band bounds once per packed sequence."""
    BM_f, BN_f, _, _ = InklingAttnFused.FWD_TILE
    sl_fwd, _ = _block_bounds(doc_start, doc_end, N, True, window, BM_f, BN_f)
    fl_fwd, _ = _block_bounds(doc_start, doc_end, N, False, window, BM_f, BN_f)
    if need_bwd:
        BM_b, BN_b, _, _ = InklingAttnFused.BWD_TILE
        sl_bwd = _block_bounds(doc_start, doc_end, N, True, window, BM_b, BN_b)
        fl_bwd = _block_bounds(doc_start, doc_end, N, False, window, BM_b, BN_b)
    else:
        sl_bwd = None
        fl_bwd = None
    if window == rel_ext:
        near_bounds = (sl_fwd, sl_bwd)
    else:
        nf, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM_f, BN_f)
        nb = _block_bounds(doc_start, doc_end, N, True, rel_ext, *InklingAttnFused.BWD_TILE[:2]) if need_bwd else None
        near_bounds = (nf, nb)
    far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext, max_seqlen=max_seqlen)
    return (sl_fwd, sl_bwd), (fl_fwd, fl_bwd), (near_bounds, far_pack)


class InklingAttnFused(torch.autograd.Function):
    FWD_TILE = (64, 64, 8, 2)
    BWD_TILE = (32, 64, 8, 2)
    N_SLOTS = 64

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                rel_ext: int, bounds=None):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        A = InklingAttnFused
        BM, BN, NW, NST = A.FWD_TILE
        if bounds is not None:
            kv_lo, bwd_bounds = bounds
        else:
            kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
            bwd_bounds = None
        out = torch.empty_like(q)
        lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, HD ** -0.5,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST)
        ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
        ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
        ctx.tile = A.BWD_TILE
        ctx.bwd_bounds = bwd_bounds
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
        is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        BM, BN, NW, NST = ctx.tile
        if ctx.bwd_bounds is not None:
            kv_lo, q_hi = ctx.bwd_bounds
        else:
            kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
        NS = InklingAttnFused.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)
        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                      LAGW=LAGW, num_warps=NW, num_stages=NST)
        _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, NS, **common)
        _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
            q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
            N, HD ** -0.5, **common)
        dP = dps.sum(0).to(p_dtype)
        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None


def _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale: float):
    """Exact FP32/CPU far-band varlen causal FlashAttention fallback (for TRITON_INTERPRET=1 & CPU tests)."""
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    out_far = torch.empty_like(q_far)
    lse_far = torch.empty((N_far, H), dtype=torch.float32, device=q_far.device)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        qf, kf, vf = q_far[a:b].float(), ke.float(), ve.float()
        sc = torch.einsum("mhd,nhd->hmn", qf, kf) * sm_scale
        idx_m = torch.arange(M, device=q_far.device)
        sc = sc.masked_fill(idx_m[:, None] < idx_m[None, :], float("-inf"))
        lse_d = torch.logsumexp(sc, dim=-1)
        p_d = torch.exp(sc - lse_d.unsqueeze(-1)).to(q_far.dtype).float()
        out_far[a:b] = torch.einsum("hmn,nhd->mhd", p_d, vf).to(q_far.dtype)
        lse_far[a:b] = lse_d.transpose(0, 1)
    return out_far, lse_far


def _far_band_ref_bwd(do_far, q_far, k_far, v_far, lse_tot_far, delta_tot_far, cu_far, sm_scale: float):
    """Exact FP32/CPU far-band backward given merged total `lse_tot_far [N_far, H]` and `delta_tot_far`."""
    N_far, H, HD = q_far.shape
    KV = k_far.shape[1]
    gqa = H // KV
    dq_far = torch.empty_like(q_far)
    dk_far = torch.empty_like(k_far)
    dv_far = torch.empty_like(v_far)
    cu_cpu = cu_far.tolist()
    for d in range(len(cu_cpu) - 1):
        a, b = cu_cpu[d], cu_cpu[d + 1]
        M = b - a
        if M <= 0:
            continue
        ke = k_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else k_far[a:b]
        ve = v_far[a:b].repeat_interleave(gqa, dim=1) if gqa > 1 else v_far[a:b]
        qf, kf, vf, dof = q_far[a:b].float(), ke.float(), ve.float(), do_far[a:b].float()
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

    @staticmethod
    def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, rel_ext: int, split_meta=None):
        q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        r = rel_states.to(q.dtype).contiguous()
        P = rel_proj_w.float().contiguous()
        sinks_f = sinks.float().contiguous()
        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        BM, BN, NW, NST = SplitBandInklingAttn.FWD_TILE

        if split_meta is not None:
            near_bounds, far_pack = split_meta
            kv_lo_fwd, bwd_bounds = near_bounds
        else:
            kv_lo_fwd, _ = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM, BN)
            bwd_bounds = None
            far_pack = _build_far_pack(doc_start, doc_end, N, rel_ext)

        out_near = torch.empty_like(q)
        lse_near = torch.empty((N, H), dtype=torch.float32, device=q.device)
        _fwd_kernel[(triton.cdiv(N, BM), H)](
            q, k, v, r, P, sinks_f, doc_start, kv_lo_fwd, out_near, lse_near,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
            N, sm_scale,
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=rel_ext, IS_SLIDING=True, BM=BM, BN=BN,
            LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
        )

        if far_pack is None:
            ctx.has_far = False
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out_near, lse_near, doc_start, doc_end)
            ctx.cfg = (rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, 0, False)
            ctx.tile = SplitBandInklingAttn.BWD_TILE
            ctx.bwd_bounds = bwd_bounds
            return out_near

        far_q_idx, far_kv_idx, cu_far, max_far = far_pack
        q_far = q.index_select(0, far_q_idx)
        k_far = k.index_select(0, far_kv_idx)
        v_far = v.index_select(0, far_kv_idx)
        use_cuda_fa = q.is_cuda and (q.dtype in (torch.bfloat16, torch.float16))
        if use_cuda_fa:
            out_far, lse_fa, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
                q_far, k_far, v_far, cu_far, cu_far, max_far, max_far, 0.0, True, False, scale=sm_scale
            )
            lse_far = lse_fa.transpose(0, 1)  # [N_far, H]
        else:
            out_far, lse_far = _far_band_ref_fwd(q_far, k_far, v_far, cu_far, sm_scale)
            rng_state = torch.empty((0,), dtype=torch.uint8, device=q.device)
            unused = torch.empty((0,), dtype=torch.uint8, device=q.device)

        lse_near_sub = lse_near.index_select(0, far_q_idx)
        out_near_sub = out_near.index_select(0, far_q_idx).float()
        lse_sub = torch.logaddexp(lse_near_sub, lse_far)
        w_near = torch.exp(lse_near_sub - lse_sub).unsqueeze(-1)
        w_far = torch.exp(lse_far - lse_sub).unsqueeze(-1)
        out_sub = (w_near * out_near_sub + w_far * out_far.float()).to(q.dtype)

        out = out_near.clone()
        lse = lse_near.clone()
        out.index_copy_(0, far_q_idx, out_sub)
        lse.index_copy_(0, far_q_idx, lse_sub)

        ctx.has_far = True
        ctx.save_for_backward(
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end,
            far_q_idx, far_kv_idx, cu_far, rng_state, unused,
        )
        ctx.cfg = (rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, max_far, use_cuda_fa)
        ctx.tile = SplitBandInklingAttn.BWD_TILE
        ctx.bwd_bounds = bwd_bounds
        return out

    @staticmethod
    def backward(ctx, dout):
        saved = ctx.saved_tensors
        rel_ext, r_dtype, p_dtype, s_dtype, max_far, use_cuda_fa = ctx.cfg
        if ctx.has_far:
            (q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end,
             far_q_idx, far_kv_idx, cu_far, rng_state, unused) = saved
        else:
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = saved

        N, H, HD = q.shape
        KV, DR = k.shape[1], r.shape[-1]
        sm_scale = HD ** -0.5
        BM, BN, NW, NST = ctx.tile
        if ctx.bwd_bounds is not None:
            kv_lo_bwd, q_hi_bwd = ctx.bwd_bounds
        else:
            kv_lo_bwd, q_hi_bwd = _block_bounds(doc_start, doc_end, N, True, rel_ext, BM, BN)
        NS = SplitBandInklingAttn.N_SLOTS
        LAGW = triton.next_power_of_2(BM + BN)

        do = dout.to(q.dtype).contiguous()
        delta = (do.float() * out.float()).sum(-1).contiguous()
        dsinks = -torch.exp(sinks_f - lse) * delta
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dr = torch.empty_like(r)
        dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
        common = dict(
            GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=rel_ext, IS_SLIDING=True,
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
                lse_tot_far = lse.index_select(0, far_q_idx)
                delta_tot_far = delta.index_select(0, far_q_idx)
                dq_far, dk_far, dv_far = _far_band_ref_bwd(
                    do_far, q_far, k_far, v_far, lse_tot_far, delta_tot_far, cu_far, sm_scale
                )
            dq.index_copy_(0, far_q_idx, (dq.index_select(0, far_q_idx).float() + dq_far.float()).to(q.dtype))
            dk.index_copy_(0, far_kv_idx, (dk.index_select(0, far_kv_idx).float() + dk_far.float()).to(k.dtype))
            dv.index_copy_(0, far_kv_idx, (dv.index_select(0, far_kv_idx).float() + dv_far.float()).to(v.dtype))

        return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None


_SPLIT_BAND_OK: dict = {}


def _probe_split_band_cuda(device: torch.device, H: int = 16, KV: int = 4, HD: int = 64, DR: int = 16,
                           rel_ext: int = 1024) -> bool:
    """One-time <5ms forward+backward parity self-test of `SplitBandInklingAttn` vs `InklingAttnFused`."""
    key = (device.type, int(device.index or 0), H, KV, HD, DR, rel_ext)
    if key in _SPLIT_BAND_OK:
        return _SPLIT_BAND_OK[key]
    if os.environ.get("NANOTB_DISABLE_SPLIT_BAND") == "1":
        _SPLIT_BAND_OK[key] = False
        return False
    try:
        with torch.enable_grad():
            g = torch.Generator(device="cpu").manual_seed(20261202)
            N = 2816
            dt = torch.bfloat16 if device.type == "cuda" else torch.float32
            q0 = (torch.randn((N, H, HD), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=dt)
            k0 = (torch.randn((N, KV, HD), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=dt)
            v0 = (torch.randn((N, KV, HD), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=dt)
            r0 = (torch.randn((N, H, DR), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=dt)
            P0 = (torch.randn((rel_ext, DR), generator=g, dtype=torch.float32) * 0.2).to(device=device, dtype=dt)
            s0 = (torch.randn((N, H), generator=g, dtype=torch.float32) * 0.3).to(device=device)
            do = (torch.randn((N, H, HD), generator=g, dtype=torch.float32) * 0.5).to(device=device, dtype=dt)
            cu = torch.tensor([0, 1408, 1728, N], dtype=torch.int32, device=device)
            idx = torch.arange(N, device=device, dtype=torch.int32)
            seg = torch.searchsorted(cu[1:], idx, right=True)
            ds, de = cu[seg], cu[seg + 1]

            qa, ka, va, ra, Pa, sa = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, r0, P0, s0)]
            qb, kb, vb, rb, Pb, sb = [x.detach().clone().requires_grad_(True) for x in (q0, k0, v0, r0, P0, s0)]

            _, fl_b, sp_b = precompute_attn_bounds(ds, de, N, rel_ext, True, rel_ext=rel_ext, max_seqlen=1408)
            out_a = InklingAttnFused.apply(qa, ka, va, ra, Pa, sa, ds, de, False, rel_ext, rel_ext, fl_b)
            grads_a = torch.autograd.grad(out_a, (qa, ka, va, ra, Pa, sa), do)

            out_b = SplitBandInklingAttn.apply(qb, kb, vb, rb, Pb, sb, ds, de, rel_ext, sp_b)
            grads_b = torch.autograd.grad(out_b, (qb, kb, vb, rb, Pb, sb), do)

            ok = True
            for ta, tb in [(out_a, out_b), *zip(grads_a, grads_b)]:
                af, bf = ta.detach().float(), tb.detach().float()
                if (not torch.isfinite(bf).all()) or (af.shape != bf.shape):
                    ok = False
                    break
                rel_err = float(torch.linalg.vector_norm(af - bf) / (torch.linalg.vector_norm(af) + 1e-6))
                if rel_err > 2.0e-2:
                    ok = False
                    break
            _SPLIT_BAND_OK[key] = ok
    except Exception as exc:
        _SPLIT_BAND_OK[key] = False
        if os.environ.get("RANK", "0") == "0":
            print(f"[split-band] probe exception: {type(exc).__name__}: {exc}", flush=True)
    if os.environ.get("RANK", "0") == "0":
        print(f"[split-band] first eligible call {key}: enabled={_SPLIT_BAND_OK[key]}", flush=True)
    return _SPLIT_BAND_OK[key]


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       bounds=None, split_meta=None):
    if (not is_sliding) and split_meta is not None and split_meta[1] is not None:
        if _probe_split_band_cuda(q.device, q.shape[1], k.shape[1], q.shape[2], rel_states.shape[-1], rel_ext):
            return SplitBandInklingAttn.apply(
                q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, rel_ext, split_meta
            )
    return InklingAttnFused.apply(
        q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, bounds
    )
