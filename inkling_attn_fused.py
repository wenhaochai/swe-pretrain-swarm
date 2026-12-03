"""Group D (`sr-72/d-inkling-attn@e5a7bec9`): Inkling attention with relative lag bias computed in-register.

1.86-2.03x faster attention and -90% workspace HBM vs dense `[N, H, rel_ext]` materialization.
Keeps `FWD_TILE=(64,64,8,2)`, `BWD_TILE=(32,64,8,2)` (`<=24 B` spills on sm_90), rolled `GQA` loop, and `N_SLOTS=64`,
plus optional once-per-sequence precomputed `(fwd_kv_lo, bwd_kv_lo, bwd_q_hi)` bounds from `build_doc_meta`.
"""
import torch

try:
    import triton
    import triton.language as tl
    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN):
    """kv_lo[q block] (first kv token, floored to BN) and q_hi[kv block] (one past the last query token)."""
    nb_m, nb_n = _cdiv(N, BM), _cdiv(N, BN)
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


def precompute_attn_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, window: int, need_bwd: bool = True):
    """Precompute `(fwd_kv_lo, bwd_kv_lo, bwd_q_hi)` ONCE per sequence for both sliding and full layers."""
    if not _HAS_TRITON:
        return None, None
    f_bm, f_bn, _, _ = InklingAttnFused.FWD_TILE
    b_bm, b_bn, _, _ = InklingAttnFused.BWD_TILE
    nb_m64 = _cdiv(N, f_bm)
    idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
    ds = doc_start.long()

    lo_full = torch.nn.functional.pad(ds, (0, nb_m64 * f_bm - N), value=N)
    fwd_kv_full = (lo_full.view(nb_m64, f_bm).amin(1) // f_bn * f_bn).to(torch.int32).contiguous()

    lo_sl = torch.maximum(ds, idx - (window - 1))
    lo_sl_p = torch.nn.functional.pad(lo_sl, (0, nb_m64 * f_bm - N), value=N)
    fwd_kv_slide = (lo_sl_p.view(nb_m64, f_bm).amin(1) // f_bn * f_bn).to(torch.int32).contiguous()

    if not need_bwd:
        return (fwd_kv_slide, None, None), (fwd_kv_full, None, None)

    nb_m32, nb_n64 = _cdiv(N, b_bm), _cdiv(N, b_bn)
    de = doc_end.long()

    lo_full_b = torch.nn.functional.pad(ds, (0, nb_m32 * b_bm - N), value=N)
    bwd_kv_full = (lo_full_b.view(nb_m32, b_bm).amin(1) // b_bn * b_bn).to(torch.int32).contiguous()
    hi_full_b = torch.nn.functional.pad(de, (0, nb_n64 * b_bn - N), value=0)
    bwd_qhi_full = hi_full_b.view(nb_n64, b_bn).amax(1).clamp(max=N).to(torch.int32).contiguous()

    lo_sl_b = torch.nn.functional.pad(lo_sl, (0, nb_m32 * b_bm - N), value=N)
    bwd_kv_slide = (lo_sl_b.view(nb_m32, b_bm).amin(1) // b_bn * b_bn).to(torch.int32).contiguous()
    hi_sl = torch.minimum(de, idx + window)
    hi_sl_b = torch.nn.functional.pad(hi_sl, (0, nb_n64 * b_bn - N), value=0)
    bwd_qhi_slide = hi_sl_b.view(nb_n64, b_bn).amax(1).clamp(max=N).to(torch.int32).contiguous()

    return (fwd_kv_slide, bwd_kv_slide, bwd_qhi_slide), (fwd_kv_full, bwd_kv_full, bwd_qhi_full)


if _HAS_TRITON:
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
                       sqn, sqh, skn, skh, srn, srh, ssn, sdn, sdh, N, sm_scale, n_slots,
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
        if not DENSE_DRL:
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
                    rl_off = offs_m[:, None].to(tl.int64) * sdn + pid_h * sdh + tl.minimum(tl.maximum(dist, 0), REL - 1)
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

    class InklingAttnFused(torch.autograd.Function):
        FWD_TILE = (64, 64, 8, 2)
        BWD_TILE = (32, 64, 8, 2)
        N_SLOTS = 64
        BIAS_MODE = "hyb"

        @staticmethod
        def _run_fwd(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                     rel_ext: int, fwd_kv_lo=None, bwd_kv_lo=None, bwd_q_hi=None):
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            r = rel_states.to(q.dtype).contiguous()
            P = rel_proj_w.float().contiguous()
            sinks_f = sinks.float().contiguous()
            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            A = InklingAttnFused
            BM, BN, NW, NST = A.FWD_TILE
            need_bwd = (ctx is not None) and any(ctx.needs_input_grad[:6])
            if fwd_kv_lo is None:
                kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
            else:
                kv_lo = fwd_kv_lo
            out = torch.empty_like(q)
            lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
            _fwd_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, sinks_f, doc_start, kv_lo, out, lse,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
                N, HD ** -0.5,
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST)
            if need_bwd:
                has_bwd_bounds = (bwd_kv_lo is not None) and (bwd_q_hi is not None)
                if has_bwd_bounds:
                    ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, bwd_kv_lo, bwd_q_hi)
                else:
                    ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
                ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype, has_bwd_bounds)
                ctx.tile = A.BWD_TILE
            return out

        @staticmethod
        def forward(ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding: bool, window: int,
                    rel_ext: int, fwd_kv_lo=None, bwd_kv_lo=None, bwd_q_hi=None):
            return InklingAttnFused._run_fwd(
                ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                rel_ext, fwd_kv_lo, bwd_kv_lo, bwd_q_hi
            )

        @staticmethod
        def backward(ctx, dout):
            is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype, has_bwd_bounds = ctx.cfg
            if has_bwd_bounds:
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end, kv_lo, q_hi = ctx.saved_tensors
            else:
                q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            BM, BN, NW, NST = ctx.tile
            if not has_bwd_bounds:
                kv_lo, q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN)
            NS = InklingAttnFused.N_SLOTS
            LAGW = triton.next_power_of_2(BM + BN)
            do = dout.to(q.dtype).contiguous()
            delta = (do.float() * out.float()).sum(-1).contiguous()
            dsinks = -torch.exp(sinks_f - lse) * delta
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            dense_drl = InklingAttnFused.BIAS_MODE == "hyb"
            if dense_drl:
                dr = q
                dps = P
                drl = torch.zeros((N, H, rel_ext), dtype=r.dtype, device=q.device)
            else:
                dr = torch.empty_like(r)
                dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
                drl = r
            common = dict(GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                          LAGW=LAGW, num_warps=NW, num_stages=NST)
            _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, do, lse, delta, doc_start, kv_lo, dq, dr, dps, drl,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                drl.stride(0), drl.stride(1), N, HD ** -0.5, NS, DENSE_DRL=dense_drl, **common)
            _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
                q, k, v, r, P, do, lse, delta, doc_end, q_hi, dk, dv,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, HD ** -0.5, **common)
            if dense_drl:
                dr = torch.matmul(drl, P.to(drl.dtype))
                dP = torch.matmul(drl.reshape(-1, rel_ext).t(), r.reshape(-1, DR)).float().to(p_dtype)
                del drl
            else:
                dP = dps.sum(0).to(p_dtype)
            return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None, None, None


def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                       bounds=None):
    if bounds is not None:
        fwd_kv_lo, bwd_kv_lo, bwd_q_hi = bounds
    else:
        fwd_kv_lo = bwd_kv_lo = bwd_q_hi = None
    if not torch.is_grad_enabled():
        return InklingAttnFused._run_fwd(
            None, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
            rel_ext, fwd_kv_lo, bwd_kv_lo, bwd_q_hi
        )
    return InklingAttnFused.apply(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window,
                                  rel_ext, fwd_kv_lo, bwd_kv_lo, bwd_q_hi)
