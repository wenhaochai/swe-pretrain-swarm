"""Validated Group-D Hopper SM90 Triton kernels for Inkling-2-Mini:
1. `InklingAttnFused` (`sr-72/d-inkling-attn@46e506c8` + `sr-59` rolled-GQA `32x64` bwd + hoisted per-forward bounds)
2. `block_attn_res` (`sr-71/d-inkling-attnres@9ec3e13f`, `NB=0..16, NQ in {1, 3}`)
"""
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:
    # ------------------------------------------------------------------ 1. In-SRAM Relative-Lag Attention (sr-72)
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
        r = tl.load(R + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + tl.arange(0, DR)[None, :], mask=mask_m[:, None], other=0.0)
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
        tl.store(OUT + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (acc / l_i[:, None]).to(q.dtype), mask=mask_m[:, None])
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
        tl.store(DQ + offs_m[:, None].to(tl.int64) * sqn + pid_h * sqh + offs_d[None, :], (dq * sm_scale).to(q.dtype), mask=mask_m[:, None])
        tl.store(DR_OUT + offs_m[:, None].to(tl.int64) * srn + pid_h * srh + offs_c[None, :], dr.to(r.dtype), mask=mask_m[:, None])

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
        tl.store(DK + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], (dk * sm_scale).to(k.dtype), mask=mask_n[:, None])
        tl.store(DV + offs_n[:, None].to(tl.int64) * skn + pid_kv * skh + offs_d[None, :], dv.to(v.dtype), mask=mask_n[:, None])

    def _block_bounds(doc_start, doc_end, N: int, is_sliding: bool, window: int, BM: int, BN: int, need_qhi: bool = True):
        nb_m = triton.cdiv(N, BM)
        idx = torch.arange(N, device=doc_start.device, dtype=torch.int64)
        lo_tok = doc_start.long()
        if is_sliding:
            lo_tok = torch.maximum(lo_tok, idx - (window - 1))
        lo_tok = F.pad(lo_tok, (0, nb_m * BM - N), value=N)
        kv_lo = (lo_tok.view(nb_m, BM).amin(1) // BN * BN).to(torch.int32).contiguous()
        if not need_qhi:
            return kv_lo, None
        nb_n = triton.cdiv(N, BN)
        hi_tok = doc_end.long()
        if is_sliding:
            hi_tok = torch.minimum(hi_tok, idx + window)
        hi_tok = F.pad(hi_tok, (0, nb_n * BN - N), value=0)
        q_hi = hi_tok.view(nb_n, BN).amax(1).clamp(max=N).to(torch.int32).contiguous()
        return kv_lo, q_hi

    class InklingAttnFused(torch.autograd.Function):
        FWD_TILE = (64, 64, 8, 2)
        BWD_TILE = (32, 64, 8, 2)
        N_SLOTS = 64

        @staticmethod
        def forward(
            ctx, q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end,
            is_sliding: bool, window: int, rel_ext: int, bounds=None,
        ):
            N, H, HD = q.shape
            if N == 0:
                ctx.empty = True
                ctx.dtypes = (rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
                return q.new_empty((0, H, HD))
            ctx.empty = False
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
            r = rel_states.to(q.dtype).contiguous()
            P = rel_proj_w.float().contiguous()
            sinks_f = sinks.float().contiguous()
            KV, DR = k.shape[1], r.shape[-1]
            BM, BN, NW, NST = InklingAttnFused.FWD_TILE
            if bounds is not None and bounds[0] is not None:
                fwd_kv_lo, bwd_kv_lo, bwd_q_hi = bounds
            else:
                fwd_kv_lo, _ = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN, need_qhi=False)
                bwd_kv_lo, bwd_q_hi = None, None
            out = torch.empty_like(q)
            lse = torch.empty((N, H), dtype=torch.float32, device=q.device)
            _fwd_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, sinks_f, doc_start, fwd_kv_lo, out, lse,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), sinks_f.stride(0),
                N, HD ** -0.5,
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                LAGW=triton.next_power_of_2(BM + BN), num_warps=NW, num_stages=NST,
            )
            ctx.save_for_backward(q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end)
            ctx.bwd_bounds = (bwd_kv_lo, bwd_q_hi)
            ctx.cfg = (is_sliding, window, rel_ext, rel_states.dtype, rel_proj_w.dtype, sinks.dtype)
            ctx.tile = InklingAttnFused.BWD_TILE
            return out

        @staticmethod
        def backward(ctx, dout):
            if getattr(ctx, "empty", False):
                r_dt, p_dt, s_dt = ctx.dtypes
                return (
                    dout.clone(), dout.new_empty(0), dout.new_empty(0),
                    dout.new_empty(0, dtype=r_dt), dout.new_empty(0, dtype=p_dt), dout.new_empty(0, dtype=s_dt),
                    None, None, None, None, None, None,
                )
            q, k, v, r, P, sinks_f, out, lse, doc_start, doc_end = ctx.saved_tensors
            is_sliding, window, rel_ext, r_dtype, p_dtype, s_dtype = ctx.cfg
            N, H, HD = q.shape
            KV, DR = k.shape[1], r.shape[-1]
            BM, BN, NW, NST = ctx.tile
            bwd_kv_lo, bwd_q_hi = ctx.bwd_bounds
            if bwd_kv_lo is None or bwd_q_hi is None:
                bwd_kv_lo, bwd_q_hi = _block_bounds(doc_start, doc_end, N, is_sliding, window, BM, BN, need_qhi=True)
            NS = InklingAttnFused.N_SLOTS
            LAGW = triton.next_power_of_2(BM + BN)
            do = dout.to(q.dtype).contiguous()
            delta = (do.float() * out.float()).sum(-1).contiguous()
            dsinks = -torch.exp(sinks_f - lse) * delta
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            dr = torch.empty_like(r)
            dps = torch.zeros((NS, rel_ext, DR), dtype=torch.float32, device=q.device)
            common = dict(
                GQA=H // KV, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN,
                LAGW=LAGW, num_warps=NW, num_stages=NST,
            )
            _bwd_dq_kernel[(triton.cdiv(N, BM), H)](
                q, k, v, r, P, do, lse, delta, doc_start, bwd_kv_lo, dq, dr, dps,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, HD ** -0.5, NS, **common,
            )
            _bwd_dkv_kernel[(triton.cdiv(N, BN), KV)](
                q, k, v, r, P, do, lse, delta, doc_end, bwd_q_hi, dk, dv,
                q.stride(0), q.stride(1), k.stride(0), k.stride(1), r.stride(0), r.stride(1), lse.stride(0),
                N, HD ** -0.5, **common,
            )
            dP = dps.sum(0).to(p_dtype)
            return dq, dk, dv, dr.to(r_dtype), dP, dsinks.to(s_dtype), None, None, None, None, None, None

    def precompute_attn_bounds(doc_start: torch.Tensor, doc_end: torch.Tensor, N: int, window: int, need_bwd: bool):
        if N <= 0:
            return (None, None, None), (None, None, None)
        f_bm, f_bn, _, _ = InklingAttnFused.FWD_TILE
        b_bm, b_bn, _, _ = InklingAttnFused.BWD_TILE
        s_f_kv, _ = _block_bounds(doc_start, doc_end, N, True, window, f_bm, f_bn, need_qhi=False)
        f_f_kv, _ = _block_bounds(doc_start, doc_end, N, False, window, f_bm, f_bn, need_qhi=False)
        if need_bwd:
            s_b_kv, s_b_qhi = _block_bounds(doc_start, doc_end, N, True, window, b_bm, b_bn, need_qhi=True)
            f_b_kv, f_b_qhi = _block_bounds(doc_start, doc_end, N, False, window, b_bm, b_bn, need_qhi=True)
        else:
            s_b_kv = s_b_qhi = f_b_kv = f_b_qhi = None
        return (s_f_kv, s_b_kv, s_b_qhi), (f_f_kv, f_b_kv, f_b_qhi)

    def inkling_attn_fused(q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, bounds=None):
        return InklingAttnFused.apply(
            q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext, bounds
        )

    # ------------------------------------------------------------------ 2. Fused Block Attention Residual (sr-71)
    @triton.jit
    def _col(m, cols, j):
        return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)

    @triton.jit
    def _pick(T, k):
        base = T[0]
        for j in tl.static_range(1, len(T)):
            base = tl.where(k == j, T[j], base)
        return base

    @triton.jit
    def _ar_fwd_kernel(
        S, P, Qw, Out, Rstd, Probs,
        N, eps, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        rmask = rows < N
        rbase = rows.to(tl.int64) * D
        cw = tl.arange(0, W)

        sc = tl.zeros([BLOCK_N, W], tl.float32)
        ss = tl.zeros([BLOCK_N], tl.float32)
        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
            ss += tl.sum(x * x, axis=1)
            for q in tl.static_range(NQ):
                qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                sc += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        r = tl.rsqrt(ss / D + eps)
        sc = sc * r[:, None]
        for k in range(NB):
            sk = _pick(S, k)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                x = tl.load(sk + rbase[:, None] + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sc += tl.where(cw[None, :] == q * KP + k, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
        kcol = cw % KP
        valid = (kcol <= NB) & (cw < NQ * KP)
        sc = tl.where(valid[None, :], sc * scale, float("-inf"))
        pr = tl.zeros([BLOCK_N, W], tl.float32)
        for q in tl.static_range(NQ):
            seg = (cw >= q * KP) & (cw < q * KP + KP)
            mx = tl.max(tl.where(seg[None, :], sc, float("-inf")), axis=1)
            e = tl.where(seg[None, :], tl.exp(sc - mx[:, None]), 0.0)
            pr += e / tl.sum(e, axis=1)[:, None]
        tl.store(Rstd + rows, r, mask=rmask)
        tl.store(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], pr, mask=rmask[:, None])

        for d0 in range(0, D, BLOCK_D):
            cols = d0 + tl.arange(0, BLOCK_D)
            cmask = cols < D
            m2 = rmask[:, None] & cmask[None, :]
            x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
            acc0 = _col(pr, cw, NB)[:, None] * x
            if NQ > 1:
                acc1 = _col(pr, cw, KP + NB)[:, None] * x
                acc2 = _col(pr, cw, 2 * KP + NB)[:, None] * x
            for k in range(NB):
                x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                acc0 += _col(pr, cw, k)[:, None] * x
                if NQ > 1:
                    acc1 += _col(pr, cw, KP + k)[:, None] * x
                    acc2 += _col(pr, cw, 2 * KP + k)[:, None] * x
            optr = Out + rbase[:, None] + cols[None, :]
            tl.store(optr, acc0, mask=m2)
            if NQ > 1:
                tl.store(optr + N * D, acc1, mask=m2)
                tl.store(optr + 2 * N * D, acc2, mask=m2)

    @triton.jit
    def _ar_bwd_kernel(
        S, P, Qw, G, Rstd, Probs, dS, dP, dQpart,
        N, scale,
        D: tl.constexpr, NB: tl.constexpr, NQ: tl.constexpr, KP: tl.constexpr, W: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr, TILES: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cw = tl.arange(0, W)
        kcol = cw % KP
        for tile in range(TILES):
            rows = (pid * TILES + tile) * BLOCK_N + tl.arange(0, BLOCK_N)
            rmask = rows < N
            rbase = rows.to(tl.int64) * D

            r = tl.load(Rstd + rows, mask=rmask, other=0.0)
            pr = tl.load(Probs + rows.to(tl.int64)[:, None] * W + cw[None, :], mask=rmask[:, None], other=0.0)

            dp = tl.zeros([BLOCK_N, W], tl.float32)
            sp = tl.zeros([BLOCK_N, W], tl.float32)
            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                for q in tl.static_range(NQ):
                    qv = tl.load(Qw + q * D + cols, mask=cmask, other=0.0).to(tl.float32)
                    sp += tl.where(cw[None, :] == q * KP + NB, tl.sum(x * qv[None, :], axis=1)[:, None], 0.0)
                dp += tl.where(cw[None, :] == NB, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                if NQ > 1:
                    dp += tl.where(cw[None, :] == KP + NB, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                    dp += tl.where(cw[None, :] == 2 * KP + NB, tl.sum(g2 * x, axis=1)[:, None], 0.0)
                for k in range(NB):
                    x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    dp += tl.where(cw[None, :] == k, tl.sum(g0 * x, axis=1)[:, None], 0.0)
                    if NQ > 1:
                        dp += tl.where(cw[None, :] == KP + k, tl.sum(g1 * x, axis=1)[:, None], 0.0)
                        dp += tl.where(cw[None, :] == 2 * KP + k, tl.sum(g2 * x, axis=1)[:, None], 0.0)

            t = tl.zeros([BLOCK_N, W], tl.float32)
            for q in tl.static_range(NQ):
                seg = (cw >= q * KP) & (cw < q * KP + KP)
                tq = tl.sum(tl.where(seg[None, :], pr * dp, 0.0), axis=1)
                t += tl.where(seg[None, :], tq[:, None], 0.0)
            ds = pr * (dp - t)
            c = tl.sum(tl.where(kcol[None, :] == NB, pr * dp + ds * sp * scale, 0.0), axis=1) / D

            for d0 in range(0, D, BLOCK_D):
                cols = d0 + tl.arange(0, BLOCK_D)
                cmask = cols < D
                m2 = rmask[:, None] & cmask[None, :]
                gptr = G + rbase[:, None] + cols[None, :]
                g0 = tl.load(gptr, mask=m2, other=0.0).to(tl.float32)
                q0 = tl.load(Qw + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                if NQ > 1:
                    g1 = tl.load(gptr + N * D, mask=m2, other=0.0).to(tl.float32)
                    g2 = tl.load(gptr + 2 * N * D, mask=m2, other=0.0).to(tl.float32)
                    q1 = tl.load(Qw + D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                    q2 = tl.load(Qw + 2 * D + cols, mask=cmask, other=0.0).to(tl.float32) * scale
                x = tl.load(P + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32) * r[:, None]
                ds0 = _col(ds, cw, NB)
                dx = _col(pr, cw, NB)[:, None] * g0 + ds0[:, None] * q0[None, :]
                dq0 = tl.sum(ds0[:, None] * x, axis=0)
                if NQ > 1:
                    ds1 = _col(ds, cw, KP + NB)
                    ds2 = _col(ds, cw, 2 * KP + NB)
                    dx += _col(pr, cw, KP + NB)[:, None] * g1 + ds1[:, None] * q1[None, :]
                    dx += _col(pr, cw, 2 * KP + NB)[:, None] * g2 + ds2[:, None] * q2[None, :]
                    dq1 = tl.sum(ds1[:, None] * x, axis=0)
                    dq2 = tl.sum(ds2[:, None] * x, axis=0)
                dx = r[:, None] * (dx - x * c[:, None])
                tl.store(dP + rbase[:, None] + cols[None, :], dx.to(dP.dtype.element_ty), mask=m2)
                for k in range(NB):
                    x = tl.load(_pick(S, k) + rbase[:, None] + cols[None, :], mask=m2, other=0.0).to(tl.float32)
                    ds0 = _col(ds, cw, k)
                    dx = _col(pr, cw, k)[:, None] * g0 + ds0[:, None] * q0[None, :]
                    dq0 += tl.sum(ds0[:, None] * x, axis=0)
                    if NQ > 1:
                        ds1 = _col(ds, cw, KP + k)
                        ds2 = _col(ds, cw, 2 * KP + k)
                        dx += _col(pr, cw, KP + k)[:, None] * g1 + ds1[:, None] * q1[None, :]
                        dx += _col(pr, cw, 2 * KP + k)[:, None] * g2 + ds2[:, None] * q2[None, :]
                        dq1 += tl.sum(ds1[:, None] * x, axis=0)
                        dq2 += tl.sum(ds2[:, None] * x, axis=0)
                    dsk = _pick(dS, k)
                    tl.store(dsk + rbase[:, None] + cols[None, :], dx.to(dsk.dtype.element_ty), mask=m2)
                dqptr = dQpart + pid * NQ * D + cols
                dq0 += tl.load(dqptr, mask=cmask & (tile > 0), other=0.0)
                tl.store(dqptr, dq0, mask=cmask)
                if NQ > 1:
                    dq1 += tl.load(dqptr + D, mask=cmask & (tile > 0), other=0.0)
                    dq2 += tl.load(dqptr + 2 * D, mask=cmask & (tile > 0), other=0.0)
                    tl.store(dqptr + D, dq1, mask=cmask)
                    tl.store(dqptr + 2 * D, dq2, mask=cmask)

    FWD_CFG = (8, 64, 4)
    BWD_CFG = (8, 64, 4)
    BWD_TILES = 16

    class _BlockAttnRes(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, partial, eps, *blocks):
            nq = 1 if query.ndim == 1 else query.shape[0]
            D = partial.shape[-1]
            N = partial.numel() // D
            partial_c = partial.contiguous()
            blocks_c = tuple(b.contiguous() for b in blocks)
            qw = query.reshape(nq, D).contiguous()
            nb = len(blocks_c)
            kp = max(2, triton.next_power_of_2(nb + 1))
            w = triton.next_power_of_2(nq * kp)
            out = torch.empty((nq, N, D), device=partial.device, dtype=torch.float32)
            rstd = torch.empty((N,), device=partial.device, dtype=torch.float32)
            probs = torch.empty((N, w), device=partial.device, dtype=torch.float32)
            bn, bd, nw = FWD_CFG
            scale = D ** -0.5
            if N > 0:
                _ar_fwd_kernel[(triton.cdiv(N, bn),)](
                    blocks_c or (partial_c,), partial_c, qw, out, rstd, probs, N, eps, scale,
                    D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, num_warps=nw,
                )
            ctx.save_for_backward(qw, partial_c, rstd, probs, *blocks_c)
            ctx.meta = (nq, kp, w, N, D, scale, query.shape)
            return out

        @staticmethod
        def backward(ctx, gout):
            qw, partial, rstd, probs, *blocks = ctx.saved_tensors
            nq, kp, w, N, D, scale, qshape = ctx.meta
            if N == 0:
                return (
                    torch.zeros(qshape, device=qw.device, dtype=qw.dtype),
                    torch.zeros_like(partial),
                    None,
                    *(torch.zeros_like(b) for b in blocks),
                )
            g = gout.contiguous()
            bn, bd, nw = BWD_CFG
            grid = triton.cdiv(N, bn * BWD_TILES)
            d_blocks = tuple(torch.empty_like(b) for b in blocks)
            d_partial = torch.empty_like(partial)
            dq_part = torch.empty((grid, nq, D), device=partial.device, dtype=torch.float32)
            _ar_bwd_kernel[(grid,)](
                tuple(blocks) or (partial,), partial, qw, g, rstd, probs, d_blocks or (d_partial,), d_partial, dq_part,
                N, scale, D=D, NB=len(blocks), NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd, TILES=BWD_TILES, num_warps=nw,
            )
            dq = (dq_part.sum(0) * scale).reshape(qshape)
            return (dq, d_partial, None, *d_blocks)

    def block_attn_res(normed_blocks: list[torch.Tensor], partial: torch.Tensor, query: torch.Tensor, eps: float, fallback_fn=None):
        if not partial.is_cuda or len({b.dtype for b in normed_blocks}) > 1:
            if fallback_fn is not None:
                return fallback_fn(normed_blocks, partial, query, eps)
            raise RuntimeError("block_attn_res requires uniform-dtype CUDA tensors")
        out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)
        if query.ndim == 1:
            return out[0]
        return out.unbind(0)
