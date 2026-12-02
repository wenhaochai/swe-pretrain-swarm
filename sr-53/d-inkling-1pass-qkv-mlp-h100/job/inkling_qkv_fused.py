"""Fused 6-Way QKVGRS Projection + K/V ShortConv-Clip/Norm + Gated Post-Attn SConv for Inkling 2 Mini (Group D, sr-53, #437ac5c).

Addresses the Owner's 15:10 & 15:40 UTC Group D priority items on 1-pass (`loop_num_passes = 1`) and 3-pass Inkling 2 Mini:
  1. Sliding layers (`5/6` = `83.3%` of layers) when `messages is None` (`100%` of 1-pass Inkling, `50%` of 3-pass):
     - Fuses `RMSNorm(h_in, input_layernorm)` -> single 16-row-aligned TensorCore GEMM packing
       `W_pack6 = [wq; wk; wv; wo_gate; wrel; wsink]` (cutting pre+gate GEMMs from `6 -> 1` in forward and
       `12 -> 2` in backward = **`18 -> 3` GEMMs per sliding layer**).
     - Runs zero-spill SM90 Triton `_q_rel_sink_fwd/bwd_kernel` (`Q` `scaled_l2_clip`, `Rel` `scaled_l2_clip`, `Sinks` FP32).
     - Runs zero-spill SM90 Triton `_kv_static_sconv_clip_norm_fwd_kernel` fusing 4-tap causal `static_sconv` +
       `l2_clip` (`K`) and `static_sconv` + `unweighted_rms_norm` (`V`) in registers (`0` `k_conv`/`v_conv` HBM tensors,
       `0` saved `k_conv`/`v_conv` activations).
  2. Full-attention layers (`1/6` of layers, both `messages is None` and `messages is not None`):
     - Packs `W_q4 = [wq; wo_gate; wrel; wsink]` (`4 -> 1` GEMM on `q_in`), `W_k2 = [wk; k_sconv_proj]` (`2 -> 1` GEMM on `k_in`),
       and `W_v2 = [wv; v_sconv_proj]` (`2 -> 1` GEMM on `v_in`), cutting pre+gate GEMMs from `8 -> 3` fwd (`24 -> 9` fwd+bwd).
     - Runs zero-spill SM90 Triton `_kv_dyn_sconv_clip_norm_fwd_kernel` fusing 4-tap `dynamic_sconv` + `l2_clip` (`K`)
       and `dynamic_sconv` + `unweighted_rms_norm` (`V`) in registers (`0` `k_conv`/`v_conv` HBM tensors).
  3. Post-Attention (`100%` of layers):
     - Fuses `attn_out * sigmoid(gate_raw)` (reading strided `gate_raw` directly from `W_pack6`/`W_q4` output) -> `wo` GEMM
       -> 4-tap causal `post_attn_sconv + block_residual` (or fused `unweighted_rms_norm(block_residual)` at block boundaries).

Drop-in usage:
    import model as M, inkling_qkv_fused, inkling_mlp_fused
    inkling_qkv_fused.patch(M)   # composes cleanly with inkling_mlp_fused, inkling_attnres, inkling_attn_fused, inkling_ckpt
"""
from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F

import inkling_mlp_fused as _mlp_mod
from inkling_mlp_fused import (
    _HAS_TRITON,
    _INV_SQRT5,
    _attach_doc_meta,
    _use_triton,
    triton_rms_norm_bwd,
    triton_rms_norm_fwd,
    triton_sconv4_bwd,
    triton_sconv4_fwd,
)

if _HAS_TRITON:
    import triton
    import triton.language as tl

_INV_3 = 1.0 / 3.0
QRS_BLOCK_N = 16
QRS_BWD_STRIPES = 128
KV_BLOCK_N = 16
KV_BWD_STRIPES = 128
GATE_BLOCK_C = 128


def _align16(n: int) -> int:
    return (n + 15) & ~15


if _HAS_TRITON:
    @triton.jit
    def _unweighted_rms_norm_fwd_kernel(
        X_ptr, Y_ptr, RSTD_ptr,
        stride_xn, stride_yn,
        N, D, eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_D)
        m = cols < D
        xf = tl.load(X_ptr + row.to(tl.int64) * stride_xn + cols, mask=m, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(xf * xf, axis=0) / D + eps)
        tl.store(RSTD_ptr + row, rstd)
        tl.store(Y_ptr + row.to(tl.int64) * stride_yn + cols, (xf * rstd).to(Y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _unweighted_rms_norm_bwd_kernel(
        DY_ptr, X_ptr, RSTD_ptr, DX_ptr,
        stride_dyn, stride_xn, stride_dxn,
        N, D, inv_d,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= N:
            return
        cols = tl.arange(0, BLOCK_D)
        m = cols < D
        dy = tl.load(DY_ptr + row.to(tl.int64) * stride_dyn + cols, mask=m, other=0.0).to(tl.float32)
        xf = tl.load(X_ptr + row.to(tl.int64) * stride_xn + cols, mask=m, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD_ptr + row).to(tl.float32)
        x_hat = xf * rstd
        c1 = tl.sum(dy * x_hat, axis=0) * inv_d
        dx = rstd * (dy - c1 * x_hat)
        tl.store(DX_ptr + row.to(tl.int64) * stride_dxn + cols, dx.to(DX_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _q_rel_sink_fwd_kernel(
        PQ_ptr, QS_ptr, PREL_ptr, RS_ptr, PSINK_ptr, LS_ptr,
        Q_ptr, REL_ptr, SINK_ptr,
        stride_pqn, stride_prn, stride_psn,
        stride_qn, stride_qh, stride_rn, stride_rh, stride_sn,
        N, H, HD, D_REL,
        qk_clip, rel_clip,
        HAS_LOG_SCALE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        BLOCK_DR: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        h = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mn = rows < N

        if HAS_LOG_SCALE:
            ls = tl.load(LS_ptr + rows, mask=mn, other=1.0).to(tl.float32)

        # Q scaled_l2_clip
        d_q = tl.arange(0, BLOCK_HD)
        mq = d_q < HD
        mq2 = mn[:, None] & mq[None, :]
        qs = tl.load(QS_ptr + h * HD + d_q, mask=mq, other=0.0).to(tl.float32)
        pq = tl.load(PQ_ptr + rows[:, None].to(tl.int64) * stride_pqn + h * HD + d_q[None, :], mask=mq2, other=0.0).to(tl.float32)
        qf = pq * qs[None, :]
        qnorm = tl.sqrt(tl.sum(qf * qf, axis=1))
        qfac = tl.minimum(1.0, qk_clip / (qnorm + 1e-6))
        q_clip = (qf * qfac[:, None]).to(Q_ptr.dtype.element_ty)
        if HAS_LOG_SCALE:
            q_out = (q_clip.to(tl.float32) * ls[:, None]).to(Q_ptr.dtype.element_ty)
        else:
            q_out = q_clip
        tl.store(Q_ptr + rows[:, None].to(tl.int64) * stride_qn + h * stride_qh + d_q[None, :], q_out, mask=mq2)

        # Rel scaled_l2_clip
        d_r = tl.arange(0, BLOCK_DR)
        mr = d_r < D_REL
        mr2 = mn[:, None] & mr[None, :]
        rs = tl.load(RS_ptr + h * D_REL + d_r, mask=mr, other=0.0).to(tl.float32)
        pr = tl.load(PREL_ptr + rows[:, None].to(tl.int64) * stride_prn + h * D_REL + d_r[None, :], mask=mr2, other=0.0).to(tl.float32)
        rf = pr * rs[None, :]
        rnorm = tl.sqrt(tl.sum(rf * rf, axis=1))
        rfac = tl.minimum(1.0, rel_clip / (rnorm + 1e-6))
        r_clip = (rf * rfac[:, None]).to(REL_ptr.dtype.element_ty)
        if HAS_LOG_SCALE:
            r_out = (r_clip.to(tl.float32) * ls[:, None]).to(REL_ptr.dtype.element_ty)
        else:
            r_out = r_clip
        tl.store(REL_ptr + rows[:, None].to(tl.int64) * stride_rn + h * stride_rh + d_r[None, :], r_out, mask=mr2)

        # Sinks fp32 cast (handled once by head 0)
        if h == 0:
            hs = tl.arange(0, BLOCK_H)
            mh2 = mn[:, None] & (hs[None, :] < H)
            ps = tl.load(PSINK_ptr + rows[:, None].to(tl.int64) * stride_psn + hs[None, :], mask=mh2, other=0.0).to(tl.float32)
            tl.store(SINK_ptr + rows[:, None].to(tl.int64) * stride_sn + hs[None, :], ps, mask=mh2)

    @triton.jit
    def _q_rel_sink_bwd_kernel(
        DQ_ptr, DREL_ptr, DSINK_ptr,
        PQ_ptr, QS_ptr, PREL_ptr, RS_ptr, LS_ptr,
        DPQ_ptr, DPREL_ptr, DPSINK_ptr,
        DQS_PART_ptr, DRS_PART_ptr,
        stride_dqn, stride_dqh, stride_drn, stride_drh, stride_dsn,
        stride_pqn, stride_prn,
        stride_dpqn, stride_dprn, stride_dpsn,
        stride_dqss, stride_drss,
        N, H, HD, D_REL,
        qk_clip, rel_clip,
        HAS_LOG_SCALE: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
        BLOCK_DR: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        h = tl.program_id(1)
        n_stripes = tl.num_programs(0)
        n_blocks = tl.cdiv(N, BLOCK_N)

        d_q = tl.arange(0, BLOCK_HD)
        mq = d_q < HD
        qs = tl.load(QS_ptr + h * HD + d_q, mask=mq, other=0.0).to(tl.float32)
        dqs_acc = tl.zeros([BLOCK_HD], dtype=tl.float32)

        d_r = tl.arange(0, BLOCK_DR)
        mr = d_r < D_REL
        rs = tl.load(RS_ptr + h * D_REL + d_r, mask=mr, other=0.0).to(tl.float32)
        drs_acc = tl.zeros([BLOCK_DR], dtype=tl.float32)

        blk = pid_s
        while blk < n_blocks:
            rows = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mn = rows < N
            if HAS_LOG_SCALE:
                ls = tl.load(LS_ptr + rows, mask=mn, other=1.0).to(tl.float32)

            # Q scaled_l2_clip backward
            mq2 = mn[:, None] & mq[None, :]
            dq_in = tl.load(DQ_ptr + rows[:, None].to(tl.int64) * stride_dqn + h * stride_dqh + d_q[None, :], mask=mq2, other=0.0).to(tl.float32)
            if HAS_LOG_SCALE:
                dq_c = (dq_in * ls[:, None]).to(PQ_ptr.dtype.element_ty).to(tl.float32)
            else:
                dq_c = dq_in.to(PQ_ptr.dtype.element_ty).to(tl.float32)
            pq = tl.load(PQ_ptr + rows[:, None].to(tl.int64) * stride_pqn + h * HD + d_q[None, :], mask=mq2, other=0.0).to(tl.float32)
            qf = pq * qs[None, :]
            qnorm = tl.sqrt(tl.sum(qf * qf, axis=1))
            q_den = qnorm + 1e-6
            q_ratio = qk_clip / q_den
            q_clipped = q_ratio < 1.0
            q_dot = tl.sum(qf * dq_c, axis=1)
            q_safe_n = tl.where(q_clipped, qnorm, 1.0)
            dqf_clip = q_ratio[:, None] * dq_c - ((qk_clip / (q_den * q_den * q_safe_n)) * q_dot)[:, None] * qf
            dqf = tl.where(q_clipped[:, None], dqf_clip, dq_c)
            dpq = dqf * qs[None, :]
            dqs_acc += tl.sum(dqf * pq, axis=0)
            tl.store(DPQ_ptr + rows[:, None].to(tl.int64) * stride_dpqn + h * HD + d_q[None, :], dpq.to(DPQ_ptr.dtype.element_ty), mask=mq2)

            # Rel scaled_l2_clip backward
            mr2 = mn[:, None] & mr[None, :]
            dr_in = tl.load(DREL_ptr + rows[:, None].to(tl.int64) * stride_drn + h * stride_drh + d_r[None, :], mask=mr2, other=0.0).to(tl.float32)
            if HAS_LOG_SCALE:
                dr_c = (dr_in * ls[:, None]).to(PREL_ptr.dtype.element_ty).to(tl.float32)
            else:
                dr_c = dr_in.to(PREL_ptr.dtype.element_ty).to(tl.float32)
            pr = tl.load(PREL_ptr + rows[:, None].to(tl.int64) * stride_prn + h * D_REL + d_r[None, :], mask=mr2, other=0.0).to(tl.float32)
            rf = pr * rs[None, :]
            rnorm = tl.sqrt(tl.sum(rf * rf, axis=1))
            r_den = rnorm + 1e-6
            r_ratio = rel_clip / r_den
            r_clipped = r_ratio < 1.0
            r_dot = tl.sum(rf * dr_c, axis=1)
            r_safe_n = tl.where(r_clipped, rnorm, 1.0)
            drf_clip = r_ratio[:, None] * dr_c - ((rel_clip / (r_den * r_den * r_safe_n)) * r_dot)[:, None] * rf
            drf = tl.where(r_clipped[:, None], drf_clip, dr_c)
            dpr = drf * rs[None, :]
            drs_acc += tl.sum(drf * pr, axis=0)
            tl.store(DPREL_ptr + rows[:, None].to(tl.int64) * stride_dprn + h * D_REL + d_r[None, :], dpr.to(DPREL_ptr.dtype.element_ty), mask=mr2)

            if h == 0:
                hs = tl.arange(0, BLOCK_H)
                mh2 = mn[:, None] & (hs[None, :] < H)
                ds = tl.load(DSINK_ptr + rows[:, None].to(tl.int64) * stride_dsn + hs[None, :], mask=mh2, other=0.0)
                tl.store(DPSINK_ptr + rows[:, None].to(tl.int64) * stride_dpsn + hs[None, :], ds.to(DPSINK_ptr.dtype.element_ty), mask=mh2)

            blk += n_stripes

        tl.store(DQS_PART_ptr + pid_s.to(tl.int64) * stride_dqss + h * HD + d_q, dqs_acc, mask=mq)
        tl.store(DRS_PART_ptr + pid_s.to(tl.int64) * stride_drss + h * D_REL + d_r, drs_acc, mask=mr)

    @triton.jit
    def _kv_static_sconv_clip_norm_fwd_kernel(
        PK_ptr, PV_ptr, WK_ptr, WV_ptr, DS_ptr,
        K_ptr, V_ptr,
        stride_pkn, stride_pvn, stride_kn, stride_kh, stride_vn, stride_vh,
        N, KV, HD,
        inv_sqrt5, qk_clip, eps, inv_hd,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        is_v = pid_kv >= KV
        kv = tl.where(is_v, pid_kv - KV, pid_kv)

        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_HD)
        mn = rows < N
        md = d < HD
        m2 = mn[:, None] & md[None, :]
        C = KV * HD
        col_off = kv * HD + d

        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        P_ptr = tl.where(is_v, PV_ptr, PK_ptr)
        stride_pn = tl.where(is_v, stride_pvn, stride_pkn)

        w0 = tl.load(W_ptr + 0 * C + col_off, mask=md, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + col_off, mask=md, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + col_off, mask=md, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + col_off, mask=md, other=0.0).to(tl.float32)

        ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
        v1 = mn & ((rows - 1) >= ds) & (rows >= 1)
        v2 = mn & ((rows - 2) >= ds) & (rows >= 2)
        v3 = mn & ((rows - 3) >= ds) & (rows >= 3)
        r0 = rows.to(tl.int64)
        r1 = tl.maximum(rows - 1, 0).to(tl.int64)
        r2 = tl.maximum(rows - 2, 0).to(tl.int64)
        r3 = tl.maximum(rows - 3, 0).to(tl.int64)

        x0 = tl.load(P_ptr + r0[:, None] * stride_pn + col_off[None, :], mask=m2, other=0.0).to(tl.float32)
        x1 = tl.load(P_ptr + r1[:, None] * stride_pn + col_off[None, :], mask=v1[:, None] & md[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(P_ptr + r2[:, None] * stride_pn + col_off[None, :], mask=v2[:, None] & md[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(P_ptr + r3[:, None] * stride_pn + col_off[None, :], mask=v3[:, None] & md[None, :], other=0.0).to(tl.float32)

        y = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :] + x0
        # Exact rounding of static_sconv output to PK_ptr.dtype before l2_clip / unweighted_rms_norm
        cf = (y * inv_sqrt5).to(PK_ptr.dtype.element_ty).to(tl.float32)

        if is_v:
            rstd = tl.rsqrt(tl.sum(cf * cf, axis=1) * inv_hd + eps)
            vo = (cf * rstd[:, None]).to(V_ptr.dtype.element_ty)
            tl.store(V_ptr + r0[:, None] * stride_vn + kv * stride_vh + d[None, :], vo, mask=m2)
        else:
            knorm = tl.sqrt(tl.sum(cf * cf, axis=1))
            kfac = tl.minimum(1.0, qk_clip / (knorm + 1e-6))
            ko = (cf * kfac[:, None]).to(K_ptr.dtype.element_ty)
            tl.store(K_ptr + r0[:, None] * stride_kn + kv * stride_kh + d[None, :], ko, mask=m2)

    @triton.jit
    def _kv_static_recomp_bwd_kernel(
        DK_ptr, DV_ptr, PK_ptr, PV_ptr, WK_ptr, WV_ptr, DS_ptr,
        DCONV_K_ptr, DCONV_V_ptr,
        stride_dkn, stride_dkh, stride_dvn, stride_dvh,
        stride_pkn, stride_pvn, stride_dckn, stride_dcvn,
        N, KV, HD,
        inv_sqrt5, qk_clip, eps, inv_hd,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_kv = tl.program_id(1)
        is_v = pid_kv >= KV
        kv = tl.where(is_v, pid_kv - KV, pid_kv)

        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_HD)
        mn = rows < N
        md = d < HD
        m2 = mn[:, None] & md[None, :]
        C = KV * HD
        col_off = kv * HD + d

        W_ptr = tl.where(is_v, WV_ptr, WK_ptr)
        P_ptr = tl.where(is_v, PV_ptr, PK_ptr)
        stride_pn = tl.where(is_v, stride_pvn, stride_pkn)

        w0 = tl.load(W_ptr + 0 * C + col_off, mask=md, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + 1 * C + col_off, mask=md, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + 2 * C + col_off, mask=md, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + 3 * C + col_off, mask=md, other=0.0).to(tl.float32)

        ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
        v1 = mn & ((rows - 1) >= ds) & (rows >= 1)
        v2 = mn & ((rows - 2) >= ds) & (rows >= 2)
        v3 = mn & ((rows - 3) >= ds) & (rows >= 3)
        r0 = rows.to(tl.int64)
        r1 = tl.maximum(rows - 1, 0).to(tl.int64)
        r2 = tl.maximum(rows - 2, 0).to(tl.int64)
        r3 = tl.maximum(rows - 3, 0).to(tl.int64)

        x0 = tl.load(P_ptr + r0[:, None] * stride_pn + col_off[None, :], mask=m2, other=0.0).to(tl.float32)
        x1 = tl.load(P_ptr + r1[:, None] * stride_pn + col_off[None, :], mask=v1[:, None] & md[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(P_ptr + r2[:, None] * stride_pn + col_off[None, :], mask=v2[:, None] & md[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(P_ptr + r3[:, None] * stride_pn + col_off[None, :], mask=v3[:, None] & md[None, :], other=0.0).to(tl.float32)

        y = x0 * w0[None, :] + x1 * w1[None, :] + x2 * w2[None, :] + x3 * w3[None, :] + x0
        ACT_DT: tl.constexpr = PK_ptr.dtype.element_ty
        cf = (y * inv_sqrt5).to(ACT_DT).to(tl.float32)

        if is_v:
            dv = tl.load(DV_ptr + r0[:, None] * stride_dvn + kv * stride_dvh + d[None, :], mask=m2, other=0.0).to(ACT_DT).to(tl.float32)
            rstd = tl.rsqrt(tl.sum(cf * cf, axis=1) * inv_hd + eps)
            c_hat = cf * rstd[:, None]
            c1 = tl.sum(dv * c_hat, axis=1) * inv_hd
            d_cf = rstd[:, None] * (dv - c1[:, None] * c_hat)
            d_sc = d_cf.to(ACT_DT)
            tl.store(DCONV_V_ptr + r0[:, None] * stride_dcvn + col_off[None, :], d_sc, mask=m2)
        else:
            dk = tl.load(DK_ptr + r0[:, None] * stride_dkn + kv * stride_dkh + d[None, :], mask=m2, other=0.0).to(ACT_DT).to(tl.float32)
            knorm = tl.sqrt(tl.sum(cf * cf, axis=1))
            k_den = knorm + 1e-6
            k_ratio = qk_clip / k_den
            k_clipped = k_ratio < 1.0
            k_dot = tl.sum(cf * dk, axis=1)
            k_safe_n = tl.where(k_clipped, knorm, 1.0)
            dcf_clip = k_ratio[:, None] * dk - ((qk_clip / (k_den * k_den * k_safe_n)) * k_dot)[:, None] * cf
            d_cf = tl.where(k_clipped[:, None], dcf_clip, dk)
            d_sc = d_cf.to(ACT_DT)
            tl.store(DCONV_K_ptr + r0[:, None] * stride_dckn + col_off[None, :], d_sc, mask=m2)

    @triton.jit
    def _kv_dyn_sconv_clip_norm_fwd_kernel(
        PRAW_ptr, PDYN_ptr, STW_ptr, DS_ptr, OUT_ptr,
        stride_prn, stride_pdn, stride_on, stride_oh,
        N, KV, HD,
        inv_3, qk_clip, eps, inv_hd,
        IS_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        kv = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_HD)
        mn = rows < N
        md = d < HD
        m2 = mn[:, None] & md[None, :]
        C = KV * HD
        col_off = kv * HD + d

        sw0 = tl.load(STW_ptr + 0 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw1 = tl.load(STW_ptr + 1 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw2 = tl.load(STW_ptr + 2 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw3 = tl.load(STW_ptr + 3 * C + col_off, mask=md, other=0.0).to(tl.float32)

        r0 = rows.to(tl.int64)
        dw0 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 0, mask=mn, other=0.0).to(tl.float32)
        dw1 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 1, mask=mn, other=0.0).to(tl.float32)
        dw2 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 2, mask=mn, other=0.0).to(tl.float32)
        dw3 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 3, mask=mn, other=0.0).to(tl.float32)

        ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
        v1 = mn & ((rows - 1) >= ds) & (rows >= 1)
        v2 = mn & ((rows - 2) >= ds) & (rows >= 2)
        v3 = mn & ((rows - 3) >= ds) & (rows >= 3)
        r1 = tl.maximum(rows - 1, 0).to(tl.int64)
        r2 = tl.maximum(rows - 2, 0).to(tl.int64)
        r3 = tl.maximum(rows - 3, 0).to(tl.int64)

        x0 = tl.load(PRAW_ptr + r0[:, None] * stride_prn + col_off[None, :], mask=m2, other=0.0).to(tl.float32)
        x1 = tl.load(PRAW_ptr + r1[:, None] * stride_prn + col_off[None, :], mask=v1[:, None] & md[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(PRAW_ptr + r2[:, None] * stride_prn + col_off[None, :], mask=v2[:, None] & md[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(PRAW_ptr + r3[:, None] * stride_prn + col_off[None, :], mask=v3[:, None] & md[None, :], other=0.0).to(tl.float32)

        y = (
            x0 * (sw0[None, :] + dw0[:, None])
            + x1 * (sw1[None, :] + dw1[:, None])
            + x2 * (sw2[None, :] + dw2[:, None])
            + x3 * (sw3[None, :] + dw3[:, None]) + x0
        )
        cf = (y * inv_3).to(PRAW_ptr.dtype.element_ty).to(tl.float32)

        if IS_V:
            rstd = tl.rsqrt(tl.sum(cf * cf, axis=1) * inv_hd + eps)
            vo = (cf * rstd[:, None]).to(OUT_ptr.dtype.element_ty)
            tl.store(OUT_ptr + r0[:, None] * stride_on + kv * stride_oh + d[None, :], vo, mask=m2)
        else:
            knorm = tl.sqrt(tl.sum(cf * cf, axis=1))
            kfac = tl.minimum(1.0, qk_clip / (knorm + 1e-6))
            ko = (cf * kfac[:, None]).to(OUT_ptr.dtype.element_ty)
            tl.store(OUT_ptr + r0[:, None] * stride_on + kv * stride_oh + d[None, :], ko, mask=m2)

    @triton.jit
    def _kv_dyn_recomp_bwd_kernel(
        DOUT_ptr, PRAW_ptr, PDYN_ptr, STW_ptr, DS_ptr,
        DCONV_ptr, DPDYN_ptr,
        stride_don, stride_doh, stride_prn, stride_pdn, stride_dcn, stride_dpdn,
        N, KV, HD,
        inv_3, qk_clip, eps, inv_hd,
        IS_V: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        kv = tl.program_id(1)
        rows = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d = tl.arange(0, BLOCK_HD)
        mn = rows < N
        md = d < HD
        m2 = mn[:, None] & md[None, :]
        C = KV * HD
        col_off = kv * HD + d

        sw0 = tl.load(STW_ptr + 0 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw1 = tl.load(STW_ptr + 1 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw2 = tl.load(STW_ptr + 2 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw3 = tl.load(STW_ptr + 3 * C + col_off, mask=md, other=0.0).to(tl.float32)

        r0 = rows.to(tl.int64)
        dw0 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 0, mask=mn, other=0.0).to(tl.float32)
        dw1 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 1, mask=mn, other=0.0).to(tl.float32)
        dw2 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 2, mask=mn, other=0.0).to(tl.float32)
        dw3 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 3, mask=mn, other=0.0).to(tl.float32)

        ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
        v1 = mn & ((rows - 1) >= ds) & (rows >= 1)
        v2 = mn & ((rows - 2) >= ds) & (rows >= 2)
        v3 = mn & ((rows - 3) >= ds) & (rows >= 3)
        r1 = tl.maximum(rows - 1, 0).to(tl.int64)
        r2 = tl.maximum(rows - 2, 0).to(tl.int64)
        r3 = tl.maximum(rows - 3, 0).to(tl.int64)

        x0 = tl.load(PRAW_ptr + r0[:, None] * stride_prn + col_off[None, :], mask=m2, other=0.0).to(tl.float32)
        x1 = tl.load(PRAW_ptr + r1[:, None] * stride_prn + col_off[None, :], mask=v1[:, None] & md[None, :], other=0.0).to(tl.float32)
        x2 = tl.load(PRAW_ptr + r2[:, None] * stride_prn + col_off[None, :], mask=v2[:, None] & md[None, :], other=0.0).to(tl.float32)
        x3 = tl.load(PRAW_ptr + r3[:, None] * stride_prn + col_off[None, :], mask=v3[:, None] & md[None, :], other=0.0).to(tl.float32)

        y = (
            x0 * (sw0[None, :] + dw0[:, None])
            + x1 * (sw1[None, :] + dw1[:, None])
            + x2 * (sw2[None, :] + dw2[:, None])
            + x3 * (sw3[None, :] + dw3[:, None]) + x0
        )
        ACT_DT: tl.constexpr = PRAW_ptr.dtype.element_ty
        cf = (y * inv_3).to(ACT_DT).to(tl.float32)

        do = tl.load(DOUT_ptr + r0[:, None] * stride_don + kv * stride_doh + d[None, :], mask=m2, other=0.0).to(ACT_DT).to(tl.float32)
        if IS_V:
            rstd = tl.rsqrt(tl.sum(cf * cf, axis=1) * inv_hd + eps)
            c_hat = cf * rstd[:, None]
            c1 = tl.sum(do * c_hat, axis=1) * inv_hd
            d_cf = rstd[:, None] * (do - c1[:, None] * c_hat)
        else:
            knorm = tl.sqrt(tl.sum(cf * cf, axis=1))
            k_den = knorm + 1e-6
            k_ratio = qk_clip / k_den
            k_clipped = k_ratio < 1.0
            k_dot = tl.sum(cf * do, axis=1)
            k_safe_n = tl.where(k_clipped, knorm, 1.0)
            dcf_clip = k_ratio[:, None] * do - ((qk_clip / (k_den * k_den * k_safe_n)) * k_dot)[:, None] * cf
            d_cf = tl.where(k_clipped[:, None], dcf_clip, do)

        # dynamic_sconv rounds output to ACT_DT, then scales by 1/3
        dy = d_cf.to(ACT_DT).to(tl.float32) * inv_3
        tl.store(DCONV_ptr + r0[:, None] * stride_dcn + col_off[None, :], dy, mask=m2)

        g_dw0 = tl.sum(dy * x0, axis=1)
        g_dw1 = tl.sum(dy * x1, axis=1)
        g_dw2 = tl.sum(dy * x2, axis=1)
        g_dw3 = tl.sum(dy * x3, axis=1)
        tl.store(DPDYN_ptr + r0 * stride_dpdn + kv * 4 + 0, g_dw0.to(DPDYN_ptr.dtype.element_ty), mask=mn)
        tl.store(DPDYN_ptr + r0 * stride_dpdn + kv * 4 + 1, g_dw1.to(DPDYN_ptr.dtype.element_ty), mask=mn)
        tl.store(DPDYN_ptr + r0 * stride_dpdn + kv * 4 + 2, g_dw2.to(DPDYN_ptr.dtype.element_ty), mask=mn)
        tl.store(DPDYN_ptr + r0 * stride_dpdn + kv * 4 + 3, g_dw3.to(DPDYN_ptr.dtype.element_ty), mask=mn)

    @triton.jit
    def _kv_dyn_sconv_dx_dw_bwd_kernel(
        DCONV_ptr, PRAW_ptr, PDYN_ptr, STW_ptr, DS_ptr, DE_ptr,
        DPRAW_ptr, DSTW_PART_ptr,
        stride_dcn, stride_prn, stride_pdn, stride_dprn, stride_dsts,
        N, KV, HD,
        BLOCK_N: tl.constexpr,
        BLOCK_HD: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        kv = tl.program_id(1)
        n_stripes = tl.num_programs(0)
        n_blocks = tl.cdiv(N, BLOCK_N)
        d = tl.arange(0, BLOCK_HD)
        md = d < HD
        C = KV * HD
        col_off = kv * HD + d

        sw0 = tl.load(STW_ptr + 0 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw1 = tl.load(STW_ptr + 1 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw2 = tl.load(STW_ptr + 2 * C + col_off, mask=md, other=0.0).to(tl.float32)
        sw3 = tl.load(STW_ptr + 3 * C + col_off, mask=md, other=0.0).to(tl.float32)

        dsw0 = tl.zeros([BLOCK_HD], dtype=tl.float32)
        dsw1 = tl.zeros([BLOCK_HD], dtype=tl.float32)
        dsw2 = tl.zeros([BLOCK_HD], dtype=tl.float32)
        dsw3 = tl.zeros([BLOCK_HD], dtype=tl.float32)

        blk = pid_s
        while blk < n_blocks:
            rows = blk * BLOCK_N + tl.arange(0, BLOCK_N)
            mn = rows < N
            m2 = mn[:, None] & md[None, :]
            r0 = rows.to(tl.int64)

            ds = tl.load(DS_ptr + rows, mask=mn, other=N).to(tl.int32)
            de = tl.load(DE_ptr + rows, mask=mn, other=0).to(tl.int32)

            dy0 = tl.load(DCONV_ptr + r0[:, None] * stride_dcn + col_off[None, :], mask=m2, other=0.0).to(tl.float32)
            x0 = tl.load(PRAW_ptr + r0[:, None] * stride_prn + col_off[None, :], mask=m2, other=0.0).to(tl.float32)
            dsw0 += tl.sum(dy0 * x0, axis=0)

            vb1 = mn & ((rows - 1) >= ds) & (rows >= 1)
            vb2 = mn & ((rows - 2) >= ds) & (rows >= 2)
            vb3 = mn & ((rows - 3) >= ds) & (rows >= 3)
            rb1 = tl.maximum(rows - 1, 0).to(tl.int64)
            rb2 = tl.maximum(rows - 2, 0).to(tl.int64)
            rb3 = tl.maximum(rows - 3, 0).to(tl.int64)
            xb1 = tl.load(PRAW_ptr + rb1[:, None] * stride_prn + col_off[None, :], mask=vb1[:, None] & md[None, :], other=0.0).to(tl.float32)
            xb2 = tl.load(PRAW_ptr + rb2[:, None] * stride_prn + col_off[None, :], mask=vb2[:, None] & md[None, :], other=0.0).to(tl.float32)
            xb3 = tl.load(PRAW_ptr + rb3[:, None] * stride_prn + col_off[None, :], mask=vb3[:, None] & md[None, :], other=0.0).to(tl.float32)
            dsw1 += tl.sum(dy0 * xb1, axis=0)
            dsw2 += tl.sum(dy0 * xb2, axis=0)
            dsw3 += tl.sum(dy0 * xb3, axis=0)

            dw0_0 = tl.load(PDYN_ptr + r0 * stride_pdn + kv * 4 + 0, mask=mn, other=0.0).to(tl.float32)
            dx = dy0 * (1.0 + sw0[None, :] + dw0_0[:, None])

            vf1 = mn & ((rows + 1) < de) & ((rows + 1) < N)
            vf2 = mn & ((rows + 2) < de) & ((rows + 2) < N)
            vf3 = mn & ((rows + 3) < de) & ((rows + 3) < N)
            rf1 = tl.minimum(rows + 1, N - 1).to(tl.int64)
            rf2 = tl.minimum(rows + 2, N - 1).to(tl.int64)
            rf3 = tl.minimum(rows + 3, N - 1).to(tl.int64)

            dy1 = tl.load(DCONV_ptr + rf1[:, None] * stride_dcn + col_off[None, :], mask=vf1[:, None] & md[None, :], other=0.0).to(tl.float32)
            dy2 = tl.load(DCONV_ptr + rf2[:, None] * stride_dcn + col_off[None, :], mask=vf2[:, None] & md[None, :], other=0.0).to(tl.float32)
            dy3 = tl.load(DCONV_ptr + rf3[:, None] * stride_dcn + col_off[None, :], mask=vf3[:, None] & md[None, :], other=0.0).to(tl.float32)
            dw1_f = tl.load(PDYN_ptr + rf1 * stride_pdn + kv * 4 + 1, mask=vf1, other=0.0).to(tl.float32)
            dw2_f = tl.load(PDYN_ptr + rf2 * stride_pdn + kv * 4 + 2, mask=vf2, other=0.0).to(tl.float32)
            dw3_f = tl.load(PDYN_ptr + rf3 * stride_pdn + kv * 4 + 3, mask=vf3, other=0.0).to(tl.float32)

            dx += (
                dy1 * (sw1[None, :] + dw1_f[:, None])
                + dy2 * (sw2[None, :] + dw2_f[:, None])
                + dy3 * (sw3[None, :] + dw3_f[:, None])
            )
            tl.store(DPRAW_ptr + r0[:, None] * stride_dprn + col_off[None, :], dx.to(DPRAW_ptr.dtype.element_ty), mask=m2)
            blk += n_stripes

        base_dw = pid_s.to(tl.int64) * stride_dsts
        tl.store(DSTW_PART_ptr + base_dw + 0 * C + col_off, dsw0, mask=md)
        tl.store(DSTW_PART_ptr + base_dw + 1 * C + col_off, dsw1, mask=md)
        tl.store(DSTW_PART_ptr + base_dw + 2 * C + col_off, dsw2, mask=md)
        tl.store(DSTW_PART_ptr + base_dw + 3 * C + col_off, dsw3, mask=md)

    @triton.jit
    def _sigmoid_gate_mul_fwd_kernel(
        AO_ptr, GR_ptr, OUT_ptr,
        stride_aon, stride_grn, stride_on,
        N, C,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m = (row < N) & (cols < C)
        ao = tl.load(AO_ptr + row.to(tl.int64) * stride_aon + cols, mask=m, other=0.0).to(tl.float32)
        gr = tl.load(GR_ptr + row.to(tl.int64) * stride_grn + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.sigmoid(gr)
        tl.store(OUT_ptr + row.to(tl.int64) * stride_on + cols, (ao * g).to(OUT_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _sigmoid_gate_mul_bwd_kernel(
        DOUT_ptr, AO_ptr, GR_ptr, DAO_ptr, DGR_ptr,
        stride_don, stride_aon, stride_grn, stride_daon, stride_dgrn,
        N, C,
        BLOCK_C: tl.constexpr,
    ):
        row = tl.program_id(0)
        pid_c = tl.program_id(1)
        cols = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        m = (row < N) & (cols < C)
        do = tl.load(DOUT_ptr + row.to(tl.int64) * stride_don + cols, mask=m, other=0.0).to(tl.float32)
        ao = tl.load(AO_ptr + row.to(tl.int64) * stride_aon + cols, mask=m, other=0.0).to(tl.float32)
        gr = tl.load(GR_ptr + row.to(tl.int64) * stride_grn + cols, mask=m, other=0.0).to(tl.float32)
        g = tl.sigmoid(gr)
        dao = do * g
        dgr = do * ao * g * (1.0 - g)
        tl.store(DAO_ptr + row.to(tl.int64) * stride_daon + cols, dao.to(DAO_ptr.dtype.element_ty), mask=m)
        tl.store(DGR_ptr + row.to(tl.int64) * stride_dgrn + cols, dgr.to(DGR_ptr.dtype.element_ty), mask=m)


def _pack_weights_aligned(ws: list[torch.Tensor], dt: torch.dtype):
    rows = sum(w.shape[0] for w in ws)
    pad_rows = _align16(rows)
    D = ws[0].shape[1]
    out = torch.empty((pad_rows, D), device=ws[0].device, dtype=dt)
    off = 0
    for w in ws:
        r = w.shape[0]
        out[off:off + r].copy_(w)
        off += r
    if pad_rows > rows:
        out[rows:].zero_()
    return out, rows, pad_rows


def _run_q_rel_sink_fwd(P_q, q_scale, P_rel, rel_scale, P_sink, log_scale, H, hd, d_rel, qk_clip, rel_clip, act_dt):
    N = P_q.shape[0]
    q = torch.empty((N, H, hd), device=P_q.device, dtype=act_dt)
    rel = torch.empty((N, H, d_rel), device=P_q.device, dtype=act_dt)
    sinks = torch.empty((N, H), device=P_q.device, dtype=torch.float32)
    has_ls = log_scale is not None
    ls_t = log_scale.contiguous() if has_ls else sinks
    bhd = max(16, triton.next_power_of_2(hd))
    bdr = max(16, triton.next_power_of_2(d_rel))
    bh = max(16, triton.next_power_of_2(H))
    _q_rel_sink_fwd_kernel[(triton.cdiv(N, QRS_BLOCK_N), H)](
        P_q, q_scale.contiguous(), P_rel, rel_scale.contiguous(), P_sink, ls_t,
        q, rel, sinks,
        P_q.stride(0), P_rel.stride(0), P_sink.stride(0),
        q.stride(0), q.stride(1), rel.stride(0), rel.stride(1), sinks.stride(0),
        N, H, hd, d_rel,
        float(qk_clip), float(rel_clip),
        HAS_LOG_SCALE=has_ls,
        BLOCK_N=QRS_BLOCK_N, BLOCK_HD=bhd, BLOCK_DR=bdr, BLOCK_H=bh,
        num_warps=4, num_stages=2,
    )
    return q, rel, sinks


def _run_q_rel_sink_bwd(dq, d_rel_st, d_sinks, P_q, q_scale, P_rel, rel_scale, log_scale, dP_q, dP_rel, dP_sink, H, hd, d_rel, qk_clip, rel_clip):
    N = P_q.shape[0]
    dqc = dq if dq.stride(-1) == 1 else dq.contiguous()
    drc = d_rel_st if d_rel_st.stride(-1) == 1 else d_rel_st.contiguous()
    dsc = d_sinks if d_sinks.stride(-1) == 1 else d_sinks.contiguous()
    n_blocks = triton.cdiv(N, QRS_BLOCK_N)
    n_stripes = max(1, min(QRS_BWD_STRIPES, n_blocks))
    dqs_part = torch.empty((n_stripes, H * hd), device=P_q.device, dtype=torch.float32)
    drs_part = torch.empty((n_stripes, H * d_rel), device=P_q.device, dtype=torch.float32)
    has_ls = log_scale is not None
    ls_t = log_scale.contiguous() if has_ls else dsc
    bhd = max(16, triton.next_power_of_2(hd))
    bdr = max(16, triton.next_power_of_2(d_rel))
    bh = max(16, triton.next_power_of_2(H))
    _q_rel_sink_bwd_kernel[(n_stripes, H)](
        dqc, drc, dsc,
        P_q, q_scale.contiguous(), P_rel, rel_scale.contiguous(), ls_t,
        dP_q, dP_rel, dP_sink,
        dqs_part, drs_part,
        dqc.stride(0), dqc.stride(1), drc.stride(0), drc.stride(1), dsc.stride(0),
        P_q.stride(0), P_rel.stride(0),
        dP_q.stride(0), dP_rel.stride(0), dP_sink.stride(0),
        dqs_part.stride(0), drs_part.stride(0),
        N, H, hd, d_rel,
        float(qk_clip), float(rel_clip),
        HAS_LOG_SCALE=has_ls,
        BLOCK_N=QRS_BLOCK_N, BLOCK_HD=bhd, BLOCK_DR=bdr, BLOCK_H=bh,
        num_warps=4, num_stages=2,
    )
    return dqs_part.sum(0).view_as(q_scale).to(q_scale.dtype), drs_part.sum(0).view_as(rel_scale).to(rel_scale.dtype)


class _SlidingPre6FusedFn(torch.autograd.Function):
    """Fused RMSNorm + 6-way `[wq; wk; wv; wo_gate; wrel; wsink]` GEMM + Q/Rel/Sink clip + K/V static_sconv+clip/norm."""

    @staticmethod
    def forward(
        ctx,
        h_in: torch.Tensor,
        ln_w: torch.Tensor,
        wq: torch.Tensor,
        q_scale: torch.Tensor,
        wk: torch.Tensor,
        k_sconv_w: torch.Tensor,
        wv: torch.Tensor,
        v_sconv_w: torch.Tensor,
        wo_gate: torch.Tensor,
        wrel: torch.Tensor,
        rel_scale: torch.Tensor,
        wsink: torch.Tensor,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        H: int,
        KV: int,
        hd: int,
        d_rel: int,
        qk_clip: float,
        rel_clip: float,
        eps: float,
        act_dt: torch.dtype,
    ):
        N = h_in.shape[0]
        q_in, rstd = triton_rms_norm_fwd(h_in, ln_w, eps, act_dt)

        w_pack, used_rows, pad_rows = _pack_weights_aligned([wq, wk, wv, wo_gate, wrel, wsink], act_dt)
        P = torch.mm(q_in, w_pack.t())
        del w_pack

        e_q = H * hd
        e_k = KV * hd
        e_r = H * d_rel
        o_q = 0
        o_k = o_q + e_q
        o_v = o_k + e_k
        o_g = o_v + e_k
        o_r = o_g + e_q
        o_s = o_r + e_r

        P_q = P[:, o_q:o_k]
        P_k = P[:, o_k:o_v]
        P_v = P[:, o_v:o_g]
        P_gate = P[:, o_g:o_r]
        P_rel = P[:, o_r:o_s]
        P_sink = P[:, o_s:used_rows]

        q, rel_states, sinks = _run_q_rel_sink_fwd(
            P_q, q_scale, P_rel, rel_scale, P_sink, None, H, hd, d_rel, qk_clip, rel_clip, act_dt
        )

        k = torch.empty((N, KV, hd), device=h_in.device, dtype=act_dt)
        v = torch.empty((N, KV, hd), device=h_in.device, dtype=act_dt)
        bhd = max(16, triton.next_power_of_2(hd))
        _kv_static_sconv_clip_norm_fwd_kernel[(triton.cdiv(N, KV_BLOCK_N), 2 * KV)](
            P_k, P_v, k_sconv_w.contiguous(), v_sconv_w.contiguous(), doc_start.contiguous(),
            k, v,
            P_k.stride(0), P_v.stride(0), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            N, KV, hd,
            _INV_SQRT5, float(qk_clip), float(eps), 1.0 / float(hd),
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )

        ctx.save_for_backward(
            h_in, rstd, ln_w, q_in, P,
            wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wo_gate, wrel, rel_scale, wsink,
            doc_start, doc_end,
        )
        ctx.meta = (act_dt, H, KV, hd, d_rel, float(qk_clip), float(rel_clip), float(eps), used_rows, pad_rows)
        return q, k, v, rel_states, sinks, P_gate

    @staticmethod
    def backward(ctx, dq, dk, dv, d_rel_states, d_sinks, d_gate):
        (
            h_in, rstd, ln_w, q_in, P,
            wq, q_scale, wk, k_sconv_w, wv, v_sconv_w, wo_gate, wrel, rel_scale, wsink,
            doc_start, doc_end,
        ) = ctx.saved_tensors
        act_dt, H, KV, hd, d_rel, qk_clip, rel_clip, eps, used_rows, pad_rows = ctx.meta
        N = q_in.shape[0]

        e_q = H * hd
        e_k = KV * hd
        e_r = H * d_rel
        o_q = 0
        o_k = o_q + e_q
        o_v = o_k + e_k
        o_g = o_v + e_k
        o_r = o_g + e_q
        o_s = o_r + e_r

        dP = torch.empty((N, pad_rows), device=q_in.device, dtype=act_dt)
        if pad_rows > used_rows:
            dP[:, used_rows:].zero_()

        # 1. Gate gradient directly into dP[:, o_g:o_r]
        if d_gate is not None:
            dP[:, o_g:o_r].copy_(d_gate)
        else:
            dP[:, o_g:o_r].zero_()

        # 2. Q / Rel / Sink backward into strided dP slices
        dq_scale, drel_scale = _run_q_rel_sink_bwd(
            dq, d_rel_states, d_sinks,
            P[:, o_q:o_k], q_scale, P[:, o_r:o_s], rel_scale, None,
            dP[:, o_q:o_k], dP[:, o_r:o_s], dP[:, o_s:used_rows],
            H, hd, d_rel, qk_clip, rel_clip,
        )

        # 3. K & V fused static_sconv + clip/norm backward (0 saved forward k_conv/v_conv)
        dkc = dk if dk.stride(-1) == 1 else dk.contiguous()
        dvc = dv if dv.stride(-1) == 1 else dv.contiguous()
        dconv_kv = torch.empty((N, 2 * e_k), device=q_in.device, dtype=act_dt)
        dconv_k = dconv_kv[:, :e_k]
        dconv_v = dconv_kv[:, e_k:]
        bhd = max(16, triton.next_power_of_2(hd))
        _kv_static_recomp_bwd_kernel[(triton.cdiv(N, KV_BLOCK_N), 2 * KV)](
            dkc, dvc, P[:, o_k:o_v], P[:, o_v:o_g],
            k_sconv_w.contiguous(), v_sconv_w.contiguous(), doc_start.contiguous(),
            dconv_k, dconv_v,
            dkc.stride(0), dkc.stride(1), dvc.stride(0), dvc.stride(1),
            P.stride(0), P.stride(0), dconv_kv.stride(0), dconv_kv.stride(0),
            N, KV, hd,
            _INV_SQRT5, qk_clip, eps, 1.0 / float(hd),
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )
        # Joint [K, V] 4-tap transpose conv into dP[:, o_k:o_g]
        w_kv_cat = torch.cat([k_sconv_w.squeeze(1), v_sconv_w.squeeze(1)], dim=-1).unsqueeze(1).contiguous()
        bn, bc, nw, ns = _mlp_mod.SCONV_CFG
        n_blocks = triton.cdiv(N, bn)
        n_stripes = max(1, min(KV_BWD_STRIPES, n_blocks))
        dw_part = torch.empty((n_stripes, 4, 2 * e_k), device=q_in.device, dtype=torch.float32)
        P_kv = P[:, o_k:o_g]
        dP_kv = dP[:, o_k:o_g]
        _mlp_mod._sconv4_bwd_kernel[(n_stripes, triton.cdiv(2 * e_k, bc))](
            dconv_kv, P_kv, w_kv_cat, doc_start.contiguous(), doc_end.contiguous(), dconv_kv, dconv_kv, dconv_kv,
            dP_kv, dw_part,
            dconv_kv.stride(0), P_kv.stride(0), 0, 0, 0, dP_kv.stride(0), dw_part.stride(0),
            N, 2 * e_k, _INV_SQRT5,
            USE_DOC_START=True,
            BLOCK_N=bn, BLOCK_C=bc,
            num_warps=nw, num_stages=ns,
        )
        del dconv_kv
        dw_kv = dw_part.sum(0)
        d_k_sconv = dw_kv[:, :e_k].view_as(k_sconv_w).to(k_sconv_w.dtype)
        d_v_sconv = dw_kv[:, e_k:].view_as(v_sconv_w).to(v_sconv_w.dtype)
        del dw_part, dw_kv

        # 4. Single packed input-grad GEMM + single packed weight-grad GEMM for all 6 projections!
        w_pack, _, _ = _pack_weights_aligned([wq, wk, wv, wo_gate, wrel, wsink], act_dt)
        dq_in = torch.mm(dP, w_pack)
        del w_pack
        dw_pack = torch.mm(dP.t(), q_in)
        del dP

        d_wq = dw_pack[o_q:o_k].to(wq.dtype)
        d_wk = dw_pack[o_k:o_v].to(wk.dtype)
        d_wv = dw_pack[o_v:o_g].to(wv.dtype)
        d_wo_gate = dw_pack[o_g:o_r].to(wo_gate.dtype)
        d_wrel = dw_pack[o_r:o_s].to(wrel.dtype)
        d_wsink = dw_pack[o_s:used_rows].to(wsink.dtype)
        del dw_pack

        dh_in, d_ln_w = triton_rms_norm_bwd(dq_in, h_in, ln_w, rstd)
        return (
            dh_in, d_ln_w,
            d_wq, dq_scale,
            d_wk, d_k_sconv,
            d_wv, d_v_sconv,
            d_wo_gate,
            d_wrel, drel_scale,
            d_wsink,
            None, None, None, None, None, None, None, None, None, None,
        )


class _Q4PreFusedFn(torch.autograd.Function):
    """Fused RMSNorm + 4-way `[wq; wo_gate; wrel; wsink]` GEMM + Q/Rel/Sink clip (used on full layers & msg-gated sliding)."""

    @staticmethod
    def forward(
        ctx,
        qh: torch.Tensor,
        q_ln_w: torch.Tensor,
        wq: torch.Tensor,
        q_scale: torch.Tensor,
        wo_gate: torch.Tensor,
        wrel: torch.Tensor,
        rel_scale: torch.Tensor,
        wsink: torch.Tensor,
        log_scale: torch.Tensor | None,
        H: int,
        hd: int,
        d_rel: int,
        qk_clip: float,
        rel_clip: float,
        eps: float,
        act_dt: torch.dtype,
    ):
        q_in, rstd = triton_rms_norm_fwd(qh, q_ln_w, eps, act_dt)
        w_q4, used_rows, pad_rows = _pack_weights_aligned([wq, wo_gate, wrel, wsink], act_dt)
        P = torch.mm(q_in, w_q4.t())
        del w_q4

        e_q = H * hd
        e_r = H * d_rel
        o_q = 0
        o_g = e_q
        o_r = 2 * e_q
        o_s = o_r + e_r

        q, rel_states, sinks = _run_q_rel_sink_fwd(
            P[:, o_q:o_g], q_scale, P[:, o_r:o_s], rel_scale, P[:, o_s:used_rows],
            log_scale, H, hd, d_rel, qk_clip, rel_clip, act_dt,
        )
        has_ls = log_scale is not None
        ls_save = log_scale if has_ls else qh.new_empty(0)
        ctx.save_for_backward(qh, rstd, q_ln_w, q_in, P, wq, q_scale, wo_gate, wrel, rel_scale, wsink, ls_save)
        ctx.meta = (act_dt, H, hd, d_rel, float(qk_clip), float(rel_clip), used_rows, pad_rows, has_ls)
        return q, rel_states, sinks, P[:, o_g:o_r]

    @staticmethod
    def backward(ctx, dq, d_rel_states, d_sinks, d_gate):
        qh, rstd, q_ln_w, q_in, P, wq, q_scale, wo_gate, wrel, rel_scale, wsink, ls_save = ctx.saved_tensors
        act_dt, H, hd, d_rel, qk_clip, rel_clip, used_rows, pad_rows, has_ls = ctx.meta
        log_scale = ls_save if has_ls else None
        N = q_in.shape[0]

        e_q = H * hd
        e_r = H * d_rel
        o_q = 0
        o_g = e_q
        o_r = 2 * e_q
        o_s = o_r + e_r

        dP = torch.empty((N, pad_rows), device=q_in.device, dtype=act_dt)
        if pad_rows > used_rows:
            dP[:, used_rows:].zero_()
        if d_gate is not None:
            dP[:, o_g:o_r].copy_(d_gate)
        else:
            dP[:, o_g:o_r].zero_()

        dq_scale, drel_scale = _run_q_rel_sink_bwd(
            dq, d_rel_states, d_sinks,
            P[:, o_q:o_g], q_scale, P[:, o_r:o_s], rel_scale, log_scale,
            dP[:, o_q:o_g], dP[:, o_r:o_s], dP[:, o_s:used_rows],
            H, hd, d_rel, qk_clip, rel_clip,
        )

        w_q4, _, _ = _pack_weights_aligned([wq, wo_gate, wrel, wsink], act_dt)
        dq_in = torch.mm(dP, w_q4)
        del w_q4
        dw_q4 = torch.mm(dP.t(), q_in)
        del dP

        d_wq = dw_q4[o_q:o_g].to(wq.dtype)
        d_wo_gate = dw_q4[o_g:o_r].to(wo_gate.dtype)
        d_wrel = dw_q4[o_r:o_s].to(wrel.dtype)
        d_wsink = dw_q4[o_s:used_rows].to(wsink.dtype)
        del dw_q4

        dqh, d_q_ln_w = triton_rms_norm_bwd(dq_in, qh, q_ln_w, rstd)
        return (
            dqh, d_q_ln_w, d_wq, dq_scale, d_wo_gate, d_wrel, drel_scale, d_wsink,
            None, None, None, None, None, None, None, None,
        )


class _SlidingKV2FusedFn(torch.autograd.Function):
    """Msg-gated sliding K & V path (`messages is not None` in passes 2..3 of 3-pass Inkling)."""

    @staticmethod
    def forward(
        ctx,
        kh: torch.Tensor,
        vh: torch.Tensor,
        ln_w: torch.Tensor,
        wk: torch.Tensor,
        k_sconv_w: torch.Tensor,
        wv: torch.Tensor,
        v_sconv_w: torch.Tensor,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        KV: int,
        hd: int,
        qk_clip: float,
        eps: float,
        act_dt: torch.dtype,
    ):
        N = kh.shape[0]
        k_in, k_rstd = triton_rms_norm_fwd(kh, ln_w, eps, act_dt)
        v_in, v_rstd = triton_rms_norm_fwd(vh, ln_w, eps, act_dt)
        wk_dt = wk if wk.dtype == act_dt else wk.to(act_dt)
        wv_dt = wv if wv.dtype == act_dt else wv.to(act_dt)
        P_k = torch.mm(k_in, wk_dt.t())
        P_v = torch.mm(v_in, wv_dt.t())

        k = torch.empty((N, KV, hd), device=kh.device, dtype=act_dt)
        v = torch.empty((N, KV, hd), device=kh.device, dtype=act_dt)
        bhd = max(16, triton.next_power_of_2(hd))
        _kv_static_sconv_clip_norm_fwd_kernel[(triton.cdiv(N, KV_BLOCK_N), 2 * KV)](
            P_k, P_v, k_sconv_w.contiguous(), v_sconv_w.contiguous(), doc_start.contiguous(),
            k, v,
            P_k.stride(0), P_v.stride(0), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            N, KV, hd,
            _INV_SQRT5, float(qk_clip), float(eps), 1.0 / float(hd),
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(kh, k_rstd, vh, v_rstd, ln_w, k_in, v_in, P_k, P_v, wk, k_sconv_w, wv, v_sconv_w, doc_start, doc_end)
        ctx.meta = (act_dt, KV, hd, float(qk_clip), float(eps))
        return k, v

    @staticmethod
    def backward(ctx, dk, dv):
        kh, k_rstd, vh, v_rstd, ln_w, k_in, v_in, P_k, P_v, wk, k_sconv_w, wv, v_sconv_w, doc_start, doc_end = ctx.saved_tensors
        act_dt, KV, hd, qk_clip, eps = ctx.meta
        N = k_in.shape[0]
        e_k = KV * hd
        dkc = dk if dk.stride(-1) == 1 else dk.contiguous()
        dvc = dv if dv.stride(-1) == 1 else dv.contiguous()
        dconv_k = torch.empty((N, e_k), device=k_in.device, dtype=act_dt)
        dconv_v = torch.empty((N, e_k), device=k_in.device, dtype=act_dt)
        bhd = max(16, triton.next_power_of_2(hd))
        _kv_static_recomp_bwd_kernel[(triton.cdiv(N, KV_BLOCK_N), 2 * KV)](
            dkc, dvc, P_k, P_v, k_sconv_w.contiguous(), v_sconv_w.contiguous(), doc_start.contiguous(),
            dconv_k, dconv_v,
            dkc.stride(0), dkc.stride(1), dvc.stride(0), dvc.stride(1),
            P_k.stride(0), P_v.stride(0), dconv_k.stride(0), dconv_v.stride(0),
            N, KV, hd,
            _INV_SQRT5, qk_clip, eps, 1.0 / float(hd),
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )
        dP_k, d_k_sconv = triton_sconv4_bwd(dconv_k, P_k, k_sconv_w, doc_start, doc_end, None, None, None)
        dP_v, d_v_sconv = triton_sconv4_bwd(dconv_v, P_v, v_sconv_w, doc_start, doc_end, None, None, None)
        del dconv_k, dconv_v

        wk_dt = wk if wk.dtype == act_dt else wk.to(act_dt)
        wv_dt = wv if wv.dtype == act_dt else wv.to(act_dt)
        dk_in = torch.mm(dP_k, wk_dt)
        d_wk = torch.mm(dP_k.t(), k_in).to(wk.dtype)
        dv_in = torch.mm(dP_v, wv_dt)
        d_wv = torch.mm(dP_v.t(), v_in).to(wv.dtype)

        dkh, d_ln_k = triton_rms_norm_bwd(dk_in, kh, ln_w, k_rstd)
        dvh, d_ln_v = triton_rms_norm_bwd(dv_in, vh, ln_w, v_rstd)
        return dkh, dvh, d_ln_k + d_ln_v, d_wk, d_k_sconv, d_wv, d_v_sconv, None, None, None, None, None, None, None


class _FullDynSingleFusedFn(torch.autograd.Function):
    """Fused RMSNorm + packed `[w_kv; w_sconv_proj]` GEMM + 4-tap `dynamic_sconv` + `l2_clip` (`K`) or `RMSNorm` (`V`)."""

    @staticmethod
    def forward(
        ctx,
        xh: torch.Tensor,
        ln_w: torch.Tensor,
        w_kv: torch.Tensor,
        static_w: torch.Tensor,
        w_proj: torch.Tensor,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        KV: int,
        hd: int,
        qk_clip: float,
        eps: float,
        is_v: bool,
        act_dt: torch.dtype,
    ):
        N = xh.shape[0]
        x_in, rstd = triton_rms_norm_fwd(xh, ln_w, eps, act_dt)
        w_pack2, used_rows, pad_rows = _pack_weights_aligned([w_kv, w_proj], act_dt)
        P = torch.mm(x_in, w_pack2.t())
        del w_pack2

        e_kv = KV * hd
        P_raw = P[:, :e_kv]
        P_dyn = P[:, e_kv:used_rows]
        out = torch.empty((N, KV, hd), device=xh.device, dtype=act_dt)
        bhd = max(16, triton.next_power_of_2(hd))
        _kv_dyn_sconv_clip_norm_fwd_kernel[(triton.cdiv(N, KV_BLOCK_N), KV)](
            P_raw, P_dyn, static_w.contiguous(), doc_start.contiguous(), out,
            P_raw.stride(0), P_dyn.stride(0), out.stride(0), out.stride(1),
            N, KV, hd,
            _INV_3, float(qk_clip), float(eps), 1.0 / float(hd),
            IS_V=bool(is_v),
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(xh, rstd, ln_w, x_in, P, w_kv, static_w, w_proj, doc_start, doc_end)
        ctx.meta = (act_dt, KV, hd, float(qk_clip), float(eps), bool(is_v), used_rows, pad_rows)
        return out

    @staticmethod
    def backward(ctx, dout):
        xh, rstd, ln_w, x_in, P, w_kv, static_w, w_proj, doc_start, doc_end = ctx.saved_tensors
        act_dt, KV, hd, qk_clip, eps, is_v, used_rows, pad_rows = ctx.meta
        N = x_in.shape[0]
        e_kv = KV * hd
        P_raw = P[:, :e_kv]
        P_dyn = P[:, e_kv:used_rows]

        doc = dout if dout.stride(-1) == 1 else dout.contiguous()
        dP = torch.empty((N, pad_rows), device=x_in.device, dtype=act_dt)
        if pad_rows > used_rows:
            dP[:, used_rows:].zero_()
        dP_raw = dP[:, :e_kv]
        dP_dyn = dP[:, e_kv:used_rows]

        dconv = torch.empty((N, e_kv), device=x_in.device, dtype=torch.float32)
        bhd = max(16, triton.next_power_of_2(hd))
        _kv_dyn_recomp_bwd_kernel[(triton.cdiv(N, KV_BLOCK_N), KV)](
            doc, P_raw, P_dyn, static_w.contiguous(), doc_start.contiguous(),
            dconv, dP_dyn,
            doc.stride(0), doc.stride(1), P_raw.stride(0), P_dyn.stride(0), dconv.stride(0), dP_dyn.stride(0),
            N, KV, hd,
            _INV_3, qk_clip, eps, 1.0 / float(hd),
            IS_V=is_v,
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )

        n_blocks = triton.cdiv(N, KV_BLOCK_N)
        n_stripes = max(1, min(KV_BWD_STRIPES, n_blocks))
        dstw_part = torch.empty((n_stripes, 4, e_kv), device=x_in.device, dtype=torch.float32)
        _kv_dyn_sconv_dx_dw_bwd_kernel[(n_stripes, KV)](
            dconv, P_raw, P_dyn, static_w.contiguous(), doc_start.contiguous(), doc_end.contiguous(),
            dP_raw, dstw_part,
            dconv.stride(0), P_raw.stride(0), P_dyn.stride(0), dP_raw.stride(0), dstw_part.stride(0),
            N, KV, hd,
            BLOCK_N=KV_BLOCK_N, BLOCK_HD=bhd,
            num_warps=4, num_stages=2,
        )
        del dconv
        d_static_w = dstw_part.sum(0).view_as(static_w).to(static_w.dtype)
        del dstw_part

        w_pack2, _, _ = _pack_weights_aligned([w_kv, w_proj], act_dt)
        dx_in = torch.mm(dP, w_pack2)
        del w_pack2
        dw_pack2 = torch.mm(dP.t(), x_in)
        del dP

        d_w_kv = dw_pack2[:e_kv].to(w_kv.dtype)
        d_w_proj = dw_pack2[e_kv:used_rows].to(w_proj.dtype)
        del dw_pack2

        dxh, d_ln_w = triton_rms_norm_bwd(dx_in, xh, ln_w, rstd)
        return dxh, d_ln_w, d_w_kv, d_static_w, d_w_proj, None, None, None, None, None, None, None, None


class _AttnPostFusedFn(torch.autograd.Function):
    """Fuses `attn_out * sigmoid(gate_raw) -> wo GEMM -> post_attn_sconv + block_residual` (+ boundary RMSNorm)."""

    @staticmethod
    def forward(
        ctx,
        attn_out: torch.Tensor,
        gate_raw: torch.Tensor,
        wo: torch.Tensor,
        pa_sconv_w: torch.Tensor,
        block_residual: torch.Tensor,
        doc_start: torch.Tensor,
        doc_end: torch.Tensor,
        is_block_boundary: bool,
        eps: float,
    ):
        ctx.set_materialize_grads(False)
        act_dt = gate_raw.dtype
        N = attn_out.shape[0]
        ao_2d = attn_out.reshape(N, -1)
        if ao_2d.stride(-1) != 1:
            ao_2d = ao_2d.contiguous()
        C = ao_2d.shape[1]

        gated = torch.empty((N, C), device=attn_out.device, dtype=act_dt)
        _sigmoid_gate_mul_fwd_kernel[(N, triton.cdiv(C, GATE_BLOCK_C))](
            ao_2d, gate_raw, gated,
            ao_2d.stride(0), gate_raw.stride(0), gated.stride(0),
            N, C,
            BLOCK_C=GATE_BLOCK_C, num_warps=4, num_stages=2,
        )

        wo_dt = wo if wo.dtype == act_dt else wo.to(act_dt)
        proj = torch.mm(gated, wo_dt.t())

        if is_block_boundary:
            residual = triton_sconv4_fwd(proj, pa_sconv_w, doc_start, None, None, None, None, torch.float32)
            D = block_residual.shape[1]
            br_c = block_residual if block_residual.stride(-1) == 1 else block_residual.contiguous()
            normed_br = torch.empty_like(br_c)
            br_rstd = torch.empty((N,), device=attn_out.device, dtype=torch.float32)
            bd = triton.next_power_of_2(D)
            nw = 4 if bd <= 1024 else 8
            _unweighted_rms_norm_fwd_kernel[(N,)](
                br_c, normed_br, br_rstd,
                br_c.stride(0), normed_br.stride(0),
                N, D, float(eps),
                BLOCK_D=bd, num_warps=nw, num_stages=1,
            )
            ctx.save_for_backward(ao_2d, gate_raw, gated, proj, wo, pa_sconv_w, br_c, br_rstd, doc_start, doc_end)
        else:
            residual = triton_sconv4_fwd(proj, pa_sconv_w, doc_start, None, None, None, block_residual, torch.float32)
            normed_br = block_residual.new_empty(0)
            ctx.save_for_backward(ao_2d, gate_raw, gated, proj, wo, pa_sconv_w, doc_start, doc_end)

        ctx.meta = (act_dt, attn_out.shape, block_residual.dtype, block_residual.shape, bool(is_block_boundary))
        return residual, normed_br

    @staticmethod
    def backward(ctx, d_residual, d_normed_br):
        act_dt, ao_shape, br_dtype, br_shape, is_block_boundary = ctx.meta
        if is_block_boundary:
            ao_2d, gate_raw, gated, proj, wo, pa_sconv_w, br_c, br_rstd, doc_start, doc_end = ctx.saved_tensors
        else:
            ao_2d, gate_raw, gated, proj, wo, pa_sconv_w, doc_start, doc_end = ctx.saved_tensors

        N, C = ao_2d.shape
        if d_residual is None:
            d_residual = torch.zeros((N, proj.shape[1]), device=proj.device, dtype=torch.float32)

        d_proj, d_pa_sconv_w = triton_sconv4_bwd(d_residual, proj, pa_sconv_w, doc_start, doc_end, None, None, None)

        if is_block_boundary:
            if d_normed_br is not None and d_normed_br.numel() > 0:
                D = br_c.shape[1]
                dnbr_c = d_normed_br if d_normed_br.stride(-1) == 1 else d_normed_br.contiguous()
                d_br = torch.empty_like(br_c)
                bd = triton.next_power_of_2(D)
                nw = 4 if bd <= 1024 else 8
                _unweighted_rms_norm_bwd_kernel[(N,)](
                    dnbr_c, br_c, br_rstd, d_br,
                    dnbr_c.stride(0), br_c.stride(0), d_br.stride(0),
                    N, D, 1.0 / float(D),
                    BLOCK_D=bd, num_warps=nw, num_stages=1,
                )
            else:
                d_br = torch.zeros(br_shape, device=proj.device, dtype=br_dtype)
        else:
            d_br = d_residual.to(br_dtype)

        wo_dt = wo if wo.dtype == act_dt else wo.to(act_dt)
        d_gated = torch.mm(d_proj, wo_dt)
        d_wo = torch.mm(d_proj.t(), gated).to(wo.dtype)

        d_ao_2d = torch.empty_like(ao_2d)
        d_gate_raw = torch.empty((N, C), device=gate_raw.device, dtype=gate_raw.dtype)
        _sigmoid_gate_mul_bwd_kernel[(N, triton.cdiv(C, GATE_BLOCK_C))](
            d_gated, ao_2d, gate_raw, d_ao_2d, d_gate_raw,
            d_gated.stride(0), ao_2d.stride(0), gate_raw.stride(0), d_ao_2d.stride(0), d_gate_raw.stride(0),
            N, C,
            BLOCK_C=GATE_BLOCK_C, num_warps=4, num_stages=2,
        )
        return d_ao_2d.view(ao_shape), d_gate_raw, d_wo, d_pa_sconv_w, d_br, None, None, None, None


def _block_pre_fused(M, blk, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    if blk.is_sliding:
        h_in = hidden_states if blk.attn_res_query is None else M._BLOCK_AR(
            normed_blocks, hidden_states, blk.attn_res_query, blk.eps
        )
        if messages is None:
            q, k, v, rel_states, sinks, gate_raw = _SlidingPre6FusedFn.apply(
                h_in, blk.input_layernorm,
                blk.q_proj.weight, blk.q_scale,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                blk.o_gate_proj.weight,
                blk.rel_linear.weight, blk.rel_scale,
                blk.sink_proj.weight,
                doc_start, doc_end,
                blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps, hidden_states.dtype,
            )
        else:
            qm, km, vm, _ = messages
            qh = blk.q_msg_gate(h_in, qm)
            kh = blk.k_msg_gate(h_in, km)
            vh = blk.v_msg_gate(h_in, vm)
            q, rel_states, sinks, gate_raw = _Q4PreFusedFn.apply(
                qh, blk.input_layernorm,
                blk.q_proj.weight, blk.q_scale,
                blk.o_gate_proj.weight,
                blk.rel_linear.weight, blk.rel_scale,
                blk.sink_proj.weight,
                None,
                blk.H, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps, hidden_states.dtype,
            )
            k, v = _SlidingKV2FusedFn.apply(
                kh, vh, blk.input_layernorm,
                blk.k_proj.weight, blk.k_sconv,
                blk.v_proj.weight, blk.v_sconv,
                doc_start, doc_end,
                blk.KV, blk.hd, blk.qk_clip, blk.eps, hidden_states.dtype,
            )
    else:
        if blk.attn_res_query is None:
            qh = kh = vh = hidden_states
        else:
            qh, kh, vh = M._BLOCK_AR(normed_blocks, hidden_states, blk.attn_res_query, blk.eps)
        if messages is not None:
            qm, km, vm, _ = messages
            qh = blk.q_msg_gate(qh, qm)
            kh = blk.k_msg_gate(kh, km)
            vh = blk.v_msg_gate(vh, vm)
        q, rel_states, sinks, gate_raw = _Q4PreFusedFn.apply(
            qh, blk.q_input_layernorm,
            blk.q_proj.weight, blk.q_scale,
            blk.o_gate_proj.weight,
            blk.rel_linear.weight, blk.rel_scale,
            blk.sink_proj.weight,
            log_scale,
            blk.H, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, blk.eps, hidden_states.dtype,
        )
        k = _FullDynSingleFusedFn.apply(
            kh, blk.k_input_layernorm,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            doc_start, doc_end,
            blk.KV, blk.hd, blk.qk_clip, blk.eps, False, hidden_states.dtype,
        )
        v = _FullDynSingleFusedFn.apply(
            vh, blk.v_input_layernorm,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            doc_start, doc_end,
            blk.KV, blk.hd, blk.qk_clip, blk.eps, True, hidden_states.dtype,
        )
    return q, k, v, rel_states, sinks, gate_raw


def _block_post_fused(M, blk, attn_out, gate_raw, hidden_states, normed_blocks, messages, meta):
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
    dtype = hidden_states.dtype
    residual, nbr_raw = _AttnPostFusedFn.apply(
        attn_out, gate_raw, blk.o_proj.weight, blk.post_attn_sconv,
        hidden_states, doc_start, doc_end, blk.is_block_boundary, blk.eps,
    )
    if blk.is_block_boundary:
        normed_br = nbr_raw
        mlp_blocks = [*normed_blocks, normed_br]
    else:
        normed_br = None
        mlp_blocks = normed_blocks

    m_in = M._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
    if messages is not None:
        m_in = blk.mlp_msg_gate(m_in, messages[3])

    if getattr(M._MLP_POST, "__module__", "") == _mlp_mod.__name__:
        out_h = _mlp_mod.fused_mlp_sconv_add_res(
            m_in, residual, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, doc_start, doc_end, same1, same2, same3,
            blk.gate_cap, blk.up_cap, blk.eps, dtype,
        )
    else:
        m_f32 = M._MLP_POST(
            m_in, blk.post_attention_layernorm,
            blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
            blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.eps,
        )
        out_h = (residual + m_f32).to(dtype)
    return out_h, normed_br


def patch(M, ckpt_mod=None):
    """Patch `M.Block.forward` (and optional `inkling_ckpt` split-checkpoint hooks) with fused QKVGRS + PostAttn."""
    _attach_doc_meta(M)
    orig_block_fwd = getattr(M.Block.forward, "_sr53_orig_fwd", M.Block.forward)

    def _block_fwd_qkv(self, hidden_states, normed_blocks, messages, meta):
        if not _use_triton(hidden_states):
            return orig_block_fwd(self, hidden_states, normed_blocks, messages, meta)
        doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens = meta
        q, k, v, rel_states, sinks, gate_raw = _block_pre_fused(M, self, hidden_states, normed_blocks, messages, meta)
        if M._HAS_TRITON and q.is_cuda:
            attn_out = M._InklingTritonAttn.apply(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                doc_start, doc_end, self.is_sliding, self.window, self.rel_ext,
            )
        else:
            attn_out = M.inkling_attn_ref(
                q, k, v, rel_states, self.rel_proj.weight, sinks,
                cu_seqlens, self.is_sliding, self.window, self.rel_ext,
            )
        return _block_post_fused(M, self, attn_out, gate_raw, hidden_states, normed_blocks, messages, meta)

    _block_fwd_qkv._sr53_qkv_patched = True
    _block_fwd_qkv._sr53_orig_fwd = orig_block_fwd
    M.Block.forward = _block_fwd_qkv

    if ckpt_mod is not None:
        orig_pre = getattr(ckpt_mod._pre, "_sr53_orig_pre", ckpt_mod._pre)
        orig_post = getattr(ckpt_mod._post, "_sr53_orig_post", ckpt_mod._post)

        def _ckpt_pre_qkv(M_, blk, hidden_states, normed_blocks, messages, meta):
            if not _use_triton(hidden_states):
                return orig_pre(M_, blk, hidden_states, normed_blocks, messages, meta)
            return _block_pre_fused(M_, blk, hidden_states, normed_blocks, messages, meta)

        def _ckpt_post_qkv(M_, blk, attn_out, gate_or_qin, hidden_states, normed_blocks, messages, meta):
            if not _use_triton(hidden_states):
                return orig_post(M_, blk, attn_out, gate_or_qin, hidden_states, normed_blocks, messages, meta)
            return _block_post_fused(M_, blk, attn_out, gate_or_qin, hidden_states, normed_blocks, messages, meta)

        _ckpt_pre_qkv._sr53_qkv_patched = True
        _ckpt_pre_qkv._sr53_orig_pre = orig_pre
        _ckpt_post_qkv._sr53_qkv_patched = True
        _ckpt_post_qkv._sr53_orig_post = orig_post
        ckpt_mod._pre = _ckpt_pre_qkv
        ckpt_mod._post = _ckpt_post_qkv

    return M
