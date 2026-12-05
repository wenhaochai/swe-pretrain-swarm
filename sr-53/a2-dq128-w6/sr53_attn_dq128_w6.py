"""Area A2 Part A (`sr-53`, Wave 6): SM90a Hopper Gluon `op == "dq"` (`head_dim = 128`) kernels.

Exact-same math & precision as `v1_130m` / `sr72_attn_gl2h` / `sr53_attn_dq128` (`v5` `dq_tmap_hp4`), fixing four
hardware bottlenecks diagnosed on H100:
  1. Bijective CTA-to-slot `DPS` indexing + L2-sized slot count (`264` slots at `REL <= 2048` = `33.0 MiB`, `132`
     slots at `REL = 4096` = `33.0 MiB` <= `50 MiB` H100 L2), eliminating the `(pid_m * 4 + pid_h) % 64` modulo bug
     that collided 264 resident CTAs onto only 16 active `DPS` slots (`16.5` CTAs/slot).
  2. Hopper 128-bit vectorized `atom.global.gpu.relaxed.add.v4.f32` (`DPV = 1`) via `[1, 4]` `BlockedLayout`, halving
     L2 atomic packet count per `64B` `DR = 16` row (`2` `.v4.f32` atomics/tile instead of `4` `.v2.f32`).
  3. Early `V[nn]` TMA prefetch (`EV = 1`, `8` WGMMAs ahead instead of `3`) + interior-tile mask skip (`IM = 1`,
     skipping mask ALU on ~88% of sliding tiles).
  4. `ws12_ov` (`_bwd_dq_kernel_ws12_ov`): 12-warp (`4` TMA producer + `2 x 4` consumer warpgroups) `BM_CTA = 32`,
     `HP = 4` warp-specialized kernel sharing `K` & `V` SMEM tiles across two adjacent `BM = 16` M-tiles (`-50%` K+V
     TMA bandwidth while preserving `HP = 4` `4x` `dP` atomic reduction, `168` regs, `0 B` spill, `208.60 KiB` SMEM).
"""
from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)

from sr72_attn_gl import acc_unpaired


def opt_n_slots(rel_ext: int) -> int:
    """Keep `DPS` (`[n_slots, rel_ext, 16]` fp32) <= 33 MiB inside H100's 50 MiB L2 cache (`264` = `2 * 132` SMs)."""
    return 264 if int(rel_ext) <= 2048 else 132


@gluon.jit
def _bwd_dq_kernel_2cta_tmap_w6(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
    EV: gl.constexpr, OV: gl.constexpr, IM: gl.constexpr, DPV: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = (BM + BN) * DR * 2
    gl.static_assert(NW == 4 and RM == 64 and BN == 64 and LAGW == 128 and GQA % HP == 0)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_s0: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    at_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 // (DR // 4), DR // 4], [NW, 1], [1, 0])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = (
        gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
        if HP == 1
        else gl.PaddedSharedLayout.with_identity_for(
            [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
        )
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    m0 = pid_m * BM
    kv_col = kvh * HD

    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    bars_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_k.index(0), count=1)
    mbarrier.init(bars_k.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)
    mbarrier.init(bars_p.index(0), count=1)
    mbarrier.init(bars_p.index(1), count=1)
    if H0_OFF > 0:
        for z in gl.static_range(H0_OFF // DR):
            t_smem.slice(z * DR, DR, dim=1).store(gl.zeros([RM, DR], gl.float32, mma_r))

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = pid_h * HP + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    if IM:
        lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
        hi_m = gl.where(mask_m, offs_m, -1)
        lo_max = gl.max(lo_m, 0)
        hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)
    else:
        lim_m = offs_m - ds_m
        if IS_SLIDING:
            lim_m = gl.minimum(lim_m, WINDOW - 1)
        lim_m = gl.where(mask_m, lim_m, -1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm = m0 + qa % BM
    qh = pid_h * HP + qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :]
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0)
    )
    do_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0)
    )

    ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm = m0 + ra_r % BM
    rh = pid_h * HP + ra_r // BM
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [RM, DR],
        gl.NVMMASharedLayout(32, 16),
        gl.load(R + rm[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc[None, :], mask=(rm < N)[:, None], other=0.0),
    )

    stat_off = offs_m.to(gl.int64) * ssn + head_m
    lse = gl.load(LSE + stat_off, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + stat_off, mask=mask_m, other=0.0)

    dq = gl.zeros([RM, HD], gl.float32, mma_o)
    dr = gl.zeros([RM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    # Bijective raster CTA index -> consecutive resident CTAs hit pairwise-disjoint DPS slots
    slot = (kvh * gl.num_programs(0) + pid0) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    kb = kv_smem.index(0)
    vb = kv_smem.index(1)

    gl.thread_barrier()
    fence_async_shared()
    has_first = lo < hi
    mbarrier.expect(bars_k.index(0), TX_K, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_k.index(0), kb, pred=has_first)
    if EV:
        mbarrier.expect(bars_v.index(0), TX_V, pred=has_first)
        tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), vb, pred=has_first)
    mbarrier.expect(bars_p.index(0), TX_P, pred=has_first)
    tma.async_copy_global_to_shared(
        desc_pb0, [REL - 1 - m0 + lo - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_first
    )
    tma.async_copy_global_to_shared(
        desc_pb1, [REL - 1 - m0 + lo, 0], bars_p.index(0), pw1_smem.index(0), pred=has_first
    )

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        nbuf = 1 - buf
        nn = n0 + BN
        has_next = nn < hi

        if not EV:
            mbarrier.expect(bars_v.index(buf), TX_V)
            tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bars_v.index(buf), vb)
        mbarrier.expect(bars_p.index(nbuf), TX_P, pred=has_next)
        tma.async_copy_global_to_shared(
            desc_pb0, [REL - 1 - m0 + nn - BM, 0], bars_p.index(nbuf), pw0_smem.index(nbuf), pred=has_next
        )
        tma.async_copy_global_to_shared(
            desc_pb1, [REL - 1 - m0 + nn, 0], bars_p.index(nbuf), pw1_smem.index(nbuf), pred=has_next
        )

        mbarrier.wait(bars_p.index(buf), phase=phase)
        pwb0 = pw0_smem.index(buf)
        pwb1 = pw1_smem.index(buf)

        if ALL_BAND:
            if HP > 1:
                th0_tok = warpgroup_mma(
                    r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True
                )
                th1_tok = warpgroup_mma(
                    r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
                )
                tb0 = (
                    (H0_OFF - BN)
                    + gl.arange(0, BM, layout=col_s0)[None, :]
                    + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
                )
                th0 = warpgroup_mma_wait(1, deps=[th0_tok])
                t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))
                mbarrier.wait(bars_k.index(buf), phase=phase)
                qk_tok = warpgroup_mma(
                    q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
                )
                tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
                th1 = warpgroup_mma_wait(1, deps=[th1_tok])
                t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
                gl.thread_barrier()
            else:
                th0 = warpgroup_mma(
                    r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False
                )
                tb0 = (
                    (H0_OFF - BN)
                    + gl.arange(0, BM, layout=col_s0)[None, :]
                    + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
                )
                t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))
                th1_tok = warpgroup_mma(
                    r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
                )
                mbarrier.wait(bars_k.index(buf), phase=phase)
                qk_tok = warpgroup_mma(
                    q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
                )
                tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
                th1 = warpgroup_mma_wait(1, deps=[th1_tok])
                t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
                gl.thread_barrier()

            if not IM:
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                dist = offs_m[:, None] - offs_n[None, :]
                valid = (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(0, deps=[qk_tok])
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                th0 = warpgroup_mma(
                    r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False
                )
                tb0 = (
                    (H0_OFF - BN)
                    + gl.arange(0, BM, layout=col_s0)[None, :]
                    + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
                )
                t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))
                th1 = warpgroup_mma(
                    r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False
                )
                tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
                t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
                gl.thread_barrier()

            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(
                q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            if not IM:
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                dist = offs_m[:, None] - offs_n[None, :]
                valid = (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

        if IM:
            if (n0 < lo_max) | (n0 > hi_lim):
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
            qk = qk - lse[:, None]
        else:
            qk = gl.where(valid, qk, -float("inf")) - lse[:, None]

        mbarrier.wait(bars_v.index(buf), phase=phase)
        dp_tok = warpgroup_mma(
            do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])
        if EV:
            gl.thread_barrier()
            mbarrier.expect(bars_v.index(nbuf), TX_V, pred=has_next)
            tma.async_copy_global_to_shared(desc_v, [nn, kv_col], bars_v.index(nbuf), vb, pred=has_next)

        ds = p * (dp - delta[:, None])
        ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)

        if ALL_BAND:
            if HP > 1:
                if not EV:
                    gl.thread_barrier()
                dq_tok = warpgroup_mma(ds_bf16, kb, dq, is_async=True)
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                gl.thread_barrier()
                dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            else:
                if not EV:
                    gl.thread_barrier()
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()

            if OV and HP > 1:
                a_dr0 = t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16)
                dr0_tok = warpgroup_mma(a_dr0, pwb0, dr, is_async=True)
                gl.thread_barrier()
                mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
                tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)

                a_dr1 = t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16)
                dr, _ = warpgroup_mma_wait(0, deps=[dr0_tok, a_dr0])
                dr1_tok = warpgroup_mma(a_dr1, pwb1, dr, is_async=True)

                tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
                a_dph0 = tt.slice(0, BN, dim=0).load(a_r).to(gl.bfloat16)
                dph0_tok = warpgroup_mma(
                    a_dph0, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True
                )
                dr, _ = warpgroup_mma_wait(1, deps=[dr1_tok, a_dr1])

                a_dph1 = tt.slice(BN, BN, dim=0).load(a_r).to(gl.bfloat16)
                dph1_tok = warpgroup_mma(
                    a_dph1, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True
                )
                dph0, _ = warpgroup_mma_wait(1, deps=[dph0_tok, a_dph0])

                if DPV:
                    lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                    cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                    gl.atomic_add(
                        dps_base + lag_v[:, None] * DR + cv[None, :],
                        gl.convert_layout(dph0 + carry, at_l),
                        mask=((lag_v >= 0) & (lag_v < REL))[:, None],
                        sem="relaxed",
                    )
                else:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(
                        dps_base + lag_c[:, None] * DR + cc[None, :],
                        dph0 + carry,
                        mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                        sem="relaxed",
                    )
                carry, _ = warpgroup_mma_wait(0, deps=[dph1_tok, a_dph1])
            else:
                mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
                tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)
                dr = warpgroup_mma(t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16), pwb0, dr)
                dr = warpgroup_mma(t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16), pwb1, dr)
                tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
                dph0 = warpgroup_mma(
                    tt.slice(0, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if DPV:
                    lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                    cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                    gl.atomic_add(
                        dps_base + lag_v[:, None] * DR + cv[None, :],
                        gl.convert_layout(dph0 + carry, at_l),
                        mask=((lag_v >= 0) & (lag_v < REL))[:, None],
                        sem="relaxed",
                    )
                else:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(
                        dps_base + lag_c[:, None] * DR + cc[None, :],
                        dph0 + carry,
                        mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                        sem="relaxed",
                    )
                carry = warpgroup_mma(
                    tt.slice(BN, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
            if not EV:
                gl.thread_barrier()
        else:
            if n0 + BN > m0 - REL + 1:
                if not EV:
                    gl.thread_barrier()
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()
                mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
                tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)

                dr = warpgroup_mma(t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16), pwb0, dr)
                dr = warpgroup_mma(t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16), pwb1, dr)

                tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
                dph0 = warpgroup_mma(
                    tt.slice(0, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if DPV:
                    lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                    cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                    gl.atomic_add(
                        dps_base + lag_v[:, None] * DR + cv[None, :],
                        gl.convert_layout(dph0 + carry, at_l),
                        mask=((lag_v >= 0) & (lag_v < REL))[:, None],
                        sem="relaxed",
                    )
                else:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(
                        dps_base + lag_c[:, None] * DR + cc[None, :],
                        dph0 + carry,
                        mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                        sem="relaxed",
                    )
                carry = warpgroup_mma(
                    tt.slice(BN, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if not EV:
                    gl.thread_barrier()
            else:
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()
                mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
                tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

    if hi > lo:
        if DPV:
            lag_vf = m0 - (hi - 1) // BN * BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
            cvf = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
            gl.atomic_add(
                dps_base + lag_vf[:, None] * DR + cvf[None, :],
                gl.convert_layout(carry, at_l),
                mask=((lag_vf >= 0) & (lag_vf < REL))[:, None],
                sem="relaxed",
            )
        else:
            lag_c = m0 - (hi - 1) // BN * BN - cj
            gl.atomic_add(
                dps_base + lag_c[:, None] * DR + cc[None, :],
                carry,
                mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                sem="relaxed",
            )

    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    oh = pid_h * HP + oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(
        DQ + om[:, None].to(gl.int64) * sqn + oh[:, None] * sqh + od[None, :],
        (dq * sm_scale).to(gl.bfloat16),
        mask=(om < N)[:, None],
    )
    ra2 = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_r))
    rm2 = m0 + ra2 % BM
    rh2 = pid_h * HP + ra2 // BM
    gl.store(
        DR_OUT + rm2[:, None].to(gl.int64) * srn + rh2[:, None] * srh + cc[None, :],
        dr.to(gl.bfloat16),
        mask=(rm2 < N)[:, None],
    )


@gluon.jit
def _ws12_dq_prod(
    desc_k, desc_v, desc_pb0, desc_pb1,
    k_smem, v_smem, pw0_0, pw1_0, pw0_1, pw1_1,
    full_k, empty_k, full_v, empty_v,
    full_p0, empty_p0, full_p1, empty_p1,
    lo, hi, m0_cta, kv_col,
    HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
):
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = (BM + BN) * DR * 2
    m0_1 = m0_cta + BM

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        ep = phase ^ 1

        mbarrier.wait(empty_p0.index(buf), phase=ep)
        mbarrier.expect(full_p0.index(buf), TX_P)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0_cta + n0 - BM, 0], full_p0.index(buf), pw0_0.index(buf))
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0_cta + n0, 0], full_p0.index(buf), pw1_0.index(buf))

        mbarrier.wait(empty_k.index(buf), phase=ep)
        mbarrier.expect(full_k.index(buf), TX_K)
        tma.async_copy_global_to_shared(desc_k, [n0, kv_col], full_k.index(buf), k_smem.index(buf))

        mbarrier.wait(empty_p1.index(buf), phase=ep)
        mbarrier.expect(full_p1.index(buf), TX_P)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0_1 + n0 - BM, 0], full_p1.index(buf), pw0_1.index(buf))
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0_1 + n0, 0], full_p1.index(buf), pw1_1.index(buf))

        mbarrier.wait(empty_v.index(buf), phase=ep)
        mbarrier.expect(full_v.index(buf), TX_V)
        tma.async_copy_global_to_shared(desc_v, [n0, kv_col], full_v.index(buf), v_smem.index(buf))

    # Drain final min(2, n_steps) consumer empty arrivals BEFORE exiting warp_specialize so mbarrier.invalidate
    # in the parent producer partition can never race with live TMA transfers or consumer wait/arrive.
    n_steps = gl.cdiv(hi - lo, BN)
    if n_steps >= 2:
        s0 = n_steps - 2
        b0 = s0 & 1
        ph0 = (s0 >> 1) & 1
        mbarrier.wait(empty_p0.index(b0), phase=ph0)
        mbarrier.wait(empty_p1.index(b0), phase=ph0)
        mbarrier.wait(empty_k.index(b0), phase=ph0)
        mbarrier.wait(empty_v.index(b0), phase=ph0)
    if n_steps >= 1:
        s1 = n_steps - 1
        b1 = s1 & 1
        ph1 = (s1 >> 1) & 1
        mbarrier.wait(empty_p0.index(b1), phase=ph1)
        mbarrier.wait(empty_p1.index(b1), phase=ph1)
        mbarrier.wait(empty_k.index(b1), phase=ph1)
        mbarrier.wait(empty_v.index(b1), phase=ph1)


@gluon.jit
def _ws12_dq_cons_ov(
    Q, R, DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
    q_smem, do_smem, r_smem, k_smem, v_smem, pw0_smem, pw1_smem, t_smem,
    full_k, empty_k, full_v, empty_v, full_p, empty_p,
    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    WG_ID: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr, DPV: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    G_PACK: gl.constexpr = GQA // HP
    H0_OFF: gl.constexpr = BN - BM
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_s0: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    at_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 // (DR // 4), DR // 4], [NW, 1], [1, 0])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m_cta = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    n_h_tot = gl.num_programs(1) * GQA
    pid_m = pid_m_cta * 2 + WG_ID
    m0 = pid_m * BM

    if H0_OFF > 0:
        for z in gl.static_range(H0_OFF // DR):
            t_smem.slice(z * DR, DR, dim=1).store(gl.zeros([RM, DR], gl.float32, mma_r))

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = pid_h * HP + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm = m0 + qa % BM
    qh = pid_h * HP + qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :]
    q_smem.store(gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0))
    do_smem.store(gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0))

    ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm = m0 + ra_r % BM
    rh = pid_h * HP + ra_r // BM
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_smem.store(
        gl.load(R + rm[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc[None, :], mask=(rm < N)[:, None], other=0.0)
    )

    stat_off = offs_m.to(gl.int64) * ssn + head_m
    lse = gl.load(LSE + stat_off, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + stat_off, mask=mask_m, other=0.0)

    dq = gl.zeros([RM, HD], gl.float32, mma_o)
    dr = gl.zeros([RM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    cta_idx = kvh * gl.num_programs(0) + pid0
    slot = (cta_idx * 2 + WG_ID) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))

    gl.thread_barrier()
    fence_async_shared()

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        pwb0 = pw0_smem.index(buf)
        pwb1 = pw1_smem.index(buf)
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)

        mbarrier.wait(full_p.index(buf), phase=phase)

        if ALL_BAND:
            th0_tok = warpgroup_mma(
                r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True
            )
            th1_tok = warpgroup_mma(
                r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            tb0 = (
                (H0_OFF - BN)
                + gl.arange(0, BM, layout=col_s0)[None, :]
                + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
            )
            th0 = warpgroup_mma_wait(1, deps=[th0_tok])
            t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))

            mbarrier.wait(full_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(
                q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
            th1 = warpgroup_mma_wait(1, deps=[th1_tok])
            t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
            gl.thread_barrier()

            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(0, deps=[qk_tok])
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk * sm_scale + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if band:
                th0 = warpgroup_mma(
                    r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False
                )
                tb0 = (
                    (H0_OFF - BN)
                    + gl.arange(0, BM, layout=col_s0)[None, :]
                    + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
                )
                t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))
                th1 = warpgroup_mma(
                    r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False
                )
                tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
                t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
                gl.thread_barrier()

            mbarrier.wait(full_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(
                q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

        qk = gl.where(valid, qk, -float("inf")) - lse[:, None]

        mbarrier.wait(full_v.index(buf), phase=phase)
        dp_tok = warpgroup_mma(
            do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])
        gl.thread_barrier()
        mbarrier.arrive(empty_v.index(buf), count=1)

        ds = p * (dp - delta[:, None])
        ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)

        if ALL_BAND:
            gl.thread_barrier()
            dq_tok = warpgroup_mma(ds_bf16, kb, dq, is_async=True)
            view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
            gl.thread_barrier()
            dq, _u0 = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            gl.thread_barrier()
            mbarrier.arrive(empty_k.index(buf), count=1)

            a_dr0 = t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16)
            dr0_tok = warpgroup_mma(a_dr0, pwb0, dr, is_async=True)
            dr, _u1 = warpgroup_mma_wait(0, deps=[dr0_tok, a_dr0])
            a_dr1 = t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16)
            dr1_tok = warpgroup_mma(a_dr1, pwb1, dr, is_async=True)
            dr, _u2 = warpgroup_mma_wait(0, deps=[dr1_tok, a_dr1])
            gl.thread_barrier()
            mbarrier.arrive(empty_p.index(buf), count=1)

            tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
            a_dph0 = tt.slice(0, BN, dim=0).load(a_r).to(gl.bfloat16)
            dph0_tok = warpgroup_mma(
                a_dph0, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True
            )
            dph0, _u3 = warpgroup_mma_wait(0, deps=[dph0_tok, a_dph0])

            a_dph1 = tt.slice(BN, BN, dim=0).load(a_r).to(gl.bfloat16)
            dph1_tok = warpgroup_mma(
                a_dph1, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True
            )
            if DPV:
                lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                gl.atomic_add(
                    dps_base + lag_v[:, None] * DR + cv[None, :],
                    gl.convert_layout(dph0 + carry, at_l),
                    mask=((m0 < N) & (lag_v >= 0) & (lag_v < REL))[:, None],
                    sem="relaxed",
                )
            else:
                lag_c = m0 - n0 + BN - cj
                gl.atomic_add(
                    dps_base + lag_c[:, None] * DR + cc[None, :],
                    dph0 + carry,
                    mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                    sem="relaxed",
                )
            carry, _u4 = warpgroup_mma_wait(0, deps=[dph1_tok, a_dph1])
        else:
            if n0 + BN > m0 - REL + 1:
                gl.thread_barrier()
                dq_tok = warpgroup_mma(ds_bf16, kb, dq, is_async=True)
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                gl.thread_barrier()
                dq, _u5 = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
                gl.thread_barrier()
                mbarrier.arrive(empty_k.index(buf), count=1)

                a_dr0 = t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16)
                dr0_tok = warpgroup_mma(a_dr0, pwb0, dr, is_async=True)
                dr, _u6 = warpgroup_mma_wait(0, deps=[dr0_tok, a_dr0])
                a_dr1 = t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16)
                dr1_tok = warpgroup_mma(a_dr1, pwb1, dr, is_async=True)
                dr, _u7 = warpgroup_mma_wait(0, deps=[dr1_tok, a_dr1])
                gl.thread_barrier()
                mbarrier.arrive(empty_p.index(buf), count=1)

                tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
                a_dph0 = tt.slice(0, BN, dim=0).load(a_r).to(gl.bfloat16)
                dph0_tok = warpgroup_mma(
                    a_dph0, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True
                )
                dph0, _u8 = warpgroup_mma_wait(0, deps=[dph0_tok, a_dph0])
                if DPV:
                    lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                    cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                    gl.atomic_add(
                        dps_base + lag_v[:, None] * DR + cv[None, :],
                        gl.convert_layout(dph0 + carry, at_l),
                        mask=((m0 < N) & (lag_v >= 0) & (lag_v < REL))[:, None],
                        sem="relaxed",
                    )
                else:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(
                        dps_base + lag_c[:, None] * DR + cc[None, :],
                        dph0 + carry,
                        mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                        sem="relaxed",
                    )
                a_dph1 = tt.slice(BN, BN, dim=0).load(a_r).to(gl.bfloat16)
                dph1_tok = warpgroup_mma(
                    a_dph1, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True
                )
                carry, _u9 = warpgroup_mma_wait(0, deps=[dph1_tok, a_dph1])
            else:
                dq_tok = warpgroup_mma(ds_bf16, kb, dq, is_async=True)
                dq, _u10 = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
                gl.thread_barrier()
                mbarrier.arrive(empty_k.index(buf), count=1)
                mbarrier.arrive(empty_p.index(buf), count=1)

    if hi > lo:
        if DPV:
            lag_vf = m0 - (hi - 1) // BN * BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
            cvf = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
            gl.atomic_add(
                dps_base + lag_vf[:, None] * DR + cvf[None, :],
                gl.convert_layout(carry, at_l),
                mask=((m0 < N) & (lag_vf >= 0) & (lag_vf < REL))[:, None],
                sem="relaxed",
            )
        else:
            lag_f = m0 - (hi - 1) // BN * BN - cj
            gl.atomic_add(
                dps_base + lag_f[:, None] * DR + cc[None, :],
                carry,
                mask=((m0 < N) & (lag_f >= 0) & (lag_f < REL))[:, None],
                sem="relaxed",
            )

    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    oh = pid_h * HP + oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(
        DQ + om[:, None].to(gl.int64) * (n_h_tot * HD) + oh[:, None] * HD + od[None, :],
        (dq * sm_scale).to(gl.bfloat16),
        mask=(om < N)[:, None],
    )

    dra = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_r))
    drm = m0 + dra % BM
    drh = pid_h * HP + dra // BM
    drc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    gl.store(
        DR_OUT + drm[:, None].to(gl.int64) * (n_h_tot * DR) + drh[:, None] * DR + drc[None, :],
        dr.to(gl.bfloat16),
        mask=(drm < N)[:, None],
    )


@gluon.jit
def _bwd_dq_kernel_ws12_ov(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr, DPV: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    BM_CTA: gl.constexpr = 2 * BM
    G_PACK: gl.constexpr = GQA // HP
    gl.static_assert(NW == 4 and HP == 4 and BM == 16 and BN == 64 and LAGW == 128 and GQA % HP == 0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m_cta = pid0 // G_PACK
    m0_cta = pid_m_cta * BM_CTA
    kv_col = kvh * HD
    n_bm = gl.cdiv(N, BM)
    pid_m0 = 2 * pid_m_cta
    lo0 = gl.load(KVLO + pid_m0, mask=pid_m0 < n_bm, other=0)
    lo1 = gl.load(KVLO + pid_m0 + 1, mask=(pid_m0 + 1) < n_bm, other=lo0)
    lo = gl.minimum(lo0, lo1)
    hi = gl.minimum(N, m0_cta + BM_CTA)

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, RM, DR], gl.NVMMASharedLayout(32, 16))
    pw0_0 = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw0_1 = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw1_0 = gl.allocate_shared_memory(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
    pw1_1 = gl.allocate_shared_memory(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    full_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    empty_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    full_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    empty_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    full_p0 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    empty_p0 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    full_p1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    empty_p1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    for b in gl.static_range(2):
        mbarrier.init(full_k.index(b), count=1)
        mbarrier.init(empty_k.index(b), count=2)
        mbarrier.init(full_v.index(b), count=1)
        mbarrier.init(empty_v.index(b), count=2)
        mbarrier.init(full_p0.index(b), count=1)
        mbarrier.init(empty_p0.index(b), count=1)
        mbarrier.init(full_p1.index(b), count=1)
        mbarrier.init(empty_p1.index(b), count=1)

    fence_async_shared()
    gl.thread_barrier()

    gl.warp_specialize(
        [
            (
                _ws12_dq_prod,
                (
                    desc_k, desc_v, desc_pb0, desc_pb1,
                    k_smem, v_smem, pw0_0, pw1_0, pw0_1, pw1_1,
                    full_k, empty_k, full_v, empty_v,
                    full_p0, empty_p0, full_p1, empty_p1,
                    lo, hi, m0_cta, kv_col,
                    HD, DR, REL, BM, BN,
                ),
            ),
            (
                _ws12_dq_cons_ov,
                (
                    Q, R, DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
                    q_smem.index(0), do_smem.index(0), r_smem.index(0), k_smem, v_smem,
                    pw0_0, pw1_0, t0_smem,
                    full_k, empty_k, full_v, empty_v, full_p0, empty_p0,
                    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
                    0, GQA, HD, DR, REL, WINDOW, IS_SLIDING, BM, BN, LAGW, HP, NW, DPV,
                ),
            ),
            (
                _ws12_dq_cons_ov,
                (
                    Q, R, DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
                    q_smem.index(1), do_smem.index(1), r_smem.index(1), k_smem, v_smem,
                    pw0_1, pw1_1, t1_smem,
                    full_k, empty_k, full_v, empty_v, full_p1, empty_p1,
                    lo, hi, sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
                    1, GQA, HD, DR, REL, WINDOW, IS_SLIDING, BM, BN, LAGW, HP, NW, DPV,
                ),
            ),
        ],
        [4, 4],
        [240, 240],
    )

    gl.thread_barrier()
    for b in gl.static_range(2):
        mbarrier.invalidate(full_k.index(b))
        mbarrier.invalidate(empty_k.index(b))
        mbarrier.invalidate(full_v.index(b))
        mbarrier.invalidate(empty_v.index(b))
        mbarrier.invalidate(full_p0.index(b))
        mbarrier.invalidate(empty_p0.index(b))
        mbarrier.invalidate(full_p1.index(b))
        mbarrier.invalidate(empty_p1.index(b))


@gluon.jit
def _qshfl_split_64_to_8s(x, RM: gl.constexpr):
    h03, h47 = x.reshape([RM, 2, 32]).permute([0, 2, 1]).split()
    h01, h23 = h03.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
    h45, h67 = h47.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
    h0, h1 = h01.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    h2, h3 = h23.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    h4, h5 = h45.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    h6, h7 = h67.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
    return h0, h1, h2, h3, h4, h5, h6, h7


@gluon.jit
def _qshfl_join_8s_to_64(b0, b1, b2, b3, b4, b5, b6, b7, RM: gl.constexpr, mma_s: gl.constexpr):
    L8: gl.constexpr = b0.type.layout
    j01 = gl.join(b0, gl.convert_layout(b1, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j23 = gl.join(gl.convert_layout(b2, L8, assert_trivial=True), gl.convert_layout(b3, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j45 = gl.join(gl.convert_layout(b4, L8, assert_trivial=True), gl.convert_layout(b5, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j67 = gl.join(gl.convert_layout(b6, L8, assert_trivial=True), gl.convert_layout(b7, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    L16: gl.constexpr = j01.type.layout
    j03 = gl.join(j01, gl.convert_layout(j23, L16, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 32])
    j47 = gl.join(gl.convert_layout(j45, L16, assert_trivial=True), gl.convert_layout(j67, L16, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 32])
    L32: gl.constexpr = j03.type.layout
    return gl.convert_layout(
        gl.join(j03, gl.convert_layout(j47, L32, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 64]),
        mma_s,
        assert_trivial=True,
    )


@gluon.jit
def _qshfl_bias_clean(thi_in, tlo, RM: gl.constexpr, BM: gl.constexpr, mma_s: gl.constexpr):
    """Zero-SMEM, zero-hoisted-register warp-quad `shfl.sync` Toeplitz bias directly on SM90 WGMMA `mma_s`."""
    thi = gl.convert_layout(thi_in, mma_s, assert_trivial=True)
    h0, h1, h2, h3, h4, h5, h6, h7 = _qshfl_split_64_to_8s(thi, RM)
    if BM == 16:
        l0, l1 = tlo.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
        s1 = _qshfl_join_8s_to_64(l1, h0, h1, h2, h3, h4, h5, h6, RM, mma_s)
        s2 = _qshfl_join_8s_to_64(l0, l1, h0, h1, h2, h3, h4, h5, RM, mma_s)
        return gl.inline_asm_elementwise(
            asm="""
            {
                .reg .u32 %tw, %qb, %qid, %ln, %cb, %sh0, %sh1, %se, %so;
                .reg .b32 %m0, %m1, %m2, %m3, %a0, %a1, %a2, %a3;
                .reg .pred %po, %k0, %k1;
                mov.u32 %tw, %laneid;
                and.b32 %qb, %tw, 28;
                bfe.u32 %qid, %tw, 2, 3;
                and.b32 %ln, %tw, 3;
                shl.b32 %cb, %ln, 1;
                add.u32 %cb, %cb, %qid;
                setp.lt.u32 %k0, %cb, 8;
                setp.lt.u32 %k1, %cb, 7;
                selp.b32 %m0, $4, $8, %k0;
                selp.b32 %m1, $5, $9, %k1;
                selp.b32 %m2, $10, $14, %k0;
                selp.b32 %m3, $11, $15, %k1;
                and.b32 %sh0, %qid, 1;
                setp.ne.u32 %po, %sh0, 0;
                add.u32 %sh1, %qid, 1;
                shr.u32 %sh1, %sh1, 1;
                shr.u32 %sh0, %qid, 1;
                sub.u32 %se, %ln, %sh1;
                and.b32 %se, %se, 3;
                or.b32 %se, %qb, %se;
                sub.u32 %so, %ln, %sh0;
                and.b32 %so, %so, 3;
                or.b32 %so, %qb, %so;
                selp.b32 %a0, %m1, %m0, %po;
                selp.b32 %a1, %m0, %m1, %po;
                selp.b32 %a2, %m3, %m2, %po;
                selp.b32 %a3, %m2, %m3, %po;
                shfl.sync.idx.b32 $0, %a0, %se, 0x1f, 0xffffffff;
                shfl.sync.idx.b32 $1, %a1, %so, 0x1f, 0xffffffff;
                shfl.sync.idx.b32 $2, %a2, %se, 0x1f, 0xffffffff;
                shfl.sync.idx.b32 $3, %a3, %so, 0x1f, 0xffffffff;
            }
            """,
            constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r",
            args=[thi, s1, s2],
            dtype=gl.float32,
            is_pure=True,
            pack=4,
        )
    else:
        l01, l23 = tlo.reshape([RM, 2, 16]).permute([0, 2, 1]).split()
        l0, l1 = l01.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
        l2, l3 = l23.reshape([RM, 2, 8]).permute([0, 2, 1]).split()
        s1 = _qshfl_join_8s_to_64(l3, h0, h1, h2, h3, h4, h5, h6, RM, mma_s)
        s2 = _qshfl_join_8s_to_64(l2, l3, h0, h1, h2, h3, h4, h5, RM, mma_s)
        s3 = _qshfl_join_8s_to_64(l1, l2, l3, h0, h1, h2, h3, h4, RM, mma_s)
        s4 = _qshfl_join_8s_to_64(l0, l1, l2, l3, h0, h1, h2, h3, RM, mma_s)
        return gl.inline_asm_elementwise(
            asm="""
            {
                .reg .u32 %tx, %wo, %tw, %qb, %qid, %ln, %cb, %sh0, %sh1, %se, %so;
                .reg .b32 %c00, %c01, %c10, %c11, %c12, %c13, %c22, %c23;
                .reg .b32 %m0, %m1, %m2, %m3, %a0, %a1, %a2, %a3;
                .reg .pred %pw, %po, %k0, %k1;
                mov.u32 %tx, %tid.x;
                bfe.u32 %wo, %tx, 5, 1;
                setp.ne.u32 %pw, %wo, 0;
                mov.u32 %tw, %laneid;
                and.b32 %qb, %tw, 28;
                bfe.u32 %qid, %tw, 2, 3;
                and.b32 %ln, %tw, 3;
                shl.b32 %cb, %ln, 1;
                add.u32 %cb, %cb, %qid;
                setp.lt.u32 %k0, %cb, 8;
                setp.lt.u32 %k1, %cb, 7;
                selp.b32 %c00, $12, $4, %pw;
                selp.b32 %c01, $13, $5, %pw;
                selp.b32 %c10, $16, $8, %pw;
                selp.b32 %c11, $17, $9, %pw;
                selp.b32 %c12, $18, $10, %pw;
                selp.b32 %c13, $19, $11, %pw;
                selp.b32 %c22, $22, $14, %pw;
                selp.b32 %c23, $23, $15, %pw;
                selp.b32 %m0, %c00, %c10, %k0;
                selp.b32 %m1, %c01, %c11, %k1;
                selp.b32 %m2, %c12, %c22, %k0;
                selp.b32 %m3, %c13, %c23, %k1;
                and.b32 %sh0, %qid, 1;
                setp.ne.u32 %po, %sh0, 0;
                add.u32 %sh1, %qid, 1;
                shr.u32 %sh1, %sh1, 1;
                shr.u32 %sh0, %qid, 1;
                sub.u32 %se, %ln, %sh1;
                and.b32 %se, %se, 3;
                or.b32 %se, %qb, %se;
                sub.u32 %so, %ln, %sh0;
                and.b32 %so, %so, 3;
                or.b32 %so, %qb, %so;
                selp.b32 %a0, %m1, %m0, %po;
                selp.b32 %a1, %m0, %m1, %po;
                selp.b32 %a2, %m3, %m2, %po;
                selp.b32 %a3, %m2, %m3, %po;
                shfl.sync.idx.b32 $0, %a0, %se, 0x1f, 0xffffffff;
                shfl.sync.idx.b32 $1, %a1, %so, 0x1f, 0xffffffff;
                shfl.sync.idx.b32 $2, %a2, %se, 0x1f, 0xffffffff;
                shfl.sync.idx.b32 $3, %a3, %so, 0x1f, 0xffffffff;
            }
            """,
            constraints="=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r,r",
            args=[thi, s1, s2, s3, s4],
            dtype=gl.float32,
            is_pure=True,
            pack=4,
        )


@gluon.jit
def _bwd_dq_kernel_qshfl_k2v1(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
    DPV: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = (BM + BN) * DR * 2
    gl.static_assert(NW == 4 and RM == 64 and BN == 64 and LAGW == 128 and GQA % HP == 0 and (HP == 2 or HP == 4))

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_s0: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    at_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 // (DR // 4), DR // 4], [NW, 1], [1, 0])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    m0 = pid_m * BM
    kv_col = kvh * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
    d_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [RM, LAGW],
        st_l,
        gl.zeros([RM, LAGW], gl.bfloat16, gl.BlockedLayout([1, 2], [1, 32], [NW, 1], [1, 0])),
    )

    bars_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_k.index(0), count=1)
    mbarrier.init(bars_k.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)
    mbarrier.init(bars_p.index(0), count=1)
    mbarrier.init(bars_p.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = pid_h * HP + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm = m0 + qa % BM
    qh = pid_h * HP + qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :]
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0)
    )
    do_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0)
    )

    ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm = m0 + ra_r % BM
    rh = pid_h * HP + ra_r // BM
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_smem = gl.allocate_shared_memory(
        gl.bfloat16,
        [RM, DR],
        gl.NVMMASharedLayout(32, 16),
        gl.load(R + rm[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc[None, :], mask=(rm < N)[:, None], other=0.0),
    )

    stat_off = offs_m.to(gl.int64) * ssn + head_m
    lse = gl.load(LSE + stat_off, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + stat_off, mask=mask_m, other=0.0)

    dq = gl.zeros([RM, HD], gl.float32, mma_o)
    dr = gl.zeros([RM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    slot = (kvh * gl.num_programs(0) + pid0) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    gl.thread_barrier()
    fence_async_shared()
    has_first = lo < hi
    has_second = (lo + BN) < hi
    mbarrier.expect(bars_k.index(0), TX_K, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_k.index(0), k_smem.index(0), pred=has_first)
    mbarrier.expect(bars_k.index(1), TX_K, pred=has_second)
    tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_k.index(1), k_smem.index(1), pred=has_second)
    mbarrier.expect(bars_v.index(0), TX_V, pred=has_first)
    tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem, pred=has_first)
    mbarrier.expect(bars_p.index(0), TX_P, pred=has_first)
    tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + lo - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_first)
    tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo, 0], bars_p.index(0), pw1_smem.index(0), pred=has_first)

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        nbuf = 1 - buf
        nn = n0 + BN
        has_next = nn < hi

        mbarrier.expect(bars_p.index(nbuf), TX_P, pred=has_next)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + nn - BM, 0], bars_p.index(nbuf), pw0_smem.index(nbuf), pred=has_next)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + nn, 0], bars_p.index(nbuf), pw1_smem.index(nbuf), pred=has_next)

        mbarrier.wait(bars_p.index(buf), phase=phase)
        pwb0 = pw0_smem.index(buf)
        pwb1 = pw1_smem.index(buf)
        kb_cur = k_smem.index(buf)

        if ALL_BAND:
            th0_tok = warpgroup_mma(
                r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True
            )
            th1_tok = warpgroup_mma(
                r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(
                q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            th0 = warpgroup_mma_wait(2, deps=[th0_tok])
            th1 = warpgroup_mma_wait(1, deps=[th1_tok])
            bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale + bias
        else:
            mbarrier.wait(bars_k.index(buf), phase=phase)
            if n0 + BN > m0 - REL + 1:
                th0 = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False)
                th1 = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
                bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
                qk = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False) * sm_scale + bias
            else:
                qk = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False) * sm_scale

        if (n0 < lo_max) | (n0 > hi_lim):
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
        qk = qk - lse[:, None]

        mbarrier.wait(bars_v.index(buf), phase=phase)
        dp_tok = warpgroup_mma(
            do_smem, v_smem.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])

        gl.thread_barrier()
        mbarrier.expect(bars_v.index(nbuf), TX_V, pred=has_next)
        tma.async_copy_global_to_shared(desc_v, [nn, kv_col], bars_v.index(nbuf), v_smem, pred=has_next)

        ds = p * (dp - delta[:, None])
        dsh = ds.to(gl.bfloat16)
        ds_bf16 = gl.convert_layout(dsh, a_o)

        n2 = n0 + 2 * BN
        has_2 = n2 < hi

        if ALL_BAND:
            dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
            view2 = d_smem._reinterpret(gl.bfloat16, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view2.store(gl.convert_layout(dsh, acc_unpaired(RM, BN, NW), assert_trivial=True))
            dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            gl.thread_barrier()

            mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)

            dr = warpgroup_mma(d_smem.slice(H0_OFF, BM, dim=1).load(a_r), pwb0, dr)
            dr = warpgroup_mma(d_smem.slice(BN, BN, dim=1).load(a_r), pwb1, dr)
            tt = d_smem._reinterpret(gl.bfloat16, [LAGW, RM], tt_l)
            dph0 = warpgroup_mma(tt.slice(0, BN, dim=0).load(a_r), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
            if DPV:
                lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                gl.atomic_add(
                    dps_base + lag_v[:, None] * DR + cv[None, :],
                    gl.convert_layout(dph0 + carry, at_l),
                    mask=((m0 < N) & (lag_v >= 0) & (lag_v < REL))[:, None],
                    sem="relaxed",
                )
            else:
                lag_c = m0 - n0 + BN - cj
                gl.atomic_add(
                    dps_base + lag_c[:, None] * DR + cc[None, :],
                    dph0 + carry,
                    mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                    sem="relaxed",
                )
            carry = warpgroup_mma(tt.slice(BN, BN, dim=0).load(a_r), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
            gl.thread_barrier()
        else:
            if n0 + BN > m0 - REL + 1:
                dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
                view2 = d_smem._reinterpret(gl.bfloat16, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(dsh, acc_unpaired(RM, BN, NW), assert_trivial=True))
                dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
                gl.thread_barrier()

                mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)

                dr = warpgroup_mma(d_smem.slice(H0_OFF, BM, dim=1).load(a_r), pwb0, dr)
                dr = warpgroup_mma(d_smem.slice(BN, BN, dim=1).load(a_r), pwb1, dr)
                tt = d_smem._reinterpret(gl.bfloat16, [LAGW, RM], tt_l)
                dph0 = warpgroup_mma(tt.slice(0, BN, dim=0).load(a_r), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                if DPV:
                    lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                    cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                    gl.atomic_add(
                        dps_base + lag_v[:, None] * DR + cv[None, :],
                        gl.convert_layout(dph0 + carry, at_l),
                        mask=((m0 < N) & (lag_v >= 0) & (lag_v < REL))[:, None],
                        sem="relaxed",
                    )
                else:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(
                        dps_base + lag_c[:, None] * DR + cc[None, :],
                        dph0 + carry,
                        mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                        sem="relaxed",
                    )
                carry = warpgroup_mma(tt.slice(BN, BN, dim=0).load(a_r), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                gl.thread_barrier()
            else:
                dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
                dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
                gl.thread_barrier()
                mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

    if hi > lo:
        if DPV:
            lag_vf = m0 - (hi - 1) // BN * BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
            cvf = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
            gl.atomic_add(
                dps_base + lag_vf[:, None] * DR + cvf[None, :],
                gl.convert_layout(carry, at_l),
                mask=((m0 < N) & (lag_vf >= 0) & (lag_vf < REL))[:, None],
                sem="relaxed",
            )
        else:
            lag_f = m0 - (hi - 1) // BN * BN - cj
            gl.atomic_add(
                dps_base + lag_f[:, None] * DR + cc[None, :],
                carry,
                mask=((m0 < N) & (lag_f >= 0) & (lag_f < REL))[:, None],
                sem="relaxed",
            )

    n_h_tot = gl.num_programs(1) * GQA
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    oh = pid_h * HP + oa // BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * (n_h_tot * HD) + oh[:, None] * HD + od[None, :], (dq * sm_scale).to(gl.bfloat16), mask=(om < N)[:, None])

    dra = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_r))
    drm = m0 + dra % BM
    drh = pid_h * HP + dra // BM
    drc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    gl.store(DR_OUT + drm[:, None].to(gl.int64) * (n_h_tot * DR) + drh[:, None] * DR + drc[None, :], dr.to(gl.bfloat16), mask=(drm < N)[:, None])


@gluon.jit
def _qshfl_join_2_to_16(b0, b1, RM: gl.constexpr, mma_s0: gl.constexpr):
    L8: gl.constexpr = b0.type.layout
    return gl.convert_layout(
        gl.join(b0, gl.convert_layout(b1, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16]),
        mma_s0,
        assert_trivial=True,
    )


@gluon.jit
def _qshfl_join_4_to_32(b0, b1, b2, b3, RM: gl.constexpr, mma_s0: gl.constexpr):
    L8: gl.constexpr = b0.type.layout
    j01 = gl.join(b0, gl.convert_layout(b1, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    j23 = gl.join(gl.convert_layout(b2, L8, assert_trivial=True), gl.convert_layout(b3, L8, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 16])
    L16: gl.constexpr = j01.type.layout
    return gl.convert_layout(
        gl.join(j01, gl.convert_layout(j23, L16, assert_trivial=True)).permute([0, 2, 1]).reshape([RM, 32]),
        mma_s0,
        assert_trivial=True,
    )


@gluon.jit
def _qshfl_adj_bm16(a, b, c):
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 %tw, %qb, %qid, %ln, %h0, %h1, %s0, %s1, %odd, %sel;
            .reg .b32 %m0t, %m1t, %m0b, %m1b, %v0t, %v1t, %v0b, %v1b;
            .reg .pred %po, %p0, %p1;
            mov.u32 %tw, %laneid;
            and.b32 %qb, %tw, 28;
            bfe.u32 %qid, %tw, 2, 3;
            and.b32 %ln, %tw, 3;
            shr.u32 %h0, %qid, 1;
            add.u32 %h1, %qid, 1;
            shr.u32 %h1, %h1, 1;
            and.b32 %odd, %qid, 1;
            setp.ne.u32 %po, %odd, 0;
            selp.u32 %sel, 0x5432, 0x3210, %po;
            setp.ge.u32 %p0, %ln, %h0;
            setp.ge.u32 %p1, %ln, %h1;
            add.u32 %s0, %ln, %h0;
            and.b32 %s0, %s0, 3;
            or.b32 %s0, %qb, %s0;
            add.u32 %s1, %ln, %h1;
            and.b32 %s1, %s1, 3;
            or.b32 %s1, %qb, %s1;
            selp.b32 %m0t, $2, $4, %p0;
            selp.b32 %m1t, $2, $4, %p1;
            selp.b32 %m0b, $5, $7, %p0;
            selp.b32 %m1b, $5, $7, %p1;
            shfl.sync.idx.b32 %v0t, %m0t, %s0, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 %v1t, %m1t, %s1, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 %v0b, %m0b, %s0, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 %v1b, %m1b, %s1, 0x1f, 0xffffffff;
            prmt.b32 $0, %v0t, %v1t, %sel;
            prmt.b32 $1, %v0b, %v1b, %sel;
        }
        """,
        constraints="=r,=r,r,r,r,r,r,r",
        args=[a, b, c],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _qshfl_adj_bm32(a0, b0, c0, a1, b1, c1):
    return gl.inline_asm_elementwise(
        asm="""
        {
            .reg .u32 %tx, %wo, %tw, %qb, %qid, %ln, %h0, %h1, %s0, %s1, %odd, %sel;
            .reg .b32 %at, %bt, %bb, %cb, %m0t, %m1t, %m0b, %m1b, %v0t, %v1t, %v0b, %v1b;
            .reg .pred %pw, %po, %p0, %p1;
            mov.u32 %tx, %tid.x;
            bfe.u32 %wo, %tx, 5, 1;
            setp.ne.u32 %pw, %wo, 0;
            mov.u32 %tw, %laneid;
            and.b32 %qb, %tw, 28;
            bfe.u32 %qid, %tw, 2, 3;
            and.b32 %ln, %tw, 3;
            shr.u32 %h0, %qid, 1;
            add.u32 %h1, %qid, 1;
            shr.u32 %h1, %h1, 1;
            and.b32 %odd, %qid, 1;
            setp.ne.u32 %po, %odd, 0;
            selp.u32 %sel, 0x5432, 0x3210, %po;
            setp.ge.u32 %p0, %ln, %h0;
            setp.ge.u32 %p1, %ln, %h1;
            add.u32 %s0, %ln, %h0;
            and.b32 %s0, %s0, 3;
            or.b32 %s0, %qb, %s0;
            add.u32 %s1, %ln, %h1;
            and.b32 %s1, %s1, 3;
            or.b32 %s1, %qb, %s1;
            selp.b32 %at, $8, $2, %pw;
            selp.b32 %bt, $10, $4, %pw;
            selp.b32 %bb, $11, $5, %pw;
            selp.b32 %cb, $13, $7, %pw;
            selp.b32 %m0t, %at, %bt, %p0;
            selp.b32 %m1t, %at, %bt, %p1;
            selp.b32 %m0b, %bb, %cb, %p0;
            selp.b32 %m1b, %bb, %cb, %p1;
            shfl.sync.idx.b32 %v0t, %m0t, %s0, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 %v1t, %m1t, %s1, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 %v0b, %m0b, %s0, 0x1f, 0xffffffff;
            shfl.sync.idx.b32 %v1b, %m1b, %s1, 0x1f, 0xffffffff;
            prmt.b32 $0, %v0t, %v1t, %sel;
            prmt.b32 $1, %v0b, %v1b, %sel;
        }
        """,
        constraints="=r,=r,r,r,r,r,r,r,r,r,r,r,r,r",
        args=[a0, b0, c0, a1, b1, c1],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _qshfl_ds_adj(dsh_in, RM: gl.constexpr, BM: gl.constexpr, mma_s: gl.constexpr, mma_s0: gl.constexpr):
    """Register-only warp-quad `shfl.sync.idx.b32` + `prmt.b32` Toeplitz adjoint for `dS` (`0` `LDS.U16` / `0` `STS.U16`)."""
    dsh = gl.convert_layout(dsh_in, mma_s, assert_trivial=True)
    d0, d1, d2, d3, d4, d5, d6, d7 = _qshfl_split_64_to_8s(dsh, RM)
    L8: gl.constexpr = d0.type.layout
    z = gl.zeros([RM, 8], gl.bfloat16, L8)
    if BM == 16:
        z0 = _qshfl_join_2_to_16(z, z, RM, mma_s0)
        b_d0 = _qshfl_join_2_to_16(z, d0, RM, mma_s0)
        c_d0 = _qshfl_join_2_to_16(d0, d1, RM, mma_s0)
        out0 = _qshfl_adj_bm16(z0, b_d0, c_d0)

        b_d1 = _qshfl_join_8s_to_64(d1, d2, d3, d4, d5, d6, d7, z, RM, mma_s)
        c_d1 = _qshfl_join_8s_to_64(d2, d3, d4, d5, d6, d7, z, z, RM, mma_s)
        out1 = _qshfl_adj_bm16(dsh, b_d1, c_d1)

        j47 = gl.join(z0, out0).permute([0, 2, 1]).reshape([RM, 32])
        L32: gl.constexpr = j47.type.layout
        z32 = gl.zeros([RM, 32], gl.bfloat16, L32)
        out0_pad = gl.convert_layout(gl.join(z32, j47).permute([0, 2, 1]).reshape([RM, 64]), mma_s, assert_trivial=True)
        return out0, out1, out0_pad
    else:
        z0_32 = _qshfl_join_4_to_32(z, z, z, z, RM, mma_s0)
        b0_d0 = _qshfl_join_4_to_32(z, z, z, d0, RM, mma_s0)
        c0_d0 = _qshfl_join_4_to_32(z, z, d0, d1, RM, mma_s0)
        a1_d0 = c0_d0
        b1_d0 = _qshfl_join_4_to_32(z, d0, d1, d2, RM, mma_s0)
        c1_d0 = _qshfl_join_4_to_32(d0, d1, d2, d3, RM, mma_s0)
        out0 = _qshfl_adj_bm32(z0_32, b0_d0, c0_d0, a1_d0, b1_d0, c1_d0)

        b0_d1 = _qshfl_join_8s_to_64(d1, d2, d3, d4, d5, d6, d7, z, RM, mma_s)
        c0_d1 = _qshfl_join_8s_to_64(d2, d3, d4, d5, d6, d7, z, z, RM, mma_s)
        a1_d1 = c0_d1
        b1_d1 = _qshfl_join_8s_to_64(d3, d4, d5, d6, d7, z, z, z, RM, mma_s)
        c1_d1 = _qshfl_join_8s_to_64(d4, d5, d6, d7, z, z, z, z, RM, mma_s)
        out1 = _qshfl_adj_bm32(dsh, b0_d1, c0_d1, a1_d1, b1_d1, c1_d1)

        out0_pad = gl.convert_layout(gl.join(z0_32, out0).permute([0, 2, 1]).reshape([RM, 64]), mma_s, assert_trivial=True)
        return out0, out1, out0_pad


@gluon.jit
def _bwd_dq_kernel_qshfl_ss_k2v2(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    HP: gl.constexpr, NW: gl.constexpr,
):
    """Wave-8 SM90a 2-CTA/SM (`111.05-112.05 KiB <= 113.50 KiB`, `0 B` spill across all 4 `sm_90a` builds) `dq` kernel:
      1. Register-only warp-quad `shfl.sync` Toeplitz bias (`_qshfl_bias_clean`) AND adjoint (`_qshfl_ds_adj`),
         eliminating ALL `64 x LDS.U16` + `32 x STS.U16` bank-conflicted scalar shared-memory ops per tile.
      2. Zero-SMEM `a_r` register operands for `dr` (`0` `LDS`) + `STSM.16.M88.4` + transposed `SS-WGMMA` for `dph0`
         and `carry` (`0` `LDS`), asynchronously pipelining `[dq_tok, dr0_tok, dr1_tok, dph0_tok]` in parallel and
         overlapping `carry_tok` with `gl.atomic_add`.
      3. Full 2-stage double-buffering of BOTH `k_smem[2, 64, 128]` AND `v_smem[2, 64, 128]` (`k2v2`) at `2 CTAs/SM`,
         removing the mid-loop `gl.thread_barrier()` around `dp`.
      4. 4-tile aligned `t_band` Loop-1/Loop-2 split on full attention (`PB`-free + overlapped `qk_tok`/`dp_tok`/`exp`)
         and vectorized `STG.E.128` epilogue stores via dead `q_smem`/`r_smem`.
    """
    RM: gl.constexpr = HP * BM
    PW_ROWS: gl.constexpr = BM + BN
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = PW_ROWS * DR * 2
    gl.static_assert(NW == 4 and RM == 64 and BN == 64 and GQA % HP == 0 and (HP == 2 or HP == 4))

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_s0: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    m0 = pid_m * BM
    kv_col = kvh * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
    ds_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, BN], gl.NVMMASharedLayout(128, 16))

    bars_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_k.index(0), count=1)
    mbarrier.init(bars_k.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)
    mbarrier.init(bars_p.index(0), count=1)
    mbarrier.init(bars_p.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = pid_h * HP + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm = m0 + qa % BM
    qh = pid_h * HP + qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :]
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0)
    )
    do_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0)
    )

    ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm = m0 + ra_r % BM
    rh = pid_h * HP + ra_r // BM
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_off = rm[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc[None, :]
    r_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, DR], gl.NVMMASharedLayout(32, 16), gl.load(R + r_off, mask=(rm < N)[:, None], other=0.0)
    )

    stat_off = offs_m.to(gl.int64) * ssn + head_m
    lse = gl.load(LSE + stat_off, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + stat_off, mask=mask_m, other=0.0)

    dq = gl.zeros([RM, HD], gl.float32, mma_o)
    dr = gl.zeros([RM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    slot = (kvh * gl.num_programs(0) + pid0) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    gl.thread_barrier()
    fence_async_shared()
    has_first = lo < hi
    has_second = (lo + BN) < hi
    mbarrier.expect(bars_k.index(0), TX_K, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_k.index(0), k_smem.index(0), pred=has_first)
    mbarrier.expect(bars_k.index(1), TX_K, pred=has_second)
    tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_k.index(1), k_smem.index(1), pred=has_second)
    mbarrier.expect(bars_v.index(0), TX_V, pred=has_first)
    tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0), pred=has_first)
    mbarrier.expect(bars_v.index(1), TX_V, pred=has_second)
    tma.async_copy_global_to_shared(desc_v, [lo + BN, kv_col], bars_v.index(1), v_smem.index(1), pred=has_second)

    if ALL_BAND:
        mbarrier.expect(bars_p.index(0), TX_P, pred=has_first)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + lo - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_first)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo, 0], bars_p.index(0), pw1_smem.index(0), pred=has_first)
        mbarrier.expect(bars_p.index(1), TX_P, pred=has_second)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + lo + BN - BM, 0], bars_p.index(1), pw0_smem.index(1), pred=has_second)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo + BN, 0], bars_p.index(1), pw1_smem.index(1), pred=has_second)

        for n0 in range(lo, hi, BN):
            it = (n0 - lo) // BN
            buf = it & 1
            phase = (it >> 1) & 1
            n2 = n0 + 2 * BN
            has_2 = n2 < hi

            mbarrier.wait(bars_p.index(buf), phase=phase)
            pwb0 = pw0_smem.index(buf)
            pwb1 = pw1_smem.index(buf)
            kb_cur = k_smem.index(buf)
            vb_cur = v_smem.index(buf)

            th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
            th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            th0 = warpgroup_mma_wait(2, deps=[th0_tok])
            th1 = warpgroup_mma_wait(1, deps=[th1_tok])
            bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale + bias

            if (n0 < lo_max) | (n0 > hi_lim):
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
            qk = qk - lse[:, None]

            mbarrier.wait(bars_v.index(buf), phase=phase)
            dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            p = gl.exp(qk)
            dp = warpgroup_mma_wait(0, deps=[dp_tok])

            dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
            d0_bf16, d1_bf16, d0_pad_bf16 = _qshfl_ds_adj(dsh, RM, BM, mma_s, mma_s0)

            ds_bf16 = gl.convert_layout(dsh, a_o)
            d0_op = gl.convert_layout(d0_bf16, a_r)
            d1_op = gl.convert_layout(d1_bf16, a_r)

            ds_smem.store(d0_pad_bf16)
            gl.thread_barrier()
            fence_async_shared()

            dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
            dr0_tok = warpgroup_mma(d0_op, pwb0, dr, is_async=True)
            dr1_tok = warpgroup_mma(d1_op, pwb1, dr0_tok, is_async=True)
            dph0_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)

            dq, _ = warpgroup_mma_wait(2, deps=[dq_tok, ds_bf16])
            dr, _, _ = warpgroup_mma_wait(1, deps=[dr1_tok, d0_op, d1_op])
            dph0 = warpgroup_mma_wait(0, deps=[dph0_tok])
            gl.thread_barrier()

            mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
            mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
            tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
            mbarrier.expect(bars_p.index(buf), TX_P, pred=has_2)
            tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n2 - BM, 0], bars_p.index(buf), pwb0, pred=has_2)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(buf), pwb1, pred=has_2)

            ds_smem.store(d1_bf16)
            gl.thread_barrier()
            fence_async_shared()

            carry_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)
            lag_c = m0 - n0 + BN - cj
            gl.atomic_add(
                dps_base + lag_c[:, None] * DR + cc[None, :],
                dph0 + carry,
                mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                sem="relaxed",
            )
            carry = warpgroup_mma_wait(0, deps=[carry_tok])
            gl.thread_barrier()
    else:
        t_tot = gl.maximum(0, (hi - lo + BN - 1) // BN)
        need = gl.maximum(0, m0 - REL + 2 - BN - lo)
        t_band = gl.minimum(t_tot, (need + BN - 1) // BN) & (~3)
        n_band = lo + t_band * BN

        for n0 in range(lo, n_band, BN):
            it = (n0 - lo) // BN
            buf = it & 1
            phase = (it >> 1) & 1
            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            kb_cur = k_smem.index(buf)
            vb_cur = v_smem.index(buf)

            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            mbarrier.wait(bars_v.index(buf), phase=phase)
            dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            qk = warpgroup_mma_wait(1, deps=[qk_tok]) * sm_scale
            if n0 < lo_max:
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
            p = gl.exp(qk - lse[:, None])
            dp = warpgroup_mma_wait(0, deps=[dp_tok])

            dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
            ds_bf16 = gl.convert_layout(dsh, a_o)
            dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
            dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            gl.thread_barrier()

            mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
            mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
            tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)

        has_b0 = n_band < hi
        has_b1 = (n_band + BN) < hi
        mbarrier.expect(bars_p.index(0), TX_P, pred=has_b0)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n_band - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_b0)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band, 0], bars_p.index(0), pw1_smem.index(0), pred=has_b0)
        mbarrier.expect(bars_p.index(1), TX_P, pred=has_b1)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n_band + BN - BM, 0], bars_p.index(1), pw0_smem.index(1), pred=has_b1)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band + BN, 0], bars_p.index(1), pw1_smem.index(1), pred=has_b1)

        for n0 in range(n_band, hi, BN):
            it = (n0 - lo) // BN
            buf = it & 1
            phase = (it >> 1) & 1
            n2 = n0 + 2 * BN
            has_2 = n2 < hi

            mbarrier.wait(bars_p.index(buf), phase=phase)
            pwb0 = pw0_smem.index(buf)
            pwb1 = pw1_smem.index(buf)
            kb_cur = k_smem.index(buf)
            vb_cur = v_smem.index(buf)

            th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
            th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            th0 = warpgroup_mma_wait(2, deps=[th0_tok])
            th1 = warpgroup_mma_wait(1, deps=[th1_tok])
            bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale + bias

            if (n0 < lo_max) | (n0 > hi_lim):
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
            qk = qk - lse[:, None]

            mbarrier.wait(bars_v.index(buf), phase=phase)
            dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            p = gl.exp(qk)
            dp = warpgroup_mma_wait(0, deps=[dp_tok])

            dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
            d0_bf16, d1_bf16, d0_pad_bf16 = _qshfl_ds_adj(dsh, RM, BM, mma_s, mma_s0)

            ds_bf16 = gl.convert_layout(dsh, a_o)
            d0_op = gl.convert_layout(d0_bf16, a_r)
            d1_op = gl.convert_layout(d1_bf16, a_r)

            ds_smem.store(d0_pad_bf16)
            gl.thread_barrier()
            fence_async_shared()

            dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
            dr0_tok = warpgroup_mma(d0_op, pwb0, dr, is_async=True)
            dr1_tok = warpgroup_mma(d1_op, pwb1, dr0_tok, is_async=True)
            dph0_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)

            dq, _ = warpgroup_mma_wait(2, deps=[dq_tok, ds_bf16])
            dr, _, _ = warpgroup_mma_wait(1, deps=[dr1_tok, d0_op, d1_op])
            dph0 = warpgroup_mma_wait(0, deps=[dph0_tok])
            gl.thread_barrier()

            mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
            mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
            tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
            mbarrier.expect(bars_p.index(buf), TX_P, pred=has_2)
            tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n2 - BM, 0], bars_p.index(buf), pwb0, pred=has_2)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(buf), pwb1, pred=has_2)

            ds_smem.store(d1_bf16)
            gl.thread_barrier()
            fence_async_shared()

            carry_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)
            lag_c = m0 - n0 + BN - cj
            gl.atomic_add(
                dps_base + lag_c[:, None] * DR + cc[None, :],
                dph0 + carry,
                mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                sem="relaxed",
            )
            carry = warpgroup_mma_wait(0, deps=[carry_tok])
            gl.thread_barrier()

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

    if hi > lo:
        lag_f = m0 - (hi - 1) // BN * BN - cj
        gl.atomic_add(
            dps_base + lag_f[:, None] * DR + cc[None, :],
            carry,
            mask=((m0 < N) & (lag_f >= 0) & (lag_f < REL))[:, None],
            sem="relaxed",
        )

    q_smem.store((dq * sm_scale).to(gl.bfloat16))
    r_smem.store(dr.to(gl.bfloat16))
    gl.thread_barrier()
    n_h_tot = gl.num_programs(1) * GQA
    qa2 = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm2 = m0 + qa2 % BM
    qh2 = pid_h * HP + qa2 // BM
    qd2 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    gl.store(DQ + qm2[:, None].to(gl.int64) * (n_h_tot * HD) + qh2[:, None] * HD + qd2[None, :], q_smem.load(kv_l), mask=(qm2 < N)[:, None])

    ra2 = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm2 = m0 + ra2 % BM
    rh2 = pid_h * HP + ra2 // BM
    rc2 = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * (n_h_tot * DR) + rh2[:, None] * DR + rc2[None, :], r_smem.load(rl_l), mask=(rm2 < N)[:, None])


def launch_dq_sr53_qshfl_ss_k2v2(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, block_bounds_fn
):
    """Standalone host-ready launcher for `gd_a2`: raises `ValueError` visibly on unsupported shapes (`#8ed854e` `#32`)."""
    import torch
    import triton
    import sr53_attn_dq128 as _GLDQ128

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0 or (H // KV) % 2 != 0:
        raise ValueError(
            f"launch_dq_sr53_qshfl_ss_k2v2 requires HD==128, DR==16, H%KV==0, and even GQA (got H={H}, KV={KV}, HD={HD}, DR={DR})"
        )
    gqa = H // KV
    hp = 4 if (gqa % 4 == 0) else 2
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    n_slots = opt_n_slots(rel_ext)
    if do.stride() != q.stride():
        do = do.contiguous()
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dr = torch.empty(r.shape, dtype=r.dtype, device=r.device)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _bwd_dq_kernel_qshfl_ss_k2v2[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb0, desc_pb1, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, HP=hp, NW=NW, num_warps=NW,
    )
    return dq, dr, dps.sum(0)


# ==============================================================================
# Wave-9 (`sr-53`): Disjoint-Support + Identical-Lag `dP` Fusion (`fdp_s32`)
#   - Algebraic identity: `d0_pad[it][r, c]` (`c >= 64 - mloc`) at tile `n0` and `d1[it - 1][r, c]`
#     (`c < 64 - mloc`) at tile `n0 - 64` have 100% disjoint support AND identical column-wise lag
#     `lag_c = m0 - n0 + BN - cj` (`[64]` lags).
#   - Merges `p_tail` (`d1[it - 1][:, 64 - BM : 64]`, 4 regs at `BM=16`) with `d0_bf16[it]` via bitwise `or.b32`
#     (`0x0000` on inactive entries), cutting `dP` WGMMAs by `-46.9%`, `ds_smem` `STSM`s by `-46.9%`, AND global
#     L2 `dP` atomic adds (`REDG.E.ADD.F32x2`) by `-46.9%` over a 16-tile window at `2 CTAs/SM` and `0 B` spill.
# ==============================================================================


@gluon.jit
def _bf16_bitwise_or(x, y):
    return gl.inline_asm_elementwise(
        asm="""
        {
            or.b32 $0, $2, $4;
            or.b32 $1, $3, $5;
        }
        """,
        constraints="=r,=r,r,r,r,r",
        args=[x, y],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _qshfl_ds_adj_s32(dsh_in, p_tail, RM: gl.constexpr, BM: gl.constexpr, mma_s: gl.constexpr, mma_s0: gl.constexpr):
    dsh = gl.convert_layout(dsh_in, mma_s, assert_trivial=True)
    d0, d1, d2, d3, d4, d5, d6, d7 = _qshfl_split_64_to_8s(dsh, RM)
    L8: gl.constexpr = d0.type.layout
    z = gl.zeros([RM, 8], gl.bfloat16, L8)
    if BM == 16:
        z0 = _qshfl_join_2_to_16(z, z, RM, mma_s0)
        b_d0 = _qshfl_join_2_to_16(z, d0, RM, mma_s0)
        c_d0 = _qshfl_join_2_to_16(d0, d1, RM, mma_s0)
        out0 = _qshfl_adj_bm16(z0, b_d0, c_d0)

        b_d1 = _qshfl_join_8s_to_64(d1, d2, d3, d4, d5, d6, d7, z, RM, mma_s)
        c_d1 = _qshfl_join_8s_to_64(d2, d3, d4, d5, d6, d7, z, z, RM, mma_s)
        out1 = _qshfl_adj_bm16(dsh, b_d1, c_d1)

        m_tail = _bf16_bitwise_or(p_tail, out0)
        o0, o1, o2, o3, o4, o5, o6, o7 = _qshfl_split_64_to_8s(out1, RM)
        next_tail = _qshfl_join_2_to_16(o6, o7, RM, mma_s0)
        return out0, out1, m_tail, next_tail
    else:
        z0_32 = _qshfl_join_4_to_32(z, z, z, z, RM, mma_s0)
        b0_d0 = _qshfl_join_4_to_32(z, z, z, d0, RM, mma_s0)
        c0_d0 = _qshfl_join_4_to_32(z, z, d0, d1, RM, mma_s0)
        a1_d0 = c0_d0
        b1_d0 = _qshfl_join_4_to_32(z, d0, d1, d2, RM, mma_s0)
        c1_d0 = _qshfl_join_4_to_32(d0, d1, d2, d3, RM, mma_s0)
        out0 = _qshfl_adj_bm32(z0_32, b0_d0, c0_d0, a1_d0, b1_d0, c1_d0)

        b0_d1 = _qshfl_join_8s_to_64(d1, d2, d3, d4, d5, d6, d7, z, RM, mma_s)
        c0_d1 = _qshfl_join_8s_to_64(d2, d3, d4, d5, d6, d7, z, z, RM, mma_s)
        a1_d1 = c0_d1
        b1_d1 = _qshfl_join_8s_to_64(d3, d4, d5, d6, d7, z, z, z, RM, mma_s)
        c1_d1 = _qshfl_join_8s_to_64(d4, d5, d6, d7, z, z, z, z, RM, mma_s)
        out1 = _qshfl_adj_bm32(dsh, b0_d1, c0_d1, a1_d1, b1_d1, c1_d1)

        m_tail = _bf16_bitwise_or(p_tail, out0)
        o0, o1, o2, o3, o4, o5, o6, o7 = _qshfl_split_64_to_8s(out1, RM)
        next_tail = _qshfl_join_4_to_32(o4, o5, o6, o7, RM, mma_s0)
        return out0, out1, m_tail, next_tail


@gluon.jit
def _store_d1_prefix_s32(ds_smem, d1_in, RM: gl.constexpr, BM: gl.constexpr, mma_s: gl.constexpr, mma_s0: gl.constexpr):
    d1_mma = gl.convert_layout(d1_in, mma_s, assert_trivial=True)
    o0, o1, o2, o3, o4, o5, o6, o7 = _qshfl_split_64_to_8s(d1_mma, RM)
    if BM == 16:
        ds_smem.slice(0, 16, dim=1).store(_qshfl_join_2_to_16(o0, o1, RM, mma_s0))
        ds_smem.slice(16, 16, dim=1).store(_qshfl_join_2_to_16(o2, o3, RM, mma_s0))
        ds_smem.slice(32, 16, dim=1).store(_qshfl_join_2_to_16(o4, o5, RM, mma_s0))
    else:
        ds_smem.slice(0, 32, dim=1).store(_qshfl_join_4_to_32(o0, o1, o2, o3, RM, mma_s0))


@gluon.jit
def _bwd_dq_kernel_qshfl_ss_k2v2_fdp(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    PW_ROWS: gl.constexpr = BM + BN
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    USE_FDP: gl.constexpr = (HP == 4) or ALL_BAND
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = PW_ROWS * DR * 2
    gl.static_assert(NW == 4 and RM == 64 and BN == 64 and GQA % HP == 0 and (HP == 2 or HP == 4))

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_s0: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    m0 = pid_m * BM
    kv_col = kvh * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
    if USE_FDP:
        ds_smem = gl.allocate_shared_memory(
            gl.bfloat16, [RM, BN], gl.NVMMASharedLayout(32, 16), gl.zeros([RM, BN], gl.bfloat16, mma_s)
        )
    else:
        ds_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, BN], gl.NVMMASharedLayout(128 if BM == 32 else 32, 16))

    bars_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars_k.index(0), count=1)
    mbarrier.init(bars_k.index(1), count=1)
    mbarrier.init(bars_v.index(0), count=1)
    mbarrier.init(bars_v.index(1), count=1)
    mbarrier.init(bars_p.index(0), count=1)
    mbarrier.init(bars_p.index(1), count=1)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = pid_h * HP + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm = m0 + qa % BM
    qh = pid_h * HP + qa // BM
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + qh[:, None] * sqh + qd[None, :]
    q_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0)
    )
    do_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16), gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0)
    )

    ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm = m0 + ra_r % BM
    rh = pid_h * HP + ra_r // BM
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_off = rm[:, None].to(gl.int64) * srn + rh[:, None] * srh + rc[None, :]
    r_smem = gl.allocate_shared_memory(
        gl.bfloat16, [RM, DR], gl.NVMMASharedLayout(32, 16), gl.load(R + r_off, mask=(rm < N)[:, None], other=0.0)
    )

    stat_off = offs_m.to(gl.int64) * ssn + head_m
    lse = gl.load(LSE + stat_off, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + stat_off, mask=mask_m, other=0.0)

    dq = gl.zeros([RM, HD], gl.float32, mma_o)
    dr = gl.zeros([RM, DR], gl.float32, mma_r)
    slot = (kvh * gl.num_programs(0) + pid0) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    gl.thread_barrier()
    fence_async_shared()
    has_first = lo < hi
    has_second = (lo + BN) < hi
    mbarrier.expect(bars_k.index(0), TX_K, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_k.index(0), k_smem.index(0), pred=has_first)
    mbarrier.expect(bars_k.index(1), TX_K, pred=has_second)
    tma.async_copy_global_to_shared(desc_k, [lo + BN, kv_col], bars_k.index(1), k_smem.index(1), pred=has_second)
    mbarrier.expect(bars_v.index(0), TX_V, pred=has_first)
    tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0), pred=has_first)
    mbarrier.expect(bars_v.index(1), TX_V, pred=has_second)
    tma.async_copy_global_to_shared(desc_v, [lo + BN, kv_col], bars_v.index(1), v_smem.index(1), pred=has_second)

    if ALL_BAND:
        n_band_start = lo
        p_tail = gl.zeros([RM, BM], gl.bfloat16, mma_s0)
        mbarrier.expect(bars_p.index(0), TX_P, pred=has_first)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + lo - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_first)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo, 0], bars_p.index(0), pw1_smem.index(0), pred=has_first)
        mbarrier.expect(bars_p.index(1), TX_P, pred=has_second)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + lo + BN - BM, 0], bars_p.index(1), pw0_smem.index(1), pred=has_second)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo + BN, 0], bars_p.index(1), pw1_smem.index(1), pred=has_second)

        for n0 in range(lo, hi, BN):
            it = (n0 - lo) // BN
            buf = it & 1
            phase = (it >> 1) & 1
            n2 = n0 + 2 * BN
            has_2 = n2 < hi

            mbarrier.wait(bars_p.index(buf), phase=phase)
            pwb0 = pw0_smem.index(buf)
            pwb1 = pw1_smem.index(buf)
            kb_cur = k_smem.index(buf)
            vb_cur = v_smem.index(buf)

            th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
            th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            th0 = warpgroup_mma_wait(2, deps=[th0_tok])
            th1 = warpgroup_mma_wait(1, deps=[th1_tok])
            bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale + bias

            if (n0 < lo_max) | (n0 > hi_lim):
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
            qk = qk - lse[:, None]

            mbarrier.wait(bars_v.index(buf), phase=phase)
            dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            p = gl.exp(qk)
            dp = warpgroup_mma_wait(0, deps=[dp_tok])

            dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
            d0_bf16, d1_bf16, m_tail, p_tail = _qshfl_ds_adj_s32(dsh, p_tail, RM, BM, mma_s, mma_s0)

            ds_bf16 = gl.convert_layout(dsh, a_o)
            d0_op = gl.convert_layout(d0_bf16, a_r)
            d1_op = gl.convert_layout(d1_bf16, a_r)

            ds_smem.slice(BN - BM, BM, dim=1).store(m_tail)
            gl.thread_barrier()
            fence_async_shared()

            dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
            dr0_tok = warpgroup_mma(d0_op, pwb0, dr, is_async=True)
            dr1_tok = warpgroup_mma(d1_op, pwb1, dr0_tok, is_async=True)
            dpc_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)

            dq, _ = warpgroup_mma_wait(2, deps=[dq_tok, ds_bf16])
            dr, _, d1_after = warpgroup_mma_wait(1, deps=[dr1_tok, d0_op, d1_op])
            dpc = warpgroup_mma_wait(0, deps=[dpc_tok])
            gl.thread_barrier()

            _store_d1_prefix_s32(ds_smem, d1_after, RM, BM, mma_s, mma_s0)

            mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
            mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
            tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
            mbarrier.expect(bars_p.index(buf), TX_P, pred=has_2)
            tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n2 - BM, 0], bars_p.index(buf), pwb0, pred=has_2)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(buf), pwb1, pred=has_2)

            lag_c = m0 - n0 + BN - cj
            gl.atomic_add(
                dps_base + lag_c[:, None] * DR + cc[None, :],
                dpc,
                mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                sem="relaxed",
            )
    else:
        t_tot = gl.maximum(0, (hi - lo + BN - 1) // BN)
        need = gl.maximum(0, m0 - REL + 2 - BN - lo)
        t_band = gl.minimum(t_tot, (need + BN - 1) // BN) & (~3)
        n_band_start = lo + t_band * BN

        for n0 in range(lo, n_band_start, BN):
            it = (n0 - lo) // BN
            buf = it & 1
            phase = (it >> 1) & 1
            n2 = n0 + 2 * BN
            has_2 = n2 < hi
            kb_cur = k_smem.index(buf)
            vb_cur = v_smem.index(buf)

            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
            mbarrier.wait(bars_v.index(buf), phase=phase)
            dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)

            qk = warpgroup_mma_wait(1, deps=[qk_tok]) * sm_scale
            if n0 < lo_max:
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
            p = gl.exp(qk - lse[:, None])
            dp = warpgroup_mma_wait(0, deps=[dp_tok])

            dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
            ds_bf16 = gl.convert_layout(dsh, a_o)
            dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
            dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            gl.thread_barrier()

            mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
            tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
            mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
            tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)

        has_b0 = n_band_start < hi
        has_b1 = (n_band_start + BN) < hi
        mbarrier.expect(bars_p.index(0), TX_P, pred=has_b0)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n_band_start - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_b0)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band_start, 0], bars_p.index(0), pw1_smem.index(0), pred=has_b0)
        mbarrier.expect(bars_p.index(1), TX_P, pred=has_b1)
        tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n_band_start + BN - BM, 0], bars_p.index(1), pw0_smem.index(1), pred=has_b1)
        tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band_start + BN, 0], bars_p.index(1), pw1_smem.index(1), pred=has_b1)

        if USE_FDP:
            p_tail = gl.zeros([RM, BM], gl.bfloat16, mma_s0)
            for n0 in range(n_band_start, hi, BN):
                it = (n0 - lo) // BN
                buf = it & 1
                phase = (it >> 1) & 1
                n2 = n0 + 2 * BN
                has_2 = n2 < hi

                mbarrier.wait(bars_p.index(buf), phase=phase)
                pwb0 = pw0_smem.index(buf)
                pwb1 = pw1_smem.index(buf)
                kb_cur = k_smem.index(buf)
                vb_cur = v_smem.index(buf)

                th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
                th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                mbarrier.wait(bars_k.index(buf), phase=phase)
                qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                th0 = warpgroup_mma_wait(2, deps=[th0_tok])
                th1 = warpgroup_mma_wait(1, deps=[th1_tok])
                bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
                qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale + bias

                if (n0 < lo_max) | (n0 > hi_lim):
                    offs_n = n0 + gl.arange(0, BN, layout=col_s)
                    qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
                qk = qk - lse[:, None]

                mbarrier.wait(bars_v.index(buf), phase=phase)
                dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                p = gl.exp(qk)
                dp = warpgroup_mma_wait(0, deps=[dp_tok])

                dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
                d0_bf16, d1_bf16, m_tail, p_tail = _qshfl_ds_adj_s32(dsh, p_tail, RM, BM, mma_s, mma_s0)

                ds_bf16 = gl.convert_layout(dsh, a_o)
                d0_op = gl.convert_layout(d0_bf16, a_r)
                d1_op = gl.convert_layout(d1_bf16, a_r)

                ds_smem.slice(BN - BM, BM, dim=1).store(m_tail)
                gl.thread_barrier()
                fence_async_shared()

                dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
                dr0_tok = warpgroup_mma(d0_op, pwb0, dr, is_async=True)
                dr1_tok = warpgroup_mma(d1_op, pwb1, dr0_tok, is_async=True)
                dpc_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)

                dq, _ = warpgroup_mma_wait(2, deps=[dq_tok, ds_bf16])
                dr, _, d1_after = warpgroup_mma_wait(1, deps=[dr1_tok, d0_op, d1_op])
                dpc = warpgroup_mma_wait(0, deps=[dpc_tok])
                gl.thread_barrier()

                _store_d1_prefix_s32(ds_smem, d1_after, RM, BM, mma_s, mma_s0)

                mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
                mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
                tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
                mbarrier.expect(bars_p.index(buf), TX_P, pred=has_2)
                tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n2 - BM, 0], bars_p.index(buf), pwb0, pred=has_2)
                tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(buf), pwb1, pred=has_2)

                lag_c = m0 - n0 + BN - cj
                gl.atomic_add(
                    dps_base + lag_c[:, None] * DR + cc[None, :],
                    dpc,
                    mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                    sem="relaxed",
                )
        else:
            carry = gl.zeros([BN, DR], gl.float32, mma_r)
            for n0 in range(n_band_start, hi, BN):
                it = (n0 - lo) // BN
                buf = it & 1
                phase = (it >> 1) & 1
                n2 = n0 + 2 * BN
                has_2 = n2 < hi

                mbarrier.wait(bars_p.index(buf), phase=phase)
                pwb0 = pw0_smem.index(buf)
                pwb1 = pw1_smem.index(buf)
                kb_cur = k_smem.index(buf)
                vb_cur = v_smem.index(buf)

                th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
                th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                mbarrier.wait(bars_k.index(buf), phase=phase)
                qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                th0 = warpgroup_mma_wait(2, deps=[th0_tok])
                th1 = warpgroup_mma_wait(1, deps=[th1_tok])
                bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
                qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale + bias

                if (n0 < lo_max) | (n0 > hi_lim):
                    offs_n = n0 + gl.arange(0, BN, layout=col_s)
                    qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
                qk = qk - lse[:, None]

                mbarrier.wait(bars_v.index(buf), phase=phase)
                dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                p = gl.exp(qk)
                dp = warpgroup_mma_wait(0, deps=[dp_tok])

                dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
                d0_bf16, d1_bf16, d0_pad_bf16 = _qshfl_ds_adj(dsh, RM, BM, mma_s, mma_s0)

                ds_bf16 = gl.convert_layout(dsh, a_o)
                d0_op = gl.convert_layout(d0_bf16, a_r)
                d1_op = gl.convert_layout(d1_bf16, a_r)

                ds_smem.store(d0_pad_bf16)
                gl.thread_barrier()
                fence_async_shared()

                dq_tok = warpgroup_mma(ds_bf16, kb_cur, dq, is_async=True)
                dr0_tok = warpgroup_mma(d0_op, pwb0, dr, is_async=True)
                dr1_tok = warpgroup_mma(d1_op, pwb1, dr0_tok, is_async=True)
                dph0_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)

                dq, _ = warpgroup_mma_wait(2, deps=[dq_tok, ds_bf16])
                dr, _, _ = warpgroup_mma_wait(1, deps=[dr1_tok, d0_op, d1_op])
                dph0 = warpgroup_mma_wait(0, deps=[dph0_tok])
                gl.thread_barrier()

                mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
                mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
                tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
                mbarrier.expect(bars_p.index(buf), TX_P, pred=has_2)
                tma.async_copy_global_to_shared(desc_pb0, [REL - 1 - m0 + n2 - BM, 0], bars_p.index(buf), pwb0, pred=has_2)
                tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(buf), pwb1, pred=has_2)

                ds_smem.store(d1_bf16)
                gl.thread_barrier()
                fence_async_shared()
                carry_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)

                lag_c = m0 - n0 + BN - cj
                gl.atomic_add(
                    dps_base + lag_c[:, None] * DR + cc[None, :],
                    dph0 + carry,
                    mask=((m0 < N) & (lag_c >= 0) & (lag_c < REL))[:, None],
                    sem="relaxed",
                )
                carry = warpgroup_mma_wait(0, deps=[carry_tok])
                gl.thread_barrier()

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

    if USE_FDP:
        if hi > n_band_start:
            ds_smem.slice(BN - BM, BM, dim=1).store(p_tail)
            gl.thread_barrier()
            fence_async_shared()
            carry_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)
            carry = warpgroup_mma_wait(0, deps=[carry_tok])
            gl.thread_barrier()
            lag_f = m0 - (hi - 1) // BN * BN - cj
            gl.atomic_add(
                dps_base + lag_f[:, None] * DR + cc[None, :],
                carry,
                mask=((m0 < N) & (lag_f >= 0) & (lag_f < REL))[:, None],
                sem="relaxed",
            )
    else:
        if hi > n_band_start:
            lag_f = m0 - (hi - 1) // BN * BN - cj
            gl.atomic_add(
                dps_base + lag_f[:, None] * DR + cc[None, :],
                carry,
                mask=((m0 < N) & (lag_f >= 0) & (lag_f < REL))[:, None],
                sem="relaxed",
            )

    q_smem.store((dq * sm_scale).to(gl.bfloat16))
    r_smem.store(dr.to(gl.bfloat16))
    gl.thread_barrier()
    n_h_tot = gl.num_programs(1) * GQA
    qa2 = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
    qm2 = m0 + qa2 % BM
    qh2 = pid_h * HP + qa2 // BM
    qd2 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    gl.store(DQ + qm2[:, None].to(gl.int64) * (n_h_tot * HD) + qh2[:, None] * HD + qd2[None, :], q_smem.load(kv_l), mask=(qm2 < N)[:, None])

    ra2 = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
    rm2 = m0 + ra2 % BM
    rh2 = pid_h * HP + ra2 // BM
    rc2 = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * (n_h_tot * DR) + rh2[:, None] * DR + rc2[None, :], r_smem.load(rl_l), mask=(rm2 < N)[:, None])


def launch_dq_sr53_qshfl_ss_fdp(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, block_bounds_fn
):
    """Standalone host-ready Wave-9 `dq` launcher (`fdp_s32`): raises `ValueError` visibly on unsupported shapes (`#8ed854e` `#32`)."""
    import torch
    import triton
    import sr53_attn_dq128 as _GLDQ128

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0 or (H // KV) % 2 != 0:
        raise ValueError(
            f"launch_dq_sr53_qshfl_ss_fdp requires HD==128, DR==16, H%KV==0, and even GQA (got H={H}, KV={KV}, HD={HD}, DR={DR})"
        )
    gqa = H // KV
    hp = 4 if (gqa % 4 == 0) else 2
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    n_slots = opt_n_slots(rel_ext)
    if do.stride() != q.stride():
        do = do.contiguous()
    kv_lo, _ = block_bounds_fn(doc_start, doc_end, N, is_sliding, window, BM, BN)
    desc_k, desc_v, desc_pb0, desc_pb1 = _GLDQ128._make_dq_tmap_descs(k, v, P, BM, BN, rel_ext)
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dr = torch.empty(r.shape, dtype=r.dtype, device=r.device)
    dps = torch.zeros((n_slots, rel_ext, DR), dtype=torch.float32, device=q.device)
    _bwd_dq_kernel_qshfl_ss_k2v2_fdp[(triton.cdiv(N, BM) * g_pack, KV)](
        q, desc_k, desc_v, r, desc_pb0, desc_pb1, do, lse, delta, doc_start, kv_lo, dq, dr, dps,
        q.stride(0), q.stride(1), r.stride(0), r.stride(1), lse.stride(0),
        N, HD ** -0.5, n_slots,
        GQA=gqa, HD=HD, DR=DR, REL=rel_ext, WINDOW=window, IS_SLIDING=is_sliding,
        BM=BM, BN=BN, HP=hp, NW=NW, num_warps=NW,
    )
    return dq, dr, dps.sum(0)



