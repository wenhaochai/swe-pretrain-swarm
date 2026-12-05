"""sr-72 A1 part A: warp-specialized band attention dq / dr / dP at head_dim 64 (same math as _bwd_dq_kernel_a2).

One CTA = one 64-row query block of two query heads of one KV group (GQA even). sr-08's fwd WS layout
(_ws_fwd_gqa4): the default partition (4 warps) is the producer, a cp.async ring of K / V / rel_proj lag-window
tiles that both heads share; each head is one 4-warp consumer partition with its own t / ds skew buffers and a1's
per-tile body (IM, QOV of a2). The two consumers only meet at the ring's mbarriers, so their barriers are
partition-local (bar.sync id, 128) and one head's softmax runs while the other's wgmmas do. Half the K / V / PB
traffic of the per-head kernels.
Constexprs reach the partitions as the shapes of tiny dummy allocations (sr-08's pattern).
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, mbarrier, tma, warpgroup_mma, \
    warpgroup_mma_wait

from sr72_attn_gl import acc_unpaired


@gluon.jit
def _ws_dq_producer(K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, skn, kv_col):
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kv_col + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:     # both consumers are done with the tile NST steps back
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        mask_n = (n0 + kn < hi)[:, None]
        cp.async_copy_global_to_shared(k_smem.index(buf), K + n0.to(gl.int64) * skn + kv_off, mask=mask_n)
        cp.async_copy_global_to_shared(v_smem.index(buf), V + n0.to(gl.int64) * skn + kv_off, mask=mask_n)
        lag = m0 - n0 + BN - pj
        cp.async_copy_global_to_shared(pw_smem.index(buf), PB + lag[:, None] * DR + pc[None, :],
                                       mask=((lag >= 0) & (lag < REL))[:, None])
        # .noinc: each of the 128 producer threads' arrivals counts (full_bars count = 128); increment_count=True
        # would add one pending arrival per thread first and the phase would never complete (sr-08)
        cp.mbarrier_arrive(full_bars.index(buf), increment_count=False)


@gluon.jit
def _ws_dq_producer_tma(KD, VD, PD, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, kv_col):
    """TMA variant of the producer: K / V tiles by [n0, kvh * HD] boxes of the [N, KV * HD] view, the lag window from
    a reversed rel_proj (PD row i = PB[REL - 1 - i]) so its rows ascend; TMA zero-fills the rows outside [0, REL) as
    the cp.async mask did. Async proxy on both sides of the ring (the cp.async ring's writes are generic proxy and
    only the consumer fences them); one expect-tx arrival per stage (full_bars count = 1)."""
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    NBYTES: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        if step >= NST:     # both consumers are done with the tile NST steps back
            mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        bar = full_bars.index(buf)
        mbarrier.expect(bar, NBYTES)
        tma.async_copy_global_to_shared(KD, [n0, kv_col], bar, k_smem.index(buf))
        tma.async_copy_global_to_shared(VD, [n0, kv_col], bar, v_smem.index(buf))
        tma.async_copy_global_to_shared(PD, [REL - 1 - (m0 - n0 + BN), 0], bar, pw_smem.index(buf))


@gluon.jit
def _ws_dq_consumer(DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
                    q_smem, do_smem, r_smem, k_smem, v_smem, pw_smem, t_smem, d_smem, full_bars, empty_bars,
                    cfg_rel, cfg_win, cfg_flags, cfg_wg,
                    lo, hi, m0, h, sqn, sqh, srn, srh, ssn, N, sm_scale, dps_base):
    NW: gl.constexpr = 4
    NST: gl.constexpr = k_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    BM: gl.constexpr = q_smem.shape[0]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    IS_SLIDING: gl.constexpr = (cfg_flags.shape[0] & 1) != 0
    DPV: gl.constexpr = cfg_wg.shape[0] == 2     # dP atomics as v4 from a [1, 4] layout (a2's DPV)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, BM], [0, 1])
    at_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 * 4 // DR, DR // 4], [NW, 1], [1, 0])

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)
    lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
    dq = gl.zeros([BM, HD], gl.float32, mma_o)
    dr = gl.zeros([BM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:
            t = warpgroup_mma(r_smem, pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False,
                                   is_async=True)
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            bias = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk = warpgroup_mma_wait(0, deps=[qk_tok])
            qk = qk * sm_scale + bias
        else:
            qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            qk = qk * sm_scale
        if (n0 < lo_max) | (n0 > hi_lim):
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        dp = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        ds = p * (dp - delta[:, None])
        dsh = ds.to(gl.bfloat16)
        if band:
            view = d_smem._reinterpret(gl.bfloat16, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(dsh, acc_unpaired(BM, BN, NW), assert_trivial=True))
        dq = warpgroup_mma(gl.convert_layout(dsh, a_o), kb, dq)
        if band:
            gl.thread_barrier()
            dr = warpgroup_mma(d_smem.load(a_r), pwb, dr)
            tt = d_smem._reinterpret(gl.bfloat16, [LAGW, BM], tt_l)
            for half in gl.static_range(2):
                dph = warpgroup_mma(tt.slice(half * BN, BN, dim=0).load(a_r), r_smem,
                                    gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                if half == 0:
                    if DPV:
                        lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                        cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                        gl.atomic_add(dps_base + lag_v[:, None] * DR + cv[None, :],
                                      gl.convert_layout(dph + carry, at_l),
                                      mask=((lag_v >= 0) & (lag_v < REL))[:, None], sem="relaxed")
                    else:
                        lag_c = m0 - n0 + BN - cj
                        gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], dph + carry,
                                      mask=((lag_c >= 0) & (lag_c < REL))[:, None], sem="relaxed")
                else:
                    carry = dph
        gl.thread_barrier()     # t / d of this tile are read; kb / vb / pwb too (every wgmma above is waited for)
        mbarrier.arrive(empty_bars.index(buf))
    lag_c = m0 - (hi - 1) // BN * BN - cj
    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], carry,
                  mask=((lag_c >= 0) & (lag_c < REL))[:, None], sem="relaxed")
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * sqn + h * sqh + od[None, :], (dq * sm_scale).to(gl.bfloat16),
             mask=(om < N)[:, None])
    rm2 = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_r))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * srn + h * srh + cc[None, :], dr.to(gl.bfloat16),
             mask=(rm2 < N)[:, None])


@gluon.jit
def _ws_dq_kernel(Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                  sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                  GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                  WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                  LAGW: gl.constexpr, NST: gl.constexpr, CREGS: gl.constexpr, DPV: gl.constexpr = 0,
                  TMA: gl.constexpr = 0):
    # TMA: K / V / PB are tensor descriptors ([N, KV * HD] boxes [BN, HD]; reversed PB, box [LAGW, DR]) and the
    # producer is _ws_dq_producer_tma
    gl.static_assert(BM == 64 and BN == 64 and LAGW == 2 * BN)
    gl.static_assert(GQA % 2 == 0)
    gl.static_assert(REL % 64 == 0 and WINDOW % 64 == 0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])
    WIN_TAG: gl.constexpr = (WINDOW // 64) if IS_SLIDING else 1

    pid_m = gl.program_id(0)
    pid_p = gl.program_id(1)
    h0 = 2 * pid_p
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    # zeroed with 2-element (4 B) stores: the padded rows are only 4 B aligned (16 B stores: misaligned address)
    zl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
    d0_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, LAGW], st_l, gl.zeros([BM, LAGW], gl.bfloat16, zl))
    d1_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, LAGW], st_l, gl.zeros([BM, LAGW], gl.bfloat16, zl))
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [2 + (1 if IS_SLIDING else 0), 1], mbarrier.MBarrierLayout())
    cfg_wg = gl.allocate_shared_memory(gl.int64, [1 + DPV, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1 if TMA else 128)
        mbarrier.init(empty_bars.index(s), count=2)
    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    for s in gl.static_range(2):
        q_off = qm[:, None].to(gl.int64) * sqn + (h0 + s) * sqh + qd[None, :]
        cp.async_copy_global_to_shared(q_smem.index(s), Q + q_off, mask=(qm < N)[:, None])
        cp.async_copy_global_to_shared(do_smem.index(s), DO + q_off, mask=(qm < N)[:, None])
        cp.async_copy_global_to_shared(r_smem.index(s), R + rm[:, None].to(gl.int64) * srn + (h0 + s) * srh +
                                       rc[None, :], mask=(rm < N)[:, None])
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    nprog = gl.num_programs(1) * 2
    dps0 = DPS + ((pid_m * nprog + h0) % n_slots) * (REL * DR)
    dps1 = DPS + ((pid_m * nprog + h0 + 1) % n_slots) * (REL * DR)
    c0_args = (DO, LSE, DELTA, DS, DQ, DR_OUT, DPS, q_smem.index(0), do_smem.index(0), r_smem.index(0),
               k_smem, v_smem, pw_smem, t0_smem, d0_smem, full_bars, empty_bars, cfg_rel, cfg_win, cfg_flags, cfg_wg,
               lo, hi, m0, h0, sqn, sqh, srn, srh, ssn, N, sm_scale, dps0)
    c1_args = (DO, LSE, DELTA, DS, DQ, DR_OUT, DPS, q_smem.index(1), do_smem.index(1), r_smem.index(1),
               k_smem, v_smem, pw_smem, t1_smem, d1_smem, full_bars, empty_bars, cfg_rel, cfg_win, cfg_flags, cfg_wg,
               lo, hi, m0, h0 + 1, sqn, sqh, srn, srh, ssn, N, sm_scale, dps1)
    if TMA:
        p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, (h0 // GQA) * HD)
        gl.warp_specialize(
            [(_ws_dq_producer_tma, p_args), (_ws_dq_consumer, c0_args), (_ws_dq_consumer, c1_args)],
            worker_num_warps=[4, 4],
            worker_num_regs=[CREGS, CREGS],
        )
    else:
        p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, skn,
                  (h0 // GQA) * skh)
        gl.warp_specialize(
            [(_ws_dq_producer, p_args), (_ws_dq_consumer, c0_args), (_ws_dq_consumer, c1_args)],
            worker_num_warps=[4, 4],
            worker_num_regs=[CREGS, CREGS],
        )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))


@gluon.jit
def _ws_dq_producer_tma_slot(
    KD, VD, PD, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, kv_col0, kv_col1
):
    """TMA producer for arbitrary even H (including odd GQA=3 at 300M 12/4): same-KV head pairs load 1 K/V tile per
    stage into [0..NST); split-KV head pairs load head0 into [0..NST) and head1 into [NST..2*NST)."""
    NST: gl.constexpr = pw_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    NBYTES_SAME: gl.constexpr = 2 * (2 * BN * HD + LAGW * DR)
    NBYTES_SPLIT: gl.constexpr = 2 * (4 * BN * HD + LAGW * DR)
    n_steps = gl.cdiv(hi - lo, BN)
    if kv_col0 == kv_col1:
        for step in range(0, n_steps):
            n0 = lo + step * BN
            buf = step % NST
            if step >= NST:
                mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            bar = full_bars.index(buf)
            mbarrier.expect(bar, NBYTES_SAME)
            tma.async_copy_global_to_shared(KD, [n0, kv_col0], bar, k_smem.index(buf))
            tma.async_copy_global_to_shared(VD, [n0, kv_col0], bar, v_smem.index(buf))
            tma.async_copy_global_to_shared(PD, [REL - 1 - (m0 - n0 + BN), 0], bar, pw_smem.index(buf))
    else:
        for step in range(0, n_steps):
            n0 = lo + step * BN
            buf = step % NST
            if step >= NST:
                mbarrier.wait(empty_bars.index(buf), ((step - NST) // NST) & 1, deps=(k_smem, v_smem, pw_smem))
            bar = full_bars.index(buf)
            mbarrier.expect(bar, NBYTES_SPLIT)
            tma.async_copy_global_to_shared(KD, [n0, kv_col0], bar, k_smem.index(buf))
            tma.async_copy_global_to_shared(VD, [n0, kv_col0], bar, v_smem.index(buf))
            tma.async_copy_global_to_shared(KD, [n0, kv_col1], bar, k_smem.index(NST + buf))
            tma.async_copy_global_to_shared(VD, [n0, kv_col1], bar, v_smem.index(NST + buf))
            tma.async_copy_global_to_shared(PD, [REL - 1 - (m0 - n0 + BN), 0], bar, pw_smem.index(buf))


@gluon.jit
def _ws_dq_consumer_slot(
    DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
    q_smem, do_smem, r_smem, k_smem, v_smem, pw_smem, t_smem, d_smem, full_bars, empty_bars,
    cfg_rel, cfg_win, cfg_flags, cfg_wg,
    lo, hi, m0, h, kv_off, sqn, sqh, srn, srh, ssn, N, sm_scale, dps_base,
):
    NW: gl.constexpr = 4
    NST: gl.constexpr = pw_smem.shape[0]
    BN: gl.constexpr = k_smem.shape[1]
    HD: gl.constexpr = k_smem.shape[2]
    LAGW: gl.constexpr = pw_smem.shape[1]
    DR: gl.constexpr = pw_smem.shape[2]
    BM: gl.constexpr = q_smem.shape[0]
    REL: gl.constexpr = cfg_rel.shape[0] * 64
    WINDOW: gl.constexpr = cfg_win.shape[0] * 64
    IS_SLIDING: gl.constexpr = (cfg_flags.shape[0] & 1) != 0
    DPV: gl.constexpr = cfg_wg.shape[0] == 2
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, BM], [0, 1])
    at_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 * 4 // DR, DR // 4], [NW, 1], [1, 0])

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)
    lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
    dq = gl.zeros([BM, HD], gl.float32, mma_o)
    dr = gl.zeros([BM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    n_steps = gl.cdiv(hi - lo, BN)
    for step in range(0, n_steps):
        n0 = lo + step * BN
        buf = step % NST
        mbarrier.wait(full_bars.index(buf), (step // NST) & 1, deps=(k_smem, v_smem, pw_smem))
        fence_async_shared()
        kb = k_smem.index(kv_off + buf)
        vb = v_smem.index(kv_off + buf)
        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:
            t = warpgroup_mma(r_smem, pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(
                q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            bias = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk = warpgroup_mma_wait(0, deps=[qk_tok])
            qk = qk * sm_scale + bias
        else:
            qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
            qk = qk * sm_scale
        if (n0 < lo_max) | (n0 > hi_lim):
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        dp = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        ds = p * (dp - delta[:, None])
        dsh = ds.to(gl.bfloat16)
        if band:
            view = d_smem._reinterpret(gl.bfloat16, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(dsh, acc_unpaired(BM, BN, NW), assert_trivial=True))
        dq = warpgroup_mma(gl.convert_layout(dsh, a_o), kb, dq)
        if band:
            gl.thread_barrier()
            dr = warpgroup_mma(d_smem.load(a_r), pwb, dr)
            tt = d_smem._reinterpret(gl.bfloat16, [LAGW, BM], tt_l)
            for half in gl.static_range(2):
                dph = warpgroup_mma(
                    tt.slice(half * BN, BN, dim=0).load(a_r),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if half == 0:
                    if DPV:
                        lag_v = m0 - n0 + BN - gl.arange(0, BN, layout=gl.SliceLayout(1, at_l))
                        cv = gl.arange(0, DR, layout=gl.SliceLayout(0, at_l))
                        gl.atomic_add(
                            dps_base + lag_v[:, None] * DR + cv[None, :],
                            gl.convert_layout(dph + carry, at_l),
                            mask=((lag_v >= 0) & (lag_v < REL))[:, None],
                            sem="relaxed",
                        )
                    else:
                        lag_c = m0 - n0 + BN - cj
                        gl.atomic_add(
                            dps_base + lag_c[:, None] * DR + cc[None, :],
                            dph + carry,
                            mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                            sem="relaxed",
                        )
                else:
                    carry = dph
        gl.thread_barrier()
        mbarrier.arrive(empty_bars.index(buf))
    lag_c = m0 - (hi - 1) // BN * BN - cj
    gl.atomic_add(
        dps_base + lag_c[:, None] * DR + cc[None, :],
        carry,
        mask=((lag_c >= 0) & (lag_c < REL))[:, None],
        sem="relaxed",
    )
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * sqn + h * sqh + od[None, :], (dq * sm_scale).to(gl.bfloat16),
             mask=(om < N)[:, None])
    rm2 = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_r))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * srn + h * srh + cc[None, :], dr.to(gl.bfloat16),
             mask=(rm2 < N)[:, None])


@gluon.jit
def _ws_dq_anygqa_kernel(
    Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, NST: gl.constexpr, CREGS: gl.constexpr, DPV: gl.constexpr = 0,
):
    """TMA=1 warp-specialized dq/dr/dP kernel for arbitrary even H (unlocks odd GQA=3 at 300M 12/4, zero spills)."""
    gl.static_assert(BM == 64 and BN == 64 and LAGW == 2 * BN)
    gl.static_assert(REL % 64 == 0 and WINDOW % 64 == 0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [4, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [4, 1], [1, 0])
    WIN_TAG: gl.constexpr = (WINDOW // 64) if IS_SLIDING else 1

    pid_m = gl.program_id(0)
    pid_p = gl.program_id(1)
    h0 = 2 * pid_p
    m0 = pid_m * BM
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2 * NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2 * NST, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    t0_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    zl: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
    d0_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, LAGW], st_l, gl.zeros([BM, LAGW], gl.bfloat16, zl))
    d1_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, LAGW], st_l, gl.zeros([BM, LAGW], gl.bfloat16, zl))
    full_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    empty_bars = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL // 64, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WIN_TAG, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [2 + (1 if IS_SLIDING else 0), 1], mbarrier.MBarrierLayout())
    cfg_wg = gl.allocate_shared_memory(gl.int64, [1 + DPV, 1], mbarrier.MBarrierLayout())

    for s in gl.static_range(NST):
        mbarrier.init(full_bars.index(s), count=1)
        mbarrier.init(empty_bars.index(s), count=2)
    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    for s in gl.static_range(2):
        q_off = qm[:, None].to(gl.int64) * sqn + (h0 + s) * sqh + qd[None, :]
        cp.async_copy_global_to_shared(q_smem.index(s), Q + q_off, mask=(qm < N)[:, None])
        cp.async_copy_global_to_shared(do_smem.index(s), DO + q_off, mask=(qm < N)[:, None])
        cp.async_copy_global_to_shared(
            r_smem.index(s),
            R + rm[:, None].to(gl.int64) * srn + (h0 + s) * srh + rc[None, :],
            mask=(rm < N)[:, None],
        )
    cp.commit_group()
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    kv_col0 = (h0 // GQA) * HD
    kv_col1 = ((h0 + 1) // GQA) * HD
    kv_off1 = gl.where(kv_col0 == kv_col1, 0, NST)
    nprog = gl.num_programs(1) * 2
    dps0 = DPS + ((pid_m * nprog + h0) % n_slots) * (REL * DR)
    dps1 = DPS + ((pid_m * nprog + h0 + 1) % n_slots) * (REL * DR)
    c0_args = (
        DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
        q_smem.index(0), do_smem.index(0), r_smem.index(0),
        k_smem, v_smem, pw_smem, t0_smem, d0_smem, full_bars, empty_bars,
        cfg_rel, cfg_win, cfg_flags, cfg_wg,
        lo, hi, m0, h0, 0, sqn, sqh, srn, srh, ssn, N, sm_scale, dps0,
    )
    c1_args = (
        DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
        q_smem.index(1), do_smem.index(1), r_smem.index(1),
        k_smem, v_smem, pw_smem, t1_smem, d1_smem, full_bars, empty_bars,
        cfg_rel, cfg_win, cfg_flags, cfg_wg,
        lo, hi, m0, h0 + 1, kv_off1, sqn, sqh, srn, srh, ssn, N, sm_scale, dps1,
    )
    p_args = (K, V, PB, k_smem, v_smem, pw_smem, full_bars, empty_bars, cfg_rel, lo, hi, m0, kv_col0, kv_col1)
    gl.warp_specialize(
        [
            (_ws_dq_producer_tma_slot, p_args),
            (_ws_dq_consumer_slot, c0_args),
            (_ws_dq_consumer_slot, c1_args),
        ],
        worker_num_warps=[4, 4],
        worker_num_regs=[CREGS, CREGS],
    )
    for s in gl.static_range(NST):
        mbarrier.invalidate(full_bars.index(s))
        mbarrier.invalidate(empty_bars.index(s))

