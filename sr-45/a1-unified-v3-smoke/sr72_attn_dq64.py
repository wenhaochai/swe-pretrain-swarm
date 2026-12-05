"""sr-72 A1 part A: band attention dq / dr / dP at head_dim 64 (same math as sr72_attn_gl2._bwd_dq_kernel_gl2).

One kernel, compile-time options:
  LIM    the band / doc / window mask as one per-row limit: key n is valid iff 0 <= m - n <= lim_m (same mask)
  ASYNC  qk and dp are issued as async wgmmas back to back; the softmax of qk runs while dp is on the tensor cores,
         and dq += ds k runs while ds is written to the lag-skewed buffer for dr / dP
  DPH    1: dP of the tile goes to the slot buffer with fp32 atomics (as gl2); timing ablations only: 2 = plain
         stores in place of the atomics (wrong dP), 0 = no dP at all
  TB     timing ablation only: 0 = no rel bias at all (no t, no dr, no dP)
  DSB    ds goes to its own bf16 lag-skewed buffer (zero off the band once, at the start) instead of over t in the fp32
         one: half the shared-memory bytes for the ds store and the dr / dP operand loads, and no barrier between the
         bias reads of t and the ds store. The dr / dP operands are the same bf16 values (ds rounded once). t is
         stored unmasked: only its band is read.
Only LIM / ASYNC / DSB with DPH=1, TB=1 are exact; the others exist to measure where the time goes.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma, warpgroup_mma_wait

from sr72_attn_gl import acc_unpaired
from sr72_attn_gl2 import _kv_fetch


@gluon.jit
def _bwd_dq_kernel_a1(Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                      sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                      GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                      WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                      LAGW: gl.constexpr, NW: gl.constexpr, LIM: gl.constexpr, ASYNC: gl.constexpr,
                      DPH: gl.constexpr, TB: gl.constexpr, DSB: gl.constexpr):
    gl.static_assert(BM == 16 * NW)
    gl.static_assert(BM == BN)
    gl.static_assert(LAGW == 2 * BN)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    if DSB:
        # zeroed with 2-element (4 B) stores: the padded rows are only 4 B aligned (16 B stores: misaligned address)
        d_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, LAGW], st_l,
                                           gl.zeros([BM, LAGW], gl.bfloat16, gl.BlockedLayout([1, 2], [1, 32], [NW, 1],
                                                                                              [1, 0])))
        lag_smem = d_smem
    else:
        lag_smem = t_smem

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    if LIM:     # largest valid lag of each query row (-1: none): key n is valid iff 0 <= m - n <= lim_m
        lim_m = offs_m - ds_m
        if IS_SLIDING:
            lim_m = gl.minimum(lim_m, WINDOW - 1)
        lim_m = gl.where(mask_m, lim_m, -1)
    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, kv_l))
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + pid_h * sqh + qd[None, :]
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16),
                                        gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0))
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16),
                                       gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh + rc[None, :],
                                               mask=(rm < N)[:, None], other=0.0))
    lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    dq = gl.zeros([BM, HD], gl.float32, mma_o)
    dr = gl.zeros([BM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    slot = (pid_m * gl.num_programs(1) + pid_h) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_l))
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, rc,
              BN, DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi,
                  skn, kv_off, kn, pj, rc, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        if TB:
            band = n0 + BN > m0 - REL + 1
        else:
            band = False
        if band:                        # T before the scores: its 64 registers / thread are free again for qk
            t = warpgroup_mma(r_smem, pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            if DSB:     # only the band of t is read (ds has its own lag buffer): no mask
                t_smem.store(t)
            else:
                tb = gl.arange(0, LAGW, layout=gl.SliceLayout(0, mma_t))[None, :] - BN + \
                    gl.arange(0, BM, layout=gl.SliceLayout(1, mma_t))[:, None]
                t_smem.store(gl.where((tb >= 0) & (tb < BN), t, 0.0))
            gl.thread_barrier()
        if ASYNC:
            qk_tok = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False,
                                   is_async=True)
            dp_tok = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False,
                                   is_async=True)
            qk = warpgroup_mma_wait(1, deps=[qk_tok])
        else:
            qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        if LIM:
            valid = (dist >= 0) & (dist <= lim_m[:, None])
        else:
            valid = mask_m[:, None] & (offs_n < hi)[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
            if IS_SLIDING:
                valid = valid & (dist < WINDOW)
        qk = gl.where(valid, qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        if ASYNC:
            dp = warpgroup_mma_wait(0, deps=[dp_tok])
        else:
            dp = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        ds = p * (dp - delta[:, None])
        dsh = ds.to(gl.bfloat16)
        if DSB and band:    # before the dq wgmma: ds dies here (no barrier: the bias reads were of t_smem)
            view = d_smem._reinterpret(gl.bfloat16, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(dsh, acc_unpaired(BM, BN, NW), assert_trivial=True))
        if ASYNC:
            dsb = gl.convert_layout(dsh, a_o)
            dq_tok = warpgroup_mma(dsb, kb, dq, is_async=True)
        else:
            dq = warpgroup_mma(gl.convert_layout(dsh, a_o), kb, dq)
        if band:
            if not DSB:
                gl.thread_barrier()
                view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view.store(gl.convert_layout(ds, acc_unpaired(BM, BN, NW), assert_trivial=True))
            gl.thread_barrier()
            if ASYNC:
                dq, dsb = warpgroup_mma_wait(0, deps=[dq_tok, dsb])
            dr = warpgroup_mma(lag_smem.load(a_r).to(gl.bfloat16), pwb, dr)
            if DPH != 0:
                tt = lag_smem._reinterpret(lag_smem.dtype, [LAGW, BM], tt_l)
                for half in gl.static_range(2):
                    dph = warpgroup_mma(tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16), r_smem,
                                        gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                    if half == 0:
                        lag_c = m0 - n0 + BN - cj
                        lag_ok = ((lag_c >= 0) & (lag_c < REL))[:, None]
                        if DPH == 1:
                            # relaxed: dps is only read by a later kernel (the default acq_rel orders every atomic)
                            gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], dph + carry, mask=lag_ok,
                                          sem="relaxed")
                        else:
                            gl.store(dps_base + lag_c[:, None] * DR + cc[None, :], dph + carry, mask=lag_ok)
                    else:
                        carry = dph
        elif ASYNC:
            dq, dsb = warpgroup_mma_wait(0, deps=[dq_tok, dsb])
        gl.thread_barrier()
    cp.wait_group(0)
    if DPH == 1:
        lag_c = m0 - (hi - 1) // BN * BN - cj
        gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], carry,
                      mask=((lag_c >= 0) & (lag_c < REL))[:, None], sem="relaxed")
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], (dq * sm_scale).to(gl.bfloat16),
             mask=(om < N)[:, None])
    rm2 = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_r))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * srn + pid_h * srh + cc[None, :], dr.to(gl.bfloat16),
             mask=(rm2 < N)[:, None])


@gluon.jit
def _bwd_dq_kernel_a2(Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                      sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                      GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                      WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                      LAGW: gl.constexpr, NW: gl.constexpr, IM: gl.constexpr, QOV: gl.constexpr,
                      DPA: gl.constexpr, DQA: gl.constexpr, DPV: gl.constexpr = 0):
    """_bwd_dq_kernel_a1 at DSB=1, DPH=1, TB=1 with the latency hiding of sr-08's fwd (same math, same order):
    IM   interior tiles (every key valid for every row, ~88% of them) skip the per-element mask
    QOV  qk is async and the skewed bias is read from t while it runs
    DPA  dp is issued (async) right behind qk, and waited for after the softmax
    DQA  dq += ds k is async: it runs over the barrier and the dr operand load, waited for before the dr wgmma
    DPV  the dP atomics go out as red.v4.f32 over full 64 B rows (a layout change through smem) instead of the wgmma
         layout's v2 over half rows: half the atomic requests"""
    gl.static_assert(BM == 16 * NW)
    gl.static_assert(BM == BN)
    gl.static_assert(LAGW == 2 * BN)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, DR, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    at_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 * 4 // DR, DR // 4], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    # zeroed with 2-element (4 B) stores: the padded rows are only 4 B aligned (16 B stores: misaligned address)
    d_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, LAGW], st_l,
                                       gl.zeros([BM, LAGW], gl.bfloat16, gl.BlockedLayout([1, 2], [1, 32], [NW, 1],
                                                                                          [1, 0])))

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    # key n is valid for row m iff lo_m <= n <= hi_m (sr-08's form of gl2's mask); a tile with lo_max <= n0 and
    # n0 + BN <= m0 (and all rows < N) is valid everywhere
    lo_m = gl.maximum(ds_m, offs_m - (WINDOW - 1)) if IS_SLIDING else ds_m
    hi_m = gl.where(mask_m, offs_m, -1)
    lo_max = gl.max(lo_m, 0)
    hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)
    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, kv_l))
    qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    q_off = qm[:, None].to(gl.int64) * sqn + pid_h * sqh + qd[None, :]
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16),
                                        gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0))
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16),
                                       gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh + rc[None, :],
                                               mask=(rm < N)[:, None], other=0.0))
    lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0)
    dq = gl.zeros([BM, HD], gl.float32, mma_o)
    dr = gl.zeros([BM, DR], gl.float32, mma_r)
    carry = gl.zeros([BN, DR], gl.float32, mma_r)
    slot = (pid_m * gl.num_programs(1) + pid_h) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_l))
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, rc,
              BN, DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi,
                  skn, kv_off, kn, pj, rc, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:                        # only the band of t is read (ds has its own lag buffer): no mask
            t = warpgroup_mma(r_smem, pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            qk_tok = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False,
                                   is_async=True)
            if DPA:
                dp_tok = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                       use_acc=False, is_async=True)
            if QOV:
                view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
                if DPA:
                    qk = warpgroup_mma_wait(1, deps=[qk_tok])
                else:
                    qk = warpgroup_mma_wait(0, deps=[qk_tok])
            else:
                if DPA:
                    qk = warpgroup_mma_wait(1, deps=[qk_tok])
                else:
                    qk = warpgroup_mma_wait(0, deps=[qk_tok])
                view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                bias = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
            qk = qk * sm_scale + bias
        else:
            qk_tok = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False,
                                   is_async=True)
            if DPA:
                dp_tok = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                                       use_acc=False, is_async=True)
                qk = warpgroup_mma_wait(1, deps=[qk_tok])
            else:
                qk = warpgroup_mma_wait(0, deps=[qk_tok])
            qk = qk * sm_scale
        need_mask = (n0 < lo_max) | (n0 > hi_lim)
        if IM:
            if need_mask:
                offs_n = n0 + gl.arange(0, BN, layout=col_s)
                qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk,
                              -float("inf"))
        else:
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            qk = gl.where((offs_n[None, :] >= lo_m[:, None]) & (offs_n[None, :] <= hi_m[:, None]), qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        if DPA:
            dp = warpgroup_mma_wait(0, deps=[dp_tok])
        else:
            dp = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        ds = p * (dp - delta[:, None])
        dsh = ds.to(gl.bfloat16)
        if band:    # before the dq wgmma: ds dies here (no barrier: the bias reads were of t_smem)
            view = d_smem._reinterpret(gl.bfloat16, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(dsh, acc_unpaired(BM, BN, NW), assert_trivial=True))
        dsb = gl.convert_layout(dsh, a_o)
        if DQA:
            dq_tok = warpgroup_mma(dsb, kb, dq, is_async=True)
        else:
            dq = warpgroup_mma(dsb, kb, dq)
        if band:
            gl.thread_barrier()
            dra = d_smem.load(a_r)
            if DQA:
                dq, dsb = warpgroup_mma_wait(0, deps=[dq_tok, dsb])
            dr = warpgroup_mma(dra, pwb, dr)
            tt = d_smem._reinterpret(gl.bfloat16, [LAGW, BM], tt_l)
            for half in gl.static_range(2):
                dph = warpgroup_mma(tt.slice(half * BN, BN, dim=0).load(a_r), r_smem,
                                    gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                if half == 0:
                    # relaxed: dps is only read by a later kernel (the default acq_rel orders every atomic)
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
        elif DQA:
            dq, dsb = warpgroup_mma_wait(0, deps=[dq_tok, dsb])
        gl.thread_barrier()
    cp.wait_group(0)
    lag_c = m0 - (hi - 1) // BN * BN - cj
    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], carry,
                  mask=((lag_c >= 0) & (lag_c < REL))[:, None], sem="relaxed")
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], (dq * sm_scale).to(gl.bfloat16),
             mask=(om < N)[:, None])
    rm2 = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_r))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * srn + pid_h * srh + cc[None, :], dr.to(gl.bfloat16),
             mask=(rm2 < N)[:, None])
