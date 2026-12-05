"""sr-72 group D: head_dim 128 variants of the sr72_attn_gl2 band kernels (same math).

  * _fwd_kernel_gl2h / _bwd_dq_kernel_gl2h / _bwd_dkv_kernel_gl2h: the gl2 kernels with the score mask built from one
    per-row bound (the largest valid lag, from the doc start or end, the window and N) instead of five [BM, BN] terms.
    Same mask, fewer live registers: at HD 128 the gl2 kernels sit at 255 registers and spill.
  * _bwd_dkv_kernel_gl2s: one CTA for dK and one for dV per (key tile, KV head). At HD 128 one CTA holding both
    [BN, 128] fp32 accumulators (64 registers / thread apiece) spills; here the scores are computed twice instead.
Every product and its fp32 accumulation order is the one of the gl2 kernels.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma

from sr72_attn_gl import acc_unpaired
from sr72_attn_gl2 import _dkv_fetch, _kv_fetch


@gluon.jit
def _fwd_kernel_gl2h(Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
                     sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                    IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                    NW: gl.constexpr):
    gl.static_assert(BM == 16 * NW)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    # largest valid lag of each query row (-1: none): key n is valid iff 0 <= m - n <= lim_m
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)
    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_s))
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + pid_h * sqh + gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :],
                mask=(qm < N)[:, None], other=0.0)
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh + gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :],
                mask=(rm < N)[:, None], other=0.0)
    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + pid_h, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([BM], 1.0, gl.float32, row_s)
    acc = gl.zeros([BM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    # tile 0 -> buffer 0
    cp.async_copy_global_to_shared(k_smem.index(0), K + lo.to(gl.int64) * skn + kv_off, mask=(lo + kn < hi)[:, None])
    cp.async_copy_global_to_shared(v_smem.index(0), V + lo.to(gl.int64) * skn + kv_off, mask=(lo + kn < hi)[:, None])
    lag = m0 - lo + BN - pj
    cp.async_copy_global_to_shared(pw_smem.index(0), PB + lag[:, None] * DR + pc[None, :],
                                   mask=((lag >= 0) & (lag < REL))[:, None])
    cp.commit_group()
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        nn = n0 + BN                    # prefetch the next tile into the other buffer (all masked past hi)
        cp.async_copy_global_to_shared(k_smem.index(1 - buf), K + nn.to(gl.int64) * skn + kv_off,
                                       mask=(nn + kn < hi)[:, None])
        cp.async_copy_global_to_shared(v_smem.index(1 - buf), V + nn.to(gl.int64) * skn + kv_off,
                                       mask=(nn + kn < hi)[:, None])
        lag = m0 - nn + BN - pj
        cp.async_copy_global_to_shared(pw_smem.index(1 - buf), PB + lag[:, None] * DR + pc[None, :],
                                       mask=((lag >= 0) & (lag < REL) & (nn < hi))[:, None])
        cp.commit_group()
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        kb = k_smem.index(buf)
        qk = warpgroup_mma(q, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if n0 + BN > m0 - REL + 1:
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        acc = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc)
        m_i = m_ij
        gl.thread_barrier()             # every warp is done with this tile's buffers and t_smem
    cp.wait_group(0)
    out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _bwd_dq_kernel_gl2h(Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                       sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                       GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                       WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                       LAGW: gl.constexpr, NW: gl.constexpr):
    # as sr72_attn_gl._bwd_dq_kernel_gl; K / V / Pwin of key tile n0 + BN are fetched while tile n0 computes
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

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    # largest valid lag of each query row (-1: none): key n is valid iff 0 <= m - n <= lim_m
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
        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:                        # T before the scores: its 64 registers / thread are free again for qk
            t = warpgroup_mma(r_smem, pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            tb = gl.arange(0, LAGW, layout=gl.SliceLayout(0, mma_t))[None, :] - BN + \
                gl.arange(0, BM, layout=gl.SliceLayout(1, mma_t))[:, None]
            t_smem.store(gl.where((tb >= 0) & (tb < BN), t, 0.0))
            gl.thread_barrier()
        qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        dp = warpgroup_mma(do_smem, v_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                           use_acc=False)
        ds = p * (dp - delta[:, None])
        dq = warpgroup_mma(gl.convert_layout(ds.to(gl.bfloat16), a_o), kb, dq)
        if band:
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(ds, acc_unpaired(BM, BN, NW), assert_trivial=True))
            gl.thread_barrier()
            dr = warpgroup_mma(t_smem.load(a_r).to(gl.bfloat16), pwb, dr)
            tt = t_smem._reinterpret(gl.float32, [LAGW, BM], tt_l)
            for half in gl.static_range(2):
                dph = warpgroup_mma(tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16), r_smem,
                                    gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                if half == 0:
                    lag_c = m0 - n0 + BN - cj
                    # relaxed: dps is only read by a later kernel (the default acq_rel orders every atomic)
                    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], dph + carry,
                                  mask=((lag_c >= 0) & (lag_c < REL))[:, None], sem="relaxed")
                else:
                    carry = dph
        gl.thread_barrier()
    cp.wait_group(0)
    lag_c = m0 - (hi - 1) // BN * BN - cj
    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], carry, mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                  sem="relaxed")
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], (dq * sm_scale).to(gl.bfloat16),
             mask=(om < N)[:, None])
    rm2 = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_r))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * srn + pid_h * srh + cc[None, :], dr.to(gl.bfloat16),
             mask=(rm2 < N)[:, None])


@gluon.jit
def _bwd_dkv_kernel_gl2h(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV,
                        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                        GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                        WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                        LAGW: gl.constexpr, NW: gl.constexpr):
    # as sr72_attn_gl._bwd_dkv_kernel_gl; q / do / r / Pwin of query tile it + 1 are fetched while tile it computes
    gl.static_assert(BN == 16 * NW)
    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW],
                                       gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW],
                                                                               [1, 0]))
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(K + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(V + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    lo = (n0 // BM) * BM
    hi = gl.load(QHI + pid_n)
    # one past the largest valid lag of each key row (<= 0: none): query m is valid iff 0 <= m - n < lim_n
    lim_n = gl.minimum(de_n, hi) - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW)
    lm = gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_l))
    n_it = gl.cdiv(hi - lo, BM) * GQA
    _dkv_fetch(Q, DO, R, PB, q_smem.index(0), do_smem.index(0), r_smem.index(0), pw_smem.index(0), lo, pid_kv * GQA,
               n0, hi, sqn, sqh, srn, srh, lm, ld_d, rm, rc, pj, BN, DR, REL, True)
    for it in range(0, n_it):
        buf = it % 2
        m0 = lo + (it // GQA) * BM
        h = pid_kv * GQA + it % GQA
        # next tile into the other buffer (an it + 1 == n_it fetch is fully masked: qm >= hi)
        _dkv_fetch(Q, DO, R, PB, q_smem.index(1 - buf), do_smem.index(1 - buf), r_smem.index(1 - buf),
                   pw_smem.index(1 - buf), lo + ((it + 1) // GQA) * BM, pid_kv * GQA + (it + 1) % GQA,
                   n0, hi, sqn, sqh, srn, srh, lm, ld_d, rm, rc, pj, BN, DR, REL, True)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        mask_m = offs_m < hi
        lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        band = n0 + BN > m0 - REL + 1
        if band:                        # T before the scores: its 64 registers / thread are free again for st
            t = warpgroup_mma(r_smem.index(buf), pw_smem.index(buf).permute([1, 0]),
                              gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
        st = warpgroup_mma(k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = (dist >= 0) & (dist < lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma(v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
        dst = pt * (dpt - delta[None, :])
        dv = warpgroup_mma(gl.convert_layout(pt.to(gl.bfloat16), a_o), dob, dv)
        dk = warpgroup_mma(gl.convert_layout(dst.to(gl.bfloat16), a_o), qb, dk)
        gl.thread_barrier()
    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=(on < N)[:, None])
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=(on < N)[:, None])


@gluon.jit
def _bwd_dkv_kernel_gl2s(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV,
                         sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                         GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                         WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                         LAGW: gl.constexpr, NW: gl.constexpr, THALF: gl.constexpr):
    # grid (cdiv(N, BN), KV, 2): program_id(2) == 0 -> dV, 1 -> dK
    if gl.program_id(2) == 0:
        _dkv_body(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV, sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                  GQA, HD, DR, REL, WINDOW, IS_SLIDING, BM, BN, LAGW, NW, False, THALF)
    else:
        _dkv_body(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV, sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                  GQA, HD, DR, REL, WINDOW, IS_SLIDING, BM, BN, LAGW, NW, True, THALF)


@gluon.jit
def _dkv_body(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV,
              sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
              GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
              WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
              LAGW: gl.constexpr, NW: gl.constexpr, DO_DK: gl.constexpr, THALF: gl.constexpr):
    gl.static_assert(BN == 16 * NW)
    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_h: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW],
                                       gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW],
                                                                               [1, 0]))
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(K + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    if DO_DK:
        v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                           gl.load(V + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    acc = gl.zeros([BN, HD], gl.float32, mma_o)
    lo = (n0 // BM) * BM
    hi = gl.load(QHI + pid_n)
    # one past the largest valid lag of each key row (<= 0: none): query m is valid iff 0 <= m - n < lim_n
    lim_n = gl.minimum(de_n, hi) - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW)
    lm = gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_l))
    n_it = gl.cdiv(hi - lo, BM) * GQA
    _dkv_fetch(Q, DO, R, PB, q_smem.index(0), do_smem.index(0), r_smem.index(0), pw_smem.index(0), lo, pid_kv * GQA,
               n0, hi, sqn, sqh, srn, srh, lm, ld_d, rm, rc, pj, BN, DR, REL, True)
    for it in range(0, n_it):
        buf = it % 2
        m0 = lo + (it // GQA) * BM
        h = pid_kv * GQA + it % GQA
        _dkv_fetch(Q, DO, R, PB, q_smem.index(1 - buf), do_smem.index(1 - buf), r_smem.index(1 - buf),
                   pw_smem.index(1 - buf), lo + ((it + 1) // GQA) * BM, pid_kv * GQA + (it + 1) % GQA,
                   n0, hi, sqn, sqh, srn, srh, lm, ld_d, rm, rc, pj, BN, DR, REL, True)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        mask_m = offs_m < hi
        lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        band = n0 + BN > m0 - REL + 1
        if band:
            if THALF:                   # T in two LAGW / 2 column halves: 32 instead of 64 registers / thread
                for hh in gl.static_range(2):
                    th = warpgroup_mma(r_smem.index(buf), pw_smem.index(buf).slice(hh * BN, BN, dim=0).permute([1, 0]),
                                       gl.zeros([BM, BN], gl.float32, mma_h), use_acc=False)
                    t_smem.slice(hh * BN, BN, dim=1).store(th)
            else:
                t = warpgroup_mma(r_smem.index(buf), pw_smem.index(buf).permute([1, 0]),
                                  gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
                t_smem.store(t)
            gl.thread_barrier()
        st = warpgroup_mma(k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = (dist >= 0) & (dist < lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        if DO_DK:
            delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
            dpt = warpgroup_mma(v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
            dst = pt * (dpt - delta[None, :])
            acc = warpgroup_mma(gl.convert_layout(dst.to(gl.bfloat16), a_o), qb, acc)
        else:
            acc = warpgroup_mma(gl.convert_layout(pt.to(gl.bfloat16), a_o), dob, acc)
        gl.thread_barrier()
    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    if DO_DK:
        gl.store(DK + o_ptr, (acc * sm_scale).to(gl.bfloat16), mask=(on < N)[:, None])
    else:
        gl.store(DV + o_ptr, acc.to(gl.bfloat16), mask=(on < N)[:, None])
