"""sr-72 group D: Gluon (sm_90 wgmma) band kernels for inkling_attn_fused, same math as sr72_attn_v3.

The band bias s[m, n] += r_m . P[m - n] is computed per tile as T = r @ Pwin^T ([BM, LAGW] fp32, one wgmma) and
moved onto the score tile through shared memory instead of tl.gather: T is stored with row stride LAGW + 2 and read
back through a view with row stride LAGW + 1, so view[a, c] = T[a, c - a] (the Transformer-XL rel-shift as an
address skew). Pwin row j holds lag m0 - n0 + BN - j; the score tile reads view columns [LAGW - BN, LAGW), i.e.
T[a, BN + b - a], lag m0 + a - n0 - b. The read lands directly in the wgmma accumulator layout of the score tile:
no shuffles, no layout conversion, the softmax stays in the mma layout. Both layouts add 4 more words after every
second row, which halves the bank conflicts of the store and of the read (2x the ideal wavefronts instead of 4x).
"""
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma


@gluon.constexpr_function
def acc_unpaired(BM, BN, NW):
    # the m64nBNk16 wgmma accumulator layout (BM = 16 * NW rows) with its first two register bases swapped: the same
    # elements per thread, so converting to the accumulator layout is free, but no 2-wide column vectors. The skewed
    # view's rows start at odd 4-byte words, where ld.shared.v2 would be misaligned.
    return gl.DistributedLinearLayout(
        reg_bases=[[8, 0], [0, 1]] + [[0, 8 << i] for i in range(BN.bit_length() - 4)],
        lane_bases=[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[16 << i, 0] for i in range(NW.bit_length() - 1)], block_bases=[], shape=[BM, BN])


@gluon.jit
def _skew_bias(r_op, P, m0, n0, t_smem, pw_smem, REL: gl.constexpr, DR: gl.constexpr, BM: gl.constexpr,
               BN: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr):
    """bias[a, b] = r[a] . P[m0 + a - n0 - b] (0 outside [0, REL)), in the score accumulator layout."""
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    pl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [NW, 1], [1, 0])
    lag = m0 - n0 + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pm = (lag >= 0) & (lag < REL)
    pw = gl.load(P + lag[:, None] * DR + gl.arange(0, DR, layout=gl.SliceLayout(0, pl))[None, :], mask=pm[:, None],
                 other=0.0)
    pw_smem.store(pw.to(gl.bfloat16))
    fence_async_shared()
    gl.thread_barrier()
    t = warpgroup_mma(r_op, pw_smem.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
    t_smem.store(t)
    gl.thread_barrier()
    ld_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    view = t_smem._reinterpret(gl.float32, [BM, LAGW], ld_l).slice(LAGW - BN, BN, dim=1)
    bias = gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
    return bias


@gluon.jit
def _fwd_kernel_gl(Q, K, V, R, P, SINK, DS, KVLO, OUT, LSE,
                   sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                   GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                   IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                   NOBIAS: gl.constexpr, PREFETCH: gl.constexpr, NW: gl.constexpr):
    gl.static_assert(BM == 16 * NW)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_s: gl.constexpr = gl.DotOperandLayout(0, mma_s, 2)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_t: gl.constexpr = gl.DotOperandLayout(0, mma_t, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW],
                                       gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW],
                                                                               [1, 0]))

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    ds_max = gl.max(ds_m, 0)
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
    if PREFETCH:
        k = gl.load(K + lo * skn + kv_off, mask=(lo + kn < hi)[:, None], other=0.0)
        v = gl.load(V + lo * skn + kv_off, mask=(lo + kn < hi)[:, None], other=0.0)
    for n0 in range(lo, hi, BN):
        if not PREFETCH:
            k = gl.load(K + n0 * skn + kv_off, mask=(n0 + kn < hi)[:, None], other=0.0)
            v = gl.load(V + n0 * skn + kv_off, mask=(n0 + kn < hi)[:, None], other=0.0)
        k_smem.store(k)
        v_smem.store(v)
        if PREFETCH:
            nn = n0 + BN
            k = gl.load(K + nn.to(gl.int64) * skn + kv_off, mask=(nn + kn < hi)[:, None], other=0.0)
            v = gl.load(V + nn.to(gl.int64) * skn + kv_off, mask=(nn + kn < hi)[:, None], other=0.0)
        fence_async_shared()
        gl.thread_barrier()
        qk = warpgroup_mma(q, k_smem.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if not NOBIAS:
            if n0 + BN > m0 - REL + 1:
                qk = qk + _skew_bias(r, P, m0, n0, t_smem, pw_smem, REL, DR, BM, BN, LAGW, NW)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & (offs_n < hi)[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        acc = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem, acc)
        m_i = m_ij
    out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _bwd_dkv_kernel_gl(Q, K, V, R, P, DO, LSE, DELTA, DE, QHI, DK, DV,
                       sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                       GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                       WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                       LAGW: gl.constexpr, NOBIAS: gl.constexpr, PREFETCH: gl.constexpr, NW: gl.constexpr):
    # transposed scores: sT[b, a] = k_b . q_a (keys as the wgmma M dimension), so dv += pT @ do and dk += dsT @ q take
    # pT / dsT straight from registers
    gl.static_assert(BN == 16 * NW)
    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, LAGW, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    pl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [NW, 1], [1, 0])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW],
                                       gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW],
                                                                               [1, 0]))
    # bias^T[b, a] = T[a, BN + b - a]: the skewed view with the row (key) dimension contiguous
    vt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, ld_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    # k, v stay in shared memory (wgmma A from smem): as register operands the bias path spills
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(K + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(V + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    lo = (n0 // BM) * BM
    hi = gl.load(QHI + pid_n)
    lm = gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    n_it = gl.cdiv(hi - lo, BM) * GQA
    for it in range(0, n_it):
        m0 = lo + (it // GQA) * BM
        h = pid_kv * GQA + it % GQA
        qm = m0 + lm
        q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + h * sqh + ld_d[None, :], mask=(qm < hi)[:, None], other=0.0)
        do = gl.load(DO + qm[:, None].to(gl.int64) * sqn + h * sqh + ld_d[None, :], mask=(qm < hi)[:, None], other=0.0)
        q_smem.store(q)
        do_smem.store(do)
        band = (n0 + BN > m0 - REL + 1) and (not NOBIAS)
        if band:
            rq = m0 + rm
            rr = gl.load(R + rq[:, None].to(gl.int64) * srn + h * srh + rc[None, :], mask=(rq < hi)[:, None], other=0.0)
            r_smem.store(rr)
            lag = m0 - n0 + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
            pw = gl.load(P + lag[:, None] * DR + gl.arange(0, DR, layout=gl.SliceLayout(0, pl))[None, :],
                         mask=((lag >= 0) & (lag < REL))[:, None], other=0.0)
            pw_smem.store(pw.to(gl.bfloat16))
        fence_async_shared()
        gl.thread_barrier()
        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        mask_m = offs_m < hi
        lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        st = warpgroup_mma(k_smem, q_smem.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
        st = st * sm_scale
        if band:
            t = warpgroup_mma(r_smem, pw_smem.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & mask_n[:, None] & (offs_m[None, :] < de_n[:, None]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma(v_smem, do_smem.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
        dst = pt * (dpt - delta[None, :])
        dv = warpgroup_mma(gl.convert_layout(pt.to(gl.bfloat16), a_o), do_smem, dv)
        dk = warpgroup_mma(gl.convert_layout(dst.to(gl.bfloat16), a_o), q_smem, dk)
        gl.thread_barrier()
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=(on < N)[:, None])
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=(on < N)[:, None])


@gluon.jit
def _bwd_dq_kernel_gl(Q, K, V, R, P, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                      sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                      GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                      WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                      LAGW: gl.constexpr, PREFETCH: gl.constexpr, NW: gl.constexpr):
    # bias gradient (as sr72_attn_v3 "tile", DP_MODE 1): ds is written through the skewed view (the inverse rel-shift),
    # dT[a, j] = ds[a, j - BN + a] is read back in the plain layout; dr += dT @ Pwin, and d rel_proj for lag
    # m0 - n0 + BN - j by dT^T @ r in two BN-row halves: rows [0, BN) are final once the tile is done (with the carry
    # from the previous tile), rows [BN, 2 BN) are the next tile's rows [0, BN).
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
    pl: gl.constexpr = gl.BlockedLayout([1, 4], [8, 4], [NW, 1], [1, 0])
    row_s: gl.constexpr = gl.SliceLayout(1, mma_s)
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4]], [BM, LAGW], [1, 0])
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, BM], [0, 1])

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = pid_h // GQA
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)

    offs_m = m0 + gl.arange(0, BM, layout=row_s)
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    # q, do (wgmma A operands) stay in shared memory: as register operands the bias path spills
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
    # index tensors of dT (rows a, lag columns j) and dT^T halves (rows j, columns a) in their wgmma operand layouts
    ta = gl.arange(0, BM, layout=gl.SliceLayout(1, a_r))
    tj = gl.arange(0, BN, layout=gl.SliceLayout(0, a_r))
    hj = gl.arange(0, BN, layout=gl.SliceLayout(1, a_r))
    ha = gl.arange(0, BM, layout=gl.SliceLayout(0, a_r))
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)
    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    for n0 in range(lo, hi, BN):
        k_smem.store(gl.load(K + n0.to(gl.int64) * skn + kv_off, mask=(n0 + kn < hi)[:, None], other=0.0))
        v_smem.store(gl.load(V + n0.to(gl.int64) * skn + kv_off, mask=(n0 + kn < hi)[:, None], other=0.0))
        band = n0 + BN > m0 - REL + 1
        if band:
            lag = m0 - n0 + BN - gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
            pw = gl.load(P + lag[:, None] * DR + gl.arange(0, DR, layout=gl.SliceLayout(0, pl))[None, :],
                         mask=((lag >= 0) & (lag < REL))[:, None], other=0.0)
            pw_smem.store(pw.to(gl.bfloat16))
        fence_async_shared()
        gl.thread_barrier()
        qk = warpgroup_mma(q_smem, k_smem.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            t = warpgroup_mma(r_smem, pw_smem.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = mask_m[:, None] & (offs_n < hi)[None, :] & (offs_n[None, :] >= ds_m[:, None]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
        qk = gl.where(valid, qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        dp = warpgroup_mma(do_smem, v_smem.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        ds = p * (dp - delta[:, None])
        dq = warpgroup_mma(gl.convert_layout(ds.to(gl.bfloat16), a_o), k_smem, dq)
        if band:
            gl.thread_barrier()                       # every warp has read its bias from t_smem
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(ds, acc_unpaired(BM, BN, NW), assert_trivial=True))
            gl.thread_barrier()
            # cells of t_smem that ds did not overwrite hold this tile's T: keep only b = j - BN + a in [0, BN)
            # and lags in [0, REL) (as v3's inv_ok & pm)
            for half in gl.static_range(2):        # dr += dT @ Pwin in two BN-column halves (registers)
                j = half * BN + tj
                lag_t = m0 - n0 + BN - j
                bb = j[None, :] - BN + ta[:, None]
                dt = t_smem.slice(half * BN, BN, dim=1).load(a_r)
                dt = gl.where((bb >= 0) & (bb < BN) & ((lag_t >= 0) & (lag_t < REL))[None, :], dt, 0.0)
                dr = warpgroup_mma(dt.to(gl.bfloat16), pw_smem.slice(half * BN, BN, dim=0), dr)
            tt = t_smem._reinterpret(gl.float32, [LAGW, BM], tt_l)
            for half in gl.static_range(2):
                j = half * BN + hj
                lag_h = m0 - n0 + BN - j
                bh = j[:, None] - BN + ha[None, :]
                dth = tt.slice(half * BN, BN, dim=0).load(a_r)
                dth = gl.where((bh >= 0) & (bh < BN) & ((lag_h >= 0) & (lag_h < REL))[:, None], dth, 0.0)
                dph = warpgroup_mma(dth.to(gl.bfloat16), r_smem, gl.zeros([BN, DR], gl.float32, mma_r),
                                    use_acc=False)
                if half == 0:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], dph + carry,
                                  mask=((lag_c >= 0) & (lag_c < REL))[:, None])
                else:
                    carry = dph
        gl.thread_barrier()
    # the last tile's second half (lags m0 - n_last - [0, BN), the lag-0 diagonal included) is final now
    lag_c = m0 - (hi - 1) // BN * BN - cj
    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], carry, mask=((lag_c >= 0) & (lag_c < REL))[:, None])
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(DQ + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], (dq * sm_scale).to(gl.bfloat16),
             mask=(om < N)[:, None])
    rm2 = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_r))
    gl.store(DR_OUT + rm2[:, None].to(gl.int64) * srn + pid_h * srh + cc[None, :], dr.to(gl.bfloat16),
             mask=(rm2 < N)[:, None])
