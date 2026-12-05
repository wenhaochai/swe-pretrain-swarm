"""sr-53 group D: zero-spill SM90 Hopper Gluon band kernels for head_dim=128 (1.2B ladder shape).

Why stock gl2 / gl2h / gl2s bottleneck at HD=128 (BM=64, BN=64):
  1. Forward (`gl2` / `gl2h`, NW=4): computing `qk = q @ k^T` ([64,64] = 32 fp32 regs/thread) BEFORE
     `t = r @ P^T` ([64,128] = 64 fp32 regs/thread) holds `acc` (64) + `q` (32) + `qk` (32) + `t` (64) = 192
     accumulator/operand regs live simultaneously -> 255 regs/thread -> 1 CTA/SM (only 4 warps/SM, 50% warp limit).
     Fix (`_fwd_kernel_gl2h_tf`, NW=4): compute `t = r @ P^T` and store `t` to `t_smem` BEFORE `qk = q @ k^T`, plus
     `lim_m` single-register causal/doc/window bound -> ~222 regs/thread & 107.5 KiB smem -> 2 CTAs/SM (8 warps/SM),
     0 B spill!
  2. Backward dKV (`gl2` / `gl2h` / `gl2s`, NW=4): a single 4-warp warpgroup holding both `dk` [64,128] (64 regs)
     and `dv` [64,128] (64 regs) spills 240 B (`gl2s` splits dK and dV into 2 CTAs, recomputing every QK^T and rP^T
     wgmma twice and still spilling 84 B at 4 warps/SM).
     Fix (`_bwd_dkv_kernel_w8`, NW=8, warps_per_cta=[4, 2]): 2 warpgroups in 1 CTA split output columns 128 -> 2x64
     (dk: 32 regs, dv: 32 regs) and score columns 64 -> 2x32 (st: 16 regs, dpt: 16 regs) -> 189 regs/thread, 0 B spill,
     8 warps/SM (2x warp occupancy), single-pass QK^T & rP^T (0x score recompute), bijective 8B/16B cp.async!
  3. Backward dQ (`gl2` / `gl2h`, NW=4): 142 KiB smem forces 1 CTA/SM (4 warps/SM) and 255 regs + 24 B spill.
     Fix (`_bwd_dq_kernel_w8`, NW=8, warps_per_cta=[4, 2], maxnreg=240): 2 warpgroups split columns across HD (2x64),
     BN (2x32), LAGW (2x64), and DR (2x8) -> <=240 regs/thread, 0 B spill, 8 warps/SM (2x warp occupancy)!

Every product and fp32 accumulation order along the reduction axis (`HD`, `DR`, `BM`, `BN`) is identical to `gl2`:
splitting columns across `warps_per_cta=[4, 2]` partitions only independent output columns (`N` dimension of wgmma),
preserving the exact `K`-dimension reduction! Checked against `v3` on real inputs (`_gl_check`) before selection.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma

from sr72_attn_gl import acc_unpaired
from sr72_attn_gl2 import _dkv_fetch, _kv_fetch


@gluon.constexpr_function
def acc_unpaired_w8(BM, BN):
    # m64n(BN//2)k16 wgmma accumulator layout across warps_per_cta=[4, 2] with [0, 1] and [8, 0] swapped in reg_bases:
    # zero-cost register rename to/from mma_s (assert_trivial=True), while preventing 2-wide ld/st.shared.v2 on the
    # odd-word-strided (LAGW + 1 = 129 words) skewed view!
    return gl.DistributedLinearLayout(
        reg_bases=[[8, 0], [0, 1]] + [[0, 8 << i] for i in range((BN // 2).bit_length() - 4)],
        lane_bases=[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[16, 0], [32, 0], [0, BN // 2]],
        block_bases=[],
        shape=[BM, BN],
    )


@gluon.jit
def _fwd_kernel_gl2h_tf(Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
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
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_s))
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + pid_h * sqh +
                gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :], mask=(qm < N)[:, None], other=0.0)
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, a_t))
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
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
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, pc, BN,
              DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi, skn,
                  kv_off, kn, pj, pc, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        band = n0 + BN > m0 - REL + 1
        if band:
            # T computed and spilled cleanly to t_smem BEFORE qk so its 64 fp32 regs do not overlap qk's 32 fp32 regs
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
        qk = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(BM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        acc = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc)
        m_i = m_ij
        gl.thread_barrier()
    cp.wait_group(0)
    out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]
    om = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + pid_h * sqh + od[None, :], out.to(gl.bfloat16),
             mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + pid_h, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _fwd_kernel_gl2p_tf(Q, K, V, R, PB, SINK, DS, KVLO, OUT, LSE,
                        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                        GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, WINDOW: gl.constexpr,
                        IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr,
                        HP: gl.constexpr, NW: gl.constexpr):
    RM: gl.constexpr = HP * BM
    gl.static_assert(RM == 16 * NW)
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
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]],
                                                                 [RM, LAGW], [1, 0])

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = (pid_h * HP) // GQA
    m0 = pid_m * BM

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)

    ra = gl.arange(0, RM, layout=row_s)
    offs_m = m0 + ra % BM
    head_m = pid_h * HP + ra // BM
    mask_m = offs_m < N
    ds_m = gl.load(DS + offs_m, mask=mask_m, other=N)
    lim_m = offs_m - ds_m
    if IS_SLIDING:
        lim_m = gl.minimum(lim_m, WINDOW - 1)
    lim_m = gl.where(mask_m, lim_m, -1)

    qa = gl.arange(0, RM, layout=gl.SliceLayout(1, a_s))
    qm = m0 + qa % BM
    q = gl.load(Q + qm[:, None].to(gl.int64) * sqn + (pid_h * HP + qa // BM)[:, None] * sqh +
                gl.arange(0, HD, layout=gl.SliceLayout(0, a_s))[None, :], mask=(qm < N)[:, None], other=0.0)
    ta = gl.arange(0, RM, layout=gl.SliceLayout(1, a_t))
    rm = m0 + ta % BM
    r = gl.load(R + rm[:, None].to(gl.int64) * srn + (pid_h * HP + ta // BM)[:, None] * srh +
                gl.arange(0, DR, layout=gl.SliceLayout(0, a_t))[None, :], mask=(rm < N)[:, None], other=0.0)
    m_i = gl.load(SINK + offs_m.to(gl.int64) * ssn + head_m, mask=mask_m, other=0.0).to(gl.float32)
    l_i = gl.full([RM], 1.0, gl.float32, row_s)
    acc = gl.zeros([RM, HD], gl.float32, mma_o)
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    kn = gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_off = kn[:, None].to(gl.int64) * skn + kvh * skh + kd[None, :]
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pl))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pl))
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, pc, BN,
              DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi, skn,
                  kv_off, kn, pj, pc, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        band = n0 + BN > m0 - REL + 1
        if band:
            t = warpgroup_mma(r, pw_smem.index(buf).permute([1, 0]), gl.zeros([RM, LAGW], gl.float32, mma_t),
                              use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
        qk = warpgroup_mma(q, k_smem.index(buf).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
        m_ij = gl.maximum(m_i, gl.max(qk, 1))
        alpha = gl.exp(m_i - m_ij)
        p = gl.exp(qk - m_ij[:, None])
        l_i = l_i * alpha + gl.sum(p, 1)
        acc = acc * gl.convert_layout(alpha, gl.SliceLayout(1, mma_o))[:, None]
        acc = warpgroup_mma(gl.convert_layout(p.to(gl.bfloat16), a_o), v_smem.index(buf), acc)
        m_i = m_ij
        gl.thread_barrier()
    cp.wait_group(0)
    out = acc / gl.convert_layout(l_i, gl.SliceLayout(1, mma_o))[:, None]
    oa = gl.arange(0, RM, layout=gl.SliceLayout(1, mma_o))
    om = m0 + oa % BM
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    gl.store(OUT + om[:, None].to(gl.int64) * sqn + (pid_h * HP + oa // BM)[:, None] * sqh + od[None, :],
             out.to(gl.bfloat16), mask=(om < N)[:, None])
    gl.store(LSE + offs_m.to(gl.int64) * ssn + head_m, m_i + gl.log(l_i), mask=mask_m)


@gluon.jit
def _bwd_dkv_kernel_w8(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV,
                       sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                       GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                       WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                       LAGW: gl.constexpr, NW: gl.constexpr):
    gl.static_assert(NW == 8)
    gl.static_assert(BN == 64)
    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, BM // 2, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, HD // 2, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, LAGW // 2, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    # Bijective cp.async layouts for NW=8 (256 threads):
    # - ld_l [64, 128]: [1*2*8, 8*16*1] = [16, 128] per wave (4 waves x 16B cp.async.cg)
    # - r8_l [64, 16]:  [1*8*8, 4*4*1]  = [64, 16]  single wave (1 x 8B cp.async.ca, zero duplicate warp writes!)
    # - pw_l [128, 16]: [1*16*8, 8*2*1] = [128, 16] single wave (1 x 16B cp.async.cg)
    ld_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    r8_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 * 4 // DR, DR // 4], [NW, 1], [1, 0])
    pw_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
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
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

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
    lm = gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, r8_l))
    rc_r = gl.arange(0, DR, layout=gl.SliceLayout(0, r8_l))
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pw_l))
    pc_p = gl.arange(0, DR, layout=gl.SliceLayout(0, pw_l))
    n_it = gl.cdiv(hi - lo, BM) * GQA

    # Prefetch tile 0 into buffer 0
    qm0 = lo + lm
    q_off0 = qm0[:, None].to(gl.int64) * sqn + (pid_kv * GQA) * sqh + ld_d[None, :]
    cp.async_copy_global_to_shared(q_smem.index(0), Q + q_off0, mask=(qm0 < hi)[:, None])
    cp.async_copy_global_to_shared(do_smem.index(0), DO + q_off0, mask=(qm0 < hi)[:, None])
    rq0 = lo + rm
    cp.async_copy_global_to_shared(r_smem.index(0), R + rq0[:, None].to(gl.int64) * srn + (pid_kv * GQA) * srh + rc_r[None, :],
                                   mask=(rq0 < hi)[:, None])
    lag0 = lo - n0 + BN - pj
    cp.async_copy_global_to_shared(pw_smem.index(0), PB + lag0[:, None] * DR + pc_p[None, :],
                                   mask=((lag0 >= 0) & (lag0 < REL) & (lo < hi))[:, None])
    cp.commit_group()

    for it in range(0, n_it):
        buf = it % 2
        m0 = lo + (it // GQA) * BM
        h = pid_kv * GQA + it % GQA
        m_next = lo + ((it + 1) // GQA) * BM
        h_next = pid_kv * GQA + (it + 1) % GQA
        qmn = m_next + lm
        q_offn = qmn[:, None].to(gl.int64) * sqn + h_next * sqh + ld_d[None, :]
        cp.async_copy_global_to_shared(q_smem.index(1 - buf), Q + q_offn, mask=(qmn < hi)[:, None])
        cp.async_copy_global_to_shared(do_smem.index(1 - buf), DO + q_offn, mask=(qmn < hi)[:, None])
        rqn = m_next + rm
        cp.async_copy_global_to_shared(r_smem.index(1 - buf), R + rqn[:, None].to(gl.int64) * srn + h_next * srh + rc_r[None, :],
                                       mask=(rqn < hi)[:, None])
        lagn = m_next - n0 + BN - pj
        cp.async_copy_global_to_shared(pw_smem.index(1 - buf), PB + lagn[:, None] * DR + pc_p[None, :],
                                       mask=((lagn >= 0) & (lagn < REL) & (m_next < hi))[:, None])
        cp.commit_group()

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
        if band:
            t = warpgroup_mma(r_smem.index(buf), pw_smem.index(buf).permute([1, 0]),
                              gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            t_smem.store(t)
            gl.thread_barrier()
        st = warpgroup_mma(k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], vt_l).slice(LAGW - BN, BN, dim=0).load(mma_kt)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])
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
def _bwd_dq_kernel_w8(Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
                      sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
                      GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                      WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                      LAGW: gl.constexpr, NW: gl.constexpr):
    gl.static_assert(NW == 8)
    gl.static_assert(BM == 64)
    gl.static_assert(BM == BN)
    gl.static_assert(LAGW == 2 * BN)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, BN // 2, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, HD // 2, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, LAGW // 2, 16])
    mma_r: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, DR // 2, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    a_r: gl.constexpr = gl.DotOperandLayout(0, mma_r, 2)
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    r8_l: gl.constexpr = gl.BlockedLayout([1, 4], [32 * 4 // DR, DR // 4], [NW, 1], [1, 0])
    pw_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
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
    rm = m0 + gl.arange(0, BM, layout=gl.SliceLayout(1, r8_l))
    rc_r = gl.arange(0, DR, layout=gl.SliceLayout(0, r8_l))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [BM, DR], gl.NVMMASharedLayout(32, 16),
                                       gl.load(R + rm[:, None].to(gl.int64) * srn + pid_h * srh + rc_r[None, :],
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
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pw_l))
    pc_p = gl.arange(0, DR, layout=gl.SliceLayout(0, pw_l))
    _kv_fetch(K, V, PB, k_smem.index(0), v_smem.index(0), pw_smem.index(0), lo, m0, hi, skn, kv_off, kn, pj, pc_p, BN,
              DR, REL)
    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _kv_fetch(K, V, PB, k_smem.index(1 - buf), v_smem.index(1 - buf), pw_smem.index(1 - buf), n0 + BN, m0, hi, skn,
                  kv_off, kn, pj, pc_p, BN, DR, REL)
        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()
        kb = k_smem.index(buf)
        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:
            t = warpgroup_mma(r_smem, pwb.permute([1, 0]), gl.zeros([BM, LAGW], gl.float32, mma_t), use_acc=False)
            tb = (gl.arange(0, LAGW, layout=gl.SliceLayout(0, mma_t))[None, :] - BN +
                  gl.arange(0, BM, layout=gl.SliceLayout(1, mma_t))[:, None])
            t_smem.store(gl.where((tb >= 0) & (tb < BN), t, 0.0))
            gl.thread_barrier()
        qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired_w8(BM, BN)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (offs_n < hi)[None, :] & (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])
        dp = warpgroup_mma(do_smem, v_smem.index(buf).permute([1, 0]), gl.zeros([BM, BN], gl.float32, mma_s),
                           use_acc=False)
        ds = p * (dp - delta[:, None])
        dq = warpgroup_mma(gl.convert_layout(ds.to(gl.bfloat16), a_o), kb, dq)
        if band:
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [BM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(ds, acc_unpaired_w8(BM, BN), assert_trivial=True))
            gl.thread_barrier()
            dr = warpgroup_mma(t_smem.load(a_r).to(gl.bfloat16), pwb, dr)
            tt = t_smem._reinterpret(gl.float32, [LAGW, BM], tt_l)
            for half in gl.static_range(2):
                dph = warpgroup_mma(tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16), r_smem,
                                    gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False)
                if half == 0:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(dps_base + lag_c[:, None] * DR + cc[None, :], dph + carry,
                                  mask=((lag_c >= 0) & (lag_c < REL))[:, None], sem="relaxed")
                else:
                    carry = dph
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
