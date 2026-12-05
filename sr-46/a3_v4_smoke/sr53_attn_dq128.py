"""Area A2 Part A (sr-53): 2-CTA/SM zero-spill Gluon backward dQ+dR+dP kernels for head_dim=128 (1.2B).

Root bottleneck in sr72_attn_gl2h._bwd_dq_kernel_gl2h (2.77 ms at N=32,768, H=16, KV=4, hd=128):
  - q_smem (16 KiB) + do_smem (16 KiB) + k_smem (32 KiB) + v_smem (32 KiB) + pw_smem (8 KiB) + t_smem (33 KiB) +
    r_smem (2 KiB) = 139.0 KiB > 112.5 KiB SM90 2-CTA/SM dynamic SMEM limit -> trapped at 1 CTA/SM = 4 warps/SM,
    plus register spill on full-width [64, 128] t_smem WGMMA / loads.
  - Meanwhile _bwd_dq_kernel_w8 (3.03 ms) paid a cross-warpgroup SMEM exchange + bar.sync every tile on
    gl.convert_layout(ds, a_o) due to warps_per_cta=[4, 2].

Exact-math kernels in this module (fp32 softmax/accumulators, bf16 MMA operands, bit-identical op math):
  A. _bwd_dq_kernel_2cta_kvring (HP in {1, 2, 4}, NW=4):
     - Keeps q_smem (16 KiB) and do_smem (16 KiB) in SMEM and ring-buffers K and V in a single shared kv_smem
       [2, 64, 128] (32 KiB vs 64 KiB) -> 109,568 B = 107.00 KiB <= 112.50 KiB -> 2 CTAs/SM = 8 warps/SM.
     - Splits r_smem @ pwb^T and t_smem @ pwb across both halves and stores ds to t_smem before dq = ds_bf16 @ kb
       so the 32-reg fp32 ds tensor dies early -> 0 B spill at HP in {2, 4} (8 B at HP=1).
     - H0_OFF = BN - BM dead-column pruning (-50% / -75% on half-0 th0/dr0 WGMMA & PB fetches) and 2x / 4x fewer DPS
       global atomics.
  B. _bwd_dq_kernel_2cta_pipe (HP in {1, 2, 4}, NW=4):
     - Adds asynchronous WGMMA + SFU overlap: issues dp_tok = warpgroup_mma(do_smem, vb^T, ..., is_async=True) and
       executes all 32 SFU MUFU.EX2 ops (p = gl.exp(qk)) concurrently with dP Tensor Core MMA.
     - Non-stalling 2-group PB + K cp.async pipeline: separates V[n0] and PB[n0+BN] commit groups so cp.wait_group(1)
       waits only for V[n0] while PB[n0+BN] stays in flight across the entire loop body.
     - GQA + sliding-window L1/L2 CTA swizzle (grid = (cdiv(N, BM) * (GQA // HP), KV)): co-schedules sibling GQA
       head-groups and consecutive query blocks sharing 94% overlapping K/V sliding-window tiles.
     - Verified via ptxas -v -arch=sm_90a: 109,568 B (107.00 KiB -> 2 CTAs/SM) and 0 B stack / 0 B spill at HP in {2, 4}.
  C. _bwd_dq_kernel_2cta_tma (HP in {1, 2, 4}, NW=4):
     - Hopper 2D TMA (TensorDescriptor + 3-group mbarrier) for K, V, and PB_rev = P.flip(0), eliminating per-tile
       cp.async LSU instructions, int64 address math, and fence_async_shared() inside the loop, while overlapping
       PB[nn] across 8 WGMMAs, K[nn] across 6 WGMMAs, V[n0] across 3 WGMMAs, mask ALU with async qk_tok, and SFU
       gl.exp(qk) with async dp_tok, plus compile-time ALL_BAND branch elimination on sliding layers (15/18 of 1.2B).
     - Verified via ptxas -v -arch=sm_90a: 109,616 B (107.05 KiB -> 2 CTAs/SM) and 0 B stack / 0 B spill at HP in {1, 2, 4}
       on sliding layers (and HP in {2, 4} on full layers; 4 B at HP=1 full).
  D. _bwd_dq_kernel_2cta_tma_pipe (HP in {2, 4}, NW=4):
     - Split 2D TMA PB descriptors (desc_pb0 [BM, 16] + desc_pb1 [BN, 16], -25% to -37.5% PB TMA bytes) + overlapped
       epilogue WGMMA pipeline (107.05-109.05 KiB -> 2 CTAs/SM, 0 B spill).
  E. _bwd_dq_kernel_1cta_w8_tmap (HP in {2, 4}, NW=8, RM=128):
     - 1-CTA/SM 8-warp M-stacked ([8, 1]) 2D-TMA-pipelined kernel: halves CTA count (8,192 -> 4,096 at 1.2B N=32K -> -48.6%
       to -50.0% K & V L2->SMEM TMA traffic), decouples k_smem[2, 64, 128] + v_smem[2, 64, 128] within 204.05-206.05 KiB
       <= 227 KiB SMEM for full 1-iteration PB+K+V TMA prefetch, and fuses dph0+dph1+carry into one [128, 128]x[128, 16]
       dph WGMMA (0 B stack / 0 B spill across all 6 SM90a specializations).
"""
import torch
import triton.experimental.gluon as gluon
import triton.experimental.gluon.language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from sr72_attn_gl import acc_unpaired


@gluon.jit
def _k_or_v_fetch(PTR, dst, n0, hi, skn, kv_off, kn):
    cp.async_copy_global_to_shared(dst, PTR + n0.to(gl.int64) * skn + kv_off, mask=(n0 + kn < hi)[:, None])


@gluon.jit
def _pw_fetch(PB, pw_dst, n0, m0, hi, pj, pc, H0_OFF: gl.constexpr, BN: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr):
    lag = m0 - n0 + BN - pj
    cp.async_copy_global_to_shared(
        pw_dst,
        PB + lag[:, None] * DR + pc[None, :],
        mask=((pj >= H0_OFF) & (lag >= 0) & (lag < REL) & (n0 < hi))[:, None],
    )


@gluon.jit
def _bwd_dq_kernel_2cta_kvring(
    Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    gl.static_assert(NW == 4)
    gl.static_assert(RM == 64)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    gl.static_assert(GQA % HP == 0)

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
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    pid_m = gl.program_id(0)
    pid_h = gl.program_id(1)
    kvh = (pid_h * HP) // GQA
    m0 = pid_m * BM

    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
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

    kb = kv_smem.index(0)
    vb = kv_smem.index(1)

    _k_or_v_fetch(K, kb, lo, hi, skn, kv_off, kn)
    _pw_fetch(PB, pw_smem.index(0), lo, m0, hi, pj, rc, H0_OFF, BN, DR, REL)
    cp.commit_group()

    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _k_or_v_fetch(V, vb, n0, hi, skn, kv_off, kn)
        _pw_fetch(PB, pw_smem.index(1 - buf), n0 + BN, m0, hi, pj, rc, H0_OFF, BN, DR, REL)
        cp.commit_group()

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:
            th0 = warpgroup_mma(
                r_smem,
                pwb.slice(H0_OFF, BM, dim=0).permute([1, 0]),
                gl.zeros([RM, BM], gl.float32, mma_s0),
                use_acc=False,
            )
            tb0 = (
                (H0_OFF - BN)
                + gl.arange(0, BM, layout=col_s0)[None, :]
                + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
            )
            t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))

            th1 = warpgroup_mma(
                r_smem,
                pwb.slice(BN, BN, dim=0).permute([1, 0]),
                gl.zeros([RM, BN], gl.float32, mma_s),
                use_acc=False,
            )
            tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (offs_m - m0)[:, None]
            t_smem.slice(BN, BN, dim=1).store(gl.where((tb1 >= 0) & (tb1 < BN), th1, 0.0))
            gl.thread_barrier()

        qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)
        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf"))
        p = gl.exp(qk - lse[:, None])

        cp.wait_group(0)
        fence_async_shared()
        gl.thread_barrier()

        dp = warpgroup_mma(do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
        ds = p * (dp - delta[:, None])
        ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)
        if band:
            gl.thread_barrier()
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))

        dq = warpgroup_mma(ds_bf16, kb, dq)

        gl.thread_barrier()
        _k_or_v_fetch(K, kb, n0 + BN, hi, skn, kv_off, kn)
        cp.commit_group()

        if band:
            tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
            dr = warpgroup_mma(
                t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16),
                pwb.slice(H0_OFF, BM, dim=0),
                dr,
            )
            dr = warpgroup_mma(
                t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16),
                pwb.slice(BN, BN, dim=0),
                dr,
            )
            for half in gl.static_range(2):
                dph = warpgroup_mma(
                    tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if half == 0:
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

    cp.wait_group(0)
    if hi > lo:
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
def _k_or_v_fetch_p(PTR, dst, n0, hi, skn, kvh, skh, BN: gl.constexpr, HD: gl.constexpr, NW: gl.constexpr):
    kv_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // HD, HD // 8], [NW, 1], [1, 0])
    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    cp.async_copy_global_to_shared(
        dst,
        PTR + kvh * skh + kn[:, None].to(gl.int64) * skn + kd[None, :],
        mask=(kn < hi)[:, None],
    )


@gluon.jit
def _pw_fetch_p(
    PB, pw_dst, n0, m0, hi,
    H0_OFF: gl.constexpr, BN: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr, LAGW: gl.constexpr, NW: gl.constexpr,
):
    rl_l: gl.constexpr = gl.BlockedLayout([1, 8], [32 * 8 // DR, DR // 8], [NW, 1], [1, 0])
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, rl_l))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    lag = m0 - n0 + BN - pj
    cp.async_copy_global_to_shared(
        pw_dst,
        PB + lag[:, None] * DR + pc[None, :],
        mask=((pj >= H0_OFF) & (lag >= 0) & (lag < REL) & (n0 < hi))[:, None],
    )


@gluon.jit
def _bwd_dq_kernel_2cta_pipe(
    Q, K, V, R, PB, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    G_PACK: gl.constexpr = GQA // HP
    gl.static_assert(NW == 4)
    gl.static_assert(RM == 64)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    gl.static_assert(GQA % HP == 0)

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
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    # GQA + sliding-window L1/L2 swizzle: grid = (cdiv(N, BM) * G_PACK, KV)
    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    n_h = gl.num_programs(1) * G_PACK
    m0 = pid_m * BM

    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    t_smem = gl.allocate_shared_memory(gl.float32, [RM, LAGW], st_l)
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
    slot = (pid_m * n_h + pid_h) % n_slots
    dps_base = DPS + slot * (REL * DR)
    cj = gl.arange(0, BN, layout=gl.SliceLayout(1, mma_r))
    cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    kb = kv_smem.index(0)
    vb = kv_smem.index(1)

    _pw_fetch_p(PB, pw_smem.index(0), lo, m0, hi, H0_OFF, BN, DR, REL, LAGW, NW)
    cp.commit_group()
    _k_or_v_fetch_p(K, kb, lo, hi, skn, kvh, skh, BN, HD, NW)
    cp.commit_group()

    for n0 in range(lo, hi, BN):
        buf = ((n0 - lo) // BN) % 2
        _k_or_v_fetch_p(V, vb, n0, hi, skn, kvh, skh, BN, HD, NW)
        cp.commit_group()
        _pw_fetch_p(PB, pw_smem.index(1 - buf), n0 + BN, m0, hi, H0_OFF, BN, DR, REL, LAGW, NW)
        cp.commit_group()

        cp.wait_group(2)
        fence_async_shared()
        gl.thread_barrier()

        pwb = pw_smem.index(buf)
        band = n0 + BN > m0 - REL + 1
        if band:
            th0 = warpgroup_mma(
                r_smem,
                pwb.slice(H0_OFF, BM, dim=0).permute([1, 0]),
                gl.zeros([RM, BM], gl.float32, mma_s0),
                use_acc=False,
            )
            tb0 = (
                (H0_OFF - BN)
                + gl.arange(0, BM, layout=col_s0)[None, :]
                + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
            )
            t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))

            th1 = warpgroup_mma(
                r_smem,
                pwb.slice(BN, BN, dim=0).permute([1, 0]),
                gl.zeros([RM, BN], gl.float32, mma_s),
                use_acc=False,
            )
            tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
            t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
            gl.thread_barrier()

        qk = warpgroup_mma(q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False)
        qk = qk * sm_scale
        if band:
            view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

        offs_n = n0 + gl.arange(0, BN, layout=col_s)
        dist = offs_m[:, None] - offs_n[None, :]
        valid = (dist >= 0) & (dist <= lim_m[:, None])
        qk = gl.where(valid, qk, -float("inf")) - lse[:, None]

        cp.wait_group(1)
        fence_async_shared()
        gl.thread_barrier()

        dp_tok = warpgroup_mma(
            do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])

        ds = p * (dp - delta[:, None])
        ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)
        if band:
            gl.thread_barrier()
            view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))

        dq = warpgroup_mma(ds_bf16, kb, dq)

        gl.thread_barrier()
        _k_or_v_fetch_p(K, kb, n0 + BN, hi, skn, kvh, skh, BN, HD, NW)
        cp.commit_group()

        if band:
            tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
            dr = warpgroup_mma(
                t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16),
                pwb.slice(H0_OFF, BM, dim=0),
                dr,
            )
            dr = warpgroup_mma(
                t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16),
                pwb.slice(BN, BN, dim=0),
                dr,
            )
            for half in gl.static_range(2):
                dph = warpgroup_mma(
                    tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if half == 0:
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

    cp.wait_group(0)
    if hi > lo:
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


def _make_dq_tma_descs(k: torch.Tensor, v: torch.Tensor, P: torch.Tensor, BN: int, rel_ext: int):
    N, KV, HD = k.shape
    DR = P.shape[-1]
    if k.stride(1) != HD or k.stride(2) != 1 or (k.stride(0) * 2) % 16 != 0 or (k.data_ptr() % 16) != 0:
        k = k.contiguous()
    if v.stride(1) != HD or v.stride(2) != 1 or (v.stride(0) * 2) % 16 != 0 or (v.data_ptr() % 16) != 0:
        v = v.contiguous()
    pb_rev = P.flip(0).to(torch.bfloat16).contiguous()
    desc_k = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_v = TensorDescriptor(v, [N, KV * HD], [v.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_pb = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [2 * BN, DR], gl.NVMMASharedLayout(32, 16))
    return desc_k, desc_v, desc_pb


@gluon.jit
def _bwd_dq_kernel_2cta_tma(
    Q, desc_k, desc_v, R, desc_pb, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = LAGW * DR * 2
    gl.static_assert(NW == 4)
    gl.static_assert(RM == 64)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    gl.static_assert(GQA % HP == 0)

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
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    n_h = gl.num_programs(1) * G_PACK
    m0 = pid_m * BM
    kv_col = kvh * HD

    kv_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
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
    slot = (pid_m * n_h + pid_h) % n_slots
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
    mbarrier.expect(bars_p.index(0), TX_P, pred=has_first)
    tma.async_copy_global_to_shared(
        desc_pb, [REL - 1 - m0 + lo - BN, 0], bars_p.index(0), pw_smem.index(0), pred=has_first
    )

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        nbuf = 1 - buf
        nn = n0 + BN
        has_next = nn < hi

        mbarrier.expect(bars_v.index(buf), TX_V)
        tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bars_v.index(buf), vb)
        mbarrier.expect(bars_p.index(nbuf), TX_P, pred=has_next)
        tma.async_copy_global_to_shared(
            desc_pb, [REL - 1 - m0 + nn - BN, 0], bars_p.index(nbuf), pw_smem.index(nbuf), pred=has_next
        )

        mbarrier.wait(bars_p.index(buf), phase=phase)
        pwb = pw_smem.index(buf)

        if ALL_BAND:
            th0 = warpgroup_mma(
                r_smem, pwb.slice(H0_OFF, BM, dim=0).permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False
            )
            tb0 = (
                (H0_OFF - BN)
                + gl.arange(0, BM, layout=col_s0)[None, :]
                + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
            )
            t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))

            th1 = warpgroup_mma(
                r_smem, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False
            )
            tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
            t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
            gl.thread_barrier()

            mbarrier.wait(bars_k.index(buf), phase=phase)
            qk_tok = warpgroup_mma(
                q_smem, kb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
            )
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
                    r_smem, pwb.slice(H0_OFF, BM, dim=0).permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False
                )
                tb0 = (
                    (H0_OFF - BN)
                    + gl.arange(0, BM, layout=col_s0)[None, :]
                    + (gl.arange(0, RM, layout=gl.SliceLayout(1, mma_s0)) % BM)[:, None]
                )
                t_smem.slice(H0_OFF, BM, dim=1).store(gl.where((tb0 >= 0) & (tb0 < BN), th0, 0.0))

                th1 = warpgroup_mma(
                    r_smem, pwb.slice(BN, BN, dim=0).permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False
                )
                tb1 = gl.arange(0, BN, layout=col_s)[None, :] + (gl.arange(0, RM, layout=row_s) % BM)[:, None]
                t_smem.slice(BN, BN, dim=1).store(gl.where(tb1 < BN, th1, 0.0))
                gl.thread_barrier()

            mbarrier.wait(bars_k.index(buf), phase=phase)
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

        mbarrier.wait(bars_v.index(buf), phase=phase)
        dp_tok = warpgroup_mma(
            do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])

        ds = p * (dp - delta[:, None])
        ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)
        if ALL_BAND or (n0 + BN > m0 - REL + 1):
            gl.thread_barrier()
            view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))

        dq = warpgroup_mma(ds_bf16, kb, dq)

        gl.thread_barrier()
        mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
        tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)

        if ALL_BAND:
            tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
            dr = warpgroup_mma(
                t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16),
                pwb.slice(H0_OFF, BM, dim=0),
                dr,
            )
            dr = warpgroup_mma(
                t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16),
                pwb.slice(BN, BN, dim=0),
                dr,
            )
            for half in gl.static_range(2):
                dph = warpgroup_mma(
                    tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
                if half == 0:
                    lag_c = m0 - n0 + BN - cj
                    gl.atomic_add(
                        dps_base + lag_c[:, None] * DR + cc[None, :],
                        dph + carry,
                        mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                        sem="relaxed",
                    )
                else:
                    carry = dph
        else:
            if n0 + BN > m0 - REL + 1:
                tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
                dr = warpgroup_mma(
                    t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16),
                    pwb.slice(H0_OFF, BM, dim=0),
                    dr,
                )
                dr = warpgroup_mma(
                    t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16),
                    pwb.slice(BN, BN, dim=0),
                    dr,
                )
                for half in gl.static_range(2):
                    dph = warpgroup_mma(
                        tt.slice(half * BN, BN, dim=0).load(a_r).to(gl.bfloat16),
                        r_smem,
                        gl.zeros([BN, DR], gl.float32, mma_r),
                        use_acc=False,
                    )
                    if half == 0:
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

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

    if hi > lo:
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


def _make_dq_tmap_descs(k: torch.Tensor, v: torch.Tensor, P: torch.Tensor, BM: int, BN: int, rel_ext: int):
    N, KV, HD = k.shape
    DR = P.shape[-1]
    if k.stride(1) != HD or k.stride(2) != 1 or (k.stride(0) * 2) % 16 != 0 or (k.data_ptr() % 16) != 0:
        k = k.contiguous()
    if v.stride(1) != HD or v.stride(2) != 1 or (v.stride(0) * 2) % 16 != 0 or (v.data_ptr() % 16) != 0:
        v = v.contiguous()
    pb_rev = P.flip(0).to(torch.bfloat16).contiguous()
    desc_k = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_v = TensorDescriptor(v, [N, KV * HD], [v.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_pb0 = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [BM, DR], gl.NVMMASharedLayout(32, 16))
    desc_pb1 = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [BN, DR], gl.NVMMASharedLayout(32, 16))
    return desc_k, desc_v, desc_pb0, desc_pb1


@gluon.jit
def _bwd_dq_kernel_2cta_tma_pipe(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = (BM + BN) * DR * 2
    gl.static_assert(NW == 4)
    gl.static_assert(RM == 64)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    gl.static_assert(GQA % HP == 0)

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
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, RM], [0, 1])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    n_h = gl.num_programs(1) * G_PACK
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
    slot = (pid_m * n_h + pid_h) % n_slots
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
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

        qk = gl.where(valid, qk, -float("inf")) - lse[:, None]

        mbarrier.wait(bars_v.index(buf), phase=phase)
        dp_tok = warpgroup_mma(
            do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])

        ds = p * (dp - delta[:, None])
        ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)

        if ALL_BAND:
            if HP > 1:
                gl.thread_barrier()
                dq_tok = warpgroup_mma(ds_bf16, kb, dq, is_async=True)
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                gl.thread_barrier()
                dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            else:
                gl.thread_barrier()
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()

            if HP > 1:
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
                dph0_tok = warpgroup_mma(a_dph0, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)
                dr, _ = warpgroup_mma_wait(1, deps=[dr1_tok, a_dr1])

                a_dph1 = tt.slice(BN, BN, dim=0).load(a_r).to(gl.bfloat16)
                dph1_tok = warpgroup_mma(a_dph1, r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)
                dph0, _ = warpgroup_mma_wait(1, deps=[dph0_tok, a_dph0])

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
        else:
            if n0 + BN > m0 - REL + 1:
                gl.thread_barrier()
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()
                mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
                tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)

                a_dr0 = t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16)
                dr = warpgroup_mma(a_dr0, pwb0, dr)
                a_dr1 = t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16)
                dr = warpgroup_mma(a_dr1, pwb1, dr)

                tt = t_smem._reinterpret(gl.float32, [LAGW, RM], tt_l)
                dph0 = warpgroup_mma(
                    tt.slice(0, BN, dim=0).load(a_r).to(gl.bfloat16),
                    r_smem,
                    gl.zeros([BN, DR], gl.float32, mma_r),
                    use_acc=False,
                )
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
            else:
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()
                mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
                tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), kb, pred=has_next)
        gl.thread_barrier()

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

    if hi > lo:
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
def _bwd_dq_kernel_1cta_w8_tmap(
    Q, desc_k, desc_v, R, desc_pb0, desc_pb1, DO, LSE, DELTA, DS, KVLO, DQ, DR_OUT, DPS,
    sqn, sqh, srn, srh, ssn, N, sm_scale, n_slots,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    H0_OFF: gl.constexpr = BN - BM
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P: gl.constexpr = (BM + BN) * DR * 2
    gl.static_assert(NW == 8)
    gl.static_assert(RM == 128)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    gl.static_assert(GQA % HP == 0)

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
    col_s0: gl.constexpr = gl.SliceLayout(0, mma_s0)
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [RM, LAGW], [1, 0])
    vw_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, 4], [BM * LAGW, BM]], [RM, LAGW], [1, 0]
    )
    tt2_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2], [2 * LAGW, 4]], [LAGW, BN], [0, 1])

    pid0 = gl.program_id(0)
    kvh = gl.program_id(1)
    pid_m = pid0 // G_PACK
    pid_h = kvh * G_PACK + (pid0 % G_PACK)
    n_h = gl.num_programs(1) * G_PACK
    m0 = pid_m * BM
    kv_col = kvh * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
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
    lo = gl.load(KVLO + pid_m)
    hi = gl.minimum(N, m0 + BM)

    gl.thread_barrier()
    fence_async_shared()
    has_first = lo < hi
    mbarrier.expect(bars_p.index(0), TX_P, pred=has_first)
    tma.async_copy_global_to_shared(
        desc_pb0, [REL - 1 - m0 + lo - BM, 0], bars_p.index(0), pw0_smem.index(0), pred=has_first
    )
    tma.async_copy_global_to_shared(
        desc_pb1, [REL - 1 - m0 + lo, 0], bars_p.index(0), pw1_smem.index(0), pred=has_first
    )
    mbarrier.expect(bars_k.index(0), TX_K, pred=has_first)
    tma.async_copy_global_to_shared(desc_k, [lo, kv_col], bars_k.index(0), k_smem.index(0), pred=has_first)
    mbarrier.expect(bars_v.index(0), TX_V, pred=has_first)
    tma.async_copy_global_to_shared(desc_v, [lo, kv_col], bars_v.index(0), v_smem.index(0), pred=has_first)

    for n0 in range(lo, hi, BN):
        it = (n0 - lo) // BN
        buf = it & 1
        phase = (it >> 1) & 1
        nbuf = 1 - buf
        nn = n0 + BN
        has_next = nn < hi

        mbarrier.expect(bars_p.index(nbuf), TX_P, pred=has_next)
        tma.async_copy_global_to_shared(
            desc_pb0, [REL - 1 - m0 + nn - BM, 0], bars_p.index(nbuf), pw0_smem.index(nbuf), pred=has_next
        )
        tma.async_copy_global_to_shared(
            desc_pb1, [REL - 1 - m0 + nn, 0], bars_p.index(nbuf), pw1_smem.index(nbuf), pred=has_next
        )
        mbarrier.expect(bars_k.index(nbuf), TX_K, pred=has_next)
        tma.async_copy_global_to_shared(desc_k, [nn, kv_col], bars_k.index(nbuf), k_smem.index(nbuf), pred=has_next)
        mbarrier.expect(bars_v.index(nbuf), TX_V, pred=has_next)
        tma.async_copy_global_to_shared(desc_v, [nn, kv_col], bars_v.index(nbuf), v_smem.index(nbuf), pred=has_next)

        kb = k_smem.index(buf)
        vb = v_smem.index(buf)
        pwb0 = pw0_smem.index(buf)
        pwb1 = pw1_smem.index(buf)

        mbarrier.wait(bars_p.index(buf), phase=phase)

        if ALL_BAND:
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
            offs_n = n0 + gl.arange(0, BN, layout=col_s)
            dist = offs_m[:, None] - offs_n[None, :]
            valid = (dist >= 0) & (dist <= lim_m[:, None])
            qk = warpgroup_mma_wait(0, deps=[qk_tok]) * sm_scale
            if band:
                view = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                qk = qk + gl.convert_layout(view.load(acc_unpaired(RM, BN, NW)), mma_s, assert_trivial=True)

        qk = gl.where(valid, qk, -float("inf")) - lse[:, None]

        mbarrier.wait(bars_v.index(buf), phase=phase)
        dp_tok = warpgroup_mma(
            do_smem, vb.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True
        )
        p = gl.exp(qk)
        dp = warpgroup_mma_wait(0, deps=[dp_tok])

        ds = p * (dp - delta[:, None])

        if ALL_BAND:
            gl.thread_barrier()
            view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
            view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
            ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)
            dq_tok = warpgroup_mma(ds_bf16, kb, dq, is_async=True)
            gl.thread_barrier()

            a_dr0 = t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16)
            dq, _ = warpgroup_mma_wait(0, deps=[dq_tok, ds_bf16])
            dr0_tok = warpgroup_mma(a_dr0, pwb0, dr, is_async=True)
            a_dr1 = t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16)
            dr, _ = warpgroup_mma_wait(0, deps=[dr0_tok, a_dr0])
            dr = warpgroup_mma(a_dr1, pwb1, dr)

            tt2 = t_smem._reinterpret(gl.float32, [2, LAGW, BN], tt2_l)
            r2 = r_smem._reinterpret(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
            dph = gl.zeros([LAGW, DR], gl.float32, mma_r)
            for kh in range(2):
                dph = warpgroup_mma(tt2.index(kh).load(a_r).to(gl.bfloat16), r2.index(kh), dph)

            slot = (pid_m * n_h + pid_h) % n_slots
            dps_base = DPS + slot * (REL * DR)
            cj128 = gl.arange(0, LAGW, layout=gl.SliceLayout(1, mma_r))
            cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
            lag_c = m0 - n0 + BN - cj128
            gl.atomic_add(
                dps_base + lag_c[:, None] * DR + cc[None, :],
                dph,
                mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                sem="relaxed",
            )
        else:
            if n0 + BN > m0 - REL + 1:
                gl.thread_barrier()
                view2 = t_smem._reinterpret(gl.float32, [RM, LAGW], vw_l).slice(LAGW - BN, BN, dim=1)
                view2.store(gl.convert_layout(ds, acc_unpaired(RM, BN, NW), assert_trivial=True))
                ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)
                dq = warpgroup_mma(ds_bf16, kb, dq)
                gl.thread_barrier()

                dr = warpgroup_mma(t_smem.slice(H0_OFF, BM, dim=1).load(a_r).to(gl.bfloat16), pwb0, dr)
                dr = warpgroup_mma(t_smem.slice(BN, BN, dim=1).load(a_r).to(gl.bfloat16), pwb1, dr)

                tt2 = t_smem._reinterpret(gl.float32, [2, LAGW, BN], tt2_l)
                r2 = r_smem._reinterpret(gl.bfloat16, [2, BN, DR], gl.NVMMASharedLayout(32, 16))
                dph = gl.zeros([LAGW, DR], gl.float32, mma_r)
                for kh in range(2):
                    dph = warpgroup_mma(tt2.index(kh).load(a_r).to(gl.bfloat16), r2.index(kh), dph)

                slot = (pid_m * n_h + pid_h) % n_slots
                dps_base = DPS + slot * (REL * DR)
                cj128 = gl.arange(0, LAGW, layout=gl.SliceLayout(1, mma_r))
                cc = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
                lag_c = m0 - n0 + BN - cj128
                gl.atomic_add(
                    dps_base + lag_c[:, None] * DR + cc[None, :],
                    dph,
                    mask=((lag_c >= 0) & (lag_c < REL))[:, None],
                    sem="relaxed",
                )
            else:
                ds_bf16 = gl.convert_layout(ds.to(gl.bfloat16), a_o)
                dq = warpgroup_mma(ds_bf16, kb, dq)
        gl.thread_barrier()

    mbarrier.invalidate(bars_k.index(0))
    mbarrier.invalidate(bars_k.index(1))
    mbarrier.invalidate(bars_v.index(0))
    mbarrier.invalidate(bars_v.index(1))
    mbarrier.invalidate(bars_p.index(0))
    mbarrier.invalidate(bars_p.index(1))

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
    cc2 = gl.arange(0, DR, layout=gl.SliceLayout(0, mma_r))
    gl.store(
        DR_OUT + rm2[:, None].to(gl.int64) * srn + rh2[:, None] * srh + cc2[None, :],
        dr.to(gl.bfloat16),
        mask=(rm2 < N)[:, None],
    )

