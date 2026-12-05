"""sr-70 A2 Part B: band attention dK/dV backward for head_dim 128 (1.2B ladder shape), SM90 Gluon.

Why `_bwd_dkv_kernel_w8` (sr-53, NW=8, warps_per_cta=[4, 2], BM=BN=64) leaves time on the table:
  1. Its two warpgroups split the score tile's query columns (st / dpt are [64 keys, 2 x 32 queries]) but the dV / dK
     wgmmas need the full 64-query reduction axis of P^T / dS^T in each warpgroup's A-operand registers, so every tile
     pays two `convert_layout(.., a_o)` round trips through shared memory plus their barriers.
  2. 64 keys per CTA: every 64 keys re-read the whole query band (q, do, r, Pwin for all GQA heads) from L2.
Fix (`_bwd_dkv_kernel_s70`, warps_per_cta=[NW, 1], BN = 16 * NW keys, BM query rows per tile):
  - each warp owns 16 key rows and the full BM-query reduction axis, so P^T / dS^T go from the wgmma accumulator to
    the A operand of the next wgmma inside registers (no shared-memory exchange, no extra barrier);
  - BM = 32 keeps dk + dv (2 x 64) + st + dpt (2 x 16) = 160 fp32 accumulator registers / thread (no spill), and with
    NW = 8 one CTA covers 128 keys, halving the L2 traffic of the query band per key;
  - the 32-row bias tile is computed transposed (t^T = Pwin @ r^T, M = LAGW rows on the wgmma M axis), stored with a
    one-word skew per query column, and read back as the [keys, queries] bias through an unskewed view;
  - the dO V^T wgmma is issued asynchronously and runs while the bias add / mask / exp of S^T are computed.
Same math as `_bwd_dkv_kernel_gl2` / `_w8`: same products, fp32 accumulation, bf16 operands, same masks; only the
query-axis tiling of the dK / dV accumulation (fp32 summation order) differs. Checked against v3 by `_gl_check`.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (fence_async_shared, mbarrier, tma, warpgroup_mma,
                                                              warpgroup_mma_init, warpgroup_mma_wait)


@gluon.constexpr_function
def _ld_layout(rows, cols, NW):
    # bijective cp.async layout for a [rows, cols] bf16 tile: the widest vector (16B .. 4B) whose CTA wave tiles the
    # rows exactly (no two threads copy the same element)
    for vec in (8, 4, 2):
        tpr = cols // vec
        if 0 < tpr <= 32 and 32 % tpr == 0:
            wave = (32 // tpr) * NW
            if wave <= rows and rows % wave == 0:
                return gl.BlockedLayout([1, vec], [32 // tpr, tpr], [NW, 1], [1, 0])
    # tile smaller than one 4B-per-thread wave: rows are replicated across warps
    tpr = cols // 2
    return gl.BlockedLayout([1, 2], [32 // tpr, tpr], [NW, 1], [1, 0])


@gluon.jit
def _bwd_dkv_kernel_s70(Q, K, V, R, PB, DO, LSE, DELTA, DE, QHI, DK, DV,
                        sqn, sqh, skn, skh, srn, srh, ssn, N, sm_scale,
                        GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                        WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                        LAGW: gl.constexpr, NW: gl.constexpr, TW: gl.constexpr, SKEWP: gl.constexpr,
                        KVREG: gl.constexpr, PWH: gl.constexpr,
                        TLO: gl.constexpr, STG: gl.constexpr, PIPE: gl.constexpr, TSPL: gl.constexpr = 0):
    gl.static_assert(BN == 16 * NW)
    gl.static_assert(LAGW >= 2 * BN)
    gl.static_assert(LAGW % (16 * TW) == 0)
    # a wgmma is warpgroup-wide: each warpgroup's 4 warps own consecutive 16-row slices of M, so the accumulator layout
    # needs warps_per_cta[0] % 4 == 0. TW = 1 / 2 at NW = 4 compiles (less spill) but is wrong (smoke job 17 MISMATCH)
    gl.static_assert(TW % 4 == 0)
    # TLO > 0: only t^T rows >= TLO (as [TLO, BN) + [BN, 2 BN)) are computed; the view reads rows > BN - BM only
    gl.static_assert(TLO == 0 or (BN - TLO == 64 and LAGW == 2 * BN and BN - BM >= TLO))
    # TSPL: t^T as two [BN, BM] halves (the TLO path with TLO = 0), each stored before the next is computed, so only
    # half of the t^T accumulator is live (16 instead of 32 fp32 registers / thread at BN = 64, BM = 32). DR = 16 is one
    # wgmma K step, so every t^T element is the same single product either way
    gl.static_assert(TSPL == 0 or (BN == 64 and LAGW == 2 * BN))
    # PIPE: tile i's dV / dK wgmmas stay in flight until tile i + 1's S^T / dP^T are issued; tile i + 1's prefetch
    # then targets the buffer of tile i - 1, so PIPE needs STG = 3 query-tile buffers
    gl.static_assert(STG == 2 or STG == 3)
    gl.static_assert(PIPE == 0 or STG == 3)
    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    # t^T [LAGW, BM]: TW warps along LAGW, NW // TW along the BM query columns
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[TW, NW // TW],
                                                    instr_shape=[16, BM // (NW // TW), 16])
    mma_tl: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, NW // 4],
                                                     instr_shape=[16, BM // (NW // 4), 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    ld_l: gl.constexpr = _ld_layout(BM, HD, NW)
    kv_l: gl.constexpr = _ld_layout(BN, HD, NW)
    rl_l: gl.constexpr = _ld_layout(BM, DR, NW)
    pw_l: gl.constexpr = _ld_layout(LAGW, DR, NW)
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [STG, BM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [STG, BM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [STG, BM, DR], gl.NVMMASharedLayout(32, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], gl.NVMMASharedLayout(32, 16))
    # t^T[j, m] at j + m * (LAGW + 1) + SKEWP * (m // 2); the view u[a, m] at a + m * LAGW + SKEWP * (m // 2) then
    # holds u[BN + n, m] = t^T[BN + n - m, m] = r[m] . Pwin[lag(n, m)]. SKEWP = 8 puts the 4 column pairs that a warp
    # reads in one instruction on disjoint 8-bank groups.
    t_smem = gl.allocate_shared_memory(gl.float32, [LAGW, BM], gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, SKEWP]], [LAGW, BM], [0, 1]))
    u_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(K + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(V + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    if KVREG:   # K and V as register A operands of the S^T / dP^T wgmmas: no per-tile K / V shared-memory reads
        fence_async_shared()
        k_a = k_smem.load(gl.DotOperandLayout(0, mma_kt, 2))
        v_a = v_smem.load(gl.DotOperandLayout(0, mma_kt, 2))
    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    p16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    ds16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    if PIPE:    # dk / dv are loop-carried as in-flight wgmma accumulators
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)
    lo = (n0 // BM) * BM
    hi = gl.load(QHI + pid_n)
    lm = gl.arange(0, BM, layout=gl.SliceLayout(1, ld_l))
    ld_d = gl.arange(0, HD, layout=gl.SliceLayout(0, ld_l))
    rm = gl.arange(0, BM, layout=gl.SliceLayout(1, rl_l))
    rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
    pj = gl.arange(0, LAGW, layout=gl.SliceLayout(1, pw_l))
    pc = gl.arange(0, DR, layout=gl.SliceLayout(0, pw_l))
    n_it = gl.cdiv(hi - lo, BM) * GQA
    _fetch_q(Q, DO, R, q_smem.index(0), do_smem.index(0), r_smem.index(0), lo, pid_kv * GQA, hi, sqn, sqh, srn,
             srh, lm, ld_d, rm, rc)
    _fetch_pw(PB, pw_smem.index(0), lo, n0, hi, pj, pc, BN, DR, REL, TLO)
    cp.commit_group()
    for it in range(0, n_it):
        buf = it % STG
        nbuf = (it + 1) % STG
        m0 = lo + (it // GQA) * BM
        h = pid_kv * GQA + it % GQA
        # next tile into the other buffer (an it + 1 == n_it fetch is fully masked: qm >= hi)
        _fetch_q(Q, DO, R, q_smem.index(nbuf), do_smem.index(nbuf), r_smem.index(nbuf),
                 lo + ((it + 1) // GQA) * BM, pid_kv * GQA + (it + 1) % GQA, hi, sqn, sqh, srn, srh, lm, ld_d, rm, rc)
        if PWH:
            # Pwin depends on the query block only: one fetch per block, shared by its GQA heads. Block b + 1's
            # window goes into buffer (b + 1) % 2 at the first head of block b, after block b - 1 (same buffer) is done
            pbuf = (it // GQA) % 2
            if it % GQA == 0:
                _fetch_pw(PB, pw_smem.index(1 - pbuf), m0 + BM, n0, hi, pj, pc, BN, DR, REL, TLO)
        else:
            pbuf = it % 2
            _fetch_pw(PB, pw_smem.index(1 - pbuf), lo + ((it + 1) // GQA) * BM, n0, hi, pj, pc, BN, DR, REL, TLO)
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
            if TLO > 0 or TSPL:
                rt = r_smem.index(buf).permute([1, 0])
                tt_hi = warpgroup_mma(pw_smem.index(pbuf).slice(BN, BN, dim=0), rt,
                                      gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False)
                t_smem.slice(BN, BN, dim=0).store(tt_hi)
                tt_lo = warpgroup_mma(pw_smem.index(pbuf).slice(TLO, BN - TLO, dim=0), rt,
                                      gl.zeros([BN - TLO, BM], gl.float32, mma_tl), use_acc=False)
                t_smem.slice(TLO, BN - TLO, dim=0).store(tt_lo)
            else:
                tt = warpgroup_mma(pw_smem.index(pbuf), r_smem.index(buf).permute([1, 0]),
                                   gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False)
                t_smem.store(tt)
            gl.thread_barrier()
        # S^T and dP^T in flight together; the bias / mask / exp of S^T overlap dP^T
        if KVREG:
            st_tok = warpgroup_mma(k_a, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt),
                                   use_acc=False, is_async=True)
            dpt_tok = warpgroup_mma(v_a, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt),
                                    use_acc=False, is_async=True)
        else:
            st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt),
                                   use_acc=False, is_async=True)
            dpt_tok = warpgroup_mma(v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt),
                                    use_acc=False, is_async=True)
        if PIPE:
            # completes tile i - 1's dV / dK (issued before this tile's S^T) along with S^T
            st, dv, dk, p16, ds16 = warpgroup_mma_wait(1, deps=[st_tok, dv, dk, p16, ds16])
        else:
            st = warpgroup_mma_wait(1, deps=[st_tok])
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma_wait(0, deps=[dpt_tok])
        p16 = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_tok = warpgroup_mma(p16, dob, dv, is_async=True)
        ds16 = gl.convert_layout((pt * (dpt - delta[None, :])).to(gl.bfloat16), a_o)
        dk_tok = warpgroup_mma(ds16, qb, dk, is_async=True)
        if PIPE:
            dv = dv_tok
            dk = dk_tok
        else:
            dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv_tok, dk_tok, p16, ds16])
        gl.thread_barrier()
    if PIPE:
        dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
    cp.wait_group(0)
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=(on < N)[:, None])
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=(on < N)[:, None])


@gluon.jit
def _fetch_q(Q, DO, R, q_dst, do_dst, r_dst, m0, h, hi, sqn, sqh, srn, srh, lm, ld_d, rm, rc):
    qm = m0 + lm
    q_off = qm[:, None].to(gl.int64) * sqn + h * sqh + ld_d[None, :]
    cp.async_copy_global_to_shared(q_dst, Q + q_off, mask=(qm < hi)[:, None])
    cp.async_copy_global_to_shared(do_dst, DO + q_off, mask=(qm < hi)[:, None])
    rq = m0 + rm
    cp.async_copy_global_to_shared(r_dst, R + rq[:, None].to(gl.int64) * srn + h * srh + rc[None, :],
                                   mask=(rq < hi)[:, None])


@gluon.jit
def _fetch_pw(PB, pw_dst, m0, n0, hi, pj, pc, BN: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
              TLO: gl.constexpr):
    # Pwin row j holds the lag m0 - n0 + BN - j, so t^T[BN + n - m, m] is the bias of key n0 + n, query m0 + m
    lag = m0 - n0 + BN - pj
    cp.async_copy_global_to_shared(pw_dst, PB + lag[:, None] * DR + pc[None, :],
                                   mask=((lag >= 0) & (lag < REL) & (m0 < hi) & (pj >= TLO))[:, None])


@gluon.jit
def _bwd_dkv_kernel_s70t(desc_q, desc_do, desc_r, desc_pb, K, V, LSE, DELTA, DE, QHI, DK, DV,
                         skn, skh, ssn, N, sm_scale,
                         GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
                         WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
                         LAGW: gl.constexpr, NW: gl.constexpr, SKEWP: gl.constexpr, STG: gl.constexpr):
    """`_bwd_dkv_kernel_s70` (KVREG = 0, PWH = 1, TLO = 0, PIPE = 0) with the per-tile q / dO / r and Pwin fetches
    as 2D TMA loads (one elected thread, mbarrier completion) instead of per-thread cp.async: no per-thread address
    registers (n4m32 spills 16 B at the 255-register cap). Query rows in [hi, N) are loaded instead of zero-filled;
    their S^T columns are masked to -inf (P^T = dS^T = 0 exactly), so dK / dV are unchanged. desc_pb tiles
    PB_rev = P[:REL].flip(0): Pwin row j (lag m0 - n0 + BN - j) is PB_rev row REL - 1 - m0 + n0 - BN + j, lags
    outside [0, REL) fall outside PB_rev and are zero-filled by the TMA unit, as the cp.async mask did."""
    gl.static_assert(BN == 16 * NW)
    gl.static_assert(LAGW == 2 * BN)
    gl.static_assert(NW % 4 == 0)
    gl.static_assert(STG == 2 or STG == 3)
    TX_Q: gl.constexpr = (2 * BM * HD + BM * DR) * 2
    TX_P: gl.constexpr = LAGW * DR * 2
    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, NW // 4],
                                                    instr_shape=[16, BM // (NW // 4), 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    kv_l: gl.constexpr = _ld_layout(BN, HD, NW)
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [STG, BM, HD], desc_q.layout)
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [STG, BM, HD], desc_do.layout)
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [STG, BM, DR], desc_r.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], desc_pb.layout)
    bars_q = gl.allocate_shared_memory(gl.int64, [STG, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STG):
        mbarrier.init(bars_q.index(i), count=1)
    for i in gl.static_range(2):
        mbarrier.init(bars_p.index(i), count=1)
    t_smem = gl.allocate_shared_memory(gl.float32, [LAGW, BM], gl.PaddedSharedLayout.with_identity_for(
        [[LAGW, 1], [2 * LAGW, SKEWP]], [LAGW, BM], [0, 1]))
    u_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

    kn = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, kv_l))
    kd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
    kv_ptr = kn[:, None].to(gl.int64) * skn + pid_kv * skh + kd[None, :]
    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(K + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], gl.NVMMASharedLayout(128, 16),
                                       gl.load(V + kv_ptr, mask=(kn < N)[:, None], other=0.0))
    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    p16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    ds16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    lo = (n0 // BM) * BM
    hi = gl.load(QHI + pid_n)
    n_it = gl.cdiv(hi - lo, BM) * GQA
    # barrier inits and the K / V stores visible to the async proxy (TMA, wgmma) and to every warp
    fence_async_shared()
    gl.thread_barrier()
    _tma_q(desc_q, desc_do, desc_r, bars_q.index(0), q_smem.index(0), do_smem.index(0), r_smem.index(0), lo,
           pid_kv * GQA, n_it > 0, HD, DR, TX_Q)
    mbarrier.expect(bars_p.index(0), TX_P, pred=lo < hi)
    tma.async_copy_global_to_shared(desc_pb, [REL - 1 - lo + n0 - BN, 0], bars_p.index(0), pw_smem.index(0),
                                    pred=lo < hi)
    for it in range(0, n_it):
        buf = it % STG
        nbuf = (it + 1) % STG
        blk = it // GQA
        m0 = lo + blk * BM
        h = pid_kv * GQA + it % GQA
        # next tile into the buffer of tile it + 1 - STG, which every warp finished (barrier at the end of it - 1)
        _tma_q(desc_q, desc_do, desc_r, bars_q.index(nbuf), q_smem.index(nbuf), do_smem.index(nbuf),
               r_smem.index(nbuf), lo + ((it + 1) // GQA) * BM, pid_kv * GQA + (it + 1) % GQA, it + 1 < n_it,
               HD, DR, TX_Q)
        # one Pwin per query block, shared by its GQA heads: block b + 1's goes into buffer (b + 1) % 2 at the first
        # head of block b, after block b - 1 (same buffer) is done
        pbuf = blk % 2
        if it % GQA == 0:
            nxt = m0 + BM < hi
            mbarrier.expect(bars_p.index(1 - pbuf), TX_P, pred=nxt)
            tma.async_copy_global_to_shared(desc_pb, [REL - 1 - (m0 + BM) + n0 - BN, 0], bars_p.index(1 - pbuf),
                                            pw_smem.index(1 - pbuf), pred=nxt)
        mbarrier.wait(bars_q.index(buf), phase=(it // STG) & 1)
        mbarrier.wait(bars_p.index(pbuf), phase=(blk // 2) & 1)
        qb = q_smem.index(buf)
        dob = do_smem.index(buf)
        offs_m = m0 + gl.arange(0, BM, layout=col_q)
        mask_m = offs_m < hi
        lse = gl.load(LSE + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        delta = gl.load(DELTA + offs_m.to(gl.int64) * ssn + h, mask=mask_m, other=0.0)
        band = n0 + BN > m0 - REL + 1
        if band:
            tt = warpgroup_mma(pw_smem.index(pbuf), r_smem.index(buf).permute([1, 0]),
                               gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False)
            t_smem.store(tt)
            gl.thread_barrier()
        st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt),
                               use_acc=False, is_async=True)
        dpt_tok = warpgroup_mma(v_smem, dob.permute([1, 0]), gl.zeros([BN, BM], gl.float32, mma_kt),
                                use_acc=False, is_async=True)
        st = warpgroup_mma_wait(1, deps=[st_tok])
        st = st * sm_scale
        if band:
            st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])
        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma_wait(0, deps=[dpt_tok])
        p16 = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_tok = warpgroup_mma(p16, dob, dv, is_async=True)
        ds16 = gl.convert_layout((pt * (dpt - delta[None, :])).to(gl.bfloat16), a_o)
        dk_tok = warpgroup_mma(ds16, qb, dk, is_async=True)
        dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv_tok, dk_tok, p16, ds16])
        gl.thread_barrier()
    for i in gl.static_range(STG):
        mbarrier.invalidate(bars_q.index(i))
    for i in gl.static_range(2):
        mbarrier.invalidate(bars_p.index(i))
    on = n0 + gl.arange(0, BN, layout=gl.SliceLayout(1, mma_o))
    od = gl.arange(0, HD, layout=gl.SliceLayout(0, mma_o))
    o_ptr = on[:, None].to(gl.int64) * skn + pid_kv * skh + od[None, :]
    gl.store(DK + o_ptr, (dk * sm_scale).to(gl.bfloat16), mask=(on < N)[:, None])
    gl.store(DV + o_ptr, dv.to(gl.bfloat16), mask=(on < N)[:, None])


@gluon.jit
def _tma_q(desc_q, desc_do, desc_r, bar, q_dst, do_dst, r_dst, m0, h, pred, HD: gl.constexpr, DR: gl.constexpr,
           TX_Q: gl.constexpr):
    mbarrier.expect(bar, TX_Q, pred=pred)
    tma.async_copy_global_to_shared(desc_q, [m0, h * HD], bar, q_dst, pred=pred)
    tma.async_copy_global_to_shared(desc_do, [m0, h * HD], bar, do_dst, pred=pred)
    tma.async_copy_global_to_shared(desc_r, [m0, h * DR], bar, r_dst, pred=pred)
