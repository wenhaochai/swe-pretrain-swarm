"""sr-19 A2 Part B (Wave 9): zero-spill 2-CTA/SM 2D-TMA + WGMMA-overlapped band dK/dV backward for head_dim=128.

Key upgrades over `sr-70`'s `s70_n4m32` (1.95 ms @ 32K, 3.68 ms @ 65K):
  1. Full 2D TMA (`UTMALDG.2D` / `UTMASTG.2D`) for `K, V, Q, dO, R, PB_rev` AND epilogue `dK, dV` (reusing `k_smem`
     and `v_smem` post-loop -> 0 B extra SMEM, 0 live pointer/stride registers across the hot loop, hardware OOB fill).
  2. Register-scheduled WGMMA overlap at `NW=4, BM=32, BN=64, STG=2` (`91.04 KiB` SMEM -> 2 CTAs/SM, preserving 46 KiB
     L1 cache/SM):
     - `tt_tok` (`Pwin @ r^T`) and `st_tok` (`K @ Q^T`) overlap; `t_smem.store(tt)` + barrier execute while `st_tok`
       runs on Tensor Cores, freeing `tt`'s 32 registers + 24 STS address registers before `dpt_tok` (`V @ dO^T`)
       is allocated -> 0 B register spill (`0 STL / 0 LDL`) at 255 regs.
     - `PIPE2=True` keeps `[dv_{it-1}, dk_{it-1}]` in flight across the loop back-edge at `STG=2` (without `STG=3`!),
       draining them alongside `tt_tok` before `st_tok` and issuing next-tile TMA prefetches under `st_tok + dpt_tok`.
  3. Optional `_pack_lse_delta_kernel` (`sr19_dkv_ov_pipe2_pk`) packs `(lse, delta)` once per backward call into
     iteration-linear `[KV, nb_m, GQA, 2, BM]` order, turning 16 predicated uncoalesced scalar `LDG.E` loads (spanning
     32 cache lines / iter) into 8 unpredicated vectorized `LDG.E.64` loads hitting 2 contiguous cache lines / iter
     (`250` regs, 0 B spill).

Exact math (`Rules 2, 6`): identical BF16/FP32 products, `sm_scale = 128 ** -0.5` in FP32, exact `gl.exp(st - lse)`,
and FP32 accumulation as `_dkv_v3` / `s70_n4m32`.
"""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)


@triton.jit
def _pack_lse_delta_kernel(
    LSE, DELTA, OUT,
    ssn, sdn, nb_m, N,
    H: tl.constexpr, GQA: tl.constexpr, HP2: tl.constexpr, BM: tl.constexpr,
):
    blk = tl.program_id(0)
    offs_m = blk * BM + tl.arange(0, BM)
    offs_h = tl.arange(0, HP2)
    mask_m = offs_m < N
    mask_h = offs_h < H
    mask = mask_m[:, None] & mask_h[None, :]

    lse_tile = tl.load(LSE + offs_m[:, None] * ssn + offs_h[None, :], mask=mask, other=0.0)
    del_tile = tl.load(DELTA + offs_m[:, None] * sdn + offs_h[None, :], mask=mask, other=0.0)

    lse_t = tl.trans(lse_tile)
    del_t = tl.trans(del_tile)

    kv = offs_h // GQA
    g = offs_h % GQA
    dst_row = ((kv * nb_m + blk) * GQA + g) * (2 * BM)
    col = tl.arange(0, BM)
    tl.store(OUT + dst_row[:, None] + col[None, :], lse_t, mask=mask_h[:, None])
    tl.store(OUT + dst_row[:, None] + BM + col[None, :], del_t, mask=mask_h[:, None])


@gluon.jit
def _dkv_tma_q(desc_q, desc_do, desc_r, bar, q_dst, do_dst, r_dst, m0, h, pred,
               HD: gl.constexpr, DR: gl.constexpr, TX_Q: gl.constexpr):
    mbarrier.expect(bar, TX_Q, pred=pred)
    tma.async_copy_global_to_shared(desc_q, [m0, h * HD], bar, q_dst, pred=pred)
    tma.async_copy_global_to_shared(desc_do, [m0, h * HD], bar, do_dst, pred=pred)
    tma.async_copy_global_to_shared(desc_r, [m0, h * DR], bar, r_dst, pred=pred)


@gluon.jit
def _bwd_dkv_sr19_w4(
    desc_q, desc_do, desc_r, desc_pb, desc_k, desc_v, desc_dk, desc_dv,
    LSE, DELTA, DE, QHI,
    ssn, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, NW: gl.constexpr, SKEWP: gl.constexpr, PIPE2: gl.constexpr,
):
    gl.static_assert(NW == 4)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_KV: gl.constexpr = 2 * BN * HD * 2
    TX_Q: gl.constexpr = (2 * BM * HD + BM * DR) * 2
    TX_P: gl.constexpr = LAGW * DR * 2

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN
    kv_col = pid_kv * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_k.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_v.layout)
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], desc_q.layout)
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], desc_do.layout)
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], desc_r.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], desc_pb.layout)

    bar_kv = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bars_q = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bar_kv, count=1)
    for i in gl.static_range(2):
        mbarrier.init(bars_q.index(i), count=1)
        mbarrier.init(bars_p.index(i), count=1)

    t_smem = gl.allocate_shared_memory(
        gl.float32, [LAGW, BM],
        gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, SKEWP]], [LAGW, BM], [0, 1]),
    )
    u_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

    lo = (n0 // BM) * BM
    hi = gl.load(QHI + pid_n)
    n_it = gl.cdiv(hi - lo, BM) * GQA

    fence_async_shared()
    gl.thread_barrier()

    mbarrier.expect(bar_kv, TX_KV)
    tma.async_copy_global_to_shared(desc_k, [n0, kv_col], bar_kv, k_smem)
    tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bar_kv, v_smem)

    has0 = n_it > 0
    _dkv_tma_q(desc_q, desc_do, desc_r, bars_q.index(0), q_smem.index(0), do_smem.index(0), r_smem.index(0),
               lo, pid_kv * GQA, has0, HD, DR, TX_Q)
    mbarrier.expect(bars_p.index(0), TX_P, pred=has0)
    tma.async_copy_global_to_shared(desc_pb, [REL - 1 - lo + n0 - BN, 0], bars_p.index(0), pw_smem.index(0), pred=has0)

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)
    p16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    ds16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    if PIPE2:
        dk = warpgroup_mma_init(dk)
        dv = warpgroup_mma_init(dv)

    mbarrier.wait(bar_kv, phase=0)
    col_idx = gl.arange(0, BM, layout=col_q)

    for it in range(0, n_it):
        buf = it & 1
        nbuf = 1 - buf
        blk = it // GQA
        m0 = lo + blk * BM
        h = pid_kv * GQA + (it % GQA)
        pbuf = blk & 1

        mbarrier.wait(bars_q.index(buf), phase=(it >> 1) & 1)
        mbarrier.wait(bars_p.index(pbuf), phase=(blk >> 1) & 1)

        qb = q_smem.index(buf)
        dob = do_smem.index(buf)

        if ALL_BAND:
            tt_tok = warpgroup_mma(pw_smem.index(pbuf), r_smem.index(buf).permute([1, 0]),
                                   gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False, is_async=True)
            if PIPE2:
                tt, dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[tt_tok, dv, dk, p16, ds16])
                st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                       gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            else:
                st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                       gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
                tt = warpgroup_mma_wait(1, deps=[tt_tok])
            t_smem.store(tt)
            gl.thread_barrier()
            dpt_tok = warpgroup_mma(v_smem, dob.permute([1, 0]),
                                    gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
        else:
            band = n0 + BN > m0 - REL + 1
            if PIPE2:
                dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
            if band:
                tt_tok = warpgroup_mma(pw_smem.index(pbuf), r_smem.index(buf).permute([1, 0]),
                                       gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False, is_async=True)
                st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                       gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
                tt = warpgroup_mma_wait(1, deps=[tt_tok])
                t_smem.store(tt)
            else:
                st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                       gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            gl.thread_barrier()
            dpt_tok = warpgroup_mma(v_smem, dob.permute([1, 0]),
                                    gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)

        has_nxt = it + 1 < n_it
        _dkv_tma_q(desc_q, desc_do, desc_r, bars_q.index(nbuf), q_smem.index(nbuf), do_smem.index(nbuf),
                   r_smem.index(nbuf), lo + ((it + 1) // GQA) * BM, pid_kv * GQA + ((it + 1) % GQA),
                   has_nxt, HD, DR, TX_Q)
        if (it % GQA) == 0:
            nxt_p = m0 + BM < hi
            mbarrier.expect(bars_p.index(1 - pbuf), TX_P, pred=nxt_p)
            tma.async_copy_global_to_shared(desc_pb, [REL - 1 - (m0 + BM) + n0 - BN, 0],
                                            bars_p.index(1 - pbuf), pw_smem.index(1 - pbuf), pred=nxt_p)

        offs_m = m0 + col_idx
        mask_m = offs_m < hi
        ls_idx = offs_m * ssn + h
        lse = gl.load(LSE + ls_idx, mask=mask_m, other=0.0)
        delta = gl.load(DELTA + ls_idx, mask=mask_m, other=0.0)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])

        st = warpgroup_mma_wait(1, deps=[st_tok])
        if ALL_BAND:
            bias = t_smem._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)
            st = st * sm_scale + bias
        else:
            st = st * sm_scale
            if band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)

        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma_wait(0, deps=[dpt_tok])
        p16 = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv_tok = warpgroup_mma(p16, dob, dv, is_async=True)
        ds16 = gl.convert_layout((pt * (dpt - delta[None, :])).to(gl.bfloat16), a_o)
        dk_tok = warpgroup_mma(ds16, qb, dk, is_async=True)
        if PIPE2:
            dv = dv_tok
            dk = dk_tok
        else:
            dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv_tok, dk_tok, p16, ds16])
        gl.thread_barrier()

    if PIPE2:
        dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])

    mbarrier.invalidate(bar_kv)
    for i in gl.static_range(2):
        mbarrier.invalidate(bars_q.index(i))
        mbarrier.invalidate(bars_p.index(i))

    gl.thread_barrier()
    k_smem.store((dk * sm_scale).to(gl.bfloat16))
    v_smem.store(dv.to(gl.bfloat16))
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(desc_dk, [n0, kv_col], k_smem)
    tma.async_copy_shared_to_global(desc_dv, [n0, kv_col], v_smem)
    tma.store_wait(0)


@gluon.jit
def _bwd_dkv_sr19_pk_w4(
    desc_q, desc_do, desc_r, desc_pb, desc_k, desc_v, desc_dk, desc_dv,
    LD_PK, DE, QHI,
    nb_m, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, NW: gl.constexpr, SKEWP: gl.constexpr,
):
    gl.static_assert(NW == 4)
    gl.static_assert(BN == 64)
    gl.static_assert(LAGW == 128)
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_KV: gl.constexpr = 2 * BN * HD * 2
    TX_Q: gl.constexpr = (2 * BM * HD + BM * DR) * 2
    TX_P: gl.constexpr = LAGW * DR * 2

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * BN
    kv_col = pid_kv * HD

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_k.layout)
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_v.layout)
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], desc_q.layout)
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, HD], desc_do.layout)
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, DR], desc_r.layout)
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], desc_pb.layout)

    bar_kv = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bars_q = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bar_kv, count=1)
    for i in gl.static_range(2):
        mbarrier.init(bars_q.index(i), count=1)
        mbarrier.init(bars_p.index(i), count=1)

    t_smem = gl.allocate_shared_memory(
        gl.float32, [LAGW, BM],
        gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, SKEWP]], [LAGW, BM], [0, 1]),
    )
    u_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP]], [LAGW, BM], [0, 1])

    offs_n = n0 + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

    lo_blk = n0 // BM
    lo = lo_blk * BM
    hi = gl.load(QHI + pid_n)
    n_it = gl.cdiv(hi - lo, BM) * GQA
    ld_base_it = (pid_kv * nb_m + lo_blk) * GQA

    fence_async_shared()
    gl.thread_barrier()

    mbarrier.expect(bar_kv, TX_KV)
    tma.async_copy_global_to_shared(desc_k, [n0, kv_col], bar_kv, k_smem)
    tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bar_kv, v_smem)

    has0 = n_it > 0
    _dkv_tma_q(desc_q, desc_do, desc_r, bars_q.index(0), q_smem.index(0), do_smem.index(0), r_smem.index(0),
               lo, pid_kv * GQA, has0, HD, DR, TX_Q)
    mbarrier.expect(bars_p.index(0), TX_P, pred=has0)
    tma.async_copy_global_to_shared(desc_pb, [REL - 1 - lo + n0 - BN, 0], bars_p.index(0), pw_smem.index(0), pred=has0)

    dk = warpgroup_mma_init(gl.zeros([BN, HD], gl.float32, mma_o))
    dv = warpgroup_mma_init(gl.zeros([BN, HD], gl.float32, mma_o))
    p16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    ds16 = gl.zeros([BN, BM], gl.bfloat16, a_o)

    mbarrier.wait(bar_kv, phase=0)
    col_idx = gl.max_contiguous(gl.multiple_of(gl.arange(0, BM, layout=col_q), 2), 2)

    for it in range(0, n_it):
        buf = it & 1
        nbuf = 1 - buf
        blk = it // GQA
        m0 = lo + blk * BM
        pbuf = blk & 1

        mbarrier.wait(bars_q.index(buf), phase=(it >> 1) & 1)
        mbarrier.wait(bars_p.index(pbuf), phase=(blk >> 1) & 1)

        qb = q_smem.index(buf)
        dob = do_smem.index(buf)

        if ALL_BAND:
            tt_tok = warpgroup_mma(pw_smem.index(pbuf), r_smem.index(buf).permute([1, 0]),
                                   gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False, is_async=True)
            tt, dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[tt_tok, dv, dk, p16, ds16])
            st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                   gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            t_smem.store(tt)
            gl.thread_barrier()
            dpt_tok = warpgroup_mma(v_smem, dob.permute([1, 0]),
                                    gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
        else:
            band = n0 + BN > m0 - REL + 1
            dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
            if band:
                tt_tok = warpgroup_mma(pw_smem.index(pbuf), r_smem.index(buf).permute([1, 0]),
                                       gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False, is_async=True)
                st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                       gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
                tt = warpgroup_mma_wait(1, deps=[tt_tok])
                t_smem.store(tt)
            else:
                st_tok = warpgroup_mma(k_smem, qb.permute([1, 0]),
                                       gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            gl.thread_barrier()
            dpt_tok = warpgroup_mma(v_smem, dob.permute([1, 0]),
                                    gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)

        has_nxt = it + 1 < n_it
        _dkv_tma_q(desc_q, desc_do, desc_r, bars_q.index(nbuf), q_smem.index(nbuf), do_smem.index(nbuf),
                   r_smem.index(nbuf), lo + ((it + 1) // GQA) * BM, pid_kv * GQA + ((it + 1) % GQA),
                   has_nxt, HD, DR, TX_Q)
        if (it % GQA) == 0:
            nxt_p = m0 + BM < hi
            mbarrier.expect(bars_p.index(1 - pbuf), TX_P, pred=nxt_p)
            tma.async_copy_global_to_shared(desc_pb, [REL - 1 - (m0 + BM) + n0 - BN, 0],
                                            bars_p.index(1 - pbuf), pw_smem.index(1 - pbuf), pred=nxt_p)

        offs_m = m0 + col_idx
        mask_m = offs_m < hi
        pk_off = gl.multiple_of((ld_base_it + it) * (2 * BM), 2 * BM)
        lse = gl.where(mask_m, gl.load(LD_PK + pk_off + col_idx), 0.0)
        delta = gl.where(mask_m, gl.load(LD_PK + pk_off + BM + col_idx), 0.0)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])

        st = warpgroup_mma_wait(1, deps=[st_tok])
        if ALL_BAND:
            bias = t_smem._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)
            st = st * sm_scale + bias
        else:
            st = st * sm_scale
            if band:
                st = st + t_smem._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)

        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma_wait(0, deps=[dpt_tok])
        p16 = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv = warpgroup_mma(p16, dob, dv, is_async=True)
        ds16 = gl.convert_layout((pt * (dpt - delta[None, :])).to(gl.bfloat16), a_o)
        dk = warpgroup_mma(ds16, qb, dk, is_async=True)
        gl.thread_barrier()

    dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
    mbarrier.invalidate(bar_kv)
    for i in gl.static_range(2):
        mbarrier.invalidate(bars_q.index(i))
        mbarrier.invalidate(bars_p.index(i))

    gl.thread_barrier()
    k_smem.store((dk * sm_scale).to(gl.bfloat16))
    v_smem.store(dv.to(gl.bfloat16))
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(desc_dk, [n0, kv_col], k_smem)
    tma.async_copy_shared_to_global(desc_dv, [n0, kv_col], v_smem)
    tma.store_wait(0)


@gluon.jit
def _ws12_dkv_producer(
    desc_q, desc_do, desc_r, desc_pb,
    q_smem, do_smem, r_smem, pw0_smem, pw1_smem,
    bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
    cfg_gqa, cfg_flags, cfg_rel,
    n0, hi_cta, pid_kv,
):
    NST: gl.constexpr = q_smem.shape[0]
    BM: gl.constexpr = q_smem.shape[1]
    HD: gl.constexpr = q_smem.shape[2]
    DR: gl.constexpr = r_smem.shape[2]
    LAGW: gl.constexpr = pw0_smem.shape[1]
    BN: gl.constexpr = LAGW // 2
    GQA: gl.constexpr = cfg_gqa.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    ALL_BAND: gl.constexpr = (FLAGS & 2) != 0
    REL: gl.constexpr = cfg_rel.shape[0]
    P_BLK_LIM: gl.constexpr = 2 + (BN + REL + BM - 2) // BM
    TX_Q: gl.constexpr = (2 * BM * HD + BM * DR) * 2
    TX_P: gl.constexpr = 2 * LAGW * DR * 2

    n_blk = gl.where(hi_cta > n0, gl.cdiv(hi_cta - n0, BM), 0)
    n_it = n_blk * GQA
    h0 = pid_kv * GQA

    for it in range(0, n_it):
        slot = it % NST
        blk = it // GQA
        g = it % GQA
        m0 = n0 + blk * BM
        h = h0 + g

        if g == 0 and (ALL_BAND or (blk < P_BLK_LIM)):
            pslot = blk & 1
            if blk >= 2:
                p_empty_phase = ((blk - 2) >> 1) & 1
                mbarrier.wait(bars_p_empty.index(pslot), phase=p_empty_phase, deps=(pw0_smem, pw1_smem))
            mbarrier.expect(bars_p_full.index(pslot), TX_P)
            p_row0 = REL - 1 - m0 + n0 - BN
            tma.async_copy_global_to_shared(desc_pb, [p_row0, 0], bars_p_full.index(pslot), pw0_smem.index(pslot))
            tma.async_copy_global_to_shared(desc_pb, [p_row0 + BN, 0], bars_p_full.index(pslot), pw1_smem.index(pslot))

        if it >= NST:
            q_empty_phase = ((it - NST) // NST) & 1
            mbarrier.wait(bars_q_empty.index(slot), phase=q_empty_phase, deps=(q_smem, do_smem, r_smem))
        mbarrier.expect(bars_q_full.index(slot), TX_Q)
        tma.async_copy_global_to_shared(desc_q, [m0, h * HD], bars_q_full.index(slot), q_smem.index(slot))
        tma.async_copy_global_to_shared(desc_do, [m0, h * HD], bars_q_full.index(slot), do_smem.index(slot))
        tma.async_copy_global_to_shared(desc_r, [m0, h * DR], bars_q_full.index(slot), r_smem.index(slot))


@gluon.jit
def _ws12_dkv_drain(
    it_beg, it_end, q_smem, do_smem, r_smem, pw_smem,
    bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
    NST: gl.constexpr, GQA: gl.constexpr, ALL_BAND: gl.constexpr, P_BLK_LIM: gl.constexpr,
):
    for it in range(it_beg, it_end):
        slot = it % NST
        q_phase = (it // NST) & 1
        blk = it // GQA
        has_p = ALL_BAND or (blk < P_BLK_LIM)
        if (it % GQA) == 0 and has_p:
            pslot = blk & 1
            p_phase = (blk >> 1) & 1
            mbarrier.wait(bars_p_full.index(pslot), phase=p_phase, deps=(pw_smem,))
        mbarrier.wait(bars_q_full.index(slot), phase=q_phase, deps=(q_smem, do_smem, r_smem))
        gl.thread_barrier()
        mbarrier.arrive(bars_q_empty.index(slot))
        if (it % GQA) == (GQA - 1) and has_p:
            mbarrier.arrive(bars_p_empty.index(blk & 1))


@gluon.jit
def _ws12_dkv_run_range(
    it_beg, it_lim, LD_PK,
    k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
    bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
    offs_n, lim_n, col_idx,
    n0, hi_wg, ld_base_it, sm_scale, dk, dv,
    NST: gl.constexpr, GQA: gl.constexpr, HAS_BAND: gl.constexpr,
):
    NW: gl.constexpr = 4
    BM: gl.constexpr = q_smem.shape[1]
    BN: gl.constexpr = k_wg.shape[0]
    HD: gl.constexpr = k_wg.shape[1]
    LAGW: gl.constexpr = t_wg.shape[0]
    SKEWP: gl.constexpr = 8

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BM, 16])
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    u_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP]], [LAGW, BM], [0, 1])

    dk = warpgroup_mma_init(dk)
    dv = warpgroup_mma_init(dv)
    p16 = gl.zeros([BN, BM], gl.bfloat16, a_o)
    ds16 = gl.zeros([BN, BM], gl.bfloat16, a_o)

    for it in range(it_beg, it_lim):
        slot = it % NST
        q_phase = (it // NST) & 1
        blk = it // GQA
        m0 = n0 + blk * BM
        pslot = blk & 1

        if HAS_BAND and ((it % GQA) == 0):
            mbarrier.wait(bars_p_full.index(pslot), phase=(blk >> 1) & 1, deps=(pw_smem,))
        mbarrier.wait(bars_q_full.index(slot), phase=q_phase, deps=(q_smem, do_smem, r_smem))

        qb = q_smem.index(slot)
        dob = do_smem.index(slot)

        if HAS_BAND:
            tt_tok = warpgroup_mma(pw_smem.index(pslot), r_smem.index(slot).permute([1, 0]),
                                   gl.zeros([LAGW, BM], gl.float32, mma_t), use_acc=False, is_async=True)
            tt, dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[tt_tok, dv, dk, p16, ds16])
            if it > it_beg:
                mbarrier.arrive(bars_q_empty.index((it - 1) % NST))
                if (it % GQA) == 0:
                    mbarrier.arrive(bars_p_empty.index((blk - 1) & 1))
            t_wg.store(tt)
            st_tok = warpgroup_mma(k_wg, qb.permute([1, 0]),
                                   gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            dpt_tok = warpgroup_mma(v_wg, dob.permute([1, 0]),
                                    gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            gl.thread_barrier()
        else:
            dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
            if it > it_beg:
                mbarrier.arrive(bars_q_empty.index((it - 1) % NST))
            st_tok = warpgroup_mma(k_wg, qb.permute([1, 0]),
                                   gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)
            dpt_tok = warpgroup_mma(v_wg, dob.permute([1, 0]),
                                    gl.zeros([BN, BM], gl.float32, mma_kt), use_acc=False, is_async=True)

        offs_m = m0 + col_idx
        mask_m = offs_m < hi_wg
        pk_off = gl.multiple_of((ld_base_it + it) * (2 * BM), 2 * BM)
        lse = gl.where(mask_m, gl.load(LD_PK + pk_off + col_idx), 0.0)
        delta = gl.where(mask_m, gl.load(LD_PK + pk_off + BM + col_idx), 0.0)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])

        st = warpgroup_mma_wait(1, deps=[st_tok])
        if HAS_BAND:
            bias = t_wg._reinterpret(gl.float32, [LAGW, BM], u_l).slice(BN, BN, dim=0).load(mma_kt)
            st = st * sm_scale + bias
        else:
            st = st * sm_scale

        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma_wait(0, deps=[dpt_tok])
        p16 = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv = warpgroup_mma(p16, dob, dv, is_async=True)
        ds16 = gl.convert_layout((pt * (dpt - delta[None, :])).to(gl.bfloat16), a_o)
        dk = warpgroup_mma(ds16, qb, dk, is_async=True)

    dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
    gl.thread_barrier()
    if it_lim > it_beg:
        last_it = it_lim - 1
        mbarrier.arrive(bars_q_empty.index(last_it % NST))
        if HAS_BAND and ((last_it % GQA) == (GQA - 1)):
            mbarrier.arrive(bars_p_empty.index((last_it // GQA) & 1))
    return dk, dv


@gluon.jit
def _ws12_dkv_consumer(
    desc_dk, desc_dv, LD_PK, DE,
    k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
    bar_kv, bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
    cfg_gqa, cfg_flags, cfg_wg, cfg_rel, cfg_win,
    n0, hi_wg, hi_cta, kv_col, ld_base_it, N, sm_scale,
):
    NW: gl.constexpr = 4
    NST: gl.constexpr = q_smem.shape[0]
    BM: gl.constexpr = q_smem.shape[1]
    BN: gl.constexpr = k_wg.shape[0]
    HD: gl.constexpr = k_wg.shape[1]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    REL: gl.constexpr = cfg_rel.shape[0]
    WINDOW: gl.constexpr = cfg_win.shape[0]
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    IS_SLIDING: gl.constexpr = (FLAGS & 1) != 0
    ALL_BAND: gl.constexpr = (FLAGS & 2) != 0
    P_BLK_LIM: gl.constexpr = 2 + (BN + REL + BM - 2) // BM

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)

    n_wg = n0 + WG_ID * BN
    offs_n = n_wg + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, WINDOW - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

    n_blk_cta = gl.where(hi_cta > n0, gl.cdiv(hi_cta - n0, BM), 0)
    n_it_cta = n_blk_cta * GQA
    start_blk: gl.constexpr = 2 * WG_ID
    it_start = gl.minimum(start_blk * GQA, n_it_cta)
    blk_end_wg = gl.where(hi_wg > n_wg, start_blk + gl.cdiv(hi_wg - n_wg, BM), start_blk)
    it_end = gl.minimum(blk_end_wg * GQA, n_it_cta)

    col_idx = gl.max_contiguous(gl.multiple_of(gl.arange(0, BM, layout=col_q), 2), 2)

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)

    mbarrier.wait(bar_kv, phase=0, deps=(k_wg, v_wg))

    if WG_ID == 1:
        _ws12_dkv_drain(0, it_start, q_smem, do_smem, r_smem, pw_smem,
                        bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
                        NST, GQA, ALL_BAND, P_BLK_LIM)

    if ALL_BAND:
        dk, dv = _ws12_dkv_run_range(
            it_start, it_end, LD_PK,
            k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
            bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
            offs_n, lim_n, col_idx,
            n0, hi_wg, ld_base_it, sm_scale, dk, dv,
            NST, GQA, True,
        )
    else:
        it_mid = gl.minimum(gl.maximum(it_start, P_BLK_LIM * GQA), it_end)
        dk, dv = _ws12_dkv_run_range(
            it_start, it_mid, LD_PK,
            k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
            bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
            offs_n, lim_n, col_idx,
            n0, hi_wg, ld_base_it, sm_scale, dk, dv,
            NST, GQA, True,
        )
        dk, dv = _ws12_dkv_run_range(
            it_mid, it_end, LD_PK,
            k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
            bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
            offs_n, lim_n, col_idx,
            n0, hi_wg, ld_base_it, sm_scale, dk, dv,
            NST, GQA, False,
        )

    _ws12_dkv_drain(it_end, n_it_cta, q_smem, do_smem, r_smem, pw_smem,
                    bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
                    NST, GQA, ALL_BAND, P_BLK_LIM)

    if n_wg < N:
        gl.thread_barrier()
        k_wg.store((dk * sm_scale).to(gl.bfloat16))
        v_wg.store(dv.to(gl.bfloat16))
        fence_async_shared()
        gl.thread_barrier()
        tma.async_copy_shared_to_global(desc_dk, [n_wg, kv_col], k_wg)
        tma.async_copy_shared_to_global(desc_dv, [n_wg, kv_col], v_wg)
        tma.store_wait(0)


@gluon.jit
def _bwd_dkv_sr19_ws12_pk(
    desc_q, desc_do, desc_r, desc_pb, desc_k, desc_v, desc_dk, desc_dv,
    LD_PK, DE, QHI,
    nb_m, nb_n64, N, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, NST: gl.constexpr, SKEWP: gl.constexpr,
):
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    FLAGS: gl.constexpr = 4 + (1 if IS_SLIDING else 0) + (2 if ALL_BAND else 0)

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * (2 * BN)
    kv_col = pid_kv * HD

    hi0 = gl.load(QHI + 2 * pid_n)
    has_wg1 = (2 * pid_n + 1) < nb_n64
    hi1 = gl.load(QHI + 2 * pid_n + 1, mask=has_wg1, other=0)
    hi_cta = gl.maximum(hi0, hi1)
    ld_base_it = (pid_kv * nb_m + (n0 // BM)) * GQA

    k0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_k.layout)
    v0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_v.layout)
    k1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_k.layout)
    v1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_v.layout)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, HD], desc_q.layout)
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, HD], desc_do.layout)
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, BM, DR], desc_r.layout)
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], desc_pb.layout)
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [2, LAGW, DR], desc_pb.layout)

    t_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, SKEWP]], [LAGW, BM], [0, 1])
    t0_smem = gl.allocate_shared_memory(gl.float32, [LAGW, BM], t_l)
    t1_smem = gl.allocate_shared_memory(gl.float32, [LAGW, BM], t_l)

    bar_kv = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bars_q_full = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_q_empty = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_p_full = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p_empty = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())

    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    cfg_rel = gl.allocate_shared_memory(gl.int64, [REL, 1], mbarrier.MBarrierLayout())
    cfg_win = gl.allocate_shared_memory(gl.int64, [WINDOW if IS_SLIDING else 1, 1], mbarrier.MBarrierLayout())

    mbarrier.init(bar_kv, count=1)
    for s in gl.static_range(NST):
        mbarrier.init(bars_q_full.index(s), count=1)
        mbarrier.init(bars_q_empty.index(s), count=2)
    for s in gl.static_range(2):
        mbarrier.init(bars_p_full.index(s), count=1)
        mbarrier.init(bars_p_empty.index(s), count=2)
    fence_async_shared()
    gl.thread_barrier()

    TX_KV_ALL: gl.constexpr = 4 * BN * HD * 2
    mbarrier.expect(bar_kv, TX_KV_ALL)
    tma.async_copy_global_to_shared(desc_k, [n0, kv_col], bar_kv, k0_smem)
    tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bar_kv, v0_smem)
    tma.async_copy_global_to_shared(desc_k, [n0 + BN, kv_col], bar_kv, k1_smem)
    tma.async_copy_global_to_shared(desc_v, [n0 + BN, kv_col], bar_kv, v1_smem)

    p_args = (
        desc_q, desc_do, desc_r, desc_pb,
        q_smem, do_smem, r_smem, pw0_smem, pw1_smem,
        bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
        cfg_gqa, cfg_flags, cfg_rel,
        n0, hi_cta, pid_kv,
    )
    c0_args = (
        desc_dk, desc_dv, LD_PK, DE,
        k0_smem, v0_smem, q_smem, do_smem, r_smem, pw0_smem, t0_smem,
        bar_kv, bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
        cfg_gqa, cfg_flags, cfg_wg0, cfg_rel, cfg_win,
        n0, hi0, hi_cta, kv_col, ld_base_it, N, sm_scale,
    )
    c1_args = (
        desc_dk, desc_dv, LD_PK, DE,
        k1_smem, v1_smem, q_smem, do_smem, r_smem, pw1_smem, t1_smem,
        bar_kv, bars_q_full, bars_q_empty, bars_p_full, bars_p_empty,
        cfg_gqa, cfg_flags, cfg_wg1, cfg_rel, cfg_win,
        n0, hi1, hi_cta, kv_col, ld_base_it, N, sm_scale,
    )
    gl.warp_specialize(
        [(_ws12_dkv_producer, p_args), (_ws12_dkv_consumer, c0_args), (_ws12_dkv_consumer, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    mbarrier.invalidate(bar_kv)
    for s in gl.static_range(NST):
        mbarrier.invalidate(bars_q_full.index(s))
        mbarrier.invalidate(bars_q_empty.index(s))
    for s in gl.static_range(2):
        mbarrier.invalidate(bars_p_full.index(s))
        mbarrier.invalidate(bars_p_empty.index(s))


# ------------------------------------------------------------------ Wave 11 (`sr19_dkv_ws12_rm64_pk`):
# Full-width `RM = 64` GQA-packed 12-warp `gl.warp_specialize` (`4` TMA producer + `2 x 4` WGMMA consumers):
#   - Packs all `GQA` query heads of `BM_TOK = 64 // GQA` tokens into `RM = 64` columns so ALL FOUR `HD=128` WGMMAs
#     (`st = k_wg @ qb^T`, `dpt = v_wg @ dob^T`, `dv += p16 @ dob`, `dk += ds16 @ qb` — 96% of Tensor Core FLOPs)
#     execute as full-width `GMMA.64x64x16` + `GMMA.64x128x16` (`0` narrow `GMMA.64x32x16`), cutting loop iterations,
#     mbarrier ops, and `k_wg`/`v_wg` SMEM reads by `50%` vs `ws12_pk`.
#   - Stages the `DR = 16` relative-position bias in four `[128, 16]` quarters through `t_wg[128, 16]` (`165.14 KiB`
#     total CTA SMEM -> `62 KiB` L1 cache/SM, `0 STL` inner-loop register spills across all `GQA=4` loops).
@triton.jit
def _pack_lse_delta_rm64_kernel(
    LSE, DELTA, OUT,
    ssn, ssh, sdn, sdh, nb_m, N,
    GQA: tl.constexpr, BM_TOK: tl.constexpr,
):
    blk = tl.program_id(0)
    kv = tl.program_id(1)
    c = tl.arange(0, 64)
    g = c // BM_TOK
    m_loc = c % BM_TOK
    h = kv * GQA + g
    m = blk * BM_TOK + m_loc
    mask_m = m < N
    lse_v = tl.load(LSE + m.to(tl.int64) * ssn + h * ssh, mask=mask_m, other=0.0)
    del_v = tl.load(DELTA + m.to(tl.int64) * sdn + h * sdh, mask=mask_m, other=0.0)
    base = (kv * nb_m + blk).to(tl.int64) * 128
    tl.store(OUT + base + c, lse_v)
    tl.store(OUT + base + 64 + c, del_v)


@gluon.jit
def _ws12_rm64_producer(
    desc_q, desc_do, desc_r, desc_pb,
    q_smem, do_smem, r_smem, pw0_smem, pw1_smem,
    bars_q_full, bars_p_full, bars_empty,
    cfg_gqa, cfg_flags, cfg_rel8,
    n0, hi_cta, pid_kv,
):
    NST: gl.constexpr = q_smem.shape[0]
    RM: gl.constexpr = q_smem.shape[1]
    HD: gl.constexpr = q_smem.shape[2]
    DR: gl.constexpr = r_smem.shape[2]
    LAGW: gl.constexpr = pw0_smem.shape[1]
    BN: gl.constexpr = LAGW // 2
    GQA: gl.constexpr = cfg_gqa.shape[0]
    BM_TOK: gl.constexpr = RM // GQA
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    ALL_BAND: gl.constexpr = (FLAGS & 2) != 0
    REL: gl.constexpr = cfg_rel8.shape[0] * 8
    P_BLK_LIM: gl.constexpr = 1 + (2 * BN + REL - 2) // BM_TOK
    TX_QD: gl.constexpr = 2 * RM * HD * 2
    TX_RP: gl.constexpr = (RM * DR + 2 * LAGW * DR) * 2

    n_blk = gl.where(hi_cta > n0, gl.cdiv(hi_cta - n0, BM_TOK), 0)
    h0 = pid_kv * GQA

    for blk in range(0, n_blk):
        slot = blk % NST
        if blk >= NST:
            empty_phase = ((blk - NST) // NST) & 1
            mbarrier.wait(
                bars_empty.index(slot), phase=empty_phase,
                deps=(q_smem, do_smem, r_smem, pw0_smem, pw1_smem),
            )
        m0 = n0 + blk * BM_TOK
        q_dst = q_smem.index(slot)
        do_dst = do_smem.index(slot)
        r_dst = r_smem.index(slot)

        need_p = True if ALL_BAND else (blk < P_BLK_LIM)
        if need_p:
            p_row0 = REL - 1 - m0 + n0 - BN
            mbarrier.expect(bars_p_full.index(slot), TX_RP)
            for g in gl.static_range(GQA):
                tma.async_copy_global_to_shared(
                    desc_r, [m0, (h0 + g) * DR], bars_p_full.index(slot), r_dst.slice(g * BM_TOK, BM_TOK, dim=0)
                )
            tma.async_copy_global_to_shared(desc_pb, [p_row0, 0], bars_p_full.index(slot), pw0_smem.index(slot))
            tma.async_copy_global_to_shared(desc_pb, [p_row0 + BN, 0], bars_p_full.index(slot), pw1_smem.index(slot))

        mbarrier.expect(bars_q_full.index(slot), TX_QD)
        for g in gl.static_range(GQA):
            tma.async_copy_global_to_shared(
                desc_q, [m0, (h0 + g) * HD], bars_q_full.index(slot), q_dst.slice(g * BM_TOK, BM_TOK, dim=0)
            )
            tma.async_copy_global_to_shared(
                desc_do, [m0, (h0 + g) * HD], bars_q_full.index(slot), do_dst.slice(g * BM_TOK, BM_TOK, dim=0)
            )


@gluon.jit
def _ws12_rm64_drain(
    blk_beg, blk_lim,
    q_smem, do_smem, r_smem, pw_smem,
    bars_q_full, bars_p_full, bars_empty,
    NST: gl.constexpr, ALL_BAND: gl.constexpr, P_BLK_LIM: gl.constexpr,
):
    for blk in range(blk_beg, blk_lim):
        slot = blk % NST
        phase = (blk // NST) & 1
        has_p = True if ALL_BAND else (blk < P_BLK_LIM)
        if has_p:
            mbarrier.wait(bars_p_full.index(slot), phase=phase, deps=(r_smem, pw_smem))
        mbarrier.wait(bars_q_full.index(slot), phase=phase, deps=(q_smem, do_smem))
        gl.thread_barrier()
        mbarrier.arrive(bars_empty.index(slot))


@gluon.jit
def _load_u16_window(u_view, row0: gl.constexpr, BN: gl.constexpr, Q_RM: gl.constexpr, mma_kt_q: gl.constexpr):
    if row0 == BN:
        return u_view.slice(BN, BN, dim=0).load(mma_kt_q)
    blk16: gl.constexpr = gl.BlockedLayout([1, 2], [16, 2], [1, 4], [1, 0])
    s0 = u_view.slice(row0, 16, dim=0).load(blk16)
    s1 = u_view.slice(row0 + 16, 16, dim=0).load(blk16)
    s2 = u_view.slice(row0 + 32, 16, dim=0).load(blk16)
    s3 = u_view.slice(row0 + 48, 16, dim=0).load(blk16)
    s01 = gl.join(s0, s1).permute([2, 0, 1]).reshape([32, Q_RM])
    s23 = gl.join(s2, s3).permute([2, 0, 1]).reshape([32, Q_RM])
    return gl.convert_layout(gl.join(s01, s23).permute([2, 0, 1]).reshape([BN, Q_RM]), mma_kt_q)


@gluon.jit
def _ws12_rm64_run_range(
    blk_beg, blk_lim, LD_PK,
    k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
    bars_q_full, bars_p_full, bars_empty,
    offs_n, lim_n,
    n0, hi_wg, ld_base_blk, sm_scale, dk, dv,
    NST: gl.constexpr, GQA: gl.constexpr, HAS_BAND: gl.constexpr,
):
    NW: gl.constexpr = 4
    RM: gl.constexpr = q_smem.shape[1]
    Q_RM: gl.constexpr = t_wg.shape[1]
    BM_TOK: gl.constexpr = RM // GQA
    BN: gl.constexpr = k_wg.shape[0]
    HD: gl.constexpr = k_wg.shape[1]
    LAGW: gl.constexpr = pw_smem.shape[1]
    SKEWP: gl.constexpr = 8

    R0: gl.constexpr = BN
    R1: gl.constexpr = (BN - 16) if GQA <= 2 else BN
    R2: gl.constexpr = (BN - 32) if GQA == 1 else BN
    R3: gl.constexpr = (BN - 48) if GQA == 1 else ((BN - 16) if GQA == 2 else BN)

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, RM, 16])
    mma_kt_q: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, Q_RM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    mma_t_q: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, Q_RM, 16])
    col_q: gl.constexpr = gl.SliceLayout(0, mma_kt)
    a_o: gl.constexpr = gl.DotOperandLayout(0, mma_o, 2)
    u_l16: gl.constexpr = (
        gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP]], [LAGW, Q_RM], [0, 1])
        if GQA <= 4
        else gl.PaddedSharedLayout.with_identity_for([[2 * LAGW, SKEWP], [BM_TOK * LAGW, BM_TOK]], [LAGW, Q_RM], [0, 1])
    )

    dk = warpgroup_mma_init(dk)
    dv = warpgroup_mma_init(dv)
    p16 = gl.zeros([BN, RM], gl.bfloat16, a_o)
    ds16 = gl.zeros([BN, RM], gl.bfloat16, a_o)

    for blk in range(blk_beg, blk_lim):
        slot = blk % NST
        phase = (blk // NST) & 1
        m0 = n0 + blk * BM_TOK

        qb = q_smem.index(slot)
        dob = do_smem.index(slot)

        if HAS_BAND:
            mbarrier.wait(bars_q_full.index(slot), phase=phase, deps=(q_smem, do_smem))
            st_tok = warpgroup_mma(
                k_wg, qb.permute([1, 0]),
                gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True,
            )
            st, dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[st_tok, dv, dk, p16, ds16])
            st = st * sm_scale
            st_2h = st.reshape([BN, 2, 2 * Q_RM]).permute([0, 2, 1])
            st01, st23 = gl.split(st_2h)
            st0, st1 = gl.split(st01.reshape([BN, 2, Q_RM]).permute([0, 2, 1]))
            st2, st3 = gl.split(st23.reshape([BN, 2, Q_RM]).permute([0, 2, 1]))
            st0 = gl.convert_layout(st0, mma_kt_q)
            st1 = gl.convert_layout(st1, mma_kt_q)
            st2 = gl.convert_layout(st2, mma_kt_q)
            st3 = gl.convert_layout(st3, mma_kt_q)

            mbarrier.wait(bars_p_full.index(slot), phase=phase, deps=(r_smem, pw_smem))
            if blk > blk_beg:
                mbarrier.arrive(bars_empty.index((blk - 1) % NST))
            pwb = pw_smem.index(slot)
            rb = r_smem.index(slot)
            u_view = t_wg._reinterpret(gl.float32, [LAGW, Q_RM], u_l16)

            tt0_tok = warpgroup_mma(
                pwb, rb.slice(0, Q_RM, dim=0).permute([1, 0]),
                gl.zeros([LAGW, Q_RM], gl.float32, mma_t_q), use_acc=False, is_async=True,
            )
            tt0 = warpgroup_mma_wait(0, deps=[tt0_tok])
            gl.thread_barrier()
            t_wg.store(tt0)
            tt1_tok = warpgroup_mma(
                pwb, rb.slice(Q_RM, Q_RM, dim=0).permute([1, 0]),
                gl.zeros([LAGW, Q_RM], gl.float32, mma_t_q), use_acc=False, is_async=True,
            )
            gl.thread_barrier()
            st0 = st0 + _load_u16_window(u_view, R0, BN, Q_RM, mma_kt_q)

            tt1 = warpgroup_mma_wait(0, deps=[tt1_tok])
            gl.thread_barrier()
            t_wg.store(tt1)
            tt2_tok = warpgroup_mma(
                pwb, rb.slice(2 * Q_RM, Q_RM, dim=0).permute([1, 0]),
                gl.zeros([LAGW, Q_RM], gl.float32, mma_t_q), use_acc=False, is_async=True,
            )
            gl.thread_barrier()
            st1 = st1 + _load_u16_window(u_view, R1, BN, Q_RM, mma_kt_q)

            tt2 = warpgroup_mma_wait(0, deps=[tt2_tok])
            gl.thread_barrier()
            t_wg.store(tt2)
            tt3_tok = warpgroup_mma(
                pwb, rb.slice(3 * Q_RM, Q_RM, dim=0).permute([1, 0]),
                gl.zeros([LAGW, Q_RM], gl.float32, mma_t_q), use_acc=False, is_async=True,
            )
            gl.thread_barrier()
            st2 = st2 + _load_u16_window(u_view, R2, BN, Q_RM, mma_kt_q)

            tt3 = warpgroup_mma_wait(0, deps=[tt3_tok])
            gl.thread_barrier()
            t_wg.store(tt3)
            dpt_tok = warpgroup_mma(
                v_wg, dob.permute([1, 0]),
                gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True,
            )
            gl.thread_barrier()
            st3 = st3 + _load_u16_window(u_view, R3, BN, Q_RM, mma_kt_q)

            s01 = gl.join(st0, st1).permute([0, 2, 1]).reshape([BN, 2 * Q_RM])
            s23 = gl.join(st2, st3).permute([0, 2, 1]).reshape([BN, 2 * Q_RM])
            st = gl.convert_layout(gl.join(s01, s23).permute([0, 2, 1]).reshape([BN, RM]), mma_kt)
        else:
            mbarrier.wait(bars_q_full.index(slot), phase=phase, deps=(q_smem, do_smem))
            dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
            if blk > blk_beg:
                mbarrier.arrive(bars_empty.index((blk - 1) % NST))
            st_tok = warpgroup_mma(
                k_wg, qb.permute([1, 0]),
                gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True,
            )
            dpt_tok = warpgroup_mma(
                v_wg, dob.permute([1, 0]),
                gl.zeros([BN, RM], gl.float32, mma_kt), use_acc=False, is_async=True,
            )
            st = warpgroup_mma_wait(1, deps=[st_tok])
            st = st * sm_scale

        col_idx = gl.max_contiguous(gl.multiple_of(gl.arange(0, RM, layout=col_q), 2), 2)
        offs_m = m0 + (col_idx % BM_TOK)
        mask_m = offs_m < hi_wg
        pk_off = gl.multiple_of((ld_base_blk + blk) * 128, 128)
        lse = gl.where(mask_m, gl.load(LD_PK + pk_off + col_idx), 0.0)
        dist = offs_m[None, :] - offs_n[:, None]
        valid = mask_m[None, :] & (dist >= 0) & (dist <= lim_n[:, None])

        st = gl.where(valid, st, -float("inf"))
        pt = gl.exp(st - lse[None, :])
        dpt = warpgroup_mma_wait(0, deps=[dpt_tok])
        delta = gl.where(mask_m, gl.load(LD_PK + pk_off + 64 + col_idx), 0.0)
        ds16 = gl.convert_layout((pt * (dpt - delta[None, :])).to(gl.bfloat16), a_o)
        p16 = gl.convert_layout(pt.to(gl.bfloat16), a_o)
        dv = warpgroup_mma(p16, dob, dv, is_async=True)
        dk = warpgroup_mma(ds16, qb, dk, is_async=True)

    dv, dk, p16, ds16 = warpgroup_mma_wait(0, deps=[dv, dk, p16, ds16])
    gl.thread_barrier()
    if blk_lim > blk_beg:
        mbarrier.arrive(bars_empty.index((blk_lim - 1) % NST))
    return dk, dv


@gluon.jit
def _ws12_rm64_consumer(
    desc_dk, desc_dv, LD_PK, DE,
    k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
    bar_kv, bars_q_full, bars_p_full, bars_empty,
    cfg_gqa, cfg_flags, cfg_wg, cfg_rel8,
    n0, hi_wg, hi_cta, kv_col, ld_base_blk, N, win_i32, sm_scale,
):
    NW: gl.constexpr = 4
    NST: gl.constexpr = q_smem.shape[0]
    RM: gl.constexpr = q_smem.shape[1]
    BN: gl.constexpr = k_wg.shape[0]
    HD: gl.constexpr = k_wg.shape[1]
    GQA: gl.constexpr = cfg_gqa.shape[0]
    BM_TOK: gl.constexpr = RM // GQA
    WG_ID: gl.constexpr = cfg_wg.shape[0] - 1
    REL: gl.constexpr = cfg_rel8.shape[0] * 8
    FLAGS: gl.constexpr = cfg_flags.shape[0]
    IS_SLIDING: gl.constexpr = (FLAGS & 1) != 0
    ALL_BAND: gl.constexpr = (FLAGS & 2) != 0
    P_BLK_LIM: gl.constexpr = 1 + (2 * BN + REL - 2) // BM_TOK

    mma_kt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, RM, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, HD, 16])
    row_k: gl.constexpr = gl.SliceLayout(1, mma_kt)

    n_wg = n0 + WG_ID * BN
    offs_n = n_wg + gl.arange(0, BN, layout=row_k)
    mask_n = offs_n < N
    de_n = gl.load(DE + offs_n, mask=mask_n, other=0)
    lim_n = de_n - 1 - offs_n
    if IS_SLIDING:
        lim_n = gl.minimum(lim_n, win_i32 - 1)
    lim_n = gl.where(mask_n, lim_n, -1)

    n_blk_cta = gl.where(hi_cta > n0, gl.cdiv(hi_cta - n0, BM_TOK), 0)
    start_blk: gl.constexpr = GQA * WG_ID
    blk_start = gl.minimum(start_blk, n_blk_cta)
    blk_end_wg = gl.where(hi_wg > n_wg, start_blk + gl.cdiv(hi_wg - n_wg, BM_TOK), start_blk)
    blk_end = gl.minimum(blk_end_wg, n_blk_cta)

    dk = gl.zeros([BN, HD], gl.float32, mma_o)
    dv = gl.zeros([BN, HD], gl.float32, mma_o)

    mbarrier.wait(bar_kv, phase=0, deps=(k_wg, v_wg))

    if WG_ID == 1:
        _ws12_rm64_drain(
            0, blk_start, q_smem, do_smem, r_smem, pw_smem,
            bars_q_full, bars_p_full, bars_empty, NST, ALL_BAND, P_BLK_LIM,
        )

    if ALL_BAND:
        dk, dv = _ws12_rm64_run_range(
            blk_start, blk_end, LD_PK,
            k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
            bars_q_full, bars_p_full, bars_empty,
            offs_n, lim_n,
            n0, hi_wg, ld_base_blk, sm_scale, dk, dv,
            NST, GQA, True,
        )
    else:
        blk_mid = gl.minimum(gl.maximum(blk_start, P_BLK_LIM), blk_end)
        dk, dv = _ws12_rm64_run_range(
            blk_start, blk_mid, LD_PK,
            k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
            bars_q_full, bars_p_full, bars_empty,
            offs_n, lim_n,
            n0, hi_wg, ld_base_blk, sm_scale, dk, dv,
            NST, GQA, True,
        )
        dk, dv = _ws12_rm64_run_range(
            blk_mid, blk_end, LD_PK,
            k_wg, v_wg, q_smem, do_smem, r_smem, pw_smem, t_wg,
            bars_q_full, bars_p_full, bars_empty,
            offs_n, lim_n,
            n0, hi_wg, ld_base_blk, sm_scale, dk, dv,
            NST, GQA, False,
        )

    _ws12_rm64_drain(
        blk_end, n_blk_cta, q_smem, do_smem, r_smem, pw_smem,
        bars_q_full, bars_p_full, bars_empty, NST, ALL_BAND, P_BLK_LIM,
    )

    if n_wg < N:
        gl.thread_barrier()
        k_wg.store((dk * sm_scale).to(gl.bfloat16))
        v_wg.store(dv.to(gl.bfloat16))
        fence_async_shared()
        gl.thread_barrier()
        tma.async_copy_shared_to_global(desc_dk, [n_wg, kv_col], k_wg)
        tma.async_copy_shared_to_global(desc_dv, [n_wg, kv_col], v_wg)
        tma.store_wait(0)


@gluon.jit
def _bwd_dkv_sr19_ws12_rm64_pk(
    desc_q, desc_do, desc_r, desc_pb, desc_k, desc_v, desc_dk, desc_dv,
    LD_PK, DE, QHI,
    nb_m, nb_n64, N, win_i32, sm_scale,
    GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, RM: gl.constexpr, BN: gl.constexpr,
    LAGW: gl.constexpr, NST: gl.constexpr, SKEWP: gl.constexpr,
):
    gl.static_assert(RM == 64 and BN == 64 and LAGW == 128 and NST == 2)
    Q_RM: gl.constexpr = 16
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    FLAGS: gl.constexpr = 4 + (1 if IS_SLIDING else 0) + (2 if ALL_BAND else 0)
    REL8: gl.constexpr = REL // 8

    pid_n = gl.program_id(0)
    pid_kv = gl.program_id(1)
    n0 = pid_n * (2 * BN)
    kv_col = pid_kv * HD

    hi0 = gl.load(QHI + 2 * pid_n)
    has_wg1 = (2 * pid_n + 1) < nb_n64
    hi1 = gl.load(QHI + 2 * pid_n + 1, mask=has_wg1, other=0)
    hi_cta = gl.maximum(hi0, hi1)
    ld_base_blk = pid_kv * nb_m + (n0 // (RM // GQA))

    sw_hd: gl.constexpr = gl.NVMMASharedLayout(128, 16)
    sw_dr: gl.constexpr = gl.NVMMASharedLayout(32, 16)
    k0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_k.layout)
    v0_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_v.layout)
    k1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_k.layout)
    v1_smem = gl.allocate_shared_memory(gl.bfloat16, [BN, HD], desc_v.layout)

    q_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, RM, HD], sw_hd)
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, RM, HD], sw_hd)
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, RM, DR], sw_dr)
    pw0_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], desc_pb.layout)
    pw1_smem = gl.allocate_shared_memory(gl.bfloat16, [NST, LAGW, DR], desc_pb.layout)

    t_l16: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1], [2 * LAGW, SKEWP]], [LAGW, Q_RM], [0, 1])
    t0_smem = gl.allocate_shared_memory(gl.float32, [LAGW, Q_RM], t_l16)
    t1_smem = gl.allocate_shared_memory(gl.float32, [LAGW, Q_RM], t_l16)

    bar_kv = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bars_q_full = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_p_full = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())
    bars_empty = gl.allocate_shared_memory(gl.int64, [NST, 1], mbarrier.MBarrierLayout())

    cfg_gqa = gl.allocate_shared_memory(gl.int64, [GQA, 1], mbarrier.MBarrierLayout())
    cfg_flags = gl.allocate_shared_memory(gl.int64, [FLAGS, 1], mbarrier.MBarrierLayout())
    cfg_wg0 = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    cfg_wg1 = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    cfg_rel8 = gl.allocate_shared_memory(gl.int64, [REL8, 1], mbarrier.MBarrierLayout())

    mbarrier.init(bar_kv, count=1)
    for s in gl.static_range(NST):
        mbarrier.init(bars_q_full.index(s), count=1)
        mbarrier.init(bars_p_full.index(s), count=1)
        mbarrier.init(bars_empty.index(s), count=2)
    fence_async_shared()
    gl.thread_barrier()

    TX_KV_ALL: gl.constexpr = 4 * BN * HD * 2
    mbarrier.expect(bar_kv, TX_KV_ALL)
    tma.async_copy_global_to_shared(desc_k, [n0, kv_col], bar_kv, k0_smem)
    tma.async_copy_global_to_shared(desc_v, [n0, kv_col], bar_kv, v0_smem)
    tma.async_copy_global_to_shared(desc_k, [n0 + BN, kv_col], bar_kv, k1_smem)
    tma.async_copy_global_to_shared(desc_v, [n0 + BN, kv_col], bar_kv, v1_smem)

    p_args = (
        desc_q, desc_do, desc_r, desc_pb,
        q_smem, do_smem, r_smem, pw0_smem, pw1_smem,
        bars_q_full, bars_p_full, bars_empty,
        cfg_gqa, cfg_flags, cfg_rel8,
        n0, hi_cta, pid_kv,
    )
    c0_args = (
        desc_dk, desc_dv, LD_PK, DE,
        k0_smem, v0_smem, q_smem, do_smem, r_smem, pw0_smem, t0_smem,
        bar_kv, bars_q_full, bars_p_full, bars_empty,
        cfg_gqa, cfg_flags, cfg_wg0, cfg_rel8,
        n0, hi0, hi_cta, kv_col, ld_base_blk, N, win_i32, sm_scale,
    )
    c1_args = (
        desc_dk, desc_dv, LD_PK, DE,
        k1_smem, v1_smem, q_smem, do_smem, r_smem, pw1_smem, t1_smem,
        bar_kv, bars_q_full, bars_p_full, bars_empty,
        cfg_gqa, cfg_flags, cfg_wg1, cfg_rel8,
        n0, hi1, hi_cta, kv_col, ld_base_blk, N, win_i32, sm_scale,
    )
    gl.warp_specialize(
        [(_ws12_rm64_producer, p_args), (_ws12_rm64_consumer, c0_args), (_ws12_rm64_consumer, c1_args)],
        worker_num_warps=[4, 4],
        worker_num_regs=[240, 240],
    )
    mbarrier.invalidate(bar_kv)
    for s in gl.static_range(NST):
        mbarrier.invalidate(bars_q_full.index(s))
        mbarrier.invalidate(bars_p_full.index(s))
        mbarrier.invalidate(bars_empty.index(s))


def _make_dkv_tma_descs(q, do, r, pb_rev, k, v, dk, dv, BM, BN, LAGW):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    REL = pb_rev.shape[0]
    sw_hd = gl.NVMMASharedLayout(128, 16)
    sw_dr = gl.NVMMASharedLayout(32, 16)
    desc_q = TensorDescriptor(q, [N, H * HD], [H * HD, 1], [BM, HD], sw_hd)
    desc_do = TensorDescriptor(do, [N, H * HD], [H * HD, 1], [BM, HD], sw_hd)
    desc_r = TensorDescriptor(r, [N, H * DR], [H * DR, 1], [BM, DR], sw_dr)
    desc_pb = TensorDescriptor(pb_rev, [REL, DR], [DR, 1], [LAGW, DR], sw_dr)
    desc_k = TensorDescriptor(k, [N, KV * HD], [KV * HD, 1], [BN, HD], sw_hd)
    desc_v = TensorDescriptor(v, [N, KV * HD], [KV * HD, 1], [BN, HD], sw_hd)
    desc_dk = TensorDescriptor(dk, [N, KV * HD], [KV * HD, 1], [BN, HD], sw_hd)
    desc_dv = TensorDescriptor(dv, [N, KV * HD], [KV * HD, 1], [BN, HD], sw_hd)
    return desc_q, desc_do, desc_r, desc_pb, desc_k, desc_v, desc_dk, desc_dv


def run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                 pipe2=True, pack_ld=False, ws12=False, ws12_rm64=False):
    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0 or rel_ext < 16 or (rel_ext % 8) != 0 or (is_sliding and window < 1):
        raise ValueError(
            f"sr19_dkv unsupported shape: HD={HD}, DR={DR}, H={H}, KV={KV}, rel_ext={rel_ext}, win={window}"
        )
    GQA = H // KV
    if ws12_rm64 and GQA not in (1, 2, 4, 8):
        raise ValueError(f"sr19_dkv ws12_rm64 requires GQA in (1, 2, 4, 8), got GQA={GQA}")
    if N == 0:
        return torch.zeros_like(k), torch.zeros_like(v)

    BM, BN, LAGW, NW = 32, 64, 128, 4
    RM = 64
    BM_TOK = RM // GQA
    win_eff = int(window) if is_sliding else 1
    q_c = q.contiguous()
    do_c = do.contiguous()
    r_c = r.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    de_c = doc_end.contiguous()
    pb_rev = P[:rel_ext].to(torch.bfloat16).flip(0).contiguous()
    dk = torch.empty_like(k_c)
    dv = torch.empty_like(v_c)
    descs = _make_dkv_tma_descs(q_c, do_c, r_c, pb_rev, k_c, v_c, dk, dv, BM_TOK if ws12_rm64 else BM, BN, LAGW)

    if ws12_rm64:
        nb_m = triton.cdiv(N, BM_TOK)
        ld_pk = torch.empty((KV * nb_m * 128,), dtype=torch.float32, device=q.device)
        _pack_lse_delta_rm64_kernel[(nb_m, KV)](
            lse, delta, ld_pk,
            lse.stride(0), lse.stride(1), delta.stride(0), delta.stride(1), nb_m, N,
            GQA=GQA, BM_TOK=BM_TOK,
            num_warps=2,
        )
        nb_n64 = int(q_hi.shape[0])
        _bwd_dkv_sr19_ws12_rm64_pk[(triton.cdiv(N, 2 * BN), KV)](
            *descs, ld_pk, de_c, q_hi,
            nb_m, nb_n64, N, win_eff, HD ** -0.5,
            GQA=GQA, HD=HD, DR=DR, REL=int(rel_ext), WINDOW=win_eff, IS_SLIDING=bool(is_sliding),
            RM=RM, BN=BN, LAGW=LAGW, NST=2, SKEWP=8,
            num_warps=NW,
        )
    elif ws12 or pack_ld:
        nb_m = triton.cdiv(N, BM)
        hp2 = triton.next_power_of_2(H)
        ld_pk = torch.empty((KV * nb_m * GQA * 2 * BM,), dtype=torch.float32, device=q.device)
        _pack_lse_delta_kernel[(nb_m,)](
            lse, delta, ld_pk,
            lse.stride(0), delta.stride(0), nb_m, N,
            H=H, GQA=GQA, HP2=hp2, BM=BM,
            num_warps=4,
        )
        if ws12:
            nb_n64 = int(q_hi.shape[0])
            _bwd_dkv_sr19_ws12_pk[(triton.cdiv(N, 2 * BN), KV)](
                *descs, ld_pk, de_c, q_hi,
                nb_m, nb_n64, N, HD ** -0.5,
                GQA=GQA, HD=HD, DR=DR, REL=int(rel_ext), WINDOW=win_eff, IS_SLIDING=bool(is_sliding),
                BM=BM, BN=BN, LAGW=LAGW, NST=3, SKEWP=8,
                num_warps=NW,
            )
        else:
            _bwd_dkv_sr19_pk_w4[(triton.cdiv(N, BN), KV)](
                *descs, ld_pk, de_c, q_hi,
                nb_m, N, HD ** -0.5,
                GQA=GQA, HD=HD, DR=DR, REL=rel_ext, WINDOW=win_eff, IS_SLIDING=bool(is_sliding),
                BM=BM, BN=BN, LAGW=LAGW, NW=NW, SKEWP=8,
                num_warps=NW,
            )
    else:
        lse_c = lse.contiguous()
        del_c = delta.contiguous()
        _bwd_dkv_sr19_w4[(triton.cdiv(N, BN), KV)](
            *descs, lse_c, del_c, de_c, q_hi,
            lse_c.stride(0), N, HD ** -0.5,
            GQA=GQA, HD=HD, DR=DR, REL=rel_ext, WINDOW=win_eff, IS_SLIDING=bool(is_sliding),
            BM=BM, BN=BN, LAGW=LAGW, NW=NW, SKEWP=8, PIPE2=bool(pipe2),
            num_warps=NW,
        )
    return dk, dv


# Plug-in entrypoints for `sr19_a2_dkv.py` (`register_a2_candidate("dkv", ...)`) and ladder `gd_a2`:
# Each validates `HD == 128`, `DR == 16`, `H % KV == 0`, and `GQA in (1, 2, 4, 8)` directly (raising `ValueError`
# cleanly on unsupported shapes so `_gl_check` falls back visibly).
def _check_sr19_dkv_gqa(q, k, name: str = "sr19_dkv") -> None:
    if q.shape[1] % k.shape[1] != 0 or (q.shape[1] // k.shape[1]) not in (1, 2, 4, 8):
        raise ValueError(f"{name} requires GQA in (1, 2, 4, 8), got H={q.shape[1]}, KV={k.shape[1]}")


def launch_dkv_sr19_ov(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
                       block_bounds_fn):
    _check_sr19_dkv_gqa(q, k, "launch_dkv_sr19_ov")
    _, q_hi = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 32, 64)
    return run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                        pipe2=False, pack_ld=False, ws12=False)


def launch_dkv_sr19_ov_pipe2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
                             block_bounds_fn):
    _check_sr19_dkv_gqa(q, k, "launch_dkv_sr19_ov_pipe2")
    _, q_hi = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 32, 64)
    return run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                        pipe2=True, pack_ld=False, ws12=False)


def launch_dkv_sr19_ov_pipe2_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
                                block_bounds_fn):
    _check_sr19_dkv_gqa(q, k, "launch_dkv_sr19_ov_pipe2_pk")
    _, q_hi = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 32, 64)
    return run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                        pipe2=True, pack_ld=True, ws12=False)


def launch_dkv_sr19_ws12_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
                            block_bounds_fn):
    _check_sr19_dkv_gqa(q, k, "launch_dkv_sr19_ws12_pk")
    _, q_hi = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 32, 64)
    return run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                        pipe2=True, pack_ld=True, ws12=True)


def launch_dkv_sr19_ws12_rm64_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext,
                                 block_bounds_fn):
    _check_sr19_dkv_gqa(q, k, "launch_dkv_sr19_ws12_rm64_pk")
    _, q_hi = block_bounds_fn(doc_start, doc_end, q.shape[0], is_sliding, window, 32, 64)
    return run_sr19_dkv(do, q, k, v, r, P, lse, delta, doc_end, q_hi, is_sliding, window, rel_ext,
                        pipe2=True, pack_ld=True, ws12=False, ws12_rm64=True)

