"""sr-72 group D: head_dim 128 variant of the sr72_attn_gl2 dkv kernel (same math).

At HD = 128 one CTA holding both the dK and the dV accumulator ([BN, 128] fp32 each, 64 registers / thread apiece)
spills. Here each (key tile, KV head) gets two CTAs: one accumulates dV (scores -> P, then P^T dO), the other dK
(scores and dP = V dO^T -> dS, then dS^T Q). The scores are computed twice, but each CTA holds one accumulator and
twice as many CTAs share the band. Every product and its fp32 accumulation order is the one of _bwd_dkv_kernel_gl2.
"""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import fence_async_shared, warpgroup_mma

from sr72_attn_gl2 import _dkv_fetch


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
        valid = mask_m[None, :] & mask_n[:, None] & (offs_m[None, :] < de_n[:, None]) & (dist >= 0)
        if IS_SLIDING:
            valid = valid & (dist < WINDOW)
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
