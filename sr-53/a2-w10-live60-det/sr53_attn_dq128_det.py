"""Area A2 Part A (`sr-53`): Self-contained zero-atomic, zero-spill, 2-CTA/SM Hopper Gluon `op == "dq"` (`head_dim = 128`).

Kernel: `_bwd_dq_kernel_w10_pw3_det` + deterministic epilogue `_reduce_dps_and_zero_kernel`.
Properties verified across all 4 `(HP in {2, 4}, IS_SLIDING in {True, False})` `sm_90a` cubins:
  - `114,832 B` shared memory (`<= 116,224 B` -> `2 CTAs/SM`, `264` concurrent CTAs across `132` Hopper SMs).
  - `0 B` stack frame, `0 B` spill stores, `0 B` spill loads (`254-255` regs).
  - `0` hardware atomics (`REDG = 0`, `ATOMG = 0`): persistent `(N_CTAS_PER_KV, KV)` grid writes CTA-private `dps` slices
    via 128-bit `ld.global.v4.f32 + add.f32 + st.global.v4.f32` ordered across tiles by `fence.acq_rel.cta` + `bar.sync`,
    followed by fixed-order `c = 0 .. N_CTAS - 1` reduction + in-L2 zero-reset in `_reduce_dps_and_zero_kernel`.
  - 100% run-to-run bit-exact deterministic `(dq, dr, dP)`.
  - Raises `ValueError` visibly on unsupported shapes (`HD != 128`, `DR != 16`, `H % KV != 0`, or odd `GQA`).
"""
from __future__ import annotations

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)

_DPS_DET_CACHE: dict[tuple[int, int, int, int, int], object] = {}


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
    """Zero-SMEM warp-quad `shfl.sync` Toeplitz bias directly on SM90 WGMMA `mma_s`."""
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
def _qshfl_ds_adj_notail(dsh_in, RM: gl.constexpr, BM: gl.constexpr, mma_s: gl.constexpr, mma_s0: gl.constexpr):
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
        return out0, out1
    else:
        z0_32 = _qshfl_join_4_to_32(z, z, z, z, RM, mma_s0)
        b0_d0 = _qshfl_join_4_to_32(z, z, z, d0, RM, mma_s0)
        c0_d0 = _qshfl_join_4_to_32(z, z, d0, d1, RM, mma_s0)
        b1_d0 = _qshfl_join_4_to_32(z, d0, d1, d2, RM, mma_s0)
        c1_d0 = _qshfl_join_4_to_32(d0, d1, d2, d3, RM, mma_s0)
        out0 = _qshfl_adj_bm32(z0_32, b0_d0, c0_d0, c0_d0, b1_d0, c1_d0)
        b0_d1 = _qshfl_join_8s_to_64(d1, d2, d3, d4, d5, d6, d7, z, RM, mma_s)
        c0_d1 = _qshfl_join_8s_to_64(d2, d3, d4, d5, d6, d7, z, z, RM, mma_s)
        b1_d1 = _qshfl_join_8s_to_64(d3, d4, d5, d6, d7, z, z, z, RM, mma_s)
        c1_d1 = _qshfl_join_8s_to_64(d4, d5, d6, d7, z, z, z, z, RM, mma_s)
        out1 = _qshfl_adj_bm32(dsh, b0_d1, c0_d1, c0_d1, b1_d1, c1_d1)
        return out0, out1


@gluon.jit
def _add_dp_det_v4(dps_base, dpc, base_lag, valid_m, REL: gl.constexpr, DR: gl.constexpr, mma_r: gl.constexpr):
    """Zero-atomic CTA-private 128-bit `ld.global.v4.f32 + add.f32 + st.global.v4.f32`."""
    ptr_u64 = gl.full([64, 16], dps_base.to(gl.int64, bitcast=True), gl.int64, layout=mma_r)
    lag_i32 = gl.full([64, 16], gl.where(valid_m, base_lag, -1048576), gl.int32, layout=mma_r)
    _ = gl.inline_asm_elementwise(
        asm=f"""
        {{
            .reg .u32 %tx, %w16, %qid, %ln, %r0, %ln16;
            .reg .s32 %lg0, %lg1;
            .reg .u64 %off0, %addr0;
            .reg .pred %pge2, %podd, %pv0, %pv1;
            .reg .b32 %s0, %s1, %k0, %k1, %u0, %u1, %p0, %p1, %p2, %p3, %x0, %x1, %w0, %w1;
            .reg .f32 %a0, %a1, %a2, %a3, %fl0, %fl1, %fl2, %fl3;
            mov.u32 %tx, %tid.x;
            and.b32 %w16, %tx, 96;
            shr.u32 %w16, %w16, 1;
            bfe.u32 %qid, %tx, 2, 3;
            or.b32 %r0, %w16, %qid;
            and.b32 %ln, %tx, 3;
            setp.ge.u32 %pge2, %ln, 2;
            and.b32 %w16, %ln, 1;
            setp.ne.u32 %podd, %w16, 0;
            sub.s32 %lg0, $24, %r0;
            sub.s32 %lg1, %lg0, 8;
            setp.lt.u32 %pv0, %lg0, {REL};
            setp.lt.u32 %pv1, %lg1, {REL};
            shl.b32 %ln16, %ln, 4;
            mad.wide.s32 %off0, %lg0, 64, $16;
            cvt.u64.u32 %addr0, %ln16;
            add.u64 %addr0, %off0, %addr0;

            selp.b32 %s0, $8, $12, %pge2;
            selp.b32 %s1, $9, $13, %pge2;
            selp.b32 %k0, $12, $8, %pge2;
            selp.b32 %k1, $13, $9, %pge2;
            shfl.sync.bfly.b32 %u0, %s0, 2, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 %u1, %s1, 2, 0x1f, 0xffffffff;
            selp.b32 %p0, %u0, %k0, %pge2;
            selp.b32 %p1, %u1, %k1, %pge2;
            selp.b32 %p2, %k0, %u0, %pge2;
            selp.b32 %p3, %k1, %u1, %pge2;
            selp.b32 %x0, %p0, %p2, %podd;
            selp.b32 %x1, %p1, %p3, %podd;
            shfl.sync.bfly.b32 %w0, %x0, 1, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 %w1, %x1, 1, 0x1f, 0xffffffff;
            mov.f32 %fl0, 0f00000000; mov.f32 %fl1, 0f00000000; mov.f32 %fl2, 0f00000000; mov.f32 %fl3, 0f00000000;
            @%pv0 ld.global.v4.f32 {{%fl0, %fl1, %fl2, %fl3}}, [%addr0 + 0];
            selp.b32 %a0, %w0, %p0, %podd;
            selp.b32 %a1, %w1, %p1, %podd;
            selp.b32 %a2, %p2, %w0, %podd;
            selp.b32 %a3, %p3, %w1, %podd;
            @%pv0 add.f32 %fl0, %fl0, %a0;
            @%pv0 add.f32 %fl1, %fl1, %a1;
            @%pv0 add.f32 %fl2, %fl2, %a2;
            @%pv0 add.f32 %fl3, %fl3, %a3;
            @%pv0 st.global.v4.f32 [%addr0 + 0], {{%fl0, %fl1, %fl2, %fl3}};

            selp.b32 %s0, $10, $14, %pge2;
            selp.b32 %s1, $11, $15, %pge2;
            selp.b32 %k0, $14, $10, %pge2;
            selp.b32 %k1, $15, $11, %pge2;
            shfl.sync.bfly.b32 %u0, %s0, 2, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 %u1, %s1, 2, 0x1f, 0xffffffff;
            selp.b32 %p0, %u0, %k0, %pge2;
            selp.b32 %p1, %u1, %k1, %pge2;
            selp.b32 %p2, %k0, %u0, %pge2;
            selp.b32 %p3, %k1, %u1, %pge2;
            selp.b32 %x0, %p0, %p2, %podd;
            selp.b32 %x1, %p1, %p3, %podd;
            shfl.sync.bfly.b32 %w0, %x0, 1, 0x1f, 0xffffffff;
            shfl.sync.bfly.b32 %w1, %x1, 1, 0x1f, 0xffffffff;
            mov.f32 %fl0, 0f00000000; mov.f32 %fl1, 0f00000000; mov.f32 %fl2, 0f00000000; mov.f32 %fl3, 0f00000000;
            @%pv1 ld.global.v4.f32 {{%fl0, %fl1, %fl2, %fl3}}, [%addr0 + -512];
            selp.b32 %a0, %w0, %p0, %podd;
            selp.b32 %a1, %w1, %p1, %podd;
            selp.b32 %a2, %p2, %w0, %podd;
            selp.b32 %a3, %p3, %w1, %podd;
            @%pv1 add.f32 %fl0, %fl0, %a0;
            @%pv1 add.f32 %fl1, %fl1, %a1;
            @%pv1 add.f32 %fl2, %fl2, %a2;
            @%pv1 add.f32 %fl3, %fl3, %a3;
            @%pv1 st.global.v4.f32 [%addr0 + -512], {{%fl0, %fl1, %fl2, %fl3}};
            mov.u32 $0, 0; mov.u32 $1, 0; mov.u32 $2, 0; mov.u32 $3, 0;
            mov.u32 $4, 0; mov.u32 $5, 0; mov.u32 $6, 0; mov.u32 $7, 0;
        }}
        """,
        constraints="=r,=r,=r,=r,=r,=r,=r,=r,r,r,r,r,r,r,r,r,l,l,l,l,l,l,l,l,r,r,r,r,r,r,r,r",
        args=[dpc, ptr_u64, lag_i32],
        dtype=gl.int32,
        is_pure=False,
        pack=8,
    )


@gluon.jit
def _bwd_dq_kernel_w10_pw3_det(
    Q, desc_k, desc_v, R, desc_pb1, DO, LSE, DELTA, DS, DQ, DR_OUT, DPS,
    N, n_mg,
    N_CTAS_PER_KV: gl.constexpr, KV: gl.constexpr, GQA: gl.constexpr, HD: gl.constexpr, DR: gl.constexpr, REL: gl.constexpr,
    WINDOW: gl.constexpr, IS_SLIDING: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr,
    HP: gl.constexpr, NW: gl.constexpr,
):
    RM: gl.constexpr = HP * BM
    G_PACK: gl.constexpr = GQA // HP
    ALL_BAND: gl.constexpr = IS_SLIDING and (WINDOW <= REL)
    TX_K: gl.constexpr = BN * HD * 2
    TX_V: gl.constexpr = BN * HD * 2
    TX_P1: gl.constexpr = BN * DR * 2
    N_H_TOT: gl.constexpr = KV * GQA
    SQN: gl.constexpr = N_H_TOT * HD
    SQH: gl.constexpr = HD
    SRN: gl.constexpr = N_H_TOT * DR
    SRH: gl.constexpr = DR
    SSN: gl.constexpr = N_H_TOT
    SM_SCALE: gl.constexpr = HD ** -0.5
    gl.static_assert(NW == 4 and RM == 64 and BN == 64 and DR == 16 and GQA % HP == 0 and (HP == 2 or HP == 4))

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

    k_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    v_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BN, HD], gl.NVMMASharedLayout(128, 16))
    pw_smem = gl.allocate_shared_memory(gl.bfloat16, [3, BN, DR], gl.NVMMASharedLayout(32, 16))
    ds_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, BN], gl.NVMMASharedLayout(32, 16))
    q_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    do_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, HD], gl.NVMMASharedLayout(128, 16))
    r_smem = gl.allocate_shared_memory(gl.bfloat16, [RM, DR], gl.NVMMASharedLayout(32, 16))

    bars_k = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_v = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    bars_p = gl.allocate_shared_memory(gl.int64, [3, 1], mbarrier.MBarrierLayout())

    dps_cta = DPS + (gl.program_id(0) + gl.program_id(1) * N_CTAS_PER_KV).to(gl.int64) * (REL * DR)
    for pid0 in range(gl.program_id(0), n_mg, N_CTAS_PER_KV):
        kvh = gl.program_id(1)
        pid_m = pid0 // G_PACK
        pid_h = kvh * G_PACK + (pid0 % G_PACK)
        m0 = pid_m * BM
        kv_col = kvh * HD

        mbarrier.init(bars_k.index(0), count=1)
        mbarrier.init(bars_k.index(1), count=1)
        mbarrier.init(bars_v.index(0), count=1)
        mbarrier.init(bars_v.index(1), count=1)

        ra0 = gl.arange(0, RM, layout=row_s)
        offs_m0 = m0 + ra0 % BM
        head_m0 = pid_h * HP + ra0 // BM
        mask_m0 = offs_m0 < N
        ds_m0 = gl.load(DS + offs_m0, mask=mask_m0, other=N)
        lo_m0 = gl.where(mask_m0, gl.maximum(ds_m0, offs_m0 - (WINDOW - 1)) if IS_SLIDING else ds_m0, N)
        lo_max = gl.max(lo_m0, 0)
        lo = gl.min(lo_m0, 0) & (~(BN - 1))

        qa = gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))
        qm = m0 + qa % BM
        qh = pid_h * HP + qa // BM
        qd = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        q_off = qm[:, None].to(gl.int64) * SQN + qh[:, None] * SQH + qd[None, :]
        q_smem.store(gl.load(Q + q_off, mask=(qm < N)[:, None], other=0.0))
        gl.thread_barrier()
        do_smem.store(gl.load(DO + q_off, mask=(qm < N)[:, None], other=0.0))

        stat_off = offs_m0.to(gl.int64) * SSN + head_m0
        lse = gl.load(LSE + stat_off, mask=mask_m0, other=0.0)
        delta = gl.load(DELTA + stat_off, mask=mask_m0, other=0.0)

        dq = gl.zeros([RM, HD], gl.float32, mma_o)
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
            ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
            rm = m0 + ra_r % BM
            rh = pid_h * HP + ra_r // BM
            rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
            r_smem.store(gl.load(R + (rm[:, None].to(gl.int64) * SRN + rh[:, None] * SRH + rc[None, :]), mask=(rm < N)[:, None], other=0.0))
            mbarrier.init(bars_p.index(0), count=1)
            mbarrier.init(bars_p.index(1), count=1)
            mbarrier.init(bars_p.index(2), count=1)
            ds_smem.store(gl.zeros([RM, BN], gl.bfloat16, mma_s))
            gl.thread_barrier()
            fence_async_shared()
            hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)
            dr = gl.zeros([RM, DR], gl.float32, mma_r)
            n_band_start = lo
            mbarrier.expect(bars_p.index(0), TX_P1, pred=has_first)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo - BN, 0], bars_p.index(0), pw_smem.index(0), pred=has_first)
            mbarrier.expect(bars_p.index(1), TX_P1, pred=has_first)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo, 0], bars_p.index(1), pw_smem.index(1), pred=has_first)
            mbarrier.expect(bars_p.index(2), TX_P1, pred=has_second)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + lo + BN, 0], bars_p.index(2), pw_smem.index(2), pred=has_second)
            if has_first:
                mbarrier.wait(bars_p.index(0), phase=0)

            b_prev, b_cur, b_next = 0, 1, 2
            ph_prev, ph_cur, ph_next = 0, 0, 0
            for n0 in range(lo, hi, BN):
                it = (n0 - lo) // BN
                buf = it & 1
                phase = (it >> 1) & 1
                n2 = n0 + 2 * BN
                has_2 = n2 < hi

                mbarrier.wait(bars_p.index(b_cur), phase=ph_cur)
                pwb0 = pw_smem.index(b_prev).slice(BN - BM, BM, dim=0)
                pwb1 = pw_smem.index(b_cur)
                kb_cur = k_smem.index(buf)
                vb_cur = v_smem.index(buf)

                th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
                th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                th0 = warpgroup_mma_wait(1, deps=[th0_tok])
                th1 = warpgroup_mma_wait(0, deps=[th1_tok])
                bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
                mbarrier.wait(bars_k.index(buf), phase=phase)
                qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk = warpgroup_mma_wait(0, deps=[qk_tok]) * SM_SCALE + bias

                if (n0 < lo_max) | (n0 > hi_lim):
                    om_b = m0 + gl.arange(0, RM, layout=row_s) % BM
                    ds_b = gl.load(DS + om_b, mask=om_b < N, other=N)
                    lo_b = gl.maximum(ds_b, om_b - (WINDOW - 1))
                    hi_b = gl.where(om_b < N, om_b, -1)
                    offs_n = n0 + gl.arange(0, BN, layout=col_s)
                    qk = gl.where((offs_n[None, :] >= lo_b[:, None]) & (offs_n[None, :] <= hi_b[:, None]), qk, -float("inf"))
                qk = qk - lse[:, None]

                mbarrier.wait(bars_v.index(buf), phase=phase)
                dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                p = gl.exp(qk)
                dp = warpgroup_mma_wait(0, deps=[dp_tok])

                dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
                d0_bf16, d1_bf16 = _qshfl_ds_adj_notail(dsh, RM, BM, mma_s, mma_s0)
                p_prev = ds_smem.slice(BN - BM, BM, dim=1).load(mma_s0)
                m_tail = _bf16_bitwise_or(p_prev, d0_bf16)

                ds_bf16 = gl.convert_layout(dsh, a_o)
                d0_op = gl.convert_layout(d0_bf16, a_r)
                d1_op = gl.convert_layout(d1_bf16, a_r)

                gl.thread_barrier()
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

                ds_smem.store(gl.convert_layout(d1_after, mma_s, assert_trivial=True))
                gl.thread_barrier()

                mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
                mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
                tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
                mbarrier.expect(bars_p.index(b_prev), TX_P1, pred=has_2)
                tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(b_prev), pw_smem.index(b_prev), pred=has_2)

                _add_dp_det_v4(dps_cta, dpc, m0 - n0 + BN, m0 < N, REL, DR, mma_r)
                b_prev, b_cur, b_next = b_cur, b_next, b_prev
                ph_prev, ph_cur, ph_next = ph_cur, ph_next, ph_prev ^ 1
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

                qk = warpgroup_mma_wait(1, deps=[qk_tok]) * SM_SCALE
                if n0 < lo_max:
                    om_b = m0 + gl.arange(0, RM, layout=row_s) % BM
                    ds_b = gl.load(DS + om_b, mask=om_b < N, other=N)
                    hi_b = gl.where(om_b < N, om_b, -1)
                    offs_n = n0 + gl.arange(0, BN, layout=col_s)
                    qk = gl.where((offs_n[None, :] >= ds_b[:, None]) & (offs_n[None, :] <= hi_b[:, None]), qk, -float("inf"))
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

            ra_r = gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))
            rm = m0 + ra_r % BM
            rh = pid_h * HP + ra_r // BM
            rc = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
            r_smem.store(gl.load(R + (rm[:, None].to(gl.int64) * SRN + rh[:, None] * SRH + rc[None, :]), mask=(rm < N)[:, None], other=0.0))
            mbarrier.init(bars_p.index(0), count=1)
            mbarrier.init(bars_p.index(1), count=1)
            mbarrier.init(bars_p.index(2), count=1)
            ds_smem.store(gl.zeros([RM, BN], gl.bfloat16, mma_s))
            gl.thread_barrier()
            fence_async_shared()
            hi_lim = gl.where(m0 + BM <= N, m0 - BN, -BN - 1)
            dr = gl.zeros([RM, DR], gl.float32, mma_r)
            has_b0 = n_band_start < hi
            has_b1 = (n_band_start + BN) < hi
            mbarrier.expect(bars_p.index(0), TX_P1, pred=has_b0)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band_start - BN, 0], bars_p.index(0), pw_smem.index(0), pred=has_b0)
            mbarrier.expect(bars_p.index(1), TX_P1, pred=has_b0)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band_start, 0], bars_p.index(1), pw_smem.index(1), pred=has_b0)
            mbarrier.expect(bars_p.index(2), TX_P1, pred=has_b1)
            tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n_band_start + BN, 0], bars_p.index(2), pw_smem.index(2), pred=has_b1)
            if has_b0:
                mbarrier.wait(bars_p.index(0), phase=0)

            b_prev, b_cur, b_next = 0, 1, 2
            ph_prev, ph_cur, ph_next = 0, 0, 0
            for n0 in range(n_band_start, hi, BN):
                it = (n0 - n_band_start) // BN
                buf = it & 1
                phase = (it >> 1) & 1
                n2 = n0 + 2 * BN
                has_2 = n2 < hi

                mbarrier.wait(bars_p.index(b_cur), phase=ph_cur)
                pwb0 = pw_smem.index(b_prev).slice(BN - BM, BM, dim=0)
                pwb1 = pw_smem.index(b_cur)
                kb_cur = k_smem.index(buf)
                vb_cur = v_smem.index(buf)

                th0_tok = warpgroup_mma(r_smem, pwb0.permute([1, 0]), gl.zeros([RM, BM], gl.float32, mma_s0), use_acc=False, is_async=True)
                th1_tok = warpgroup_mma(r_smem, pwb1.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                th0 = warpgroup_mma_wait(1, deps=[th0_tok])
                th1 = warpgroup_mma_wait(0, deps=[th1_tok])
                bias = _qshfl_bias_clean(th1, th0, RM, BM, mma_s)
                mbarrier.wait(bars_k.index(buf), phase=phase)
                qk_tok = warpgroup_mma(q_smem, kb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                qk = warpgroup_mma_wait(0, deps=[qk_tok]) * SM_SCALE + bias

                if (n0 < lo_max) | (n0 > hi_lim):
                    om_b = m0 + gl.arange(0, RM, layout=row_s) % BM
                    ds_b = gl.load(DS + om_b, mask=om_b < N, other=N)
                    lo_b = gl.maximum(ds_b, om_b - (WINDOW - 1)) if IS_SLIDING else ds_b
                    hi_b = gl.where(om_b < N, om_b, -1)
                    offs_n = n0 + gl.arange(0, BN, layout=col_s)
                    qk = gl.where((offs_n[None, :] >= lo_b[:, None]) & (offs_n[None, :] <= hi_b[:, None]), qk, -float("inf"))
                qk = qk - lse[:, None]

                mbarrier.wait(bars_v.index(buf), phase=phase)
                dp_tok = warpgroup_mma(do_smem, vb_cur.permute([1, 0]), gl.zeros([RM, BN], gl.float32, mma_s), use_acc=False, is_async=True)
                p = gl.exp(qk)
                dp = warpgroup_mma_wait(0, deps=[dp_tok])

                dsh = (p * (dp - delta[:, None])).to(gl.bfloat16)
                d0_bf16, d1_bf16 = _qshfl_ds_adj_notail(dsh, RM, BM, mma_s, mma_s0)
                p_prev = ds_smem.slice(BN - BM, BM, dim=1).load(mma_s0)
                m_tail = _bf16_bitwise_or(p_prev, d0_bf16)

                ds_bf16 = gl.convert_layout(dsh, a_o)
                d0_op = gl.convert_layout(d0_bf16, a_r)
                d1_op = gl.convert_layout(d1_bf16, a_r)

                gl.thread_barrier()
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

                ds_smem.store(gl.convert_layout(d1_after, mma_s, assert_trivial=True))
                gl.thread_barrier()

                mbarrier.expect(bars_k.index(buf), TX_K, pred=has_2)
                tma.async_copy_global_to_shared(desc_k, [n2, kv_col], bars_k.index(buf), kb_cur, pred=has_2)
                mbarrier.expect(bars_v.index(buf), TX_V, pred=has_2)
                tma.async_copy_global_to_shared(desc_v, [n2, kv_col], bars_v.index(buf), vb_cur, pred=has_2)
                mbarrier.expect(bars_p.index(b_prev), TX_P1, pred=has_2)
                tma.async_copy_global_to_shared(desc_pb1, [REL - 1 - m0 + n2, 0], bars_p.index(b_prev), pw_smem.index(b_prev), pred=has_2)

                _add_dp_det_v4(dps_cta, dpc, m0 - n0 + BN, m0 < N, REL, DR, mma_r)
                b_prev, b_cur, b_next = b_cur, b_next, b_prev
                ph_prev, ph_cur, ph_next = ph_cur, ph_next, ph_prev ^ 1

        gl.thread_barrier()
        mbarrier.invalidate(bars_k.index(0))
        mbarrier.invalidate(bars_k.index(1))
        mbarrier.invalidate(bars_v.index(0))
        mbarrier.invalidate(bars_v.index(1))
        mbarrier.invalidate(bars_p.index(0))
        mbarrier.invalidate(bars_p.index(1))
        mbarrier.invalidate(bars_p.index(2))

        if hi > n_band_start:
            fence_async_shared()
            carry_tok = warpgroup_mma(ds_smem.permute([1, 0]), r_smem, gl.zeros([BN, DR], gl.float32, mma_r), use_acc=False, is_async=True)
            carry = warpgroup_mma_wait(0, deps=[carry_tok])
            gl.thread_barrier()
            _add_dp_det_v4(dps_cta, carry, m0 - (hi - 1) // BN * BN, m0 < N, REL, DR, mma_r)

        q_smem.store((dq * SM_SCALE).to(gl.bfloat16))
        r_smem.store(dr.to(gl.bfloat16))
        gl.thread_barrier()
        qa2 = gl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [gl.arange(0, RM, layout=gl.SliceLayout(1, kv_l))], dtype=gl.int32, is_pure=False, pack=1)
        qm2 = m0 + qa2 % BM
        qh2 = pid_h * HP + qa2 // BM
        qd2 = gl.arange(0, HD, layout=gl.SliceLayout(0, kv_l))
        gl.store(DQ + qm2[:, None].to(gl.int64) * (N_H_TOT * HD) + qh2[:, None] * HD + qd2[None, :], q_smem.load(kv_l), mask=(qm2 < N)[:, None])

        ra2 = gl.inline_asm_elementwise("mov.b32 $0, $1;", "=r,r", [gl.arange(0, RM, layout=gl.SliceLayout(1, rl_l))], dtype=gl.int32, is_pure=False, pack=1)
        rm2 = m0 + ra2 % BM
        rh2 = pid_h * HP + ra2 // BM
        rc2 = gl.arange(0, DR, layout=gl.SliceLayout(0, rl_l))
        gl.store(DR_OUT + rm2[:, None].to(gl.int64) * (N_H_TOT * DR) + rh2[:, None] * DR + rc2[None, :], r_smem.load(rl_l), mask=(rm2 < N)[:, None])
        _ = gl.inline_asm_elementwise("fence.acq_rel.cta; mov.u32 $0, 0;", "=r,r", [gl.arange(0, NW * 32, layout=gl.BlockedLayout([1], [32], [NW], [0]))], dtype=gl.int32, is_pure=False, pack=1)
        gl.thread_barrier()


@triton.jit
def _reduce_dps_and_zero_kernel(
    DPS,
    DP_OUT,
    tot_elem,
    N_CTAS: tl.constexpr,
    STRIDE_CTA: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Fixed-order (`c = 0 .. N_CTAS - 1`) 128-bit vectorized FP32 reduction + in-L2 zero-reset of `DPS`."""
    pid = tl.program_id(0)
    offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
    offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK_E), BLOCK_E)
    mask = offs < tot_elem
    z = tl.zeros([BLOCK_E], dtype=tl.float32)
    acc = tl.zeros([BLOCK_E], dtype=tl.float32)
    for c in range(N_CTAS):
        ptr = DPS + c * STRIDE_CTA + offs
        v = tl.load(ptr, mask=mask, other=0.0)
        tl.store(ptr, z, mask=mask)
        acc += v
    tl.store(DP_OUT + offs, acc, mask=mask)


def _make_dq_pw3_descs(k, v, P, BN: int, rel_ext: int):
    import torch
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    N, KV, HD = k.shape
    DR = P.shape[-1]
    if k.stride(1) != HD or k.stride(2) != 1 or (k.stride(0) * 2) % 16 != 0 or (k.data_ptr() % 16) != 0:
        k = k.contiguous()
    if v.stride(1) != HD or v.stride(2) != 1 or (v.stride(0) * 2) % 16 != 0 or (v.data_ptr() % 16) != 0:
        v = v.contiguous()
    pb_rev = P.flip(0).to(torch.bfloat16).contiguous()
    desc_k = TensorDescriptor(k, [N, KV * HD], [k.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_v = TensorDescriptor(v, [N, KV * HD], [v.stride(0), 1], [BN, HD], gl.NVMMASharedLayout(128, 16))
    desc_pb1 = TensorDescriptor(pb_rev, [rel_ext, DR], [DR, 1], [BN, DR], gl.NVMMASharedLayout(32, 16))
    return desc_k, desc_v, desc_pb1


def _get_zeroed_dps_det_buf(device, total_ctas: int, rel_ext: int, dr: int):
    import torch

    dev_idx = -1 if device.index is None else int(device.index)
    stream_id = int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else 0
    key = (dev_idx, stream_id, int(total_ctas), int(rel_ext), int(dr))
    buf = _DPS_DET_CACHE.get(key)
    if buf is None or buf.device != device:
        buf = torch.zeros((total_ctas, rel_ext, dr), dtype=torch.float32, device=device)
        _DPS_DET_CACHE[key] = buf
    return buf


def launch_dq_sr53_w10_pw3_det(
    do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, block_bounds_fn=None
):
    """Zero-atomic, zero-spill, 100% bit-exact deterministic Hopper Gluon `dq` launcher (`dq_w10_pw3_det`)."""
    import torch

    N, H, HD = q.shape
    KV, DR = k.shape[1], r.shape[-1]
    if HD != 128 or DR != 16 or H % KV != 0 or (H // KV) % 2 != 0:
        raise ValueError(
            f"launch_dq_sr53_w10_pw3_det requires HD==128, DR==16, H%KV==0, and even GQA (got H={H}, KV={KV}, HD={HD}, DR={DR})"
        )
    if N == 0:
        return torch.empty_like(q), torch.empty_like(r), torch.zeros((rel_ext, DR), dtype=torch.float32, device=q.device)

    gqa = H // KV
    hp = 4 if (gqa % 4 == 0) else 2
    BM, BN, NW = 64 // hp, 64, 4
    g_pack = gqa // hp
    n_mg = triton.cdiv(N, BM) * g_pack
    n_ctas_per_kv = max(1, 264 // KV)
    total_ctas = n_ctas_per_kv * KV

    if not q.is_contiguous():
        q = q.contiguous()
    if not do.is_contiguous():
        do = do.contiguous()
    if not r.is_contiguous():
        r = r.contiguous()
    if not lse.is_contiguous():
        lse = lse.contiguous()
    if not delta.is_contiguous():
        delta = delta.contiguous()
    if not doc_start.is_contiguous():
        doc_start = doc_start.contiguous()

    desc_k, desc_v, desc_pb1 = _make_dq_pw3_descs(k, v, P, BN, rel_ext)
    dq = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    dr = torch.empty(r.shape, dtype=r.dtype, device=r.device)
    dps = _get_zeroed_dps_det_buf(q.device, total_ctas, rel_ext, DR)
    dp_out = torch.empty((rel_ext, DR), dtype=torch.float32, device=q.device)

    _bwd_dq_kernel_w10_pw3_det[(n_ctas_per_kv, KV)](
        q, desc_k, desc_v, r, desc_pb1, do, lse, delta, doc_start, dq, dr, dps,
        N, n_mg,
        N_CTAS_PER_KV=n_ctas_per_kv, KV=KV, GQA=gqa, HD=HD, DR=DR, REL=rel_ext,
        WINDOW=window, IS_SLIDING=is_sliding, BM=BM, BN=BN, HP=hp, NW=NW,
        num_warps=NW,
    )
    tot_elem = rel_ext * DR
    BLOCK_E = 128
    _reduce_dps_and_zero_kernel[(triton.cdiv(tot_elem, BLOCK_E),)](
        dps, dp_out, tot_elem,
        N_CTAS=total_ctas, STRIDE_CTA=tot_elem, BLOCK_E=BLOCK_E,
        num_warps=1,
    )
    return dq, dr, dp_out
