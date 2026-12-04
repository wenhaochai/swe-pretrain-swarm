"""Gluon shared-memory skew microkernel: OUT[a, b] = T[a, b - a + 64] for a 64x128 fp32 tile T, read in the wgmma
accumulator layout of a 64x64 score tile. Offline sm_90 compile: python3 skew_gl.py"""
import os
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon._runtime import GluonASTSource


@gluon.constexpr_function
def acc_unpaired(BM, BN, num_warps):
    # BM = 16 * num_warps rows, one m64nBNk16 wgmma accumulator
    return gl.DistributedLinearLayout(
        reg_bases=[[8, 0], [0, 1]] + [[0, 8 << i] for i in range(BN.bit_length() - 4)],
        lane_bases=[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
        warp_bases=[[16 << i, 0] for i in range(num_warps.bit_length() - 1)], block_bases=[], shape=[BM, BN])


@gluon.jit
def skew_kernel(T, OUT, BM: gl.constexpr, BN: gl.constexpr, LAGW: gl.constexpr, num_warps: gl.constexpr):
    lt: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, LAGW, 16])
    ls: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 16])
    ra = gl.arange(0, BM, layout=gl.SliceLayout(1, lt))
    rj = gl.arange(0, LAGW, layout=gl.SliceLayout(0, lt))
    t = gl.load(T + ra[:, None] * LAGW + rj[None, :])
    # row stride LAGW + 2 on store, LAGW + 1 on load: view[a, c] = t[a, c - a]
    st_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 2]], [BM, LAGW], [1, 0])
    ld_l: gl.constexpr = gl.PaddedSharedLayout.with_identity_for([[LAGW, 1]], [BM, LAGW], [1, 0])
    sm = gl.allocate_shared_memory(gl.float32, [BM, LAGW], st_l)
    sm.store(t)
    gl.thread_barrier()
    # the wgmma accumulator layout with its two register bases swapped: the same elements per thread, but no 2-wide
    # column vectors (rows of the stride-(LAGW + 1) view start at odd words, so ld.shared.v2 would be misaligned)
    lp: gl.constexpr = acc_unpaired(BM, BN, num_warps)
    gl.static_print(gl.to_linear_layout(ls, [BM, BN]))
    bias = gl.convert_layout(sm._reinterpret(gl.float32, [BM, LAGW], ld_l).slice(LAGW - BN, BN, dim=1).load(lp), ls,
                             assert_trivial=True)
    sa = gl.arange(0, BM, layout=gl.SliceLayout(1, ls))
    sb = gl.arange(0, BN, layout=gl.SliceLayout(0, ls))
    gl.store(OUT + sa[:, None] * BN + sb[None, :], bias)


def compile_sm90(fn, sig, consts, nw):
    src = GluonASTSource(fn=fn, signature=sig, constexprs=consts)
    ck = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=nw))
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ck.asm["ptx"])
    res = subprocess.run([ptxas, "-arch=sm_90a", "-v", f.name, "-o", os.devnull], capture_output=True, text=True)
    txt = res.stdout + res.stderr
    return ck, re.findall(r"Used (\d+) registers", txt), re.findall(r"(\d+) bytes spill stores", txt)


if __name__ == "__main__":
    c = dict(BM=64, BN=64, LAGW=128, num_warps=4)
    ck, regs, sp = compile_sm90(skew_kernel, dict(T="*fp32", OUT="*fp32", BM="constexpr", BN="constexpr",
                                                  LAGW="constexpr", num_warps="constexpr"), c, 4)
    ptx = ck.asm["ptx"]
    print("regs", regs, "spill", sp, "smem", ck.metadata.shared, "st.shared", ptx.count("st.shared"),
          "ld.shared", ptx.count("ld.shared"), "shfl", ptx.count("shfl"))
    open("/tmp/skew.ttgir", "w").write(ck.asm["ttgir"])
    open("/tmp/skew.ptx", "w").write(ptx)
