"""Offline sm_90 compile of the Gluon band kernels: regs / spills / smem / instruction counts. No GPU needed."""
import os
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sr72_attn_gl as G  # noqa: E402

PTR = dict(Q="*bf16", K="*bf16", V="*bf16", R="*bf16", P="*fp32", SINK="*fp32", DS="*i32", DE="*i32", KVLO="*i32",
           QHI="*i32", PB="*bf16", OUT="*bf16", LSE="*fp32", DO="*bf16", DELTA="*fp32", DQ="*bf16", DR_OUT="*bf16", DPS="*fp32",
           DK="*bf16", DV="*bf16")
PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")


def compile_one(fn, consts, nw, tag, div16=(), **opts):
    """div16: arg names the runtime specializes as multiples of 16 (pointers, strides), as the JIT launcher would."""
    sig = {a: "constexpr" if a in consts else PTR.get(a, "fp32" if a == "sm_scale" else "i32") for a in fn.arg_names}
    attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(fn.arg_names) if a in div16}
    ck = triton.compile(GluonASTSource(fn=fn, signature=sig, constexprs=consts, attrs=attrs),
                        target=GPUTarget("cuda", 90, 32),
                        options=dict(num_warps=nw, **opts))
    ptx = ck.asm["ptx"]
    open(f"/tmp/{tag}.ttgir", "w").write(ck.asm["ttgir"])
    open(f"/tmp/{tag}.ptx", "w").write(ptx)
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
    res = subprocess.run([PTXAS, "-arch=sm_90a", "-v", f.name, "-o", os.devnull], capture_output=True, text=True)
    os.unlink(f.name)
    txt = res.stdout + res.stderr
    regs = re.findall(r"Used (\d+) registers", txt)
    sp = re.findall(r"(\d+) bytes spill stores", txt)
    cnt = {k: len(re.findall(k, ptx)) for k in (r"wgmma.mma_async", r"ld\.shared", r"st\.shared", r"shfl", r"bar\.sync")}
    return dict(regs=regs[-1] if regs else txt[-400:], spill=sp[-1] if sp else None, smem=ck.metadata.shared, **cnt)


if __name__ == "__main__":
    base = dict(GQA=4, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True, BM=64, BN=64, LAGW=128, NW=4)
    for nb in (0, 1):
        for pf in (0, 1):
            print("fwd", f"nobias{nb} pf{pf}", compile_one(G._fwd_kernel_gl, dict(base, NOBIAS=nb, PREFETCH=pf), 4,
                                                           f"glfwd_nb{nb}_pf{pf}"), flush=True)
    for nb in (0,):
        print("dkv", f"nobias{nb}", compile_one(G._bwd_dkv_kernel_gl, dict(base, NOBIAS=nb, PREFETCH=0), 4,
                                                f"gldkv_nb{nb}"), flush=True)
    print("dq", compile_one(G._bwd_dq_kernel_gl, dict(base, PREFETCH=0), 4, "gldq"), flush=True)
