"""Compile the fused AttnRes kernels for sm_90 without a GPU (ptxas from the Triton wheel); report regs/spills/smem."""
import os
import re
import sys

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import MockTensor, mangle_type

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_attnres as A  # noqa: E402


def sig(fn, args, const):
    s = {}
    for name, a in zip(fn.arg_names, args):
        if name in const:
            s[name] = "constexpr"
        elif isinstance(a, tuple):
            s[name] = tuple(mangle_type(MockTensor(x)) for x in a)
        elif isinstance(a, torch.dtype):
            s[name] = mangle_type(MockTensor(a))
        else:
            s[name] = mangle_type(a)
    return s


def _unused_compile_one(fn, args, const, nw):
    src = ASTSource(fn, sig(fn, args, const), constexprs=const)
    k = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=nw, num_stages=int(os.environ.get("NS", "3"))))
    ptx = k.asm["ptx"]
    sass = k.asm.get("sass") or ""
    m = k.metadata
    return dict(shared=m.shared, regs=getattr(k, "n_regs", None), spills=getattr(k, "n_spills", None),
                ptx_lines=ptx.count("\n"), local=len(re.findall(r"\.local", ptx)))


TP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")


def res_usage(fn, args, const, nw):
    import subprocess
    import tempfile
    src = ASTSource(fn, sig(fn, args, const), constexprs=const)
    k = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=nw, num_stages=int(os.environ.get("NS", "3"))))
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([TP, "-res-usage", f.name], capture_output=True, text=True).stdout
    return re.search(r"REG:\d+ STACK:\d+", out).group(0)


bf, f32 = torch.bfloat16, torch.float32
for D in [int(x) for x in (sys.argv[1:] or ["512", "1024"])]:
    for nb in (0, 4, 8):
        for nq in (1, 3):
            pdt = f32
            bn, bd, nw = A.FWD_CFG
            kp = max(2, triton.next_power_of_2(nb + 1))
            w = triton.next_power_of_2(nq * kp)
            const = dict(D=D, NB=nb, NQ=nq, KP=kp, W=w, BLOCK_N=bn, BLOCK_D=bd)
            blocks = tuple([bf] * nb) or (pdt,)
            fa = (blocks, pdt, f32, f32, f32, f32, 65536, 1e-6, 0.03, D, nb, nq, kp, w, bn, bd)
            ba = (blocks, pdt, f32, f32, f32, f32, blocks, pdt, f32, 65536, 0.03, D, nb, nq, kp, w, bn, bd, A.BWD_TILES)
            bconst = dict(const, TILES=A.BWD_TILES)
            print(f"D={D} nb={nb} nq={nq}: fwd {res_usage(A._ar_fwd_kernel, fa, const, nw)}"
                  f"  bwd {res_usage(A._ar_bwd_kernel, ba, bconst, nw)}", flush=True)
