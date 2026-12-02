"""Offline Hopper SM90 (`sm_90`) cubin compilation and register/spill gate for `inkling_inplace_ce`."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import MockTensor, mangle_type

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_inplace_ce as C  # noqa: E402

CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
TARGET = GPUTarget("cuda", 90, 32)


def build_sig(fn, args, const):
    sig = {}
    for name, a in zip(fn.arg_names, args):
        if name in const:
            sig[name] = "constexpr"
        elif isinstance(a, torch.dtype):
            sig[name] = mangle_type(MockTensor(a))
        else:
            sig[name] = mangle_type(a)
    return sig


def compile_and_check(out_dt, tgt_dt, w_dt, bv, nw, ns):
    v = 512 if bv == 256 else 128256
    nt = triton.cdiv(v, bv)
    const = dict(BLOCK_V=bv, N_TILES=nt)
    args = (
        out_dt, tgt_dt, w_dt, torch.float32, torch.float32,
        v, 1, 1,
        v,
        bv, nt,
    )
    src = ASTSource(C._inplace_ce_kernel, build_sig(C._inplace_ce_kernel, args, const), constexprs=const)
    k = triton.compile(src, target=TARGET, options={"num_warps": nw, "num_stages": ns})
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([CUOBJDUMP, "-res-usage", f.name], capture_output=True, text=True, check=True).stdout
    m = re.search(r"REG:(\d+)\s+STACK:(\d+)", out)
    assert m is not None, f"Failed to parse cuobjdump:\n{out}"
    regs, stack = int(m.group(1)), int(m.group(2))
    spills = getattr(k, "n_spills", 0) or 0
    return dict(regs=regs, stack=stack, spills=spills, shared=k.metadata.shared)


def main():
    ok = True
    for out_dt in (torch.bfloat16, torch.float32):
        for tgt_dt in (torch.int64, torch.int32):
            for w_dt in (torch.float32, torch.bfloat16):
                for tag, (bv, nw, ns) in (("SMALL_256 ", C.SMALL_CFG), ("LARGE_4096", C.LARGE_CFG)):
                    r = compile_and_check(out_dt, tgt_dt, w_dt, bv, nw, ns)
                    print(
                        f"out={str(out_dt)[6:]:8s} tgt={str(tgt_dt)[6:]:5s} w={str(w_dt)[6:]:8s} cfg={tag} | "
                        f"REG:{r['regs']:3d} STACK:{r['stack']} smem:{r['shared']:4d}",
                        flush=True,
                    )
                    ok &= (r["stack"] == 0 and r["spills"] == 0)
    print("SM90 OFFLINE COMPILE:", "ALL ZERO-SPILL PASS" if ok else "SPILL DETECTED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
