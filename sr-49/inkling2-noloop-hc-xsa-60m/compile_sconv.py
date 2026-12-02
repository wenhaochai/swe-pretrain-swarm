"""Offline SM90 cubin compilation and register/spill check for `inkling_static_sconv` without a GPU."""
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "recipe"))
import inkling_static_sconv as S  # noqa: E402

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


def compile_and_check(fn, args, const, nw, ns):
    src = ASTSource(fn, build_sig(fn, args, const), constexprs=const)
    k = triton.compile(src, target=TARGET, options={"num_warps": nw, "num_stages": ns})
    ptx = k.asm["ptx"]
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([CUOBJDUMP, "-res-usage", f.name], capture_output=True, text=True, check=True).stdout
        subprocess_sass = subprocess.check_output([CUOBJDUMP, "-sass", f.name], text=True)
    m = re.search(r"REG:(\d+)\s+STACK:(\d+)", out)
    assert m is not None, f"Failed to parse cuobjdump output:\n{out}"
    regs, stack = int(m.group(1)), int(m.group(2))
    spills = len(re.findall(r"(?:LDL|STL)\b", subprocess_sass))
    local_decl = len(re.findall(r"\.local", ptx))
    return dict(regs=regs, stack=stack, spills=spills, shared=k.metadata.shared, local_decl=local_decl)


def main():
    f32, bf16, i32 = torch.float32, torch.bfloat16, torch.int32
    bn_f, bc_f, nw_f, ns_f = S.FWD_CFG
    bn_b, bc_b, nw_b, ns_b = S.BWD_CFG
    ok = True

    for x_dt in (bf16, f32):
        for w_dt in (f32, bf16):
            for use_ds in (False, True):
                f_const = dict(USE_DOC_START=use_ds, BLOCK_N=bn_f, BLOCK_C=bc_f)
                f_args = (
                    x_dt, w_dt, f32, f32, f32, i32, x_dt,
                    1024, 1, 1, 1, 1024,
                    65536, 1024, 0.4472135955,
                    use_ds, bn_f, bc_f,
                )
                fr = compile_and_check(S._static_sconv_fwd_kernel, f_args, f_const, nw_f, ns_f)

                b_const = dict(USE_DOC_START=use_ds, BLOCK_N=bn_b, BLOCK_C=bc_b, TILES=S.BWD_TILES)
                b_args = (
                    x_dt, x_dt, w_dt, f32, f32, f32, i32,
                    x_dt, f32,
                    1024, 1024, 1, 1, 1, 1024,
                    65536, 1024, 0.4472135955,
                    use_ds, bn_b, bc_b, S.BWD_TILES,
                )
                br = compile_and_check(S._static_sconv_bwd_kernel, b_args, b_const, nw_b, ns_b)

                mode = "doc_start" if use_ds else "same1..3 "
                print(
                    f"x={str(x_dt)[6:]:8s} w={str(w_dt)[6:]:8s} mode={mode} | "
                    f"fwd REG:{fr['regs']:3d} STACK:{fr['stack']} smem:{fr['shared']:4d} | "
                    f"bwd REG:{br['regs']:3d} STACK:{br['stack']} smem:{br['shared']:4d}",
                    flush=True,
                )
                ok &= (fr["stack"] == 0 and br["stack"] == 0 and fr["spills"] == 0 and br["spills"] == 0)

    print("SM90 OFFLINE COMPILE:", "ALL ZERO-SPILL PASS" if ok else "SPILL DETECTED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
