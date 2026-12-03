"""Offline sm_90 compile of the v1 / v2 attention kernels: registers and spills from ptxas -v (no GPU needed).

python3 sm90_check.py [v1_module_dir]   -> one line per (kernel, config)
"""
import importlib.util
import os
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = os.path.dirname(os.path.abspath(__file__))
PTXAS = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "ptxas")


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sig_for(fn, consts, ptr_types):
    sig = {}
    for a in fn.arg_names:
        if a in consts:
            sig[a] = "constexpr"
        elif a in ptr_types:
            sig[a] = ptr_types[a]
        elif a in ("sm_scale",):
            sig[a] = "fp32"
        else:
            sig[a] = "i32"
    return sig


PTR = dict(Q="*bf16", K="*bf16", V="*bf16", R="*bf16", P="*fp32", SINK="*fp32", DS="*i32", DE="*i32", KVLO="*i32",
           QHI="*i32", OUT="*bf16", LSE="*fp32", DO="*bf16", DELTA="*fp32", DQ="*bf16", DR_OUT="*bf16", DPS="*fp32",
           DK="*bf16", DV="*bf16")


def compile_one(fn, consts, num_warps, num_stages):
    src = ASTSource(fn=fn, signature=sig_for(fn, consts, PTR), constexprs=consts)
    ck = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=num_warps, num_stages=num_stages))
    ptx = ck.asm["ptx"]
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as f:
        f.write(ptx)
    res = subprocess.run([PTXAS, "-arch=sm_90a", "-v", f.name, "-o", os.devnull], capture_output=True, text=True)
    os.unlink(f.name)
    txt = res.stdout + res.stderr
    regs = re.findall(r"Used (\d+) registers", txt)
    st = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", txt)
    return (int(regs[-1]) if regs else -1), (tuple(map(int, st[-1])) if st else None), ck.metadata.shared


def main():
    v2 = _load(os.path.join(HERE, "sr72_attn_v2.py"), "sr72_attn_v2")
    base = dict(GQA=4, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True)
    rows = []
    for (BM, BN, NW, NS) in [(64, 64, 8, 2), (64, 64, 4, 2), (128, 64, 8, 2), (64, 64, 8, 3), (128, 32, 8, 2)]:
        for ms in (0, 1):
            c = dict(base, BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN), MASK_SPLIT=ms, NOBIAS=0)
            rows.append(("v2.fwd", (BM, BN, NW, NS), f"ms{ms}", compile_one(v2._fwd_kernel, c, NW, NS)))
    for (BM, BN, NW, NS) in [(64, 64, 8, 2), (64, 64, 4, 2), (32, 32, 4, 2), (64, 64, 8, 3), (32, 64, 8, 2)]:
        for dp in (0, 1):
            if dp == 1 and BM != BN:
                continue
            off = BN if dp == 1 else BN - 1
            c = dict(base, BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + off), OFF=off, MASK_SPLIT=1, NOBIAS=0,
                     DP_MODE=dp)
            rows.append(("v2.dq", (BM, BN, NW, NS), f"dp{dp}", compile_one(v2._bwd_dq_kernel, c, NW, NS)))
    for (BM, BN, NW, NS) in [(32, 64, 8, 2), (64, 64, 8, 2), (32, 64, 4, 2), (64, 32, 4, 2), (32, 128, 8, 2)]:
        c = dict(base, BM=BM, BN=BN, LAGW=triton.next_power_of_2(BM + BN), MASK_SPLIT=1, NOBIAS=0)
        rows.append(("v2.dkv", (BM, BN, NW, NS), "ms1", compile_one(v2._bwd_dkv_kernel, c, NW, NS)))
    if len(sys.argv) > 1:
        v1 = _load(os.path.join(sys.argv[1], "inkling_attn_fused.py"), "v1_attn")
        c = dict(base, BM=64, BN=64, LAGW=128)
        rows.append(("v1.fwd", (64, 64, 8, 2), "", compile_one(v1._fwd_kernel, c, 8, 2)))
        c = dict(base, BM=32, BN=64, LAGW=128)
        rows.append(("v1.dq", (32, 64, 8, 2), "", compile_one(v1._bwd_dq_kernel, c, 8, 2)))
        rows.append(("v1.dkv", (32, 64, 8, 2), "", compile_one(v1._bwd_dkv_kernel, c, 8, 2)))
    for name, tile, tag, (regs, spill, smem) in rows:
        print(f"[sm90] {name} tile={tile} {tag} regs={regs} spill(st,ld)={spill} smem={smem}", flush=True)


if __name__ == "__main__":
    main()
