"""Offline sm_90a compile check for the band dkv kernels: regs, smem, spill (no GPU needed).

usage: python3 ccheck.py <module_dir> <module> <kernel> [K=V ...]   (K=V override constexprs, e.g. BM=32 NW=8)
"""
import os
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.experimental.gluon._runtime import GluonASTSource

mod_dir, mod_name, kern_name = sys.argv[1:4]
over = dict(a.split("=") for a in sys.argv[4:])
sys.path.insert(0, mod_dir)
mod = __import__(mod_name)
fn = getattr(mod, kern_name)

ptr = "*bf16"
sig = {"Q": ptr, "K": ptr, "V": ptr, "R": ptr, "PB": ptr, "DO": ptr, "LSE": "*fp32", "DELTA": "*fp32",
       "DE": "*i32", "QHI": "*i32", "DK": ptr, "DV": ptr,
       "sqn": "i32", "sqh": "i32", "skn": "i32", "skh": "i32", "srn": "i32", "srh": "i32", "ssn": "i32",
       "N": "i32", "sm_scale": "fp32"}
cx = {"GQA": 4, "HD": 128, "DR": 16, "REL": 1024, "WINDOW": 1024, "IS_SLIDING": True, "BM": 64, "BN": 64,
      "LAGW": 128, "NW": 8}
for k, v in over.items():
    cx[k] = (v == "True") if v in ("True", "False") else int(v)
argnames = fn.arg_names
# 2D TMA descriptors (`_bwd_dkv_kernel_s70t`): q / dO [BM, HD], r [BM, DR], PB_rev [LAGW, DR]
_nv = "NVMMASharedLayout(swizzle_byte_width={}, element_bitwidth=16, rank=2, transposed=False, fp4_padded=False, cga_layout=[])"
_bm, _hd, _dr = cx.get("BM", 64), cx["HD"], cx["DR"]
sig.update({"desc_q": f"tensordesc<bf16[{_bm}, {_hd}],{_nv.format(128)}>",
            "desc_do": f"tensordesc<bf16[{_bm}, {_hd}],{_nv.format(128)}>",
            "desc_r": f"tensordesc<bf16[{_bm}, {_dr}],{_nv.format(32)}>",
            "desc_pb": f"tensordesc<bf16[{cx.get('LAGW', 128)}, {_dr}],{_nv.format(32)}>"})
for k in list(cx):
    if k not in argnames:
        del cx[k]
for k in cx:
    sig[k] = "constexpr"
sig = {k: sig[k] for k in argnames}
constexprs = {(argnames.index(k),): v for k, v in cx.items()}
# the JIT's specialization at the 1.2B shape: 16B-aligned pointers, every int arg (strides, N) divisible by 16
attrs = {(i,): [["tt.divisibility", 16]] for i, k in enumerate(argnames) if sig[k] != "constexpr" and sig[k] != "fp32"}
src = GluonASTSource(fn, sig, constexprs, attrs)
opts = {"num_warps": cx.get("NW", 8)}
if "MAXNREG" in os.environ:
    opts["maxnreg"] = int(os.environ["MAXNREG"])
k = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=opts)
ptx = k.asm["ptx"]
with tempfile.TemporaryDirectory() as td:
    p = os.path.join(td, "k.ptx")
    open(p, "w").write(ptx)
    ptxas = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/ptxas")
    out = subprocess.run([ptxas, "-v", "-arch=sm_90a", p, "-o", os.path.join(td, "k.o")],
                         capture_output=True, text=True)
info = out.stderr
regs = re.findall(r"Used (\d+) registers", info)
spill = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", info)
smem = k.metadata.shared
print(f"{kern_name} {cx} regs={regs} spill={spill} smem={smem} ({smem / 1024:.1f} KiB) "
      f"ctas/sm(smem)={int(232448 // max(smem, 1))}")
if os.environ.get("DUMP"):
    open(os.environ["DUMP"], "w").write(k.asm["ttgir"])
