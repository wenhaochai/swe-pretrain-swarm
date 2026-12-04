"""Dump ttgir / PTX stats of the v3 fwd kernel (sm_90, offline) to see how tl.gather in _tile_bias lowers."""
import os
import re
import sys
sys.path.insert(0, "/workspace/exp_kb3")
import sm90_check as S
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
v3 = S._load("/workspace/exp_kb3/sr72_attn_v3.py", "v3")
for nobias in (0, 1):
    c = dict(GQA=4, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True, BM=64, BN=64, LAGW=128, MASK_SPLIT=0, NOBIAS=nobias)
    src = ASTSource(fn=v3._fwd_kernel, signature=S.sig_for(v3._fwd_kernel, c, S.PTR), constexprs=c)
    ck = triton.compile(src, target=GPUTarget("cuda", 90, 32), options=dict(num_warps=8, num_stages=2))
    ptx, ttgir = ck.asm["ptx"], ck.asm["ttgir"]
    open(f"/tmp/fwd_nb{nobias}.ttgir", "w").write(ttgir)
    open(f"/tmp/fwd_nb{nobias}.ptx", "w").write(ptx)
    cnt = {k: len(re.findall(k, ptx)) for k in (r"st\.shared", r"ld\.shared", r"shfl\.sync", r"wgmma\.mma_async", r"mma\.sync", r"bar\.sync", r"selp", r"ldmatrix", r"stmatrix")}
    print("nobias", nobias, "smem", ck.metadata.shared, "ptx lines", ptx.count("\n"), cnt)
    for line in ttgir.splitlines():
        if "gather" in line or "local_alloc" in line or "convert_layout" in line:
            print("   ", line.strip()[:220])
