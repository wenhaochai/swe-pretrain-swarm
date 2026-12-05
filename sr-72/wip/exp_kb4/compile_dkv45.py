"""Offline sm_90 compile of sr-45's dkv64 kernels: regs/spills and shared-store widths."""
import re, sys
sys.path.insert(0, "/workspace/exp_kb4"); sys.path.insert(0, "/workspace/exp_a1f")
import compile_gl as C
import sr45_attn_dkv64 as D
C.PTR.update(PB="*bf16", DO="*bf16", LDP="*fp32", LSE="*fp32", DELTA="*fp32", QHI="*i32", DK="*bf16", DV="*bf16")
DIV16 = set(C.PTR) | {"sqn", "sqh", "skn", "skh", "srn", "srh", "sdon", "sdoh"}
com = dict(HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True)
runs = [("s3_g4", D._bwd_dkv_kernel_s3, dict(com, GQA=4, BM=64, BN=64, LAGW=128, NW=4), 4),
        ("s3_g3", D._bwd_dkv_kernel_s3, dict(com, GQA=3, BM=64, BN=64, LAGW=128, NW=4), 4),
        ("bn128_g4", D._bwd_dkv_kernel_s3, dict(com, GQA=4, BM=64, BN=128, LAGW=256, NW=8), 8),
        ("bn128_g3", D._bwd_dkv_kernel_s3, dict(com, GQA=3, BM=64, BN=128, LAGW=256, NW=8), 8),
        ("gqa4", D._bwd_dkv_kernel_gqa4, dict(com, BN=64, LAGW=128, NW=4, NSTAGES=2), 4),
        ("bn128_gqa4", D._bwd_dkv_kernel_gqa4, dict(com, BN=128, LAGW=256, NW=8, NSTAGES=3), 8)]
for tag, fn, cs, nw in runs:
    try:
        r = C.compile_one(fn, cs, nw, "dkv45_" + tag, div16=DIV16)
        ptx = open(f"/tmp/dkv45_{tag}.ptx").read()
        r["st.shared.v4"] = len(re.findall(r"st\.shared\.v4", ptx))
        r["ld.shared.v4"] = len(re.findall(r"ld\.shared\.v4", ptx))
        print(tag, r, flush=True)
    except Exception as e:
        print(tag, "ERR", type(e).__name__, str(e)[:300], flush=True)
