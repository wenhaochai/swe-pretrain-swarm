"""Offline sm_90 compile of the A1 dq64 kernel variants."""
import sys
import compile_gl as C
import sr72_attn_dq64 as D

base = dict(GQA=4, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True, BM=64, BN=64, LAGW=128, NW=4, DSB=0)
DIV16 = set(C.PTR) | {"sqn", "sqh", "skn", "skh", "srn", "srh", "ssn"}
VARIANTS = {"base": dict(LIM=0, ASYNC=0, DPH=1, TB=1), "lim": dict(LIM=1, ASYNC=0, DPH=1, TB=1),
            "async": dict(LIM=0, ASYNC=1, DPH=1, TB=1), "lim_async": dict(LIM=1, ASYNC=1, DPH=1, TB=1),
            "st": dict(LIM=0, ASYNC=0, DPH=2, TB=1), "nodp": dict(LIM=0, ASYNC=0, DPH=0, TB=1),
            "nob": dict(LIM=0, ASYNC=0, DPH=1, TB=0),
            "dsb": dict(LIM=0, ASYNC=0, DPH=1, TB=1, DSB=1), "lim_async_dsb": dict(LIM=1, ASYNC=1, DPH=1, TB=1, DSB=1),
            "lim_dsb": dict(LIM=1, ASYNC=0, DPH=1, TB=1, DSB=1), "async_dsb": dict(LIM=0, ASYNC=1, DPH=1, TB=1, DSB=1)}
for name in sys.argv[1:] or VARIANTS:
    print(name, C.compile_one(D._bwd_dq_kernel_a1, dict(base, **VARIANTS[name]), 4, f"dq64_{name}", div16=DIV16),
          flush=True)
