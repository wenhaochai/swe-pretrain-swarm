"""Offline sm_90 compile of the cp.async (gl2) band kernels."""
import sys
import compile_gl as C
import sr72_attn_gl2 as G2

base = dict(GQA=4, HD=64, DR=16, REL=1024, WINDOW=1024, IS_SLIDING=True, BM=64, BN=64, LAGW=128, NW=4)
DIV16 = set(C.PTR) | {"sqn", "sqh", "skn", "skh", "srn", "srh", "ssn"}
which = sys.argv[1:] or ["fwd", "dq", "dkv"]
for name in which:
    fn = getattr(G2, f"_{'bwd_' if name != 'fwd' else ''}{name}_kernel_gl2", None)
    if fn is None:
        continue
    print(name, C.compile_one(fn, dict(base), 4, f"gl2{name}", div16=DIV16), flush=True)
