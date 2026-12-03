"""Research VJP: keep each repaired lane in FP32 until reducing shared inputs."""
from pathlib import Path
import sys
import triton
import triton.language as tl

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_dot_codegen import module,pair


def lane_kernel(directory):
    pair(directory,'unrolled','gather')
    src=(directory/'dot_unrolled_gather_bw.py').read_text()
    for a,b in [('c_p = (pp * gp + dlp * sp * scale) / D','c_p = pp * gp + dlp * sp * scale'),
                ('dp = rstd_p * (dvp - c_p * vp)','''tl.static_assert(not FUSE_LN and PARTIAL_MODE == 2 and STATE_TILES)
            tl.store(DW_PART_ptr + row, c_p)
            dp = dvp'''),('dq_acc *= scale','dq_acc *= 1.0')]:
        assert src.count(a)==1; src=src.replace(a,b)
    return module(directory/'three_lane_terms.py',src)._ar1_history_bwd


@triton.jit
def _reduce_partial(V,C,P,R,DP,N,D:tl.constexpr,NB:tl.constexpr,BD:tl.constexpr,SHARED:tl.constexpr):
    row=tl.program_id(0).to(tl.int64); j=tl.arange(0,BD); mask=j<D; off=row*D+j
    r=tl.load(R+row); x=tl.load(P+off,mask,0.).to(tl.float32)*r
    a=tl.load(V+off,mask,0.); b=tl.load(V+N*D+off,mask,0.); c=tl.load(V+2*N*D+off,mask,0.)
    t0=tl.load(C+row); t1=tl.load(C+N+row); t2=tl.load(C+2*N+row)
    if SHARED:
        kp:tl.constexpr=triton.next_power_of_2(max(2,NB+1)); col=tl.arange(0,4*kp)
        terms=tl.where(col==NB,t0,0.)+tl.where(col==kp+NB,t1,0.)+tl.where(col==2*kp+NB,t2,0.)
        v=r*((a+b+c)-x*(tl.sum(terms,axis=0)/D))
    else:
        v=r*(a-x*(t0/D))+r*(b-x*(t1/D))+r*(c-x*(t2/D))
    tl.store(DP+off,v,mask)
