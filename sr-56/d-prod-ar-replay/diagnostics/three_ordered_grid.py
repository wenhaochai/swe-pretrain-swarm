"""Map ordered-gather forward onto the existing three-query grid and disjoint outputs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_dot_codegen import module,root


def build(directory):
    src=(root/'one_padded_kernel.py').read_text()
    for a,b in [('_ar1_padded_fwd','_ar3_ordered_fwd'),('tl.where(idx == i, terms, 0.)','tl.gather(terms, tl.full((1,), i, tl.int32), 0)'),
                ('Y_ptr, RSTD_P_ptr','Y0_ptr, Y1_ptr, Y2_ptr, RSTD_P_ptr'),('stride_yn, stride_probn','stride_yn, stride_probq, stride_probn'),
                ('pid = tl.program_id(0)','''tl.static_assert(not FUSE_LN)
    pid = tl.program_id(0)
    iq = tl.program_id(1).to(tl.int64)
    Y_ptr = tl.where(iq == 0, Y0_ptr, tl.where(iq == 1, Y1_ptr, Y2_ptr))'''),
                ('Q_ptr + offs_d','Q_ptr + iq * D + offs_d'),('tl.store(RSTD_P_ptr + row, rstd_p)','if iq == 0: tl.store(RSTD_P_ptr + row, rstd_p)'),
                ('prob_base = PROBS_ptr + row','prob_base = PROBS_ptr + iq * stride_probq + row')]:
        assert src.count(a)==1,a
        src=src.replace(a,b)
    return module(directory/'three_ordered_forward.py',src)._ar3_ordered_fwd
