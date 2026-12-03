"""Output-only single-query fused attention residuals; independent of the three-query change."""
import hashlib
import importlib.util
from pathlib import Path
import re
import sys


def build(tmp):
    data=Path('/opt/start/data_ref/inkling_attnres_v2.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='ee6c0c45801e07b1ca6df878ad72e8f4d16815fa8465684938cd48d340ca1533';s=data.decode();a=s.index('    @triton.jit\n    def _ar1_fwd_kernel');b=s.index('    @triton.jit',a+5);k=s[a:b].replace('_ar1_fwd_kernel','_score_one_kernel')
    k=re.sub(r'^ +(?:prob_base = .*|tl.store\((?:prob_base|RSTD_P_ptr|RSTD_M_ptr).*?)\n','',k,flags=re.M);k=re.sub(r'; tl.store\(prob_base[^;]+\);',';',k);k=k.replace('Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,','Y_ptr,').replace('stride_yn, stride_probn,','stride_yn,');assert k.count('tl.store(')==k.count('tl.store(Y_ptr')==2 and 'PROBS_ptr' not in k;s=s[:b]+k+s[b:]
    anchor='        return _BlockAttnRes1Fn.apply(partial, query, ln_weight, eps, out_dtype, *normed_blocks)';assert s.count(anchor)==1
    s=s.replace(anchor,'''        if not torch.is_grad_enabled() and query.ndim==1 and ln_weight is not None:
            p=partial.contiguous();q=query.contiguous();w=ln_weight.contiguous();bs=[b.contiguous() for b in normed_blocks];n,d=p.shape
            bd=_pick_block_d(d);rows=_rows_per_cta(n,bd,nb,1);y=torch.empty((n,d),device=p.device,dtype=out_dtype)
            _score_one_kernel[(triton.cdiv(n,rows),)](p,q,w,*_pad_block_ptrs(bs,p),y,p.stride(0),bs[0].stride(0) if bs else d,y.stride(0),n,d,d**-.5,float(eps),NB=nb,FUSE_LN=True,BLOCK_D=bd,ROWS_PER_CTA=rows,num_warps=_pick_warps(bd))
            return y
'''+anchor)
    p=tmp/'ar_score_one.py';p.write_text(s);spec=importlib.util.spec_from_file_location('ar_score_one',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
