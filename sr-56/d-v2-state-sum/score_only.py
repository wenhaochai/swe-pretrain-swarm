"""Generate a research-only v2 scoring specialization from the pinned kernel. No training changes."""
import hashlib
import importlib.util
from pathlib import Path
import re
import sys


def build(tmp):
    data=Path('/opt/start/data_ref/inkling_attnres_v2.py').read_bytes();assert hashlib.sha256(data).hexdigest()=='ee6c0c45801e07b1ca6df878ad72e8f4d16815fa8465684938cd48d340ca1533';s=data.decode()
    a=s.index('    @triton.jit\n    def _ar_nq_fwd_kernel');b=s.index('    @triton.jit',a+5);k=s[a:b].replace('_ar_nq_fwd_kernel','_score_only_kernel').replace('                if pid_q == 0:\n                    tl.store(RSTD_P_ptr + row, rstd_p)\n','');k=re.sub(r'^ +(?:prob_base = .*|tl.store\((?:prob_base|RSTD_M_ptr).*?)\n','',k,flags=re.M);k=re.sub(r'; tl.store\(prob_base[^;]+\);',';',k);assert k.count('tl.store(')==2 and 'tl.store(Y_ptr' in k
    k=k.replace('Y_ptr, RSTD_P_ptr, PROBS_ptr, RSTD_M_ptr,','Y_ptr,').replace('stride_yn, stride_probq, stride_probn,','stride_yn,');s=s[:b]+k+s[b:]
    anchor='        y = _BlockAttnResNQFn.apply(partial, q2, w3, eps, out_dtype, *normed_blocks)';assert s.count(anchor)==1
    s=s.replace(anchor,'''        if not torch.is_grad_enabled() and nb in (1,3) and q2.shape[0]==3:
            p=partial.contiguous();q=q2.contiguous();bs=[b.contiguous() for b in normed_blocks];n,d=p.shape
            bd=_pick_block_d(d);rows=_rows_per_cta(n,bd,nb,3);y=torch.empty((3,n,d),dtype=out_dtype,device=p.device)
            _score_only_kernel[(triton.cdiv(n,rows),3)](p,q,w3,*_pad_block_ptrs(bs,p),y,p.stride(0),bs[0].stride(0),y.stride(0),y.stride(1),n,d,d**-.5,float(eps),NB=nb,FUSE_LN=True,BLOCK_D=bd,ROWS_PER_CTA=rows,num_warps=_pick_warps(bd))
        else:
    '''+anchor)
    path=tmp/'ar_score_only.py';path.write_text(s);spec=importlib.util.spec_from_file_location('ar_score_only',path);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
