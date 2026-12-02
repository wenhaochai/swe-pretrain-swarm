"""No-grad consumer check: do not reconstruct or pass doc ends for the candidate."""
import os,sys,importlib.util
from pathlib import Path
import torch
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p));import model as B
sp=importlib.util.spec_from_file_location('oldcheck',p.parent/'inkling-score-lse/check.py');C=importlib.util.module_from_spec(sp);sp.loader.exec_module(C);_,A=C.load();torch.manual_seed(5389);torch.set_num_threads(1);assert os.environ.get('TRITON_INTERPRET')=='1'
def scalar_range(*args):return range(*(v.handle.data.item() if hasattr(v,'handle') else v for v in args))
for m in (A,B):m._inkling_attn_fwd_kernel.fn.__globals__['range']=scalar_range
with torch.no_grad():
    x=torch.ones(2,131,dtype=torch.long);x[0,[0,62,63,129]]=B.EOS_ID;x[1,65]=B.EOS_ID;cu,_=A.doc_boundaries(x);a=A.build_doc_meta(cu,x.numel(),8,.1);b=B.score_doc_meta(x,8,.1);assert b[1] is None;xs=C.inputs(x.numel(),129,torch.float16)
    for w in (0,65):
        y,z=[m._triton_attention(*xs,*v[:2],bool(w),w or 1024,129) for m,v in [(A,a),(B,b)]];assert torch.isfinite(y).all() and torch.equal(y,z);print('exact packed attention',w,z.numel())
