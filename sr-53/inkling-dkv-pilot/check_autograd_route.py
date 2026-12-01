"""Trace the actual custom Function in Triton's interpreter (not GPU scheduling)."""
import os,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M
assert os.environ.get('TRITON_INTERPRET')=='1'
torch.set_num_threads(1);torch.manual_seed(5362)

def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))

class Trace:
    def __init__(self,name,fn):self.name=name;self.fn=fn
    def __getitem__(self,grid):
        run=self.fn[grid]
        def launch(*args,**kw):
            calls.append((self.name,kw['num_warps'],tuple(grid)));return run(*args,**kw)
        return launch

calls=[]
for name in ('fwd','bwd_dq_drel','bwd_dkv'):
    attr=f'_inkling_attn_{name}_kernel';fn=getattr(M,attr);fn.fn.__globals__['range']=scalar_range;setattr(M,attr,Trace(name,fn))
n=131;dr=M.CONFIG['d_rel'];r=1024
args=[torch.randn(*shape).half() for shape in [(n,6,64),(n,2,64),(n,2,64),(n,6,dr)]]+[torch.randn(r,dr)/dr**.5,torch.randn(n,6)]
do=torch.randn_like(args[0]);ds=torch.tensor([0]*65+[65]*66,dtype=torch.int32);de=torch.tensor([65]*65+[n]*66,dtype=torch.int32)
for window in (0,65):
    arms=[]
    for warps in (4,8):
        calls.clear();M.DKV_WARPS=warps;xs=[a.detach().clone().requires_grad_() for a in args]
        out=M._InklingTritonAttn.apply(*xs,ds,de,bool(window),window or 1024,r);grads=torch.autograd.grad(out,xs,do)
        assert calls==[('fwd',4,(3,6)),('bwd_dq_drel',4,(3,6)),('bwd_dkv',warps,(3,2))];arms.append((out.detach(),*grads))
    assert all(torch.equal(a,b) and torch.isfinite(a).all() and torch.count_nonzero(a) for a,b in zip(*arms));print('window',window,'output and six gradients exact; launch trace',calls,flush=True)
