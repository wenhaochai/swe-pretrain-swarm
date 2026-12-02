"""Sparse upstream at a late query: independent oracle for exact 1024 cutoffs."""
import json,os,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M
assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5374)
def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))
for name in ('fwd','bwd_dq_drel','bwd_dkv'):getattr(M,f'_inkling_attn_{name}_kernel').fn.__globals__['range']=scalar_range
n=1122;split=33;pos=1104;r=1024;d=M.CONFIG['d_rel'];idx=torch.arange(n);ds=torch.where(idx<split,0,split).int();de=torch.where(idx<split,split,n).int()
q,k,v,rs=[torch.randn(*shape).half() for shape in ((n,6,64),(n,2,64),(n,2,64),(n,6,d))];proj=torch.randn(r,d)/d**.5;s=torch.randn(n,6);do=torch.zeros_like(q);do[pos]=torch.randn_like(q[pos])
for w in (0,1024):
    # Only row pos contributes to this vector-Jacobian product. Direct FP32 oracle
    # excludes invalid keys by slicing, not by copying the kernel mask.
    lo=max(split,pos-w+1) if w else split;keys=k.detach().float().requires_grad_();values=v.detach().float().requires_grad_();dist=pos-idx[lo:pos+1]
    scores=torch.einsum('hd,khd->hk',q[pos].float(),keys[lo:pos+1].repeat_interleave(3,dim=1))/8
    bias=rs[pos].float()@proj.T;scores=scores+bias[:,dist.clamp_max(r-1)]*(dist<r)
    prob=torch.cat([scores,s[pos,:,None]],dim=1).softmax(1)[:,:-1];out=torch.einsum('hk,khd->hd',prob,values[lo:pos+1].repeat_interleave(3,dim=1));ref=torch.autograd.grad(out,(keys,values),do[pos].float());arms=[]
    for warps in (4,8):
        M.DKV_WARPS=warps;k.requires_grad_();v.requires_grad_();out=M._InklingTritonAttn.apply(q,k,v,rs,proj,s,ds,de,bool(w),w or r,r);arms.append(torch.autograd.grad(out,(k,v),do))
    for a,b,z,name in zip(*arms,ref,('dk','dv')):
        assert torch.equal(a,b) and torch.isfinite(a).all();assert not a[:lo].count_nonzero() and not a[pos+1:].count_nonzero();assert (a[lo:pos+1].abs().sum((1,2))>0).all()
        rel=((a.float()-z).norm()/z.norm()).item();assert rel<=.005,rel
        edge=pos-r;edge_err=((a[edge:edge+2].float()-z[edge:edge+2]).norm()/z[edge:edge+2].norm()).item();assert edge_err<=.01,edge_err
        print(json.dumps(dict(window=w,tensor=name,first_active=lo,last_active=pos,relative_l2=rel,cutoff_pair_relative_l2=edge_err)),flush=True)
