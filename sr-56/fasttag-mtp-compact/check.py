"""Audit post-top-k row compaction in the actual CPU auxiliary loss and adapter."""
import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch

root = Path(sys.argv[1]).resolve()
for name, sha in [('train','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'),('cuda_kernels','2e917d6846305a7a2fb57a2326487757f337b64197534fa257d253be1822f130')]:
    assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest() == sha
sys.path[:0] = [str(root), '/task']
import train

def delta(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    return [int((a!=b).sum()), float((a-b).abs().max())]

def compare(xs,ys):
    diffs=[delta(x,y) for x,y in zip(xs,ys,strict=True)]
    return dict(tensors=sum(n>0 for n,m in diffs),entries=sum(n for n,m in diffs),maximum=max(m for n,m in diffs))

def states(opt):
    return [v for p in opt.param_groups[0]['params'] for v in opt.state[p].values()]

torch.set_num_threads(1)
rows=[]
for seed in (56,57):
    torch.manual_seed(seed)
    D,V,N,K=64,512,4096,3072
    embed=torch.randn(V,D); W=torch.randn(V,D)*D**-.5
    adapter=train.ToolCallMTPAdapter(D); adapter.init_weights(seed)
    ms=[adapter,copy.deepcopy(adapter)]
    opts=[torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.98),eps=1e-8,weight_decay=.01) for m in ms]
    work=[train.CK.DenseBF16CEWorkspace(K,V,D,torch.device('cpu'),world=1,alloc_wgrad=False) for _ in ms]
    steps=[]
    for i,count in enumerate((3072,1279,0,316,2600,3072,718,1279)):
        h=torch.randn(N,D); tgt=torch.randint(V,(N,)); specs=[]
        for n in (2,3):
            # Select once, including the original unspecified tie order. Both arms consume the same result.
            score=torch.zeros(N-n+1); loc=torch.randperm(len(score))[:count];score[loc]=torch.tensor([.42,.5,1.])[torch.randint(3,(count,))]
            w,idx=torch.topk(score,K,sorted=False); assert int((w>0).sum())==count
            specs.append((w,idx,w.sum()))
        def step(m,opt,ws,k):
            x=h.clone().requires_grad_();opt.zero_grad(set_to_none=True);losses=[];t=time.perf_counter()
            for n,(w,idx,denom) in zip((2,3),specs):
                if k:
                    keep=w>0;idx=idx[keep];w=w[keep]
                z=getattr(m,'head'+str(n))(x[idx],*[embed[tgt[idx+j]] for j in range(n-1)])
                losses.append(train.CK.FusedDenseBF16CE.apply(z,W,tgt[idx+n-1],w,torch.zeros_like(w),denom,None,8.,ws,None,None,None,None,0.,False))
            L=.12*losses[0]+.06*losses[1];L.backward();opt.step();wall=time.perf_counter()-t
            assert x.grad is not None and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()); return x.grad,torch.stack(losses).detach(),wall
        # Same-weight/same-moment control, independent of accumulated trajectory differences.
        scratch=copy.deepcopy(ms[0]); opt=torch.optim.AdamW(scratch.parameters(),lr=.001,betas=(.9,.98),eps=1e-8,weight_decay=.01);opt.load_state_dict(copy.deepcopy(opts[0].state_dict()))
        res=[None,None]
        for k in ((i+seed)%2,(i+seed+1)%2):res[k]=step(ms[k],opts[k],work[k],k)
        matched=step(scratch,opt,work[1],1)
        def summary(km,ko,result):
            return dict(loss=delta(res[0][1],result[1]),hidden=delta(res[0][0],result[0]),grads=compare([p.grad for p in ms[0].parameters()],[p.grad for p in km.parameters()]),params=compare(list(ms[0].parameters()),list(km.parameters())),adam=compare(states(opts[0]),states(ko)))
        checked=summary(scratch,opt,matched)
        if count in (0,K):
            assert not checked['hidden'][0] and not checked['loss'][0] and all(not checked[key]['entries'] for key in ('grads','params','adam'))
        steps.append(dict(count=count,matched=checked,trajectory=summary(ms[1],opts[1],res[1]),walls=[r[2] for r in res]))
    rows.append(dict(seed=seed,steps=steps))
print(json.dumps(rows,indent=2))
