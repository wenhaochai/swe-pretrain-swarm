"""Decompose the parent's dW at production row geometry; no GPU or dev input."""
import json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent));from paired_ce import ExplicitCE,ce_chunk

torch.set_num_threads(1);n,v,d=2047,2048,32
for seed in (5309,5310):
    torch.manual_seed(seed);x=torch.randn(n,d).bfloat16().requires_grad_();W=(torch.randn(v,d)*.1).requires_grad_();y=torch.randint(v,(n,));slices=[slice(i,min(n,i+256)) for i in range(0,n,256)]
    parent_buf={}
    def ce(z,labels,start):
        proj=F.linear(z,W.bfloat16())
        def save(g):parent_buf[start]=g.detach().clone()
        proj.register_hook(save)
        return F.cross_entropy(proj.float(),labels,reduction='sum')
    l=sum(checkpoint(ce,x[s],y[s],s.start,use_reentrant=False) for s in slices)/n
    dh,dw=torch.autograd.grad(l,(x,W));assert set(parent_buf)=={s.start for s in slices}
    pilot=ExplicitCE.apply(x,W,y,ce_chunk,None);ph,pw=torch.autograd.grad(pilot,(x,W))
    with torch.no_grad():
        a=torch.cat([parent_buf[s.start] for s in slices]);b=torch.empty_like(a);w=torch.ones(n);inv=w.sum().reciprocal();bf=W.bfloat16()
        for s in slices:ce_chunk(x[s],bf,y[s],w[s],inv,b[s])
        def chunked(g):
            acc=torch.zeros_like(W)
            for s in reversed(slices):acc.add_((g[s].t()@x[s]).float())
            return acc
        def delta(a,b):return [int((a!=b).sum()),float((a-b).abs().max())]
        parent_reconstructed=chunked(a);pilot_reconstructed=(b.t()@x).float();assert torch.equal(pw,pilot_reconstructed)
        print(json.dumps(dict(seed=seed,loss_delta=float(pilot-l),dH=delta(dh,ph),logit_buffer=delta(a,b),dW_parent_vs_pilot=delta(dw,pw),parent_buffer_single_projection=delta(dw,(a.t()@x).float()),parent_buffer_chunked=delta(dw,parent_reconstructed),explicit_buffer_chunked=delta(dw,chunked(b)))))
