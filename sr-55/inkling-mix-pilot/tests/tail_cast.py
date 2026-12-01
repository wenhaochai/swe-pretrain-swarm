"""Cross tail-only CE checkpoints with private cast edges at 7x256+255 rows."""
import json,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent));from cast_edge import CastEdge

torch.set_num_threads(1);torch.manual_seed(55);n,d,v=2047,64,8192
w=torch.randn(v,d)*d**-.5;h=torch.randn(n,d).bfloat16();y=torch.randint(v,(n,));base=None;report=[]
for arm in ('parent','tail','tail_edge','tail_edge','tail','parent'):
    x=h.detach().requires_grad_();p=w.detach().requires_grad_();stores={}
    def pack(z):
        s=z.untyped_storage();stores[s.data_ptr()]=s.nbytes();return z.detach()
    def ce(z,t):return F.cross_entropy(z.float(),t,reduction='sum')
    def proj(z):return F.linear(z,CastEdge.apply(p,value) if arm=='tail_edge' else p.bfloat16())
    def both(z,t):return ce(proj(z),t)
    start=time.perf_counter();value=p.detach().bfloat16() if arm=='tail_edge' else None
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda z:z):
        loss=sum(checkpoint(both,x[i:i+256],y[i:i+256],use_reentrant=False) if arm=='parent' else checkpoint(ce,proj(x[i:i+256]),y[i:i+256],use_reentrant=False) for i in range(0,n,256))/n
    for z in (x,p,y):stores.pop(z.untyped_storage().data_ptr(),None)
    loss.backward();dt=time.perf_counter()-start
    if base is None:base=(loss.item(),x.grad.clone(),p.grad.clone())
    assert loss.item()==base[0] and torch.equal(x.grad,base[1]) and torch.equal(p.grad,base[2])
    report.append(dict(arm=arm,saved_noninput_bytes=sum(stores.values()),seconds=dt))
print(json.dumps(report))
