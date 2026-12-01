"""Check whether hoisting the training head cast across checkpointed chunks preserves gradients."""
import json,time,statistics
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
torch.set_num_threads(1);torch.manual_seed(55);d,v=64,32768
h=torch.randn(513,d).bfloat16();w=torch.randn(v,d)/d**.5;y=torch.randint(v,(513,))
def run(hoist,n):
    x=h[:n].clone().requires_grad_();weight=w.clone().requires_grad_();t=time.perf_counter()
    shared=weight.bfloat16() if hoist else None
    def chunk(z,labels):
        logits=F.linear(z,shared if hoist else weight.bfloat16()).float()
        return F.cross_entropy(logits,labels,reduction='sum')
    loss=sum(checkpoint(chunk,x[i:i+256],y[i:i+256],use_reentrant=False) for i in range(0,n,256))/n
    loss.backward();return loss.item(),x.grad,weight.grad,time.perf_counter()-t
for n in [256,513]:
    baseline=run(False,n);times=[[],[]]
    for arm in (False,True,True,False):
        loss,gx,gw,sec=run(arm,n);times[arm].append(sec);assert loss==baseline[0] and torch.equal(gx,baseline[1]);diff=(gw-baseline[2]).abs()
        if not arm or n==256:assert not torch.count_nonzero(diff)
        else:
            count=int(diff.count_nonzero());mx=diff.max().item();assert count>0
    print(json.dumps(dict(rows=n,loss=loss,changed_head_gradients=count if n>256 else 0,max_head_delta=mx if n>256 else 0,seconds=[statistics.median(v) for v in times])))
