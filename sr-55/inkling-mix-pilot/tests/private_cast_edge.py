"""Check value reuse with a separate BF16->FP32 gradient edge per CE chunk."""
import json,statistics,time
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class CastEdge(torch.autograd.Function):
    @staticmethod
    def forward(ctx,weight,value):return value
    @staticmethod
    def backward(ctx,grad):return grad.float(),None

torch.set_num_threads(1);torch.manual_seed(55);n,d,v=513,64,32768
h=torch.randn(n,d).bfloat16();w=torch.randn(v,d)/d**.5;y=torch.randint(v,(n,))
def run(arm):
    x=h.clone().requires_grad_();weight=w.clone().requires_grad_();t=time.perf_counter()
    shared=weight.detach().bfloat16() if arm=='edge' else weight.bfloat16() if arm=='naive' else None
    def ce(z,labels):
        q=CastEdge.apply(weight,shared) if arm=='edge' else shared if arm=='naive' else weight.bfloat16()
        return F.cross_entropy(F.linear(z,q).float(),labels,reduction='sum')
    loss=sum(checkpoint(ce,x[i:i+256],y[i:i+256],use_reentrant=False) for i in range(0,n,256))/n
    loss.backward();return loss.item(),x.grad,weight.grad,time.perf_counter()-t
base=run('reference');bad=run('naive');assert bad[0]==base[0] and torch.equal(bad[1],base[1]) and not torch.equal(bad[2],base[2]);del bad
times={k:[] for k in ('reference','edge')}
for arm in ('reference','edge','edge','reference')*2:
    loss,gx,gw,t=run(arm);assert loss==base[0] and torch.equal(gx,base[1]) and torch.equal(gw,base[2]);times[arm].append(t)
print(json.dumps(dict(loss=base[0],head_gradients=base[2].numel(),seconds=times,median={k:statistics.median(v) for k,v in times.items()})))
