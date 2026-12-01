"""Isolate addition order using the parent's per-chunk autograd head gradients."""
import json,torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

torch.set_num_threads(1);rows=[]
for seed in (55,71):
    torch.manual_seed(seed);n,d,v=2047,32,2048
    h=torch.randn(n,d).bfloat16();w=(torch.randn(v,d)*d**-.5).requires_grad_();y=torch.randint(v,(n,))
    def ce(x,target):return F.cross_entropy(F.linear(x,w.bfloat16()).float(),target,reduction='sum')
    chunks=[(h[i:i+256],y[i:i+256]) for i in range(0,n,256)]
    loss=sum(checkpoint(ce,x,target,use_reentrant=False) for x,target in chunks)/n
    ref=torch.autograd.grad(loss,w)[0]
    grads=[torch.autograd.grad(ce(x,target)/n,w)[0] for x,target in chunks]
    row=dict(seed=seed,elements=w.numel(),chunks=[len(x) for x,_ in chunks]);rows.append(row)
    for label,parts in [('forward',grads),('reverse',grads[::-1])]:
        s=parts[0].clone()
        for g in parts[1:]:s.add_(g)
        row[label]=dict(changed=int((ref!=s).sum()),max_delta=(ref-s).abs().max().item())
print(json.dumps(rows))
