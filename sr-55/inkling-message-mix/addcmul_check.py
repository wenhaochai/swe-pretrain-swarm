"""Can addcmul_ remove the next state's FP32 product without changing rounding? CPU only."""
import json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent));from ordered_mix import message_attn_res_all

def fused(states,hidden,queries,eps):
    n,d=hidden.shape;l,q,_=queries.shape
    states=[*states,F.rms_norm(hidden.float(),(d,),eps=eps)]
    proj=queries.float().reshape(l*q,d)*d**-.5
    probs=torch.stack([F.linear(s.float(),proj) for s in states],-1).softmax(-1)
    out=probs[:,:,:1]*states[0].float().unsqueeze(1)
    for k in range(1,len(states)):out.addcmul_(probs[:,:,k:k+1],states[k].float().unsqueeze(1))
    return out.bfloat16().permute(1,0,2).reshape(l,q,n,d)

torch.set_num_threads(1);rows=[]
for seed in (55,71):
    torch.manual_seed(seed);xs=[torch.randn(257,512).bfloat16().requires_grad_() for _ in range(3)]+[torch.randn(6,4,512,requires_grad=True)];grad=torch.randn(6,4,257,512).bfloat16()
    def run(fn):
        y=fn(xs[:-2],xs[-2],xs[-1],1e-6);return y.detach(),torch.autograd.grad(y,xs,grad)
    a,ga=run(message_attn_res_all);b,gb=run(fused)
    rows.append(dict(seed=seed,changed=int((a!=b).sum()),elements=a.numel(),max_output_delta=(a.float()-b.float()).abs().max().item(),grad_max_delta=[(g.float()-h.float()).abs().max().item() for g,h in zip(ga,gb)]))
print(json.dumps(rows))
