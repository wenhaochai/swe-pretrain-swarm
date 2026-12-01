"""Paired CPU eager test of one cross-pass MessageGate. No fitted data."""
import argparse, copy, sys, time
from pathlib import Path
from statistics import median
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from packed_gate import packed_message_gate
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--tokens',type=int, default=2048);p.add_argument('--width',type=int,default=512);p.add_argument('--seed',type=int,default=56);p.add_argument('--split-adjoint',action='store_true');a=p.parse_args()
from functools import partial
sys.path.insert(0,str(Path(a.source).resolve())); import model
ops=(model._msg_gate_fn,partial(packed_message_gate,split_adjoint=a.split_adjoint));torch.manual_seed(a.seed);torch.set_num_threads(1)
D=a.width; n=a.tokens
ref=model.MessageGate(D,16,1e-6); mods=[ref,copy.deepcopy(ref)]
def call(k,h,m):
    z=mods[k];return ops[k](h,m,z.down_proj.weight,z.forget_gate_proj.weight,z.message_gate_proj.weight,z.eps)
h,m=[torch.randn(n,D,requires_grad=True) for _ in range(2)]; target=torch.randn_like(h)
for train in (False,True):
    def run(k):
        if train:
            mods[k].zero_grad(set_to_none=True);h.grad=m.grad=None;call(k,h,m).backward(target)
        else:
            with torch.no_grad():call(k,h,m)
    for k in (0,1):run(k);run(k)
    times=[[],[]]
    for r in range(8):
        for k in ((0,1) if r%2==0 else (1,0)):
            start=time.perf_counter()
            for _ in range(3):run(k)
            times[k].append((time.perf_counter()-start)/3)
    print('fwd+bwd' if train else 'fwd','paired seconds',times,'median speedup',median(times[0])/median(times[1]),flush=True)
# Use independently cloned inputs to check the upstream and every parameter gradient.
opt=[torch.optim.SGD(z.parameters(),lr=0.01,momentum=0.95,nesterov=True) for z in mods]
max_rel_grad=loss_delta=param_delta=0.0
for j in range(8):
    h,m=[torch.randn(min(n,256),D) for _ in range(2)]; target=torch.randn_like(h);gs=[];outs=[];ls=[]
    for k in (0,1):
        x=h.detach().requires_grad_(); y=m.detach().requires_grad_(); opt[k].zero_grad(set_to_none=True);out=call(k,x,y); loss=F.mse_loss(out,target);loss.backward();ls.append(loss.item());outs.append(out.detach());gs.append([g.grad.clone() for g in [x,y,*mods[k].parameters()]]);opt[k].step()
    for u,v in zip(*gs):max_rel_grad=max(max_rel_grad,((u-v).norm()/u.norm().clamp(min=1e-12)).item())
    pd=max((u-v).abs().max().item() for u,v in zip(mods[0].parameters(),mods[1].parameters()));param_delta=max(param_delta,pd);loss_delta=max(loss_delta,abs(ls[0]-ls[1]));print('step',j,'losses',ls,'max output diff',(outs[0]-outs[1]).abs().max().item(),flush=True)
print('8-step max relative L2 grad / absolute loss / absolute parameter errors', max_rel_grad,loss_delta,param_delta,flush=True)
assert max_rel_grad<0.01 and loss_delta<0.0001 and param_delta<0.001
