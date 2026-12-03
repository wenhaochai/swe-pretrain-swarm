"""Synthetic multistep diagnostic; no corpus and no tuning or training-panel predictions."""
import hashlib
import importlib.util
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

assert sys.flags.isolated and not sys.flags.optimize
torch.set_num_threads(1)
path=Path('/workspace/inkling2-hydra-preflightfix46/optim_zero1.py')
assert hashlib.sha256(path.read_bytes()).hexdigest()=='ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'
s=importlib.util.spec_from_file_location('prod',path); prod=importlib.util.module_from_spec(s); s.loader.exec_module(prod)
torch.manual_seed(46257); w=torch.randn(64,16)/4; a=torch.randn(16,16)/4; x=torch.randn(24,8,16); target=torch.randint(0,64,(24,8)); probe=x[0]

def run(scale, fast, clipmode, headclip):
    W=(scale*w).requires_grad_(); g=torch.full((16,),1./scale,requires_grad=True); A=a.clone().requires_grad_()
    lr=.004 if fast else .002
    opt=torch.optim.AdamW([dict(params=[A],lr=.002,weight_decay=.01),dict(params=[g],lr=lr,weight_decay=.00002/lr)],eps=1e-8,foreach=False)
    mu=torch.zeros_like(W); nu=mu.clone(); trace=[]; coef=[]; hcoef=[]
    for t,(xi,y) in enumerate(zip(x,target,strict=True),1):
        opt.zero_grad(set_to_none=True); W.grad=None; z=F.linear((xi@A)*g,W); F.cross_entropy(z,y).backward()
        with torch.no_grad():
            raw=W.grad; cn=(1/raw.norm().clamp_min(1e-12)).clamp_max(1) if headclip else torch.tensor(1.); hcoef.append(float(cn)); u,sc=prod._adamh_sharded_part1(W,raw,mu,nu,cn,.9,torch.tensor(.02),torch.tensor(1-.9**t),torch.tensor(1-.98**t),1e-20); prod._adamh_sharded_part2(W,u,sc,torch.tensor(.02),torch.float32)
            # Small threshold intentionally exercises joint clipping. Equivalent-coordinate
            # control measures the g gradient in unit-radius coordinates, without rescaling the update.
            norm=torch.sqrt(A.grad.square().sum()+(g.grad/(scale if clipmode=='equivalent' else 1)).square().sum()); c=(.25/norm).clamp_max(1) if clipmode!='off' else torch.tensor(1.)
            coef.append(float(c)); g.grad.mul_(c); A.grad.mul_(c); opt.step(); trace.append(F.linear((probe@A)*g,W).clone())
    return torch.stack(trace),torch.tensor(coef),torch.tensor(hcoef)

for headclip in (False,True):
    for mode in ('off','joint','equivalent'):
        # Unit-radius model uses 2x gain LR; doubled-radius model uses base gain LR.
        p,c,h=run(1,True,mode,headclip); q,d,k=run(2,False,mode,headclip)
        gap=(p-q).double().square().mean((1,2)).sqrt(); assert torch.isfinite(gap).all()
        print(f'head clip {headclip} rest {mode}: head clip counts {int((h<1).sum())}/{int((k<1).sum())}, rest clip counts {int((c<1).sum())}/{int((d<1).sum())}, max rest coefficient difference {float((c-d).abs().max()):.8g}, RMS logit gap steps 1 / 24 {float(gap[0]):.8g} / {float(gap[-1]):.8g}')
        if not headclip and mode!='joint': assert gap.max()<1e-5
        if mode=='joint': assert gap[-1]>1e-5 and (c-d).abs().max()>.01
