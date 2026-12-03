"""Training-only main-CE label marginal. No scorer state or holdout reads."""
import numpy as np
import torch
import torch.distributed as dist


def histogram(tgt,cat,valid,v):
    y=tgt[valid];r=cat[valid].astype(np.int64);assert np.all((r>=0)&(r<9)) and np.all((y>=0)&(y<v))
    return np.bincount(r*v+y,minlength=9*v).reshape(9,v)


def packed_counts(bins,T,toks,cats,bos,eos,v,seed,device,rank,world,assemble,targets):
    rng=np.random.default_rng(seed+7051);chosen=rng.choice(len(bins),size=min(128,len(bins)),replace=False);count=np.zeros((9,v),np.int64)
    for i in chosen[rank::world]:
        x,r,ok=assemble(toks,cats,bins[i],T,bos,eos);y,r,ok=targets(x[None],r[None],ok[None],eos);count+=histogram(y,r,ok,v)
    c=torch.from_numpy(count).to(device)
    if world>1:dist.all_reduce(c)
    if c.sum().item()==0:raise ValueError('empty packed training sample')
    if rank==0:print(f'[role prior] bins={len(chosen)} valid={c.sum().item()} roles={(c.sum(1)>0).sum().item()}',flush=True)
    return c.float()


def project(count,weights,conj_roles,phi,beta,logp):
    mass=count*weights[:,None];n=mass.sum(0);v=len(n)
    if beta>0:
        alt=mass[conj_roles].sum(0)*beta;ok=(phi>=0)&(phi<v)&(phi!=torch.arange(v,device=n.device));alt=alt*ok
        n=(n-alt).scatter_add_(0,phi.clamp(0,v-1),alt)
    p=torch.softmax(logp,0);return ((n+v*p)/(n.sum()+v)).log().contiguous()
