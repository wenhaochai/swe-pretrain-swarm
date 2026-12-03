"""Reconstruct sparse odds with direct prior-suffix search, independent of class/event construction."""
from pathlib import Path
import itertools,runpy,math
import numpy as np
import torch
mod=runpy.run_path(str(Path(__file__).with_name('events.py')));torch.set_num_threads(1)

def oracle(row,eos,orders,cap):
    out={};start=0
    for i,t in enumerate(row):
        if t==eos:start=i+1;continue
        mass={};a=1.
        for k in orders:
            if i-k+1<start:continue
            old=[row[j+1] for j in range(start+k-1,i) if row[j-k+1:j+1]==row[i-k+1:i+1]];n=len(old);a*=4/(4+n)
            for v in mass:mass[v]*=4/(4+n)
            for v in old:mass[v]=mass.get(v,0)+1/(4+n)
        s=1/a if 1-a<=cap else cap/((1-cap)*(1-a))
        for v,h in mass.items():out[i,v]=h*s
    return out

def got(row,eos,orders,cap,batch):
    out={}
    for i,t,z in mod['batches'](row,eos,orders,cap,batch):
        key=list(zip(i,t));assert len(set(key))==len(key)<=batch
        for k,l in zip(key,z):out[k]=out.get(k,0)+math.exp(float(l))
    return out

orders=[(2,4,8),(1,2,4,8)];rows=0;worst=0
for n in range(8):
    for row in itertools.product((1,2,15),repeat=n):
        for ks in orders:
            want=oracle(row,15,ks,.8);ans=got(row,15,ks,.8,3);assert ans.keys()==want.keys() and all(math.isclose(ans[k],v,rel_tol=1e-6) for k,v in want.items())
        rows+=1
rng=np.random.default_rng(814);torch.manual_seed(410); row=[1,2,3,4,5,6,7,8]*9+[15,15]+[1,2,3,4,5,6]*9+[1,2,3,4,1,2,6,7]*5
for ks,cap in itertools.product(orders,(.8,1.)):
    ids=torch.tensor([row,row[::-1]]);z=torch.randn(2,len(row),16);out=mod['mix_'](z.clone(),ids,15,ks,cap,17); q=z.double().softmax(-1);support=torch.zeros_like(out,dtype=torch.bool)
    for b,seq in enumerate(ids.tolist()):
        odds=oracle(seq,15,ks,cap); prev=q[b].clone(); bonus=torch.zeros_like(prev)
        for (i,t),v in odds.items():bonus[i,t]=v;support[b,i,t]=True
        q[b]=(prev+bonus)/(1+bonus.sum(-1,keepdim=True))
    p=out.double().softmax(-1);worst=max(worst,(p-q).abs().max().item());torch.testing.assert_close(p,q,rtol=4e-6,atol=1e-6);assert torch.equal(out[~support],z[~support]);cut=65; alt=ids.clone();alt[:,cut:]=0
    for y,w in [(mod['mix_'](z.clone(),alt,15,ks,cap)[:,:cut],out[:,:cut]),(mod['mix_'](z[:,:cut].clone(),ids[:,:cut],15,ks,cap),out[:,:cut]),(mod['mix_'](z.flip(0),ids.flip(0),15,ks,cap),out.flip(0)),(mod['mix_'](z.clone(),ids,15,ks,cap,5),out)]:torch.testing.assert_close(y,w,rtol=0,atol=3e-6)
    for b in range(2):
        ends=np.r_[0,np.flatnonzero(ids[b].numpy()==15)+1,len(row)];
        for s,e in zip(ends,ends[1:]):torch.testing.assert_close(mod['mix_'](z[b:b+1,s:e].clone(),ids[b:b+1,s:e],15,ks,cap),out[b:b+1,s:e],atol=3e-6,rtol=0)
for b,n in [(0,0),(0,6),(3,0)]:
    z=torch.empty(b,n,16);assert torch.equal(z,mod['mix_'](z.clone(),torch.empty(b,n,dtype=torch.long),15))
print(rows,'exhaustive rows per order set; dense-oracle max probability error',format(worst,'.3g'),'; caps, overlap, EOS, future, prefix, row, empty axes and batch splitting passed.')
