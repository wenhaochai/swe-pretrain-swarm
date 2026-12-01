"""Synthetic-only parity checks for the sparse production candidate."""
import importlib.util
import sys
import numpy as np
import torch
sp=importlib.util.spec_from_file_location('count_init',sys.argv[1]); ci=importlib.util.module_from_spec(sp); sp.loader.exec_module(ci)
torch.set_num_threads(1)
# Start/end and all pairs of the middle held-out document must be absent.
t=np.array([1,2,3,8,9,7,4,5,6,0,2,4]); offs=np.array([[0,3],[3,6],[6,12]])
a=ci.sample_pairs(t,offs,{1},12,34,200); expected=np.array([14,27,53,66,72,2,28]); np.testing.assert_array_equal(a,expected)
for n in (1,4,6):
    sub=ci.sample_pairs(t,offs,{1},12,34,n,window=4); assert len(sub)==n and set(sub)<=set(expected); np.testing.assert_equal(sub,ci.sample_pairs(t,offs,{1},12,34,n,window=4))
assert not ci.sample_pairs(t,offs,{0,1,2},12,34,200).size
r=np.random.default_rng(34); n=700; V=96; rank=12; x=r.integers(1,V,n); y=(x+r.choice([1,2,3,15],n))%V; y[y==0]=1
pairs=x*V+y; f=ci.factors(pairs,V,rank,33); di,do,al,ar=f; assert not al[0] and not ar[0]
c=np.bincount(pairs,minlength=V**2).reshape(V,V); i,j=c.nonzero(); g=c[i,j]; p=np.zeros_like(c,dtype=float); p[i,j]=(g/(4+g))*np.maximum(0,np.log(g*float(len(pairs))/(c.sum(1)[i]*c.sum(0)[j]))); p=torch.from_numpy(p).float(); best=torch.linalg.svdvals(p)[rank:].norm(); residual=(p-di@do.T).norm(); assert residual<=1.01*best,(residual,best)
e,o=torch.randn(V,32),torch.randn(V,32); e0,o0=e.clone(),o.clone(); ci.install(e,o,f,special_ids=[4,6]);
for z,ref in ((e,e0),(o,o0)):
    torch.testing.assert_close(z.norm(dim=1),ref.norm(dim=1)); assert torch.equal(z[:,rank:],ref[:,rank:]); assert torch.equal(z[[0,4,6]],ref[[0,4,6]])
assert ci.factors(np.zeros(10,dtype=int),1,1,1) is None
print('pass: finite pooled pairs, excluded document edges, deterministic sampled/full paths, low-rank optimal residual ratio',float(residual/best),'and row norm preservation')
