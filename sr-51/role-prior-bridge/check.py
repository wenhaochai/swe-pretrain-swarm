"""Check the histogram against an explicit per-target loop using the actual packer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(sys.argv[1]).resolve()));import train as T, role_prior as R
import numpy as np
import torch
v=16;bos=14;eos=15
x=np.array([2,3,4,15,5,6,2,7,8,9,2,1,3,4,2]);r=np.arange(len(x),dtype=np.uint8)%9
bins=[[(0,0,8,2)],[(1,8,15,1)]];counts=R.packed_counts(bins,12,x,r,bos,eos,v,31,torch.device('cpu'),0,1,T.assemble_and_tag_bin_fast,T.build_dense_targets)
phi=torch.tensor([3,-1,2,7,7,8,99,-1,0,1,-1,-1,-1,-1,-1,-1]);roles=torch.tensor([True,False,True,True,False,False,True,True,True]);p=torch.arange(1,v+1).float();p/=p.sum();cache=p.log();saved=cache.clone()
for weights,beta in [(torch.linspace(.05,1.3,9),.1),(torch.arange(9).float()/10,0.)]:
    ref=torch.zeros(v,dtype=torch.float64)
    for d,lo,hi,skip in [b[0] for b in bins]:
        for j in range(lo+max(1,skip),hi):
            if eos in (x[j-1],x[j]):continue
            y=x[j];cat=r[j];w=float(weights[cat]);c=int(phi[y]);f=beta if roles[cat] and 0<=c<v and c!=y else 0.
            ref[y]+=(1-f)*w
            if f:ref[c]+=f*w
    got=R.project(counts,weights,roles,phi,beta,cache);torch.testing.assert_close(got.double().exp(),(ref+v*p)/(ref.sum()+v),rtol=2e-6,atol=1e-9);assert torch.equal(cache,saved) and got.data_ptr()!=cache.data_ptr()
print('packed boundaries, role weights, alternate labels, normalization and scoring-prior isolation passed')
