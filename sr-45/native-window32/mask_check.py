"""Check window inclusivity numerically at every production cutoff with a direct uniform-attention oracle."""
import sys
from pathlib import Path
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'));import model as m

torch.set_num_threads(1)
for w in (2048,1536,768,512,256,0):
    n=(w or 2048)+8;q=torch.zeros(n,2,8,dtype=torch.bfloat16);k=torch.zeros(n,1,8,dtype=q.dtype);v=k.clone()
    # Large enough to stay observable at BF16 precision, even with a 2K support.
    v[3]=128;cu=torch.tensor([0,n],dtype=torch.int32)
    y=m._fa3_varlen_attn(q,k,v,cu,n,w);t=torch.arange(n);support=(t+1).clamp(max=w or n)
    expected=torch.where((t>=3)&(t-3<support),128./support,0.).to(y.dtype)
    torch.testing.assert_close(y,expected[:,None,None].expand_as(y),rtol=.005,atol=0.)
    if w: assert y[3+w-1].min()>0 and y[3+w].abs().max()==0
print('All five production local windows and global attention match single-source uniform oracle.')
