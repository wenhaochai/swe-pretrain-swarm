"""Research only: dense segment bounds from scoring IDs, without compact offsets."""
import torch


def dense_meta(ids, eos, n_floor, alpha):
    b,t=ids.shape
    n=b*t
    idx=torch.arange(n,device=ids.device,dtype=torch.int32)
    if n:
        starts=torch.empty((b,t),device=ids.device,dtype=torch.bool)
        starts[:,0]=True
        starts[:,1:]=ids[:,:-1]==eos
        starts=starts.reshape(-1)
        left=torch.cummax(torch.where(starts,idx,0),0).values
        # The boundary *after* the current token, not the next inclusive start.
        ends=torch.empty_like(starts)
        ends[:-1]=starts[1:]
        ends[-1]=True
        right=torch.cummin(torch.where(ends,idx+1,n).flip((0,)),0).values.flip((0,))
    else:
        left=right=idx
    pos=idx-left
    scale=1.0+alpha*torch.log(((pos+1).float()/float(n_floor)).clamp(min=1.0))
    return (left,right,scale,*((left[k:]==left[:-k]).float().unsqueeze(-1) for k in (1,2,3)))
