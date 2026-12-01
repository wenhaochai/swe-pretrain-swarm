"""Dense-mask, per-key-tile oracle for the low-precision Triton interpreter screen."""
import torch


def oracle(q,k,v,r,s,ds,w):
    n,h,d=q.shape;rel=r.shape[-1];idx=torch.arange(n);group=h//k.shape[1]
    k=k.float().repeat_interleave(group,dim=1);v=v.float().repeat_interleave(group,dim=1)
    q32=q.float();rh=r.permute(1,0,2)
    m=s.T.contiguous();den=torch.ones_like(m);acc=q.new_zeros(h,n,d,dtype=torch.float32)
    for j in range(0,n,64):
        sl=slice(j,j+64);dist=idx[:,None]-idx[sl];valid=(dist>=0)&(idx[sl]>=ds[:,None]);bias_ix=dist.clamp(0,rel-1).expand(h,-1,-1)
        if w:valid&=dist<w
        score=torch.einsum('qhd,khd->hqk',q32,k[sl])*d**-.5
        score+=rh.gather(2,bias_ix).float().masked_fill((dist<0)|(dist>=rel),0)
        score.masked_fill_(~valid,-torch.inf);new_m=torch.maximum(m,score.amax(-1));a=(m-new_m).exp();p=(score-new_m[:,:,None]).exp()
        den=den*a+p.sum(-1);acc=acc*a[:,:,None]+torch.einsum('hqk,khd->hqd',p.to(q.dtype).float(),v[sl]);m=new_m
    return (acc/den[:,:,None]).transpose(0,1).to(q.dtype),(m+den.log()).T
