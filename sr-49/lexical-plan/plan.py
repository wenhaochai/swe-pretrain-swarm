"""One prefix-conditioned lexical plan per causal tool call."""
import torch
import torch.nn.functional as F


def locations(ids,keep,enter,leave,eot):
    idx=torch.arange(len(ids),device=ids.device)
    start=torch.where(ids==enter,idx,-1).cummax(0).values
    end=torch.where((ids==leave)|(ids==eot)|~keep,idx,-1).cummax(0).values
    live=(start>=0)&(start>=end)&(ids!=leave)&(ids!=eot)
    return start.clamp_min(0),live


def update(module,h,ids,keep,cfg):
    start,live=locations(ids,keep,cfg['enter_id'],cfg['leave_id'],cfg['eot_id'])
    which=(ids==cfg['enter_id']).nonzero().flatten()
    # Use fixed 32-row GEMM tiles, including on the last block. With no anchors
    # leave one dummy tile; this also gives identical DDP gradients topology.
    n=which.numel(); padded=F.pad(which,(0,(-n)%32 if n else 32),value=0)
    dt=h.dtype
    def project(x):
        z=F.linear(x,module.down.weight.to(dt),None)
        return F.linear(F.silu(z),module.up.weight.to(dt),None)
    compressed=project(h[padded]); bank=h.new_zeros((n+1,h.shape[-1])); bank[1:]=compressed[:n]
    number=(ids==cfg['enter_id']).long().cumsum(0)*live.long()
    z=bank[number]; gain=(h[:,0].float()*module.affine[0]+module.affine[1]).sigmoid().to(dt)
    return h + gain[:,None]*z, z, live


class Plan(torch.nn.Module):
    def __init__(self,d):
        super().__init__(); self.down=torch.nn.Linear(d,128,bias=False); self.up=torch.nn.Linear(128,d,bias=False)
        self.affine=torch.nn.Parameter(torch.tensor([0.,-2.]))


def supervision(z,live,cat,tgt,valid,head,lexical):
    # Sample without replacement among valid future target slots. Selection enters
    # only the auxiliary loss; never enters a hidden activation or evaluation.
    w=((cat==6)|(cat==7))&valid&live&lexical[tgt]
    # Fixed-shape randomized sample; no divide by zero for an empty window.
    rank=torch.rand(len(tgt),device=tgt.device)+w.float()
    q=rank.topk(min(512,len(tgt)),sorted=False).indices
    lm=F.linear(z[q],head.detach()).float()
    loss=F.cross_entropy(lm,tgt[q],reduction='none')
    wf=w[q].float(); return (wf*loss).sum()/wf.sum().clamp_min(1.)
