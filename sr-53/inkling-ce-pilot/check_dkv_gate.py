"""FP16 interpreter harness; its warp knob does not emulate native warp scheduling."""
import os,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from dkv_gpu_gate import case,prepare,M
assert os.environ.get('TRITON_INTERPRET')=='1'
def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))
for fn in (M._inkling_attn_fwd_kernel,M._inkling_attn_bwd_dkv_kernel):fn.fn.__globals__['range']=scalar_range
torch.set_num_threads(1);args=tuple(x.half() if x.dtype==torch.bfloat16 else x for x in case(1,131));q,k,v,r,s,ds=args
for w in (0,65):
    launch,_,do=prepare(args,w,'cpu');pairs=[tuple(torch.full_like(k,float('nan')) for _ in range(2)) for _ in range(2)]
    for warps,pair in zip((4,8),pairs):launch(*pair,warps)
    assert all(torch.isfinite(a).all() and torch.equal(a,b) for a,b in zip(*pairs))
    kf=k.float().requires_grad_();vf=v.float().requires_grad_();idx=torch.arange(len(q));dist=idx[:,None]-idx
    valid=(ds[:,None]==ds)&(dist>=0)
    if w:valid&=dist<w
    scores=torch.einsum('qhd,khd->hqk',q.float(),kf.repeat_interleave(3,1))*64**-.5
    scores+=r.permute(1,0,2).float().gather(2,dist.clamp(0,1023).expand(6,-1,-1)).masked_fill(dist>=1024,0)
    probs=torch.cat([scores.masked_fill(~valid,-torch.inf),s.T[:,:,None]],dim=2).softmax(2)[:,:,:-1]
    out=torch.einsum('hqk,khd->qhd',probs,vf.repeat_interleave(3,1));ref=torch.autograd.grad(out,(kf,vf),do.float());err=[(a.float()-b).abs().max().item() for a,b in zip(pairs[0],ref)]
    print('window',w,'dK/dV max abs',err,flush=True);assert max(err)<=0.006
