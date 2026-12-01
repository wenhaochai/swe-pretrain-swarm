"""Compare unique saved BF16 storages, excluding transient allocations and inputs."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tail_checkpoint_ce import tail_checkpoint_ce
from deterministic_ce import checkpoint_ce

torch.set_num_threads(1);torch.manual_seed(5315);n,v,d=2047,2048,32
h=torch.randn(n,d).bfloat16().requires_grad_();W=torch.randn(v,d).requires_grad_();y=torch.randint(v,(n,))
loss=checkpoint_ce(h,W,y,preserve_rng_state=True);base=(loss.detach(),*torch.autograd.grad(loss,(h,W)))
for share in (False,True):
    saved={'head':{},'logits':{}}
    def pack(t):
        if t.dtype==torch.bfloat16 and t.ndim==2:
            key='head' if tuple(t.shape)==(d,v) else 'logits' if t.shape[1]==v else None
            if key:
                s=t.untyped_storage();saved[key][s.data_ptr()]=s.nbytes()
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):loss=tail_checkpoint_ce(h,W,y,share_cast=share)
    assert all(torch.equal(a,b) for a,b in zip(base,(loss,*torch.autograd.grad(loss,(h,W)))))
    sizes={k:(len(s),sum(s.values())) for k,s in saved.items()};print(share,sizes)
    assert sizes=={'head':(1 if share else 8,(1 if share else 8)*v*d*2),'logits':(8,n*v*2)}
