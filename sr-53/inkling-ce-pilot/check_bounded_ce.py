"""Check K-tile retention against parent; time separately from tensor hooks."""
import statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from bounded_ce import bounded_ce

torch.set_num_threads(1);torch.manual_seed(5317);n,v,d=2047,2048,32
h=torch.randn(n,d).bfloat16().requires_grad_();W=torch.randn(v,d).requires_grad_();y=torch.randint(v,(n,))
base=None;times={k:[] for k in (0,1,4,8)}
for k in times:
    saved={}
    def pack(t):
        if t.dtype==torch.bfloat16 and t.ndim==2 and t.shape[1]==v and t.shape[0] in (255,256):
            s=t.untyped_storage();saved[s.data_ptr()]=s.nbytes()
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):l=bounded_ce(h,W,y,k)
    out=(l.detach(),*torch.autograd.grad(l,(h,W)))
    if base is None:base=out
    else:assert all(torch.equal(a,b) for a,b in zip(base,out))
    assert len(saved)==k and sum(saved.values())==min(n,k*256)*v*2;print(k,sum(saved.values()))
for k in [0,1,4,8,8,4,1,0]*3:
    start=time.perf_counter();l=bounded_ce(h,W,y,k);torch.autograd.grad(l,(h,W));times[k].append(time.perf_counter()-start)
print('median loss+backward s', {k:statistics.median(dt) for k,dt in times.items()})
