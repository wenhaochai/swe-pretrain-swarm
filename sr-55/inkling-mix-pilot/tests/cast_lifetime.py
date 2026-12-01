"""Track only BF16 output-head value lifetime across checkpointed CE, on CPU."""
import json,sys,weakref
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent));from cast_edge import CastEdge

torch.set_num_threads(1);torch.manual_seed(55);n,d,v=513,64,32768
a=torch.randn(n,d).bfloat16();b=torch.randn(v,d)/d**.5;y=torch.randint(v,(n,))
def run(edge):
    h=a.clone().requires_grad_();w=b.clone().requires_grad_();refs=[]
    def cast(x):
        q=x.bfloat16();refs.append(weakref.ref(q));return q
    def live():
        stores={}
        for r in refs:
            t=r()
            if t is not None:
                s=t.untyped_storage();stores[s.data_ptr()]=s.nbytes()
        return sum(stores.values())
    shared=cast(w.detach()) if edge else None
    def ce(x,target):
        q=CastEdge.apply(w,shared) if edge else cast(w)
        return F.cross_entropy(F.linear(x,q).float(),target,reduction='sum')
    loss=sum(checkpoint(ce,h[i:i+256],y[i:i+256],use_reentrant=False) for i in range(0,n,256))/n
    return loss,h,w,refs,live
rows=[];base=None
for edge in (False,True):
    loss,h,w,refs,live=run(edge);pre=live();calls=len(refs);loss.backward();post=live()
    assert (pre,calls,len(refs))==((2*d*v,1,1) if edge else (0,3,6)) and post==0
    if base is None:base=(loss.item(),h.grad.clone(),w.grad.clone())
    else:assert loss.item()==base[0] and torch.equal(h.grad,base[1]) and torch.equal(w.grad,base[2])
    rows.append(dict(edge=edge,pre_backward_live_cast_bytes=pre,total_casts=len(refs),forward_casts=calls,post_backward_live_cast_bytes=post))
print(json.dumps(rows))
