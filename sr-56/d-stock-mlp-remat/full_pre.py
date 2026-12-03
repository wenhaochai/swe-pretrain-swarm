"""Full-attention preprojection, distinct Q/K/V and dynamic K/V short convs.
Test separately from the sliding site; same partition accounting for five outputs.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from slide_pre import run,model,torch,config,FakeTensorMode


def sample(n,d,h,kv,dr,fake):
    hd=d//h; k=kv*hd
    shapes=[(n,d)]*3+[(d,d),(d,),(k,d),(4,1,k),(4*kv,d),(k,d),(4,1,k),(4*kv,d),(h,d),(h*dr,d),(h*dr,)]
    xs=[]
    for j,s in enumerate(shapes):
        dt=torch.bfloat16 if j<3 else torch.float32
        t=torch.empty(s,dtype=dt) if fake else torch.randn(s,dtype=dt)*(d**-.5 if j>=3 and len(s)==2 else 1.)
        xs.append(t.requires_grad_())
    pos=torch.arange(n); seg=pos//7; log_scale=1.+.1*torch.log1p((pos%7).float())
    meta=[log_scale]+[(seg[i:]==seg[:-i]).float()[:,None] for i in (1,2,3)]
    def fn(*args): return model._full_attn_pre(*args,h,kv,hd,dr,2*hd**.5,2*dr**.5,1e-6)
    return fn,xs,meta


if __name__=='__main__':
    torch.set_num_threads(1); torch.manual_seed(5657); case=sample(39,64,4,2,8,False); ref=None
    for b in (1.,.875,.75,.625):
        with config.patch(activation_memory_budget=b):
            vals,_=run(case)
            if ref is None: ref=vals
            assert len(vals)==19 and all(torch.isfinite(x).all() and torch.equal(x,r) for x,r in zip(vals,ref,strict=True))
            for n in (32768,65536):
                with FakeTensorMode(): _,s=run(sample(n,1024,16,4,16,True),detail=True)
                print(json.dumps(dict(n=n,budget=b,real_outputs=5,real_vjps=14,**s)),flush=True)
