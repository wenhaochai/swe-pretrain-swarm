"""Cross the partial RMS correction before/after adding three FP32 lane contributions."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_ordered_probe import stock,torch,errors,enable_interpreter_rne,ExitStack


def probe(depth):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(s): return torch.randn(s,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=normal((3,1,d)).requires_grad_(); dys=[normal((n,d)) for _ in range(3)]
    with ExitStack() as stack:
        enable_interpreter_rne(stack); raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); r,pr=raw.grad_fn.saved_tensors[2:4]
        refs=torch.autograd.grad(raw.unbind(0),(p,*bs),dys)
    def arr(x): return x.detach().float().numpy()
    def dot(x,y):
        acc=np.zeros(n,np.float32); z=x*y
        for i in range(0,d,64): acc+=z[:,i:i+64].sum(axis=1)
        return acc
    def add(xs): return (xs[0]+xs[1])+xs[2]
    def bf(x): return torch.from_numpy(x).bfloat16()
    r=arr(r)[:,None]; pr=arr(pr); vp=arr(p)*r; states=[arr(x) for x in bs]+[vp]; kp=1<<depth.bit_length(); scale=np.float32(d**-.5); width=pr.shape[1]
    def packed(x,i): return np.pad(x,((0,0),(i*kp,width-i*kp-x.shape[1])))
    dx=[]; corrections=[]; sparse=np.zeros_like(pr); hist=[[] for _ in bs]
    for i in range(3):
        qi=arr(q[i]); dy=arr(dys[i]); probs=pr[:,i*kp:i*kp+depth+1]
        g=np.stack([dot(dy,x) for x in states],axis=1); dl=probs*(g-packed(probs*g,i).sum(axis=1)[:,None]); qs=qi*scale
        term=probs[:,-1]*g[:,-1]+dl[:,-1]*dot(vp,qi)*scale
        sparse[:,i*kp+depth]=term; corrections.append(term[:,None]/d)
        v=[probs[:,j,None]*dy+dl[:,j,None]*qs for j in range(depth+1)]; dx.append(v[-1]);
        for j in range(depth): hist[j].append(v[j])
    shared=r*(add(dx)-vp*(sparse.sum(axis=1)[:,None]/d)); separate=add([r*(v-vp*c) for v,c in zip(dx,corrections,strict=True)])
    # Validate the shared stock reconstruction before interpreting the separate-correction counterfactual.
    assert torch.equal(bf(shared),refs[0]); assert all(torch.equal(bf(add(xs)),ref) for xs,ref in zip(hist,refs[1:],strict=True))
    return dict(depth=depth,n=n,d=d,scale=1.,partial_after_cast=errors(refs[0],bf(separate)),partial_before_cast=errors(torch.from_numpy(shared),torch.from_numpy(separate)),history_control_elements=sum(ref.numel() for ref in refs[1:]))


if __name__=='__main__':
    torch.set_num_threads(1)
    for k in (2,4): print(json.dumps(probe(k)),flush=True)
