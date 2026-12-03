"""Reconstruct actual query gradients, then cross state/row nesting and tile accumulation."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_history_bwd import ar,stock,torch,enable_interpreter_rne,errors,ExitStack,patch,OrderedDot
from one_history_kernel import _ar1_history_bwd


def query_arms(dm,states,pr):
    n,d=dm.shape; k=len(states); width=max(2,1<<(k-1).bit_length()); scale=np.float32(d**-.5)
    gs=[]
    for x in states:
        z=dm*x; acc=np.zeros(n,np.float32)
        for i in range(0,d,64): acc+=z[:,i:i+64].sum(axis=1)
        gs.append(acc)
    g=np.stack(gs,axis=1); bar=np.pad(pr*g,((0,0),(0,width-k))).sum(axis=1)
    ds=pr*(g-bar[:,None]); terms=[ds[:,i,None]*states[i] for i in [-1,*range(k-1)]]
    return reduce_terms(terms,scale)


def reduce_terms(terms,scale):
    n,d=terms[0].shape
    def sequential(xs):
        acc=xs[0].copy()
        for x in xs[1:]: acc+=x
        return acc
    def tiles(x): return np.pad(x,((0,(-n)%8),(0,0))).reshape(-1,8,d).sum(axis=1)
    perrow=sequential(terms)
    out={'flat':torch.from_numpy(perrow*scale).sum(0)}
    for name,t in [('states-before-rows',tiles(perrow)),('rows-before-states',sequential([tiles(x) for x in terms]))]:
        out[name+'-flat']=torch.from_numpy(t).sum(0)*scale
        groups=np.stack([sequential(t[i:i+16]) for i in range(0,len(t),16)])
        out[name+'-grouped']=torch.from_numpy(groups).sum(0)*scale
    return out


def probe(depth,scale,anchor):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=(normal((d,))*scale).requires_grad_(); dy=normal((n,d))
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); sr,sp=raw.grad_fn.saved_tensors[2:4]; ref,=torch.autograd.grad(raw[0],q,dy)
        stack.enter_context(patch.object(ar,'_ar1_fwd_kernel',OrderedDot())); stack.enter_context(patch.object(ar,'_ar1_bwd_kernel',_ar1_history_bwd))
        y=ar._BlockAttnRes1Fn.apply(p,q,None,1e-6,torch.float32,*bs); r,pr=y.grad_fn.saved_tensors[3:5]; alt,=torch.autograd.grad(y,q,dy)
    assert torch.equal(raw[0],y) and torch.equal(sr,r) and torch.equal(sp[:,:depth+1],pr)
    states=[b.detach().float().numpy() for b in bs]+[(p.detach().float()*r[:,None]).numpy()]
    arms=query_arms(dy.numpy(),states,pr.numpy()); assert torch.equal(arms['flat'],alt) and torch.equal(arms['rows-before-states-grouped'],ref)
    stats={k:errors(ref,v) for k,v in arms.items()}; assert stats['flat']==anchor['query']
    print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,arms=stats)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for r in json.loads(Path(__file__).with_name('one_history_actual_results.json').read_text())['cases']:
        probe(r['depth'],r['scale'],r['ordered'])
