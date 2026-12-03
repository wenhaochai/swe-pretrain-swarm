"""Cross feature and depth reductions in single-query history VJPs; verify both endpoints."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_padded_vjp import ar,stock,torch,enable_interpreter_rne,errors,ExitStack,patch,OrderedDot


def gradients(dm,states,q,pr,chunk,padded):
    n,d=dm.shape; k=len(states); gs=[]
    for x in states:
        z=dm*x
        if chunk:
            g=np.zeros(n,np.float32)
            for i in range(0,d,64): g+=z[:,i:i+64].sum(axis=1)
        else: g=z.sum(axis=1)
        gs.append(g)
    g=np.stack(gs,axis=1); terms=pr*g
    if padded:
        w=max(2,1<<(k-1).bit_length()); bar=np.pad(terms,((0,0),(0,w-k))).sum(axis=1)
    else:
        bar=terms[:,-1].copy()
        for j in range(k-1): bar+=terms[:,j]
    dl=pr*(g-bar[:,None]); qs=q*np.float32(d**-.5)
    return [torch.from_numpy(pr[:,j,None]*dm+dl[:,j,None]*qs).bfloat16() for j in range(k-1)]


def probe(depth,scale,anchor):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=(normal((d,))*scale).requires_grad_(); dy=normal((n,d))
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); sr,sp=raw.grad_fn.saved_tensors[2:4]; ref=torch.autograd.grad(raw[0],bs,dy)
        stack.enter_context(patch.object(ar,'_ar1_fwd_kernel',OrderedDot())); y=ar._BlockAttnRes1Fn.apply(p,q,None,1e-6,torch.float32,*bs); r,pr=y.grad_fn.saved_tensors[3:5]; alt=torch.autograd.grad(y,bs,dy)
    assert torch.equal(raw[0],y) and torch.equal(sr,r) and torch.equal(sp[:,:depth+1],pr)
    states=[x.detach().float().numpy() for x in bs]+[(p.detach().float()*r[:,None]).numpy()]; arms={}
    for name,chunk,pad in [('wide-first',False,False),('chunk-first',True,False),('wide-padded',False,True),('chunk-padded',True,True)]:
        grads=gradients(dy.numpy(),states,q.detach().numpy(),pr.numpy(),chunk,pad)
        if chunk==pad: assert all(torch.equal(a,b) for a,b in zip(grads,ref if chunk else alt,strict=True))
        arms[name]=[errors(a,b) for a,b in zip(ref,grads,strict=True)]
    assert arms['wide-first']==[anchor[f'history{i}'] for i in range(depth)]
    print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,arms=arms)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for r in json.loads(Path(__file__).with_name('one_ordered_dot_results.json').read_text())['cases']:
        probe(r['depth'],r['scale'],r['ordered'])
