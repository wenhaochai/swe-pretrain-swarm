"""Cross dot reduction and scale placement, anchored to actual centered kernel scores."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_row_chunks import ar,stock,torch,enable_interpreter_rne,errors,ExitStack,patch,rms_norm_f32,Chunked
import triton.runtime.interpreter as it


def capture(fn):
    orig=it.InterpreterBuilder.create_exp; events=[]
    def tap(builder,arg):
        out=orig(builder,arg); events.append((arg.data.copy(),out.data.copy())); return out
    with patch.object(it.InterpreterBuilder,'create_exp',tap): value=fn()
    return value,events


def scores(p,bs,q,r,chunk,late):
    def dot(x,y):
        z=x*y
        if not chunk: return z.sum(axis=1)
        acc=np.zeros(z.shape[0],np.float32)
        for i in range(0,z.shape[1],64): acc+=z[:,i:i+64].sum(axis=1)
        return acc
    scale=np.float32(p.shape[1]**-.5)
    if late: cols=[dot(b,q)*scale for b in bs]+[dot(p,q)*r*scale]
    else: cols=[dot(b,q*scale) for b in bs]+[dot(p*r[:,None],q*scale)]
    sc=np.stack(cols,axis=1); return sc-sc.max(axis=1,keepdims=True)


def probe(depth,query_scale,anchor):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; q=normal((d,))*query_scale; w=torch.ones(d); k=depth+1
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        raw,st=capture(lambda:stock._BlockAttnRes.apply(q,p,1e-6,*bs)); sr,sp=raw.grad_fn.saved_tensors[2:4]; sy=raw[0].detach()
        stack.enter_context(patch.object(ar,'_ar1_fwd_kernel',Chunked()))
        y,at=capture(lambda:ar._BlockAttnRes1Fn.apply(p,q,None,1e-6,torch.float32,*bs)); r,pr=y.grad_fn.saved_tensors[3:5]; y=y.detach()
    assert torch.equal(sr,r); width=sp.shape[1]; sp=sp[:,:k]
    def unpack(events,j,stock_order):
        a=[v[j] for v in events]
        if stock_order: return np.concatenate(a)[:n,:k]
        return np.roll(np.asarray(a).reshape(n,k),-1,axis=1)
    def cast(x): return rms_norm_f32(x,w,1e-6).bfloat16()
    ps=p.detach().float(); hs=[b.detach().float() for b in bs]; results={}
    for label,chunk,late in [('wide-early',False,False),('chunk-early',True,False),('wide-late',False,True),('chunk-late',True,True)]:
        sc=scores(ps.numpy(),[b.numpy() for b in hs],q.numpy(),r.numpy(),chunk,late); e=np.exp(sc)
        prb=torch.from_numpy(e/np.pad(e,((0,0),(0,width-k))).sum(axis=1,keepdims=True)); out=ps*r[:,None]*prb[:,-1:]
        for j,b in enumerate(hs): out+=b*prb[:,j:j+1]
        if chunk==late:
            events=st if late else at
            assert np.array_equal(sc,unpack(events,0,late)) and np.array_equal(e,unpack(events,1,late))
            assert torch.equal(prb,sp if late else pr) and torch.equal(out,sy if late else y)
        results[label]=dict(centered=errors(torch.from_numpy(unpack(st,0,True).copy()),torch.from_numpy(sc)),prob=errors(sp,prb),out=errors(sy,out),bf16=errors(cast(sy),cast(out)))
    assert all(results['wide-early'][v]==anchor[v] for v in ('prob','out','bf16'))
    return dict(depth=depth,scale=query_scale,n=n,d=d,arms=results)


if __name__=='__main__':
    rows=json.loads(Path(__file__).with_name('one_row_chunks_results.json').read_text())['cases']; torch.set_num_threads(1)
    for r in rows:
        if r['chunked']['prob']['changed']: print(json.dumps(probe(r['depth'],r['scale'],r['chunked'])),flush=True)
