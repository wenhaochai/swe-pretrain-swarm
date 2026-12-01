"""FP32 Triton interpreter checks; pass pinned parent source and an empty temp dir."""
import builtins
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
import triton.runtime.interpreter as ti


class InterpreterInt(builtins.int):
    def __new__(cls,x=0,*args):
        if isinstance(x,np.ndarray): x=x.reshape(-1)[0]
        return builtins.int(x,*args)


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod; spec.loader.exec_module(mod); return mod


def original(g,o,s,l):
    delta=(g.float()*o.float()).sum(-1).contiguous()
    return delta,-torch.exp(s-l)*delta


def err(x,y):
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    return (x-y).abs().max().item()/max(x.abs().max().item(),1e-12)


def run(seed,ref,alt,prelude):
    g=torch.Generator().manual_seed(seed)
    def rand(*shape): return torch.randn(*shape,generator=g)
    helpers=[]
    for d in (16,47,64,128):
        for rounded in (False,True):
            x,y=rand(37,3,d),rand(37,3,d)
            if rounded: x,y=x.bfloat16().float(),y.bfloat16().float()
            s=rand(37,3); l=s+rand(37,3).abs(); times=[]
            for i in range(7):
                pair=[None,None]; outs=[None,None]
                for k in ((0,1) if i%2==0 else (1,0)):
                    t=perf_counter();outs[k]=(original,prelude)[k](x,y,s,l);pair[k]=perf_counter()-t
                if i: times.append(pair)
            errors=[err(a,b) for a,b in zip(*outs)]
            assert max(errors)<3e-6,errors
            helpers.append(dict(d=d,rounded=rounded,errors=errors,seconds=times,ratio=median(a/b for a,b in times)))
    n=79
    base=[rand(*s)*.2 for s in [(n,2,16),(n,1,16),(n,1,16),(n,2,16),(32,16),(n,2)]]
    ws=[[x.clone().requires_grad_() for x in base] for _ in range(2)]
    opts=[torch.optim.AdamW(w,lr=.003) for w in ws]; replay=[]
    for i in range(8):
        cu=torch.tensor([0,2,63,65,n] if i%4<2 else [0,n],dtype=torch.int32)
        seg=torch.searchsorted(cu[1:],torch.arange(n),right=True); ds,de=cu[seg],cu[seg+1]
        target=rand(n,2,16); times=[None,None]; ys=[None,None]; losses=[None,None]
        for k in ((0,1) if (seed+i)%2==0 else (1,0)):
            opts[k].zero_grad(set_to_none=True); t=perf_counter()
            y=(ref,alt)[k].inkling_attn_fused(*ws[k],ds,de,bool(i%2),37,32)
            loss=(y-target).square().mean();loss.backward();opts[k].step();times[k]=perf_counter()-t
            ys[k]=y.detach();losses[k]=loss.item()
        replay.append(dict(loss=losses,forward=err(*ys),grads=[err(a.grad,b.grad) for a,b in zip(*ws)],
                           weights=[err(a,b) for a,b in zip(*ws)],seconds=times))
    return dict(helpers=helpers,replay=replay,ratio=median(r['seconds'][0]/r['seconds'][1] for r in replay[1:]))


if __name__=='__main__':
    ti.int=InterpreterInt;torch.set_num_threads(1); src=Path(sys.argv[1]); tmp=Path(sys.argv[2]); assert not list(tmp.iterdir())
    assert hashlib.sha256(src.read_bytes()).hexdigest()=='129f7be39afcfdc919706800a0c8528588f3b487e29819e3a5d8fda4e448cbf7'
    helper=load('sink_prelude',Path(__file__).with_name('sink_prelude.py')); ref=load('ref_attention',src)
    old='delta = (do.float() * out.float()).sum(-1).contiguous()\n        dsinks = -torch.exp(sinks_f - lse) * delta'
    text=src.read_text();assert text.count(old)==1
    path=tmp/'candidate.py';path.write_text('from sink_prelude import prelude\n'+text.replace(old,'delta, dsinks = prelude(do, out, sinks_f, lse)'))
    alt=load('candidate_attention',path)
    print(json.dumps({s:run(s,ref,alt,helper.prelude) for s in (56,57)},indent=2))
