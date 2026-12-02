"""Tile only the vocabulary/output axis of the final head gradient multiply."""
import argparse
import copy
import inspect
import json
from pathlib import Path
import sys
import tempfile
import textwrap

import torch

PARENT=Path(__file__).resolve().parents[1]/'d-packed-mlp-abba'
sys.path.insert(0,str(PARENT))
import smoke_test
M=smoke_test.setup_model()
import train


def head(g,h,out,tile):
    if tile is None:
        out.copy_(g.T @ h)
    else:
        for j in range(0,g.shape[1],tile):
            out[j:j+tile].copy_(g[:,j:j+tile].T @ h)


def candidate(tile):
    src=textwrap.dedent(inspect.getsource(train.ChunkedCE.forward))
    old='gW_out.copy_(g.t() @ h)'
    assert src.count(old)==1
    ns={}
    exec(src.replace(old,'head(g,h,gW_out,tile)'),dict(vars(train),head=head,tile=tile),ns)
    class Tiled(train.ChunkedCE):
        forward=ns['forward']
    return Tiled


def exact(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.isfinite(a).all() and torch.equal(a,b)
        return 1
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return sum(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return sum(exact(x,y) for x,y in zip(a,b,strict=True))
    assert a==b
    return 0


def trajectory():
    torch.manual_seed(54)
    a=M.Inkling2Mini(M.CONFIG)
    a.init_weights(54)
    b=copy.deepcopy(a)
    opts=[train.MuonH(m) for m in (a,b)]
    ce=candidate(127)
    rows=[]
    for i in range(6):
        ids=torch.randint(0,M.CONFIG['vocab']-2,(32,))
        ids[7]=M.EOS_ID
        cu,_=M.doc_boundaries(ids[None])
        w=torch.ones(32); w[-1]=0
        losses=[]
        for m,fn in ((a,train.ChunkedCE),(b,ce)):
            h=m.hidden(ids,cu,32)
            gw=torch.full_like(m.lm_head.weight,float('nan'))
            loss=fn.apply(h,m.lm_head.weight,ids.roll(-1),w,17,gw)
            loss.backward(); m.lm_head.weight.grad=gw
            losses.append(loss.detach())
        exact(*losses)
        grads=exact([p.grad for p in a.parameters()],[p.grad for p in b.parameters()])
        exact(*(opt.step(.02,.008) for opt in opts))
        rows.append(dict(loss=losses[0].item(),gradients=grads,model=exact(a.state_dict(),b.state_dict()),
                         optimizer=exact(*(opt.state_dict() for opt in opts))))
        for m in (a,b): m.zero_grad(set_to_none=True)
    return rows


def profile_call(fn,path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
        fn()
    prof.export_chrome_trace(str(path))
    events=[e for e in json.loads(path.read_text())['traceEvents'] if e.get('name')=='[memory]' and e['args']['Device Type']==0]
    assert events
    live=peak=0
    for e in sorted(events,key=lambda e:e['ts']):
        live+=e['args']['Bytes']
        peak=max(peak,live)
        assert live>=0
    assert live==0
    return peak


def probe():
    torch.manual_seed(54)
    rows=[]
    with tempfile.TemporaryDirectory() as td:
        for n,v,d,tile in ((35,513,64,127),(257,4097,512,256),(65,128256,512,8192)):
            g=torch.randn(n,v,dtype=torch.bfloat16); h=torch.randn(n,d,dtype=torch.bfloat16)
            out=torch.empty(v,d); actual=[]
            for width in (None,tile):
                peak=profile_call(lambda:head(g,h,out,width),Path(td)/f'{n}-{width}.json')
                if width is None:
                    ref=out.to(torch.bfloat16)
                bad=(out!=ref).sum().item()
                assert torch.isfinite(out).all()
                actual.append(dict(tile=width,peak_bytes=peak,unequal=bad))
            rows.append(dict(N=n,V=v,D=d,arms=actual)); print(rows[-1],flush=True)
            del out,ref,g,h
    return rows


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('trajectory','probe')); p.add_argument('path',type=Path)
    args=p.parse_args()
    data=(trajectory if args.mode=='trajectory' else probe)()
    with args.path.open('x') as f: json.dump(data,f,indent=1)
    print('completed',args.mode,flush=True)
