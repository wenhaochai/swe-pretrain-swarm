"""Order-balanced, single-H100 comparison of stock, row, history, and both. No train dispatch."""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from compose import modules as combined,row_modules,guarded,load
from bench_native import measure,warm,samples

arms=('stock','row','history','both')
orders=[tuple(arms[(x+i)%4] for x in (0,1,3,2)) for i in range(4)]


def getmods(tmp):
    stock,row=row_modules(tmp);_,history=guarded(tmp);_,both=combined(tmp)
    return dict(zip(arms,(stock,row,history,both),strict=True))


def hashes(mods):return {a:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for a,m in mods.items()}


def fixture(mods,n,d,pdt,device):
    import torch
    gen=torch.Generator(device=device).manual_seed(5670)
    def rand(shape,dtype):return torch.randn(shape,device=device,generator=gen).to(dtype).requires_grad_()
    p=rand((n,d),getattr(torch,pdt));q=rand((d,),torch.float32);bs=[rand((n,d),torch.bfloat16) for _ in range(6)];dy=rand((1,n,d),torch.float32).detach()
    fns={};base=None
    for arm,m in mods.items():
        assert m.BWD_TILES==16
        y=m._BlockAttnRes.apply(q,p,1e-6,*bs)
        with torch.inference_mode():assert torch.equal(y,m._BlockAttnRes.apply(q,p,1e-6,*bs))
        def backward(y=y):return torch.autograd.grad(y,(q,p,*bs),dy,retain_graph=True)
        fns[arm]=backward; vals=(y.detach(),*backward())
        if base is None:
            assert all(torch.isfinite(x).all() for x in vals);base=vals
        else:assert all(torch.equal(x,z) for x,z in zip(base,vals,strict=True))
    return fns,sum(t.numel() for t in base)


def audit(report,expected):
    assert report['kind']=='h100-factorial-v1' and report['sources']==expected and len(set(expected.values()))==4
    assert 'H100' in report['device'] and report['capability']==[9,0]
    assert [report[k] for k in ('n','d','tiles','warm','samples')]==[32768,1024,16,warm,samples]
    assert [r['partial'] for r in report['rows']]==['bfloat16','float32']
    pairs={}
    for r in report['rows']:
        assert r['exact_elements']==8*32768*1024+1024
        ratios=[]
        for order,seq in zip(orders,r['sequences'],strict=True):
            assert [b['arm'] for b in seq]==list(order);med={}
            for b in seq:
                v=b['ms'];assert len(v)==samples and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in v);med[b['arm']]=statistics.median(v)
            ratios.append(dict(row_over_both=med['row']/med['both'],stock_over_history=med['stock']/med['history'],stock_over_both=med['stock']/med['both']))
        pairs[r['partial']]=ratios
    return pairs


def run(cmd,tmp,extra):
    import torch
    native=cmd=='native';mods=getmods(tmp);h=hashes(mods)
    if cmd=='audit':return audit(json.loads(Path(extra).read_text()),h)
    n,d=(32768,1024) if native else (9,17)
    if native:assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(9,0) and 'H100' in torch.cuda.get_device_name(),'requires a native H100; no timings'
    assert all(len({o[i] for o in orders})==4 for i in range(4)) and len(Counter((a,b) for o in orders for a,b in zip(o,o[1:])))==12
    rows=[]
    with ExitStack() as stack:
        if not native:torch.set_num_threads(1); load('shim',Path(extra)).enable_interpreter_rne(stack)
        for dt in ('bfloat16','float32'):
            fns,count=fixture(mods,n,d,dt,'cuda' if native else 'cpu');r=dict(partial=dt,exact_elements=count);rows.append(r)
            if native:r['sequences']=[[dict(arm=a,ms=measure(fns[a])) for a in o] for o in orders]
            else:
                for a in orders[0]:fns[a]()
            del fns
    if not native:return dict(kind='replay-no-timing',n=n,d=d,sources=h,rows=rows)
    report=dict(kind='h100-factorial-v1',n=n,d=d,tiles=16,warm=warm,samples=samples,sources=h,torch=torch.__version__,device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),rows=rows);audit(report,h);return report


if __name__=='__main__':
    cmd=sys.argv[1];assert cmd in ('native','replay','audit');os.environ['TRITON_INTERPRET']=str(int(cmd=='replay'))
    with tempfile.TemporaryDirectory() as t:print(json.dumps(run(cmd,Path(t),sys.argv[2] if len(sys.argv)>2 else None)))
