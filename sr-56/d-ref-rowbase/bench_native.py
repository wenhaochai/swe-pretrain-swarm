"""Paired H100 autograd-backward microbenchmark; local replay tests do not emit native timings."""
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
from backward_only import modules
from probe_row import load

order=('stock','bounded','bounded','stock')
warm=3
samples=9


def signatures():
    data=(here/'backward_resources.jsonl').read_bytes()
    rows=[json.loads(l) for l in data.splitlines()]
    assert len(rows)==15 and sum(r['calls'] for r in rows)==36
    return [(r['depth'],r['nq'],r['partial'],r['calls']) for r in rows],hashlib.sha256(data).hexdigest()


def fixture(mods,device,n,d,depth,nq,pdt):
    import torch
    gen=torch.Generator(device=device).manual_seed(5669+depth*10+nq)
    def rand(shape,dt):return torch.randn(shape,device=device,generator=gen).to(dt).requires_grad_()
    p=rand((n,d),torch.bfloat16 if pdt=='bf16' else torch.float32);q=rand((d,) if nq==1 else (3,1,d),torch.float32)
    bs=[rand((n,d),torch.bfloat16) for _ in range(depth)];dy=rand((nq,n,d),torch.float32).detach()
    operands=(q,p,*bs); fns={};ys=[]
    for tag,m in zip(order[:2],mods,strict=True):
        assert m.BWD_TILES==16
        y=m._BlockAttnRes.apply(q,p,1e-6,*bs);ys.append(y)
        with torch.inference_mode():assert torch.equal(y,m._BlockAttnRes.apply(q,p,1e-6,*bs))
        def grad(y=y):return torch.autograd.grad(y,operands,dy,retain_graph=True)
        fns[tag]=grad
    a,b=[fn() for fn in fns.values()]; assert len(a)==len(operands)
    for x,v in zip([ys[0],*a],[ys[1],*b],strict=True):
        assert torch.isfinite(x).all() and torch.equal(x,v),'native/replay equality failed before timing'
    return fns,ys[0].numel()+sum(x.numel() for x in a)


def measure(fn):
    import torch
    for _ in range(warm):fn()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(samples)]
    # Initialize all lazily allocated events outside measured intervals.
    for start,end in events:start.record();end.record()
    torch.cuda.synchronize()
    for start,end in events:
        start.record();fn();end.record()
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start,end in events]


def validate(r):
    assert [x['tag'] for x in r['blocks']]==list(order)
    meds=[]
    for block in r['blocks']:
        ms=block['ms']; assert len(ms)==samples and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in ms)
        meds.append(statistics.median(ms))
    return [meds[0]/meds[1],meds[3]/meds[2]]


def audit(report):
    rows,sha=signatures(); assert report['kind']=='native-h100-ar-backward-v1' and report['inventory']==sha and 'H100' in report['device'] and report['capability']==[9,0]
    assert (report['n'],report['d'],report['tiles'],report['warm'],report['samples'])==(32768,1024,16,warm,samples)
    pairs=[]
    for sig,r in zip(rows,report['rows'],strict=True):
        assert list(sig)==r['signature']; depth,nq,_,_=sig;n,d=report['n'],report['d']
        assert r['exact_elements']==(nq+1+depth)*n*d+nq*d
        pairs.append(validate(r))
    return pairs


def run(mode,tmp,shim=None):
    import torch
    rows,sha=signatures();replay=mode=='replay';n,d=(9,17) if replay else (32768,1024)
    if not replay:
        assert torch.cuda.is_available(),'requires native H100; no timing produced'
        name=torch.cuda.get_device_name();cap=torch.cuda.get_device_capability();assert 'H100' in name and cap==(9,0)
    device='cpu' if replay else 'cuda';mods=modules(tmp);result=[]
    with ExitStack() as stack:
        if replay:torch.set_num_threads(1);load('shim',shim).enable_interpreter_rne(stack);rows=[rows[1],rows[2]]
        for sig in rows:
            fns,count=fixture(mods,device,n,d,*sig[:3]);r=dict(signature=list(sig),exact_elements=count)
            if replay:
                for tag in order:fns[tag]()
            else:r['blocks']=[dict(tag=tag,ms=measure(fns[tag])) for tag in order]
            result.append(r);del fns
    if replay:return dict(kind='interpreter-replay-no-timing',n=n,d=d,rows=result)
    report=dict(kind='native-h100-ar-backward-v1',inventory=sha,torch=torch.__version__,device=name,capability=list(cap),n=n,d=d,tiles=16,warm=warm,samples=samples,rows=result)
    audit(report);return report


if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('native','replay','audit')
    if mode=='audit':print(json.dumps(audit(json.loads(Path(sys.argv[2]).read_text()))))
    else:
        os.environ['TRITON_INTERPRET']=str(int(mode=='replay'))
        with tempfile.TemporaryDirectory() as t: print(json.dumps(run(mode,Path(t),Path(sys.argv[2]) if mode=='replay' else None)))
