"""Exact host gradient predicate comparison and single-core head-shaped allocation/timing probes."""
import argparse
import json
import math
from pathlib import Path
import statistics
import tempfile
import time

import torch


def stock(a,b):
    return torch.equal(a,b) and torch.isfinite(a).all().item()


def extrema(a,b):
    if not torch.equal(a,b): return False
    if not a.numel(): return True
    if a.device.type!='cpu' or a.dtype not in (torch.float32,torch.bfloat16,torch.float16,torch.float64):
        return torch.isfinite(a).all().item()
    lo,hi=torch.aminmax(a)
    return math.isfinite(lo.item()) and math.isfinite(hi.item())


def controls():
    torch.manual_seed(54)
    count=0
    for dtype in (torch.float32,torch.float64,torch.bfloat16,torch.float16):
        for shape in ((1,1),(3,17),(37,65)):
            for layout in ('normal','transpose','stride2'):
                n,k=shape
                def mk():
                    x=torch.randn(n,k*(2 if layout=='stride2' else 1)).to(dtype)
                    return x.T if layout=='transpose' else x[:,::2] if layout=='stride2' else x
                for val,want in [(0.,True),(-0.,True),(torch.finfo(dtype).max,True),
                                 (float('inf'),False),(-float('inf'),False),(float('nan'),False)]:
                    for pos in ((0,0),(-1,-1)):
                        a=mk();a[pos]=val;b=a.clone()
                        assert stock(a,b)==extrema(a,b)==want
                        assert bool(torch.isfinite(a).all())==all(math.isfinite(z.item()) for z in torch.aminmax(a))
                        count+=1
                a=mk();b=a.clone();b[0,0]=a[0,0]+4
                assert not extrema(a,b) and not stock(a,b)
                count+=1
        a=torch.empty(0,dtype=dtype)
        assert stock(a,a)==extrema(a,a)==True
        count+=1
    return count


def profile(fn,a,b,path):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
        assert fn(a,b)
    prof.export_chrome_trace(str(path))
    trace=json.loads(path.read_text())['traceEvents']
    events=[e for e in trace if e.get('name')=='[memory]' and e['args']['Device Type']==0]
    assert events
    live=peak=0
    for e in sorted(events,key=lambda e:e['ts']):
        live+=e['args']['Bytes']; peak=max(peak,live)
        assert live>=0
    assert live==0
    return peak


def main(path):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    count=controls()
    print('predicate controls passed:',count,flush=True)
    v,d=128256,512
    a=torch.randn(v,d); b=a.clone()
    funcs={'A':stock,'B':extrema}
    with tempfile.TemporaryDirectory() as td:
        peaks={k:profile(fn,a,b,Path(td)/f'{k}.json') for k,fn in funcs.items()}
    print('tracked incremental peaks',peaks,flush=True)
    cycles=[]
    for order in ('ABBA','BAAB','ABBA','BAAB'):
        wall=[];cpu=[]
        for k in order:
            t=time.perf_counter_ns();c=time.thread_time_ns()
            assert funcs[k](a,b)
            cpu.append((time.thread_time_ns()-c)/1e6);wall.append((time.perf_counter_ns()-t)/1e6)
        def ratio(xs):
            return sum(x for k,x in zip(order,xs) if k=='A')/sum(x for k,x in zip(order,xs) if k=='B')
        cycles.append(dict(order=order,wall_ms=wall,thread_ms=cpu,wall_ratio=ratio(wall),thread_ratio=ratio(cpu)))
        print(order,ratio(cpu),ratio(wall),flush=True)
    with path.open('x') as f:
        json.dump(dict(torch=str(torch.__version__),controls=count,shape=[v,d],peaks=peaks,cycles=cycles,
                       median_thread_ratio=statistics.median(r['thread_ratio'] for r in cycles),
                       median_wall_ratio=statistics.median(r['wall_ratio'] for r in cycles)),f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('path',type=Path)
    main(ap.parse_args().path)
