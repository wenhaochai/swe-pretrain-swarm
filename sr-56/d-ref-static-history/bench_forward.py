"""ABBA forward timings for the guarded depth-six weighted sum; no train dispatch."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from forward_guard import guarded,load
from bench_native import measure,validate as validate_blocks,warm,samples

arms=('stock','guarded','guarded','stock')
settings=[(p,m) for p in ('bfloat16','float32') for m in ('training-forward','inference')]


def audit(r,hashes):
    assert r['kind']=='h100-ar-forward-v1' and r['sources']==hashes and len(set(hashes.values()))==2
    assert 'H100' in r['device'] and r['capability']==[9,0] and (r['n'],r['d'],r['depth'],r['queries'],r['warm'],r['samples'])==(32768,1024,6,1,warm,samples)
    result=[]
    for (dt,mode),row in zip(settings,r['rows'],strict=True):
        assert (row['partial'],row['mode'],row['exact_elements'])==(dt,mode,32768*1024)
        blocks=row['blocks'];assert [b['tag'] for b in blocks]==list(arms)
        # Reuse the row-only reader's order-specific ratios and numeric admission.
        labels={'stock':'stock','guarded':'bounded'}
        ratio=validate_blocks({'blocks':[dict(b,tag=labels[b['tag']]) for b in blocks]})
        result.append(dict(partial=dt,mode=mode,stock_over_guarded=ratio))
    return result


def fixture(mods,dt,mode,n,d,device):
    import torch
    gen=torch.Generator(device=device).manual_seed(5674)
    def rand(shape,dtype):return torch.randn(shape,device=device,generator=gen).to(dtype).requires_grad_()
    p=rand((n,d),getattr(torch,dt));q=rand((d,),torch.float32);bs=[rand((n,d),torch.bfloat16) for _ in range(6)]
    def invoke(m):
        # Native uses the public model entry including the single-query view. On CPU
        # bypass only the device predicate so replay executes the interpreted kernel.
        return m.block_attn_res(bs,p,q,1e-6) if device=='cuda' else m._BlockAttnRes.apply(q,p,1e-6,*bs)[0]
    fns={tag:(lambda m=m:invoke(m)) for tag,m in mods.items()};a,b=(f() for f in fns.values())
    assert a.shape==b.shape==(n,d) and a.requires_grad==b.requires_grad==(mode=='training-forward')
    assert a.dtype==b.dtype==torch.float32 and torch.isfinite(a).all() and torch.equal(a.detach().view(torch.int32),b.detach().view(torch.int32));return fns,a.numel()


def run(cmd,tmp,path):
    import torch
    mods=dict(zip(arms[:2],guarded(tmp),strict=True));h={a:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for a,m in mods.items()}
    if cmd=='audit':return audit(json.loads(Path(path).read_text()),h)
    native=cmd=='native';n,d=(32768,1024) if native else (13,65)
    if native and not (torch.cuda.is_available() and torch.cuda.get_device_capability()==(9,0) and 'H100' in torch.cuda.get_device_name()):raise RuntimeError('requires a native H100; no timings')
    rows=[]
    with ExitStack() as stack:
        if not native:torch.set_num_threads(1);load('shim',Path(path)).enable_interpreter_rne(stack)
        for dt,mode in settings:
            with torch.inference_mode() if mode=='inference' else torch.enable_grad():
                fns,count=fixture(mods,dt,mode,n,d,'cuda' if native else 'cpu');r=dict(partial=dt,mode=mode,exact_elements=count);rows.append(r)
                if native:r['blocks']=[dict(tag=a,ms=measure(fns[a])) for a in arms]
                else:
                    for a in arms:fns[a]()
                del fns
    report=dict(kind='h100-ar-forward-v1' if native else 'replay-no-timing',n=n,d=d,depth=6,queries=1,sources=h,rows=rows)
    if native:
        report.update(device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),torch=torch.__version__,warm=warm,samples=samples);audit(report,h)
    return report


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    cmd=sys.argv[1];assert cmd in ('native','replay','audit');os.environ['TRITON_INTERPRET']=str(int(cmd=='replay'))
    with tempfile.TemporaryDirectory() as t:print(json.dumps(run(cmd,Path(t),sys.argv[2] if len(sys.argv)>2 else None)))
