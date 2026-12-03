"""Measure actual single-member logits with a fixed synthetic hidden tensor, not scorer wall time."""
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
from types import SimpleNamespace

here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),'/opt/start/data_ref']


def run(native,tmp,short_return=False):
    import torch
    if native and not (torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name() and torch.cuda.get_device_capability()==(9,0)):raise RuntimeError('requires native H100; no timing')
    import model as stock
    from head_copy import build
    from bench_direct import measure
    alt=build(tmp);dev=torch.device('cuda' if native else 'cpu');d,v=(1024,32768) if native else (32,128);g=torch.Generator(device=dev).manual_seed(5698);rows=[]
    mods=dict(stock=stock,direct=alt);ctrl,trt=mods
    if short_return:
        from head_return import build as augment
        mods=dict(direct=alt,single_return=augment(tmp));ctrl,trt=mods
    if not native:torch.set_num_threads(1)
    # Parameters must be constructed outside inference mode for the stock weight-version cache.
    head=SimpleNamespace(weight=torch.randn((v,d),device=dev,generator=g)/math.sqrt(d));net=SimpleNamespace(c={'eos_id':v-1},lm_head=head,head_surface_rows=None);arms={tag:m._M(net,None,dev,32768) for tag,m in mods.items()}
    for n in ((4095,4096,4097,32768) if native else (4095,4096,4097)):
        h=torch.randn((n,d),device=dev,generator=g).bfloat16();ids=(torch.arange(n,device=dev)%v)[None];net.hidden=lambda *args,**kw:h
        for inf in (False,True):
            with (torch.inference_mode() if inf else torch.no_grad()):
                fns={tag:(lambda m=m:m.logits(ids)) for tag,m in arms.items()};a=fns[ctrl]();b=fns[trt]();assert a.dtype==b.dtype==torch.float32 and a.shape==b.shape==(1,n,v)
                for start in range(0,n,128):
                    x=a[0,start:start+128];y=b[0,start:start+128];assert torch.isfinite(x).all() and torch.equal(x.view(torch.int32),y.view(torch.int32)),(n,inf,start)
                del x,y,a,b
                # Both arms hold their own warmed cast of the same immutable FP32 head.
                for m in arms.values():assert m._head_casts[0][1].dtype==h.dtype
                row=dict(n=n,d=d,v=v,inference=inf,exact=n*v,chunks=(n+4095)//4096);rows.append(row)
                if native:
                    blocks=[dict(arm=tag,**measure(fns[tag])) for tag in (ctrl,trt,trt,ctrl)];ms=[statistics.median(r['ms']) for r in blocks];pk=[r['extra_allocated_bytes'] for r in blocks];assert all(math.isfinite(t) and t>0 for r in blocks for t in r['ms']) and all(p>=4*n*v for p in pk);row.update(blocks=blocks);row[f'{ctrl}_over_{trt}']=[ms[0]/ms[1],ms[3]/ms[2]];row[f'peak_bytes_{ctrl}_minus_{trt}']=[pk[0]-pk[1],pk[3]-pk[2]]
    return dict(kind='native-fixed-hidden-logits' if native else 'replay-no-timing',device=torch.cuda.get_device_name() if native else str(dev),sources={tag:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for tag,m in mods.items()},rows=rows)


if __name__=='__main__':
    assert __debug__ and sys.argv[2:] in ([],['--short-return']) and sys.argv[1] in ('native','replay')
    with tempfile.TemporaryDirectory() as t:print(json.dumps(run(sys.argv[1]=='native',Path(t),sys.argv[2:]==['--short-return'])))
