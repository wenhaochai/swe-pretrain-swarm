"""Native three-arm NQ backward probe; do not confuse replay or event times with trainer latency."""
from contextlib import ExitStack
import hashlib
from itertools import permutations, product
import json
import os
from pathlib import Path
import statistics
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here/'job')]
orders=list(permutations(('stock','batch','direct')))


def measure(fn):
    import torch
    for _ in range(3):fn()
    events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(7)]
    for a,b in events:a.record();b.record()
    torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    for a,b in events:a.record();fn();b.record()
    torch.cuda.synchronize();peak=torch.cuda.max_memory_allocated()-baseline
    return dict(ms=[a.elapsed_time(b) for a,b in events],extra_allocated_bytes=peak)


def run(cmd,tmp,path):
    import torch
    from direct_module import integrated
    import inkling_attnres_v2 as batch
    import importlib.util
    stockpath=Path('/opt/start/data_ref/inkling_attnres_v2.py');spec=importlib.util.spec_from_file_location('stock_bench',stockpath);stock=importlib.util.module_from_spec(spec);sys.modules[spec.name]=stock;spec.loader.exec_module(stock)
    mods=dict(stock=stock,batch=batch,direct=integrated(tmp));assert batch.BATCH_STATE_SUM
    native=cmd=='native'
    if native and not (torch.cuda.is_available() and torch.cuda.get_device_capability()==(9,0) and 'H100' in torch.cuda.get_device_name()):raise RuntimeError('requires native H100; no timing')
    device='cuda' if native else 'cpu';n,d=(32768,1024) if native else (19,65);rows=[]
    for nb,fused in product((1,3),(True,False)):
        with ExitStack() as st:
            if not native:
                torch.set_num_threads(1);sys.path.append(str(path));from check_parity import enable_interpreter_rne
                enable_interpreter_rne(st)
                for m in mods.values():st.enter_context(patch.object(m,'_NQ_SCRATCH_BYTES',(nb+1)*3*d*8*4));st.enter_context(patch.object(m,'_rows_per_cta',return_value=4))
            gen=torch.Generator(device=device).manual_seed(5681+nb)
            def rand(shape,dt):return torch.randn(shape,device=device,generator=gen).to(dt).requires_grad_()
            bf=torch.bfloat16;fp=torch.float32;p=rand((n,d),bf);q=rand((3,d),fp);w=rand((3,d),fp);bs=[rand((n,d),bf) for _ in range(nb)];od=bf if fused else fp;dy=rand((3,n,d),od).detach();args=(p,q,w if fused else None,1e-6,od,*bs)
            inputs=(p,q,w,*bs) if fused else (p,q,*bs)
            fns={};base=None
            for tag,m in mods.items():
                y=m._BlockAttnResNQFn.apply(*args)
                assert y.dtype==dy.dtype==od
                with torch.inference_mode():assert torch.equal(y,m._BlockAttnResNQFn.apply(*args))
                def grad(y=y):return torch.autograd.grad(y,inputs,dy,retain_graph=True)
                fns[tag]=grad;vs=(y.detach(),*grad())
                if base is None:base=vs;assert all(torch.isfinite(v).all() for v in vs)
                else:
                    for a,b in zip(base,vs,strict=True):
                        bits=torch.int16 if a.dtype==bf else torch.int32
                        assert torch.equal(a.view(bits),b.view(bits)),f'{tag}: native/replay equality failed'
            count=sum(v.numel() for v in base);del base,vs,y,grad
            r=dict(depth=nb,fuse_ln=fused,output_dtype=str(od),exact=count);rows.append(r)
            if native:
                seqs=[]
                for order in orders:
                    blocks=[dict(arm=k,**measure(fns[k])) for k in order];med={b['arm']:statistics.median(b['ms']) for b in blocks};assert all(0<x<float('inf') for b in blocks for x in b['ms'])
                    seqs.append(dict(blocks=blocks,stock_over_batch=med['stock']/med['batch'],batch_over_direct=med['batch']/med['direct']))
                r['sequences']=seqs
            else:
                for k in orders[0]:fns[k]()
            del fns
    paths={k:Path(m.__file__) for k,m in mods.items()}|{'sum_store':here/'fused_copy.py'}
    return dict(kind='native-h100-nq-backward-v2' if native else 'replay-no-timing',n=n,d=d,device=torch.cuda.get_device_name() if native else 'cpu',sources={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()},rows=rows)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    cmd=sys.argv[1];assert cmd in ('native','replay');os.environ['TRITON_INTERPRET']=str(int(cmd=='replay'))
    with tempfile.TemporaryDirectory() as tmp:print(json.dumps(run(cmd,Path(tmp),sys.argv[2] if len(sys.argv)>2 else None)))
