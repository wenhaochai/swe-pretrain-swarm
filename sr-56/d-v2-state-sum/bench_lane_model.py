"""ABBA for one complete grad-enabled public three-way forward/VJP; no model or trainer timing."""
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),str(here/'job')]


def build(tmp,stock):
    from lane_pack import Lanes
    data=Path(stock.__file__).read_bytes();assert hashlib.sha256(data).hexdigest()=='6a6bcab226c6107f6949c8ecde842fc1c338600e24dcca3de0d629750dc65efa'
    s=data.decode();old='        return y[0], y[1], y[2]';assert s.count(old)==1
    p=tmp/'packed_wrapper.py';p.write_text(s.replace(old,'        if nb in (1,3) and torch.is_grad_enabled():return Lanes.apply(y)\n'+old));spec=importlib.util.spec_from_file_location('packed_wrapper',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.Lanes=Lanes;return m


def run(native,tmp,shim):
    import torch
    import inkling_attnres_v2 as stock
    from lane_pack import Lanes
    from bench_direct import measure
    if native and not (torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name() and torch.cuda.get_device_capability()==(9,0)):raise RuntimeError('requires native H100; no timing')
    pack=build(tmp,stock);mods={'select':stock,'pack':pack};dev='cuda' if native else 'cpu';n,d=(32768,1024) if native else (19,65);bf=torch.bfloat16;fp=torch.float32;g=torch.Generator(device=dev).manual_seed(5692);rows=[]
    def rand(shape,dt):return torch.randn(shape,generator=g,device=dev).to(dt).requires_grad_()
    with ExitStack() as st:
        if not native:
            sys.path.append(str(Path(shim).resolve()));from check_parity import enable_interpreter_rne
            torch.set_num_threads(1);enable_interpreter_rne(st)
            for m in mods.values():st.enter_context(patch.object(m,'_use_triton',return_value=True));st.enter_context(patch.object(m,'_NQ_SCRATCH_BYTES',4*3*8*d*4));st.enter_context(patch.object(m,'_rows_per_cta',return_value=4))
        for depth in (1,3):
            p=rand((n,d),bf);bs=[rand((n,d),bf) for _ in range(depth)];q=rand((3,1,d),fp);ws=[rand((d,),fp) for _ in range(3)];inputs=(p,q,*ws,*bs);gs=[rand((n,d),bf).detach() for _ in range(3)]
            for grad in gs:grad[:,::32]=-0.
            def step(m):
                out=m.block_attn_res_rms_norm_3way(bs,p,q,*ws,1e-6,bf);return (*[v.detach() for v in out],*torch.autograd.grad(out,inputs,gs))
            vals={};dys={};orig=Lanes.backward
            for tag,m in mods.items():
                calls=[];nbwd=m._BlockAttnResNQFn.backward
                def trace(ctx,dy):
                    assert ctx.nb==depth and tag not in dys;dys[tag]=dy.detach().clone();return nbwd(ctx,dy)
                def lanes(ctx,*s):calls.append([v.stride() for v in s]);return orig(ctx,*s)
                with patch.object(Lanes,'backward',staticmethod(lanes)),patch.object(m._BlockAttnResNQFn,'backward',staticmethod(trace)):vals[tag]=step(m)
                assert len(calls)==int(tag=='pack')
            count=0
            for a,b in zip((*vals['select'],dys['select']),(*vals['pack'],dys['pack']),strict=True):
                bits=torch.int16 if a.dtype==bf else torch.int32;assert a.dtype==b.dtype and a.shape==b.shape and torch.isfinite(a).all() and torch.equal(a.view(bits),b.view(bits));count+=a.numel()
            del vals,dys,a,b
            row=dict(depth=depth,n=n,d=d,exact=count);rows.append(row)
            if native:
                blocks=[dict(arm=tag,**measure(lambda:step(mods[tag]))) for tag in ('select','pack','pack','select')];assert all(math.isfinite(t) and t>0 for r in blocks for t in r['ms']);ms=[statistics.median(r['ms']) for r in blocks];row.update(blocks=blocks,select_over_pack=[ms[0]/ms[1],ms[3]/ms[2]])
    return dict(kind='native-wrapper-forward-vjp' if native else 'replay-no-timing',device=torch.cuda.get_device_name() if native else dev,sources={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in {'select':Path(stock.__file__),'pack':Path(pack.__file__),'lanes':here/'lane_pack.py'}.items()},rows=rows)


if __name__=='__main__':
    native=sys.argv[1]=='native';assert __debug__ and sys.argv[1] in ('native','replay') and len(sys.argv)==(2 if native else 3);os.environ['TRITON_INTERPRET']=str(int(not native))
    with tempfile.TemporaryDirectory() as t:print(json.dumps(run(native,Path(t),None if native else sys.argv[2])))
