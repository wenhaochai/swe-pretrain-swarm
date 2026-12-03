"""Independent MLP or attention-output device gate, not a trainer or a benchmark of the whole model.
Run via python -IB device_gate.py --device cuda (native Inductor), or --device cpu
(AOT/eager plumbing control). Imports the stock model directly; never imports probe.py.
"""
import argparse
import json
from pathlib import Path
import sys
import torch
from torch._functorch import config
from torch.autograd.graph import saved_tensors_hooks
from torch.multiprocessing.reductions import StorageWeakRef

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'d-stock-bwd-tiles/job'))
import model


def compile_arm(budget,cuda,calls,fn):
    def backend(gm,inputs):
        assert config.activation_memory_budget==1.
        calls.append(budget)
        with config.patch(activation_memory_budget=budget):
            if cuda:
                from torch._inductor.compile_fx import compile_fx
                return compile_fx(gm,inputs)
            from functools import partial
            from torch._dynamo.backends.common import aot_autograd
            from torch._functorch.aot_autograd import make_boxed_func
            from torch._functorch.partitioners import min_cut_rematerialization_partition
            from torch._inductor.decomposition import select_decomp_table
            def boxed(g,_): return make_boxed_func(g.forward)
            return aot_autograd(fw_compiler=boxed,bw_compiler=boxed,decompositions=select_decomp_table(),
                partition_fn=partial(min_cut_rematerialization_partition,compiler='inductor'))(gm,inputs)
    return torch.compile(fn,backend=backend,dynamic=False,fullgraph=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--device',choices=['cpu','cuda'],required=True)
    ap.add_argument('--n',type=int,default=128); ap.add_argument('--d',type=int,default=64)
    ap.add_argument('--site',choices=['mlp','attn_post'],default='mlp')
    ap.add_argument('--strided-dy',action='store_true')
    ap.add_argument('--eager-reference',action='store_true',help='also compare the compiled arms against uncompiled stock')
    args=ap.parse_args(); n,d=args.n,args.d; dev=torch.device(args.device); cuda=dev.type=='cuda'
    if n<4 or d<1: ap.error('require n >= 4 and d >= 1')
    torch.manual_seed(5657); torch.set_num_threads(1)
    def rand(shape): return torch.randn(shape,device=dev)
    if args.site=='mlp':
        fn=model._mlp_and_sconv; cut=.75; extra=(4.,25.,1e-6)
        xs=[(rand(s)*(s[-1]**-.5 if len(s)==2 and j in (2,3,4) else 1.)).requires_grad_()
            for j,s in enumerate([(n,d),(d,),(3*d,d),(3*d,d),(d,3*d),(4,1,d)])]
    else:
        h=16 if d>=256 else 4
        if d%h: ap.error('attention-output width must be divisible by head count')
        fn=model._attn_out_and_sconv; cut=.875; extra=()
        xs=[rand((n,h,d//h)).bfloat16(),rand((n,d)).bfloat16(),rand((d,d))*d**-.5,
            rand((d,d))*d**-.5,rand((4,1,d))]
        for x in xs: x.requires_grad_()
    seg=torch.arange(n,device=dev)//max(1,n//2); masks=[(seg[k:]==seg[:-k]).float()[:,None] for k in (1,2,3)]
    dy=rand((n,2*d))[:,::2] if args.strided_dy else rand((n,d))
    calls=[]; f={b:compile_arm(b,cuda,calls,fn) for b in (1.,cut)}
    def key(t): return StorageWeakRef(t.untyped_storage())
    exclude={key(t) for t in (*xs,*masks,dy)}
    def step(b):
        saved={}
        def pack(t):
            saved[key(t)]=t.untyped_storage().nbytes(); return t.detach()
        if cuda:
            torch.cuda.synchronize(); base=torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats()
        with saved_tensors_hooks(pack,lambda x:x): y=f[b](*xs,*masks,*extra)
        assert config.activation_memory_budget==1.
        grads=torch.autograd.grad(y,xs,dy)
        if cuda: torch.cuda.synchronize()
        peak=torch.cuda.max_memory_allocated()-base if cuda else None
        size=sum(v for k,v in saved.items() if k not in exclude and k!=key(y))
        return [t.detach().to('cpu',copy=True) for t in (y,*grads)],size,peak
    for b in f: step(b)  # both forward and backward warm before measurement
    rows=[]; ref=None; eager=None
    if args.eager_reference:
        f[None]=fn
        eager=step(None)[0]
    for b in (1.,cut,cut,1.):
        vals,size,peak=step(b)
        if ref is None: ref=vals
        err=[(v-r).abs().max().item() for v,r in zip(vals,ref,strict=True)]
        row=dict(site=args.site,dy_stride=dy.stride(),device=dev.type,n=n,d=d,budget=b,noninput_saved_bytes=size,incremental_peak_bytes=peak,max_abs=err)
        if eager is not None:
            row['vs_eager_max_abs']=[(v.float()-r.float()).abs().max().item() for v,r in zip(vals,eager,strict=True)]
        print(json.dumps(row),flush=True); rows.append(row)
    assert calls==[1.,cut], calls
    if eager is not None: assert all(row['vs_eager_max_abs']==[0.]*(1+len(xs)) for row in rows), 'not exact vs eager; hold for review'
    assert all(row['max_abs']==[0.]*(1+len(xs)) for row in rows), 'not exact; hold for review'
    sizes=[row['noninput_saved_bytes'] for row in rows]; assert sizes[0]==sizes[3] and sizes[1]==sizes[2]<sizes[0], sizes


if __name__=='__main__': main()
