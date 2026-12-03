"""Separate loss of far positional bias from loss of far attention edges."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, bpb, targets, torch

ATTN=S._batched_rel_sink_attn_fp32


def apply(mode,q,k,v,r,w,s,b,t,sliding,window,extent):
    if sliding and mode!='stock':
        assert extent==window==24
        w=torch.cat([w[:12],torch.zeros_like(w[12:])])
        if mode=='short': window=12
    return ATTN(q,k,v,r,w,s,b,t,sliding,window,extent)


def verify():
    gen=torch.Generator().manual_seed(5263)
    inputs=[torch.randn(shape,generator=gen,requires_grad=True) for shape in ((32,4,8),(32,2,8),(32,2,8),(32,4,6),(24,6),(32,4))]
    q,k,v,r,w,s=inputs
    for mode,window in (('bias',24),('short',12)):
        out=apply(mode,*inputs,1,32,True,24,24)
        ref=ATTN(q,k,v,r,w[:12],s,1,32,True,window,12)
        torch.testing.assert_close(out,ref)
        grads=torch.autograd.grad(out.square().sum(),inputs)
        for a,b in zip(grads,torch.autograd.grad(ref.square().sum(),inputs)):
            torch.testing.assert_close(a,b)
        assert grads[4][12:].count_nonzero()==0
    print('compact-extent output/gradient parity for both ranges passed',flush=True)


def run(seed, *, independent_panel=False):
    verify(); data=S.build_windows(replication_panel=not independent_panel,independent_panel=independent_panel); scores={}
    for mode in ('stock','bias','short'):
        def wrapped(*args): return apply(mode,*args)
        def report(net,data):
            net.eval(); z=targets(net,data['test'],data['pb_lens']); scores[mode]=bpb(z,1)
            print(f'seed={seed} arm={mode} rows={len(z[1])} bytes={z[2]} bpb={scores[mode]:.8f}',flush=True)
        with patch.object(S,'_batched_rel_sink_attn_fp32',wrapped):
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)
    print(f"seed={seed} bias_delta={scores['bias']-scores['stock']:.8f} range_delta={scores['short']-scores['bias']:.8f}",flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(42,137),required=True)
    run(ap.parse_args().seed)
