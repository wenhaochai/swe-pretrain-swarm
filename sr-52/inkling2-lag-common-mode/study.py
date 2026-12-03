"""Remove one direction in sliding lag space while retaining the learned sink."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def project(w,mode):
    sign = w.new_ones((len(w),1))
    if mode == 'alternating':
        sign[1::2] = -1
    return w - sign*(sign*w).mean(dim=0)


def verify(attn):
    gen = torch.Generator().manual_seed(5241)
    for t in (1,5,17,37):
        q,k,v,r,w,s = [torch.randn(shape,generator=gen) for shape in ((t,4,8),(t,2,8),(t,2,8),(t,4,6),(16,6),(t,4))]
        args = (1,t,True,16,16)
        original = attn(q,k,v,r,w,s,*args)
        cen = project(w,'center')
        restored = attn(q,k,v,r,cen,s-r@w.mean(0),*args)
        changed = attn(q,k,v,r,cen,s,*args)
        torch.testing.assert_close(original,restored,atol=2e-6,rtol=2e-6)
        assert (original-changed).abs().max() > 1e-4
        print(f'prefix={t} restored_diff={(original-restored).abs().max().item():.3g} unadjusted_diff={(original-changed).abs().max().item():.3g}',flush=True)


def run(seed, arms):
    attn = S._batched_rel_sink_attn_fp32
    verify(attn)
    data = S.build_windows(replication_panel=True)
    for mode in arms:
        def wrapped(q,k,v,r,w,s,b,t,sliding,window,extent):
            if sliding and mode!='stock':
                assert window==extent==len(w)
                w = project(w,mode)
            return attn(q,k,v,r,w,s,b,t,sliding,window,extent)

        def report(net,data):
            net.eval()
            p = targets(net,data['test'],data['pb_lens'])
            print(f'seed={seed} arm={mode} rows={len(p[1])} bytes={p[2]} bpb={bpb(p,1):.8f}',flush=True)

        with patch.object(S,'_batched_rel_sink_attn_fp32',wrapped):
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(42,137),required=True)
    ap.add_argument('--arms',nargs='+',choices=('stock','center','alternating'),default=('stock','center','alternating'))
    args=ap.parse_args()
    run(args.seed,args.arms)
