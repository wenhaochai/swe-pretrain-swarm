"""Independent test of the original and rotated phase of the period-four constraint."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, bpb, targets
import torch


def direction(w,mode):
    period = 4
    phase = {'period4':0, 'rotated':1}[mode]
    assert len(w) % period == 0
    positive = (torch.arange(len(w),device=w.device) + phase) % period < period//2
    return (2*positive.to(w.dtype)-1)[:,None]


def project(w,mode):
    sign = direction(w,mode)
    return w - sign*(sign*w).mean(dim=0)


def verify():
    w = torch.randn(24,8,generator=torch.Generator().manual_seed(5251),dtype=torch.float64)
    assert (direction(w,'period4')*direction(w,'rotated')).sum().item() == 0
    for mode in ('period4','rotated'):
        sign = direction(w,mode)
        v = project(w,mode)
        torch.testing.assert_close((v*sign).sum(0),torch.zeros_like(w[0]),atol=1e-12,rtol=0)
        torch.testing.assert_close(v.mean(0),w.mean(0),atol=1e-12,rtol=0)
        torch.testing.assert_close(project(v,mode),v,atol=1e-12,rtol=0)
    print('DC preservation, projection null and idempotence checks passed',flush=True)


def run(seed, arms):
    attn = S._batched_rel_sink_attn_fp32
    verify()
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
    ap.add_argument('--seed',type=int,choices=(57,163),required=True)
    ap.add_argument('--arms',nargs='+',choices=('stock','period4','rotated'),default=('stock','period4','rotated'))
    args=ap.parse_args()
    run(args.seed,args.arms)
