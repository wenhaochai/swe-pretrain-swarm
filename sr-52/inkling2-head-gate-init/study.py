"""Change only the placement of repeated output-gate rows at initialization."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, targets, bpb, torch


def rows(w, heads, mode):
    hd=w.shape[0]//heads
    # Select the original first channel of each head, then place those rows.
    roots=w[::hd]
    return roots.repeat_interleave(hd,dim=0) if mode=='coherent' else roots.repeat(hd,1)


def verify():
    w=torch.arange(64*64,dtype=torch.float32).reshape(64,64)
    a=rows(w,4,'coherent'); b=rows(w,4,'mixed')
    torch.testing.assert_close(a.sort(dim=0).values,b.sort(dim=0).values)
    assert a[:16].unique(dim=0).shape[0]==1 and b[:16].unique(dim=0).shape[0]==4
    p=torch.nn.Parameter(a.clone()); p[0].sum().backward()
    assert p.grad[0].eq(1).all() and p.grad[1:].eq(0).all()
    print('matched row multiset, placement and independent gradients verified',flush=True)


def run(seed):
    verify()
    cls=S.ScreenedNextTInkling
    original=cls.init_weights
    data=S.build_windows(replication_panel=True)
    for mode in ('stock','coherent','mixed'):
        @torch.no_grad()
        def initialize(net,seed):
            original(net,seed)
            if mode!='stock':
                changed=0
                for blk in net.base.layers:
                    if blk.is_sliding:
                        w=blk.o_gate_proj.weight
                        w.copy_(rows(w,blk.H,mode)); changed+=1
                assert changed==10

        def report(net,data):
            net.eval(); p=targets(net,data['test'],data['pb_lens'])
            print(f'seed={seed} arm={mode} rows={len(p[1])} bytes={p[2]} bpb={bpb(p,1):.8f}',flush=True)

        with patch.object(cls,'init_weights',initialize):
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(42,137),required=True)
    run(ap.parse_args().seed)
