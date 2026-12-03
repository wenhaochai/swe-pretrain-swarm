"""Test direct and channel-permuted lexical shortcuts to every MLP."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, bpb, targets, torch


def run(seed):
    cls=S.ScreenedNextTInkling
    original=cls.init_weights
    data=S.build_windows(replication_panel=True)
    ids=torch.tensor(data['train_wins'][0][0][:32])[None,:]
    init_ref=[]
    for mode in ('stock','direct','permuted'):
        @torch.no_grad()
        def initialize(net,seed):
            original(net,seed)
            if mode!='stock':
                net.anchor_gates=torch.nn.Parameter(torch.zeros(len(net.base.layers)))
                net.rotate_anchor=mode=='permuted'
            h=net.hidden(ids)
            if mode=='stock': init_ref.append(h.clone())
            else: torch.testing.assert_close(h,init_ref[0],rtol=0,atol=0)
            print(f'seed={seed} arm={mode} initial_hidden_parity=ok',flush=True)

        def report(net,data):
            net.eval(); z=targets(net,data['test'],data['pb_lens'])
            gates=net.anchor_gates.detach() if mode!='stock' else torch.zeros(12)
            assert torch.isfinite(gates).all()
            if mode!='stock': assert gates.count_nonzero().item()==12
            print(f'seed={seed} arm={mode} rows={len(z[1])} bytes={z[2]} gate_rms={gates.square().mean().sqrt().item():.8f} bpb={bpb(z,1):.8f}',flush=True)
        with patch.object(cls,'init_weights',initialize):
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,required=True,choices=(57,163))
    run(ap.parse_args().seed)
