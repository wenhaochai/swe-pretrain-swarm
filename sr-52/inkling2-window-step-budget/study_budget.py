"""Model the observed short-window update count ratio, not elapsed GPU time."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inkling2-window-decompose'))
from study import S, apply, verify, targets, bpb


def run(seed):
    verify(); data=S.build_windows(independent_panel=True)
    reference=json.loads((ROOT/'inkling2-window-confirm'/'attempt.json').read_text())
    assert reference['source']=='79df4e32'
    prior=reference['train_panel_bpb'][str(seed)]
    steps=round(108*5500/4578); assert steps==130
    scores={}
    for mode in ('stock','short'):
        def wrapped(*args): return apply(mode,*args)
        def report(net,data):
            net.eval(); z=targets(net,data['test'],data['pb_lens'])
            assert (len(z[1]),z[2])==(reference['targets'],reference['bytes'])
            scores[mode]=bpb(z,1)
            print(f'seed={seed} arm={mode} steps={steps} rows={len(z[1])} bytes={z[2]} bpb={scores[mode]:.8f}',flush=True)
        with patch.object(S,'_batched_rel_sink_attn_fp32',wrapped):
            S.run_arm(S.ARMS_12L[0]._replace(steps=steps),seed,data,after_train=report)
    equal=scores['short']-scores['stock']; combined=scores['short']-prior['stock']
    interaction=equal-(prior['short']-prior['stock'])
    print(f'seed={seed} short130_minus_stock108={combined:.8f} short130_minus_stock130={equal:.8f} interaction={interaction:.8f}',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(83,149),required=True)
    run(ap.parse_args().seed)
