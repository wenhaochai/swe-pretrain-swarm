"""Score the fixed 108-step endpoint and its 22 terminal-rate updates."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'inkling2-window-decompose'))
from study import S, apply, targets, bpb, torch, verify


def run(seed):
    verify(); data=S.build_windows(independent_panel=True)
    old=json.loads((ROOT/'inkling2-window-confirm'/'attempt.json').read_text())['train_panel_bpb'][str(seed)]
    stretched=json.loads((ROOT/'inkling2-window-step-budget'/'attempt.json').read_text())['train_panel_bpb_130'][str(seed)]
    sched=S.TR.clock_wsd_schedule
    def schedule(step,t_frac,*args,**kw):
        return sched(step,(step-.5)/108 if step<=108 else 1.,*args,**kw)

    for mode in ('stock','short'):
        def wrapped(*args): return apply(mode,*args)
        def score(net):
            z=targets(net,data['test'],data['pb_lens']); assert (len(z[1]),z[2])==(1411,4020)
            return bpb(z,1.)
        @torch.no_grad()
        def probe(step,net,opt):
            if step!=108: return
            # Prefix scoring uses the master weights; restore training weights before the tail.
            params=[*opt.inner.muon_params,opt.inner.head]
            saved=[p.clone() for p in params]; training=net.training
            try:
                opt.sync_fp32_to_model(); net.eval(); prefix=score(net)
            finally:
                for p,v in zip(params,saved): p.copy_(v)
                net.train(training)
            print(f'seed={seed} arm={mode} prefix={prefix:.8f} reference={old[mode]:.8f}',flush=True)
            assert abs(prefix-old[mode])<1e-7
        def report(net,data):
            net.eval(); end=score(net)
            print(f'seed={seed} arm={mode} rows=1411 bytes=4020 tail130={end:.8f} minus108={end-old[mode]:.8f} minus_stretched={end-stretched[mode]:.8f}',flush=True)
        with patch.object(S,'_batched_rel_sink_attn_fp32',wrapped),patch.object(S.TR,'clock_wsd_schedule',schedule):
            S.run_arm(S.ARMS_12L[0]._replace(steps=130),seed,dict(data,step_probe=probe),after_train=report)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,choices=(83,149),required=True)
    run(ap.parse_args().seed)
