"""Transfer one quarter of each FFN's neurons between trunk halves, at fixed parameter count."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import math
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import R, G, BASE

ARMS = ('uniform', 'late_wide', 'early_wide')


@torch.no_grad()
def resize(m, arm, seed):
    assert arm in ARMS
    if arm == 'uniform':
        return
    assert len(m.layers) % 2 == 0
    for i, b in enumerate(m.layers):
        n = b.gate_proj.out_features
        assert n % 4 == 0
        wide = (i >= len(m.layers)//2) == (arm == 'late_wide')
        width = n + (n//4 if wide else -n//4)
        for j, name in enumerate(('gate_proj','up_proj','down_proj')):
            old = getattr(b, name)
            # Construct without consuming the process-global RNG. Common neurons retain
            # their original random draws, correcting the down projection for fan-in.
            down = name == 'down_proj'
            dims = (width, old.out_features) if down else (old.in_features, width)
            new = torch.nn.Linear(*dims, bias=False, device='meta').to_empty(device=old.weight.device)
            rows = new.weight.T if down else new.weight
            orig = old.weight.T if down else old.weight
            k = min(width, n)
            rows[:k].copy_(orig[:k] * (math.sqrt(n/width) if down else 1.0))
            if width > n:
                g = torch.Generator().manual_seed(seed*10000 + 3*i + j)
                extra = torch.empty(width-n, rows.shape[1]); torch.nn.init.trunc_normal_(extra, a=-3., b=3., generator=g)
                rows[n:].copy_(extra / math.sqrt(dims[0]))
            setattr(b, name, new)


def run_one(arm, sd, *args):
    original = R.M.Inkling2Mini.init_weights
    def init(m, seed):
        original(m, seed); resize(m, arm, seed)
    with patch.object(R.M.Inkling2Mini, 'init_weights', init):
        return R.run_arm_seed(arm, BASE, sd, *args, 100)


def main():
    out = R.HERE / ('ffn-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')); out.mkdir()
    print(out, flush=True)
    R.save(out/'protocol.json', dict(arms=ARMS,seeds=[16,17,18,19], widths={'uniform':[192,192], 'late_wide':[144,240], 'early_wide':[240,144]},
        decision='Require all four paired wins vs uniform. A direction-specific claim additionally requires four head-to-head wins.',
        caveat='Reuses gain-study train-only short-call panels. Equal steps and FFN matrix MACs, not necessarily equal time.'))
    spec, lens, train, panels, scales, audit = G.prepare(); R.save(out/'panel.json',audit)
    scores = {a:[] for a in ARMS}; counts = set()
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for i, seeds in enumerate(((16,17),(18,19))):
            for arm in ARMS:
                jobs = [pool.submit(run_one,arm,sd,spec,lens,train,panels[i]) for sd in seeds]
                for sd, job in zip(seeds,jobs):
                    row = job.result(); counts.add(row['n_params']); assert len(counts)==1
                    row['arg_span_bpb'] = row['swa_arg'] * scales[i]; scores[arm].append(row['arg_span_bpb'])
                    R.save(out/f'{arm}-{sd}.json',row); print(arm, sd, row['arg_span_bpb'], flush=True)
    R.save(out/'final.json',dict(scores=scores,deltas_vs_uniform={a:[v-c for v,c in zip(x,scores['uniform'])] for a,x in scores.items()}))


if __name__ == '__main__':
    main()
