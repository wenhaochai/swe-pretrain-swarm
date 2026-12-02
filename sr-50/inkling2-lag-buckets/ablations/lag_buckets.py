"""Compare exact and T5-style bucketed query-dependent Inkling lag rows; CPU only."""
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import BASE, G, R


def mapping(extent):
    near = max(1, min(16, extent // 8))
    # Four bins per octave after the untied short lags. Remove unoccupied bins.
    ids = [i if i < near else near + math.floor(4 * math.log2(i / near)) for i in range(extent)]
    return torch.tensor(ids).unique_consecutive(return_inverse=True)[1]


class LagProjection(nn.Module):
    def __init__(self, weight):
        super().__init__()
        rows = mapping(len(weight)).to(weight.device)
        representatives = torch.cat((rows.new_zeros(1), torch.where(rows.diff() != 0)[0] + 1))
        self.coefficients = nn.Parameter(weight.detach()[representatives].clone())
        self.register_buffer('row_ids', rows, persistent=False)

    @property
    def weight(self):
        return self.coefficients.index_select(0, self.row_ids)


def one(arm, seed, spec, lens, train, panel):
    initialize = R.M.Inkling2Mini.init_weights
    def init(model, *args):
        initialize(model, *args)
        if arm == 'bucket':
            for block in model.layers:
                block.rel_proj = LagProjection(block.rel_proj.weight)
    with patch.object(R.M.Inkling2Mini, 'init_weights', init):
        return R.run_arm_seed(arm, BASE, seed, spec, lens, train, panel, 100)


def main():
    out = Path(sys.argv[1]); out.mkdir()
    spec, lens, train, panels, scales, audit = G.prepare(skip_panels=4)
    R.save(out/'panel.json', audit)
    scores = {arm: [] for arm in ('exact', 'bucket')}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for seed in (32, 33, 34, 35):
            panel = (seed - 32) // 2
            jobs = {a:pool.submit(one,a,seed,spec,lens,train,panels[panel]) for a in scores}
            for a, job in jobs.items():
                row = job.result(); row['span_bpb'] = scales[panel]*row['swa_arg']
                scores[a].append(row['span_bpb']); R.save(out/f'{a}-{seed}.json', row)
            print(seed, scores['bucket'][-1]-scores['exact'][-1], flush=True)
    R.save(out/'results.json', dict(scores=scores,delta=[a-b for a,b in zip(scores['bucket'], scores['exact'])]))


if __name__ == '__main__':
    main()
