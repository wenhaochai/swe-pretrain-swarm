"""Paired initialization-only screen for sliding value lag filters."""
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import BASE, G, R
import torch


@torch.no_grad()
def rotate(w):
    assert w.ndim == 3 and w.shape[:2] == (4, 1) and w.shape[-1] % 2 == 0
    # static_sconv adds x to its explicit taps: the current coefficient is 1+w[0].
    current, previous = 1 + w[0], w[1].clone()
    sine = torch.full_like(previous, math.sin(math.pi/8))
    sine[..., 1::2].neg_()
    cosine = math.cos(math.pi/8)
    w[0].copy_(cosine*current - sine*previous - 1)
    w[1].copy_(sine*current + cosine*previous)
    torch.testing.assert_close((1+w[0]).square() + w[1].square(), current.square() + previous.square())


def run(arm, seed, spec, lens, train, panel):
    torch.set_num_threads(1)
    init = R.M.Inkling2Mini.init_weights
    def initialize(model, *args):
        init(model, *args)
        if arm == 'bank':
            sliding = [b for b in model.layers if b.is_sliding]
            assert len(sliding) == 20
            for block in sliding:
                rotate(block.v_sconv)
    with patch.object(R.M.Inkling2Mini, 'init_weights', initialize):
        return R.run_arm_seed(arm, BASE, seed, spec, lens, train, panel, 100)


def main(out):
    out.mkdir()
    spec, lens, train, panels, scales, audit = G.prepare(skip_panels=8)
    R.save(out/'panel.json', audit)
    pairs = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for seed in range(48, 52):
            i = (seed-48)//2
            jobs = [pool.submit(run, a, seed, spec, lens, train, panels[i]) for a in ('base', 'bank')]
            rows = [j.result() for j in jobs]
            assert rows[0]['n_params'] == rows[1]['n_params']
            scores = [row['swa_arg']*scales[i] for row in rows]
            for row, value in zip(rows, scores):
                row['arg_span_bpb'] = value
                R.save(out/f"{row['arm']}-{seed}.json", row)
            pairs.append(dict(seed=seed, panel='AB'[i], base=scores[0], bank=scores[1], delta=scores[1]-scores[0]))
            print(pairs[-1], flush=True)
    wins = sum(p['delta'] < 0 for p in pairs)
    R.save(out/'results.json', dict(pairs=pairs, panel_audit=audit, strict_wins=wins, gate_passed=wins==4,
                                    mean_delta=sum(p['delta'] for p in pairs)/4))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
