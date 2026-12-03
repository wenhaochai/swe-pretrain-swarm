"""Block-type-specific post-sublayer gain initialization, paired CPU screen."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gain_plasticity import BASE, G, R
import torch

ARMS = ('uniform', 'full_unit')


def arm_run(arm, seed, spec, lens, train, panel):
    torch.set_num_threads(1)
    orig = R.M.Inkling2Mini.init_weights
    def initialize(model, *args, **kwargs):
        orig(model, *args, **kwargs)
        assert [i for i,b in enumerate(model.layers,1) if not b.is_sliding] == [6,12,18,24]
        with torch.no_grad():
            for block in model.layers:
                for param, baseline in ((block.post_attn_scale, 2.), (block.post_mlp_scale, .5)):
                    assert param.device.type == 'cpu' and param.requires_grad and param.eq(baseline).all()
                    if arm == 'full_unit' and not block.is_sliding:
                        param.fill_(1.)
    with patch.object(R.M.Inkling2Mini, 'init_weights', initialize):
        return R.run_arm_seed(arm, BASE, seed, spec, lens, train, panel, 100)


def main(out):
    out.mkdir()
    spec, lens, train, panels, scales, audit = G.prepare(skip_panels=7)
    R.save(out/'panel.json', audit)
    pairs = []
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for seed in range(44,48):
            idx = (seed-44)//2
            jobs = [pool.submit(arm_run, a, seed, spec, lens, train, panels[idx]) for a in ARMS]
            rows = [job.result() for job in jobs]
            assert rows[0]['n_params'] == rows[1]['n_params']
            scores = {}
            for row in rows:
                scores[row['arm']] = row['arg_span_bpb'] = row['swa_arg'] * scales[idx]
                R.save(out/f"{row['arm']}-{seed}.json",row)
            delta = scores['full_unit'] - scores['uniform']
            pairs.append(dict(seed=seed,panel='AB'[idx],**scores,delta=delta))
            print(pairs[-1], flush=True)
    wins = sum(p['delta'] < 0 for p in pairs)
    R.save(out/'results.json', dict(pairs=pairs,panel_audit=audit,metric='bits per exact argument-span byte',
        mean_delta=sum(p['delta'] for p in pairs)/4,strict_wins=wins,required_wins=4,gate_passed=wins==4))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
