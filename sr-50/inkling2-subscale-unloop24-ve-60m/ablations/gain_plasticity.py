"""Paired CPU follow-up: keep each branch gain learnable or constant at the same initialization."""
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import multiprocessing as mp
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gain_factors as G
import run as R
import torch

ARMS = [('learn_both', ()), ('fix_attention', ('post_attn_scale',)),
        ('fix_mlp', ('post_mlp_scale',)), ('fix_both', ('post_attn_scale', 'post_mlp_scale'))]
BASE = dict(layers=24, loop_num_passes=1, loop_end=21, n_layers_per_attn_res_block=6,
            sublayer_scale=True, attn_out_scale_init=2., mlp_out_scale_init=.5)


def fix_gains(model, names):
    # Keep names and state_dict identical. Buffers cannot enter optimizer or decay buckets.
    for blk in model.layers:
        for name in names:
            value = getattr(blk, name).detach()
            delattr(blk, name)
            blk.register_buffer(name, value)


def run_one(arm, names, seed, spec, lens, train, panel):
    orig = R.M.Inkling2Mini.init_weights
    observed = {}
    def init(m, *args, **kwargs):
        orig(m, *args, **kwargs)
        fix_gains(m, names)
        observed['model'] = m
    with patch.object(R.M.Inkling2Mini, 'init_weights', init):
        row = R.run_arm_seed(arm, BASE, seed, spec, lens, train, panel, 100)
    for name, initial in [('post_attn_scale', 2.), ('post_mlp_scale', .5)]:
        current = torch.stack([getattr(b, name).detach() for b in observed['model'].layers])
        drift = (current - initial).abs().max().item()
        if name in names:
            # run_arm_seed restores the 6-snapshot arithmetic mean (FP32) for scoring.
            assert drift == 0., (arm, name, drift)
        else:
            assert drift > 0., (arm, name, drift)
        row[name + '_max_drift'] = drift
    return row


def main():
    out = R.HERE / ('plasticity-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')); out.mkdir()
    R.save(out/'protocol.json', dict(arms=ARMS, seeds=[8,9,10,11], steps=100,
        metric='argument-span BPB; paired against learn_both on all four seeds',
        decision='No parameter-freeze change unless the corresponding arm wins all four pairs. No adaptation between panels.',
        caveat='Reuses gain_factors panels; these are new seeds, not new holdout repositories.',
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), Path(G.__file__), Path(R.__file__)]}))
    spec, lens, train, panels, scales, audit = G.prepare(); R.save(out/'panel.json', audit)
    print(out, audit, flush=True); scores = {a:[] for a,_ in ARMS}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context('spawn')) as pool:
        for i,seeds in enumerate(((8,9),(10,11))):
            for arm,names in ARMS:
                jobs = [pool.submit(run_one,arm,names,sd,spec,lens,train,panels[i]) for sd in seeds]
                for sd,job in zip(seeds,jobs):
                    row = job.result(); row['arg_span_bpb'] = row['swa_arg'] * scales[i]
                    scores[arm].append(row['arg_span_bpb']); R.save(out/f'{arm}-{sd}.json',row)
                    print(arm, sd, row['arg_span_bpb'], flush=True)
    R.save(out/'final.json', dict(scores=scores, deltas_vs_learn_both={a:[v-c for v,c in zip(x,scores['learn_both'])] for a,x in scores.items()}))


if __name__ == '__main__':
    main()
