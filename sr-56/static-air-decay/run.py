"""Run matched linear vs peak-AIR vs area-AIR arms per seed and summarize once both seeds exist."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

here = Path(__file__).resolve().parent
prior = here.parent / 'static-span-fit-confirm'
sys.path.insert(0, str(prior)); from fixture import build

repo, archive, data, dest = [Path(x).resolve() for x in sys.argv[1:5]]
seeds = [int(x) for x in sys.argv[5:]] if len(sys.argv) > 5 else [56, 57]
assert set(seeds) <= {56, 57}
dest.mkdir(exist_ok=True)
expected = json.loads((prior / 'results.json').read_text())
fit_by_seed = {p['seed']: p for p in expected['pairs']}

with tempfile.TemporaryDirectory() as td:
    root = Path(td); fixture = root / 'fixture'; fixture.mkdir()
    assert build(data, fixture) == expected['fixture']
    for seed in seeds:
        fit = fit_by_seed[seed]
        tok_ref = None
        for arm in ('linear', 'air_peak', 'air_area'):
            out_file = dest / f'{seed}-{arm}.json'
            cmd = [sys.executable, '-IB', str(here / 'check.py'), str(repo), str(archive), str(data)]
            env = dict(os.environ, CHECK_SEED=str(seed), CHECK_ARM=arm, CHECK_FIXTURE=str(fixture))
            a = json.loads(subprocess.check_output(cmd, cwd=root, env=env))
            assert a['seed'] == seed and a['arm'] == arm
            assert all(a[k] == fit[k] for k in ('source_tokens', 'stage', 'padded', 'vocab'))
            if tok_ref is None:
                tok_ref = a['tokenizer']
            assert a['tokenizer'] == tok_ref
            for p, x in a['panels'].items():
                fp = expected['fixture']['panels'][p]
                assert x['digest'] == fp['digest'] and x['bytes'] == fp['arg_bytes'] and len(x['rows']) == fp['held']
                assert x['arg_tokens'] == fit['panels'][p]['arg_tokens'][0]
            out_file.write_text(json.dumps(a, indent=2) + '\n')
            print(seed, arm, {p: round(a['panels'][p]['bpb'], 6) for p in ('third', 'fresh')}, 'ema:', a['ema_used'], flush=True)

if all((dest / f'{s}-{arm}.json').exists() for s in (56, 57) for arm in ('linear', 'air_peak', 'air_area')):
    by_seed = {}
    for seed in (56, 57):
        runs = {arm: json.loads((dest / f'{seed}-{arm}.json').read_text()) for arm in ('linear', 'air_peak', 'air_area')}
        assert abs(runs['air_area']['lr_sum'] - runs['linear']['lr_sum']) < 1e-12
        panels_out = {}
        for p in ('third', 'fresh'):
            lin_rows = np.asarray(runs['linear'][ 'panels'][p]['rows'], dtype=np.float64)
            contrasts = {}
            for cand in ('air_peak', 'air_area'):
                c_rows = np.asarray(runs[cand]['panels'][p]['rows'], dtype=np.float64)
                assert np.array_equal(lin_rows[:, 0], c_rows[:, 0])
                contrasts[cand] = dict(
                    bpb=runs[cand]['panels'][p]['bpb'],
                    delta_vs_linear=runs[cand]['panels'][p]['bpb'] - runs['linear']['panels'][p]['bpb'],
                    repo_wins_vs_linear=int((c_rows[:, 1] < lin_rows[:, 1]).sum()),
                )
            panels_out[p] = dict(
                bytes=runs['linear']['panels'][p]['bytes'],
                targets=runs['linear']['panels'][p]['arg_tokens'],
                digest=runs['linear']['panels'][p]['digest'],
                linear_bpb=runs['linear']['panels'][p]['bpb'],
                candidates=contrasts,
            )
        by_seed[str(seed)] = dict(
            tokenizer=runs['linear']['tokenizer'],
            stage=runs['linear']['stage'],
            padded=runs['linear']['padded'],
            lr_mult={arm: runs[arm]['lr_mult'] for arm in runs},
            normalized_lr_sum={arm: runs[arm]['normalized_lr_sum'] for arm in runs},
            ema_used={arm: runs[arm]['ema_used'] for arm in runs},
            panels=panels_out,
        )

    paired = {}
    for p in ('third', 'fresh'):
        paired[p] = {}
        for cand in ('air_peak', 'air_area'):
            deltas = []; counts = None
            for seed in (56, 57):
                lin_r = np.asarray(json.loads((dest / f'{seed}-linear.json').read_text())['panels'][p]['rows'], dtype=np.float64)
                can_r = np.asarray(json.loads((dest / f'{seed}-{cand}.json').read_text())['panels'][p]['rows'], dtype=np.float64)
                if counts is None:
                    counts = lin_r[:, 0]
                assert np.array_equal(lin_r[:, 0], counts)
                deltas.append(can_r[:, 1] - lin_r[:, 1])
            d56, d57 = deltas
            mean = (d56 + d57) / 2.0
            draws = np.random.default_rng(5603).integers(len(mean), size=(20000, len(mean)))
            resampled = mean[draws].sum(axis=1) / counts[draws].sum(axis=1)
            loo = (mean.sum() - mean) / (counts.sum() - counts)
            paired[p][cand] = dict(
                byte_weighted_delta=float(mean.sum() / counts.sum()),
                equal_repo_delta=float(np.mean(mean / counts)),
                loo_range=[float(loo.min()), float(loo.max())],
                bootstrap_percentiles_2p5_97p5=np.percentile(resampled, [2.5, 97.5]).tolist(),
                both_improved=int(((d56 < 0) & (d57 < 0)).sum()),
                both_worsened=int(((d56 > 0) & (d57 > 0)).sum()),
            )

    summary = dict(warmup_steps=2, seeds=by_seed, paired_two_seed=paired)
    (dest / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(paired, indent=2), flush=True)
