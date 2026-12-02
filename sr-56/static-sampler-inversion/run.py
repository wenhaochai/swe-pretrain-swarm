"""Run matched legacy vs no_mean_q selection-plan arms per seed and summarize once both seeds exist."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

here = Path(__file__).resolve().parent
long_dir = here.parent / 'static-long-args'
fit_dir = here.parent / 'static-span-fit-confirm'
air_dir = here.parent / 'static-air-decay'
sys.path.insert(0, str(long_dir)); from panel import make

repo, archive, data, dest = [Path(x).resolve() for x in sys.argv[1:5]]
seeds = [int(x) for x in sys.argv[5:]] if len(sys.argv) > 5 else [56, 57]
assert set(seeds) <= {56, 57}
dest.mkdir(exist_ok=True)
expected_long = json.loads((long_dir / 'results.json').read_text())['manifest']
expected_fit = json.loads((fit_dir / 'results.json').read_text())
expected_air = json.loads((air_dir / 'results.json').read_text())
fit_by_seed = {p['seed']: p for p in expected_fit['pairs']}

with tempfile.TemporaryDirectory(dir='/tmp') as td:
    root = Path(td); fixture = root / 'fixture'; fixture.mkdir()
    long_manifest = make(data, fixture)
    assert long_manifest == expected_long
    for seed in seeds:
        fit = fit_by_seed[seed]
        air_seed = expected_air['seeds'][str(seed)]
        tok_ref = None
        for arm in ('legacy', 'no_mean_q'):
            out_file = dest / f'{seed}-{arm}.json'
            cmd = [sys.executable, '-IB', str(here / 'check.py'), str(repo), str(archive), str(data)]
            env = dict(os.environ, CHECK_SEED=str(seed), CHECK_ARM=arm, CHECK_FIXTURE=str(fixture))
            a = json.loads(subprocess.check_output(cmd, cwd=root, env=env))
            assert a['seed'] == seed and a['arm'] == arm
            assert all(a[k] == fit[k] for k in ('source_tokens', 'stage', 'padded', 'vocab'))
            if tok_ref is None:
                tok_ref = a['tokenizer']
            assert a['tokenizer'] == tok_ref == air_seed['tokenizer']
            for p in ('third', 'fresh'):
                fp = expected_fit['fixture']['panels'][p]
                x = a['panels'][p]
                assert x['digest'] == fp['digest'] and x['bytes'] == fp['arg_bytes'] and len(x['rows']) == fp['held']
                assert x['arg_tokens'] == fit['panels'][p]['arg_tokens'][0]
                if arm == 'legacy':
                    assert abs(x['bpb'] - air_seed['panels'][p]['linear_bpb']) < 1e-6
            xl = a['panels']['long']
            assert xl['digest'] == expected_long['digest'] and xl['bytes'] == expected_long['arg_bytes'] and len(xl['rows']) == expected_long['sessions']
            out_file.write_text(json.dumps(a, indent=2) + '\n')
            print(seed, arm, {p: round(a['panels'][p]['bpb'], 6) for p in ('third', 'fresh', 'long')}, 'ema:', a['ema_used'], flush=True)

if all((dest / f'{s}-{arm}.json').exists() for s in (56, 57) for arm in ('legacy', 'no_mean_q')):
    by_seed = {}
    for seed in (56, 57):
        leg = json.loads((dest / f'{seed}-legacy.json').read_text())
        fix = json.loads((dest / f'{seed}-no_mean_q.json').read_text())
        assert leg['tokenizer'] == fix['tokenizer']
        panels_out = {}
        for p in ('third', 'fresh', 'long'):
            lr = np.asarray(leg['panels'][p]['rows'], dtype=np.float64)
            fr = np.asarray(fix['panels'][p]['rows'], dtype=np.float64)
            assert np.array_equal(lr[:, 0], fr[:, 0])
            assert leg['panels'][p]['arg_tokens'] == fix['panels'][p]['arg_tokens']
            panels_out[p] = dict(
                bytes=leg['panels'][p]['bytes'],
                targets=leg['panels'][p]['arg_tokens'],
                multi=leg['panels'][p]['multi'],
                digest=leg['panels'][p]['digest'],
                legacy_bpb=leg['panels'][p]['bpb'],
                no_mean_q_bpb=fix['panels'][p]['bpb'],
                delta_vs_legacy=fix['panels'][p]['bpb'] - leg['panels'][p]['bpb'],
                repo_wins_vs_legacy=int((fr[:, 1] < lr[:, 1]).sum()),
                repo_total=len(lr),
            )
        by_seed[str(seed)] = dict(
            tokenizer=leg['tokenizer'],
            stage=leg['stage'],
            padded=leg['padded'],
            ema_used=dict(legacy=leg['ema_used'], no_mean_q=fix['ema_used']),
            selection_slice_diag=dict(legacy=leg['selection_slice_diag'], no_mean_q=fix['selection_slice_diag']),
            panels=panels_out,
        )

    paired = {}
    for p in ('third', 'fresh', 'long'):
        deltas = []; counts = None
        for seed in (56, 57):
            lr = np.asarray(json.loads((dest / f'{seed}-legacy.json').read_text())['panels'][p]['rows'], dtype=np.float64)
            fr = np.asarray(json.loads((dest / f'{seed}-no_mean_q.json').read_text())['panels'][p]['rows'], dtype=np.float64)
            if counts is None:
                counts = lr[:, 0]
            assert np.array_equal(lr[:, 0], counts)
            deltas.append(fr[:, 1] - lr[:, 1])
        d56, d57 = deltas
        mean = (d56 + d57) / 2.0
        draws = np.random.default_rng(5604).integers(len(mean), size=(20000, len(mean)))
        resampled = mean[draws].sum(axis=1) / counts[draws].sum(axis=1)
        loo = (mean.sum() - mean) / (counts.sum() - counts)
        paired[p] = dict(
            byte_weighted_delta=float(mean.sum() / counts.sum()),
            equal_repo_delta=float(np.mean(mean / counts)),
            loo_range=[float(loo.min()), float(loo.max())],
            bootstrap_percentiles_2p5_97p5=np.percentile(resampled, [2.5, 97.5]).tolist(),
            both_improved=int(((d56 < 0) & (d57 < 0)).sum()),
            both_worsened=int(((d56 > 0) & (d57 > 0)).sum()),
            repo_total=int(len(mean)),
        )

    summary = dict(warmup_steps=2, seeds=by_seed, paired_two_seed=paired)
    (dest / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(paired, indent=2), flush=True)
