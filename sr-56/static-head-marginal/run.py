"""Run matched head-marginal arms (none vs loss_weighted vs args_only) per seed on top of --repo_norm_q 0."""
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
sampler_dir = here.parent / 'static-sampler-inversion'
sys.path.insert(0, str(long_dir)); from panel import make

repo, archive, data, dest = [Path(x).resolve() for x in sys.argv[1:5]]
seeds = [int(x) for x in sys.argv[5:]] if len(sys.argv) > 5 else [56, 57]
assert set(seeds) <= {56, 57}
dest.mkdir(exist_ok=True)
expected_long = json.loads((long_dir / 'results.json').read_text())['manifest']
expected_fit = json.loads((fit_dir / 'results.json').read_text())
expected_sampler = json.loads((sampler_dir / 'results.json').read_text())
fit_by_seed = {p['seed']: p for p in expected_fit['pairs']}
ARMS = ('none', 'loss_weighted', 'args_only')

with tempfile.TemporaryDirectory(dir='/tmp') as td:
    root = Path(td); fixture = root / 'fixture'; fixture.mkdir()
    long_manifest = make(data, fixture)
    assert long_manifest == expected_long
    for seed in seeds:
        fit = fit_by_seed[seed]
        samp_seed = expected_sampler['seeds'][str(seed)]
        tok_ref = None
        for arm in ARMS:
            out_file = dest / f'{seed}-{arm}.json'
            cmd = [sys.executable, '-IB', str(here / 'check.py'), str(repo), str(archive), str(data)]
            env = dict(os.environ, CHECK_SEED=str(seed), CHECK_ARM=arm, CHECK_FIXTURE=str(fixture))
            a = json.loads(subprocess.check_output(cmd, cwd=root, env=env))
            assert a['seed'] == seed and a['arm'] == arm
            assert all(a[k] == fit[k] for k in ('source_tokens', 'stage', 'padded', 'vocab'))
            if tok_ref is None:
                tok_ref = a['tokenizer']
            assert a['tokenizer'] == tok_ref == samp_seed['tokenizer']
            for p in ('third', 'fresh'):
                fp = expected_fit['fixture']['panels'][p]
                x = a['panels'][p]
                assert x['digest'] == fp['digest'] and x['bytes'] == fp['arg_bytes'] and len(x['rows']) == fp['held']
                assert x['arg_tokens'] == fit['panels'][p]['arg_tokens'][0]
            xl = a['panels']['long']
            assert xl['digest'] == expected_long['digest'] and xl['bytes'] == expected_long['arg_bytes'] and len(xl['rows']) == expected_long['sessions']
            if arm == 'none':
                for p in ('third', 'fresh', 'long'):
                    assert abs(a['panels'][p]['bpb'] - samp_seed['panels'][p]['no_mean_q_bpb']) < 1e-6, (seed, p, a['panels'][p]['bpb'], samp_seed['panels'][p]['no_mean_q_bpb'])
            out_file.write_text(json.dumps(a, indent=2) + '\n')
            print(seed, arm, {p: round(a['panels'][p]['bpb'], 6) for p in ('third', 'fresh', 'long')}, 'hm:', a['head_marginal'], 'ema:', a['ema_used'], flush=True)


def paired_summary(arm_a: str, arm_b: str):
    out = {}
    for p in ('third', 'fresh', 'long'):
        deltas = []; counts = None
        for seed in (56, 57):
            ra = np.asarray(json.loads((dest / f'{seed}-{arm_a}.json').read_text())['panels'][p]['rows'], dtype=np.float64)
            rb = np.asarray(json.loads((dest / f'{seed}-{arm_b}.json').read_text())['panels'][p]['rows'], dtype=np.float64)
            if counts is None:
                counts = ra[:, 0]
            assert np.array_equal(ra[:, 0], counts) and np.array_equal(rb[:, 0], counts)
            deltas.append(rb[:, 1] - ra[:, 1])
        d56, d57 = deltas
        mean = (d56 + d57) / 2.0
        draws = np.random.default_rng(5605).integers(len(mean), size=(20000, len(mean)))
        resampled = mean[draws].sum(axis=1) / counts[draws].sum(axis=1)
        loo = (mean.sum() - mean) / (counts.sum() - counts)
        out[p] = dict(
            byte_weighted_delta=float(mean.sum() / counts.sum()),
            equal_repo_delta=float(np.mean(mean / counts)),
            loo_range=[float(loo.min()), float(loo.max())],
            bootstrap_percentiles_2p5_97p5=np.percentile(resampled, [2.5, 97.5]).tolist(),
            both_improved=int(((d56 < 0) & (d57 < 0)).sum()),
            both_worsened=int(((d56 > 0) & (d57 > 0)).sum()),
            repo_total=int(len(mean)),
        )
    return out


if all((dest / f'{s}-{arm}.json').exists() for s in (56, 57) for arm in ARMS):
    by_seed = {}
    for seed in (56, 57):
        arm_data = {arm: json.loads((dest / f'{seed}-{arm}.json').read_text()) for arm in ARMS}
        base = arm_data['none']
        panels_out = {}
        for p in ('third', 'fresh', 'long'):
            r0 = np.asarray(base['panels'][p]['rows'], dtype=np.float64)
            rlw = np.asarray(arm_data['loss_weighted']['panels'][p]['rows'], dtype=np.float64)
            rao = np.asarray(arm_data['args_only']['panels'][p]['rows'], dtype=np.float64)
            assert np.array_equal(r0[:, 0], rlw[:, 0]) and np.array_equal(r0[:, 0], rao[:, 0])
            panels_out[p] = dict(
                bytes=base['panels'][p]['bytes'],
                targets=base['panels'][p]['arg_tokens'],
                multi=base['panels'][p]['multi'],
                digest=base['panels'][p]['digest'],
                none_bpb=base['panels'][p]['bpb'],
                loss_weighted_bpb=arm_data['loss_weighted']['panels'][p]['bpb'],
                args_only_bpb=arm_data['args_only']['panels'][p]['bpb'],
                delta_loss_weighted_vs_none=arm_data['loss_weighted']['panels'][p]['bpb'] - base['panels'][p]['bpb'],
                delta_args_only_vs_none=arm_data['args_only']['panels'][p]['bpb'] - base['panels'][p]['bpb'],
                repo_wins_loss_weighted_vs_none=int((rlw[:, 1] < r0[:, 1]).sum()),
                repo_wins_args_only_vs_none=int((rao[:, 1] < r0[:, 1]).sum()),
                repo_total=len(r0),
            )
        by_seed[str(seed)] = dict(
            tokenizer=base['tokenizer'],
            stage=base['stage'],
            padded=base['padded'],
            ema_used={arm: arm_data[arm]['ema_used'] for arm in ARMS},
            head_marginal={arm: arm_data[arm]['head_marginal'] for arm in ARMS},
            panels=panels_out,
        )

    paired = {
        'loss_weighted_vs_none': paired_summary('none', 'loss_weighted'),
        'args_only_vs_none': paired_summary('none', 'args_only'),
        'args_only_vs_loss_weighted': paired_summary('loss_weighted', 'args_only'),
    }
    summary = dict(warmup_steps=2, head_marginal_mass=8.0, seeds=by_seed, paired_two_seed=paired)
    (dest / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(paired, indent=2), flush=True)
