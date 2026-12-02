"""Run seed-57 confirmation on the fixed longer-argument panel and pair with seed 56."""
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
sys.path.insert(0, str(long_dir)); from panel import make

repo, data, control, no_repeat, seed56_dir, dest = [Path(x).resolve() for x in sys.argv[1:]]
expected_long = json.loads((long_dir / 'results.json').read_text())
expected_fit = json.loads((fit_dir / 'results.json').read_text())
fit_by_seed = {p['seed']: p for p in expected_fit['pairs']}
third_digest = expected_fit['fixture']['panels']['third']['digest']
third_bytes = expected_fit['fixture']['panels']['third']['arg_bytes']


def check_seed_arm(run, seed, idx, arm, manifest):
    fit = fit_by_seed[seed]
    assert run['seed'] == seed and run['arm'] == arm
    assert all(run[k] == fit[k] for k in ('source_tokens', 'stage', 'padded', 'vocab'))
    t = run['panels']['third']
    assert t['digest'] == third_digest and t['bytes'] == third_bytes
    assert abs(t['bpb'] - fit['panels']['third'][arm]) < 1e-9
    assert t['arg_tokens'] == fit['panels']['third']['arg_tokens'][idx]
    assert t['checks'] == fit['panels']['third']['checks'][idx]
    x = run['panels']['long']
    assert x['digest'] == manifest['digest'] and x['bytes'] == manifest['arg_bytes'] and len(x['rows']) == manifest['sessions']
    return x


dest.mkdir()
s56 = {}
for idx, arm in enumerate(('control', 'no_repeat')):
    r56 = json.loads((seed56_dir / f'{arm}.json').read_text())
    x56 = check_seed_arm(r56, 56, idx, arm, expected_long['manifest'])
    assert all(x56[k] == v for k, v in expected_long['arms'][arm].items())
    s56[arm] = x56

s57 = {}; tok57 = {}
with tempfile.TemporaryDirectory() as td:
    root = Path(td); fixture = root / 'fixture'; fixture.mkdir(); manifest = make(data, fixture)
    assert manifest == expected_long['manifest']
    for idx, (arm, archive) in enumerate([('control', control), ('no_repeat', no_repeat)]):
        cmd = [sys.executable, '-IB', str(here / 'check.py'), str(repo), str(archive), str(data)]
        env = dict(os.environ, CHECK_ARM=arm, CHECK_SEED='57', CHECK_FIXTURE=str(fixture))
        r57 = json.loads(subprocess.check_output(cmd, cwd=root, env=env))
        x57 = check_seed_arm(r57, 57, idx, arm, manifest)
        (dest / f'57-{arm}.json').write_text(json.dumps(r57, indent=2) + '\n')
        s57[arm] = x57; tok57[arm] = r57['tokenizer']
        print('57', arm, x57['bpb'], flush=True)

counts = None; deltas = []
for pair in (s56, s57):
    c_n, c_b = np.asarray(pair['control']['rows'], dtype=np.float64).T
    n_n, n_b = np.asarray(pair['no_repeat']['rows'], dtype=np.float64).T
    assert np.array_equal(c_n, n_n) and (c_n > 0).all() and int(c_n.sum()) == expected_long['manifest']['arg_bytes']
    if counts is None:
        counts = c_n
    assert np.array_equal(c_n, counts)
    deltas.append(n_b - c_b)

d56, d57 = deltas
mean = (d56 + d57) / 2.0
draws = np.random.default_rng(5602).integers(len(mean), size=(20000, len(mean)))
resampled = mean[draws].sum(axis=1) / counts[draws].sum(axis=1)
loo = (mean.sum() - mean) / (counts.sum() - counts)
strip = lambda row: {f: v for f, v in row.items() if f != 'rows'}
summary = dict(
    manifest=expected_long['manifest'],
    seed56=dict(
        arms={k: strip(v) for k, v in s56.items()},
        delta=s56['no_repeat']['bpb'] - s56['control']['bpb'],
        repo_wins=int((d56 < 0).sum()),
    ),
    seed57=dict(
        tokenizers=tok57,
        stage=fit_by_seed[57]['stage'],
        padded=fit_by_seed[57]['padded'],
        arms={k: strip(v) for k, v in s57.items()},
        delta=s57['no_repeat']['bpb'] - s57['control']['bpb'],
        repo_wins=int((d57 < 0).sum()),
    ),
    paired_two_seed=dict(
        repositories=len(mean),
        arg_bytes=int(counts.sum()),
        byte_weighted_delta=float(mean.sum() / counts.sum()),
        equal_repo_delta=float(np.mean(mean / counts)),
        equal_repo_by_seed=[float(np.mean(d / counts)) for d in deltas],
        loo_range=[float(loo.min()), float(loo.max())],
        bootstrap_percentiles_2p5_97p5=np.percentile(resampled, [2.5, 97.5]).tolist(),
        both_improved=int(((d56 < 0) & (d57 < 0)).sum()),
        both_worsened=int(((d56 > 0) & (d57 > 0)).sum()),
        either_tied=int(((d56 == 0) | (d57 == 0)).sum()),
    ),
)
(dest / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary['paired_two_seed'], indent=2), flush=True)
