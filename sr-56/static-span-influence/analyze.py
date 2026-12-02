"""Describe repository sensitivity conditional on the two fitted seed pairs."""
import json
from pathlib import Path
import sys

import numpy as np


def analyze(arms, ref, panel):
    fixture = ref['fixture']['panels'][panel]
    counts = None
    deltas = []
    for fit in ref['pairs']:
        bits = []
        for fraction, arm in [(0.1, 'control'), (0.0, 'no_repeat')]:
            run = json.loads((arms / f"{fit['seed']}-{fraction}.json").read_text())
            assert run['seed'] == fit['seed'] and run['tc_frac'] == fraction
            assert all(run[k] == fit[k] for k in ('source_tokens', 'stage', 'padded', 'vocab'))
            x = run['panels'][panel]
            assert x['digest'] == fixture['digest'] and x['bytes'] == fixture['arg_bytes']
            n, b = np.asarray(x['rows'], dtype=np.float64).T
            assert len(n) == fixture['held'] and (n > 0).all() and n.sum() == x['bytes']
            if counts is None:
                counts = n
            assert np.array_equal(n, counts) and abs(b.sum() - x['bits']) < 1e-6
            assert abs(b.sum()/n.sum() - fit['panels'][panel][arm]) < 1e-9
            bits.append(b)
        deltas.append(bits[1] - bits[0])
    a, b = deltas
    mean = (a + b)/2
    # A repository's two seed measurements always stay together during resampling.
    draws = np.random.default_rng(5601).integers(len(mean), size=(20000, len(mean)))
    resampled = mean[draws].sum(axis=1) / counts[draws].sum(axis=1)
    loo = (mean.sum() - mean)/(counts.sum() - counts)
    return dict(repositories=len(mean), arg_bytes=int(counts.sum()),
                byte_weighted_delta=mean.sum()/counts.sum(), equal_repo_delta=np.mean(mean/counts),
                equal_repo_by_seed=[np.mean(d/counts) for d in deltas],
                loo_range=[loo.min(), loo.max()], bootstrap_percentiles_2p5_97p5=np.percentile(resampled, [2.5, 97.5]).tolist(),
                both_improved=int(((a < 0) & (b < 0)).sum()), both_worsened=int(((a > 0) & (b > 0)).sum()),
                either_tied=int(((a == 0) | (b == 0)).sum()))


if __name__ == '__main__':
    expected = Path(__file__).resolve().parents[1] / 'static-span-fit-confirm/results.json'
    ref = json.loads(expected.read_text())
    print(json.dumps({p: analyze(Path(sys.argv[1]), ref, p) for p in ('third', 'fresh')}, indent=2))
