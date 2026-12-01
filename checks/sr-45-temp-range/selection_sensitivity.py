"""Session resampling of completed matched_range.py diagnostics; no new model fitting."""
import argparse
import collections
import json
from pathlib import Path

import numpy as np


def scores(part, arms):
    docs = [row for row in part['per_doc'] if row['args_bytes']]
    weights = np.asarray([row['args_bytes'] for row in docs])
    bpb = np.asarray([[row['bpb'][a] for a in arms] for row in docs])
    return weights, weights[:, None] * bpb


def analyze(run, repeats=10000):
    info, record = run['diagnostic'], run['result']
    fit, confirm = info['fit'], info['confirmation']
    online = 'adaptive_1.00'
    fixed = [a for a in fit['bpb'] if a != online]
    arms = fixed + [online]
    wf, bf = scores(fit, arms)
    wc, bc = scores(confirm, arms)
    chosen = int(bf.sum(0)[:-1].argmin())
    assert fixed[chosen] == info['fit_best_fixed']
    delta_bits = bc[:, -1] - bc[:, chosen]
    delta = delta_bits.sum()/wc.sum()
    assert np.isclose(delta, record['adaptive_minus_fixed'])
    rng = np.random.default_rng((1957, record['seed']))
    def bootstrap(w, bits):
        i = rng.integers(len(w), size=(repeats, len(w)))
        return bits[i].sum(axis=1)/w[i].sum(axis=1)[:, None]
    fit_draw = bootstrap(wf, bf)
    conf_draw = bootstrap(wc, bc)
    draw_best = fit_draw[:, :-1].argmin(axis=1)
    draw_delta = conf_draw[:, -1] - conf_draw[np.arange(repeats), draw_best]
    loo = (delta_bits.sum()-delta_bits)/(wc.sum()-wc)
    return dict(seed=record['seed'], steps=record['steps'], fixed=fixed[chosen],
                delta=float(delta), joint_interval=np.quantile(draw_delta,[.025,.975]).tolist(),
                fit_choice_fraction=float(np.mean(draw_best==chosen)),
                confirm_leave_one_out=[float(loo.min()),float(loo.max())],
                fixed_selection_counts=dict(collections.Counter(fixed[k] for k in draw_best)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('diagnostics', type=Path, help='report produced by matched_range.py')
    runs = json.loads(p.parse_args().diagnostics.read_text())
    print(json.dumps([analyze(r) for r in runs], indent=2))
