"""Fit only the new arm; pair it with both checked controls from 9078a8d1."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('controls', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    here = Path(__file__).resolve().parent
    study = here.parent / 'native-late-transfer'
    published = read(study / 'results.json')[a.seed]
    dirs = [a.controls / f'{a.seed}-{name}' for name in ('ungated', 'gated')]
    a.out.mkdir(exist_ok=True)
    dirs.append(a.out / f'{a.seed}-gated_kvconv')
    subprocess.run([sys.executable, '-IB', str(study / 'train_score.py'), str(here / 'recipe'), str(a.seed), str(dirs[-1])], check=True)
    stats = [read(d / 'stats.json') for d in dirs]
    assert all(s['digest'] == stats[0]['digest'] and (s['seed'], s['updates'], s['input_tokens']) == (a.seed, 128, 16384) for s in stats)
    rows = [np.asarray(read(d / 'rows.json')) for d in dirs]
    assert all(np.array_equal(r[:, :2], rows[0][:, :2]) for r in rows)
    nb = rows[0][:, 0]
    scores = [r[:, 2].sum() / nb.sum() for r in rows]
    assert scores[:2] == published['bpb']
    ix = np.random.default_rng(49).integers(len(nb), size=(5000, len(nb)))
    contrasts = {}
    for base, name in enumerate(('ungated', 'attention_only')):
        diff = rows[2][:, 2] - rows[base][:, 2]
        contrasts[name] = dict(delta=diff.sum()/nb.sum(), wins=int((diff<0).sum()), interval=np.quantile(diff[ix].sum(1)/nb[ix].sum(1), [.025,.975]).tolist())
    report = dict(seed=a.seed, updates=128, input_tokens=16384, argument_bytes=int(nb.sum()), argument_targets=int(rows[0][:,1].sum()), repos=len(nb), bpb=dict(zip(('ungated','attention_only','gated_kvconv'),scores)), gated_kvconv_minus=contrasts)
    with (a.out / f'seed{a.seed}.json').open('x') as f:
        json.dump(report, f, indent=2); f.write('\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
