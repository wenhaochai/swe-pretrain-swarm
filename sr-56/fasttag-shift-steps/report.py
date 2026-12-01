"""Summarize paired full steps, excluding the two disabled updates from active totals."""
import json
from pathlib import Path
from statistics import median
import sys

for row in json.loads(Path(sys.argv[1]).read_text())['rows']:
    baseline, shifted = row['arms']
    assert row['equal'] and all(row['equal'].values())
    assert not any(t['different'] for t in row['tensors'].values())
    active = [i for i, (a, b) in enumerate(baseline['heads']) if a and b]
    assert active == [0, 1, 2, 3] and baseline['heads'][4:] == [[0, 0], [0, 0]]
    pair = [arm['timing'] for arm in (baseline, shifted)]
    steps = [t['step_ns'] for t in pair]
    sums = [sum(ns[i] for i in active) / 1e9 for ns in steps]
    ratios = [steps[0][i] / steps[1][i] for i in active]
    print(json.dumps(dict(seed=row['seed'], active_step_seconds=sums,
                          ratio_active_sums=sums[0]/sums[1], median_step_ratio=median(ratios),
                          active_wins=sum(r > 1 for r in ratios),
                          disabled_seconds=[sum(ns[4:])/1e9 for ns in steps],
                          process_seconds=[t['process_s'] for t in pair],
                          heads=baseline['heads'], tensors=row['tensors'])))
