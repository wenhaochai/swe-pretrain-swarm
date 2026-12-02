"""Does the location of the extra loss weight matter at fixed weight mass?

Reuses the original train-only fit sample. Evaluate first and later calls in the
same held-out repo partition; no sampled text, tensors or fitted weights leave this run.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent))
from probe_loss_weight import fit_model, split_samples, measure, windows


def later_probe(count):
    result = []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            repo = row.get('repo_key') or row.get('repo')
            if not repo or hashlib.sha256(repo.encode()).digest()[0] % 4 != 0:
                continue
            # Pick the last eligible call only when it differs from the first.
            items = iter(windows(row['text'], 128))
            first = next(items, None)
            last = None
            for last in items:
                pass
            if last is not None and not (last[1] == first[1] and torch.equal(last[0], first[0])):
                result.append(last)
            if len(result) == count:
                return result
    raise RuntimeError('not enough later calls')


def fit(data, probes, seed, arm):
    weight, shift = {'uniform': (1., False), 'shift': (2., True), 'args': (2., False)}[arm]
    model = fit_model(data, seed, weight, shift=shift)
    return [measure(model, p) for p in probes]


def main():
    torch.set_num_threads(1)
    data, first, _ = split_samples()
    probes = [first, later_probe(len(first))]
    print(json.dumps({'probe_bytes':[sum(len(ids)-s for ids,s in p) for p in probes]}), flush=True)
    for seed in (5605,5606,5607):
        order = torch.randperm(len(data), generator=torch.Generator().manual_seed(seed)).tolist()
        ordered = [data[i] for i in order]
        result = {arm:fit(ordered, probes, seed, arm) for arm in ('uniform','shift','args')}
        assert all(math.isfinite(x) for pair in result.values() for x in pair)
        print(json.dumps(dict(seed=seed, **result)), flush=True)


if __name__ == '__main__':
    main()
