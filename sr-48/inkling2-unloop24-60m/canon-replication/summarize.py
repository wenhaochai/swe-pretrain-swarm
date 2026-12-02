"""Summarize seed records without loading tokenizer, panels, weights, or text."""
import json, math, random, statistics, sys
from pathlib import Path

records = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert len(records) == 2 and {r['seed'] for r in records} == {101, 202}
assert len({r['prep']['eval_call_hash'] for r in records}) == 1
assert len({r['prep']['split_hash'] for r in records}) == 1
summary = {}
for endpoint in ('pema', 'live'):
    comparisons, rows = [], []
    for r in records:
        a, b = (r['arms'][n] for n in ('stock', 'canon'))
        left, right = a[endpoint], b[endpoint]
        assert left['bytes'] == right['bytes'] and left['targets'] == right['targets']
        per = {}
        for repo, (bits, size, count) in left['per_repo'].items():
            cbits, csize, ccount = right['per_repo'][repo]
            assert (size, count) == (csize, ccount)
            per[repo] = (cbits-bits, size)
        rows.append(per)
        comparisons.append(dict(seed=r['seed'], stock=left['bpb'], canon=right['bpb'],
                                delta=right['bpb']-left['bpb'], bytes=left['bytes'],
                                targets=left['targets'], repos_improved=sum(x[0]<0 for x in per.values()),
                                stock_s=a['train_seconds'], canon_s=b['train_seconds']))
    keys = sorted(rows[0]); assert keys == sorted(rows[1]); rng = random.Random(81462)
    ratios = []
    for _ in range(10000):
        chosen = rng.choices(keys, k=len(keys))
        ratios.append(statistics.mean(sum(row[k][0] for k in chosen)/sum(row[k][1] for k in chosen) for row in rows))
    ratios.sort()
    summary[endpoint] = dict(comparisons=comparisons, mean_delta=statistics.mean(c['delta'] for c in comparisons),
                             descriptive_repo_bootstrap95=[ratios[249],ratios[9749]])
a = sum(r['arms']['stock']['train_seconds'] for r in records)
b = sum(r['arms']['canon']['train_seconds'] for r in records)
summary['train_time_change_pct'] = (b/a-1)*100
print(json.dumps(summary, indent=2))
