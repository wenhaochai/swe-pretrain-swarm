"""Summarize seed records without loading tokenizer, panels, weights, or text."""
import json, math, random, statistics, sys
from pathlib import Path

records = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert len(records) == 2 and {r['seed'] for r in records} == {505, 606}
assert len({r['prep']['eval_call_hash'] for r in records}) == 1
assert len({r['prep']['split_hash'] for r in records}) == 1
assert len({r['prep']['tokenizer_hash'] for r in records}) == 2
for key in ('scan','excluded_hash','fit_repo_hash','fit_pool_hash','scored_repos','scored_calls'):
    assert records[0]['prep'][key]==records[1]['prep'][key]
for r in records:
    assert r['steps']==64 and r['prep']['scored_repos']>=24 and not any(r['prep']['overlaps'].values())
    assert len(set(r['batch_stream_sha256'].values()))==1 and all(a['pema_count']==4 for a in r['arms'].values())
summary = {}
for endpoint in ('pema', 'live'):
    comparisons, rows = [], []
    for r in records:
        a, b = (r['arms'][n] for n in ('stock', 'block9'))
        left, right = a[endpoint], b[endpoint]
        assert left['bytes'] == right['bytes'] and left['targets'] == right['targets']
        per = {}
        for repo, (bits, size, count) in left['per_repo'].items():
            cbits, csize, ccount = right['per_repo'][repo]
            assert (size, count) == (csize, ccount)
            per[repo] = (cbits-bits, size)
        rows.append(per)
        comparisons.append(dict(seed=r['seed'], stock=left['bpb'], block9=right['bpb'],
                                delta=right['bpb']-left['bpb'], bytes=left['bytes'],
                                targets=left['targets'], repos_improved=sum(x[0]<0 for x in per.values()),
                                stock_s=a['train_seconds'], block9_s=b['train_seconds']))
    keys = sorted(rows[0]); assert keys == sorted(rows[1]); rng = random.Random(81462)
    ratios = []
    for _ in range(10000):
        chosen = rng.choices(keys, k=len(keys))
        ratios.append(statistics.mean(sum(row[k][0] for k in chosen)/sum(row[k][1] for k in chosen) for row in rows))
    ratios.sort()
    summary[endpoint] = dict(comparisons=comparisons, mean_delta=statistics.mean(c['delta'] for c in comparisons),
                             descriptive_repo_bootstrap95=[ratios[249],ratios[9749]])
a = sum(r['arms']['stock']['train_seconds'] for r in records)
b = sum(r['arms']['block9']['train_seconds'] for r in records)
summary['train_time_change_pct'] = (b/a-1)*100
summary['retain'] = all(c['delta']<0 for c in summary['pema']['comparisons']) and summary['pema']['mean_delta']<=-.005
summary['retention_rule']='Both seed PEMA deltas < 0 and arithmetic mean delta <= -0.005 bits/byte (block9 minus stock).'
summary['scan_function']='select_confirmation_rows(base, dec) in run.py; two bounded train-only scans. First replay both earlier pool-selection functions, then exclude every keyed repo through their dynamic stopping row. Take first 256 later keyed nonexcluded roundtrip-valid sessions within 4096 total rows, 1 GiB inflated in second scan and 16 MiB/line; fail closed. Shuffle sorted new repos with Random(7841); reserve first 32. Score up to two complete short argument spans from first eligible session per held repo, per original screen.'
summary['panel']={k:records[0]['prep'][k] for k in ('scan','excluded_repos','excluded_hash','fit_pool_docs','fit_pool_repos','fit_pool_hash','fit_repo_hash','heldout_repos','split_hash','scored_repos','scored_calls','eval_call_hash','overlaps')}
summary['worker_seconds']={r['seed']:r['wall_seconds'] for r in records}
print(json.dumps(summary, indent=2))
