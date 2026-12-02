"""Compare final live vs full PEMA on already measured stock CPU arms; no refit or dev data."""
import json
import sys
from pathlib import Path
from statistics import mean

records = [json.loads(Path(p).read_text()) for p in sys.argv[1:]]
assert sorted(r['seed'] for r in records) == [101, 202, 303, 404]
rows = []
for r in records:
    a = r['arms']['stock']
    assert r['steps'] == 64 and a['pema_count'] == 4
    live, avg = (a[k]['per_repo'] for k in ('live', 'pema'))
    assert live.keys() == avg.keys() and len(live) == 32
    assert all(live[k][1:] == avg[k][1:] for k in live)
    keys = sorted(live)
    # Alternate sorted hashed repo ids, not docs, to keep the two folds disjoint.
    delta = [sum(avg[k][0] - live[k][0] for k in fold) / sum(live[k][1] for k in fold)
             for fold in (keys, keys[::2], keys[1::2])]
    assert abs(delta[0] - (a['pema']['bpb'] - a['live']['bpb'])) < 1e-10
    rows.append(dict(seed=r['seed'], pema_minus_live=delta[0], fold_deltas=delta[1:],
                     repos_live_better=sum(live[k][0] < avg[k][0] for k in keys),
                     live_bpb=a['live']['bpb'], pema_bpb=a['pema']['bpb'], bytes=a['live']['bytes']))
print(json.dumps(dict(rows=rows, mean_delta=mean(row['pema_minus_live'] for row in rows),
                      scope='Post-hoc, two repository panels, four seeds, T256/D96; full PEMA only. No checkpoint selection change.'), indent=2))
