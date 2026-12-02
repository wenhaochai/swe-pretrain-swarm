"""Aggregate finished screen: python -I -B /workspace/msar-light-screen46/summarize.py."""
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

OUT = Path(__file__).resolve().parent
stage_file = OUT.parent/'ablate_stage5_hydra46.json'
runs = json.loads((OUT/'runs.json').read_text())
stage = json.loads(stage_file.read_text())
refs = dict(h0='H0_unloop_b3_ctrl', full='H4_msar_4stream')
cells = runs['runs']
assert set(cells) == {'s2_42','s2_43','s3_42','s3_43'}
assert all(set(cell['arms']) == {'raw_only','k4_only','h0','full'} for cell in cells.values())
summary = dict(metric='Held-out judge argument BPB. Within cell: sum(nats)/ln(2)/sum(scored_bytes). Panel and overall means weight cells equally. Negative delta favors the named arm.',
               recorded_source=str(stage_file), recorded_sha256=hashlib.sha256(stage_file.read_bytes()).hexdigest(),
               caveat=runs['caveat'], per_repo_reference='Paired H0/full reruns (archived file has no repo-level scores).',
               scored_bytes_per_seed={p:runs['panels'][p]['scored_bytes'] for p in ('s2','s3')},
               recorded_bpb={a:{c:stage[k][c] for c in cells} for a,k in refs.items()}, reproducibility={}, arms={})
repo_deltas = {}
for arm in ('h0','raw_only','k4_only','full'):
    b = {c:v['arms'][arm]['bpb'] for c,v in cells.items()}
    deltas = {r:{c:n-stage[k][c] for c,n in b.items()} for r,k in refs.items()}
    result = dict(bpb=b, mean_bpb=mean(b.values()), panel_mean_bpb={}, vs_recorded={}, mean_seconds={})
    for panel in ('s2','s3'):
        result['panel_mean_bpb'][panel] = mean(v for c,v in b.items() if c.startswith(panel))
    for r,d in deltas.items():
        result['vs_recorded'][r] = dict(cells=d, mean=mean(d.values()), panel_means={p:mean(v for c,v in d.items() if c.startswith(p)) for p in ('s2','s3')}, wins=sum(v<0 for v in d.values()))
    for phase in ('train','eval','total'):
        result['mean_seconds'][phase] = mean(v['arms'][arm]['wall_seconds'][phase] for v in cells.values())
    repo_deltas[arm] = {}
    wins = {r:0 for r in ('h0','raw_only','k4_only','full')}
    for c,row in cells.items():
        data = row['arms'][arm]
        assert abs(sum(v['nats'] for v in data['repos'].values())/math.log(2)/data['scored_bytes']-data['bpb']) < 1e-13
        assert sum(v['scored_bytes'] for v in data['repos'].values()) == data['scored_bytes'] == summary['scored_bytes_per_seed'][c[:2]]
        assert len(data['repos']) == 14
        repo_deltas[arm][c] = {}
        for repo,values in data['repos'].items():
            entry = {'scored_bytes':values['scored_bytes'], 'delta_bpb':{}}
            for r in wins:
                rv = row['arms'][r]['repos'][repo]
                assert (values['scored_bytes'], values['arg_tokens']) == (rv['scored_bytes'],rv['arg_tokens'])
                delta = values['bpb']-rv['bpb']
                wins[r] += delta<0
                entry['delta_bpb'][r] = delta
            repo_deltas[arm][c][repo] = entry
    result['paired_repo_seed_wins_of_56'] = wins
    summary['arms'][arm] = result
for arm in refs:
    ds = summary['arms'][arm]['vs_recorded'][arm]['cells']
    summary['reproducibility'][arm] = dict(max_abs_bpb=max(map(abs,ds.values())), exact_cells=sum(v==0 for v in ds.values()), cells=ds)
summary['scored_byte_exposures_per_arm'] = 2 * sum(summary['scored_bytes_per_seed'].values())
for name,data in [('summary',summary),('per_repo_deltas',repo_deltas)]:
    (OUT/f'{name}.json').write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
for a,r in summary['arms'].items():
    print(a, r['mean_bpb'], {k:v['mean'] for k,v in r['vs_recorded'].items()}, r['paired_repo_seed_wins_of_56'], r['mean_seconds'])
print(summary['reproducibility'])
