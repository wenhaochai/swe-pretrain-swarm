"""Check both merged artifacts and downstream replay equality before summarizing timings."""
import argparse,json
from pathlib import Path
from statistics import median
p=argparse.ArgumentParser();p.add_argument('logs',type=Path);a=p.parse_args()
rows=[]
for seed in (56,57):
    prior=None
    for rep in (1,2):
        runs=[[json.loads(l) for l in (a.logs/f'rmerge-{rep}-{seed}-{arm}.log').read_text().splitlines()] for arm in ('parent','range')]
        (xr,r),(xc,c)=runs
        assert xr==xc and len(xr['losses'])==8 and all(r[k]==c[k] for k in ('tokens','digest','bounds','input_per_worker'))
        assert prior is None or prior==(xr,r['digest']);prior=(xr,r['digest'])
        rows.append(dict(seed=seed,rep=rep,parent=r,candidate=c,replay=xr,stage_ratio=r['seconds']/c['seconds'],merge_ratio=r['merge_only']/c['merge_only']))
iso=json.loads((a.logs/'rmerge-isolated.log').read_text());assert iso['edge_checks'] and len(iso['seconds'][0])==len(iso['seconds'][1])==6
print(json.dumps(dict(pairs=rows,isolated=iso,isolated_paired_ratio=median(x/y for x,y in zip(*iso['seconds'])),stage_paired_ratio=median(x['stage_ratio'] for x in rows),merge_paired_ratio=median(x['merge_ratio'] for x in rows)),indent=2))
