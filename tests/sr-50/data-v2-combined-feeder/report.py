"""Summarize a completed ABBA block. Store aggregates only, not token/window hashes."""
from collections import Counter
from statistics import mean
from pathlib import Path
import sys,json

root,out=map(Path,sys.argv[1:]); runs=[json.loads((root/f'{i}.json').read_bytes()) for i in range(1,5)]
pins=[r['arm'] for r in runs];assert pins==['bytejoin','both','both','bytejoin'] and len({r['train_sha256'] for r in runs})==1
report={}
for rank in ('2','5'):
    trials=[r['ranks'][rank] for r in runs];win=[r['ordered_windows'] for r in trials];assert all(len(h)==64 for h in win)
    # Compare repeats as well as adjacent matched pairs. Counter intersection preserves multiplicity.
    pairs={}
    for a,b in ((0,3),(1,2),(0,1),(2,3)):
        pairs[f'{a+1}-{b+1}']=dict(same_position=sum(x==y for x,y in zip(win[a],win[b])),multiset_overlap=sum((Counter(win[a]) & Counter(win[b])).values()))
    timing={}
    for k in ('cpu','wall'):
        v=[t[k] for t in trials];A=mean((v[0],v[3]));B=mean(v[1:3]);timing[k]=dict(abba=v,bytejoin_mean=A,combined_mean=B,change_percent=100*(B/A-1))
    report[rank]=dict(timing=timing,pairs=pairs,eligible_role_counts=[t['eligible_categories'] for t in trials])
with out.open('x') as f:json.dump(dict(order=pins,ranks=report),f,indent=2);f.write('\n')
print(json.dumps({k:[r['timing'],r['pairs']] for k,r in report.items()},indent=2))
