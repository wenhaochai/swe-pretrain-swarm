"""Check partition coverage and compare saved arm logs. No tokenizer/checkpoint needed."""
import argparse,json,sys
from pathlib import Path
from statistics import median
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent)); from balanced import token_bounds
p=argparse.ArgumentParser();p.add_argument('logs',type=Path);a=p.parse_args(); rng=np.random.default_rng(5601)
for i in range(1000):
    n=int(rng.integers(1,130)); w=int(rng.integers(1,n+1)); lengths=rng.integers(0,10,n)
    if i%3!=0:lengths[:]=0
    if i%3==2:lengths[rng.integers(n)]=10**9
    b=token_bounds(lengths,w);assert len(b)==w+1 and b[0]==0 and b[-1]==n and np.all(b[1:]>b[:-1])
rows=[];replays=[]
for s in (56,57):
    expected=None
    for rep in (1,2):
        ref,can=[json.loads((a.logs/f'balanced-{s}-{rep}-{arm}.log').read_text()) for arm in ('count','tokens')];assert ref['digest']==can['digest'] and ref['tokens']==can['tokens']
        expected=expected or ref['digest']; assert expected==ref['digest'];rows.append(dict(rep=rep,ref=ref,can=can,ratio=ref['seconds']/can['seconds']))
    x,y=[[json.loads(l) for l in (a.logs/f'balreplay-{s}-{arm}.log').read_text().splitlines()] for arm in ('count','tokens')];assert x[0]==y[0] and len(x[0]['losses'])==8 and x[1]['digest']==y[1]['digest']==expected;replays.append(dict(seed=s,**x[0]))
print(json.dumps(dict(partition_tests=1000,rows=rows,median_ratio=median(r['ratio'] for r in rows),replay=replays),indent=2))
