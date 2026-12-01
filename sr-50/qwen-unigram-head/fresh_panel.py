"""Local research only: select first appearances using TRAIN repository metadata."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('out',type=Path); p.add_argument('--start',type=int,required=True); p.add_argument('--repos',type=int,required=True)
a=p.parse_args(); assert a.start>=0 and a.repos>0
seen=set(); indices=[]
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for i,line in enumerate(f):
        key=json.loads(line).get('repo_key')
        if not key or key in seen: continue
        seen.add(key)
        if i>=a.start:
            indices.append(i)
            if len(indices)==a.repos: break
assert len(indices)==a.repos
a.out.mkdir(); np.save(a.out/'eval_ids.npy',np.array(indices,dtype=np.int64))
print(f'selected {len(indices)} previously unseen TRAIN repositories')
