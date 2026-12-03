"""Secondary descriptive readout of the frozen TRAIN panel, without a neural model.

Measures how much lexical structure is present before any trunk optimization.
Reuses the registered held positions and weighting; never changes the table.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def score(root):
    m=json.loads((root/'inputs.json').read_text());layout=m['layout']
    with np.load(root/'data.npz',allow_pickle=False) as data:
        def get(k):
            a=data[k];assert hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()==m['hashes'][k];return a
        bias=get('bias').astype(np.float64);labels=get('labels');val=get('vals').astype(np.float64)
        p=np.exp(bias);p/=p.sum();logz=np.log1p((p[labels]*np.expm1(val)).sum(1));nbytes=0;bits=np.zeros(2);hits=0;sampled=0;negative=0
        for r,(nb,n,k,wins) in enumerate(layout):
            est=np.zeros(2);seen=0
            for w in range(wins):
                x,i,y=[get(f'w{r}_{w}_{j}') for j in range(3)];left=x[i]
                bonus=(val[left]*(labels[left]==y[:,None])).sum(1);base=-np.log(p[y]);diff=logz[left]-bonus
                est+=[base.sum(),(base+diff).sum()];hits+=np.count_nonzero(bonus);seen+=len(y)
            assert seen==k
            if k:bits+=est*n/(k*np.log(2));negative+=int(est[1]<est[0])
            sampled+=seen;nbytes+=nb
    return dict(scope='descriptive held TRAIN; no neural model',bytes=nbytes,sampled_targets=sampled,
                sampled_positive_target_slots=int(hits),control_treat_bpb=(bits/nbytes).tolist(),winning_repos=negative)


if __name__=='__main__':print(json.dumps(score(Path(sys.argv[1])),indent=2))
