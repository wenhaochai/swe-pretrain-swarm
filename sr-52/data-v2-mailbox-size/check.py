"""Measure stream payload bytes and the consequence of permanent per-source detachment."""
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'))
import extra_stream as es


def panel(info,sub):
    sizes=[]
    for rank in range(8):
        stream=es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=rank,world=8,discovered_info=info)
        with closing(stream._iter_subset_docs(sub)) as records:
            sizes.append([len(s.encode('utf-8')) for s in islice(records,16)])
    a=np.asarray(sizes);assert a.shape==(8,16) and np.all(a>0)
    rows=[]
    for kib in (64,256,1024,4096):
        fits=a<=kib*1024; sent=np.logical_and.accumulate(fits,axis=1);assert np.all(sent<=fits)
        rows.append(dict(kib=kib,fit=int(fits.sum()),sent=int(sent.sum()),detaches=int((~fits.all(axis=1)).sum()),passed=bool(fits.mean()>=.99 and sent.mean()>=.95)))
    return dict(n=a.size,quantiles_bytes=np.quantile(a,[.5,.95,.99,1.],method='higher').tolist(),rows=rows)


if __name__=='__main__':
    info=es.auto_discover_subsets('/data/train');subs=sorted(info['weights'],key=lambda x:(-x[1],x[0]))[:4];assert len(subs)==4
    for p,(s,w) in enumerate(subs):print(json.dumps(dict(panel=p,weight=w,**panel(info,s))),flush=True)
