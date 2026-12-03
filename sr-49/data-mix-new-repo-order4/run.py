"""Test the frozen schedule-mean donor draws on previously unscored held TRAIN repos."""
from collections import defaultdict
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
source=HERE.parent/'data-mix-time-average'
spec=importlib.util.spec_from_file_location('avg',source/'run.py');avg=importlib.util.module_from_spec(spec);spec.loader.exec_module(avg)
o,m=avg.o,avg.m

def main():
    prior=json.loads((source/'results.json').read_text());H,L=prior['extra_counts'];N=1000000
    old=json.loads((HERE.parent/'data-mix-donor-breadth/results.json').read_text())['reports'][1]
    info=m.d.es.auto_discover_subsets(str(m.d.ROOT));iters={s:m.docs(info,s,96,None,False) for s,w in info['weights']};sched=[s for s,w in info['weights'] for _ in range(w)]
    native,rn=o.panel(itertools.islice(m.docs(info,None,192,None,False),384),old['native']);extra,re=o.panel((next(iters[s]) for s in itertools.islice(itertools.cycle(sched),384)),old['extra'])
    excluded=rn|re;panels=json.loads((o.OLD/'results.json').read_text())['panels']
    for r in panels:
        start=r['raw_start'];excluded.update(k for k,args in m.docs(info,None,start,start+1024,True))
    start=max(r['raw_start'] for r in panels)+1024;groups=defaultdict(list);skipped=0
    for k,args in m.docs(info,None,start,start+2048,True):
        if k in excluded:skipped+=1;continue
        groups[k].append((k,args))
    assert groups and not excluded.intersection(groups);arrays=[]
    for docs in groups.values():
        size=sum(len(a) for _,args in docs for a in args);x,rs=o.panel(docs,dict(docs=len(docs),repos=1,argument_bytes=size));arrays.append(x)
    q,inv=np.unique(np.concatenate(arrays),return_inverse=True);ns=list(map(len,arrays));bounds=np.r_[0,np.cumsum(ns)[:-1]];rows=[]
    for r in prior['rows']:
        seed=r['seed'];rng=np.random.default_rng(seed);n=native[rng.choice(len(native),N-L,replace=False)];e=extra[rng.choice(len(extra),H,replace=False)];common=np.r_[n[:N-H],e[:L]];arms=[np.r_[common,e[L:]],np.r_[common,n[N-H:]]];assert len(common)==prior['common_count'] and all(len(a)==N for a in arms)
        hi,lo=[-np.log2(o.prob(a,q)) for a in arms];d=(lo-hi)[inv];by=np.add.reduceat(d,bounds)/ns;assert np.isclose(np.average(by,weights=ns),d.mean());rows.append(dict(seed=seed,pooled=float(d.mean()),equal_repo=float(by.mean()),repos_favor_high=int((by>0).sum())))
    print(json.dumps(dict(raw_start=start,raw_count=2048,skipped_seen_docs=skipped,docs=sum(map(len,groups.values())),repos=len(groups),transitions=sum(ns),rows=rows,gate=all(r['pooled']>0 and r['equal_repo']>0 for r in rows),scope='Low-extra minus high-extra held TRAIN bits/transition, using the same schedule-average donor draws. No GPU exposure measurement or official dev scoring.'),indent=2))

if __name__=='__main__':main()
