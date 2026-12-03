"""Matched source draws and target positions: vary only the conditioning suffix."""
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-mix-donor-breadth'
spec=importlib.util.spec_from_file_location('breadth',OLD/'run.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b);o=b.o;m=b.m


def main():
    old=json.loads((OLD/'results.json').read_text())['reports'][1];ref=json.loads((o.OLD/'results.json').read_text());info=m.d.es.auto_discover_subsets(str(m.d.ROOT));iters={s:m.docs(info,s,96,None,False) for s,w in info['weights']};sched=[s for s,w in info['weights'] for _ in range(w)]
    size=old['docs_per_source'];native,rn=o.panel(itertools.islice(m.docs(info,None,192,None,False),size),old['native']);extra,re=o.panel((next(iters[s]) for s in itertools.islice(itertools.cycle(sched),size)),old['extra'])
    held={k:[] for k in (1,2,3,4)};mask=lambda k:(1<<(8*(k+1)))-1
    for r in ref['panels']:
        s=r['raw_start'];x,rh=o.panel(m.docs(info,None,s,s+1024,True),dict(**r,argument_bytes=r['by_min_bytes']['0']['total']));assert not rh&(rn|re)
        for k in held:held[k].append(np.unique(x&mask(k),return_counts=True))
    rows=[]
    for r in old['rows']:
        rng=np.random.default_rng(r['seed']);n=native[rng.choice(len(native),850000,replace=False)];e=extra[rng.choice(len(extra),300000,replace=False)];common=np.r_[n[:700000],e[:150000]];arms=[np.r_[common,e[150000:]],np.r_[common,n[700000:]]]
        for k,panels in held.items():
            scores=[]
            for j,(q,f) in enumerate(panels):
                hi,lo=[float(-(f*np.log2(o.prob(a&mask(k),q))).sum()/f.sum()) for a in arms];scores.append(dict(extra30=hi,extra15=lo,delta=lo-hi))
                if k==4:assert scores[-1]==r['panels'][j]
            rows.append(dict(seed=r['seed'],context=k,panels=scores))
    means={k:np.mean([[p['delta'] for p in r['panels']] for r in rows if r['context']==k],axis=0).tolist() for k in held}
    print(json.dumps(dict(rows=rows,delta_means=means,scope='Same matched draws, smoothing and eligible positions at all orders. Positive delta favors .30 extra. Static TRAIN proxy; no neural BPB.'),indent=2))

if __name__=='__main__':main()
