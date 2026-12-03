"""Does the higher-extra result survive a larger empirical donor pool?"""
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-mix-order4'
spec=importlib.util.spec_from_file_location('order4',OLD/'run.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o);m=o.m


def main():
    orig=json.loads((OLD/'results.json').read_text());ref=json.loads((o.OLD/'results.json').read_text());info=m.d.es.auto_discover_subsets(str(m.d.ROOT));iters={s:m.docs(info,s,96,None,False) for s,w in info['weights']};sched=[s for s,w in info['weights'] for _ in range(w)]
    banks=[list(itertools.islice(m.docs(info,None,192,None,False),384)),[next(iters[s]) for s in itertools.islice(itertools.cycle(sched),384)]];assert all(len(b)==384 for b in banks)
    held=[];held_repos=set()
    for r in ref['panels']:
        s=r['raw_start'];x,rh=o.panel(m.docs(info,None,s,s+1024,True),dict(**r,argument_bytes=r['by_min_bytes']['0']['total']));held.append(np.unique(x,return_counts=True));held_repos.update(rh)
    assert [int(f.sum()) for q,f in held]==orig['held_transitions']
    reports=[]
    for size in (192,384):
        arr=[];stats=[]
        for bank,name in zip(banks,('native','extra')):
            b=bank[:size];st=dict(docs=len(b),repos=len({k for k,_ in b}),argument_bytes=sum(len(a) for _,args in b for a in args));x,rs=o.panel(b,st);assert not rs&held_repos
            if size==192:assert all(ref[name][k]==v for k,v in st.items())
            arr.append(x);stats.append(dict(**st,available_transitions=len(x)))
        rows=[]
        for r in orig['rows']:
            rng=np.random.default_rng(r['seed']);n=arr[0][rng.choice(len(arr[0]),850000,replace=False)];e=arr[1][rng.choice(len(arr[1]),300000,replace=False)]
            common=np.r_[n[:700000],e[:150000]];arms=[np.r_[common,e[150000:]],np.r_[common,n[700000:]]];scores=[]
            for j,(q,f) in enumerate(held):
                hi,lo=[float(-(f*np.log2(o.prob(a,q))).sum()/f.sum()) for a in arms];scores.append(dict(extra30=hi,extra15=lo,delta=lo-hi))
                if size==192:assert scores[-1]==r['panels'][j]
            rows.append(dict(seed=r['seed'],panels=scores))
        ds=np.array([[s['delta'] for s in row['panels']] for row in rows]);reports.append(dict(docs_per_source=size,native=stats[0],extra=stats[1],rows=rows,mean_delta=ds.mean(0).tolist(),all_favor_extra30=bool((ds>0).all())))
    print(json.dumps(dict(reports=reports,scope='Nested TRAIN donor banks. Same two held panels; new draws over larger pools, not independent replication or neural Dev BPB.'),indent=2))

if __name__=='__main__':main()
