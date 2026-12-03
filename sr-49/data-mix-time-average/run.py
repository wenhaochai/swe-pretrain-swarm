"""Static mixture sensitivity at uniform-time mean request probabilities."""
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def load(name,path):
    s=importlib.util.spec_from_file_location(name,HERE.parent/path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

b=load('breadth','data-mix-donor-breadth/run.py');c=load('sched','data-native-heavy-15m/check.py');o=b.o;m=b.m


def main():
    N=1000000;grid=(np.arange(10000)+.5)/10000;fractions=[]
    for folder in ('data-ref-v1-15m','data-native-heavy-15m'):
        at=c.schedule((HERE.parent/folder/'recipe/train.py').read_bytes());fractions.append(float(np.mean([at(t)[0] for t in grid])))
    area=.05/2+(.58-.30)+(.76-.58)/2  # ramp, plateau, cosine anneal
    np.testing.assert_allclose(fractions,np.array([.30,.15])*area,rtol=0,atol=1e-12)
    H,L=[round(N*f) for f in fractions];assert H==2*L and 0<L<H<N
    old=json.loads((HERE.parent/'data-mix-donor-breadth/results.json').read_text())['reports'][1];ref=json.loads((o.OLD/'results.json').read_text());info=m.d.es.auto_discover_subsets(str(m.d.ROOT));iters={s:m.docs(info,s,96,None,False) for s,w in info['weights']};sched=[s for s,w in info['weights'] for _ in range(w)]
    native,rn=o.panel(itertools.islice(m.docs(info,None,192,None,False),384),old['native']);extra,re=o.panel((next(iters[s]) for s in itertools.islice(itertools.cycle(sched),384)),old['extra']);held=[]
    for r in ref['panels']:
        start=r['raw_start'];x,rh=o.panel(m.docs(info,None,start,start+1024,True),dict(**r,argument_bytes=r['by_min_bytes']['0']['total']));assert not (re|rn)&rh;held.append(np.unique(x,return_counts=True))
    rows=[]
    for seed in (101,202,303):
        rng=np.random.default_rng(seed);n=native[rng.choice(len(native),N-L,replace=False)];e=extra[rng.choice(len(extra),H,replace=False)];common=np.r_[n[:N-H],e[:L]];arms=[np.r_[common,e[L:]],np.r_[common,n[N-H:]]];assert all(len(a)==N for a in arms)
        results=[]
        for q,f in held:
            hi,lo=[float(-(f*np.log2(o.prob(a,q))).sum()/f.sum()) for a in arms];results.append(dict(ref=hi,native_heavy=lo,delta=lo-hi))
        rows.append(dict(seed=seed,panels=results))
    ds=np.array([[s['delta'] for s in r['panels']] for r in rows]);print(json.dumps(dict(mean_request=fractions,extra_counts=[H,L],common_count=N-H+L,rows=rows,mean_delta=ds.mean(0).tolist(),gate=bool((ds>0).all()),scope='Uniform normalized member-training-time probability mapped to static transition counts. Not step-, row- or byte-weighted exposure; no queue misses, packing, ordering or neural BPB.'),indent=2))

if __name__=='__main__':main()
