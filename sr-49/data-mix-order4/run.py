"""Compare fixed-count source mixtures on held TRAIN argument-internal predictions."""
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-argument-reuse'
spec=importlib.util.spec_from_file_location('reuse',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def panel(it,ref):
    arr=[];repos=set();docs=size=0
    for repo,args in it:
        repos.add(repo);docs+=1
        for a in args:
            size+=len(a)
            if len(a)<5:continue
            v=np.frombuffer(a,np.uint8);x=v[:-4].astype(np.int64)
            for j in range(1,5):x=(x<<8)|v[j:j+len(x)]
            assert x[0]==int.from_bytes(a[:5],'big') and x[-1]==int.from_bytes(a[-5:],'big')
            arr.append(x)
    assert docs==ref['docs'] and len(repos)==ref['repos'] and size==ref['argument_bytes']
    return np.concatenate(arr),repos


def lookup(keys,values,q):
    i=keys.searchsorted(q).clip(max=len(keys)-1);return np.where(keys[i]==q,values[i],0)


def prob(sample,q):
    keys,freq=np.unique(sample,return_counts=True);ctx,ix=np.unique(keys>>8,return_inverse=True);den=np.bincount(ix,weights=freq)
    base=(1+np.bincount((keys&255),weights=freq,minlength=256))/(len(sample)+256)
    return (lookup(keys,freq,q)+8*base[q&255])/(lookup(ctx,den,q>>8)+8)


def main():
    toy=np.array([256,256,257,515]);q=np.arange(3*256);pr=prob(toy,q)
    assert np.allclose(pr.reshape(3,256).sum(1),1) and np.isclose(pr[256],(2+8*3/260)/11)
    old=json.loads((OLD/'results.json').read_text());info=m.d.es.auto_discover_subsets(str(m.d.ROOT));iters={s:m.docs(info,s,96,None,False) for s,w in info['weights']};sched=[s for s,w in info['weights'] for _ in range(w)]
    native,rn=panel(itertools.islice(m.docs(info,None,192,None,False),192),old['native']);extra,re=panel((next(iters[s]) for s in itertools.islice(itertools.cycle(sched),192)),old['extra'])
    held=[]
    for r in old['panels']:
        s=r['raw_start'];x,rh=panel(m.docs(info,None,s,s+1024,True),dict(**r,argument_bytes=r['by_min_bytes']['0']['total']));assert not rh&(rn|re);held.append(np.unique(x,return_counts=True))
    rows=[]
    for seed in (101,202,303):
        rng=np.random.default_rng(seed);n=native[rng.choice(len(native),850000,replace=False)];e=extra[rng.choice(len(extra),300000,replace=False)]
        common=np.r_[n[:700000],e[:150000]];arms=[np.r_[common,e[150000:]],np.r_[common,n[700000:]]];assert all(len(a)==1000000 for a in arms)
        scores=[]
        for q,f in held:
            hi,lo=[float(-(f*np.log2(prob(a,q))).sum()/f.sum()) for a in arms];scores.append(dict(extra30=hi,extra15=lo,delta=lo-hi))
        rows.append(dict(seed=seed,panels=scores))
    print(json.dumps(dict(held_transitions=[int(f.sum()) for _,f in held],rows=rows,mean_delta=np.mean([[p['delta'] for p in r['panels']] for r in rows],axis=0).tolist(),gate=all(p['delta']<0 for r in rows for p in r['panels']),scope='Frozen context-count models, within-argument predictions only, pooled bits/transition; not neural BPB or scheduled loader requests.'),indent=2))

if __name__=='__main__':main()
