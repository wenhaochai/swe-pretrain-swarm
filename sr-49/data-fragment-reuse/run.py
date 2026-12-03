"""Equal sampled donor offsets, aligned held blocks. No corpora or indices persisted."""
from collections import Counter
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-argument-reuse'
spec=importlib.util.spec_from_file_location('reuse',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
K=32;N=1000000


def index(it,ref):
    docs=list(itertools.islice(it,192));repos={r for r,_ in docs};args=[a for _,row in docs for a in row]
    assert len(docs)==ref['docs'] and len(repos)==ref['repos'] and sum(map(len,args))==ref['argument_bytes'] and len(set(args))==ref['distinct_arguments']
    ends=np.cumsum([max(0,len(a)-K+1) for a in args]);total=int(ends[-1]);assert total>=N
    pos=np.sort(np.random.default_rng(4915).choice(total,N,replace=False));lo=last=0;bank=set()
    for a,end in zip(args,ends):
        hi=int(pos.searchsorted(end));bank.update(a[i:i+K] for i in (pos[lo:hi]-last).tolist());last=int(end);lo=hi
    assert lo==N and all(len(k)==K for k in bank)
    return repos,bank,dict(available=total,sampled=N,distinct=len(bank))


def main():
    old=json.loads((OLD/'results.json').read_text());info=m.d.es.auto_discover_subsets(str(m.d.ROOT));iters={s:m.docs(info,s,96,None,False) for s,w in info['weights']};sched=[s for s,w in info['weights'] for _ in range(w)]
    rn,native,sn=index(m.docs(info,None,192,None,False),old['native']);re,extra,se=index((next(iters[s]) for s in itertools.cycle(sched)),old['extra'])
    rows=[]
    for ref in old['panels']:
        start=ref['raw_start'];counts=Counter();repos=set();n=total=0
        for k,args in m.docs(info,None,start,start+1024,True):
            repos.add(k);n+=1
            for a in args:
                total+=len(a)
                for i in range(0,len(a)-K+1,K):
                    x=a[i:i+K];counts[(x in native,x in extra)]+=1
        assert len(repos)==ref['repos'] and n==ref['docs'] and not repos&(re|rn) and total==ref['by_min_bytes']['0']['total']
        blocks=sum(counts.values());rows.append(dict(blocks=blocks,tail_bytes=total-blocks*K,native_only=counts[True,False],extra_only=counts[False,True],both=counts[True,True],neither=counts[False,False],native_coverage=(counts[True,False]+counts[True,True])/blocks,extra_coverage=(counts[False,True]+counts[True,True])/blocks))
    print(json.dumps(dict(native=sn,extra=se,panels=rows,scope='Nonoverlapping held 32-byte blocks starting at each argument start; within-argument donor offsets sampled uniformly. Coverage is descriptive, not neural transfer or Dev BPB.'),indent=2))

if __name__=='__main__':main()
