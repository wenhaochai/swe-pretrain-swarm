"""Paired TRAIN order-4 transfer at equal target budgets; no recipe changes."""
from collections import defaultdict
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('order',HERE.parent/'data-mix-order4/run.py');o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o);m=o.m;d=m.d;es=d.es

def key(obj):return es.canon_repo_key(obj.get('repo_key') or obj.get('repo') or '')

def weights(info):
    # Reconstruct the stock pre-rounding scores, then multiply by observed byte density.
    eff={};density={};seen=set()
    for s,path in info['paths'].items():
        raw=es._sample_gz_lines(path,24);rows=[json.loads(x) for x in raw];seen.update(key(x) for x in rows);eligible=[x['text'] for x in rows if x.get('text') and (not info['require_res1'] or x.get('resolved') in (1,True))];assert eligible
        if s in info['strip_stub']:eligible=[es._strip_trailing_empty_args_turn(v) for v in eligible]
        ab=tb=0
        for text in eligible:
            n,b,_,_=d.measure(text);tb+=n;ab+=b
        eff[s]=Path(path).stat().st_size*len(eligible)/len(rows)*(.6 if s in info['strip_stub'] else 1.);density[s]=ab/tb
    def quant(v):return {s:max(1,min(4,round(3*x/np.mean(list(v.values()))))) for s,x in v.items()}
    stock=quant(eff);assert stock==dict(info['weights']);candidate=quant({s:x*density[s] for s,x in eff.items()});return stock,candidate,density,seen

def bank(docs):
    ref=dict(docs=len(docs),repos=len({k for k,_ in docs}),argument_bytes=sum(len(a) for _,args in docs for a in args));return o.panel(docs,ref)

def main():
    info=es.auto_discover_subsets(str(d.ROOT));stock,candidate,density,exclude=weights(info);exclude.update(key(json.loads(r)) for r in es._sample_gz_lines(str(d.ROOT/'sessions.jsonl.gz'),48))
    native,rn=bank(list(itertools.islice(m.docs(info,None,192,None,False),192)));exclude|=rn
    def donor(w):
        it={s:m.docs(info,s,96,None,False) for s in w};sched=[s for s,n in w.items() for _ in range(n)];return bank([next(it[s]) for s in itertools.islice(itertools.cycle(sched),384)])
    # Each source supplies an ordered prefix, shared between schedules.
    # The two ideal schedules have the same document budget, then exact target budgets.
    base,rb=donor(stock);alt,ra=donor(candidate);exclude|=rb|ra
    # Stable coupling: sample positions in common five-byte type multiplicities first.
    kb,fb=np.unique(base,return_counts=True);ka,fa=np.unique(alt,return_counts=True);keys=np.union1d(ka,kb);nb=o.lookup(kb,fb,keys);na=o.lookup(ka,fa,keys);common=np.minimum(nb,na);shared=np.repeat(keys,common);bu=np.repeat(keys,nb-common);au=np.repeat(keys,na-common);assert len(shared)+len(bu)==len(base) and len(shared)+len(au)==len(alt)
    groups=defaultdict(list)
    for k,args in m.docs(info,None,4032,6080,True):
        if k not in exclude:groups[k].append((k,args))
    assert len(groups)>1 and not exclude.intersection(groups);arr=[bank(g)[0] for g in groups.values()];ns=np.array(list(map(len,arr)));q,ix=np.unique(np.concatenate(arr),return_inverse=True);starts=np.r_[0,np.cumsum(ns)[:-1]];reports=[];H=118500;N=1000000
    for seed in (101,202,303):
        rng=np.random.default_rng(seed);native_draw=rng.choice(native,N-H,replace=False);
        sb,sa=[H if n==len(shared) else int(rng.hypergeometric(len(shared),n-len(shared),H)) for n in (len(base),len(alt))];shared_draw=rng.choice(shared,max(sb,sa),replace=False)
        def arm(s,other):return np.r_[native_draw,shared_draw[:s],rng.choice(other,H-s,replace=False)]
        x=arm(sb,bu);y=arm(sa,au);assert len(x)==len(y)==N;diff=np.log2(o.prob(y,q)/o.prob(x,q))[ix];by=np.add.reduceat(diff,starts)/ns;assert np.isclose(np.average(by,weights=ns),diff.mean());reports.append(dict(seed=seed,pooled=float(diff.mean()),equal_repo=float(by.mean()),repos_favor_candidate=int((by>0).sum()),common_extra_draw=min(sa,sb)))
    print(json.dumps(dict(stock=stock,candidate=candidate,density=density,native_donor_docs=192,extra_donor_docs=384,fit_transitions=N,extra_transitions=H,held_docs=sum(map(len,groups.values())),held_repos=len(groups),held_transitions=int(ns.sum()),reports=reports,gate=all(r['pooled']>0 and r['equal_repo']>0 for r in reports),scope='Stock minus candidate bits per held TRAIN argument-internal transition. Canonical repos disjoint from donors and weight samples; repeated draws on same held panel, not independent corpora. Ideal document schedules, not actual producer interleaving, Dev BPB, or elapsed time.'),indent=2))

if __name__=='__main__':main()
