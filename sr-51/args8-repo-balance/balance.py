"""Conditional-on-vocabulary repo-held validation of a single argument prior change."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

BASE=Path(__file__).resolve().parents[1]/'args8-background-base'
sys.path.insert(0,str(BASE))
from probe import fold, run


def priors(training,v):
    raw=np.zeros(v,np.int64); balanced=np.zeros(v,np.float64)
    for counts in training:
        n=counts.sum()
        if n:
            raw+=counts; balanced+=counts/np.sqrt(n)
    total=raw.sum(); assert total>0
    balanced*=total/balanced.sum(); assert np.isclose(total,balanced.sum(),rtol=1e-12)
    return [(counts+8)/(total+8*v) for counts in (raw,balanced)]


def evaluate(rows,all_by_fold):
    v=all_by_fold.shape[1]; results=[]
    for f in range(4):
        old,new=priors((c for k,(c,_) in rows.items() if fold(k)!=f),v)
        u=-np.log2(old); d=np.log2(old/new); bits=delta=nb=n=wins=ties=targets=0
        for k,(c,b) in rows.items():
            if fold(k)!=f:continue
            dx=float(c@d); bits+=float(c@u);delta+=dx;nb+=b;n+=1;wins+=dx<0;ties+=dx==0;targets+=int(c.sum())
        assert nb and targets
        results.append(dict(fold=f,repos=n,wins=wins,ties=ties,bytes=nb,targets=targets,uniform_bpb=bits/nb,
                            balanced_bpb=(bits+delta)/nb,delta_bpb=delta/nb))
    den=sum(r['bytes'] for r in results); a=sum((c for c,b in rows.values()),np.zeros(v,np.int64))
    return dict(folds=results,every_fold_lower=all(r['delta_bpb']<0 for r in results),
                aggregate={k:sum(r[k]*r['bytes'] for r in results)/den for k in ('uniform_bpb','balanced_bpb','delta_bpb')},
                arg_count_sha256=hashlib.sha256(a.astype('<i8').tobytes()).hexdigest())


def test():
    c=[np.array([9,0,0]),np.array([0,1,0]),np.zeros(3,np.int64)]
    old,new=priors(c,3); np.testing.assert_allclose(old,[17/34,9/34,8/34]);np.testing.assert_allclose(new,[15.5/34,10.5/34,8/34])
    rows={f'org/r{i}':(np.array([8,i%7+1,2]),i+19) for i in range(60)}; rr=evaluate(rows,np.zeros((4,3)))
    for r in rr['folds']:
        train=[a for k,(a,_) in rows.items() if fold(k)!=r['fold']]; testrows=[(a,b) for k,(a,b) in rows.items() if fold(k)==r['fold']]; probs=priors(train,3)
        for p,k in zip(probs,['uniform_bpb','balanced_bpb']):
            expected=sum(-np.log2(p[i])*n for a,b in testrows for i,n in enumerate(a))/sum(b for a,b in testrows); np.testing.assert_allclose(expected,r[k])
    print('synthetic counts, normalization, fold exclusion and per-byte scores OK')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--test',action='store_true');ap.add_argument('paths',type=Path,nargs='*');args=ap.parse_args()
    if args.test:test()
    else:
        tokenizer,out=args.paths; assert not out.exists(); r=run(tokenizer,evaluate)
        orig=json.loads((BASE/'result.json').read_bytes()); assert r['arg_count_sha256']==orig['arg_count_sha256']
        for x,y in zip(r['folds'],orig['folds'],strict=True):
            assert all(x[k]==y[k] for k in ('fold','repos','bytes','targets')); np.testing.assert_allclose(x['uniform_bpb'],y['uniform_bpb'],rtol=1e-12)
        with out.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
        print(r['aggregate'],r['every_fold_lower'])
