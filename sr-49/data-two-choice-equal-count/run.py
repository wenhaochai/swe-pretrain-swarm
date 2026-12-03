"""Thin two-choice crop bigrams to the count of the paired reference crops."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-two-choice-transfer'
spec=importlib.util.spec_from_file_location('transfer',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def main():
    old=json.loads((OLD/'results.json').read_text());fits,tests,V=m.prepare();rows=[]
    for r in old['rows']:
        ref,choice=fits[r['fit_seed'],r['T']];test=tests[r['test_seed']];a=m.score(ref,test,V);b=m.score(choice,test,V)
        assert a==r['ref'] and b==r['choice'] and len(test)==r['test_targets'] and len(ref)<len(choice)
        draws=[]
        for seed in (101,202,303,404,505):
            i=np.random.default_rng(seed).choice(len(choice),len(ref),replace=False);assert len(np.unique(i))==len(ref)
            c=m.score(choice[i],test,V);draws.append(dict(seed=seed,score=c,delta=c-a))
        ds=[x['delta'] for x in draws];rows.append(dict(fit_seed=r['fit_seed'],test_seed=r['test_seed'],T=r['T'],fit_count=len(ref),unthinned_count=len(choice),unthinned_delta=b-a,draws=draws,mean_delta=float(np.mean(ds)),wins=sum(v<0 for v in ds)))
    print(json.dumps(dict(rows=rows,gate=all(r['mean_delta']<0 for r in rows),scope='Uniform thinning of target occurrences from already-selected windows; same held sessions, not per-session count matching, neural BPB or runtime.'),indent=2))

if __name__=='__main__':main()
