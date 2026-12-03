"""Held TRAIN argument likelihood after four complete nominal crop rotations."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def load(name,branch):
    s=importlib.util.spec_from_file_location(name,HERE.parent/branch/'run.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

m=load('repeat','data-choice-repeat-cost');p=load('transfer','data-two-choice-transfer');t=m.t

def records(branch):return json.loads((HERE.parent/branch/'results.json').read_text())['rows']


def main():
    repeat=records('data-choice-repeat-cost');lock=records('data-choice-phase-lock');old=records('data-two-choice-transfer');tests={};fits={};pieces=None
    for seed,ex in ((4917,None),(4921,4917)):
        tok,ids,cats,offs,hs,full=m.r.m.p.prepare(seed,ex);V=tok.vocab_size
        if pieces is None:pieces=tok.pb
        else:assert pieces==tok.pb
        tests[seed]=np.concatenate([p.extract(ids[a:b],cats[a:b],np.ones(b-a,bool),tok.eos_id,V) for a,b in offs]);assert len(tests[seed])==full
        for T in (16384,32768):
            n=1+np.maximum(0,(offs[:,1]-offs[:,0]-T+T//2-1)//(T//2));alt=((hs&0x7fffffff).astype(np.int64)+n//2)%n;swap=set();acc={s:[] for s in ('ref','greedy','first_only','locked')}
            for ep in range(4):
                aa,bb=[t.build_eval_aligned_bins(offs,T,sess_hashes=h,epoch=ep) for h in (hs,alt)]
                for a,b in zip(aa,bb,strict=True):
                    x=m.positions(a,ids,cats,T,tok);y=x if a==b else m.positions(b,ids,cats,T,tok);i=a[0][0]
                    if a!=b:assert len(a)==len(b)==1 and i==b[0][0]
                    if not ep and len(y)>len(x):swap.add(i)
                    g=y if len(y)>len(x) else x
                    for s,q in [('ref',x),('greedy',g),('first_only',x if ep else g),('locked',y if i in swap else x)]:acc[s].append(ids[q-1].astype(np.int64)*V+ids[q])
                match=lambda r:r['seed']==seed and r['T']==T and r['epochs']==ep+1
                counts={**next(r['exposures'] for r in repeat if match(r)),'locked':next(r['exposures'] for r in lock if match(r))};assert all(sum(map(len,a))==counts[s] for s,a in acc.items())
                if ep in (0,3):fits[seed,T,ep+1]={s:np.concatenate(a) for s,a in acc.items() if ep or s in ('ref','greedy')}
    rows=[]
    for (s,T,ep),arms in fits.items():
        q=tests[4921 if s==4917 else 4917];scores={k:p.score(a,q,V) for k,a in arms.items()}
        if ep==1:
            orig=next(r for r in old if r['fit_seed']==s and r['T']==T);assert scores['ref']==orig['ref'] and scores['greedy']==orig['choice'];continue
        rows.append(dict(fit_seed=s,T=T,scores=scores,delta={k:v-scores['ref'] for k,v in scores.items() if k!='ref'}))
    print(json.dumps(dict(rows=rows,gates={s:all(r['delta'][s]<0 for r in rows) for s in ('greedy','first_only','locked')},scope='Same paired session-disjoint TRAIN panels and allocated positions; static count models fit to all four nominal epochs, including repeated occurrences. Not neural BPB.'),indent=2))

if __name__=='__main__':main()
