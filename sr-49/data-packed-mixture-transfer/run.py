"""Transfer of static mixtures of BPE target-token bigrams from actual packed rows."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent

def load(name,folder):
    spec=importlib.util.spec_from_file_location(name,HERE.parent/folder/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def records(folder):return json.loads((HERE.parent/folder/'results.json').read_text())

p=load('transfer','data-two-choice-transfer');e=load('extra','data-extra-packed-density');t=p.t

def main():
    Tvals=(16384,32768);fits={};tests={};extras={};expected=records('data-native-two-choice')['rows'];counts=records('data-extra-packed-density')['rows'];H,L=[round(x*100000) for x in records('data-mix-time-average')['mean_request']];N=100000
    for seed,ex in ((4917,None),(4921,4917)):
        tok,ids,cats,offs,hs,full=p.m.p.prepare(seed,ex);V=tok.vocab_size
        if ex is None:pieces=tok.pb
        else:assert pieces==tok.pb
        tests[seed]=np.concatenate([p.extract(ids[a:b],cats[a:b],np.ones(b-a,bool),tok.eos_id,V) for a,b in offs]);assert len(tests[seed])==full
        for T in Tvals:
            bins=t.build_eval_aligned_bins(offs,T,sess_hashes=hs);vcs=(t.assemble_and_tag_bin_fast(ids,cats,b,T,tok.bos_id,tok.eos_id) for b in bins);a=np.concatenate([p.extract(v,c,mask,tok.eos_id,V) for v,c,mask in vcs]);orig=next(r for r in expected if r['seed']==seed and r['T']==T);assert len(a)==sum(orig['ref']);fits[seed,T]=a
    info=t.ES.auto_discover_subsets('/data/train');tag=t.ToolArgsTokenTagger(tok)
    for T in Tvals:
        parts=[]
        for r in counts:
            if r['T']!=T:continue
            def collect(v,c,mask):parts.append(p.extract(v,c,mask,tok.eos_id,V))
            measured=e.measure(info,tok,tag,r['rank'],T,r['worker'],collect);assert measured==r
        extras[T]=np.concatenate(parts);assert len(extras[T])==sum(r['args'] for r in counts if r['T']==T)
    rows=[]
    for (seed,T),native in fits.items():
        q=tests[4921 if seed==4917 else 4917];extra=extras[T]
        for draw in (101,202,303):
            rng=np.random.default_rng(draw);n=native[rng.choice(len(native),N-L,replace=False)];x=extra[rng.choice(len(extra),H,replace=False)];common=np.r_[n[:N-H],x[:L]];hi=np.r_[common,x[L:]];lo=np.r_[common,n[N-H:]];assert len(hi)==len(lo)==N
            a,b=[p.score(arm,q,V) for arm in (hi,lo)];rows.append(dict(native_fit_seed=seed,T=T,draw=draw,high=a,low=b,delta=b-a))
    print(json.dumps(dict(total=N,extra_targets=[H,L],rows=rows,higher_extra_wins=sum(r['delta']>0 for r in rows),gate=all(r['delta']>0 for r in rows),scope='Static bits per held TRAIN argument token. Fractions of sampled argument targets, not fraction of packed rows, measured requests, neural BPB or verified extra/held repo disjointness.'),indent=2))

if __name__=='__main__':main()
