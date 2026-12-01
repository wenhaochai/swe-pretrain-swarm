"""Train-only vocabulary automorphisms on repo-local identifier pieces."""
import collections
import numpy as np


def fit(tok, toks, offs, held, repo, seed):
    rng = np.random.default_rng(seed+55193); v=len(tok.pb)
    known=np.unique(repo); nd=len(known); by=np.zeros((nd,v),dtype='int32')
    # One uniformly chosen interval per session bounds statistics cost. Token
    # frequency and between-repository concentration are both learned at runtime.
    for i,(lo,hi) in enumerate(offs):
        if i in held or hi<=lo: continue
        le=min(hi-lo,2048); off=int(rng.integers(lo,hi-le+1)); ids,counts=np.unique(toks[off:off+le],return_counts=True)
        by[np.searchsorted(known,repo[i]),ids] += counts.astype('i4')
    mass=by.sum(axis=0); nf=(by>0).sum(axis=0); top=by.max(axis=0)/np.maximum(1,mass)
    buckets=collections.defaultdict(list)
    for i,b in enumerate(tok.pb):
        w=b.lstrip(b' '); lead=len(b)-len(w)
        if len(w)<2 or not w.isalpha() or lead>1 or mass[i]<8 or nf[i]<1: continue
        case=0 if w.islower() else 1 if w.isupper() else 2 if w.istitle() else 3
        buckets[(lead,case)].append(i)
    groups=[]
    for k,vs in buckets.items():
        ids=np.array(vs); lo=np.quantile(nf[ids],.82); hi=np.quantile(top[ids],.35)
        ids=ids[(nf[ids]<=lo)&(top[ids]>=hi)]
        sub=collections.defaultdict(list)
        for i in ids:
            sub[(min(4,len(tok.pb[i])//3), int(np.log2(mass[i]))//2)].append(int(i))
        groups += [np.asarray(g,dtype='i4') for g in sub.values() if len(g)>=4]
    bank=np.tile(np.arange(v,dtype='i4'),(64,1))
    for lut in bank:
        for g in groups:
            s=rng.permutation(g)[:2*(len(g)//4)]
            lut[s]=s.reshape(-1,2)[:,::-1].ravel()
    changed=np.stack([mass[lut!=np.arange(v)].sum()/max(1,mass.sum()) for lut in bank]);print(f'[alias] repo statistics {nd} groups, lexical classes {len(groups)}, eligible IDs {sum(map(len,groups))}, mean token mass changed in augmented windows {changed.mean():.4%}',flush=True)
    return bank
