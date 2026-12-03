"""Extend the pinned causal one-token estimator by one prior in-window token."""
import hashlib, json, sys
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent.parent / 'data-v2-crop-held-bigram'
s = (base/'held.py').read_bytes(); assert hashlib.sha256(s).hexdigest()=='eb9b4e2897c83264d71ec2ccd7f9468cb95b3c774252d650865526a52f08b891'
ref = (base/'checked.json').read_bytes(); assert hashlib.sha256(ref).hexdigest()=='0262324aef9440b9bd591f79ba4cd219e7681c5ce09ed3338eb6f41afb8c9288'
s = s.decode(); extra = [[],[]]; eval_prev = []; scores = {}

def counts(sample, query):
    keys, n = np.unique(sample,return_counts=True); idx = np.searchsorted(keys,query); j = np.minimum(idx,len(keys)-1)
    return np.where((idx<len(keys)) & (keys[j]==query), n[j], 0)

def evaluate(arm,name,X,Y,x,y,c,V,tok,base_bits):
    p=np.concatenate(extra[arm]).astype(np.int64); h=np.concatenate(eval_prev).astype(np.int64)
    assert V**3 < 2**63 and len(p)==len(X) and len(h)==len(x)
    good=p>=0; ctx=p[good]*V+X[good]; q=h*V+x
    nctx=counts(ctx,q); nj=counts(ctx*V+Y[good],q*V+y); assert (nj<=nctx).all() and not np.any(nctx[h<0])
    bits=-np.log2((nj+16*np.exp2(-base_bits))/(nctx+16)); assert np.isfinite(bits).all()
    scores[name]={}
    for role,mask in [('all',c>=0),('synth',c==6),('copy',c==7)]:
        scores[name][role]=dict(bits_per_piece_byte=float(bits[mask].sum()/tok.pb_lens[y[mask]].sum()),targets=int(mask.sum()),unseen_context=int((nctx[mask]==0).sum()))

for a,b in [('return x[m].astype', 'prev=np.empty(len(x),dtype=np.int64);prev[0]=-1;prev[1:]=x[:-1];prev[prev==tok.eos_id]=-1;return x[m].astype'),('y[m].astype(np.uint32),c[m]','y[m].astype(np.uint32),c[m],prev[m]'),('x,y,c=first;', 'x,y,c,prev=first;'),('held.append((x[m],y[m],c[m]))','eval_prev.append(prev[m]);held.append((x[m],y[m],c[m]))'),('train.append((first[:2]', 'extra[0].append(first[3]);extra[1].append(second[3] if choose else first[3]);train.append((first[:2]'),('assert np.isfinite(bits).all()', 'assert np.isfinite(bits).all();evaluate(arm,name,X,Y,x,y,c,V,tok,bits)')]:
    assert s.count(a)==1,a; s=s.replace(a,b)
sink="with out.open('x')"; assert s.count(sink)==1
ns=dict(extra=extra,eval_prev=eval_prev,evaluate=evaluate); exec(compile(s[:s.index(sink)],'held-extended.py','exec'),ns)
assert ns['result']==json.loads(ref)
with Path(sys.argv[3]).open('x') as f: json.dump(dict(original_reproduced=True,arms=scores),f,indent=2); f.write('\n')
print(scores)
