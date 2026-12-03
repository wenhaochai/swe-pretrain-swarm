"""Stress-test novel crop selection; no fitted state carried across splits."""
import gc, hashlib, json, sys
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent.parent
parent=root/'data-v2-crop-novel-choice'/'novel.py'
assert hashlib.sha256(parent.read_bytes()).hexdigest()=='d20cb532ee93badc4f680a5565b94782aecaec6ad6d316971a7305bc226fe277'
setup=parent.read_text().split('exec(compile(src,str(orig)',1)[0]
ctx={'__file__':str(parent)};exec(compile(setup,str(parent),'exec'),ctx);source=ctx['src']
for old,new in [('return x[m].astype','prev=np.empty(len(x),dtype=np.int64);prev[0]=-1;prev[1:]=x[:-1];prev[prev==tok.eos_id]=-1;return x[m].astype'),('y[m].astype(np.uint32),c[m]','y[m].astype(np.uint32),c[m],prev[m]'),('x,y,c=first;', 'x,y,c,prev=first;'),('held.append((x[m],y[m],c[m]))','eval_prev.append(prev[m]);held.append((x[m],y[m],c[m]))')]:
    assert source.count(old)==1;source=source.replace(old,new)

def matches(sample,query):
    k,n=np.unique(sample,return_counts=True);i=np.searchsorted(k,query);j=np.minimum(i,len(k)-1)
    return np.where((i<len(k))&(k[j]==query),n[j],0)

def measure(ns):
    x,y,c,V=[ns[k] for k in ('x','y','c','V')];assert V**3<2**63
    lens=ns['tok'].pb_lens[y];h=np.concatenate(ns['eval_prev']);q=h*V+x
    names,ix=np.unique(ns['held_keys'],return_inverse=True);g=np.repeat(ix,[len(z[0]) for z in ns['held']]);assert len(g)==len(h)==len(y)
    tri={};result={};draw=np.random.default_rng(64121).integers(0,len(names),(4096,len(names)))
    for arm,name in enumerate(('native','choice','novel')):
        X,Y,_,p=(np.concatenate([z[arm][k] for z in ns['train']]).astype(np.int64) for k in range(4));valid=p>=0;key=p[valid]*V+X[valid];a=matches(key,q);b=matches(key*V+Y[valid],q*V+y);assert (b<=a).all() and not np.any(a[h<0]);tri[name]=-np.log2((b+16*np.exp2(-ns['arm_bits'][name]))/(a+16));assert np.isfinite(tri[name]).all()
    for order,bits in [('bigram',ns['arm_bits']),('trigram',tri)]:
        result[order]={}
        for role,mask in [('all',c>=0),('synth',c==6),('copy',c==7)]:
            size=np.bincount(g[mask],weights=lens[mask],minlength=len(names));active=size>0
            scores={n:float(v[mask].sum()/size.sum()) for n,v in bits.items()};d=np.bincount(g[mask],weights=(bits['novel']-bits['native'])[mask],minlength=len(names));delta=d.sum()/size.sum();assert abs(delta-(scores['novel']-scores['native']))<1e-10
            result[order][role]=dict(scores=scores,delta=delta,macro=float((d[active]/size[active]).mean()),improved=int((d[active]<0).sum()),repos=int(active.sum()),interval=np.quantile(d[draw].sum(1)/size[draw].sum(1),[.025,.975]).tolist())
    return result

out={};banned=set();hashes=set()
for split in ('original','repeat'):
    ns=dict(held_keys=[],arm_bits={},fit_roles={},eval_prev=[],banned=banned,hashes=hashes);s=source
    if split=='repeat':
        hook='                if h in unique:';assert s.count(hook)==s.count('for rank in (0,7):')==1
        s=s.replace('for rank in (0,7):','for rank in (1,6):').replace(hook,"                if repo in banned:stats['old_repo']+=1;continue\n                if h in hashes:stats['old_text']+=1;continue\n"+hook)
    exec(compile(s,'held-with-prev.py','exec'),ns);measured=measure(ns)
    if split=='original':
        ref=parent.with_name('checked.json').read_bytes();assert hashlib.sha256(ref).hexdigest()=='03105131e5abc130bd3d7e02c5fa89692f4ba3aedbd7653952de308e2c6d005d';assert ns['result']['arms']==json.loads(ref)['arms'];banned=ns['tr_repos']|ns['he_repos'];hashes=set(ns['unique']);assert (len(banned),len(hashes))==(107,256)
        for name,v in [('native',2.637093),('choice',2.639891)]:assert abs(measured['trigram']['all']['scores'][name]-v)<1e-6
    else:
        assert not (ns['tr_repos']|ns['he_repos'])&banned and not ns['unique']&hashes
        for name,v in [('native',2.628708),('choice',2.628022)]:assert abs(measured['bigram']['all']['scores'][name]-v)<1e-6
    out[split]=dict(stats=dict(ns['stats']),fit_roles=ns['fit_roles'],metrics=measured);del ns;gc.collect()
with Path(sys.argv[3]).open('x') as f:json.dump(out,f,indent=2);f.write('\n')
