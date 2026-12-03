"""CPU-only repository replication. No submission artifacts."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parent.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(base/'train-prior-bridge/bridge.py')=='c67530010e4e3d0627f258a8fa878838504f3fca792a6b04ba0eabed8a6b376c'
assert sha(base/'args-affinity-order-384/replicate.py')=='8d30ffd490933d56d92273d9a32620281def4d4fea9f994d55c9b8faf760ede7'
sys.path[:0]=[str(base/'train-prior-bridge'),str(base/'args-affinity-order-384')];import bridge as B,replicate as R
S=B.S;sel=S.selection

def prepare(out,prior):
    out.mkdir(exist_ok=False); donor=S.DONOR;assert sha(donor/'selection.py')=='69109aaadc4fd87897d3ff269d802abdb0fb7c6ccf437e6e57eb903d75a9927f' and sha(donor/'panel.json')=='9a732ac5c3ade96e3acb26c8e64934aee788d12e7083d652e111e95e49540ed7' and sha(donor/'previous-panel.json')==sel.PREVIOUS_SHA
    old=json.loads((donor/'panel.json').read_bytes());legacy=json.loads((donor/'previous-panel.json').read_bytes());fit=sel.fit_ids();keys,_=sel._scan(set(),sel.TRAIN);assert len(keys)==old['train_docs'] and [keys[i] for i in old['ids']]==old['repo_keys']
    blocked=set(fit+old['ids']+legacy['legacy_ids']+legacy['eval_ids']);new=sel.select(keys,fit,legacy['legacy_ids'],legacy['eval_ids']+old['ids']);assert len(new['ids'])==48 and not set(new['repo_keys']) & {keys[i] for i in blocked}
    S.save(out/'panel.json',new);print('frozen repo manifest',sha(out/'panel.json'),flush=True)
    # S.make only uses S.DONOR to locate the panel; fit selection is unchanged.
    raw=out/'raw';raw.mkdir();orig=S.proxy.train_rows;S.DONOR=out;S.proxy.train_rows=lambda tok,off,slot:R.sample(tok,off,slot+2)
    try:S.make(raw)
    finally:S.proxy.train_rows=orig;S.DONOR=donor
    meta=json.loads((raw/'inputs.json').read_bytes());assert meta['docs']==new['ids'] and len(meta['layout'])==48
    with np.load(raw/'data.npz',allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
    assert {k:S.digest(v) for k,v in arrays.items()}==meta['hashes']
    for s in (2,3):
        inp=prior/f'{s}-control'/'inputs.json';assert sha(inp)==B.PINS[s][0];origmeta=json.loads(inp.read_bytes());fixed={k:v for k,v in arrays.items() if k not in ('rows0','rows1')};fixed[f'rows{s}']=arrays[f'rows{s-2}'];hh={k:S.digest(v) for k,v in fixed.items()}
        assert all(hh[k]==origmeta['hashes'][k] for k in ('bias','eos','labels','vals',f'rows{s}')) and meta['fit_tokens']==origmeta['fit_tokens'];d=out/str(s);d.mkdir();np.savez(d/'data.npz',**fixed);S.save(d/'inputs.json',dict(meta,hashes=hh))
    (out/'verified').touch(exist_ok=False)

def arm(out,s,mode):
    assert (out/'verified').exists() and s in (2,3) and mode in ('control','bridge');src=out/str(s);dest=out/f'{s}-{mode}';dest.mkdir();meta=json.loads((src/'inputs.json').read_bytes())
    for name in ('inputs.json','data.npz'):(dest/name).symlink_to((src/name).resolve())
    fn=S.adjust;n=[0,0]
    if mode=='bridge':
        with np.load(src/'data.npz',allow_pickle=False) as z:delta=B.shift(z[f'rows{s}'],z['bias'])
        S.adjust=B.hook(delta,n)
    try:S.arm(dest,s,0)
    finally:S.adjust=fn
    assert mode=='control' or n==[1536,sum(r[3] for r in meta['layout'])];(dest/'done').touch(exist_ok=False)

def report(out):
    result=[];diffs=[]
    for s in (2,3):
        arms=[out/f'{s}-{m}' for m in ('control','bridge')];assert all((a/'done').exists() for a in arms);c,t=[json.loads((a/f's{s}t0.json').read_bytes()) for a in arms];meta=json.loads((out/str(s)/'inputs.json').read_bytes());assert c['init']==t['init'] and c['rows']==t['rows']==meta['hashes'][f'rows{s}'];bits=np.array([c['bits'],t['bits']]);nb=np.array(meta['layout'])[:,0];assert np.isfinite(bits).all() and nb.sum()>0
        a,b=bits.sum(1)/nb.sum();d=bits[1]-bits[0];diffs.append(d);result.append(dict(seed=s,control=a,bridge=b,delta=b-a,wins=int((d<0).sum())))
    ix=np.random.default_rng(52).integers(len(nb),size=(10000,len(nb)));d=np.mean(diffs,axis=0);ci=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]);r=dict(seeds=result,mean_delta=d.sum()/nb.sum(),interval=ci.tolist(),bytes=int(nb.sum()),sampled=sum(v[2] for v in meta['layout']),passed=all(x['delta']<0 for x in result));S.save(out/'result.json',r);print(json.dumps(r,indent=2))

if __name__=='__main__':
    B.test();S.torch.set_num_threads(1);S.torch.set_num_interop_threads(1);cmd=sys.argv[1];out=Path(sys.argv[2]);
    if cmd=='prepare':prepare(out,Path(sys.argv[3]))
    elif cmd=='arm':arm(out,int(sys.argv[3]),sys.argv[4])
    elif cmd=='report':report(out)
    else:raise ValueError(cmd)
