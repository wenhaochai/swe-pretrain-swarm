"""Fresh-seed replication of the frozen within-block ordering rule."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
parent=Path(__file__).resolve().parent.parent/'args-affinity-order'
assert hashlib.sha256((parent/'order.py').read_bytes()).hexdigest()=='6e18c81558fba8b087dc3c7599f1aad92f8bb615153212bd12d1db8078b3b937'
sys.path.insert(0,str(parent));from order import S,order,test
SEEDS=(2,3)


def sample(tokens,offsets,seed):
    lens=np.maximum(0,offsets[:,1]-offsets[:,0]-127);ends=lens.cumsum()
    u=np.random.default_rng(seed+481).integers(ends[-1],size=384);d=ends.searchsorted(u,side='right');a=offsets[d,0]+u-(ends[d]-lens[d]);assert np.all(a>=offsets[d,0]) and np.all(a+128<=offsets[d,1])
    rows=np.stack([tokens[i:i+128] for i in a]).astype(np.int64);return rows


def prepare(out,prior):
    assert hashlib.sha256(prior.read_bytes()).hexdigest()=='310cc1f9fb8a0a2123ee9d0f8275afdd47dc6426ee048d670e4f7adb83772925';out.mkdir(exist_ok=False);rawdir=out/'rebuilt';rawdir.mkdir();old=S.proxy.train_rows
    def draw(tokens,offsets,slot):
        seed=SEEDS[slot];rows=sample(tokens,offsets,seed);assert np.array_equal(rows[:128],old(tokens,offsets,seed));return rows
    S.proxy.train_rows=draw
    try:S.make(rawdir)
    finally:S.proxy.train_rows=old
    m=json.loads((rawdir/'inputs.json').read_text());prev=json.loads(prior.read_text());h=m['hashes'];assert m['layout']==prev['layout'] and m['docs']==prev['docs'] and h.keys()==prev['hashes'].keys() and all(h[k]==prev['hashes'][k] for k in h.keys()-{'rows0','rows1'})
    with np.load(rawdir/'data.npz',allow_pickle=False) as data:fixed={k:data[k] for k in h}
    for slot,seed in enumerate(SEEDS):
        rows=fixed[f'rows{slot}'];perm,_=order(rows,fixed['bias']);assert np.array_equal(rows[perm][np.argsort(perm)],rows) and rows.shape==(384,128)
        for arm,r in [('control',rows),('ordered',rows[perm])]:
            path=out/f'{seed}-{arm}';path.mkdir();arr={k:a for k,a in fixed.items() if k not in ('rows0','rows1')};arr[f'rows{seed}']=r
            np.savez(path/'data.npz',**arr);S.save(path/'inputs.json',dict(m,hashes={k:S.digest(a) for k,a in arr.items()}))
    (out/'verified').touch(exist_ok=False)


def report(out):
    results=[];diffs=[]
    for seed in SEEDS:
        a,b=[out/f'{seed}-{arm}' for arm in ('control','ordered')];key=f'rows{seed}'
        with np.load(a/'data.npz',allow_pickle=False) as x,np.load(b/'data.npz',allow_pickle=False) as y:
            perm,_=order(x[key],x['bias']);assert np.array_equal(x[key][perm],y[key])
        ma,mb=[json.loads((d/'inputs.json').read_text()) for d in (a,b)];assert ma['layout']==mb['layout'];ha,hb=ma['hashes'],mb['hashes'];assert ha.keys()==hb.keys() and all(ha[k]==hb[k] for k in ha.keys()-{key})
        ca,tr=[json.loads((d/f's{seed}t0.json').read_text()) for d in (a,b)];assert ca['init']==tr['init'] and ca['rows']==ha[key] and tr['rows']==hb[key] and ca['rows']!=tr['rows'];bits=np.array([ca['bits'],tr['bits']]);assert np.isfinite(bits).all();nb=np.array(ma['layout'])[:,0];c,t=bits.sum(1)/nb.sum();diff=bits[1]-bits[0];diffs.append(diff);results.append(dict(seed=seed,control=c,ordered=t,delta=t-c,wins=int((diff<0).sum()),moved=int((perm!=np.arange(len(perm))).sum())))
    ix=np.random.default_rng(52).integers(len(nb),size=(10000,len(nb)));d=np.mean(diffs,axis=0);ci=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]);r=dict(seeds=results,paired_mean_delta=d.sum()/nb.sum(),paired_repo_interval=ci.tolist(),bytes=int(nb.sum()),passed=all(i['delta']<0 for i in results));S.save(out/'result.json',r);print(json.dumps(r,indent=2))

if __name__=='__main__':
    S.torch.set_num_threads(1);S.torch.set_num_interop_threads(1);test();cmd=sys.argv[1];out=Path(sys.argv[2]);
    if cmd=='prepare':prepare(out,Path(sys.argv[3]))
    elif cmd=='arm':
        s=int(sys.argv[3]);arm=sys.argv[4];assert (out/'verified').exists() and s in SEEDS and arm in ('control','ordered');S.arm(out/f'{s}-{arm}',s,0)
    elif cmd=='report':report(out)
    else:raise ValueError(cmd)
