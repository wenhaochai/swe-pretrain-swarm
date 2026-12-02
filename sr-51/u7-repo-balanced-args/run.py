"""One no-clobber CPU run unit: prepare, seed0, seed1, or report."""
import os, sys
from pathlib import Path
if not __debug__: raise RuntimeError('assertions required')
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[var]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='', TOKENIZERS_PARALLELISM='false', OMP_WAIT_POLICY='PASSIVE')
import json, hashlib, functools, fcntl
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent
U=HERE.parent/'inkling2-unloop-nextt-ablation'
sys.path[:0]=[str(HERE),str(U)]
import report as rep
from prior import np, priors, sha
import gzip
FIX=Path('/workspace/q51-vocab-transfer/fixture'); PANEL_DIR=Path('/workspace/q51-panel')
SEEDS=['b4e7c842b7abc15e4045c7534aef97a4975018381d1628c1df13a9518f11b53f','381faad05fab5ec7f5f99729d3711978d5f5cfabda5b4a916208527830f4caf3']
ARM=rep.ARMS[-1]; ALT='U7_repo_balanced_args8'

def digest(p): return rep.sha(p.read_bytes())

def originals(out):
    original=out/'original'; original.mkdir(exist_ok=True)
    for name,source in [('panel.json','panel.json'),('0.json','seed-0.json'),('1.json','seed-1.json')]:
        p=original/name
        if not p.exists(): p.symlink_to(U/source)
    seeds,rows,hashes=rep.load_pair(original)
    assert hashes==SEEDS
    return seeds,rows

def backend():
    files={U/'reproduce.py':'1b0a809f368114fafa6a6eb1ccae32e9de8f9deb41509f3e9bac7325853f1786', U/'panel.py':'c5a5211c9888cc3b0ed3a46fb136bed000dfbac975795794eb6300714f53ed32', U/'report.py':'d8ce981269fcb261bdf6726d12fb5be6fae968ea33b482c5d8d9d6f1efbf1cd0'}
    for name,h in [('nanotb_common','0aa235c4488c6518d20311f89fc596e864cb002e9e6bb1b76d1664b99c38989b'),('model','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),('train','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5')]: files[Path('/opt/start/arch/inkling_2_mini')/(name+'.py')]=h
    for name,h in [('score','e7ad4cdf0de3994d1f161c429a90854ad7c4a3830880a00b235d1c409f621be3'),('appl','bdc41c3ef1f3c24884cea07de78ab176fcc408fbcbaf03c3aef26c05eb9c84b3'),('bpb','fc3cce670ef2a5a1115d01c00797f7c8495f975a2393ddbbbc5c5c96921f6ea3')]:
        files[Path('/task/nanotb')/(name+'.py')]=h
    assert all(digest(p)==h for p,h in files.items())
    import reproduce as r
    r.torch.set_num_threads(1); r.torch.set_num_interop_threads(1)
    return r

def window_hash(windows):
    h=hashlib.sha256()
    for nb,n,k,ws in windows:
        h.update(np.array([nb,n,k],np.int64).tobytes())
        for w in ws:
            for v in w: h.update(np.int64(v.size).tobytes()); h.update(v.tobytes())
    return h.hexdigest()

def mapping(r,off):
    alloff=np.load(r.ROOT/'offsets.npy'); ids=np.searchsorted(alloff[:,0],off[:,0]); assert np.array_equal(alloff[ids],off)
    need=set(ids); keys={}
    with gzip.open(r.ROOT/'sessions.jsonl.gz','rb') as f:
        for i,line in enumerate(f):
            if i in need: keys[i]=json.loads(line)['repo_key']
            if len(keys)==len(need): break
    manifest=json.loads((U/'panel.json').read_bytes()); held=set(manifest['repo_keys'])
    assert len(keys)==1024 and len(set(keys.values()))==416 and len(held)==48 and held.isdisjoint(keys.values()) and need.isdisjoint(manifest['eval_ids'])
    return [[int(i),int(a),int(b),keys[i]] for i,(a,b) in zip(ids,off)]


def init_sha(net):
    h=hashlib.sha256()
    for k,v in sorted(net.state_dict().items()):
        h.update(json.dumps([k,str(v.dtype),list(v.shape)]).encode()+b'\0'); h.update(v.detach().contiguous().reshape(-1).view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def prepare(out,seeds,rows):
    r=backend(); assert r.INKLING_D64_CFG==seeds[0]['config']
    provenance={}; loads={}
    def scan(codec,src,off,vocab):
        links=mapping(r,off)
        def targets(d):
            a,b=off[d]; assert src[b-1]==r.IM.EOS_ID
            ids=src[a:b-1].tolist(); pos,_=r.args_targets(codec,ids,codec.detokenize(ids)); return np.asarray(ids)[pos]
        raw,w,old,new,summary=priors([x[-1] for x in links],targets,vocab)
        meta=dict(targets=int(raw.sum()),count_sha256=sha(raw),mass_per_token=8.,observed_ids=int((raw>0).sum()))
        assert meta==rep.MARG and not np.array_equal(old,new)
        assert np.array_equal(old,np.log((raw+8.)/(raw.sum()+8.*vocab)).astype(np.float32))
        provenance.update(fit_mapping=links,repo_vector_summary=summary,weighted_counts_sha256=sha(w),old_bias_sha256=sha(old),bias_sha256=sha(new))
        loads.update(bias=new); return old,meta
    r.fit_args=scan  # original prepare still regenerates every batch, held mask, context and metadata audit
    starts,windows,ps,es,old,meta,_,_=r.prepare(FIX,PANEL_DIR,out)
    assert (ps,es,meta)==(rep.PANEL,rep.EVAL,rep.MARG) and window_hash(windows)==es and sha(old)==provenance['old_bias_sha256']
    assert np.array_equal([w[0] for w in windows],rows[0,:,0]); layout=[]; init=[]
    for s in (0,1):
        net=r.Net(r.INKLING_D64_CFG,ARM); net.init_weights(s); init.append(init_sha(net)); del net
    for i,(nb,n,k,ws) in enumerate(windows):
        layout.append([int(nb),int(n),int(k),len(ws)])
        for j,w in enumerate(ws):
            for t,v in enumerate(w): loads[f'{i}_{j}_{t}']=v
    np.savez(out/'inputs.npz',**loads)
    rep.publish(out/'inputs.json',dict(**provenance,layout=layout,starts=starts,init_sha256=init,npz_sha256=digest(out/'inputs.npz'),panel_sha256=ps,eval_sha256=es,args_marginal=meta,archive_sha256=SEEDS,batch_sha256=rep.BATCH))
    print('PREPARED: original panel, batches, pooled counts, bias and init frozen',flush=True)


def pins(out):
    assert digest(out/'inputs.json')==digest(HERE/'inputs.json'); p=json.loads((HERE/'inputs.json').read_bytes())
    assert p['args_marginal']==rep.MARG and p['archive_sha256']==SEEDS and p['batch_sha256']==rep.BATCH and (p['panel_sha256'],p['eval_sha256'])==(rep.PANEL,rep.EVAL)
    return p


def fit(out,seeds,rows,s):
    if s==1: assert (out/'seed0.json').is_file()
    r=backend(); p=pins(out); assert digest(out/'inputs.npz')==p['npz_sha256']
    with np.load(out/'inputs.npz',allow_pickle=False) as z:
        bias=z['bias']; windows=[(nb,n,k,[tuple(z[f'{i}_{j}_{t}'] for t in range(3)) for j in range(m)]) for i,(nb,n,k,m) in enumerate(p['layout'])]
    assert sha(bias)==p['bias_sha256'] and window_hash(windows)==rep.EVAL
    orig=r.Net.init_weights; seen=[]
    def checked(net,seed):
        orig(net,seed); seen.append(init_sha(net)); assert seen==[p['init_sha256'][s]]
    r.Net.init_weights=checked
    _,bits,stats=r._train_arm_worker((s,ARM,p['starts'][str(s)],bias,windows)); assert seen==[p['init_sha256'][s]]
    assert stats['batch_sha256']==rep.BATCH[s] and all(stats[k]==seeds[s]['fit'][ARM][k] for k in ('init_o0_fro','init_d0_fro','init_head_fro','param_counts'))
    rep.publish(out/f'seed{s}.json',dict(seed=s,fit=stats,scaled_bits=bits,init_sha256=seen[0],inputs_sha256=digest(HERE/'inputs.json')))


def report(out,seeds,rows):
    p=pins(out); files=[json.loads((out/f'seed{s}.json').read_bytes()) for s in (0,1)]
    for s,f in enumerate(files):
        assert f['seed']==s and f['inputs_sha256']==digest(HERE/'inputs.json') and f['init_sha256']==p['init_sha256'][s] and f['fit']['batch_sha256']==rep.BATCH[s]
        b=rows[s,:,0]; v=np.asarray(f['scaled_bits']); assert v.shape==(48,) and np.isfinite(v).all() and (v>=0).all() and not v[b==0].any()
    paired=np.stack([np.column_stack((rows[s,:,0],rows[s,:,-1],f['scaled_bits'])) for s,f in enumerate(files)])
    res=rep.paired(paired,[ARM,ALT],[(ALT,ARM)]); res.update(passed=res['contrasts'][0]['strict_seed_wins']==2,archive_sha256=SEEDS,inputs_sha256=digest(HERE/'inputs.json'),raw_sha256=[digest(out/f'seed{s}.json') for s in (0,1)])
    rep.publish(out/'result.json',res); print('PAIR VALIDATED',res['contrasts'],flush=True)

if __name__=='__main__':
    unit=sys.argv[1]; out=Path(sys.argv[2]).resolve(strict=True)
    assert os.sched_getaffinity(0)=={41} and os.getpriority(os.PRIO_PROCESS,0)>=15
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert unit in ('prepare','seed0','seed1','report'); (out/(unit+'.started')).touch(exist_ok=False)
        s,r=originals(out)
        if unit=='prepare': prepare(out,s,r)
        elif unit=='report': report(out,s,r)
        else: fit(out,s,r,int(unit[-1]))
