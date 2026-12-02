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
from sampler import plan, np, DRAW, LANE
FIX=Path('/workspace/q51-vocab-transfer/fixture'); PANEL_DIR=Path('/workspace/q51-panel')
SEEDS=['b4e7c842b7abc15e4045c7534aef97a4975018381d1628c1df13a9518f11b53f','381faad05fab5ec7f5f99729d3711978d5f5cfabda5b4a916208527830f4caf3']
ARM=rep.ARMS[-1]; ALT='U7_same_doc_args_1of8'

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
    for name,h in [('model','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),('train','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5')]: files[Path('/opt/start/arch/inkling_2_mini')/(name+'.py')]=h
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

def prepare(out,seeds,rows):
    r=backend(); assert r.INKLING_D64_CFG==seeds[0]['config']
    starts,windows,ps,es,bias,meta,src,off=r.prepare(FIX,PANEL_DIR,out)
    assert (ps,es,meta)==(rep.PANEL,rep.EVAL,rep.MARG) and window_hash(windows)==es
    assert np.array_equal([w[0] for w in windows],rows[0,:,0])
    assert np.all(off[1:,0]>=off[:-1,1])
    tok=r.Tokenizer.from_file(str(FIX/'tokenizer/tokenizer.json'))
    codec=SimpleNamespace(detokenize=lambda ids: tok.decode(ids,skip_special_tokens=False))
    @functools.lru_cache(None)
    def positions(d,a,b):
        ids=src[a:b-1].tolist(); assert src[b-1]==r.IM.EOS_ID
        return r.args_targets(codec,ids,codec.detokenize(ids))[0]+a
    audits=[]
    for seed in (0,1):
        new,log,hashes=plan(src,off,starts[seed],positions,seed,r.IM.EOS_ID,r.IM.BOS_ID)
        assert len(new)==128 and hashes[0]==rep.BATCH[seed] and sum(x['selected'] for x in log)==16
        audits.append(dict(seed=seed,draw_seed=DRAW+seed,lane=LANE,rows=log,original_batch=hashes[0],new_batch=hashes[1],
                           changed_rows=sum(x['changed_start'] for x in log),fallback_rows=sum(x['no_match'] for x in log),
                           original_args=sum(x['old_args'] for x in log),new_args=sum(x['new_args'] for x in log)))
    # Private scratch: exact arrays for fresh per-seed processes, no pickle or model state.
    arrays={'bias':bias}; layout=[]
    for i,(nb,n,k,ws) in enumerate(windows):
        layout.append([int(nb),int(n),int(k),len(ws)])
        for j,w in enumerate(ws):
            for t,v in enumerate(w): arrays[f'{i}_{j}_{t}']=v
    np.savez(out/'inputs.npz',**arrays)
    rep.publish(out/'prepared.json',dict(audits=audits,layout=layout,npz_sha256=digest(out/'inputs.npz'),panel_sha256=ps,eval_sha256=es,args_marginal=meta,seed_file_sha256=SEEDS))
    print('PREPARED',[(x['changed_rows'],x['fallback_rows'],x['original_args'],x['new_args']) for x in audits],flush=True)

def fit(out,seeds,rows,s):
    if s==1: assert (out/'seed0.json').is_file()
    r=backend(); p=json.loads((out/'prepared.json').read_text()); a=p['audits'][s]
    assert p['npz_sha256']==digest(out/'inputs.npz') and p['args_marginal']==rep.MARG and p['seed_file_sha256']==SEEDS
    with np.load(out/'inputs.npz',allow_pickle=False) as z:
        bias=z['bias']; windows=[(nb,n,k,[tuple(z[f'{i}_{j}_{t}'] for t in range(3)) for j in range(m)]) for i,(nb,n,k,m) in enumerate(p['layout'])]
    assert window_hash(windows)==rep.EVAL and a['original_batch']==rep.BATCH[s] and a['seed']==s
    _,bits,stats=r._train_arm_worker((s,ARM,[x['new_start'] for x in a['rows']],bias,windows))
    assert stats['batch_sha256']==a['new_batch'] and all(stats[k]==seeds[s]['fit'][ARM][k] for k in ('init_o0_fro','init_d0_fro','init_head_fro','param_counts'))
    b=rows[s,:,0]; v=np.asarray(bits); assert v.shape==(48,) and np.isfinite(v).all() and (v>=0).all() and not v[b==0].any()
    rep.publish(out/f'seed{s}.json',dict(seed=s,fit=stats,scaled_bits=bits,prepared_sha256=digest(out/'prepared.json')))

def report(out,seeds,rows):
    p=json.loads((out/'prepared.json').read_text()); files=[json.loads((out/f'seed{s}.json').read_text()) for s in (0,1)]
    assert all(f['seed']==s and f['prepared_sha256']==digest(out/'prepared.json') and f['fit']['batch_sha256']==p['audits'][s]['new_batch'] for s,f in enumerate(files))
    paired=np.stack([np.column_stack((rows[s,:,0],rows[s,:,-1],f['scaled_bits'])) for s,f in enumerate(files)])
    res=rep.paired(paired,[ARM,ALT],[(ALT,ARM)]); res.update(passed=res['contrasts'][0]['strict_seed_wins']==2,
        seed_file_sha256=SEEDS,panel_sha256=rep.PANEL,eval_sha256=rep.EVAL,args_marginal=rep.MARG,audits=p['audits'],per_repo_bytes_control_treatment=paired.tolist())
    rep.publish(out/'result.json',res); print('COMPLETE',res['passed'],res['contrasts'],flush=True)

if __name__=='__main__':
    unit=sys.argv[1]; out=Path(sys.argv[2]).resolve(strict=True)
    assert os.sched_getaffinity(0)=={42} and os.getpriority(os.PRIO_PROCESS,0)>=15
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert unit in ('prepare','seed0','seed1','report'); (out/(unit+'.started')).touch(exist_ok=False)
        s,r=originals(out)
        if unit=='prepare': prepare(out,s,r)
        elif unit=='report': report(out,s,r)
        else: fit(out,s,r,int(unit[-1]))
