"""python3 -I control.py audit|resume. Local frozen T384 inputs, never written."""
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent/'inkling12-gains-ctx384'
LONG = Path('/tmp/sr50-ctx384-out')
OUT = Path('/tmp/sr50-matched-t96-out')
SOURCE = '32ee7605aa3fa8f2e7a4487905556b57838ace8867ae251d331f0ebbc0e47304'
ARMS = {'parent': ROOT/'sr-69/exp08-inkling-noloop-60m', 'gain': HERE.parent/'inkling12-subscale-only/recipe'}
SEEDS = range(56,60)

def read(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, obj):
    if p.exists():
        assert read(p) == obj, f'Conflicting endpoint: {p}'
        return
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n'); tmp.replace(p)

def panel(seed): return 'A' if seed < 58 else 'B'
def data():
    assert sha(LONG/'windows.npz') == SOURCE
    assert (LONG/'panel.json').read_bytes() == (BASE/'panel.json').read_bytes()
    sets = read(BASE/'panel.json')['sets']
    rows = {}; audit = {}; denominators = {}
    with np.load(LONG/'windows.npz', allow_pickle=False) as z:
        v,b,e = map(int,z['v']); lens = z['lens']
        for k,n in [('train',640),('A',60),('B',60)]:
            ids,mask,nb = z[k],z[k+'mask'],z[k+'bytes']
            assert ids.shape == mask.shape == (n,384) and mask.dtype == bool and not mask[:,:289].any()
            assert np.all(ids[:,0] == b) and nb.shape == (n,) and np.all(nb > 0)
            u = np.concatenate([ids[:,:1], ids[:,289:]], axis=1)
            m = np.concatenate([mask[:,:1],mask[:,289:]], axis=1)
            assert u.shape == (n,96) and not m[:,0].any()
            short=[]; long=[]; h=hashlib.sha256()
            for x,y,before,after,raw in zip(ids,u,mask,m,nb):
                p,q = np.flatnonzero(before),np.flatnonzero(after)
                assert len(p) >= 4 and np.array_equal(p-288,q) and np.array_equal(x[p],y[q])
                # Each predictor is in the same row, including q=1 -> BOS at index 0.
                assert min(q-1)>=0 and (min(q)!=1 or y[0]==b)
                h.update(np.asarray([len(q),raw,*y[q]],dtype='<i8').tobytes())
                short.append((y,96,q)); long.append((x,384,p))
            rows[k]=(long,short); denominators[k]=int(nb.sum())
            assert denominators[k]==sets[k]['arg_bytes'] and int(m.sum())==sets[k]['arg_tokens']
            audit[k]=dict(windows=n,selected_before_289=int(mask[:,:289].sum()),position_1_BOS_targets=int(m[:,1].sum()),arg_tokens=int(m.sum()),raw_utf8_bytes=int(nb.sum()),ordered_target_ids_and_raw_bytes_sha256=h.hexdigest())
    return rows, SimpleNamespace(vocab_size=v,bos_id=b,eos_id=e),lens,denominators,audit

def replay(train,seed):
    rng=np.random.RandomState(10000+seed); h=hashlib.sha256(); count=0
    for _ in range(100):
        idx=rng.randint(0,len(train),size=2)
        h.update(np.concatenate([train[i][0] for i in idx]).astype('<i8').tobytes()); h.update(idx.astype('<i8').tobytes())
        for i in idx:
            p=train[i][2]; h.update(p.astype('<i8').tobytes()); count+=len(p)
    return h.hexdigest(),count

def worker(arm,seed):
    dest=OUT/f'{arm}-{seed}.json'; assert not dest.exists() and (LONG/'results.json').is_file()
    rows,spec,lens,nb,_=data(); train,ev=rows['train'][1],rows[panel(seed)][1]
    os.environ['PROXY_RECIPE']=str(ARMS[arm]); sys.path[:0]=[str(BASE),'/task']; import run as R
    assert Path(R.M.__file__).resolve()==ARMS[arm]/'model.py' and Path(R.O.__file__).resolve()==ARMS[arm]/'optim_zero1.py'
    cfg=dict(loop_num_passes=1,loop_start=3,loop_end=9,layers=12,n_layers_per_attn_res_block=3)
    a=R.run_arm_seed(arm,cfg,seed,spec,lens,train,ev,100)
    a.update(raw_arg_bytes=nb[panel(seed)],arg_bits=a['swa_arg']*sum(int(lens[x[p]].sum()) for x,_,p in ev),pid=os.getpid(),source_sha256=SOURCE,harness_sha256=sha(BASE/'run.py'))
    a['span_bpb']=a['arg_bits']/a['raw_arg_bytes'];save(dest,a)

def main(mode):
    rows,_,_,nb,sets=data(); streams={}
    for seed in SEEDS:
        l,n=replay(rows['train'][0],seed); s,m=replay(rows['train'][1],seed); assert n==m
        streams[str(seed)]=dict(t384=l,t96=s,sampled_arg_tokens=n,t96_context_loss_targets=19000-n,t384_context_loss_targets=76600-n)
    audit=dict(source_sha256=SOURCE,panel_sha256=sha(BASE/'panel.json'),sets=sets,streams=streams)
    if mode=='audit': print(json.dumps(audit,indent=2));return
    assert mode=='resume' and read(HERE/'audit.json')==audit
    ref=read(LONG/'results.json'); models={k:sha(v/'model.py') for k,v in ARMS.items()}
    assert ref['sources']==models and all(sha(v/'optim_zero1.py')==ref['optimizer'] for v in ARMS.values())
    OUT.mkdir(exist_ok=True); pairs=[]; ends=[]
    with (OUT/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for ix,seed in enumerate(SEEDS):
            tag=panel(seed); st=streams[str(seed)]; short={}; long={}; rr=ref['pairs'][ix]; assert (rr['seed'],rr['panel'])==(seed,tag)
            for arm in ARMS:
                prev=read(LONG/f'{arm}-{seed}.json'); assert (prev['seed'],prev['arm'],prev['steps'])==(seed,arm,100)
                assert (prev['sample_hash'],prev['sampled_arg_tokens'],prev['raw_arg_bytes'])==(st['t384'],st['sampled_arg_tokens'],nb[tag])
                long[arm]=prev['span_bpb']; assert rr[arm]==long[arm]
                p=OUT/f'{arm}-{seed}.json'
                if not p.exists(): subprocess.run([sys.executable,'-I',__file__,'worker',arm,str(seed)],check=True)
                a=read(p); assert (a['seed'],a['arm'],a['steps'],a['n_params'])==(seed,arm,100,prev['n_params'])
                assert (a['sample_hash'],a['sampled_arg_tokens'],a['raw_arg_bytes'])==(st['t96'],st['sampled_arg_tokens'],nb[tag])
                assert a['source_sha256']==SOURCE and a['harness_sha256']==sha(BASE/'run.py') and a['cut']==144
                assert set(a['isolation'])=={'future','cross_document'} and max(a['isolation'].values())==a['causal_max_logit_diff']<=1e-3
                short[arm]=a['span_bpb']; assert math.isfinite(short[arm]) and short[arm]==a['arg_bits']/nb[tag]; ends.append(a)
            sd=short['gain']-short['parent']; ld=long['gain']-long['parent']; assert ld==rr['delta']
            pairs.append(dict(seed=seed,panel=tag,t96=short,t384=long,t96_delta=sd,t384_delta=ld,exploratory_long_minus_short=ld-sd)); print(pairs[-1],flush=True)
        assert len({a['pid'] for a in ends})==8
        result=dict(claim='0f03989',pairs=pairs,strict_short_wins=sum(p['t96_delta']<0 for p in pairs),mean_t96_delta=sum(p['t96_delta'] for p in pairs)/4,mean_exploratory_long_minus_short=sum(p['exploratory_long_minus_short'] for p in pairs)/4,per_arm=ends,models=models,optimizer=ref['optimizer'],t384_result_sha256=sha(LONG/'results.json'),input_slots_per_fit={'t96':19200,'t384':76800},real_targets_per_fit={'t96':19000,'t384':76600},steps_per_fit=100,examples_per_fit=200)
        save(OUT/'results.json',result)

if __name__=='__main__':
    if sys.argv[1]=='worker': worker(sys.argv[2],int(sys.argv[3]))
    else: main(sys.argv[1])
