"""CPU-only driver. python3 -I screen.py resume; no historical fit entrypoint."""
from pathlib import Path
import sys,os,json,subprocess,fcntl,hashlib,math
from concurrent.futures import ThreadPoolExecutor
H=Path(__file__).resolve().parent; ROOT=H.parents[1]; FIX=H.parent/'inkling12-fixed384'; BASE=H.parent/'inkling12-gains-ctx384'; RECIPE=H.parent/'inkling12-subscale-only/recipe'
BR='sr-50/inkling12-split384'; REV='930b0e918f1c9cb99127f8b9b694515962c78856'; ARMS=('freeze_attention','freeze_ffn'); LOCK=Path('/tmp/sr50-fixed384-fit.lock')
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',PROXY_RECIPE=str(RECIPE));sys.dont_write_bytecode=True;sys.path[:0]=list(map(str,(H,FIX,BASE,'/task')))
import inputs

def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()
def read(p):return json.loads(p.read_bytes())
def dest(s,a):return H/f'{a}-{s}.json'
def save(p,r):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n'); tmp.replace(p)
def setup():
    assert not git('diff',REV,'--',str(FIX)) and not git('diff','HEAD','--',str(H/'*.py'))
    t,p,c,l,au=inputs.setup(); assert au==read(FIX/'audit.json'); return t,p,c,l,au

def worker(s,a,fd):
    assert s in inputs.SEEDS and a in ARMS and not dest(s,a).exists() and os.path.samestat(os.fstat(fd),LOCK.stat());fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    t,p,c,l,au=setup(); import partial_fit as F
    assert F.torch.get_num_threads()==1 and Path(F.M.__file__)==RECIPE/'model.py' and Path(F.O.__file__)==RECIPE/'optim_zero1.py'
    tag='A' if s<58 else 'B'; r=F.run_arm_seed(a,dict(loop_num_passes=1,loop_start=3,loop_end=9,layers=12,n_layers_per_attn_res_block=3),s,c,l,t,p[tag],100)
    panel=au['sets'][tag];r.update(panel=tag,raw_bytes=panel['raw_arg_bytes'],arg_bits=r['swa_arg']*panel['covered_token_bytes'],source_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in H.glob('*.py')});r['bpb']=r['arg_bits']/r['raw_bytes']; validate(r,s,a,au);save(dest(s,a),r);print('validated',s,a,r['bpb'],flush=True)

def validate(r,s,a,au):
    f=read(FIX/f'fixed-{s}.json'); assert (r['arm'],r['seed'],r['steps'],r['swa_n'],r['n_params'],r['guard_checks'])==(a,s,100,6,917504,102)
    assert all(r[k]==au['streams'][str(s)][k]==f[k] for k in ('sample_hash','supervision_hash','sampled_arg_tokens'))
    assert r['initialization_sha256']==f['initialization']['equal_state_sha256'] and max(r['isolation'].values())<=1e-3
    assert set(r['frozen_names'])=={f'layers.{i}.post_{"attn" if a==ARMS[0] else "mlp"}_scale' for i in range(12)}
    assert r['source_sha256']=={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in H.glob('*.py')} and r['bpb']==r['arg_bits']/r['raw_bytes'] and math.isfinite(r['bpb'])

def publish(files,title):
    paths=[str(f.relative_to(ROOT)) for f in files];git('add','--',*paths)
    if git('diff','--cached','--name-only','--',*paths):git('commit','--only','-m',title,'-m','Builds-on: sr-50/inkling12-fixed384@'+REV,'-m','Co-Authored-By: Claude Code <noreply@anthropic.com>','--',*paths)
    git('push','origin','HEAD:refs/heads/'+BR)

def resume(fd):
    assert git('branch','--show-current')==BR and git('rev-parse','HEAD')==git('ls-remote','origin','refs/heads/'+BR).split()[0]
    au=setup()[-1]; old=read(FIX/'results.json')['pairs']; pairs=[]
    for s in inputs.SEEDS:
        def fit(a):
            if not dest(s,a).exists():subprocess.run([sys.executable,'-I',__file__,'worker',str(s),a,str(fd)],pass_fds=(fd,),check=True)
        with ThreadPoolExecutor(2) as pool:list(pool.map(fit,ARMS))
        x,y=[read(dest(s,a)) for a in ARMS]; validate(x,s,ARMS[0],au); validate(y,s,ARMS[1],au)
        assert x['trace']['1']['common_backward_sha256']==y['trace']['1']['common_backward_sha256']
        f=old[s-56]; assert f['seed']==s and f['panel']==x['panel']==y['panel'] and f['learned']==au['pairs'][s-56]['gain'] and f['fixed']==read(FIX/f'fixed-{s}.json')['span_bpb']
        z,b=f['fixed'],f['learned']; u,v=x['bpb'],y['bpb']; pairs.append(dict(seed=s,panel=f['panel'],both_fixed=z,ffn_learns=u,attention_learns=v,both_learn=b,direct=u-v,ffn_only_minus_fixed=u-z,attention_only_minus_fixed=v-z,ffn_only_minus_both=u-b,attention_only_minus_both=v-b,interaction=b-v-u+z)); publish([dest(s,a) for a in ARMS],f'Preserve validated selective-gain pair for seed {s}')
    means={k:sum(r[k] for r in pairs)/4 for k in pairs[0] if k not in ('seed','panel')};save(H/'results.json',dict(pairs=pairs,means=means,attention_only_wins=sum(r['direct']>0 for r in pairs),ffn_only_wins=sum(r['direct']<0 for r in pairs)));print(means,flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['resume']:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);resume(lock.fileno())
    else:
        assert sys.argv[1]=='worker' and len(sys.argv)==5;worker(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
