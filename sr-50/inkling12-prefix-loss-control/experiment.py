"""python3 -I experiment.py audit | resume. No launcher, accelerator or dev split."""
import os, sys, hashlib, json, math, fcntl, subprocess
from pathlib import Path
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'): os.environ[var]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''; sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; SHORT=HERE.parent/'inkling12-gains-matched-t96'
sys.path[:0]=[str(HERE),str(SHORT),'/task']; import control as C
import numpy as np
from objective import toy
BRANCH='sr-50/inkling12-prefix-loss-control'; CLAIM='3441f4baaa35ee1ab790df79eebe5a519e6dc7923e74bbde5085737598804013'
ATTR='Co-Authored-By: Claude Code <noreply@anthropic.com>'
read,sha=C.read,C.sha

def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*map(str,args)],text=True).strip()

def pin(p,d): assert sha(p)==d,p

def files():return {p.name:sha(p) for p in [HERE/'objective.py',HERE/'restricted_run.py',HERE/'experiment.py',C.BASE/'run.py',SHORT/'control.py']}

def setup():
    # Optional cold recovery: replay ONLY the original train prep (never study.main or historical fits).
    if not (C.LONG/'windows.npz').exists():
        import tempfile
        cache=Path(tempfile.mkdtemp(prefix='sr50-prefix-prep-')); env=os.environ.copy();env['PROXY_RECIPE']=str(C.ARMS['parent'])
        subprocess.run([sys.executable,'-I','-c',"import sys;from pathlib import Path; sys.path.insert(0,sys.argv[1]); import study; study.prep(Path(sys.argv[2]))",str(C.BASE),str(cache)],env=env,check=True); C.LONG=cache
    rows,spec,lens,nb,sets=C.data(); au=read(SHORT/'audit.json'); assert sets==au['sets'] and nb=={'train':74925,'A':6586,'B':7111}
    pin(SHORT/'audit.json','b4b3a8edf10e30cfdfe8169a65d8a7bc286a522859bea74436c9f2346233ab40');pin(SHORT/'results.json','e91a3efdbc351d07fd8c1cb4b7bbb7b4e842801dc3cd02abc41336e225cbf616');pin(HERE/'full_endpoints.json','0f82b5ae58887b87de4c2a5c74474d8a9d6e25bf5d64bf9a26f39be52e09fe0d');pin(C.BASE/'panel.json',au['panel_sha256'])
    streams={}; full=read(HERE/'full_endpoints.json'); short=read(SHORT/'results.json'); cover={}
    for tag in ('A','B'): cover[tag]=sum(int(lens[x[p]].sum()) for x,_,p in rows[tag][0])
    for arm,p in C.ARMS.items():
        assert sha(p/'model.py')==full['sources'][arm]==short['models'][arm] and sha(p/'optim_zero1.py')==full['optimizer']==short['optimizer']
    for seed in C.SEEDS:
        tag=C.panel(seed); st=au['streams'][str(seed)]
        for i,k in enumerate(('t384','t96')):assert C.replay(rows['train'][i],seed)==(st[k],st['sampled_arg_tokens'])
        rng=np.random.RandomState(10000+seed); h=hashlib.sha256()
        for _ in range(100):
            batch=[rows['train'][1][i] for i in rng.randint(0,640,2)]; h.update(np.concatenate([x[1:] for x,_,_ in batch]).astype('<i8').tobytes()); h.update(np.concatenate([np.where(np.isin(np.arange(1,96),p),1,.28) for _,_,p in batch]).astype('<f4').tobytes())
        streams[str(seed)]={**st,'supervision_hash':h.hexdigest()}
        i=seed-56; fp,sp=full['pairs'][i],short['pairs'][i]; assert fp['seed']==sp['seed']==seed and fp['panel']==sp['panel']==tag
        for name,r in [('t384',full),('t96',short)]:
            assert len(r['per_arm'])==len({a['pid'] for a in r['per_arm']})==8
            for arm in C.ARMS:
                a,=[a for a in r['per_arm'] if (a['seed'],a['arm'])==(seed,arm)]; validate(a,arm,seed,st[name],st,nb[tag],cover[tag]); assert a['span_bpb']==sp[name][arm]
                if name=='t384':assert a['span_bpb']==fp[arm]
                else:assert a['source_sha256']==C.SOURCE and a['harness_sha256']==sha(C.BASE/'run.py') and a['cut']==144 and max(a['isolation'].values())==a['causal_max_logit_diff']
            assert sp[name+'_delta']==sp[name]['gain']-sp[name]['parent']
        assert fp['delta']==sp['t384_delta']
    return rows,spec,lens,nb,dict(sets=sets,streams=streams,covered_token_bytes=cover,panel_sha256=au['panel_sha256'],input_file_sha256=C.SOURCE,toy=toy(),sources=files())

def validate(a,arm,seed,h,st,n,covered):
    assert (a['arm'],a['seed'],a['steps'],a['n_params'])==(arm,seed,100,916736+(1536 if arm=='gain' else 0))
    assert (a['sample_hash'],a['sampled_arg_tokens'],a['raw_arg_bytes'])==(h,st['sampled_arg_tokens'],n)
    assert a['arg_bits']==a['swa_arg']*covered and a['span_bpb']==a['arg_bits']/n and all(math.isfinite(a[k]) and a[k]>0 for k in ('swa_arg','swa_all','arg_bits','span_bpb','train_s','total_s')) and 0<=a['causal_max_logit_diff']<=1e-3

def gate(a,arm,seed,nb,au):
    tag=C.panel(seed);st=au['streams'][str(seed)]; validate(a,arm,seed,st['t384'],st,nb[tag],au['covered_token_bytes'][tag]); assert a['supervision_hash']==st['supervision_hash'] and a['sources']==au['sources'] and a['swa_snapshots']==6
    assert a['cut']==576 and set(a['isolation'])=={'future','cross_document'} and max(a['isolation'].values())==a['causal_max_logit_diff']

def worker(arm,seed,cache):
    C.LONG=Path(cache);rows,spec,lens,nb,_=C.data(); au=read(HERE/'audit.json');tag=C.panel(seed);os.environ['PROXY_RECIPE']=str(C.ARMS[arm]); import restricted_run as R
    assert R.torch.get_num_threads()==1 and Path(R.M.__file__).resolve()==C.ARMS[arm]/'model.py' and Path(R.O.__file__).resolve()==C.ARMS[arm]/'optim_zero1.py'
    a=R.run_arm_seed(arm,dict(loop_num_passes=1,loop_start=3,loop_end=9,layers=12,n_layers_per_attn_res_block=3),seed,spec,lens,rows['train'][0],rows[tag][0],100);a.update(pid=os.getpid(),sources=files(),raw_arg_bytes=nb[tag],arg_bits=a['swa_arg']*au['covered_token_bytes'][tag],torch_version=str(R.torch.__version__),numpy_version=np.__version__,python_version=sys.version);a['span_bpb']=a['arg_bits']/nb[tag];gate(a,arm,seed,nb,au); C.save(HERE/f'{arm}-{seed}.json',a)

def publish(paths,msg):
    git('add','--',*paths)
    if git('diff','--cached','--name-only','--',*paths):git('commit','--only','-m',msg,'-m',ATTR,'--',*paths)
    git('push','origin',f'HEAD:refs/heads/{BRANCH}')

def resume(nb,au):
    assert git('branch','--show-current')==BRANCH and au==read(HERE/'audit.json'); ends=[]; pairs=[]; old=read(SHORT/'results.json')['pairs']
    for seed in C.SEEDS:
        paths=[HERE/f'{arm}-{seed}.json' for arm in C.ARMS]; jobs=[subprocess.Popen([sys.executable,'-I',__file__,'worker',arm,str(seed),str(C.LONG)]) for arm,p in zip(C.ARMS,paths) if not p.exists()]; codes=[j.wait() for j in jobs]; assert not any(codes),codes
        new={}
        for arm,p in zip(C.ARMS,paths):
            a=read(p); gate(a,arm,seed,nb,au);new[arm]=a['span_bpb']; ends.append(a)
        publish(paths,f'Preserve validated restricted T384 endpoints for seed {seed}')
        o=old[seed-56]; order=['parent','gain','delta']; vector=lambda d:[d['parent'],d['gain'],d['gain']-d['parent']]; l,m,s=map(vector,(o['t384'],new,o['t96']));pairs.append(dict(seed=seed,panel=C.panel(seed),restricted=dict(zip(order,m)),full_minus_restricted=dict(zip(order,[a-b for a,b in zip(l,m)])),restricted_minus_short=dict(zip(order,[a-b for a,b in zip(m,s)]))))
    assert len({a['pid'] for a in ends})==8;means={k:{v:sum(p[k][v] for p in pairs)/4 for v in order} for k in ('restricted','full_minus_restricted','restricted_minus_short')};wins=sum(p['restricted']['delta']<0 for p in pairs)
    result=dict(pairs=pairs,means=means,strict_wins=wins,criterion_met=wins==4);C.save(HERE/'results.json',result); a=read(HERE/'attempt.json');a.update(status='completed_cpu_only',results=result);(HERE/'attempt.json').write_text(json.dumps(a,indent=2)+'\n')
    msg=f"Restricted T384 gain-parent: {wins}/4 strict wins; mean {means['restricted']['delta']:+.6f} exact argument BPB. Exploratory mean gain-delta contrasts full minus restricted {means['full_minus_restricted']['delta']:+.6f}, restricted minus short {means['restricted_minus_short']['delta']:+.6f}."
    (ROOT/'HANDOFF.md').write_text('\n'.join([f'Claim {CLAIM[:7]}: suffix-only supervision with full T384 train/score.',msg,'All eight CPU fits validated and saved; no GPU job or dev measurement.','Historical results known. Restricted vs short changes train/eval context, BOS predictor and compute.','Complete; per-seed/per-arm BPB and signed contrasts in '+BRANCH+'/results.json.'])+'\n');publish([HERE/'results.json',HERE/'attempt.json',ROOT/'HANDOFF.md'],'Publish restricted-loss endpoints and exploratory contrasts'); marker=BRANCH+'@'+git('rev-parse','HEAD');ref='refs/bugs/'+CLAIM
    if marker not in git('bug','bug','show',CLAIM):git('bug','bug','comment','new',CLAIM,'--non-interactive','-m',msg+' Full minus restricted changes prefix supervision at fixed context; restricted minus short changes training and scoring context, boundary predictor and compute. Train-only, not dev. '+marker)
    git('push','origin',ref+':'+ref);print(msg,marker,flush=True)

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],int(sys.argv[3]),sys.argv[4])
    elif sys.argv[1]=='audit':print(json.dumps(setup()[-1],indent=2))
    else:
        assert sys.argv[1:] == ['resume']; lock=open('/tmp/sr50-prefix-loss-control.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB); *_,nb,au=setup();resume(nb,au)
