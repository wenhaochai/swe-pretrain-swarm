"""python3 -I screen.py resume. Only fixed fits are callable; no checkpoints written."""
import sys,os,fcntl,subprocess,json,hashlib,math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'): os.environ[k]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false');sys.dont_write_bytecode=True
H=Path(__file__).resolve().parent; ROOT=H.parents[1]; BASE=H.parent/'inkling12-gains-ctx384'; RECIPE=H.parent/'inkling12-subscale-only/recipe'; BR='sr-50/inkling12-fixed384'; CLAIM='b3c04e2c42d3e45afe4140019465ee767fabd2452bed292b0d11644f4994f054'; LOCK=Path('/tmp/sr50-fixed384-fit.lock'); SEEDS=range(56,60)
os.environ['PROXY_RECIPE']=str(RECIPE);sys.path[:0]=[str(H), str(BASE), '/task'];import inputs

def git(*args):return subprocess.check_output(['git','-C',str(ROOT),*map(str,args)],text=True).strip()
def read(p):return json.loads(p.read_text())
def save(p,r):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');tmp.replace(p)
def dest(s): return H/f'fixed-{s}.json'
def tag(s):return 'A' if s<58 else 'B'
def sources():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in H.glob('*.py')}
def gate(r,s,au):
    st=au['streams'][str(s)]; panel=au['sets'][tag(s)]
    assert (r['arm'],r['seed'],r['steps'],r['swa_n'],r['n_params'],r['guard_checks'])==('fixed',s,100,6,916736,102)
    assert all(r[k]==st[k] for k in ('sample_hash','sampled_arg_tokens','supervision_hash')) and r['sources']==sources()
    assert r['raw_arg_bytes']==panel['raw_arg_bytes'] and r['arg_bits']==r['swa_arg']*panel['covered_token_bytes'] and r['span_bpb']==r['arg_bits']/r['raw_arg_bytes']
    assert all(math.isfinite(r[k]) and r[k]>0 for k in ('arg_bits','span_bpb','swa_all','train_s')) and set(r['isolation'])=={'cross_document','future'} and max(r['isolation'].values())==r['causal_max_logit_diff']<=1e-3
    init=r['initialization'];assert (init['init_seed'],init['gain_elements'])==(1337+s,1536) and len(init['equal_state_sha256'])==64
    assert (r['synthetic'] is not None)==(s==56)

def worker(s,fd):
    # The lock file description survives driver death until active workers finish.
    assert s in SEEDS and os.path.samestat(os.fstat(fd),LOCK.stat());fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not dest(s).exists(); train,panels,spec,lens,au=inputs.setup();assert au==read(H/'audit.json')
    import fixed_fit as F
    assert F.torch.get_num_threads()==1 and Path(F.M.__file__).resolve()==RECIPE/'model.py' and Path(F.O.__file__).resolve()==RECIPE/'optim_zero1.py'
    r=F.run_arm_seed('fixed',dict(loop_num_passes=1,loop_start=3,loop_end=9,layers=12,n_layers_per_attn_res_block=3),s,spec,lens,train,panels[tag(s)],100)
    r.update(raw_arg_bytes=au['sets'][tag(s)]['raw_arg_bytes'],arg_bits=r['swa_arg']*au['sets'][tag(s)]['covered_token_bytes'],pid=os.getpid(),sources=sources(),torch_version=str(F.torch.__version__),numpy_version=F.np.__version__,python=sys.version)
    r['span_bpb']=r['arg_bits']/r['raw_arg_bytes'];gate(r,s,au);save(dest(s),r);print('validated endpoint',s,r['span_bpb'],flush=True)

def publish(paths,title):
    args=[str(p.relative_to(ROOT)) for p in paths];git('add','--',*args)
    if git('diff','--cached','--name-only','--',*args):git('commit','--only','-m',title,'-m','Builds-on: sr-50/inkling12-gains-ctx384@4ed22ecf1e50dcec5b4d701b61402ac6794ae092','-m','Co-Authored-By: Claude Code <noreply@anthropic.com>','--',*args)
    git('push','origin','HEAD:refs/heads/'+BR)

def resume(lock):
    assert git('branch','--show-current')==BR
    au=inputs.setup()[-1]
    if (H/'audit.json').exists():assert au==read(H/'audit.json')
    else:save(H/'audit.json',au)
    publish([H/'audit.json'],'Validate full-loss T384 inputs and historical endpoints before fitting')
    hist=read(BASE/'results.json');pairs=[]
    for batch in ((56,57),(58,59)):
        for s in batch:
            if dest(s).exists():gate(read(dest(s)),s,au)
        def work(s):
            if not dest(s).exists():subprocess.run([sys.executable,'-I',__file__,'worker',str(s),str(lock.fileno())],pass_fds=(lock.fileno(),),check=True)
        with ThreadPoolExecutor(2) as pool:list(pool.map(work,batch))
        for s in batch:
            r=read(dest(s));gate(r,s,au);old=hist['pairs'][s-56];assert old['seed']==s and old['panel']==tag(s)
            f=r['span_bpb'];g=old['gain'];p=old['parent'];pairs.append(dict(seed=s,panel=tag(s),parent=p,fixed=f,learned=g,learned_minus_fixed=g-f,fixed_minus_learned=f-g,fixed_minus_parent=f-p,learned_minus_parent=g-p));print(pairs[-1],flush=True)
        publish([dest(s) for s in batch],f'Preserve both validated fixed-gain endpoints for {tag(batch[0])}')
    assert len({read(dest(s))['pid'] for s in SEEDS})==4
    means={k:sum(x[k] for x in pairs)/4 for k in pairs[0] if k not in ('seed','panel')};wins=sum(x['learned_minus_fixed']<0 for x in pairs);result=dict(claim=CLAIM,pairs=pairs,arithmetic_means=means,strict_learning_wins=wins,criterion_met=wins==4)
    if (H/'results.json').exists():assert read(H/'results.json')==result
    else:save(H/'results.json',result)
    attempt=read(H/'attempt.json');attempt.update(status='completed_cpu_only',strict_learning_wins=wins,mean_learned_minus_fixed=means['learned_minus_fixed'],results='results.json');save(H/'attempt.json',attempt)
    message=f"Learning beat fixed in {wins}/4 pairs; mean learned minus fixed {means['learned_minus_fixed']:+.6f}; fixed minus parent {means['fixed_minus_parent']:+.6f} exact argument BPB."
    (ROOT/'HANDOFF.md').write_text('\n'.join([f'Claim {CLAIM[:7]}: learning attention/FFN gains vs fixing them at 2/.5 on full-loss T384.',message,'Seeds 56–59: '+', '.join(f"{x['learned_minus_fixed']:+.6f}" for x in pairs)+' (learned minus fixed).', 'Only four new frozen-arm CPU fits; no GPU, dev or fitted artifacts. Reused known scalar endpoints: 4ed22ecf1.',f'Complete; all pairs in {BR}/results.json. Two reused train panels, not a production or equivalence test.'])+'\n');publish([H/'results.json',H/'attempt.json',ROOT/'HANDOFF.md'],'Publish all frozen versus learned comparisons regardless of sign')
    rev=BR+'@'+git('rev-parse','HEAD');comment=message+' Seed deltas (56–59): '+', '.join(f"{x['learned_minus_fixed']:+.6f}" for x in pairs)+'. No official dev/GPU. '+rev
    if rev not in git('bug','bug','show',CLAIM):git('bug','bug','comment','new',CLAIM,'--non-interactive','-m',comment)
    ref='refs/bugs/'+CLAIM;git('push','origin',ref+':'+ref);print(comment,flush=True)

if __name__=='__main__':
    if sys.argv[1:] == ['resume']:
        with LOCK.open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:sys.exit('Another fixed384 run holds the exclusive lock.')
            resume(lock)
    else:
        assert len(sys.argv)==4 and sys.argv[1]=='worker';worker(int(sys.argv[2]),int(sys.argv[3]))
