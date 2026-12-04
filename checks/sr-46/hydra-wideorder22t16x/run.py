"""Shared in-memory HEAD preparation; fork two pinned single-threaded wide fits."""
import hashlib, importlib.util, inspect, json, math, os, sys, traceback, warnings
from pathlib import Path

HOME=Path(__file__).resolve().parent
WS=HOME.parent
R=WS/'hydra-repotransfer46/run.py'
STD=WS/'hydra-headradius46/check.py'
GAIN=WS/'hydra-gainlr46/run.py'
PROD=WS/'inkling2-hydra-preflightfix46/optim_zero1.py'
SEEDS=(46211,46212)
ARMS=('wideorder22t16x',)
ARCH=WS/'hydra-gainwhole46'
EVAL_CPUS=((27,34,40,44),(28,35,41,45))
AGES=(0,32,96,256)
LR=.02
assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def pinned(p,h):
    assert sha(p)==h,p
    return p.read_text()
def execute(txt,p): exec(compile(txt,str(p),'exec'),globals())
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
def atomic(p,obj):
    tmp=p.with_suffix('.tmp')
    with tmp.open('x') as fh:
        json.dump(obj,fh,allow_nan=False);fh.write('\n');fh.flush();os.fsync(fh.fileno())
    os.link(tmp,p);tmp.unlink()
    fd=os.open(p.parent,os.O_RDONLY);os.fsync(fd);os.close(fd)

def prepare():
    global panels, counts, std, gain, prod, b1,b2,eps,mgn
    assert set(os.sched_getaffinity(0))==set(sum(EVAL_CPUS,()))
    os.sched_setaffinity(0,{27})
    # Use historical setup in its original order. Historical base checks that
    # argv[1] is a nonexistent output; we never call its writer.
    assert len(sys.argv)==1
    sys.argv.append(str(HOME/'unused'))
    ref=pinned(R,'2f33f51161077ca863bf87bd62158087df2e4d03bc7b758853fd1b96b99a4e0b')
    execute(ref[ref.index('base_path='):ref.index('seed=int(sys.argv')],R)
    # Retain references to the already fitted codec and actual old exclusion
    # sets, without changing documents, fit rows, pack order, or tokenizer.
    frag=ref[ref.index('loader=inspect'):ref.index('transfer=list')]
    mark="exec(compile(loader,str(f),'exec'),s.__dict__)"
    assert frag.count(mark)==1
    execute(frag.split(mark)[0],R)
    global loader
    end='    return vocab_sz';assert loader.count(end)==1
    loader=loader.replace(end,"    global head_tok,head_orig,head_crops,head_fit_repos\n    import hashlib\n    head_tok=ctok; head_orig=set(original); head_fit_repos=head_orig-val_repos\n    head_crops={hashlib.sha256(tx.encode()).digest() for _,tx,_ in docs}\n"+end)
    win=module('wide_windows',HOME/'windows.py'); loader=win.instrument(loader,s)
    execute(mark+frag.split(mark)[1],R)
    sys.argv.pop()
    global eos,x,y,weight
    panels={'original':ordered,'transfer':list(s.transfer_packs.values())}
    assert len(s.head_fit_repos)==152 and len(s.head_orig)==166 and len(x)==1469
    def count(d):
        seq,am,nb=d
        return [nb,int(am[1:].sum()),int(((~am[1:])&(seq[1:]!=eos)).sum())]
    from nanotb.appl import decode_offsets
    cp=ARCH/'cohort.py';pinned(cp,'8bcb2decba8817dd1bf1c94b419dde336ab05bc3bb9a08528a116034e2ac83af');coh=module('fresh_cohort',cp)
    global full, den
    panels['fresh'],audit,full,den=coh.make_panel(s,s.head_tok,decode_offsets)
    counts={p:[count(row) for row in docs] for p,docs in panels.items()}
    assert len(panels['fresh'])==32 and [sum(v[i] for v in counts['transfer']) for i in range(3)]==[7962,3002,29702]
    baseline=json.loads((ARCH/'selection.json').read_bytes()); assert counts==baseline['counts'] and audit==baseline['audit'] and den==baseline['whole_den']
    assert not s._DEV_EVENTS and V==2048; nx,ny,nw,exposure=win.make(s,x,y,weight);x,y,weight=map(torch.from_numpy,(nx,ny,nw));atomic(HOME/'exposure.json',exposure)
    atomic(HOME/'selection.json',dict(counts=counts,audit=audit,whole_den=den,plan=sha(HOME/'plan.json'),cohort=sha(cp)))
    execute(ref[ref.index('@torch.inference_mode()'):ref.index('for step,batch')],R)
    shift=WS/'hydra-headshift46/run.py';text=pinned(shift,'6883a8facd4cc0bd54d84de8a07277bf8eea59428e6a6ad00f866296bba145ca')
    execute(text[text.index('@torch.inference_mode()\ndef causal'):text.index('for step in range(257)')],shift)
    std=pinned(STD,'ea7c27cab648780efade0bcfe42119c33214d6b41b9a5bf6625e5a23e78e1769')
    gain=pinned(GAIN,'9ad6e6ec17e26d7541aa513f305a43228733683d8c6839762eeda13ea2aa6890')
    pinned(PROD,'ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a');prod=module('pinned_optimizer',PROD)
    sig=inspect.signature(prod.ShardedInklingMuonH).parameters
    b1,b2,eps,mgn=[sig[k].default for k in ('beta1','beta2','eps','max_grad_norm')]
    assert (b1,b2,eps,mgn)==(.9,.98,1e-20,1.) and not s._DEV_EVENTS

def worker(arm,seed,cpu):
    import textwrap
    global m
    os.sched_setaffinity(0,{cpu});assert os.sched_getaffinity(0)=={cpu} and torch.get_num_threads()==1
    print('START',arm,seed,'CPU',cpu,'PID',os.getpid(),flush=True)
    gainlr=arm=='gainlr'; name='gainlr' if gainlr else 'full'; p=GAIN if gainlr else STD; src=gain if gainlr else std
    pins=(('be4374cdfb967e4d6dc60d4b7dfab5f8a77e874a615fdc8b3f90fee197a7ba35','64963b4768b75e4c44f7947deada2720ad13e7a4d4ec7ca49c640df1d1b2664d'),('d2e14ea9cf8df1b06bee889a133da375fc1f3ed643ff054578482e6ce69d1512','1f42ca0f8232dfa9cf18ca44ea93bcd7666163aac83e169e80628ed09d0fd2a4'))
    old=json.loads(pinned(p.with_name(f'{seed}.json'),pins[gainlr][SEEDS.index(seed)]))
    assert all(old['counts'][k]==counts[k] for k in ('original','transfer'))
    sched=np.random.default_rng(seed).integers(0,len(x),size=(256,B)); schedule=hashlib.sha256(sched.astype('<i8').tobytes()).hexdigest();assert schedule==old['schedule']
    m=build(False,seed);m.use_hydramem=True;head=m.lm_head.weight;proj=m.memory.ngram_proj.weight
    assert m.memory.orders==(2,3) and m.memory.heads==2 and m.memory.in_dim==160
    m.memory.orders=(2,2)
    vals=torch.tensor([3,5,7,11,13,17,19,23,29]); seg=torch.tensor([0,0,0,0,0,1,1,1,1]); rows=[]
    for slot,t in enumerate(m.memory.tables):
        def capture(mod,args):rows.append(args[0].tolist())
        handle=t.register_forward_pre_hook(capture)
        try:
            with torch.no_grad():m.memory(vals,seg,torch.float32)
        finally:handle.remove()
        mult=s.HYDRA_MULTIPLIERS[slot]; order=m.memory.orders[slot//2]; size=m.memory.sizes[slot]
        expected=[(int(v)*mult[0]+sum(((int(vals[j-k]) if j>=k and seg[j-k]==seg[j] else m.memory.pad_id)+1)*mult[k] for k in range(1,order)))%size for j,v in enumerate(vals)]
        assert rows[slot]==expected
    atomic(HOME/f'order.{seed}.json',dict(seed=seed,orders=list(m.memory.orders),widths=[t.weight.shape[1] for t in m.memory.tables],sizes=m.memory.sizes,checked=len(vals)*len(rows)))
    assert head.requires_grad and head.data_ptr()!=m.embed.weight.data_ptr() and torch.equal(head,(m.embed.weight*32)/math.sqrt(32)) and torch.equal(m.norm,torch.ones_like(m.norm))
    # Execute the matching historical optimizer/group initialization and real
    # update verbatim (one arm only); omit archived multi-arm orchestration.
    glob=globals();glob.update(head=head,proj=proj,sched=sched,r={'arms':{}},arm=name)
    init=src.split('rest=[p for p in m.parameters()',1)[1].split('for step in range(257):',1)[0]
    indent='    ' if gainlr else '        '
    execute(textwrap.dedent(indent+'rest=[p for p in m.parameters()'+init).strip(),p)
    tables=[t.weight for t in m.memory.tables]; tids={id(t) for t in tables}; opt_=glob['opt']
    assert len(tids)==4 and all(t.requires_grad and t.shape[1]==40 for t in tables)
    assert m.use_hydramem and m.hydramem_inject=='source' and not torch.count_nonzero(proj)
    g0,gp=opt_.param_groups; assert {id(p) for p in gp['params']}=={id(proj)} and gp['lr']==.002*.5/math.sqrt(160)
    assert tids.issubset({id(p) for p in g0['params']}) and g0['lr']==.002
    gp['lr']=g0['lr']; assert gp['lr']==.002 and gp['weight_decay']==.01
    g0['params']=[p for p in g0['params'] if id(p) not in tids]
    opt_.add_param_group({**g0,'params':tables,'lr':.032,'weight_decay':.000625})
    gt=opt_.param_groups[2]
    assert tids.issubset({id(p) for p in glob['rest']}) and not opt_.state
    assert math.isclose(gt['lr']*gt['weight_decay'], g0['lr']*g0['weight_decay'], rel_tol=0., abs_tol=1e-18)
    init_tables=[t.detach().clone() for t in tables]; nonzero_steps=0; table_disp={}
    update=src.split('for step in range(257):\n',1)[1].split('if step in AGES:',1)[0]
    update=compile(textwrap.dedent(update).strip(),str(p),'exec')
    for step in range(257):
        glob['step']=step;exec(update,glob)
        if step==1:
            # Verify unvisited rows shrink only by exact decoupled factor (1 - lr*wd) while visited rows move on step 2+.
            # At step 1 proj starts at zero so table gradients are zero and every row shrinks by 1 - 2e-5.
            assert all(t.grad is not None and not torch.count_nonzero(t.grad) for t in tables)
            for t,b in zip(tables,init_tables,strict=True):
                assert float((t.detach().double()-b.double()*(1.-gt['lr']*gt['weight_decay'])).abs().max())<1e-7
        if step:
            assert all(t.grad is not None for t in tables)
            nonzero_steps+=int(any(torch.count_nonzero(t.grad) for t in tables))
        if step in (0,1,32,96,256):
            disp=math.sqrt(sum(float((t.detach().double()-b.double()).pow(2).sum()) for t,b in zip(tables,init_tables,strict=True)))
            assert math.isfinite(disp) and (disp>0 if step else disp==0.)
            table_disp[str(step)]=disp
        if step==256:
            pn=float(proj.detach().double().norm()); assert math.isfinite(pn) and pn>0 and nonzero_steps==255
            atomic(HOME/f'tables.{seed}.json',dict(seed=seed,table_count=len(tables),table_lr=gt['lr'],table_wd=gt['weight_decay'],shrinkage=gt['lr']*gt['weight_decay'],table_grad_steps=nonzero_steps,table_disp=table_disp,projection_norm=pn,projection_lr=gp['lr']))
        if step not in AGES:continue
        causal(m);scores={k:evaluate(panels[k]) for k in ('original','transfer')}
        if step==0:assert scores==old['arms'][name]['0']['scores']==json.loads((ARCH/f'standard.{seed}.age0.json').read_bytes())['scores']
        if step==256:scores['fresh']=evaluate(panels['fresh'])
        assert not s._DEV_EVENTS and all(math.isfinite(v) and v>0 for pp in scores.values() for vals in pp.values() for v in vals)
        atomic(HOME/f'{arm}.{seed}.age{step}.json',dict(seed=seed,arm=arm,cpu=cpu,age=step,counts=counts,scores=scores,schedule=schedule,dev_events=0))
        print('SAVED',step,flush=True)
        if step==256:
            # Same single-block evaluation order within each repo. Fork read-only
            # model replicas to score distinct repositories, never additional fits.
            cores=EVAL_CPUS[SEEDS.index(seed)]; jobs=[]
            for shard,core in enumerate(cores):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',DeprecationWarning); pid=os.fork()
                if pid:jobs.append(pid);continue
                try:
                    os.sched_setaffinity(0,{core});assert torch.get_num_threads()==1
                    for i in range(shard,len(full),len(cores)):
                        vals=evaluate([(seq,am,None) for seq,am in full[i]])
                        assert all(len(v)==den['blocks'][i] and all(math.isfinite(h) and h>=0 for h in v) for v in vals.values()) and not s._DEV_EVENTS
                        atomic(HOME/f'{arm}.{seed}.repo{i}.json',dict(i=i,arm=arm,seed=seed,scores={k:math.fsum(v) for k,v in vals.items()}))
                except BaseException:traceback.print_exc();os._exit(1)
                os._exit(0)
            codes=[os.waitpid(pid,0)[1] for pid in jobs];assert not any(codes)
            rows=[json.loads((HOME/f'{arm}.{seed}.repo{i}.json').read_bytes()) for i in range(32)]
            whole={k:[row['scores'][k] for row in rows] for k in ('arg_bits','other_bits')}
            assert not s._DEV_EVENTS
            atomic(HOME/f'{arm}.{seed}.whole.json',dict(seed=seed,arm=arm,scores=whole,den=den,age=step,dev_events=0))

if __name__=='__main__':
    os.umask(0o077);prepare(); kids={}
    for arm,cpus in zip(ARMS,((27,28),),strict=True):
        for seed,cpu in zip(SEEDS,cpus,strict=True):
            log=(HOME/f'{arm}.{seed}.log').open('x',buffering=1);sys.stdout.flush();sys.stderr.flush()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',DeprecationWarning);pid=os.fork()
            if not pid:
                os.dup2(log.fileno(),1);os.dup2(log.fileno(),2)
                try:worker(arm,seed,cpu)
                except BaseException:traceback.print_exc();os._exit(1)
                os._exit(0)
            log.close();kids[pid]=(arm,seed,cpu);print('LAUNCHED',pid,arm,seed,cpu,flush=True)
    failed=False
    while kids:
        pid,status=os.wait();code=os.waitstatus_to_exitcode(status);print('EXIT',kids.pop(pid),code,flush=True);failed|=code!=0
    sys.exit(int(failed))
