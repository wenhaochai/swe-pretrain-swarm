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
ARMS=('wideheadnorm',)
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
    assert m.memory.orders==(2,3) and m.memory.heads==2 and m.memory.in_dim==160 and m.memory.head_dim==40
    class _PerHeadHydraMem(type(m.memory)):
        def forward(self, ids, seg, out_dtype):
            N = ids.numel()
            t0 = ids.long()
            pad = self.pad_id
            shifted = [t0]
            for back in range(1, max(self.orders)):
                t_b = torch.full_like(t0, pad)
                if N > back:
                    t_b[back:] = torch.where(seg[back:] == seg[:-back], t0[:-back], pad)
                shifted.append(t_b)
            parts = []
            slot = 0
            for n in self.orders:
                for _ in range(self.heads):
                    mult = s.HYDRA_MULTIPLIERS[slot % len(s.HYDRA_MULTIPLIERS)]
                    code = shifted[0] * mult[0]
                    for back in range(1, n):
                        code = code + (shifted[back] + 1) * mult[back]
                    raw = self.tables[slot](torch.remainder(code, self.sizes[slot])).float()
                    parts.append(s.MB.unweighted_rms_norm_f32(raw, self.eps))
                    slot += 1
            z_ng = torch.cat(parts, dim=-1)
            return s.F.linear(z_ng, self.ngram_proj.weight.float()).to(out_dtype)
    m.memory.__class__ = _PerHeadHydraMem
    # Audit actual nn.Module.__call__ dispatch, per-slot unit RMS, and distinctness from joint RMS.
    vals=torch.tensor([3,5,7,11,13,17,19,23,29]); seg=torch.tensor([0,0,0,0,0,1,1,1,1]); captured=[]
    orig_linear=s.F.linear
    def spy_linear(inp, weight, bias=None):
        if weight.shape==m.memory.ngram_proj.weight.shape:
            captured.append(inp.detach().clone())
        return orig_linear(inp, weight, bias)
    saved=[t.weight.detach().clone() for t in m.memory.tables]
    s.F.linear=spy_linear
    try:
        with torch.no_grad():
            for slot,t in enumerate(m.memory.tables):
                t.weight.mul_(float(10**slot))
            out0=m.memory(vals,seg,torch.float32)
            assert not torch.count_nonzero(out0) and len(captured)==1
            z=captured[0]; assert z.shape==(len(vals),160)
            slot_rms=[float(z[:,40*k:40*(k+1)].pow(2).mean(dim=-1).sqrt().mean()) for k in range(4)]
            raw_parts=[]
            for slot,t in enumerate(m.memory.tables):
                mult=s.HYDRA_MULTIPLIERS[slot]; order=m.memory.orders[slot//2]; size=m.memory.sizes[slot]
                idx=torch.tensor([(int(v)*mult[0]+sum(((int(vals[j-k]) if j>=k and seg[j-k]==seg[j] else m.memory.pad_id)+1)*mult[k] for k in range(1,order)))%size for j,v in enumerate(vals)])
                raw_parts.append(t(idx).float())
            joint=s.MB.unweighted_rms_norm_f32(torch.cat(raw_parts,dim=-1),m.memory.eps)
            diff_vs_joint=float((z-joint).abs().max())
            assert all(abs(x-1.0)<1e-4 for x in slot_rms) and diff_vs_joint>0.5
    finally:
        s.F.linear=orig_linear
        with torch.no_grad():
            for t,w in zip(m.memory.tables,saved): t.weight.copy_(w)
    assert all(torch.equal(t.weight,w) for t,w in zip(m.memory.tables,saved))
    atomic(HOME/f'norm.{seed}.json',dict(seed=seed,orders=list(m.memory.orders),widths=[t.weight.shape[1] for t in m.memory.tables],sizes=m.memory.sizes,checked_tokens=len(vals),slot_rms_ok=True))
    assert head.requires_grad and head.data_ptr()!=m.embed.weight.data_ptr() and torch.equal(head,(m.embed.weight*32)/math.sqrt(32)) and torch.equal(m.norm,torch.ones_like(m.norm))
    # Execute the matching historical optimizer/group initialization and real
    # update verbatim (one arm only); omit archived multi-arm orchestration.
    glob=globals();glob.update(head=head,proj=proj,sched=sched,r={'arms':{}},arm=name)
    init=src.split('rest=[p for p in m.parameters()',1)[1].split('for step in range(257):',1)[0]
    indent='    ' if gainlr else '        '
    execute(textwrap.dedent(indent+'rest=[p for p in m.parameters()'+init).strip(),p)
    base_group,gp=glob['opt'].param_groups
    assert len(gp['params'])==1 and gp['params'][0] is proj and not torch.count_nonzero(proj)
    scaled=gp['lr'];assert scaled==.002*.5/math.sqrt(160) and gp['weight_decay']==base_group['weight_decay']==.01
    tables=[t.weight for t in m.memory.tables]; members={id(p) for p in base_group['params']}
    assert len(tables)==4 and all(t.requires_grad and id(t) in members for t in tables) and m.hydramem_inject=='source'
    gp['lr']=base_group['lr']; assert gp['lr']==.002
    proj_norms={}
    update=src.split('for step in range(257):\n',1)[1].split('if step in AGES:',1)[0]
    update=compile(textwrap.dedent(update).strip(),str(p),'exec')
    for step in range(257):
        glob['step']=step;exec(update,glob)
        if step in (0,1,32,96,256):
            pn=float(proj.detach().double().norm());assert math.isfinite(pn) and (pn>0 if step else pn==0)
            proj_norms[str(step)]=pn
        if step==256:
            atomic(HOME/f'rate.{seed}.json',dict(seed=seed,old=scaled,new=gp['lr'],decay=gp['weight_decay'],norms=proj_norms))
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
