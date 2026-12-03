"""Two matched S2 scratch trajectories. Only aggregate output; run with python3 -IB."""
from pathlib import Path
import os, sys, hashlib, gzip, json, itertools, collections
D=Path('/workspace'); root=Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
seed=int(sys.argv[2]); cpu={46211:25,46212:29}[seed]
assert len(sys.argv)==3 and Path(sys.argv[1]).resolve()==root/f'{seed}.json' and os.sched_getaffinity(0)=={cpu}
os.environ.update(RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def pinned(path,digest):
    assert sha(path)==digest; return path.read_text()
trans=pinned(D/'hydra-repotransfer46/run.py','2f33f51161077ca863bf87bd62158087df2e4d03bc7b758853fd1b96b99a4e0b')
causal=pinned(D/'hydra-causalcopy46/run.py','f0eaccf310b5e533c7043c70cf5ae98211383fd01c336d7bc3f575d9c17db5ea')
exec(pinned(D/'hydra-causalcopy46/lookup.py','bd061f536f1665c2c7818b350e315304129aae9eacfd69dc97c3d98c03285eb1'))
choices_src=pinned(D/'hydra-copyagree46/run.py','5041186e29c2518345cdc8f4da352633811d7ed9e6123ea046a8ed39ee2e874c');exec(choices_src[choices_src.index('def choices'):choices_src.index('def digest')])
win=D/'sysmacro-window46'; diag_src=pinned(win/'run.py','c41f378c50205ebed09992f7053c0b9638d02ef86cb00b77d7f25e50221a5a7b');plan=json.loads(pinned(win/'plan.json','5144218b2f641f08e2c93c06b438091712f0bf1205fe2e0985f461f0b5d0d653'));diag_ref=json.loads(pinned(win/'results.json','7de75d283c29bbc7cc5a659bb9fa539a00ba90bde9a717f10b73803c2d047dd2'))
histpath=D/'hydra-copystrength46'/f'{seed}.json';history=json.loads(pinned(histpath,{46211:'03a89dcb50305698e0d52579f7e7ea024be9c90b691355f48170f72d1027ec72',46212:'894c01df4f0a265077dace3ce9cc608d2a0ad0e96ecfa92960332f5d28d6f910'}[seed]))
sys.argv.append('scaled')
# Run the transfer harness through its pinned base import, before installing its extended loader.
exec(trans[:trans.index("loader=loader.replace")]); assert len(os.sched_getaffinity(0))==1

def aliases(o): return {v.strip().casefold() for k in ('repo','repo_key') if (v:=o.get(k)) and v.strip()}

def append_panel(docs,original,old,old_aliases):
    # Replay exact long-window selector (in memory) and cross-check literal bytes against its history.
    env=dict(plan=plan,report={},sha=lambda b:hashlib.sha256(b).hexdigest(),gzip=gzip,json=json,itertools=itertools,collections=collections)
    exec(diag_src[diag_src.index('def select()'):diag_src.index('fit,ev=select()')],env); _,ev=env['select']()
    raw_indices={i for i,_ in ev}; diag=set(); original_alias=set(); diag_keys=set(); diag_repos=set(); diag_distinct=0
    with gzip.open('/data/train/sessions.jsonl.gz','rt',encoding='utf-8') as fh:
        j=-1
        for i,line in enumerate(fh):
            o=json.loads(line);txt=o['text']; aa=aliases(o)
            if i in raw_indices:
                a=scores.assistant_spans(txt);g=scores.tool_args_spans(txt,scores.tool_call_spans(txt,a));assert scores.span_bytes(txt,g)==diag_ref['docs'][diag_distinct]['arg_bytes'];diag_distinct+=1
                diag.update(aa);diag_keys.add(o['repo_key'].strip().casefold());diag_repos.add(o['repo'].strip().casefold())
            if len(txt)>=1024:
                j+=1
                if 220<=j<460 and o['repo'].strip().casefold() in original:original_alias.update(aa)
            if j>=460 and i>=max(raw_indices):break
    assert diag_distinct==len(diag_keys)==12 and len(original)==166 and len(old)==32 and original<=original_alias and old<=old_aliases
    assert hashlib.sha256(json.dumps(sorted(old)).encode()).hexdigest()==history['transfer_repo_digest']
    fresh=set();used=set();keys=set(); scanned=0
    with gzip.open('/data/train/sessions.jsonl.gz','rt',encoding='utf-8') as fh:
        eligible=(o for o in map(json.loads,fh) if len(o['text'])>=1024)
        for o in itertools.islice(eligible,1800,3000):
            scanned+=1;aa=aliases(o);repo=o['repo'].strip().casefold();key=(o.get('repo_key') or '').strip().casefold()
            if not repo or not key or aa & (original_alias|old_aliases|diag|used):continue
            txt=o['text']; spans=[(a,b) for a,b in scores.tool_args_spans(txt,scores.tool_call_spans(txt,scores.assistant_spans(txt))) if a<b]
            if not spans:continue
            lo=max(0,spans[0][0]-256);hi=min(len(txt),lo+20480);docs.append((repo,txt[lo:hi],[(a-lo,min(b,hi)-lo) for a,b in spans if a<hi]));used.update(aa);fresh.add(repo);keys.add(key)
            if len(fresh)==32:break
    overlaps=[len(used & z) for z in (original_alias,old_aliases,diag)];assert not any(overlaps) and len(fresh)==len(keys)==32
    return fresh,dict(range=[1800,3000],scanned=scanned,original_repos=len(original),old_transfer_repos=len(old),diag_repo_keys=len(diag_keys),diag_repo_values=len(diag_repos),diag_alias_union=len(diag),original_alias_union=len(original_alias),old_transfer_alias_union=len(old_aliases),fresh_alias_union=len(used),fresh_repos=len(fresh),fresh_repo_keys=len(keys),alias_overlap_counts=overlaps)

if "/task" not in sys.path: sys.path.insert(0,"/task")
from nanotb import score as scores
s.append_panel=append_panel;s.aliases=aliases
# Keep old transfer selection exactly, including its stop condition; no need to score it again.
extra=extra.replace('original=set(repos);','old_aliases=set(); original=set(repos);').replace('fresh.add(repo)','fresh.add(repo); old_aliases.update(aliases(obj))').replace('    val_repos.update(fresh)','    del docs[-32:]\n    fresh, meta=append_panel(docs,original,fresh,old_aliases)\n    val_repos.update(fresh)')
loader=loader.replace(mark,extra+mark).replace(end,'    global fresh_panel, selection\n    fresh_panel=[val_packs.pop(k) for k in sorted(fresh)]; selection=meta\n'+end);exec(compile(loader,str(f),'exec'),s.__dict__)
exec(compile('V,bos,eos,ids,w,val=s.load_train_panel_eos'+after.split('base=D/')[0],str(base_path),'exec'))
assert len(x)==1469 and len(ordered)==14 and len(s.fresh_panel)==32
exec(trans[trans.index('m=build(False,seed)'):trans.index('ref_path=')]);sched=np.random.default_rng(seed).integers(0,len(x),size=(256,B));arms=['raw','w0.2','w0.8','conflict_only','agree_only'];groups=['inactive','first','agree','conflict']
r.update(seed=seed,seeds=[seed],cpu=cpu,steps=256,arms=arms,history_sha=sha(histpath),selection=s.selection,denominators={},groups={},controls={});r.pop('per_repo_bytes');r.pop('per_repo_targets')
for name,panel in [('original',ordered),('fresh',s.fresh_panel)]:
    r['denominators'][name]=dict(arg_bytes=[nb for _,_,nb in panel],arg_targets=[int(mask[1:].sum()) for _,mask,_ in panel],other_targets=[int(((~mask[1:])&(seq[1:]!=eos)).sum()) for seq,mask,_ in panel]);assert all(not mask[seq==eos].any() for seq,mask,_ in panel)
print(seed,'starting training',cpu,s.selection,flush=True)
@torch.inference_mode()
def score_panel(panel,full):
    sums={a:{'arg_bits':[],'other_bits':[]} for a in arms if full or a in arms[:3]};detail={}
    for seq,mask,_ in panel:
        xi=torch.from_numpy(seq)[None];target=xi[0,1:];am=torch.from_numpy(mask[1:]);om=(~am)&(target!=eos)
        nll=F.cross_entropy(logits(m,xi[:,:-1]).transpose(1,2),target[None],reduction='none')[0].double()
        vals=np.asarray(list(choices(seq[:-1],eos)));c,k=lookup(seq[:-1],eos);assert np.array_equal(c,vals[:,0]) and np.array_equal(k,vals[:,1]);conf=torch.tensor(vals[:,2]);active=conf!=0;hit=torch.tensor(c)==target
        loss={'raw':nll};assert torch.equal(active,torch.tensor(c)>=0)
        for w0 in (.2,.8):
            lb=-nll+math.log(1-w0);loss[f'w{w0}']=torch.where(active,-torch.where(hit,torch.logaddexp(lb,torch.full_like(lb,math.log(w0))),lb),nll)
        loss['conflict_only']=torch.where(conf==3,loss['w0.2'],loss['w0.8']);loss['agree_only']=torch.where(conf==2,loss['w0.8'],loss['w0.2']);bits={a:v/math.log(2) for a,v in loss.items()}
        for b,sel in [('arg_bits',am),('other_bits',om)]:
            for a,d in sums.items():d[b].append(float(bits[a][sel].sum()))
            if not full:continue
            for a in arms[3:]:
                delta=bits[a]-bits['w0.8'];by_group=detail.setdefault(a,{}).setdefault(b,{})
                for i,g in enumerate(groups):
                    cell=by_group.setdefault(g,dict(rows=0,hits=0,miss_delta=0.,hit_delta=0.));rows=sel&(conf==i);h=rows&hit;miss=rows&~hit;down=(i==3 or (a=='agree_only' and i==1));hd=delta[h];md=delta[miss]
                    assert ((md-(-2 if down else 0)).abs()<1e-12).all() and ((hd>=-1e-12)&(hd<=(2 if down else 0)+1e-12)).all()
                    cell['rows']+=int(rows.sum());cell['hits']+=int(h.sum());cell['miss_delta']+=float(md.sum());cell['hit_delta']+=float(hd.sum())
    return sums,detail
loop=causal[causal.rindex('\nfor step,batch'):causal.index('    m.eval();cell=')];exec(loop+'''    m.eval();age=str(step);controls,_=score_panel(ordered,False)
    assert all(controls[a]==history['runs'][age]['original'][a] for a in arms[:3]);r['controls'][age]=controls
    r['runs'][age],r['groups'][age]=score_panel(s.fresh_panel,True);save();print(seed,age,'exact historical replay',flush=True)
''');assert not s._DEV_EVENTS;r['seconds']=time.monotonic()-t0;save()
