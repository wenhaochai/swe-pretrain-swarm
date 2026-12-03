"""Train-only byte replay: six-layer H2a versus H2a plus Stage5 Canon-D."""
import gzip, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
D = Path('/workspace'); dest=Path(sys.argv[1]); assert not dest.exists()
os.environ.update(INKLING_STAGE5_BASE=str(D/'inkling2-quiet-msggate-eq3349'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
cpus=sorted(os.sched_getaffinity(0)); assert len(cpus)>1; cpu=cpus[len(cpus)//3]; assert cpu!=cpus[-1]; os.sched_setaffinity(0,{cpu})
hashb=lambda b:hashlib.sha256(b).hexdigest()
f=D/'ablate_stage5_hydra46.py'; assert hashb(f.read_bytes())=='30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
spec=importlib.util.spec_from_file_location('stage',f);s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
sys.path.insert(0,'/task');from nanotb.score import tool_args_spans,tool_call_spans,assistant_spans
np,torch,F=s.np,s.torch,s.F;torch.set_num_threads(1);torch.set_num_interop_threads(1)
T=96; fit=[];test=[];repos=set();texts=set();prior_repos=set();prior_texts=set();t0=time.monotonic()
# All inputs are whole UTF-8 bytes (identity vocab, plus BOS and EOS). Judge spans
# are recognized before cropping. Each sample has 96 eligible next-byte positions.
with gzip.open('/data/train/sessions.jsonl.gz','rt') as fh:
    for i,line in enumerate(fh):
        if i>=2700:break
        row=json.loads(line);k=row.get('repo_key');t=row['text'];b=t.encode();hd=hashb(b)
        if i<1600:
            if k:prior_repos.add(k)
            prior_texts.add(hd);continue
        if not k or k in prior_repos or hd in prior_texts or k in repos or hd in texts:continue
        hold=int(hashb(('hydramicro46:'+k).encode())[:12],16)%4==0
        subset=test if hold else fit;limit=16 if hold else 48
        if len(subset)>=limit:continue
        spans=tool_args_spans(t,tool_call_spans(t,assistant_spans(t)))
        if not spans or len(b)<T:continue
        bm=np.zeros(len(b),bool);ch=pos=0;candidates=[]
        for a,z in spans:
            pos+=len(t[ch:a].encode());n=len(t[a:z].encode());bm[pos:pos+n]=True
            if n:candidates.append(pos)
            ch=z;pos+=n
        if not candidates:continue
        # Deterministic spread over complete calls; eval rows never enter training.
        rng=np.random.default_rng(int(hd[:16],16)); rng.shuffle(candidates);windows=[]; used=[]
        for st in candidates:
            start=max(0,min(st-24,len(b)-T));stop=start+T
            if any(start<u+T and u<stop for u in used):continue
            tgt=np.frombuffer(b[start:stop],dtype='u1').astype('int64');x=np.r_[int(b[start-1]) if start else 256,tgt[:-1]];mask=bm[start:stop].copy();assert mask.any();windows.append((x,tgt,mask));used.append(start)
            if len(windows)>=8:break
        if windows:subset.append(windows);repos.add(k);texts.add(hd)
        if len(fit)==48 and len(test)==16:break
assert len(fit)==48 and len(test)==16
pack=lambda v: tuple(torch.from_numpy(np.stack(z)) for z in zip(*v))
train=pack([w for r in fit for w in r]); ev=pack([w for r in test for w in r]);nper=[len(r) for r in test];den=int(ev[2].sum());assert den>0
cfg=dict(vocab=258,bos_id=256,eos_id=257,hidden=32,inter=96,layers=6,heads=4,kv_heads=2,head_dim=8,sliding_window_size=32,d_rel=4,rel_extent=32,qk_l2_clip_threshold=5.656854,rel_l2_clip_threshold=4.,n_layers_per_attn_res_block=3,full_attn_every_n=6,loop_start=3,loop_end=6,loop_num_passes=1,loop_gate_rank=8,checkpoint_loop=False,split_checkpoint_loop=False)

def build(seed,canon):
    m=s.HydraStage5Inkling(cfg,'H2a_hydramem_source')
    m.memory=s.EosHydraNgramMemory(258,32,rows=4096,ngram_dim=80)
    if canon:
        m.use_canon_d=True
        for blk in m.layers:
            blk.canon_d_gate=torch.nn.Parameter(torch.zeros(4,1,cfg['inter']))
            blk.canon_d_up=torch.nn.Parameter(torch.zeros(4,1,cfg['inter']))
    m.init_weights(seed)
    assert len(m.layers)==6 and m.c['n_layers_per_attn_res_block']==3
    assert m.use_hydramem and m.hydramem_inject=='source' and m.memory.in_dim==160
    return m

def logits(m,x):
    cu,_=s.MB.doc_boundaries(x,eos_id=257);return F.linear(m.hidden(x.flatten(),cu),m.lm_head.weight).reshape(*x.shape,258)

@torch.no_grad()
def evaluate(m):
    m.eval();x=ev[0][:2].clone();z=logits(m,x);x[:,48:]=0
    assert torch.equal(z[:,:48],logits(m,x)[:,:48])
    x=ev[0][:2].clone();x[:,47]=257;z=logits(m,x);x[:,:47]=0
    assert torch.equal(z[:,48:],logits(m,x)[:,48:])
    x=ev[0][:2].clone();z=logits(m,x);x[0]=0
    assert torch.equal(z[1],logits(m,x)[1]);bits=[]
    for x,y,mask in zip(*(v.split(2) for v in ev)):
        nll=F.cross_entropy(logits(m,x).transpose(1,2),y,reduction='none');bits.extend(((nll.double()*mask).sum(1)/math.log(2)).tolist())
    per_repo=[float(v.sum()) for v in np.split(np.array(bits),np.cumsum(nper)[:-1])]
    assert math.isclose(sum(per_repo),sum(bits),rel_tol=1e-14)
    return dict(bits=sum(bits),bpb=sum(bits)/den,per_repo_bits=per_repo,table_params=sum(t.weight.numel() for t in m.memory.tables),proj_params=m.memory.ngram_proj.weight.numel())

refdir=D/'hydra-rowconfirm46'; archive=json.loads((refdir/'paired.json').read_text())
refhash=hashb((refdir/'paired.json').read_bytes());assert refhash=='f4e9a6b1a82b5b81c4eb7788044779911df7cb8ab64c47f73a9479f1386224df'
assert hashb((refdir/'run.py').read_bytes())==archive['script_sha256']
counts=[int(m.sum()) for m in ev[2].split(nper)];assert min(counts)>0 and sum(counts)==den
assert len(repos)==len(texts)==64 and not prior_repos.intersection(repos) and not prior_texts.intersection(texts)
report=dict(script_sha256=hashb(Path(__file__).read_bytes()),archive_sha256=refhash,archive_script_sha256=archive['script_sha256'],stage_sha256=hashb(f.read_bytes()),fit_repos=len(fit),test_repos=len(test),fit_windows=len(train[0]),test_windows=len(ev[0]),test_argument_bytes=den,steps=32,batch=2,context=T,seeds=[46111,46112],excluded_prefix_repos=len(prior_repos),runs={})
for k in ('stage_sha256','fit_repos','test_repos','fit_windows','test_windows','test_argument_bytes','steps','batch','context','seeds','excluded_prefix_repos'): assert report[k]==archive[k]
report.update(per_repo_argument_bytes=counts,per_repo_windows=nper,fit_argument_bytes=int(train[2].sum()),packed_tensor_sha256={k:[hashb(t.numpy().tobytes()) for t in v] for k,v in [('train',train),('eval',ev)]},cpu=cpu,last_allowed_cpu=cpus[-1],torch_version=torch.__version__,numpy_version=np.__version__,config=cfg)
names=['H2a','H2a_plus_CanonD'];extras={f'layers.{i}.canon_d_{stem}' for stem in ('gate','up') for i in range(6)}
for seed in report['seeds']:
    sched=np.random.default_rng(seed).integers(0,len(train[0]),size=(32,2))
    models=[build(seed,c) for c in (False,True)]; ps=[dict(m.named_parameters()) for m in models];a,b=ps
    assert b.keys()-a.keys()==extras and a.keys()<=b.keys() and all(torch.equal(v,b[k]) and v.requires_grad==b[k].requires_grad for k,v in a.items())
    assert all(torch.count_nonzero(b[k])==0 and b[k].requires_grad for k in extras)
    with torch.no_grad():assert torch.equal(logits(models[0],train[0][:2]),logits(models[1],train[0][:2]))
    cell=report['runs'][str(seed)]=dict(schedule_sha256=hashb(sched.tobytes()),common_initialization_exact=True,initial_logits_exact=True,inventory={})
    opts=[torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False) for m in models]
    weights=arg=0
    for name,m in zip(names,models):
        m.train();cell['inventory'][name]=dict(trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),total=sum(p.numel() for p in m.parameters()),canon_d=sum(p.numel() for n,p in m.named_parameters() if n in extras),table_shapes=[list(t.weight.shape) for t in m.memory.tables])
    assert cell['inventory'][names[1]]['trainable']-cell['inventory'][names[0]]['trainable']==4608
    for step,batch in enumerate(sched):
        x,y,mask=(v[batch] for v in train);w=1+3*mask.float();arg+=int(mask.sum());weights+=int(w.sum())
        for m,opt in zip(models,opts):
            z=logits(m,x);loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none');opt.zero_grad();(loss@w.flatten()/w.sum()).backward()
        if step==0:
            assert all((p.grad is None and b[k].grad is None) or (p.grad is not None and b[k].grad is not None and torch.equal(p.grad,b[k].grad)) for k,p in a.items())
            cell['common_raw_gradients_exact']=True
            cell['step0_canon_grad_norms']={k:b[k].grad.norm().item() for k in sorted(extras)}
            assert min(cell['step0_canon_grad_norms'].values())>0
            assert a['memory.ngram_proj.weight'].grad.norm()>0
        norms=[float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)) for m in models]
        for opt in opts: opt.step()
        if step==0:
            cell['step0_preclip_norms']=dict(zip(names,norms));cell['step0_canon_update_norms']={k:b[k].norm().item() for k in sorted(extras)}
            assert min(cell['step0_canon_update_norms'].values())>0 and all(p['memory.ngram_proj.weight'].norm()>0 for p in ps)
            cell['step0_max_common_parameter_difference']=max((p-b[k]).detach().abs().max().item() for k,p in a.items())
    assert weights==32*2*T+3*arg;cell.update(sampled_argument_bytes=arg,sampled_total_bytes=32*2*T,sampled_loss_weight_mass=weights)
    for name,m in zip(names,models):cell[name]=evaluate(m)
    assert cell['H2a']==archive['runs'][str(seed)]['4096x160'];cell.update(control_exact=True,causal_prefix_eos_and_window_isolation=True)
    c,t=(cell[n] for n in names);ds=[v-u for u,v in zip(c['per_repo_bits'],t['per_repo_bits'],strict=True)]
    cell.update(per_repo_delta_bits=ds,delta_bpb=t['bpb']-c['bpb'],repo_wins=sum(d<0 for d in ds),repo_ties=ds.count(0));assert math.isclose(sum(ds)/den,cell['delta_bpb'],abs_tol=1e-14)
    print(seed,cell['delta_bpb'],cell['repo_wins'],flush=True)
runs=list(report['runs'].values());pooled=np.mean([r['per_repo_delta_bits'] for r in runs],axis=0)
assert not s._DEV_EVENTS
report.update(mean_bpb={n:float(np.mean([r[n]['bpb'] for r in runs])) for n in names},mean_delta_bpb=float(np.mean([r['delta_bpb'] for r in runs])),seed_averaged_repo_wins=int(sum(pooled<0)),seed_averaged_repo_ties=int(sum(pooled==0)),dev_events=0,seconds=time.monotonic()-t0)
with dest.open('x') as out:json.dump(report,out,indent=2,allow_nan=False);out.write('\n')
