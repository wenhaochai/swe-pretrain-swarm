"""Fresh-panel order confirmation. Run: python3 -I -B /workspace/hydra-orderconfirm46/run.py NEW_RESULT_JSON"""
import gzip, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
D = Path('/workspace'); dest=Path(sys.argv[1]); assert not dest.exists()
os.environ.update(INKLING_STAGE5_BASE=str(D/'inkling2-quiet-msggate-eq3349'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
cpus=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,{cpus[len(cpus)//3]})
hashb=lambda b:hashlib.sha256(b).hexdigest()
here=Path(__file__).resolve().parent
pins=here/'inputs.sha256'
for line in pins.read_text().splitlines():
    expected,path=line.split('  ',1)
    with open(path,'rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==expected,path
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
train=pack([w for r in fit for w in r]); ev=pack([w for r in test for w in r]);nper=[len(r) for r in test];den=int(ev[2].sum());assert den==9059
cfg=dict(vocab=258,bos_id=256,eos_id=257,hidden=32,inter=96,layers=6,heads=4,kv_heads=2,head_dim=8,sliding_window_size=32,d_rel=4,rel_extent=32,qk_l2_clip_threshold=5.656854,rel_l2_clip_threshold=4.,n_layers_per_attn_res_block=3,full_attn_every_n=6,loop_start=3,loop_end=6,loop_num_passes=1,loop_gate_rank=8,checkpoint_loop=False,split_checkpoint_loop=False)
def build(seed, widths):
    m=s.HydraStage5Inkling(cfg,'H2a_hydramem_source');m.memory=s.EosHydraNgramMemory(258,32,rows=4096,ngram_dim=80)
    if widths != [40]*4:
        m.memory.tables=torch.nn.ModuleList([torch.nn.Embedding(r,w) for r,w in zip(m.memory.sizes,widths)])
    m.init_weights(seed);return m

def inventory(m,widths):
    ts=[list(t.weight.shape) for t in m.memory.tables]; assert ts==list(map(list,zip([4093,4091,4079,4073],widths)))
    assert m.memory.orders==(2,3) and m.memory.heads==2 and list(m.memory.ngram_proj.weight.shape)==[32,160]
    assert all(p.requires_grad for p in m.memory.parameters()) and not m.memory.ngram_proj.weight.count_nonzero()
    assert all(torch.isfinite(t.weight).all() and t.weight.count_nonzero() for t in m.memory.tables)
    counts=[r*w for r,w in ts]; total=sum(p.numel() for p in m.parameters() if p.requires_grad);proj=m.memory.ngram_proj.weight.numel()
    return dict(shapes=ts,per_order_params=[sum(counts[:2]),sum(counts[2:])],table_params=sum(counts),proj_shape=[32,160],proj_params=proj,nonmemory=total-sum(counts)-proj,total_trainable=total,frozen={k:p.numel() for k,p in m.named_parameters() if not p.requires_grad})

def logits(m,x):
    cu,_=s.MB.doc_boundaries(x,eos_id=257);return F.linear(m.hidden(x.flatten(),cu),m.lm_head.weight).reshape(*x.shape,258)

def save():
    p=dest.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');p.replace(dest)
report=dict(script_sha256=hashb(Path(__file__).read_bytes()),stage_sha256=hashb(f.read_bytes()),fit_repos=len(fit),test_repos=len(test),fit_windows=len(train[0]),test_windows=len(ev[0]),test_argument_bytes=den,steps=32,batch=2,context=T,seeds=[46111,46112],runs={});save();print('panel',len(train[0]),len(ev[0]),den,flush=True)
archive=json.loads((D/'hydra-rowconfirm46/paired.json').read_text());plan=json.loads((D/'hydra-orderwidth46/plan.json').read_text())
assert not prior_repos.intersection(repos) and not prior_texts.intersection(texts)
assert archive['script_sha256']==hashb((D/'hydra-rowconfirm46/run.py').read_bytes())
for key in ('fit_repos','test_repos','fit_windows','test_windows','test_argument_bytes','steps','batch','context','seeds','stage_sha256'): assert archive[key]==report[key]
assert len(prior_repos)==archive['excluded_prefix_repos']
arms={'equal':plan['baseline'],**plan['arms']}
report.update(widths=arms,excluded_prefix_repos=len(prior_repos),inputs_sha256=hashb(pins.read_bytes()),runtime=dict(python=sys.version,numpy=np.__version__,torch=torch.__version__,cpu=sorted(os.sched_getaffinity(0))),packed_tensor_sha256={k:[hashb(t.numpy().tobytes()) for t in v] for k,v in [('train',train),('eval',ev)]})
report['per_repo_windows']=nper;report['per_repo_argument_bytes']=[int(m.sum()) for m in ev[2].split(nper)];assert sum(report['per_repo_argument_bytes'])==den
report['inventory']={};report['schedule_sha256']={};report['initialization']={}
for seed in report['seeds']:
    sched=np.random.default_rng(seed).integers(0,len(train[0]),size=(32,2));report['schedule_sha256'][seed]=hashb(sched.tobytes());models=[build(seed,w) for w in arms.values()];ref=build(seed,[40]*4)
    pa=dict(ref.named_parameters());report['inventory']['archive_geometry']=inventory(ref,[40]*4)
    with torch.no_grad():
        za=logits(ref,train[0][:2]);assert torch.isfinite(za).all()
        for (name,widths),m in zip(arms.items(),models):
            report['inventory'][name]=inventory(m,widths);pb=dict(m.named_parameters());assert pa.keys()==pb.keys() and all(torch.equal(v,pb[k]) for k,v in pa.items() if not k.startswith('memory.'));assert torch.equal(za,logits(m,train[0][:2]))
    report['initialization'][seed]='finite nonzero tables, zero projection, identical non-memory tensors and initial logits vs equal-width reference';cell=report['runs'][str(seed)]={};save()
    for m,name in zip(models,arms):
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False);m.train()
        for batch in sched:
            x,y,mask=(v[batch] for v in train);z=logits(m,x);w=1+3*mask.float();loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none');opt.zero_grad();(loss@w.flatten()/w.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        assert m.memory.ngram_proj.weight.count_nonzero()>0;m.eval();bits=[]
        with torch.no_grad():
            x=ev[0][:2].clone();z=logits(m,x);x[:,48:]=0;assert torch.equal(z[:,:48],logits(m,x)[:,:48]);
            for x,y,mask in zip(*(v.split(2) for v in ev)):
                nll=F.cross_entropy(logits(m,x).transpose(1,2),y,reduction='none');bits.extend(((nll.double()*mask).sum(1)/math.log(2)).tolist())
        per_repo=[float(v.sum()) for v in np.split(np.array(bits),np.cumsum(nper)[:-1])];cell[name]=dict(bits=sum(bits),bpb=sum(bits)/den,per_repo_bits=per_repo,table_params=sum(t.weight.numel() for t in m.memory.tables),proj_params=m.memory.ngram_proj.weight.numel());save();print(seed,name,cell[name]['bpb'],flush=True)
        if name=='equal':
            assert cell[name]==archive['runs'][str(seed)]['4096x160'], 'equal replay did not match archive'
        cell[name]['causal_prefix_exact']=True
    cell['equal_matches_archive_exactly']=True
    cell['comparisons']={}
    for a,b in [('bigram_heavy','equal'),('trigram_heavy','equal'),('bigram_heavy','trigram_heavy')]:
        diffs=[x-y for x,y in zip(cell[a]['per_repo_bits'],cell[b]['per_repo_bits'],strict=True)]
        cell['comparisons'][a+' minus '+b]=dict(delta_bpb=cell[a]['bpb']-cell[b]['bpb'],per_repo_delta_bits=diffs,per_repo_delta_bpb=[d/n for d,n in zip(diffs,report['per_repo_argument_bytes'])],repo_wins=sum(d<0 for d in diffs),repo_ties=diffs.count(0))
    save()
report['means']={a:float(np.mean([r[a]['bpb'] for r in report['runs'].values()])) for a in arms}
report['paired_summary']={}
for label in cell['comparisons']:
    pairs=[r['comparisons'][label] for r in report['runs'].values()]; pooled=np.mean([p['per_repo_delta_bits'] for p in pairs],axis=0)
    report['paired_summary'][label]=dict(mean_delta_bpb=float(np.mean([p['delta_bpb'] for p in pairs])),wins_by_seed=[p['repo_wins'] for p in pairs],wins_after_seed_averaging=int(sum(pooled<0)),ties_after_seed_averaging=int(sum(pooled==0)))
assert not s._DEV_EVENTS;report.update(dev_events=0,complete=True,seconds=time.monotonic()-t0);save()
