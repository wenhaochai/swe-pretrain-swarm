"""Compare one- and two-step distances in the same two table inputs; leave both other heads current-only."""
import gzip, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
D = Path('/workspace'); dest=Path(sys.argv[1]); assert not dest.exists()
os.environ.update(INKLING_STAGE5_BASE=str(D/'inkling2-quiet-msggate-eq3349'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
cpus=sorted(os.sched_getaffinity(0)); os.sched_setaffinity(0,{25 if 25 in cpus else cpus[0]})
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
class SelectLag(s.EosHydraNgramMemory):
    def forward(self,ids,seg,out_dtype):
        shifted=[ids.long()]; parts=[]
        for slot in (1,2):
            k=self.distance
            t=torch.full_like(ids,self.pad_id)
            if slot==2 and ids.numel()>k:
                t[k:]=torch.where(seg[k:]==seg[:-k],ids[:-k],self.pad_id)
            shifted.append(t)
        for h,(table,size,mult) in enumerate(zip(self.tables,self.sizes,s.HYDRA_MULTIPLIERS)):
            code=shifted[0]*mult[0]+(shifted[1]+1)*mult[1]
            if h>=2: code=code+(shifted[2]+1)*mult[2]
            parts.append(table(code.remainder(size)).float())
        z=s.MB.unweighted_rms_norm_f32(torch.cat(parts,-1),self.eps)
        return F.linear(z,self.ngram_proj.weight.float()).to(out_dtype)

def build(seed,distance):
    m=s.HydraStage5Inkling(cfg,'H2a_hydramem_source'); m.memory=SelectLag(258,32,rows=4096,ngram_dim=80);m.memory.distance=distance;m.init_weights(seed);return m
def logits(m,x):
    cu,_=s.MB.doc_boundaries(x,eos_id=257);return F.linear(m.hidden(x.flatten(),cu),m.lm_head.weight).reshape(*x.shape,258)

def save():
    p=dest.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');p.replace(dest)
report=dict(script_sha256=hashb(Path(__file__).read_bytes()),stage_sha256=hashb(f.read_bytes()),fit_repos=len(fit),test_repos=len(test),fit_windows=len(train[0]),test_windows=len(ev[0]),test_argument_bytes=den,steps=32,batch=2,context=T,seeds=[46111,46112],runs={});save();print('panel',len(train[0]),len(ev[0]),den,flush=True)
ref=D/'hydra-lagcontrol46/paired.json';assert hashb(ref.read_bytes())=='245a007ab662c378bd002b0823db133f6f72df96bca59c1bb1e1e2fa28dcf66e'
archive=json.loads(ref.read_bytes());report['reference_sha256']=hashb(ref.read_bytes());assert den==archive['test_argument_bytes']==9059
report['per_repo_bytes']=[int(z.sum()) for z in ev[2].split(nper)]
for seed in report['seeds']:
    sched=np.random.default_rng(seed).integers(0,len(train[0]),size=(32,2));cell=report['runs'][str(seed)]={}
    for distance,name in [(1,'near_in_far_slot'),(2,'far_replay')]:
        m=build(seed,distance)
        # At each update all four tables exist. Record which rows are actually looked up.
        seen=[set() for _ in m.memory.tables]
        hooks=[tab.register_forward_pre_hook(lambda _,a,i=i:seen[i].update(a[0].detach().tolist())) for i,tab in enumerate(m.memory.tables)]
        opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,foreach=False);m.train()
        for batch in sched:
            x,y,mask=(v[batch] for v in train);z=logits(m,x);w=1+3*mask.float();loss=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none');opt.zero_grad();(loss@w.flatten()/w.sum()).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        for hook in hooks: hook.remove()
        assert m.memory.ngram_proj.weight.count_nonzero()>0;m.eval();bits=[]
        with torch.no_grad():
            x=ev[0][:2].clone();z=logits(m,x);x[:,48:]=0;assert torch.equal(z[:,:48],logits(m,x)[:,:48]);
            for x,y,mask in zip(*(v.split(2) for v in ev)):
                nll=F.cross_entropy(logits(m,x).transpose(1,2),y,reduction='none');bits.extend(((nll.double()*mask).sum(1)/math.log(2)).tolist())
        per_repo=[float(v.sum()) for v in np.split(np.array(bits),np.cumsum(nper)[:-1])];cell[name]=dict(visited_rows=[len(x) for x in seen],bits=sum(bits),bpb=sum(bits)/den,per_repo_bits=per_repo,table_params=sum(t.weight.numel() for t in m.memory.tables),proj_params=m.memory.ngram_proj.weight.numel());save();print(seed,name,cell[name]['bpb'],flush=True)
assert not prior_repos.intersection(repos) and not prior_texts.intersection(texts);report['excluded_prefix_repos']=len(prior_repos);report['seconds']=time.monotonic()-t0;assert not s._DEV_EVENTS;save()
