"""Two independent fresh tokenizer fits, shared fixed repository test set. No data persisted."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
seed=int(sys.argv[1]); out=Path(sys.argv[2]); assert seed in (101,202)
allowed={'/data/train/'+x for x in ['sessions.jsonl.gz','offsets.npy','tokens.bin']}|{'/data/tokenizer/tokenizer.json'}
opened=set()
def audit(event,args):
    if event in ('socket.connect','socket.getaddrinfo','socket.bind'): raise RuntimeError(event)
    if event in ('open','os.listdir','os.scandir') and args and isinstance(args[0],(str,bytes)):
        p=os.path.realpath(os.fsdecode(args[0]))
        if p=='/data' or p.startswith('/data/'):
            if p not in allowed: raise PermissionError(p)
            opened.add(p)
sys.addaudithook(audit)
assert len(os.sched_getaffinity(0))==1 and os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ[v]=='1' for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'))
sys.path.insert(0,str(ROOT/'source'))
import train as tr, model as M, optim_zero1 as OZ, lexical as lex, step
import torch,numpy as np, gzip,json,random,hashlib,math,time,itertools,collections
from nanotb import score
import torch.nn.functional as F
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
assert not torch.cuda.is_available()
T,D,STEPS=256,96,64
sys.argv=['train','--data','/data','--out',str(out.parent),'--seed',str(seed),'--hidden',str(D),'--mlp_dim','288','--heads','4','--kv_heads','1','--head_dim','24','--sliding_window','32','--rel_extent','32','--seq_len',str(T),'--target_vocab','4096','--tok_fit_docs','128','--tok_fit_max_mb','4','--use_extra_dsir','0','--warmup_steps','6','--batch','1','--prog_3stage','0']
a=tr.parse()
def digest(x):return hashlib.sha256(x).hexdigest()
def hashed(items):return digest(json.dumps(items,sort_keys=True).encode())

def prepare():
    # Re-encode canonical session rows rather than assuming tokens.bin row order matches JSONL.
    from tokenizers import Tokenizer
    decoder_path='/data/tokenizer/tokenizer.json'
    base=Tokenizer.from_file(decoder_path); dec=tr.SourceDecoder(decoder_path)
    rows=[]; pieces=[];ends=[0];splitrng=random.Random(4711)
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for _,line in enumerate(itertools.islice(f,256)):
            row=json.loads(line); text=row.pop('text')
            if not row['repo_key']:continue
            ids=np.asarray(base.encode(text,add_special_tokens=False).ids,np.uint32)
            body,b,e=dec.decode_body(ids,0,len(ids))
            if text!=('<|begin_of_text|>' if b else '')+body+('<|end_of_text|>' if e else ''): continue
            rows.append((len(pieces),row));pieces.append(ids);ends.append(ends[-1]+len(ids))
    src=np.concatenate(pieces);offs=np.array([ends[:-1],ends[1:]]).T;del pieces,base
    repos=sorted({r['repo_key'] for i,r in rows}); splitrng.shuffle(repos); held=set(repos[:32]); fit=[(i,r) for i,r in rows if r['repo_key'] not in held]; fi=[i for i,r in fit]; test=[(i,r) for i,r in rows if r['repo_key'] in held]; assert set(fi).isdisjoint(i for i,r in test) and set(repos[32:]).isdisjoint(held)
    assert len(fi)>=64 and len(held)==32
    tok=tr.fit_copy_tokenizer(src,offs[fi].copy(),dec,a.target_vocab,a.tok_fit_docs,seed,slice_toks=4096,max_mb=4);tag=tr.ToolArgsTokenTagger(tok);assert tag.enabled
    tl=[];cl=[];end=[0]
    for i,r in fit:
        body,b,e=dec.decode_body(src,*offs[i]); ids=np.array(([tok.bos_id] if b else [])+tok.encode(body)+([tok.eos_id] if e else []),np.uint16)
        tl.append(ids);cl.append(tag.tag_session_slice(ids[:len(ids)-int(e)].astype('int64'),0,len(ids)));end.append(end[-1]+len(ids))
    ts=np.concatenate(tl);cs=np.concatenate(cl);of=np.array([end[:-1],end[1:]]).T
    ph,sh,so,_,ns=tr.compute_prompt_hashes_and_shards(ts,of,tag,16,seed)
    meta=(np.array([int(r['resolved']) if r['resolved'] is not None else -1 for _,r in fit]),[r['repo_key'] for _,r in fit],[r['instance_id'] for _,r in fit]); p,ri,sel=tr.compute_selection_plan(of,meta,ph,set(),T,True,.8,.5,.18,.22)
    gate,gs=tr.DSIR.compute_repo_disp_gate(ts,of,ri,set(),tok.vocab_size,0,1,torch.device('cpu'),False)
    sampler=tr.GoldenEpochResampler(p,ri,set(),seed+777); batches=[];ep=0; h=hashlib.sha256(); train_repos=set()
    while len(batches)<STEPS:
        bins,bounds,cost=tr.pack_epoch_sharded_bins(of,T,so,ns,sampler,sh,True,64,ep,tr._inkling_layer_windows(a));perm=tr.build_serpentine_workmatched_perm(bounds,cost,1,1,64,seed,ep)
        for j in perm:
            seg=bins[j]; train_repos.update(fit[int(s)][1]['repo_key'] for s,*_ in seg);ids,cats,el=tr.assemble_and_tag_bin_fast(ts,cs,seg,T,tok.bos_id,tok.eos_id); y,c,v=tr.build_dense_targets(ids[None],cats[None],el[None],tok.eos_id);cu,mx,_,_=M.doc_boundaries_and_pos_np(ids[None],tok.eos_id)
            for x in (ids,cu,y,c,v):h.update(x.tobytes())
            batches.append((torch.from_numpy(ids),torch.from_numpy(cu),mx,None,None,torch.from_numpy(y),torch.from_numpy(c),torch.from_numpy(v)))
            if len(batches)==STEPS:break
        ep+=1
    assert not train_repos & held
    # Select complete calls by metadata and UTF-8 byte length alone; identical call choices across tokenizers.
    # At most two short arguments per repo, each with a fixed right-aligned 256-token context ending at the last target.
    panel=[];manifest=[];done=set();
    for i,r in test:
        repo=r['repo_key'];
        if repo in done:continue
        body,b,e=dec.decode_body(src,*offs[i]);text=('<|begin_of_text|>' if b else '')+body+('<|end_of_text|>' if e else '');spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); elig=[(j,span) for j,span in enumerate(spans) if 1<=score.span_bytes(text,[span])<=192]
        if not elig:continue
        ids=tok.encode(text);ofx=np.array(tok.token_offsets(text)); assert tok.decode(ids)==text
        for j,span in random.Random(901+i).sample(elig,min(2,len(elig))):
            ix=np.flatnonzero(score.model_output_mask(text,ofx,[span]));assert len(ix);hi=int(ix[-1])+1;lo=max(0,hi-T);assert ix[0]>lo
            panel.append((repo,torch.tensor(ids[lo:hi]),torch.tensor(ix-lo-1),score.span_bytes(text,[span])));manifest.append([i,j,span]);
        done.add(repo)
    assert len(done)>=24
    _,wt,wr,am=tr.probe_corpus_adaptation(cs,of,a)
    info=dict(source_docs=256,verified_keyed_docs=len(rows),fit_pool_docs=len(fi),fit_pool_repos=len(repos)-len(held),train_batch_repos=len(train_repos),heldout_repos=len(held),scored_repos=len(done),scored_calls=len(panel),split_hash=hashed(sorted(held)),eval_call_hash=hashed(manifest),fit_pool_hash=hashed(fi),tokenizer_hash=hashed([p.hex() for p in tok.pb]),vocab=tok.vocab_size,system_macros=len(tok.system_bodies),batch_hash=h.hexdigest(),valid_targets=sum(int(batch[-1].sum()) for batch in batches),selection=sel,dispersion=gs)
    return tok,tag,gate,batches,panel,info,(wr,wt,am)

@torch.no_grad()
def logits(m,opt,x):
    return F.linear(m.hidden(x,torch.tensor([0,len(x)],dtype=torch.int32),len(x)),opt.head_act,m.effective_bias())

@torch.no_grad()
def evaluate(m,opt,panel):
    m.eval(); totals=collections.defaultdict(lambda:[0.,0,0]);
    for repo,x,q,n in panel:
        bits=F.cross_entropy(logits(m,opt,x)[q],x[q+1],reduction='none').double().sum().item()/math.log(2); row=totals[digest(repo.encode())[:16]];row[0]+=bits;row[1]+=n;row[2]+=len(q)
    bits,n,nt=map(sum,zip(*totals.values()));assert math.isfinite(bits);return dict(bpb=bits/n,bits=bits,bytes=n,targets=nt,per_repo=totals)

def main():
    t=time.monotonic();tok,tag,gate,batches,panel,info,wt=prepare();print(seed,'prepared',time.monotonic()-t,flush=True)
    cfg=tr._build_inkling_cfg(a,tok.vocab_size,tok.bos_id,tok.eos_id,T);cfg['log_scaling_n_floor']=64
    rows=lex.surface_rows(tok.pb,tag.canon_lut,specials=(*tok.special_tokens.values(),*tok.system_bodies.values(),tok.bos_id,tok.eos_id));arms={};initial=None
    for name in ('stock','canon'):
        m=M.Inkling2Mini(cfg);m.reset_parameters(seed);m.surface_rows=rows.clone();m.head_surface_rows=rows.clone();m.disp_gate=gate;lex.zero_non_owner_(m.embed.weight.data,rows);lex.zero_non_owner_(m.lm_head.weight.data,rows)
        if name=='canon':
            for blk in m.layers:
                if not blk.is_sliding:blk.register_parameter('query_canon',torch.nn.Parameter(torch.zeros(4,1,D)))
        opt=OZ.ShardedInklingMuonH(m,world=1,head_row_eq=a.head_row_eq,head_bias_lr_scale=a.head_bias_lr_scale,head_bias_wd=a.head_bias_wd,wd_emb=a.wd_emb)
        run=step.build_step(a,m,opt,tok,tag,cfg,T,*wt); init=logits(m,opt,batches[0][0]);assert torch.isfinite(init).all()
        if initial is None:initial=init
        else:assert torch.equal(initial,init)
        arms[name]=(m,opt,run)
    results={};timings={n:[] for n in arms};losses={n:[] for n in arms};peak=.02*math.sqrt(512/D)*a.lr_mult
    for k,batch in enumerate(batches,1):
        frac=k/STEPS;lr,af,cd=tr.clock_wsd_schedule(k,frac,peak,warmup_steps=a.warmup_steps,anneal_min=wt[2]);order=list(arms) if (k+seed)%2==0 else list(reversed(arms))
        for n in order:
            m,opt,run=arms[n];torch.manual_seed(seed*1000+k); start=time.perf_counter();loss,_=run(batch,lr,lr*.4,af,cd,frac,do_pema_snap=(k%4==0),do_swa_snap=(k%8==0));elapsed=time.perf_counter()-start;timings[n].append(elapsed);losses[n].append(float(loss.detach()));assert math.isfinite(losses[n][-1]);
        if k%16==0:print(seed,'steps',k,flush=True)
    for n,(m,opt,_) in arms.items():
        assert opt.t==STEPS
        norm=[float(b.query_canon.detach().norm()) for b in m.layers if hasattr(b,'query_canon')];assert n=='stock' or (len(norm)==3 and min(norm)>0)
        live=evaluate(m,opt,panel);opt.sync_avg_to_model('pema',1.);avg=evaluate(m,opt,panel)
        results[n]=dict(params=sum(p.numel() for p in m.parameters()),live=live,pema=avg,pema_count=opt.pema_count,canon_live_norms=norm,train_seconds=sum(timings[n]),step_seconds=timings[n],loss=losses[n])
    record=dict(seed=seed,initial_logits_sha256=digest(initial.numpy().tobytes()),initial_logit_max_abs_delta=0.,cpu=sorted(os.sched_getaffinity(0)),torch=str(torch.__version__),threads=[torch.get_num_threads(),torch.get_num_interop_threads()],steps=STEPS,model=cfg,settings=vars(a),prep=info,arms=results,opened=sorted(opened));out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
