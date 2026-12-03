"""Two independent fresh tokenizer fits, shared fixed repository test set. No data persisted."""
import os,sys
from pathlib import Path
ROOT=Path(os.environ['PAIR_BASE'])
seed=int(sys.argv[1]); out=Path(sys.argv[2]); assert seed in (707,808)
allowed={'/data/train/sessions.jsonl.gz','/data/tokenizer/tokenizer.json'}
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
sys.path[:0]=[str(out.parent), str(ROOT/'source')]
import train as tr, model as M, optim_zero1 as OZ, lexical as lex, step
import inspect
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

def select_discovery_rows(base, dec):
    """Runtime only. Single forward gzip pass; zero-based source row IDs.
    Ban every nonempty repo_key in rows [0,256), before any validity filter.
    Take first 256 later keyed, non-banned, byte-round-tripping sessions. Stop
    or fail: 4096 total rows, 512 MiB inflated, 16 MiB per physical line.
    Never defer or replace rows based on model scores, seed or call length.
    """
    excluded=set(); rows=[]; pieces=[]; ends=[0]; counts=collections.Counter(); total=0
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for index in range(4096):
            limit=min(16<<20,(512<<20)-total); assert limit>0
            line=f.readline(limit); assert line.endswith(b'\n'), 'scan cap, EOF or truncated row'
            total+=len(line); row=json.loads(line); repo=row['repo_key']
            if index<256:
                if repo: excluded.add(repo)
                continue
            if not repo or repo in excluded:
                counts['old_or_unkeyed']+=1; continue
            text=row.pop('text'); ids=np.asarray(base.encode(text,add_special_tokens=False).ids,np.uint32)
            body,b,e=dec.decode_body(ids,0,len(ids))
            if text!=('<|begin_of_text|>' if b else '')+body+('<|end_of_text|>' if e else ''):
                counts['roundtrip_reject']+=1; continue
            row['_source_row']=index; rows.append((len(pieces),row)); pieces.append(ids); ends.append(ends[-1]+len(ids))
            if len(rows)==256: break
    assert len(rows)==256 , 'scan exhausted or unexpected original prefix'
    return rows,pieces,ends,excluded,dict(rows_read=index+1,inflated_bytes=total,skipped=counts)

def select_confirmation_rows(base, dec):
    # Reconstruct both old panels by their sampling functions, not by recorded names or row counts.
    old_rows, old_pieces, _, excluded, previous = select_discovery_rows(base, dec)
    excluded.update(r['repo_key'] for _,r in old_rows)
    del old_rows, old_pieces
    rows=[]; pieces=[]; ends=[0]; counts=collections.Counter(); total=0
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for index in range(4096):
            limit=min(16<<20,(1024<<20)-total); assert limit>0
            line=f.readline(limit); assert line.endswith(b'\n'), 'scan cap, EOF or truncated row'
            total+=len(line); row=json.loads(line); repo=row['repo_key']
            if index<previous['rows_read']:
                if repo: excluded.add(repo)
                continue
            if not repo or repo in excluded:
                counts['old_or_unkeyed']+=1; continue
            text=row.pop('text'); ids=np.asarray(base.encode(text,add_special_tokens=False).ids,np.uint32)
            body,b,e=dec.decode_body(ids,0,len(ids))
            if text!=('<|begin_of_text|>' if b else '')+body+('<|end_of_text|>' if e else ''):
                counts['roundtrip_reject']+=1; continue
            row['_source_row']=index; rows.append((len(pieces),row)); pieces.append(ids); ends.append(ends[-1]+len(ids))
            if len(rows)==256: break
    assert len(rows)==256 , 'scan exhausted or unexpected original prefix'
    return rows,pieces,ends,excluded,dict(prior_rows=previous['rows_read'],rows_read=index+1,inflated_bytes=total,skipped=counts)

def select_fresh_rows(base, dec):
    # Reconstruct both old panels by their sampling functions, not by recorded names or row counts.
    old_rows, old_pieces, _, excluded, previous = select_confirmation_rows(base, dec)
    excluded.update(r['repo_key'] for _,r in old_rows)
    del old_rows, old_pieces
    rows=[]; pieces=[]; ends=[0]; counts=collections.Counter(); total=0
    with gzip.open('/data/train/sessions.jsonl.gz','rb') as f:
        for index in range(8192):
            limit=min(16<<20,(1024<<20)-total); assert limit>0
            line=f.readline(limit); assert line.endswith(b'\n'), 'scan cap, EOF or truncated row'
            total+=len(line); row=json.loads(line); repo=row['repo_key']
            if index<previous['rows_read']:
                if repo: excluded.add(repo)
                continue
            if not repo or repo in excluded:
                counts['old_or_unkeyed']+=1; continue
            text=row.pop('text'); ids=np.asarray(base.encode(text,add_special_tokens=False).ids,np.uint32)
            body,b,e=dec.decode_body(ids,0,len(ids))
            if text!=('<|begin_of_text|>' if b else '')+body+('<|end_of_text|>' if e else ''):
                counts['roundtrip_reject']+=1; continue
            row['_source_row']=index; rows.append((len(pieces),row)); pieces.append(ids); ends.append(ends[-1]+len(ids))
            if len(rows)==256: break
    assert len(rows)==256 , 'scan exhausted or unexpected original prefix'
    return rows,pieces,ends,excluded,dict(prior_rows=previous['rows_read'],rows_read=index+1,inflated_bytes=total,skipped=counts)

def prepare():
    from tokenizers import Tokenizer
    decoder_path='/data/tokenizer/tokenizer.json'
    base=Tokenizer.from_file(decoder_path); dec=tr.SourceDecoder(decoder_path)
    rows,pieces,ends,excluded,scan=select_fresh_rows(base, dec); splitrng=random.Random(9127)
    src=np.concatenate(pieces);offs=np.array([ends[:-1],ends[1:]]).T;del pieces,base
    repos=sorted({r['repo_key'] for i,r in rows}); splitrng.shuffle(repos); held=set(repos[:32]); fit=[(i,r) for i,r in rows if r['repo_key'] not in held]; fi=[i for i,r in fit]; test=[(i,r) for i,r in rows if r['repo_key'] in held]; assert set(fi).isdisjoint(i for i,r in test) and set(repos[32:]).isdisjoint(held)
    assert len(fi)>=64 and len(held)==32
    fitkeys={r['repo_key'] for _,r in fit}; assert not (excluded & (fitkeys|held) or fitkeys & held)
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
    assert train_repos <= fitkeys and not train_repos & (excluded|held)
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
            panel.append((repo,torch.tensor(ids[lo:hi]),torch.tensor(ix-lo-1),score.span_bytes(text,[span])));manifest.append([r['_source_row'],repo,j,span,digest(text.encode()),score.span_bytes(text,[span])]);
        done.add(repo)
    assert len(done)>=24 and done<=held and not done & (excluded|fitkeys)
    _,wt,wr,am=tr.probe_corpus_adaptation(cs,of,a)
    info=dict(scan=scan,excluded_repos=len(excluded),excluded_hash=hashed(sorted(excluded)),fit_repo_hash=hashed(sorted(fitkeys)),overlaps=dict(old_fit=len(excluded & fitkeys),old_held=len(excluded & held),fit_held=len(fitkeys & held)),source_docs=256,verified_keyed_docs=len(rows),fit_pool_docs=len(fi),fit_pool_repos=len(repos)-len(held),train_batch_repos=len(train_repos),heldout_repos=len(held),scored_repos=len(done),scored_calls=len(panel),split_hash=hashed(sorted(held)),eval_call_hash=hashed(manifest),fit_pool_hash=hashed([r['_source_row'] for _,r in fit]),tokenizer_hash=hashed([p.hex() for p in tok.pb]),vocab=tok.vocab_size,system_macros=len(tok.system_bodies),batch_hash=h.hexdigest(),valid_targets=sum(int(batch[-1].sum()) for batch in batches),selection=sel,dispersion=gs)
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
    orders={'select':list(range(18)), 'squeeze':list(range(18))}
    assert (cfg['layers'],cfg['loop_num_passes'],cfg['n_layers_per_attn_res_block'],cfg['hidden'],cfg['seq_len'])==(18,1,6,96,256)
    batch_hashes={}; visits={}; init_state={}; grads={}; mtpnames={}; gradcounts={}; probes={}
    prep_sec=time.monotonic()-t
    def statehash(tensors):
        h=hashlib.sha256()
        for k,x in sorted(tensors):
            h.update(repr((k,str(x.dtype),tuple(x.shape))).encode()); h.update(x.detach().contiguous().numpy().tobytes())
        return h.hexdigest()
    def batch_digest(batch):
        h=hashlib.sha256()
        for x in batch:
            h.update(x.numpy().tobytes() if torch.is_tensor(x) else repr(x).encode())
        return h.digest()
    # CPU does not normally dispatch the fused view. Expose its singleton output axis explicitly.
    ref_read=M._BLOCK_AR; calls={n:0 for n in orders}
    def bind(n):
        def read(states,partial,query,eps):
            y=ref_read(states,partial,query,eps)
            if query.ndim!=1: return y
            calls[n]+=1; out=y.unsqueeze(0)
            return out.squeeze(0) if n=='squeeze' else out[0]
        M._BLOCK_AR=read
    planned=[batch_digest(b) for b in batches]
    for name in orders:
        bind(name)
        arm_cfg = dict(cfg, n_layers_per_attn_res_block=9, depth_boundaries=[0,6])
        m=M.Inkling2Mini(arm_cfg);m.reset_parameters(seed);m.surface_rows=rows.clone();m.head_surface_rows=rows.clone();m.disp_gate=gate;lex.zero_non_owner_(m.embed.weight.data,rows);lex.zero_non_owner_(m.lm_head.weight.data,rows)
        assert [b.layer_idx for b in m.layers]==list(range(18)) and all(not hasattr(b,'query_canon') for b in m.layers)
        assert [j for j,i in enumerate(orders[name]) if m.layers[i].is_block_boundary]==[0,6]
        assert [j for j,i in enumerate(orders[name]) if not m.layers[i].is_sliding]==[5,11,17]
        visits[name]=[]
        for b in m.layers:b.register_forward_pre_hook(lambda blk,args,v=visits[name]:v.append(blk.layer_idx))
        opt=OZ.ShardedInklingMuonH(m,world=1,head_row_eq=a.head_row_eq,head_bias_lr_scale=a.head_bias_lr_scale,head_bias_wd=a.head_bias_wd,wd_emb=a.wd_emb)
        run=step.build_step(a,m,opt,tok,tag,arm_cfg,T,*wt); mtp=inspect.getclosurevars(run).nonlocals['mtp_mod']
        init_state[name]=dict(model=statehash(m.named_parameters()),buffers=statehash(m.named_buffers()),mtp=statehash(mtp.named_parameters()),folded_head=statehash([('head_act',opt.head_act)]))
        assert init_state[name]==init_state['select']
        grads[name]=set(); params=dict(m.named_parameters()); mtpnames[name]={'mtp.'+k for k,p in mtp.named_parameters()}; gradcounts[name]=[]
        for k,p in [*params.items(),*(('mtp.'+k,p) for k,p in mtp.named_parameters())]:
            if k!='lm_head.weight':p.register_hook(lambda g,key=k,d=grads[name]: d.add(key))
        m.eval(); init=logits(m,opt,batches[0][0]);m.train();assert torch.isfinite(init).all() and visits[name]==orders[name];visits[name].clear()
        if initial is None:initial=init
        else:
            logit_delta=float((initial-init).abs().max());assert logit_delta==0
        arms[name]=(m,opt,run)
    def check_grad(n,k):
        expected=set(params)-{'lm_head.weight'}
        if k/STEPS<a.stage2_end:expected |= mtpnames[n]
        assert grads[n]==expected,(expected-grads[n],grads[n]-expected)
        head=arms[n][1].g_head_sh
        assert torch.isfinite(head).all() and head.abs().max()>0
        assert visits[n]==orders[n];grads[n].clear();visits[n].clear()
        return len(expected)+1
    # Actual first batch/backward, intercept MuonH before any update or MTP step.
    class BeforeUpdate(Exception):pass
    for n,(m,opt,run) in arms.items():
        bind(n)
        def stop(*args,**kw):raise BeforeUpdate()
        opt.step=stop
        torch.manual_seed(seed*1000+1)
        try:run(batches[0],.001,.0004,1.,0.,1/STEPS)
        except BeforeUpdate:probes[n]=check_grad(n,1)
        else:raise AssertionError('preflight did not stop')
        del opt.step
        assert opt.t==0 and statehash(m.named_parameters())==init_state[n]['model']
        assert len(os.listdir('/proc/self/task'))==1
    results={};timings={n:[] for n in arms};losses={n:[] for n in arms};peak=.02*math.sqrt(512/D)*a.lr_mult
    for k,batch in enumerate(batches,1):
        frac=k/STEPS;lr,af,cd=tr.clock_wsd_schedule(k,frac,peak,warmup_steps=a.warmup_steps,anneal_min=wt[2]);order=list(arms) if (k+seed)%2==0 else list(reversed(arms))
        for n in order:
            bind(n)
            batch_hashes.setdefault(n,[]).append(batch_digest(batch))
            m,opt,run=arms[n];torch.manual_seed(seed*1000+k); start=time.perf_counter();loss,_=run(batch,lr,lr*.4,af,cd,frac,do_pema_snap=(k%4==0),do_swa_snap=(k%8==0));elapsed=time.perf_counter()-start;timings[n].append(elapsed);losses[n].append(float(loss.detach()));assert math.isfinite(losses[n][-1]);
        assert batch_hashes[order[0]][-1]==batch_hashes[order[1]][-1]
        assert batch_hashes[order[0]][-1]==planned[k-1]
        for n in arms:gradcounts[n].append(check_grad(n,k))
        assert len(os.listdir('/proc/self/task'))==1
        assert losses['select'][-1]==losses['squeeze'][-1]
        if k%16==0:print(seed,'steps',k,flush=True)
    for n,(m,opt,_) in arms.items():
        bind(n)
        assert opt.t==STEPS
        live_hash=statehash(m.named_parameters()); head_hash=statehash([('head',opt.head_act)])
        live=evaluate(m,opt,panel);opt.sync_avg_to_model('pema',1.);avg=evaluate(m,opt,panel)
        assert visits[n]==orders[n]*(2*len(panel))
        results[n]=dict(live_hash=live_hash,head_hash=head_hash,pema_hash=statehash(m.named_parameters()),pema_head_hash=statehash([('head',opt.head_act)]),params=sum(p.numel() for p in m.parameters()),live=live,pema=avg,pema_count=opt.pema_count,train_seconds=sum(timings[n]),step_seconds=timings[n],loss=losses[n])
    assert calls['select']==calls['squeeze'] and calls['select']>0
    for k in ('live','pema','live_hash','pema_hash','head_hash','pema_head_hash'): assert results['select'][k]==results['squeeze'][k],k
    record=dict(single_query_calls=calls,seed=seed,initial_logits_sha256=digest(initial.numpy().tobytes()),squeeze_initial_logits_sha256=digest(init.numpy().tobytes()),initial_logit_max_abs_delta=logit_delta,initial_param_tensors=len(params),orders=orders,boundaries={n:[b.layer_idx for b in m.layers if b.is_block_boundary] for n,(m,_,_) in arms.items()},initial_state_hashes=init_state,mtp_param_tensors=len(mtpnames[name]),grad_tensor_counts_including_fused_head=gradcounts,preflight_grad_counts=probes,prep_seconds=prep_sec,checked_train_forwards_per_arm=STEPS,checked_eval_forwards_per_arm=2*len(panel),batch_stream_sha256={n:digest(b''.join(h)) for n,h in batch_hashes.items()},wall_seconds=time.monotonic()-t,cpu=sorted(os.sched_getaffinity(0)),torch=str(torch.__version__),threads=[torch.get_num_threads(),torch.get_num_interop_threads()],steps=STEPS,model=cfg,settings=vars(a),prep=info,arms=results,opened=sorted(opened));out.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
