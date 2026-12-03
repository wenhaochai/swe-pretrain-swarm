"""CPU-only: timeout 210s python -I -B /workspace/hydra-hash-audit46/audit.py"""
import os,sys,time,ast,types,collections,re,gzip,hashlib,json,itertools,math
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode
out=Path(__file__).resolve().parent
allowed_cpus=os.sched_getaffinity(0);os.sched_setaffinity(0,{26 if 26 in allowed_cpus else min(allowed_cpus)})
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TOKENIZERS_PARALLELISM']='false'
start=time.monotonic(); allowed={'/data/train/'+n for n in ('sessions.jsonl.gz','tokens.bin','offsets.npy')}|{'/data/tokenizer/tokenizer.json'}
def guard(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=os.path.abspath(os.fsdecode(args[0]));assert not p.startswith('/data/') or p in allowed
sys.addaudithook(guard)
import numpy as np
sys.path.insert(0,'/task');from nanotb import bpb,score
from nanotb.appl import decode_offsets
plan=json.loads((out/'plan.json').read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
def write(name,d):
    p=out/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)
report={'plan_sha':sha((out/'plan.json').read_bytes()),'sources':{}}
def progress(s):
    report.update(stage=s,elapsed_seconds=round(time.monotonic()-start,3));write('progress.json',report);print(s,report['elapsed_seconds'],flush=True)
# Execute only tokenizer definitions, not the GPU training entry point.
job5=Path('/workspace/inkling2-hydra-sysmacro46');G=globals();M=types.SimpleNamespace(BOS_ID=128000,EOS_ID=128001)
def load(file,names,g):
    p=job5/file;text=p.read_bytes();report['sources'][str(p)]=sha(text);tree=ast.parse(text)
    tree.body=[x for x in tree.body if getattr(x,'name',None) in names or isinstance(x,ast.Assign) and any(getattr(t,'id','') in names for t in x.targets)]
    exec(compile(tree,str(p),'exec'),g)
load('model.py',{'ISO_HOMO_COPY_BPE_PAT','SYSTEM_HEADER','BOS_TEXT','EOT_TEXT','MAX_SYSTEM_CHARS','system_body_span','CopyTikTok'},G);M.__dict__.update({k:G[k] for k in ('ISO_HOMO_COPY_BPE_PAT','SYSTEM_HEADER','BOS_TEXT','EOT_TEXT','system_body_span','CopyTikTok')})
# SourceDecoder imports PackedBytes by module name; register only this checked helper.
import importlib.util
p=job5/'source_bytes.py';spec=importlib.util.spec_from_file_location('source_bytes',p);m=importlib.util.module_from_spec(spec);sys.modules['source_bytes']=m;spec.loader.exec_module(m);report['sources'][str(p)]=sha(p.read_bytes())
load('train.py',{'CANONICAL_SPECIALS','_bytes_to_unicode','SourceDecoder','_RE_REPO_PATH_STR','_hash64_nonzero','_extract_repo_hash_str','_fit_system_bodies','fit_copy_tokenizer'},G)
for mod in (bpb,score,sys.modules[decode_offsets.__module__]):report['sources'][mod.__file__]=sha(Path(mod.__file__).read_bytes())

def select():
    docs=[[],[]];repos=set();texts=set();skip=collections.Counter();limits=[plan['fit_repos'],plan['holdout_repos']]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,768)):
            z=json.loads(line);k=z.get('repo_key');t=z['text'];b=t.encode();h=sha(b)
            if not k or not 1<=len(b)<=plan['whole_doc_max_utf8_bytes']:skip['length_or_missing_repo']+=1;continue
            side=int(sha(('hydra46:'+k).encode())[:8],16)%5==0
            if k in repos or h in texts or len(docs[side])>=limits[side]:skip['duplicate_or_side_full']+=1;continue
            docs[side].append((i,t));repos.add(k);texts.add(h)
            if list(map(len,docs))==limits:break
    assert list(map(len,docs))==limits
    report['selection']=dict(scanned=i+1,skips=dict(skip),fit_indices=[i for i,t in docs[0]],check_indices=[i for i,t in docs[1]],repo_overlap=0,text_overlap=0)
    return docs
fit,ev=select();progress('split fixed')
source=np.memmap('/data/train/tokens.bin',np.uint32,mode='r');offs=np.load('/data/train/offsets.npy',allow_pickle=False,mmap_mode='r');dec=SourceDecoder('/data/tokenizer/tokenizer.json');tok=fit_copy_tokenizer(source,offs[[i for i,t in fit]],dec,32768,len(fit),0)
pad=tok.vocab_size;eos=tok.eos_id;B=pad+2
report['tokenizer']=dict(vocab_padded=pad,pieces=len(tok.mergeable_ranks),specials=len(tok.special_tokens),macros=len(tok.system_bodies),eos=eos,ordered_piece_digest=sha(b''.join(len(b).to_bytes(4,'little')+b for b in tok.pb)))
progress('tokenizer refitted')
sys.path.insert(0,str(out));import parity
# For each eligible label, take predictor (not target), only in the window which scores that label.
def contexts(ids,mask,L=32768):
    for lo,hi,s,prep in bpb.plan(len(ids),L,None,int(ids[0])):
        assert not prep
        j=np.arange(max(s,lo+1),hi)
        if mask is not None:j=j[mask[j]]
        pos=j-lo-1;c,a,b=parity.keys(ids[lo:hi],eos,pad);k=c[pos]+B*a[pos];yield j,k,k+B*B*b[pos]

def window_test():
    x=np.array([11,12,eos,13,14,15,16,17,18,19,20]);mask=np.isin(np.arange(len(x)),[0,1,3,4,5,6,8,10]);z=list(contexts(x,mask,6));j,k,v=map(np.concatenate,zip(*z));assert j.tolist()==[1,3,4,5,6,8,10];assert k[0]==11+B*(pad+1) and k[2]==13+B*(pad+1) and v[3]==14+B*14+B*B*(pad+1);assert np.array_equal(k%B,x[j-1]);assert k[-1]==19+B*19
    report['synthetic_alignment']='passed: explicit scored positions, EOS and overlap, predictor shift'
window_test()

def collect(docs,check):
    chunks=[[],[]];d=collections.Counter()
    for di,(i,t) in enumerate(docs):
        d['docs']+=1;d['raw_bytes']+=len(t.encode());mask=None
        if check:
            ids=tok.encode(t);assert tok.decode(ids)==t;off=decode_offsets(types.SimpleNamespace(detokenize=tok.decode),ids,t);assert off is not None
            a=score.assistant_spans(t);c=score.tool_call_spans(t,a);args=score.tool_args_spans(t,c);mask=np.logical_and.reduce([score.model_output_mask(t,off,s) for s in (a,c,args)]);d['argument_spans']+=len(args);d['argument_bytes']+=score.span_bytes(t,args);d['arg_tokens_before_eligibility']+=int(mask.sum());d['docs_with_eligible_targets']+=int(mask[1:].any())
        else:
            lo,hi=map(int,offs[i]);body,hb,he=dec.decode_body(source,lo,hi);assert t in (body,(M.BOS_TEXT if hb else '')+body,(M.BOS_TEXT if hb else '')+body+('<|end_of_text|>' if he else ''))
            ids=([tok.bos_id] if hb else [])+tok.encode(body)+([eos] if he else []);d['exported_terminal_eos']+=int(he)
        ids=np.asarray(ids,np.int64);d['tokens']+=len(ids);d['eligible_all_positions']+=len(ids)-1;n=0
        for w,(j,k,v) in enumerate(contexts(ids,mask)):
            d['windows']+=1;d['nonempty_windows']+=bool(len(j));d['scored_after_first_window']+=len(j) if w else 0; chunks[0].append(k);chunks[1].append(v);n+=len(j)
        assert n==(int(mask[1:].sum()) if check else len(ids)-1);d['counted_positions']+=n
        if (di+1)%8==0:report['check' if check else 'fit']=dict(d);progress('counting check' if check else 'counting fit')
    report['check' if check else 'fit']=dict(d);return [np.unique(np.concatenate(z),return_counts=True) for z in chunks]
fitcounts=collect(fit,False);progress('fit counts complete');checkcounts=collect(ev,True);progress('check counts complete')

def stats(fk,fc,ek,ec,order):
    ix=np.searchsorted(fk,ek);seen=fk[np.minimum(ix,len(fk)-1)]==ek
    x=ix[seen];w=ec[seen];n=int(w.sum());u=len(w)
    out=dict(fit_unique=len(fk),check_unique=len(ek),seen_unique=u,seen_positions=n,total_positions=int(ec.sum()),configs={})
    for R,dim in zip(plan['rows'],plan['dims']):
        idx=[0,1] if order==2 else [2,3]; rid=parity.rows(fk%B,fk//B%B,fk//(B*B),R);sizes=[];p=R
        for j in range(4):
            while any(p%i==0 for i in range(2,math.isqrt(p)+1)):p-=1
            sizes.append(p);p-=1
        heads=[]
        for h in idx:
            row=rid[h];m=sizes[h];assert row.max()<m
            total=np.zeros(m,np.int64);np.add.at(total,row,fc);mx=np.zeros_like(total);np.maximum.at(mx,row,fc)
            assert total.sum()==fc.sum();r=row[x];pur=fc[x]/total[r];agree=fc[x]==mx[r];best=np.full(m,np.iinfo(np.int64).max);top=fc==mx[row];np.minimum.at(best,row[top],fk[top]);winner=best[r]==fk[x]
            heads.append(dict(rows=m,occupied=int(np.count_nonzero(total)),purity_numerator=float(w@pur),purity=float(w@pur/n),unique_key_mean_purity=float(pur.mean()),top_tie_ok_n=int(w@agree.astype('i8')),top_tie_ok=float(w@agree.astype('i8')/n),top_single_n=int(w@winner.astype('i8')),top_single=float(w@winner.astype('i8')/n),unique_top_single=float(winner.mean())))
        out['configs'][R]=dict(total_table_parameters=sum(sizes)*dim//4,width_per_head=dim//4,heads=heads,mean_head_purity=sum(h['purity'] for h in heads)/2,mean_head_top_single=sum(h['top_single'] for h in heads)/2)
    return out
report['orders']={str(o):stats(*fc,*ec,o) for o,fc,ec in zip([2,3],fitcounts,checkcounts)};progress('complete');write('results.json',report)
