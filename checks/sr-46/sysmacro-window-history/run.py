"""Train-only paired judge window accounting, using a shared BPE fit. Run with python3 -IB."""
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
plain=CopyTikTok(tok.pat_str,tok.mergeable_ranks,tok.special_tokens,tok.vocab_size,tok.bos_id,tok.eos_id)
def layout(codec,text,spans):
    ids=codec.encode(text); assert codec.decode(ids)==text
    off=decode_offsets(types.SimpleNamespace(detokenize=codec.decode),ids,text);assert off is not None
    mask=np.logical_and.reduce([score.model_output_mask(text,off,s) for s in spans]); j=np.flatnonzero(mask);assert len(j)==0 or j[0]>0
    windows=bpb.plan(len(ids),32768,None,ids[0]);starts=np.full(len(ids),-1,'i8');nf=0
    for lo,hi,st,prep in windows:
        assert not prep;st=max(st,lo+1);assert (starts[st:hi]==-1).all();starts[st:hi]=lo;nf+=hi-lo
    assert (starts[1:]>=0).all() and starts[0]==-1
    return np.asarray(ids),j,off[j],starts[j],dict(tokens=len(ids),windows=len(windows),forward_positions=nf)
report['docs']=[]
for _,text in ev:
    a=score.assistant_spans(text);c=score.tool_call_spans(text,a);g=score.tool_args_spans(text,c);spans=(a,c,g)
    u,j,ui,us,before=layout(plain,text,spans);v,k,vi,vs,after=layout(tok,text,spans)
    p,tail=tok._split_system(text); d=len(u)-len(v); assert d>=0 and (not d or p)
    assert np.array_equal(ui,vi) and np.array_equal(u[j],v[k]) and np.array_equal(j-k,np.full(len(j),d))
    # Express window starts on the ordinary-BPE timeline. Only the first window
    # may include the compressed system prefix; all later starts are in the identical suffix.
    assert np.array_equal(u[len(p)+d:],v[len(p):]) and np.all((vs==0)|(vs>=len(p)))
    delta=us-np.where(vs==0,0,vs+d)
    report['docs'].append(dict(before=before,after=after,matched=bool(p),arg_bytes=score.span_bytes(text,g),arg_targets=len(j),earlier=int((delta>0).sum()),same=int((delta==0).sum()),later=int((delta<0).sum()),history_gained=int(delta.clip(0).sum()),history_lost=int((-delta).clip(0).sum())))
assert sum(z['arg_targets'] for z in report['docs'])==39800 and sum(z['arg_bytes'] for z in report['docs'])==134943
report.pop('selection');report['script_sha256']=sha(Path(__file__).read_bytes());progress('complete');write('results.json',report)
