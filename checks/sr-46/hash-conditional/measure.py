"""CPU-only: timeout 300s nice -n 10 python -I -B /workspace/hash-conditional46/measure.py"""
import os,sys,time,ast,types,collections,re,gzip,hashlib,json,itertools,math
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode
out=Path(__file__).resolve().parent
def activity():
    rows={}
    for line in Path('/proc/stat').read_text().splitlines():
        k,*v=line.split()
        if k.startswith('cpu') and k[3:].isdigit():
            n=list(map(int,v[:8])); rows[int(k[3:])]=(sum(n),n[3]+n[4])
    return rows
allowed_cpus=os.sched_getaffinity(0); first=activity();time.sleep(1.2);last=activity()
busy={i:1-(last[i][1]-first[i][1])/max(1,last[i][0]-first[i][0]) for i in last}
def coreload(i):
    mask=int(Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings').read_text().replace(',',''),16)
    return (max(busy[j] for j in busy if (mask>>j)&1),busy[i],i)
cpu=min(allowed_cpus,key=coreload);os.sched_setaffinity(0,{cpu})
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
refpath=Path(plan['reference']);assert sha(refpath.read_bytes())==plan['reference_sha256'];ref=json.loads(refpath.read_bytes())
for field in ('sources','selection','tokenizer'):assert ref[field]==report[field],field
report.update(cpu=cpu,sampled_cpu_busy=busy[cpu],max_sibling_busy=coreload(cpu)[0],script_sha256=sha(Path(__file__).read_bytes()))
progress('tokenizer refitted')
auditdir=Path(plan['reference']).parent
assert sha((auditdir/'parity.py').read_bytes())=='ced477b8153f8dd834f8485f71cbb17f9e78a58d699af871ec7e14e05c97a6b1'
sys.path.insert(0,str(auditdir));import parity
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
    chunks=[[],[]];repos=[];d=collections.Counter()
    for di,(i,t) in enumerate(docs):
        nbytes=None;d['docs']+=1;d['raw_bytes']+=len(t.encode());mask=None
        if check:
            ids=tok.encode(t);assert tok.decode(ids)==t;off=decode_offsets(types.SimpleNamespace(detokenize=tok.decode),ids,t);assert off is not None
            a=score.assistant_spans(t);c=score.tool_call_spans(t,a);args=score.tool_args_spans(t,c);mask=np.logical_and.reduce([score.model_output_mask(t,off,s) for s in (a,c,args)]);d['argument_spans']+=len(args);d['argument_bytes']+=score.span_bytes(t,args);d['arg_tokens_before_eligibility']+=int(mask.sum());d['docs_with_eligible_targets']+=int(mask[1:].any())
            nbytes=sum(len(t[a:b].encode('utf-8')) for a,b in args)
            assert nbytes==score.span_bytes(t,args)
        else:
            lo,hi=map(int,offs[i]);body,hb,he=dec.decode_body(source,lo,hi);assert t in (body,(M.BOS_TEXT if hb else '')+body,(M.BOS_TEXT if hb else '')+body+('<|end_of_text|>' if he else ''))
            ids=([tok.bos_id] if hb else [])+tok.encode(body)+([eos] if he else []);d['exported_terminal_eos']+=int(he)
        ids=np.asarray(ids,np.int64);d['tokens']+=len(ids);d['eligible_all_positions']+=len(ids)-1;n=0
        for w,(j,k,v) in enumerate(contexts(ids,mask)):
            d['windows']+=1;d['nonempty_windows']+=bool(len(j));d['scored_after_first_window']+=len(j) if w else 0; chunks[0].append(v);chunks[1].append(ids[j]);n+=len(j)
        assert n==(int(mask[1:].sum()) if check else len(ids)-1);d['counted_positions']+=n
        if check:repos.append(dict(raw_index=i,targets=n,bytes=nbytes))
    field='check' if check else 'fit'
    assert d==ref[field],(d,ref[field]);report[field]=dict(d)
    return *[np.concatenate(z) for z in chunks],repos

def unigram(labels,V):
    c=np.bincount(labels,minlength=V);assert len(c)==V
    return (c+1)/(len(labels)+V)

def head(frow,fy,row,y,V,m,prior):
    # Sparse row/token histogram; no dense rows x vocabulary array.
    keys,counts=np.unique(frow*V+fy,return_counts=True)
    totals=np.bincount(frow,minlength=m)
    np.testing.assert_array_equal(totals,np.bincount(keys//V,weights=counts,minlength=m))
    query=row*V+y;ix=np.minimum(np.searchsorted(keys,query),len(keys)-1)
    hits=np.where(keys[ix]==query,counts[ix],0);alpha=plan['alpha']
    return (hits+alpha*prior[y])/(totals[row]+alpha)

def tests():
    fy=np.array([0,0,1,2]);V=4;p=unigram(fy,V);y=np.arange(V);r=np.zeros(V,'i8')
    np.testing.assert_allclose(p,[3/8,2/8,2/8,1/8]);qs=[]
    for pattern in ([0,0,1,1],[0,1,0,1],[1,1,1,1],[0,0,0,1]):
        f=np.array(pattern);q=head(f,fy,r,y,V,3,p);qs.append(q)
        np.testing.assert_allclose(q,(np.bincount(fy[f==0],minlength=V)+16*p)/((f==0).sum()+16));np.testing.assert_allclose(q.sum(),1)
        np.testing.assert_array_equal(head(f,fy,r+2,y,V,3,p),p)
    np.testing.assert_allclose(np.mean(qs,axis=0).sum(),1);assert np.min(qs)>0
    report['probability_tests']='passed: add-one, full distributions incl unseen token, empty-row backoff, four-head mixture'
tests()
f,fy,_=collect(fit,False);progress('fit eligible predictors collected');e,y,repos=collect(ev,True);progress('panel matched')
assert (len(fy),len(y),sum(r['bytes'] for r in repos))==(2353963,39800,134943)
u=unigram(fy,pad);probs={'unigram':u[y]}
for ceiling in plan['rows']:
    def rows(z):return parity.rows(z%B,z//B%B,z//(B*B),ceiling)
    qs=[head(fr,fy,er,y,pad,m,u) for fr,er,m in zip(rows(f),rows(e),parity._sizes(ceiling))]
    probs[str(ceiling)]=np.mean(qs,axis=0);progress(f'{ceiling} scored')
report['models']={};report['comparisons']={};report['repos']=repos
for name,p in probs.items():
    assert np.all((p>0)&(p<=1));bits=-np.log2(p);pos=0
    for repo in repos:
        n=repo['targets'];v=math.fsum(bits[pos:pos+n]);repo.setdefault('models',{})[name]={'bits':v,'bpb':v/repo['bytes']};pos+=n
    v=math.fsum(r['models'][name]['bits'] for r in repos);den=sum(r['bytes'] for r in repos);assert pos==len(y) and den==134943
    # Independent scalar log and unreduced target sequence for numerator.
    alt=math.fsum(-math.log(float(q)) for q in p)/math.log(2)
    assert abs(v-alt)<1e-8 and format(v/den,'.8f')==format(alt/134943,'.8f')
    report['models'][name]=dict(bits=v,bytes=den,targets=pos,bpb=v/den,bpb_8dp=format(v/den,'.8f'),independent_nats_to_bits=alt)
for a,b in itertools.combinations(probs,2):
    d=report['models'][b]['bpb']-report['models'][a]['bpb'];ds=[r['models'][b]['bits']-r['models'][a]['bits'] for r in repos];assert format(d,'.8f')==format(math.fsum(ds)/134943,'.8f')
    report['comparisons'][f'{b} minus {a}']=dict(delta_bpb=d,delta_8dp=format(d,'.8f'),repo_wins=sum(x<0 for x in ds),repo_ties=ds.count(0),repo_losses=sum(x>0 for x in ds))
progress('complete');write('aggregate.json',report)
