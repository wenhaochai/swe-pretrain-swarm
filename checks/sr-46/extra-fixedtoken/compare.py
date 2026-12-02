"""Run: timeout 460s python -I /workspace/extra-fixedtoken46/compare.py --out NEW_DIR
CPU only. Reads raw sessions only; writes weights, hashes and aggregate numbers, not texts or vocabulary.
"""
import argparse, collections, copy, gzip, hashlib, itertools, json, math, os, re, sys, time
from pathlib import Path

os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
def audit(event,args):
    if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.fsdecode(args[0])).resolve()
        if str(p).startswith('/data/') and not (p.is_relative_to('/data/train') and p.name=='sessions.jsonl.gz'):
            raise RuntimeError('only raw train sessions allowed')
sys.addaudithook(audit)
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
sys.path.insert(0,'/task')
from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,span_bytes
from nanotb.bpb import plan

torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
ROOT=Path('/data/train'); T=128; D=64; STEPS=96; SEEDS=(4601,4602)
PIECE=re.compile(rb'[A-Za-z0-9_]{1,12}| {2,8}|\n{2,4}')
def digest(b): return hashlib.sha256(b).hexdigest()
def held(k): return int(digest(('fixedtoken46:'+k).encode())[:8],16)%5==0

def read(folder,n):
    with gzip.open(folder/'sessions.jsonl.gz','rt',encoding='utf8') as f:
        for line in itertools.islice(f,n):
            r=json.loads(line); text=r['text']; yield r.get('repo_key'),digest(text.encode()),text

def calls(text): return tool_call_spans(text,assistant_spans(text))

def profile(rows):
    by=collections.Counter(); size=pos=0
    for _,_,text in rows:
        size+=len(text.encode()); c=calls(text); pos+=bool(tool_args_spans(text,c))
        for a,b in c:
            try: name=json.loads(text[a+len('<tool_call>'):b-len('</tool_call>')])['name']
            except (KeyError,TypeError,ValueError): continue
            if isinstance(name,str): by[name]+=span_bytes(text,tool_args_spans(text,[(a,b)]))
    return size,pos,by

def prepare():
    main=list(read(ROOT,112)); evhash={h for k,h,t in main if k and held(k)}
    seen=set(evhash); fit=[]; ev=[]; er=set(); eh=set()
    for k,h,t in main:
        if not k: continue
        if held(k):
            if len(ev)<12 and k not in er and h not in eh: ev.append((k,h,t)); er.add(k); eh.add(h)
        elif h not in seen: fit.append((k,h,t)); seen.add(h)
    names=set(profile(fit[:40])[2]); assert names and len(fit)>=40 and len(ev)==12
    source_stats={}; sources={}
    for p in sorted((ROOT/'extra').glob('*/sessions.jsonl.gz')):
        rows=[]; local=set(seen); counts=collections.Counter()
        for k,h,t in read(p.parent,80):
            counts['read']+=1
            if not k: counts['missing_repo']+=1; continue
            if held(k): counts['held_fold']+=1; counts['actual_eval_repo']+=int(k in er); continue
            if h in local: counts['duplicate']+=1; continue
            rows.append((k,h,t)); local.add(h)
            if len(rows)==40: break
        size,pos,by=profile(rows); aligned=sum(by[n] for n in names)
        s=p.parent.name; sources[s]=rows
        source_stats[s]=dict(counts,fit=len(rows),positive=pos,bytes=size,aligned_bytes=aligned,aligned_density=aligned/max(1,size))
    eligible=[s for s,v in source_stats.items() if v['fit']==40 and v['positive']>=36]
    selected=sorted(eligible,key=lambda s:(-source_stats[s]['aligned_density'],s))[:3]; assert len(selected)==3
    extras={}
    for s in selected:
        extras[s]=[]
        for k,h,t in sources[s]:
            if h not in seen: extras[s].append((k,h,t)); seen.add(h)
    assert not (er & {k for k,h,t in fit+sum(extras.values(),[])}) and not (evhash & {h for k,h,t in fit+sum(extras.values(),[])})
    def summary(rows): return dict(rows=len(rows),repos=len({k for k,h,t in rows}),bytes=sum(len(t.encode()) for k,h,t in rows),ordered_hash=digest(''.join(h for k,h,t in rows).encode()))
    return fit,extras,ev,dict(main_read=len(main),main_held_unique_texts=len(evhash),main_fit=summary(fit),main_eval=summary(ev),extra_fit={s:summary(r) for s,r in extras.items()},sources=source_stats,selected=selected,main_tool_types=len(names))

def vocabulary(fit):
    counts=collections.Counter()
    for _,_,t in fit: counts.update(m[0] for m in PIECE.finditer(t.encode()) if len(m[0])>1)
    return {p:257+i for i,p in enumerate(sorted(counts,key=lambda p:(-counts[p],p))[:256])}

def encode(text,vocab):
    b=text.encode(); ids=np.frombuffer(b,dtype=np.uint8).astype(np.int16); ends=np.arange(1,len(b)+1,dtype=np.int32)
    for m in PIECE.finditer(b):
        i=vocab.get(m[0]);
        if i is not None:
            a,z=m.span(); ids[a]=i; ids[a+1:z]=-1; ends[a]=z
    keep=ids>=0; return ids[keep],ends[keep]

def evaldata(rows,vocab):
    windows=[]; total=at=ab=nc=0
    for _,_,text in rows:
        ids,ends=encode(text,vocab); args=tool_args_spans(text,calls(text)); nc+=len(args); ab+=span_bytes(text,args); total+=len(ids)
        # UTF-8 byte mask then gather last byte of token (judge last-character rule).
        bm=np.zeros(len(text.encode()),bool); last=byte=0
        for a,b in args:
            byte+=len(text[last:a].encode()); n=len(text[a:b].encode()); bm[byte:byte+n]=True; byte+=n; last=b
        mask=bm[ends-1]; at+=int(mask.sum()); assert bm.sum()==span_bytes(text,args)
        for lo,hi,s,prepend in plan(len(ids),T-1,256,int(ids[0])):
            assert prepend
            if not mask[s:hi].any(): continue
            x=np.full(T,256,np.int64); x[1:hi-lo]=ids[lo:hi-1]; y=np.full(T,-100,np.int64)
            y[s-lo:hi-lo]=np.where(mask[s:hi],ids[s:hi],-100); windows.append((x,y))
    x,y=map(lambda seq:torch.from_numpy(np.stack(seq)),zip(*windows)); assert int((y!=-100).sum())==at and ab>0
    return x,y,dict(tokens=total,arg_tokens=at,arg_bytes=ab,arg_spans=nc,windows_with_args=len(x))

class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.n=nn.LayerNorm(D); self.qkv=nn.Linear(D,3*D); self.o=nn.Linear(D,D); self.m=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
    def forward(self,x):
        b,t,d=x.shape; q,k,v=[z.reshape(b,t,4,D//4).transpose(1,2) for z in self.qkv(self.n(x)).chunk(3,-1)]
        x=x+self.o(F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(b,t,D)); return x+self.m(x)
class Model(nn.Module):
    def __init__(self,V):
        super().__init__(); self.emb=nn.Embedding(V,D); self.pos=nn.Parameter(torch.zeros(T,D)); self.body=nn.Sequential(Block(),Block(),nn.LayerNorm(D),nn.Linear(D,V))
    def forward(self,x): return self.body(self.emb(x)+self.pos[:x.shape[1]])

def batches(main,extra,seed,lengths):
    rng=np.random.default_rng(seed); other=np.random.default_rng(seed+10000); labels=list(extra); counts=collections.Counter(); bytecounts=collections.Counter()
    def sample(pool,rng):
        doc=pool[rng.integers(len(pool))]; start=rng.integers(len(doc)-T); return doc[start:start+T+1]
    base=[]; mix=[]
    for _ in range(STEPS):
        b=np.stack([sample(main,rng) for _ in range(4)]); m=b.copy(); label=labels[other.integers(len(labels))]; m[-1]=sample(extra[label],other); counts[label]+=1
        base.append(b); mix.append(m)
        for key,arr in [('base',b),('common',b[:3]),('extra',m[-1:])]: bytecounts[key]+=int(lengths[arr[:,1:]].sum())
    return [torch.from_numpy(np.stack(a).astype(np.int64)) for a in (base,mix)],dict(counts),dict(bytecounts)

def write(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)

def run(out):
    start=time.monotonic(); out.mkdir(parents=True,exist_ok=False)
    fit,extras,ev,meta=prepare(); vocab=vocabulary(fit); V=257+len(vocab); lens=np.ones(V,np.int64)
    for p,i in vocab.items(): lens[i]=len(p)
    def pool(rows):
        arr=[encode(t,vocab)[0] for k,h,t in rows]; assert min(map(len,arr))>T; return arr
    main=pool(fit); extra={s:pool(rows) for s,rows in extras.items()}; x,y,den=evaldata(ev,vocab)
    meta.update(vocab_size=V,vocab_hash=digest(b''.join(bytes([len(p)])+p for p in vocab)),main_fit_tokens=sum(map(len,main)),extra_fit_tokens={s:sum(map(len,r)) for s,r in extra.items()}); del fit,extras,ev
    report=dict(data=meta,eval=den,steps=STEPS,T=T,batch=4,train_targets_per_arm=4*T*STEPS,seeds={},versions=dict(torch=torch.__version__,numpy=np.__version__,python=sys.version),script_sha256=digest(Path(__file__).read_bytes()),judge_sha256={n:digest((Path('/task/nanotb')/n).read_bytes()) for n in ['score.py','bpb.py']})
    for seed in SEEDS:
        torch.manual_seed(seed); init=Model(V); report['parameters']=sum(p.numel() for p in init.parameters()); arms,counts,bc=batches(main,extra,seed,lens); assert torch.equal(arms[0][:,:3],arms[1][:,:3]); pair=dict(extra_windows=counts,target_bytes=dict(main_only=bc['base'],mixed=bc['common']+bc['extra'],common_main=bc['common'],mixed_extra=bc['extra']))
        for arm,b in zip(['main_only','mixed'],arms):
            model=copy.deepcopy(init); opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
            for batch in b:
                opt.zero_grad(); logits=model(batch[:,:-1]); loss=F.cross_entropy(logits.flatten(0,1),batch[:,1:].reshape(-1)); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            model.eval(); bits=0.
            with torch.no_grad():
                q=b[0,:1,:T].clone(); p=model(q)[:,:64]; q[:,64:]=256; assert torch.allclose(p,model(q)[:,:64],atol=1e-6,rtol=0)
                for xx,yy in zip(x.split(16),y.split(16)):
                    logits=model(xx); mask=yy!=-100; bits+=F.cross_entropy(logits[mask],yy[mask],reduction='none').double().sum().item()/math.log(2)
            torch.save(model.state_dict(),out/f'{seed}-{arm}.pt'); pair[arm]=dict(bits=bits,bpb=bits/den['arg_bytes'])
        pair['delta']=pair['mixed']['bpb']-pair['main_only']['bpb']; report['seeds'][seed]=pair; write(out/f'{seed}.json',pair); print(seed,pair['delta'],flush=True)
    report['mean']={k:float(np.mean([p[k]['bpb'] for p in report['seeds'].values()])) for k in ['main_only','mixed']}; report['mean_delta']=report['mean']['mixed']-report['mean']['main_only']; report['seconds']=time.monotonic()-start; write(out/'aggregate.json',report)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--out',required=True,type=Path); run(ap.parse_args().out)
