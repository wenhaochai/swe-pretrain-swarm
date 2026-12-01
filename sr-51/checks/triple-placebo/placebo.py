"""Independent CPU-only input-row ablation. No data or model files written."""
import ast, base64, collections, gzip, hashlib, json, os, re, sys, time
from pathlib import Path
from types import SimpleNamespace
from importlib.metadata import version
start=time.monotonic()
assert sys.flags.isolated and len(os.sched_getaffinity(0))==1
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
import signal
signal.alarm(480)
assert not sys.flags.optimize and os.getcwd()=='/' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
src, data, original, prior_log = map(Path, sys.argv[1:])
assert data.resolve()==Path('/data/train/sessions.jsonl.gz')
prior=prior_log.read_text()
print('Preregistered reference c6042bf; eval=train sessions 17-32 (one-based)',flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
assert sha(original.read_bytes())=='292efbe5456de2153f0967598311d60bb989f2a82c8bc10ee73f4c9c23bb910b'
def defs(name, digest, names, env):
    p=src/name; b=p.read_bytes(); assert sha(b)==digest
    tr=ast.parse(b,str(p)); names=names.split(); selected={}
    for n in tr.body:
        k=getattr(n,'name',None)
        if isinstance(n,ast.Assign): k=getattr(n.targets[0],'id',None)
        if k in names: selected[k]=n
    tr.body=list(selected.values()); assert set(selected)==set(names)
    exec(compile(tr,str(p),'exec'),env); return SimpleNamespace(**{k:env[k] for k in names})
M=defs('model.py','b1f03151dc360f0b7433e81de9d55427864c4a38c8fbde6709d15f6791bc0f43','ISO_HOMO_COPY_BPE_PAT CopyTikTok _RE_GUTTER_BYTES rfc8259_escape_bytes build_transducer_conjugate_tables',dict(re=re,base64=base64,json=json,np=np))
T=defs('train.py','1d53b6df42d5d3869abb0c41b8ab5fa6a9301862b192478b610153ab05690832','CANONICAL_SPECIALS _bytes_to_unicode _RE_REPO_PATH_STR _hash64_nonzero _extract_repo_hash_str SourceDecoder fit_copy_tokenizer ARGS_B THINK_B TOOL_B ToolArgsTokenTagger',dict(re=re,collections=collections,hashlib=hashlib,json=json,np=np,M=M))
L=defs('lexical.py','fc98cc6dd2ea5a5d61d689f743d809c06b484d354d7ef0b15e44793a8abff837','surface_rows embed',dict(torch=torch,np=np,re=re,F=F))
print('versions',sys.version.split()[0],{k:version(k) for k in ['torch','numpy','tiktoken','tokenizers']},flush=True)
# The input is text, not source token IDs. Hand the production fit function
# complete records (never sub-slices) via a minimal decoder adapter.
with gzip.open(data,'rb') as stream:
    fit_records=[json.loads(next(stream)) for _ in range(12)]
    fit=[r['text'] for r in fit_records]
    with gzip.open(original,'rb') as ref:
        assert all(json.loads(next(ref))['text']==s for s in fit)
    print('all 12 fit texts identical; length-prefixed UTF-8 SHA256',sha(b''.join(len(b).to_bytes(8,'big')+b for b in (s.encode() for s in fit))))
    edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
    class Docs:
        added_contents=[]
        def decode_body(self,unused,a,b):
            i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
    tok=T.fit_copy_tokenizer(None,offsets,Docs(),1024,12,0,slice_toks=int(max(map(len,fit))),tc_frac=0.0)
    # Holdout not supplied to any fit call; text is accessed only after BPE fit.
    for _ in range(4): next(stream)
    hold_records=[json.loads(next(stream)) for _ in range(16)]
    hold=[r['text'] for r in hold_records]
    for key in ['id','repo_key']:
        a,b=({r[key] for r in rec} for rec in (fit_records,hold_records))
        assert all(a) and all(b); print('metadata',key,'fit/eval distinct',len(a),len(b),'intersection',sorted(a&b))
V=tok.vocab_size; assert V==1024
print('piece-table sha256',sha(b''.join(len(b).to_bytes(4,'big')+b for b in tok.pb)))
assert sha(b''.join(len(b).to_bytes(4,'big')+b for b in tok.pb))==re.search(r'piece-table sha256 (\w+)',prior)[1]
tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
row=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values()); identity=torch.arange(V)
# Freeze all controls from fit documents alone, before constructing held windows.
seeds=(51001,51002); print('permutation seeds',seeds,'bins floor(4*log2(count)), zero separate')
cnt=np.bincount(np.concatenate([tok.encode(s) for s in fit]),minlength=V)
special=set(tok.special_tokens.values()); eligible=np.array([bool(piece) and i not in special for i,piece in enumerate(tok.pb)])
bins=np.full(V,-1); nz=cnt>0; bins[nz]=np.floor(4*np.log2(cnt[nz])).astype(int)
base=row.numpy(); arms={'full':row}
for ps in seeds:
    gen=np.random.default_rng(ps); donor=np.arange(V)
    for k in np.unique(bins[eligible]):
        g=np.flatnonzero(eligible & (bins==k)); donor[g]=gen.permutation(g)
    assert sorted(donor)==list(range(V)) and np.array_equal(bins,bins[donor])
    p=base[donor]; assert np.array_equal(p[~eligible],base[~eligible])
    assert collections.Counter(map(tuple,p))==collections.Counter(map(tuple,base))
    # Triple labels can change even for IDs that have no sharing partners.
    # Count changed partner sets separately: differing sizes or intersection smaller than group.
    peers=np.zeros(V,dtype=bool); tv=[]
    for j in range(3):
        u,v=base[:,j],p[:,j]; sizes=np.bincount(u,minlength=V); assert np.array_equal(sizes,np.bincount(v,minlength=V))
        inter=collections.Counter(zip(u,v)); common=np.array([inter[a,b] for a,b in zip(u,v)])
        peers|=(common!=sizes[u])|(common!=sizes[v]); masses=lambda a:np.bincount(a,weights=cnt,minlength=V)
        tv.append(float(np.abs(masses(u)-masses(v)).sum()/(2*cnt.sum())))
    changed=np.any(p!=base,axis=1)
    print('placebo',ps,'eligible',int(eligible.sum()),'changed triples',int(changed.sum()),'changed peer sets',int(peers.sum()),'usage TV by channel',tv,flush=True)
    arms[str(ps)]=torch.from_numpy(p)
def windows(s):
    ids=np.array(tok.encode(s),dtype=np.int64); assert b''.join(tok.pb[i] for i in ids)==s.encode() and ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids
    return ids,torch.from_numpy(ids).unfold(0,5,1)
train=torch.cat([windows(s)[1] for s in fit]); held=[]
for s in hold:
    ids,w=windows(s); c=tag.tag_session_slice(ids,0,len(ids)); idx=np.flatnonzero((c==6)|(c==7)); assert (idx>=4).all()
    assert not np.isin(ids[idx],list(tok.special_tokens.values())).any()
    held.append((w[torch.from_numpy(idx-4)],int(tok.pb_lens[ids[idx]].sum())))
print('train_targets',len(train),'held (targets,bytes)',[(len(w),b) for w,b in held],flush=True)
class Net(nn.Module):
    def __init__(self,r):
        super().__init__(); self.r=r; self.e=nn.Embedding(V,64); self.h=nn.Linear(256,128); self.o=nn.Linear(128,V)
    def forward(self,x): return self.o(F.gelu(self.h(L.embed(x,self.e.weight,self.r).flatten(1))))
assert len(train)==int(re.search(r'train_targets (\d+)',prior)[1])
res={}
for seed in (17,29):
    ix=torch.randint(len(train),(1200,128),generator=torch.Generator().manual_seed(seed)); print('batches',seed,sha(ix.numpy().tobytes()))
    assert sha(ix.numpy().tobytes())==re.search(fr'batches {seed} (\w+)',prior)[1]
    for arm,r in arms.items():
        torch.manual_seed(seed); net=Net(r); opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
        for i in ix:
            w=train[i]; opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:4]),w[:,4]).backward(); opt.step()
        net.eval(); sums=[]
        with torch.inference_mode():
            for w,b in held:
                sums.append(sum(F.cross_entropy(net(v[:,:4]),v[:,4],reduction='none').double().sum().item() for v in w.split(256)))
        print('NLL',seed,arm,sums,'total',sum(sums),'elapsed',time.monotonic()-start,flush=True)
        if arm=='full':
            ref=re.search(fr'NLL {seed} full (\[[^\]]*\]) total ([\d.]+)',prior)
            assert sums==ast.literal_eval(ref[1]) and sum(sums)==float(ref[2]); print('exact prior full NLL match',seed,flush=True)
        res[seed,arm]=np.array(sums)
# Resample sessions jointly across arms and fixed seeds. Recompute the pooled
# ratio in each replicate, rather than giving small and large sessions equal weight.
n=np.array([len(w) for w,_ in held]); b=np.array([b for _,b in held]); rng=np.random.default_rng(51032)
j=rng.integers(len(n),size=(20000,len(n)))
for arm in arms:
    x=np.mean([res[s,arm] for s in (17,29)],axis=0)
    print('pooled',arm,'total NLL mean over seeds',x.sum(),'nats/target',x.sum()/n.sum(),'bits/byte',x.sum()/b.sum()/np.log(2))
d=np.mean([res[s,'full']-res[s,str(ps)] for s in (17,29) for ps in seeds],axis=0)
den=b*np.log(2); print('contrast full minus mean placebo bits/byte',d.sum()/den.sum(),'CI',np.quantile(d[j].sum(1)/den[j].sum(1),[.025,.975]).tolist(),'wins',int((d<0).sum()))
print('targets',n.sum(),'bytes',b.sum(),'elapsed',time.monotonic()-start)
