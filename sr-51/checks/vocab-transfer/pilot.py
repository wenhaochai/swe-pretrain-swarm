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
src,data=map(Path,sys.argv[1:]); assert data.resolve()==Path('/data/train/sessions.jsonl.gz')
print('Predeclared: fit/train=1:12; hold=81:96 inclusive; full minus exact by vocab; 1200 steps, seeds 17,29; paired session bootstrap 20000 reps seed 51096, fixed seeds; no partial contrasts.')
def sha(b): return hashlib.sha256(b).hexdigest()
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
with gzip.open(data,'rb') as f:
    fit_records=[json.loads(next(f)) for _ in range(12)]; fit=[r['text'] for r in fit_records]
    edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
    class Docs:
        added_contents=[]
        def decode_body(self,unused,a,b):
            i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
    toks={v:T.fit_copy_tokenizer(None,offsets,Docs(),v,12,0,slice_toks=max(map(len,fit)),tc_frac=0.0) for v in (1024,4096)}
    for _ in range(68): next(f)
    hold_records=[json.loads(next(f)) for _ in range(16)]
for k in ('repo_key','id'):
    a,b=({r[k] for r in rs} for rs in (fit_records,hold_records)); assert all(a) and all(b); print('overlap',k,len(a),len(b),sorted(a&b))
for V,tok in toks.items():
    assert tok.vocab_size==V
    tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
    row=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values()); identity=torch.arange(V)
    arms={'exact':identity[:,None].expand(-1,3),'full':row}
    print('V',V,'piece hash',sha(b''.join(len(b).to_bytes(4,'big')+b for b in tok.pb)))
    def windows(s):
        ids=np.array(tok.encode(s),dtype=np.int64); assert b''.join(tok.pb[i] for i in ids)==s.encode() and ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids
        return ids,torch.from_numpy(ids).unfold(0,5,1)
    fit_ws=[windows(s)[1] for s in fit]; train=torch.cat(fit_ws); held=[]
    print('fit_tokens',sum(len(w)+4 for w in fit_ws),'fit_utf8_bytes',sum(len(s.encode()) for s in fit),'fit_targets',len(train),'eligible_target_bytes',int(tok.pb_lens[train[:,4].numpy()].sum()))
    for rec in hold_records:
        ids,w=windows(rec['text']); c=tag.tag_session_slice(ids,0,len(ids)); idx=np.flatnonzero((c==6)|(c==7)); assert (idx>=4).all() and not np.isin(ids[idx],list(tok.special_tokens.values())).any()
        held.append((w[torch.from_numpy(idx-4)],int(tok.pb_lens[ids[idx]].sum())))
    print('held targets/bytes',[(len(w),b) for w,b in held]); b=np.array([b for _,b in held]); print('hold totals',sum(len(w) for w,_ in held),b.sum())
    class Net(nn.Module):
        def __init__(self,r):
            super().__init__(); self.r=r; self.e=nn.Embedding(V,64); self.h=nn.Linear(256,128); self.o=nn.Linear(128,V)
        def forward(self,x): return self.o(F.gelu(self.h(L.embed(x,self.e.weight,self.r).flatten(1))))
    res={}
    for seed in (17,29):
        ix=torch.randint(len(train),(1200,128),generator=torch.Generator().manual_seed(seed)); batch=train[ix]; print('seed',seed,'batch hash',sha(ix.numpy().tobytes()),'sampled target tokens/bytes',ix.numel(),int(tok.pb_lens[batch[:,:,4].numpy()].sum()),'sampled context+target bytes',int(tok.pb_lens[batch.numpy()].sum()))
        for arm,r in arms.items():
            torch.manual_seed(seed); net=Net(r); digest=sha(b''.join(p.detach().numpy().tobytes() for p in net.parameters())); print('init',arm,digest)
            if arm=='exact': ref=digest
            else: assert ref==digest
            opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False); t=time.monotonic()
            for w in batch:
                opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:4]),w[:,4]).backward(); opt.step()
            print('train_seconds',V,seed,arm,time.monotonic()-t)
            net.eval()
            with torch.inference_mode():
                sums=np.array([sum(F.cross_entropy(net(v[:,:4]),v[:,4],reduction='none').double().sum().item() for v in w.split(256)) for w,_ in held])
            print('nll',V,seed,arm,sums.tolist()); res[seed,arm]=sums
    j=np.random.default_rng(51096).integers(len(b),size=(20000,len(b)))
    def bpb(x): return x.sum()/b.sum()/np.log(2)
    exact,full=[np.mean([res[s,a] for s in (17,29)],axis=0) for a in arms]; d=full-exact
    print('result V exact full delta CI wins seed_deltas',V,bpb(exact),bpb(full),bpb(d),np.quantile(d[j].sum(1)/b[j].sum(1)/np.log(2),[.025,.975]).tolist(),int((d<0).sum()),[bpb(res[s,'full']-res[s,'exact']) for s in (17,29)])
print('complete elapsed',time.monotonic()-start)
