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
src, data = map(Path, sys.argv[1:])
def sha(b): return hashlib.sha256(b).hexdigest()
assert sha(data.read_bytes())=='292efbe5456de2153f0967598311d60bb989f2a82c8bc10ee73f4c9c23bb910b'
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
    fit=[json.loads(next(stream))['text'] for _ in range(12)]
    edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
    class Docs:
        added_contents=[]
        def decode_body(self,unused,a,b):
            i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
    tok=T.fit_copy_tokenizer(None,offsets,Docs(),1024,12,0,slice_toks=int(max(map(len,fit))),tc_frac=0.0)
    # Holdout not supplied to any fit call; text is accessed only after BPE fit.
    hold=[json.loads(record)['text'] for record in stream]; assert len(hold)==4
V=tok.vocab_size; assert V==1024
print('piece-table sha256',sha(b''.join(len(b).to_bytes(4,'big')+b for b in tok.pb)))
tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
row=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values()); identity=torch.arange(V)
minus=row.clone(); minus[:,2]=identity
arms={'exact':identity[:,None].expand(-1,3),'full':row,'minus':minus}
def windows(s):
    ids=np.array(tok.encode(s),dtype=np.int64); assert b''.join(tok.pb[i] for i in ids)==s.encode() and ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids
    return ids,torch.from_numpy(ids).unfold(0,5,1)
train=torch.cat([windows(s)[1] for s in fit]); held=[]
for s in hold:
    ids,w=windows(s); c=tag.tag_session_slice(ids,0,len(ids)); idx=np.flatnonzero((c==6)|(c==7)); assert idx.min()>=4
    assert not np.isin(ids[idx],list(tok.special_tokens.values())).any()
    held.append((w[torch.from_numpy(idx-4)],int(tok.pb_lens[ids[idx]].sum())))
print('train_targets',len(train),'held (targets,bytes)',[(len(w),b) for w,b in held],flush=True)
class Net(nn.Module):
    def __init__(self,r):
        super().__init__(); self.r=r; self.e=nn.Embedding(V,64); self.h=nn.Linear(256,128); self.o=nn.Linear(128,V)
    def forward(self,x): return self.o(F.gelu(self.h(L.embed(x,self.e.weight,self.r).flatten(1))))
for seed in (17,29):
    ix=torch.randint(len(train),(1200,128),generator=torch.Generator().manual_seed(seed)); print('batches',seed,sha(ix.numpy().tobytes()))
    for arm,r in arms.items():
        torch.manual_seed(seed); net=Net(r); opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
        for i in ix:
            w=train[i]; opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:4]),w[:,4]).backward(); opt.step()
        net.eval(); sums=[]
        with torch.inference_mode():
            for w,b in held:
                sums.append(sum(F.cross_entropy(net(v[:,:4]),v[:,4],reduction='none').double().sum().item() for v in w.split(256)))
        print('NLL',seed,arm,sums,'total',sum(sums),'elapsed',time.monotonic()-start,flush=True)
