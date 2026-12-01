"""CPU input-row release experiment; no model, tokenizer or corpus is saved."""
import ast, base64, collections, gzip, hashlib, json, os, re, sys, time
import copy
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
print('Preregistered reference c6042bf; 900 shared + 300 private vs 1200 shared, embedding reset at 900; no-reset reference; 20000 paired session replicates RNG 51064; eval=train sessions 49-64 (one-based)',flush=True)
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
    def metadata(r): return (r['id'],r['repo_key'],sha(r['text'].encode()))
    earlier=[metadata(r) for r in fit_records]+[metadata(json.loads(next(stream))) for _ in range(36)]
    hold_records=[json.loads(next(stream)) for _ in range(16)]
    hold=[r['text'] for r in hold_records]
    for k,key in enumerate(['id','repo_key','text hash']):
        a,b,c=({x[k] for x in seq} for seq in (earlier[:12],earlier,list(map(metadata,hold_records))))
        assert all(a) and all(b) and all(c)
        print('metadata',key,'distinct fit/prior48/eval',len(a),len(b),len(c),'overlap fit/eval',len(a&c),'prior48/eval',len(b&c))
        if k!=1: assert len(c)==16 and not b&c
V=tok.vocab_size; assert V==1024
print('piece-table sha256',sha(b''.join(len(b).to_bytes(4,'big')+b for b in tok.pb)))
assert sha(b''.join(len(b).to_bytes(4,'big')+b for b in tok.pb))==re.search(r'piece-table sha256 (\w+)',prior)[1]
tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
row=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values()); identity=torch.arange(V)
def windows(s):
    ids=np.array(tok.encode(s),dtype=np.int64); assert b''.join(tok.pb[i] for i in ids)==s.encode() and ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids
    return ids,torch.from_numpy(ids).unfold(0,5,1)
train=torch.cat([windows(s)[1] for s in fit]); held=[]
for s in hold:
    ids,w=windows(s); c=tag.tag_session_slice(ids,0,len(ids)); idx=np.flatnonzero((c==6)|(c==7)); assert (idx>=4).all()
    assert not np.isin(ids[idx],list(tok.special_tokens.values())).any()
    held.append((w[torch.from_numpy(idx-4)],int(tok.pb_lens[ids[idx]].sum())))
print('train_targets',len(train),'held (targets,bytes)',[(len(w),b) for w,b in held],flush=True)
print('exact byte roundtrip passed 12 fit, 16 fresh eval')
print('eval text fingerprint',sha(b''.join(bytes.fromhex(metadata(r)[2]) for r in hold_records)))
class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.shared=True; self.e=nn.Embedding(V,64); self.h=nn.Linear(256,128); self.o=nn.Linear(128,V)
    def forward(self,x):
        emb=L.embed(x,self.e.weight,row) if self.shared else self.e(x)
        return self.o(F.gelu(self.h(emb.flatten(1))))
def updates(net,opt,indices):
    for i in indices:
        w=train[i]; opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:4]),w[:,4]).backward(); opt.step()
assert len(train)==int(re.search(r'train_targets (\d+)',prior)[1]); res={}
arms=('release','keep_reset','keep_uninterrupted')
for seed in (17,29):
    ix=torch.randint(len(train),(1200,128),generator=torch.Generator().manual_seed(seed)); print('batches',seed,sha(ix.numpy().tobytes()))
    assert sha(ix.numpy().tobytes())==re.search(fr'batches {seed} (\w+)',prior)[1]
    torch.manual_seed(seed); base=Net(); opt0=torch.optim.AdamW(base.parameters(),lr=.002,weight_decay=.01,foreach=False)
    updates(base,opt0,ix[:900]); assert all(v['step'].item()==900 for v in opt0.state.values())
    for arm in arms:
        if arm=='keep_uninterrupted': net,opt=base,opt0
        else:
            net,opt=copy.deepcopy((base,opt0)); assert all(p is q for p,q in zip(net.parameters(),opt.param_groups[0]['params'],strict=True))
            old=opt.state.pop(net.e.weight); assert set(old)=={'step','exp_avg','exp_avg_sq'}
            for p,q in zip(base.parameters(),net.parameters(),strict=True):
                assert torch.equal(p,q) and p.data_ptr()!=q.data_ptr()
                if q is not net.e.weight:
                    assert all(torch.equal(opt.state[q][k],v) and opt.state[q][k].data_ptr()!=v.data_ptr() for k,v in opt0.state[p].items())
            with torch.no_grad():
                if arm=='release':
                    net.e.weight.copy_(L.embed(identity,net.e.weight,row)); net.shared=False
                    assert torch.equal(net.e(identity),L.embed(identity,base.e.weight,row))
                probe=torch.cat([identity.roll(k)[:,None] for k in range(4)],1)
                probe=torch.cat((probe,train[ix[900],:4])); a=net(probe); b=base(probe); assert torch.equal(a,b)
                print('switch',seed,arm,'probe contexts',len(probe),'logit max abs diff',(a-b).abs().max().item(),'embedding state absent',net.e.weight not in opt.state)
        updates(net,opt,ix[900:]); print('end AdamW steps',seed,arm,[opt.state[p]['step'].item() for p in net.parameters()])
        net.eval(); sums=[]
        with torch.inference_mode():
            for w,b in held:
                sums.append(sum(F.cross_entropy(net(v[:,:4]),v[:,4],reduction='none').double().sum().item() for v in w.split(256)))
        print('NLL',seed,arm,sums,'elapsed',time.monotonic()-start); res[seed,arm]=np.array(sums)
n=np.array([len(w) for w,_ in held]); b=np.array([b for _,b in held]); j=np.random.default_rng(51064).integers(len(n),size=(20000,len(n)))
print('targets',n.sum(),'bytes',b.sum()); means={a:(res[17,a]+res[29,a])/2 for a in arms}
for a in arms:
    print('pooled',a,'nats/target',means[a].sum()/n.sum(),'bits/byte',means[a].sum()/b.sum()/np.log(2),'bpb by seed',[res[s,a].sum()/b.sum()/np.log(2) for s in (17,29)])
for a,h in [(arms[0],arms[1]),(arms[1],arms[2]),(arms[0],arms[2])]:
    d=means[a]-means[h]; sm=d[j].sum(1)
    for label,den in [('nats/target',n),('bits/byte',b*np.log(2))]:
        print('contrast',a,'-',h,label,d.sum()/den.sum(),'CI',np.quantile(sm/den[j].sum(1),[.025,.975]).tolist(),'wins',int((d<0).sum()))
print('elapsed',time.monotonic()-start)
