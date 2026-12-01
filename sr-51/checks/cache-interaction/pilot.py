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
print("DIGEST_01 §1; #c6042bf. Locked: fit 1-12, calibration 13-16, evaluation 113-128; seeds 17,29. Longest 1-5 suffix with prior follower; counts per occurrence, session reset. Grid lambda=0:.05:.95 min calibration arg NLL, low tie. Paired session bootstrap n=20000 seed=51128.")
print('runtime',os.sched_getaffinity(0),torch.get_num_threads(),torch.get_num_interop_threads(), 'script',sha(Path(__file__).read_bytes()))
class Cache:
    def __init__(self): self.table={}; self.tail=()
    def predict(self):
        for j in range(len(self.tail)):
            c=self.table.get(self.tail[j:])
            if c is not None: return len(self.tail)-j,c
        return 0,None
    def update(self,y):
        for j in range(len(self.tail)):
            k=self.tail[j:]; c=self.table.get(k)
            if c is None: self.table[k]=y  # singleton occurrence
            elif isinstance(c,int): self.table[k]=[2,{c:2} if c==y else {c:1,y:1}]
            else: c[0]+=1; c[1][y]=c[1].get(y,0)+1
        self.tail=(*self.tail[-4:],y)
def snap(c):
    if c is None: return {}
    return {c:1} if isinstance(c,int) else dict(c[1])
def traces(seq):
    h=Cache(); out=[]
    for y in seq:
        k,c=h.predict(); out.append((k,snap(c))); h.update(y)
    return out
seq=[8,1,2,9,1,2,7,1,3,5,1,42]; assert traces(seq)[-1]==(1,{2:2,3:1}); assert traces(seq)[:3]==[(0,{})]*3
for t in range(len(seq)):
    assert traces(seq)[:t+1]==traces(seq[:t]+[99,91,93])[:t+1]
seq=[6,1,2,3,4,5,8,7,1,2,3,4,5,9,6,1,2,3,4,5,0]; assert traces(seq)[-1]==(5,{8:1,9:1})
for t,(k,c) in enumerate(traces(seq)):
    for n in range(min(5,t),0,-1):
        counts=collections.Counter(seq[i] for i in range(n,t) if seq[i-n:i]==seq[t-n:t]);
        if counts: assert (n,counts)==(k,c); break
    else: assert (k,c)==(0,{})
print('synthetic cache prefix-invariance, counts, max length, brute-force oracle passed')
with gzip.open(data,'rb') as f:
    fit_records=[json.loads(next(f)) for _ in range(12)]; fit=[r['text'] for r in fit_records]
    edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
    class Docs:
        added_contents=[]
        def decode_body(self,unused,a,b):
            i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
    V=1024; tok=T.fit_copy_tokenizer(None,offsets,Docs(),V,12,0,slice_toks=max(map(len,fit)),tc_frac=0.)
    cal=[json.loads(next(f)) for _ in range(4)]
    for _ in range(96): next(f)
    hold=[json.loads(next(f)) for _ in range(16)]
for key in ('id','repo_key'):
    a,b,c=({r[key] for r in rs} for rs in (fit_records,cal,hold)); print('overlap',key,'unique fit/cal/eval',len(a),len(b),len(c),'fit-cal,fit-eval,cal-eval',sorted(a&b),sorted(a&c),sorted(b&c)); assert all(a|b|c)
    if key=='id': assert not (a&b or a&c or b&c)
assert tok.vocab_size==V
print('pieces sha256',sha(b''.join(len(p).to_bytes(4,'big')+p for p in tok.pb)))
tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
ident=torch.arange(V)[:,None].expand(-1,3); rows=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values())
def encode(s):
    ids=np.array(tok.encode(s),dtype=np.int64); assert ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids and b''.join(tok.pb[i] for i in ids)==s.encode(); return ids
train=[torch.from_numpy(encode(s)) for s in fit]; ends=np.cumsum([0]+[len(t)-64 for t in train]); print('fit tokens/bytes',sum(map(len,train)),sum(len(s.encode()) for s in fit))
held=[]; bs=[]
for i,r in zip([*range(13,17),*range(113,129)],cal+hold):
    z=encode(r['text']); cat=tag.tag_session_slice(z,0,len(z)); arg=(cat==6)|(cat==7); assert not arg[0] and not np.isin(z[arg],list(tok.special_tokens.values())).any(); n=len(z)-1; pad=(-n)%64
    x,y,m=[torch.from_numpy(np.pad(a,(0,pad))).reshape(-1,64) for a in (z[:-1],z[1:],arg[1:])]; keep=m.any(1); x,y,m=x[keep],y[keep],m[keep]; assert np.array_equal(y[m].numpy(),z[arg]);
    h=Cache(); q=[]
    for target,score in zip(z.tolist(),arg):
        k,c=h.predict()
        if score: q.append(-1. if k==0 else (float(target==c) if isinstance(c,int) else c[1].get(target,0)/c[0]))
        h.update(target)
    del h
    q=np.array(q); ok=q>=0; lens=tok.pb_lens[z[arg]]; b=[lens.sum(),lens[ok].sum(),lens[~ok].sum()]; bs.append(b); held.append((x,y,m,q)); print('session/all,matched,fallback bytes/targets',i,b,[len(q),ok.sum(),(~ok).sum()])
bs=np.array(bs); grid=np.arange(20)/20.
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.a=nn.LayerNorm(64); self.qkv=nn.Linear(64,192); self.out=nn.Linear(64,64); self.b=nn.LayerNorm(64); self.ff=nn.Sequential(nn.Linear(64,256),nn.GELU(),nn.Linear(256,64))
    def forward(self,x):
        B,N,D=x.shape; q,k,v=self.qkv(self.a(x)).reshape(B,N,3,4,16).permute(2,0,3,1,4).unbind(0); z=F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.); x=x+self.out(z.transpose(1,2).reshape(B,N,D)); return x+self.ff(self.b(x))
class Net(nn.Module):
    def __init__(self,r):
        super().__init__(); self.r=r; self.e=nn.Embedding(V,64); self.pos=nn.Embedding(64,64); self.blocks=nn.Sequential(Block(),Block()); self.norm=nn.LayerNorm(64); self.o=nn.Linear(64,V)
    def forward(self,x):
        h=L.embed(x,self.e.weight,self.r)+self.pos.weight[:x.shape[1]]; return self.o(self.norm(self.blocks(h)))
res={}; seeds=(17,29)
for s in seeds:
    ix=torch.randint(int(ends[-1]),(250,4),generator=torch.Generator().manual_seed(s)).numpy(); batches=[]
    for ix4 in ix:
        w=[]
        for p in ix4:
            j=np.searchsorted(ends,p,side='right')-1; a=p-ends[j]; w.append(train[j][a:a+65])
        batches.append(torch.stack(w))
    print('seed, batch hash, target bytes',s,sha(torch.stack(batches).numpy().tobytes()),sum(int(tok.pb_lens[w[:,1:].numpy()].sum()) for w in batches))
    for arm,r in [('exact',ident),('full',rows)]:
        torch.manual_seed(s); net=Net(r); digest=sha(b''.join(p.detach().numpy().tobytes() for p in net.parameters())); print('init',s,arm,digest,'params',sum(p.numel() for p in net.parameters()))
        if arm=='exact': ref=digest
        else: assert ref==digest
        with torch.no_grad():
            u=batches[0][:,:64]; v=u.clone(); v[:,32:]=(v[:,32:]+1)%V; assert torch.equal(net(u)[:,:32],net(v)[:,:32])
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
        for w in batches:
            opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:64]).flatten(0,1),w[:,1:].reshape(-1)).backward(); opt.step()
        net.eval(); cal_loss=np.zeros(len(grid)); sums=[]
        with torch.inference_mode():
            for i,(x,y,m,q) in enumerate(held):
                if i==4:
                    lam=grid[cal_loss.argmin()]; print('calibration',s,arm,'lambda',lam,'grid BPB',cal_loss/(bs[:4,0].sum()*np.log(2)))
                trunk=[]
                for xx,yy,mm in zip(x.split(16),y.split(16),m.split(16)):
                    trunk.extend(F.cross_entropy(net(xx)[mm],yy[mm],reduction='none').double().numpy())
                nll=np.array(trunk); ok=q>=0; p=np.exp(-nll[ok]); assert len(nll)==len(q)
                def loss(l):
                    available=-np.log((1-l)*p+l*q[ok]).sum(); fallback=nll[~ok].sum(); return [available+fallback,available,fallback]
                if i<4: cal_loss += [loss(l)[0] for l in grid]
                else: sums.append([loss(0),loss(lam)])
        res[s,arm]=np.array(sums); print('session NLLs before/after by all/matched/fallback',s,arm,sums)
bs=bs[4:]; j=np.random.default_rng(51128).integers(16,size=(20000,16))
for se in ([17],[29],seeds):
    e,f=(np.mean([res[s,a] for s in se],axis=0) for a in ('exact','full')); d=f-e
    def report(label,delta,b):
        v=delta[j].sum(1)/(b[j].sum(1)*np.log(2)); print(se,label,'delta CI wins',delta.sum()/(b.sum()*np.log(2)),np.quantile(v,[.025,.975]),int((delta<0).sum()))
    for col,row in enumerate(['all','matched','fallback']):
        b=bs[:,col]; print(se,row,'exact/full BPB [trunk,mix]',*(a[:,:,col].sum(0)/(b.sum()*np.log(2)) for a in (e,f)))
        for k,name in enumerate(['trunk','mix']): report(row+' '+name,d[:,k,col],b)
        report(row+' interaction(mix-trunk)',d[:,1,col]-d[:,0,col],b)
print('complete elapsed',time.monotonic()-start)
