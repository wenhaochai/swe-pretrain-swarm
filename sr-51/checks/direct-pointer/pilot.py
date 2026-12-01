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
import importlib.util, itertools, math
from torch.overrides import TorchFunctionMode
source=src/'pointer.py'; assert sha(source.read_bytes())=='a26fb02fed6aa70f084c250ffc4d6fcd90caf6871c262e978b13752e4f6117fc'; spec=importlib.util.spec_from_file_location('trusted_pointer',source); P=importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
print('c6042bf; nested gate 145-160; DIGEST_01 §1 item 5. FIXED: gap >= .10; grid -2:.25:2, sum calibration NLL + 2*delta^2, ties nearest zero then lower. Evaluation bootstrap paired sessions 20000 seed 51176.')
print('source/script',sha(source.read_bytes()),sha(Path(__file__).read_bytes()),'cpu',os.sched_getaffinity(0))
seen={}; rr={}; textsets={}
def load(a,b,key):
    with gzip.open(data,'rb') as f: records=[json.loads(x) for x in itertools.islice(f,a-1,b)]
    seen[key]={r['id'] for r in records}; rr[key]={r['repo_key'] for r in records}; textsets[key]={sha(r['text'].encode()) for r in records}; assert len(records)==len(seen[key])==b-a+1
    for k in seen:
        if k!=key:
            assert not(seen[key]&seen[k] or textsets[key]&textsets[k]); print('repo intersection',key,k,sorted(rr[key]&rr[k]))
    return [r['text'] for r in records]
fit=load(1,12,'trunk'); V=1024
edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
class Docs:
    added_contents=[]
    def decode_body(self,unused,a,b):
        i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
V=1024; tok=T.fit_copy_tokenizer(None,offsets,Docs(),V,12,0,slice_toks=max(map(len,fit)),tc_frac=0.)
tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
ident=torch.arange(V)[:,None].expand(-1,3); rows=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values())
def encode(s):
    ids=np.array(tok.encode(s),dtype=np.int64); assert ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids and b''.join(tok.pb[i] for i in ids)==s.encode(); return ids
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
train=[torch.from_numpy(encode(s)) for s in fit]; ends=np.cumsum([0]+[len(t)-64 for t in train]); print('pieces sha',sha(b''.join(len(p).to_bytes(4,'big')+p for p in tok.pb)))
torch.manual_seed(17); net=Net(rows); opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False); tb=0
for ix in torch.randint(int(ends[-1]),(250,4),generator=torch.Generator().manual_seed(17)).numpy():
    w=[]
    for p in ix:
        j=np.searchsorted(ends,p,side='right')-1; a=p-ends[j]; w.append(train[j][a:a+65])
    w=torch.stack(w); opt.zero_grad(); F.cross_entropy(net(w[:,:-1]).flatten(0,1),w[:,1:].reshape(-1)).backward(); opt.step(); tb+=int(tok.pb_lens[w[:,1:].numpy()].sum())
print('trunk sampled tokens/bytes',64000,tb); net.eval().requires_grad_(False)
# States have the same 64-token reset as the trunk LM; pointer sees the full local window.
def states(ids):
    n=len(ids); x=F.pad(ids,(0,(-n)%64)).reshape(-1,64); h=L.embed(x,net.e.weight,net.r)+net.pos.weight; mid=net.blocks[0](h); final=net.norm(net.blocks[1](mid)); return final.reshape(-1,64)[:n],mid.reshape(-1,64)[:n]
def choose(ix,n): return ix[np.linspace(0,len(ix)-1,min(n,len(ix)),dtype=int)]
def samples(text):
    ids=encode(text); cat=tag.tag_session_slice(ids,0,len(ids)); args=np.flatnonzero(np.isin(cat,[6,7])); assert (args>0).all() and not np.isin(ids[args],list(tok.special_tokens.values())).any(); q=args-1
    for k in choose(np.unique(q//256),24):
        a=int(k)*256; pos=torch.from_numpy(choose(q[q//256==k],16)-a); x=torch.from_numpy(ids[a:min(a+256,len(ids)-1)]); y=torch.from_numpy(ids[a+pos.numpy()+1]); yield x,pos,y

def prep(x,pos):
    f,m=states(x); return net.o(f[pos]),head.prepare(x,f,m,eos_id=tok.eos_id)
torch.manual_seed(19); head=P.MultiScaleSessionPointer(64,*P.tables(tok,tag.canon_lut)); opt=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01,foreach=False)
windows=[z for text in load(13,24,'pointer') for z in samples(text)]; print('pointer fitting unique windows args bytes',len(windows),sum(len(y) for _,_,y in windows),sum(tok.pb_lens[y.numpy()].sum() for _,_,y in windows)); gen=torch.Generator().manual_seed(19)
for epoch in range(2):
    tot=0
    for i in torch.randperm(len(windows),generator=gen):
        x,p,y=windows[i]; lm,st=prep(x,p); nll,_=head(x,p,lm,st,y); opt.zero_grad(); nll.mean().backward(); torch.nn.utils.clip_grad_norm_(head.parameters(),1.); opt.step(); tot+=nll.detach().sum().item()
    print('pointer epoch/NLL',epoch,tot)
head.eval().requires_grad_(False)
# Observe first source softmax in the real forward; return it unchanged. Hook only the final mix logits.
class Observe(TorchFunctionMode):
    def __init__(self): self.w=None
    def __torch_function__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}));
        if self.w is None and func is torch.Tensor.softmax: self.w=out
        return out

def run(x,p,y,delta,full):
    lm,st=prep(x,p); obs=Observe(); rec={}
    def shift(mod,inp,out):
        w=obs.w; assert w.shape==(len(p),len(x)); votes=torch.zeros_like(lm).scatter_add_(1,st[4][0].expand(len(p),-1),w); gap=votes.amax(1)-w.amax(1); hi=(gap>=.10); rec.update(gap=gap,lm=out.softmax(1)[:,0]); return torch.cat((out[:,:1],out[:,1:]+delta*hi[:,None]),1)
    hook=head.mix.register_forward_hook(shift)
    try:
        with obs: v=head(x,p,lm,st,None if full else y)
    finally: hook.remove()
    return v,rec

def fingerprint(): return sha(b''.join(v.numpy().tobytes() for m in (net,head) for v in m.state_dict().values()))
fp=fingerprint(); print('frozen sha',fp)
grid=np.arange(-2,2.01,.25); maxima=np.zeros(3)
@torch.inference_mode()
def score(text,cal,d):
    costs=np.zeros(len(grid)); totals=np.zeros(12); norm=math.log(2)
    for j,(x,p,y) in enumerate(samples(text)):
        lm,st=prep(x,p); native,base=head(x,p,lm,st,y); (orig,_),r=run(x,p,y,0.,False); assert torch.equal(native,orig); hi=r['gap']>=.10; lens=tok.pb_lens[y.numpy()]; g=r['lm'].double(); prob=orig.double().neg().exp(); lmp=base.double().neg().exp()
        # For high bin, reweight unnormalized copy contribution by exp(d); low is identical.
        def extra(d):
            mult=torch.where(hi,math.exp(d),1.).double(); return -(prob+(mult-1)*(prob-g*lmp)).log()+(g+(1-g)*mult).log()
        if cal: costs+=np.array([extra(v).sum().item() for v in grid]); dcheck=1.
        else: dcheck=d
        (adj,_),s=run(x,p,y,dcheck,False); assert torch.equal(orig[~hi],adj[~hi]); assert (adj-extra(dcheck)).abs().max()<2e-5
        for dd,nll in [(0.,orig),(dcheck,adj)]:
            full,_=run(x,p,y,dd,True); errors=[(full.exp().sum(1)-1).abs().max().item(),(full[torch.arange(len(y)),y]+nll).abs().max().item()]; maxima[:2]=np.maximum(maxima[:2],errors); assert max(errors)<2e-5
            if j==0:
                k=int(p[len(p)//2]); cut=x[:k+1]; cp=torch.tensor([k]); sub,ss=run(cut,cp,y[len(p)//2:len(p)//2+1],dd,True); idx=len(p)//2; err=(sub[0]-full[idx]).abs().max().item(); maxima[2]=max(maxima[2],err); assert err<3e-5 and (ss['gap'][0]-r['gap'][idx]).abs()<1e-6 and ((ss['gap'][0]>=.10)==hi[idx])
        totals+=[len(y),lens.sum(),int(hi.sum()),lens[hi.numpy()].sum(),base.double().sum(),orig.double().sum(),adj.double().sum(),orig[hi].double().sum(),adj[hi].double().sum(),(1-g[hi]).sum(),torch.sigmoid(torch.logit(1-g[hi])+dcheck).sum(),1]
    return costs,totals
cal=np.zeros(len(grid)); caltot=np.zeros(12)
for text in load(25,32,'cal'):
    c,b=score(text,True,0); cal+=c; caltot+=b
k=min(range(len(grid)),key=lambda k:(cal[k]+2*grid[k]**2,abs(grid[k]),grid[k])); d=grid[k]; print('cal counts bytes hi hiBytes',caltot[:4], 'grid NLL',cal,'selected',d,flush=True)
assert fp==fingerprint(); vals=[]
for i,text in enumerate(load(161,176,'eval'),161):
    _,v=score(text,False,d); print('eval',i,v.tolist()); vals.append(v)
v=np.array(vals); sums=v.sum(0); print('summed args bytes hi hiBytes LM/pointer/shiftNLL high:pointer/shift copy-mass-sums:baseline/shift windows',sums.tolist()); print('BPB',sums[4:7]/(sums[1]*math.log(2))); diff=v[:,6]-v[:,5]; j=np.random.default_rng(51176).integers(16,size=(20000,16)); print('delta and session bootstrap 95%',diff.sum()/sums[1]/math.log(2),np.quantile(diff[j].sum(1)/v[:,1][j].sum(1)/math.log(2),[.025,.975]),'W/T/L',sum(diff<0),sum(diff==0),sum(diff>0)); print('max norm/target NLL/prefix logprob errors',maxima); assert fp==fingerprint()
