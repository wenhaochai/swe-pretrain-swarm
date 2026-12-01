"""Single CPU comparison of global and binned copy interpolation."""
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
print("DIGEST_01 section 1 item 5; sr-51 cache interaction. Fit 1-12; calibrate 13-16; test 145-160. Fixed grid 0:.05:.95. Bin objective = summed bin NLL + 128 * pooled mean matched NLL. Low tie. Resample 16 sessions 20000 times seed 51144.")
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
def bucket(k,c):
    if not k: return -1
    high=isinstance(c,int) or 5*max(c[1].values())>=4*c[0]
    return (min(k,3)-1)*3+(0 if isinstance(c,int) else 1+int(high))
def bintrace(seq):
    h=Cache(); out=[]
    for y in seq:
        out.append(bucket(*h.predict())); h.update(y)
    return out
for t in range(len(seq)): assert bintrace(seq)[:t+1]==bintrace(seq[:t]+[76,54])[:t+1]
assert bucket(1,[5,{9:4,6:1}])==2 and bucket(2,[4,{9:3,6:1}])==4 and bucket(5,4)==6
with gzip.open(data,'rb') as f:
    fit_records=[json.loads(next(f)) for _ in range(12)]; fit=[r['text'] for r in fit_records]
    edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
    class Docs:
        added_contents=[]
        def decode_body(self,unused,a,b):
            i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
    V=1024; tok=T.fit_copy_tokenizer(None,offsets,Docs(),V,12,0,slice_toks=max(map(len,fit)),tc_frac=0.)
    cal=[json.loads(next(f)) for _ in range(4)]
    for _ in range(128): next(f)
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
for i,r in zip([*range(13,17),*range(145,161)],cal+hold):
    z=encode(r['text']); cat=tag.tag_session_slice(z,0,len(z)); arg=(cat==6)|(cat==7); assert not arg[0] and not np.isin(z[arg],list(tok.special_tokens.values())).any(); n=len(z)-1; pad=(-n)%64
    x,y,m=[torch.from_numpy(np.pad(a,(0,pad))).reshape(-1,64) for a in (z[:-1],z[1:],arg[1:])]; keep=m.any(1); x,y,m=x[keep],y[keep],m[keep]; assert np.array_equal(y[m].numpy(),z[arg]);
    h=Cache(); q=[]; bins=[]
    for target,score in zip(z.tolist(),arg):
        k,c=h.predict()
        if score:
            bins.append(bucket(k,c))
            if k:
                n=1 if isinstance(c,int) else c[0]; top=1 if isinstance(c,int) else max(c[1].values())
                assert (bins[-1]%3==0)==(n==1) and (n!=1 or top/n==1/n==1)
                assert (bins[-1]%3!=1)==(5*top>=4*n)
        if score: q.append(-1. if k==0 else (float(target==c) if isinstance(c,int) else c[1].get(target,0)/c[0]))
        h.update(target)
    del h
    q=np.array(q); ok=q>=0; lens=tok.pb_lens[z[arg]]; b=[lens.sum(),lens[ok].sum(),lens[~ok].sum()]; bs.append(b); held.append((x,y,m,q,np.array(bins,dtype=int))); print('session/all,matched,fallback bytes/targets',i,b,[len(q),ok.sum(),(~ok).sum()])
bs=np.array(bs); grid=np.arange(20)/20.
def choose(loss,counts):
    pooled=loss.sum(axis=0); g=grid[pooled.argmin()]
    if counts.sum()==0: return g,np.full(len(loss),g)
    penalty=128*pooled/counts.sum()
    return g,np.array([grid[(v+penalty).argmin()] if n else g for v,n in zip(loss,counts)])
z=np.zeros((6,20)); z[1]=(grid-.55)**2
assert np.all(choose(z,np.array([0,8,0,0,0,0]))[1]==.55)
assert np.all(choose(z*0,np.zeros(6))[1]==0.)
def mix(p,q,b,weights):
    w=np.where(b<0,0.,weights[b]); return (1-w)*p+w*q
assert np.array_equal(mix(np.array([.2]),np.array([-1.]),np.array([-1]),grid[:6]),[.2]); print('prefix gate, threshold equality, empty-bin and cache-miss tests passed')
counts=[np.bincount(np.concatenate([b+1 for x,y,m,q,b in part]),minlength=10) for part in [held[:4],held[4:]]]; print('counts miss then (singleton, multi-low, multi-high) per length, cal/eval',counts,'bytes',bs.sum(0)-bs[:4].sum(0))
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
    torch.manual_seed(s); net=Net(rows); digest=sha(b''.join(p.detach().numpy().tobytes() for p in net.parameters())); print('init',s,digest,'params',sum(p.numel() for p in net.parameters()))
    with torch.no_grad():
        u=batches[0][:,:64]; v=u.clone(); v[:,32:]=(v[:,32:]+1)%V; assert torch.equal(net(u)[:,:32],net(v)[:,:32])
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
    for w in batches:
        opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:64]).flatten(0,1),w[:,1:].reshape(-1)).backward(); opt.step()
    net.eval(); cal_loss=np.zeros((9,len(grid))); sums=[]
    # Map each finest bin to its parent. Use one and the same pooled calibration penalty.
    maps=np.array([[i//3 for i in range(9)],[2*(i//3)+int(i%3!=0) for i in range(9)],list(range(9))],int)
    maps=list(maps)
    with torch.inference_mode():
        for i,(x,y,m,q,b) in enumerate(held):
            if i==4:
                weights=[]; cnt=counts[0][1:]; pool=cal_loss.sum(0); g=grid[pool.argmin()]; assert g==.90
                for mp in maps:
                    W=[grid[(cal_loss[mp==k].sum(0)+128*pool/cnt.sum()).argmin()] if cnt[mp==k].sum() else g for k in range(1+mp.max())]; weights.append(np.array(W)[mp]); print('weight',s,W)
                weights[2][::3]=weights[1][::3]
            p=np.exp(-np.concatenate([F.cross_entropy(net(xx)[mm],yy[mm],reduction='none').double().numpy() for xx,yy,mm in zip(x.split(16),y.split(16),m.split(16))])); assert len(p)==len(b)==len(q) and np.all((q<0)==(b<0))
            if i<4:
                for k in range(9):
                    pk,qk=p[b==k],q[b==k]; cal_loss[k]+=[-np.log((1-w)*pk+w*qk).sum() for w in grid]
            else:
                prob=[mix(p,q,b,w) for w in weights]; unique=(b>=0)&(b%3==0)
                assert np.array_equal(prob[1][unique],prob[2][unique]) and all(np.array_equal(v[b<0],p[b<0]) for v in prob)
                sums.append([-np.log(v).sum() for v in prob]); print('eval seed/session/bytes/lengthNLL/sourceNLL/agreementNLL',s,i+141,int(bs[i,0]),*sums[-1])
    res[s]=np.array(sums)
b=bs[4:,0]; j=np.random.default_rng(51144).integers(16,size=(20000,16))
for se in ([17],[29],seeds):
    v=np.mean([res[s] for s in se],axis=0); print('BPB',se,v.sum(0)/(b.sum()*np.log(2)))
    for k in [1,2]:
        delta=v[:,k]-v[:,k-1]; boot=delta[j].sum(1)/(b[j].sum(1)*np.log(2)); print('DELTA',se,k,delta.sum()/(b.sum()*np.log(2)),np.quantile(boot,[.025,.975]),int((delta<0).sum()))
print('unique and miss mismatch checks passed; elapsed',time.monotonic()-start)
