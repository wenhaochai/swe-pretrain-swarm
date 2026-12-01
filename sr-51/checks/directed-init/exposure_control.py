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
signal.alarm(1200)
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
print('LOCKED: directed initialization on exactly SGD-observed within-block pairs vs full fit, vs spelling alone. Fresh 16 fit-repo-disjoint sessions.')
print('runtime',os.sched_getaffinity(0),torch.get_num_threads(),torch.get_num_interop_threads(), 'script',sha(Path(__file__).read_bytes()))
with gzip.open(data,'rb') as f:
    fit_records=[json.loads(next(f)) for _ in range(12)]; fit=[r['text'] for r in fit_records]
    edges=np.cumsum([0]+[len(s) for s in fit]); offsets=np.stack((edges[:-1],edges[1:]),1)
    class Docs:
        added_contents=[]
        def decode_body(self,unused,a,b):
            i=int(np.searchsorted(edges,a)); assert (a,b)==tuple(offsets[i]); return fit[i],False,False
    V=1024; tok=T.fit_copy_tokenizer(None,offsets,Docs(),V,12,0,slice_toks=max(map(len,fit)),tc_frac=0.)
    for _ in range(550): next(f)
    repos={r['repo_key'] for r in fit_records}; seen={r['id'] for r in fit_records}; hashes={sha(r['text'].encode()) for r in fit_records}; hold=[]
    for ordinal,line in enumerate(f,563):
        r=json.loads(line); h=sha(r['text'].encode())
        if r['repo_key'] in repos or r['id'] in seen or h in hashes: continue
        hold.append(r); seen.add(r['id']); hashes.add(h)
        if len(hold)==16: break
    print('last ordinal',ordinal); assert len(hold)==16
assert tok.vocab_size==V
print('pieces sha256',sha(b''.join(len(p).to_bytes(4,'big')+p for p in tok.pb)))
tag=T.ToolArgsTokenTagger(tok); assert tag.enabled
ident=torch.arange(V)[:,None].expand(-1,3); rows=L.surface_rows(tok.pb,tag.canon_lut,tok.special_tokens.values())
def encode(s):
    ids=np.array(tok.encode(s),dtype=np.int64); assert ids[0]==tok.bos_id and ids[-1]==tag.eot_id and tag.sh_id in ids and b''.join(tok.pb[i] for i in ids)==s.encode(); return ids
train=[torch.from_numpy(encode(s)) for s in fit]; ends=np.cumsum([0]+[len(t)-64 for t in train]); print('fit tokens/bytes',sum(map(len,train)),sum(len(s.encode()) for s in fit))
held=[]; bs=[]; plan=hashlib.sha256()
for i,r in enumerate(hold,1):
    z=encode(r['text']); cat=tag.tag_session_slice(z,0,len(z)); arg=(cat==6)|(cat==7); assert not arg[0] and not np.isin(z[arg],list(tok.special_tokens.values())).any(); n=len(z)-1; pad=(-n)%64
    x,y,m=[torch.from_numpy(np.pad(a,(0,pad))).reshape(-1,64) for a in (z[:-1],z[1:],arg[1:])]; keep=m.any(1); x,y,m=x[keep],y[keep],m[keep]; assert np.array_equal(y[m].numpy(),z[arg]); b=int(tok.pb_lens[z[arg]].sum()); assert b>0
    for v in (x,y,m): plan.update(v.numpy().tobytes())
    held.append((x,y,m)); bs.append(b); print('session',i,'blocks total/scored, arg targets/bytes',(n+pad)//64,len(x),int(m.sum()),b)
print('eval plan hash, arg targets/bytes',plan.hexdigest(),sum(int(m.sum()) for _,_,m in held),sum(bs)); bs=np.array(bs)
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
# The fit matrix is local to each complete fit session; no inter-document bigrams.
ct=np.zeros((V,V),np.int64)
for seq in train:
    z=seq.numpy(); ct+=np.bincount(z[:-1]*V+z[1:],minlength=V*V).reshape(V,V)
def fit_factor(ct):
    r,c=ct.sum(1),ct.sum(0); n=ct.sum(); x,y=np.nonzero(ct); g=ct[x,y]; mat=np.zeros((V,V),np.float32)
    mat[x,y]=(g/(4+g))*np.maximum(0,np.log(g*n/(r[x]*c[y])))
    mat=torch.from_numpy(mat); gen=torch.Generator().manual_seed(8301); omega=torch.randn(V,32,generator=gen)
    q=torch.linalg.qr(mat@omega).Q
    for _ in range(2): q=torch.linalg.qr(mat@torch.linalg.qr(mat.T@q).Q).Q
    u,sval,vh=torch.linalg.svd(q.T@mat,full_matrices=False); di=(q@u[:,:16])*sval[:16].sqrt(); do=vh[:16].T*sval[:16].sqrt()
    assert torch.isfinite(di).all() and torch.isfinite(do).all(); return di,do,r,c
base=fit_factor(ct); sp=np.isin(np.arange(V),list(tok.special_tokens.values()))
res={}; seeds=(17,29)
for s in seeds:
    ix=torch.randint(int(ends[-1]),(1500,4),generator=torch.Generator().manual_seed(s)).numpy(); batches=[]
    for ix4 in ix:
        w=[]
        for p in ix4:
            j=np.searchsorted(ends,p,side='right')-1; a=p-ends[j]; w.append(train[j][a:a+65])
        batches.append(torch.stack(w))
    print('seed, batch hash, target bytes',s,sha(torch.stack(batches).numpy().tobytes()),sum(int(tok.pb_lens[w[:,1:].numpy()].sum()) for w in batches))
    bf={}
    for h in (250,1500):
        seen=torch.stack(batches[:h]); code=(seen[:,:,:-1]*V+seen[:,:,1:]).flatten().numpy(); fct=np.bincount(code,minlength=V*V).reshape(V,V); assert fct.sum()==h*4*64; bf[h]=fit_factor(fct)
    for arm in ('spelling','full','seen250','seen1500'):
        di,do,r,c = bf[250] if arm=='seen250' else bf[1500] if arm=='seen1500' else base
        torch.manual_seed(s); net=Net(ident)
        with torch.no_grad():
            norms=net.o.weight.norm(dim=1,keepdim=True); net.o.weight.copy_(norms*F.normalize(net.e.weight,dim=1)); net.e.weight.copy_(L.embed(torch.arange(V),net.e.weight,rows));
            if arm!='spelling':
                k=torch.arange(V)
                for par,factor,count in ((net.e.weight,di,r),(net.o.weight,do,c)):
                    b=par[:,:16]; h=factor[k]; mask=(torch.from_numpy(count)[k]>0) & (h.norm(dim=1)>1e-8) & ~torch.from_numpy(sp); old=b.norm(dim=1,keepdim=True); b[mask]=F.normalize(h[mask],dim=1)*old[mask]; torch.testing.assert_close(b.norm(dim=1,keepdim=True),old)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,foreach=False)
        for step,w in enumerate(batches,1):
            opt.zero_grad(set_to_none=True); F.cross_entropy(net(w[:,:64]).flatten(0,1),w[:,1:].reshape(-1)).backward(); opt.step()
            if arm=='seen250' and step>250: break
            if step not in (250,1500) or arm=='seen1500' and step==250: continue
            net.eval(); sums=[]
            with torch.inference_mode():
                for x,y,m in held:
                    total=0.
                    for xx,yy,mm in zip(x.split(16),y.split(16),m.split(16)):
                        total+=F.cross_entropy(net(xx)[mm],yy[mm],reduction='none').double().sum().item()
                    sums.append(total)
            res[s,arm,step]=np.array(sums); net.train(); print('session nll',s,arm,step,sums,flush=True)
j=np.random.default_rng(51112).integers(len(bs),size=(20000,len(bs)))
for step in (250,1500):
    cur='seen'+str(step)
    for ctl,arm in (('spelling',cur),('spelling','full'),(cur,'full')):
        ds=np.stack([res[s,ctl,step]-res[s,arm,step] for s in seeds]); d=ds.mean(0); print('RESULT',step,ctl,'to',arm,'saved',d.sum()/bs.sum()/np.log(2),'CI',np.quantile(d[j].sum(1)/bs[j].sum(1)/np.log(2),[.025,.975]),'seeds',ds.sum(1)/bs.sum()/np.log(2),'wins',int((d>0).sum()))
print('complete elapsed',time.monotonic()-start)
