"""Compare the full dRel storage at actual backward launches (including unused entries)."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
import numpy as np
import torch
src=Path(__file__).resolve().parent;assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5381)

def scalar_range(*args):return range(*(v.handle.data.item() if hasattr(v,'handle') else v for v in args))

def load(path,name,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha;spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    for op in ('fwd','bwd_dq_drel','bwd_dkv'):getattr(m,'_inkling_attn_'+op+'_kernel').fn.__globals__['range']=scalar_range
    fn=m._inkling_attn_bwd_dq_drel_kernel
    class Capture:
        def __getitem__(self,grid):
            def run(*args,**kw):
                dr=args[9]
                if name=='candidate':dr.fill_(float('nan'))
                else:assert not dr.count_nonzero()
                fn[grid](*args,**kw);assert torch.isfinite(dr).all();captured.append(dr.clone())
            return run
    m._inkling_attn_bwd_dq_drel_kernel=Capture();return m

arms=[load(Path(sys.argv[1])/'model.py','parent','bafa2c1282589d84b16c6d7292eeaa66ecd2b51e920ec8070c5668f909b73cb8'),load(src/'model.py','candidate','245d526275277fb9ce3df5b920767842997eeec43425f15ca09f16218dd012e6')]
for lengths,r,w in [([1],1,0),([1,62,1,1,64,129,1],67,0),([1,62,1,1,64,129,1],129,65),([127,132],65,129),([33,1089],1024,1024)]:
    n=sum(lengths);bounds=torch.tensor([0,*lengths]).cumsum(0);ds=bounds[:-1].repeat_interleave(torch.tensor(lengths)).int();de=bounds[1:].repeat_interleave(torch.tensor(lengths)).int();inputs=[torch.randn(*sh).half() for sh in [(n,6,64),(n,2,64),(n,2,64),(n,6,16)]]+[torch.randn(r,16)/4,torch.randn(n,6)];up=torch.randn_like(inputs[0]);captured=[];results=[]
    for m in arms:
        xs=[a.detach().requires_grad_() for a in inputs];y=m._InklingTritonAttn.apply(*xs,ds,de,bool(w),w or 1024,r);results.append((y.detach(),*torch.autograd.grad(y,xs,up)))
    a,b=captured;assert torch.equal(a,b);assert all(torch.equal(u,v) and torch.isfinite(v).all() for u,v in zip(*results));used=(torch.arange(n)-ds+1).clamp(max=min(r,w or r));invalid=torch.arange(r)[None,:]>=used[:,None];assert not b.transpose(1,2)[invalid].count_nonzero();print(json.dumps(dict(tokens=n,extent=r,window=w,matched_drel=b.numel(),tail_zeros=int(invalid.sum())*6)),flush=True)

tokens=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);n=2048;r=1024;h=6;rng=np.random.default_rng(5381);savings=[]
for base in rng.integers(len(tokens)-8*n+1,size=128):
    for rank in range(8):
        start=base+rank*n;ids=tokens[start:start+n];cuts=np.r_[0,np.flatnonzero(ids[:-1]==arms[0].EOS_ID)+1,n];lens=np.diff(cuts);valid=sum(int(np.minimum(np.arange(1,l+1),r).sum()) for l in lens);savings.append(valid*h*4)
old=n*r*h*4+np.mean(savings);new=n*r*h*4;print(json.dumps(dict(windows=len(savings),mean_saved_bytes=np.mean(savings),old_mean_drel_write_bytes=old,new_drel_write_bytes=new,fraction_saved=1-new/old)))
