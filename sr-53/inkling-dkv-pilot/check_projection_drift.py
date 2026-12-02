"""Matched FP16 interpreter attention + FP32 K/V projections, not full training."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
import torch
assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5375)
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));from optim import newton_schulz,norm_preserving

def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))
def load(root,name,sha):
    path=root/'model.py';assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    for suffix in ('fwd','bwd_dq_drel','bwd_dkv'):getattr(m,'_inkling_attn_'+suffix+'_kernel').fn.__globals__['range']=scalar_range
    m.DKV_WARPS=4;return m
stock=load(Path(sys.argv[1]),'stock','364c47637e6d119d2e9b54d64123855e623c14a332fb4068e103df633ff6c679');rolled=load(src,'rolled','bafa2c1282589d84b16c6d7292eeaa66ecd2b51e920ec8070c5668f909b73cb8')
n=259;split=65;d=32;dr=16;r=129;ds=torch.tensor([0]*split+[split]*(n-split),dtype=torch.int32);de=torch.tensor([split]*split+[n]*(n-split),dtype=torch.int32);proj=torch.randn(r,dr)/dr**.5
initial=torch.randn(2,d,128)/d**.5;weights=[initial.clone().requires_grad_() for _ in range(3)];buffers=[torch.zeros_like(initial) for _ in weights]
def rel(a,b):return ((a-b).norm()/a.norm().clamp_min(1e-20)).item()
for step in range(6):
    w=65 if step%2 else 0;x=torch.randn(n,d);q=torch.randn(n,6,64).half();s=torch.randn(n,6);rs=torch.randn(n,6,dr).half();y=torch.randn_like(q).float();grads=[];losses=[]
    for m,W,buf in zip((stock,stock,rolled),weights,buffers):
        kv=(x@W).reshape(2,n,2,64).half();k,v=kv.unbind();out=m._InklingTritonAttn.apply(q,k,v,rs,proj,s,ds,de,bool(w),w or 1024,r);loss=(out.float()-y).square().mean();g,=torch.autograd.grad(loss,W);losses.append(loss.item());grads.append(g)
        with torch.no_grad():
            # Stock matrix momentum / Newton-Schulz / norm-preserving update for this projection pair.
            gn=g.norm();assert torch.isfinite(gn) and 0<gn<1;buf.mul_(.95).add_(g);W.copy_(norm_preserving(W,newton_schulz(g+.95*buf),.006))
    assert losses[0]==losses[1] and torch.equal(grads[0],grads[1]) and torch.equal(weights[0],weights[1]) and torch.equal(buffers[0],buffers[1]);assert all(torch.isfinite(t).all() for t in (*grads,*weights,*buffers))
    print(json.dumps(dict(step=step,window=w,loss=losses[0],loss_delta=losses[2]-losses[0],grad_rel=rel(grads[0],grads[2]),grad_changed=int(torch.count_nonzero(grads[0]!=grads[2])),weight_rel=rel(weights[0],weights[2]),buffer_rel=rel(buffers[0],buffers[2]))),flush=True)
