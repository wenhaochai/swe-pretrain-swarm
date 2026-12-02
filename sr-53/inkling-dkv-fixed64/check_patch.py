"""Apply patch in a fresh directory, then test six interpreter projection updates."""
import hashlib,importlib.util,json,os,subprocess,sys,tempfile
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src.parent/'inkling-dkv-pilot'));from optim import newton_schulz,norm_preserving
assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5375)
owner=Path('/opt/start/arch/inkling_2_mini/model.py');assert hashlib.sha256(owner.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'

def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))
class Trace:
    def __init__(self,name,fn):self.name,self.fn=name,fn
    def __getitem__(self,grid):
        def call(*args,**kw):
            calls.append((self.name,kw['BLOCK_M'],kw['BLOCK_N'],kw['num_warps'],kw['num_stages']));return self.fn[grid](*args,**kw)
        return call

def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    for op in ('fwd','bwd_dq_drel','bwd_dkv'):
        attr=f'_inkling_attn_{op}_kernel';fn=getattr(m,attr);fn.fn.__globals__['range']=scalar_range;setattr(m,attr,Trace(op,fn))
    return m

with tempfile.TemporaryDirectory() as temp:
    path=Path(temp)/'model.py';path.write_bytes(owner.read_bytes())
    patch=['git','-C',temp,'apply'];diff=str(src/'model.patch')
    subprocess.run(patch+['--check',diff],check=True);subprocess.run(patch+[diff],check=True);assert path.read_bytes()!=owner.read_bytes()
    arms=[load(owner,'baseline'),load(path,'candidate')];calls=[];n=259;split=65;d=32;dr=16;r=129;ds=torch.tensor([0]*split+[split]*(n-split),dtype=torch.int32);de=torch.tensor([split]*split+[n]*(n-split),dtype=torch.int32);proj=torch.randn(r,dr)/dr**.5
    init=torch.randn(2,d,128)/d**.5;weights=[init.clone().requires_grad_() for _ in arms];buffers=[torch.zeros_like(init) for _ in arms]
    for step in range(6):
        w=65 if step%2 else 0;x=torch.randn(n,d);q=torch.randn(n,6,64).half();s=torch.randn(n,6);rs=torch.randn(n,6,dr).half();y=torch.randn_like(q).float();grads=[];losses=[]
        for i,(m,W,buf) in enumerate(zip(arms,weights,buffers)):
            calls.clear();kv=(x@W).reshape(2,n,2,64).half();k,v=kv.unbind();out=m._InklingTritonAttn.apply(q,k,v,rs,proj,s,ds,de,bool(w),w or 1024,r);loss=(out.float()-y).square().mean();g,=torch.autograd.grad(loss,W);losses.append(loss.item());grads.append(g)
            assert calls==[('fwd',64,64,4,2),('bwd_dq_drel',64,64,4,2),('bwd_dkv',64,64,8 if i else 4,1 if i else 2)]
            with torch.no_grad():
                assert 0<g.norm()<1;buf.mul_(.95).add_(g);W.copy_(norm_preserving(W,newton_schulz(g+.95*buf),.006))
        assert losses[0]==losses[1] and all(torch.equal(a,b) and torch.isfinite(a).all() for a,b in (grads,buffers,weights));print(json.dumps(dict(step=step,loss=losses[0],exact=True)),flush=True)
