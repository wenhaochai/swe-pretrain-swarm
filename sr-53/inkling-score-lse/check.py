import hashlib,importlib.util,os,sys
from pathlib import Path
import torch
src=Path(__file__).resolve().parent

def load():
    path=Path('/opt/start/arch/inkling_2_mini/model.py');assert hashlib.sha256(path.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
    mods=[]
    for name,path in [('owner',path),('nostat',src/'model.py')]:
        sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);mods.append(m)
    return mods

def inputs(n,r,dtype):
    return [torch.randn(*sh,dtype=dt).requires_grad_() for sh,dt in [((n,6,64),dtype),((n,2,64),dtype),((n,2,64),dtype),((n,6,16),dtype),((r,16),torch.float32),((n,6),torch.float32)]]

def main():
    assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5388);a,b=load();observed=[]
    def scalar_range(*args):return range(*(v.handle.data.item() if hasattr(v,'handle') else v for v in args))
    for m in (a,b):
        for op in ('fwd','bwd_dq_drel','bwd_dkv'):getattr(m,'_inkling_attn_'+op+'_kernel').fn.__globals__['range']=scalar_range
    fn=b._inkling_attn_fwd_kernel
    class Capture:
        def __getitem__(self,grid):
            def call(*args,**kw):
                save=kw['SAVE_LSE'];assert (args[4].data_ptr()==args[7].data_ptr())== (not save);observed.append(save);return fn[grid](*args,**kw)
            return call
    b._inkling_attn_fwd_kernel=Capture()
    for lens,r,w in [([1],1,0),([1,63,1,66],67,65),([65,68],65,0),([33,1089],1024,1024)]:
        n=sum(lens);xs=inputs(n,r,torch.float16);cu=torch.tensor([0,*lens]).cumsum(0).int();ds,de,*_=a.build_doc_meta(cu,n,16,1.);args=(*xs,ds,de,bool(w),w or 1024,r);before=[x.detach().clone() for x in xs];observed.clear();up=torch.randn_like(xs[0]);records=[]
        with torch.no_grad():
            ref=a._InklingTritonAttn.apply(*args);got=b._triton_attention(*args);assert not got.requires_grad and torch.equal(ref,got) and torch.isfinite(got).all()
            with torch.enable_grad():
                for f in (a._InklingTritonAttn.apply,b._triton_attention):
                    y=f(*args);assert torch.equal(y,ref);records.append(torch.autograd.grad(y,xs,up))
        assert observed==[False,True] and all(torch.isfinite(x).all() and torch.equal(x,z) for x,z in zip(*records));assert all(torch.equal(x,z) for x,z in zip(xs,before));print(n,r,w,'exact output + six gradients',flush=True)
if __name__=='__main__':main()
