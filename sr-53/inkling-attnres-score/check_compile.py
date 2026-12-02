"""Offline compile both statistics policies with real launch binding; no CUDA arithmetic."""
import sys,re
from pathlib import Path
import torch,triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource,make_backend,compile
from triton.runtime.jit import create_function_from_signature
sys.path.insert(0,str(Path(__file__).resolve().parent));import inkling_attnres as B
fn=B._ar_fwd_kernel;target=GPUTarget('cuda',90,32);backend=make_backend(target);bind=create_function_from_signature(fn.signature,fn.params,backend);stores={}
class Capture:
    def __getitem__(self,grid):
        def call(*args,**kw):
            bound,spec,launch=bind(*args,**kw);opt,sig,c,attrs=fn._pack_args(backend,kw,bound,spec,launch);k=compile(ASTSource(fn,sig,c,attrs),target=target,options=opt.__dict__);assert k.asm['cubin'][:4]==b'\x7fELF';key=kw['D'],kw['NB'],kw['NQ'];count=len(re.findall(r'\bst\.global\.',k.asm['ptx']));stores[key,kw['SAVE_STATS']]=count
        return call
B._ar_fwd_kernel=Capture()
for d in (512,1024):
    for nb in (0,4,8):
        for nq in (1,3):
            n=2048;p=torch.empty(n,d);bs=[torch.empty_like(p,dtype=torch.bfloat16) for _ in range(nb)];q=torch.empty((d,) if nq==1 else (3,1,d));key=d,nb,nq
            for grad in (True,False):
                with torch.set_grad_enabled(grad):B.block_attn_res(bs,p,q,1e-6)
            a,b=stores[key,True],stores[key,False];assert a>b>0;print(key,a,b,flush=True)
