"""Actual forward launch arguments; SM90 code generation only."""
import re,sys
from pathlib import Path
import torch
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource,make_backend,compile
from triton.runtime.jit import create_function_from_signature
sys.path.insert(0,str(Path(__file__).resolve().parent));from check import load,inputs

torch.set_num_threads(1);a,b=load();target=GPUTarget('cuda',90,32);backend=make_backend(target);counts={}
class Capture:
    def __init__(self,fn,label):self.fn,self.label=fn,label;self.bind=create_function_from_signature(fn.signature,fn.params,backend)
    def __getitem__(self,grid):
        def call(*args,**kw):
            bound,spec,launch=self.bind(*args,**kw);opt,sig,c,attr=self.fn._pack_args(backend,kw,bound,spec,launch);k=compile(ASTSource(self.fn,sig,c,attr),target=target,options=opt.__dict__);assert k.asm['cubin'][:4]==b'\x7fELF';ptx=k.asm['ptx'];key=(kw['IS_SLIDING'],self.label,kw.get('SAVE_LSE',True));counts[key]=(len(re.findall(r'\bst\.global\.',ptx)),len(re.findall(r'\bmath\.log\b',k.asm['ttir'])));print(key,counts[key],flush=True)
        return call
for label,m in [('parent',a),('candidate',b)]:m._inkling_attn_fwd_kernel=Capture(m._inkling_attn_fwd_kernel,label)
n=2048;xs=inputs(n,1024,torch.bfloat16);ds,de,*_=a.build_doc_meta(torch.tensor([0,65,n],dtype=torch.int32),n,16,1.)
for slide in (False,True):
    args=(*xs,ds,de,slide,1024,1024);a._InklingTritonAttn.apply(*args);b._triton_attention(*args)
    with torch.no_grad():b._triton_attention(*args)
    parent=counts[slide,'parent',True];saved=counts[slide,'candidate',True];off=counts[slide,'candidate',False];assert saved==parent and off==(parent[0]-1,0) and parent[1]>0
