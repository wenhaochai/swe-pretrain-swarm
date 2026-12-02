"""Bind actual CPU-fixture launch arguments and assemble offline; no CUDA execution."""
import hashlib,json,sys
from pathlib import Path
import torch,triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource,compile,make_backend
from triton.runtime.jit import create_function_from_signature
sys.path.insert(0,str(Path(__file__).resolve().parent));import dkv_gpu_gate as gate
M=gate.M;target=GPUTarget('cuda',90,32);backend=make_backend(target);calls=[];binaries={};torch.set_num_threads(1)

class Capture:
    def __init__(self,fn):
        self.fn=fn;self.binder=create_function_from_signature(fn.signature,fn.params,backend)
    def __getitem__(self,grid):
        def submit(*args,**kw):
            bound,spec,opts=self.binder(*args,**kw);opt,sig,c,attr=self.fn._pack_args(backend,kw,bound,spec,opts)
            ast=ASTSource(self.fn,sig,c,attr);key=(ast.hash(),opt.hash());calls.append((self.fn.__name__,tuple(grid),key))
            if key not in binaries:
                k=compile(ast,target=target,options=opt.__dict__);binary=k.asm['cubin'];assert binary[:4]==b'\x7fELF';binaries[key]=hashlib.sha256(binary).hexdigest()
                print(json.dumps(dict(name=self.fn.__name__,grid=list(grid),sliding=kw['IS_SLIDING'],warps=opt.num_warps,shared=k.metadata.shared,cubin_bytes=len(binary),sig=list(sig.values()),div16=sorted(i[0] for i,v in attr.items() if ['tt.divisibility',16] in v or ('tt.divisibility',16) in v))),flush=True)
            # Unexecuted launch: define output storage for subsequent tensor plumbing only.
            for arg in ('OUT_ptr','LSE_ptr','DQ_ptr','DREL_ptr','DK_ptr','DV_ptr'):
                if arg in bound and not (arg=='LSE_ptr' and 'fwd' not in self.fn.__name__):bound[arg].zero_()
        return submit

for name in ('fwd','bwd_dq_drel','bwd_dkv'):
    attr=f'_inkling_attn_{name}_kernel';setattr(M,attr,Capture(getattr(M,attr)))
for w in (0,1024):
    cpu=gate.case(1);q,k,v,r,s,ds=cpu;n,h,d=q.shape;cuts=torch.tensor([0,65,n],dtype=torch.int32);ds2,de,*_=M.build_doc_meta(cuts,n,16,1.0);assert torch.equal(ds,ds2)
    calls.clear();launch,_,_=gate.prepare(cpu,w,'cpu');dk,dv=torch.empty_like(k),torch.empty_like(v)
    for warps in (4,8):launch(dk,dv,warps)
    gate_calls=calls.copy();assert len(gate_calls)==3
    for i,warps in enumerate((4,8)):
        calls.clear();M.DKV_WARPS=warps;dr=M.CONFIG['d_rel'];xs=[t.detach().requires_grad_() for t in (q,k,v,torch.zeros(n,h,dr,dtype=q.dtype),torch.zeros(1024,dr),s)]
        out=M._InklingTritonAttn.apply(*xs,ds2,de,bool(w),w or 1024,1024);torch.autograd.grad(out,xs,torch.zeros_like(out));assert len(calls)==3
        assert calls[0]==gate_calls[0] and calls[2]==gate_calls[i+1],(calls,gate_calls)
assert len(binaries)==8;print('eight distinct ELF cubins; gate and training forward/dKV signatures match; Triton',triton.__version__)
