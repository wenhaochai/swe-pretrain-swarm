"""Compile-only test on CPU; --gpu additionally executes the exact in-place ABI on H100."""
import importlib.util as iu
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from kernel import build
import torch

spec=iu.spec_from_file_location('donor_ce',HERE.parent/'inkling2-unloop24-args8-60m/recipe/cuda_kernels.py');ck=iu.module_from_spec(spec);spec.loader.exec_module(ck)

def source(v):
    return f'constexpr int VOCAB_SIZE={v},BLOCK_SIZE=256,SMEM_ELEMS={v},MIN_BLOCKS=3;\n'+build(ck._DENSE_CE_ONLINE_BF16_INPLACE_SOURCE)


def compile_only():
    from cuda.bindings import nvrtc as n
    for v in (8192,32768):
        code=source(v).encode();err,p=n.nvrtcCreateProgram(code,b'sparse.cu',0,[],[]);assert not err
        opts=[b'--gpu-architecture=sm_90',b'--use_fast_math']+[b'-I'+d.encode() for d in ck._ensure_cuda_include_dirs()];err,=n.nvrtcCompileProgram(p,len(opts),opts)
        if err:
            _,sz=n.nvrtcGetProgramLogSize(p);log=b' '*sz;n.nvrtcGetProgramLog(p,log);raise RuntimeError(log.decode())
        err,sz=n.nvrtcGetCUBINSize(p);assert not err and sz>0;n.nvrtcDestroyProgram(p);print('SM90',v,sz,'compiled bytes')


def execute():
    v=32768; n=128; k=32; device='cuda';torch.manual_seed(513)
    kern=torch.cuda._compile_kernel(source(v),'dense_ce_online_bf16_inplace_kernel',compute_capability='90',cuda_include_dirs=ck._ensure_cuda_include_dirs(),nvcc_options=['--use_fast_math']);kern.set_shared_memory_config(v*2)
    left=torch.randperm(v,device=device)[:n].contiguous();labels=torch.zeros((v,k),device=device,dtype=torch.int32);bonus=torch.zeros((v,k),device=device);ids=torch.stack([torch.randperm(v,device=device)[:k] for _ in range(n)]);b=torch.rand(n,k,device=device)*3;b[:3]=0;ids[:3]=0
    labels[left]=ids.int();bonus[left]=b
    target=torch.randint(v,(n,),device=device);target[:n//2]=ids[:n//2,0];c=ids[:,-1].clone();c[:12]=-1;c[12:16]=target[12:16]; w=torch.rand(n,device=device);ta=torch.ones_like(w);w[:2]=0;ta[0]=0
    bias=torch.randn(v,device=device);raw=(torch.randn(n,v,device=device)*3).to(torch.bfloat16);raw[0]=0;raw[1]=-50; inv=w.sum().reciprocal();beta=torch.tensor(.1,device=device); wl=torch.empty_like(w);tl=torch.empty_like(w);buf=raw.clone()
    kern((n,1,1),(256,1,1),(buf,bias,left,labels,bonus,target,c,w,ta,inv,beta,wl,tl),shared_mem=v*2)
    h=raw.float().requires_grad_();lg=(23*((h+5)/7.5).sigmoid()+bias).scatter_add(1,ids,b); lp=lg.log_softmax(-1); rr=torch.arange(n,device=device);nll=-lp[rr,target];be=beta*((c>=0)&(c!=target));l=w*((1-be)*nll-be*lp[rr,c.clamp_min(0)]);g,=torch.autograd.grad(l.sum()*inv,h)
    for name,x,y,at,rt in [('loss',wl,l,2e-5,1e-5),('stats',tl,ta*nll,2e-5,1e-5),('grad',buf.float(),g,5e-6,.005)]:
        torch.testing.assert_close(x,y,atol=at,rtol=rt);print(name,'max abs',float((x-y).abs().max()))

if __name__=='__main__':
    compile_only()
    if '--gpu' in sys.argv:execute()
