"""Interpret the submitted backward kernel and an otherwise identical reverse-tap variant."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap

import torch
import triton

HERE=Path(__file__).resolve().parent
JOB=HERE/'job'
sys.path.insert(0,str(JOB));import inkling_static_sconv as sc
import model as M


def reverse(tmp):
    text=(JOB/'inkling_static_sconv.py').read_text();start=text.index('    @triton.jit\n    def _static_sconv_bwd_kernel');stop=text.index('\ndef _safe_mask_ptr',start)
    text=textwrap.dedent(text[start:stop]);old='dx = gm + gm * w0[None, :]';assert text.count(old)==1;text=text.replace(old,'dx = gm')
    for i in (1,2,3):
        old=f'dx = dx + (g{i} * w{i}[None, :]) * s{i}[:, None]';assert text.count(old)==1;text=text.replace(old,f'term{i} = (g{i} * w{i}[None, :]) * s{i}[:, None]')
    old='        tl.store(\n            DX_ptr';assert text.count(old)==1;text=text.replace(old,'        dx = (((dx + term3) + term2) + term1) + gm * w0[None, :]\n'+old)
    path=tmp/'sr54_reverse.py';path.write_text('import triton\nimport triton.language as tl\n'+text)
    spec=importlib.util.spec_from_file_location('sr54_reverse',path);mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod);return mod._static_sconv_bwd_kernel


def interpret(fns):
    torch.set_num_threads(1);rows=[]
    for seed in (54,55):
        torch.manual_seed(seed)
        for n,c in ((17,33),(256,64),(257,129)):
            x=torch.randn(n,c,requires_grad=True);w=torch.randn(4,1,c,requires_grad=True);g=torch.randn_like(x)
            m=M.build_doc_meta(torch.tensor([0,1,7,n],dtype=torch.int32),n,8,1.)[-3:]
            dx,dw=torch.autograd.grad(M.static_sconv(x,w,*m),(x,w),g);r={};parts=[]
            for tag,fn in fns.items():
                ng=triton.cdiv(n,256);a=torch.empty_like(x);p=torch.empty(ng,4,c);fn[(ng,triton.cdiv(c,64))](g,x,w,*m,x,a,p,c,c,1,1,1,c,n,c,sc._INV_SQRT5,USE_DOC_START=False,BLOCK_N=16,BLOCK_C=64,TILES=16,num_warps=4,num_stages=2)
                b=p.sum(0).view_as(w);r[tag]=dict(dx=int((a!=dx).sum()),dw=int((b!=dw).sum()),dx_max=float((a-dx).abs().max()),dw_max=float((b-dw).abs().max()));parts.append(p)
            assert torch.equal(*parts);rows.append(dict(n=n,c=c,seed=seed,arms=r));print(rows[-1],flush=True)
    return rows


def compile_kernels(fns,tmp):
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia.compiler import get_ptxas,sm_arch_from_capability
    from triton.compiler import ASTSource
    rows=[]
    for name,fn in fns.items():
        for c in (256,512):
            const=dict(zip(fn.arg_names[9:17],(c,c,1,1,1,c,65536,c)));const.update(USE_DOC_START=False,BLOCK_N=16,BLOCK_C=64,TILES=16)
            sig=dict(zip(fn.arg_names[:9],['*bf16','*bf16','*fp32','*fp32','*fp32','*fp32','*bf16','*bf16','*fp32']));sig.update({k:'constexpr' for k in const});sig['inv_sqrt5']='fp32'
            for fma in (True,False):
                k=triton.compile(ASTSource(fn,sig,constexprs=const),target=GPUTarget('cuda',90,32),options=dict(enable_fp_fusion=fma,num_warps=4,num_stages=2));ptx=k.asm['ptx'];p=tmp/'kernel.ptx';p.write_text(ptx)
                cmd=[get_ptxas(90).path,'-v','--gpu-name='+sm_arch_from_capability(90),str(p),'-o',str(tmp/'out.cubin')];log=subprocess.run(cmd,capture_output=True,text=True,check=True).stderr
                match=re.search(r'(\d+) bytes spill stores,\s*(\d+) bytes spill loads',log);assert match
                rows.append(dict(name=name,c=c,fma=fma,ptx_fma=len(re.findall(r'\bfma\.[\w.]*f32\b',ptx)),spill_stores=int(match[1]),spill_loads=int(match[2]),ptx_sha256=hashlib.sha256(ptx.encode()).hexdigest()));print(rows[-1],flush=True)
    return rows


if __name__=='__main__':
    assert __debug__;mode=sys.argv[1];assert mode in ('interpret','compile')
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td);fns=dict(ascending=sc._static_sconv_bwd_kernel,reverse=reverse(tmp));rows=interpret(fns) if mode=='interpret' else compile_kernels(fns,tmp)
    with Path(sys.argv[2]).open('x') as f:json.dump(dict(mode=mode,triton=triton.__version__,torch=str(torch.__version__),rows=rows),f,indent=1)
