"""Compare the pinned /381 _col to row-wise gather, in real kernels; no judge payload."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import tempfile


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod)
    return mod


def modules(tmp):
    path=Path('/opt/start/data_ref/inkling_attnres.py'); source=path.read_bytes()
    assert hashlib.sha256(source).hexdigest()=='101ed19b41bb76b506b84e771cfe7a4b2c1094d7b825b09fa6987451a2b07fc9'
    original=b'return tl.sum(tl.where(cols[None, :] == j, m, 0.0), axis=1)'
    assert source.count(original)==1
    alt=tmp/'col_gather.py'; alt.write_bytes(source.replace(original,b'return tl.reshape(tl.gather(m, tl.zeros((m.shape[0], 1), tl.int32) + j, axis=1), (m.shape[0],))'))
    return [load('col_stock',path),load('col_gather',alt)]


def interp(mods,shim):
    import torch
    from triton import next_power_of_2
    torch.set_num_threads(1)
    with ExitStack() as stack:
        load('parity_shim',shim).enable_interpreter_rne(stack)
        for depth,nq in (((3,3),(5,3)) if '--full-layers' in sys.argv else ((0,1),(1,3),(3,1),(4,3),(6,1),(6,3))):
            n,d=17,1024; gen=torch.Generator().manual_seed(5657+depth*10+nq)
            def rand(shape,dtype):return torch.randn(shape,generator=gen).to(dtype).requires_grad_()
            q=rand((d,) if nq==1 else (3,1,d),torch.float32)
            p=rand((n,d),torch.float32 if nq==1 else torch.bfloat16)
            bs=[rand((n,d),torch.bfloat16) for _ in range(depth)]; dy=rand((nq,n,d),torch.float32).detach()
            def run(mod):
                out=mod._BlockAttnRes.apply(q,p,1e-6,*bs)
                g=torch.autograd.grad(out,(q,p,*bs),dy)
                with torch.inference_mode(): inf=mod._BlockAttnRes.apply(q,p,1e-6,*bs)
                assert torch.equal(inf,out)
                return (out,*g)
            a,b=map(run,mods)
            for x,y in zip(a,b,strict=True):
                assert torch.isfinite(x).all() and torch.equal(x,y),(depth,nq,(x-y).abs().max())
            print(json.dumps(dict(depth=depth,nq=nq,w=next_power_of_2(nq*max(2,next_power_of_2(depth+1))),compared=sum(x.numel() for x in a),max_abs=0)),flush=True)


def assemble(mods):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    for depth,nq in (((3,3),(5,3)) if '--full-layers' in sys.argv else ((1,3),(3,1),(4,3),(6,1),(6,3))):
        kp=max(2,triton.next_power_of_2(depth+1)); p='*fp32' if nq==1 else '*bf16'
        for stage in ('fwd','bwd'):
            rows=[]
            for mod in mods:
                fn=getattr(mod,'_ar_'+stage+'_kernel'); const=dict(D=1024,NB=depth,NQ=nq,KP=kp,W=triton.next_power_of_2(nq*kp),BLOCK_N=8,BLOCK_D=64)
                if stage=='bwd': const['TILES']=16
                sig={k:'constexpr' if k in const else 'fp32' if k in ('eps','scale') else 'i32' if k=='N' else ('*bf16',)*depth if k in ('S','dS') else p if k in ('P','dP') else '*fp32' for k in fn.arg_names}
                log=StringIO()
                with redirect_stdout(log):
                    binary=triton.compile(ASTSource(fn,sig,const),target=GPUTarget('cuda',90,32),options={'num_warps':4})
                text=log.getvalue(); regs,=re.findall(r'Used (\d+) registers',text)
                frame,=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',text)
                rows.append(dict(regs=int(regs),stack_spill=list(map(int,frame)),shared=binary.metadata.shared,bytes=len(binary.asm['cubin'])))
            print(json.dumps(dict(stage=stage,depth=depth,nq=nq,stock=rows[0],gather=rows[1])),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t); mode=sys.argv[1]; assert mode in ('interp','compile')
        os.environ.update(TRITON_INTERPRET=str(int(mode=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1')
        mods=modules(tmp)
        if mode=='interp': interp(mods,Path(sys.argv[2]))
        else: assemble(mods)
