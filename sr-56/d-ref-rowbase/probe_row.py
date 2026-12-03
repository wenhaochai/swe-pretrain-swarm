"""Bounded row*D only, with wide fallback. Offline paired SM90 builds or synthetic operator checks."""
from contextlib import ExitStack,redirect_stdout
from io import StringIO
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import tempfile

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'d-ref-col'))
from probe import load


def modules(tmp):
    path=Path('/opt/start/data_ref/inkling_attnres.py'); src=path.read_text()
    assert hashlib.sha256(src.encode()).hexdigest()=='101ed19b41bb76b506b84e771cfe7a4b2c1094d7b825b09fa6987451a2b07fc9'
    expr='rows.to(tl.int64) * D'; assert src.count(expr)==2
    src=src.replace(expr,'rows * D if NARROW else rows.to(tl.int64) * D')
    sig='BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,'; assert src.count(sig)==2
    src=src.replace(sig,sig+' NARROW: tl.constexpr,')
    call='BLOCK_N=bn, BLOCK_D=bd,'; assert src.count(call)==2
    src=src.replace(call,call+' NARROW=_narrow(N,D,bn,BWD_TILES),')
    # Conservative for both kernels even on a masked tail; only row*D narrows, not physical pointers.
    src+='\n\ndef _narrow(n,d,bn,tiles):\n    return triton.cdiv(n,bn*tiles)*(bn*tiles)*d <= 2**31\n'
    alt=tmp/'rowbase_alt.py'; alt.write_text(src)
    return load('rowbase_stock',path),load('rowbase_alt',alt)


def build(mod,stage,depth,nq,pdt,narrow,opcodes=False,tiles=16,constants=None):
    import torch,triton
    from triton.compiler import ASTSource,make_backend
    from triton.backends.compiler import GPUTarget
    from triton.runtime.jit import MockTensor,create_function_from_signature
    from triton.tools.disasm import get_sass
    fn=getattr(mod,'_ar_'+stage+'_kernel'); target=GPUTarget('cuda',90,32); backend=make_backend(target)
    bf=MockTensor(torch.bfloat16); fp=MockTensor(torch.float32); bs=(bf,)*depth; p=bf if pdt=='bf16' else fp
    n,d=32768,1024; kp=max(2,triton.next_power_of_2(depth+1)); w=triton.next_power_of_2(nq*kp)
    args=(bs,p,fp,fp,fp,fp,n,1e-6,d**-.5) if stage=='fwd' else (bs,p,fp,fp,fp,fp,bs,p,fp,n,d**-.5)
    kw=dict(D=d,NB=depth,NQ=nq,KP=kp,W=w,BLOCK_N=8,BLOCK_D=64,num_warps=4)
    if constants: kw.update(constants)
    if stage=='bwd': kw['TILES']=tiles
    if narrow is not None: kw['NARROW']=narrow
    bound,spec,opts=create_function_from_signature(fn.signature,fn.params,backend)(*args,**kw)
    _,sig,const,attrs=fn._pack_args(backend,opts,bound,spec,opts); log=StringIO()
    with redirect_stdout(log): k=triton.compile(ASTSource(fn,sig,const,attrs),target=target,options=opts)
    sass=get_sass(k.asm['cubin']); ins=[s for s in sass.splitlines() if '\t' in s]; assert len(ins)>10
    regs,=re.findall(r'Used (\d+) registers',log.getvalue()); spill,=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',log.getvalue())
    result=dict(registers=int(regs),stack_spill=list(map(int,spill)),shared=k.metadata.shared,instructions=len(ins),sass_sha256=hashlib.sha256(sass.encode()).hexdigest())
    if opcodes:
        from collections import Counter
        names=[line.split('\t',1)[1].split() for line in ins]
        result['opcodes']=dict(sorted(Counter(tokens[int(tokens[0].startswith('@'))].rstrip(';').split('.')[0] for tokens in names).items()))
    return result


def parity(mods,shim):
    import torch
    torch.set_num_threads(1); stock,alt=mods; assert alt._narrow(32768,1024,8,16) and alt._narrow(2**21,1024,8,16) and not alt._narrow(2**21+1,1024,8,16)
    with ExitStack() as stack:
        from unittest.mock import patch
        load('parity_shim',shim).enable_interpreter_rne(stack)
        cases=((1,3,129,65),) if '--two-programs' in sys.argv else ((3,1,19,128),(5,3,19,128))
        for depth,nq,n,d in cases:
            gen=torch.Generator().manual_seed(5660+depth)
            def rand(shape,dt):return torch.randn(shape,generator=gen).to(dt).requires_grad_()
            q=rand((d,) if nq==1 else (3,1,d),torch.float32); p=rand((n,d),torch.float32 if nq==1 else torch.bfloat16); bs=[rand((n,d),torch.bfloat16) for _ in range(depth)]
            dy=rand((nq,n,d),torch.float32).detach()
            def run(m):
                y=m._BlockAttnRes.apply(q,p,1e-6,*bs); g=torch.autograd.grad(y,(p,q,*bs),dy)
                with torch.inference_mode(): assert torch.equal(y,m._BlockAttnRes.apply(q,p,1e-6,*bs))
                return (y,*g)
            a,b=map(run,mods)
            with patch.object(alt,'_narrow',return_value=False): c=run(alt)
            assert all(torch.isfinite(x).all() and torch.equal(x,y) and torch.equal(x,z) for x,y,z in zip(a,b,c,strict=True))
            print(json.dumps(dict(n=n,d=d,depth=depth,nq=nq,elements=sum(x.numel() for x in a),max_abs=0,forced_wide_max_abs=0)),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        mode=sys.argv[1]; assert mode in ('compile','interp'); tmp=Path(td)
        os.environ.update(TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1',TRITON_INTERPRET=str(int(mode=='interp')))
        mods=modules(tmp)
        if mode=='interp': parity(mods,Path(sys.argv[2]))
        else:
            for depth,nq,pdt in ((1,3,'bf16'),(3,3,'bf16'),(5,3,'bf16'),(6,1,'fp32'),(6,1,'bf16')):
                for stage in ('fwd','bwd'):
                    a,b=[build(m,stage,depth,nq,pdt,narrow) for m,narrow in zip(mods,(None,True))]
                    print(json.dumps(dict(depth=depth,nq=nq,partial=pdt,stage=stage,stock=a,bounded=b)),flush=True)
