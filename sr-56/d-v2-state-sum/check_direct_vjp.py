"""Run direct-store inside v2's real NQ backward, not just on random scratch."""
from contextlib import ExitStack
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent
os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),str(here/'job')]
import torch
import inkling_attnres_v2 as staged
import fused_copy


def integrated(tmp):
    source=Path('/opt/start/data_ref/inkling_attnres_v2.py').read_bytes()
    assert hashlib.sha256(source).hexdigest()=='ee6c0c45801e07b1ca6df878ad72e8f4d16815fa8465684938cd48d340ca1533'
    s=source.decode();start=s.index('            for src, dst in zip(scratch.unbind(0), outputs):');end=s.index('        dp, *dbs = outputs',start);old=s[start:end]
    new='            if nq == 3 and nb in (1,3):\n                direct_store(scratch,[dst[start:start+length] for dst in outputs],length)\n            else:\n'+''.join('    '+line for line in old.splitlines(keepends=True))
    p=tmp/'ar_direct.py';p.write_text(s[:start]+new+s[end:]);spec=importlib.util.spec_from_file_location('ar_direct',p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);m.direct_store=fused_copy.run;return m


def run(tmp,shim):
    sys.path.append(str(shim));from check_parity import enable_interpreter_rne
    direct=integrated(tmp);torch.set_num_threads(1);g=torch.Generator().manual_seed(5680)
    def rand(shape,dt):return torch.randn(shape,generator=g).to(dt).requires_grad_()
    for nb,d,pdt in ((1,1024,torch.bfloat16),(3,1024,torch.bfloat16),(2,65,torch.float32)):
        n=19;p=rand((n,d),pdt);q=rand((3,d),torch.float32);w=rand((3,d),torch.float32);bs=[rand((n,d),torch.bfloat16) for _ in range(nb)];args=(p,q,w,1e-6,torch.bfloat16,*bs);dy=rand((n,3,d),torch.bfloat16).transpose(0,1).detach()
        def eval_arm(m):
            y=m._BlockAttnResNQFn.apply(*args);v=torch.autograd.grad(y,(p,q,w,*bs),dy)
            with torch.inference_mode():yi=m._BlockAttnResNQFn.apply(*args)
            assert torch.equal(y.detach(),yi);return (y.detach(),*v)
        offsets=[]
        def capture(x,ys,length):
            offsets.append((length,[y.storage_offset() for y in ys]));fused_copy.run(x,ys,length)
        with ExitStack() as st:
            enable_interpreter_rne(st)
            for m in (direct,staged):
                st.enter_context(patch.object(m,'_NQ_SCRATCH_BYTES',(nb+1)*3*8*d*4));st.enter_context(patch.object(m,'_rows_per_cta',return_value=4))
            st.enter_context(patch.object(direct,'direct_store',capture));st.enter_context(patch.object(staged,'BATCH_STATE_SUM',False));base=eval_arm(staged)
            staged.BATCH_STATE_SUM=True;batch=eval_arm(staged);actual=eval_arm(direct)
        assert offsets==([(k,[i*d]*(nb+1)) for i,k in ((0,8),(8,8),(16,3))] if nb in (1,3) else [])
        for a,b,c in zip(base,batch,actual,strict=True):
            bits=torch.int32 if a.dtype==torch.float32 else torch.int16
            assert torch.isfinite(a).all() and all(torch.equal(a.view(bits),v.view(bits)) for v in (b,c))
        print(json.dumps(dict(depth=nb,n=n,d=d,rows_per_cta=4,exact_per_arm=sum(a.numel() for a in base),direct_calls=len(offsets),starts=[v[0]//d for _,v in offsets])),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as t:run(Path(t),Path(sys.argv[1]))
