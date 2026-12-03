"""Check the one-line squeeze candidate's storage aliasing, VJPs and trajectory."""
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
from contextlib import ExitStack
from unittest.mock import patch
import sys

root=Path(__file__).resolve().parent
s=spec_from_file_location('check',root/'check.py'); c=module_from_spec(s); sys.modules[s.name]=c; s.loader.exec_module(c)
t=c.t
new=c.load('single_view',root/'single_view.py')


def check(width):
    t.manual_seed(5657); n=17; depth=2
    for dtype in (t.bfloat16,t.float32):
        orig=[t.randn(n,width,dtype=t.bfloat16) for _ in range(depth)]+[t.randn(n,width,dtype=dtype),t.randn(width)]
        for strided in (False,True):
            dy=t.randn(n,width*2)[:,::2] if strided else t.randn(n,width)
            runs=[]
            for m in (c.stock,new):
                ptr=[]; real=c.stock._BlockAttnRes.backward
                def observe(ctx,g):
                    ptr.append((g.data_ptr()==dy.data_ptr(),g.is_contiguous()));return real(ctx,g)
                leaves=[x.detach().requires_grad_() for x in orig]
                with ExitStack() as ctx:
                    c.f.enable_interpreter_rne(ctx);ctx.enter_context(patch.object(c.stock._BlockAttnRes,'backward',staticmethod(observe)))
                    y=m.block_attn_res(leaves[:depth],leaves[-2],leaves[-1],1e-6)
                    runs.append((y,t.autograd.grad(y,leaves,dy),ptr))
            (a,ga,pa),(b,gb,pb)=runs
            assert t.equal(a,b) and all(t.equal(x,y) and t.isfinite(x).all() for x,y in zip(ga,gb))
            assert pa==[(False,True)] and pb==[(True,not strided)],(pa,pb)
            print(width,dtype,'strided',strided,'stock vs squeeze (aliases upstream, contiguous)',pa,pb,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        items=c.f.windows('/data/train/sessions.jsonl.gz',40,9); rows=[]
        for m in (c.stock,new):
            with patch.object(c.f.M,'_fused_block_attn_res',m.block_attn_res):rows.append(c.f.run('stock',5657,items,3))
        assert rows[0]==rows[1];print('three-update NLL/BPB max difference 0',flush=True)
    else: check(1024)
