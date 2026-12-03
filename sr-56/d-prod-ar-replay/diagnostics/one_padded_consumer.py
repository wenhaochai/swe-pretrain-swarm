"""Does a D1024 single-query forward difference survive stock RMSNorm and BF16?"""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_padded_vjp import ar,stock,torch,enable_interpreter_rne,errors,ExitStack,patch,_ar1_padded_fwd
from model import rms_norm_f32


def probe(depth):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16()
    p=state(); bs=[state() for _ in range(depth)]; direction=normal((d,)); w=torch.ones(d)
    with torch.no_grad(),ExitStack() as stack:
        enable_interpreter_rne(stack); stack.enter_context(patch.object(ar,'_use_triton',lambda *a:True))
        for scale in (0.,.001,1.):
            q=direction*scale; a=stock.block_attn_res(bs,p,q,1e-6); b=ar.block_attn_res(bs,p,q,1e-6)
            with patch.object(ar,'_ar1_fwd_kernel',_ar1_padded_fwd): c=ar.block_attn_res(bs,p,q,1e-6)
            def measure(y):
                x1=rms_norm_f32(a,w,1e-6); y1=rms_norm_f32(y,w,1e-6)
                return dict(out=errors(a,y),norm=errors(x1,y1),bf16=errors(x1.bfloat16(),y1.bfloat16()))
            print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,original=measure(b),padded=measure(c))),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for depth in (0,1,2,4): probe(depth)
