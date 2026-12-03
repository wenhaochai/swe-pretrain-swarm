"""Does the prior D1024 mix discrepancy survive the actual Q/K/V projection-input cast?"""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from three_mix_vjp import ar,stock,torch,errors,patch,enable_interpreter_rne,ExitStack
from model import rms_norm_f32


def probe(depth):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    p=normal((n,d)).bfloat16(); bs=[normal((n,d)).bfloat16() for _ in range(depth)]; direction=normal((3,1,d))
    # Production unit weights at initialization; synthetic queries, not learned weights.
    w=torch.ones(d)
    with torch.no_grad(),ExitStack() as stack:
        enable_interpreter_rne(stack); stack.enter_context(patch.object(ar,'_use_triton',lambda *a:True))
        for scale in (0.,.001,1.):
            q=direction*scale
            a=stock.block_attn_res(bs,p,q,1e-6); b=ar.block_attn_res(bs,p,q,1e-6)
            row=[]
            for x,y in zip(a,b,strict=True):
                ax=rms_norm_f32(x,w,1e-6); by=rms_norm_f32(y,w,1e-6)
                row.append(dict(raw=errors(x,y),norm=errors(ax,by),bf16=errors(ax.to(p.dtype),by.to(p.dtype))))
            print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,qkv=row)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1); probe(int(sys.argv[1]))
