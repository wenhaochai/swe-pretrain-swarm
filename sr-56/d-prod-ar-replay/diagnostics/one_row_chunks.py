"""Paired single-query forward: only change the width reduction used by partial RMS."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_padded_consumer import ar,stock,torch,enable_interpreter_rne,errors,ExitStack,patch,_ar1_padded_fwd,rms_norm_f32


class Chunked:
    def __getitem__(self,grid):
        return lambda *a,**kw: _ar1_padded_fwd[grid](*a,CHUNK_RSTD=True,**kw)


def probe(depth,anchors,consumer):
    n,d=129,1024; gen=torch.Generator().manual_seed(5657+depth)
    def normal(shape): return torch.randn(shape,generator=gen)
    def state(): return normal((n,d)).bfloat16().requires_grad_()
    p=state(); bs=[state() for _ in range(depth)]; direction=normal((d,)); w=torch.ones(d)
    for scale in (0.,.001,1.):
        q=direction*scale
        with ExitStack() as stack:
            enable_interpreter_rne(stack)
            raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); sr,sp=raw.grad_fn.saved_tensors[2:4]; sy=raw[0].detach()
            def cast(y): return rms_norm_f32(y,w,1e-6).bfloat16()
            def run(kernel):
                with patch.object(ar,'_ar1_fwd_kernel',kernel):
                    y=ar._BlockAttnRes1Fn.apply(p,q,None,1e-6,torch.float32,*bs)
                r,pr=y.grad_fn.saved_tensors[3:5]; y=y.detach()
                return dict(rstd=errors(sr,r),prob=errors(sp[:,:depth+1],pr),out=errors(sy,y),bf16=errors(cast(sy),cast(y)))
            baseline=run(_ar1_padded_fwd); chunked=run(Chunked())
        for k,v in baseline.items(): assert v==(consumer if k=='bf16' else anchors)[depth,scale]['padded'][k]
        print(json.dumps(dict(n=n,d=d,depth=depth,scale=scale,padded=baseline,chunked=chunked)),flush=True)


if __name__=='__main__':
    def load(name):
        rows=map(json.loads,Path(__file__).with_name(name).read_text().splitlines()); return {(r['depth'],r['scale']):r for r in rows}
    torch.set_num_threads(1)
    for depth in map(int,sys.argv[1:]): probe(depth,load('one_padded_vjp_results.jsonl'),load('one_padded_consumer_results.jsonl'))
