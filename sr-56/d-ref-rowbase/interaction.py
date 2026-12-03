"""Does the backward row-offset effect depend on the tiles-4 schedule? Matched 2x2 comparisons."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from backward_only import modules
from probe_row import build,load


def compile_four(mods):
    old=[json.loads(l) for l in (here/'backward_resources.jsonl').read_text().splitlines()]; assert len(old)==15
    for r in old:
        pair=[build(m,'bwd',r['depth'],r['nq'],r['partial'],na,True,4) for m,na in zip(mods,(None,True))]
        def nonnop(s):return s['instructions']-s['opcodes'].get('NOP',0)
        def effect(a,b):return [nonnop(b)-nonnop(a),b['registers']-a['registers']]
        a,b=pair; e4=effect(a,b); e16=effect(r['stock'],r['bounded'])
        print(json.dumps(dict(depth=r['depth'],nq=r['nq'],partial=r['partial'],calls=r['calls'],wide4=a,narrow4=b,
                              delta4=e4,delta16=e16,interaction=[x-y for x,y in zip(e4,e16)])),flush=True)


def parity(mods,shim):
    import torch
    torch.set_num_threads(1)
    with ExitStack() as stack:
        load('parity_shim',shim).enable_interpreter_rne(stack)
        for depth,nq in ((1,3),(3,1)):
            n,d=137,65; gen=torch.Generator().manual_seed(5658+nq)
            def rand(shape,dtype):return torch.randn(shape,generator=gen).to(dtype).requires_grad_()
            p=rand((n,d),torch.float32 if nq==1 else torch.bfloat16); q=rand((d,) if nq==1 else (3,1,d),torch.float32)
            bs=[rand((n,d),torch.bfloat16) for _ in range(depth)]; dy=rand((nq,n,d),torch.float32).detach()
            def run(m,t):
                with patch.object(m,'BWD_TILES',t):
                    y=m._BlockAttnRes.apply(q,p,1e-6,*bs); grads=torch.autograd.grad(y,(q,p,*bs),dy)
                    with torch.inference_mode(): assert torch.equal(y,m._BlockAttnRes.apply(q,p,1e-6,*bs))
                    result=(grads[0],y.detach(),*grads[1:]); assert all(torch.isfinite(x).all() for x in result); return result
            wide16,narrow16,wide4,narrow4=[run(m,t) for t in (16,4) for m in mods]
            def exact(a,b):return all(torch.equal(x,y) for x,y in zip(a,b,strict=True))
            assert exact(wide16,narrow16) and exact(wide4,narrow4) and exact(wide16[1:],wide4[1:])
            delta=wide4[0]-wide16[0]; assert torch.equal(delta,narrow4[0]-narrow16[0]); rel=(delta.reshape(nq,-1).norm(dim=1)/wide16[0].reshape(nq,-1).norm(dim=1)).max().item(); assert rel<=1e-5
            print(json.dumps(dict(depth=depth,nq=nq,n=n,d=d,elements_per_arm=sum(x.numel() for x in wide16),
                                  address_max_abs=0,query_tile_changed=int(delta.count_nonzero()),tile_max_query_rel_l2=rel,query_interaction_max_abs=0)),flush=True)


if __name__=='__main__':
    mode=sys.argv[1]; assert mode in ('compile','interp')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);os.environ.update(TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_INTERPRET=str(int(mode=='interp')),TRITON_DUMP_PTXAS_LOG='1'); mods=modules(tmp)
        if mode=='compile': compile_four(mods)
        else: parity(mods,Path(sys.argv[2]))
