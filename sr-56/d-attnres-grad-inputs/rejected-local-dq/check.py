"""CPU-only Triton interpreter, synthetic N=137, D=1024; no data files."""
import os, runpy
from pathlib import Path
from unittest.mock import patch
os.environ.update(TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='')
load = runpy.run_path(str(Path(__file__).with_name('compile.py')))['load']
import torch
import triton.language as tl
import triton.runtime.interpreter as it

# Match GPU default rounding for this particular cast (3.6 interpreter truncates).
original = it._convert_float
def rne(x, src, dst, mode):
    if src == tl.float32 and dst == tl.bfloat16 and mode is None:
        return torch.from_numpy(x.copy()).to(torch.bfloat16).view(torch.uint16).numpy()
    return original(x,src,dst,mode)

torch.manual_seed(5657)
torch.set_num_threads(1)
stock, local, chunk = map(load, ('stock','local','chunk'))
for nq,tiles in [(3,4),(1,16)]:
    nb,n,d=4,137,1024
    p=torch.randn(n,d).to(torch.float32 if nq==1 else torch.bfloat16)
    q=torch.randn((d,) if nq==1 else (nq,1,d))
    inputs=[q,p,*[torch.randn(n,d).bfloat16() for _ in range(nb)]]
    dy=torch.randn(nq,n,d)
    def apply(mod):
        mod.BWD_TILES=tiles
        leaves=[x.detach().requires_grad_() for x in inputs]
        y=mod._BlockAttnRes.apply(*leaves[:2],1e-6,*leaves[2:])
        return [y.detach(),*torch.autograd.grad(y,leaves,dy)]
    with patch.object(it,'_convert_float',rne):
        ref=apply(stock)
        assert all(t.isfinite().all() and t.norm()>0 for t in ref)
        for mod in (local,chunk):
            result=apply(mod)
            err=[(x.float()-y.float()).abs().max().item() for x,y in zip(ref,result)]
            print(mod.__name__,nq,tiles,'max_abs [forward,dQ,dP,*dS]',err,flush=True)
            assert all(torch.equal(x,y) for x,y in zip(ref,result))
