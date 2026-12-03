"""Check gradient layout across the compiled MLP consumer (CPU, not CUDA Inductor)."""
import importlib.util
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint

path=Path(__file__).resolve().parents[1]/'d-stock-bwd-tiles/job/model.py'
s=importlib.util.spec_from_file_location('consumer_model',path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
torch.set_num_threads(1); torch.manual_seed(5657)
n,d,i=39,32,96
# Stand-in for just the stock AttnRes FP32 output storage. The consumer is the actual MLP.
packed=torch.randn(1,n,d,requires_grad=True)
weights=[(torch.randn(sh)*.1).requires_grad_() for sh in [(d,),(i,d),(i,d),(d,i),(4,1,d)]]
seg=torch.arange(n)//7; masks=[(seg[k:]==seg[:-k])[:,None] for k in (1,2,3)]; dy=torch.randn(n,d)


def run(consumer,squeeze,ckpt):
    h=packed.squeeze(0) if squeeze else packed[0]
    args=(h,*weights,*masks,4.,25.,1e-6)
    y=checkpoint(consumer,*args,use_reentrant=False) if ckpt else consumer(*args)
    # Request both ends of the view in one VJP. Keeping both tensors live
    # means allocator address reuse cannot look like storage aliasing.
    gh,gpacked,*gw=torch.autograd.grad(y,[h,packed,*weights],dy)
    assert gh.shape==(n,d) and gh.dtype==torch.float32 and gh.is_contiguous()
    assert gpacked.is_contiguous() and (gh.data_ptr()==gpacked.data_ptr())==squeeze
    return [y,gh,gpacked,*gw]


if __name__=='__main__':
    for backend,fn in [('eager',m._mlp_and_sconv),('aot_eager',torch.compile(m._mlp_and_sconv,backend='aot_eager',fullgraph=True))]:
        for ckpt in (False,True):
            ref=run(fn,False,ckpt); out=run(fn,True,ckpt)
            assert all(torch.equal(a,b) and torch.isfinite(a).all() for a,b in zip(ref,out))
            print(backend,'checkpoint',ckpt,'upstream stride',ref[1].stride(),'stock/squeeze aliases: False/True;',len(ref),'exact tensors',flush=True)
