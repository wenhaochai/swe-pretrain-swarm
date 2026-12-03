"""Run packed fixed-12 forward/backward through both wiring paths without CUDA."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    torch.set_num_threads(1)
    M = load('candidate', HERE/'recipe/model.py')
    B = load('baseline', HERE.parent/'ink12-fixed-macro-60m/recipe/model.py')
    cfg = dict(vocab=128,hidden=64,inter=192,layers=12,heads=4,kv_heads=2,head_dim=16,
               sliding_window_size=32,rel_extent=32,d_rel=16,loop_start=3,loop_end=9,
               loop_num_passes=1,n_layers_per_attn_res_block=3,unit_sconv=False,
               checkpoint_loop=True,split_checkpoint_loop=True,xsa_mode='none',depth_heads=1)
    ref,model = (mod.Inkling2Mini(cfg) for mod in (B,M))
    ref.init_weights(49); model.load_state_dict(ref.state_dict(),strict=True)
    torch.manual_seed(49)
    result=[]
    for lengths,grad in [([5,32,67],True),([2,32,15],False),([1,65],False)]:
        n=sum(lengths); ids=torch.randint(0,128,(n,)); cu=torch.tensor([0,*lengths]).cumsum(0,dtype=torch.int32)
        calls=[]; metadata=[]
        precompute=M.precompute_attn_bounds
        def bounds(ds,de,N,window,back,rel_ext,max_seqlen):
            assert (N,window,back,rel_ext,max_seqlen)==(n,32,grad,32,max(lengths))
            x=precompute(ds,de,N,window,back,rel_ext,max_seqlen);metadata.append(x);return x
        def dispatch(q,k,v,r,p,s,ds,de,slide,window,rel,bounds,split):
            sl,fl,meta=metadata[0]
            assert bounds is (sl if slide else fl) and split is (None if slide else meta)
            assert (bounds[1] is not None)==grad
            if not slide:
                far=meta[1]; expected=sum(max(0,l-rel) for l in lengths)
                assert (far is None)==(expected==0)
                if far is not None: assert far[0].numel()==expected
            calls.append(slide)
            return M.inkling_attn_ref(q,k,v,r,p,s,cu,slide,window,rel)
        with torch.set_grad_enabled(grad):
            ref.train(grad);model.train(grad)
            expected=ref.hidden(ids,cu,max(lengths)); upstream=torch.randn_like(expected)
            with patch.object(M,'_use_triton_kernels',return_value=True), patch.object(M,'precompute_attn_bounds',bounds), patch.object(M,'inkling_attn_fused',dispatch):
                out=model.hidden(ids,cu,max(lengths)); assert torch.equal(expected,out)
                if grad:
                    expected.backward(upstream);out.backward(upstream)
                    for (ka,a),(kb,b) in zip(ref.named_parameters(),model.named_parameters(),strict=True):
                        assert ka==kb and (a.grad is None)==(b.grad is None)
                        if a.grad is not None: assert torch.equal(a.grad,b.grad),ka
        assert len(metadata)==1 and calls==([True]*5+[False])*2
        result.append(dict(lengths=lengths,gradient=grad,layers=len(calls),far_rows=sum(max(0,l-32) for l in lengths)))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
