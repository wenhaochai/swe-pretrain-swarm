"""Attribute CPU allocation for the stack in each three-query AttnRes backward.
Synthetic reduced 12-layer model; these bytes are NOT device peak memory.
"""
from contextlib import ExitStack
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from unittest.mock import patch
import sys

spec=spec_from_file_location('check', Path(__file__).with_name('check.py'))
c=module_from_spec(spec); sys.modules[spec.name]=c; spec.loader.exec_module(c)
t=c.t


def run(mod, policy):
    cfg=dict(c.f.M.CONFIG, loop_num_passes=1, hidden=32, inter=48, heads=2, kv_heads=1,
             head_dim=16, d_rel=4, rel_extent=16, sliding_window_size=16, vocab=256,
             checkpoint_loop=policy!='off',split_checkpoint_loop=policy=='split')
    seed=5657; t.manual_seed(seed); net=c.f.M.Inkling2Mini(cfg); net.init_weights(seed)
    ids=t.randint(256,(40,)); full_in=[]; branch_ptrs=[]
    orig=mod._BlockAttnRes.backward
    def observe(ctx,*g):
        if ctx.meta[0]==3:
            branch_ptrs.append(tuple(x.is_contiguous() for x in g))
            full_in.append(g[0].numel()*g[0].element_size() if len(g)==1 else sum(x.numel()*x.element_size() for x in g))
        return orig(ctx,*g)
    # Torch's UnbindBackward0 is also used elsewhere. Match all three source
    # shapes to the exact full-attention cotangents rather than total stack calls.
    with ExitStack() as stack:
        c.f.enable_interpreter_rne(stack)
        stack.enter_context(patch.object(c.f.M,'_BLOCK_AR',mod.block_attn_res))
        stack.enter_context(patch.object(mod._BlockAttnRes,'backward',staticmethod(observe)))
        loss=c.f.loss(net,(ids,17))
        # Only keep events for stack ops; profiling interpreter internals can be huge.
        from torch.utils._python_dispatch import TorchDispatchMode
        class Measure(TorchDispatchMode):
            def __init__(self): self.bytes=[]
            def __torch_dispatch__(self,func,types,args=(),kwargs=None):
                y=func(*args,**(kwargs or {}))
                if func==t.ops.aten.stack.default and len(args[0])==3 and all(
                        tuple(x.shape)==(39,32) and x.dtype==t.float32 for x in args[0]):
                    ptr=y.untyped_storage().data_ptr()
                    assert ptr not in [x.untyped_storage().data_ptr() for x in args[0]]
                    self.bytes.append(y.untyped_storage().nbytes())
                return y
        with Measure() as meter: loss.backward()
    grads={k:p.grad.detach().clone() for k,p in net.named_parameters() if p.grad is not None}
    return loss.item(), grads, meter.bytes, full_in, branch_ptrs


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('policy',choices=['off','split','whole']); a=p.parse_args()
    s,b=(run(m,a.policy) for m in (c.stock,c.new))
    size=3*39*32*4
    assert s[2]==[size,size] and b[2]==[], (s[2],b[2])
    assert s[3]==b[3]==[size,size] and s[4]==[(True,)]*2 and b[4]==[(True,)*3]*2
    assert s[0]==b[0] and s[1].keys()==b[1].keys() and all(t.equal(g,b[1][k]) and t.isfinite(g).all() for k,g in s[1].items())
    print(a.policy,'stack storage bytes',s[2],b[2],'exact loss',s[0],'and parameter gradients',len(s[1]),flush=True)
