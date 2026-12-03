"""CPU Inductor only: prove the compiled callable, not call order, selects the budget."""
import json
import os
from pathlib import Path
import sys
import tempfile

# Start a clean on-disk compiler cache, then keep it for both backend orders.
os.environ['TORCHINDUCTOR_CACHE_DIR'] = tempfile.mkdtemp(prefix='sr56-scope-')
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '1'
sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe as p
import torch
from torch._functorch import config
from torch._inductor.compile_fx import compile_fx
from torch.autograd.graph import saved_tensors_hooks


def scoped(budget, calls, mode, fn=p.fn):
    def backend(gm, inputs):
        assert config.activation_memory_budget == 1.
        calls.append(budget)
        with config.patch(activation_memory_budget=budget):
            if mode=='inductor': return compile_fx(gm,inputs)
            from torch._dynamo.backends.common import aot_autograd
            from functools import partial
            from torch._functorch.partitioners import min_cut_rematerialization_partition
            from torch._functorch.aot_autograd import make_boxed_func
            from torch._inductor.decomposition import select_decomp_table
            def boxed(graph,_): return make_boxed_func(graph.forward)
            return aot_autograd(fw_compiler=boxed,bw_compiler=boxed,
                decompositions=select_decomp_table(),
                partition_fn=partial(min_cut_rematerialization_partition,compiler='inductor'))(gm,inputs)
    return torch.compile(fn,backend=backend,dynamic=False,fullgraph=True)


def main():
    torch.manual_seed(5657); torch.set_num_threads(1)
    mode=sys.argv[1] if len(sys.argv)>1 else 'inductor'
    assert mode in ('inductor','aot')
    xs = p.inputs(128,64,False); dy = torch.randn(128,64)
    key = lambda t: t.untyped_storage()._cdata
    by_budget = {}; baseline = None
    for order in [(1.,.75,.75,1.),(.75,1.,1.,.75)]:
        torch._dynamo.reset()  # keep disk caches; exercise reverse cold Dynamo order
        calls=[]; compiled = {b:scoped(b,calls,mode) for b in (1.,.75)}
        for b in order:
            saves={}
            def pack(t):
                saves[key(t)] = t.untyped_storage().nbytes(); return t.detach()
            with saved_tensors_hooks(pack,lambda t:t): y=compiled[b](*xs)
            assert config.activation_memory_budget==1.
            vals=(y.detach(),*torch.autograd.grad(y,xs[:6],dy))  # outside config patch
            assert config.activation_memory_budget==1. and all(v.isfinite().all() for v in vals)
            size=sum(n for k,n in saves.items() if k not in {key(y),*map(key,xs)})
            if b not in by_budget: by_budget[b]=(size,vals)
            assert size==by_budget[b][0] and all(torch.equal(v,r) for v,r in zip(vals,by_budget[b][1]))
            if baseline is None: baseline=vals
            err=[(v-r).abs().max().item() for v,r in zip(vals,baseline)]
            print(json.dumps(dict(order=order,budget=b,saved=size,max_abs=err,compiles=list(calls))),flush=True)
        assert calls==list(dict.fromkeys(order)), calls
    assert by_budget[.75][0]<by_budget[1.][0], 'no observed storage reduction'


if __name__=='__main__': main()
