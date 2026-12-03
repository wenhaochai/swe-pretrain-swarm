"""CPU counterfactual on the full stock attention-output operator. Remove only
sigmoid_backward from the Inductor decomposition table. Not a trainer change.
"""
import json
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from device_gate import model,torch,config
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table


def compiled(b,keep_native,events):
    def backend(gm,inputs):
        table=dict(select_decomp_table()); op=torch.ops.aten.sigmoid_backward.default
        assert op in table
        if keep_native: del table[op]
        def fw(g,_): return make_boxed_func(g.forward)
        def bw(g,_):
            events.append(sum(n.target==op for n in g.graph.nodes)); return make_boxed_func(g.forward)
        with config.patch(activation_memory_budget=b):
            return aot_autograd(fw_compiler=fw,bw_compiler=bw,decompositions=table,
                partition_fn=partial(min_cut_rematerialization_partition,compiler='inductor'))(gm,inputs)
    return torch.compile(model._attn_out_and_sconv,backend=backend,dynamic=False,fullgraph=True)


def main():
    torch.manual_seed(5657); torch.set_num_threads(1); n,d,h=768,1024,16
    xs=[torch.randn(n,h,d//h).bfloat16(),torch.randn(n,d).bfloat16(),torch.randn(d,d)*d**-.5,
        torch.randn(d,d)*d**-.5,torch.randn(4,1,d)]
    for x in xs: x.requires_grad_()
    seg=torch.arange(n)//(n//2); masks=[(seg[k:]==seg[:-k]).float()[:,None] for k in (1,2,3)]
    dy=torch.randn(n,d); backing=torch.empty(n,2*d); backing[:,::2]=dy
    def run(fn,cot):
        from torch.multiprocessing.reductions import StorageWeakRef
        key=lambda t:StorageWeakRef(t.untyped_storage()); saved={}
        exclude={key(t) for t in (*xs,*masks,cot)}
        def pack(t):
            saved[key(t)]=t.untyped_storage().nbytes(); return t.detach()
        with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t): y=fn(*xs,*masks)
        exclude.add(key(y)); size=sum(v for k,v in saved.items() if k not in exclude)
        return [v.detach() for v in (y,*torch.autograd.grad(y,xs,cot))],size
    for cot in (dy,backing[:,::2]):
        ref,_=run(model._attn_out_and_sconv,cot)
        for b in (1.,.875):
            for keep in (False,True):
                torch._dynamo.reset(); events=[]; (vals,size)=run(compiled(b,keep,events),cot)
                assert len(events)==1 and all(torch.isfinite(t).all() for t in vals)
                err=[(t.float()-r.float()) for t,r in zip(vals,ref,strict=True)]
                print(json.dumps(dict(budget=b,keep_native=keep,dy_stride=cot.stride(),sigmoid_backward_nodes=events[0],noninput_saved_bytes=size,
                    max_abs=[e.abs().max().item() for e in err],unequal=[e.count_nonzero().item() for e in err],
                    rel_l2=[e.double().norm().item()/max(r.double().norm().item(),1e-30) for e,r in zip(err,ref,strict=True)])),flush=True)


if __name__=='__main__': main()
