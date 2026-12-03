"""Real CPU forward saved-storage census, excluding persistent parameter/input aliases. Not allocator peak."""
import importlib.util
import json
from pathlib import Path
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._functorch.aot_autograd import make_boxed_func
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table


def load(name):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).parent/'job'/f'{name}.py'); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def inventory(m, net, ids, cu, mx, fn, prefix, rng):
    m._MLP_POST=fn;net.c['checkpoint_prefix']=prefix;net.zero_grad(set_to_none=True);torch.random.set_rng_state(rng)
    def storage(t):return t.untyped_storage()._cdata
    persistent={storage(t) for t in [*net.parameters(),*net.buffers(),ids,cu]}
    held=[]
    def pack(t):
        held.append(t.detach());return held[-1]
    with torch.autograd.graph.saved_tensors_hooks(pack,lambda t:t):
        h=net.hidden(ids.flatten(),cu,mx)
    # Outer-hook observation only. Checkpoint internals that register nested hooks
    # are not counted; purpose is what autograd retains across end-of-forward.
    persistent.add(storage(h)); sizes={storage(t):t.untyped_storage().nbytes() for t in held if storage(t) not in persistent}
    h.float().square().mean().backward();return {'saved_references':len(held),'unique_nonpersistent_bytes':sum(sizes.values()),'storages':len(sizes)},h.detach(),[p.grad.detach().clone() if p.grad is not None else None for p in net.parameters()]


if __name__=='__main__':
    torch.manual_seed(54);torch.set_num_threads(1);m,cut=load('model'),load('inkling_mlp_cut')
    def partition(g,args,**kw): return min_cut_rematerialization_partition(g,args,compiler='inductor',**kw)
    backend=aot_autograd(fw_compiler=lambda g,args:make_boxed_func(g.forward),partition_fn=partition,decompositions=select_decomp_table());arms=[torch.compile(m._mlp_and_sconv,backend=cut.scoped_backend(b,backend),dynamic=False) for b in (1.,.75)]
    cfg=dict(m.CONFIG,vocab=97,hidden=64,inter=192,kv_heads=2,heads=4,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,loop_num_passes=1,loop_gate_rank=4,seq_len=128,bos_id=95,eos_id=96)
    net=m.Inkling2Mini(cfg);net.init_weights(54);ids=torch.randint(0,95,(2,64));ids[:,31]=96;cu,mx=m.doc_boundaries(ids,96);rng=torch.random.get_rng_state()
    for prefix in (0,2,6):
        a,b=[inventory(m,net,ids,cu,mx,fn,prefix,rng) for fn in arms]
        assert torch.equal(a[1],b[1]) and all((x is None and y is None) or (x is not None and y is not None and torch.equal(x,y)) for x,y in zip(a[2],b[2]))
        print(json.dumps({'prefix':prefix,'A':a[0],'B':b[0],'delta_bytes':a[0]['unique_nonpersistent_bytes']-b[0]['unique_nonpersistent_bytes']}),flush=True)
