"""Dynamo+AOT CPU backend test of scope, shape recompilation and exact outputs/VJPs."""
import importlib.util
from pathlib import Path
import sys
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._functorch import config
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._functorch.aot_autograd import make_boxed_func
from torch._inductor.decomposition import select_decomp_table


def load(path, name):
    s=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def main():
    torch.manual_seed(54); torch.set_num_threads(1)
    m=load(sys.argv[1], 'detached_model'); patch=load(Path(__file__).with_name('inkling_mlp_cut.py'), 'cut')
    original=config.activation_memory_budget
    cuts=[]
    def part(graph,args,**kw):
        cuts.append(config.activation_memory_budget)
        return min_cut_rematerialization_partition(graph,args,compiler='inductor',**kw)
    aot=aot_autograd(fw_compiler=lambda gm,args:make_boxed_func(gm.forward), partition_fn=part, decompositions=select_decomp_table())
    opt=torch.compile(m._mlp_and_sconv, backend=patch.scoped_backend(.75,aot), fullgraph=True, dynamic=False)
    for n in [17,32,17]:
        d,i=32,96; seg=torch.arange(n)//5
        x=[torch.randn(shape,requires_grad=True) for shape in ((n,d),(d,),(i,d),(i,d),(d,i),(4,1,d))]
        args=x+[(seg[k:]==seg[:-k]).float().unsqueeze(1) for k in [1,2,3]]+[4.,25.,1.e-6];dv=torch.randn_like(x[0]); refs=m._mlp_and_sconv(*args); y=opt(*args)
        assert config.activation_memory_budget==original
        refs=(refs,*torch.autograd.grad(refs,x,dv)); vals=(y,*torch.autograd.grad(y,x,dv))
        assert all(torch.equal(a,b) for a,b in zip(refs,vals)); assert config.activation_memory_budget==original
    assert cuts==[.75,.75],cuts
    def bad(*a,**kw):
        assert config.activation_memory_budget==.5; raise RuntimeError('injected backend failure')
    try: patch.scoped_backend(.5,bad)(None,[])
    except RuntimeError as e: assert str(e)=='injected backend failure'
    else: raise AssertionError('negative control did not raise')
    assert config.activation_memory_budget==original
    print('scoped cuts:',cuts,'; eager logits and 6 VJPs exact for each shape; exception restored budget',original)

if __name__=='__main__': main()
