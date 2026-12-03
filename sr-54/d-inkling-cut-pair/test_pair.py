"""Validate the numerical gate and cycle reduction on CPU; no device peak inference."""
import importlib.util
import pathlib
import torch
from torch._dynamo.backends.common import aot_autograd
from torch._functorch import config
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._functorch.aot_autograd import make_boxed_func
from torch._inductor.decomposition import select_decomp_table


def load(stem):
    p=pathlib.Path(__file__).parent/'job'/f'{stem}.py'; s=importlib.util.spec_from_file_location(stem,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


if __name__=='__main__':
    torch.set_num_threads(1)
    trial,cut,m=map(load,['cut_trial','inkling_mlp_cut','model'])
    seen=[]
    def partition(g,args,**kw):
        seen.append(config.activation_memory_budget)
        return min_cut_rematerialization_partition(g,args,compiler='inductor',**kw)
    backend=aot_autograd(fw_compiler=lambda g,args:make_boxed_func(g.forward),partition_fn=partition,decompositions=select_decomp_table())
    arms={k:torch.compile(m._mlp_and_sconv,backend=cut.scoped_backend(b,backend)) for k,b in [('A',1.),('B',.75)]}
    errors=trial.check_vjp(arms,'cpu',False); assert seen==[1.,.75] and max(errors)==0
    try: trial.check_vjp({'A':m._mlp_and_sconv,'B':lambda *xs: 2*m._mlp_and_sconv(*xs)},'cpu',False)
    except RuntimeError as e: assert 'relative L2 exceeds' in str(e)
    else: raise AssertionError('altered candidate passed')
    rows=[]
    for i in range(1,37):
        arm='ABBABAAB'[(i-1)%8]; rows.append((3,i,arm,2,120 if arm=='A' else 100,61 if arm=='A' else 55))
    s=trial.summarize(rows)[3];assert s['cycles']==2 and s['median_speedup']==1.2 and s['peak_gib']=={'A':61,'B':55} and s['order_speedup']==[1.2,1.2]
    print('AOT budgets:',seen,'output + 6 VJP relative errors:',errors,'; negative control rejected; two eligible timing cycles')
