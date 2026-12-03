"""CPU FakeTensor AOT sensitivity to static lifetime of the five fp32 weights."""
import importlib.util
import json
import sys

# study.py uses argv[1] as the path to the trusted model.
spec = importlib.util.spec_from_file_location('base_study', sys.argv[2]); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
partition = m.min_cut_rematerialization_partition
for n in (32768,65536):
    for indices in ([],list(range(1,6))):
        def part(g, args, **kwargs):
            kwargs['static_lifetime_input_indices']=indices
            return partition(g,args,**kwargs)
        m.min_cut_rematerialization_partition=part
        for budget in (1.,.9,.75,.5):
            record={}
            with m.FakeTensorMode(),m.config.patch(activation_memory_budget=budget):
                x=m.inputs(n,1024,3072,True); y=m.compile_at(budget,record)(*x)
                m.torch.autograd.grad(y,x[:6],m.torch.empty_like(y))
            print(json.dumps({'tokens':n,'static_weights':bool(indices),'budget':budget,'saved_mib':record['saved_unique_bytes']/2**20,'intermediate_mib':record['non_input_non_output_unique_bytes']/2**20,'replayed':[a['role'] for a in record['bw_gemms'] if a['role']!='derivative']}),flush=True)
