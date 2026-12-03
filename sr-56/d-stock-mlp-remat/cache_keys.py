"""Does the installed AOTAutograd cache distinguish scoped activation budgets? No codegen."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import probe as p
import torch
from torch._functorch import config
from torch._functorch._aot_autograd.autograd_cache import autograd_cache_key
from torch._functorch._aot_autograd.schemas import AOTConfig
from torch._functorch.partitioners import min_cut_rematerialization_partition
from torch._inductor.decomposition import select_decomp_table


def backend(gm,inputs):
    # Reuse the identical Dynamo graph, arguments and compiler config. Only the
    # ambient partition budget changes. No mock cache or compiled artifacts.
    ac=AOTConfig(fw_compiler=None,bw_compiler=None,partition_fn=min_cut_rematerialization_partition,
                 decompositions=select_decomp_table(),num_params_buffers=0,aot_id=0,
                 keep_inference_input_mutations=False,dynamic_shapes=False)
    keys=[]; detail=[]
    for b in (1.,.75,.75,1.):
        with config.patch(activation_memory_budget=b):
            key,lines=autograd_cache_key(gm,inputs,ac,{})
        keys.append(key); detail.append(lines)
    assert keys[0]==keys[3] and keys[1]==keys[2] and keys[0]!=keys[1], keys
    diff=[(a.partition(':')[0],b.partition(':')[0]) for a,b in zip(detail[0],detail[1],strict=True) if a!=b]
    print(json.dumps(dict(torch=str(torch.__version__),n_inputs=len(inputs),keys=keys,differing_detail=diff)),flush=True)
    return gm.forward


if __name__=='__main__':
    torch.set_num_threads(1)
    torch.compile(p.fn,backend=backend,dynamic=False,fullgraph=True)(*p.inputs(128,64,False))
