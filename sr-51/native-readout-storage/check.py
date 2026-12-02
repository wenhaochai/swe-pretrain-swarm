"""CPU SDPA readout equivalence check. Argument: NEW results JSON path."""
from importlib.util import module_from_spec,spec_from_file_location
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

root=Path(__file__).resolve().parent
sys.path.insert(0,'/task')
from nanotb import bpb


def load(name,path):
    spec=spec_from_file_location(name,path);m=module_from_spec(spec);spec.loader.exec_module(m);return m


class CPU:
    def flash_attn_varlen_func(self,q,k,v,cu,cv,m,n,causal):
        assert torch.equal(cu,cv) and causal
        out=[]
        for a,b in zip(cu.tolist(),cu.tolist()[1:]):
            out.append(F.scaled_dot_product_attention(*(z[a:b].transpose(0,1) for z in (q,k,v)),is_causal=True).transpose(0,1))
        return torch.cat(out)


@torch.inference_mode()
def check(vocab,ctx,length,batch):
    c=dict(old.CONFIG,vocab=vocab,hidden=64,heads=4,kv_heads=4,head_dim=16,layers=2,inter=160,seq_len=ctx)
    net=old.Qwen3(c);net.init_weights(51);net.eval();old._FA3=CPU();ref=old._M(net,None,'cpu',ctx);test=new._M(net,None,'cpu',ctx)
    x=torch.randint(vocab,(batch,length),generator=torch.Generator().manual_seed(83));
    if vocab>old.EOS_ID:x[:,11]=old.EOS_ID
    a=ref.logits(x);b=test.logits(x);assert a.dtype==torch.float32 and b.dtype==torch.bfloat16 and torch.equal(a,b.float())
    sizes=[z.numel()*z.element_size() for z in (a,b)];del a,b
    ids=x[0].tolist();bits=[]
    for obj in (ref,test):bits.append(bpb.token_bits(obj,ids,'cpu',max_window=min(ctx,97)))
    assert np.array_equal(bits[0],bits[1],equal_nan=True) and np.isfinite(bits[0][1:]).all()
    probe=bpb.stateless_probe_init(test,ids,'cpu',max_window=65);interleave=test.logits(x[:1,:37].flip((1,)));del interleave
    stat=bpb.stateless_probe_check(test,probe,'cpu');causal=bpb.causal_check(test,ids,'cpu',max_window=65)
    assert causal['ok'] and stat['ok'] and causal['max_diff']==stat['max_diff']==0
    return dict(vocab=vocab,context=ctx,batch=batch,input_length=length,bytes_fp32_bf16=sizes,exact_logits=True,exact_bits=len(ids)-1,causal_max_diff=causal['max_diff'],stateless_max_diff=stat['max_diff'])


if __name__=='__main__':
    torch.set_num_threads(3);old=load('baseline',root.parent/'native32k-stock/recipe/model.py');new=load('candidate',root/'recipe/model.py');rows=[check(128256,192,150,2),check(256,2113,2113,2)]
    with Path(sys.argv[1]).open('x') as f:json.dump(dict(device='cpu',cases=rows,full_window_output_bytes=[32768*128256*b for b in (4,2)]),f,indent=2);f.write('\n')
    print(rows)
