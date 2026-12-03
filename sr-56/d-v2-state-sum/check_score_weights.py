"""Trace wrapper stacks and verify separate-pointer norm weights, including strided fallback."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),'/opt/start/data_ref',str(Path(sys.argv[1]).resolve())]
import torch
import inkling_attnres_v2 as stock
from score_weights import unpacked
from check_parity import enable_interpreter_rne


def run(tmp):
    alt=unpacked(tmp);torch.set_num_threads(1);gen=torch.Generator().manual_seed(5687);d=1024;n=7
    def rand(shape,dtype):return torch.randn(shape,generator=gen).to(dtype)
    with ExitStack() as st:
        enable_interpreter_rne(st)
        for m in (stock,alt):st.enter_context(patch.object(m,'_use_triton',return_value=True))
        for nb in (1,3):
            bf=torch.bfloat16;fp=torch.float32;p=rand((n,d),bf);bs=[rand((n,d),bf) for _ in range(nb)];q=rand((3,1,d),fp)
            for stride in (1,2):
                ws=[rand((d*stride+1,),fp)[1::stride] for _ in range(3)];args=(bs,p,q,*ws,1.e-6,bf)
                for ctx in (torch.no_grad,torch.inference_mode,torch.enable_grad):
                    count=[];outs=[]
                    for m in (stock,alt):
                        with ctx(),patch.object(torch,'stack',wraps=torch.stack) as stack:
                            outs.append(m.block_attn_res_rms_norm_3way(*args));count.append(stack.call_count)
                    assert count==[1,int(stride!=1 or ctx is torch.enable_grad)],count
                    for a,b in zip(*outs,strict=True):assert torch.isfinite(a).all() and torch.equal(a.view(torch.int16),b.view(torch.int16))
                    print(json.dumps(dict(depth=nb,context=ctx.__name__,weight_stride=stride,stacks=count,exact=3*n*d)),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
