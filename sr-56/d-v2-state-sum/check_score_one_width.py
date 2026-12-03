"""Production-width single-query no-grad parity and grad-enabled fallback, synthetic data only."""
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
from score_one import build
from check_parity import enable_interpreter_rne


def run(tmp,st):
    alt=build(tmp);torch.set_num_threads(1);enable_interpreter_rne(st);g=torch.Generator().manual_seed(5696);bf=torch.bfloat16;fp=torch.float32;n,d=7,1024
    def rand(shape,dt):return torch.randn(shape,generator=g).to(dt).requires_grad_()
    for m in (stock,alt):st.enter_context(patch.object(m,'_use_triton',return_value=True));st.enter_context(patch.object(m,'_rows_per_cta',return_value=4))
    for depth in range(5):
        for dt in (bf,fp):
            bs=[rand((n,d),bf) for _ in range(depth)];p=rand((n,d),dt);q=rand((d,),fp);w=rand((d,),fp);dy=rand((n,d),bf).detach();args=(bs,p,q,w,1e-6,bf);calls=[];fn=alt._score_one_kernel
            class Trace:
                def __getitem__(self,grid):calls.append(list(grid));return fn[grid]
            with patch.object(alt,'_score_one_kernel',Trace()):
                count=0
                for mode in ('grad','no_grad','inference'):
                    vals=[]
                    with {'grad':torch.enable_grad,'no_grad':torch.no_grad,'inference':torch.inference_mode}[mode]():
                        for m in (stock,alt):
                            y=m.block_attn_res_rms_norm(*args);vals.append((y.detach(),*torch.autograd.grad(y,(p,q,w,*bs),dy)) if mode=='grad' else (y,))
                    for a,b in zip(*vals,strict=True):
                        assert a.dtype==b.dtype and a.shape==b.shape and torch.isfinite(a).all() and torch.equal(a.view(torch.uint8),b.view(torch.uint8));count+=a.numel()
                    assert len(calls)=={'grad':0,'no_grad':1,'inference':2}[mode]
                assert calls==[[2],[2]];print(json.dumps(dict(depth=depth,partial=str(dt),exact=count)),flush=True)


with tempfile.TemporaryDirectory() as t,ExitStack() as st:run(Path(t),st)
