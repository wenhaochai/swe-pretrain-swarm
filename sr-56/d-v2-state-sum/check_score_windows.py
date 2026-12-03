"""Drive the mounted token_bits and v2 logits with an interpreted three-query operator only."""
from contextlib import ExitStack, nullcontext
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),'/opt/start/data_ref','/task',str(Path(sys.argv[1]).resolve())]
import numpy as np
import torch
import model as M
from nanotb.bpb import token_bits
from check_parity import enable_interpreter_rne
from score_only import build


def run(tmp):
    stock=M._IAR2;alt=build(tmp);torch.manual_seed(5685);torch.set_num_threads(1);c=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=64,eos_id=127)
    net=M.Inkling2Mini(c);net.init_weights(5685);net.eval();assert c['layers']==12
    with torch.no_grad():
        for name,p in net.named_parameters():
            if 'query' in name:p.normal_(std=.04)
    ids=list(range(1,32));ids[7]=ids[18]=127
    def arm(m,inference):
        wrapper=M._M(net,None,torch.device('cpu'),64);lg=[];calls=[];kernel=m._ar_nq_fwd_kernel if m is stock else m._score_only_kernel
        class Trace:
            def __getitem__(self,grid):
                def launch(*args,**kw):
                    calls.append([kw['NB'],torch.is_inference_mode_enabled()]);return kernel[grid](*args,**kw)
                return launch
        orig=m.block_attn_res_rms_norm_3way
        def three(*args,**kw):
            with patch.object(m,'_use_triton',return_value=True):return orig(*args,**kw)
        logits=wrapper.logits
        def capture(ids):
            out=logits(ids);lg.append(out.detach().clone());return out
        with ExitStack() as st:
            enable_interpreter_rne(st);st.enter_context(patch.object(M,'_fused_ar',return_value=True));st.enter_context(patch.object(M,'_IAR2',m));st.enter_context(patch.object(m,'block_attn_res_rms_norm_3way',three));st.enter_context(patch.object(m,'_ar_nq_fwd_kernel' if m is stock else '_score_only_kernel',Trace()));st.enter_context(patch.object(wrapper,'logits',capture));st.enter_context(torch.inference_mode() if inference else nullcontext());bits=token_bits(wrapper,ids,'cpu',max_window=16)
        assert [y.shape for y in lg]==[(1,16,128),(1,16,128),(1,15,128)] and calls==[[d,inference] for _ in lg for d in (1,3)] and np.isnan(bits[0]) and np.isfinite(bits[1:]).all();return lg,bits
    ref,rb=arm(stock,False)
    for m,inf in [(alt,False),(stock,True),(alt,True)]:
        ys,bits=arm(m,inf);assert np.array_equal(bits[1:],rb[1:]) and all(torch.isfinite(y).all() and torch.equal(y.view(torch.int32),r.view(torch.int32)) for y,r in zip(ys,ref,strict=True));print(json.dumps(dict(arm='stock' if m is stock else 'output_only',inference=inf,windows=[y.size(1) for y in ys],exact_logits=sum(y.numel() for y in ys),exact_token_bits=len(bits)-1,three_query_calls=2*len(ys))),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
