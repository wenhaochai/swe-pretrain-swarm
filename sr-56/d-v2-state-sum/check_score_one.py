"""Count live single-query scorer routes in reduced v2 windows, comparing exact logits and bits."""
from collections import Counter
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
from score_one import build


def run(tmp):
    stock=M._IAR2;alt=build(tmp);torch.manual_seed(5695);torch.set_num_threads(1);c=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=64,eos_id=127);net=M.Inkling2Mini(c);net.init_weights(5695);net.eval()
    with torch.no_grad():
        for name,p in net.named_parameters():
            if 'query' in name:p.normal_(std=.04)
    ids=list(range(1,16));ids[5]=127
    def arm(m,inf):
        wrapper=M._M(net,None,torch.device('cpu'),64);lg=[];calls=[];orig=m.block_attn_res_rms_norm;logits=wrapper.logits;key='_ar1_fwd_kernel' if m is stock else '_score_one_kernel';k=getattr(m,key)
        def one(bs,p,q,w,eps,dt):
            with patch.object(m,'_use_triton',return_value=q is not None):return orig(bs,p,q,w,eps,dt)
        class Trace:
            def __getitem__(self,grid):
                def launch(*a,**kw):
                    assert not torch.is_grad_enabled() and torch.is_inference_mode_enabled()==inf and kw['FUSE_LN'];calls.append((a[0].shape[0],kw['NB']));return k[grid](*a,**kw)
                return launch
        def capture(ids):
            y=logits(ids);lg.append(y.detach().clone());return y
        with ExitStack() as st:
            enable_interpreter_rne(st);st.enter_context(patch.object(M,'_fused_ar',return_value=True));st.enter_context(patch.object(M,'_IAR2',m));st.enter_context(patch.object(m,'block_attn_res_rms_norm',one));st.enter_context(patch.object(m,key,Trace()));st.enter_context(patch.object(wrapper,'logits',capture));st.enter_context(torch.inference_mode() if inf else nullcontext());bits=token_bits(wrapper,ids,'cpu',max_window=12)
        assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all() and calls;return lg,bits,calls
    base,b0,c0=arm(stock,False)
    for m,inf in ((alt,False),(alt,True)):
        ys,bits,calls=arm(m,inf);assert calls==c0 and np.array_equal(bits[1:],b0[1:]);assert all(torch.isfinite(y).all() and torch.equal(y.view(torch.int32),r.view(torch.int32)) for y,r in zip(ys,base,strict=True));lengths=[y.size(1) for y in ys];assert len(calls)%len(ys)==0;nc=len(calls)//len(ys);depths=[depth for _,depth in calls[:nc]];assert calls==[(n,depth) for n in lengths for depth in depths];print(json.dumps(dict(inference=inf,window_lengths=lengths,calls_per_window=nc,histogram=dict(Counter(depths)),aux_bytes_per_row=4*sum(d+3 for d in depths),exact_logits=sum(y.numel() for y in ys),exact_token_bits=len(bits)-1)),flush=True)


with tempfile.TemporaryDirectory() as t:run(Path(t))
