"""Check actual NQ routing under each v2 checkpoint policy. CPU trunk, interpreted NQ only."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
import model as M
import inkling_ckpt
from check_parity import enable_interpreter_rne


def run(mode):
    ar=M._IAR2;torch.manual_seed(5682);torch.set_num_threads(1)
    cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,seq_len=64,checkpoint_loop=mode!='off');net=M.Inkling2Mini(cfg);net.init_weights(5682)
    with torch.no_grad():
        for name,p in net.named_parameters():
            if 'query' in name:p.normal_(std=.04)
    ids=torch.arange(1,12);cu=torch.tensor([0,len(ids)],dtype=torch.int32);probe=torch.randn(len(ids),32);calls=[];orig=ar._BlockAttnResNQFn.backward
    def backward(ctx,dy):
        calls.append([ctx.nb,ctx.fuse_ln]);return orig(ctx,dy)
    def generic(bs,p,q,eps):
        if q.ndim==1:return ar._ref_block_attn_res(bs,p,q,eps)
        return ar._BlockAttnResNQFn.apply(p,q.squeeze(1),None,eps,torch.float32,*bs).unbind(0)
    def three(bs,p,q,w1,w2,w3,eps,dtype):
        return ar._BlockAttnResNQFn.apply(p,q.squeeze(1),torch.stack((w1,w2,w3)),eps,dtype,*bs).unbind(0)
    with ExitStack() as st:
        enable_interpreter_rne(st);st.enter_context(patch.object(M,'_fused_ar',return_value=True));st.enter_context(patch.object(M,'_BLOCK_AR',generic));st.enter_context(patch.object(ar,'block_attn_res_rms_norm_3way',three));st.enter_context(patch.object(ar._BlockAttnResNQFn,'backward',staticmethod(backward)));st.enter_context(patch.object(ar,'_NQ_SCRATCH_BYTES',4*3*32*4*4));st.enter_context(patch.object(M,'grad_ckpt',M.grad_ckpt))
        if mode=='split':inkling_ckpt.patch(M)
        vals=[]
        for flag in (False,True):
            with patch.object(ar,'BATCH_STATE_SUM',flag):
                net.zero_grad(set_to_none=True);calls.clear();h=net.hidden(ids,cu,len(ids));(h*probe).sum().backward();vals.append([h.detach().clone()]+[p.grad.clone() for p in net.parameters() if p.grad is not None]);assert calls==[[3,mode!='split'],[1,mode!='split']],calls
        assert all(torch.isfinite(a).all() and torch.equal(a,b) for a,b in zip(*vals,strict=True));print(json.dumps(dict(mode=mode,backward_calls=calls,exact=sum(a.numel() for a in vals[0]))),flush=True)


if __name__=='__main__':
    for m in ('off','split','standard'):run(m)
