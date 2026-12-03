"""Replay actual three-way public wrapper against packed gradients in a checkpointed CPU trunk."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
from check_policy_route import M,inkling_ckpt,enable_interpreter_rne
from lane_pack import Lanes


def run(mode):
    torch.manual_seed(5691);ar=M._IAR2;cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,seq_len=64,checkpoint_loop=mode!='off');net=M.Inkling2Mini(cfg);net.init_weights(5691)
    with torch.no_grad():
        for name,p in net.named_parameters():
            if 'query' in name:p.normal_(std=.04)
    ids=torch.arange(1,12);cu=torch.tensor([0,5,11],dtype=torch.int32);probe=torch.randn(len(ids),32);stock=ar.block_attn_res_rms_norm_3way;generic=ar.block_attn_res;nbwd=ar._BlockAttnResNQFn.backward;lbwd=Lanes.backward
    def arm(pack):
        vals={};routes=[];lanes=[]
        def three(bs,p,q,w1,w2,w3,eps,dtype):
            if pack:return Lanes.apply(ar._BlockAttnResNQFn.apply(p,q.squeeze(1),torch.stack([w1,w2,w3]),eps,dtype,*bs))
            with patch.object(ar,'_use_triton',return_value=True):return stock(bs,p,q,w1,w2,w3,eps,dtype)
        def plain(bs,p,q,eps):
            with patch.object(ar,'_use_triton',return_value=q.ndim!=1):return generic(bs,p,q,eps)
        def nq(ctx,g):
            routes.append((ctx.nb,ctx.fuse_ln));vals['dy'+str(ctx.nb)]=g.detach().clone();return nbwd(ctx,g)
        def lane(ctx,*gs):
            lanes.append([list(g.stride()) if g is not None else None for g in gs]);return lbwd(ctx,*gs)
        with ExitStack() as st:
            enable_interpreter_rne(st);st.enter_context(patch.object(M,'_fused_ar',return_value=True));st.enter_context(patch.object(M,'_BLOCK_AR',plain));st.enter_context(patch.object(ar,'block_attn_res_rms_norm_3way',three));st.enter_context(patch.object(Lanes,'backward',staticmethod(lane)));st.enter_context(patch.object(ar._BlockAttnResNQFn,'backward',staticmethod(nq)));st.enter_context(patch.object(M,'grad_ckpt',M.grad_ckpt));st.enter_context(patch.object(ar,'_NQ_SCRATCH_BYTES',4*3*32*4*4))
            if mode=='split':inkling_ckpt.patch(M)
            net.zero_grad(set_to_none=True);h=net.hidden(ids,cu,6);(h*probe).sum().backward();vals['hidden']=h.detach().clone();vals.update({k:p.grad.detach().clone() for k,p in net.named_parameters() if p.grad is not None})
        assert routes==[(3,mode!='split'),(1,mode!='split')] and len(lanes)==2*int(pack and mode!='split');assert all(g is not None for strides in lanes for g in strides);return vals,lanes
    a,_=arm(False);b,strides=arm(True);assert a.keys()==b.keys()
    for k,x in a.items():
        y=b[k];assert x.dtype==y.dtype and x.shape==y.shape and torch.isfinite(x).all() and torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8)),(mode,k)
    print(json.dumps(dict(mode=mode,exact=sum(x.numel() for x in a.values()),dy_exact=a['dy1'].numel()+a['dy3'].numel(),packed_calls=len(strides),incoming_strides=strides)),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    for mode in ('off','standard','split'):run(mode)
