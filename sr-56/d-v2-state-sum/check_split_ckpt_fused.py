"""Check fused AttnRes+RMSNorm routing in split checkpointing vs Block.forward on a reduced 12L CPU trunk."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1'
sys.path[:0]=[str(here),str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
import model as M
import inkling_ckpt as stock_ckpt
from check_parity import enable_interpreter_rne
from split_ckpt_fused import build


def run(tmp):
    ar=M._IAR2;alt_ckpt=build(tmp);torch.set_num_threads(1);torch.manual_seed(5712)
    cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,seq_len=64,checkpoint_loop=True)
    net=M.Inkling2Mini(cfg);net.init_weights(5712)
    with torch.no_grad():
        for name,p in net.named_parameters():
            if 'query' in name:p.normal_(std=0.04)
            elif 'layernorm' in name:p.uniform_(0.85,1.15)
    ids=torch.tensor([3,7,127,5,9,11,13,127,2,4,6],dtype=torch.long);cu=torch.tensor([0,3,8,11],dtype=torch.int32);probe=torch.randn(len(ids),32)

    counts={'nq_fwd':[],'nq_bwd':[],'one_fwd':0,'one_bwd':0,'rms_fwd':0,'rms_bwd':0,'attn':0}
    orig_nq_fwd=ar._BlockAttnResNQFn.forward;orig_nq_bwd=ar._BlockAttnResNQFn.backward
    orig_1_fwd=ar._BlockAttnRes1Fn.forward;orig_1_bwd=ar._BlockAttnRes1Fn.backward
    orig_r_fwd=ar._TritonRMSNormFn.forward;orig_r_bwd=ar._TritonRMSNormFn.backward
    orig_attn=M._attn_call

    def nq_fwd(ctx,p,q,w,eps,od,*bs):
        counts['nq_fwd'].append([len(bs),w is not None]);return orig_nq_fwd(ctx,p,q,w,eps,od,*bs)
    def nq_bwd(ctx,dy):
        counts['nq_bwd'].append([ctx.nb,ctx.fuse_ln]);return orig_nq_bwd(ctx,dy)
    def one_fwd(ctx,*a):
        counts['one_fwd']+=1;return orig_1_fwd(ctx,*a)
    def one_bwd(ctx,dy):
        counts['one_bwd']+=1;return orig_1_bwd(ctx,dy)
    def rms_fwd(ctx,*a):
        counts['rms_fwd']+=1;return orig_r_fwd(ctx,*a)
    def rms_bwd(ctx,dy):
        counts['rms_bwd']+=1;return orig_r_bwd(ctx,dy)
    def attn(blk,*a):
        counts['attn']+=1;return orig_attn(blk,*a)

    with ExitStack() as st:
        enable_interpreter_rne(st)
        st.enter_context(patch.object(M,'_fused_ar',return_value=True))
        st.enter_context(patch.object(ar,'_use_triton',lambda x,nb=0:nb<=ar.MAX_FUSED_BLOCKS and x.shape[-1]<=2048))
        st.enter_context(patch.object(ar,'_NQ_SCRATCH_BYTES',4*3*32*4*4))
        st.enter_context(patch.object(ar._BlockAttnResNQFn,'forward',staticmethod(nq_fwd)))
        st.enter_context(patch.object(ar._BlockAttnResNQFn,'backward',staticmethod(nq_bwd)))
        st.enter_context(patch.object(ar._BlockAttnRes1Fn,'forward',staticmethod(one_fwd)))
        st.enter_context(patch.object(ar._BlockAttnRes1Fn,'backward',staticmethod(one_bwd)))
        st.enter_context(patch.object(ar._TritonRMSNormFn,'forward',staticmethod(rms_fwd)))
        st.enter_context(patch.object(ar._TritonRMSNormFn,'backward',staticmethod(rms_bwd)))
        st.enter_context(patch.object(M,'_attn_call',attn))

        def eval_policy(mode,batch_sum):
            for k in counts:
                counts[k].clear() if isinstance(counts[k],list) else None
                if not isinstance(counts[k],list):counts[k]=0
            with patch.object(M,'grad_ckpt',M.grad_ckpt),patch.object(ar,'BATCH_STATE_SUM',batch_sum):
                net.c['checkpoint_loop']=(mode!='off')
                if mode=='split_stock':stock_ckpt.patch(M)
                elif mode=='split_fused':alt_ckpt.patch(M)
                net.zero_grad(set_to_none=True)
                # Mimic CUDA BF16 trunk contract by casting embedding norm output to BF16 via M.hidden's act_dt? CPU hidden uses FP32 act_dt;
                # Block.forward and split_ckpt_fused both use hidden_states.dtype for attention inputs and BF16 for _MLP_POST_NORMED.
                h=net.hidden(ids,cu,len(ids));(h*probe).sum().backward()
                snap=[h.detach().clone()]+[p.grad.detach().clone() for _,p in sorted(net.named_parameters()) if p.grad is not None]
                return snap,{k:(list(v) if isinstance(v,list) else v) for k,v in counts.items()}

        off_f,c_off=eval_policy('off',False)
        std_f,c_std=eval_policy('standard',False)
        sp_s0,c_s0=eval_policy('split_stock',False)
        sp_f0,c_f0=eval_policy('split_fused',False)
        sp_f1,c_f1=eval_policy('split_fused',True)

        assert c_off['attn']==12 and c_std['attn']==24 and c_s0['attn']==12 and c_f0['attn']==12
        # L3/L9 fused NQ: stock split runs unfused ([3,False],[1,False]) + separate RMSNorm; fused split matches off/standard ([3,True],[1,True]).
        # Single-query fused AttnRes: L1,L2,L4,L5,L6,L7,L8,L10,L11 attention (9) + L0..L11 MLP (12) + final_input_query (1) = 22.
        # _TritonRMSNormFn: L0 sliding input_layernorm (1) + block boundaries L0,L3,L6,L9 unweighted_rms_norm_bf16 (4) = 5; stock split only hits final_input_query (1) and 0 _TritonRMSNormFn.
        assert c_s0['nq_bwd']==[[3,False],[1,False]] and c_f0['nq_bwd']==[[3,True],[1,True]] and c_std['nq_bwd']==[[3,True],[1,True]] and c_off['nq_bwd']==[[3,True],[1,True]]
        assert c_f0['one_bwd']==c_off['one_bwd']==c_std['one_bwd']==22 and c_s0['one_bwd']==22
        assert c_f0['rms_bwd']==c_off['rms_bwd']==c_std['rms_bwd']==5 and c_s0['rms_bwd']==0

        def assert_exact(a,b,label):
            assert len(a)==len(b),label
            for x,y in zip(a,b,strict=True):
                bits=torch.int16 if x.dtype==torch.bfloat16 else torch.int32
                assert torch.isfinite(x).all() and x.dtype==y.dtype and x.shape==y.shape and torch.equal(x.view(bits),y.view(bits)),label
            return sum(x.numel() for x in a)

        e_off=assert_exact(off_f,sp_f0,'off_vs_split_fused')
        e_std=assert_exact(std_f,sp_f0,'std_vs_split_fused')
        e_sum=assert_exact(sp_f0,sp_f1,'split_fused_stock_vs_batch_sum')
        print(json.dumps(dict(exact_off_vs_split_fused=e_off,exact_standard_vs_split_fused=e_std,exact_split_fused_batch_sum=e_sum,off_counts=c_off,standard_counts=c_std,split_stock_counts=c_s0,split_fused_counts=c_f0)),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:run(Path(tmp))
