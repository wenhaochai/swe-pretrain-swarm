"""Multi-update synthetic CPU check of the staged and paired reductions, not a trainer benchmark."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1';sys.path[:0]=[str(here),str(here/'job'),str(Path(sys.argv[1]).resolve())]
import torch
from torch.nn.functional import cross_entropy
import model as M
from optim_zero1 import ShardedInklingMuonH
from check_parity import enable_interpreter_rne
from pair_qw import build


def trajectory(ar,batch):
    torch.manual_seed(5689);cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,seq_len=64,checkpoint_loop=False)
    net=M.Inkling2Mini(cfg);net.init_weights(5689);opt=ShardedInklingMuonH(net,world=1,emb_wd=.04,head_row_eq=.15)
    cu=torch.tensor([0,9,19],dtype=torch.int32);calls=[];orig=ar._BlockAttnResNQFn.backward
    def backward(ctx,dy):
        vs=orig(ctx,dy);q,w=vs[1:3];assert ctx.fuse_ln and q is not None and w is not None
        calls.append((ctx.nb,q.untyped_storage().data_ptr()==w.untyped_storage().data_ptr()));return vs
    def three(bs,p,q,w1,w2,w3,eps,dtype):
        return ar._BlockAttnResNQFn.apply(p,q.squeeze(1),torch.stack((w1,w2,w3)),eps,dtype,*bs).unbind(0)
    with ExitStack() as st:
        enable_interpreter_rne(st);st.enter_context(patch.object(M,'_IAR2',ar));st.enter_context(patch.object(M,'_fused_ar',return_value=True));st.enter_context(patch.object(ar,'block_attn_res_rms_norm_3way',three));st.enter_context(patch.object(ar,'BATCH_STATE_SUM',batch));st.enter_context(patch.object(ar,'_NQ_SCRATCH_BYTES',4*3*32*4*4));st.enter_context(patch.object(ar._BlockAttnResNQFn,'backward',staticmethod(backward)))
        for step in range(1,4):
            calls.clear();ids=torch.randint(0,128,(20,));opt.zero_grads();net.lm_head.weight.grad=None
            h=net.hidden(ids[:-1],cu,10);logits=net.lm_head(h);loss=cross_entropy(logits,ids[1:]);loss.backward()
            def copy(x):return x.detach().clone()
            vals={'logits':copy(logits),'loss':copy(loss)};vals.update({'grad:'+k:copy(p.grad) for k,p in net.named_parameters() if p.grad is not None});opt.step(.002,.0008,net.lm_head.weight.grad,[]);assert opt.t==step
            vals.update({'weight:'+k:copy(p) for k,p in net.named_parameters()});assert all(torch.isfinite(v).all() for v in vals.values());yield vals,list(calls)


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:
        stock=M._IAR2;paired=build(Path(t));base=list(trajectory(stock,False))
        for tag,ar in [('batch',stock),('pair',paired)]:
            for step,((ref,rc),(alt,ac)) in enumerate(zip(base,trajectory(ar,True),strict=True),1):
                assert rc==[(3,False),(1,False)] and ac==[(3,tag=='pair'),(1,tag=='pair')] and ref.keys()==alt.keys()
                for k,a in ref.items():
                    b=alt[k];assert a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8)),(tag,step,k)
                print(json.dumps(dict(arm=tag,step=step,loss=ref['loss'].item(),exact=sum(v.numel() for v in ref.values()),calls=ac)),flush=True)


if __name__=='__main__':main()
