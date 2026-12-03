"""Replay observed full-layer cotangents from a reduced 18-layer CPU model through actual AR kernels."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ['TRITON_INTERPRET']='1'
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root/'job'),str(Path(sys.argv[1]).resolve())]
import torch
import torch.nn.functional as F
import model as M
import inkling_attnres as ar
from check_parity import enable_interpreter_rne


def capture():
    torch.manual_seed(5657)
    cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,
             rel_extent=16,sliding_window_size=16,seq_len=256)
    net=M.Inkling2Mini(cfg); net.init_weights(5657); opt=torch.optim.SGD(net.parameters(),lr=.04)
    ids=torch.randint(0,120,(138,)); cu=torch.tensor([0,52,137],dtype=torch.int32)
    full={id(b.attn_res_query):i for i,b in enumerate(net.layers) if not b.is_sliding}
    saved={}; stock=M._BLOCK_AR
    def tapped(bs,p,q,eps):
        out=stock(bs,p,q,eps); layer=full.get(id(q))
        if layer is not None:
            assert layer not in saved and len(out)==3 and q.detach().abs().max()>0
            dy=[None]*3; saved[layer]=([x.detach().clone() for x in bs],p.detach().clone(),q.detach().clone(),eps,dy)
            for i,y in enumerate(out):
                def record(g,i=i): dy[i]=g.detach().clone()
                y.register_hook(record)
        return out
    for step in range(2):
        with patch.object(M,'_BLOCK_AR', tapped if step else stock):
            h=net.hidden(ids[:-1],cu,85); loss=F.cross_entropy(net.lm_head(h),ids[1:]); loss.backward()
        if not step: opt.step(); opt.zero_grad(set_to_none=True); ids=ids.roll(7)
    assert sorted(saved)==[3,9,15]
    return saved


def compare(layer,item):
    bs,p,q,eps,dy=item
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in dy)
    # Capture is CPU FP32; explicitly round input states to full-layer CUDA storage dtypes.
    bs=[x.bfloat16().requires_grad_() for x in bs]; p=p.bfloat16().requires_grad_(); q=q.requires_grad_(); dy=torch.stack(dy)
    def run(tiles):
        with patch.object(ar,'BWD_TILES',tiles):
            y=ar._BlockAttnRes.apply(q,p,eps,*bs)
            return y.detach(),torch.autograd.grad(y,(q,p,*bs),dy)
    a,ga=run(16); b,gb=run(4)
    with torch.inference_mode(): c=ar._BlockAttnRes.apply(q,p,eps,*bs)
    assert torch.isfinite(a).all() and torch.equal(a,b) and torch.equal(a,c)
    assert all(torch.isfinite(x).all() and torch.equal(x,y) for x,y in zip(ga[1:],gb[1:],strict=True))
    assert all(v.norm()>0 for v in ga[0])
    err=(ga[0]-gb[0]).reshape(3,-1); rel=err.norm(dim=1)/ga[0].reshape(3,-1).norm(dim=1)
    assert torch.isfinite(rel).all() and rel.max()<=1e-5
    return dict(layer=layer,depth=len(bs),n=p.shape[0],width=p.shape[1],state_grad_elements=sum(x.numel() for x in ga[1:]),
                output_elements=a.numel(),query_changed_per_lane=err.count_nonzero(dim=1).tolist(),query_rel_l2_per_lane=rel.tolist())


if __name__=='__main__':
    torch.set_num_threads(1); cases=capture()
    with ExitStack() as stack:
        enable_interpreter_rne(stack)
        for layer,item in cases.items(): print(json.dumps(compare(layer,item)),flush=True)
    assert ar.BWD_TILES==4
