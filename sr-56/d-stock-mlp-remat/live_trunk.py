"""Measure unique live hook-visible forward saves across the whole reduced stock trunk."""
from contextlib import ExitStack
import gc
import hashlib
import json
import sys
import weakref
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import scoped
import torch
from torch.autograd.graph import saved_tensors_hooks
from torch.multiprocessing.reductions import StorageWeakRef

M=scoped.p.model


class Holder:
    def __init__(self,t): self.tensor=t.detach()


def run(budget,policy,n,site='mlp',d=64):
    torch.manual_seed(5657); assert d%16==0
    cfg=dict(M.CONFIG,loop_num_passes=1,hidden=d,inter=3*d,heads=4,kv_heads=2,head_dim=d//4,d_rel=8,
             rel_extent=32,sliding_window_size=32,vocab=256,checkpoint_loop=policy!='off',split_checkpoint_loop=policy=='split')
    net=M.Inkling2Mini(cfg); net.init_weights(5657)
    ids=torch.randint(0,256,(n,)); cu=torch.tensor([0,n//2,n],dtype=torch.int32); dy=torch.randn(n,d)
    key=lambda t: StorageWeakRef(t.untyped_storage())
    skip={key(t) for t in (*net.parameters(),*net.buffers(),ids,cu)}
    bindings={'mlp':('_MLP_POST',M._mlp_and_sconv),'attn_post':('_ATTN_POST',M._attn_out_and_sconv)}
    bindings['slide_pre']=('_SLIDE_PRE',M._sliding_attn_pre)
    bindings['full_pre']=('_FULL_PRE',M._full_attn_pre)
    if site=='all_dense': budgets=dict(zip(('mlp','attn_post','slide_pre','full_pre'),budget,strict=True))
    else: budgets=dict(zip(('mlp','attn_post'),budget,strict=True)) if site=='joint' else {site:budget}
    calls={k:[] for k in budgets}; saved=[]
    def pack(t):
        obj=Holder(t); saved.append(weakref.ref(obj)); return obj
    with ExitStack() as stack:
        for k,b in budgets.items():
            binding,op=bindings[k]
            stack.enter_context(patch.object(M,binding,scoped.scoped(b,calls[k],'aot',op)))
        with saved_tensors_hooks(pack,lambda obj:obj.tensor): h=net.hidden(ids,cu,n//2)
        gc.collect(); skip.add(key(h)); live={}
        for ref in saved:
            x=ref()
            if x is not None:
                k=key(x.tensor)
                if k not in skip: live[k]=x.tensor.untyped_storage().nbytes()
        h.backward(dy)
    digest=hashlib.sha256(); digest.update(h.detach().float().numpy().tobytes()); ngrads=0
    for name,p in net.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(); digest.update(name.encode()); digest.update(p.grad.contiguous().view(torch.uint8).numpy().tobytes()); ngrads+=1
    assert all(calls[k] and set(calls[k])=={b} for k,b in budgets.items())
    return dict(n=n,d=d,budget=budget,policy=policy,live_hook_storage_bytes=sum(live.values()),storages=len(live),active_grads=ngrads,out_grad_hash=digest.hexdigest())


if __name__=='__main__':
    torch.set_num_threads(1); n=int(sys.argv[1]) if len(sys.argv)>1 else 128
    site=sys.argv[2] if len(sys.argv)>2 else 'mlp'
    for policy in ('off','split','whole'):
        torch._dynamo.reset(); rows=[]
        arms=((1.,1.),(.75,1.),(1.,.875),(.75,.875)) if site=='joint' else (1., .875 if site in ('attn_post','slide_pre','full_pre') else .75)
        for b in arms:
            row=run(b,policy,n,site); row['site']=site; print(json.dumps(row),flush=True); rows.append(row)
        assert len({r['out_grad_hash'] for r in rows})==1
