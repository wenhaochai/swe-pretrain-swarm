"""Warmed CPU forward+backward timing. No profiler, optimizer, or saved-tensor hooks."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_trunk import M,scoped,torch


def measure(n):
    d=256; torch.set_num_threads(1); torch.manual_seed(5657)
    cfg=dict(M.CONFIG,loop_num_passes=1,hidden=d,inter=3*d,heads=4,kv_heads=2,head_dim=d//4,d_rel=8,
             rel_extent=32,sliding_window_size=32,vocab=256,checkpoint_loop=True,split_checkpoint_loop=True)
    net=M.Inkling2Mini(cfg); net.init_weights(5657)
    ids=torch.randint(0,256,(n,)); cu=torch.tensor([0,n//2,n],dtype=torch.int32); dy=torch.randn(n,d)
    rng=torch.get_rng_state(); old=M.grad_ckpt; calls=[[] for _ in range(4)]; blocks=[]
    def choose(fn,blk,*xs,use_reentrant):
        assert not use_reentrant
        if fn is M._block_pre and blk.layer_idx==skip:
            assert not blk.is_block_boundary and blk.is_sliding==(skip==4)
            return fn(blk,*xs)
        return old(fn,blk,*xs,use_reentrant=False)
    ops=[('_MLP_POST',M._mlp_and_sconv,.75),('_ATTN_POST',M._attn_out_and_sconv,.875),
         ('_SLIDE_PRE',M._sliding_attn_pre,.875),('_FULL_PRE',M._full_attn_pre,.875)]
    with ExitStack() as stack:
        stack.enter_context(patch.object(M,'grad_ckpt',choose))
        for i,(k,fn,b) in enumerate(ops): stack.enter_context(patch.object(M,k,scoped.scoped(b,calls[i],'aot',fn)))
        for skip in (None,4,5,5,4,None):
            ms=[]; torch.set_rng_state(rng)
            for j in range(8):
                net.zero_grad(set_to_none=True); start=perf_counter_ns()
                h=net.hidden(ids,cu,n//2); h.backward(dy); ms.append((perf_counter_ns()-start)/1e6)
                if j==1: warmed=list(map(len,calls)); assert min(warmed)>0
                if j>=2: assert list(map(len,calls))==warmed
                del h
            # Untimed independent reference gate on the same fixed weights and inputs.
            net.zero_grad(set_to_none=True); h=net.hidden(ids,cu,n//2); h.backward(dy)
            digest=hashlib.sha256(h.detach().float().numpy().tobytes()); active=0
            for name,p in net.named_parameters():
                if p.grad is not None:
                    assert torch.isfinite(p.grad).all(); digest.update(name.encode()); digest.update(p.grad.contiguous().view(torch.uint8).numpy().tobytes()); active+=1
            assert active==263; del h
            blocks.append(dict(skip=skip,ms=ms,steady_ms=median(ms[2:]),digest=digest.hexdigest()))
            print(json.dumps(blocks[-1]),file=sys.stderr,flush=True)
    assert len({b['digest'] for b in blocks})==1
    t=[b['steady_ms'] for b in blocks]
    return dict(n=n,d=d,discard=2,blocks=blocks,split_over_slide=[t[0]/t[1],t[5]/t[4]],split_over_full=[t[0]/t[2],t[5]/t[3]],slide_over_full=[t[1]/t[2],t[4]/t[3]])


if __name__=='__main__': print(json.dumps(measure(int(sys.argv[1]))))
