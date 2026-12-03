"""Can one extra post checkpoint close pre-only's measured storage gap?
Enumerate all one-layer choices at N128; test the selected policy at N256.
Both sites compiled, CPU AOT/eager. No GPU fit or throughput claim.
"""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_trunk import M, run, torch

CORE=tuple(range(M.CONFIG['loop_start'],M.CONFIG['loop_end']))


def measure(n,budgets,post,d=64):
    checkpoint=M.grad_ckpt; offered=Counter(); post_entries=Counter(); old_post=M._block_post
    def counted(blk,*args):
        post_entries[blk.layer_idx]+=1
        return old_post(blk,*args)
    def choose(fn,blk,*args,use_reentrant):
        assert not use_reentrant and fn in (M._block_pre,counted)
        offered[blk.layer_idx,fn is counted]+=1
        if fn is counted and blk.layer_idx not in post: return fn(blk,*args)
        return checkpoint(fn,blk,*args,use_reentrant=False)
    with patch.object(M,'_block_post',counted), patch.object(M,'grad_ckpt',choose):
        r=run(budgets,'split',n,'joint',d)
    assert offered=={(i,b):1 for i in CORE for b in (True,False)}
    assert post_entries=={i:1+int(i in post) for i in range(M.CONFIG['layers'])}
    r.update(post_layers=post,post_entries=sum(post_entries.values())); return r


def sample(n,budgets,post):
    torch._dynamo.reset(); r=measure(n,budgets,post); print(json.dumps(r),flush=True); return r


if __name__=='__main__':
    torch.set_num_threads(1); candidate=(.75,.875); stock=(1.,1.)
    for n in (128,256):
        base=sample(n,stock,CORE); none=sample(n,candidate,())
        choices=CORE if n==128 else (winner,)
        arms=[sample(n,candidate,(i,)) for i in choices]
        assert all(r['out_grad_hash']==base['out_grad_hash'] and r['active_grads']==263 for r in [none,*arms])
        if n==128:
            best=min(arms,key=lambda r:(r['live_hook_storage_bytes'],r['post_layers']))
            winner=best['post_layers'][0]
