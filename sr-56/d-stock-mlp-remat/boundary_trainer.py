"""CPU-only research driver around the published remat trainer (not a judge payload).
Run under torchrun: boundary_trainer.py PATH_TO_TRUSTED_D_MLP_REMAT_ABBA_JOB [trainer args].
Stock = default/default full split. Candidate = .75/.875 post checkpoints at core boundaries only.
"""
import json
import os
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache, partial
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from torch._functorch import config


def main():
    if torch.cuda.is_available(): raise RuntimeError('CPU diagnostic only')
    sys.path.insert(0,str(Path(sys.argv.pop(1)).resolve()))
    import train, train_remat as tr, model as m
    old_arm=tr.arm; seen=Counter()
    @lru_cache(None)
    def post(b):
        def backend(gm, inputs):
            from torch._dynamo.backends.common import aot_autograd
            from torch._functorch.aot_autograd import make_boxed_func
            from torch._functorch.partitioners import min_cut_rematerialization_partition
            from torch._inductor.decomposition import select_decomp_table
            def boxed(graph,_): return make_boxed_func(graph.forward)
            assert config.activation_memory_budget==1.
            with config.patch(activation_memory_budget=b):
                return aot_autograd(fw_compiler=boxed,bw_compiler=boxed,decompositions=select_decomp_table(),partition_fn=partial(min_cut_rematerialization_partition,compiler='inductor'))(gm,inputs)
        return torch.compile(m._attn_out_and_sconv,backend=backend,dynamic=False,fullgraph=True)
    @contextmanager
    def arm(b,device):
        assert b in (1.,.75) and device.type=='cpu'
        checkpoint=m.grad_ckpt
        def select(fn,blk,*xs,use_reentrant):
            assert fn in (m._block_pre,m._block_post) and not use_reentrant
            skip=b==.75 and fn is m._block_post and not blk.is_block_boundary
            seen[(b,blk.layer_idx,fn.__name__,skip)]+=1
            if skip: return fn(blk,*xs)
            return checkpoint(fn,blk,*xs,use_reentrant=False)
        with old_arm(b,device), patch.object(m,'_ATTN_POST',post(.875 if b==.75 else 1.)), patch.object(m,'grad_ckpt',select): yield
    originals=(m._MLP_POST,m._ATTN_POST,m.grad_ckpt)
    with patch.object(tr,'arm',arm): train.main()
    assert originals==(m._MLP_POST,m._ATTN_POST,m.grad_ckpt)
    # ABBA has two 11-step blocks per arm, plus two fresh candidate steps.
    for b,steps in ((1.,22),(.75,24)):
        for i in range(3,9):
            assert seen[b,i,'_block_pre',False]==steps
            assert seen[b,i,'_block_post',b==.75 and i%3!=0]==steps
    assert sum(seen.values())==(22+24)*12
    print('[boundary-ok] '+json.dumps(dict(rank=int(os.environ['RANK']),stock_steps=22,candidate_steps=24,post_skips=sum(v for k,v in seen.items() if k[-1]))),flush=True)


if __name__=='__main__': main()
