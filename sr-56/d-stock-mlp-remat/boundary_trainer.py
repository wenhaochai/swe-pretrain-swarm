"""CPU-only research driver around the published remat trainer (not a judge payload).
Run under torchrun: boundary_trainer.py PATH_TO_TRUSTED_D_MLP_REMAT_ABBA_JOB [trainer args].
Stock = default/default full split. Candidate = .75/.875 post checkpoints at core boundaries only.
"""
import json
import os
from collections import Counter
from contextlib import contextmanager, ExitStack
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
    old_arm=tr.arm; seen=Counter(); sites=Counter()
    policy=os.environ.get('SR56_POLICY','boundary'); assert policy in ('boundary','dense')
    @lru_cache(None)
    def compiled(fn,b):
        def backend(gm, inputs):
            from torch._dynamo.backends.common import aot_autograd
            from torch._functorch.aot_autograd import make_boxed_func
            from torch._functorch.partitioners import min_cut_rematerialization_partition
            from torch._inductor.decomposition import select_decomp_table
            def boxed(graph,_): return make_boxed_func(graph.forward)
            assert config.activation_memory_budget==1.
            with config.patch(activation_memory_budget=b):
                return aot_autograd(fw_compiler=boxed,bw_compiler=boxed,decompositions=select_decomp_table(),partition_fn=partial(min_cut_rematerialization_partition,compiler='inductor'))(gm,inputs)
        return torch.compile(fn,backend=backend,dynamic=False,fullgraph=True)
    @contextmanager
    def arm(b,device):
        assert b in (1.,.75) and device.type=='cpu'
        checkpoint=m.grad_ckpt
        def select(fn,blk,*xs,use_reentrant):
            assert fn in (m._block_pre,m._block_post) and not use_reentrant
            skip=policy=='boundary' and b==.75 and fn is m._block_post and not blk.is_block_boundary
            seen[(b,blk.layer_idx,fn.__name__,skip)]+=1
            if skip: return fn(blk,*xs)
            return checkpoint(fn,blk,*xs,use_reentrant=False)
        with ExitStack() as stack:
            stack.enter_context(old_arm(b,device)); stack.enter_context(patch.object(m,'grad_ckpt',select))
            ops=[('_ATTN_POST',m._attn_out_and_sconv)]
            if policy=='dense': ops.extend([('_SLIDE_PRE',m._sliding_attn_pre),('_FULL_PRE',m._full_attn_pre)])
            for name,fn in ops:
                op=compiled(fn,.875 if b==.75 else 1.)
                def counted(*xs,_name=name,_op=op):
                    sites[b,_name]+=1; return _op(*xs)
                stack.enter_context(patch.object(m,name,counted))
            yield
    originals=(m._MLP_POST,m._ATTN_POST,m._SLIDE_PRE,m._FULL_PRE,m.grad_ckpt)
    with patch.object(tr,'arm',arm): train.main()
    assert originals==(m._MLP_POST,m._ATTN_POST,m._SLIDE_PRE,m._FULL_PRE,m.grad_ckpt)
    # ABBA has two 11-step blocks per arm, plus two fresh candidate steps.
    for b,steps in ((1.,22),(.75,24)):
        for i in range(3,9):
            assert seen[b,i,'_block_pre',False]==steps
            assert seen[b,i,'_block_post',policy=='boundary' and b==.75 and i%3!=0]==steps
        if policy=='dense':
            assert [sites[b,k] for k in ('_ATTN_POST','_SLIDE_PRE','_FULL_PRE')]==[steps*v for v in (18,15,3)],sites
    assert sum(seen.values())==(22+24)*12
    print('[boundary-ok] '+json.dumps(dict(rank=int(os.environ['RANK']),policy=policy,stock_steps=22,candidate_steps=24,post_skips=sum(v for k,v in seen.items() if k[-1]))),flush=True)


if __name__=='__main__': main()
