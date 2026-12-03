"""One pre checkpoint bypass at a time with all four dense budgets lowered.
Compare adjacent non-boundary core layers 4 (sliding) / 5 (full); all post
checkpoints retained. Measure the effect, not just isolated graph saves.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_post import CORE,M,run,torch


def measure(n,d,skip,budgets):
    old=M.grad_ckpt; original=M._block_pre; visits=Counter(); offered=Counter()
    def counted(blk,*xs):
        visits[blk.layer_idx]+=1
        return original(blk,*xs)
    def choose(fn,blk,*xs,use_reentrant):
        assert not use_reentrant and fn in (counted,M._block_post)
        offered[blk.layer_idx,fn is counted]+=1
        if fn is counted and blk.layer_idx==skip:
            assert not blk.is_block_boundary and blk.is_sliding==(skip==4)
            return fn(blk,*xs)
        return old(fn,blk,*xs,use_reentrant=False)
    with patch.object(M,'_block_pre',counted),patch.object(M,'grad_ckpt',choose):
        r=run(budgets,'split',n,'all_dense',d)
    assert offered=={(i,b):1 for i in CORE for b in (False,True)}
    assert visits=={i:1+int(i in CORE and i!=skip) for i in range(M.CONFIG['layers'])}
    return dict(r,pre_skip=skip,pre_entries=sum(visits.values()))


if __name__=='__main__':
    n,d=map(int,sys.argv[1:]);torch.set_num_threads(1);rows=[]
    for skip,b in ((None,(1.,)*4),(None,(.75,.875,.875,.875)),(4,(.75,.875,.875,.875)),(5,(.75,.875,.875,.875))):
        torch._dynamo.reset();r=measure(n,d,skip,b); rows.append(r); print(json.dumps(r),flush=True)
    assert len({r['out_grad_hash'] for r in rows})==1 and all(r['active_grads']==263 for r in rows)
