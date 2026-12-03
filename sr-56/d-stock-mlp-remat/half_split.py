"""CPU-only control: checkpoint only the pre- or post-attention half of each core block.
The real stock split dispatcher supplies every argument; only its checkpoint call changes.
"""
import json
import sys
from collections import Counter
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_trunk import M, run, torch


def measure(budgets,keep):
    checkpoint=M.grad_ckpt
    phases={'pre':M._block_pre,'post':M._block_post,'attn':M._block_attn}
    counts=Counter(); targets={}
    with ExitStack() as stack:
        def tracked(label,fn):
            @wraps(fn)
            def call(*args):
                counts[label]+=1
                return fn(*args)
            return call
        for label,fn in phases.items():
            wrapped=tracked(label,fn); targets[wrapped]=label
            stack.enter_context(patch.object(M,fn.__name__,wrapped))
        def choose(fn,*args,use_reentrant):
            label=targets[fn]
            assert label in ('pre','post') and not use_reentrant
            counts['offered_'+label]+=1
            if label in keep: return checkpoint(fn,*args,use_reentrant=False)
            return fn(*args)
        stack.enter_context(patch.object(M,'grad_ckpt',choose))
        row=run(budgets,'split',128,'joint')
    assert counts==dict(pre=12+6*('pre' in keep),post=12+6*('post' in keep),attn=12,offered_pre=6,offered_post=6), counts
    row.update(policy='+'.join(keep) or 'off',entries=dict(counts))
    return row


if __name__=='__main__':
    torch.set_num_threads(1); rows=[]
    for budgets in ((1.,1.),(.75,.875)):
        for keep in ((),('pre',),('post',),('pre','post')):
            torch._dynamo.reset()
            row=measure(budgets,keep); print(json.dumps(row),flush=True); rows.append(row)
    assert len({r['out_grad_hash'] for r in rows})==1 and all(r['active_grads']==263 for r in rows)
    # Anchor bypass and full split against the independent stock-dispatcher run.
    prev=list(map(json.loads,Path(__file__).with_name('joint_live_results.jsonl').read_text().splitlines()))
    for r in rows:
        if r['policy'] in ('off','pre+post'):
            policy='off' if r['policy']=='off' else 'split'
            expected,=[s for s in prev if s['policy']==policy and tuple(s['budget'])==tuple(r['budget'])]
            for k in ('live_hook_storage_bytes','out_grad_hash'): assert r[k]==expected[k], (k,r,expected)
