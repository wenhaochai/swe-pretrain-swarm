"""Isolate MLP and attention-output compiler budgets at fixed full-split policy.
Both operators compiled in every arm. Count live hook-visible storage at end
of forward; do not interpret this as CUDA allocator peak or run time.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_post import CORE, measure, torch

ARMS=((1.,1.),(.75,1.),(1.,.875),(.75,.875))


def summarize(rows):
    if len(rows)!=4 or [tuple(r['budget']) for r in rows]!=list(ARMS): raise ValueError('incomplete budget factorial')
    if len({(r['n'],r['d'],r['out_grad_hash']) for r in rows})!=1: raise ValueError('changed shape or output/gradient hash')
    if not all(r['policy']=='split' and tuple(r['post_layers'])==CORE and r['post_entries']==18 and r['active_grads']==263 for r in rows): raise ValueError('not matched full split')
    base,mlp,attn,both=(r['live_hook_storage_bytes'] for r in rows)
    return dict(n=rows[0]['n'],d=rows[0]['d'],base=base,mlp_saved=base-mlp,attn_saved=base-attn,joint_saved=base-both,interaction=mlp+attn-base-both)


if __name__=='__main__':
    torch.set_num_threads(1)
    shapes=[(128,256),(128,512)] if not sys.argv[1:] else [tuple(map(int,sys.argv[1:]))]
    for n,d in shapes:
        rows=[]
        for b in ARMS:
            torch._dynamo.reset(); r=measure(n,b,CORE,d); rows.append(r); print(json.dumps(r),flush=True)
        print(json.dumps(summarize(rows)),file=sys.stderr,flush=True)
