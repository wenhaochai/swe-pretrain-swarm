"""Does the D256 partial-checkpoint penalty persist as sequence length grows?
At fixed width compare the actual stock baseline, lowered/full split, and
lowered/boundary-post. Report the budget saving and placement cost separately.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_post import CORE,M,measure,torch


def compare(rows):
    a,f,c=rows
    for k in ('n','d','active_grads','out_grad_hash'):
        assert a[k]==f[k]==c[k],k
    assert a['active_grads']==263 and [tuple(r['budget']) for r in rows]==[(1.,1.),(.75,.875),(.75,.875)]
    assert tuple(a['post_layers'])==tuple(f['post_layers'])==CORE and tuple(c['post_layers'])==tuple(i for i in CORE if i%M.CONFIG['n_layers_per_attn_res_block']==0)
    assert all(r['policy']=='split' and r['post_entries']==12+len(r['post_layers']) for r in rows)
    x,y,z=(r['live_hook_storage_bytes'] for r in rows)
    return dict(n=a['n'],d=a['d'],budget_saved=x-y,placement_cost=z-y,candidate_minus_stock=z-x)


if __name__=='__main__':
    torch.set_num_threads(1); keep=tuple(i for i in CORE if i%M.CONFIG['n_layers_per_attn_res_block']==0)
    for n in (256,512):
        rows=[]
        for b,layers in (((1.,1.),CORE),((.75,.875),CORE),((.75,.875),keep)):
            torch._dynamo.reset(); r=measure(n,b,layers,256); rows.append(r); print(json.dumps(r),flush=True)
        print(json.dumps(compare(rows)),file=sys.stderr,flush=True)
