"""With all four dense sites compiled in every arm, compare pre vs post budget
families under the unchanged stock split dispatcher. Not an allocator estimate.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from live_trunk import run,torch

ARMS=((1.,1.,1.,1.),(1.,1.,.875,.875),(.75,.875,1.,1.),(.75,.875,.875,.875))


def compare(rows):
    if len(rows)!=4 or tuple(tuple(r['budget']) for r in rows)!=ARMS: raise ValueError('missing or reordered treatment')
    if len({(r['n'],r['d'],r['out_grad_hash']) for r in rows})!=1 or any(r['active_grads']!=263 or r['policy']!='split' for r in rows): raise ValueError('non-comparable arms')
    a,p,q,b=[r['live_hook_storage_bytes'] for r in rows]
    return dict(n=rows[0]['n'],d=rows[0]['d'],stock=a,pre_saved=a-p,post_saved=a-q,both_saved=a-b,interaction=p+q-a-b)


if __name__=='__main__':
    torch.set_num_threads(1); n,d=map(int,sys.argv[1:]); rows=[]
    for budgets in ARMS:
        torch._dynamo.reset(); row=run(budgets,'split',n,'all_dense',d); rows.append(row); print(json.dumps(row),flush=True)
    print(json.dumps(compare(rows)),file=sys.stderr,flush=True)
