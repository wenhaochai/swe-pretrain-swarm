"""Fit all four dense-site budget arms on identical TRAIN windows with fresh AdamW.
All sites compiled, stock split checkpointing throughout; common eager evaluation.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from dense_factorial import ARMS
from half_fit import run,torch,windows


if __name__=='__main__':
    torch.set_num_threads(1); items=windows(); rows=[]
    for budgets in ARMS:
        torch._dynamo.reset(); r=run(items,budgets,False,d=128); r['d']=128
        rows.append(r); print(json.dumps(r),flush=True)
    for k in ('bytes','nll','held_train_bpb','states'):
        assert all(r[k]==rows[0][k] for r in rows), 'budget-dependent '+k
