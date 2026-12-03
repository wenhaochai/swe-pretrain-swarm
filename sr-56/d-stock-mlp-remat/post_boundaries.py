"""Test the same architecture-defined post policy at N128, N256, N512.
Compare to independent full-split/default runs from one_post where available.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_post import CORE, M, sample, torch


if __name__=='__main__':
    torch.set_num_threads(1)
    prior=list(map(json.loads,Path(__file__).with_name('one_post_results.jsonl').read_text().splitlines()))
    keep=tuple(i for i in CORE if i%M.CONFIG['n_layers_per_attn_res_block']==0)
    assert keep==(3,6)
    for n in (128,256,512):
        base=next((r for r in prior if r['n']==n and r['budget']==[1.,1.]),None)
        if base is None: base=sample(n,(1.,1.),CORE)
        row=sample(n,(.75,.875),keep)
        assert row['out_grad_hash']==base['out_grad_hash'] and row['post_entries']==14 and row['active_grads']==263
