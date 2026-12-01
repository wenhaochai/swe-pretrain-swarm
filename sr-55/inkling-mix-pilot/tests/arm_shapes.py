"""Unsubmitted seed-0 pilot: compare geometric attention work of ABBA timing slots."""
import json,sys
import numpy as np

tokens=np.memmap(sys.argv[1],dtype=np.uint32,mode='r');rng=np.random.default_rng(0)
t,world,window=2048,8,1024
rows=[];single=[]
for step in range(2+16*8):
    off=int(rng.integers(len(tokens)-t*world+1));ranks=[]
    for ids in tokens[off:off+t*world].reshape(world,t):
        lens=np.diff(np.r_[0,np.flatnonzero(ids[:-1]==128001)+1,t]);tail=np.maximum(0,lens-window)
        full=lens*(lens+1)//2;local=full-tail*(tail+1)//2
        ranks.append([len(lens),full.sum(),local.sum()])
    rows.append(np.max(ranks,axis=0));single.append(sum(r[0]==1 for r in ranks))
report=[]
for cycles in (1,2,4,8):
    blocks=np.array(rows[2:2+16*cycles]).reshape(cycles,16,3)
    ref=blocks[:,[0,1,2,3,12,13,14,15]].mean(axis=(0,1));ordered=blocks[:,4:12].mean(axis=(0,1))
    report.append(dict(cycles=cycles,reference=ref.tolist(),ordered=ordered.tolist(),ordered_over_reference=(ordered/ref).tolist()))
print(json.dumps(dict(columns=['max_rank_doc_count','max_rank_causal_pairs','max_rank_sliding_pairs_including_self_at_width_1024'],prefixes=report,single_doc_rank_histogram=np.bincount(single[2:],minlength=world+1).tolist())))
