"""Train-only replay of rank-local document geometry, not a timing benchmark."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M

T=2048;world=8;steps=4096;rng=np.random.default_rng(0)
tokens=np.memmap('/data/train/tokens.bin',np.uint32,'r');eligible=np.zeros((steps,world),dtype=bool)
for i in range(steps):
    off=int(rng.integers(len(tokens)-T*world+1));ids=tokens[off:off+T*world].reshape(world,T)
    # EOS at the last position cannot start a second document in this rank's window.
    docs=1+(ids[:,:-1]==M.EOS_ID).sum(axis=1);eligible[i]=docs==1
    if i%64==0:
        for row,n in zip(ids,docs):
            cu,_=M.doc_boundaries(torch.from_numpy(row.astype(np.int64))[None]);assert cu.numel()==n+1
hist=np.bincount(eligible.sum(axis=1),minlength=world+1);rates=eligible.mean(axis=0)
print(json.dumps(dict(rank_counts=eligible.sum(axis=0).tolist(),steps=steps,histogram_eligible_ranks=hist.tolist(),eligible_fraction=eligible.mean(),all_eight_fraction=hist[-1]/steps,all_eight_independent=np.prod(rates),native_checked_rank_crops=world*len(range(0,steps,64)))))
