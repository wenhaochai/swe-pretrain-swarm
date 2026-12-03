"""Single-rank or torchrun CPU test. Uses no corpus or historical count table."""
from pathlib import Path
import sys,os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import torch.distributed as dist
from assemble import build


def brute(pairs,v,k):
    counts=np.bincount(pairs,minlength=v*v).reshape(v,v);m=counts.sum(0)+8.;m/=m.sum();labels=np.zeros((v,k),np.int32);vals=np.zeros((v,k),np.float32)
    for x,line in enumerate(counts):
        prob=(line+64*m)/(line.sum()+64)
        scores=.5*np.clip(np.log(prob/m),0.,6.)
        candidates=sorted((i for i in range(v) if line[i]>=3 and scores[i]>0),key=lambda i:(-line[i],i))[:k]
        labels[x,:len(candidates)]=candidates;vals[x,:len(candidates)]=scores[candidates]
    return np.log(m).astype(np.float32),labels,vals


if __name__=='__main__':
    world=int(os.environ.get('WORLD_SIZE',1)); rank=int(os.environ.get('RANK',0));dev=torch.device('cpu')
    if world>1:dist.init_process_group('gloo')
    try:
        for v,k in [(71,8),(19,32),(3,1)]:
            allkeys=np.arange(v*v,dtype=np.int64);rng=np.random.default_rng(5888);keys=np.concatenate((rng.choice(allkeys,size=3*v*v),np.tile(np.arange(v),7),np.full(25,v*v-1),np.repeat(np.arange(v),3)))
            rng.shuffle(keys);expected=brute(keys,v,k)
            # An empty source, all outputs belong to one source, and striped split;
            # retained labels can have fewer than 3 observations on every rank.
            for local in ([keys if rank==0 else keys[:0],keys[rank::world]]):
                got=build(local,v,dev,k);assert all(np.array_equal(g.numpy(),e) for g,e in zip(got,expected))
        try:build(np.empty(0,np.int64),19,dev)
        except ValueError as exc:assert 'no argument targets' in str(exc)
        else:raise AssertionError('accepted globally empty fit')
        if rank==0:print(f'{world} ranks: all counts, IDs, bonuses and bias match dense reference exactly')
    finally:
        if world>1:dist.destroy_process_group()
