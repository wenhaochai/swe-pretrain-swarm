"""CPU-only synthetic comparison of global embedding-row union and local ID packing."""
import argparse
import json
from statistics import median
from time import perf_counter_ns

import numpy as np


def reference(source, starts, T, lo, hi):
    batch=np.stack([source[s:s+T] for s in starts]).astype(np.int64)
    return batch[lo:hi],np.unique(batch)


def bitmap(source, starts, T, lo, hi, vocab):
    # Caller supplies a validated uint32 vocabulary stream, as required by embedding lookup.
    # Index natively by uint32; no full global int64 materialization. Out-of-range IDs raise.
    seen=np.zeros(vocab,dtype=np.bool_)
    local=np.empty((hi-lo,T),dtype=np.int64)
    for i,s in enumerate(starts):
        ids=source[s:s+T];seen[ids]=True
        if lo<=i<hi: local[i-lo]=ids
    return local,np.flatnonzero(seen).astype(np.int64,copy=False)


def check_pair(a,b):
    for ref,got in zip(a,b,strict=True):
        assert got.dtype==ref.dtype==np.int64 and got.flags.c_contiguous and np.array_equal(ref,got)


def main(repeats):
    vocab,B,T=128256,8,32768
    rng=np.random.default_rng(53)
    for support in (1,2048,vocab):
        source=rng.integers(support,size=3*B*T,dtype=np.uint32)
        source[::T]=vocab-1
        starts=rng.permutation(3*B)[:B]*T
        old=lambda lo,hi:reference(source,starts,T,lo,hi)
        new=lambda lo,hi:bitmap(source,starts,T,lo,hi,vocab)
        for world in (1,2,8):
            for rank in range(world):
                lo,hi=rank*B//world,(rank+1)*B//world
                check_pair(old(lo,hi),new(lo,hi))
        # Hot input in RAM, alternating order, one rank only. No transfer, pin, doc scan or GPU.
        samples=[[],[]]
        for j in range(repeats):
            for i in ((1,0) if j%2 else (0,1)):
                start=perf_counter_ns();out=(old,new)[i](3,4);dt=perf_counter_ns()-start
                samples[i].append(dt/1e6);del out
        print(json.dumps(dict(T=T,B=B,synthetic_support=support,repeats=repeats,
                              median_ms=list(map(median,samples)),exact=True)),flush=True)
    try: bitmap(np.array([vocab],dtype=np.uint32),[0],1,0,1,vocab)
    except IndexError: pass
    else: raise AssertionError('invalid token silently accepted')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repeats',type=int,default=40);a=p.parse_args()
    if a.repeats<2 or a.repeats%2:p.error('use a positive even count for balanced order')
    main(a.repeats)
