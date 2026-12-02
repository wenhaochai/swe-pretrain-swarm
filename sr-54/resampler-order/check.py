import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'system-role-worker/recipe'),'/task']
import train as T
import collections
src=subprocess.check_output(['git','-C',str(here),'show','985e99e5:sr-54/system-role-worker/recipe/train.py'],text=True)
ns=dict(np=np,collections=collections); exec(src[src.index('class GoldenEpochResampler:'):src.index('def build_eval_aligned_bins')],ns)
constructors=(ns['GoldenEpochResampler'],T.GoldenEpochResampler)


def check(a,b):
    assert vars(a).keys()==vars(b).keys() and a.N==b.N
    for k in vars(a).keys()-{'N'}:
        x,y=getattr(a,k),getattr(b,k); assert (x.dtype,x.shape,x.tobytes())==(y.dtype,y.shape,y.tobytes())
    for epoch in (0,1,2,17,1024): assert np.array_equal(a.sample_mask(epoch),b.sample_mask(epoch))


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6]); rng=np.random.default_rng(5407)
    for n in (0,1,17,317):
        p=rng.choice([0.,.999,1.,.25,.5,np.nan],n); repos=rng.integers(-2,5,n); hold={-1,n+1,2}
        check(*(f(p,repos,hold,17) for f in constructors))
    n=len(np.load('/data/train/offsets.npy',mmap_mode='r')); p=rng.choice([0.,.2,.5,.9,.999,1.],n);hold=set(range(0,n,113))
    for cardinality in (1,3072):
        repos=rng.integers(0,cardinality,n,dtype=np.int32)
        for pair in range(6):
            vals={}; rows={}
            for arm in (pair%2,1-pair%2):
                w=time.perf_counter(); c=time.process_time(); vals[arm]=constructors[arm](p,repos,hold,pair); rows[arm]=[time.perf_counter()-w,time.process_time()-c]
            check(vals[0],vals[1]); print(json.dumps(dict(n=n,repo_range=cardinality,pair=pair,seconds=rows)),flush=True)


if __name__=='__main__':main()
