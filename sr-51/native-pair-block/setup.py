"""Benchmark just the uninstrumented initializer sampler on full TRAIN; new output path."""
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'native32k-directed/recipe'))
from count_init import sample_pairs


def main():
    data,out=map(Path,sys.argv[1:]);src=np.memmap(data/'tokens.bin',dtype=np.uint32,mode='r');off=np.load(data/'offsets.npy',allow_pickle=False)
    rows=[]
    for seed,order in [(0,(4096,64)),(1,(64,4096))]:
        for block in order:
            start=time.monotonic();z=sample_pairs(src,off,set(),128256,seed+8301,window=block);end=time.monotonic();assert len(z)==2**22
            rows.append(dict(seed=seed,block=block,pairs=len(z),seconds=end-start,distinct_pairs=len(np.unique(z))));print(rows[-1],flush=True)
    with out.open('x') as f:json.dump(rows,f,indent=2);f.write('\n')

if __name__=='__main__':main()
