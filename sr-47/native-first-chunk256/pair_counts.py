"""Count eligible causal attention pairs on the first 64 native TRAIN batches; not packaged."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'),'/task']
import model as M
import train as T


def pairs(cu):
    n=cu.long().diff()
    return int((n*(n+1)//2).sum())


def main():
    torch.set_num_threads(1)
    src=T.load_tokens('/data/train'); length=32768; batch=16; steps=64
    # Only the deterministic window selector is needed; do not launch the pin-memory feeder.
    with patch.object(T.threading.Thread,'start',lambda self:None):
        loader=T.Loader(src,length,batch,0,8,data_seed=42)
    totals=np.zeros(2,np.int64); windows=[]; cuts=0
    for i in range(steps*batch):
        row=torch.from_numpy(loader.window(i)); cu,_=M.doc_boundaries(row[None]); local=M.first_chunk_bounds(cu,length,256)
        assert local[-1]==length and local.diff().min()>0 and local.diff().max()<=256
        n,m=pairs(cu),pairs(local); assert 0<m<=n; totals+=(n,m); windows.append(m/n); cuts+=len(local)-len(cu)
    full,chunk=map(int,totals); ratio=chunk/full
    print(json.dumps(dict(windows=len(windows),positions=len(windows)*length,new_boundaries=cuts,
                          full_pairs=full,chunk_pairs=chunk,layer1_retained=ratio,
                          six_layer_pair_reduction=(1-ratio)/6,retained_q10_q50_q90=np.quantile(windows,[.1,.5,.9]).tolist())))


if __name__=='__main__': main()
