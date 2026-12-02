"""TRAIN-only audit: same-session preceding tokens for next-token CE targets in packed native windows."""
import json
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'), '/task']
import model as M
import train as T


def main(out):
    torch.set_num_threads(1); n=32768; batch=16
    src=T.load_tokens('/data/train'); offsets=np.load('/data/train/offsets.npy'); starts=offsets[:,0]
    assert starts[0]==0 and offsets[-1,1]==len(src) and np.array_equal(starts[1:],offsets[:-1,1])
    with patch.object(T.threading.Thread,'start',lambda self:None):
        loader=T.Loader(src,n,batch,0,8,42)
    order=(np.arange(loader.n)*loader.a+loader.b)%loader.n
    assert len(np.unique(order))==loader.n
    # Every within-window target except the first position is scored. The BOS
    # after a packed EOS is scored but has zero same-session preceding tokens.
    counts=np.zeros((loader.n,6),dtype=np.int64)
    for j,k in enumerate(order):
        lo=int(k*n); hi=lo+n; inner=starts[np.searchsorted(starts,lo,'right'):np.searchsorted(starts,hi)]
        cuts=np.r_[0,inner-lo,n]; widths=np.diff(cuts)
        if j<32:
            x=torch.from_numpy(loader.window(j))[None]; cu,mx=M.doc_boundaries(x)
            assert np.array_equal(cu.numpy(),cuts) and mx==max(widths)
        counts[j]=[n-1, sum(widths*(widths-1)//2),len(inner),*[sum(np.maximum(0,widths-h)) for h in (4096,16384,24576)]]
    def summary(rows):
        targets,history,boundaries,*above=map(int,rows.sum(0)); return dict(windows=len(rows),targets=targets,mean_same_session_history=history/targets,zero_history_targets=boundaries,history_fraction={str(k):v/targets for k,v in zip((4096,16384,24576),above)})
    result=dict(first_1000_updates=summary(counts[:1000*batch]),all_eligible=summary(counts),eos_checks=32,unused_tail_tokens=len(src)%n)
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__': main(Path(sys.argv[1]))
