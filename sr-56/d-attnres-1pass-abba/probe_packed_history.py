"""Available causal history (not effective attention) for the same packed targets at 4K and 32K."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).parent))
from probe_packed_weights import packed_prefix
from check_train_args import t


def histories(pos,starts,width):
    doc=pos-starts[np.searchsorted(starts,pos,side='right')-1]
    return np.minimum(doc,pos%width),doc


def check():
    rng=np.random.default_rng(5616)
    for width in (4,8,16,32):
        for _ in range(16):
            ids=rng.integers(0,10,96); ids[ids==0]=t.M.EOS_ID
            cu,_=t.M.doc_boundaries(torch.from_numpy(ids.reshape(-1,width)))
            ref=np.concatenate([np.arange(b-a) for a,b in zip(cu[:-1].tolist(),cu[1:].tolist())])
            starts=np.r_[0,np.flatnonzero(ids[:-1]==t.M.EOS_ID)+1]
            got,_=histories(np.arange(len(ids)),starts,width)
            np.testing.assert_array_equal(got,ref)


def main():
    check(); size=128*32768; mask,sessions,repos=packed_prefix(size)
    ids=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32,shape=(size,))
    starts=np.r_[0,np.flatnonzero(ids[:-1]==t.M.EOS_ID)+1]
    assert np.isin(sessions,starts).all()
    print(json.dumps(dict(prefix_tokens=size,sessions=len(sessions),repos=repos,extra_eos_boundaries=len(starts)-len(sessions))),flush=True)
    for name,select in [('argument',mask),('other',~mask)]:
        pos=np.flatnonzero(select); small,doc=histories(pos,starts,4096); large,_=histories(pos,starts,32768)
        # Paired comparison: drop positions with no same-document history at either width.
        keep=small>0; x,y,d=small[keep],large[keep],doc[keep]
        assert (y>=x).all() and (y<=d).all()
        print(json.dumps(dict(group=name,targets=len(x),excluded=int((~keep).sum()),
              mean_4k=x.mean(),mean_32k=y.mean(),gained=(y>x).mean(),at_least_4k=(y>=4096).mean(),
              at_least_16k=(y>=16384).mean(),doc_too_short_16k=(d<16384).mean(),
              window_cut_16k=((d>=16384)&(y<16384)).mean())),flush=True)


if __name__=='__main__': main()
