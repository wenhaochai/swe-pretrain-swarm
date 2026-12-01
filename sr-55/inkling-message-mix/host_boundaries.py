"""Packed boundaries for a host-resident 2-D NumPy token batch; send cu with IDs."""
import numpy as np
import torch


def host_boundaries(ids,eos_id):
    b,t=ids.shape
    if min(b,t)<1 or b*t>np.iinfo(np.int32).max:
        raise ValueError('expected a nonempty batch fitting int32 boundaries')
    starts=np.empty((b,t),dtype=bool)
    starts[:,0]=True
    np.equal(ids[:,:-1],eos_id,out=starts[:,1:])
    pos=np.flatnonzero(starts)
    cu=np.empty(len(pos)+1,dtype=np.int32);cu[:-1]=pos;cu[-1]=b*t
    return torch.from_numpy(cu),int(np.diff(cu).max())
