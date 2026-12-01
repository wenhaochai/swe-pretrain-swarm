"""Build Inkling training metadata while IDs still reside on the host."""
import numpy as np
import torch


def host_boundaries(ids, eos_id, device='cpu'):
    """ids: nonempty host ndarray [batch, time]; boundaries use flattened row order."""
    b,t=ids.shape
    if min(b,t)<1 or ids.size>np.iinfo(np.int32).max:
        raise ValueError('expected nonempty batch with int32-addressable tokens')
    starts=np.empty((b,t),dtype=np.bool_);starts[:,0]=True
    np.equal(ids[:,:-1],eos_id,out=starts[:,1:])
    pos=np.flatnonzero(starts);cu=np.empty(len(pos)+1,dtype=np.int32)
    cu[:-1]=pos;cu[-1]=ids.size
    return torch.from_numpy(cu).to(device),int(np.diff(cu).max())
