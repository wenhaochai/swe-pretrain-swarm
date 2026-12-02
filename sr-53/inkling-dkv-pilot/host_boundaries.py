import numpy as np
import torch


def host_boundaries(ids, eos_id):
    """Cumulative int32 lengths for a nonempty [B,T] CPU loader array."""
    starts = np.empty(ids.shape, dtype=bool)
    starts[:, 0] = True
    np.equal(ids[:, :-1], eos_id, out=starts[:, 1:])
    positions = np.flatnonzero(starts)
    cu = np.empty(positions.size + 1, dtype=np.int32)
    cu[:-1] = positions
    cu[-1] = ids.size
    return torch.from_numpy(cu), int(np.diff(cu).max())
