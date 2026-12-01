"""CPU metadata for an acquired sr-36 StageLoader slot."""
import numpy as np


def slot_positions(ids, eos, cu, pos, keep):
    n = ids.size
    if not n:
        cu[0] = 0
        return 1, 0
    rows = keep.reshape(ids.shape)
    rows[:, 0] = False
    np.not_equal(ids[:, :-1], eos, out=rows[:, 1:])
    starts = np.flatnonzero(~keep)
    k = len(starts)
    cu[:k] = starts
    cu[k] = n
    lengths = np.diff(cu[:k + 1])
    pos.fill(1)
    pos[0] = 0
    # Before a reset the position is previous_length - 1.
    pos[starts[1:]] = 1 - lengths[:-1]
    np.cumsum(pos, out=pos)
    return k + 1, int(lengths.max())
