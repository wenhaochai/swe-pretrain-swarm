"""Produce sorted sparse-embedding rows from uint32 windows, without a global int64 copy."""
import numpy as np


class BatchRows:
    """One scratch bitmap per loader thread. Returned arrays own independent storage."""
    def __init__(self, vocab):
        if vocab <= 0:
            raise ValueError('vocab must be positive')
        self.seen = np.zeros(vocab, dtype=np.bool_)

    def prepare(self, windows, lo, local_batch):
        if not (0 <= lo < len(windows) and 1 <= local_batch <= len(windows) - lo):
            raise ValueError('invalid rank slice')
        shape = windows[lo].shape
        if len(shape) != 1:
            raise ValueError('expected one-dimensional token windows')
        ids = np.empty((local_batch, *shape), dtype=np.int64)
        self.seen.fill(False)
        for j,w in enumerate(windows):
            if w.dtype != np.uint32 or w.shape != shape:
                raise ValueError('expected equal-sized uint32 windows')
            # uint32 prevents negative indices; numpy raises on IDs outside vocab.
            self.seen[w] = True
            if lo <= j < lo + local_batch:
                ids[j-lo] = w
        return ids, np.flatnonzero(self.seen).astype(np.int64, copy=False)
