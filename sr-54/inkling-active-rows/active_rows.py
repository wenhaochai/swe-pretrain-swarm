"""Sorted embedding rows touched by a nonempty global batch of valid token IDs."""
import numpy as np


def active_rows(windows, vocab_size):
    seen = np.zeros(vocab_size, dtype=np.bool_)
    for ids in windows:
        seen[ids] = True
    return np.flatnonzero(seen).astype(np.int64, copy=False)
