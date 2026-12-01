"""Nonempty ordered shards, using each source session's token count as its cost."""
import numpy as np


def token_bounds(offsets, indices, workers):
    n = len(indices)
    if not 1 <= workers <= n:
        raise ValueError('require 1 <= workers <= number of selected sessions')
    rows = offsets[indices].astype(np.int64, copy=False)
    lengths = rows[:, 1] - rows[:, 0]
    if np.any(lengths < 0):
        raise ValueError('negative session length')
    prefix = np.empty(n + 1, dtype=np.int64)
    prefix[0] = 0
    np.cumsum(np.maximum(lengths, 1), out=prefix[1:])
    bounds = [0]
    for j in range(1, workers):
        target = int(prefix[-1]) * j / workers
        cut = int(prefix.searchsorted(target))
        if target - prefix[cut - 1] < prefix[cut] - target:
            cut -= 1
        bounds.append(min(n - workers + j, max(bounds[-1] + 1, cut)))
    return np.array([*bounds, n], dtype=np.int64)
