"""Split ordered documents at prefixes nearest the equal source-token targets.

Reused from Group D (`sr-54/balanced-shards@c7ca517` / `sr-56/token-balanced-shards`).
"""
import numpy as np


def token_bounds(lengths, workers):
    lengths = np.asarray(lengths, dtype=np.int64)
    n = len(lengths)
    if lengths.ndim != 1 or not 1 <= workers <= n or np.any(lengths < 0):
        raise ValueError("expected nonnegative document lengths and 1 <= workers <= documents")
    prefix = np.concatenate(([0], np.cumsum(lengths)))
    total = int(prefix[-1])
    if total == 0:
        return np.linspace(0, n, workers + 1, dtype=np.int64)
    bounds = [0]
    for i in range(1, workers):
        target = total * i // workers
        hi = int(np.searchsorted(prefix, target))
        k = hi - int(hi > 0 and target - prefix[hi - 1] <= prefix[hi] - target)
        bounds.append(min(n - (workers - i), max(bounds[-1] + 1, k)))
    return np.array(bounds + [n], dtype=np.int64)
