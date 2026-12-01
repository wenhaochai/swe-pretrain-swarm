"""Contiguous, ordered ranges for a fixed-size worker pool."""
import numpy as np


def make_tasks(n_docs, workers):
    count = 1 if workers == 1 else max(1, min(n_docs, 4 * workers))
    bounds = np.linspace(0, n_docs, count + 1, dtype=np.int64)
    return [(i, int(lo), int(hi)) for i, (lo, hi) in enumerate(zip(bounds, bounds[1:]))]
