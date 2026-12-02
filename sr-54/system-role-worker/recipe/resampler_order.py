"""Yield eligible document indices in the original sampler's total order."""
import numpy as np


def groups(p_inc, repo_ids, holdout_set):
    eligible = p_inc > 0.0
    excluded = np.fromiter((i for i in holdout_set if 0 <= i < len(eligible)), dtype=np.intp)
    eligible[excluded] = False
    ids = np.flatnonzero(eligible)
    if not len(ids):
        return
    repos = repo_ids[ids]
    perm = np.lexsort((ids, -p_inc[ids].astype(np.float64), repos))
    ids = ids[perm]
    repos = repos[perm]
    starts = np.flatnonzero(repos[1:] != repos[:-1]) + 1
    yield from np.split(ids, starts)
