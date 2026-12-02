"""Equivalent initializer for the sr-26 sampler; inherit its unchanged sample_mask."""
import numpy as np


def grouped_sampler(parent):
    class GroupedSampler(parent):
        def __init__(self, p_inc, repo_ids, holdout_set, seed):
            self.N = len(p_inc)
            take = p_inc > 0.
            if holdout_set:
                excluded = np.fromiter((i for i in holdout_set if 0 <= i < self.N), np.intp)
                take[excluded] = False
            idx = np.flatnonzero(take)
            idx = idx[np.lexsort((idx, -p_inc[idx].astype(np.float64), repo_ids[idx]))]
            repo = repo_ids[idx]
            first = np.r_[0, np.flatnonzero(repo[1:] != repo[:-1]) + 1] if len(idx) else idx
            # The parent grants at most the first item per nonempty repository.
            always = first[p_inc[idx[first]].astype(np.float64) >= .999]
            self.always_idx = idx[always]
            rest = np.ones(len(idx), dtype=bool)
            rest[always] = False
            self.rest_idx = idx[rest]
            lens = np.diff(np.r_[first, len(idx)]) - (~rest[first]).astype(np.int64)
            rng = np.random.default_rng((int(seed), 424242))
            nz = lens > 0
            u0_grp = np.zeros(len(first), dtype=np.float64)
            n_nz = int(nz.sum())
            if n_nz > 0:
                u0_grp[nz] = rng.random(n_nz)
            self.rest_u0 = np.repeat(u0_grp, lens)
            ps = p_inc[self.rest_idx].astype(np.float64)
            self.rest_c_curr = np.empty_like(ps)
            self.rest_c_prev = np.empty_like(ps)
            ends = np.cumsum(lens)
            for hi, n in zip(ends, lens):
                if n:
                    lo = hi - n
                    np.cumsum(ps[lo:hi], out=self.rest_c_curr[lo:hi])
                    self.rest_c_prev[lo] = 0.
                    self.rest_c_prev[lo+1:hi] = self.rest_c_curr[lo:hi-1]
    return GroupedSampler
