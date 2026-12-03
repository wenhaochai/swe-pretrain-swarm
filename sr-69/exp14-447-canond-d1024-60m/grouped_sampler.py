"""Vectorized GoldenEpochResampler initializer matching sr-30/exp04's exact RNG contract (credit: sr-56/grouped-sampler-init@965b4af0)."""
import numpy as np


def grouped_sampler(parent):
    class GroupedSampler(parent):
        def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
            self.N = len(p_inc)
            take = p_inc > 0.0
            if holdout_set:
                excluded = np.fromiter((i for i in holdout_set if 0 <= i < self.N), dtype=np.intp)
                take[excluded] = False
            idx = np.flatnonzero(take)
            if len(idx) == 0:
                self.always_idx = np.zeros(0, dtype=np.int64)
                self.rest_idx = np.zeros(0, dtype=np.int64)
                self.rest_c_prev = np.zeros(0, dtype=np.float64)
                self.rest_c_curr = np.zeros(0, dtype=np.float64)
                self.rest_u0 = np.zeros(0, dtype=np.float64)
                return
            idx = idx[np.lexsort((idx, -p_inc[idx].astype(np.float64), repo_ids[idx]))]
            repo = repo_ids[idx]
            first = np.r_[0, np.flatnonzero(repo[1:] != repo[:-1]) + 1]
            always = first[p_inc[idx[first]].astype(np.float64) >= 0.999]
            self.always_idx = idx[always].astype(np.int64, copy=False)
            rest = np.ones(len(idx), dtype=bool)
            rest[always] = False
            self.rest_idx = idx[rest].astype(np.int64, copy=False)
            lens = np.diff(np.r_[first, len(idx)]) - (~rest[first]).astype(np.int64)
            # In parent GoldenEpochResampler, rng.random() is drawn iff rest_grp is non-empty (lens > 0).
            rng = np.random.default_rng((int(seed), 424242))
            nz = lens > 0
            u_grp = np.zeros(len(first), dtype=np.float64)
            if np.any(nz):
                u_grp[nz] = rng.random(int(nz.sum()))
            self.rest_u0 = np.repeat(u_grp, lens)
            ps = p_inc[self.rest_idx].astype(np.float64)
            self.rest_c_curr = np.empty_like(ps)
            self.rest_c_prev = np.empty_like(ps)
            ends = np.cumsum(lens)
            for hi, n in zip(ends, lens):
                if n:
                    lo = hi - n
                    np.cumsum(ps[lo:hi], out=self.rest_c_curr[lo:hi])
                    self.rest_c_prev[lo] = 0.0
                    self.rest_c_prev[lo + 1 : hi] = self.rest_c_curr[lo : hi - 1]

    return GroupedSampler
