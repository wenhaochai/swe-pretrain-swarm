"""Expected paired document turnover under the actual systematic PPS sampler."""
import numpy as np


def intervals(sampler):
    # Hit iff u mod 1 is in [-c_curr,-c_prev) mod 1. Split wrapping arcs.
    n = sampler.N
    start = np.zeros(n)
    length = np.zeros(n)
    length[sampler.always_idx] = 1.
    idx = sampler.rest_idx
    start[idx] = (-sampler.rest_c_curr) % 1.
    length[idx] = sampler.rest_c_curr - sampler.rest_c_prev
    stop = start + length
    return np.stack((start, np.minimum(stop, 1.), np.zeros(n), np.maximum(stop-1., 0.)), axis=1), length


def compare(s0, s1, eff):
    a, p = intervals(s0); b, q = intervals(s1)
    intersect = np.zeros_like(p)
    for i in (0, 2):
        for j in (0, 2):
            intersect += np.maximum(0., np.minimum(a[:, i+1], b[:, j+1]) - np.maximum(a[:, i], b[:, j]))
    # Fraction replaced, symmetric in the two arms (not a per-step estimate).
    denom = np.dot(p+q, eff)
    return np.dot(abs(p-q), eff)/denom, np.dot(p+q-2*intersect, eff)/denom


def audit(plans, repo_ids, eff):
    from train import GoldenEpochResampler
    for name in ('baseline','constant','exact'):
        a = GoldenEpochResampler(plans['actual'], repo_ids, set(), seed=777)
        b = GoldenEpochResampler(plans[name], repo_ids, set(), seed=777)
        minimum, paired = compare(a,b,eff)
        # Each repo has the same seed/phase in both arms since all docs have positive p.
        num = den = 0.
        for epoch in range(1024):
            x, y = a.sample_mask(epoch), b.sample_mask(epoch)
            num += np.dot(x != y, eff); den += np.dot(x,eff) + np.dot(y,eff)
        assert abs(num/den - paired) < .002, (num/den, paired)
        print('actual vs',name,'anchored marginal shift',minimum,'expected paired turnover',paired,'1024 epoch check',num/den)
