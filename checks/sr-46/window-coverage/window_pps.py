"""Diagnostic only: stratified inverse-CDF sampling of windows with argument targets.

Use with exact judge masks prepared per document. Values index unique window
logit computations; weights refer to SUM of loss, not mean. Keep the random
plan fixed across checkpoint candidates. Denominator is full-panel span bytes.
"""
import numpy as np


def sample(counts, budget, rng):
    weights = np.asarray(counts, dtype=np.int64)
    if weights.ndim != 1 or np.any(weights < 0) or budget < 1:
        raise ValueError('expected nonnegative target counts and a positive budget')
    active = np.flatnonzero(weights)
    if len(active) <= budget:
        return active, np.ones(len(active))
    total = int(weights.sum()); end = np.cumsum(weights)
    # One uniform draw per equal-mass stratum. Ordered stratification gives
    # E[multiplicity_i] = budget * target_count_i / total, including repeats.
    u = (np.arange(budget) + rng.random(budget)) * (total / budget)
    chosen, mult = np.unique(np.searchsorted(end, u, side='right'), return_counts=True)
    return chosen, mult * (total / budget) / weights[chosen]


def selftest():
    rng = np.random.default_rng(46)
    counts = np.array([0, 5, 50, 1, 1000, 0, 11]); values = counts*np.array([0, 12, 0.3, 22, 1.2, 0, 0.5])
    for k in (1, 2, 3, 8):
        estimates=[]
        for _ in range(4096):
            ids, scale = sample(counts,k,rng)
            assert len(ids)<=k and np.all(counts[ids]>0)
            np.testing.assert_allclose(counts[ids] @ scale, counts.sum(), rtol=1e-14)
            estimates.append(values[ids] @ scale)
        err=abs(np.mean(estimates)-values.sum()); se=np.std(estimates,ddof=1)/len(estimates)**.5
        assert err<=5*se+1e-10
    for c,k in [([0,0],1), ([0,7],2), ([1,0,3],2)]:
        ids,s=sample(c,k,rng); np.testing.assert_array_equal(ids,np.flatnonzero(c)); assert np.all(s==1)
    print('PASS: empty, sparse, repeated draws, cost bound, constant-loss exactness, nonconstant-loss mean')


if __name__=='__main__': selftest()
