"""Predictive posterior means from past active, now-observed continuations only."""
import numpy as np
GRID = np.array([0., .05, .2, .5, .8])
LOG_BASE = np.log1p(-GRID)
LOG_COPY = np.array([-np.inf, *np.log(GRID[1:])])

def means(ids, eos, cand, order, nll):
    # nll[i] is the base loss for ids[i+1]; the final entry is never read.
    out = np.zeros((2,len(ids)))
    lp = np.zeros((4,len(GRID)))  # global, then k=2,4,8
    slot = {2:1,4:2,8:3}
    for i,token in enumerate(ids):
        if token == eos:
            lp.fill(0.)
            continue
        if i and cand[i-1]>=0:
            # The common base likelihood cancels, even on an inactive prediction.
            lr = (np.logaddexp(LOG_BASE, LOG_COPY + nll[i-1])
                  if token == cand[i-1] else LOG_BASE)
            lp[[0,slot[order[i-1]]]] += lr
        if cand[i]>=0:
            probs = lp[[0,slot[order[i]]]]
            probs = np.exp(probs-probs.max(axis=1,keepdims=True))
            out[:,i] = (probs @ GRID)/probs.sum(axis=1)
    return out
