"""Compare budget-matched checkpoint estimators against a full train-panel sum.

Consumes a temporary array of per-window sufficient statistics, not model output.
Two negative-log-probability proxies are fit-only unigrams, one all-token vs one
argument-only; neither uses the eval rows in fitting or is an Inkling checkpoint.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from window_pps import sample


def compare(rows,byte_total,seed=46):
    rng=np.random.default_rng(seed); docs=[np.asarray(doc, dtype=np.float64) for doc in rows]; exact=sum(x[:,1:].sum(axis=0) for x in docs)/byte_total
    # Keep the exact per-document cost of the original prefix policy. A doc with
    # no early arguments is outside this paired design; the caller must exclude it.
    if any(not np.any(x[:2,0]) for x in docs): raise ValueError('filter empty-prefix documents first')
    prefix=sum(x[:2,1:].sum(axis=0) for x in docs)/sum(x[:2,0].sum() for x in docs)*sum(x[:,0].sum() for x in docs)/byte_total
    estimates=[];cost=[]
    for _ in range(256):
        acc=np.zeros(2);n=0
        for x in docs:
            ids,s=sample(x[:,0],np.count_nonzero(x[:2,0]),rng);acc+=s@x[ids,1:];n+=len(ids)
        estimates.append(acc/byte_total);cost.append(n)
    est=np.asarray(estimates);err=est-exact
    return dict(full_bpb=exact.tolist(),prefix_count_extrapolated_bpb=prefix.tolist(),mean_sampled_bpb=est.mean(axis=0).tolist(),sampled_rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),mean_windows=np.mean(cost),prefix_windows=sum(int(np.count_nonzero(x[:2,0])) for x in docs),full_arg_windows=sum(int(np.count_nonzero(x[:,0])) for x in docs),draws=len(est))
