"""Repo-first reduction of exact fit-document target IDs."""
from collections import defaultdict
import hashlib
import numpy as np


def sha(a): return hashlib.sha256(a.tobytes()).hexdigest()


def priors(keys, targets, vocab):
    groups=defaultdict(list)
    for i,key in enumerate(keys): groups[key].append(i)
    raw=np.zeros(vocab,np.int64); weighted=np.zeros(vocab,np.float64); summary=[]
    for key,docs in sorted(groups.items()):
        counts=np.zeros_like(raw)
        for i in docs: np.add.at(counts,targets(i),1)
        n=int(counts.sum()); raw+=counts
        if n: weighted+=counts/np.sqrt(n)
        summary.append([key,len(docs),n,sha(counts)])
    n=int(raw.sum())
    if n:
        weighted *= n/weighted.sum()
        assert np.isclose(weighted.sum(),n,rtol=1e-12)
    def bias(c): return np.log((c+8.)/(n+8.*vocab)).astype(np.float32)
    return raw,weighted,bias(raw),bias(weighted),summary
