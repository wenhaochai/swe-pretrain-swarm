"""Timed TRAIN-only marginal fit; uses the directed initializer's pair sample."""
import numpy as np
import torch


def sample_pairs(toks, offsets, excluded, vocab, seed, limit=2**22, window=4096):
    # Equal inclusion probability per eligible start, proportional to document
    # length. Short documents contribute all pairs if selected; no cross-doc pair.
    rng = np.random.default_rng(seed)
    ids = np.array([i for i,(a,b) in enumerate(offsets) if i not in excluded and b-a > 1], dtype=np.int64)
    if not len(ids) or limit <= 0:
        return np.empty(0,dtype=np.int64)
    lens = offsets[ids,1] - offsets[ids,0] - 1
    full = int(lens.sum()) <= limit
    if full:
        order = ids
    else:
        # A circular block of pair *indices* has no boundary bias. Rotation
        # never creates a pair from the end of a document to the beginning.
        ends = np.cumsum(lens)
    out = np.empty(min(limit,int(lens.sum())),dtype=np.int64); used = 0; it = 0
    while used < len(out):
        if full:
            j = it; it += 1
        else:
            j = np.searchsorted(ends,rng.integers(int(ends[-1])),side='right')
        a = int(offsets[ids[j],0]); m = int(lens[j]); n = m if full else min(window,len(out)-used)
        if full:
            at = np.arange(m,dtype=np.int64)
        else:
            at = (rng.integers(m)+np.arange(n,dtype=np.int64)) % m
        x = toks[a+at].astype(np.int64); y = toks[a+at+1].astype(np.int64)
        if x.min()<0 or y.min()<0 or x.max()>=vocab or y.max()>=vocab:
            raise ValueError('token ID outside fitted vocabulary')
        out[used:used+n] = x*vocab+y; used += n
    return out


def fit_bias(toks, offsets, vocab, seed, excluded=()):
    pairs = sample_pairs(toks, offsets, set(excluded), vocab, seed+8301)
    if not len(pairs):
        raise ValueError("empty TRAIN sample")
    counts = np.bincount(pairs % vocab, minlength=vocab)
    bias = torch.from_numpy(np.log1p(counts)).float()
    return bias - bias.mean()
