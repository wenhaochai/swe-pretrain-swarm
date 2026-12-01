"""Fit a lexical domain-density ratio. Tables are training-only."""
import numpy as np
import torch

BITS = 18
MASK = (1 << BITS) - 1


def pair_id(a, b):
    # LCG-style mix, identical for torch and numpy signed int64.
    h = 73856093 * a + 19349663 * b
    return (h ^ (h >> 17)) & MASK


def fit(toks, cats, offs, excluded, canon, seed, limit=1 << 24):
    rng = np.random.default_rng(seed + 7531)
    chunks = []
    total = 0
    for d in rng.permutation(len(offs)):
        if int(d) in excluded:
            continue
        lo, hi = map(int, offs[d]); hi = min(hi, lo + limit - total + 1)
        if hi-lo < 2:
            continue
        # Clip individual sessions rather than allowing one long file to set the prior.
        length = min(hi-lo, 65536)
        lo += int(rng.integers(hi-lo-length+1)); hi = lo+length
        chunks.append((lo, hi)); total += length - 1
        if total >= limit:
            break
    big = np.zeros((9, MASK + 1), dtype=np.float64)
    uni = np.zeros((9, len(canon)), dtype=np.float64)
    for a in range(0,len(chunks),64):
        c = chunks[a:a+64]
        old = np.concatenate([toks[lo:hi-1] for lo,hi in c]); new = np.concatenate([toks[lo+1:hi] for lo,hi in c])
        roles = np.concatenate([cats[lo+1:hi] for lo,hi in c]).astype('int64')
        x, y = canon[old], canon[new]
        bi = pair_id(x, y)
        big += np.bincount(bi + (MASK+1)*roles,minlength=big.size).reshape(big.shape)
        uni += np.bincount(y + len(canon)*roles,minlength=uni.size).reshape(uni.shape)

    def ratio(hist):
        tgt = hist[6] + hist[7]; bg = hist.sum(0) - tgt
        # Shared empirical prior, shrinking unreliable ratios toward one.
        base = (tgt + bg + 1) / (tgt + bg + 1).sum()
        if tgt.sum() == 0 or bg.sum() == 0:
            return np.ones_like(base)
        pt = (tgt + (hist.shape[1] * .25)*base) / (tgt.sum() + hist.shape[1] * .25)
        pb = (bg + (hist.shape[1] * .25)*base) / (bg.sum() + hist.shape[1] * .25)
        return np.clip(pt/pb, .01, 100.)

    u, b = ratio(uni)**.22, ratio(big)**.33
    den, num = np.zeros(9), np.zeros(9)
    for lo,hi in chunks:
        x, y = canon[toks[lo:hi-1]], canon[toks[lo+1:hi]]
        role = cats[lo+1:hi]; w = np.clip(u[y]*b[pair_id(x,y)],.35,3)
        den += np.bincount(role,minlength=9); num += np.bincount(role,weights=w,minlength=9)
    norm = np.divide(den, num, out=np.ones(9), where=num>0)
    return u.astype('float32'), b.astype('float32'), norm.astype('float32')


def apply(cur, nxt, role, canon, u, b, norm):
    x, y = canon[cur], canon[nxt]
    w = (u[y] * b[pair_id(x,y)]).clamp_(.35,3.) * norm[role]
    return torch.where((role == 6) | (role == 7), 1., w)
