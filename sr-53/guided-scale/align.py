"""Training-only target generation. Scores the key carrying the first token of a copied span."""
import numpy as np


def spans(ids, cats, valid, starts, canon, rng, cap=384):
    ids = canon[ids.reshape(-1)]
    n = len(ids)
    query = np.flatnonzero(((cats == 6) | (cats == 7)) & valid)
    query = query[query + 3 < n]
    docs = np.repeat(np.arange(len(starts) - 1), np.diff(starts))
    query = query[docs[query] == docs[query + 3]]
    # Include common spans as well as the beginning of a new copy. Limit CPU cost on long calls.
    if query.size > cap * 5:
        query = rng.choice(query, cap * 5, replace=False)
    # Stable order by triplet then position, so a search locates prior exact donors.
    tri = ((ids[:-2].astype(np.int64) << 32) | (ids[1:-1].astype(np.int64) << 16) | ids[2:])
    sort = np.argsort(tri, kind='stable')
    inv = np.empty_like(sort)
    inv[sort] = np.arange(len(sort))
    j = inv[query + 1] - 1
    donor = sort[j.clip(min=0)]
    # Skip at most two overlapping occurrences of the same triplet.
    for _ in range(2):
        j -= ((j >= 0) & (donor + 2 > query) & (tri[donor] == tri[query + 1]))
        donor = sort[j.clip(min=0)]
    use = (j >= 0) & (tri[donor] == tri[query + 1]) & (donor + 2 <= query) & (docs[query] == docs[donor])
    sel = np.flatnonzero(use)
    if len(sel) > cap:
        sel = rng.choice(sel, cap, replace=False)
    q, d = query[sel], donor[sel]
    # A hard negative follows the same token as the current query but leads somewhere else.
    sort = np.argsort(ids, kind='stable')
    inv = np.empty_like(sort)
    inv[sort] = np.arange(n)
    rr = inv[q, None] - np.arange(1, 17)
    earlier = sort[rr.clip(min=0)]
    hard = earlier + 1
    ok = (rr >= 0) & (ids[earlier] == ids[q, None]) & (docs[earlier] == docs[q, None])
    start = np.asarray(starts)[docs[q], None]
    uni = start + ((q[:, None] - start + 1) * rng.random((len(q), 48))).astype(np.int64)
    hard = np.where(ok, hard, uni[:, :16])
    nearby = np.clip(d[:, None] + np.array([-9,-4,-2,-1,1,2,4,9]), start, q[:, None])
    keys = np.column_stack((d, hard, nearby, uni[:,16:]))
    # Never penalize a key that carries the right first token. Unlike the positive it
    # need not share the rest of the continuation, so ignore rather than reward it.
    mask = ids[keys[:, 1:]] != ids[q + 1, None]
    return q, keys, mask


def guided_loss(q, k, examples):
    import torch
    iq, ik, mask = examples
    # Advanced-index the single designated global head directly; no multi-head slice copies.
    head = q.shape[1] // 2
    qh = q[iq, head].float()
    kh = k[ik, head].float()
    scores = (qh[:, None] * kh).sum(-1) * q.shape[-1] ** -0.5
    scores = torch.cat((scores[:, :1], scores[:, 1:].masked_fill(~mask, -10000.)), 1)
    return (scores.logsumexp(1) - scores[:, 0]).sum() / max(32, len(iq))
