"""A training-only secondary-attempt weight; no state is needed by the scorer."""
import numpy as np


def _gram_rows(toks, cats, width, limit=None):
    """Exact byte keys for token tuples entirely within contiguous argument tags."""
    arg = (cats == 6) | (cats == 7)
    changes = np.flatnonzero(np.diff(arg, prepend=False, append=False))
    starts, stops = changes[::2], changes[1::2]
    lengths = np.maximum(0, stops - starts - width + 1)
    ends = np.cumsum(lengths)
    total = int(ends[-1]) if len(ends) else 0
    dt = np.dtype((np.void, toks.dtype.itemsize * width))
    if not total:
        return np.empty(0, dtype=dt)
    n = min(limit, total) if limit else total
    ordinal = (2*np.arange(n, dtype=np.int64) + 1) * total // (2*n)
    span = np.searchsorted(ends, ordinal, side='right')
    pos = starts[span] + ordinal - (ends[span] - lengths[span])
    return np.ascontiguousarray(toks[pos[:, None] + np.arange(width)]).view(dt).ravel()


def secondary_weights(toks, cats, offs, by_inst, is_prim, dup_rel, width=16, limit=512):
    """Lift the duplicate weight toward one, proportionally to novel suffix endpoints.

    A 50% interpolation retains a preference for one canonical solution even when
    its alternative has entirely new actions. Missing argument evidence reverts
    to the baseline duplicate discount. Held-out docs do not appear in by_inst.
    """
    weights = np.where(is_prim, 1., float(dup_rel))
    seen = 0
    novelty = 0.
    def grams(i, cap=None):
        lo, hi = offs[i]
        return _gram_rows(toks[lo:hi], cats[lo:hi], width, cap)
    for docs in by_inst.values():
        if len(docs) == 1:
            continue
        primary, = (i for i in docs if is_prim[i])
        ref = np.unique(grams(primary))
        if not len(ref):
            continue
        for i in docs:
            if i == primary:
                continue
            query = grams(i, limit)
            if len(query):
                at = np.searchsorted(ref, query).clip(max=len(ref)-1)
                frac = np.mean(ref[at] != query)
                weights[i] += 0.5 * (1. - dup_rel) * frac
                seen += 1
                novelty += frac
    return weights, {'n_secondary_scored': seen, 'mean_secondary_novelty': novelty / max(1, seen)}
