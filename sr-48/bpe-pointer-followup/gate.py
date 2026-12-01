"""Fixed queries for paired copy-head validation on reserved training sessions."""
import math
import numpy as np


def validation_plan(offsets, categories, docs, window, seed, queries=128):
    if window < 2 or queries < 1:
        raise ValueError('window >= 2 and queries >= 1 required')
    plan = []
    for doc in sorted(set(map(int, docs))):
        rng = np.random.default_rng((seed, doc, 9876))
        lo, hi = map(int, offsets[doc])
        if hi - lo < 2:
            continue
        lo += int(rng.integers(max(1, hi - lo - window + 1)))
        hi = min(hi, lo + window)
        targets = np.asarray(categories[lo + 1:hi])
        pos = np.flatnonzero((targets == 6) | (targets == 7))
        if pos.size:
            pos = np.sort(rng.choice(pos, min(queries, pos.size), replace=False))
            plan.append((doc, lo, hi, tuple(map(int, pos))))
    return tuple(plan)


def keep_pointer(base_nats, pointer_nats, target_bytes):
    return (target_bytes > 0 and math.isfinite(base_nats) and math.isfinite(pointer_nats)
            and 0 <= pointer_nats < base_nats)


def reserve_sources(n, count, seed):
    """Reserve source sessions before tokenizer fitting; leave at least one for training."""
    if n < 1 or count < 0 or count >= n:
        raise ValueError('require 0 <= count < number of source sessions')
    rng = np.random.default_rng((seed, 9911))
    return tuple(map(int, rng.choice(n, size=count, replace=False)))


def retained_holdout(reserved, doc_indices):
    """Map source IDs to post-retokenization rows, preserving random split order."""
    rows = {int(src): row for row, src in enumerate(doc_indices)}
    if len(rows) != len(doc_indices):
        raise ValueError('repeated source session after retokenization')
    return tuple(rows[src] for src in reserved if src in rows)
