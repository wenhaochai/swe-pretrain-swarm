"""Fit a train-only argument prior and calibrate its strength on held-out rows."""
import math

import numpy as np
import torch
import torch.nn.functional as F


GRID = (0., .125, .25, .5, 1.)
_COUNT_CHUNK = 1 << 18


def _doc_order(n, capped):
    if not capped or n < 2:
        return range(n)
    # Near-golden-ratio stride spreads early picks over the corpus. Coprimality
    # makes this a permutation without allocating or shuffling an index array.
    stride = max(1, int(n * .61803398875))
    while math.gcd(stride, n) != 1:
        stride += 1
    return ((n // 2 + i * stride) % n for i in range(n))


def _accumulate(counts, ids):
    if ids.size < counts.size // 16:
        np.add.at(counts, ids, 1)  # avoid a vocabulary-sized scan for short docs
    else:
        counts += np.bincount(ids, minlength=counts.size)


def fit_log_ratio(toks, cats, offs, p_inc, holdout, vocab_size, *, max_tokens=None):
    """Add-one log P(token | argument) - log P(token) on eligible documents.

    offs contains half-open token ranges; holdout contains document indices.
    Inclusion probabilities determine eligibility, not token weights. All-6
    documents (tagger fallback) contribute only to the background distribution.
    With a token cap, visit documents in deterministic spread-out order and
    skip any that do not fit the remaining budget (no partial documents).
    Return None without genuine argument observations.
    """
    if vocab_size <= 0 or len(toks) != len(cats) or len(offs) != len(p_inc):
        raise ValueError("invalid vocabulary or misaligned corpus arrays")
    held = set(holdout)
    total = np.zeros(vocab_size, dtype=np.int64)
    argument = np.zeros_like(total)
    remaining = max_tokens
    if remaining is not None and (not isinstance(remaining, (int, np.integer)) or remaining < 0):
        raise ValueError("max_tokens must be a nonnegative integer")
    for doc in _doc_order(len(p_inc), remaining is not None):
        if remaining == 0:
            break
        p = p_inc[doc]
        if doc in held or not np.isfinite(p) or p <= 0:
            continue
        start, end = map(int, offs[doc])
        if not 0 <= start <= end <= len(toks):
            raise ValueError("invalid document offsets")
        if remaining is not None:
            if end - start > remaining:
                continue
            remaining -= end - start
        # An all-6 prefix is ambiguous until a different tag appears. Keep its
        # histogram only when the prefix crosses a chunk boundary.
        confirmed = False
        pending = None
        for lo in range(start, end, _COUNT_CHUNK):
            hi = min(lo + _COUNT_CHUNK, end)
            ids = np.asarray(toks[lo:hi], dtype=np.int64)
            if ids.min() < 0 or ids.max() >= vocab_size:
                raise ValueError("token outside vocabulary")
            tags = np.asarray(cats[lo:hi])
            if tags.dtype.kind not in 'iu' or tags.min() < 0 or tags.max() > 8:
                raise ValueError("invalid category ID")
            _accumulate(total, ids)
            if not confirmed:
                if np.all(tags == 6):
                    if hi < end:
                        if pending is None:
                            pending = np.zeros_like(total)
                        _accumulate(pending, ids)
                    continue
                confirmed = True
                if pending is not None:
                    argument += pending
                    pending = None
            arg_ids = ids[(tags == 6) | (tags == 7)]  # synthesized and copied arguments
            if arg_ids.size:
                _accumulate(argument, arg_ids)
    if not argument.any():
        return None

    def logp(counts):
        return np.log((counts + 1.) / (counts.sum() + vocab_size))

    return (logp(argument) - logp(total)).astype(np.float32)


@torch.no_grad()
def grid_nll(logits, targets, bias, chunk_rows=128):
    """Summed NLL in nats per grid strength for already selected causal rows."""
    if logits.ndim != 2 or targets.shape != (logits.size(0),) or bias.shape != (logits.size(1),):
        raise ValueError("expected aligned [N,V] logits, [N] targets and [V] bias")
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    dtype = torch.promote_types(logits.dtype, torch.float32)
    bias = bias.to(device=logits.device, dtype=dtype)
    sums = torch.zeros(len(GRID), dtype=torch.float64, device=logits.device)
    for start in range(0, len(logits), chunk_rows):
        rows = logits[start:start + chunk_rows].to(dtype)
        labels = targets[start:start + chunk_rows].to(device=logits.device, dtype=torch.long)
        for i, scale in enumerate(GRID):
            scores = torch.add(rows, bias, alpha=scale) if scale else rows
            sums[i] += F.cross_entropy(scores, labels, reduction="none").sum(dtype=torch.float64)
    return sums


def select_scale(sums, count):
    """Select the first minimum for a valid, nonempty calibration; otherwise disable."""
    count = float(count)
    if not math.isfinite(count) or count <= 0:
        return 0.
    values = torch.as_tensor(sums, dtype=torch.float64).detach().cpu()
    if values.shape != (len(GRID),) or not torch.all(torch.isfinite(values) & (values > 0)):
        return 0.
    # Every strength has the same denominator, so compare sums directly.
    return GRID[int(values.argmin())]
