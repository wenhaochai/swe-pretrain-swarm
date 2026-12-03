"""One-time args-only marginal for the static native training readout."""
import math
import time

import numpy as np


def eligible_docs(p_main, p_cool, holdout, repos=None):
    """Union of native stage supports (after proxy filters), minus held docs/repos."""
    keep = (p_main > 0) | (p_cool > 0)
    if holdout:
        # With an unidentified held repo, no candidate is provably disjoint.
        # Fit an empty (uniform LSE0) prior rather than guessing its identity.
        if repos is None or any(not repos[i] for i in holdout):
            return np.zeros_like(keep)
        held_repos = {repos[i] for i in holdout}
        keep &= np.fromiter((bool(r) and r not in held_repos for r in repos), bool, count=len(keep))
    return keep


def fit_args_prior(toks, cats, offs, keep, vocab, eos_id, chunk_tokens=2**20):
    """Count native targets once, with the same boundary mask as dense CE.

    Scan consecutive kept docs together to avoid per-doc histograms, never
    crossing an excluded range. Only gather token IDs for runtime tags 6/7;
    tag 9 in this arm is duplicate response prose, *not* a tool argument.
    """
    t0 = time.perf_counter()
    if vocab < 1 or chunk_tokens < 1 or len(toks) != len(cats) or len(offs) != len(keep):
        raise ValueError('invalid marginal input dimensions')
    counts = np.zeros(vocab, dtype=np.int64)
    docs = np.flatnonzero(keep & (offs[:, 1] > offs[:, 0]))
    # Also split on physical gaps, independent of how the source was packed.
    cuts = np.flatnonzero(offs[docs[:-1], 1] != offs[docs[1:], 0]) + 1
    for run in np.split(docs, cuts):
        if not len(run):
            continue
        starts = offs[run, 0]
        end = int(offs[run[-1], 1])
        for lo in range(int(starts[0]), end, chunk_tokens):
            hi = min(end, lo + chunk_tokens)
            tags = cats[lo:hi]
            mask = (tags == 6) | (tags == 7)
            a, b = starts.searchsorted((lo, hi))
            mask[starts[a:b] - lo] = False
            pos = np.flatnonzero(mask) + lo
            ids = toks[pos]
            ids = ids[(ids != eos_id) & (toks[pos - 1] != eos_id)]
            if ids.size:
                # Sparse fragments shouldn't allocate an entire V-bin histogram.
                if ids.size < max(1, vocab // 32):
                    np.add.at(counts, ids, 1)
                else:
                    counts += np.bincount(ids.astype(np.intp, copy=False), minlength=vocab)

    total = int(counts.sum())
    # Previous arm's scale-invariant smoothing: 8V empirical + V uniform mass.
    # No observed targets => uniform, still LSE=0 for the training z-loss.
    if total:
        bias = np.log1p(counts * (8.0 * vocab / total)) - math.log(9.0 * vocab)
    else:
        bias = np.full(vocab, -math.log(vocab))
    bias = bias.astype(np.float32)
    return bias, {
        'mode': 'args_only', 'center': 'lse0', 'mass_per_tok': 8.0,
        'used_docs': int(len(docs)), 'tot_mass': total,
        'nonzero_vocab': int(np.count_nonzero(counts)),
        'lse': float(np.logaddexp.reduce(bias.astype(np.float64))),
        'elapsed_s': round(time.perf_counter() - t0, 4),
    }
