"""Synthetic CPU probe of the raw pointer channel only; no corpus or accelerator needed."""
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pointer import _agreement, _grouped_votes, _raw_groups


def elapsed(fn):
    start = time.perf_counter()
    out = fn()
    return (time.perf_counter() - start)*1000, out


@torch.inference_mode()
def run(T, concentrated):
    Q, V = 128, 32768
    g = torch.Generator().manual_seed(100+T)
    # Compare the prefix alone against the full window with masked future sources.
    emit = torch.randint(V, (T,), generator=g)
    if concentrated:
        emit[::2] = 7
    w = torch.rand(Q, T, generator=g)
    w[:, T//2:] = 0
    w /= w.sum(1, keepdim=True)
    base = torch.zeros(Q, V)
    groups = _raw_groups(emit)
    def baseline():
        return base.clone().scatter_add_(1, emit.expand(Q,-1), w)
    def candidate():
        tokens, votes = _grouped_votes(w, groups)
        high = _agreement(w, votes)
        return base.clone().index_copy_(1, tokens, votes), high
    ref = baseline()
    actual, high = candidate()
    torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-7)
    assert torch.equal(high, _agreement(w, ref))
    _, prefix = _grouped_votes(w[:, :T//2], _raw_groups(emit[:T//2]))
    assert torch.equal(_agreement(w[:, :T//2], prefix), high)
    b, c, p = [], [], []
    for i in range(7):
        p.append(elapsed(lambda: _raw_groups(emit))[0])
        for fn, times in ([(baseline, b), (candidate, c)] if i%2 == 0 else [(candidate, c), (baseline, b)]):
            times.append(elapsed(fn)[0])
    print(f'T={T} Q={Q} V={V} repeated={concentrated} unique={len(groups[1])} high={int(high.sum())}/{Q} '
          f'group_prep_ms={statistics.median(p):.2f} scatter_ms={statistics.median(b):.2f} '
          f'group_vote_flag_write_ms={statistics.median(c):.2f}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    for T in (4096, 32768):
        for concentrated in (False, True):
            run(T, concentrated)
