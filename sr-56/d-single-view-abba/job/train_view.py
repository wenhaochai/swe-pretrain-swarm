"""Training-only binding for the AttnRes single-query view experiment.

The scorer imports model, not this module. Each scope includes backward (and
thus checkpoint recomputation); leaving it restores the previous binding.
"""
from contextlib import contextmanager
import os

import model

STOCK = 'stock'
SQUEEZE = 'squeeze'
ABBA = (STOCK, SQUEEZE, SQUEEZE, STOCK)


@contextmanager
def arm(view):
    if view is None:
        yield
        return
    if view not in (STOCK, SQUEEZE):
        raise ValueError(f'unknown AttnRes view: {view}')
    previous = model._BLOCK_AR
    use_fused = model._HAS_TRITON
    if use_fused:
        import inkling_attnres as ar
        if ar.BWD_TILES != 16:
            raise RuntimeError('both view arms require stock BWD_TILES=16')

    def selected(blocks, partial, query, eps):
        if query.ndim != 1:
            return previous(blocks, partial, query, eps)
        if (use_fused and (partial.is_cuda or os.environ.get('TRITON_INTERPRET') == '1')
                and len({b.dtype for b in blocks}) <= 1):
            # Real stock [1,N,D] result: never wrap an already-indexed CUDA tensor.
            raw = ar._BlockAttnRes.apply(query, partial, eps, *blocks)
        else:
            # Stock eager math returns [N,D]; expose the same singleton query
            # dimension for this control without copying or changing the math.
            raw = previous(blocks, partial, query, eps).unsqueeze(0)
        return raw[0] if view == STOCK else raw.squeeze(0)

    model._BLOCK_AR = selected
    try:
        yield
    finally:
        model._BLOCK_AR = previous
