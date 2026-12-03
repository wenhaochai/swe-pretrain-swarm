"""Validate accelerator dispatch arity and routing on CPU; does not test SM90 numerics."""
import inspect
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'recipe'))
import model as M


def test_dispatch():
    q = torch.randn(8, 2, 16)
    k = v = torch.randn(8, 1, 16)
    r = torch.randn(8, 2, 4)
    sinks = torch.randn(8, 2)
    cu = torch.tensor([0, 2, 8], dtype=torch.int32)
    meta = (*M.build_doc_meta(cu, 8, 8, 0.125), cu, object(), object())
    for sliding, split in [(True, True), (False, False), (False, True)]:
        blk = SimpleNamespace(is_sliding=sliding, use_split_band_fa=split, window=4, rel_ext=4,
                              rel_proj=SimpleNamespace(weight=torch.randn(4, 4)))
        target = 'inkling_split_band_attn' if split and not sliding else 'inkling_attn_fused'
        sig = inspect.signature(getattr(M, target))
        def intercept(*args):
            sig.bind(*args)
            assert args[6] is meta[0] and args[7] is meta[1] and args[8] == sliding
            return M.inkling_attn_ref(*args[:6], cu, *args[8:11])
        with patch.object(M, '_use_triton_kernels', return_value=True), patch.object(M, target, side_effect=intercept) as spy:
            out = M._ckpt_attn(blk, q, k, v, r, sinks, meta)
            assert spy.call_count == 1 and out.shape == q.shape and out.isfinite().all()


if __name__ == '__main__':
    test_dispatch()
    print('All three accelerator dispatch signatures matched.')
