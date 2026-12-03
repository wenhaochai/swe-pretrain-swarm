"""Closed-form far-band boundary test. Synthetic only; no model fit or data."""
from pathlib import Path
import json
import sys

import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'sr-50/ink16-dsir-fourier'))
from inkling_attn_fourier import inkling_attn_fourier


def check():
    torch.set_num_threads(1)
    # Leading document has a sentinel; the next document just crosses lag 1024.
    # Zero scores give one unit of softmax mass per eligible key plus one sink.
    start, n, dim, extent = 3, 1030, 16, 1024
    ds = torch.tensor([0]*start + [start]*(n-start), dtype=torch.int32)
    de = torch.tensor([start]*start + [n]*(n-start), dtype=torch.int32)
    ds._split_band_pack = {}
    q = torch.zeros(n, 1, dim); w = torch.zeros(extent, dim); sinks = torch.zeros(n, 1)
    v = torch.zeros_like(q); v[:start, 0, 0] = 1000; v[start, 0, 0] = 1; v.requires_grad_()
    out = []
    for sliding in (False, True):
        y = inkling_attn_fourier(q, q, v, q, w, sinks, ds, de, sliding, extent, extent)
        pos = torch.arange(n - start)
        expected = 1 / (pos + 2).double()
        if sliding: expected[pos >= extent] = 0
        err = (y[start:, 0, 0].double() - expected).abs().max().item()
        grad, = torch.autograd.grad(y[start+extent, 0, 0], v)
        g = torch.zeros(n, dtype=torch.float64)
        lo = start + int(sliding); g[lo:start+extent+1] = 1 / (extent + 2 - int(sliding))
        grad_err = (grad[:, 0, 0].double() - g).abs().max().item()
        assert err < 2e-7 and grad_err < 1e-7 and grad[:start].abs().max() == 0
        assert (grad[start,0,0].item() == 0) == sliding
        out.append(dict(sliding=sliding,max_output_error=err,max_value_gradient_error=grad_err,
                        first_key_gradient_at_lag_1024=grad[start,0,0].item()))
    return dict(extent=extent,near=64,modes=32,doc_lengths=[start,n-start],cases=out,
                scope='CPU three-band operator, zero scores, one head. Not CUDA, model quality, or throughput.')


if __name__ == '__main__': print(json.dumps(check(), indent=2))
