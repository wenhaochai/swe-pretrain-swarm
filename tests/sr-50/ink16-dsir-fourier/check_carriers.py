"""Check the Fourier mid-band bias at full scoring-window positions, without a quadratic attention tensor."""
import json
import math
from pathlib import Path
import sys

import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'sr-50/ink16-dsir-fourier'))
import inkling_attn_fourier as D


def check():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(3264)
    near, extent, modes, hd = 64, 1024, 32, 64
    dev = torch.device('cpu')
    w = torch.randn(extent, 16, generator=g)
    r = torch.randn(16, generator=g)
    lag = torch.arange(near, extent)
    # Direct FP64 lag-space formula, independent of the candidate's cache and projection.
    n = torch.arange(extent - near, dtype=torch.float64)
    k = torch.arange(modes, dtype=torch.float64)[:, None]
    B = torch.cos(math.pi * k * (n + .5) / (extent-near)) * math.sqrt(2 / (extent-near))
    B[0] /= math.sqrt(2)
    ref = B.T @ (B @ (w[near:].double() @ r.double()))
    amp = (D._get_dct_basis(extent-near, modes, dev) @ w[near:]) @ r * math.sqrt(hd)
    out = []
    # A common change in position must not change an FP32 relative bias. BF16
    # carrier rounding need not preserve this identity bitwise at different positions.
    for dtype in [torch.float32, torch.bfloat16]:
        shift = []; err = []
        for end in [1023, 4095, 4096, 8191, 8192, 16383, 16384, 32767]:
            cq, sq, ke = D._get_dct_carriers(end+1,near,extent-near,modes,dev,dtype)
            qe = torch.cat([amp*cq[end], amp*sq[end]]).to(dtype)
            z = (ke[end-lag].float() @ qe.float()).double() / math.sqrt(hd)
            err.append((z-ref).abs()); shift.append(z)
        E = torch.stack(err); assert torch.isfinite(E).all()
        absolute = E.max().item(); rms = E.square().mean().sqrt().item(); scale = ref.square().mean().sqrt().item()
        maxshift = (torch.stack(shift)-shift[0]).abs().max().item()
        assert rms/scale < (2e-6 if dtype==torch.float32 else .01)
        out.append(dict(carrier_dtype=str(dtype), bias_max_abs=absolute, rms_over_reference_rms=rms/scale, max_abs_change_under_translation=maxshift))
    return dict(head_dim=hd, modes=modes, lags_per_position=len(lag), query_positions=8, output=out,
                scope='Synthetic bias only; FP32 dot products after casting carriers. Not GPU matmul, full attention, throughput, or BPB.')


if __name__ == '__main__':
    print(json.dumps(check(),indent=2))
