"""Sparse logit edits for confidence-gated cap80, using the existing exact ranked tiles."""
from pathlib import Path
import hashlib
import runpy
import numpy as np
import torch


def load_tiles(path):
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == '266705629950a15a4808650ae8d8d0856750ce5d602307ba959e8abbd8519296'
    return runpy.run_path(str(path))


@torch.no_grad()
def mix_(z, ids, eos, ranked, chunk=128, max_cells=262144, batch=65536):
    assert z.ndim == 3 and z.dtype == torch.float32 and z.shape[:2] == ids.shape and chunk > 0
    for b, row in enumerate(ids.detach().cpu().numpy()):
        # Use the same post-cap A as the tiles. All temporaries are local to this call.
        _, _, totals = ranked['plan'](row, eos)
        a = np.ones(len(row), np.float64)
        for n in totals:
            a /= 1. + .25 * n
        a = torch.as_tensor(a.clip(.2, 1), dtype=z.dtype, device=z.device)
        log_scale = torch.empty_like(a)
        for i in range(0, len(row), chunk):
            s = slice(i, i + chunk)
            x = z[b,s]; top, idx = x.max(-1)
            # Let S be the sum of non-top unnormalized masses relative to the top.
            # Summing the tail directly avoids catastrophic cancellation in 1-pmax.
            rel = x - top[:,None]; rel.scatter_(1, idx[:,None], -torch.inf)
            log_tail = rel.logsumexp(-1); log_sa = log_tail + a[s].log()
            # Z * g * A / (1-g+g*A) = exp(top) * S*A * (1+S)/(1+S*A).
            sp = torch.nn.functional.softplus
            log_scale[s] = top + log_sa + sp(log_tail) - sp(log_sa)
        for tile in ranked['pack_tiles'](ranked['tiles'](row, eos, .8, max_cells), batch):
            i,t,log_r = [torch.as_tensor(v, device=z.device) for v in tile]
            z[b,i,t] = torch.logaddexp(z[b,i,t], log_scale[i] + log_r)
    return z
