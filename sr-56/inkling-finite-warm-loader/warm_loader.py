"""Factory for the two-consumption warmup only; use the ordinary loader for training."""
import numpy as np
import torch


def finite_warm_loader(loader_cls, doc_boundaries, steps=2):
    if steps <= 0:
        raise ValueError('warmup must consume at least one batch')

    class WarmLoader(loader_cls):
        def _run(self):
            for s in range(self.step, self.step + steps):
                allw = [self.window(s * self.B + j) for j in range(self.B)]
                ids = np.stack(allw[self.lo:self.lo + self.bl])
                uniq = torch.from_numpy(np.unique(np.concatenate(allw)))
                t = torch.from_numpy(ids)
                cu, mx = doc_boundaries(t)
                self.q.put((t.flatten().pin_memory(), cu.pin_memory(), mx, uniq.pin_memory()))

    return WarmLoader
