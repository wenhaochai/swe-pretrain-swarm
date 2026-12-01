"""Host-only global embedding row enumeration for Inkling's uint32 token loader."""
import numpy as np
import torch


def host_batch(loader, step, vocab, boundaries):
    T, B = loader.T, loader.B
    present = np.zeros(vocab, dtype=np.bool_)
    local = np.empty((loader.bl, T), dtype=np.int64)
    for j in range(B):
        w = (loader.a * ((step * B + j) % loader.n) + loader.b) % loader.n
        ids = loader.toks[w*T:(w+1)*T]
        present[ids] = True
        if loader.lo <= j < loader.lo + loader.bl:
            local[j-loader.lo] = ids
    t = torch.from_numpy(local)
    cu, mx = boundaries(t)
    return t.flatten(), cu, mx, torch.from_numpy(np.flatnonzero(present))


def make_loader(base, vocab, boundaries):
    class RowUnionLoader(base):
        def _run(self):
            s = self.step
            while True:
                ids, cu, mx, uniq = host_batch(self, s, vocab, boundaries)
                self.q.put((ids.pin_memory(), cu.pin_memory(), mx, uniq.pin_memory()))
                s += 1
    return RowUnionLoader
