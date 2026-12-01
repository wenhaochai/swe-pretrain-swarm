"""One proportional-probability draw from each heavy/light position pair."""
import torch


def sample(w, generator):
    order = w.argsort(stable=True)
    count = len(order) // 2
    lo, hi = order[:count], order[len(order)-count:].flip([0])
    wl, wh = w[lo], w[hi]
    total = wl + wh
    pick_lo = torch.rand(wl.shape, device=w.device, generator=generator) * total < wl
    ix = torch.where(pick_lo, lo, hi)
    if len(order) % 2:
        mid = order[count:count+1]
        ix = torch.cat((ix, mid))
        total = torch.cat((total, w[mid]))
    return ix, total
