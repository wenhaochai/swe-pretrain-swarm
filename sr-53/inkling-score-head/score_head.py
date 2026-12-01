"""Full-vocabulary, stateless Inkling inference head. Not for training."""
import torch


@torch.no_grad()
def score_head(h, weight, chunk=4096):
    W = weight.to(torch.bfloat16)
    if h.shape[0] <= chunk:
        return h @ W.t()
    out = h.new_empty(h.shape[0], W.shape[0])
    for i in range(0, h.shape[0], chunk):
        out[i:i + chunk] = h[i:i + chunk] @ W.t()
    return out
