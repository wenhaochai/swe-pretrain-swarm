"""Private logit scratch for the explicit CE forward. Not an autograd loss."""
import torch


@torch.no_grad()
def ce_chunk_scratch(h, W, tgt, w, inv_n, out):
    p = (h @ W.t()).float()
    lse = torch.logsumexp(p, -1)
    col = tgt[:, None]
    loss = ((lse - p.gather(1, col).squeeze(1)) * w).sum()
    p.sub_(lse[:, None]).exp_()
    p.scatter_(1, col, p.gather(1, col) - 1)
    p.mul_((w * inv_n)[:, None])
    out.copy_(p)
    return loss
