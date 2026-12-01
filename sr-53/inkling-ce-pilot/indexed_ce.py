"""Drop-in inner chunk for Inkling's explicit BF16 CE backward buffer."""
import torch


def ce_chunk(h, W, tgt, w, inv_n, out):
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    col = tgt[:, None]
    tl = logits.gather(1, col).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p.scatter_(1, col, p.gather(1, col) - 1)
    out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
    return loss
