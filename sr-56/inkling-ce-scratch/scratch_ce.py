import torch


def ce_chunk(h, W, tgt, w, inv_n, out):
    # Called in ChunkedCE.forward (no autograd tape). Only overwrite private logits.
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    logits.sub_(lse[:, None]).exp_()
    logits.sub_(torch.nn.functional.one_hot(tgt, logits.shape[1]).to(logits.dtype))
    logits.mul_((w * inv_n)[:, None])
    out.copy_(logits)
    return loss
