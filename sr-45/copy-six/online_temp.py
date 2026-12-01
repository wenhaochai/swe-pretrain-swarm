"""Per-document inverse temperature from already observed tool-call outcomes."""
import torch
from pointer import call_positions


@torch.no_grad()
def scales(ids, logits, enter, leave, eot, eos, beta, adaptive):
    idx = call_positions(ids, enter, leave, eot, eos)
    if not adaptive or not idx.numel():
        return idx, logits.new_full((idx.numel(),), beta)

    # At scale 1 the derivative of NLL is E[z]-z[target] and its
    # curvature is Var[z]. Each query sees only *earlier* derivatives.
    stats = torch.empty((idx.numel(), 2), device=ids.device, dtype=torch.float64)
    for start in range(0, idx.numel(), 128):
        q = idx[start:start+128]
        z = logits.index_select(0, q).float()
        z -= z.amax(1, keepdim=True)
        p = z.softmax(1)
        mu = (p*z).sum(1, keepdim=True)
        # Last row has no observed outcome; its stats are never consumed.
        y = ids[(q+1).clamp_max(ids.numel()-1)]
        dest = stats[start:start+len(q)]
        dest[:, 0] = (mu-z.gather(1, y[:, None])).flatten()
        dest[:, 1] = (p*(z-mu).square()).sum(1)

    prefix = torch.cat((stats.new_zeros(1, 2), stats.cumsum(0)[:-1]))
    docs = (ids == eos).long().cumsum(0)[idx]
    reset = torch.cat((docs.new_ones(1).bool(), docs[1:] != docs[:-1]))
    origin = torch.where(reset, torch.arange(len(idx), device=ids.device), 0).cummax(0).values
    g, h = (prefix-prefix.index_select(0, origin)).unbind(1)
    # Ridge penalty with curvature 64 centered on the fixed prior beta.
    b = 1.0 + (64.0*(beta-1.0)-g)/(64.0+h)
    return idx, b.clamp(0.8, 1.2).to(logits.dtype)


@torch.no_grad()
def transform(ids, logits, enter, leave, eot, eos, beta, adaptive):
    if not adaptive and beta == 1.0:
        return logits
    idx, b = scales(ids, logits, enter, leave, eot, eos, beta, adaptive)
    for start in range(0, len(idx), 128):
        q = idx[start:start+128]
        logits.index_copy_(0, q, logits.index_select(0, q).mul_(b[start:start+len(q), None]))
    return logits
