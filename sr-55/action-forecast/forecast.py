"""Training-only CPC on the lexical content of the upcoming argument."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist

N_CALL = 64
N_BAG = 48
LAGS = np.asarray([1, 8, 32, 128], dtype=np.int64)


def layout(cats, cu, valid, rng):
    arg = (cats == 6) | (cats == 7)
    begins = np.flatnonzero(arg & ~np.r_[False, arg[:-1]])
    ends = np.flatnonzero(arg & ~np.r_[arg[1:], False]) + 1
    which = np.flatnonzero(valid[begins] & (ends - begins >= 3))
    if len(which) > N_CALL:
        which = np.sort(rng.choice(which, N_CALL, replace=False))
    n = len(which)
    # -1 denotes padded rows or invalid lag, not a token lookup.
    packed = np.full((N_CALL, N_BAG + len(LAGS)), -1, dtype=np.int64)
    if n:
        a, b = begins[which], ends[which]
        doc = np.searchsorted(cu[1:], a, side='right')
        b = np.minimum(b, cu[doc + 1])
        # Stratified sample of the full argument. Short arguments repeat
        # tokens proportionally rather than diluting a mean with padding.
        frac = (rng.random((n, N_BAG)) + np.arange(N_BAG)) / N_BAG
        packed[:n, :N_BAG] = a[:, None] + (frac * (b-a)[:, None]).astype(np.int64)
        prev = np.r_[0, ends][which]
        lower = np.maximum(cu[doc], prev)
        q = a[:, None] - LAGS
        packed[:n, N_BAG:] = np.where(q >= lower[:, None], q, -1)
    return packed


class Forecast(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.proj = nn.Linear(hidden, 128, bias=False)

    def forward(self, hidden, packed, ids, table, content):
        ix, qi = packed[:, :N_BAG], packed[:, N_BAG:]
        with torch.no_grad():
            tokens = ids[ix.clamp_min(0)]
            vals = F.normalize(table[tokens, :128].float(), dim=-1)
            feat = F.normalize((vals * content[tokens, None]).sum(1), dim=-1)
            active = (ix[:, 0] >= 0)
            feat *= active[:, None]
            if dist.is_initialized():
                world, rank = dist.get_world_size(), dist.get_rank()
                keys = feat.new_empty((world * N_CALL, 128))
                dist.all_gather_into_tensor(keys, feat.contiguous())
            else:
                keys, rank = feat, 0
            label = rank * N_CALL + torch.arange(N_CALL, device=ids.device)
            # Similar argument bags should never be contrastive negatives.
            exclude = (feat @ keys.T > 0.90) | (keys.abs().sum(-1) == 0)[None, :]
            exclude.scatter_(1, label[:, None], False)
        q = self.proj(hidden[qi.clamp_min(0)].float())
        logits = (F.normalize(q, dim=-1) @ keys.T) * 12.0
        logits = logits.masked_fill(exclude[:, None, :], -10000.0)
        nll = -F.log_softmax(logits, dim=-1).gather(2, label[:, None, None].expand(-1, qi.shape[1], 1)).squeeze(-1)
        mask = qi >= 0
        return (nll * mask).sum() / mask.sum().clamp_min(1)
