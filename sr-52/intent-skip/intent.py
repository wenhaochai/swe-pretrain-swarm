"""Predict and reuse upcoming action content from the end of reasoning."""
import torch
import torch.nn.functional as F
from torch import nn


class IntentSkip(nn.Module):
    def __init__(self, hidden, think_end, turn_end):
        super().__init__()
        self.think_end, self.turn_end = think_end, turn_end
        self.down = nn.Linear(hidden, 128, bias=False)
        self.up = nn.Linear(128, hidden, bias=False)
        self.gate = nn.Linear(hidden, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -1.5)

    def state(self, ids, keep, h):
        idx = torch.arange(len(ids), device=ids.device)
        mark = ids == self.think_end
        last = torch.where(mark, idx, -1).cummax(0).values
        reset = (~keep.reshape(-1)) | (ids == self.turn_end)
        fence = torch.where(reset, idx, -1).cummax(0).values
        valid = (last >= fence) & (last >= 0) & (ids != self.turn_end)
        # One d->128->d projection per anchor, not per sequence token.
        anchor = torch.nonzero(mark).flatten()
        slot = mark.long().cumsum(0) * valid.long()
        dt = h.dtype
        p = F.linear(F.silu(F.linear(h[anchor], self.down.weight.to(dt))), self.up.weight.to(dt))
        plans = F.pad(p, (0, 0, 1, 0))
        # Only the short active spans need the dense residual; masked suffix
        # rows should not have any influence on a given row's probabilities.
        act = torch.nonzero(valid).flatten()
        g = torch.sigmoid(F.linear(h[act], self.gate.weight.to(dt), self.gate.bias.to(dt)))
        corrected = h.index_add(0, act, g * plans[slot[act]])
        return corrected, plans, slot


def lexical_forecast(plans, slot, targets, cats, valid, lexical, head):
    # At most 256 randomly sampled content tokens at valid argument positions.
    # Group by causal anchor; repeated candidate IDs have one column each.
    N = len(targets)
    ok = valid & ((cats == 6) | (cats == 7)) & (slot > 0) & lexical[targets]
    ix = (torch.rand(N, device=targets.device) + ok.float()).topk(min(N, 256)).indices
    keep = ok[ix]
    word = targets[ix]
    owners = slot[ix]
    # A small fixed in-batch softmax. Padded (invalid) columns are not negatives.
    # Handle no or one supported call using zero loss, not NaN.
    cand, inv = torch.unique(word, return_inverse=True)
    pos = torch.zeros(len(plans) * len(cand), device=plans.device)
    pos.scatter_add_(0, owners * len(cand) + inv, keep.float())
    pos = pos.view(len(plans), len(cand)) > 0
    scores = F.normalize(plans.float(), dim=-1) @ F.normalize(head[cand].detach().float(), dim=-1).T * 16.0
    scores = scores.masked_fill(~pos.any(0), -1e4)
    nll = -F.log_softmax(scores, dim=-1)
    # Normalize each bag equally, independent of the length of an edit.
    per = (pos * nll).sum(1) / pos.sum(1).clamp_min(1)
    return per.sum() / pos.any(1).sum().clamp_min(1)
