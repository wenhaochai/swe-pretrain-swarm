"""Training-only contrastive prediction of future argument content."""
import re
import torch
import torch.nn.functional as F


def term_mask(tok, device):
    # Exclude grammar fragments/numeric literals; use runtime-fitted pieces.
    return torch.tensor([bool(re.fullmatch(rb'\s*[A-Za-z_][A-Za-z_0-9]{1,}', p))
                         for p in tok.pb], device=device)


def sample_targets(tgt, cat, valid, is_term, cap=192):
    # All indices refer to prediction positions: tgt[j] follows ids[j].
    is_args = ((cat == 6) | (cat == 7)) & valid
    runs = (~is_args).to(torch.int32).cumsum(0, dtype=torch.int32)
    k = min(cap, tgt.numel())
    score = torch.rand(tgt.shape, device=tgt.device)
    score = score.masked_fill(~((cat == 6) & valid & is_term[tgt]), -1.0)
    val, j = score.topk(k, sorted=False)
    horizon = torch.randint(2, 8, (k,), device=tgt.device)
    anchor = (j - (1 << horizon)).clamp_min(0)
    # Require the entire intervening span be in one valid argument. This also
    # rules out lookback across packed session boundaries or masked warmups.
    keep = (val >= 0) & is_args[anchor] & (runs[anchor] == runs[j]) & (j-anchor >= 4)
    return anchor, tgt[j], keep


def loss(proj, h, head, anchors, targets, keep):
    # Include repeats as additional positives rather than contradictory negatives.
    q = F.normalize(proj(h.index_select(0, anchors).float()), dim=-1)
    key = F.normalize(head.detach().index_select(0, targets).float(), dim=-1)
    sim = q @ key.T * 12.0
    pos = targets[:, None] == targets[None, :]
    denom = sim.masked_fill(~keep[None, :], -1e4).logsumexp(-1)
    numer = sim.masked_fill(~(pos & keep[None, :]), -1e4).logsumexp(-1)
    return ((denom - numer) * keep.float()).sum() / keep.sum().clamp_min(1)
