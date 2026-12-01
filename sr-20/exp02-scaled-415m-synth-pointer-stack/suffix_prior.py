"""Detached 3-order canonical suffix prior (`k = 2, 4, 8`) for synthesis-specialist responsibility-discounted CE.

Adapted from `sr-46/synthesis-specialist/suffix_prior.py` (`Jacobs et al. 1991`; `Cleary & Witten 1984`).
Strictly respects packed-sequence and `<eos>` document boundaries via `pos` (`doc_start = loc - pos`).
"""
import torch


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    canon: torch.Tensor,
    escaped: torch.Tensor,
) -> torch.Tensor:
    x = canon[ids]
    n = x.numel()
    if n <= 2:
        return torch.zeros(n, device=ids.device, dtype=torch.float32)
    loc = torch.arange(n, device=ids.device)
    h = x + 1
    odds = torch.zeros(n, device=ids.device, dtype=torch.float32)
    for k in range(1, 9):
        if k > 1:
            h = h * 1000003 + torch.roll(x, k - 1) + 1
        if k not in (2, 4, 8):
            continue
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + (k - 1)) & (h == h[prev])
        j = (prev + 1).clamp_max(n - 1)
        right = (target == ids[j]).float() * 0.85 + (target == escaped[ids[j]]).float() * 0.15
        odds = torch.where(legal, right * {2: 0.5, 4: 2.0, 8: 5.0}[k], odds)
    return odds
