"""Latest previous continuation for each canonical suffix within the current document."""
import torch


@torch.no_grad()
def target_odds(ids: torch.Tensor, target: torch.Tensor, pos: torch.Tensor, canon: torch.Tensor, escaped: torch.Tensor):
    x = canon[ids]
    n = len(ids)
    if n < 2:
        return torch.zeros_like(x, dtype=torch.float32)
    loc = torch.arange(n, device=ids.device)
    h = x + 1
    odds = torch.zeros_like(x, dtype=torch.float32)
    for k in range(1, 9):
        if k > 1:
            h = h * 1000003 + torch.roll(x, k - 1) + 1
        if k not in (2, 4, 8):
            continue
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + k - 1) & (h == h[prev])
        j = (prev + 1).clamp_max(n - 1)
        right = (target == ids[j]).float() * 0.85 + (target == escaped[ids[j]]).float() * 0.15
        odds = torch.where(legal, right * {2: 0.5, 4: 2.0, 8: 5.0}[k], odds)
    return odds
