"""Latest previous continuation odds for each canonical suffix inside the current document.
Used by responsibility-discounted CE (`sr-46/synthesis-specialist`, `sr-70/merge-1`) to redirect
trunk capacity from trivially copyable spans toward the novel 36% of tool-argument tokens.
"""
import torch


@torch.no_grad()
def target_odds(ids: torch.Tensor, target: torch.Tensor, pos: torch.Tensor, canon: torch.Tensor, escaped: torch.Tensor) -> torch.Tensor:
    x = canon[ids]
    n = len(ids)
    loc = torch.arange(n, device=ids.device)
    # Stable chronological sort within each hash yields the previous occurrence in one pass.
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
        # Higher orders supersede lower orders only if a matching prefix exists.
        odds = torch.where(legal, right * {2: 0.5, 4: 2.0, 8: 5.0}[k], odds)
    return odds
