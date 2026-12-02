"""Strictly causal intra-document multi-order canonical suffix copy-odds prior.

Computes exact within-session prefix match odds over orders `k in (2, 4, 6, 10)` using
stable chronological sorting in O(N log N) GPU ops without Python loops. Used exclusively
during training (Stages 2-3) to weight trunk CE gradients by Bayesian posterior
responsibility `r = 0.25 + 0.75 * p_y / (p_y + odds)` (Li et al. 2022, arXiv:2210.14891),
freeing FFN capacity for the ~37% uncopied synthesis argument bytes.
"""
import torch


@torch.no_grad()
def target_odds(ids, target, pos, canon, esc_exact, esc_canon=None, flipped=None):
    """Return strictly causal within-document copy odds (0 outside exact prefix matches).

    `pos` resets to 0 at every document boundary, so `prev >= loc - pos + k - 1` guarantees
    all `k` prefix tokens belong to the same document and `prev < loc` guarantees causality.
    """
    x = canon[ids]
    n = int(ids.numel())
    if n <= 1:
        return torch.zeros(n, device=ids.device, dtype=torch.float32)
    loc = torch.arange(n, device=ids.device)
    h = x + 1
    odds = torch.zeros(n, device=ids.device, dtype=torch.float32)
    order_weights = {2: 0.5, 4: 2.0, 6: 3.5, 10: 5.5}
    for k in range(1, 11):
        if k > 1:
            h = h * 1000003 + torch.roll(x, k - 1) + 1
        if k not in order_weights:
            continue
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + k - 1) & (h == h[prev])
        j = (prev + 1).clamp_max(n - 1)
        nxt = ids[j]
        hit_raw = (target == nxt)
        hit_esc = (target == esc_exact[nxt])
        if esc_canon is not None:
            hit_esc = hit_esc | (target == esc_canon[nxt])
        right = hit_raw.float() * 0.82 + (hit_esc & ~hit_raw).float() * 0.15
        if flipped is not None:
            hit_flp = (target == flipped[nxt]) & ~hit_raw & ~hit_esc
            right = right + hit_flp.float() * 0.03
        odds = torch.where(legal, right * order_weights[k], odds)
    return odds
