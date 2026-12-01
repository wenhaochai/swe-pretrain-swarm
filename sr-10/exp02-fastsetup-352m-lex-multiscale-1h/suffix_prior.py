"""Chronological multi-order canonical suffix copy-odds prior within each packed session."""
import torch


@torch.no_grad()
def target_odds(ids, target, pos, canon, escaped, flipped=None, unescaped=None):
    """Strictly causal within-document prefix copy odds under PAT_TRUE_SYM + gutter-canonical `canon`.

    Uses stable chronological sort over prefix hashes `k in (2, 4, 6, 10)` so each token finds its most
    recent within-session occurrence `prev` (`prev < loc` and `prev >= loc - pos + k - 1`, zero cross-doc leak)
    in O(N log N) GPU ops without Python loops. Discounts verbatim/escaped/unescaped/space-flipped copy targets
    up to 75% in FusedDenseBF16CE so the 352M Hybrid Copy-GAU+SwiGLU trunk specializes on novel synthesis + boundaries.
    """
    x = canon[ids]
    n = len(ids)
    loc = torch.arange(n, device=ids.device)
    h = x + 1
    odds = torch.zeros_like(x, dtype=torch.float32)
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
        if unescaped is not None:
            right = (
                (target == ids[j]).float() * 0.80
                + (target == escaped[ids[j]]).float() * 0.13
                + (target == unescaped[ids[j]]).float() * 0.04
            )
        else:
            right = (target == ids[j]).float() * 0.82 + (target == escaped[ids[j]]).float() * 0.15
        if flipped is not None:
            right = right + (target == flipped[ids[j]]).float() * 0.03
        odds = torch.where(legal, right * order_weights[k], odds)
    return odds
