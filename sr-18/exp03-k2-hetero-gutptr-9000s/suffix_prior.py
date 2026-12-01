"""Strictly causal within-document 6-emission multi-order suffix copy-odds prior (`DIGEST_01` §0, §1.6, §7.1)."""
import torch


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    canon: torch.Tensor,
    emissions: torch.Tensor,
) -> torch.Tensor:
    """Strictly causal within-document prefix copy odds under `PAT_TRUE_SYM` + canonical `canon`.

    Uses stable chronological sort over canonical prefix hashes `k in (2, 4, 6, 10)` so each token finds its
    most recent within-session occurrence `prev` (`prev < loc` and `prev >= loc - pos + k - 1`, zero `<eos>` or
    row-boundary leak) in O(N log N) vectorized ops without Python loops. Checks all 6 emission channels of
    `MultiScaleSessionPointer` (`raw, esc_exact, esc_canon, unesc, flip, double_esc`) so verbatim/transduced
    session copies are discounted up to 75% via Bayesian posterior responsibility `r = 0.25 + 0.75 * p_y / (p_y + odds)`.
    """
    x = canon[ids]
    n = ids.numel()
    if n < 2:
        return torch.zeros(n, dtype=torch.float32, device=ids.device)
    loc = torch.arange(n, device=ids.device)
    h = x + 1
    odds = torch.zeros(n, dtype=torch.float32, device=ids.device)
    order_weights = {2: 0.5, 4: 2.0, 6: 3.5, 10: 5.5}
    has_ch5 = int(emissions.shape[0]) > 5
    for k in range(1, 11):
        if k > 1:
            h = h * 1000003 + torch.roll(x, k - 1) + 1
        if k not in order_weights:
            continue
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + (k - 1)) & (h == h[prev])
        j = (prev + 1).clamp_max(n - 1)
        src_next = ids[j]
        right = (
            (target == src_next).float() * (0.75 if has_ch5 else 0.76)
            + (target == emissions[1, src_next]).float() * 0.11
            + (target == emissions[2, src_next]).float() * 0.07
            + (target == emissions[3, src_next]).float() * 0.03
            + (target == emissions[4, src_next]).float() * 0.03
        )
        if has_ch5:
            right = right + (target == emissions[5, src_next]).float() * 0.01
        odds = torch.where(legal, right * order_weights[k], odds)
    return odds
