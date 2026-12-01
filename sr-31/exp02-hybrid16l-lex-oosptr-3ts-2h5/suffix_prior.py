"""Multi-surface canonical suffix prior for posterior-responsibility cross-entropy."""
import torch


@torch.no_grad()
def target_odds(ids: torch.Tensor, target: torch.Tensor, pos: torch.Tensor, canon: torch.Tensor, emissions: torch.Tensor) -> torch.Tensor:
    """Computes prior copy odds for each token strictly within its current document (`pos` = 0-based doc offset).

    Checks canonical suffix lengths `k in (2, 4, 8)` via stable chronological sort and scores matches
    against raw (`emissions[0]`), single-JSON-escaped / gutter-transduced (`emissions[1]`),
    double-JSON-escaped (`emissions[3]`), and unescaped (`emissions[4]`) continuations.
    """
    n = ids.numel()
    if n < 2:
        return torch.zeros_like(ids, dtype=torch.float32)
    x = canon[ids]
    loc = torch.arange(n, device=ids.device)
    esc1 = emissions[1]
    esc2 = emissions[3]
    unesc1 = emissions[4]

    h = x + 1
    odds = torch.zeros(n, device=ids.device, dtype=torch.float32)
    weights = {2: 0.5, 4: 2.0, 8: 5.0}
    for k in range(1, 9):
        if k > 1:
            h = h * 1000003 + torch.roll(x, k - 1) + 1
        if k not in weights:
            continue
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + (k - 1)) & (h == h[prev])
        j = (prev + 1).clamp_max(n - 1)
        src_tok = ids[j]
        m_raw = target == src_tok
        m_e1 = (~m_raw) & (target == esc1[src_tok])
        m_e2 = (~m_raw) & (~m_e1) & (target == esc2[src_tok])
        m_u1 = (~m_raw) & (~m_e1) & (~m_e2) & (target == unesc1[src_tok])
        right = (
            m_raw.float() * 0.85
            + m_e1.float() * 0.65
            + m_e2.float() * 0.45
            + m_u1.float() * 0.45
        )
        odds = torch.where(legal, right * weights[k], odds)
    return odds
