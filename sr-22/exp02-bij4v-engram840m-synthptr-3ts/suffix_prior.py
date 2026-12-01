"""4-view canonical doubling-hash causal suffix odds (orders 2, 4, 8, 16) within each packed document."""
import torch

_P1 = 1000003
_P2 = (_P1 * _P1) & ((1 << 63) - 1)
_P4 = (_P2 * _P2) & ((1 << 63) - 1)
_P8 = (_P4 * _P4) & ((1 << 63) - 1)


@torch.no_grad()
def target_odds(ids: torch.Tensor, target: torch.Tensor, pos: torch.Tensor, canon: torch.Tensor, emissions: torch.Tensor) -> torch.Tensor:
    """Compute causal prior copy odds for each token inside its packed document (`[N_loc]`).
    `emissions`: `[5, V]` = `(raw, unesc, esc1, esc2, flip)`.
    """
    x = canon[ids]
    n = ids.numel()
    loc = torch.arange(n, device=ids.device)
    odds = torch.zeros(n, dtype=torch.float32, device=ids.device)
    if n < 2:
        return odds

    unesc = emissions[1]
    esc1 = emissions[2]
    esc2 = emissions[3]

    h = x + 1
    for k, shift, mul, w_ord in (
        (2, 1, _P1, 0.5),
        (4, 2, _P2, 2.0),
        (8, 4, _P4, 5.0),
        (16, 8, _P8, 8.0),
    ):
        h = h * mul + torch.roll(h, shift)
        if n <= k:
            break
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + (k - 1)) & (h == h[prev])
        j = (prev + 1).clamp_max(n - 1)
        src_tok = ids[j]
        exact = (target == src_tok).to(torch.float32)
        trans = (
            (target == unesc[src_tok])
            | (target == esc1[src_tok])
            | (target == esc2[src_tok])
        ).to(torch.float32)
        right = torch.maximum(exact, trans * 0.75)
        odds = torch.where(legal, right * w_ord, odds)
    return odds
