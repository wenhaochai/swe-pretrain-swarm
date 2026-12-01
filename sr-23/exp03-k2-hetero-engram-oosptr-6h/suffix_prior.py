"""Coalesced Canonical + 4-Emission Suffix Copy-Odds Prior for EM Synthesis Specialization (`sr-23/exp03`).

Builds on `sr-45@336b80fc` and `sr-08@3e086bfe` (`suffix_prior.py`), upgraded with:
  1. Strict `<eos>` document isolation (`doc_id[prev] == doc_id[loc]`) on packed multi-session batches.
  2. Causal 2-to-1 `cat -n` `(gutter, indent) -> '\\n' + indent` coalescing along predecessor chain `p1`,
     so `<tool_response>` line-numbered code blocks are recognized as copy-explainable at orders `(2, 4, 6, 10)`
     and matched across all 4 homomorphic views (`raw, esc, flip, unesc`) in `FusedDenseBF16CE`.
"""
from typing import Optional
import torch


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    eos_id: int,
    canon: torch.Tensor,
    emissions: torch.Tensor,
    is_gutter: Optional[torch.Tensor] = None,
    nl_indent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return `[N]` float32 copy-odds prior (`0.0 .. 5.5`) for `FusedDenseBF16CE` EM responsibility."""
    n = int(ids.shape[0])
    dev = ids.device
    if n < 4:
        return torch.zeros(n, dtype=torch.float32, device=dev)

    loc = torch.arange(n, device=dev, dtype=torch.long)
    doc_starts = torch.zeros(n, dtype=torch.bool, device=dev)
    doc_starts[0] = True
    doc_starts[1:] = ids[:-1] == int(eos_id)
    doc_id = torch.cumsum(doc_starts.to(torch.long), dim=0) - 1

    if is_gutter is not None and nl_indent is not None:
        prev_gut = torch.zeros(n, dtype=torch.bool, device=dev)
        prev_gut[1:] = is_gutter[ids[:-1]] & (~doc_starts[1:])
        comb = nl_indent[ids]
        coal = prev_gut & (comb >= 0)
        eff_ids = torch.where(coal, comb, ids)
        p1 = loc - torch.where(coal, 2, 1)
    else:
        coal = torch.zeros(n, dtype=torch.bool, device=dev)
        eff_ids = ids
        p1 = loc - 1

    c = canon[eff_ids]
    h = c + 1
    cur = p1
    ok_q = loc >= 0
    odds = torch.zeros(n, dtype=torch.float32, device=dev)
    order_weights = {2: 0.5, 4: 2.0, 6: 3.5, 10: 5.5}

    esc = emissions[1]
    flp = emissions[2]
    une = emissions[3]

    for k in range(1, 11):
        if k > 1:
            cs = cur.clamp_min(0)
            step_ok = (cur >= 0) & (doc_id[cs] == doc_id)
            ok_q = ok_q & step_ok
            c_lag = torch.where(ok_q, c[cs], torch.zeros_like(c))
            h = h * 1000003 + c_lag + 1
            cur = torch.where(ok_q, p1[cs], torch.full_like(cur, -1))
        if k not in order_weights:
            continue

        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = ok_q & (prev < loc) & (doc_id[prev] == doc_id) & (h == h[prev])

        # Direct next token `j1 = prev + 1`, or coalesced `cat -n` line-start token `j2 = prev + 2` if `coal[j2]`
        j1 = (prev + 1).clamp_max(n - 1)
        j2 = (prev + 2).clamp_max(n - 1)
        use_coal_next = (prev + 2 <= loc) & coal[j2] & (doc_id[j2] == doc_id[prev])
        next_tok = torch.where(use_coal_next, eff_ids[j2], ids[j1])

        right = (
            (target == next_tok).float() * 0.80
            + (target == esc[next_tok]).float() * 0.14
            + (target == flp[next_tok]).float() * 0.03
            + (target == une[next_tok]).float() * 0.03
        )
        odds = torch.where(legal, right * order_weights[k], odds)
    return odds
