"""Causal in-session canonical suffix-match target odds for Synthesis-Specialist CE training."""
import torch
import torch.nn.functional as F

import model as M


def build_prior_tables(tok, vocab_size: int, device: torch.device):
    canon_np, emit0_np, emit1_np, emit2_np, emit3_np = M.build_pointer_lut_tables(tok, vocab_size)
    return (
        torch.from_numpy(canon_np).to(device=device, dtype=torch.long),
        torch.from_numpy(emit0_np).to(device=device, dtype=torch.long),
        torch.from_numpy(emit1_np).to(device=device, dtype=torch.long),
        torch.from_numpy(emit2_np).to(device=device, dtype=torch.long),
        torch.from_numpy(emit3_np).to(device=device, dtype=torch.long),
    )


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    canon: torch.Tensor,
    emit0: torch.Tensor,
    emit1: torch.Tensor,
    emit2: torch.Tensor,
    emit3: torch.Tensor,
) -> torch.Tensor:
    """Computes strictly causal, strictly within-document multi-order canonical suffix match odds.

    For each position `i`, `ids[i]` is the observed input token, `pos[i]` is its 0-indexed offset
    within the current packed trajectory (`doc_start = i - pos[i]`), and `target[i]` is the next token.
    Matches at `prev < i` require `prev >= i - pos[i] + k - 1`, guaranteeing both the `k`-gram at `prev`
    and its continuation `j = prev + 1 <= i` lie inside the same trajectory at or before `i`.
    """
    n = int(ids.numel())
    if n < 4:
        return torch.zeros(n, device=ids.device, dtype=torch.float32)

    x = canon.index_select(0, ids)
    loc = torch.arange(n, device=ids.device, dtype=torch.long)
    doc_start = loc - pos.to(torch.long)

    h = x + 1
    odds = torch.zeros(n, device=ids.device, dtype=torch.float32)
    order_weights = {2: 0.5, 4: 2.0, 8: 5.0, 12: 8.0}

    for k in range(1, 13):
        if k > 1:
            shifted = F.pad(x[: n - (k - 1)], (k - 1, 0), value=0)
            h = h * 1000003 + shifted + 1
        w_k = order_weights.get(k)
        if w_k is None or n <= k:
            continue

        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = F.pad(order[:-1], (1, 0), value=n)

        legal = (prev < loc) & (prev >= doc_start + (k - 1)) & (h == h.index_select(0, prev.clamp_max(n - 1)))
        j = (prev + 1).clamp_max(n - 1)
        src_tok = ids.index_select(0, j)

        right = (
            (target == emit0.index_select(0, src_tok)).to(torch.float32) * 0.78
            + (target == emit1.index_select(0, src_tok)).to(torch.float32) * 0.13
            + (target == emit2.index_select(0, src_tok)).to(torch.float32) * 0.04
            + (target == emit3.index_select(0, src_tok)).to(torch.float32) * 0.05
        ).clamp_max(1.0)
        odds = torch.where(legal, right * w_k, odds)

    return odds
