"""Latest previous continuation for each coalesced canonical suffix in the current document."""
import torch


@torch.no_grad()
def target_odds(ids, target, pos, canon, escaped, flip=None, is_gutter=None, nl_indent=None):
    n = len(ids)
    if n == 0:
        return torch.zeros(0, dtype=torch.float32, device=ids.device)
    dev = ids.device
    loc = torch.arange(n, device=dev, dtype=torch.long)
    doc_starts = pos == 0
    doc_id = torch.cumsum(doc_starts.to(torch.long), dim=0) - 1

    if is_gutter is not None and nl_indent is not None:
        prev_gut = torch.zeros(n, dtype=torch.bool, device=dev)
        if n > 1:
            prev_gut[1:] = is_gutter[ids[:-1]] & (~doc_starts[1:])
        comb = nl_indent[ids]
        coal = prev_gut & (comb >= 0)
        eff_ids = torch.where(coal, comb, ids)
        p1 = loc - torch.where(coal, 2, 1)
    else:
        coal = torch.zeros(n, dtype=torch.bool, device=dev)
        eff_ids = ids
        p1 = loc - 1

    x = canon[eff_ids]
    chain = [x]
    valid = [loc >= 0]
    cur = p1
    for _ in range(1, 8):
        cs = cur.clamp_min(0)
        v = (cur >= 0) & (doc_id[cs] == doc_id)
        chain.append(torch.where(v, x[cs], torch.zeros_like(x)))
        valid.append(v)
        cur = torch.where(v, p1[cs], torch.full_like(cur, -1))

    odds = torch.zeros(n, dtype=torch.float32, device=dev)
    for k, mult in ((2, 0.5), (4, 2.0), (8, 5.0)):
        h = chain[k - 1] + 1
        for m in range(k - 2, -1, -1):
            h = h * 1000003 + chain[m] + 1
        ok = valid[k - 1]
        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        prev_s = prev.clamp_min(0)
        legal = (prev < loc) & (doc_id[prev_s] == doc_id) & ok & ok[prev_s] & (h == h[prev_s])
        next_coal = (prev + 2 <= loc) & coal[(prev + 2).clamp_max(n - 1)]
        j = torch.where(next_coal, prev + 2, prev + 1).clamp_max(n - 1)
        cand = eff_ids[j]
        if flip is not None:
            right = (
                (target == cand).float() * 0.80
                + (target == escaped[cand]).float() * 0.15
                + (target == flip[cand]).float() * 0.05
            )
        else:
            right = (target == cand).float() * 0.85 + (target == escaped[cand]).float() * 0.15
        odds = torch.where(legal, right * mult, odds)
    return odds
