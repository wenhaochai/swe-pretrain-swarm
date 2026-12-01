"""Gutter-Rewind Canonical Suffix Prior (`target_odds`) for Copy-Responsibility SMEM Cross-Entropy."""
import torch
import torch.nn.functional as F
from pointer import causal_rewind_prep


@torch.no_grad()
def target_odds(ids, target, pos, keys, esc1, gutter_nl, merge_esc, nl_esc_tok):
    """Computes strictly `<eos>`-isolated prior copy odds at orders `k in (2, 4, 8)` in one GPU pass."""
    n = len(ids)
    if n < 2:
        return torch.zeros(n, dtype=torch.float32, device=ids.device)

    h1, em_esc, pidx, seg_start, g0, is_ind_merge = causal_rewind_prep(
        ids, pos, keys, esc1, gutter_nl, merge_esc, nl_esc_tok
    )
    loc = torch.arange(n, device=ids.device, dtype=torch.long)

    # Forward gutter skip so `prev` immediately before `[gutter_1..k, indent]` emits `\\n    ` (or `\\n`).
    f_cnt = (g0 > 0).long()
    for step_f in (1, 2, 3):
        if step_f < n:
            nxt_g = F.pad(g0[step_f:], (0, step_f))[:n]
            nxt_same = F.pad(seg_start[step_f:], (0, step_f), value=-1)[:n] == seg_start
            still_f = (f_cnt == step_f) & (nxt_g > 0) & nxt_same
            f_cnt = f_cnt + still_f.long()

    j1 = (loc + 1).clamp_max(n - 1)
    fc = torch.where((loc + 1 < n) & (seg_start[j1] == seg_start), f_cnt[j1], torch.zeros_like(f_cnt))
    has_fgut = fc > 0
    j_gut_end = (loc + fc).clamp_max(n - 1)
    j_ind = (loc + fc + 1).clamp_max(n - 1)
    ind_ok = has_fgut & ((loc + fc + 1) < n) & (seg_start[j_ind] == seg_start) & is_ind_merge[j_ind]

    j_emit = torch.where(ind_ok, loc + fc + 1, torch.where(has_fgut, loc + fc, loc + 1))
    next_raw = torch.where(ind_ok, em_esc[j_ind], torch.where(has_fgut, em_esc[j_gut_end], ids[j1]))
    next_esc = torch.where(ind_ok, em_esc[j_ind], torch.where(has_fgut, em_esc[j_gut_end], em_esc[j1]))

    cur_idx = loc.clone()
    u = h1 + 1
    odds = torch.zeros(n, dtype=torch.float32, device=ids.device)
    odds_mult = {2: 0.5, 4: 2.0, 8: 5.0}

    for k in range(1, 9):
        if k > 1:
            cur_idx = torch.where(cur_idx >= 0, pidx[cur_idx.clamp_min(0)], torch.full_like(cur_idx, -1))
            c_prev = torch.where(cur_idx >= 0, h1[cur_idx.clamp_min(0)] + 1, torch.zeros_like(u))
            u = u * 1000003 + c_prev
        if k not in (2, 4, 8):
            continue
        q_ok = cur_idx >= 0
        order = u.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (
            (prev < loc)
            & (j_emit[prev] <= loc)
            & (seg_start[prev] == seg_start)
            & q_ok
            & q_ok[prev]
            & (u == u[prev])
        )
        m_raw = (target == next_raw[prev]).float()
        m_esc = (target == next_esc[prev]).float()
        if k == 2:
            right = 0.85 * m_raw + 0.15 * m_esc
        else:
            right = torch.maximum(m_raw, 0.85 * m_esc)
        odds = torch.where(legal, right * odds_mult[k], odds)
    return odds
