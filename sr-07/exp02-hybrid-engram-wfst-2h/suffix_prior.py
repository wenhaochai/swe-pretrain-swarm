"""Gutter-Coalescing Multi-Transducer Suffix Prior (`sr-07/exp02`).

Builds-on:
  - `sr-46/synthesis-specialist@6127d3da` (`suffix_prior.py`)
  - `sr-07` literature `#d4f966b` (`Jacobs et al. 1991`; `Mohri et al. 2002`)

Upgrades `target_odds` so multi-line `cat -n` `<tool_response>` spans (`[gutter, indent]`, 2 tokens)
coalesce causally into 1 canonical unit matching `<tool_args>` JSON (`'\\n    '`, 1 token) across
orders `k in (2, 4, 8, 16)`, checking `raw_coal`, `esc1_coal`, and `esc2_coal` continuations.
"""
import torch


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    keys_lut: torch.Tensor,
    gutter_mask: torch.Tensor,
    nl_indent_raw: torch.Tensor,
    esc1_lut: torch.Tensor,
    esc2_lut: torch.Tensor,
    coalesce_gutters: bool = True,
) -> torch.Tensor:
    """Compute prior copy odds for each token position in packed 1D `ids` (`[B * T]`).
    Strictly causal (`prev < loc`) and strictly intra-document (`doc_id[prev] == doc_id[loc]` and `j` in same doc).
    """
    n = int(ids.numel())
    if n < 4:
        return torch.zeros((n,), dtype=torch.float32, device=ids.device)
    dev = ids.device
    loc = torch.arange(n, device=dev, dtype=torch.long)

    # `pos == 0` marks exact start of a document/window inside packed `ids`
    dk = pos > 0
    dk[0] = False
    doc_id = (~dk).to(torch.long)
    doc_id[0] = 0
    doc_id = doc_id.cumsum(0)

    if coalesce_gutters:
        prev_is_gut = torch.zeros((n,), dtype=torch.bool, device=dev)
        prev_is_gut[1:] = dk[1:] & gutter_mask.index_select(0, ids[:-1])
        nl_ind = nl_indent_raw.index_select(0, ids)
        coalesced = prev_is_gut & (nl_ind >= 0)

        dk2 = torch.zeros((n,), dtype=torch.bool, device=dev)
        dk2[2:] = dk[2:] & dk[1:-1]
        pred = torch.where(
            coalesced,
            torch.where(dk2, loc - 2, -1),
            torch.where(dk, loc - 1, -1),
        )
        eff_tid = torch.where(coalesced, nl_ind, ids)

        # Next effective continuation after `prev`:
        # Normally `j = prev + 1`; if `prev + 1` is a gutter followed by indent at `prev + 2` (so `coalesced[prev + 2]`!),
        # then the merged `'\n' + indent` continuation sits at `prev + 2` (while blank-line `'\n'` sits at `prev + 1`).
        j1 = (loc + 1).clamp_max(n - 1)
        j2 = (loc + 2).clamp_max(n - 1)
        has_coal_next = (loc + 2 < n) & coalesced.index_select(0, j2)
        next_coal_tid = eff_tid.index_select(0, torch.where(has_coal_next, j2, j1))
        next_raw_tid = ids.index_select(0, j1)
    else:
        pred = torch.where(dk, loc - 1, -1)
        eff_tid = ids
        j1 = (loc + 1).clamp_max(n - 1)
        next_coal_tid = ids.index_select(0, j1)
        next_raw_tid = next_coal_tid

    x = keys_lut.index_select(0, eff_tid)
    h = x + 1
    ok_len = torch.ones((n,), dtype=torch.bool, device=dev)
    cur_p = pred
    odds = torch.zeros((n,), dtype=torch.float32, device=dev)
    order_weights = {2: 0.5, 4: 2.0, 8: 5.0, 16: 8.0}

    for k in range(2, 17):
        step_ok = cur_p >= 0
        p_s = cur_p.clamp_min(0)
        c_prev = torch.where(step_ok, x.index_select(0, p_s) + 1, torch.zeros_like(x))
        h = h * 1000003 + c_prev
        ok_len = ok_len & step_ok
        cur_p = torch.where(step_ok, pred.index_select(0, p_s), -1)

        if k not in order_weights:
            continue

        # Mix doc_id into sort key so chronological stable sort only pairs occurrences within the SAME document!
        key_doc = h ^ (doc_id * 2249398229659712533)
        order = key_doc.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)

        prev_next_ok = (prev + 1 < n) & (doc_id.index_select(0, (prev + 1).clamp_max(n - 1)) == doc_id)
        legal = (
            (prev < loc)
            & (doc_id.index_select(0, prev) == doc_id)
            & ok_len
            & ok_len.index_select(0, prev)
            & prev_next_ok
            & (h == h.index_select(0, prev))
        )

        cand_coal = next_coal_tid.index_select(0, prev)
        cand_raw = next_raw_tid.index_select(0, prev)
        m_raw = (target == cand_raw) | (target == cand_coal)
        m_esc1 = (target == esc1_lut.index_select(0, cand_coal)) | (target == esc1_lut.index_select(0, cand_raw))
        m_esc2 = (target == esc2_lut.index_select(0, cand_coal))
        right = m_raw.float() * 0.85 + (~m_raw & m_esc1).float() * 0.20 + (~m_raw & ~m_esc1 & m_esc2).float() * 0.12
        odds = torch.where(legal, right * order_weights[k], odds)

    return odds
