"""Gutter-coalesced canonical suffix prior odds for posterior-responsibility CE discounting."""
import torch


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    canon: torch.Tensor,
    em: torch.Tensor,
    gutter_mask: torch.Tensor = None,
    nl_indent_lut: torch.Tensor = None,
) -> torch.Tensor:
    """Computes prior copy odds on [N] packed tokens strictly within the current document (`pos`).

    Upgrades over `sr-46`:
      1. Coalesces `[cat -n gutter, indent]` (`\n    43\t` + `        `) into `canon(id('\n        '))`
         and skips the synthetic gutter token when stepping backward along k-grams, aligning `<tool_response>`
         multi-line code with `<tool_args>` JSON strings across line breaks.
      2. Checks continuation matches across raw, single-escaped, unescaped, quote-flipped, and double-escaped
         transducer emissions (`em[0..4]`) as well as coalesced `[gutter, indent]` continuations.
    """
    n = ids.numel()
    if n == 0:
        return torch.zeros(0, dtype=torch.float32, device=ids.device)
    dev = ids.device
    loc = torch.arange(n, dtype=torch.long, device=dev)
    seg_start = loc - pos.to(torch.long)

    c_raw = canon.index_select(0, ids)
    if gutter_mask is not None and nl_indent_lut is not None and n > 1:
        prev_idx1 = (loc - 1).clamp(min=0)
        prev_gut = (pos >= 1) & gutter_mask.index_select(0, ids.index_select(0, prev_idx1))
        nl_ind = nl_indent_lut.index_select(0, ids)
        coal = prev_gut & (nl_ind >= 0)
        coal_canon = canon.index_select(0, nl_ind.clamp(min=0))
        x = torch.where(coal, coal_canon.to(c_raw.dtype), c_raw)
        # Predecessor pointer in the coalesced canonical stream (skips synthetic gutter at loc - 1)
        pred = torch.where(coal, (loc - 2).clamp(min=0), prev_idx1)
    else:
        coal = None
        x = c_raw
        pred = (loc - 1).clamp(min=0)

    # Precompute coalesced continuation token when continuation j is a `cat -n` gutter followed by indent at j + 1
    if coal is not None and n > 2:
        nxt1 = (loc + 1).clamp(max=n - 1)
        coal_next = (nxt1 > loc) & (seg_start.index_select(0, nxt1) == seg_start) & coal.index_select(0, nxt1)
        cont_coal_id = torch.where(
            coal_next,
            nl_indent_lut.index_select(0, ids.index_select(0, nxt1)).clamp(min=0).to(ids.dtype),
            ids,
        )
    else:
        cont_coal_id = ids

    h = x.to(torch.int64) + 1
    cur_p = loc
    odds = torch.zeros(n, dtype=torch.float32, device=dev)
    order_scales = {2: 0.5, 4: 2.0, 8: 5.0}

    for k in range(1, 9):
        if k > 1:
            cur_p = pred.index_select(0, cur_p)
            in_doc = cur_p >= seg_start
            tok_k = torch.where(in_doc, x.index_select(0, cur_p).to(torch.int64) + 1, torch.zeros_like(h))
            h = h * 1000003 + tok_k
        if k not in order_scales:
            continue

        order = h.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)

        # Both query and matched source prefix must have >= k canonical tokens inside the SAME document
        # AND continuation j (up to prev + 2 when coalesced) must remain <= loc (never peeking past target!).
        same_doc = (prev < loc) & (seg_start.index_select(0, prev) == seg_start)
        # Ensure k-gram stayed inside document at `loc` and `prev`
        legal = same_doc & (cur_p >= seg_start) & (cur_p.index_select(0, prev) >= seg_start) & (h == h.index_select(0, prev))

        j = (prev + 1).clamp(max=n - 1)
        # Ensure continuation j is inside the same doc and strictly before target position (j <= loc)
        legal = legal & (j <= loc) & (seg_start.index_select(0, j) == seg_start)

        src_raw = ids.index_select(0, j)
        # Only use coalesced [gutter@j, indent@j+1] when j + 1 <= loc (strictly within prefix ids[:loc+1])
        src_eff = torch.where(j < loc, cont_coal_id.index_select(0, j), src_raw)

        # Match direct or transducer-escaped/unescaped/quote-flipped/double-escaped continuation
        m_raw = (target == src_raw) | (target == src_eff)
        m_esc = (target == em[1].index_select(0, src_raw)) | (target == em[1].index_select(0, src_eff))
        m_other = (
            (target == em[2].index_select(0, src_eff))
            | (target == em[3].index_select(0, src_eff))
            | (target == em[4].index_select(0, src_eff))
        )
        right = m_raw.to(torch.float32) * 0.85 + m_esc.to(torch.float32) * 0.65 + m_other.to(torch.float32) * 0.25
        right = right.clamp(max=1.0)
        odds = torch.where(legal, right * order_scales[k], odds)

    return odds
