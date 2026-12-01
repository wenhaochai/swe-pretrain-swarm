"""Causal multi-order Karp-Rabin canonical suffix copy prior with source-role JSON transduction.

Builds on `sr-46/synthesis-specialist` (#4bb7884, Jacobs et al. 1991) and extends it with:
  1. O(log T) parallel 64-bit Karp-Rabin prefix fingerprinting up to order k=16.
  2. Source-role-transduced target verification (`smart_emit`: raw inside prior `<tool_call>`,
     gutter-stripped RFC-8259 escaped outside `<tool_call>`), giving full 1.0 match weight on
     `<tool_response>` (`cat -n`) -> `<tool_call>` (JSON) line breaks, quotes, and escapes.
"""
import torch
import torch.nn.functional as F

_KR_BASE = 6364136223846793005


def _parallel_kr_prefix(x: torch.Tensor) -> torch.Tensor:
    """Computes H[t] = sum_{m=0}^t P^m * (x[t-m] + 1) (mod 2^64) in O(log N) vectorized GPU ops."""
    n = x.numel()
    h = x.to(torch.int64) + 1
    if n <= 1:
        return h
    idx = torch.arange(n, device=x.device)
    p = torch.tensor(_KR_BASE, dtype=torch.int64, device=x.device)
    shift = 1
    while shift < n:
        prev = F.pad(h[:-shift], (shift, 0))
        h = torch.where(idx >= shift, h + prev * p, h)
        p = p * p
        shift <<= 1
    return h


def _kr_pow(k: int, device: torch.device) -> torch.Tensor:
    # Python arbitrary-precision int reduced to signed int64 mod 2^64
    v = pow(_KR_BASE, k, 1 << 64)
    if v >= (1 << 63):
        v -= 1 << 64
    return torch.tensor(v, dtype=torch.int64, device=device)


@torch.no_grad()
def target_odds(
    ids: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    canon: torch.Tensor,
    escaped: torch.Tensor,
    tc_enter_id: int = -1,
    tc_exit_id: int = -1,
    eot_id: int = -1,
    eos_id: int = -1,
) -> torch.Tensor:
    """Returns per-position copy prior odds [N] strictly from causal same-document antecedents."""
    n = ids.numel()
    if n <= 2:
        return torch.zeros(n, dtype=torch.float32, device=ids.device)
    dev = ids.device
    x = canon[ids]
    loc = torch.arange(n, device=dev)
    H = _parallel_kr_prefix(x)

    if tc_enter_id >= 0 and tc_exit_id >= 0:
        idx1 = loc + 1
        st = torch.where(ids == tc_enter_id, idx1, 0).cummax(0).values
        leave_m = (ids == tc_exit_id)
        if eot_id >= 0:
            leave_m = leave_m | (ids == eot_id)
        if eos_id >= 0:
            leave_m = leave_m | (ids == eos_id)
        en = torch.where(leave_m, idx1, 0).cummax(0).values
        src_in_tc = st > en
        smart_all = torch.where(src_in_tc, ids, escaped[ids])
    else:
        smart_all = None

    odds = torch.zeros(n, dtype=torch.float32, device=dev)
    for k, w_k in ((2, 0.5), (4, 2.0), (8, 5.0), (16, 8.0)):
        if n <= k:
            continue
        pk = _kr_pow(k, dev)
        hk = H - F.pad(H[:-k], (k, 0)) * pk
        # Mix bits so equal 64-bit hashes are collision-free
        hk = hk ^ (hk >> 31)
        order = hk.argsort(stable=True)
        prev = torch.empty_like(order)
        prev[order] = order.roll(1)
        legal = (prev < loc) & (prev >= loc - pos + (k - 1)) & (pos >= (k - 1)) & (hk == hk[prev])
        j = (prev + 1).clamp_max(n - 1)
        raw_j = ids[j]
        esc_j = escaped[raw_j]
        if smart_all is not None:
            sm_j = smart_all[j]
            right = 0.85 * (target == sm_j).float() + 0.15 * ((target == raw_j) | (target == esc_j)).float()
        else:
            right = 0.70 * (target == raw_j).float() + 0.30 * (target == esc_j).float()
        odds = torch.where(legal, right * w_k, odds)
    return odds
