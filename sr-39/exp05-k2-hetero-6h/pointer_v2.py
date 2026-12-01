"""SessionPointerV2: 128-dim Continuous Neural Cache + Dual Raw/Canonical Multi-Order N-Gram
+ Causal Source-Region Prior + 4-View LM-Prior-Tilted Emission Mixture (strictly causal).

Builds on sr-45/scaled-pointer-stack@336b80fc (`SessionPointer`, Merity et al. 2016,
Grave et al. 2016, Li et al. 2017, Liu et al. 2024, Santosh et al. 2025 CoCoLex,
Gumaan 2026 source-region separation).
"""
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
RAW_ORDERS = (1, 2, 4, 8)


def _json_unescape_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        c = b[i]
        if c == 92 and i + 1 < n:  # '\\'
            nxt = b[i + 1]
            if nxt == 110:      # n -> \n
                out.append(10); i += 2; continue
            elif nxt == 114:    # r -> \r
                out.append(13); i += 2; continue
            elif nxt == 116:    # t -> \t
                out.append(9); i += 2; continue
            elif nxt == 34:     # " -> "
                out.append(34); i += 2; continue
            elif nxt == 92:     # \ -> \
                out.append(92); i += 2; continue
        out.append(c)
        i += 1
    return bytes(out)


def tables_v2(tok, canon):
    """Build canonical key LUT and 4 emission views: (raw, json_esc, space_flip, json_unesc)."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        # Strip line-number gutters via canon_lut before JSON-escaping
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else (b" " + b), i)
        u = _json_unescape_bytes(b)
        unesc[i] = mr.get(u, i)
        st = src.strip()
        if st:
            keys[i] = mr.get(st.lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc), dim=0)


def causal_region_tags(
    ids: torch.Tensor,
    tc_enter: int,
    tc_leave: int,
    tr_enter: int,
    tr_leave: int,
    eot: int,
    eos: int = -1,
):
    """Strictly causal O(T) prefix scan returning:
      - `call_pos`: indices inside `<tool_call> ... </tool_call>`
      - `src_kind`: `[T]` int64 in `{0: other, 1: tool_call, 2: tool_response}`
      - `doc_id`: `[T]` int64 document index (increments after `eos`)
    Every output at index `t` depends ONLY on `ids[:t+1]`.
    """
    T = ids.shape[0]
    dev = ids.device
    idx = torch.arange(1, T + 1, device=dev, dtype=torch.long)

    # Tool-call span (open after tc_enter, closed by tc_leave / eot / eos)
    tc_stop = (ids == tc_leave)
    if eot >= 0:
        tc_stop = tc_stop | (ids == eot)
    if eos >= 0:
        tc_stop = tc_stop | (ids == eos)
    tc_start = torch.where(ids == tc_enter, idx, 0).cummax(0).values if tc_enter >= 0 else torch.zeros(T, device=dev, dtype=torch.long)
    tc_end = torch.where(tc_stop, idx, 0).cummax(0).values
    in_tc = tc_start > tc_end
    call_pos = torch.nonzero(in_tc).flatten()

    # Tool-response span (open after tr_enter, closed by tr_leave / eot / eos)
    if tr_enter >= 0:
        tr_stop = (ids == tr_leave) if tr_leave >= 0 else torch.zeros(T, device=dev, dtype=torch.bool)
        if eot >= 0:
            tr_stop = tr_stop | (ids == eot)
        if eos >= 0:
            tr_stop = tr_stop | (ids == eos)
        tr_start = torch.where(ids == tr_enter, idx, 0).cummax(0).values
        tr_end = torch.where(tr_stop, idx, 0).cummax(0).values
        in_tr = tr_start > tr_end
    else:
        in_tr = torch.zeros(T, device=dev, dtype=torch.bool)

    src_kind = torch.zeros(T, device=dev, dtype=torch.long)
    src_kind = torch.where(in_tc, torch.ones_like(src_kind), src_kind)
    src_kind = torch.where(in_tr, torch.full_like(src_kind, 2), src_kind)

    if eos >= 0 and T > 1:
        is_eos = (ids == eos).to(torch.long)
        doc_id = F.pad(is_eos[:-1].cumsum(0), (1, 0))
    else:
        doc_id = torch.zeros(T, device=dev, dtype=torch.long)

    return call_pos, src_kind, doc_id


def _prefix_hashes(seq: torch.Tensor, orders) -> list:
    T = seq.shape[0]
    hashes = []
    # Compute rolling hashes strictly causally: h_n[t] depends ONLY on seq[t-n+1 .. t]
    for n in orders:
        u = seq + 1
        for lag in range(1, n):
            if lag < T:
                shifted = F.pad(seq[:-lag], (lag, 0))
                u = u * 1000003 + shifted + 1
            else:
                u = u * 1000003
        hashes.append(u)
    return hashes


class SessionPointerV2(nn.Module):
    """Upgraded causal sparse-query pointer stacked on top of dynamically-adapted LM logits.

    Improvements over sr-45's SessionPointer:
      1. 128-dim continuous neural cache (`valkey(h[j]) + key(h[j-1])`).
      2. Dual exact-raw (`n=1,2,4,8`) + canonical (`n=1,2,3,4,6,10,16`) prefix hashes.
      3. Causal source-region prior (`other / prev_tool_call / tool_response`).
      4. 4 emission views (`raw`, `esc`, `flip`, `unesc`) with per-view LM-prior tilt.
      5. Strict document-boundary masking (`doc_id[pos] == doc_id[j]`).
    """

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, k_dim: int = 128):
        super().__init__()
        self.k_dim = int(k_dim)
        self.n_views = int(emissions.shape[0])
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))

        self.key = nn.Linear(d, k_dim, bias=False)
        self.valkey = nn.Linear(d, k_dim, bias=False)
        self.query = nn.Linear(d, k_dim, bias=False)

        # Control outputs:
        # [0..6]   : 7 canonical n-gram weights (1,2,3,4,6,10,16)
        # [7..10]  : 4 exact-raw n-gram weights (1,2,4,8)
        # [11]     : log-recency decay
        # [12]     : linear-recency decay (normalized by 16384)
        # [13..15] : causal source-region bias (other, tool_call, tool_response)
        # [16]     : neural cache temperature scale
        # [17..20] : 4 per-view LM-prior tilts (raw, esc, flip, unesc)
        n_ctrl = len(CANON_ORDERS) + len(RAW_ORDERS) + 2 + 3 + 1 + self.n_views
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, n_ctrl))

        # Mix gate features: 96 (u) + 2 (lm_top, lm_ent) + n_views (peak margins) + 2 (peak_0, exp_lm_0)
        n_mix_in = 96 + 2 + self.n_views + 2
        self.mix = nn.Sequential(nn.Linear(n_mix_in, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_views))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = [
            1.6, 1.3, 1.0, 1.0, 1.0, 1.0, 0.8,   # canon orders (1,2,3,4,6,10,16)
            0.8, 0.8, 0.8, 0.8,                  # raw orders (1,2,4,8)
            0.2, -1.5,                           # log-recency, lin-recency
            0.0, -0.1, 0.25,                     # src_kind: other, prev_tool_call, tool_response
            0.0,                                 # temp scale
        ] + [0.0] * self.n_views
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        mix_bias = [2.2, 0.0, -1.0, -2.0, -2.2][: 1 + self.n_views]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_bias, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, src_kind: torch.Tensor, doc_id: torch.Tensor):
        hf = h.float()
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        keys = F.normalize(z, dim=-1)
        c = self.canon[ids]
        c_hashes = _prefix_hashes(c, CANON_ORDERS)
        r_hashes = _prefix_hashes(ids, RAW_ORDERS)
        em = self.emissions[:, ids]  # [n_views, T]
        return keys, c_hashes, r_hashes, em, src_kind, doc_id

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: torch.Tensor = None,
    ):
        keys, c_hashes, r_hashes, emissions, src_kind, doc_id = state
        T = ids.shape[0]
        M = pos.shape[0]
        hq = h[pos].float()
        u = F.silu(self.controls[0](hq))
        f = self.controls[-1](u)

        qp = F.normalize(self.query(hq), dim=-1)
        temp = 12.0 + 8.0 * torch.tanh(f[:, 16:17])
        s = (qp @ keys.T) * temp

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]

        # Canonical n-gram prefix matches
        for i, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == prev_hx[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same

        # Exact-raw n-gram prefix matches
        off = len(CANON_ORDERS)
        for i, (n, hx) in enumerate(zip(RAW_ORDERS, r_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == prev_hx[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, off + i : off + i + 1] * same

        # Log + gentle linear recency bias
        lag_pos = lag.clamp_min(0).float()
        s = s - F.softplus(f[:, 11:12]) * 0.4 * torch.log1p(lag_pos)
        s = s - F.softplus(f[:, 12:13]) * (lag_pos * (1.0 / 16384.0))

        # Causal source-region prior (other=0, prev_tool_call=1, tool_response=2)
        src_bias = f[:, 13:16]  # [M, 3]
        s = s + src_bias[:, src_kind]  # broadcasts cleanly to [M, T]

        # Strict causal + intra-document mask
        invalid = (lag < 0) | (doc_id[pos, None] != doc_id[None, :])

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []

        for v_i in range(self.n_views):
            emit = emissions[v_i]
            tilt = torch.sigmoid(f[:, 17 + v_i : 18 + v_i])
            sim = s + tilt * lm_lp[:, emit]
            sim = sim.masked_fill(invalid, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if v_i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_lp[:, emit]).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(M, -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                lm_lp + gates[:, :1].clamp_min(1e-15).log(),
                c_prob.clamp_min(1e-38).log(),
            )
        base_lp = lm_lp.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * base_lp.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), -base_lp
