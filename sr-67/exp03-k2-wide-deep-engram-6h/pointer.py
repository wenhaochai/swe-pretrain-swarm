"""SessionPointer v3: Dual-Depth (h_final + h_mid) 2-Head 5-Channel 10-Order EOS-Isolated Canonical Copy Pointer.

Combines the verified strengths of sr-67/exp01 SessionPointer v2 and sr-30/exp01 MultiScaleSessionPointer:
  1. Dual-depth state fusion `[rms_norm(h_final), rms_norm(h_mid)]` (`2*D`): retains crisp mid-trunk lexical
     identity (`h_mid` at U-Net midpoint `L//2 - 1`) alongside final predictive semantics (`h_final`).
  2. 2-head semantic query/key (`2 x 64` dims) with per-head learned temperatures.
  3. 10 strictly intra-document prefix hash orders: 7 canonical `(1, 2, 3, 4, 6, 10, 16)` + 3 exact-case/indent `(1, 2, 4)`.
  4. 5 deterministic transduction channels: `raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`.
  5. Strict `<eos>` document-boundary isolation (`same_doc`, `pos_in_seg`, zero cross-doc hash/key bleed)
     and exact prefix causality (`max_diff == 0.0`).
"""
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)


def _escape_json_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _unescape_json_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        if b[i] == 92 and i + 1 < n:
            nxt = b[i + 1]
            if nxt == 110:      # \n
                out.append(10); i += 2; continue
            elif nxt == 116:    # \t
                out.append(9); i += 2; continue
            elif nxt == 114:    # \r
                out.append(13); i += 2; continue
            elif nxt == 34:     # \"
                out.append(34); i += 2; continue
            elif nxt == 92:     # \\
                out.append(92); i += 2; continue
        out.append(b[i])
        i += 1
    return bytes(out)


def tables(tok, canon):
    V = int(getattr(tok, "vocab_size", 0) or tok.get_vocab_size())
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone() if canon is not None else raw.clone()
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            if i >= V:
                continue
            esc_exact[i] = mr.get(_escape_json_bytes(b), i)
            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            esc_canon[i] = mr.get(_escape_json_bytes(src_c), int(esc_exact[i].item()))
            u = _unescape_json_bytes(b)
            if u != b:
                unesc[i] = mr.get(u, i)
            flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)
    return keys, torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0)


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (0 cross-doc bleed)."""
    T = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    out = []
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            if lag < T:
                prev = F.pad(c[:-lag], (lag, 0))
                same_seg = pos_in_seg >= lag
                u = u * 1000003 + torch.where(same_seg, prev + 1, torch.zeros_like(u))
            else:
                u = u * 1000003
        out.append(u)
    return out


class SessionPointer(nn.Module):
    N_CHANNELS = 5

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.d = int(d)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))  # [5, V]
        self.n_heads = 2
        self.hdim = 64
        in_dim = 2 * self.d
        self.key = nn.Linear(in_dim, self.n_heads * self.hdim, bias=False)
        self.valkey = nn.Linear(in_dim, self.n_heads * self.hdim, bias=False)
        self.query = nn.Linear(in_dim, self.n_heads * self.hdim, bias=False)
        # Controls: 7 canon + 3 exact + 1 lag + 2 head temps + 5 channel LM-prior gates = 18
        n_ctrl = len(CANON_ORDERS) + len(EXACT_ORDERS) + 3 + self.N_CHANNELS
        self.controls = nn.Sequential(nn.Linear(in_dim, 96), nn.SiLU(), nn.Linear(96, n_ctrl))
        # Mix features: 96 (uh) + 2 (lm_top, lm_ent) + 5 (peaks) + 3 (raw peak*0.1, raw/esc_canon exp lm) = 106 -> 6 gates
        self.mix = nn.Sequential(nn.Linear(96 + 2 + self.N_CHANNELS + 3, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_CHANNELS))

        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor(
                [
                    1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,  # 7 canon orders
                    0.5, 0.5, 0.6,                       # 3 exact orders
                    0.2,                                 # log-lag decay
                    0.0, 0.0,                            # 2 semantic head temps
                    0.0, 0.0, 0.0, 0.0, 0.0,             # 5 channel LM-prior gates
                ],
                dtype=torch.float32,
            )
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0], dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        hm = hf if h_mid is None else F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, h_mid: torch.Tensor = None, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        h_cat = self._fuse_states(h, h_mid)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id is not None and int(eos_id) >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)

        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        pos_in_seg = (torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id]) if T > 0 else seg_id

        prev_k = F.pad(self.key(h_cat)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(h_cat)
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = (self.valkey(h_cat) + prev_k).view(T, self.n_heads, self.hdim)
        z = F.normalize(z, dim=-1).to(h_cat.dtype)

        c_ids = self.canon[ids]
        c_hashes = _prefix_hashes(c_ids, CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        return z, h_cat, c_hashes, e_hashes, self.emissions[:, ids], seg_id, pos_in_seg

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, h_cat, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state
        T = int(ids.numel())
        Q = int(pos.numel())
        hq = h_cat.index_select(0, pos)
        uh = F.silu(self.controls[0](hq))
        f = self.controls[-1](uh)

        qp = F.normalize(self.query(hq).view(Q, self.n_heads, self.hdim), dim=-1)
        t0 = 10.0 + 6.0 * f[:, 11:12].tanh()
        t1 = 10.0 + 6.0 * f[:, 12:13].tanh()
        s = (qp[:, 0] @ keys[:, 0].float().T) * t0 + (qp[:, 1] @ keys[:, 1].float().T) * t1

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        n_c = len(CANON_ORDERS)
        for idx_o, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, idx_o : idx_o + 1] * same

        for idx_e, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = n_c + idx_e
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        s = s - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [uh, lm_top, lm_ent]
        experts = []
        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, 13 + ch : 14 + ch]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if ch == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            elif ch == 2:
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, ch + 1 : ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p_mix = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p_mix.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
