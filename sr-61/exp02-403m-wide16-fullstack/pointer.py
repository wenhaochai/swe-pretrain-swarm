"""Multi-Scale 5-Channel Causal SessionPointer conditioned on the vocabulary LM.

Upgrades combining sr-45/sr-46 + sr-30 (`auto/109`, -0.0054 BPB on Dev):
  1. 10 multi-scale prefix orders: 7 canonicalized `(1, 2, 3, 4, 6, 10, 16)` + 3 raw-exact `(1, 2, 4)`
     so exact case/whitespace/escape copies outrank fuzzy canonical-only matches.
  2. 5 deterministic transduction channels (`raw`, `esc_exact`, `esc_canon`, `unesc`, `flip`) covering
     JSON escaping (raw & canonicalized), JSON unescaping back into bash/code, and leading-space flips.
  3. Strict `<eos>` document-boundary isolation (`same_doc`, `pos_in_seg >= lag`) & exact prefix causality.
  4. RMS-normalized FP32 `d_ptr=96` projections + chunked `apply_at_positions` for bounded 32K VRAM.
"""
import torch
from torch import nn
import torch.nn.functional as F


CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
RAW_ORDERS = (1, 2, 4)


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unescape_bytes(src: bytes) -> bytes:
    if b"\\" not in src:
        return src
    return (
        src.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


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
            esc_exact[i] = mr.get(_json_escape_bytes(b), i)
            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            esc_canon[i] = mr.get(_json_escape_bytes(src_c), int(esc_exact[i]))
            unesc[i] = mr.get(_json_unescape_bytes(b), i)
            flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)
    return keys, torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0)


def _prefix_hashes(seq: torch.Tensor, orders: tuple, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (`0` cross-doc bleed)."""
    T = int(seq.numel())
    c = seq.to(torch.int64)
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

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, d_ptr: int = 96):
        super().__init__()
        self.d = int(d)
        self.d_ptr = int(d_ptr)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.n_canon = len(CANON_ORDERS)
        self.n_raw = len(RAW_ORDERS)
        n_hash = self.n_canon + self.n_raw  # 7 + 3 = 10
        # Controls: 10 n-gram weights + 1 lag decay + 1 semantic cosine temp + 5 channel LM priors = 17
        n_ctrl = n_hash + 2 + self.N_CHANNELS
        self.key = nn.Linear(self.d, self.d_ptr, bias=False)
        self.valkey = nn.Linear(self.d, self.d_ptr, bias=False)
        self.query = nn.Linear(self.d, self.d_ptr, bias=False)
        self.controls = nn.Sequential(nn.Linear(self.d, self.d_ptr), nn.SiLU(), nn.Linear(self.d_ptr, n_ctrl))
        # Mix features: d_ptr + (lm_top, lm_ent) + 5 peaks + (ch0 peak*0.1, ch0 lm_emit, ch2 lm_emit) = d_ptr + 10
        self.mix = nn.Sequential(nn.Linear(self.d_ptr + 2 + self.N_CHANNELS + 3, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_CHANNELS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor(
                [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2,   # 7 canonical prefix orders (1,2,3,4,6,10,16)
                 0.5, 0.5, 0.6,                         # 3 raw-exact prefix orders (1,2,4)
                 0.2,                                   # log-lag recency slope
                 0.0,                                   # semantic cosine temperature
                 0.0, 0.0, 0.0, 0.0, 0.0],              # 5 channel LM-prior gates
                dtype=torch.float32,
            )
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -0.8, -1.8, -2.0], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        hf = F.rms_norm(h.float(), (self.d,), eps=1e-5)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)
        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(hf)
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        keys = F.normalize(self.valkey(hf) + prev_k, dim=-1)  # FP32 [T, d_ptr]

        c = self.canon[ids]
        c_hashes = _prefix_hashes(c, CANON_ORDERS, pos_in_seg)
        r_hashes = _prefix_hashes(ids, RAW_ORDERS, pos_in_seg)
        all_hashes = [(n, hx) for n, hx in zip(CANON_ORDERS, c_hashes)] + [
            (n, hx) for n, hx in zip(RAW_ORDERS, r_hashes)
        ]
        return keys, hf, all_hashes, self.emissions[:, ids], seg_id, pos_in_seg

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hf, all_hashes, emissions, seg_id, pos_in_seg = state
        T = int(ids.numel())
        hq = hf.index_select(0, pos)
        u_act = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.t()) * (14.0 + 8.0 * f[:, 11:12].tanh())

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc
        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        for i, (n, hx) in enumerate(all_hashes):
            hx_prev = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == hx_prev[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, i:i + 1] * same
        s = s - F.softplus(f[:, 10:11]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        for ch in range(self.N_CHANNELS):
            emit = emissions[ch]
            lm_emit = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, 12 + ch:13 + ch]) * lm_emit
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
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, ch + 1:ch + 2] * p for ch, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, ch + 1] * v for ch, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    @torch.no_grad()
    def apply_at_positions(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        out: torch.Tensor,
        pos: torch.Tensor,
        q_chunk: int = 1024,
        eos_id: int = -1,
    ) -> torch.Tensor:
        if pos.numel() == 0:
            return out
        state = self.prepare(ids, h, eos_id=eos_id)
        n_pos = int(pos.numel())
        for a in range(0, n_pos, q_chunk):
            p_sl = pos[a:a + q_chunk]
            out[p_sl] = self(ids, h, p_sl, out[p_sl], state)
        return out


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, int(ids.shape[0]) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = ids == leave if leave >= 0 else torch.zeros_like(ids, dtype=torch.bool)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
