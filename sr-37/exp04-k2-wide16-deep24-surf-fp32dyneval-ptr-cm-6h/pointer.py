"""A sparse-query 5-channel 10-order <eos>-isolated copy head over all earlier intra-doc tokens."""
import re
import torch
from torch import nn
import torch.nn.functional as F

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)

_UNESC_RE = re.compile(rb'\\([\\"nrt])')
_UNESC_MAP = {b'\\': b'\\', b'"': b'"', b'n': b'\n', b'r': b'\r', b't': b'\t'}


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b'\\', b'\\\\')
        .replace(b'"', b'\\"')
        .replace(b'\n', b'\\n')
        .replace(b'\r', b'\\r')
        .replace(b'\t', b'\\t')
    )


def _json_unescape_bytes(b: bytes) -> bytes:
    if b'\\' not in b:
        return b
    return _UNESC_RE.sub(lambda m: _UNESC_MAP[m.group(1)], b)


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        # Channel 1: verbatim JSON escape of raw token bytes
        e_raw = _json_escape_bytes(b)
        esc_exact[i] = mr.get(e_raw, i)

        # Channel 2: canonicalized (line-number-gutter stripped) JSON escape
        c_id = int(keys[i]) if i < len(keys) else i
        src = tok.pb[c_id]
        e_can = _json_escape_bytes(src)
        esc_canon[i] = mr.get(e_can, int(esc_exact[i].item()))

        # Channel 3: JSON unescape (JSON arg -> raw code / bash)
        u = _json_unescape_bytes(b)
        unesc[i] = mr.get(u, i)

        # Channel 4: leading-space flip
        flip[i] = mr.get(b[1:] if b.startswith(b' ') else b' ' + b, i)

        if src.strip():
            keys[i] = mr.get(src.strip().lower(), c_id)
    return keys, torch.stack((raw, esc_exact, esc_canon, unesc, flip), dim=0)


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-document rolling polynomial hashes (zero wraparound, zero cross-doc bleed)."""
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
    def __init__(self, d, canon, emissions, d_ptr: int = 80):
        super().__init__()
        self.d = int(d)
        self.d_ptr = int(d_ptr)
        self.register_buffer('canon', canon.to(torch.long))
        self.register_buffer('emissions', emissions.to(torch.long))
        self.n_exp = int(emissions.shape[0])
        self.n_canon = len(CANON_ORDERS)
        self.n_exact = len(EXACT_ORDERS)

        self.key = nn.Linear(d, d_ptr, bias=False)
        self.valkey = nn.Linear(d, d_ptr, bias=False)
        self.query = nn.Linear(d, d_ptr, bias=False)

        # Controls: n_canon + n_exact + recency_slope + cosine_temp + n_exp LM-prior gates
        n_ctrl = self.n_canon + self.n_exact + 2 + self.n_exp
        self.controls = nn.Sequential(nn.Linear(d, d_ptr), nn.SiLU(), nn.Linear(d_ptr, n_ctrl))

        # Features: d_ptr + (lm_top, lm_ent) + n_exp*(peak-lse) + (peak0*0.1, lm_agree0) + optional lm_agree2
        self._has_esc_agree = (self.n_exp >= 3)
        n_feat = d_ptr + 2 + self.n_exp + 2 + (1 if self._has_esc_agree else 0)
        self.mix = nn.Sequential(nn.Linear(n_feat, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_exp))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_b = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2]   # 7 canonical prefix orders (1,2,3,4,6,10,16)
            + [0.5, 0.5, 0.6]                       # 3 exact prefix orders (1,2,4)
            + [0.2, 0.0]                            # recency slope, semantic temp
            + [0.0] * self.n_exp                    # per-channel LM-prior gates
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_b, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        mix_b = ([2.2, 0.0, -0.8, -0.8, -1.8, -2.0])[: 1 + self.n_exp]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_b, dtype=torch.float32))

    def prepare(self, ids, h, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        hf = F.dropout(h.float(), p=0.15, training=self.training) if self.training else h.float()

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)

        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1 if T > 0 else torch.zeros(0, dtype=torch.long, device=dev)
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(hf)
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = F.normalize(self.valkey(hf) + prev_k, dim=-1).to(hf.dtype)

        c = self.canon[ids]
        c_hashes = _prefix_hashes(c, CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        return z, c_hashes, e_hashes, self.emissions[:, ids], seg_id, pos_in_seg

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state
        T = int(ids.numel())
        hq = h.index_select(0, pos).float()
        if self.training:
            hq = F.dropout(hq, p=0.15, training=True)
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        qp = F.normalize(self.query(hq), dim=-1)
        rec_i = self.n_canon + self.n_exact
        tmp_i = rec_i + 1
        lm_i0 = rec_i + 2

        s = (qp @ keys.float().t()) * (14.0 + 8.0 * f[:, tmp_i : tmp_i + 1].tanh())
        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = seg_id.index_select(0, pos)[:, None] == seg_id[None, :]
        valid_mask = (lag >= 0) & same_doc

        pos_seg_q = pos_in_seg.index_select(0, pos)[:, None]
        pos_seg_j = pos_in_seg[None, :]

        for i, (n, hx) in enumerate(zip(CANON_ORDERS, c_hashes)):
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, i : i + 1] * same

        for i, (n, hx) in enumerate(zip(EXACT_ORDERS, e_hashes)):
            c_idx = self.n_canon + i
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, c_idx : c_idx + 1] * same

        s = s - F.softplus(f[:, rec_i : rec_i + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []
        for i in range(self.n_exp):
            emit = emissions[i]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, lm_i0 + i : lm_i0 + i + 1]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm_emit).sum(1, keepdim=True)]
            elif i == 2 and self._has_esc_agree:
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids, enter, leave, eot):
    if enter is None or enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
