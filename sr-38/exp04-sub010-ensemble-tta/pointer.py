"""A 5-view, 10-order (7 canonical + 3 exact-case) `<eos>`-isolated sparse-query causal copy head
conditioned on the vocabulary LM (or probability-space LM ensemble). Supports both single-model
(`d=D`) and multi-model concatenated hidden states (`d=sum(D_k)`), with RMSNorm + training dropout
on `h` to eliminate multi-model scale drift and prevent `ptr_fit` projection overfitting.
"""
import torch
from torch import nn
import torch.nn.functional as F


CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)
N_VIEWS = 5  # raw, json-esc, space-flip, json-unesc, indent-shift


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    indent = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        # When reproducing a viewed file inside JSON, line-number gutters disappear.
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b'\\', b'\\\\')
            .replace(b'"', b'\\"')
            .replace(b'\n', b'\\n')
            .replace(b'\r', b'\\r')
            .replace(b'\t', b'\\t')
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b' ') else b' ' + b, i)
        # Inverse JSON unescape (copying from earlier JSON tool_call into bash/heredoc/code)
        u = (
            src.replace(b'\\n', b'\n')
            .replace(b'\\r', b'\r')
            .replace(b'\\t', b'\t')
            .replace(b'\\"', b'"')
            .replace(b'\\\\', b'\\')
        )
        unesc[i] = mr.get(u, i)
        # 4-space indentation toggle (copying code across block nesting levels)
        if b.startswith(b'    ') and len(b) > 4:
            ind_b = b[4:]
        elif b.startswith(b'\n    ') and len(b) > 5:
            ind_b = b'\n' + b[5:]
        elif b.startswith(b'\n') and len(b) > 1 and not b.startswith(b'\n    '):
            ind_b = b'\n    ' + b[1:]
        else:
            ind_b = b'    ' + b
        indent[i] = mr.get(ind_b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc, indent))


def _prefix_hashes(seq_ids: torch.Tensor, orders, pos_in_seg: torch.Tensor):
    """Strictly causal intra-segment rolling polynomial hashes (`0` wraparound, `0` cross-doc bleed)."""
    L = int(seq_ids.numel())
    c = seq_ids.to(torch.int64)
    out = []
    for n in orders:
        u = c + 1
        for lag in range(1, n):
            if lag < L:
                prev = F.pad(c[:-lag], (lag, 0))
                same_seg = pos_in_seg >= lag
                u = u * 1000003 + torch.where(same_seg, prev + 1, torch.zeros_like(u))
            else:
                u = u * 1000003
        out.append(u)
    return out


class SessionPointer(nn.Module):
    def __init__(self, d, canon, emissions, h_drop: float = 0.15):
        super().__init__()
        self.d = int(d)
        self.h_drop = float(h_drop)
        n_views = int(emissions.shape[0])
        n_ng = len(CANON_ORDERS) + len(EXACT_ORDERS)
        self.n_views = n_views
        self.register_buffer('canon', canon.to(torch.long))
        self.register_buffer('emissions', emissions.to(torch.long))
        self.key = nn.Linear(self.d, 64, bias=False)
        self.valkey = nn.Linear(self.d, 64, bias=False)
        self.query = nn.Linear(self.d, 64, bias=False)
        # Controls: 7 canon + 3 exact ngram boosts + 2 (recency, temp) + n_views LM-prior couplings
        n_ctrl = n_ng + 2 + n_views
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        # Mix features: 64(u) + 2(lm_top, lm_ent) + n_views(peak-lse) + 2(peak0, w*lm0)
        self.mix = nn.Sequential(nn.Linear(64 + 4 + n_views, 40), nn.SiLU(), nn.Linear(40, 1 + n_views))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2]   # 7 canonical prefix orders
            + [0.5, 0.5, 0.6]                      # 3 exact-case prefix orders
            + [0.2, 0.0]                           # recency slope, semantic cosine temp
            + [0.0] * n_views                      # per-view LM-prior coupling
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias[:n_ctrl], dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_bias = [2.2, 0.0, -0.8, -1.6, -2.0, -2.2]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_bias[: 1 + n_views], dtype=torch.float32))

    def _norm_h(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        if self.d > 1024 and self.d % 1024 == 0:
            chunks = hf.split(1024, dim=-1)
            hf = torch.cat([F.rms_norm(c, (1024,), eps=1e-5) for c in chunks], dim=-1)
        else:
            hf = F.rms_norm(hf, (self.d,), eps=1e-5)
        if self.training and self.h_drop > 0.0:
            hf = F.dropout(hf, p=self.h_drop, training=True)
        return hf

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        hn = self._norm_h(h)

        doc_start = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 0:
            doc_start[0] = True
        if T > 1 and eos_id >= 0:
            doc_start[1:] = ids[:-1] == int(eos_id)
        seg_id = torch.cumsum(doc_start.to(torch.long), dim=0) - 1
        pos_starts = torch.nonzero(doc_start).reshape(-1)
        pos_in_seg = torch.arange(T, dtype=torch.long, device=dev) - pos_starts[seg_id] if T > 0 else seg_id

        prev_k = F.pad(self.key(hn)[:-1], (0, 0, 1, 0)) if T > 0 else self.key(hn)
        if T > 0:
            prev_k = torch.where(doc_start[:, None], torch.zeros_like(prev_k), prev_k)
        z = F.normalize(self.valkey(hn) + prev_k, dim=-1)

        c_hashes = _prefix_hashes(self.canon[ids], CANON_ORDERS, pos_in_seg)
        e_hashes = _prefix_hashes(ids, EXACT_ORDERS, pos_in_seg)
        return z, hn, c_hashes, e_hashes, self.emissions[:, ids], seg_id, pos_in_seg

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, hn, c_hashes, e_hashes, emissions, seg_id, pos_in_seg = state
        T = int(ids.numel())
        n_c = len(CANON_ORDERS)
        n_ng = n_c + len(EXACT_ORDERS)
        hq = hn.index_select(0, pos)
        u = F.silu(self.controls[0](hq))
        f = self.controls[-1](u)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, n_ng + 1 : n_ng + 2].tanh())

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
            prev_hx = F.pad(hx[:-1], (1, 0)) if T > 0 else hx
            same = (hx.index_select(0, pos)[:, None] == prev_hx[None, :]) & (pos_seg_j >= n) & (pos_seg_q >= n - 1) & same_doc
            s = s + f[:, n_c + i : n_c + i + 1] * same

        s = s - F.softplus(f[:, n_ng : n_ng + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []
        lm_off = n_ng + 2
        for i in range(self.n_views):
            emit = emissions[i]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, lm_off + i : lm_off + i + 1]) * lm_emit
            sim = sim.masked_fill(~valid_mask, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm_emit).sum(1, keepdim=True)]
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
    idx = torch.arange(1, len(ids) + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = ids == int(leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
