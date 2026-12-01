"""Upgraded 5-view sparse-query SessionPointerV2 over earlier tokens, conditioned on the vocabulary LM.

Builds on sr-46/sr-52 SessionPointer and sr-63/exp01-swiglu-ttt-ptrv2 SessionPointerV2:
1. 6 contiguous suffix hashes (1, 2, 3, 4, 6, 10) + 2 1-skip gapped post-edit hashes (g2, g3)
   with exact per-segment position bounds (`seg_pos`) so packed multi-doc sequences never leak across `<eos>`.
2. 5 emission views: raw, esc (JSON-escaped), flip (leading-space toggle),
   unesc (JSON-unescaped), and double_esc (nested JSON/bash escaping).
3. d_k=96 semantic keys, dual recency (log1p(lag) + sqrt(lag)), strict `<eos>` segment isolation,
   and chunked query evaluation for low peak VRAM.
"""
import torch
from torch import nn
import torch.nn.functional as F


def _json_unescape_bytes(b: bytes) -> bytes:
    """Single-pass left-to-right JSON string unescape on raw UTF-8 bytes."""
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:  # '\\'
            nxt = b[i + 1]
            if nxt == 110:      # 'n'
                out.append(10)
                i += 2
                continue
            elif nxt == 116:    # 't'
                out.append(9)
                i += 2
                continue
            elif nxt == 114:    # 'r'
                out.append(13)
                i += 2
                continue
            elif nxt == 34:     # '"'
                out.append(34)
                i += 2
                continue
            elif nxt == 92:     # '\\'
                out.append(92)
                i += 2
                continue
        out.append(ch)
        i += 1
    return bytes(out)


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    double_esc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        if i >= V:
            continue
        # When reproducing a viewed file inside JSON, line-number gutters disappear.
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        e2 = e.replace(b"\\", b"\\\\").replace(b'"', b'\\"')
        double_esc[i] = mr.get(e2, int(esc[i]))
        u = _json_unescape_bytes(src)
        unesc[i] = mr.get(u, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc, double_esc))


class SessionPointer(nn.Module):
    N_VIEWS = 5
    CONTIG_NS = (1, 2, 3, 4, 6, 10)

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, key_dim: int = 96):
        super().__init__()
        self.key_dim = int(key_dim)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(d, self.key_dim, bias=False)
        self.valkey = nn.Linear(d, self.key_dim, bias=False)
        self.query = nn.Linear(d, self.key_dim, bias=False)
        # 6 contig hashes + 2 gapped hashes + 2 recency (log, sqrt) + 1 temp + 5 view LM-prior gates = 16
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 16))
        # features: 96 (silu(u)) + 2 (lm_top, lm_ent) + 5 (peak-lse per view) + 2 (v0 peak, v0 exp_lm) = 105
        self.mix = nn.Sequential(nn.Linear(96 + 9, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_VIEWS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([
                2.0, 1.5, 1.0, 1.0, 1.0, 1.0,   # contiguous n=(1,2,3,4,6,10)
                0.4, 0.6,                        # 1-skip gapped g2, g3
                0.2, -2.0,                       # log-lag, sqrt-lag (softplus)
                0.0,                             # semantic temperature
                0.0, 0.0, 0.0, 0.0, 0.0,         # 5 view LM-prior gates
            ])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0, -2.0, -2.5]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        T = len(ids)
        h_f = h.float()
        idx_t = torch.arange(T, device=ids.device, dtype=torch.long)
        if eos_id >= 0 and T > 1:
            is_start = torch.zeros(T, dtype=torch.bool, device=ids.device)
            is_start[1:] = ids[:-1] == int(eos_id)
            seg_id = torch.cumsum(is_start.to(torch.long), dim=0)
            seg_start = torch.where(is_start, idx_t, 0).cummax(0).values
            seg_pos = idx_t - seg_start
            dk = (~is_start).to(h_f.dtype).unsqueeze(-1)
        else:
            seg_id = torch.zeros(T, dtype=torch.long, device=ids.device)
            seg_pos = idx_t
            dk = None

        k_prev = (
            F.pad(self.key(h_f)[:-1], (0, 0, 1, 0))
            if T > 1
            else torch.zeros((T, self.key_dim), device=ids.device, dtype=h_f.dtype)
        )
        if dk is not None:
            k_prev = k_prev * dk
        z = self.valkey(h_f) + k_prev
        keys = F.normalize(z, dim=-1)

        c = self.canon[ids]
        hashes = []
        for n in self.CONTIG_NS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            hashes.append(u)

        # 1-skip gapped post-edit hashes:
        # g2[t] hashes (c[t-1], c[t-2]); comparing g2[pos] == g2[j-1] matches (c[pos-1..pos-2]) with (c[j-2..j-3])
        c1 = F.pad(c[:-1], (1, 0)) if T > 1 else torch.zeros_like(c)
        c2 = F.pad(c[:-2], (2, 0)) if T > 2 else torch.zeros_like(c)
        c3 = F.pad(c[:-3], (3, 0)) if T > 3 else torch.zeros_like(c)
        g2 = (c1 + 1) * 1000003 + (c2 + 1)
        g3 = g2 * 1000003 + (c3 + 1)
        hashes.append(g2)
        hashes.append(g3)

        hashes_prev = [F.pad(hx[:-1], (1, 0)) if T > 1 else torch.zeros_like(hx) for hx in hashes]
        return keys, hashes, hashes_prev, self.emissions[:, ids], seg_id, seg_pos

    def _forward_chunk(self, ids, h, pos, lm, state, target=None):
        keys, hashes, hashes_prev, emissions, seg_id, seg_pos = state
        T = len(ids)
        Q = len(pos)
        hq = h[pos].float()
        u_pre = self.controls[0](hq)
        u_act = F.silu(u_pre)
        f = self.controls[-1](u_act)

        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, 10:11].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_seg = seg_id[pos, None] == seg_id[None, :]
        sp_q = seg_pos[pos, None]
        sp_k = seg_pos[None, :]

        # Contiguous hashes (0..5) bounded within segment
        for i, n in enumerate(self.CONTIG_NS):
            hx = hashes[i]
            hxp = hashes_prev[i]
            same = (hx[pos, None] == hxp[None, :]) & (sp_k >= n) & (sp_q >= n - 1)
            s = s + f[:, i:i + 1] * same

        # 1-skip gapped hashes g2 (idx 6, min_j=3, min_p=2) and g3 (idx 7, min_j=4, min_p=3)
        for g_off, (min_j, min_p) in enumerate(((3, 2), (4, 3))):
            idx = 6 + g_off
            hx = hashes[idx]
            hxp = hashes_prev[idx]
            same_g = (hx[pos, None] == hxp[None, :]) & (sp_k >= min_j) & (sp_q >= min_p)
            s = s + f[:, idx:idx + 1] * same_g

        lag_pos = lag.clamp_min(0).float()
        s = s - F.softplus(f[:, 8:9]) * 0.4 * torch.log1p(lag_pos)
        s = s - F.softplus(f[:, 9:10]) * (1.0 / 181.0) * torch.sqrt(lag_pos)

        invalid = (lag < 0) | (~same_seg)
        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for i in range(self.N_VIEWS):
            emit = emissions[i]
            lm_e = lm_lp[:, emit]
            sim = s + torch.sigmoid(f[:, 11 + i:12 + i]) * lm_e
            sim = sim.masked_fill(invalid, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_e).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    def forward(self, ids, h, pos, lm, state, target=None, q_chunk: int = 512):
        Q = len(pos)
        if Q == 0:
            if target is None:
                return lm.float()
            z = torch.zeros(0, device=ids.device, dtype=torch.float32)
            return z, z
        if target is not None or Q <= q_chunk:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        outs = []
        for a in range(0, Q, q_chunk):
            b = min(a + q_chunk, Q)
            outs.append(self._forward_chunk(ids, h, pos[a:b], lm[a:b], state, target=None))
        return torch.cat(outs, dim=0)


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1):
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave) | (ids == eot)
    if eos >= 0:
        end_mask = end_mask | (ids == eos)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
