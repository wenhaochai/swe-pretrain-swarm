"""SessionPointer V2: 2-Head Semantic + 7-Gram Canonical Copy Head over all earlier tokens,
conditioned on the vocabulary LM, with chunked query evaluation (`pos_chunk=512`).

Upgraded from sr-45/scaled-pointer-stack:
- 2 semantic retrieval heads (2 x 64 = 128 dims) with per-emission query-conditioned head blending.
- 7 canonical n-gram lags (1, 2, 3, 4, 6, 8, 12) for longer file-path and identifier spans.
- Chunked query evaluation (`pos_chunk=512`) for bounded VRAM and fast L2-resident inference.
"""
import torch
from torch import nn
import torch.nn.functional as F

NGRAM_LAGS = (1, 2, 3, 4, 6, 8, 12)


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon).clone()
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
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip))


class SessionPointer(nn.Module):
    def __init__(self, d, canon, emissions, n_heads: int = 2, head_dim: int = 64):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        hd_tot = self.n_heads * self.head_dim
        self.register_buffer('canon', canon)
        self.register_buffer('emissions', emissions)
        self.key = nn.Linear(d, hd_tot, bias=False)
        self.valkey = nn.Linear(d, hd_tot, bias=False)
        self.query = nn.Linear(d, hd_tot, bias=False)
        # Controls layout (19 dims):
        # 0..6: 7 n-gram lag weights (1,2,3,4,6,8,12)
        # 7: recency decay rate
        # 8..9: unused/reserved bias margin -> kept clean:
        #   7: recency decay
        #   8..9: semantic temperature for head 0 and head 1
        #   10..12: lm conditioning gain for raw/esc/flip emissions
        #   13..15: head-0 vs head-1 blend logit for raw/esc/flip emissions
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 16))
        self.mix = nn.Sequential(nn.Linear(96 + 7, 48), nn.SiLU(), nn.Linear(48, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(self, ids, h):
        h = h.float()
        # Position j provides the jth token, and carries its preceding context state.
        z = self.valkey(h) + F.pad(self.key(h)[:-1], (0, 0, 1, 0))
        z = z.view(len(ids), self.n_heads, self.head_dim)
        z = F.normalize(z, dim=-1).to(h.dtype)
        c = self.canon[ids]
        hashes = []
        for n in NGRAM_LAGS:
            # All sequence fingerprints are prefix-only; wraparound is never read.
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:len(c)] + 1 if lag < len(c) else u * 1000003
            hashes.append(u)
        return z, hashes, self.emissions[:, ids]

    def _forward_chunk(self, ids, h, pos, lm, state, target=None, j=None, shifted_hashes=None):
        keys, hashes, emissions = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq).view(len(pos), self.n_heads, self.head_dim), dim=-1)
        kf = keys.float()
        # Per-head similarity scores [Q, T]
        s0 = (qp[:, 0] @ kf[:, 0].T) * (12.0 + 8.0 * f[:, 8:9].tanh())
        if self.n_heads >= 2:
            s1 = (qp[:, 1] @ kf[:, 1].T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        else:
            s1 = s0

        if j is None:
            j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        s_lex = -F.softplus(f[:, 7:8]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        for i, (n, hx) in enumerate(zip(NGRAM_LAGS, hashes)):
            sh = shifted_hashes[i] if shifted_hashes is not None else F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == sh[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s_lex = s_lex + f[:, i:i + 1] * same

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            if self.n_heads >= 2:
                hb = torch.sigmoid(f[:, 13 + i:14 + i])
                s_sem = hb * s0 + (1.0 - hb) * s1
            else:
                s_sem = s0
            sim = s_sem + s_lex + torch.sigmoid(f[:, 10 + i:11 + i]) * lm[:, emit]
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)
        gates = self.mix(torch.cat(features, 1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    def forward(self, ids, h, pos, lm, state, target=None, pos_chunk: int = 512):
        if target is not None or len(pos) <= pos_chunk:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        _, hashes, _ = state
        j = torch.arange(len(ids), device=ids.device)
        shifted_hashes = [F.pad(hx[:-1], (1, 0)) for hx in hashes]
        outs = []
        for lo in range(0, len(pos), pos_chunk):
            hi = min(lo + pos_chunk, len(pos))
            outs.append(
                self._forward_chunk(
                    ids, h, pos[lo:hi], lm[lo:hi], state,
                    target=None, j=j, shifted_hashes=shifted_hashes,
                )
            )
        return torch.cat(outs, dim=0)


def call_positions(ids, enter, leave, eot):
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
