"""4-Channel Transducer-Canonical Sparse-Query Session Pointer (`sr-19/exp01`).

Upgrades `SessionPointer` (`sr-46` #9434f1c / `sr-45` `scaled-pointer-stack@336b80fc`):
  1. 4 GPU emission channels (`raw`, `esc`, `flip`, `unesc_canon`): adds JSON-unescaped / gutter-stripped
     canonical emission (`\\n -> \n`, `\\" -> "`, `\\t -> \t`, `cat -n` gutter -> raw) alongside exact,
     JSON-escaped, and leading-space-toggled emissions at <0.3ms/window GPU cost (zero Python loop).
  2. Strict `<eos>` document-boundary isolation (`doc_id[pos] == doc_id[j]`) + `-1e9` future masking so
     packed multi-doc training windows and `causal_check` `<eos>` perturbations have zero cross-doc leak.
"""
import torch
from torch import nn
import torch.nn.functional as F


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = torch.as_tensor(canon, dtype=torch.long).clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if b"\\" in b:
            u = (
                b.replace(b"\\n", b"\n")
                .replace(b"\\r", b"\r")
                .replace(b"\\t", b"\t")
                .replace(b'\\"', b'"')
                .replace(b"\\\\", b"\\")
            )
            unesc[i] = mr.get(u, int(unesc[i]))
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc))


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, eos_id: int = -1):
        super().__init__()
        n_em = int(emissions.shape[0])
        self.n_em = n_em
        self.eos_id = int(eos_id)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 10 + n_em))
        self.mix = nn.Sequential(nn.Linear(64 + 4 + n_em, 32), nn.SiLU(), nn.Linear(32, 1 + n_em))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_b = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0] + [0.0] * n_em
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_b, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_b = [2.0, 0.0, -1.0, -2.0, -2.5][: 1 + n_em]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_b, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        # Position j provides token `ids[j]` and carries its preceding hidden state `h[j-1]` + post state `h[j]`.
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        T = len(ids)
        if self.eos_id >= 0 and T > 1:
            starts = torch.zeros(T, dtype=torch.long, device=ids.device)
            starts[1:] = (ids[:-1] == self.eos_id).long()
            doc_id = starts.cumsum(0)
        else:
            doc_id = torch.zeros(T, dtype=torch.long, device=ids.device)
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], doc_id

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        doc_start = torch.zeros_like(doc_id)
        if len(ids) > 1 and self.eos_id >= 0:
            # First index of each document segment via cummax on start markers
            is_st = torch.ones(len(ids), dtype=torch.bool, device=ids.device)
            is_st[1:] = ids[:-1] == self.eos_id
            doc_start = torch.where(is_st, j, 0).cummax(0).values
        j_doc_len = j - doc_start + 1
        p_doc_len = pos - doc_start[pos] + 1
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            same = (
                same_doc
                & (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :])
                & (j_doc_len[None, :] > n)
                & (p_doc_len[:, None] >= n)
            )
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        causal_mask = (lag < 0) | (~same_doc)
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(self.n_em):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(causal_mask, -1e9)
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
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1):
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    is_end = (ids == leave) | (ids == eot)
    if eos >= 0:
        is_end = is_end | (ids == eos)
    end = torch.where(is_end, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
