"""Sparse-query semantic + multi-order canonical suffix copy head conditioned on the vocabulary LM.

Adapted from sr-46/canonical-pointer & sr-45/scaled-pointer-stack (Merity et al. 2016; Gu et al. 2016)
with exact float('-inf') causal masking and multi-document `<eos>` isolation.
"""
import torch
from torch import nn
import torch.nn.functional as F


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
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
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip))


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 13))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        hf = h.float()
        # z[j] depends only on h[j] and h[j-1] (strictly causal for j <= pos)
        dp = torch.ones(len(ids), dtype=hf.dtype, device=hf.device)
        if eos_id >= 0 and len(ids) > 1:
            dp = F.pad((ids[:-1] != eos_id).to(hf.dtype), (1, 0), value=0.0)
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * dp[:, None]
        z = self.valkey(hf) + prev_k
        c = self.canon[ids]
        doc_id = (
            F.pad((ids[:-1] == eos_id).to(torch.int32), (1, 0), value=0).cumsum(0)
            if (eos_id >= 0 and len(ids) > 1)
            else torch.zeros(len(ids), dtype=torch.int32, device=ids.device)
        )
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:len(c)] + 1 if lag < len(c) else u * 1000003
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
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            same_span = doc_id[pos, None] == F.pad(doc_id[:-max(1, n)], (max(1, n), 0))[:len(ids)][None, :]
            same = (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :]) & (j >= n) & (pos[:, None] >= n - 1) & same_span
            s = s + f[:, i:i + 1] * same
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        invalid = (lag < 0) | (~same_doc)
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i:11 + i]) * lm[:, emit]
            sim = sim.masked_fill(invalid, float("-inf"))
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


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int):
    if enter is None or leave is None or enter < 0 or leave < 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_m = (ids == leave) | (ids == eot if eot >= 0 else False)
    end = torch.where(end_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
