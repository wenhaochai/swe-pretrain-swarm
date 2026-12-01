"""Sparse-query semantic + multi-order canonical hash copy head over all earlier session tokens.
Builds on `sr-45/scaled-pointer-stack@c63d73f` (`pointer.py`), extended with strict `<eos>` document isolation
and compatibility with `MoS-DOC + DualSurfacePtr` base log-probabilities.
"""
import torch
from torch import nn
import torch.nn.functional as F


def tables(tok, canon):
    V = int(getattr(tok, "vocab_size", len(canon)))
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
        for b, i in mr.items():
            if i >= V:
                continue
            src = pb[int(keys[i])]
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
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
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
        T = len(ids)
        hf = h.float()
        if eos_id is not None and int(eos_id) >= 0 and T > 1:
            is_new = F.pad(ids[:-1] == int(eos_id), (1, 0))
            doc_id = is_new.to(torch.long).cumsum(0)
            doc_start = torch.where(
                is_new, torch.arange(T, device=ids.device, dtype=torch.long), 0
            ).cummax(0).values
            k_all = self.key(hf)
            k_prev = torch.where((~is_new[1:]).unsqueeze(-1), k_all[:-1], torch.zeros_like(k_all[:-1]))
        else:
            doc_id = torch.zeros(T, device=ids.device, dtype=torch.long)
            doc_start = torch.zeros(T, device=ids.device, dtype=torch.long)
            k_all = self.key(hf)
            k_prev = k_all[:-1] if T > 1 else k_all[:0]
        z = self.valkey(hf) + (F.pad(k_prev, (0, 0, 1, 0)) if T > 1 else torch.zeros_like(k_all))
        c = self.canon[ids]
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], doc_id, doc_start

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id, doc_start = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        j = torch.arange(len(ids), device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        ds_q = doc_start[pos, None]
        ds_j = doc_start[None, :]
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            same = (
                (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :])
                & same_doc
                & ((j[None, :] - ds_j) >= n)
                & ((pos[:, None] - ds_q) >= n - 1)
            )
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        invalid = (lag < 0) | (~same_doc)
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(invalid, -1e9)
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


def call_positions(ids: torch.Tensor, enter, leave, eot, eos: int = -1):
    if enter is None or int(enter) < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave is not None and int(leave) >= 0:
        end_mask = end_mask | (ids == int(leave))
    if eot is not None and int(eot) >= 0:
        end_mask = end_mask | (ids == int(eot))
    if eos is not None and int(eos) >= 0:
        end_mask = end_mask | (ids == int(eos))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
