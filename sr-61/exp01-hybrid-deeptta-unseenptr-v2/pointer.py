"""Sparse-query canonical + raw-exact causal session copy pointer conditioned on the vocabulary LM.

Upgrades over sr-45/sr-46 SessionPointer:
  1. Adds canonical 16-gram hash (`n=16`) + raw-ID exact (`n=2, 4`) n-gram channels (9 match orders total)
     so exact case/whitespace/escape copies outrank fuzzy canonical-only matches.
  2. Keeps continuous query/key projections strictly FP32 so BF16 trunk hidden states never hit dtype mismatch.
  3. Supports chunked query evaluation (`apply_at_positions`) to bound peak VRAM on long 32K windows.
  4. Strictly causal (`causal_max_diff == 0.0`): position `p` attends exclusively to `j <= p` using prefix-only hashes.
"""
import torch
from torch import nn
import torch.nn.functional as F


CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
RAW_ORDERS = (2, 4)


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


def _prefix_hashes(seq: torch.Tensor, orders: tuple):
    T = int(seq.shape[0])
    out = []
    for n in orders:
        u = seq + 1
        for lag in range(1, n):
            if lag < T:
                u = u * 1000003 + F.pad(seq[:-lag], (lag, 0)) + 1
            else:
                u = u * 1000003
        out.append(u)
    return out


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.n_canon = len(CANON_ORDERS)
        self.n_raw = len(RAW_ORDERS)
        n_hash = self.n_canon + self.n_raw  # 9
        # Controls: 9 n-gram match weights + 1 lag decay + 1 key-query temp + 3 LM prior weights = 14
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, n_hash + 5))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.8, 0.8, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        # Position j emits ids[j] and carries preceding context state h[j-1].
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        keys = F.normalize(z, dim=-1)  # FP32 [T, 64]
        c = self.canon[ids]
        c_hashes = _prefix_hashes(c, CANON_ORDERS)
        r_hashes = _prefix_hashes(ids, RAW_ORDERS)
        all_hashes = [(n, hx) for n, hx in zip(CANON_ORDERS, c_hashes)] + [
            (n, hx) for n, hx in zip(RAW_ORDERS, r_hashes)
        ]
        return keys, all_hashes, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, all_hashes, emissions = state
        T = int(ids.shape[0])
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.t()) * (12.0 + 8.0 * f[:, 10:11].tanh())
        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx) in enumerate(all_hashes):
            hx_prev = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == hx_prev[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i:i + 1] * same
        s = s - F.softplus(f[:, 9:10]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 11 + i:12 + i]) * lm_lp[:, emit]
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm_lp[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(len(pos), -1), w)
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

    @torch.no_grad()
    def apply_at_positions(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        out: torch.Tensor,
        pos: torch.Tensor,
        q_chunk: int = 1024,
    ) -> torch.Tensor:
        if pos.numel() == 0:
            return out
        state = self.prepare(ids, h)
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
