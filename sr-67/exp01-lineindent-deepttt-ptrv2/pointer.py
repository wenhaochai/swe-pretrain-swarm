"""SessionPointer v2: Multi-head 4-view (`raw`, `esc`, `unesc`, `flip`) strictly causal canonical copy pointer.

Upgrades over sr-45/scaled-pointer-stack's `SessionPointer`:
  1. 4 emission views: `raw`, `esc` (raw->JSON), `unesc` (JSON->raw for bash heredocs/python -c!), and `flip` (leading space toggle).
  2. 2-head semantic query/key (`2 x 64` dims) with per-head learned temperatures.
  3. 7 canonical suffix hash orders `(1, 2, 3, 4, 6, 10, 16)` leveraging `line_indent_32k`'s 100% raw-vs-JSON full-line homomorphism.
  4. 5-way learned mixture gate over `(LM, raw, esc, unesc, flip)`.
"""
import torch
from torch import nn
import torch.nn.functional as F

SUFFIX_ORDERS = (1, 2, 3, 4, 6, 10, 16)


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
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        if i >= V:
            continue
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        u = _unescape_json_bytes(b)
        if u != b:
            unesc[i] = mr.get(u, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, unesc, flip))


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)  # [4, V]
        self.n_heads = 2
        self.hdim = 64
        self.key = nn.Linear(d, self.n_heads * self.hdim, bias=False)
        self.valkey = nn.Linear(d, self.n_heads * self.hdim, bias=False)
        self.query = nn.Linear(d, self.n_heads * self.hdim, bias=False)
        # Controls: 7 suffix orders + 1 lag decay + 2 head temps + 4 LM-prior guidance weights = 14
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 14))
        # Mix features: 64 (u) + 2 (lm_top, lm_ent) + 4 (peaks) + 2 (raw peak*0.1, raw exp lm) = 72 -> 5 gates
        self.mix = nn.Sequential(nn.Linear(64 + 8, 32), nn.SiLU(), nn.Linear(32, 5))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -1.8, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        T = hf.shape[0]
        # Position j provides token ids[j] and carries its preceding context state h[j-1] + h[j] (strictly causal for j <= pos)
        z = (self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))).view(T, self.n_heads, self.hdim)
        z = F.normalize(z, dim=-1).to(hf.dtype)
        c = self.canon[ids]
        hashes = []
        for n in SUFFIX_ORDERS:
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000003
            hashes.append(u)
        return z, hashes, self.emissions[:, ids]

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, hashes, emissions = state  # keys: [T, 2, 64]
        T = len(ids)
        Q = len(pos)
        hq = h[pos].float()
        u = self.controls[0](hq)
        uh = F.silu(u)
        f = self.controls[-1](uh)

        qp = F.normalize(self.query(hq).view(Q, self.n_heads, self.hdim), dim=-1)
        t0 = 10.0 + 6.0 * f[:, 8:9].tanh()
        t1 = 10.0 + 6.0 * f[:, 9:10].tanh()
        s = (qp[:, 0] @ keys[:, 0].float().T) * t0 + (qp[:, 1] @ keys[:, 1].float().T) * t1

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx) in enumerate(zip(SUFFIX_ORDERS, hashes)):
            same = (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 7:8]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [uh, lm_top, lm_ent]
        experts = []
        for i in range(4):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(Q, -1), w)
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


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
