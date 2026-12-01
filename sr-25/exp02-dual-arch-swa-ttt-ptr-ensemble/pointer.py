"""Dual-Backbone Edit-Shadow + Bidirectional-Escape SessionPointer (`sr-25/exp02`).

Strictly causal sparse-query copy head over all earlier session tokens (`j <= pos`), conditioned on
the (TTA-adapted, ensembled) neural vocabulary log-probabilities (`Wolpert 1992 Stacked Generalization`).
Upgrades over `sr-45` / `exp01`:
  1. 4 Bidirectional Surface Emission Tables (`raw`, `esc`, `unesc`, `flip`) via exact RFC-8259 regex unescaping.
  2. 6 Contiguous Canonical Prefix Hashes (`n in (1, 2, 3, 4, 6, 10)`) PLUS 3 Strictly-Causal Gapped Edit-Shadow
     2-Gram Alignments (`sub`, `ins`, `del`; Navarro 2001) that keep the pointer locked across single-token
     edits inside `str_replace new_str` and `cat << EOF` scripts.
  3. Supports concatenated multi-backbone hidden states `h_cat = [h_A || h_B]` (`d_in = 2048 -> proj_dim = 96`).
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

_UNESC_MAP = {
    b"\\": b"\\",
    b'"': b'"',
    b"n": b"\n",
    b"r": b"\r",
    b"t": b"\t",
}
_UNESC_RE = re.compile(rb'\\([\\"nrt])')


def _rfc8259_unescape(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    return _UNESC_RE.sub(lambda m: _UNESC_MAP[m.group(1)], b)


def tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon[:V], dtype=torch.long).clone()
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
        u_b = _rfc8259_unescape(b)
        if u_b != b and u_b in mr:
            unesc[i] = mr[u_b]
        else:
            u_s = _rfc8259_unescape(src)
            if u_s != src and u_s in mr:
                unesc[i] = mr[u_s]
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, unesc, flip), dim=0)


class SessionPointer(nn.Module):
    def __init__(self, d_in: int, canon: torch.Tensor, emissions: torch.Tensor, proj_dim: int = 96):
        super().__init__()
        self.d_in = int(d_in)
        self.proj_dim = int(proj_dim)
        self.n_emit = int(emissions.shape[0])
        assert self.n_emit == 4, f"Expected 4 emission surfaces, got {self.n_emit}"
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(self.d_in, self.proj_dim, bias=False)
        self.valkey = nn.Linear(self.d_in, self.proj_dim, bias=False)
        self.query = nn.Linear(self.d_in, self.proj_dim, bias=False)
        self.controls = nn.Sequential(nn.Linear(self.d_in, 64), nn.SiLU(), nn.Linear(64, 15))
        self.mix = nn.Sequential(nn.Linear(64 + 8, 32), nn.SiLU(), nn.Linear(32, 1 + self.n_emit))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([
                2.0, 1.5, 1.0, 1.0, 1.0, 1.0,   # 6 contiguous canonical n-gram matches
                0.35, 0.20, 0.20,                # 3 gapped edit-shadow 2-gram matches (sub, ins, del)
                0.20,                            # log-recency decay
                0.00,                            # cosine dot temperature
                0.0, 0.0, 0.0, 0.0,              # 4 emission LM-coupling gates
            ])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -1.6, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        L = len(c)
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                if lag < L:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:L] + 1
                else:
                    u = u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1), hashes, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, 10:11].tanh())

        L = len(ids)
        j = torch.arange(L, device=ids.device)
        lag = pos[:, None] - j[None, :]

        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            hx_p1 = F.pad(hx[:-1], (1, 0)) if L >= 1 else hx
            same = (hx[pos, None] == hx_p1[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same

        # Strictly-causal 1-edit gapped 2-gram alignments (`sub`, `ins`, `del`): only reads indices <= pos and < j <= pos
        hx2 = hashes[1]
        if L >= 3:
            hx2_p1 = F.pad(hx2[:-1], (1, 0))
            hx2_p2 = F.pad(hx2[:-2], (2, 0))
            same_sub = (hx2_p1[pos, None] == hx2_p2[None, :]) & (j >= 3) & (pos[:, None] >= 2)
            same_ins = (hx2_p1[pos, None] == hx2_p1[None, :]) & (j >= 2) & (pos[:, None] >= 2)
            same_del = (hx2[pos, None] == hx2_p2[None, :]) & (j >= 3) & (pos[:, None] >= 1)
            s = s + f[:, 6:7] * same_sub + f[:, 7:8] * same_ins + f[:, 8:9] * same_del

        s = s - F.softplus(f[:, 9:10]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(self.n_emit):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 11 + i : 12 + i]) * lm_lp[:, emit]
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
        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter is None or enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave) if (leave is not None and leave >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == eot)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()
