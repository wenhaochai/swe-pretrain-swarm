"""5-view (`raw, unesc, esc1, esc2, flip`) order-32 sparse-query session pointer conditioned on LM logits."""
import torch
from torch import nn
import torch.nn.functional as F

ORDERS = (1, 2, 3, 4, 6, 10, 16, 32)
N_VIEWS = 5

_P1 = 1000003
_P2 = (_P1 * _P1) & ((1 << 63) - 1)
_P4 = (_P2 * _P2) & ((1 << 63) - 1)
_P6 = (_P4 * _P2) & ((1 << 63) - 1)
_P16 = (_P4 * _P4) & ((1 << 63) - 1)
_P16 = (_P16 * _P16) & ((1 << 63) - 1)


def _escape_once(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def tables(tok, canon):
    """Build prefix canonical hash LUT `keys[V]` and 5-view emission table `emissions[5, V]`:
      0: `raw`   — verbatim token id
      1: `unesc` — canonical raw unescaped token (`cat -n` gutter / `\\n` / `\\\\n` -> `\n`, `\"` / `\\\"` -> `"`)
      2: `esc1`  — RFC-8259 single-escaped JSON string token (`str_replace` / `create` fields)
      3: `esc2`  — double-escaped `bash python -c "..."` JSON command token (`\\\\n`, `\\\"`)
      4: `flip`  — leading-space toggle at edit boundaries
    """
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    unesc = torch.as_tensor(canon, dtype=torch.long).clone()
    esc1 = raw.clone()
    esc2 = raw.clone()
    flip = raw.clone()
    keys = unesc.clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
        c_id = int(unesc[i])
        src = tok.pb[c_id]
        e1 = _escape_once(src)
        e2 = _escape_once(e1)
        id_e1 = mr.get(e1, i)
        esc1[i] = id_e1
        esc2[i] = mr.get(e2, id_e1)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), c_id)
    return keys, torch.stack((raw, unesc, esc1, esc2, flip))


def _shift_prefix(h: torch.Tensor, k: int) -> torch.Tensor:
    if k >= h.numel():
        return torch.zeros_like(h)
    return F.pad(h[:-k], (k, 0))


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor):
        super().__init__()
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        d_qk = 96
        self.key = nn.Linear(d, d_qk, bias=False)
        self.valkey = nn.Linear(d, d_qk, bias=False)
        self.query = nn.Linear(d, d_qk, bias=False)
        # 8 order weights + 1 recency + 1 temp + 5 view prior gates = 15 controls
        self.controls = nn.Sequential(nn.Linear(d, d_qk), nn.SiLU(), nn.Linear(d_qk, 15))
        # d_qk + (lm_top, lm_ent, raw_peak) + 5 * (margin, lm_agree) = 96 + 3 + 10 = 109 -> 6 mixture gates
        self.mix = nn.Sequential(nn.Linear(d_qk + 3 + 2 * N_VIEWS, 48), nn.SiLU(), nn.Linear(48, 1 + N_VIEWS))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 1.2, 1.5, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.2, -0.8, -1.6, -2.0]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        h_f = h.float()
        # Position j provides token ids[j] and carries preceding context state h[j-1].
        z = self.valkey(h_f) + F.pad(self.key(h_f)[:-1], (0, 0, 1, 0))
        c = self.canon[ids]
        # O(log N) strictly prefix-only doubling hashes for orders (1, 2, 3, 4, 6, 10, 16, 32):
        h1 = c + 1
        h2 = h1 * _P1 + _shift_prefix(h1, 1)
        h3 = h2 * _P1 + _shift_prefix(h1, 2)
        h4 = h2 * _P2 + _shift_prefix(h2, 2)
        h6 = h4 * _P2 + _shift_prefix(h2, 4)
        h10 = h6 * _P4 + _shift_prefix(h4, 6)
        h16 = h10 * _P6 + _shift_prefix(h6, 10)
        h32 = h16 * _P16 + _shift_prefix(h16, 16)
        hashes = (h1, h2, h3, h4, h6, h10, h16, h32)
        return F.normalize(z, dim=-1), hashes, self.emissions[:, ids]

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (n, hx) in enumerate(zip(ORDERS, hashes)):
            same = (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 8:9]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        n_views = emissions.shape[0]
        for i in range(n_views):
            emit = emissions[i]
            lm_emit = lm[:, emit]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm_emit
            sim = sim.masked_fill(lag < 0, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            if i == 0:
                features.append(peak * 0.1)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            features.append((w * lm_emit).sum(1, keepdim=True))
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


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
