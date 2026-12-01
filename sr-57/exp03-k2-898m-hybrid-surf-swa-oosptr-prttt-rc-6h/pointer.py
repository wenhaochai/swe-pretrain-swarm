"""Role-Aware Multi-Head SessionPointerV2 over all earlier tokens, conditioned on LM log-probs.

Builds on sr-45/scaled-pointer-stack@336b80fc (Merity et al. 2016; Grave et al. 2016; Li et al. 2017;
Santosh et al. 2025 CoCoLex; Gumaan 2026 Feedback That Backfires) with:
  - 2-head x 64-dim semantic+lexical key/valkey/query projections (128-dim total)
  - Dual suffix hashes: exact raw-ID n-grams (1,2,3,4,6,10,16) + canonicalized n-grams (1,2,3,4,6,10)
  - 5-way strictly-causal donor-role biases (sys/other, user, tool_response, think, assistant/tool_call)
  - 4 token emissions (raw, esc, flip, unesc) mixed via 5-way query-and-confidence gate
"""
import torch
from torch import nn
import torch.nn.functional as F

RAW_NGRAMS = (1, 2, 3, 4, 6, 10, 16)
CANON_NGRAMS = (1, 2, 3, 4, 6, 10)
N_HASHES = len(RAW_NGRAMS) + len(CANON_NGRAMS)  # 13
N_ROLES = 5
N_EMITS = 4


def _unescape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b'\\n', b'\n')
        .replace(b'\\r', b'\r')
        .replace(b'\\t', b'\t')
        .replace(b'\\"', b'"')
        .replace(b'\\\\', b'\\')
    )


def tables(tok, canon):
    """Precompute canonical key map and 4 emission tables (raw, esc, flip, unesc)."""
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    unesc = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    for b, i in mr.items():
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
        u = _unescape_bytes(b)
        unesc[i] = mr.get(u, i)
        st = src.strip()
        if st:
            keys[i] = mr.get(st.lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc))


def _prefix_hashes(seq: torch.Tensor, ngrams):
    """Strictly prefix-only rolling hashes; hx[p] depends ONLY on seq[max(0,p-n+1)..p]."""
    T = len(seq)
    out = []
    for n in ngrams:
        u = seq + 1
        for lag in range(1, n):
            if lag < T:
                u = u * 1000003 + F.pad(seq[:-lag], (lag, 0)) + 1
            else:
                u = u * 1000003
        out.append(u)
    return out


class SessionPointerV2(nn.Module):
    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, heads: int = 2, hdim: int = 64):
        super().__init__()
        self.heads = int(heads)
        self.hdim = int(hdim)
        proj_d = self.heads * self.hdim
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [4, V]
        self.key = nn.Linear(d, proj_d, bias=False)
        self.valkey = nn.Linear(d, proj_d, bias=False)
        self.query = nn.Linear(d, proj_d, bias=False)
        # Controls:
        #   0..12  : 13 suffix hash weights (7 raw + 6 canon)
        #   13     : log-lag decay (softplus)
        #   14..15 : 2 semantic head temperatures
        #   16..19 : 4 LM-product-of-experts weights (sigmoid) for 4 emissions
        #   20..24 : 5 donor-role biases (sys/other, user, tool_resp, think, asst/tool_call)
        n_ctrl = N_HASHES + 1 + self.heads + N_EMITS + N_ROLES  # 25
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, n_ctrl))
        # Mix features: 96 (ctrl hidden) + 2 (lm_top, lm_ent) + 4 (per-emit sharp) + 2 (peak0, lm_align0) = 104
        self.mix = nn.Sequential(nn.Linear(96 + 2 + N_EMITS + 2, 48), nn.SiLU(), nn.Linear(48, 1 + N_EMITS))

        nn.init.zeros_(self.controls[-1].weight)
        init_ctrl = (
            [2.0, 1.5, 1.2, 1.0, 1.0, 1.0, 1.0]  # 7 raw n-grams
            + [1.5, 1.2, 1.0, 1.0, 1.0, 1.0]     # 6 canon n-grams
            + [0.2]                               # log-lag decay
            + [0.0] * self.heads                  # head temps
            + [0.0] * N_EMITS                     # LM PoE gates
            + [-0.2, 0.1, 0.25, 0.05, -0.1]       # donor-role prior (favor tool_resp/user, mild penalty sys/tc)
        )
        self.controls[-1].bias.data.copy_(torch.tensor(init_ctrl, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -1.8, -2.2], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, donor_roles: torch.Tensor = None):
        """Precompute per-session donor keys, prefix hashes, emissions, and donor roles (all strictly causal)."""
        h_f = h.float()
        # Position j emits ids[j] and carries context h[j-1] + token state h[j]
        z = self.valkey(h_f) + F.pad(self.key(h_f)[:-1], (0, 0, 1, 0))
        z = z.view(len(ids), self.heads, self.hdim)
        z = F.normalize(z, dim=-1)
        c = self.canon[ids]
        hashes_raw = _prefix_hashes(ids, RAW_NGRAMS)
        hashes_can = _prefix_hashes(c, CANON_NGRAMS)
        if donor_roles is None:
            donor_roles = torch.zeros(len(ids), dtype=torch.long, device=ids.device)
        else:
            donor_roles = donor_roles.to(device=ids.device, dtype=torch.long).clamp(0, N_ROLES - 1)
        return z, hashes_raw + hashes_can, self.emissions[:, ids], donor_roles

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, donor_roles = state
        T = len(ids)
        Q = len(pos)
        hq = h[pos].float()
        u = F.silu(self.controls[0](hq))
        f = self.controls[-1](u)

        qp = F.normalize(self.query(hq).view(Q, self.heads, self.hdim), dim=-1)
        off_t = N_HASHES + 1
        s = None
        for hd_i in range(self.heads):
            temp = 10.0 + 8.0 * f[:, off_t + hd_i : off_t + hd_i + 1].tanh()
            sh = (qp[:, hd_i, :] @ keys[:, hd_i, :].T) * temp
            s = sh if s is None else (s + sh)

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        all_ns = RAW_NGRAMS + CANON_NGRAMS
        for i, (n, hx) in enumerate(zip(all_ns, hashes)):
            # Strictly causal: hx[pos] uses <= pos; hx_prev[j] uses <= j-1; j <= pos masked below
            hx_prev = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == hx_prev[None, :]) & (j >= n) & (pos[:, None] >= n - 1)
            s = s + f[:, i : i + 1] * same

        # Log-lag recency decay
        s = s - F.softplus(f[:, N_HASHES : N_HASHES + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        # Strictly-causal donor-role bias [Q, 5] -> [Q, T]
        off_r = N_HASHES + 1 + self.heads + N_EMITS
        role_w = f[:, off_r : off_r + N_ROLES]
        s = s + role_w[:, donor_roles]

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_lp.exp() * lm_lp).sum(1, keepdim=True)
        features = [u, lm_top, lm_ent]
        experts = []
        off_e = N_HASHES + 1 + self.heads
        neg_inf = -1e5
        causal_mask = lag < 0

        for i in range(N_EMITS):
            emit = emissions[i]
            poe_g = torch.sigmoid(f[:, off_e + i : off_e + i + 1])
            sim = s + poe_g * lm_lp[:, emit]
            sim = sim.masked_fill(causal_mask, neg_inf)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            lse = sim.logsumexp(1, keepdim=True)
            features.append(peak - lse)
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_lp[:, emit]).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(
                lm_lp + gates[:, :1].clamp_min(1e-15).log(),
                c_prob.clamp_min(1e-38).log(),
            )
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    """Strictly causal positions currently inside `<tool_call>...</tool_call>` (each depends only on ids[:t+1])."""
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end = torch.where((ids == leave) | (ids == eot), idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
