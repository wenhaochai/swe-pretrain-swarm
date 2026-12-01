"""2-Head 7-Gram 4-Channel Transducer-Canonical Session Pointer (`sr-19/exp02`).

Builds on `sr-45/scaled-pointer-stack@c63d73f` and `sr-46` (`#9434f1c`; `Merity et al. 2017`;
`Grave et al. 2017`; `Khandelwal et al. 2020`; `Mohri et al. 2002`):
  1. 2 independent `64d` cosine-normalized semantic copy heads (`128d` total) with asymmetric
     query-adaptive inverse temperatures so Head 0 & Head 1 specialize in symbol vs structural context.
  2. 7 canonical n-gram hash match indicators `(1, 2, 3, 4, 6, 8, 12)` over lowercase/gutter-stripped LUT.
  3. 4 GPU emission channels (`raw`, `esc`, `flip`, `unesc_canon`) with zero Python loop.
  4. Strict `<eos>` document-boundary isolation (both key-bleed zeroing at doc starts and `-1e9` cross-doc mask).
"""
import torch
from torch import nn
import torch.nn.functional as F

NGRAM_ORDERS = (1, 2, 3, 4, 6, 8, 12)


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
        self.n_heads = 2
        self.head_dim = 64
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        self.key = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.valkey = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.query = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 10 + n_em))
        self.mix = nn.Sequential(nn.Linear(64 + 4 + n_em, 32), nn.SiLU(), nn.Linear(32, 1 + n_em))
        nn.init.zeros_(self.controls[-1].weight)
        ctrl_b = [2.0, 1.6, 1.2, 1.0, 1.0, 0.9, 0.8, 0.2, 0.15, -0.15] + [0.0] * n_em
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_b, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_b = [2.0, 0.0, -1.0, -2.0, -2.5][: 1 + n_em]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_b, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        hf = h.float()
        T = len(ids)
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        if self.eos_id >= 0 and T > 1:
            starts = torch.zeros(T, dtype=torch.long, device=ids.device)
            is_after_eos = ids[:-1] == self.eos_id
            starts[1:] = is_after_eos.long()
            doc_id = starts.cumsum(0)
            prev_k[1:] = prev_k[1:].masked_fill(is_after_eos[:, None], 0.0)
        else:
            doc_id = torch.zeros(T, dtype=torch.long, device=ids.device)
        z = (self.valkey(hf) + prev_k).view(T, self.n_heads, self.head_dim)
        c = self.canon[ids]
        hashes = []
        for n in NGRAM_ORDERS:
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:T] + 1 if lag < T else u * 1000003
            hashes.append(u)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, self.emissions[:, ids], doc_id

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, doc_id = state
        Q = len(pos)
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq).view(Q, self.n_heads, self.head_dim), dim=-1)
        kf = keys.float()
        s0 = (qp[:, 0] @ kf[:, 0].T) * (12.0 + 8.0 * f[:, 8:9].tanh())
        s1 = (qp[:, 1] @ kf[:, 1].T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        s = s0 + s1

        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]
        doc_start = torch.zeros_like(doc_id)
        if len(ids) > 1 and self.eos_id >= 0:
            is_st = torch.ones(len(ids), dtype=torch.bool, device=ids.device)
            is_st[1:] = ids[:-1] == self.eos_id
            doc_start = torch.where(is_st, j, 0).cummax(0).values
        j_doc_len = j - doc_start + 1
        p_doc_len = pos - doc_start[pos] + 1
        for i, (n, hx) in enumerate(zip(NGRAM_ORDERS, hashes)):
            same = (
                same_doc
                & (hx[pos, None] == F.pad(hx[:-1], (1, 0))[None, :])
                & (j_doc_len[None, :] > n)
                & (p_doc_len[:, None] >= n)
            )
            s = s + f[:, i : i + 1] * same
        s = s - F.softplus(f[:, 7:8]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        causal_mask = (lag < 0) | (~same_doc)
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(self.n_em):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(causal_mask, float("-inf"))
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


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1):
    if enter < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    is_end = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        is_end = is_end | (ids == leave)
    if eot >= 0:
        is_end = is_end | (ids == eot)
    if eos >= 0:
        is_end = is_end | (ids == eos)
    end = torch.where(is_end, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


@torch.no_grad()
def apply_pointer_inplace(
    head: SessionPointer,
    ids_1d: torch.Tensor,
    h_1d: torch.Tensor,
    logits_2d: torch.Tensor,
    pos: torch.Tensor,
    pos_chunk: int = 256,
) -> torch.Tensor:
    if len(pos) == 0:
        return logits_2d
    state = head.prepare(ids_1d, h_1d)
    for s in range(0, len(pos), pos_chunk):
        p = pos[s : s + pos_chunk]
        n = int(p.numel())
        if n == 0:
            continue
        p_pad = F.pad(p, (0, pos_chunk - n)) if n < pos_chunk else p
        lm_in = logits_2d.index_select(0, p_pad)
        m = head(ids_1d, h_1d, p_pad, lm_in, state)
        logits_2d[p] = m[:n].to(logits_2d.dtype)
    return logits_2d
