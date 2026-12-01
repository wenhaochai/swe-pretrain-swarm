"""Causal document-isolated neural-lexical pointer head over session history with raw/escaped/space-flipped emissions."""
import torch
from torch import nn
import torch.nn.functional as F


def _rfc8259_escape(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    mr = tok.mergeable_ranks
    specials = set(tok.special_tokens.values())
    for b, i in mr.items():
        if i < 0 or i >= V or i in specials:
            continue
        src = tok.pb[int(keys[i])]
        e = _rfc8259_escape(src)
        esc[i] = int(mr.get(e, i))
        fl = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = int(mr.get(fl, i))
        st = src.strip()
        if st:
            keys[i] = int(mr.get(st.lower(), int(keys[i])))
    return keys, torch.stack((raw, esc, flip), dim=0)


class SessionPointer(nn.Module):
    NGRAM_ORDERS = (1, 2, 3, 4, 6, 10)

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

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor = None):
        T = int(ids.shape[0])
        hf = h.float()
        if doc_keep is None:
            dk = torch.ones(T, dtype=torch.bool, device=ids.device)
            if T > 0:
                dk[0] = False
        else:
            dk = doc_keep.to(dtype=torch.bool, device=ids.device)
            if T > 0:
                dk = dk.clone()
                dk[0] = False
        seg_id = torch.cumsum((~dk).to(torch.long), dim=0)

        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * dk.to(torch.float32).unsqueeze(-1)
        z = self.valkey(hf) + prev_k
        keys = F.normalize(z, dim=-1).to(h.dtype)

        c = self.canon[ids]
        hashes = []
        j_idx = torch.arange(T, device=ids.device)
        for n in self.NGRAM_ORDERS:
            u = c + 1
            for lag in range(1, n):
                if lag < T:
                    u = u * 1000003 + F.pad(c[:-lag], (lag, 0)) + 1
                else:
                    u = u * 1000003
            u_prev = F.pad(u[:-1], (1, 0)) if T > 0 else u
            if n <= T:
                seg_shift_k = F.pad(seg_id[:-n], (n, 0))
                valid_k = (j_idx >= n) & (seg_id == seg_shift_k)
            else:
                valid_k = torch.zeros(T, dtype=torch.bool, device=ids.device)
            if n - 1 == 0:
                valid_q_all = torch.ones(T, dtype=torch.bool, device=ids.device)
            elif n - 1 < T:
                seg_shift_q = F.pad(seg_id[:-(n - 1)], (n - 1, 0))
                valid_q_all = (j_idx >= (n - 1)) & (seg_id == seg_shift_q)
            else:
                valid_q_all = torch.zeros(T, dtype=torch.bool, device=ids.device)
            hashes.append((u, u_prev, valid_q_all, valid_k))

        return keys, hashes, self.emissions[:, ids], seg_id

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, emissions, seg_id = state
        T = int(ids.shape[0])
        hq = h[pos].float()
        u_hid = self.controls[0](hq)
        f = self.controls[-1](F.silu(u_hid))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        invalid = (lag < 0) | (seg_id[pos, None] != seg_id[None, :])

        for i, (_, (u, u_prev, valid_q_all, valid_k)) in enumerate(zip(self.NGRAM_ORDERS, hashes)):
            same = (u[pos, None] == u_prev[None, :]) & valid_q_all[pos, None] & valid_k[None, :] & (~invalid)
            s = s + f[:, i:i + 1] * same.to(s.dtype)

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lp.amax(1, keepdim=True)
        probs_lm = lm_lp.exp()
        lm_ent = -(probs_lm * lm_lp).sum(1, keepdim=True)
        features = [F.silu(u_hid), lm_top, lm_ent]
        experts = []

        for i in range(3):
            emit = emissions[i]
            emit_q = emit.unsqueeze(0).expand(len(pos), -1).masked_fill(invalid, 0)
            lm_emit = lm_lp[:, emit].masked_fill(invalid, 0.0)
            sim = (s.masked_fill(invalid, 0.0) + torch.sigmoid(f[:, 10 + i:11 + i]) * lm_emit).masked_fill(invalid, -1e9)
            w = sim.softmax(-1)
            w = w.masked_fill(invalid, 0.0)
            w_sum = w.sum(-1, keepdim=True).clamp_min(1e-12)
            w = w / w_sum
            peak = sim.amax(1, keepdim=True)
            lse_sim = sim.logsumexp(1, keepdim=True)
            features.append(peak - lse_sim)
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit_q, w)
            else:
                votes = (w * (target[:, None] == emit_q)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos_id: int = -1):
    if enter < 0 or ids.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_mask = (ids == leave)
    if eot >= 0:
        end_mask = end_mask | (ids == eot)
    if eos_id >= 0:
        end_mask = end_mask | (ids == eos_id)
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
