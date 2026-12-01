"""Strictly causal sparse-query session pointer with 2-to-1 `cat -n` gutter+indent contraction
and 4-way MoE mixture (`base LM+PPM`, `raw`, `JSON-escaped`, `whitespace-flipped`).
Adapted and extended from `sr-45/scaled-pointer-stack` / `sr-46/canonical-pointer` (Merity et al. 2017; Jacobs et al. 1991).
"""
import torch
from torch import nn
import torch.nn.functional as F


def tables(tok, canon, is_gutter=None, gutter_nl=None):
    V = int(tok.vocab_size)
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
    if is_gutter is None:
        is_g = torch.zeros(V, dtype=torch.uint8)
    else:
        is_g = torch.as_tensor(is_gutter, dtype=torch.uint8).clone()
    if gutter_nl is None:
        gnl = torch.full((V,), -1, dtype=torch.int32)
    else:
        gnl = torch.as_tensor(gutter_nl, dtype=torch.int32).clone()
    nl_id = int(mr.get(b"\n", 0))
    nl_key = int(keys[nl_id])
    return keys, torch.stack((raw, esc, flip)), is_g, gnl, nl_key


class SessionPointer(nn.Module):
    ORDERS = (1, 2, 3, 4, 6, 10)

    def __init__(self, d, canon, emissions, is_gutter=None, gutter_nl=None, nl_key=0):
        super().__init__()
        V = int(canon.numel())
        self.register_buffer("canon", torch.as_tensor(canon, dtype=torch.long))
        self.register_buffer("emissions", torch.as_tensor(emissions, dtype=torch.long))
        self.register_buffer(
            "is_gutter",
            torch.zeros(V, dtype=torch.uint8) if is_gutter is None else torch.as_tensor(is_gutter, dtype=torch.uint8),
        )
        self.register_buffer(
            "gutter_nl",
            torch.full((V,), -1, dtype=torch.int32) if gutter_nl is None else torch.as_tensor(gutter_nl, dtype=torch.int32),
        )
        self.register_buffer("nl_key_buf", torch.tensor(int(nl_key), dtype=torch.long))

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

    def prepare(self, ids, h):
        T = int(ids.numel())
        hf = h.float()
        # Causal semantic representation: position j summarizes token j and preceding context j-1.
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))

        # Strictly causal 2-to-1 `cat -n` gutter + indent contraction (`c_eff[k]` and `step1[k]` use ONLY `<= k`).
        is_g = self.is_gutter[ids].bool()
        gnl = self.gutter_nl[ids]
        is_g_prev = F.pad(is_g[:-1], (1, 0), value=False)
        contract = is_g_prev & (gnl >= 0)
        gnl_safe = gnl.clamp_min(0).long()
        nl_k = int(self.nl_key_buf.item())
        c_eff = torch.where(contract, self.canon[gnl_safe], torch.where(is_g, nl_k, self.canon[ids]))

        idx_all = torch.arange(T, device=ids.device, dtype=torch.long)
        step1 = torch.where(contract, idx_all - 2, idx_all - 1)

        hashes = []
        u = c_eff + 1
        valid_u = torch.ones(T, device=ids.device, dtype=torch.bool)
        cur_p = step1
        for lag in range(1, 11):
            if lag in self.ORDERS:
                hashes.append((u, valid_u))
            if lag == 10:
                break
            vp = cur_p >= 0
            sp = cur_p.clamp_min(0)
            u = torch.where(vp, u * 1000003 + c_eff[sp] + 1, torch.zeros_like(u))
            valid_u = valid_u & vp
            cur_p = torch.where(vp, step1[sp], torch.full_like(cur_p, -1))

        # When `(j-1, j)` contracts into `\n + indent`, token `j` emits the contracted `\n + indent` family.
        emit_seq = self.emissions[:, ids]
        if bool(contract.any()):
            emit_contract = self.emissions[:, gnl_safe]
            emit_seq = torch.where(contract.unsqueeze(0), emit_contract, emit_seq)
        contract_next = F.pad(contract[1:], (0, 1), value=False)
        return F.normalize(z, dim=-1).to(h.dtype), hashes, step1, contract_next, emit_seq

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, hashes, step1, contract_next, emissions = state
        T = int(ids.numel())
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        ant = step1
        ant_ok = ant >= 0
        ant_safe = ant.clamp_min(0)

        for i, (hx, val_n) in enumerate(hashes):
            q_hx = hx[pos, None]
            q_ok = val_n[pos, None]
            k_hx = hx[ant_safe][None, :]
            k_ok = (ant_ok & val_n[ant_safe])[None, :]
            same = q_ok & k_ok & (q_hx == k_hx)
            s = s + f[:, i : i + 1] * same

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        # Strictly causal mask: `j > pos` masked out; absorbed gutter `j < pos` where `contract[j+1]` (`j+1 <= pos`) masked out.
        absorbed = (j[None, :] < pos[:, None]) & contract_next[None, :]
        invalid_mask = (lag < 0) | absorbed

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm[:, emit]
            sim = sim.masked_fill(invalid_mask, -1e9)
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


def call_positions(ids, enter, leave, eot):
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_cond = (ids == leave) | (ids == eot) if eot >= 0 else (ids == leave)
    end = torch.where(end_cond, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
