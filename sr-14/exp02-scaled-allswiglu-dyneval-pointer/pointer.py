"""Strictly causal 2-head sparse-query session pointer with 8-order 2-to-1 `cat -n` gutter+indent contraction
and 5-way MoE mixture (`base LM+PPM+DynEval`, `raw`, `JSON-escaped`, `whitespace-flipped`, `CorpusNGram`).
Builds-on: `sr-45/scaled-pointer-stack@c63d73f` (Merity et al. 2016; Liu et al. 2024 Infini-gram; Jacobs et al. 1991).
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
    ORDERS = (1, 2, 3, 4, 6, 8, 10, 14)
    MAX_ORDER = 14
    N_HEADS = 2
    HEAD_DIM = 64

    def __init__(self, d, canon, emissions, is_gutter=None, gutter_nl=None, nl_key=0):
        super().__init__()
        V = int(canon.numel())
        self.vocab_size = V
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

        proj_dim = self.N_HEADS * self.HEAD_DIM
        self.key = nn.Linear(d, proj_dim, bias=False)
        self.valkey = nn.Linear(d, proj_dim, bias=False)
        self.query = nn.Linear(d, proj_dim, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 14))
        self.mix = nn.Sequential(nn.Linear(96 + 7 + 5, 48), nn.SiLU(), nn.Linear(48, 5))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.1, 1.0, 1.0, 0.9, 0.9, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -1.0, -2.0, -2.5]))

    def prepare(self, ids, h, corpus_ngram=None):
        T = int(ids.numel())
        hf = h.float()
        # 2-head causal semantic representation: position j summarizes token j and preceding context j-1.
        z = self.valkey(hf) + F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        z = F.normalize(z.view(T, self.N_HEADS, self.HEAD_DIM), dim=-1).to(h.dtype)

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
        for lag in range(1, self.MAX_ORDER + 1):
            if lag in self.ORDERS:
                hashes.append((u, valid_u))
            if lag == self.MAX_ORDER:
                break
            vp = cur_p >= 0
            sp = cur_p.clamp_min(0)
            u = torch.where(vp, u * 1000003 + c_eff[sp] + 1, torch.zeros_like(u))
            valid_u = valid_u & vp
            cur_p = torch.where(vp, step1[sp], torch.full_like(cur_p, -1))

        emit_seq = self.emissions[:, ids]
        if bool(contract.any()):
            emit_contract = self.emissions[:, gnl_safe]
            emit_seq = torch.where(contract.unsqueeze(0), emit_contract, emit_seq)
        contract_next = F.pad(contract[1:], (0, 1), value=False)
        ng_state = corpus_ngram.prepare_seq(ids) if corpus_ngram is not None else None
        return z, hashes, step1, contract_next, emit_seq, ng_state

    def forward(self, ids, h, pos, lm, state, target=None, corpus_ngram=None):
        keys, hashes, step1, contract_next, emissions, ng_state = state
        T = int(ids.numel())
        Q = int(pos.numel())
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))

        qp = F.normalize(self.query(hq).view(Q, self.N_HEADS, self.HEAD_DIM), dim=-1)
        kf = keys.float()  # [T, 2, 64]
        s0 = (qp[:, 0] @ kf[:, 0].T) * (10.0 + 7.0 * f[:, 9:10].tanh())
        s1 = (qp[:, 1] @ kf[:, 1].T) * (10.0 + 7.0 * f[:, 10:11].tanh())
        s = 0.5 * (s0 + s1)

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

        s = s - F.softplus(f[:, 8:9]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        absorbed = (j[None, :] < pos[:, None]) & contract_next[None, :]
        invalid_mask = (lag < 0) | absorbed

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 11 + i : 12 + i]) * lm[:, emit]
            sim = sim.masked_fill(invalid_mask, -1e9)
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

        has_ng = (corpus_ngram is not None) and (ng_state is not None)
        if has_ng:
            ng_votes, ng_feats = corpus_ngram.query(
                ng_state, pos, lm.shape[1], lm_logp=lm.detach(), target=target
            )
            experts.append(ng_votes)
            features.append(ng_feats)
        else:
            features.append(torch.zeros((Q, 5), dtype=torch.float32, device=lm.device))

        mix_logits = self.mix(torch.cat(features, 1))
        if not has_ng:
            mix_logits = mix_logits.clone()
            mix_logits[:, 4] = -1e9
        gates = mix_logits.softmax(1)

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
