"""Causal gutter+indent-coalesced sparse-query copy head over all earlier session tokens."""
import torch
from torch import nn
import torch.nn.functional as F
import model as M


def tables(tok, canon, gutter_mask=None, nl_indent_lut=None):
    V = tok.vocab_size
    if gutter_mask is None or nl_indent_lut is None:
        _, g_np, nl_np = M.build_engram_canon_tables(tok, V)
        gutter_mask = torch.from_numpy(g_np).to(torch.bool)
        nl_indent_lut = torch.from_numpy(nl_np).to(torch.long)
    else:
        gutter_mask = torch.as_tensor(gutter_mask, dtype=torch.bool)
        nl_indent_lut = torch.as_tensor(nl_indent_lut, dtype=torch.long)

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
    return keys, torch.stack((raw, esc, flip)), gutter_mask, nl_indent_lut


class SessionPointer(nn.Module):
    def __init__(self, d, canon, emissions, is_gutter=None, nl_indent=None, eos_id: int = M.EOS_ID):
        super().__init__()
        V = canon.shape[0]
        self.eos_id = int(eos_id)
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        if is_gutter is None:
            is_gutter = torch.zeros(V, dtype=torch.bool)
        if nl_indent is None:
            nl_indent = torch.full((V,), -1, dtype=torch.long)
        self.register_buffer("is_gutter", is_gutter.to(torch.bool))
        self.register_buffer("nl_indent", nl_indent.to(torch.long))

        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 13))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0]))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(self, ids, h):
        N = len(ids)
        dev = ids.device
        h_f = h.float()
        idx = torch.arange(N, device=dev, dtype=torch.long)

        # Strictly causal document IDs: doc_starts[t] depends ONLY on ids[t - 1]
        doc_starts = torch.zeros(N, dtype=torch.bool, device=dev)
        if N > 0:
            doc_starts[0] = True
        if N > 1:
            doc_starts[1:] = ids[:-1] == self.eos_id
        doc_id = torch.cumsum(doc_starts.to(torch.long), dim=0) - 1

        # Strictly causal 2-to-1 (cat -n gutter, indent) -> '\n' + indent coalescing at index t (reads ONLY t-1, t)
        prev_gut = torch.zeros(N, dtype=torch.bool, device=dev)
        if N > 1:
            prev_gut[1:] = self.is_gutter[ids[:-1]] & (~doc_starts[1:])
        comb = self.nl_indent[ids]
        coal = prev_gut & (comb >= 0)
        eff_ids = torch.where(coal, comb, ids)
        p1 = idx - torch.where(coal, 2, 1)
        p1_safe = p1.clamp_min(0)
        p1_ok = (p1 >= 0) & (doc_id[p1_safe] == doc_id) if N > 0 else (p1 >= 0)

        kh = self.key(h_f)
        prev_kh = torch.where(p1_ok[:, None], kh[p1_safe], torch.zeros_like(kh)) if N > 0 else kh
        z = self.valkey(h_f) + prev_kh

        c = self.canon[eff_ids]
        chain = [c]
        valid = [idx >= 0]
        cur = p1
        for _ in range(1, 10):
            if N > 0:
                cs = cur.clamp_min(0)
                v = (cur >= 0) & (doc_id[cs] == doc_id)
                chain.append(torch.where(v, c[cs], torch.zeros_like(c)))
                valid.append(v)
                cur = torch.where(v, p1[cs], torch.full_like(cur, -1))
            else:
                chain.append(c)
                valid.append(cur >= 0)

        hash_pack = []
        for n in (1, 2, 3, 4, 6, 10):
            u = chain[n - 1] + 1
            for k in range(n - 2, -1, -1):
                u = u * 1000003 + chain[k] + 1
            ok_q = valid[n - 1]
            if N > 0:
                ok_cand = p1_ok & ok_q[p1_safe]
                ph = u[p1_safe]
            else:
                ok_cand = ok_q
                ph = u
            hash_pack.append((u, ok_q, ph, ok_cand))

        return F.normalize(z, dim=-1).to(h.dtype), hash_pack, self.emissions[:, eff_ids], doc_id

    def forward(self, ids, h, pos, lm, state, target=None):
        keys, hash_pack, emissions, doc_id = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.T) * (12.0 + 8.0 * f[:, 9:10].tanh())
        j = torch.arange(len(ids), device=ids.device)
        lag = pos[:, None] - j[None, :]
        for i, (ux, ok_q, ph, ok_cand) in enumerate(hash_pack):
            same = (ux[pos, None] == ph[None, :]) & ok_q[pos, None] & ok_cand[None, :]
            s = s + f[:, i:i + 1] * same
        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        invalid = (lag < 0) | (doc_id[pos, None] != doc_id[None, :])

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i:11 + i]) * lm[:, emit]
            sim = sim.masked_fill(invalid, float("-inf"))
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
            c = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids, enter, leave, eot, eos: int = -1):
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    is_end = (ids == leave) | (ids == eot) | (ids == eos if eos >= 0 else False)
    end = torch.where(is_end, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
