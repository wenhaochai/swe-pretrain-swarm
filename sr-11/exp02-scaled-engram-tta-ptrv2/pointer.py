"""SessionPointerV2: 2-head semantic + contiguous & Levenshtein-1 gapped suffix + 4-transducer copy head.

Grounded in Merity et al. (2016, DIGEST_01 §1.1), Li et al. (2018, DIGEST_01 §1.11),
Panthaplackel et al. (2020, DIGEST_01 §1.12), and Gumaan (2026, DIGEST_01 §1.12).
Strictly prefix-causal (`j <= pos` masked with `-inf`) and `<eos>`-isolated across packed documents.
"""
import torch
from torch import nn
import torch.nn.functional as F


def tables(tok, canon):
    V = tok.vocab_size
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    unesc = raw.clone()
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
        u = (
            b.replace(b"\\n", b"\n")
            .replace(b"\\r", b"\r")
            .replace(b"\\t", b"\t")
            .replace(b'\\"', b'"')
            .replace(b"\\\\", b"\\")
        )
        unesc[i] = mr.get(u, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    starts = getattr(tok, "special_tokens", None) or {}
    zone_ids = torch.tensor(
        [
            int(starts.get("<tool_response>", -2)),
            int(starts.get("</tool_response>", -2)),
            int(starts.get("<tool_call>", -2)),
            int(starts.get("</tool_call>", -2)),
            int(starts.get("<|eot_id|>", -2)),
        ],
        dtype=torch.long,
    )
    return keys, torch.stack((raw, esc, unesc, flip)), zone_ids


def _causal_zone_mask(ids: torch.Tensor, enter_id: int, leave_id: int, eot_id: int, eos_id: int) -> torch.Tensor:
    n = len(ids)
    if n == 0 or enter_id < 0 or leave_id < 0:
        return torch.zeros(n, dtype=torch.float32, device=ids.device)
    idx = torch.arange(1, n + 1, device=ids.device)
    st = torch.where(ids == enter_id, idx, 0).cummax(0).values
    end_m = ids == leave_id
    if eot_id >= 0:
        end_m = end_m | (ids == eot_id)
    if eos_id >= 0:
        end_m = end_m | (ids == eos_id)
    ed = torch.where(end_m, idx, 0).cummax(0).values
    return (st > ed).to(torch.float32)


class SessionPointer(nn.Module):
    """2-head semantic + 6 contiguous + 3 Levenshtein-1 edit-shadow + source-zone + 4-transducer pointer."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, zone_ids: torch.Tensor = None):
        super().__init__()
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        if zone_ids is None:
            zone_ids = torch.full((5,), -2, dtype=torch.long)
        self.register_buffer("zone_ids", zone_ids)
        self.n_emit = int(emissions.shape[0])  # 4: (raw, esc, unesc, flip)
        self.key = nn.Linear(d, 128, bias=False)
        self.valkey = nn.Linear(d, 128, bias=False)
        self.query = nn.Linear(d, 128, bias=False)
        # Controls layout (19):
        #   0..5  : contiguous canonical suffix weights n in (1, 2, 3, 4, 6, 10)
        #   6..8  : Levenshtein-1 edit-shadow weights (sub_3, ins_3, del_3)
        #   9     : recency log-lag decay
        #   10..11: 2 semantic head temperatures
        #   12..13: causal source-zone biases (in_tool_response, in_prev_tool_call)
        #   14..17: per-transducer LM prior coupling (raw, esc, unesc, flip)
        #   18    : head-1 vs head-0 logit blend
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, 19))
        # Mix input: 96 (u) + 2 (lm_top, lm_ent) + 4 (expert log-margin) + 2 (raw peak & expected lm) = 104
        self.mix = nn.Sequential(nn.Linear(96 + 8, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_emit))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([
                2.0, 1.5, 1.1, 1.0, 1.0, 1.0,   # contiguous n=1,2,3,4,6,10
                0.6, 0.35, 0.35,                # edit-shadow sub_3, ins_3, del_3
                0.2,                            # recency decay
                0.0, 0.0,                       # temp0, temp1
                0.15, -0.10,                    # prefer <tool_response>, mild caution on <tool_call>
                0.1, 0.0, -0.1, 0.0,            # LM prior coupling per transducer
                0.0,                            # head balance
            ])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -1.0, -2.2, -2.0])[: 1 + self.n_emit])

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1):
        hf = h.float()
        n_tok = len(ids)
        dp = torch.ones(n_tok, dtype=hf.dtype, device=hf.device)
        if eos_id >= 0 and n_tok > 1:
            dp = F.pad((ids[:-1] != eos_id).to(hf.dtype), (1, 0), value=0.0)
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * dp[:, None] if n_tok > 0 else self.key(hf)
        z = (self.valkey(hf) + prev_k).view(n_tok, 2, 64)
        z_norm = F.normalize(z, dim=-1).to(h.dtype)

        c = self.canon[ids]
        doc_id = (
            F.pad((ids[:-1] == eos_id).to(torch.int32), (1, 0), value=0).cumsum(0)
            if (eos_id >= 0 and n_tok > 1)
            else torch.zeros(n_tok, dtype=torch.int32, device=ids.device)
        )
        hashes = []
        for n in (1, 2, 3, 4, 6, 10):
            u = c + 1
            for lag in range(1, n):
                u = u * 1000003 + F.pad(c[:-lag], (lag, 0))[:n_tok] + 1 if lag < n_tok else u * 1000003
            hashes.append(u)

        z_ids = self.zone_ids
        r_enter, r_leave, c_enter, c_leave, eot_id = [int(z_ids[k].item()) for k in range(5)]
        in_resp = _causal_zone_mask(ids, r_enter, r_leave, eot_id, eos_id)
        in_call = _causal_zone_mask(ids, c_enter, c_leave, eot_id, eos_id)
        return z_norm, hashes, self.emissions[:, ids], doc_id, in_resp, in_call

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None, scale: float = 1.0):
        keys, hashes, emissions, doc_id, in_resp, in_call = state
        n_tok = len(ids)
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)

        qp = F.normalize(self.query(hq).view(len(pos), 2, 64), dim=-1)
        kf = keys.float()
        s0 = (qp[:, 0] @ kf[:, 0].T) * (11.0 + 7.0 * f[:, 10:11].tanh())
        s1 = (qp[:, 1] @ kf[:, 1].T) * (11.0 + 7.0 * f[:, 11:12].tanh())
        w_h1 = torch.sigmoid(f[:, 18:19])
        s = (1.0 - w_h1) * s0 + w_h1 * s1

        j = torch.arange(n_tok, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]

        # 6 contiguous canonical suffix match orders: n in (1, 2, 3, 4, 6, 10)
        for i, (n, hx) in enumerate(zip((1, 2, 3, 4, 6, 10), hashes)):
            doc_j_start = F.pad(doc_id[:-n], (n, 0))[:n_tok] if n < n_tok else torch.full_like(doc_id, -1)
            doc_q_start = doc_id[(pos - (n - 1)).clamp_min(0)]
            same_span = same_doc & (doc_id[pos, None] == doc_j_start[None, :]) & (doc_id[pos] == doc_q_start)[:, None]
            hx_prev = F.pad(hx[:-1], (1, 0))[:n_tok]
            same = (hx[pos, None] == hx_prev[None, :]) & (j[None, :] >= n) & (pos[:, None] >= n - 1) & same_span
            s = s + f[:, i:i + 1] * same

        # 3 Levenshtein-1 edit-shadow canonical 3-gram matches (substitution, insertion, deletion)
        if n_tok >= 4:
            hx3 = hashes[2]  # 3-gram canonical hash
            hx3_jm1 = F.pad(hx3[:-1], (1, 0))[:n_tok]
            hx3_jm2 = F.pad(hx3[:-2], (2, 0))[:n_tok]
            q_pm1 = (pos - 1).clamp_min(0)
            doc_q3 = doc_id[(pos - 2).clamp_min(0)]
            doc_q4 = doc_id[(pos - 3).clamp_min(0)]
            doc_j3 = F.pad(doc_id[:-3], (3, 0))[:n_tok]
            doc_j4 = F.pad(doc_id[:-4], (4, 0))[:n_tok]

            # Substitution at (pos vs j-1): (c[pos-1], c[pos-2], c[pos-3]) == (c[j-2], c[j-3], c[j-4])
            ok_sub = (
                same_doc
                & (pos[:, None] >= 3)
                & (j[None, :] >= 4)
                & (doc_id[pos] == doc_q4)[:, None]
                & (doc_id[pos, None] == doc_j4[None, :])
                & (hx3[q_pm1, None] == hx3_jm2[None, :])
            )
            # Insertion of 1 extra token at pos: (c[pos-1], c[pos-2], c[pos-3]) == (c[j-1], c[j-2], c[j-3])
            ok_ins = (
                same_doc
                & (pos[:, None] >= 3)
                & (j[None, :] >= 3)
                & (doc_id[pos] == doc_q4)[:, None]
                & (doc_id[pos, None] == doc_j3[None, :])
                & (hx3[q_pm1, None] == hx3_jm1[None, :])
            )
            # Deletion of 1 token at j-1: (c[pos], c[pos-1], c[pos-2]) == (c[j-2], c[j-3], c[j-4])
            ok_del = (
                same_doc
                & (pos[:, None] >= 2)
                & (j[None, :] >= 4)
                & (doc_id[pos] == doc_q3)[:, None]
                & (doc_id[pos, None] == doc_j4[None, :])
                & (hx3[pos, None] == hx3_jm2[None, :])
            )
            s = s + f[:, 6:7] * ok_sub + f[:, 7:8] * ok_ins + f[:, 8:9] * ok_del

        # Recency + causal source-zone conditioning
        s = s - F.softplus(f[:, 9:10]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        s = s + f[:, 12:13].tanh() * in_resp[None, :] + f[:, 13:14].tanh() * in_call[None, :]

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        invalid = (lag < 0) | (~same_doc)
        for i in range(self.n_emit):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 14 + i:15 + i]) * lm[:, emit]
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
            if scale < 0.9999:
                g_copy = gates[:, 1:] * float(scale)
                g0 = (1.0 - g_copy.sum(dim=1, keepdim=True)).clamp_min(1e-15)
                c_prob = sum(g_copy[:, i:i + 1] * p for i, p in enumerate(experts))
                return torch.logaddexp(lm + g0.log(), c_prob.clamp_min(1e-38).log())
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos_id: int = -1):
    if enter is None or leave is None or enter < 0 or leave < 0 or len(ids) == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_m = ids == leave
    if eot is not None and eot >= 0:
        end_m = end_m | (ids == eot)
    if eos_id is not None and eos_id >= 0:
        end_m = end_m | (ids == eos_id)
    end = torch.where(end_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
