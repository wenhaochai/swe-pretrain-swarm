"""Pure-GPU Causal Gutter-Rewind + Donor-Provenance SessionPointer over all earlier session tokens."""
import re
import torch
from torch import nn
import torch.nn.functional as F

_GUT_RE = re.compile(rb"^(\n+)[ \t]*\d+\t$")
_IND_RE = re.compile(rb"^[ \t]+$")


def _first_bpe_token(tok, mr: dict, b: bytes, fallback_id: int) -> int:
    if not b:
        return fallback_id
    if b in mr:
        return int(mr[b])
    enc_obj = getattr(tok, "_enc", None)
    core = getattr(enc_obj, "_core_bpe", None) if enc_obj is not None else None
    if core is not None and hasattr(core, "_encode_bytes"):
        fe = core._encode_bytes(b)
        if len(fe) > 0:
            return int(fe[0])
    for k in range(len(b), 0, -1):
        if b[:k] in mr:
            return int(mr[b[:k]])
    return fallback_id


def tables(tok, canon):
    """Builds Gutter-Rewind + Esc-First + Case-Folded canonical & emission tables on CPU (`torch.long`)."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc1 = raw.clone()
    flip = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    gutter_nl = torch.zeros(V, dtype=torch.long)
    nl_esc_tok = torch.full((5,), -1, dtype=torch.long)
    mr = tok.mergeable_ranks

    def _nl_id(k: int) -> int:
        cand = b"\\n" * k
        if cand in mr:
            return int(mr[cand])
        return _first_bpe_token(tok, mr, cand, 0)

    for k in range(1, 5):
        nl_esc_tok[k] = _nl_id(k)

    merge_esc = torch.full((5, V), -1, dtype=torch.long)
    for b, i in mr.items():
        i = int(i)
        m = _GUT_RE.match(b)
        if m:
            gutter_nl[i] = min(len(m.group(1)), 4)
        if _IND_RE.match(b):
            e_ind = b.replace(b"\t", b"\\t")
            for k in range(1, 5):
                cand = (b"\\n" * k) + e_ind
                if cand in mr:
                    merge_esc[k, i] = int(mr[cand])
        src = tok.pb[int(keys[i])]
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc1[i] = _first_bpe_token(tok, mr, e, i)
        flip[i] = int(mr.get(b[1:] if b.startswith(b" ") else b" " + b, i))
        if src.strip():
            keys[i] = int(mr.get(src.strip().lower(), int(keys[i])))

    emissions_base = torch.stack((raw, esc1, flip))
    return keys, emissions_base, gutter_nl, merge_esc, nl_esc_tok


def causal_rewind_prep(ids, pos_ids, keys, esc1, gutter_nl, merge_esc, nl_esc_tok):
    """Strictly causal (`0.0` future-perturbation diff), `<eos>`-document-isolated backward gutter-rewind recurrence.

    Contracts `cat -n` `<tool_response>` multi-token `[gutter_1 .. gutter_k, indent]` runs backward onto the exact
    1-token JSON supertokens (`\\n    `, `\\n\\n        `) used inside `<tool_call>` arguments.
    """
    L = len(ids)
    idx = torch.arange(L, device=ids.device, dtype=torch.long)
    seg_start = (idx - pos_ids.to(torch.long)) if pos_ids is not None else torch.zeros_like(idx)
    g0 = gutter_nl[ids]
    r_cnt = (g0 > 0).long()
    r_nls = g0.clone()
    for lag in (1, 2, 3):
        prev_g = F.pad(g0[:-lag], (lag, 0))[:L] if lag < L else torch.zeros_like(g0)
        same_doc = (idx - lag) >= seg_start
        still = (r_cnt == lag) & (prev_g > 0) & same_doc
        r_cnt = r_cnt + still.long()
        r_nls = torch.where(still, (r_nls + prev_g).clamp_max(4), r_nls)

    prev_same = (idx - 1) >= seg_start
    prev_rcnt = torch.where(prev_same, F.pad(r_cnt[:-1], (1, 0))[:L], torch.zeros_like(r_cnt))
    prev_rnls = torch.where(prev_same, F.pad(r_nls[:-1], (1, 0))[:L], torch.zeros_like(r_nls))

    is_gut = g0 > 0
    cand_merge = merge_esc[prev_rnls, ids]
    is_ind_merge = (~is_gut) & (prev_rcnt > 0) & (cand_merge >= 0)
    gut_tok = nl_esc_tok[r_nls].clamp_min(0)

    h1 = torch.where(
        is_ind_merge,
        keys[cand_merge.clamp_min(0)],
        torch.where(is_gut, keys[gut_tok], keys[ids]),
    )
    em_esc = torch.where(
        is_ind_merge,
        cand_merge.clamp_min(0),
        torch.where(is_gut, gut_tok, esc1[ids]),
    )
    pidx = torch.where(
        is_ind_merge,
        idx - 1 - prev_rcnt,
        torch.where(is_gut, idx - r_cnt, idx - 1),
    )
    pidx = torch.where(pidx >= seg_start, pidx, torch.full_like(pidx, -1))
    return h1, em_esc, pidx, seg_start, g0, is_ind_merge


def compute_call_starts(ids, seg_start, enter_id: int, leave_id: int, eot_id: int):
    """Strictly causal, `<eos>`-isolated `<tool_call>` span identifier (`>0` iff inside an open `<tool_call>`)."""
    L = len(ids)
    if L == 0 or enter_id is None or enter_id < 0:
        return torch.zeros(L, dtype=torch.long, device=ids.device)
    idx1 = torch.arange(1, L + 1, device=ids.device, dtype=torch.long)
    last_enter = torch.where(ids == int(enter_id), idx1, 0).cummax(0).values
    end_cond = (ids == int(leave_id)) if (leave_id is not None and leave_id >= 0) else torch.zeros_like(ids, dtype=torch.bool)
    if eot_id is not None and eot_id >= 0:
        end_cond = end_cond | (ids == int(eot_id))
    last_end = torch.where(end_cond, idx1, 0).cummax(0).values
    in_call = (last_enter > last_end) & ((last_enter - 1) >= seg_start)
    return torch.where(in_call, last_enter, torch.zeros_like(last_enter))


def call_positions(ids, enter_id: int, leave_id: int, eot_id: int, seg_start=None):
    if seg_start is None:
        seg_start = torch.zeros(len(ids), dtype=torch.long, device=ids.device)
    cs = compute_call_starts(ids, seg_start, enter_id, leave_id, eot_id)
    return torch.nonzero(cs > 0, as_tuple=False).flatten()


class SessionPointer(nn.Module):
    def __init__(self, d: int, canon, emissions, gutter_nl, merge_esc, nl_esc_tok):
        super().__init__()
        self.register_buffer("canon", canon)
        self.register_buffer("emissions", emissions)
        self.register_buffer("gutter_nl", gutter_nl)
        self.register_buffer("merge_esc", merge_esc)
        self.register_buffer("nl_esc_tok", nl_esc_tok)
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 13))
        self.mix = nn.Sequential(nn.Linear(64 + 7, 32), nn.SiLU(), nn.Linear(32, 4))
        nn.init.zeros_(self.controls[-1].weight)
        # Slots 7 (same_call) and 8 (prev_call) start neutral at 0.0; slots 0..5 = prefix orders (1,2,3,4,6,10).
        self.controls[-1].bias.data.copy_(
            torch.tensor([2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -1.0, -2.0]))

    def prepare(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos_ids: torch.Tensor = None,
        enter_id: int = -1,
        leave_id: int = -1,
        eot_id: int = -1,
        use_rewind: bool = True,
    ):
        L = len(ids)
        idx = torch.arange(L, device=ids.device, dtype=torch.long)
        seg_start = (idx - pos_ids.to(torch.long)) if pos_ids is not None else torch.zeros_like(idx)
        hf = h.float()
        kh = self.key(hf)
        vh = self.valkey(hf)

        if use_rewind and L > 0:
            h1, em_esc, pidx, seg_start, _, _ = causal_rewind_prep(
                ids, pos_ids, self.canon, self.emissions[1], self.gutter_nl, self.merge_esc, self.nl_esc_tok
            )
            em_all = torch.stack((self.emissions[0, ids], em_esc, self.emissions[2, ids]))
        else:
            h1 = self.canon[ids]
            pidx = torch.where((idx - 1) >= seg_start, idx - 1, torch.full_like(idx, -1))
            em_all = self.emissions[:, ids]

        pidx_clamped = pidx.clamp_min(0)
        pidx_ok = pidx >= 0
        prev_kh = torch.where(pidx_ok[:, None], kh[pidx_clamped], torch.zeros_like(kh))
        z = F.normalize(vh + prev_kh, dim=-1).to(h.dtype)

        cur_idx = idx.clone()
        u = h1 + 1
        hashes = []
        for step_k in range(10):
            n = step_k + 1
            if n > 1:
                cur_idx = torch.where(cur_idx >= 0, pidx[cur_idx.clamp_min(0)], torch.full_like(cur_idx, -1))
                c_prev = torch.where(cur_idx >= 0, h1[cur_idx.clamp_min(0)] + 1, torch.zeros_like(u))
                u = u * 1000003 + c_prev
            if n in (1, 2, 3, 4, 6, 10):
                q_ok = cur_idx >= 0
                u_d = torch.where(pidx_ok, u[pidx_clamped], torch.zeros_like(u))
                d_ok = pidx_ok & q_ok[pidx_clamped]
                hashes.append((u, q_ok, u_d, d_ok))

        call_starts = compute_call_starts(ids, seg_start, enter_id, leave_id, eot_id)
        return z, hashes, em_all, seg_start, call_starts

    def forward(self, ids, h, pos, lm, state, target=None, use_provenance: bool = True):
        keys_z, hashes, emissions, seg_start, call_starts = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys_z.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(len(ids), device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = j[None, :] >= seg_start[pos, None]
        legal_donor = (lag >= 0) & same_doc

        for i, (u_q, q_ok, u_d, d_ok) in enumerate(hashes):
            same = (u_q[pos, None] == u_d[None, :]) & q_ok[pos, None] & d_ok[None, :] & same_doc
            s = s + f[:, i:i + 1] * same

        if use_provenance:
            cs_q = call_starts[pos, None]
            cs_j = call_starts[None, :]
            d_in_call = (cs_j > 0) & same_doc
            same_call = d_in_call & (cs_j == cs_q)
            prev_call = d_in_call & (cs_j != cs_q)
            s = s + f[:, 7:8] * same_call + f[:, 8:9] * prev_call

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []
        for i in range(3):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i:11 + i]) * lm[:, emit]
            sim = sim.masked_fill(~legal_donor, float("-inf"))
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
