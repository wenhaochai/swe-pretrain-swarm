"""Gutter-skipping multi-emission session pointer conditioned on the vocabulary LM."""
import re
import torch
from torch import nn
import torch.nn.functional as F

_RE_NL_SP = re.compile(rb"^[\r\n]+ *$")
_RE_TAB_IND = re.compile(rb"^\t[\t ]*$")
_RE_ESC_NL_IND = re.compile(rb"^ ?(?:\\r)?\\n[\t ]*$")


def _shift_right_bool(x: torch.Tensor, k: int) -> torch.Tensor:
    n = x.numel()
    if k <= 0:
        return x
    if k >= n:
        return torch.zeros_like(x)
    return F.pad(x[:n - k], (k, 0), value=False)


def build_gutter_tables(tok, canon):
    """Builds canonical token keys, 4-way cross-surface emissions, and causal gutter flags."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    gut = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    is_nl_sp = torch.zeros(V, dtype=torch.bool)
    is_digits = torch.zeros(V, dtype=torch.bool)
    is_tab_ind = torch.zeros(V, dtype=torch.bool)

    mr = tok.mergeable_ranks
    for b, i in mr.items():
        if _RE_NL_SP.match(b):
            is_nl_sp[i] = True
        if len(b) >= 1 and all(48 <= ch <= 57 for ch in b):
            is_digits[i] = True
        if _RE_TAB_IND.match(b):
            is_tab_ind[i] = True
            nl_b = b"\n" + b[1:]
            esc_nl_b = b"\\n" + b[1:]
            gut[i] = mr.get(esc_nl_b, i)
            if nl_b in mr:
                keys[i] = int(canon[mr[nl_b]])
        elif _RE_ESC_NL_IND.match(b):
            idx_n = b.find(b"\\n")
            ind = b[idx_n + 2:]
            raw_nl_b = b"\n" + ind
            gut[i] = mr.get(raw_nl_b, i)
            if raw_nl_b in mr:
                keys[i] = int(canon[mr[raw_nl_b]])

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

    emissions = torch.stack((raw, esc, flip, gut), dim=0)
    flags = torch.stack((is_nl_sp, is_digits, is_tab_ind), dim=0)
    return keys, emissions, flags


def compute_causal_gutter_prev(ids: torch.Tensor, doc_keep: torch.Tensor, flags: torch.Tensor):
    """Strictly causal vectorized predecessor index skipping `cat -n` `[\\n + spaces][digits]{0..3}` before `\\t<indent>`.

    At position `t`, inspects ONLY `ids[max(0, t-4) : t+1]` and `doc_keep[:t+1]` (`causal_max_diff == 0.0`).
    Returns `(prev_idx [N], doc_id [N])` where `prev_idx[t] == -1` at document starts.
    """
    ids_1d = ids.reshape(-1)
    N = ids_1d.numel()
    dev = ids_1d.device
    if N == 0:
        z = torch.empty((0,), dtype=torch.long, device=dev)
        return z, z

    idx = torch.arange(N, device=dev, dtype=torch.long)
    dk = doc_keep.reshape(-1).to(torch.bool)
    if N == 1:
        starts = torch.ones((1,), dtype=torch.bool, device=dev)
    else:
        starts = torch.cat([torch.ones((1,), dtype=torch.bool, device=dev), ~dk[1:]], dim=0)

    doc_start = torch.where(starts, idx, 0).cummax(0).values
    doc_id = starts.to(torch.long).cumsum(0) - 1
    p1 = torch.where(idx > doc_start, idx - 1, -1)

    nl = flags[0].index_select(0, ids_1d)
    dg = flags[1].index_select(0, ids_1d)
    ti = flags[2].index_select(0, ids_1d)

    nl_m1 = _shift_right_bool(nl, 1)
    nl_m2 = _shift_right_bool(nl, 2)
    nl_m3 = _shift_right_bool(nl, 3)
    nl_m4 = _shift_right_bool(nl, 4)
    dg_m1 = _shift_right_bool(dg, 1)
    dg_m2 = _shift_right_bool(dg, 2)
    dg_m3 = _shift_right_bool(dg, 3)

    m1 = ti & (idx - 1 >= doc_start) & nl_m1
    m2 = ti & (~m1) & (idx - 2 >= doc_start) & dg_m1 & nl_m2
    m3 = ti & (~m1) & (~m2) & (idx - 3 >= doc_start) & dg_m1 & dg_m2 & nl_m3
    m4 = ti & (~m1) & (~m2) & (~m3) & (idx - 4 >= doc_start) & dg_m1 & dg_m2 & dg_m3 & nl_m4

    cand = p1
    cand = torch.where(m1, torch.where(idx - 2 >= doc_start, idx - 2, -1), cand)
    cand = torch.where(m2, torch.where(idx - 3 >= doc_start, idx - 3, -1), cand)
    cand = torch.where(m3, torch.where(idx - 4 >= doc_start, idx - 4, -1), cand)
    cand = torch.where(m4, torch.where(idx - 5 >= doc_start, idx - 5, -1), cand)
    return cand, doc_id


class SessionPointer(nn.Module):
    """Causal multi-emission pointer over session history with gutter-collapsed `(1,2,3,4,6,10)`-gram keys."""

    ORDERS = (1, 2, 3, 4, 6, 10)

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, flags: torch.Tensor, use_gutter_skip: bool = True):
        super().__init__()
        num_experts = int(emissions.shape[0])
        self.num_experts = num_experts
        self.use_gutter_skip = bool(use_gutter_skip)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.register_buffer("flags", flags.to(torch.bool))

        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 10 + num_experts))
        self.mix = nn.Sequential(nn.Linear(64 + 4 + num_experts, 32), nn.SiLU(), nn.Linear(32, 1 + num_experts))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = [2.0, 1.5, 1.0, 1.0, 1.0, 1.0, 0.2, 0.1, 0.1, 0.0] + [0.0] * num_experts
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        default_mix = [2.0, 0.0, -1.0, -2.0, -1.5][: 1 + num_experts]
        if len(default_mix) < 1 + num_experts:
            default_mix += [-2.0] * (1 + num_experts - len(default_mix))
        self.mix[-1].bias.data.copy_(torch.tensor(default_mix, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, doc_keep: torch.Tensor = None, eos_id: int = -1):
        T = ids.numel()
        dev = ids.device
        if doc_keep is None:
            if eos_id >= 0 and T > 1:
                doc_keep = torch.cat([torch.zeros((1,), dtype=torch.bool, device=dev), ids[:-1] != eos_id], dim=0)
            else:
                doc_keep = torch.ones((T,), dtype=torch.bool, device=dev)
                if T > 0:
                    doc_keep[0] = False

        if self.use_gutter_skip:
            p1, doc_id = compute_causal_gutter_prev(ids, doc_keep, self.flags)
        else:
            idx = torch.arange(T, device=dev, dtype=torch.long)
            dk = doc_keep.reshape(-1).to(torch.bool)
            starts = torch.ones((1,), dtype=torch.bool, device=dev) if T == 1 else torch.cat(
                [torch.ones((1,), dtype=torch.bool, device=dev), ~dk[1:]], dim=0
            )
            doc_start = torch.where(starts, idx, 0).cummax(0).values
            doc_id = starts.to(torch.long).cumsum(0) - 1
            p1 = torch.where(idx > doc_start, idx - 1, -1)

        hf = h.float()
        kh = self.key(hf)
        p1_safe = p1.clamp_min(0)
        kh_prev = kh.index_select(0, p1_safe) * (p1 >= 0).unsqueeze(-1).to(kh.dtype)
        z = F.normalize(self.valkey(hf) + kh_prev, dim=-1).to(h.dtype)

        c = self.canon.index_select(0, ids)
        max_ord = max(self.ORDERS)
        ps = [torch.arange(T, device=dev, dtype=torch.long)]
        for _ in range(max_ord - 1):
            prev = ps[-1]
            ps.append(torch.where(prev >= 0, p1.index_select(0, prev.clamp_min(0)), -1))

        hash_pairs = []
        mask63 = 0x7FFFFFFFFFFFFFFF
        for n in self.ORDERS:
            u = torch.zeros_like(c)
            for lag in range(n):
                pk = ps[lag]
                u = (u * 1000003 + c.index_select(0, pk.clamp_min(0)) + 1) & mask63
            valid_q = ps[n - 1] >= 0
            hq = torch.where(valid_q, u, -1)
            cand_valid = (p1 >= 0) & valid_q.index_select(0, p1_safe)
            hc = torch.where(cand_valid, u.index_select(0, p1_safe), -2)
            hash_pairs.append((hq, hc))

        return z, hash_pairs, self.emissions.index_select(1, ids), doc_id

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target: torch.Tensor = None):
        keys, hash_pairs, emissions, doc_id = state
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        f = self.controls[-1](F.silu(u))
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (12.0 + 8.0 * f[:, 9:10].tanh())

        j = torch.arange(ids.numel(), device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        valid_pair = (lag >= 0) & same_doc

        for i, (hq_n, hc_n) in enumerate(hash_pairs):
            same = (hq_n.index_select(0, pos)[:, None] == hc_n[None, :]) & valid_pair
            s = s + f[:, i:i + 1] * same

        s = s - F.softplus(f[:, 6:7]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lsm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lsm.amax(1, keepdim=True)
        lm_ent = -(lm_lsm.exp() * lm_lsm).sum(1, keepdim=True)
        features = [F.silu(u), lm_top, lm_ent]
        experts = []

        for i in range(self.num_experts):
            emit = emissions[i]
            sim = s + torch.sigmoid(f[:, 10 + i:11 + i]) * lm_lsm[:, emit]
            sim = sim.masked_fill(~valid_pair, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm_lsm[:, emit]).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm_lsm).scatter_add_(1, emit.expand(pos.numel(), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lsm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())

        base = lm_lsm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter < 0 or leave < 0:
        return torch.empty((0,), dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.numel() + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_cond = (ids == leave) | (ids == eot) if eot >= 0 else (ids == leave)
    end = torch.where(end_cond, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()
