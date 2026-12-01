"""Dual-Depth Gutter-Skipping + Exact Multi-Scale SessionPointer (`d_ptr=96`, 6 emissions, 10 prefix orders).

Combines:
  1. Dual-depth U-Net hidden state conditioning `[rms_norm(h_final), rms_norm(h_mid)]` (gracefully degrading to
     `[hf, hf]` if `h_mid is None`).
  2. 7 gutter-collapsed canonical prefix orders `(1, 2, 3, 4, 6, 10, 16)` via `compute_causal_gutter_prev`
     (skipping `cat -n` `[\\n + spaces][digits]{0..3}` before `\\t<indent>`).
  3. 3 exact raw-token prefix orders `(1, 2, 4)` preserving case and exact whitespace indentation.
  4. 6 deterministic cross-surface transduction channels: `(raw, esc_exact, esc_canon, unesc, flip, gut)`.
  5. Strict `<eos>` document-boundary isolation (`causal_max_diff == 0.0`).
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

_RE_NL_SP = re.compile(rb"^[\r\n]+ *$")
_RE_TAB_IND = re.compile(rb"^\t[\t ]*$")
_RE_ESC_NL_IND = re.compile(rb"^ ?(?:\\r)?\\n[\t ]*$")

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4)


def _shift_right_bool(x: torch.Tensor, k: int) -> torch.Tensor:
    n = x.numel()
    if k <= 0:
        return x
    if k >= n:
        return torch.zeros_like(x)
    return F.pad(x[:n - k], (k, 0), value=False)


def _json_escape_bytes(src: bytes) -> bytes:
    return (
        src.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unescape_bytes(src: bytes) -> bytes:
    if b"\\" not in src:
        return src
    return (
        src.replace(b"\\n", b"\n")
        .replace(b"\\r", b"\r")
        .replace(b"\\t", b"\t")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def build_gutter_tables(tok, canon):
    """Builds canonical token keys, 6-way cross-surface emissions `(raw, esc_exact, esc_canon, unesc, flip, gut)`,
    and causal `cat -n` gutter flags.
    """
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc_exact = raw.clone()
    esc_canon = raw.clone()
    unesc = raw.clone()
    flip = raw.clone()
    gut = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    is_nl_sp = torch.zeros(V, dtype=torch.bool)
    is_digits = torch.zeros(V, dtype=torch.bool)
    is_tab_ind = torch.zeros(V, dtype=torch.bool)

    mr = getattr(tok, "mergeable_ranks", None)
    pb = getattr(tok, "pb", None)
    if mr is not None and pb is not None:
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
                if nl_b in mr and mr[nl_b] < len(canon):
                    keys[i] = int(canon[mr[nl_b]])
            elif _RE_ESC_NL_IND.match(b):
                idx_n = b.find(b"\\n")
                ind = b[idx_n + 2:]
                raw_nl_b = b"\n" + ind
                gut[i] = mr.get(raw_nl_b, i)
                if raw_nl_b in mr and mr[raw_nl_b] < len(canon):
                    keys[i] = int(canon[mr[raw_nl_b]])

            e_raw = _json_escape_bytes(b)
            esc_exact[i] = mr.get(e_raw, i)

            c_id = int(keys[i]) if i < len(keys) else i
            src_c = pb[c_id] if 0 <= c_id < len(pb) else b
            e_can = _json_escape_bytes(src_c)
            esc_canon[i] = mr.get(e_can, int(esc_exact[i].item()))

            u_raw = _json_unescape_bytes(b)
            unesc[i] = mr.get(u_raw, i)

            flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
            if src_c.strip():
                keys[i] = mr.get(src_c.strip().lower(), c_id)

    emissions = torch.stack((raw, esc_exact, esc_canon, unesc, flip, gut), dim=0)
    flags = torch.stack((is_nl_sp, is_digits, is_tab_ind), dim=0)
    return keys, emissions, flags


def compute_causal_gutter_prev(ids: torch.Tensor, doc_keep: torch.Tensor, flags: torch.Tensor):
    """Strictly causal vectorized predecessor index skipping `cat -n` `[\\n + spaces][digits]{0..3}` before `\\t<indent>`.

    At position `t`, inspects ONLY `ids[max(0, t-4) : t+1]` and `doc_keep[:t+1]` (`causal_max_diff == 0.0`).
    Returns `(prev_gutter_idx [N], prev_raw_idx [N], doc_id [N])` where `-1` marks document starts.
    """
    ids_1d = ids.reshape(-1)
    N = ids_1d.numel()
    dev = ids_1d.device
    if N == 0:
        z = torch.empty((0,), dtype=torch.long, device=dev)
        return z, z, z

    idx = torch.arange(N, device=dev, dtype=torch.long)
    dk = doc_keep.reshape(-1).to(torch.bool)
    if N == 1:
        starts = torch.ones((1,), dtype=torch.bool, device=dev)
    else:
        starts = torch.cat([torch.ones((1,), dtype=torch.bool, device=dev), ~dk[1:]], dim=0)

    doc_start = torch.where(starts, idx, 0).cummax(0).values
    doc_id = starts.to(torch.long).cumsum(0) - 1
    p1_raw = torch.where(idx > doc_start, idx - 1, -1)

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

    cand = p1_raw
    cand = torch.where(m1, torch.where(idx - 2 >= doc_start, idx - 2, -1), cand)
    cand = torch.where(m2, torch.where(idx - 3 >= doc_start, idx - 3, -1), cand)
    cand = torch.where(m3, torch.where(idx - 4 >= doc_start, idx - 4, -1), cand)
    cand = torch.where(m4, torch.where(idx - 5 >= doc_start, idx - 5, -1), cand)
    return cand, p1_raw, doc_id


def _build_chain_hash_pairs(seq_ids: torch.Tensor, p1: torch.Tensor, orders, T: int, dev: torch.device):
    """Builds `(hq_n, hc_n)` rolling 63-bit hash pairs along a causal predecessor chain `p1`."""
    if T == 0:
        return [(torch.empty((0,), dtype=torch.long, device=dev), torch.empty((0,), dtype=torch.long, device=dev)) for _ in orders]
    max_ord = max(orders)
    p1_safe = p1.clamp_min(0)
    ps = [torch.arange(T, device=dev, dtype=torch.long)]
    for _ in range(max_ord - 1):
        prev = ps[-1]
        ps.append(torch.where(prev >= 0, p1.index_select(0, prev.clamp_min(0)), -1))

    pairs = []
    mask63 = 0x7FFFFFFFFFFFFFFF
    c64 = seq_ids.to(torch.long)
    for n in orders:
        u = torch.zeros_like(c64)
        for lag in range(n):
            pk = ps[lag]
            u = (u * 1000003 + c64.index_select(0, pk.clamp_min(0)) + 1) & mask63
        valid_q = ps[n - 1] >= 0
        hq = torch.where(valid_q, u, -1)
        cand_valid = (p1 >= 0) & valid_q.index_select(0, p1_safe)
        hc = torch.where(cand_valid, u.index_select(0, p1_safe), -2)
        pairs.append((hq, hc))
    return pairs


class SessionPointer(nn.Module):
    """Dual-depth (`[h_final, h_mid]`) multi-scale session pointer with 7 gutter-collapsed canonical orders,
    3 exact case/indent orders, and 6 transduction emission channels.
    """

    CANON_ORDERS = CANON_ORDERS
    EXACT_ORDERS = EXACT_ORDERS

    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        flags: torch.Tensor,
        use_gutter_skip: bool = True,
        d_ptr: int = 96,
    ):
        super().__init__()
        self.d = int(d)
        self.d_ptr = int(d_ptr)
        num_experts = int(emissions.shape[0])
        self.num_experts = num_experts
        self.use_gutter_skip = bool(use_gutter_skip)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.register_buffer("flags", flags.to(torch.bool))

        in_dim = 2 * self.d
        self.key = nn.Linear(in_dim, self.d_ptr, bias=False)
        self.valkey = nn.Linear(in_dim, self.d_ptr, bias=False)
        self.query = nn.Linear(in_dim, self.d_ptr, bias=False)

        n_ord = len(self.CANON_ORDERS) + len(self.EXACT_ORDERS)  # 7 + 3 = 10
        self.n_ord = n_ord
        n_ctrl = n_ord + 2 + num_experts  # 10 orders + recency + temp + num_experts LM-prior gates
        self.controls = nn.Sequential(
            nn.Linear(in_dim, self.d_ptr),
            nn.SiLU(),
            nn.Linear(self.d_ptr, n_ctrl),
        )
        # Features: u_hid (d_ptr) + lm_top (1) + lm_ent (1) + per-expert peak_gap (num_experts) + 3 summary stats
        n_feat = self.d_ptr + 2 + num_experts + 3
        self.mix = nn.Sequential(
            nn.Linear(n_feat, 48),
            nn.SiLU(),
            nn.Linear(48, 1 + num_experts),
        )

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = (
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 1.2]  # 7 gutter-collapsed canonical orders (1,2,3,4,6,10,16)
            + [0.5, 0.5, 0.6]                      # 3 exact orders (1,2,4)
            + [0.2, 0.0]                           # log-lag recency slope, cosine temp
            + [0.0] * num_experts                  # per-expert LM-prior logit gates
        )
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))

        nn.init.zeros_(self.mix[-1].weight)
        default_mix = [2.2, 0.0, -0.8, -0.8, -1.8, -2.0, -1.5][: 1 + num_experts]
        if len(default_mix) < 1 + num_experts:
            default_mix += [-2.0] * (1 + num_experts - len(default_mix))
        self.mix[-1].bias.data.copy_(torch.tensor(default_mix, dtype=torch.float32))

    def _fuse_states(self, h_final: torch.Tensor, h_mid: torch.Tensor = None) -> torch.Tensor:
        hf = F.rms_norm(h_final.float(), (self.d,), eps=1e-5)
        hm = hf if h_mid is None else F.rms_norm(h_mid.float(), (self.d,), eps=1e-5)
        return torch.cat((hf, hm), dim=-1)

    def prepare(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        doc_keep: torch.Tensor = None,
        eos_id: int = -1,
        h_mid: torch.Tensor = None,
    ):
        T = ids.numel()
        dev = ids.device
        if doc_keep is None:
            if eos_id >= 0 and T > 1:
                doc_keep = torch.cat([torch.zeros((1,), dtype=torch.bool, device=dev), ids[:-1] != eos_id], dim=0)
            else:
                doc_keep = torch.ones((T,), dtype=torch.bool, device=dev)
                if T > 0:
                    doc_keep[0] = False

        p1_gut, p1_raw, doc_id = compute_causal_gutter_prev(ids, doc_keep, self.flags)
        p1_can = p1_gut if self.use_gutter_skip else p1_raw

        h_cat = self._fuse_states(h, h_mid)
        kh = self.key(h_cat)
        p1_safe = p1_can.clamp_min(0)
        if T > 0:
            kh_prev = kh.index_select(0, p1_safe) * (p1_can >= 0).unsqueeze(-1).to(kh.dtype)
            z = F.normalize(self.valkey(h_cat) + kh_prev, dim=-1).to(h.dtype)
        else:
            z = kh.to(h.dtype)

        c = self.canon.index_select(0, ids)
        canon_pairs = _build_chain_hash_pairs(c, p1_can, self.CANON_ORDERS, T, dev)
        exact_pairs = _build_chain_hash_pairs(ids, p1_raw, self.EXACT_ORDERS, T, dev)
        hash_pairs = canon_pairs + exact_pairs
        return z, h_cat, hash_pairs, self.emissions.index_select(1, ids), doc_id

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: torch.Tensor = None,
    ):
        keys, h_cat, hash_pairs, emissions, doc_id = state
        hq = h_cat.index_select(0, pos)
        u_hid = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_hid)

        no = self.n_ord
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp @ keys.float().T) * (14.0 + 8.0 * f[:, no + 1 : no + 2].tanh())

        j = torch.arange(ids.numel(), device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        valid_pair = (lag >= 0) & same_doc

        for i, (hq_n, hc_n) in enumerate(hash_pairs):
            same = (hq_n.index_select(0, pos)[:, None] == hc_n[None, :]) & valid_pair
            s = s + f[:, i : i + 1] * same

        s = s - F.softplus(f[:, no : no + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        lm_lsm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lsm.amax(1, keepdim=True)
        lm_ent = -(lm_lsm.exp() * lm_lsm).sum(1, keepdim=True)
        features = [u_hid, lm_top, lm_ent]
        experts = []

        for i in range(self.num_experts):
            emit = emissions[i]
            lm_emit = lm_lsm[:, emit]
            sim = s + torch.sigmoid(f[:, no + 2 + i : no + 3 + i]) * lm_emit
            sim = sim.masked_fill(~valid_pair, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(1, keepdim=True))
            elif i == min(2, self.num_experts - 1):
                features.append((w * lm_emit).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_lsm).scatter_add_(1, emit.expand(pos.numel(), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lsm + gates[:, :1].clamp_min(1e-15).log(), c_prob.clamp_min(1e-38).log())

        base = lm_lsm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int) -> torch.Tensor:
    if enter < 0 or leave < 0 or ids.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.numel() + 1, device=ids.device, dtype=torch.long)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_cond = (ids == leave) | (ids == eot) if eot >= 0 else (ids == leave)
    end = torch.where(end_cond, idx, 0).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()
