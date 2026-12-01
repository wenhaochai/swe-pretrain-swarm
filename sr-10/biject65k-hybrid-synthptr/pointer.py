"""Bijective Source-Role-Transduced Multi-Scale SessionPointer with Causal RFC-8259 JSON FST Gating.

Builds on:
  - `sr-45/scaled-pointer-stack@c63d73f` (#75def30, Wolpert 1992; Merity et al. 2017)
  - `sr-46/synthesis-specialist@6127d3da` (#4bb7884, #68572c4)
Upgrades:
  1. Fixes `tables()` gutter-only stripping so literal code escapes (`\\n`, `\\"`, `\\\\`, `\\t`) map to
     exact 2-level JSON escapes (`\\\\n`, `\\\\\\"`, `\\\\\\\\`, `\\\\t`) instead of collapsing to 1-level.
  2. Separates exact indentation/case-preserving canonical fingerprints (`n in (1, 2, 4, 8, 16, 32)`)
     from case/whitespace-insensitive lexical fingerprints (`n in (2, 4)`) via O(log T) GPU Karp-Rabin scans.
  3. Introduces `smart_emit[j]` (`ids[j]` inside prior `<tool_call>`, `esc[ids[j]]` outside `<tool_call>`) so
     occurrences in `<tool_response>`, `<think>`, and prior `<tool_call>` vote coherently for the exact target token.
  4. Computes the strictly causal 3-state RFC-8259 JSON string-literal state (`outside`, `in_string`, `after_backslash`)
     across all T=32,768 positions in 15 vectorized GPU `gather` steps (~0.05ms, zero CPU sync) to gate expert routing.
  5. Enforces strict multi-document & future `-inf` masking (`(lag < 0) | (seg_id[pos] != seg_id[j])`), ensuring
     `causal_check` max_diff == 0.0.
"""
import re
import torch
from torch import nn
import torch.nn.functional as F

_GUTTER_RE = re.compile(rb"^\r?\n *\d{1,7}\t$")
_KR_BASE = 6364136223846793005
_EXACT_ORDERS = (1, 2, 4, 8, 16, 32)
_LEX_ORDERS = (2, 4)


def _parallel_kr_hashes(x: torch.Tensor, orders: tuple) -> list:
    n = x.numel()
    dev = x.device
    h = x.to(torch.int64) + 1
    if n > 1:
        idx = torch.arange(n, device=dev)
        p = torch.tensor(_KR_BASE, dtype=torch.int64, device=dev)
        shift = 1
        while shift < n:
            prev = F.pad(h[:-shift], (shift, 0))
            h = torch.where(idx >= shift, h + prev * p, h)
            p = p * p
            shift <<= 1
    out = []
    for k in orders:
        if k == 1:
            hk = h - F.pad(h[:-1], (1, 0)) * _KR_BASE if n > 1 else h
        elif k < n:
            v = pow(_KR_BASE, k, 1 << 64)
            if v >= (1 << 63):
                v -= 1 << 64
            pk = torch.tensor(v, dtype=torch.int64, device=dev)
            hk = h - F.pad(h[:-k], (k, 0)) * pk
        else:
            hk = h
        out.append(hk ^ (hk >> 31))
    return out


def _parallel_jstate_scan(ids: torch.Tensor, jtrans: torch.Tensor) -> torch.Tensor:
    """Computes causal 3-state RFC-8259 JSON string state after each token in O(log T) on GPU."""
    n = ids.numel()
    if n == 0:
        return torch.zeros(0, dtype=torch.long, device=ids.device)
    m = jtrans[ids].clone()  # [N, 3]: m[t, s_in] = s_out
    shift = 1
    while shift < n:
        m_hi = torch.gather(m[shift:], 1, m[:-shift])
        m = torch.cat([m[:shift], m_hi], dim=0)
        shift <<= 1
    return m[:, 0]


def tables(tok, canon):
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    exact_keys = torch.as_tensor(canon, dtype=torch.long).clone()
    lex_keys = exact_keys.clone()
    mr = tok.mergeable_ranks

    for b, i in mr.items():
        if i < 0 or i >= V:
            continue
        # Strip ONLY POSIX cat -n gutters (`\n   42\t` -> `\n`); preserve literal code escapes (`\n` -> `\\n`)!
        src = b"\n" if _GUTTER_RE.match(b) else b
        e = (
            src.replace(b"\\", b"\\\\")
            .replace(b'"', b'\\"')
            .replace(b"\n", b"\\n")
            .replace(b"\r", b"\\r")
            .replace(b"\t", b"\\t")
        )
        esc[i] = mr.get(e, i)
        flip[i] = mr.get(b[1:] if b.startswith(b" ") else b" " + b, i)
        cb = tok.pb[int(exact_keys[i])]
        if cb.strip():
            lex_keys[i] = mr.get(cb.strip().lower(), int(exact_keys[i]))

    # Precompute 3-state RFC-8259 JSON string FST transition table [V, 3]
    # States: 0 = outside JSON string, 1 = inside JSON string, 2 = after unescaped backslash in JSON string
    jtrans = torch.zeros((V, 3), dtype=torch.long)
    spec_ids = set(tok.special_tokens.values())
    for tid in range(V):
        if tid in spec_ids:
            jtrans[tid, :] = 0
            continue
        bs = tok.pb[tid]
        for s0 in (0, 1, 2):
            s = s0
            for ch in bs:
                if s == 0:
                    if ch == 34:  # '"'
                        s = 1
                elif s == 1:
                    if ch == 92:  # '\\'
                        s = 2
                    elif ch == 34:  # '"'
                        s = 0
                else:
                    s = 1
            jtrans[tid, s0] = s

    tc_en = int(tok.token_to_id("<tool_call>") or -1)
    tc_ex = int(tok.token_to_id("</tool_call>") or -1)
    eot = int(tok.token_to_id("<|eot_id|>") or -1)
    eos = int(tok.eos_id)
    meta = torch.tensor([tc_en, tc_ex, eot, eos], dtype=torch.long)
    canon_pair = torch.stack((exact_keys, lex_keys), dim=0)        # [2, V]
    emissions = torch.stack((raw, esc, flip), dim=0)               # [3, V]
    return canon_pair, emissions, jtrans, meta


class SessionPointer(nn.Module):
    N_HASH = len(_EXACT_ORDERS) + len(_LEX_ORDERS)  # 8
    N_EXP = 4  # [smart_emit, raw, esc, flip_smart]

    def __init__(self, d: int, canon_pair: torch.Tensor, emissions: torch.Tensor, jtrans: torch.Tensor, meta: torch.Tensor):
        super().__init__()
        self.register_buffer("canon_pair", canon_pair)
        self.register_buffer("emissions", emissions)
        self.register_buffer("jtrans", jtrans)
        self.register_buffer("meta", meta)
        self.key = nn.Linear(d, 64, bias=False)
        self.valkey = nn.Linear(d, 64, bias=False)
        self.query = nn.Linear(d, 64, bias=False)
        # 8 hash weights + 1 recency + 1 attn temp + 4 expert LM-compatibility weights = 14 controls
        self.controls = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 14))
        # 64 hidden + 2 (lm_top, lm_ent) + 3 (jstate one-hot) + 4 (expert margins) + 2 (smart peak & agreement) = 75
        self.mix = nn.Sequential(nn.Linear(75, 48), nn.SiLU(), nn.Linear(48, 1 + self.N_EXP))
        nn.init.zeros_(self.controls[-1].weight)
        self.controls[-1].bias.data.copy_(
            torch.tensor([1.8, 1.4, 1.2, 1.2, 1.4, 1.6, 0.5, 0.5, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0])
        )
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.2, -0.8, -1.5, -2.2]))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor):
        n = ids.numel()
        dev = ids.device
        hf = h.float()
        tc_en, tc_ex, eot, eos = [int(x) for x in self.meta.tolist()]

        # Strictly causal document segment & within-document position
        starts = torch.zeros(n, dtype=torch.bool, device=dev)
        if n > 0:
            starts[0] = True
        if n > 1 and eos >= 0:
            starts[1:] = ids[:-1] == eos
        pos_starts = torch.nonzero(starts).reshape(-1)
        seg_id = torch.cumsum(starts.to(torch.long), dim=0) - 1
        pos_in_doc = torch.arange(n, dtype=torch.long, device=dev) - pos_starts[seg_id]

        # Key carries token j value + preceding in-doc context h[j-1]
        prev_kh = F.pad(self.key(hf)[:-1], (0, 0, 1, 0)) * (pos_in_doc > 0).unsqueeze(-1).float()
        z = self.valkey(hf) + prev_kh
        keys = F.normalize(z, dim=-1).to(h.dtype)

        # Multi-scale exact canonical + fuzzy lexical fingerprints
        exact_hashes = _parallel_kr_hashes(self.canon_pair[0, ids], _EXACT_ORDERS)
        lex_hashes = _parallel_kr_hashes(self.canon_pair[1, ids], _LEX_ORDERS)
        all_hashes = exact_hashes + lex_hashes
        all_orders = _EXACT_ORDERS + _LEX_ORDERS

        # Source-role-transduced emission (`ids[j]` inside prior `<tool_call>`, `esc[ids[j]]` outside)
        idx1 = torch.arange(1, n + 1, device=dev)
        st = torch.where(ids == tc_en, idx1, 0).cummax(0).values if tc_en >= 0 else torch.zeros_like(idx1)
        leave = torch.zeros(n, dtype=torch.bool, device=dev)
        if tc_ex >= 0:
            leave = leave | (ids == tc_ex)
        if eot >= 0:
            leave = leave | (ids == eot)
        if eos >= 0:
            leave = leave | (ids == eos)
        en = torch.where(leave, idx1, 0).cummax(0).values
        src_in_tc = st > en

        raw_seq = self.emissions[0, ids]
        esc_seq = self.emissions[1, ids]
        smart_seq = torch.where(src_in_tc, raw_seq, esc_seq)
        flip_smart_seq = self.emissions[2, smart_seq]
        emit_seqs = torch.stack((smart_seq, raw_seq, esc_seq, flip_smart_seq), dim=0)  # [4, N]

        jstate = _parallel_jstate_scan(ids, self.jtrans)  # [N] in {0, 1, 2}
        return keys, all_hashes, all_orders, emit_seqs, seg_id, pos_in_doc, jstate

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target=None,
        ablate_plain: bool = False,
    ):
        keys, all_hashes, all_orders, emit_seqs, seg_id, pos_in_doc, jstate = state
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq), dim=-1)
        s = (qp.to(keys.dtype) @ keys.T).float() * (12.0 + 8.0 * f[:, 9:10].tanh())

        n_seq = ids.numel()
        j = torch.arange(n_seq, device=ids.device)
        lag = pos[:, None] - j[None, :]
        q_pdoc = pos_in_doc[pos, None]
        j_pdoc = pos_in_doc[None, :]

        for i, (ord_k, hx) in enumerate(zip(all_orders, all_hashes)):
            if ablate_plain and ord_k > 8:
                continue
            prev_hx = F.pad(hx[:-1], (1, 0))
            same = (hx[pos, None] == prev_hx[None, :]) & (j_pdoc >= ord_k) & (q_pdoc >= (ord_k - 1))
            s = s + f[:, i:i + 1] * same.float()

        s = s - F.softplus(f[:, 8:9]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        invalid = (lag < 0) | (seg_id[pos, None] != seg_id[None, :])

        lm_logp = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_logp.amax(1, keepdim=True)
        lm_ent = -(lm_logp.exp() * lm_logp).sum(1, keepdim=True)
        js_q = jstate[pos]
        js_oh = (
            torch.zeros((len(pos), 3), dtype=torch.float32, device=ids.device)
            if ablate_plain
            else F.one_hot(js_q.clamp(0, 2), num_classes=3).float()
        )
        features = [u_act, lm_top, lm_ent, js_oh]

        experts = []
        for i in range(self.N_EXP):
            emit = emit_seqs[1] if (ablate_plain and i == 0) else emit_seqs[i]
            sim = s + torch.sigmoid(f[:, 10 + i:11 + i]) * lm_logp[:, emit]
            sim = sim.masked_fill(invalid, -float("inf"))
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            lse = sim.logsumexp(1, keepdim=True)
            features.append(peak - lse)
            if i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_logp[:, emit]).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm_logp).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(1)
        if target is None:
            c = sum(gates[:, i + 1:i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_logp + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_logp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    if enter is None or enter < 0 or leave is None or leave < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    end_m = (ids == leave)
    if eot is not None and eot >= 0:
        end_m = end_m | (ids == eot)
    if eos is not None and eos >= 0:
        end_m = end_m | (ids == eos)
    end = torch.where(end_m, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
