"""SessionPointer V3: 2-Head Semantic + Gutter-Coalesced 7-Gram Canonical Copy Mixture.

Builds on and cites `sr-45/scaled-pointer-stack@336b80fc`, `sr-46/synthesis-specialist`,
and `sr-66/exp02-scaled-352m-swa-trunktta3ts`, adding:
  1. Strictly causal ancestor-pointer `[gutter, indent] -> \n + indent` 2-to-1 canonical hash
     coalescing and dynamic `\n + indent -> \\n + indent` escape emission so `cat -n` file views
     match JSON `tool_args` edits across every indented line break (`n = 1..12`).
  2. Strict `<eos>` intra-document segment masking (`Zhao et al. 2024`) in both ancestor hashes,
     semantic `key(h[prev_idx])` shifts, and candidate retrieval masks.
  3. 4 emission experts (`raw`, `esc` + coalesced gutter-indent, `flip` space-toggle,
     `conj` unescape/double-escape) conditioned on `PlanRolloutCopyRouter` log-probabilities.
  4. L2-resident chunked query evaluation (`pos_chunk=256`) for both training and inference.
"""
import re

import torch
from torch import nn
import torch.nn.functional as F

NGRAM_LAGS = (1, 2, 3, 4, 6, 8, 12)
_MAX_LAG = max(NGRAM_LAGS)
_RE_GUTTER_BYTES = re.compile(rb"^[\r\n]+ *\d{1,6}\t$")


def _escape_once(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def tables(tok, canon):
    """Construct vocabulary-only canonical, gutter-coalescing, and 4-expert emission LUTs."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    conj = raw.clone()
    keys = torch.as_tensor(canon, dtype=torch.long).clone()
    gutter_mask = torch.zeros(V, dtype=torch.bool)
    nl_indent_canon = torch.full((V,), -1, dtype=torch.long)
    nl_indent_esc = torch.full((V,), -1, dtype=torch.long)

    specials_set = set(getattr(tok, "special_tokens", {}).values())
    mr = getattr(tok, "mergeable_ranks", {})
    pb = getattr(tok, "pb", None)
    if not mr or pb is None:
        return keys, torch.stack((raw, esc, flip, conj)), gutter_mask, nl_indent_canon, nl_indent_esc

    # Pass 1: build canonical case-folded keys so `nl_indent_canon` reads finalized `keys`
    for b, idx in mr.items():
        i = int(idx)
        if i < 0 or i >= V or i in specials_set:
            continue
        c_id = int(canon[i])
        src = pb[c_id] if 0 <= c_id < len(pb) else b
        if src.strip():
            keys[i] = int(mr.get(src.strip().lower(), c_id))
        else:
            keys[i] = c_id

    # Pass 2: build 4 emission experts + `[gutter, indent]` coalescing LUTs
    for b, idx in mr.items():
        i = int(idx)
        if i < 0 or i >= V or i in specials_set or not b:
            continue
        c_id = int(canon[i])
        src = pb[c_id] if 0 <= c_id < len(pb) else b
        e1 = _escape_once(src)
        esc_id = int(mr.get(e1, i))
        esc[i] = esc_id
        flip[i] = int(mr.get(b[1:] if b.startswith(b" ") else b" " + b, i))
        if c_id != i and 0 <= c_id < V and c_id not in specials_set:
            # `i` is already escaped (e.g. `\\n    `): conjugate expert emits unescaped raw `c_id`
            conj[i] = c_id
        else:
            # `i` is raw: conjugate expert emits double-escaped token if in vocab, else single-escaped
            e2 = _escape_once(e1)
            conj[i] = int(mr.get(e2, esc_id))

        if _RE_GUTTER_BYTES.match(b) is not None:
            gutter_mask[i] = True
        elif all(ch in (32, 9) for ch in b):
            comb_raw = mr.get(b"\n" + b, -1)
            if 0 <= comb_raw < V and comb_raw not in specials_set:
                nl_indent_canon[i] = int(keys[comb_raw])
            comb_esc = mr.get(b"\\n" + b, -1)
            if 0 <= comb_esc < V and comb_esc not in specials_set:
                nl_indent_esc[i] = int(comb_esc)

    emissions = torch.stack((raw, esc, flip, conj), dim=0)
    return keys, emissions, gutter_mask, nl_indent_canon, nl_indent_esc


class SessionPointer(nn.Module):
    """4-expert (`raw`, `esc`, `flip`, `conj`) causal pointer head over all intra-session context."""

    def __init__(
        self,
        d: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        gutter_mask: torch.Tensor = None,
        nl_indent_canon: torch.Tensor = None,
        nl_indent_esc: torch.Tensor = None,
        n_heads: int = 2,
        head_dim: int = 64,
        eos_id: int = -1,
    ):
        super().__init__()
        self.n_heads = int(n_heads)
        self.head_dim = int(head_dim)
        self.eos_id = int(eos_id)
        self.n_experts = int(emissions.shape[0])
        hd_tot = self.n_heads * self.head_dim
        V = int(canon.shape[0])

        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.register_buffer(
            "gutter_mask",
            gutter_mask.to(torch.bool) if gutter_mask is not None else torch.zeros(V, dtype=torch.bool),
        )
        self.register_buffer(
            "nl_indent_canon",
            nl_indent_canon.to(torch.long) if nl_indent_canon is not None else torch.full((V,), -1, dtype=torch.long),
        )
        self.register_buffer(
            "nl_indent_esc",
            nl_indent_esc.to(torch.long) if nl_indent_esc is not None else torch.full((V,), -1, dtype=torch.long),
        )

        self.key = nn.Linear(d, hd_tot, bias=False)
        self.valkey = nn.Linear(d, hd_tot, bias=False)
        self.query = nn.Linear(d, hd_tot, bias=False)
        # Controls layout (18 dims):
        #   0..6: 7 n-gram lag weights (1, 2, 3, 4, 6, 8, 12)
        #   7: recency decay rate
        #   8..9: semantic temperature for head 0 and head 1
        #   10..13: LM conditioning gain for 4 experts (raw, esc, flip, conj)
        #   14..17: head-0 vs head-1 blend logit for 4 experts
        n_ctrl = 10 + 2 * self.n_experts
        self.controls = nn.Sequential(nn.Linear(d, 96), nn.SiLU(), nn.Linear(96, n_ctrl))
        # Mix input: 96 (u_act) + 2 (lm_top, lm_ent) + n_experts (confidence) + 2 (raw peak & expected LM) = 104
        n_mix_in = 96 + 4 + self.n_experts
        self.mix = nn.Sequential(nn.Linear(n_mix_in, 48), nn.SiLU(), nn.Linear(48, 1 + self.n_experts))

        nn.init.zeros_(self.controls[-1].weight)
        ctrl_bias = [2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 1.0, 0.2, 0.0, 0.0] + [0.0] * (2 * self.n_experts)
        self.controls[-1].bias.data.copy_(torch.tensor(ctrl_bias, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        mix_bias = [2.2, 0.0, -0.8, -1.8, -2.2][: 1 + self.n_experts]
        self.mix[-1].bias.data.copy_(torch.tensor(mix_bias, dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = None):
        """Precompute strictly causal intra-document keys, coalesced 7-gram hashes, and dynamic emissions."""
        T = int(ids.shape[0])
        dev = ids.device
        eos_eff = self.eos_id if eos_id is None else int(eos_id)

        doc_id = torch.zeros(T, dtype=torch.int32, device=dev)
        if T > 1 and eos_eff >= 0:
            doc_id[1:] = torch.cumsum((ids[:-1] == eos_eff).to(torch.int32), dim=0)

        idx_t = torch.arange(T, dtype=torch.long, device=dev)
        same_doc_prev = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 1:
            same_doc_prev[1:] = doc_id[1:] == doc_id[:-1]

        prev_gut = torch.zeros(T, dtype=torch.bool, device=dev)
        if T > 1:
            prev_gut[1:] = same_doc_prev[1:] & self.gutter_mask.index_select(0, ids[:-1])
        coal_c = self.nl_indent_canon.index_select(0, ids) if T > 0 else idx_t
        coal_e = self.nl_indent_esc.index_select(0, ids) if T > 0 else idx_t
        coalesced = prev_gut & (coal_c >= 0)

        p1 = torch.where(same_doc_prev, idx_t - 1, torch.full_like(idx_t, -1))
        p2 = torch.full_like(idx_t, -1)
        if T > 2:
            same_doc_prev2 = doc_id[2:] == doc_id[:-2]
            p2[2:] = torch.where(same_doc_prev2, idx_t[2:] - 2, -1)
        prev_idx = torch.where(coalesced, p2, p1)

        hf = h.float()
        k_all = self.key(hf)
        v_all = self.valkey(hf)
        if T > 0:
            p_clamped = prev_idx.clamp_min(0)
            k_prev = torch.where((prev_idx >= 0).unsqueeze(-1), k_all.index_select(0, p_clamped), torch.zeros_like(k_all))
        else:
            p_clamped = idx_t
            k_prev = k_all
        z = F.normalize((v_all + k_prev).view(T, self.n_heads, self.head_dim), dim=-1).to(h.dtype)

        sym = torch.where(coalesced, coal_c, self.canon.index_select(0, ids)) if T > 0 else idx_t
        acc = sym + 1
        cur = idx_t
        valid_cur = torch.ones(T, dtype=torch.bool, device=dev)
        prev_valid = prev_idx >= 0

        lag_records = {}
        if 1 in NGRAM_LAGS:
            sh1 = torch.where(prev_valid, acc.index_select(0, p_clamped), torch.full_like(acc, -1)) if T > 0 else acc
            lag_records[1] = (acc, sh1, valid_cur, prev_valid)

        for n in range(2, _MAX_LAG + 1):
            if T > 0:
                cur = torch.where(cur >= 0, prev_idx.index_select(0, cur.clamp_min(0)), torch.full_like(cur, -1))
                valid_cur = cur >= 0
                sym_cur = torch.where(valid_cur, sym.index_select(0, cur.clamp_min(0)) + 1, torch.zeros_like(sym))
                acc = acc * 1000003 + sym_cur
            if n in NGRAM_LAGS:
                if T > 0:
                    sh_n = torch.where(prev_valid, acc.index_select(0, p_clamped), torch.full_like(acc, -1))
                    vj_n = prev_valid & valid_cur.index_select(0, p_clamped)
                else:
                    sh_n = acc
                    vj_n = prev_valid
                lag_records[n] = (acc, sh_n, valid_cur, vj_n)

        hash_pack = tuple(lag_records[n] for n in NGRAM_LAGS)
        emit = self.emissions[:, ids].clone() if T > 0 else self.emissions[:, :0]
        if T > 0 and self.n_experts >= 2:
            coal_esc_mask = prev_gut & (coal_e >= 0)
            emit[1] = torch.where(coal_esc_mask, coal_e, emit[1])

        return z, hash_pack, emit, doc_id

    def _forward_chunk(self, ids, h, pos, lm, state, target=None, j=None):
        keys, hash_pack, emissions, doc_id = state
        Q = int(pos.shape[0])
        hq = h.index_select(0, pos).float()
        u_act = F.silu(self.controls[0](hq))
        f = self.controls[-1](u_act)
        qp = F.normalize(self.query(hq).view(Q, self.n_heads, self.head_dim), dim=-1)
        kf = keys.float()

        s0 = (qp[:, 0] @ kf[:, 0].T) * (12.0 + 8.0 * f[:, 8:9].tanh())
        s1 = (qp[:, 1] @ kf[:, 1].T) * (12.0 + 8.0 * f[:, 9:10].tanh()) if self.n_heads >= 2 else s0

        if j is None:
            j = torch.arange(ids.shape[0], device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        valid_pair = (lag >= 0) & same_doc

        s_lex = -F.softplus(f[:, 7:8]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        for i, (hx, sh, vq, vj) in enumerate(hash_pack):
            same_h = (hx.index_select(0, pos)[:, None] == sh[None, :]) & vq.index_select(0, pos)[:, None] & vj[None, :]
            s_lex = s_lex + f[:, i : i + 1] * same_h

        lm_lsm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm_lsm.amax(1, keepdim=True)
        lm_ent = -(lm_lsm.exp() * lm_lsm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []
        ne = self.n_experts
        for i in range(ne):
            emit = emissions[i]
            if self.n_heads >= 2:
                hb = torch.sigmoid(f[:, 10 + ne + i : 11 + ne + i])
                s_sem = hb * s0 + (1.0 - hb) * s1
            else:
                s_sem = s0
            lm_e = lm_lsm[:, emit]
            sim = s_sem + s_lex + torch.sigmoid(f[:, 10 + i : 11 + i]) * lm_e
            sim = sim.masked_fill(~valid_pair, -1e5)
            w = sim.softmax(-1)
            peak = sim.amax(1, keepdim=True)
            features.append(peak - sim.logsumexp(1, keepdim=True))
            if i == 0:
                features += [peak * 0.1, (w * lm_e).sum(1, keepdim=True)]
            if target is None:
                votes = torch.zeros_like(lm_lsm).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lsm + gates[:, :1].clamp_min(1e-15).log(), c.clamp_min(1e-38).log())
        base = lm_lsm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base

    def forward(self, ids, h, pos, lm, state, target=None, pos_chunk: int = 256):
        Q = int(pos.shape[0])
        if Q == 0:
            if target is None:
                return lm.float()
            z = torch.zeros((0,), dtype=torch.float32, device=ids.device)
            return z, z
        if Q <= pos_chunk:
            return self._forward_chunk(ids, h, pos, lm, state, target=target)
        j = torch.arange(ids.shape[0], device=ids.device)
        if target is None:
            outs = []
            for lo in range(0, Q, pos_chunk):
                hi = min(Q, lo + pos_chunk)
                outs.append(self._forward_chunk(ids, h, pos[lo:hi], lm[lo:hi], state, target=None, j=j))
            return torch.cat(outs, dim=0)
        nlls, bases = [], []
        for lo in range(0, Q, pos_chunk):
            hi = min(Q, lo + pos_chunk)
            n_c, b_c = self._forward_chunk(ids, h, pos[lo:hi], lm[lo:hi], state, target=target[lo:hi], j=j)
            nlls.append(n_c)
            bases.append(b_c)
        return torch.cat(nlls, dim=0), torch.cat(bases, dim=0)


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    """Strictly causal mask returning all token positions inside `<tool_call> ... </tool_call>`."""
    if ids.numel() == 0 or enter is None or enter < 0:
        return torch.zeros((0,), dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.shape[0] + 1, device=ids.device)
    start = torch.where(ids == int(enter), idx, 0).cummax(0).values
    end_mask = torch.zeros_like(ids, dtype=torch.bool)
    if leave is not None and leave >= 0:
        end_mask = end_mask | (ids == int(leave))
    if eot is not None and eot >= 0:
        end_mask = end_mask | (ids == int(eot))
    if eos is not None and eos >= 0:
        end_mask = end_mask | (ids == int(eos))
    end = torch.where(end_mask, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()
