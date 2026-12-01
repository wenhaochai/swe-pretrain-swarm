"""Multi-Trunk `<eos>`-Isolated Gutter+Indent-Coalesced 4-Head / 5-Zone `SessionPointer` (`sr-23/exp03`).

Unifies:
  1. Causal 2-to-1 `cat -n` gutter+indent coalescing (`[gutter, indent] -> '\\n' + indent`, `p1 = t - 2`)
     bridging `<tool_response>` line-numbered views to `<think>` and `<tool_call>` (`exp02`).
  2. Strict `<eos>` document isolation (`doc_id[pos] == doc_id[j]`, zero cross-session attention on packed windows).
  3. 4 dedicated 64-dim per-view heads (`raw, esc, flip, unesc`) + 11 dual-granularity rolling hashes:
     7 coalesced canonical `(1, 2, 3, 4, 6, 10, 16)` + 4 exact raw `(1, 2, 4, 8)` (`sr-68` `#c2848ad`).
  4. Strictly causal 5-zone source-role bias (`0: user/other, 1: <think>, 2: <tool_call>, 3: <tool_response>, 4: <system>`,
     preventing failed-call error-copy cascades per `Gumaan 2026`).
  5. Multi-trunk normalized joint representation `[RMSNorm(h_0), RMSNorm(h_1), ...]` + inter-member Jensen-Shannon
     epistemic disagreement `ens_jsd` (`[Q, 1]`) feeding the confidence gate.
"""
from typing import List, Optional, Sequence
import torch
from torch import nn
import torch.nn.functional as F
import model as M

CANON_ORDERS = (1, 2, 3, 4, 6, 10, 16)
EXACT_ORDERS = (1, 2, 4, 8)
N_HASHES = len(CANON_ORDERS) + len(EXACT_ORDERS)  # 11
N_VIEWS = 4  # 0: raw, 1: esc, 2: flip, 3: unesc
N_ZONES = 5  # 0: user/other, 1: <think>, 2: <tool_call>, 3: <tool_response>, 4: <system>
CTRL_PER_HEAD = N_HASHES + 3 + N_ZONES  # 11 hashes + recency + temp + lm_boost + 5 zones = 19


def concat_norm_hidden(h_list: Sequence[torch.Tensor], out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Scale-balanced multi-member hidden concatenation `[RMSNorm(h_0), ..., RMSNorm(h_{K-1})]` (`[N, K*D]`)."""
    if len(h_list) == 1:
        h0 = h_list[0]
        dt = out_dtype if out_dtype is not None else h0.dtype
        return F.rms_norm(h0.float(), (h0.shape[-1],), eps=1e-5).to(dt)
    dt = out_dtype if out_dtype is not None else h_list[0].dtype
    normed = [F.rms_norm(h.float(), (h.shape[-1],), eps=1e-5).to(dt) for h in h_list]
    return torch.cat(normed, dim=-1)


def extract_special_ids(tok, eos_id: int, eot_id: int = -1) -> dict:
    def _tid(s: str) -> int:
        v = tok.token_to_id(s)
        return -1 if v is None else int(v)

    return {
        "eos": int(eos_id),
        "eot": int(eot_id) if eot_id >= 0 else _tid("<|eot_id|>"),
        "think_en": _tid("<think>"),
        "think_ex": _tid("</think>"),
        "call_en": _tid("<tool_call>"),
        "call_ex": _tid("</tool_call>"),
        "resp_en": _tid("<tool_response>"),
        "resp_ex": _tid("</tool_response>"),
    }


def tables(tok, canon, gutter_mask=None, nl_indent_lut=None):
    """Build canonical key lookup + 4 emission tables `(raw, esc, flip, unesc)` + gutter coalescing LUTs."""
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
    unesc = raw.clone()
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
        u = (
            b.replace(b"\\n", b"\n")
            .replace(b"\\r", b"\r")
            .replace(b"\\t", b"\t")
            .replace(b'\\"', b'"')
            .replace(b"\\\\", b"\\")
        )
        unesc[i] = mr.get(u, i)
        if src.strip():
            keys[i] = mr.get(src.strip().lower(), int(keys[i]))
    return keys, torch.stack((raw, esc, flip, unesc)), gutter_mask, nl_indent_lut


def call_positions(ids: torch.Tensor, enter: int, leave: int, eot: int, eos: int = -1) -> torch.Tensor:
    """Strictly causal `<tool_call>` position extractor with `<eos>` reset."""
    if enter < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, len(ids) + 1, device=ids.device)
    start = torch.where(ids == enter, idx, 0).cummax(0).values
    is_end = torch.zeros_like(ids, dtype=torch.bool)
    if leave >= 0:
        is_end = is_end | (ids == leave)
    if eot >= 0:
        is_end = is_end | (ids == eot)
    if eos >= 0:
        is_end = is_end | (ids == eos)
    end = torch.where(is_end, idx, 0).cummax(0).values
    return torch.nonzero(start > end).flatten()


def causal_zone_ids(ids: torch.Tensor, sids: dict, doc_starts: torch.Tensor) -> torch.Tensor:
    """Strictly causal O(N) GPU zone classifier per position `j in {0..4}`, reset on `<eos>` (`doc_starts`)."""
    N = ids.shape[0]
    dev = ids.device
    if N == 0:
        return torch.empty(0, dtype=torch.long, device=dev)
    idx = torch.arange(1, N + 1, device=dev)
    eot = sids.get("eot", -1)
    eos = sids.get("eos", -1)

    doc_anchor = torch.where(doc_starts, idx, 0).cummax(0).values
    eot_mask = torch.zeros(N, dtype=torch.bool, device=dev)
    if eot >= 0:
        eot_mask = eot_mask | (ids == eot)
    if eos >= 0:
        eot_mask = eot_mask | (ids == eos)
    last_eot = torch.where(eot_mask, idx, 0).cummax(0).values

    def _in_span(en_k: str, ex_k: str) -> torch.Tensor:
        en = sids.get(en_k, -1)
        ex = sids.get(ex_k, -1)
        if en < 0:
            return torch.zeros(N, dtype=torch.bool, device=dev)
        s = torch.where(ids == en, idx, 0).cummax(0).values
        em = eot_mask | doc_starts | ((ids == ex) if ex >= 0 else False)
        e = torch.where(em, idx, 0).cummax(0).values
        return (s > e) & (s >= doc_anchor)

    in_think = _in_span("think_en", "think_ex")
    in_call = _in_span("call_en", "call_ex")
    in_resp = _in_span("resp_en", "resp_ex")

    z = torch.zeros(N, dtype=torch.long, device=dev)
    # Before the first <|eot_id|> inside each <eos>-delimited document = system prompt (zone 4)
    z = torch.where(last_eot < doc_anchor, torch.full_like(z, 4), z)
    z = torch.where(in_think, torch.full_like(z, 1), z)
    z = torch.where(in_call, torch.full_like(z, 2), z)
    z = torch.where(in_resp, torch.full_like(z, 3), z)
    return z


class SessionPointer(nn.Module):
    def __init__(
        self,
        d_in: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        is_gutter: Optional[torch.Tensor] = None,
        nl_indent: Optional[torch.Tensor] = None,
        eos_id: int = M.EOS_ID,
        head_dim: int = 64,
    ):
        super().__init__()
        V = int(canon.shape[0])
        self.d_in = int(d_in)
        self.head_dim = int(head_dim)
        self.eos_id = int(eos_id)
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())  # [4, V]
        if is_gutter is None:
            is_gutter = torch.zeros(V, dtype=torch.bool)
        if nl_indent is None:
            nl_indent = torch.full((V,), -1, dtype=torch.long)
        self.register_buffer("is_gutter", is_gutter.to(torch.bool))
        self.register_buffer("nl_indent", nl_indent.to(torch.long))

        h_tot = N_VIEWS * self.head_dim
        self.key = nn.Linear(self.d_in, h_tot, bias=False)
        self.valkey = nn.Linear(self.d_in, h_tot, bias=False)
        self.query = nn.Linear(self.d_in, h_tot, bias=False)
        self.ctrl_in = nn.Linear(self.d_in, 96)
        self.ctrl_out = nn.Linear(96, N_VIEWS * CTRL_PER_HEAD)
        # Gate features: silu(u)[96] + lm_top[1] + lm_ent[1] + ens_jsd[1] + 4 views * 3 stats[12] = 111
        self.mix = nn.Sequential(
            nn.Linear(96 + 3 + N_VIEWS * 3, 64),
            nn.SiLU(),
            nn.Linear(64, 1 + N_VIEWS),
        )

        nn.init.zeros_(self.ctrl_out.weight)
        per_head_init = torch.tensor(
            [1.8, 1.4, 1.0, 1.0, 1.0, 1.0, 0.9]  # 7 coalesced canonical n-gram weights (1,2,3,4,6,10,16)
            + [0.6, 0.8, 0.8, 0.8]               # 4 exact raw n-gram weights (1,2,4,8)
            + [0.2, 0.0, 0.0]                    # recency, temp, lm_boost
            + [0.0, 0.0, 0.0, 0.15, -0.15],      # 5 zone biases (slight prior for <tool_response>, against <system>)
            dtype=torch.float32,
        )
        self.ctrl_out.bias.data.copy_(per_head_init.repeat(N_VIEWS))
        nn.init.zeros_(self.mix[-1].weight)
        self.mix[-1].bias.data.copy_(torch.tensor([2.0, 0.0, -0.8, -1.8, -1.8], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, sids: Optional[dict] = None):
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
        z = F.normalize(z.view(N, N_VIEWS, self.head_dim), dim=-1).permute(1, 0, 2).contiguous()  # [4, N, hd]

        # 1) 7 Coalesced Canonical n-gram hashes (1, 2, 3, 4, 6, 10, 16) along causal predecessor chain p1
        max_can = max(CANON_ORDERS)
        c = self.canon[eff_ids]
        chain = [c]
        valid = [idx >= 0]
        cur = p1
        for _ in range(1, max_can):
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
        for n in CANON_ORDERS:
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

        # 2) 4 Exact Raw n-gram hashes (1, 2, 4, 8) strictly isolated within doc_id
        raw_prev_safe = (idx - 1).clamp_min(0)
        raw_p1_ok = (idx >= 1) & (doc_id[raw_prev_safe] == doc_id) if N > 0 else (idx >= 1)
        for n in EXACT_ORDERS:
            u_r = ids + 1
            for lag in range(1, n):
                if lag < N:
                    u_r = u_r * 1000033 + F.pad(ids[:-lag], (lag, 0)) + 1
                else:
                    u_r = u_r * 1000033 + 1
            if N > 0 and n > 1:
                lag_safe = (idx - (n - 1)).clamp_min(0)
                ok_rq = (idx >= (n - 1)) & (doc_id[lag_safe] == doc_id)
            else:
                ok_rq = idx >= (n - 1)
            if N > 0:
                ok_rc = raw_p1_ok & ok_rq[raw_prev_safe]
                ph_r = u_r[raw_prev_safe]
            else:
                ok_rc = ok_rq
                ph_r = u_r
            hash_pack.append((u_r, ok_rq, ph_r, ok_rc))

        zones = causal_zone_ids(ids, sids or {"eos": self.eos_id}, doc_starts)
        return z, hash_pack, self.emissions[:, eff_ids], doc_id, zones

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm: torch.Tensor,
        state,
        target: Optional[torch.Tensor] = None,
        ens_jsd: Optional[torch.Tensor] = None,
    ):
        keys, hash_pack, emissions, doc_id, zones = state
        N = len(ids)
        Q = len(pos)
        dev = ids.device

        hq = h[pos].float()
        u = F.silu(self.ctrl_in(hq))  # [Q, 96]
        ctrl = self.ctrl_out(u).view(Q, N_VIEWS, CTRL_PER_HEAD)
        qp = F.normalize(self.query(hq).view(Q, N_VIEWS, self.head_dim), dim=-1)  # [Q, 4, hd]

        j = torch.arange(N, device=dev)
        lag = pos[:, None] - j[None, :]
        lag_log = torch.log1p(lag.clamp_min(0).float())
        invalid = (lag < 0) | (doc_id[pos, None] != doc_id[None, :])

        # Fuse all 11 binary n-gram match masks across all 4 heads into 1 BMM
        same_masks = []
        for ux, ok_q, ph, ok_cand in hash_pack:
            same = (ux[pos, None] == ph[None, :]) & ok_q[pos, None] & ok_cand[None, :]
            same_masks.append(same)
        ngram_all = torch.bmm(ctrl[:, :, :N_HASHES], torch.stack(same_masks, dim=1).float())  # [Q, 4, N]
        del same_masks

        lm_lp = F.log_softmax(lm.float(), dim=-1)
        lm_prob = lm_lp.exp()
        lm_top = lm_lp.amax(1, keepdim=True)
        lm_ent = -(lm_prob * lm_lp).sum(1, keepdim=True)
        if ens_jsd is None:
            jsd_feat = torch.zeros((Q, 1), dtype=torch.float32, device=dev)
        else:
            jsd_feat = ens_jsd.reshape(Q, 1).float()

        features: List[torch.Tensor] = [u, lm_top, lm_ent, jsd_feat]
        experts: List[torch.Tensor] = []

        for e in range(N_VIEWS):
            fe = ctrl[:, e, :]  # [Q, 19]
            temp = 12.0 + 8.0 * fe[:, N_HASHES + 1 : N_HASHES + 2].tanh()
            s = (qp[:, e, :] @ keys[e].T) * temp + ngram_all[:, e, :]
            s = s - F.softplus(fe[:, N_HASHES : N_HASHES + 1]) * 0.4 * lag_log
            zb = fe[:, N_HASHES + 3 :]  # [Q, 5]
            s = s + zb[:, zones]
            emit = emissions[e]
            lm_emit = lm_lp[:, emit]
            s = s + torch.sigmoid(fe[:, N_HASHES + 2 : N_HASHES + 3]) * lm_emit
            s = s.masked_fill(invalid, float("-inf"))

            w = s.softmax(-1)
            peak = s.amax(1, keepdim=True)
            lse = s.logsumexp(1, keepdim=True)
            features.append(peak - lse)
            features.append(peak * 0.1)
            features.append((w * lm_emit).sum(1, keepdim=True))

            if target is None:
                votes = torch.zeros_like(lm_lp).scatter_add_(1, emit.expand(Q, -1), w)
            else:
                votes = (w * (target[:, None] == emit[None, :])).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)  # [Q, 5]
        if target is None:
            c_mix = sum(gates[:, i + 1 : i + 2] * p for i, p in enumerate(experts))
            return torch.logaddexp(lm_lp + gates[:, :1].clamp_min(1e-15).log(), c_mix.clamp_min(1e-38).log())
        base = lm_lp.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, i + 1] * v for i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base
