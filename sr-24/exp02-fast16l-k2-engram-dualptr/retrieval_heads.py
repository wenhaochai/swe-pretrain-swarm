"""Strictly causal Gutter+Indent-Coalesced 5-View SessionPointer (2-Stage Wolpert OOS) + RenderCopyV2 (`sr-24/exp02`).

Grounds in:
  - Merity et al. (2017), Pointer Sentinel Mixture Models (ICLR 2017)
  - Grave, Joulin & Usunier (2017), Improving Neural Language Models with a Continuous Cache (ICLR 2017)
  - Gu et al. (2016), Incorporating Copying Mechanism in Sequence-to-Sequence Learning (ACL 2016)
  - Wolpert (1992), Stacked Generalization (Neural Networks 5(2))
  - Knight & Graehl (1998) / Mohri (2002), Weighted FST / Escape, Gutter, Grep & Unified-Diff String Transduction
"""

from __future__ import annotations

import collections
import json
import math
import os
import re

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

RC_K = 12
RC_NF = 14
_RE_GUTTER_STR = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
_RE_GREP_STR = re.compile(r"(?m)^(?:[^\n:]{1,120}:)?[0-9]{1,7}:")
_RE_DIFF_PM_STR = re.compile(r"(?m)^[ +-](?= |\t|$)")
_RE_GUTTER_TOK = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_RE_PURE_HWS = re.compile(rb"^[ \t]{1,64}$")


def _escape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def build_pointer_tables(tok, canon_lut):
    """Builds canonical key table `[V]`, 5-view emission table `[5, V]`, and 2-to-1 gutter+indent coalescing LUTs."""
    V = int(tok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    gut = raw.clone()
    dbl = raw.clone()
    keys = torch.as_tensor(canon_lut, dtype=torch.long).clone()
    is_gutter = torch.zeros(V, dtype=torch.bool)
    indent_slot = torch.full((V,), -1, dtype=torch.long)

    mr = tok.mergeable_ranks
    esc_nl_id = int(mr.get(b"\\n", -1))
    specials = set(tok.special_tokens.values())

    coal_raw_list = []
    coal_esc_list = []

    for b, idx in sorted(mr.items(), key=lambda kv: kv[1]):
        i = int(idx)
        if i < 0 or i >= V or i in specials or not b:
            continue
        src = tok.pb[int(keys[i])]
        e = _escape_bytes(src)
        esc_id = int(mr.get(e, i))
        esc[i] = esc_id
        e2 = _escape_bytes(e)
        dbl[i] = int(mr.get(e2, esc_id))
        flip_b = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = int(mr.get(flip_b, i))
        if _RE_GUTTER_TOK.match(b) is not None:
            is_gutter[i] = True
            gut[i] = esc_nl_id if 0 <= esc_nl_id < V else esc_id
        else:
            gut[i] = esc_id
            if _RE_PURE_HWS.match(b) is not None:
                c_raw_id = int(mr.get(b"\n" + b, -1))
                c_esc_id = int(mr.get(b"\\n" + _escape_bytes(b), -1))
                if c_raw_id >= 0 or c_esc_id >= 0:
                    slot = len(coal_raw_list)
                    indent_slot[i] = slot
                    coal_raw_list.append(c_raw_id if c_raw_id >= 0 else int(keys[i]))
                    coal_esc_list.append(c_esc_id if c_esc_id >= 0 else esc_id)
        if src.strip():
            keys[i] = int(mr.get(src.strip().lower(), int(keys[i])))

    if not coal_raw_list:
        coal_raw_list = [0]
        coal_esc_list = [0]
    coal_meta = {
        "is_gutter": is_gutter,
        "indent_slot": indent_slot,
        "coal_raw": torch.tensor(coal_raw_list, dtype=torch.long),
        "coal_esc": torch.tensor(coal_esc_list, dtype=torch.long),
    }
    emissions = torch.stack((raw, esc, flip, gut, dbl), dim=0)
    return keys, emissions, coal_meta


class MultiViewSessionPointer(nn.Module):
    """5-view Gutter-Coalesced + Dual-Scale (7 Canonical + 3 Exact) neural+lexical pointer head (`d_qk=96`)."""

    NGRAM_ORDERS = (1, 2, 3, 4, 6, 10, 16)
    EXACT_ORDERS = (1, 2, 4)

    def __init__(
        self,
        d_model: int,
        canon: torch.Tensor,
        emissions: torch.Tensor,
        coal_meta: dict | None = None,
        d_qk: int = 96,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_qk = int(d_qk)
        self.n_views = int(emissions.shape[0])
        self.n_canon_orders = len(self.NGRAM_ORDERS)
        self.n_exact_orders = len(self.EXACT_ORDERS)
        self.n_orders = self.n_canon_orders + self.n_exact_orders
        self.register_buffer("canon", canon.long())
        self.register_buffer("emissions", emissions.long())
        V = int(canon.numel())
        if coal_meta is None:
            is_gut = torch.zeros(V, dtype=torch.bool)
            ind_sl = torch.full((V,), -1, dtype=torch.long)
            c_raw = torch.zeros(1, dtype=torch.long)
            c_esc = torch.zeros(1, dtype=torch.long)
        else:
            is_gut = coal_meta["is_gutter"].bool()
            ind_sl = coal_meta["indent_slot"].long()
            c_raw = coal_meta["coal_raw"].long()
            c_esc = coal_meta["coal_esc"].long()
        self.register_buffer("is_gutter", is_gut)
        self.register_buffer("indent_slot", ind_sl)
        self.register_buffer("coal_raw", c_raw)
        self.register_buffer("coal_esc", c_esc)

        self.key = nn.Linear(self.d_model, self.d_qk, bias=False)
        self.valkey = nn.Linear(self.d_model, self.d_qk, bias=False)
        self.query = nn.Linear(self.d_model, self.d_qk, bias=False)
        # n_orders n-gram weights + 1 recency + 1 temp + n_views per-view LM-agreement gates
        n_ctrl = self.n_orders + 2 + self.n_views
        self.controls = nn.Sequential(nn.Linear(self.d_model, 64), nn.SiLU(), nn.Linear(64, n_ctrl))
        in_mix = 64 + 2 + self.n_views + 2
        self.mix = nn.Sequential(nn.Linear(in_mix, 32), nn.SiLU(), nn.Linear(32, 1 + self.n_views))
        nn.init.zeros_(self.controls[-1].weight)
        base_ng = [1.8, 1.4, 1.1, 1.0, 1.0, 1.0, 1.0][: self.n_canon_orders]
        exact_ng = [0.8, 0.9, 1.0][: self.n_exact_orders]
        init_ctrl = base_ng + exact_ng + [0.2, 0.0] + [0.0] * self.n_views
        self.controls[-1].bias.data.copy_(torch.tensor(init_ctrl, dtype=torch.float32))
        nn.init.zeros_(self.mix[-1].weight)
        init_mix = ([2.0, 0.0, -1.0, -2.0, -1.6, -2.6] + [-2.5] * self.n_views)[: 1 + self.n_views]
        self.mix[-1].bias.data.copy_(torch.tensor(init_mix, dtype=torch.float32))

    def set_stage2_trainable_only(self, stage2_only: bool = True):
        """Freezes high-dim `(key, valkey, query, controls[0])` so Stage-2 OOS fits only low-dim gates (`#39508ad`)."""
        req_proj = not bool(stage2_only)
        for mod in (self.key, self.valkey, self.query, self.controls[0]):
            for p in mod.parameters():
                p.requires_grad_(req_proj)
        for mod in (self.controls[-1], self.mix):
            for p in mod.parameters():
                p.requires_grad_(True)

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, eos_id: int = -1, bos_id: int = -1):
        T = int(ids.numel())
        dev = ids.device
        hf = h.float()
        idx_t = torch.arange(T, device=dev, dtype=torch.long)

        if T > 1:
            new_cond = torch.zeros(T, dtype=torch.bool, device=dev)
            new_cond[0] = True
            if eos_id >= 0:
                new_cond[1:] = new_cond[1:] | (ids[:-1] == eos_id)
            if bos_id >= 0:
                new_cond[1:] = new_cond[1:] | (ids[1:] == bos_id)
            doc_id = new_cond.to(torch.int32).cumsum(0)
            doc_start = torch.where(new_cond, idx_t, torch.zeros_like(idx_t)).cummax(0).values
        else:
            doc_id = torch.zeros(T, device=dev, dtype=torch.int32)
            doc_start = torch.zeros(T, device=dev, dtype=torch.long)

        prev_id = F.pad(ids[:-1], (1, 0), value=0)
        ind_sl = self.indent_slot[ids]
        # Strictly causal: uses ONLY `ids[t - 1]` and `ids[t]` (`<= t`, zero lookahead!)
        is_coal = (idx_t >= doc_start + 1) & self.is_gutter[prev_id] & (ind_sl >= 0)
        raw_pred = torch.where(is_coal, idx_t - 2, idx_t - 1)
        has_pred = raw_pred >= doc_start
        pred_safe = raw_pred.clamp(min=0)

        k_all = self.key(hf)
        k_prev = torch.where(has_pred.unsqueeze(-1), k_all.index_select(0, pred_safe), torch.zeros_like(k_all))
        z = self.valkey(hf) + k_prev

        ind_safe = ind_sl.clamp(min=0)
        c_eff = torch.where(is_coal, self.coal_raw.index_select(0, ind_safe), self.canon[ids])
        # Canonicalize coalesced `\n + indent` via `self.canon` so it matches `canon(\\n + indent)` in `<tool_call>`!
        c_eff = self.canon[c_eff.clamp(0, self.canon.numel() - 1)]

        hashes_q = []
        valids_q = []
        hashes_prev_j = []
        valids_prev_j = []

        max_ord = max(self.NGRAM_ORDERS)
        ord_to_slot = {o: idx_o for idx_o, o in enumerate(self.NGRAM_ORDERS)}
        c_hashes = [None] * self.n_canon_orders
        c_valids = [None] * self.n_canon_orders

        cur_pos = idx_t
        cur_val = torch.ones(T, dtype=torch.bool, device=dev)
        u = c_eff + 1
        if 1 in ord_to_slot:
            s0 = ord_to_slot[1]
            c_hashes[s0] = u
            c_valids[s0] = cur_val

        for step_k in range(2, max_ord + 1):
            cur_val = cur_val & has_pred.index_select(0, cur_pos)
            cur_pos = pred_safe.index_select(0, cur_pos)
            c_prev = torch.where(cur_val, c_eff.index_select(0, cur_pos) + 1, torch.zeros_like(u))
            u = u * 1000003 + c_prev
            if step_k in ord_to_slot:
                sk = ord_to_slot[step_k]
                c_hashes[sk] = u
                c_valids[sk] = cur_val

        for hx, vx in zip(c_hashes, c_valids):
            hashes_q.append(hx)
            valids_q.append(vx)
            hashes_prev_j.append(hx.index_select(0, pred_safe))
            valids_prev_j.append(has_pred & vx.index_select(0, pred_safe))

        # Exact raw-token prefix hashes `(1, 2, 4)` (case/whitespace/escape exact, strictly causal)
        if self.n_exact_orders > 0:
            max_ex = max(self.EXACT_ORDERS)
            ex_set = set(self.EXACT_ORDERS)
            has_ex_prev = idx_t > doc_start
            ex_pred_safe = (idx_t - 1).clamp(min=0)
            ex_pos = idx_t
            ex_val = torch.ones(T, dtype=torch.bool, device=dev)
            u_ex = ids.long() + 1
            if 1 in ex_set:
                hashes_q.append(u_ex)
                valids_q.append(ex_val)
                hashes_prev_j.append(u_ex.index_select(0, ex_pred_safe))
                valids_prev_j.append(has_ex_prev & ex_val.index_select(0, ex_pred_safe))
            for step_k in range(2, max_ex + 1):
                ex_val = ex_val & has_ex_prev.index_select(0, ex_pos)
                ex_pos = ex_pred_safe.index_select(0, ex_pos)
                r_prev = torch.where(ex_val, ids.index_select(0, ex_pos).long() + 1, torch.zeros_like(u_ex))
                u_ex = u_ex * 1000033 + r_prev
                if step_k in ex_set:
                    hashes_q.append(u_ex)
                    valids_q.append(ex_val)
                    hashes_prev_j.append(u_ex.index_select(0, ex_pred_safe))
                    valids_prev_j.append(has_ex_prev & ex_val.index_select(0, ex_pred_safe))

        emit_seq = self.emissions[:, ids].clone()
        if self.n_views >= 4:
            emit_seq[3] = torch.where(is_coal, self.coal_esc.index_select(0, ind_safe), emit_seq[3])

        keys_norm = F.normalize(z, dim=-1).to(h.dtype)
        return keys_norm, hashes_q, valids_q, hashes_prev_j, valids_prev_j, emit_seq, doc_id

    def forward(
        self,
        ids: torch.Tensor,
        h: torch.Tensor,
        pos: torch.Tensor,
        lm_logits: torch.Tensor,
        state,
        target: torch.Tensor | None = None,
    ):
        keys_norm, hashes_q, valids_q, hashes_prev_j, valids_prev_j, emissions, doc_id = state
        T = int(ids.numel())
        hq = h.index_select(0, pos).float()
        u = self.controls[0](hq)
        su = F.silu(u)
        f = self.controls[-1](su)
        qp = F.normalize(self.query(hq), dim=-1)
        i_rec = self.n_orders
        i_tmp = self.n_orders + 1
        i_ag0 = self.n_orders + 2

        s = (qp @ keys_norm.float().t()) * (12.0 + 8.0 * f[:, i_tmp : i_tmp + 1].tanh())

        j = torch.arange(T, device=ids.device, dtype=torch.long)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id.index_select(0, pos)[:, None] == doc_id[None, :]
        valid_j = (lag >= 0) & same_doc

        for idx_n in range(self.n_orders):
            hx_q = hashes_q[idx_n].index_select(0, pos)
            vx_q = valids_q[idx_n].index_select(0, pos)
            hx_pj = hashes_prev_j[idx_n]
            vx_pj = valids_prev_j[idx_n]
            same = (hx_q[:, None] == hx_pj[None, :]) & vx_q[:, None] & vx_pj[None, :] & valid_j
            s = s + f[:, idx_n : idx_n + 1] * same.to(s.dtype)

        s = s - F.softplus(f[:, i_rec : i_rec + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())
        lm = F.log_softmax(lm_logits.float(), dim=-1)
        lm_top = lm.amax(dim=1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(dim=1, keepdim=True)
        features = [su, lm_top, lm_ent]
        experts = []
        valid_f = valid_j.to(torch.float32)

        for v_i in range(self.n_views):
            emit = emissions[v_i]
            emit_safe = torch.where(valid_j, emit[None, :], torch.zeros_like(lag))
            lm_emit = lm.gather(1, emit_safe)
            sim = s + torch.sigmoid(f[:, i_ag0 + v_i : i_ag0 + v_i + 1]) * lm_emit
            sim = sim.masked_fill(~valid_j, -1e9)
            w = sim.softmax(dim=-1) * valid_f
            w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            peak = sim.amax(dim=1, keepdim=True)
            lse_sim = sim.logsumexp(dim=1, keepdim=True)
            features.append(peak - lse_sim)
            if v_i == 0:
                features.append(peak * 0.1)
                features.append((w * lm_emit).sum(dim=1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit_safe, w)
            else:
                votes = (w * ((target[:, None] == emit_safe) & valid_j).to(torch.float32)).sum(dim=1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_mix = sum(gates[:, v_i + 1 : v_i + 2] * p for v_i, p in enumerate(experts))
            return torch.logaddexp(
                lm + gates[:, :1].clamp_min(1e-15).log(),
                c_mix.clamp_min(1e-38).log(),
            )
        base_nll = -lm.gather(1, target[:, None])[:, 0]
        p_tot = gates[:, 0] * (-base_nll).exp() + sum(gates[:, v_i + 1] * v for v_i, v in enumerate(experts))
        return -p_tot.clamp_min(1e-36).log(), base_nll


def tool_call_positions(ids: torch.Tensor, enter_id: int, leave_id: int, eot_id: int, eos_id: int = -1) -> torch.Tensor:
    """Strictly causal mask of token indices currently inside `<tool_call> ... </tool_call>`."""
    if enter_id < 0 or leave_id < 0 or ids.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    idx = torch.arange(1, ids.numel() + 1, device=ids.device, dtype=torch.long)
    z = torch.zeros_like(idx)
    start = torch.where(ids == enter_id, idx, z).cummax(0).values
    end_cond = (ids == leave_id) | (ids == eot_id) if eot_id >= 0 else (ids == leave_id)
    if eos_id >= 0:
        end_cond = end_cond | (ids == eos_id)
    end = torch.where(end_cond, idx, z).cummax(0).values
    return torch.nonzero(start > end, as_tuple=False).flatten()


# ---------------------------------------------------------------------------
# Fast Integer-Packed Span-Transduced RenderCopyV2 (`cat -n`, `grep -n`, `git diff`)
# ---------------------------------------------------------------------------

def _transduced_span_variants(text: str) -> list[str]:
    """Produces deduplicated stripped variants (`cat -n`, `grep -n`, unified-diff `+/-`) before JSON escaping."""
    out = [text]
    seen = {text}

    def _add(s: str):
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    s_gut = _RE_GUTTER_STR.sub("", text)
    _add(s_gut)
    if ":" in text:
        s_grep = _RE_GREP_STR.sub("", text)
        _add(s_grep)
    if "@@ " in text or "\n--- " in text or "\n+++ " in text:
        s_diff = _RE_DIFF_PM_STR.sub("", text)
        _add(s_diff)
    return out


def rendercopy_candidates(ids, tok):
    """Strictly causal, stateless prefix retrieval over raw history & JSON-re-encoded completed spans (`RenderCopyV2`)."""
    starts = tok.special_tokens
    call = starts.get("<tool_call>", -1)
    if call < 0:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )
    raw = ids if isinstance(ids, list) else list(map(int, ids))
    if call not in raw:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )

    response = starts["<tool_response>"]
    endresp = starts["</tool_response>"]
    think = starts["<think>"]
    endthink = starts["</think>"]
    endcall = starts["</tool_call>"]
    eos_id = int(getattr(tok, "eos_id", -1))
    bos_id = int(getattr(tok, "bos_id", -1))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]

    def reset_tables():
        nonlocal streams, closed, tables
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]

    def add_pos(seqno: int, j: int, min_j: int = 0):
        s = streams[seqno]
        t1, t3 = tables[1 if seqno != 0 else 0]
        key1 = s[j - 1]
        q1 = t1.get(key1)
        if q1 is None:
            q1 = t1[key1] = collections.deque(maxlen=5)
        q1.append((seqno, j))
        if j - min_j >= 3:
            key3 = (s[j - 3] << 30) | (s[j - 2] << 15) | key1
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=28)
            q3.append((seqno, j))

    def render_span(lo: int, hi: int):
        if hi <= lo:
            return
        # Cap huge spans to tail 6144 tokens so pathological tool dumps never stall scoring
        if hi - lo > 6144:
            lo = hi - 6144
        text = tok.decode(raw[lo:hi])
        for s_txt in _transduced_span_variants(text):
            z = json.dumps(s_txt, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add_pos(no, j, 0)

    in_call = False
    lo_call = 0
    last_field = 0
    tail = b""
    doc_start = 0
    span_start = None
    pb = tok.pb
    log1p = math.log1p

    qpos = []
    cands = []
    feats = []

    for i, tid in enumerate(raw):
        if i > doc_start and tid != bos_id:
            add_pos(0, i, doc_start)
        if tid == eos_id or (i > 0 and tid == bos_id):
            reset_tables()
            doc_start = i + 1 if tid == eos_id else i
            in_call = False
            span_start = None
            tail = b""
            continue
        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render_span(doc_start if span_start is None else span_start, i)
            span_start = None
        elif tid == call:
            in_call = True
            lo_call = i
            last_field = 0
            tail = b""
        elif tid == endcall:
            in_call = False

        if not in_call:
            continue

        tail = (tail + pb[tid])[-48:]
        if b'"old_str":' in tail:
            last_field = 1
        elif b'"new_str":' in tail:
            last_field = 2
        elif b'"path":' in tail:
            last_field = 3
        elif b'"command":' in tail:
            last_field = 4
        elif b'"file_text":' in tail:
            last_field = 5

        has_k3 = (i - doc_start) >= 2
        key3_q = ((raw[i - 2] << 30) | (raw[i - 1] << 15) | tid) if has_k3 else -1
        best = {}
        max_back = i - doc_start + 1

        for role in (0, 1):
            t1, t3 = tables[role]
            q3 = t3.get(key3_q) if has_k3 else None
            q1 = t1.get(tid)
            if not q3 and not q1:
                continue
            seen = set()
            for q in (q3, q1):
                if not q:
                    continue
                for no, j in reversed(q):
                    if no == 0 and j <= doc_start:
                        continue
                    pair = (no << 20) | j
                    if pair in seen:
                        continue
                    seen.add(pair)
                    s = streams[no]
                    min_s = doc_start if no == 0 else 0
                    limit = min(120, max_back, j - min_s)
                    n = 1
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = log1p(n) - 0.025 * log1p(age)
                    ent = best.get(nxt)
                    if ent is None:
                        if role == 0:
                            best[nxt] = [score, n, age, -9.0, 0, 0, 1, 0]
                        else:
                            best[nxt] = [-9.0, 0, 0, score, n, age, 0, 1]
                    else:
                        if role == 0:
                            ent[6] += 1
                            if score > ent[0]:
                                ent[0], ent[1], ent[2] = score, n, age
                        else:
                            ent[7] += 1
                            if score > ent[3]:
                                ent[3], ent[4], ent[5] = score, n, age

        if not best:
            continue

        ordered = sorted(best.items(), key=lambda kv: (kv[1][0] if kv[1][0] >= kv[1][3] else kv[1][3]), reverse=True)[:RC_K]
        ii = [0] * RC_K
        ff = np.zeros((RC_K, RC_NF), dtype=np.float32)
        f_len_best = log1p(len(best)) / 3.0
        f_pos_call = min(1.0, log1p(i - lo_call) / 6.0)
        for k_idx, (cand_tok, ent) in enumerate(ordered):
            ii[k_idx] = cand_tok
            ff[k_idx, 0] = 1.0
            ff[k_idx, 1] = log1p(ent[1])
            ff[k_idx, 2] = log1p(ent[4])
            ff[k_idx, 3] = log1p(ent[6])
            ff[k_idx, 4] = log1p(ent[7])
            ff[k_idx, 5] = log1p(ent[2]) * 0.1
            ff[k_idx, 6] = log1p(ent[5]) * 0.1
            ff[k_idx, 7] = f_len_best
            ff[k_idx, 8] = f_pos_call
            if 1 <= last_field <= 5:
                ff[k_idx, 8 + last_field] = 1.0
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.empty(0, dtype=np.int64),
            np.empty((0, RC_K), dtype=np.int64),
            np.empty((0, RC_K, RC_NF), dtype=np.float32),
        )
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, RC_K),
        np.asarray(feats, dtype=np.float32).reshape(-1, RC_K, RC_NF),
    )


class RenderCopyBonus(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(RC_NF + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich_rendercopy_features(logits: torch.Tensor, cands: torch.Tensor, feats: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, cands) - lse
    max_gap = ((logits.max(dim=1, keepdim=True).values - lse) * (1.0 / 3.0))[:, None, :].expand(-1, RC_K, -1)
    ff = torch.cat([feats, (lp.clamp(min=-24.0) * (1.0 / 6.0))[:, :, None], max_gap], dim=2)
    return ff, lse, lp


def apply_rendercopy_bonus(ids_list, tok, logits_2d: torch.Tensor, bonus_net: RenderCopyBonus):
    pos, cc, ff = rendercopy_candidates(ids_list, tok)
    if len(pos) == 0:
        return logits_2d
    dev = logits_2d.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=dev, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=dev, dtype=torch.float32)
        rows = logits_2d.index_select(0, z).float()
        f_enr, lse, lp = enrich_rendercopy_features(rows, c, f)
        b = bonus_net(f_enr)
        good = f[:, :, 0] != 0
        r_idx, k_idx = torch.where(good)
        if r_idx.numel() > 0:
            upd = lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])
            logits_2d[z[r_idx], c[r_idx, k_idx]] = upd.to(logits_2d.dtype)
    return logits_2d


# ---------------------------------------------------------------------------
# 2-Stage Wolpert Out-of-Sample Pointer Fitting & Window-Sharded Calibration
# ---------------------------------------------------------------------------

def _sliding_doc_windows(lo: int, hi: int, T: int) -> list[tuple[int, int, int]]:
    """Non-overlapping interior scoring windows `(w_lo, w_hi, score_from)` matching `nanotb.bpb`."""
    L = hi - lo
    if L <= 1:
        return []
    if L <= T:
        return [(lo, hi, 0)]
    stride = max(1, T // 2)
    wins = [(lo, lo + T, 0)]
    covered = lo + T
    while covered < hi:
        w_lo = min(covered - (T - stride), hi - T)
        w_hi = w_lo + T
        score_from = max(0, covered - w_lo - 1)
        wins.append((w_lo, w_hi, score_from))
        covered = w_hi
    return wins


def fit_session_pointer(
    models,
    ctok,
    toks,
    cats,
    offs,
    canon_lut,
    rank: int,
    world: int,
    seed: int,
    holdout_indices,
    out_dir: str,
    n_stage1_iters: int = 180,
    n_stage2_iters: int = 60,
    ptr_stage1_indices=None,
    ptr_oos_indices=None,
    ens_cfg: dict | None = None,
    dyn_cfgs: list | None = None,
    head_fishers: list | None = None,
    d_qk: int = 96,
    stage1_temp: float = 1.40,
    force_save: bool = False,
):
    """Cached Dual-Depth (`L//2 + L-1`) 2-Stage Unseen-Repo SessionPointer fitter (`#4d468e5`, `#fa557ca`, `#e3aa28b`):
       - Pre-extracts cached `(ids, h_dual, qi, lm_qi)` windows ONCE per rank (`~3.5s` on 8xH100):
         * `unseen_cache`: unseen singleton-repo `ptr_oos_indices` at exact calibrated DynEval+Ensemble `T=1.0`.
         * `seen_cache`: diverse `ptr_stage1_indices` softened by `stage1_temp=1.40` to prevent gate memorization collapse.
       - Stage 1: cosine-LR AdamW over `unseen_cache + seen_cache` (`wd=0.02`, `d_qk=96`).
       - Stage 2: freeze projections, fine-tune `(controls[-1], mix)` purely on `unseen_cache` (`T=1.0`).
       - Evaluates exact sliding-window all-argument-token BPB on strictly disjoint `holdout_indices` and saves
         `pointer.pt` ONLY if `best_ptr_bpb < s1_base_bpb - 1e-5` (unless `force_save=True` for smoke tests).
    """
    import time as _time
    import model as M_mod

    t_ptr0 = _time.perf_counter()
    if not isinstance(models, (list, tuple)):
        models = [models]
    device = models[0].embed.weight.device
    dims = [int(m.c["hidden"]) for m in models]
    tot_dim = 2 * sum(dims)  # Dual-Depth: `[rms_norm(h_final), h_mid]` per member
    T = int(models[0].c["seq_len"])
    canon_t, emit_t, coal_meta = build_pointer_tables(ctok, canon_lut)
    head = MultiViewSessionPointer(tot_dim, canon_t, emit_t, coal_meta=coal_meta, d_qk=int(d_qk)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    rope_helpers = [M_mod._M(m, ctok, device, T) for m in models]
    eot_id = rope_helpers[0].eot_id
    tc_enter = rope_helpers[0]._tc_enter
    tc_leave = rope_helpers[0]._tc_leave
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)
    role_tbl = rope_helpers[0]._role_tbl
    bij_lut = rope_helpers[0]._bij_lut

    K = len(models)
    if ens_cfg and "weights" in ens_cfg and len(ens_cfg["weights"]) == K:
        w_ens = [float(x) for x in ens_cfg["weights"]]
        temps = [float(x) for x in ens_cfg.get("temps", [1.0] * K)]
    else:
        w_ens = [1.0 / float(K)] * K
        temps = [1.0] * K

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    holdout_set = set(int(x) for x in holdout_indices)
    oos_set = set(int(x) for x in (ptr_oos_indices or ())) - holdout_set
    doc_lens = offs[:, 1] - offs[:, 0]

    if ptr_stage1_indices is not None and len(ptr_stage1_indices) > 0:
        s1_docs = [
            int(i) for i in ptr_stage1_indices
            if (int(i) not in holdout_set) and (int(i) not in oos_set) and int(doc_lens[int(i)]) >= 4
        ]
    else:
        s1_docs = [
            i for i in range(len(offs))
            if (i not in holdout_set) and (i not in oos_set) and int(doc_lens[i]) >= 4
        ]
    if not s1_docs:
        s1_docs = [i for i in range(len(offs)) if int(doc_lens[i]) >= 2]

    oos_docs_all = sorted(
        (int(i) for i in oos_set if int(doc_lens[int(i)]) >= 4),
        key=lambda idx: (-min(T, int(doc_lens[idx])), idx),
    )
    val_docs = sorted(
        (i for i in holdout_set if int(doc_lens[i]) >= 4),
        key=lambda idx: (-min(T, int(doc_lens[idx])), idx),
    )[rank::world]

    use_dyn_oos = bool(dyn_cfgs and any(bool(d.get("enabled", False)) for d in dyn_cfgs if d))

    @torch.no_grad()
    def _compute_doc_h_and_lm(
        ids: torch.Tensor, ids_list: list, ix: torch.Tensor | None, use_dyn: bool, extra_temp: float = 1.0
    ):
        cu, _, pos, dk = M_mod.doc_boundaries_and_pos(ids[None], eos_id=eos_id)
        log_pos = torch.log1p(pos.float() * (1.0 / 16.0))
        sink_local = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
        h_parts = []
        logp_parts = []
        role_cache = {}

        for k_idx, (m_k, rh_k) in enumerate(zip(models, rope_helpers)):
            cos_p, sin_p = rh_k.compute_rope(ids[None], pos)
            hk, h_mid_k = m_k.hidden(
                ids, cos_p, sin_p, dk, cu, max(1, len(ids)),
                log_pos=log_pos, sink_local=sink_local, return_mid=True,
            )
            hk = hk.detach()
            h_parts.append(M_mod.fuse_dual_depth_ptr_feat(hk, h_mid_k.detach()))
            dcfg_k = dyn_cfgs[k_idx] if (use_dyn and dyn_cfgs and k_idx < len(dyn_cfgs)) else None
            fsh_k = head_fishers[k_idx] if (head_fishers and k_idx < len(head_fishers)) else None
            eta_sum = 0.0
            if dcfg_k:
                eta_sum = (
                    float(dcfg_k.get("eta_ultra", 0.0))
                    + float(dcfg_k.get("eta_fast", 0.0))
                    + float(dcfg_k.get("eta_slow", 0.0))
                    + float(dcfg_k.get("lr_head", 0.0))
                )
            if dcfg_k and bool(dcfg_k.get("enabled", False)) and eta_sum > 0.0 and len(ids) > int(dcfg_k.get("chunk", 128)):
                wt_id = round(float(dcfg_k.get("w_think_ident", 0.12)), 4)
                if wt_id not in role_cache:
                    wnp, rnp = M_mod.compute_causal_role_and_reset(ids_list, role_tbl, w_think_ident=wt_id)
                    wtgt = torch.from_numpy(wnp).to(device=device, dtype=torch.float32)
                    role_cache[wt_id] = (wnp, rnp, wtgt)
                w_np, reset_np, w_tgt = role_cache[wt_id]
                Wh0 = m_k.lm_head.weight.detach().float()
                lg_full = M_mod.dyn_logits_from_h_static(
                    Wh0, hk, ids, w_tgt, w_np, reset_np, fsh_k, dcfg_k, bij_lut=bij_lut
                )
                lg_sel = lg_full if ix is None else lg_full.index_select(0, ix)
            else:
                Wk = m_k.lm_head.weight.to(hk.dtype)
                h_sel = hk if ix is None else hk.index_select(0, ix)
                lg_sel = (h_sel @ Wk.t()).float()
            tau_k = max(0.25, float(temps[k_idx]) * float(extra_temp))
            lp_k = F.log_softmax(lg_sel / tau_k, dim=-1) + math.log(max(1e-8, w_ens[k_idx]))
            logp_parts.append(lp_k)

        h_cat = h_parts[0] if len(h_parts) == 1 else torch.cat(h_parts, dim=-1)
        lm_out = logp_parts[0]
        for lp_next in logp_parts[1:]:
            lm_out = torch.logaddexp(lm_out, lp_next)
        return h_cat, lm_out

    def _valid_ptr_queries(ids_t: torch.Tensor, w_lo: int, w_hi: int, score_from: int = 0) -> np.ndarray:
        tags = np.asarray(cats[w_lo + 1 : w_hi])
        is_arg = (tags == 6) | (tags == 7)
        if score_from > 0:
            is_arg[:score_from] = False
        if tc_enter >= 0 and tc_leave >= 0:
            tc_ix = tool_call_positions(ids_t, tc_enter, tc_leave, eot_id, eos_id=eos_id)
            if tc_ix.numel() > 0:
                tc_mask = np.zeros(len(tags), dtype=bool)
                tc_np = tc_ix.detach().cpu().numpy()
                tc_np = tc_np[(tc_np >= 0) & (tc_np < len(tags))]
                tc_mask[tc_np] = True
                qi = np.flatnonzero(is_arg & tc_mask)
                if len(qi) > 0:
                    return qi
        qi = np.flatnonzero(is_arg)
        return qi

    @torch.no_grad()
    def _build_window_cache(doc_pool: list[int], max_wins: int, use_dyn: bool, extra_temp: float) -> list[dict]:
        if not doc_pool or max_wins <= 0:
            return []
        cand_wins = []
        for doc in doc_pool:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            for w_lo, w_hi, sc_from in _sliding_doc_windows(lo, hi, T):
                cand_wins.append((w_lo, w_hi, sc_from))
        my_wins = cand_wins[rank::world]
        if len(my_wins) > max_wins:
            pick = sorted(int(x) for x in rng.choice(len(my_wins), size=max_wins, replace=False))
            my_wins = [my_wins[i] for i in pick]
        cache = []
        for w_lo, w_hi, sc_from in my_wins:
            arr = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
            if len(arr) < 4:
                continue
            ids_t = torch.from_numpy(arr).to(device)
            qi = _valid_ptr_queries(ids_t, w_lo, w_hi, score_from=sc_from)
            if len(qi) == 0:
                qi = np.arange(max(0, sc_from), len(arr) - 1, dtype=np.int64)
            if len(qi) == 0:
                continue
            if len(qi) > 3072:
                qi = np.sort(rng.choice(qi, size=3072, replace=False)).astype(np.int64)
            qi_t = torch.as_tensor(qi, device=device, dtype=torch.long)
            h_cat, lm_qi = _compute_doc_h_and_lm(ids_t, arr.tolist(), qi_t, use_dyn=use_dyn, extra_temp=extra_temp)
            cache.append({
                "ids_cpu": torch.from_numpy(arr.copy()),
                "qi_np": np.asarray(qi, dtype=np.int64),
                "h_cpu": h_cat.to(dtype=torch.bfloat16, device="cpu").contiguous(),
                "lm_cpu": lm_qi.to(dtype=torch.bfloat16, device="cpu").contiguous(),
            })
        return cache

    max_oos_wins = 2 if force_save else 14
    max_s1_wins = 2 if force_save else 10
    s1_Order = list(s1_docs)
    s1_shuf_rng = np.random.default_rng((int(seed), 7771))
    s1_shuf_rng.shuffle(s1_Order)

    unseen_cache = _build_window_cache(oos_docs_all, max_wins=max_oos_wins, use_dyn=use_dyn_oos, extra_temp=1.0)
    seen_cache = _build_window_cache(
        s1_Order[: max(len(oos_docs_all), world * max_s1_wins * 2)],
        max_wins=max_s1_wins,
        use_dyn=False,
        extra_temp=max(1.0, float(stage1_temp)),
    )
    s1_cache = unseen_cache + seen_cache
    if not s1_cache:
        s1_cache = _build_window_cache(s1_Order[: max(4, world * 2)], max_wins=2, use_dyn=False, extra_temp=1.0)
    s2_cache = unseen_cache if unseen_cache else s1_cache
    t_extract_s = _time.perf_counter() - t_ptr0

    def _sync_grads(params):
        if world > 1 and dist.is_initialized():
            active = [p for p in params if p.requires_grad and p.grad is not None]
            if active:
                flat_g = torch.cat([p.grad.flatten() for p in active])
                dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
                for p, g in zip(active, flat_g.split([p.numel() for p in active])):
                    p.grad.copy_(g.view_as(p))

    @torch.no_grad()
    def _build_val_cache(use_dyn: bool) -> list[dict]:
        vcache = []
        for doc in val_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            for w_lo, w_hi, sc_from in _sliding_doc_windows(lo, hi, T):
                arr = np.asarray(toks[w_lo:w_hi], dtype=np.int64)
                if len(arr) < 4:
                    continue
                ids = torch.from_numpy(arr).to(device)
                tags = np.asarray(cats[w_lo + 1 : w_hi])
                is_arg = (tags == 6) | (tags == 7)
                if sc_from > 0:
                    is_arg[:sc_from] = False
                qi_arg = np.flatnonzero(is_arg)
                if len(qi_arg) == 0:
                    if not force_save:
                        continue
                    qi_arg = np.arange(max(0, sc_from), len(arr) - 1, dtype=np.int64)
                if len(qi_arg) == 0:
                    continue
                qi_t = torch.as_tensor(qi_arg, device=device, dtype=torch.long)
                h_cat, lm_arg = _compute_doc_h_and_lm(ids, arr.tolist(), qi_t, use_dyn=use_dyn, extra_temp=1.0)
                tgt_all = ids.index_select(0, qi_t + 1)
                lm_logp = F.log_softmax(lm_arg.float(), dim=-1)
                base_nll_all = -lm_logp.gather(1, tgt_all[:, None])[:, 0]

                if tc_enter >= 0 and tc_leave >= 0:
                    tc_ix = tool_call_positions(ids, tc_enter, tc_leave, eot_id, eos_id=eos_id)
                    if tc_ix.numel() > 0:
                        tc_mask = torch.zeros(len(arr), dtype=torch.bool, device=device)
                        tc_mask[tc_ix.clamp(0, len(arr) - 1)] = True
                        in_tc = tc_mask.index_select(0, qi_t)
                    else:
                        in_tc = torch.zeros_like(qi_t, dtype=torch.bool)
                else:
                    in_tc = torch.ones_like(qi_t, dtype=torch.bool)

                tc_slots = torch.nonzero(in_tc, as_tuple=False).squeeze(-1)
                non_tc_nll_sum = float(base_nll_all.masked_select(~in_tc).sum().double().item())
                base_nll_sum = float(base_nll_all.sum().double().item())
                n_bytes = float(ctok.pb_lens[tgt_all.detach().cpu().numpy()].sum())
                vcache.append({
                    "ids_cpu": torch.from_numpy(arr.copy()),
                    "h_cpu": h_cat.to(dtype=torch.bfloat16, device="cpu").contiguous(),
                    "ix_tc_cpu": qi_t.index_select(0, tc_slots).to(device="cpu").contiguous(),
                    "lm_tc_cpu": lm_logp.index_select(0, tc_slots).to(dtype=torch.bfloat16, device="cpu").contiguous(),
                    "tgt_tc_cpu": tgt_all.index_select(0, tc_slots).to(device="cpu").contiguous(),
                    "non_tc_nll_sum": non_tc_nll_sum,
                    "base_nll_sum": base_nll_sum,
                    "n_tok": int(base_nll_all.numel()),
                    "n_bytes": n_bytes,
                })
        return vcache

    val_cache = _build_val_cache(use_dyn=use_dyn_oos)

    @torch.no_grad()
    def _eval_holdout() -> tuple[float, float, int]:
        st = torch.zeros(4, device=device, dtype=torch.float64)
        h_dt = torch.bfloat16 if (device.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1") else torch.float32
        head.eval()
        for rec in val_cache:
            ix_tc_cpu = rec["ix_tc_cpu"]
            tc_nll_sum = 0.0
            if ix_tc_cpu.numel() > 0:
                ids = rec["ids_cpu"].to(device=device, non_blocking=True)
                h_cat = rec["h_cpu"].to(device=device, dtype=h_dt, non_blocking=True)
                state = head.prepare(ids, h_cat, eos_id=eos_id, bos_id=bos_id)
                n_tc = int(ix_tc_cpu.numel())
                for s0 in range(0, n_tc, 128):
                    s1 = min(n_tc, s0 + 128)
                    ix_c = ix_tc_cpu[s0:s1].to(device=device, non_blocking=True)
                    lm_c = rec["lm_tc_cpu"][s0:s1].to(device=device, dtype=torch.float32, non_blocking=True)
                    tgt_c = rec["tgt_tc_cpu"][s0:s1].to(device=device, non_blocking=True)
                    nll_c, _ = head(ids, h_cat, ix_c, lm_c, state, target=tgt_c)
                    tc_nll_sum += float(nll_c.sum().double().item())
            st[0] += rec["non_tc_nll_sum"] + tc_nll_sum
            st[1] += rec["base_nll_sum"]
            st[2] += float(rec["n_tok"])
            st[3] += rec["n_bytes"]
        if world > 1 and dist.is_initialized():
            dist.all_reduce(st)
        b_cnt = max(1.0, float(st[3].item()))
        return (
            float(st[0].item()) / (b_cnt * math.log(2.0)),
            float(st[1].item()) / (b_cnt * math.log(2.0)),
            int(st[2].item()),
        )

    def _run_cached_stage(cache_list: list[dict], n_iters: int, lr_max: float, lr_min: float, wd: float, params, tag: str):
        if n_iters <= 0 or not cache_list:
            return
        opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=wd, fused=(device.type == "cuda"))
        h_dt = torch.bfloat16 if (device.type == "cuda" or os.environ.get("NANOTB_CPU_BF16_TEST", "0") == "1") else torch.float32
        for it in range(int(n_iters)):
            prog = float(it) / float(max(1, n_iters - 1))
            lr_cur = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            opt.param_groups[0]["lr"] = lr_cur
            rec = cache_list[int(rng.integers(0, len(cache_list)))]
            ids = rec["ids_cpu"].to(device=device, non_blocking=True)
            h_cat = rec["h_cpu"].to(device=device, dtype=h_dt, non_blocking=True)
            qi_np = rec["qi_np"]
            Q = len(qi_np)
            sample_sz = min(192, max(1, Q))
            nll = base = None
            for _ in range(2):
                loc_sel = rng.choice(Q, size=sample_sz, replace=(Q < sample_sz))
                ix = torch.as_tensor(qi_np[loc_sel], device=device, dtype=torch.long)
                lm = rec["lm_cpu"].index_select(0, torch.from_numpy(loc_sel).long()).to(device=device, dtype=torch.float32)
                tgt = ids.index_select(0, ix + 1)
                state = head.prepare(ids, h_cat, eos_id=eos_id, bos_id=bos_id)
                nll, base = head(ids, h_cat, ix, lm, state, target=tgt)
                opt.zero_grad(set_to_none=True)
                nll.mean().backward()
                _sync_grads(params)
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()
            if (it % 60 == 0) and rank == 0 and nll is not None:
                print(
                    f"[{tag}] iter={it}/{n_iters} lr={lr_cur:.2e} nll={float(nll.detach().mean()):.4f} "
                    f"base={float(base.detach().mean()):.4f}",
                    flush=True,
                )

    # Stage 1: Full-projection training over cached unseen (T=1.0) + temperature-softened seen (T=1.40) windows
    head.train()
    head.set_stage2_trainable_only(False)
    _run_cached_stage(
        s1_cache, int(n_stage1_iters), lr_max=2.5e-3, lr_min=3.0e-4, wd=2e-2,
        params=list(head.parameters()), tag="pointer-s1",
    )

    s1_ptr_bpb, s1_base_bpb, n_val_toks = _eval_holdout()
    s1_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
    best_ptr_bpb = s1_ptr_bpb
    s2_ptr_bpb = s1_ptr_bpb

    # Stage 2: Wolpert OOS gate calibration purely on `unseen_cache` (`T=1.0`, `controls[-1]` + `mix` only)
    if int(n_stage2_iters) > 0 and len(unseen_cache) > 0:
        head.train()
        head.set_stage2_trainable_only(True)
        s2_params = [p for p in head.parameters() if p.requires_grad]
        _run_cached_stage(
            s2_cache, int(n_stage2_iters), lr_max=1.0e-3, lr_min=1.5e-4, wd=1e-2,
            params=s2_params, tag="pointer-s2",
        )
        head.set_stage2_trainable_only(False)
        s2_ptr_bpb, _, _ = _eval_holdout()
        if s2_ptr_bpb <= s1_ptr_bpb:
            best_ptr_bpb = s2_ptr_bpb
        else:
            head.load_state_dict(s1_sd)
            if rank == 0:
                print(
                    f"[pointer-s2] reverted to s1 ({s2_ptr_bpb:.5f} > {s1_ptr_bpb:.5f})",
                    flush=True,
                )

    gain_bpb = float(s1_base_bpb - best_ptr_bpb)
    keep_ptr = bool((gain_bpb > 1e-5) or force_save)
    tot_ptr_s = _time.perf_counter() - t_ptr0
    ptr_info = {
        "kept": keep_ptr,
        "base_bpb": round(float(s1_base_bpb), 6),
        "s1_ptr_bpb": round(float(s1_ptr_bpb), 6),
        "s2_ptr_bpb": round(float(s2_ptr_bpb), 6),
        "best_ptr_bpb": round(float(best_ptr_bpb), 6),
        "gain_bpb": round(gain_bpb, 6),
        "val_tokens": int(n_val_toks),
        "unseen_wins_rank0": len(unseen_cache),
        "seen_wins_rank0": len(seen_cache),
        "extract_s": round(t_extract_s, 2),
        "fit_total_s": round(tot_ptr_s, 2),
        "d_qk": int(d_qk),
        "d_in": int(tot_dim),
    }

    if rank == 0:
        final_pt = os.path.join(out_dir, "pointer.pt")
        print(
            f"[pointer holdout] kept={keep_ptr} ptr_bpb={best_ptr_bpb:.5f} (s1={s1_ptr_bpb:.5f}, s2={s2_ptr_bpb:.5f}) "
            f"base_bpb={s1_base_bpb:.5f} gain={gain_bpb:+.5f} tokens={n_val_toks} "
            f"wins=({len(unseen_cache)}u+{len(seen_cache)}s/rk) time={tot_ptr_s:.1f}s",
            flush=True,
        )
        if keep_ptr:
            tmp_pt = os.path.join(out_dir, f"pointer.pt.tmp.{os.getpid()}")
            torch.save(head.state_dict(), tmp_pt)
            os.replace(tmp_pt, final_pt)
        elif os.path.isfile(final_pt):
            os.remove(final_pt)
    if world > 1 and dist.is_initialized():
        dist.barrier()
    return (head.eval() if keep_ptr else None), ptr_info



def calibrate_rendercopy_bonus(
    scorer_wrap,
    ctok,
    holdout_texts,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Calibrates `RenderCopyBonus` (`RenderCopyV2`) with exact `nanotb.bpb.plan` windows & longest-first sharding."""
    from nanotb.bpb import plan as bpb_plan
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    saved_bonus = getattr(scorer_wrap, "bonus", None)
    scorer_wrap.bonus = None

    # Pre-plan all windows on every rank (fast CPU tokenization) and shard longest-first across `world` ranks!
    doc_records = []
    windows = []
    bos_id = getattr(scorer_wrap, "bos_id", None)
    for d, txt in enumerate(holdout_texts):
        ids = ctok.encode(txt)
        if len(ids) < 4:
            continue
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        mask = model_output_mask(txt, np.asarray(ctok.token_offsets(txt), dtype=np.int64).reshape(-1, 2), spans)
        part = int(d % 5 == 0)
        s_bytes = span_bytes(txt, spans)
        rec_idx = len(doc_records)
        doc_records.append((ids, mask, part, s_bytes))
        for lo, hi, s, prepend in bpb_plan(len(ids), seq_len, bos_id, ids[0]):
            idx_rel = np.nonzero(mask[lo + s : hi])[0]
            if len(idx_rel) > 0:
                win_len = (hi - lo) + (1 if prepend else 0)
                windows.append((win_len, rec_idx, lo, hi, s, prepend, idx_rel))

    windows.sort(key=lambda w: (-w[0], w[1], w[2]))

    samples = [[], []]
    nll_sums = np.zeros(2, dtype=np.float64)
    byte_sums = np.zeros(2, dtype=np.float64)
    for _, _, part, sb in doc_records:
        byte_sums[part] += sb

    with torch.no_grad():
        for w_item in windows[rank::world]:
            _, rec_idx, lo, hi, s, prepend, idx_rel = w_item
            ids, _, part, _ = doc_records[rec_idx]
            y = ([bos_id] + ids[lo:hi]) if prepend else ids[lo:hi]
            shift = 0 if prepend else -1
            # Target token `ids[lo + s + r]` sits at `y[s + r + (1 if prepend else 0)]`, predicted by `logits[q]`
            q_pos = idx_rel + s + shift
            y_t = torch.as_tensor(y, device=device, dtype=torch.long)
            logits = scorer_wrap.logits(y_t[None])[0]
            p, c, f = rendercopy_candidates(y, ctok)
            if len(p) > 0:
                sel = np.isin(p, q_pos)
                p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(q_pos), 256):
                z = torch.as_tensor(q_pos[i : i + 256], device=device, dtype=torch.long)
                lg = logits.index_select(0, z).float()
                nll_sums[part] += F.cross_entropy(lg, y_t.index_select(0, z + 1), reduction="sum").item()
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i : i + 512], device=device, dtype=torch.long)
                ck = torch.as_tensor(c[i : i + 512], device=device, dtype=torch.long)
                fk = torch.as_tensor(f[i : i + 512], device=device, dtype=torch.float32)
                lg = logits.index_select(0, z).float()
                g, lse, _ = enrich_rendercopy_features(lg, ck, fk)
                tgt = y_t.index_select(0, z + 1)[:, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
            del logits

    scorer_wrap.bonus = saved_bonus

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v, dim=0) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]), nll_sums)
    allparts = [None] * world
    if use_ddp and world > 1 and dist.is_initialized():
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    bonus_state = None
    info = {"status": "no_samples"}
    if rank == 0:
        tr_flat = _flatten([s[0] for s in allparts if s[0] is not None])
        va_flat = _flatten([s[1] for s in allparts if s[1] is not None])
        tot_nll = np.sum([s[2] for s in allparts], axis=0)
        if tr_flat is not None and len(tr_flat[0]) >= 8:
            if va_flat is None or len(va_flat[0]) == 0:
                va_flat = tr_flat
            data = tuple(v.to(device) for v in tr_flat)
            valid = tuple(v.to(device) for v in va_flat)
            net = RenderCopyBonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=7e-3)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(dim=1)) - torch.log1p(
                    (torch.exp((b - ll).clamp(max=50.0)) * hit.to(torch.float32)).sum(dim=1)
                )

            n_steps = 80 if smoke_mode else 400
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_steps):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = _cost(*(v.index_select(0, ind) for v in data)).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()

            with torch.no_grad():
                gain_nats = -sum(
                    _cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            val_bytes = max(1.0, float(byte_sums[1] if byte_sums[1] > 0 else byte_sums[0]))
            base_nll_val = float(tot_nll[1] if byte_sums[1] > 0 else tot_nll[0])
            base_bpb = base_nll_val / (val_bytes * math.log(2.0))
            gain_bpb = gain_nats / (val_bytes * math.log(2.0))
            info = {
                "status": "calibrated",
                "val_pointer_baseline_bpb": round(base_bpb, 6),
                "val_rendercopy_gain_bpb": round(gain_bpb, 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
            }
            print(f"[rendercopy] {info}", flush=True)
            if gain_nats > 0.0 or smoke_mode:
                bonus_state = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}

    if use_ddp and world > 1 and dist.is_initialized():
        obj_list = [(bonus_state, info)]
        dist.broadcast_object_list(obj_list, src=0)
        bonus_state, info = obj_list[0]
    return bonus_state, info
