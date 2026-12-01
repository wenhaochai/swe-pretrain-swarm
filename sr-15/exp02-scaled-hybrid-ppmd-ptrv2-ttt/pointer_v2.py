"""SessionPointerV2 + RenderCopyV2: 5-View Gapped Skip-Gram & Donor-Role Sparse Copy Head + Gutter-Stripped Span Bonus.

Builds on `sr-45/scaled-pointer-stack@336b80fc` (`pointer.py`, `fit_pointer.py`, `rendercopy.py`) with:
  1. 5 homomorphic emission views (`raw`, `esc`, `flip`, `double_esc`, `unesc`) aligned with `HOMO_V8_SYM_QUOTE`.
  2. 7 contiguous n-gram fingerprints `(1, 2, 3, 4, 6, 10, 16)` + 2 gapped skip-gram fingerprints
     (`skip_1_1`: `(c[t], c[t-2])`, `skip_2_1`: `(c[t], c[t-1], c[t-3], c[t-4])`) for immediate post-edit re-locking.
  3. 4-state prefix-causal donor-role biases (`other`, `<tool_response>`, `<think>`, `<tool_call>`).
  4. Exact `-inf` future (`lag < 0`) and `<|endoftext|>` document-boundary masking (`causal_max_diff == 0.0`).
  5. Two-phase fitting: Phase 1 representations on `train_docs` (conditioned on co-trained `CopyGate + 4-Stream PPM-D`),
     followed by Phase 2 L2-anchored unseen-repo mixer calibration on cross-fold `holdout` post-TTT logits.
"""
import collections
import json
import math
import os
import re

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_RE_TOK_GUTTER = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t")
_GUTTER_TEXT = re.compile(r"(?m)^ {0,8}[0-9]{1,7}(?:\t| ?\| ?|→ ?)")

CONTIG_LENS = (1, 2, 3, 4, 6, 10, 16)
EXACT_LENS = (1, 2, 4)
N_HASH = len(CONTIG_LENS) + len(EXACT_LENS) + 2  # 7 canon + 3 exact + 2 gapped (skip_1_1, skip_2_1) -> 12 hash scales
N_VIEWS = 5                    # raw, esc, flip, double_esc, unesc
N_ROLES = 4                    # 0: other, 1: tool_response, 2: think, 3: tool_call
RC_K, RC_NF = 12, 14


def _json_esc_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\r", b"\\r")
        .replace(b"\t", b"\\t")
    )


def _json_unesc_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        ch = b[i]
        if ch == 92 and i + 1 < n:
            nx = b[i + 1]
            if nx == 110:
                out.append(10)
                i += 2
                continue
            if nx == 116:
                out.append(9)
                i += 2
                continue
            if nx == 114:
                out.append(13)
                i += 2
                continue
            if nx == 34:
                out.append(34)
                i += 2
                continue
            if nx == 92:
                out.append(92)
                i += 2
                continue
        out.append(ch)
        i += 1
    return bytes(out)


def build_pointer_tables(ctok, canon_lut=None):
    """Builds canonical hash keys `[V]` and 5 homomorphic emission LUTs `[5, V]` (`int64`)."""
    V = int(ctok.vocab_size)
    raw = torch.arange(V, dtype=torch.long)
    esc = raw.clone()
    flip = raw.clone()
    double_esc = raw.clone()
    unesc = raw.clone()
    mr = ctok.mergeable_ranks

    if canon_lut is not None and len(canon_lut) >= V:
        keys = torch.as_tensor(canon_lut[:V], dtype=torch.long).clone()
    else:
        keys = raw.clone()
        for b, idx in mr.items():
            stripped = _RE_TOK_GUTTER.sub(b"", b)
            if stripped and stripped != b and stripped in mr:
                keys[idx] = int(mr[stripped])

    for b, i in mr.items():
        src = ctok.pb[int(keys[i])]
        e1 = _json_esc_bytes(src)
        e1_raw = _json_esc_bytes(b)
        esc_id = mr.get(e1, mr.get(e1_raw, i))
        esc[i] = int(esc_id)

        fl_b = b[1:] if b.startswith(b" ") else (b" " + b)
        flip[i] = int(mr.get(fl_b, i))

        e2 = _json_esc_bytes(e1)
        double_esc[i] = int(mr.get(e2, esc_id))

        u1 = _json_unesc_bytes(b)
        unesc[i] = int(mr.get(u1, i))

        if src.strip():
            keys[i] = int(mr.get(src.strip().lower(), int(keys[i])))

    emissions = torch.stack((raw, esc, flip, double_esc, unesc), dim=0)
    return keys, emissions, special_role_ids(ctok)


def special_role_ids(ctok):
    st = ctok.special_tokens
    return {
        "eos": int(ctok.eos_id),
        "eot": int(st.get("<|eot_id|>", -1)),
        "resp_s": int(st.get("<tool_response>", -1)),
        "resp_e": int(st.get("</tool_response>", -1)),
        "think_s": int(st.get("<think>", -1)),
        "think_e": int(st.get("</think>", -1)),
        "call_s": int(st.get("<tool_call>", -1)),
        "call_e": int(st.get("</tool_call>", -1)),
    }


def donor_roles_and_docs(ids: torch.Tensor, sp: dict):
    """Prefix-only document IDs `doc_id[j]` and 4-state donor roles `role[j]` (`0..3`) from `ids[0..j]`."""
    T = int(ids.shape[0])
    dev = ids.device
    if T == 0:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return z, z

    eos_id = int(sp["eos"])
    doc_id = torch.zeros(T, dtype=torch.long, device=dev)
    if T > 1 and eos_id >= 0:
        doc_id[1:] = torch.cumsum((ids[:-1] == eos_id).to(torch.long), dim=0)

    idx = torch.arange(1, T + 1, dtype=torch.long, device=dev)
    doc_reset = torch.zeros(T, dtype=torch.long, device=dev)
    if T > 1 and eos_id >= 0:
        doc_reset[1:] = torch.where(ids[:-1] == eos_id, idx[:-1], 0)
    doc_floor = doc_reset.cummax(0).values

    eot_id = int(sp["eot"])

    def _active(open_id: int, close_id: int) -> torch.Tensor:
        if open_id < 0 or close_id < 0:
            return torch.zeros(T, dtype=torch.bool, device=dev)
        op = torch.where(ids == open_id, idx, 0).cummax(0).values
        cl_mask = (ids == close_id) | ((ids == eot_id) if eot_id >= 0 else False)
        cl = torch.maximum(torch.where(cl_mask, idx, 0).cummax(0).values, doc_floor)
        return op > cl

    role = torch.zeros(T, dtype=torch.long, device=dev)
    role = torch.where(_active(sp["resp_s"], sp["resp_e"]), 1, role)
    role = torch.where(_active(sp["think_s"], sp["think_e"]), 2, role)
    role = torch.where(_active(sp["call_s"], sp["call_e"]), 3, role)
    return doc_id, role


def call_positions(ids: torch.Tensor, sp: dict) -> torch.Tensor:
    """Returns prefix-causal indices `pos` inside `<tool_call>...</tool_call>` where `pos < len(ids)`."""
    T = int(ids.shape[0])
    if T == 0 or int(sp["call_s"]) < 0 or int(sp["call_e"]) < 0:
        return torch.empty(0, dtype=torch.long, device=ids.device)
    _, role = donor_roles_and_docs(ids, sp)
    return torch.nonzero(role == 3, as_tuple=False).flatten()


class SessionPointerV2(nn.Module):
    """Sparse-query neural + multi-scale exact/gapped hash pointer head over 5 homomorphic views."""

    def __init__(self, d: int, canon: torch.Tensor, emissions: torch.Tensor, qk_dim: int = 64):
        super().__init__()
        self.d = int(d)
        self.qk_dim = int(qk_dim)
        self.register_buffer("canon", canon.to(torch.long))
        self.register_buffer("emissions", emissions.to(torch.long))
        self.key = nn.Linear(self.d, self.qk_dim, bias=False)
        self.valkey = nn.Linear(self.d, self.qk_dim, bias=False)
        self.query = nn.Linear(self.d, self.qk_dim, bias=False)

        # Controls layout (12 hash weights + 1 lag + 1 temp + 5 view priors + 4 donor-role biases = 23):
        #   [0..6]  : 7 canonical contiguous (1,2,3,4,6,10,16)
        #   [7..9]  : 3 exact token-ID contiguous (1,2,4)
        #   [10..11]: 2 canonical gapped (skip_1_1, skip_2_1)
        #   [12]    : recency log-lag decay
        #   [13]    : bilinear key temperature
        #   [14..18]: 5 view LM-prior scales
        #   [19..22]: 4 donor-role biases (other, tool_response, think, tool_call)
        n_ctrl = N_HASH + 2 + N_VIEWS + N_ROLES
        self.controls = nn.Sequential(nn.Linear(self.d, 64), nn.SiLU(), nn.Linear(64, n_ctrl))

        # Mix input: 64 (u) + 2 (lm_top, lm_ent) + N_VIEWS (peak-lse per view) + 2 (raw peak, raw expected lm) = 73
        n_mix_in = 64 + 2 + N_VIEWS + 2
        self.mix = nn.Sequential(nn.Linear(n_mix_in, 40), nn.SiLU(), nn.Linear(40, 1 + N_VIEWS))

        nn.init.zeros_(self.controls[-1].weight)
        init_ctrl = torch.tensor(
            [
                2.0, 1.5, 1.1, 1.0, 1.0, 1.0, 1.0,  # canonical contiguous (1,2,3,4,6,10,16)
                0.6, 0.9, 1.1,                      # exact token-ID contiguous (1,2,4)
                0.85, 0.95,                         # canonical gapped (skip_1_1, skip_2_1)
                0.20,                               # lag decay
                0.0,                                # key temp
                0.0, 0.0, 0.0, 0.0, 0.0,            # 5 view LM-prior scales
                -0.10, 0.25, -0.05, 0.15,           # donor-role biases (other, resp, think, call)
            ],
            dtype=torch.float32,
        )
        self.controls[-1].bias.data.copy_(init_ctrl)

        nn.init.zeros_(self.mix[-1].weight)
        # Bias toward base LM at init: base=2.2, raw=0.0, esc=-0.8, flip=-1.8, double_esc=-2.6, unesc=-2.6
        self.mix[-1].bias.data.copy_(torch.tensor([2.2, 0.0, -0.8, -1.8, -2.6, -2.6], dtype=torch.float32))

    def prepare(self, ids: torch.Tensor, h: torch.Tensor, sp: dict):
        T = int(ids.shape[0])
        hf = h.float()
        prev_k = F.pad(self.key(hf)[:-1], (0, 0, 1, 0))
        eos_id = int(sp["eos"])
        if T > 1 and eos_id >= 0:
            prev_k[1:] = prev_k[1:].masked_fill((ids[:-1] == eos_id)[:, None], 0.0)
        z = self.valkey(hf) + prev_k
        keys = F.normalize(z, dim=-1).to(h.dtype)

        doc_id, role = donor_roles_and_docs(ids, sp)
        c = self.canon[ids]
        raw_ids = ids.to(torch.long)
        P = 1000003

        hashes = []
        spans = []
        for n in CONTIG_LENS:
            u = c + 1
            for lag in range(1, n):
                prev = F.pad(c[:-lag], (lag, 0)) if lag < T else torch.zeros_like(c)
                u = u * P + prev + 1
            hashes.append(u)
            spans.append(n)

        for n in EXACT_LENS:
            u = raw_ids + 1
            for lag in range(1, n):
                prev = F.pad(raw_ids[:-lag], (lag, 0)) if lag < T else torch.zeros_like(raw_ids)
                u = u * P + prev + 1
            hashes.append(u)
            spans.append(n)

        # Gapped skip_1_1: (c[t], c[t-2]), span = 3
        c_m2 = F.pad(c[:-2], (2, 0)) if T > 2 else torch.zeros_like(c)
        h_skip_1_1 = (c + 1) * P + (c_m2 + 1)
        hashes.append(h_skip_1_1)
        spans.append(3)

        # Gapped skip_2_1: (c[t], c[t-1], c[t-3], c[t-4]), span = 5
        c_m1 = F.pad(c[:-1], (1, 0)) if T > 1 else torch.zeros_like(c)
        c_m3 = F.pad(c[:-3], (3, 0)) if T > 3 else torch.zeros_like(c)
        c_m4 = F.pad(c[:-4], (4, 0)) if T > 4 else torch.zeros_like(c)
        h_skip_2_1 = (((c + 1) * P + (c_m1 + 1)) * P + (c_m3 + 1)) * P + (c_m4 + 1)
        hashes.append(h_skip_2_1)
        spans.append(5)

        return keys, hashes, spans, self.emissions[:, ids], doc_id, role

    def forward(self, ids: torch.Tensor, h: torch.Tensor, pos: torch.Tensor, lm: torch.Tensor, state, target=None):
        keys, hashes, spans, emissions, doc_id, role = state
        T = int(ids.shape[0])
        hq = h[pos].float()
        u = self.controls[0](hq)
        u_act = F.silu(u)
        f = self.controls[-1](u_act)

        i_lag = N_HASH
        i_temp = N_HASH + 1
        i_vprior = N_HASH + 2
        i_role = N_HASH + 2 + N_VIEWS

        qp = F.normalize(self.query(hq), dim=-1)
        temp = 12.0 + 8.0 * f[:, i_temp:i_temp + 1].tanh()
        s = (qp @ keys.float().T) * temp

        j = torch.arange(T, device=ids.device)
        lag = pos[:, None] - j[None, :]
        same_doc = doc_id[pos, None] == doc_id[None, :]

        # Donor-role bias: role[j] in 0..3 -> f[:, i_role + role[j]]
        role_bias = f[:, i_role:i_role + N_ROLES].index_select(1, role)
        s = s + role_bias

        for i, (span, hx) in enumerate(zip(spans, hashes)):
            hx_prev = F.pad(hx[:-1], (1, 0))
            valid_q = (pos >= (span - 1))
            if span >= 2:
                q_lo = (pos - (span - 1)).clamp_min(0)
                valid_q = valid_q & (doc_id[pos] == doc_id[q_lo])
            valid_j = (j >= span)
            if span >= 2:
                j_hi = (j - 1).clamp_min(0)
                j_lo = (j - span).clamp_min(0)
                valid_j = valid_j & (doc_id[j_hi] == doc_id[j_lo])
            same = (hx[pos, None] == hx_prev[None, :]) & valid_q[:, None] & valid_j[None, :]
            s = s + f[:, i:i + 1] * same

        s = s - F.softplus(f[:, i_lag:i_lag + 1]) * 0.4 * torch.log1p(lag.clamp_min(0).float())

        # Strict causal + same-document mask; note j == pos always has lag == 0 and same_doc == True,
        # so every row has >= 1 finite entry (zero NaN risk, exact 0.0 future leakage!).
        invalid = (lag < 0) | (~same_doc)

        lm = F.log_softmax(lm.float(), dim=-1)
        lm_top = lm.amax(1, keepdim=True)
        lm_ent = -(lm.exp() * lm).sum(1, keepdim=True)
        features = [u_act, lm_top, lm_ent]
        experts = []

        for v_i in range(N_VIEWS):
            emit = emissions[v_i]
            sim = s + torch.sigmoid(f[:, i_vprior + v_i:i_vprior + v_i + 1]) * lm[:, emit]
            sim = sim.masked_fill(invalid, float("-inf"))
            w = torch.softmax(sim, dim=-1)
            peak = sim.amax(1, keepdim=True)
            lse = torch.logsumexp(sim, dim=-1, keepdim=True)
            features.append(peak - lse)
            if v_i == 0:
                features.append(peak * 0.1)
                features.append((w * lm[:, emit]).sum(1, keepdim=True))
            if target is None:
                votes = torch.zeros_like(lm).scatter_add_(1, emit.expand(len(pos), -1), w)
            else:
                votes = (w * (target[:, None] == emit)).sum(1)
            experts.append(votes)

        gates = self.mix(torch.cat(features, dim=1)).softmax(dim=1)
        if target is None:
            c_prob = sum(gates[:, v_i + 1:v_i + 2] * p for v_i, p in enumerate(experts))
            return torch.logaddexp(
                lm + gates[:, :1].clamp_min(1e-15).log(),
                c_prob.clamp_min(1e-38).log(),
            )
        base = lm.gather(1, target[:, None])[:, 0]
        p = gates[:, 0] * base.exp() + sum(gates[:, v_i + 1] * v for v_i, v in enumerate(experts))
        return -p.clamp_min(1e-36).log(), -base


@torch.no_grad()
def apply_pointer_inplace(
    pointer: SessionPointerV2,
    ids_1d: torch.Tensor,
    h_static: torch.Tensor,
    logits: torch.Tensor,
    sp: dict,
    q_chunk: int = 256,
    alpha: float = 1.0,
    temp: float = 1.0,
) -> torch.Tensor:
    """Applies `SessionPointerV2` on `<tool_call>` positions of `logits` (`[T, V]`) in L2-friendly slices."""
    if alpha <= 0.0:
        return logits
    pos_all = call_positions(ids_1d, sp)
    if pos_all.numel() == 0:
        return logits
    state = pointer.prepare(ids_1d, h_static, sp)
    n_q = int(pos_all.numel())
    inv_temp = 1.0 / max(float(temp), 1e-4)
    use_shrink = alpha < 0.999999
    log_1ma = math.log(max(1e-12, 1.0 - float(alpha))) if use_shrink else 0.0
    log_a = math.log(max(1e-12, float(alpha))) if use_shrink else 0.0
    for a in range(0, n_q, q_chunk):
        p_sl = pos_all[a:a + q_chunk]
        lg_sl = logits[p_sl].float()
        lse_sl = torch.logsumexp(lg_sl, dim=-1, keepdim=True)
        lg_in = lg_sl * inv_temp if abs(inv_temp - 1.0) > 1e-6 else lg_sl
        ptr_lp = pointer(ids_1d, h_static, p_sl, lg_in, state)
        if use_shrink:
            lm_lp = lg_sl - lse_sl
            ptr_lp = torch.logaddexp(lm_lp + log_1ma, ptr_lp + log_a)
        logits[p_sl] = (ptr_lp + lse_sl).to(logits.dtype)
    return logits


# --------------------- RenderCopyV2: Multi-Line Gutter-Stripped Escaped Span Bonus (Document-Boundary Safe)
def rendercopy_candidates(ids, ctok):
    """Prefix-only retrieval over raw history and gutter-stripped JSON-escaped completed spans.
    Resets cleanly at `<|endoftext|>` (`eos_id`) so multi-document windows have zero cross-doc leakage.
    """
    raw = [int(x) for x in ids]
    eos_id = int(ctok.eos_id)
    starts = ctok.special_tokens
    response = int(starts.get("<tool_response>", -1))
    endresp = int(starts.get("</tool_response>", -1))
    think = int(starts.get("<think>", -1))
    endthink = int(starts.get("</think>", -1))
    call = int(starts.get("<tool_call>", -1))
    endcall = int(starts.get("</tool_call>", -1))
    eot = int(starts.get("<|eot_id|>", -1))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_start = 0

    def _reset_doc(new_start: int):
        nonlocal streams, closed, tables, doc_start
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]
        doc_start = new_start

    def add(seqno: int, j: int):
        s = streams[seqno]
        lo_bound = doc_start if seqno == 0 else 0
        if j - 1 < lo_bound:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=6)
        q.append((seqno, j, lo_bound))
        if j - 3 >= lo_bound:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=32)
            q3.append((seqno, j, lo_bound))

    def render(lo: int, hi: int):
        lo = max(lo, doc_start)
        if hi <= lo:
            return
        text = ctok.decode(raw[lo:hi])
        stripped = _GUTTER_TEXT.sub("", text)
        variants = [text, stripped] if stripped != text else [text]
        for s_txt in variants:
            z = json.dumps(s_txt, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = ctok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None

    for i, tid in enumerate(raw):
        if i > doc_start:
            add(0, i)
        if tid == eos_id:
            _reset_doc(i + 1)
            in_call = False
            span_start = None
            tail = b""
            last_field = 0
            continue
        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            if span_start is not None:
                render(span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        elif tid == endcall or tid == eot:
            in_call = False
        if not in_call:
            continue

        tail = (tail + ctok.pb[tid])[-48:]
        for f_idx, key_b in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key_b in tail:
                last_field = f_idx

        best = {}
        has_tri = (i - 2) >= doc_start
        tri_key = (raw[i - 2], raw[i - 1], tid) if has_tri else None
        max_q_back = i - doc_start + 1

        for role_i, (t1, t3) in enumerate(tables):
            seen = set()
            qs = (t3.get(tri_key, ()) if has_tri else (), t1.get(tid, ()))
            for q in qs:
                for no, j, lo_b in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    limit = min(128, max_q_back, j - lo_b)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    ent = best.get(nxt)
                    if ent is None:
                        ent = best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    ent[2 + role_i] += 1
                    if score > ent[role_i][0]:
                        ent[role_i] = (score, n, max(0, age))

        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:RC_K]
        ii = [0] * RC_K
        ff = np.zeros((RC_K, RC_NF), dtype=np.float32)
        for k, t_cand in enumerate(ordered):
            r, e, rc, ec = best[t_cand]
            ii[k] = t_cand
            ff[k] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                math.log1p(len(best)) / 3.0,
                min(1.0, math.log1p(max(0, i - lo)) / 6.0),
                *[float(last_field == v) for v in range(1, 6)],
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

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
        nn.init.constant_(self.net[-1].bias, -4.5)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich_rendercopy(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
    lp = logits_f.gather(1, c) - lse
    max_gap = ((logits_f.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, RC_K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_gap], dim=2)
    return ff, lse, lp


@torch.no_grad()
def apply_rendercopy_inplace(
    net: RenderCopyBonus,
    ids_1d,
    logits: torch.Tensor,
    ctok,
    sp=None,
    scale: float = 1.0,
) -> torch.Tensor:
    if scale <= 0.0:
        return logits
    ids_cpu = ids_1d.detach().cpu().tolist() if isinstance(ids_1d, torch.Tensor) else ids_1d
    pos, cc, ff = rendercopy_candidates(ids_cpu, ctok)
    if len(pos) == 0:
        return logits
    dev = logits.device
    log_sc = math.log(max(float(scale), 1e-8)) if abs(float(scale) - 1.0) > 1e-6 else 0.0
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = logits.index_select(0, z).float()
        f_en, lse, lp = enrich_rendercopy(rows, c, f)
        b = net(f_en)
        if log_sc != 0.0:
            b = b + log_sc
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            updated = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(logits.dtype)
            logits[z[r], c[r, k]] = updated
    return logits
