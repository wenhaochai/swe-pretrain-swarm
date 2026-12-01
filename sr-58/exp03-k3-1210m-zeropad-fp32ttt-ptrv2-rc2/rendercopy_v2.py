"""Strictly causal RenderCopyV2 residual over raw history + completed JSON-rendered/de-guttered spans.

Builds on sr-45/scaled-pointer-stack@336b80fc (#796b380, #75def30) and sr-42 (#6412f25):
  - Indexes raw history AND completed <tool_response>/<think> spans (both original and cat -n
    gutter-stripped) re-encoded as RFC-8259 JSON string interiors to cross BPE boundaries that
    single-token pointer tables cannot bridge.
  - Adds a 2-gram (t2) index alongside 1-gram (t1) and 3-gram (t3) (m1=12, m2=16, m3=30) to catch
    short (<32B) code identifier/path repeats.
  - Resets all streams and suffix tables on <eos> for strict multi-document isolation.
  - Zero cross-call state; strictly prefix-only (inserts i-1 -> i at step i, renders spans only on
    closing </tool_response> or </think> tokens).
"""
import collections
import json
import math
import re

import numpy as np
import torch
import torch.nn as nn

K = 12
NF = 14
T1_MAXLEN = 16
T2_MAXLEN = 16
T3_MAXLEN = 30
GUTTER_RE = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_GUTTER_RE = re.compile(r"(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n\t:]{1,120}:[0-9]{1,6}[:-])")
DIFF_HUNK_RE = re.compile(r"(?m)^@@ -[0-9]")
DIFF_LINE_RE = re.compile(r"(?m)^[+-](?![+-]{2})")
_FIELD_KEYS = (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":')
_LOG1P_LUT = tuple(math.log1p(i) for i in range(65537))
_LOG1P_MAX = len(_LOG1P_LUT) - 1


def _log1p_fast(x: int) -> float:
    return _LOG1P_LUT[x] if 0 <= x <= _LOG1P_MAX else math.log1p(x)


def candidates(ids, tok, eos_id: int = -1):
    """Extract strictly causal top-K copy candidates and 14 features inside <tool_call> spans."""
    raw = [int(x) for x in ids]
    starts = tok.special_tokens
    response = starts.get("<tool_response>", -2)
    endresp = starts.get("</tool_response>", -2)
    think = starts.get("<think>", -2)
    endthink = starts.get("</think>", -2)
    call = starts.get("<tool_call>", -2)
    endcall = starts.get("</tool_call>", -2)
    eot = starts.get("<|eot_id|>", -2)
    start_hdr = starts.get("<|start_header_id|>", -2)
    end_hdr = starts.get("<|end_header_id|>", -2)
    if eos_id < 0:
        eos_id = getattr(tok, "eos_id", -2)

    # Byte pieces lookup for field-key tail detection
    pb = getattr(tok, "pb", None)
    if pb is None:
        V = tok.vocab_size
        pb = [b""] * V
        for b_seq, tid in tok.mergeable_ranks.items():
            if 0 <= int(tid) < V:
                pb[int(tid)] = b_seq

    streams = [raw]
    closed = [-1]
    # tables[role] = (t1, t2, t3) for role 0 (raw stream) and role 1 (JSON-rendered spans)
    tables = [[{}, {}, {}], [{}, {}, {}]]
    doc_start = 0

    def _reset(new_start: int):
        nonlocal streams, closed, tables, doc_start
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}, {}], [{}, {}, {}]]
        doc_start = new_start

    _deque = collections.deque

    def _add(seqno: int, j: int, min_j: int = 1):
        s = streams[seqno]
        t1, t2, t3 = tables[1 if seqno != 0 else 0]
        entry = (seqno << 24) | j
        k1 = s[j - 1]
        q1 = t1.get(k1)
        if q1 is None:
            t1[k1] = entry
        elif type(q1) is int:
            t1[k1] = _deque((q1, entry), maxlen=T1_MAXLEN)
        else:
            q1.append(entry)
        if j >= min_j + 1:
            p1 = s[j - 2]
            k2 = (p1 << 20) | k1
            q2 = t2.get(k2)
            if q2 is None:
                t2[k2] = entry
            elif type(q2) is int:
                t2[k2] = _deque((q2, entry), maxlen=T2_MAXLEN)
            else:
                q2.append(entry)
            if j >= min_j + 2:
                k3 = (((s[j - 3] << 20) | p1) << 20) | k1
                q3 = t3.get(k3)
                if q3 is None:
                    t3[k3] = entry
                elif type(q3) is int:
                    t3[k3] = _deque((q3, entry), maxlen=T3_MAXLEN)
                else:
                    q3.append(entry)

    def _render(lo: int, hi: int):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        if not text:
            return
        views = [text]
        stripped = GUTTER_RE.sub("", text)
        if stripped != text:
            views.append(stripped)
        grep_stripped = GREP_GUTTER_RE.sub("", text)
        if grep_stripped != text and grep_stripped != stripped:
            views.append(grep_stripped)
        if DIFF_HUNK_RE.search(text):
            diff_stripped = DIFF_LINE_RE.sub("", grep_stripped)
            if diff_stripped != grep_stripped and diff_stripped not in views:
                views.append(diff_stripped)
        for s_txt in views:
            z = json.dumps(s_txt, ensure_ascii=False)[1:-1]
            if z == text or not z:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                _add(no, j, min_j=1)

    in_call = False
    lo_call = 0
    last_field = 0
    tail = b""
    span_start = None
    hdr_start = None
    user_span_start = None
    user_saw_resp = False
    qpos, cands, feats = [], [], []
    n_tot = len(raw)

    for i, tid in enumerate(raw):
        if tid == eos_id:
            _reset(i + 1)
            in_call = False
            span_start = None
            hdr_start = None
            user_span_start = None
            user_saw_resp = False
            last_field = 0
            tail = b""
            continue

        if i > doc_start:
            _add(0, i, min_j=doc_start + 1)

        if tid == start_hdr:
            hdr_start = i + 1
            user_span_start = None
            user_saw_resp = False
        elif tid == end_hdr:
            if hdr_start is not None and i > hdr_start and (i - hdr_start) <= 8:
                if tok.decode(raw[hdr_start:i]).strip() == "user":
                    user_span_start = i + 1
                    user_saw_resp = False
            hdr_start = None
        elif tid == eot:
            if user_span_start is not None and not user_saw_resp:
                _render(user_span_start, i)
            user_span_start = None
            user_saw_resp = False
            hdr_start = None

        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        elif tid == endresp or tid == endthink:
            _render(doc_start if span_start is None else span_start, i)
            span_start = None

        if tid == call:
            in_call = True
            lo_call = i
            last_field = 0
            tail = b""
        elif tid == endcall or tid == eot:
            in_call = False

        if not in_call:
            continue

        if 0 <= tid < len(pb):
            tail = (tail + pb[tid])[-48:]
            for f_idx, key in enumerate(_FIELD_KEYS, 1):
                if key in tail:
                    last_field = f_idx

        best = {}
        has_2 = i >= doc_start + 1
        has_3 = i >= doc_start + 2
        qk2 = (raw[i - 1] << 20) | tid if has_2 else 0
        qk3 = (((raw[i - 2] << 20) | raw[i - 1]) << 20) | tid if has_3 else 0
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (
                t3.get(qk3) if has_3 else None,
                t2.get(qk2) if has_2 else None,
                t1.get(tid),
            ):
                if q is None:
                    continue
                entries = (q,) if type(q) is int else reversed(q)
                for entry in entries:
                    if entry in seen:
                        continue
                    seen.add(entry)
                    no = entry >> 24
                    j = entry & 0xFFFFFF
                    s = streams[no]
                    m_min = doc_start if no == 0 else 0
                    n = 1
                    limit = min(120, i - doc_start + 1, j - m_min)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no != 0 else j)
                    if age < 0:
                        age = 0
                    nxt = s[j]
                    score = _log1p_fast(n) - 0.025 * _log1p_fast(age)
                    item = best.get(nxt)
                    if item is None:
                        item = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = item
                    item[2 + role] += 1
                    if score > item[role][0]:
                        item[role] = (score, n, age)

        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        log_nb = _log1p_fast(len(best)) * (1.0 / 3.0)
        log_pos = min(1.0, _log1p_fast(max(0, i - lo_call)) * (1.0 / 6.0))
        for k_i, tok_id in enumerate(ordered):
            r, e, rc, ec = best[tok_id]
            ii[k_i] = tok_id
            ff[k_i, 0] = 1.0
            ff[k_i, 1] = _log1p_fast(r[1])
            ff[k_i, 2] = _log1p_fast(e[1])
            ff[k_i, 3] = _log1p_fast(rc)
            ff[k_i, 4] = _log1p_fast(ec)
            ff[k_i, 5] = _log1p_fast(r[2]) * 0.1
            ff[k_i, 6] = _log1p_fast(e[2]) * 0.1
            ff[k_i, 7] = log_nb
            ff[k_i, 8] = log_pos
            if 1 <= last_field <= 5:
                ff[k_i, 8 + last_field] = 1.0
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K),
        np.asarray(feats, dtype=np.float32).reshape(-1, K, NF),
    )


class Bonus(nn.Module):
    """Tiny 577-param residual copy bonus head applied strictly after SessionPointer."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NF + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0.0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    """Append candidate log-prob and LM top-1 sharpness to match features."""
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    sharp = (logits.max(dim=1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        (
            f,
            (lp.clamp(min=-24.0) / 6.0).unsqueeze(-1),
            sharp.unsqueeze(1).expand(-1, K, -1),
        ),
        dim=2,
    )
    return ff, lse, lp


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus, eos_id: int = -1) -> torch.Tensor:
    """Apply strictly causal RenderCopyV2 residual bonus to [T, V] float32 logits (returns modified logits)."""
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    out = logits.float().clone()
    dev = out.device
    for n0 in range(0, len(pos), 512):
        sl = slice(n0, n0 + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = out.index_select(0, z)
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f[:, :, 0] != 0.0
        r_idx, k_idx = torch.where(good)
        if r_idx.numel() > 0:
            out[z[r_idx], c[r_idx, k_idx]] = lse[r_idx, 0] + torch.logaddexp(lp[r_idx, k_idx], b[r_idx, k_idx])
    return out
