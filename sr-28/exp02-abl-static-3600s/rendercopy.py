"""Strictly causal, <eos>-isolated prefix retrieval over raw history and JSON-rendered completed spans.
Adapted from sr-45/scaled-pointer-stack@336b80fc with multi-document <eos>/<bos> state reset and grep/cat gutter stripping.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^(?: {0,8}[0-9]{1,7}\t|[0-9]{1,7}:)")


def candidates(ids, tok):
    """Return (query_positions [M], candidate_ids [M, K], match_features [M, K, NF]).
    Zero lookahead and zero cross-document leakage across <eos>/<bos> boundaries.
    """
    raw = ids if isinstance(ids, list) else list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    response = starts["<tool_response>"]
    endresp = starts["</tool_response>"]
    think = starts["<think>"]
    endthink = starts["</think>"]
    call = starts["<tool_call>"]
    endcall = starts["</tool_call>"]
    eot = starts.get("<|eot_id|>", -1)
    eos = tok.eos_id
    bos = tok.bos_id

    tables = [[{}, {}], [{}, {}]]
    doc_start = 0

    def add(seqno, j):
        s = streams[seqno]
        base = doc_start if seqno == 0 else 0
        if j - base < 1:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j - base >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo_s, hi_s):
        if hi_s <= lo_s:
            return
        text = tok.decode(raw[lo_s:hi_s])
        stripped = GUTTER.sub("", text)
        for s_txt in ([text, stripped] if stripped != text else [text]):
            z = json.dumps(s_txt, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi_s)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    pb = tok.pb

    for i, tid in enumerate(raw):
        if tid == eos or (bos is not None and tid == bos):
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}], [{}, {}]]
            in_call = False
            lo = i + 1
            last_field = 0
            tail = b""
            span_start = None
            doc_start = i + 1
            continue
        if i > doc_start:
            add(0, i)  # continuation at i is known now; never insert i+1
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        if tid == endcall or tid == eot:
            in_call = False
        if not in_call:
            continue
        tail = (tail + pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx
        best = {}
        q3_key = (raw[i - 2], raw[i - 1], tid) if (i - doc_start) >= 2 else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get(q3_key, ()) if q3_key is not None else ()
            for q in (q3, t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    nxt = s[j]
                    if nxt == eos or (bos is not None and nxt == bos):
                        continue
                    n = 1
                    j_base = doc_start if no == 0 else 0
                    limit = min(120, i - doc_start + 1, j - j_base)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    score = math.log1p(n) - 0.025 * math.log1p(age)
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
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
                float(last_field == 1),
                float(last_field == 2),
                float(last_field == 3),
                float(last_field == 4),
                float(last_field == 5),
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K),
        np.asarray(feats, dtype=np.float32).reshape(-1, K, NF),
    )


class Bonus(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(NF + 2, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 1),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f):
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits, c, f):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    top_gap = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], top_gap], dim=2)
    return ff, lse, lp


def apply_bonus(ids_list, tok, logits_2d: torch.Tensor, net: Bonus):
    pos, cc, ff = candidates(ids_list, tok)
    if len(pos) == 0:
        return logits_2d
    dev = logits_2d.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = logits_2d.index_select(0, z).float()
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr).float()
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if len(r) > 0:
            upd = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(logits_2d.dtype)
            logits_2d[z[r], c[r, k]] = upd
    return logits_2d
