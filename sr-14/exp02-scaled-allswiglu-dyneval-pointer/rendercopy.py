"""Strictly causal prefix-only retrieval over ordinary history and JSON-escaped completed `<tool_response>` / `<think>` spans.
Adapted from `sr-45/scaled-pointer-stack` (`rendercopy.py`, Mohri et al. 2002; Wolpert 1992) with fast `: ` field detection.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
_FIELD_KEYS = (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":')


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. Strictly causal (`<= i`), zero state across windows."""
    raw = list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    response = starts.get("<tool_response>", -999)
    endresp = starts.get("</tool_response>", -999)
    think = starts.get("<think>", -999)
    endthink = starts.get("</think>", -999)
    call = starts.get("<tool_call>", -999)
    endcall = starts.get("</tool_call>", -999)
    pb = tok.pb
    log1p = math.log1p

    tables = [[{}, {}], [{}, {}]]

    def add(seqno, j):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo, hi):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub("", text)
        for s in ([text, stripped] if stripped != text else [text]):
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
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
        if i:
            add(0, i)
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(0 if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        if tid == endcall:
            in_call = False
        if not in_call:
            continue
        tok_b = pb[tid]
        tail = (tail + tok_b)[-48:]
        if b":" in tok_b:
            for f, key in enumerate(_FIELD_KEYS, 1):
                if key in tail:
                    last_field = f
        best = {}
        key3_cur = (raw[i - 2], raw[i - 1], tid) if i >= 2 else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q_list = (t3.get(key3_cur, ()), t1.get(tid, ())) if key3_cur is not None else (t1.get(tid, ()),)
            for q in q_list:
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    limit = min(120, i + 1, j)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = log1p(n) - 0.025 * log1p(age)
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
        f_pos = min(1.0, log1p(i - lo) / 6.0)
        f_nb = log1p(len(best)) / 3.0
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
            ff[k] = [
                1.0,
                log1p(r[1]),
                log1p(e[1]),
                log1p(rc),
                log1p(ec),
                log1p(r[2]) / 10.0,
                log1p(e[2]) / 10.0,
                f_nb,
                f_pos,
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
        np.asarray(qpos, np.int64),
        np.asarray(cands, np.int64).reshape(-1, K),
        np.asarray(feats, np.float32).reshape(-1, K, NF),
    )


class Bonus(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(NF + 2, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f):
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits, c, f):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_rel = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_rel], 2)
    return ff, lse, lp


def apply_bonus(ids, tok, logits, net):
    pos, cc, ff = candidates(ids, tok)
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=logits.device)
        c = torch.as_tensor(cc[sl], device=logits.device)
        f = torch.as_tensor(ff[sl], device=logits.device)
        rows = logits.index_select(0, z)
        f, lse, lp = enrich(rows, c, f)
        b = net(f)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
