"""Prefix-only retrieval over ordinary history and escaped completed spans, strictly isolated at <eos>."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. Strictly isolated across <eos>."""
    raw = list(map(int, ids))
    starts = tok.special_tokens
    response = starts['<tool_response>']
    endresp = starts['</tool_response>']
    think = starts['<think>']
    endthink = starts['</think>']
    call = starts['<tool_call>']
    endcall = starts['</tool_call>']
    eot = int(getattr(tok, 'eot_id', starts.get('<|eot_id|>', -1)))
    start_hdr = int(starts.get('<|start_header_id|>', -1))
    end_hdr = int(starts.get('<|end_header_id|>', -1))
    eos_id = int(getattr(tok, 'eos_id', starts.get('<|end_of_text|>', -1)))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}, {}], [{}, {}, {}]]
    in_call = False
    lo = 0
    last_field = 0
    tail = b''
    span_start = None
    user_span_start = None
    user_saw_resp = False
    doc_start = 0

    def add(seqno, j, min_j=1):
        if j < min_j:
            return
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j - min_j >= 1 and j >= 2:
            key2 = (s[j - 2], key)
            q = t2.get(key2)
            if q is None:
                q = t2[key2] = collections.deque(maxlen=12)
            q.append((seqno, j))
        if j - min_j >= 2 and j >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(r_lo, r_hi):
        r_lo = max(r_lo, doc_start)
        if r_hi - r_lo > 16384:
            r_lo = r_hi - 16384
        if r_hi <= r_lo:
            return
        text = tok.decode(raw[r_lo:r_hi])
        stripped = GUTTER.sub('', text)
        for s in ([text, stripped] if stripped != text else [text]):
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            no = len(streams)
            streams.append(src)
            closed.append(r_hi)
            for j in range(1, len(src)):
                add(no, j, min_j=1)

    qpos, cands, feats = [], [], []
    for i, tid in enumerate(raw):
        if i > doc_start:
            add(0, i, min_j=doc_start + 1)
        if eos_id >= 0 and tid == eos_id:
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}, {}], [{}, {}, {}]]
            in_call = False
            lo = i + 1
            last_field = 0
            tail = b''
            span_start = None
            user_span_start = None
            user_saw_resp = False
            doc_start = i + 1
            continue
        if end_hdr >= 0 and tid == end_hdr and (i - doc_start) >= 2 and raw[i - 2] == start_hdr:
            if tok.pb[raw[i - 1]].strip() == b'user':
                user_span_start = i + 1
                user_saw_resp = False
            else:
                user_span_start = None
                user_saw_resp = False
        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        if tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i)
            span_start = None
        if eot >= 0 and tid == eot:
            in_call = False
            if user_span_start is not None and not user_saw_resp:
                render(user_span_start, i)
            user_span_start = None
            user_saw_resp = False
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b''
        if tid == endcall:
            in_call = False
        if not in_call:
            continue
        tail = (tail + tok.pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f
        best = {}
        can_bi = (i - doc_start) >= 1
        can_tri = (i - doc_start) >= 2
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (
                t3.get(tuple(raw[i - 2 : i + 1]), ()) if can_tri else (),
                t2.get((raw[i - 1], tid), ()) if can_bi else (),
                t1.get(tid, ()),
            ):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    j_floor = (doc_start + 1) if no == 0 else 1
                    limit = min(120, i - doc_start + 1, j - j_floor + 1)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    if nxt not in best:
                        best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    entry = best[nxt]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, max(0, age))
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
                *[float(last_field == v) for v in range(1, 6)],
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
        return b.clamp(-20, 12).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits, c, f):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24) / 6)[:, :, None],
            ((logits.max(1, keepdim=True).values - lse) / 3)[:, None, :].expand(-1, K, -1),
        ],
        2,
    )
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
