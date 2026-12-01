"""Doc-isolated prefix-only retrieval over ordinary history and escaped, completed spans (tool_response, think, user)."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')


def candidates(ids, tok, eos_id: int = -1):
    """Return query positions, candidate ids, match features. Strictly doc-isolated across `<eos>`."""
    raw = list(map(int, ids.tolist() if isinstance(ids, torch.Tensor) else ids))
    streams = [raw]
    closed = [-1]
    starts = getattr(tok, 'special_tokens', {})
    response = starts.get('<tool_response>', -1)
    endresp = starts.get('</tool_response>', -1)
    think = starts.get('<think>', -1)
    endthink = starts.get('</think>', -1)
    call = starts.get('<tool_call>', -1)
    endcall = starts.get('</tool_call>', -1)
    shdr = starts.get('<|start_header_id|>', -1)
    ehdr = starts.get('<|end_header_id|>', -1)
    eot = starts.get('<|eot_id|>', -1)
    if eos_id < 0:
        eos_id = int(getattr(tok, 'eos_id', -1))
    tables = [[{}, {}], [{}, {}]]
    doc_lo = 0

    def reset_doc(start_idx: int):
        nonlocal streams, closed, tables, doc_lo, in_call, lo, last_field, tail, span_start, hdr_start, user_start
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]
        doc_lo = start_idx
        in_call = False
        lo = start_idx
        last_field = 0
        tail = b''
        span_start = None
        hdr_start = None
        user_start = None

    def add(seqno: int, j: int, min_j: int = 1):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j >= min_j + 2:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=30)
            q3.append((seqno, j))

    def render(r_lo: int, r_hi: int):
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

    in_call = False
    lo = 0
    last_field = 0
    tail = b''
    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_start = None
    pb = tok.pb
    n_pb = len(pb)
    for i, tid in enumerate(raw):
        if eos_id >= 0 and tid == eos_id:
            reset_doc(i + 1)
            continue
        if i > doc_lo:
            add(0, i, min_j=doc_lo + 1)  # continuation at i is known now; never insert i+1
        if tid == shdr:
            hdr_start = i + 1
            user_start = None
        elif tid == ehdr and hdr_start is not None:
            if i - hdr_start <= 3 and tok.decode(raw[hdr_start:i]).strip() == 'user':
                user_start = i + 1
            hdr_start = None
        elif tid == eot and user_start is not None:
            render(user_start, i)
            user_start = None
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b''
        if tid == endcall or (eot >= 0 and tid == eot):
            in_call = False
        if not in_call:
            continue
        if 0 <= tid < n_pb:
            tail = (tail + pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f
        best = {}
        k3 = tuple(raw[i - 2:i + 1]) if (i - doc_lo) >= 2 else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get(k3, ()) if k3 is not None else (), t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    min_src = doc_lo if no == 0 else 0
                    limit = min(120, i - doc_lo + 1, j - min_src)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = math.log1p(n) - .025 * math.log1p(age)
                    if nxt not in best:
                        best[nxt] = [(-9., 0, 0), (-9., 0, 0), 0, 0]
                    entry = best[nxt]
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
                1., math.log1p(r[1]), math.log1p(e[1]), math.log1p(rc), math.log1p(ec),
                math.log1p(r[2]) / 10., math.log1p(e[2]) / 10., math.log1p(len(best)) / 3.,
                min(1., math.log1p(max(0, i - lo)) / 6.), *[float(last_field == v) for v in range(1, 6)],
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
        torch.nn.init.constant_(self.net[-1].bias, -4.)

    def forward(self, f):
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20, 12).masked_fill(f[:, :, 0] == 0, -80.)


def enrich(logits, c, f):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    ff = torch.cat([
        f,
        (lp.clamp(min=-24) / 6)[:, :, None],
        ((logits.max(1, keepdim=True).values - lse) / 3)[:, None, :].expand(-1, K, -1),
    ], 2)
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
