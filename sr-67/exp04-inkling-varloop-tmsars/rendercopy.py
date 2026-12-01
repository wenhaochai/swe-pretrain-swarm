"""Prefix-only retrieval over ordinary history and escaped, completed spans (`RenderCopyV2+user`)
with signed nearest-rival suffix margin (`rival_w`, sr-45 #87fe7bd)."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER_CAT = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')
GUTTER_GREP = re.compile(r'(?m)^ {0,8}[0-9]{1,7}[:|] ?')
GUTTER_DIFF = re.compile(r'(?m)^[+-](?![+-]{2})')
GUTTER = GUTTER_CAT


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. No state between windows."""
    raw = list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    response = starts['<tool_response>']; endresp = starts['</tool_response>']
    think = starts['<think>']; endthink = starts['</think>']
    call = starts['<tool_call>']; endcall = starts['</tool_call>']
    shdr = starts.get('<|start_header_id|>', -1)
    ehdr = starts.get('<|end_header_id|>', -1)
    eot = starts.get('<|eot_id|>', -1)
    eos = getattr(tok, 'eos_id', starts.get('<|end_of_text|>', -1))
    tables = [[{}, {}], [{}, {}]]
    seg_start = 0

    def add(seqno, j):
        s = streams[seqno]; t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j >= (seg_start + 3 if seqno == 0 else 3):
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo, hi):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        variants = [text]
        seen_v = {text}
        for pat in (GUTTER_CAT, GUTTER_GREP, GUTTER_DIFF):
            st = pat.sub('', text)
            if st and st not in seen_v:
                seen_v.add(st)
                variants.append(st)
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z); no = len(streams); streams.append(src); closed.append(hi)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False; lo = 0; last_field = 0; tail = b''
    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_start = None
    for i, tid in enumerate(raw):
        if tid == eos and eos >= 0:
            tables = [[{}, {}], [{}, {}]]
            streams = [raw]
            closed = [-1]
            seg_start = i + 1
            in_call = False; lo = i + 1; last_field = 0; tail = b''
            span_start = None; hdr_start = None; user_start = None
            continue
        if i > seg_start:
            add(0, i)
        if tid == shdr:
            hdr_start = i + 1
        elif tid == ehdr and hdr_start is not None:
            role_b = b''.join(tok.pb[t] for t in raw[hdr_start:i]).strip()
            user_start = (i + 1) if role_b == b'user' else None
            hdr_start = None
        elif tid == eot and user_start is not None:
            render(user_start, i); user_start = None
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(seg_start if span_start is None else span_start, i); span_start = None
        if tid == call:
            in_call = True; lo = i; last_field = 0; tail = b''
        if tid == endcall:
            in_call = False
        if not in_call:
            continue
        tail = (tail + tok.pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f
        best = {}
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get(tuple(raw[i - 2 : i + 1]), ()) if (i - seg_start) >= 2 else (), t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j)); s = streams[no]; n = 1
                    limit = min(120, i - seg_start + 1, j - (seg_start if no == 0 else 0))
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]; score = math.log1p(n) - .025 * math.log1p(age)
                    if nxt not in best:
                        best[nxt] = [(-9., 0, 0), (-9., 0, 0), 0, 0]
                    entry = best[nxt]; entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K; ff = np.zeros((K, NF), dtype=np.float32)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]; ii[k] = t
            ff[k] = [1., math.log1p(r[1]), math.log1p(e[1]), math.log1p(rc), math.log1p(ec),
                     math.log1p(r[2]) / 10., math.log1p(e[2]) / 10., math.log1p(len(best)) / 3.,
                     min(1., math.log1p(i - lo) / 6.), *[float(last_field == v) for v in range(1, 6)]]
        qpos.append(i); cands.append(ii); feats.append(ff)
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
        self.rival_w = torch.nn.Parameter(torch.zeros(()))  # signed nearest-rival suffix margin (sr-45 #87fe7bd)

    def forward(self, f):
        own = torch.maximum(f[:, :, 1], f[:, :, 2])  # [B, K]
        valid = f[:, :, 0] != 0
        own_valid = own.masked_fill(~valid, -1e9)
        top2_v, top2_i = own_valid.topk(2, dim=-1)
        is_top1 = torch.arange(own.shape[1], device=own.device)[None, :] == top2_i[:, 0:1]
        best_other = torch.where(is_top1, top2_v[:, 1:2], top2_v[:, 0:1])
        has_other = valid.sum(dim=-1, keepdim=True) >= 2
        margin = torch.where(valid & has_other, own - best_other, torch.zeros_like(own))
        b = self.net(f).squeeze(-1) + 1.5 * own + self.rival_w * margin
        return b.clamp(-20, 12).masked_fill(~valid, -80.)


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
