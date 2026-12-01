"""Fast `<eos>`-safe prefix retrieval over completed `<tool_response>` and `<think>` spans."""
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
    """Return `(qpos, cands, feats)` strictly causally with `<eos>` document isolation and early exit."""
    raw = ids if isinstance(ids, list) else list(map(int, ids))
    n_tot = len(raw)
    if n_tot < 2:
        return np.empty(0, np.int64), np.empty((0, K), np.int64), np.empty((0, K, NF), np.float32)

    starts = tok.special_tokens
    call = starts.get("<tool_call>", -1)
    if call < 0 or call not in raw:
        return np.empty(0, np.int64), np.empty((0, K), np.int64), np.empty((0, K, NF), np.float32)

    endcall = starts.get("</tool_call>", -1)
    eot = starts.get("<|eot_id|>", -1)
    eos = starts.get("<|end_of_text|>", tok.eos_id)
    response = starts.get("<tool_response>", -1)
    endresp = starts.get("</tool_response>", -1)
    think = starts.get("<think>", -1)
    endthink = starts.get("</think>", -1)

    # Find last position inside any `<tool_call>` so trailing `<tool_response>` spans after the final call skip re-encoding
    last_active = -1
    ic = False
    for idx_i, tid in enumerate(raw):
        if tid == call:
            ic = True
        elif tid == endcall or tid == eot or tid == eos:
            ic = False
        if ic:
            last_active = idx_i
    if last_active < 0:
        return np.empty(0, np.int64), np.empty((0, K), np.int64), np.empty((0, K, NF), np.float32)

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_start = 0
    pb = tok.pb
    log1p = math.log1p

    def add(seqno, j):
        s = streams[seqno]
        t1, t3 = tables[1 if seqno else 0]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        min_j = (doc_start + 3) if seqno == 0 else 3
        if j >= min_j:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=30)
            q3.append((seqno, j))

    def render(lo, hi):
        if hi <= lo or hi - lo > 16384:
            return
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub("", text)
        variants = (text, stripped) if stripped != text else (text,)
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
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
    span_start = None
    qpos, cands, feats = [], [], []

    for i in range(last_active + 1):
        tid = raw[i]
        if i > doc_start:
            add(0, i)
        if tid == eos:
            tables = [[{}, {}], [{}, {}]]
            streams = [raw]
            closed = [-1]
            in_call = False
            span_start = None
            doc_start = i + 1
            tail = b""
            continue
        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i)
            span_start = None
        elif tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        elif tid == endcall or tid == eot:
            in_call = False
        if not in_call:
            continue

        tail = (tail + pb[tid])[-48:]
        if b'":' in tail:
            for f, key in enumerate(_FIELD_KEYS, 1):
                if key in tail:
                    last_field = f
        best = {}
        has_tri = (i - doc_start) >= 2
        tri_key = (raw[i - 2], raw[i - 1], tid) if has_tri else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get(tri_key, ()) if has_tri else (), t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    lim_raw = (i - doc_start + 1)
                    lim_src = (j - doc_start) if no == 0 else j
                    limit = min(120, lim_raw, lim_src)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = log1p(n) - 0.025 * log1p(age)
                    entry = best.get(nxt)
                    if entry is None:
                        entry = best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        nb_f = log1p(len(best)) / 3.0
        pos_f = min(1.0, log1p(i - lo) / 6.0)
        f1 = float(last_field == 1)
        f2 = float(last_field == 2)
        f3 = float(last_field == 3)
        f4 = float(last_field == 4)
        f5 = float(last_field == 5)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
            ff[k] = (
                1.0, log1p(r[1]), log1p(e[1]), log1p(rc), log1p(ec),
                log1p(r[2]) / 10.0, log1p(e[2]) / 10.0, nb_f, pos_f,
                f1, f2, f3, f4, f5,
            )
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
        self.net = torch.nn.Sequential(
            torch.nn.Linear(NF + 2, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 1),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_gap = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_gap], dim=2)
    return ff, lse, lp


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus) -> torch.Tensor:
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=logits.device)
        c = torch.as_tensor(cc[sl], device=logits.device)
        f = torch.as_tensor(ff[sl], device=logits.device)
        rows = logits.index_select(0, z)
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
