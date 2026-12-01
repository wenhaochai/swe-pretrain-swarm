"""Prefix-only JSON-rendered span retrieval bonus (`sr-45/scaled-pointer-stack@336b80fc`, `sr-45/rendercopy@3cfbb3e`).

Strictly causal and stateless across windows: waits until `<tool_response>...</tool_response>` or
`<think>...</think>` blocks close, strips `cat -n` line-number gutters, re-renders the completed span
as JSON-escaped text, re-tokenizes it into target-domain BPE tokens, indexes 1-gram and 3-gram suffix
matches up to length 120, and adds a lightweight (~600-param) learned residual logit bonus to the top-12
exact continuation candidates inside `<tool_call>` spans.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_GUTTER = re.compile(r"(?m)^[^\n:\t]{1,200}:[0-9]{1,7}:")
DIFF_GUTTER = re.compile(r"(?m)^[+-](?![+-]{2})")


def candidates(ids, tok):
    """Return `(qpos [M], cands [M, K], feats [M, K, NF])`. Strictly prefix-only and stateless."""
    raw = list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = getattr(tok, "special_tokens", {})
    response = starts.get("<tool_response>", -1)
    endresp = starts.get("</tool_response>", -1)
    think = starts.get("<think>", -1)
    endthink = starts.get("</think>", -1)
    call = starts.get("<tool_call>", -1)
    endcall = starts.get("</tool_call>", -1)
    shdr = starts.get("<|start_header_id|>", -1)
    ehdr = starts.get("<|end_header_id|>", -1)
    eot = starts.get("<|eot_id|>", -1)
    eos = getattr(tok, "eos_id", None)
    eos = int(eos) if eos is not None else -1
    if call < 0:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, K), dtype=np.int64),
            np.empty((0, K, NF), dtype=np.float32),
        )

    tables = [[{}, {}], [{}, {}]]

    def add(seqno, j, min_lo=0):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j - min_lo >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo, hi):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        views = [text]
        seen_v = {text}
        for rx in (GUTTER, GREP_GUTTER, DIFF_GUTTER):
            st = rx.sub("", text)
            if st not in seen_v:
                seen_v.add(st)
                views.append(st)
        for s in views:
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
    sess_lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_start = None
    pb = tok.pb
    n_pb = len(pb)

    for i, tid in enumerate(raw):
        if eos >= 0 and tid == eos:
            tables = [[{}, {}], [{}, {}]]
            streams = [raw]
            closed = [-1]
            in_call = False
            span_start = None
            hdr_start = None
            user_start = None
            sess_lo = i + 1
            last_field = 0
            tail = b""
            continue
        if i > sess_lo:
            add(0, i, sess_lo)  # continuation at i is strictly observed at position i; never reads i+1
        if shdr >= 0 and tid == shdr:
            hdr_start = i + 1
            user_start = None
        elif ehdr >= 0 and tid == ehdr and hdr_start is not None:
            if i - hdr_start <= 6 and tok.decode(raw[hdr_start:i]).strip() == "user":
                user_start = i + 1
            hdr_start = None
        elif eot >= 0 and tid == eot and user_start is not None:
            render(user_start, i)
            user_start = None
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(sess_lo if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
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
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get(tuple(raw[i - 2 : i + 1]), ()) if (i - sess_lo) >= 2 else (), t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    limit = min(120, i + 1 - sess_lo, j - (sess_lo if no == 0 else 0))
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
                min(1.0, math.log1p(i - lo) / 6.0),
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
    top = (logits.max(1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], top[:, None, :].expand(-1, K, -1)],
        dim=2,
    )
    return ff, lse, lp


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus) -> torch.Tensor:
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = logits.index_select(0, z).float()
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            upd = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(logits.dtype)
            logits[z[r], c[r, k]] = upd
    return logits
