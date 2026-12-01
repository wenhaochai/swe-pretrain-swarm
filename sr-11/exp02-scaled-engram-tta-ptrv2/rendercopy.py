"""RenderCopyV2: Prefix-only retrieval over ordinary history and JSON-escaped completed spans
(`<tool_response>`, `<think>`, AND completed `user` turns).

Builds on sr-45/scaled-pointer-stack (Ziv & Lempel 1977; Mohri 1997; Merity et al. 2016)
with `user`-turn rendering (fixing unescaped GitHub issue / traceback copy blind spot),
`cat -n` + `grep -n` gutter stripping, `<eos>` multi-document isolation, and strict prefix causality.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 15
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}(?:\t|:(?= ))")


def candidates(ids, tok, eos_id: int = -1):
    """Return query positions, candidate ids, match features. Strictly prefix-causal and stateless across windows."""
    raw = list(map(int, ids))
    starts = getattr(tok, "special_tokens", None) or {}
    response = starts.get("<tool_response>", -2)
    endresp = starts.get("</tool_response>", -2)
    think = starts.get("<think>", -2)
    endthink = starts.get("</think>", -2)
    call = starts.get("<tool_call>", -2)
    endcall = starts.get("</tool_call>", -2)
    sh = starts.get("<|start_header_id|>", -2)
    eh = starts.get("<|end_header_id|>", -2)
    eot = starts.get("<|eot_id|>", -2)
    if call < 0:
        return np.zeros(0, np.int64), np.zeros((0, K), np.int64), np.zeros((0, K, NF), np.float32)

    streams = [raw]
    closed = [-1]
    stream_kind = [0]  # 0=raw, 1=resp/think, 2=user
    doc_start = 0
    tables = [[{}, {}], [{}, {}]]

    def add(seqno, j):
        s = streams[seqno]
        if seqno == 0 and j - 1 < doc_start:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        pj = (seqno << 20) | j
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=6)
        q.append(pj)
        min_j3 = (doc_start + 3) if seqno == 0 else 3
        if j >= min_j3:
            key3 = (s[j - 3] << 32) | (s[j - 2] << 16) | key
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=32)
            q.append(pj)

    def render(lo, hi, kind: int = 1):
        if hi <= lo:
            return
        # Cap huge single-span renders at 24K tokens to bound worst-case score_seconds
        if hi - lo > 24576:
            lo = hi - 24576
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub("", text)
        variants = [text, stripped] if stripped != text else [text]
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == s and s == text:
                continue
            src = tok.encode(z)
            if len(src) < 2 or len(src) >= (1 << 20):
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            stream_kind.append(kind)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_span_start = None

    for i, tid in enumerate(raw):
        if eos_id >= 0 and i > 0 and raw[i - 1] == eos_id:
            doc_start = i
            tables = [[{}, {}], [{}, {}]]
            in_call = False
            span_start = None
            hdr_start = None
            user_span_start = None
            tail = b""
        if i > doc_start:
            add(0, i)
        if tid == sh:
            hdr_start = i + 1
            user_span_start = None
        elif tid == eh and hdr_start is not None:
            if 0 < (i - hdr_start) <= 4:
                role_txt = tok.decode(raw[max(doc_start, hdr_start):i]).strip()
                if role_txt == "user":
                    user_span_start = i + 1
            hdr_start = None
        elif tid == eot:
            hdr_start = None
            if user_span_start is not None:
                render(max(doc_start, user_span_start), i, kind=2)
                user_span_start = None
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(doc_start if span_start is None else max(doc_start, span_start), i, kind=1)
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
        tb = tok.pb[tid] if hasattr(tok, "pb") and tid < len(tok.pb) else b""
        tail = (tail + tb)[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f
        best = {}
        i_doc_len = i - doc_start + 1
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2] << 32) | (raw[i - 1] << 16) | tid, ()) if i - doc_start >= 2 else ()
            for q in (q3, t1.get(tid, ())):
                for pj in reversed(q):
                    if pj in seen:
                        continue
                    seen.add(pj)
                    no = pj >> 20
                    j = pj & 0xFFFFF
                    s = streams[no]
                    n = 1
                    j_lim = (j - doc_start) if no == 0 else j
                    limit = min(128, i_doc_len, j_lim)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    if nxt not in best:
                        best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0, 0]
                    entry = best[nxt]
                    entry[2 + role] += 1
                    if no > 0 and stream_kind[no] == 2:
                        entry[4] = 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, max(0, age))
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        for k, t in enumerate(ordered):
            r, e, rc, ec, from_user = best[t]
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
                float(from_user),
                *[float(last_field == v) for v in range(1, 6)],
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)
    if not qpos:
        return np.zeros(0, np.int64), np.zeros((0, K), np.int64), np.zeros((0, K, NF), np.float32)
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
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


def apply_bonus(ids, tok, logits, net, eos_id: int = -1, scale: float = 1.0):
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    log_sc = math.log(max(1e-6, float(scale))) if abs(float(scale) - 1.0) > 1e-6 else 0.0
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=logits.device)
        c = torch.as_tensor(cc[sl], device=logits.device)
        f = torch.as_tensor(ff[sl], device=logits.device)
        rows = logits.index_select(0, z)
        f, lse, lp = enrich(rows, c, f)
        b = net(f) + log_sc
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
