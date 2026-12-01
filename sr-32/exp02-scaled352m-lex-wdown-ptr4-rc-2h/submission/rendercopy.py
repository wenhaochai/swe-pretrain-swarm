"""Strictly causal, document-isolated retrieval over history & JSON-rendered completed spans.

Builds-on: `sr-45/scaled-pointer-stack@336b80fc`, hardened with strict `<|endoftext|>` document-boundary
isolation, safe missing-special-token handling, and empty-candidate fast path.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")


def candidates(ids, tok, eos_id: int = -1):
    """Returns `(qpos [M], cands [M, K], feats [M, K, NF])` strictly causal & reset across `eos_id`."""
    raw = list(map(int, ids))
    if not raw:
        return np.zeros(0, np.int64), np.zeros((0, K), np.int64), np.zeros((0, K, NF), np.float32)

    starts = getattr(tok, "special_tokens", None) or {}
    response = int(starts.get("<tool_response>", -2))
    endresp = int(starts.get("</tool_response>", -2))
    think = int(starts.get("<think>", -2))
    endthink = int(starts.get("</think>", -2))
    call = int(starts.get("<tool_call>", -2))
    endcall = int(starts.get("</tool_call>", -2))
    if eos_id < 0:
        eos_id = int(starts.get("<|endoftext|>", getattr(tok, "eos_id", -3)))
    pb = getattr(tok, "pb", None)
    if call < 0 or pb is None:
        return np.zeros(0, np.int64), np.zeros((0, K), np.int64), np.zeros((0, K, NF), np.float32)

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_start = 0

    def add(seqno: int, j: int):
        s = streams[seqno]
        base_j = doc_start if seqno == 0 else 0
        if j <= base_j:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j - base_j >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo: int, hi: int):
        lo = max(lo, doc_start)
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        stripped = GUTTER.sub("", text)
        for s in ([text, stripped] if stripped != text else [text]):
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
    qpos, cands, feats = [], [], []
    span_start = None
    n_pb = len(pb)

    for i, tid in enumerate(raw):
        if tid == eos_id:
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}], [{}, {}]]
            doc_start = i + 1
            in_call = False
            span_start = None
            last_field = 0
            tail = b""
            continue
        if i > doc_start:
            add(0, i)  # continuation at `i` is strictly known at query position `i` (`j <= i`)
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
        if tid == endcall:
            in_call = False
        if not in_call:
            continue

        piece_b = pb[tid] if 0 <= tid < n_pb else b""
        tail = (tail + piece_b)[-48:]
        for f_idx, key_b in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key_b in tail:
                last_field = f_idx

        best = {}
        i_rel = i - doc_start
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2], raw[i - 1], tid), ()) if i_rel >= 2 else ()
            q1 = t1.get(tid, ())
            for q in (q3, q1):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    j_avail = (j - doc_start) if no == 0 else j
                    limit = min(120, i_rel + 1, j_avail)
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
    f_fp32 = logits.float()
    lse = torch.logsumexp(f_fp32, dim=-1, keepdim=True)
    lp = f_fp32.gather(1, c) - lse
    max_gap = ((f_fp32.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_gap], dim=2)
    return ff, lse, lp


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus, eos_id: int = -1) -> torch.Tensor:
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    out = logits.float().clone()
    dev = out.device
    V = int(out.shape[-1])
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev).clamp(0, V - 1)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = out.index_select(0, z)
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            out[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return out
