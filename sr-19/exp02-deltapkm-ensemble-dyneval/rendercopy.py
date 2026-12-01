"""Strictly Causal `<eos>`-Isolated Prefix & Escaped-Span `RenderCopy` Residual (`sr-19/exp02`).

Builds on `sr-45/scaled-pointer-stack@c63d73f` (`Wolpert 1992`; `Mohri et al. 2002`; `Merity et al. 2017`)
with `<eos>` document-boundary state isolation, `<|eot_id|>` call-scope closure, and safe special-token lookup.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")


def candidates(ids, tok):
    """Return `(qpos, cands[N, K], feats[N, K, NF])` strictly causally from `ids` with `<eos>` isolation."""
    raw = [int(x) for x in ids]
    starts = getattr(tok, "special_tokens", {}) or {}
    eos_id = int(getattr(tok, "eos_id", -1))
    response = int(starts.get("<tool_response>", -2))
    endresp = int(starts.get("</tool_response>", -2))
    think = int(starts.get("<think>", -2))
    endthink = int(starts.get("</think>", -2))
    call = int(starts.get("<tool_call>", -2))
    endcall = int(starts.get("</tool_call>", -2))
    eot = int(starts.get("<|eot_id|>", -2))

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_start = 0

    def add(seqno, j):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        lo_bound = doc_start if seqno == 0 else 0
        if j - 1 < lo_bound:
            return
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j - 3 >= lo_bound:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo, hi):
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

    for i, tid in enumerate(raw):
        if i > doc_start:
            add(0, i)
        if eos_id >= 0 and tid == eos_id:
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}], [{}, {}]]
            doc_start = i + 1
            in_call = False
            span_start = None
            last_field = 0
            tail = b""
            continue
        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        elif tid == endcall or tid == eot:
            in_call = False
        if not in_call:
            continue

        pb_tok = tok.pb[tid] if 0 <= tid < len(tok.pb) else b""
        tail = (tail + pb_tok)[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        doc_len = i - doc_start + 1
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2], raw[i - 1], tid), ()) if doc_len >= 3 else ()
            for q in (q3, t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    s_lo = doc_start if no == 0 else 0
                    n = 1
                    limit = min(120, doc_len, j - s_lo)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(age)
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
        pos_in_call = min(1.0, math.log1p(max(0, i - lo)) / 6.0)
        cand_ent = math.log1p(len(best)) / 3.0
        for k, t_cand in enumerate(ordered):
            r, e, rc, ec = best[t_cand]
            ii[k] = t_cand
            ff[k] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                cand_ent,
                pos_in_call,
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

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lg = logits.float()
    lse = torch.logsumexp(lg, dim=-1, keepdim=True)
    lp = lg.gather(1, c) - lse
    peak_gap = ((lg.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], peak_gap], dim=2)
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
        good = f_en[:, :, 0] != 0
        r, k = torch.where(good)
        if len(r) > 0:
            upd = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(logits.dtype)
            logits[z[r], c[r, k]] = upd
    return logits
