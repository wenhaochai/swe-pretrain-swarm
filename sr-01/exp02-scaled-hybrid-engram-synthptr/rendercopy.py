"""Session-isolated prefix retrieval over raw history and RFC-8259 rendered `<tool_response>`/`<think>` spans."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")


def candidates(ids, tok, eos_id: int = 32758):
    """Return query positions, candidate ids, match features. Strictly causal & stateless across windows."""
    raw = ids.tolist() if hasattr(ids, "tolist") else list(map(int, ids))
    starts = tok.special_tokens
    response = starts["<tool_response>"]
    endresp = starts["</tool_response>"]
    think = starts["<think>"]
    endthink = starts["</think>"]
    call = starts["<tool_call>"]
    endcall = starts["</tool_call>"]
    tok_pb = tok.pb

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_start = 0

    def add(seqno: int, j: int, min_j: int = 0):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j - min_j >= 3:
            # Pack 3 x 16-bit token IDs into one 48-bit Python int (0 tuple allocs!)
            key3 = (s[j - 3] << 32) | (s[j - 2] << 16) | key
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo: int, hi: int):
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
                add(no, j, 0)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    field_keys = (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":')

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
            add(0, i, doc_start)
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
        elif tid == endcall:
            in_call = False

        if not in_call:
            continue

        tail = (tail + tok_pb[tid])[-48:]
        for f_idx, key_b in enumerate(field_keys, 1):
            if key_b in tail:
                last_field = f_idx

        k3_cur = ((raw[i - 2] << 32) | (raw[i - 1] << 16) | tid) if (i - doc_start >= 2) else -1
        best = {}
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get(k3_cur, ()) if k3_cur >= 0 else ()
            q1 = t1.get(tid, ())
            for q in (q3, q1):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    src_lim = (j - doc_start) if no == 0 else j
                    limit = min(120, i - doc_start + 1, src_lim)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(age)
                    entry = best.get(nxt)
                    if entry is None:
                        best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        entry = best[nxt]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        lp_nbest = math.log1p(len(best)) / 3.0
        lp_ilo = min(1.0, math.log1p(i - lo) / 6.0)
        f_onehot = [float(last_field == v) for v in range(1, 6)]
        for k_i, t_cand in enumerate(ordered):
            r, e, rc, ec = best[t_cand]
            ii[k_i] = t_cand
            ff[k_i] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                lp_nbest,
                lp_ilo,
                *f_onehot,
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
    max_gap = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_gap], dim=2)
    return ff, lse, lp


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus, eos_id: int = 32758) -> torch.Tensor:
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=logits.device)
        c = torch.as_tensor(cc[sl], device=logits.device)
        f = torch.as_tensor(ff[sl], device=logits.device)
        rows = logits.index_select(0, z)
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        r, k = torch.where(f_en[:, :, 0] != 0)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
