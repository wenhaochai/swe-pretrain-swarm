"""Prefix-only retrieval residual over ordinary history and JSON-escaped completed spans (adapted from sr-45/scaled-pointer-stack).

Strictly causal and stateless per window: indexes only tokens `<= i` and completed
`<tool_response>...</tool_response>` / `<think>...</think>` blocks closed strictly before `i`.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K = 12
NF = 14
_GUTTER_RE = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")


def candidates(ids, tok):
    """Return `(qpos, cands[Q, K], feats[Q, K, NF])` inside `<tool_call>...</tool_call>`. Strictly causal & stateless."""
    raw = [int(x) for x in ids]
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    response = starts.get("<tool_response>", -1)
    endresp = starts.get("</tool_response>", -1)
    think = starts.get("<think>", -1)
    endthink = starts.get("</think>", -1)
    call = starts.get("<tool_call>", -1)
    endcall = starts.get("</tool_call>", -1)
    eot = starts.get("<|eot_id|>", -1)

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
        stripped = _GUTTER_RE.sub("", text)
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
    pb = tok.pb

    for i, tid in enumerate(raw):
        if i:
            add(0, i)
        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render(0 if span_start is None else span_start, i)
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

        tail = (tail + pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2], raw[i - 1], tid), ()) if i >= 2 else ()
            q1 = t1.get(tid, ())
            for q_list in (q3, q1):
                for no, j in reversed(q_list):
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
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    entry = best.get(nxt)
                    if entry is None:
                        entry = best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, max(0, age))
        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        for k_i, t_id in enumerate(ordered):
            r, e, rc, ec = best[t_id]
            ii[k_i] = t_id
            ff[k_i] = [
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                math.log1p(len(best)) / 3.0,
                min(1.0, math.log1p(max(0, i - lo)) / 6.0),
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


class RenderCopyBonus(torch.nn.Module):
    """Tiny residual logit-bonus head fitted on already-normalized (PR-TTT + SessionPointerV2) logits."""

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


def apply_rendercopy(logits_q: torch.Tensor, c: torch.Tensor, f: torch.Tensor, bonus_mod: RenderCopyBonus) -> torch.Tensor:
    """Apply residual probability mixture on candidate tokens `c` (`[Q, K]`)."""
    lg = logits_q.float()
    lse = torch.logsumexp(lg, dim=-1, keepdim=True)
    lp = lg.gather(1, c) - lse
    max_lp = (lg.max(1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [f, (lp.clamp(min=-24.0) / 6.0).unsqueeze(-1), max_lp.unsqueeze(-1).expand(-1, K, -1)],
        dim=-1,
    )
    b = bonus_mod(ff)  # [Q, K]
    # Exact log-additive probability boost: log(exp(lg) + sum_k exp(lse + b_k) * 1_{v = c_k})
    # = scatter_add of logaddexp on candidate columns (only K=12 columns per row!)
    out = lg.clone()
    cur = out.gather(1, c)
    boost = lse + b
    # Safe exact logaddexp on the K candidate slots (deduped because `ordered` has unique tokens)
    new_vals = torch.logaddexp(cur, boost)
    out.scatter_(1, c, new_vals)
    return out
