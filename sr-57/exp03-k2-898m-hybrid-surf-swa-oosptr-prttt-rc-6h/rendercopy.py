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
    start_hdr = starts.get("<|start_header_id|>", -1)
    end_hdr = starts.get("<|end_header_id|>", -1)
    eos = int(getattr(tok, "eos_id", -1))

    tables = [[{}, {}, {}], [{}, {}, {}]]
    doc_lo = 0

    def add(seqno, j):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        lo_bound = doc_lo if seqno == 0 else 0
        if j - 1 < lo_bound:
            return
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=10)
        q.append((seqno, j))
        if j - 2 >= lo_bound:
            key2 = (s[j - 2], key)
            q = t2.get(key2)
            if q is None:
                q = t2[key2] = collections.deque(maxlen=12)
            q.append((seqno, j))
        if j - 3 >= lo_bound:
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
    hdr_start = None
    user_start = None
    user_saw_resp = False
    pb = tok.pb

    for i, tid in enumerate(raw):
        if eos >= 0 and tid == eos:
            tables = [[{}, {}, {}], [{}, {}, {}]]
            streams = [raw]
            closed = [-1]
            doc_lo = i + 1
            in_call = False
            span_start = None
            hdr_start = None
            user_start = None
            user_saw_resp = False
            tail = b""
            continue
        if i > doc_lo:
            add(0, i)
        if tid == start_hdr:
            hdr_start = i + 1
        elif tid == end_hdr and hdr_start is not None:
            if b"".join(pb[k] for k in raw[hdr_start:i]).strip() == b"user":
                user_start = i + 1
                user_saw_resp = False
            else:
                user_start = None
                user_saw_resp = False
            hdr_start = None
        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        elif tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else span_start, i)
            span_start = None
            if tid == endresp:
                user_saw_resp = True
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        elif tid == endcall or tid == eot:
            if tid == eot and user_start is not None and not user_saw_resp:
                render(user_start, i)
            if tid == eot:
                user_start = None
                user_saw_resp = False
            in_call = False
            if tid == eot:
                span_start = None
                hdr_start = None
        if not in_call:
            continue

        tail = (tail + pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2], raw[i - 1], tid), ()) if i - doc_lo >= 2 else ()
            q2 = t2.get((raw[i - 1], tid), ()) if i - doc_lo >= 1 else ()
            q1 = t1.get(tid, ())
            for q_list in (q3, q2, q1):
                for no, j in reversed(q_list):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    limit = min(120, i - doc_lo + 1, (j - doc_lo) if no == 0 else j)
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
        # Signed nearest-rival suffix margin (sr-45 #87fe7bd): zero-init so initial forward pass is bit-identical.
        self.rival_margin = torch.nn.Parameter(torch.zeros(()))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        valid = f[:, :, 0] > 0
        own_len = torch.maximum(f[:, :, 1], f[:, :, 2])  # [Q, K]
        masked_len = own_len.masked_fill(~valid, -1e9)
        top2_vals, top2_idx = torch.topk(masked_len, k=2, dim=-1)
        is_top1 = torch.arange(f.shape[1], device=f.device).unsqueeze(0) == top2_idx[:, :1]
        rival_len = torch.where(is_top1, top2_vals[:, 1:2], top2_vals[:, :1])
        has_rival = (valid.sum(dim=-1, keepdim=True) >= 2) & valid
        margin = torch.where(has_rival, own_len - rival_len, torch.zeros_like(own_len))
        b = self.net(f).squeeze(-1) + 1.5 * own_len + self.rival_margin * margin
        return b.clamp(-20.0, 12.0).masked_fill(~valid, -80.0)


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
    # Exact log-additive probability boost on valid candidate slots only
    # (prevents padded slots with c=0 from overwriting token 0 when token 0 is a valid candidate).
    out = lg.clone()
    valid = f[:, :, 0] > 0
    if valid.any():
        qi, ki = valid.nonzero(as_tuple=True)
        tok_id = c[qi, ki]
        out[qi, tok_id] = torch.logaddexp(out[qi, tok_id], lse[qi, 0] + b[qi, ki])
    return out
