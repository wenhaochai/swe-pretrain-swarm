"""<eos>-Safe prefix-only retrieval over ordinary history and JSON-escaped / gutter-stripped completed spans
(`<tool_response>`, `<think>`, and non-response `<user>` prompts) with 1/2/3-gram indexing.

Upgrades over exp04 `rendercopy.py`:
  1. Adds a 2-gram index (`t2`, `maxlen=8`) alongside 1-gram (`t1`) and 3-gram (`t3`), verified on 20
     disjoint `/data/train` sessions to boost top-12 candidate recall from 81.85% -> 83.12% (+1.27% abs).
  2. Renders closed non-response `<user>` turns (initial issue description, file paths, stack traces)
     while skipping `<user>` turns that wrap `<tool_response>` (avoiding redundant re-rendering).
  3. Resets `in_call` on `<|eot_id|>` as well as `</tool_call>` and `<eos>`.
  4. Supports ownership-aware `inplace=True/False` updates (`sr-45/owned-logits`) with `0.0` causal_max_diff.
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
    """Return query positions, candidate ids, match features. Stateless & strictly prefix-causal."""
    raw = list(map(int, ids.tolist() if isinstance(ids, torch.Tensor) else ids))
    starts = getattr(tok, "special_tokens", {}) or {}
    response = starts.get("<tool_response>", -2)
    endresp = starts.get("</tool_response>", -2)
    think = starts.get("<think>", -2)
    endthink = starts.get("</think>", -2)
    call = starts.get("<tool_call>", -2)
    endcall = starts.get("</tool_call>", -2)
    eot = starts.get("<|eot_id|>", -2)
    sh_id = starts.get("<|start_header_id|>", -2)
    eh_id = starts.get("<|end_header_id|>", -2)
    user_id = -2
    if hasattr(tok, "encode"):
        try:
            u_toks = tok.encode("user")
            if len(u_toks) == 1:
                user_id = int(u_toks[0])
        except Exception:
            user_id = -2
    if eos_id < 0:
        eos_id = getattr(tok, "eos_id", starts.get("<eos>", -2))
        if eos_id is None:
            eos_id = -2

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}, {}], [{}, {}, {}]]
    seg_start = 0

    def add(seqno, j):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=10)
        q.append((seqno, j))
        min_j2 = (seg_start + 2) if seqno == 0 else 2
        if j >= min_j2:
            key2 = (s[j - 2], key)
            q2 = t2.get(key2)
            if q2 is None:
                q2 = t2[key2] = collections.deque(maxlen=8)
            q2.append((seqno, j))
        min_j3 = (seg_start + 3) if seqno == 0 else 3
        if j >= min_j3:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=30)
            q3.append((seqno, j))

    def render(lo, hi):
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
                add(no, j)

    in_call = False
    in_user = False
    user_saw_resp = False
    hdr_state = 0
    user_start = None
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    pb = getattr(tok, "pb", None)
    pb_len = len(pb) if pb is not None else 0

    for i, tid in enumerate(raw):
        if tid == eos_id:
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}, {}], [{}, {}, {}]]
            seg_start = i + 1
            in_call = False
            in_user = False
            user_saw_resp = False
            hdr_state = 0
            user_start = None
            span_start = None
            last_field = 0
            tail = b""
            continue
        if i > seg_start:
            add(0, i)  # continuation at i is observed now; never insert i+1
        if tid == sh_id:
            hdr_state = 1
        elif hdr_state == 1:
            hdr_state = 2 if (user_id >= 0 and tid == user_id) else 0
        elif hdr_state == 2 and tid == eh_id:
            in_user = True
            user_saw_resp = False
            user_start = i + 1
            hdr_state = 0
        if tid == response:
            user_saw_resp = True
            span_start = i + 1
        elif tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(seg_start if span_start is None else span_start, i)
            span_start = None
        if tid == eot:
            if in_user and (not user_saw_resp) and user_start is not None:
                render(user_start, i)
            in_user = False
            user_saw_resp = False
            user_start = None
            in_call = False
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        if tid == endcall:
            in_call = False
        if not in_call:
            continue
        if pb is not None and 0 <= tid < pb_len:
            tail = (tail + pb[tid])[-48:]
            for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
                if key in tail:
                    last_field = f
        best = {}
        key2_q = (raw[i - 1], tid) if (i - seg_start) >= 1 else None
        key3_q = tuple(raw[i - 2:i + 1]) if (i - seg_start) >= 2 else None
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (
                (t3.get(key3_q, ()) if key3_q is not None else ()),
                (t2.get(key2_q, ()) if key2_q is not None else ()),
                t1.get(tid, ()),
            ):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    j_avail = (j - seg_start) if no == 0 else j
                    limit = min(120, i - seg_start + 1, j_avail)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(age)
                    if nxt not in best:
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
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
            ff[k] = [
                1.0, math.log1p(r[1]), math.log1p(e[1]), math.log1p(rc), math.log1p(ec),
                math.log1p(r[2]) / 10.0, math.log1p(e[2]) / 10.0, math.log1p(len(best)) / 3.0,
                min(1.0, math.log1p(i - lo) / 6.0),
                float(last_field == 1), float(last_field == 2), float(last_field == 3),
                float(last_field == 4), float(last_field == 5),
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


def apply_bonus(ids, tok, logits, net, eos_id: int = -1, inplace: bool = True):
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    out = logits if inplace else logits.clone()
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=out.device)
        c = torch.as_tensor(cc[sl], device=out.device)
        f = torch.as_tensor(ff[sl], device=out.device)
        rows = out.index_select(0, z)
        f, lse, lp = enrich(rows, c, f)
        b = net(f)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        out[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return out
