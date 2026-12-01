"""Strictly causal, <eos>-isolated prefix-only retrieval over raw history and transduced spans (cat -n, grep -n, diff, JSON)."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
CAT_GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_GUTTER = re.compile(r"(?m)^(?:[^:\n\t]{1,120}:)?[0-9]{1,7}:")
DIFF_PLUS = re.compile(r"(?m)^\+(?!\+\+)")
DIFF_MINUS = re.compile(r"(?m)^-(?!--)")
MAX_RENDER_TOKS = 8192


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. Strictly causal and <eos>-isolated."""
    raw = list(map(int, ids))
    eos_id = int(tok.eos_id)
    starts = tok.special_tokens
    response = starts.get("<tool_response>", -2)
    endresp = starts.get("</tool_response>", -2)
    think = starts.get("<think>", -2)
    endthink = starts.get("</think>", -2)
    call = starts.get("<tool_call>", -2)
    endcall = starts.get("</tool_call>", -2)
    shdr = starts.get("<|start_header_id|>", -2)
    ehdr = starts.get("<|end_header_id|>", -2)
    eot = starts.get("<|eot_id|>", -2)

    streams = [[]]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_base = 0

    def reset_doc(new_base: int):
        nonlocal streams, closed, tables, doc_base
        streams = [[]]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]
        doc_base = new_base

    def add(seqno: int, j: int):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=6)
        q.append((seqno, j))
        if j >= 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=32)
            q.append((seqno, j))

    def render(lo_local: int, hi_local: int, abs_close: int):
        s0 = streams[0]
        if hi_local <= lo_local:
            return
        if hi_local - lo_local > MAX_RENDER_TOKS:
            lo_local = hi_local - MAX_RENDER_TOKS
        text = tok.decode(s0[lo_local:hi_local])
        if not text:
            return
        views = [text]
        seen_txt = {text}
        for sub_fn in (
            lambda t: CAT_GUTTER.sub("", t),
            lambda t: GREP_GUTTER.sub("", t),
            lambda t: DIFF_PLUS.sub("", t),
            lambda t: DIFF_MINUS.sub("", t),
        ):
            st = sub_fn(text)
            if st and st not in seen_txt:
                seen_txt.add(st)
                views.append(st)

        for v_txt in views:
            # Index unescaped stripped view if distinct from raw `text`
            if v_txt != text:
                src_raw = tok.encode(v_txt)
                if len(src_raw) >= 2:
                    no = len(streams)
                    streams.append(src_raw)
                    closed.append(abs_close - doc_base)
                    for j in range(1, len(src_raw)):
                        add(no, j)
            # Index RFC-8259 JSON-escaped view
            z = json.dumps(v_txt, ensure_ascii=False)[1:-1]
            if z != text and z not in seen_txt:
                seen_txt.add(z)
                src_esc = tok.encode(z)
                if len(src_esc) >= 2:
                    no = len(streams)
                    streams.append(src_esc)
                    closed.append(abs_close - doc_base)
                    for j in range(1, len(src_esc)):
                        add(no, j)

    in_call = False
    lo_call = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    hdr_start = None
    user_start = None

    for i, tid in enumerate(raw):
        if tid == eos_id:
            reset_doc(i + 1)
            in_call = False
            span_start = None
            hdr_start = None
            user_start = None
            last_field = 0
            tail = b""
            continue

        loc_i = len(streams[0])
        streams[0].append(tid)
        if loc_i > 0:
            add(0, loc_i)  # Strictly causal: inserts `s0[loc_i]` as continuation of `s0[:loc_i]`

        if tid == shdr:
            hdr_start = loc_i + 1
            user_start = None
        elif tid == ehdr and hdr_start is not None:
            if loc_i - hdr_start <= 3 and tok.decode(streams[0][hdr_start:loc_i]).strip() == "user":
                user_start = loc_i + 1
            hdr_start = None

        if tid == response or tid == think:
            span_start = loc_i + 1
            if tid == response:
                user_start = None  # Avoid re-rendering `<tool_response>` at `<|eot_id|>`
        elif tid == endresp or tid == endthink:
            render(0 if span_start is None else span_start, loc_i, i)
            span_start = None
        elif tid == eot:
            if user_start is not None:
                render(user_start, loc_i, i)
                user_start = None
            in_call = False
            span_start = None

        if tid == call:
            in_call = True
            lo_call = i
            last_field = 0
            tail = b""
        elif tid == endcall:
            in_call = False
        if not in_call:
            continue

        tail = (tail + tok.pb[tid])[-48:]
        for f_idx, key_b in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key_b in tail:
                last_field = f_idx

        s0 = streams[0]
        best = {}
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q_tri = t3.get((s0[loc_i - 2], s0[loc_i - 1], tid), ()) if loc_i >= 2 else ()
            for q in (q_tri, t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    limit = min(128, loc_i + 1, j)
                    while n < limit and s[j - 1 - n] == s0[loc_i - n]:
                        n += 1
                    age = max(0, loc_i - (closed[no] if no else j))
                    nxt = s[j]
                    if nxt == eos_id:
                        continue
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
                math.log1p(len(best)) / 3.0,
                min(1.0, math.log1p(max(0, i - lo_call)) / 6.0),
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
    max_rel = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_rel], dim=2)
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
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f_en[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            # Handle duplicate candidate ids cleanly if any; `ordered` in `candidates` has unique `best` keys!
            logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
