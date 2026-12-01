"""RenderCopyV2: Strictly causal, <eos>-isolated retrieval over ordinary history and
transduced/escaped completed spans (`cat -n`, `grep -n`, unified-diff `+/-`, and JSON escaping)."""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_LINE = re.compile(r"(?m)^(?:[^\n:]{1,120}:)?[0-9]{1,7}[:-]")
_LOG1P_MAX = 65536
_LOG1P = [math.log1p(i) for i in range(_LOG1P_MAX)]
_LOG1P_AGE = [0.025 * x for x in _LOG1P]


def _strip_diff_variants(text: str):
    if "@@ " not in text and "\n+" not in text and "\n-" not in text:
        return ()
    lines = text.splitlines(keepends=True)
    pre_out = []
    post_out = []
    in_hunk = False
    saw_hunk = False
    for ln in lines:
        if ln.startswith("@@ "):
            in_hunk = True
            saw_hunk = True
            continue
        if ln.startswith(("diff --git ", "index ", "--- ", "+++ ")):
            in_hunk = False
            continue
        if not in_hunk:
            continue
        c0 = ln[0] if ln else ""
        if c0 == "+":
            post_out.append(ln[1:])
        elif c0 == "-":
            pre_out.append(ln[1:])
        elif c0 == " ":
            s1 = ln[1:]
            pre_out.append(s1)
            post_out.append(s1)
        else:
            pre_out.append(ln)
            post_out.append(ln)
    if not saw_hunk:
        return ()
    res = []
    s_pre = "".join(pre_out)
    s_post = "".join(post_out)
    if len(s_pre) >= 16:
        res.append(s_pre)
    if len(s_post) >= 16 and s_post != s_pre:
        res.append(s_post)
    return tuple(res)


def candidates(ids, tok, eos_id: int = 128001):
    """Return query positions, candidate ids, match features. Strictly causal & <eos>-isolated."""
    raw = [int(x) for x in ids]
    streams = [raw]
    closed = [-1]
    starts = getattr(tok, "special_tokens", {})
    response = starts.get("<tool_response>", -1)
    endresp = starts.get("</tool_response>", -1)
    think = starts.get("<think>", -1)
    endthink = starts.get("</think>", -1)
    call = starts.get("<tool_call>", -1)
    endcall = starts.get("</tool_call>", -1)
    eot = starts.get("<|eot_id|>", -1)
    eh = starts.get("<|end_header_id|>", -1)

    t0_1, t0_3 = {}, {}
    t1_1, t1_3 = {}, {}
    tables = ((t0_1, t0_3), (t1_1, t1_3))
    doc_origin = 0
    deque = collections.deque
    log1p_tbl = _LOG1P
    log1p_age_tbl = _LOG1P_AGE

    def _index_rendered_str(s_str: str, hi_pos: int):
        if len(s_str) < 8:
            return
        src = tok.encode(s_str)
        n_src = len(src)
        if n_src < 2:
            return
        no = len(streams)
        streams.append(src)
        closed.append(hi_pos)
        get1 = t1_1.get
        get3 = t1_3.get
        p0 = src[0]
        q = get1(p0)
        if q is None:
            q = t1_1[p0] = deque(maxlen=6)
        q.append((no, 1, 0))
        if n_src > 2:
            p1 = src[1]
            q = get1(p1)
            if q is None:
                q = t1_1[p1] = deque(maxlen=6)
            q.append((no, 2, 0))
            k_hi = (p0 << 21) | p1
            for j in range(3, n_src):
                key = src[j - 1]
                q = get1(key)
                if q is None:
                    q = t1_1[key] = deque(maxlen=6)
                ent = (no, j, 0)
                q.append(ent)
                key3 = (k_hi << 21) | key
                q3 = get3(key3)
                if q3 is None:
                    q3 = t1_3[key3] = deque(maxlen=32)
                q3.append(ent)
                k_hi = ((k_hi & 0x1FFFFF) << 21) | key

    def render(lo_s: int, hi_s: int):
        if hi_s <= lo_s:
            return
        if hi_s - lo_s > 24576:
            lo_s = hi_s - 24576
        text = tok.decode(raw[lo_s:hi_s])
        if not text:
            return
        seen_variants = {text}
        transduced_raw = []

        if "\t" in text:
            s_cat = GUTTER.sub("", text)
            if s_cat != text and s_cat not in seen_variants:
                seen_variants.add(s_cat)
                transduced_raw.append(s_cat)

        if ":" in text or "-" in text:
            s_grep = GREP_LINE.sub("", text)
            if s_grep != text and s_grep not in seen_variants and len(s_grep) >= max(16, int(0.4 * len(text))):
                seen_variants.add(s_grep)
                transduced_raw.append(s_grep)

        for s_df in _strip_diff_variants(text):
            if s_df not in seen_variants:
                seen_variants.add(s_df)
                transduced_raw.append(s_df)

        for sv in transduced_raw:
            _index_rendered_str(sv, hi_s)

        dumps = json.dumps
        for sv in [text] + transduced_raw:
            z = dumps(sv, ensure_ascii=False)[1:-1]
            if z != sv and z not in seen_variants:
                seen_variants.add(z)
                _index_rendered_str(z, hi_s)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    hdr_tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    user_start = None
    pb = tok.pb
    V_pb = len(pb)
    field_keys = (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":')

    for i, tid in enumerate(raw):
        if tid == eos_id:
            streams = [raw]
            closed = [-1]
            t0_1, t0_3 = {}, {}
            t1_1, t1_3 = {}, {}
            tables = ((t0_1, t0_3), (t1_1, t1_3))
            doc_origin = i + 1
            in_call = False
            span_start = None
            user_start = None
            tail = b""
            hdr_tail = b""
            continue

        if i > doc_origin:
            key = raw[i - 1]
            q = t0_1.get(key)
            if q is None:
                q = t0_1[key] = deque(maxlen=6)
            ent0 = (0, i, doc_origin)
            q.append(ent0)
            if i - doc_origin >= 3:
                key3 = (raw[i - 3] << 42) | (raw[i - 2] << 21) | key
                q3 = t0_3.get(key3)
                if q3 is None:
                    q3 = t0_3[key3] = deque(maxlen=32)
                q3.append(ent0)

        b_tok = pb[tid] if 0 <= tid < V_pb else b""
        if b_tok:
            hdr_tail = (hdr_tail + b_tok)[-48:]

        if tid == eh and hdr_tail.endswith(b"user<|end_header_id|>"):
            user_start = i + 1
        elif tid == eot:
            if user_start is not None:
                render(user_start, i)
                user_start = None
            in_call = False
            span_start = None

        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(doc_origin if span_start is None else (doc_origin if doc_origin > span_start else span_start), i)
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

        tail = (tail + b_tok)[-48:]
        for f_idx, f_key in enumerate(field_keys, 1):
            if f_key in tail:
                last_field = f_idx

        best = {}
        span_cur = i - doc_origin + 1
        cap_cur = 120 if span_cur > 120 else span_cur
        has_tri = span_cur >= 3
        tri_key = ((raw[i - 2] << 42) | (raw[i - 1] << 21) | tid) if has_tri else -1

        for role in (0, 1):
            t1, t3 = tables[role]
            seen = set()
            seen_add = seen.add
            qs = (t3.get(tri_key, ()), t1.get(tid, ())) if has_tri else (t1.get(tid, ()),)
            for q in qs:
                for no, j, orig in reversed(q):
                    nj = (no << 32) | j
                    if nj in seen:
                        continue
                    seen_add(nj)
                    s = streams[no]
                    nxt = s[j]
                    if nxt == eos_id:
                        continue
                    j_span = j - orig
                    limit = cap_cur if cap_cur < j_span else j_span
                    n = 1
                    j_m1 = j - 1
                    while n < limit and s[j_m1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    if age < 0:
                        age = 0
                    age_pen = log1p_age_tbl[age] if age < _LOG1P_MAX else 0.025 * math.log1p(age)
                    score = log1p_tbl[n] - age_pen
                    entry = best.get(nxt)
                    if entry is None:
                        entry = best[nxt] = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue
        ordered = sorted(best, key=lambda x: best[x][0][0] if best[x][0][0] >= best[x][1][0] else best[x][1][0], reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        n_best = len(best)
        f_nbest = (log1p_tbl[n_best] if n_best < _LOG1P_MAX else math.log1p(n_best)) / 3.0
        d_lo = i - lo
        f_dlo = (log1p_tbl[d_lo] if d_lo < _LOG1P_MAX else math.log1p(d_lo)) / 6.0
        if f_dlo > 1.0:
            f_dlo = 1.0
        f1 = 1.0 if last_field == 1 else 0.0
        f2 = 1.0 if last_field == 2 else 0.0
        f3 = 1.0 if last_field == 3 else 0.0
        f4 = 1.0 if last_field == 4 else 0.0
        f5 = 1.0 if last_field == 5 else 0.0
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
            r2, e2 = r[2], e[2]
            ff[k] = (
                1.0,
                log1p_tbl[r[1]],
                log1p_tbl[e[1]],
                log1p_tbl[rc] if rc < _LOG1P_MAX else math.log1p(rc),
                log1p_tbl[ec] if ec < _LOG1P_MAX else math.log1p(ec),
                (log1p_tbl[r2] if r2 < _LOG1P_MAX else math.log1p(r2)) * 0.1,
                (log1p_tbl[e2] if e2 < _LOG1P_MAX else math.log1p(e2)) * 0.1,
                f_nbest,
                f_dlo,
                f1,
                f2,
                f3,
                f4,
                f5,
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
            torch.nn.Linear(NF + 2, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1)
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


def apply_bonus(ids, tok, logits, net, eos_id: int = 128001):
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=logits.device)
        c = torch.as_tensor(cc[sl], device=logits.device)
        f = torch.as_tensor(ff[sl], device=logits.device)
        rows = logits.index_select(0, z)
        f, lse, lp = enrich(rows, c, f)
        b = net(f)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
