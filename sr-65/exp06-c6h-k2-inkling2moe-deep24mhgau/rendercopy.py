"""Strictly causal, <eos>-safe Multi-Transducer RFC-8259 RenderCopy retrieval bonus.

Captures exact multi-token (up to 120-token) suffix matches over BOTH raw history and
RFC-8259 JSON-escaped re-tokenized `<tool_response>` / `<think>` spans (with raw, `cat -n`
gutter-stripped, and diff/`grep -n` prefix-stripped views). Complements token-level
`SessionPointer` whenever JSON escaping (`\"`, `\\n`, `\\t`) shifts BPE merge boundaries.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
CAT_GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
DIFF_GUTTER = re.compile(r"(?m)^(?:[+-](?![+-]{2})| {0,6}[0-9]{1,7}[:|]\s?)")


def candidates(ids, tok):
    """Return `(qpos, cands, feats)` strictly causally with full `<eos>` document-boundary reset."""
    raw = list(map(int, ids))
    starts = getattr(tok, "special_tokens", {}) or {}
    eos_id = int(getattr(tok, "eos_id", -1))
    response = int(starts.get("<tool_response>", -1))
    endresp = int(starts.get("</tool_response>", -1))
    think = int(starts.get("<think>", -1))
    endthink = int(starts.get("</think>", -1))
    call = int(starts.get("<tool_call>", -1))
    endcall = int(starts.get("</tool_call>", -1))
    shdr = int(starts.get("<|start_header_id|>", -1))
    ehdr = int(starts.get("<|end_header_id|>", -1))
    eot = int(starts.get("<|eot_id|>", -1))
    if call < 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )

    pb = tok.pb
    streams = [raw]
    closed = [-1]
    tables = [[{}, {}], [{}, {}]]
    doc_lo = 0

    def reset_doc(pos_next):
        nonlocal streams, closed, tables, doc_lo, in_call, lo, last_field, tail, span_start, hdr_start, user_start, user_saw_resp
        streams = [raw]
        closed = [-1]
        tables = [[{}, {}], [{}, {}]]
        doc_lo = pos_next
        in_call = False
        lo = pos_next
        last_field = 0
        tail = b""
        span_start = None
        hdr_start = None
        user_start = None
        user_saw_resp = False

    def add(seqno, j, min_j=1):
        s = streams[seqno]
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=20)
        q.append((seqno, j))
        if j >= min_j + 2:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                t3[key3] = ((seqno, j),)
            else:
                if isinstance(q3, tuple):
                    q3 = t3[key3] = collections.deque(q3, maxlen=30)
                q3.append((seqno, j))

    def render(r_lo, r_hi):
        if r_hi <= r_lo:
            return
        text = tok.decode(raw[r_lo:r_hi])
        variants = [text]
        c_strip = CAT_GUTTER.sub("", text)
        if c_strip != text:
            variants.append(c_strip)
        d_strip = DIFF_GUTTER.sub("", c_strip)
        if d_strip != c_strip and d_strip != text:
            variants.append(d_strip)
        seen_z = set()
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text or z in seen_z:
                continue
            seen_z.add(z)
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(r_hi)
            for j in range(1, len(src)):
                add(no, j, min_j=1)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    span_start = None
    hdr_start = None
    user_start = None
    user_saw_resp = False
    qpos, cands, feats = [], [], []

    for i, tid in enumerate(raw):
        if tid == eos_id:
            reset_doc(i + 1)
            continue
        if i > doc_lo:
            add(0, i, min_j=doc_lo + 1)  # continuation at i is known now; never reads i+1
        if tid == shdr and shdr >= 0:
            hdr_start = i + 1
            user_start = None
            user_saw_resp = False
        elif tid == ehdr and ehdr >= 0 and hdr_start is not None:
            if i - hdr_start <= 3 and tok.decode(raw[hdr_start:i]).strip() == "user":
                user_start = i + 1
                user_saw_resp = False
            hdr_start = None
        elif tid == eot and eot >= 0 and user_start is not None:
            if not user_saw_resp:
                render(user_start, i)
            user_start = None
            user_saw_resp = False
        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        elif tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else span_start, i)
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
        for f_idx, fkey in enumerate(
            (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1
        ):
            if fkey in tail:
                last_field = f_idx

        best = {}
        key3_cur = (raw[i - 2], raw[i - 1], tid) if (i - doc_lo) >= 2 else None
        for role, (t1, t3) in enumerate(tables):
            q_list = (t3.get(key3_cur, ()) if key3_cur is not None else (), t1.get(tid, ()))
            for horizon, q in zip((3, 1), q_list):
                for no, j in reversed(q):
                    s = streams[no]
                    min_j = doc_lo if no == 0 else 0
                    n = horizon
                    if horizon == 3:
                        limit = min(120, i - doc_lo + 1, j - min_j)
                        while n < limit and s[j - 1 - n] == raw[i - n]:
                            n += 1
                    elif j - min_j >= 2 and i > doc_lo and s[j - 2] == raw[i - 1]:
                        # Trigram deque (maxlen=30) >= unigram deque (maxlen=20) in same insertion order,
                        # so any length >= 3 match was already processed in horizon=3 (sr-45 #118bb50).
                        if j - min_j >= 3 and key3_cur is not None and s[j - 3] == raw[i - 2]:
                            continue
                        n = 2
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(age)
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, age)
        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        log_nb = math.log1p(len(best)) / 3.0
        log_pos = min(1.0, math.log1p(max(0, i - lo)) / 6.0)
        for k_i, tok_c in enumerate(ordered):
            r, e, rc, ec = best[tok_c]
            ii[k_i] = tok_c
            ff[k_i] = (
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                log_nb,
                log_pos,
                float(last_field == 1),
                float(last_field == 2),
                float(last_field == 3),
                float(last_field == 4),
                float(last_field == 5),
            )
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
        # Signed nearest-rival suffix margin scalar (zero-init, sr-45 #87fe7bd)
        self.rival_w = torch.nn.Parameter(torch.zeros(()))

    def forward(self, f):
        own = torch.maximum(f[:, :, 1], f[:, :, 2])
        valid = f[:, :, 0] != 0
        if own.shape[1] >= 2:
            masked = own.masked_fill(~valid, -1e9)
            top2_v, top2_i = masked.topk(2, dim=1)
            k_idx = torch.arange(own.shape[1], device=f.device)[None, :]
            rival = torch.where(k_idx == top2_i[:, :1], top2_v[:, 1:2], top2_v[:, :1])
            has_rival = valid.sum(dim=1, keepdim=True) >= 2
            margin = torch.where(valid & has_rival, own - rival, torch.zeros_like(own))
        else:
            margin = torch.zeros_like(own)
        b = self.net(f).squeeze(-1) + 1.5 * own + self.rival_w * margin
        return b.clamp(-20.0, 12.0).masked_fill(~valid, -80.0)


def enrich(logits, c, f):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    top_lp = (logits.max(1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            top_lp[:, None, :].expand(-1, K, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


def apply_bonus(ids, tok, logits, net):
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev)
        c = torch.as_tensor(cc[sl], device=dev)
        f = torch.as_tensor(ff[sl], device=dev)
        rows = logits.index_select(0, z)
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
