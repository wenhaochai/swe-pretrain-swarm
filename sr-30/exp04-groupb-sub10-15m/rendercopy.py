"""Strictly Causal, <eos>-Isolated Escaped/Gutter-Stripped Span Retrieval (`RenderCopyV2`).
Indexes ordinary prefix history plus RFC-8259 JSON-escaped & Unix-canonicalized completed spans
(`<tool_response>`, `<think>`, and non-tool `user` turns: `cat -n` gutters, `grep -n` prefixes, unified `git diff` hunks)
strictly prior to each `<tool_call>` position.
Resets all state cleanly on `<|end_of_text|>` (`eos_id`) for `0.0` cross-document leakage and `0.0` causal diff.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_LINE = re.compile(r"(?m)^(?:[A-Za-z0-9_./-]+:)?[0-9]{1,7}:")


def _strip_diff_variants(text: str):
    """Extract clean old/new hunk text from unified git diff blocks when present."""
    if "\n@@ " not in text and not text.startswith("@@ "):
        return ()
    old_lines, new_lines = [], []
    in_hunk = False
    for ln in text.splitlines(keepends=True):
        if ln.startswith("@@ "):
            in_hunk = True
            continue
        if ln.startswith(("diff --git ", "index ", "--- ", "+++ ")):
            in_hunk = False
            continue
        if not in_hunk:
            continue
        if ln.startswith(" "):
            old_lines.append(ln[1:])
            new_lines.append(ln[1:])
        elif ln.startswith("-") and not ln.startswith("---"):
            old_lines.append(ln[1:])
        elif ln.startswith("+") and not ln.startswith("+++"):
            new_lines.append(ln[1:])
    out = []
    if old_lines:
        out.append("".join(old_lines))
    if new_lines:
        s_new = "".join(new_lines)
        if not out or s_new != out[0]:
            out.append(s_new)
    return tuple(out)


def candidates(ids, tok):
    """Return `(qpos, cands, feats)` strictly causally (`<= i` only), isolated across `eos_id` boundaries."""
    raw = list(map(int, ids))
    eos_id = int(getattr(tok, "eos_id", -1))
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

    _deque = collections.deque
    streams = [raw]
    closed = [-1]
    tables = [[{}, {}, {}], [{}, {}, {}]]
    doc_lo = 0

    def add(seqno, j):
        s = streams[seqno]
        min_j = doc_lo if seqno == 0 else 0
        if j - 1 < min_j:
            return
        t1, t2, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        if key == eos_id or key < 0:
            return
        entry = (seqno << 26) | j
        q = t1.get(key)
        if q is None:
            t1[key] = entry
        elif type(q) is int:
            t1[key] = _deque((q, entry), maxlen=20)
        else:
            q.append(entry)
        if j - 2 >= min_j:
            k1 = s[j - 2]
            if k1 != eos_id and k1 >= 0:
                key2 = (k1 << 20) | key
                q2 = t2.get(key2)
                if q2 is None:
                    t2[key2] = entry
                elif type(q2) is int:
                    t2[key2] = _deque((q2, entry), maxlen=16)
                else:
                    q2.append(entry)
                if j - 3 >= min_j:
                    k0 = s[j - 3]
                    if k0 != eos_id and k0 >= 0:
                        key3 = (((k0 << 20) | k1) << 20) | key
                        q3 = t3.get(key3)
                        if q3 is None:
                            t3[key3] = entry
                        elif type(q3) is int:
                            t3[key3] = _deque((q3, entry), maxlen=32)
                        else:
                            q3.append(entry)

    def render(lo, hi):
        lo = max(lo, doc_lo)
        if hi <= lo or (hi - lo) > 16384:
            return
        text = tok.decode(raw[lo:hi])
        if not text:
            return
        variants = [text]
        stripped = GUTTER.sub("", text)
        if stripped != text:
            variants.append(stripped)
        if ":" in text:
            s_grep = GREP_LINE.sub("", text)
            if s_grep != text and s_grep != stripped and text.count("\n") >= 2:
                variants.append(s_grep)
        for dv in _strip_diff_variants(text):
            if dv and dv not in variants:
                variants.append(dv)

        seen_z = set()
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text or z in seen_z or not z:
                continue
            seen_z.add(z)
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
    in_hdr = False
    hdr_bytes = b""
    user_start = None
    user_saw_resp = False

    for i, tid in enumerate(raw):
        if tid == eos_id:
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}, {}], [{}, {}, {}]]
            doc_lo = i + 1
            in_call = False
            lo = i + 1
            last_field = 0
            tail = b""
            span_start = None
            in_hdr = False
            hdr_bytes = b""
            user_start = None
            user_saw_resp = False
            continue

        if i > doc_lo:
            add(0, i)

        if tid == shdr:
            in_hdr = True
            hdr_bytes = b""
        elif tid == ehdr and in_hdr:
            in_hdr = False
            if hdr_bytes.strip() == b"user":
                user_start = i + 1
                user_saw_resp = False
            else:
                user_start = None
                user_saw_resp = False
        elif in_hdr and 0 <= tid < len(tok.pb):
            hdr_bytes += tok.pb[tid]
        elif tid == eot and user_start is not None:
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
        elif tid == endcall:
            in_call = False

        if not in_call:
            continue

        tail = (tail + tok.pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        has_bi = (i - doc_lo) >= 1 and raw[i - 1] != eos_id and raw[i - 1] >= 0 and tid >= 0
        has_tri = has_bi and (i - doc_lo) >= 2 and raw[i - 2] != eos_id and raw[i - 2] >= 0
        bi_key = ((raw[i - 1] << 20) | tid) if has_bi else -1
        tri_key = ((((raw[i - 2] << 20) | raw[i - 1]) << 20) | tid) if has_tri else -1
        raw_max = i - doc_lo + 1
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for horizon, q in (
                (3, t3.get(tri_key) if has_tri else None),
                (2, t2.get(bi_key) if has_bi else None),
                (1, t1.get(tid)),
            ):
                if q is None:
                    continue
                it = (q,) if type(q) is int else reversed(q)
                for packed in it:
                    if packed in seen:
                        continue
                    seen.add(packed)
                    no = packed >> 26
                    j = packed & 0x3FFFFFF
                    s = streams[no]
                    src_max = (j - doc_lo) if no == 0 else j
                    limit = min(120, raw_max, src_max)
                    n = min(horizon, limit)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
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
        self.margin_weight = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def margin(f: torch.Tensor) -> torch.Tensor:
        length = torch.maximum(f[:, :, 1], f[:, :, 2])
        valid = f[:, :, 0] != 0
        values, indices = length.masked_fill(~valid, -1.0).topk(2, dim=1)
        rival = values[:, :1].expand_as(length).scatter(1, indices[:, :1], values[:, 1:2])
        return torch.where(valid & (rival >= 0.0), length - rival, 0.0)

    def forward(self, f):
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        b = b + self.margin_weight * self.margin(f)
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits, c, f):
    logits_f = logits.float()
    lse = torch.logsumexp(logits_f, dim=-1, keepdim=True)
    lp = logits_f.gather(1, c) - lse
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            ((logits_f.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_bonus(ids, tok, logits, net):
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=logits.device)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=logits.device)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=logits.device)
        rows = logits.index_select(0, z)
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f_en[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            upd = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
            logits[z[r], c[r, k]] = upd.to(logits.dtype)
    return logits
