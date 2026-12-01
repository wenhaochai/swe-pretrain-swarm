"""Causal UnixRenderCopy: prefix-only suffix copy over raw session history and JSON-escaped
completed <tool_response>/<think> blocks (cat -n gutters, grep -n prefixes, unified git diffs).

Builds on sr-45/scaled-pointer-stack/rendercopy.py with:
  1. Strict <eos> document boundary reset for packed multi-session sequences.
  2. Unix tool output canonicalizers: cat -n tab gutters, grep -n line prefixes, and git diff hunks.
  3. Exact partition-conserving log-additive bonus (`log1p` NLL delta exact to FP32 precision).
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
GUTTER_TAB = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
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
    """Return query positions, candidate token ids [Q, K], and match features [Q, K, NF].
    Strictly causal (at index i only reads ids[:i+1]) and stateless across calls.
    """
    raw = list(map(int, ids))
    starts = tok.special_tokens
    response = starts.get("<tool_response>", -2)
    endresp = starts.get("</tool_response>", -2)
    think = starts.get("<think>", -2)
    endthink = starts.get("</think>", -2)
    call = starts.get("<tool_call>", -2)
    endcall = starts.get("</tool_call>", -2)
    start_hdr = starts.get("<|start_header_id|>", -2)
    end_hdr = starts.get("<|end_header_id|>", -2)
    eot = starts.get("<|eot_id|>", -2)
    eos_id = getattr(tok, "eos_id", -2)

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}, {}], [{}, {}, {}]]
    doc_lo = 0

    def add(seqno: int, j: int):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        min_j = doc_lo if seqno == 0 else 0
        if j <= min_j:
            return
        key = s[j - 1]
        if key == eos_id:
            return
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=6)
        q.append((seqno, j))
        if j >= min_j + 2:
            k1 = s[j - 2]
            if k1 != eos_id:
                key2 = (k1, key)
                q2 = t2.get(key2)
                if q2 is None:
                    q2 = t2[key2] = collections.deque(maxlen=16)
                q2.append((seqno, j))
        if j >= min_j + 3:
            k0, k1 = s[j - 3], s[j - 2]
            if k0 != eos_id and k1 != eos_id:
                key3 = (k0, k1, key)
                q3 = t3.get(key3)
                if q3 is None:
                    q3 = t3[key3] = collections.deque(maxlen=32)
                q3.append((seqno, j))

    def render(lo: int, hi: int):
        if hi <= lo or (hi - lo) > 16384:
            return
        text = tok.decode(raw[lo:hi])
        if not text:
            return
        variants = [text]
        s_tab = GUTTER_TAB.sub("", text)
        if s_tab != text:
            variants.append(s_tab)
        if ":" in text:
            s_grep = GREP_LINE.sub("", text)
            if s_grep != text and s_grep != s_tab and (text.count("\n") >= 2):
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
    span_start = None
    in_hdr = False
    hdr_bytes = b""
    user_start = None
    user_saw_resp = False
    qpos, cands, feats = [], [], []

    for i, tid in enumerate(raw):
        if tid == eos_id:
            # Strict session isolation across packed document boundaries
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}, {}], [{}, {}, {}]]
            in_call = False
            lo = i + 1
            span_start = None
            in_hdr = False
            hdr_bytes = b""
            user_start = None
            user_saw_resp = False
            last_field = 0
            tail = b""
            doc_lo = i + 1
            continue

        if i > doc_lo:
            add(0, i)  # continuation at i is observed at step i; never insert i+1

        if tid == start_hdr:
            in_hdr = True
            hdr_bytes = b""
        elif tid == end_hdr and in_hdr:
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
                render(max(doc_lo, user_start), i)
            user_start = None
            user_saw_resp = False

        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        elif tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else max(doc_lo, span_start), i)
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

        tail = (tail + tok.pb[tid])[-48:]
        for f_idx, key_b in enumerate(
            (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1
        ):
            if key_b in tail:
                last_field = f_idx

        best = {}
        bi = (
            (raw[i - 1], tid)
            if (i - doc_lo >= 1 and raw[i - 1] != eos_id)
            else None
        )
        tri = (
            tuple(raw[i - 2 : i + 1])
            if (i - doc_lo >= 2 and raw[i - 2] != eos_id and raw[i - 1] != eos_id)
            else None
        )
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            qs = (
                t3.get(tri, ()) if tri is not None else (),
                t2.get(bi, ()) if bi is not None else (),
                t1.get(tid, ()),
            )
            for q in qs:
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    nxt = s[j]
                    if nxt == eos_id:
                        continue
                    n = 1
                    s_lo = doc_lo if no == 0 else 0
                    limit = min(120, i - doc_lo + 1, j - s_lo)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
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
        n_best_f = math.log1p(len(best)) / 3.0
        call_off_f = min(1.0, math.log1p(max(0, i - lo)) / 6.0)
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
                n_best_f,
                call_off_f,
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
        torch.nn.init.constant_(self.net[-1].bias, -4.5)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_gap = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_gap], dim=2)
    return ff, lse, lp


def exact_nll_delta(net: Bonus, features: torch.Tensor, ll: torch.Tensor, hit: torch.Tensor) -> torch.Tensor:
    """Exact per-position NLL change (in nats, negative = improvement) from applying `Bonus`."""
    b = net(features)
    active = (features[:, :, 0] != 0).to(b.dtype)
    ll_col = ll.reshape(-1, 1)
    part_add = (torch.exp(b) * active).sum(dim=1)
    tgt_add = (torch.exp((b - ll_col).clamp(max=50.0)) * hit.to(b.dtype) * active).sum(dim=1)
    return torch.log1p(part_add) - torch.log1p(tgt_add)


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus) -> torch.Tensor:
    """Applies partition-consistent log-additive bonus in-place/out-of-place on `[T, V]` FP32 logits."""
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    out = logits.clone()
    dev = out.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=dev, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=dev, dtype=torch.float32)
        rows = out.index_select(0, z)
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            out[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return out
