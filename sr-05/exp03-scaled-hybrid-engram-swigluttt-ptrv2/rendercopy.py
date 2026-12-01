"""RenderedCopyV2: Fast `<eos>`-isolated causal retrieval over raw history and JSON-escaped completed spans
(`<user>` prompt tracebacks/paths, `<tool_response>` + gutter-stripped views, and `<think>` blocks) with 1/2/3-gram indexing.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K = 12
NF = 15
GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
_FIELD_KEYS = (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":', b'"insert_line":')


def candidates(ids, tok, eos_id: int = -1):
    """Return `(qpos [M], cands [M, K], feats [M, K, NF])` strictly causally with `<eos>`/`<bos>` reset."""
    raw = ids if isinstance(ids, list) else list(map(int, ids))
    n_tot = len(raw)
    if n_tot == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )

    sp = tok.special_tokens
    response = sp.get("<tool_response>", -1)
    endresp = sp.get("</tool_response>", -1)
    think = sp.get("<think>", -1)
    endthink = sp.get("</think>", -1)
    call = sp.get("<tool_call>", -1)
    endcall = sp.get("</tool_call>", -1)
    sh_id = sp.get("<|start_header_id|>", -1)
    eh_id = sp.get("<|end_header_id|>", -1)
    eot = sp.get("<|eot_id|>", -1)
    ims_id = sp.get("<|im_start|>", -1)
    ime_id = sp.get("<|im_end|>", -1)
    bos = int(tok.bos_id)
    eos = int(eos_id if eos_id >= 0 else tok.eos_id)
    pb = tok.pb
    log1p = math.log1p

    streams = [raw]
    closed = [-1]
    stream_lo = [0]
    tables = [[{}, {}, {}], [{}, {}, {}]]

    def add(seqno: int, j: int, min_pos: int):
        if j <= min_pos:
            return
        s = streams[seqno]
        t1, t2, t3 = tables[1 if seqno else 0]
        key = s[j - 1]
        q1 = t1.get(key)
        if q1 is None:
            q1 = t1[key] = collections.deque(maxlen=6)
        q1.append((seqno, j))
        if j - min_pos >= 2:
            key2 = (s[j - 2] << 16) | key
            q2 = t2.get(key2)
            if q2 is None:
                q2 = t2[key2] = collections.deque(maxlen=16)
            q2.append((seqno, j))
        if j - min_pos >= 3:
            key3 = (s[j - 3] << 32) | (s[j - 2] << 16) | key
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=30)
            q3.append((seqno, j))

    def render(lo_s: int, hi_s: int):
        if hi_s <= lo_s:
            return
        text = tok.decode(raw[lo_s:hi_s])
        stripped = GUTTER.sub("", text)
        variants = (text, stripped) if stripped != text else (text,)
        for s_var in variants:
            z = json.dumps(s_var, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi_s)
            stream_lo.append(0)
            for j in range(1, len(src)):
                add(no, j, 0)

    doc_lo = 0
    in_call = False
    call_lo = 0
    last_field = 0
    tail = b""
    span_start = None
    user_start = None
    in_hdr = False
    hdr_bytes = b""
    qpos, cands, feats = [], [], []

    for i, tid in enumerate(raw):
        if i > 0 and (raw[i - 1] == eos or tid == bos):
            doc_lo = i
            stream_lo[0] = i
            tables = [[{}, {}, {}], [{}, {}, {}]]
            in_call = False
            span_start = None
            user_start = None
            in_hdr = False
            hdr_bytes = b""
            last_field = 0
            tail = b""

        if i > doc_lo:
            add(0, i, doc_lo)

        # Track `<|start_header_id|>user<|end_header_id|>` / `<|im_start|>user` strictly causally
        if tid == sh_id:
            in_hdr = True
            hdr_bytes = b""
        elif in_hdr:
            if tid == eh_id:
                in_hdr = False
                if hdr_bytes.strip() == b"user":
                    user_start = i + 1
                else:
                    user_start = None
            elif 0 <= tid < len(pb):
                hdr_bytes = (hdr_bytes + pb[tid])[-32:]
        elif ims_id >= 0 and i > doc_lo and raw[i - 1] == ims_id and 0 <= tid < len(pb):
            if pb[tid].strip().startswith(b"user"):
                user_start = i + 1
            else:
                user_start = None

        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else max(doc_lo, span_start), i)
            span_start = None
        elif tid == call:
            in_call = True
            call_lo = i
            last_field = 0
            tail = b""
        elif tid == endcall or tid == eot or tid == ime_id or tid == eos:
            if (tid == eot or tid == ime_id) and user_start is not None:
                render(max(doc_lo, user_start), i)
                user_start = None
            in_call = False
            span_start = None
            if tid == eos:
                user_start = None

        if not in_call:
            continue

        tok_b = pb[tid]
        tail = (tail + tok_b)[-48:]
        if b'":' in tail[-20:]:
            for f_idx, fk in enumerate(_FIELD_KEYS, 1):
                if fk in tail:
                    last_field = f_idx

        k2_cur = ((raw[i - 1] << 16) | tid) if (i - doc_lo >= 1) else -1
        k3_cur = ((raw[i - 2] << 32) | (raw[i - 1] << 16) | tid) if (i - doc_lo >= 2) else -1
        best = {}
        for role in (0, 1):
            t1, t2, t3 = tables[role]
            seen = set()
            q3 = t3.get(k3_cur, ()) if k3_cur >= 0 else ()
            q2 = t2.get(k2_cur, ()) if k2_cur >= 0 else ()
            q1 = t1.get(tid, ())
            for q in (q3, q2, q1):
                for no, j in reversed(q):
                    state_key = (no << 20) | j
                    if state_key in seen:
                        continue
                    seen.add(state_key)
                    s = streams[no]
                    s_min = stream_lo[no]
                    limit = min(120, i - doc_lo + 1, j - s_min)
                    n = 1
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = log1p(n) - 0.025 * log1p(age)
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
        n_best_f = log1p(len(best)) / 3.0
        call_dist_f = min(1.0, log1p(i - call_lo) / 6.0)
        f1 = 1.0 if last_field == 1 else 0.0
        f2 = 1.0 if last_field == 2 else 0.0
        f3 = 1.0 if last_field == 3 else 0.0
        f4 = 1.0 if last_field == 4 else 0.0
        f5 = 1.0 if last_field == 5 else 0.0
        f6 = 1.0 if last_field == 6 else 0.0
        for k_i, t_cand in enumerate(ordered):
            r, e, rc, ec = best[t_cand]
            ii[k_i] = t_cand
            ff[k_i] = (
                1.0,
                log1p(r[1]),
                log1p(e[1]),
                log1p(rc),
                log1p(ec),
                log1p(r[2]) / 10.0,
                log1p(e[2]) / 10.0,
                n_best_f,
                call_dist_f,
                f1, f2, f3, f4, f5, f6,
            )
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )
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
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_margin = ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], max_margin], dim=2)
    return ff, lse, lp


def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus, eos_id: int = -1) -> torch.Tensor:
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=logits.device)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=logits.device)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=logits.device)
        rows = logits.index_select(0, z)
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
