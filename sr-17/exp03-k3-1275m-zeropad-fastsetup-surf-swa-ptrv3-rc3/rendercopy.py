"""RenderCopy-V3: strictly causal, stateless, <eos>-isolated prefix-only retrieval over raw +
JSON-rendered/de-guttered completed spans (<tool_response>, <think>, and user turns), with
implied-overlap O(1) duplicate skipping (T1=20 <= T2=24 <= T3=32) and strongest-rival margin Bonus.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 17
T1_MAXLEN = 20
T2_MAXLEN = 24
T3_MAXLEN = 32
GUTTER = re.compile(r'(?m)^ {0,8}[0-9]{1,7}\t')
GREP_GUTTER = re.compile(r'(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n\t:]{1,120}:[0-9]{1,6}[:-])')
DIFF_HUNK = re.compile(r'(?m)^@@ -[0-9]')
DIFF_LINE = re.compile(r'(?m)^[+-](?![+-]{2})')
_LOG1P_LUT = tuple(math.log1p(i) for i in range(65537))
_LOG1P_MAX = len(_LOG1P_LUT) - 1


def candidates(ids, tok):
    """Return query positions, candidate ids, match features. Stateless & strictly prefix-only."""
    raw = list(map(int, ids))
    streams = [raw]
    closed = [-1]
    starts = tok.special_tokens
    response = starts.get('<tool_response>', -1)
    endresp = starts.get('</tool_response>', -1)
    think = starts.get('<think>', -1)
    endthink = starts.get('</think>', -1)
    call = starts.get('<tool_call>', -1)
    endcall = starts.get('</tool_call>', -1)
    start_hdr = int(starts.get('<|start_header_id|>', -1))
    end_hdr = int(starts.get('<|end_header_id|>', -1))
    eot = int(getattr(tok, 'eot_id', starts.get('<|eot_id|>', -1)))
    eos_id = int(getattr(tok, 'eos_id', starts.get('<|end_of_text|>', -1)))

    tables = [[{}, {}, {}], [{}, {}, {}]]
    doc_start = 0

    _deque = collections.deque
    _lut = _LOG1P_LUT
    _lut_max = _LOG1P_MAX
    _math_log1p = math.log1p

    def add(seqno, j):
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        min_j = doc_start if seqno == 0 else 0
        if j <= min_j:
            return
        entry = (seqno << 24) | j
        k1 = s[j - 1]
        q = t1.get(k1)
        if q is None:
            t1[k1] = entry
        elif type(q) is int:
            t1[k1] = _deque((q, entry), maxlen=T1_MAXLEN)
        else:
            q.append(entry)
        if j >= min_j + 2:
            p1 = s[j - 2]
            k2 = (p1 << 20) | k1
            q = t2.get(k2)
            if q is None:
                t2[k2] = entry
            elif type(q) is int:
                t2[k2] = _deque((q, entry), maxlen=T2_MAXLEN)
            else:
                q.append(entry)
            if j >= min_j + 3:
                k3 = (((s[j - 3] << 20) | p1) << 20) | k1
                q = t3.get(k3)
                if q is None:
                    t3[k3] = entry
                elif type(q) is int:
                    t3[k3] = _deque((q, entry), maxlen=T3_MAXLEN)
                else:
                    q.append(entry)

    def render(r_lo, r_hi):
        r_lo = max(r_lo, doc_start)
        if r_hi - r_lo > 16384:
            r_lo = r_hi - 16384
        if r_hi <= r_lo:
            return
        text = tok.decode(raw[r_lo:r_hi])
        stripped = GUTTER.sub('', text)
        grep_stripped = GREP_GUTTER.sub('', text)
        views = [text]
        if stripped != text:
            views.append(stripped)
        if grep_stripped != text and grep_stripped != stripped:
            views.append(grep_stripped)
        if DIFF_HUNK.search(text):
            diff_stripped = DIFF_LINE.sub('', grep_stripped)
            if diff_stripped != grep_stripped and diff_stripped not in views:
                views.append(diff_stripped)
        for s in views:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            no = len(streams)
            streams.append(src)
            closed.append(r_hi)
            for j in range(1, len(src)):
                add(no, j)

    in_call = False
    lo = 0
    last_field = 0
    tail = b''
    qpos, cands, feats = [], [], []
    span_start = None
    in_hdr = False
    hdr_bytes = b''
    user_start = None
    user_saw_resp = False

    for i, tid in enumerate(raw):
        if eos_id >= 0 and tid == eos_id:
            tables = [[{}, {}, {}], [{}, {}, {}]]
            streams = [raw]
            closed = [-1]
            in_call = False
            lo = i + 1
            last_field = 0
            span_start = None
            user_start = None
            user_saw_resp = False
            in_hdr = False
            hdr_bytes = b''
            tail = b''
            doc_start = i + 1
            continue
        if i > doc_start:
            add(0, i)
        if tid == start_hdr:
            in_hdr = True
            hdr_bytes = b''
        elif tid == end_hdr and in_hdr:
            in_hdr = False
            if hdr_bytes.strip() == b'user':
                user_start = i + 1
                user_saw_resp = False
            else:
                user_start = None
                user_saw_resp = False
        elif in_hdr and 0 <= tid < len(tok.pb):
            hdr_bytes += tok.pb[tid]
        elif eot >= 0 and tid == eot and user_start is not None:
            if not user_saw_resp:
                render(user_start, i)
            user_start = None
            user_saw_resp = False

        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_saw_resp = True
        if tid == endresp or tid == endthink:
            render(doc_start if span_start is None else span_start, i)
            span_start = None
        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b''
        if tid == endcall or (eot >= 0 and tid == eot):
            in_call = False
        if not in_call:
            continue
        if 0 <= tid < len(tok.pb):
            tail = (tail + tok.pb[tid])[-48:]
        for f, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f

        best = {}
        has_2 = i >= doc_start + 1
        has_3 = i >= doc_start + 2
        if has_2:
            r_m1 = raw[i - 1]
            qk2 = (r_m1 << 20) | tid
            if has_3:
                r_m2 = raw[i - 2]
                qk3 = (((r_m2 << 20) | r_m1) << 20) | tid
            else:
                r_m2 = -1
                qk3 = -1
        else:
            r_m1 = -1
            r_m2 = -1
            qk2 = -1
            qk3 = -1

        d1_max = min(120, i - doc_start + 1)
        for role, (t1, t2, t3) in enumerate(tables):
            # 1. Order >= 3 matches (T3_MAXLEN = 32)
            if has_3:
                q3 = t3.get(qk3)
                if q3 is not None:
                    it3 = (q3,) if type(q3) is int else reversed(q3)
                    for packed in it3:
                        no = packed >> 24
                        j = packed & 0xFFFFFF
                        s = streams[no]
                        min_j = doc_start if no == 0 else 0
                        limit = d1_max
                        d2 = j - min_j
                        if d2 < limit:
                            limit = d2
                        n = 3
                        while n < limit and s[j - 1 - n] == raw[i - n]:
                            n += 1
                        age = i - (closed[no] if no else j)
                        if age < 0:
                            age = 0
                        nxt = s[j]
                        ln_n = _lut[n] if n <= _lut_max else _math_log1p(n)
                        ln_age = _lut[age] if age <= _lut_max else _math_log1p(age)
                        score = ln_n - 0.025 * ln_age
                        entry = best.get(nxt)
                        if entry is None:
                            entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                            best[nxt] = entry
                        entry[2 + role] += 1
                        if score > entry[role][0]:
                            entry[role] = (score, n, age)

            # 2. Exact order == 2 matches (T2_MAXLEN = 24 <= T3_MAXLEN = 32 -> implied-overlap skip!)
            if has_2:
                q2 = t2.get(qk2)
                if q2 is not None:
                    ln_2 = _lut[2]
                    it2 = (q2,) if type(q2) is int else reversed(q2)
                    for packed in it2:
                        no = packed >> 24
                        j = packed & 0xFFFFFF
                        s = streams[no]
                        min_j = doc_start if no == 0 else 0
                        if has_3 and j >= min_j + 3 and s[j - 3] == r_m2:
                            continue
                        age = i - (closed[no] if no else j)
                        if age < 0:
                            age = 0
                        nxt = s[j]
                        ln_age = _lut[age] if age <= _lut_max else _math_log1p(age)
                        score = ln_2 - 0.025 * ln_age
                        entry = best.get(nxt)
                        if entry is None:
                            entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                            best[nxt] = entry
                        entry[2 + role] += 1
                        if score > entry[role][0]:
                            entry[role] = (score, 2, age)

            # 3. Exact order == 1 matches (T1_MAXLEN = 20 <= T2_MAXLEN = 24 -> implied-overlap skip!)
            q1 = t1.get(tid)
            if q1 is not None:
                ln_1 = _lut[1]
                it1 = (q1,) if type(q1) is int else reversed(q1)
                for packed in it1:
                    no = packed >> 24
                    j = packed & 0xFFFFFF
                    s = streams[no]
                    min_j = doc_start if no == 0 else 0
                    if has_2 and j >= min_j + 2 and s[j - 2] == r_m1:
                        continue
                    age = i - (closed[no] if no else j)
                    if age < 0:
                        age = 0
                    nxt = s[j]
                    ln_age = _lut[age] if age <= _lut_max else _math_log1p(age)
                    score = ln_1 - 0.025 * ln_age
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, 1, age)

        if not best:
            continue
        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        tot_rc = 0
        tot_ec = 0
        top1_len = 0
        top2_len = 0
        for v in best.values():
            tot_rc += v[2]
            tot_ec += v[3]
            bl = v[0][1] if v[0][1] >= v[1][1] else v[1][1]
            if bl >= top1_len:
                top2_len = top1_len
                top1_len = bl
            elif bl > top2_len:
                top2_len = bl
        inv_rc = 1.0 / max(1, tot_rc)
        inv_ec = 1.0 / max(1, tot_ec)
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        n_best = len(best)
        ln_nbest = (_lut[n_best] if n_best <= _lut_max else _math_log1p(n_best)) / 3.0
        d_lo = i - lo
        ln_lo = min(1.0, (_lut[d_lo] if 0 <= d_lo <= _lut_max else _math_log1p(max(0, d_lo))) / 6.0)
        lf1 = float(last_field == 1)
        lf2 = float(last_field == 2)
        lf3 = float(last_field == 3)
        lf4 = float(last_field == 4)
        lf5 = float(last_field == 5)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            r1, r2 = r[1], r[2]
            e1, e2 = e[1], e[2]
            bl = r1 if r1 >= e1 else e1
            other_l = top2_len if bl == top1_len else top1_len
            ii[k] = t
            ff[k] = [
                1.0,
                _lut[r1] if r1 <= _lut_max else _math_log1p(r1),
                _lut[e1] if e1 <= _lut_max else _math_log1p(e1),
                _lut[rc] if rc <= _lut_max else _math_log1p(rc),
                _lut[ec] if ec <= _lut_max else _math_log1p(ec),
                (_lut[r2] if r2 <= _lut_max else _math_log1p(r2)) / 10.0,
                (_lut[e2] if e2 <= _lut_max else _math_log1p(e2)) / 10.0,
                ln_nbest,
                ln_lo,
                lf1, lf2, lf3, lf4, lf5,
                rc * inv_rc,
                ec * inv_ec,
                (_lut[bl] if bl <= _lut_max else _math_log1p(bl)) - (_lut[other_l] if other_l <= _lut_max else _math_log1p(other_l)),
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
        return torch.where(valid & (rival >= 0), length - rival, 0.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        b = b + self.margin_weight * self.margin(f)
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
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


@torch.no_grad()
def apply_bonus(ids_list, tok, logits: torch.Tensor, net: Bonus):
    pos, cc, ff = candidates(ids_list, tok)
    if len(pos) == 0:
        return logits
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=dev, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=dev, dtype=torch.float32)
        rows = logits.index_select(0, z)
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
