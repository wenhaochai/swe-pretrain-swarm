"""UnixRenderCopy-V4: `<eos>`-Safe Prefix-Only Retrieval over Raw History & Gutter-Stripped JSON-Rendered Spans.

Combines verified empirical gains across `/data/train` 32K windows:
  1. `cat -n` / `nl` (`GUTTER_TAB`) + `grep -n` (`GREP_LINE`) gutter stripping (excluding `^[+-]` diff
     stripping per negative control `#c15f19f`).
  2. Closed non-response `<user>` prompt rendering (`user_saw_resp` guard avoiding duplicate `<tool_response>`
     rendering) + `16384`-token span cap + `<|eot_id|>` `in_call = False` reset.
  3. Wider `(t1, t2, t3) = (14, 24, 56)` history bounds + `K = 16` shortlist (`#6d0ee12`, `#c15f19f`).
  4. Packed-int `(no << 20) | j` entries, packed-int 2/3-gram keys, 256-entry `log1p` LUT, and deferred
     singleton promotion on `t2`/`t3` (`1.42x` faster extraction, `-45%` RAM, `0.0` causality/`<eos>` drift).
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 16, 14
MAX_RENDER_SPAN = 16384
_J_MASK = (1 << 20) - 1

GUTTER_TAB = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_LINE = re.compile(r"(?m)^(?:[^\n:\x00]{1,160}:)?[0-9]{1,7}:")

_LOG1P_LUT = [math.log1p(i) for i in range(256)]


def _fast_log1p(x: int) -> float:
    return _LOG1P_LUT[x] if 0 <= x < 256 else math.log1p(x)


def _rendered_variants(text: str) -> list:
    out = [text]
    seen = {text}
    s_tab = GUTTER_TAB.sub("", text)
    if s_tab not in seen:
        seen.add(s_tab)
        out.append(s_tab)
    if ":" in text:
        s_grep = GREP_LINE.sub("", s_tab)
        if s_grep not in seen:
            seen.add(s_grep)
            out.append(s_grep)
    return out


def _iter_rev_bucket(entry):
    if entry is None:
        return ()
    if isinstance(entry, int):
        return (entry,)
    return reversed(entry)


def candidates(ids, tok, eos_id: int = -1):
    """Return query positions, candidate ids `(Q, K)`, and match features `(Q, K, NF)`.
    Stateless & strictly prefix-causal with `<eos>` segment resets.
    """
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

    def add(seqno: int, j: int):
        s = streams[seqno]
        t1, t2, t3 = tables[1 if seqno else 0]
        packed = (seqno << 20) | j
        k1 = s[j - 1]
        q1 = t1.get(k1)
        if q1 is None:
            q1 = t1[k1] = collections.deque(maxlen=14)
        q1.append(packed)

        min_j2 = (seg_start + 2) if seqno == 0 else 2
        if j >= min_j2:
            k2 = (s[j - 2] << 18) | k1
            q2 = t2.get(k2)
            if q2 is None:
                t2[k2] = packed
            elif isinstance(q2, int):
                dq2 = collections.deque(maxlen=24)
                dq2.append(q2)
                dq2.append(packed)
                t2[k2] = dq2
            else:
                q2.append(packed)

        min_j3 = (seg_start + 3) if seqno == 0 else 3
        if j >= min_j3:
            k3 = (s[j - 3] << 36) | (s[j - 2] << 18) | k1
            q3 = t3.get(k3)
            if q3 is None:
                t3[k3] = packed
            elif isinstance(q3, int):
                dq3 = collections.deque(maxlen=56)
                dq3.append(q3)
                dq3.append(packed)
                t3[k3] = dq3
            else:
                q3.append(packed)

    def render(lo_idx: int, hi_idx: int):
        if hi_idx <= lo_idx:
            return
        if hi_idx - lo_idx > MAX_RENDER_SPAN:
            lo_idx = hi_idx - MAX_RENDER_SPAN
        text = tok.decode(raw[lo_idx:hi_idx])
        for s_var in _rendered_variants(text):
            z = json.dumps(s_var, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) > _J_MASK:
                src = src[-_J_MASK:]
            no = len(streams)
            streams.append(src)
            closed.append(hi_idx)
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
            add(0, i)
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
        k2_q = ((raw[i - 1] << 18) | tid) if (i - seg_start) >= 1 else -1
        k3_q = ((raw[i - 2] << 36) | (raw[i - 1] << 18) | tid) if (i - seg_start) >= 2 else -1
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            buckets = (
                _iter_rev_bucket(t3.get(k3_q)) if k3_q >= 0 else (),
                _iter_rev_bucket(t2.get(k2_q)) if k2_q >= 0 else (),
                _iter_rev_bucket(t1.get(tid)),
            )
            for b_it in buckets:
                for packed in b_it:
                    if packed in seen:
                        continue
                    seen.add(packed)
                    no = packed >> 20
                    j = packed & _J_MASK
                    s = streams[no]
                    n = 1
                    j_avail = (j - seg_start) if no == 0 else j
                    limit = min(120, i - seg_start + 1, j_avail)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no else j))
                    nxt = s[j]
                    score = _fast_log1p(n) - 0.025 * _fast_log1p(age)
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
        lp_nbest = _fast_log1p(len(best)) / 3.0
        lp_ilo = min(1.0, _fast_log1p(i - lo) / 6.0)
        f1 = float(last_field == 1)
        f2 = float(last_field == 2)
        f3 = float(last_field == 3)
        f4 = float(last_field == 4)
        f5 = float(last_field == 5)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
            ff[k] = (
                1.0, _fast_log1p(r[1]), _fast_log1p(e[1]), _fast_log1p(rc), _fast_log1p(ec),
                _fast_log1p(r[2]) / 10.0, _fast_log1p(e[2]) / 10.0, lp_nbest,
                lp_ilo, f1, f2, f3, f4, f5,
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
    n_k = int(c.shape[1])
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            ((logits.max(1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, n_k, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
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
