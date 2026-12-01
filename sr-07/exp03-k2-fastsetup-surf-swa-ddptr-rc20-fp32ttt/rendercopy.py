"""Prefix-only causal RenderCopyV3 retrieval (`t1_maxlen=20`, `+user`, hunk-gated diff strip, rival margin).

Strictly causal (`causal_max_diff == 0.0`), `<eos>`-isolated, and stateless across windows:
  - Renders completed `<tool_response>...</tool_response>`, `<think>...</think>`, and `user`
    (`<|start_header_id|>user<|end_header_id|>...<|eot_id|>`) spans strictly when their closing token arrives.
  - Strips `cat -n`, `grep -n`, and hunk-gated `@@ -` unified-diff prefixes (avoiding ungated `^[+-]` bullet corruption).
  - Indexes 1-gram (`maxlen=20`, #c05a6ee), 2-gram (`maxlen=12`), and 3-gram (`maxlen=30`) suffix matches up to
    length 120 using packed integer keys/entries and deferred `int -> deque` promotion (#c15f19f).
  - Applies a learned residual `logaddexp` bonus with explicit signed nearest-rival suffix margin (#87fe7bd).
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 17
T1_MAXLEN = 20
CAT_GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_GUTTER = re.compile(r"(?m)^(?: {0,8}[0-9]{1,7}\t|[^\n:\t]{1,200}:[0-9]{1,7}[:-])")
DIFF_HUNK = re.compile(r"(?m)^@@ -[0-9]")
DIFF_LINE = re.compile(r"(?m)^[+-](?![+-]{2})")
_LOG1P_LUT = tuple(math.log1p(i) for i in range(65537))
_LOG1P_MAX = len(_LOG1P_LUT) - 1


def _tok_helpers(tok):
    """Caches special-token IDs and per-token byte table directly on `tok` (works with CopyTikTok & HF Tokenizer)."""
    cache = getattr(tok, "_rc_cache_v3", None)
    if cache is not None:
        return cache

    def _tid(name: str) -> int:
        if hasattr(tok, "special_tokens") and isinstance(tok.special_tokens, dict) and name in tok.special_tokens:
            return int(tok.special_tokens[name])
        if hasattr(tok, "token_to_id"):
            v = tok.token_to_id(name)
            if v is not None:
                return int(v)
        return -1

    vocab_n = int(getattr(tok, "vocab_size", 0) or (tok.get_vocab_size() if hasattr(tok, "get_vocab_size") else 0))
    if hasattr(tok, "pb"):
        pb = tok.pb
    elif hasattr(tok, "id_to_bytes"):
        pb = [tok.id_to_bytes(i) for i in range(vocab_n)]
    else:
        pb = [tok.decode([i]).encode("utf-8", errors="replace") for i in range(vocab_n)]

    def _enc(s: str):
        if hasattr(tok, "encode"):
            r = tok.encode(s)
            return r.ids if hasattr(r, "ids") else list(r)
        return list(tok.tokenize(s))

    def _dec(ids):
        if hasattr(tok, "decode"):
            return tok.decode(ids)
        return tok.detokenize(ids)

    eos_id = int(getattr(tok, "eos_id", -1))
    if eos_id < 0:
        eos_id = _tid("<|end_of_text|>")

    cache = (
        _tid("<tool_response>"),
        _tid("</tool_response>"),
        _tid("<think>"),
        _tid("</think>"),
        _tid("<tool_call>"),
        _tid("</tool_call>"),
        _tid("<|start_header_id|>"),
        _tid("<|end_header_id|>"),
        _tid("<|eot_id|>"),
        eos_id,
        pb,
        _enc,
        _dec,
    )
    try:
        tok._rc_cache_v3 = cache
    except Exception:
        pass
    return cache


def candidates(ids, tok, eos_id: int = -1):
    """Return `(qpos [M], cands [M, K], feats [M, K, NF])`. Strictly causal, `<eos>`-isolated, stateless."""
    raw = [int(x) for x in (ids.tolist() if isinstance(ids, torch.Tensor) else ids)]
    (
        response, endresp, think, endthink, call, endcall,
        shdr, ehdr, eot, tok_eos_id, pb, enc_fn, dec_fn,
    ) = _tok_helpers(tok)
    if eos_id < 0:
        eos_id = tok_eos_id
    if call < 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )

    streams = [raw]
    closed = [-1]
    tables = [[{}, {}, {}], [{}, {}, {}]]
    _deque = collections.deque
    _lut = _LOG1P_LUT
    _lut_max = _LOG1P_MAX
    _math_log1p = math.log1p

    def add(seqno: int, j: int, min_lo: int = 0):
        if j <= min_lo:
            return
        s = streams[seqno]
        t1, t2, t3 = tables[int(seqno != 0)]
        entry = (seqno << 24) | j
        k1 = s[j - 1]
        q1 = t1.get(k1)
        if q1 is None:
            t1[k1] = entry
        elif type(q1) is int:
            t1[k1] = _deque((q1, entry), maxlen=T1_MAXLEN)
        else:
            q1.append(entry)
        if j - min_lo >= 2:
            p1 = s[j - 2]
            k2 = (p1 << 20) | k1
            q2 = t2.get(k2)
            if q2 is None:
                t2[k2] = entry
            elif type(q2) is int:
                t2[k2] = _deque((q2, entry), maxlen=12)
            else:
                q2.append(entry)
            if j - min_lo >= 3:
                k3 = (((s[j - 3] << 20) | p1) << 20) | k1
                q3 = t3.get(k3)
                if q3 is None:
                    t3[k3] = entry
                elif type(q3) is int:
                    t3[k3] = _deque((q3, entry), maxlen=30)
                else:
                    q3.append(entry)

    def render(lo_idx: int, hi_idx: int):
        if hi_idx <= lo_idx:
            return
        text = dec_fn(raw[lo_idx:hi_idx])
        if not text:
            return
        cat_s = CAT_GUTTER.sub("", text)
        grep_s = GREP_GUTTER.sub("", text)
        views = [text]
        if cat_s != text:
            views.append(cat_s)
        if grep_s != text and grep_s != cat_s:
            views.append(grep_s)
        if DIFF_HUNK.search(text):
            diff_s = DIFF_LINE.sub("", grep_s)
            if diff_s != grep_s and diff_s not in views:
                views.append(diff_s)
        for s in views:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = enc_fn(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi_idx)
            for j in range(1, len(src)):
                add(no, j, 0)

    seg_start = 0
    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    span_start = None
    hdr_buf = None
    user_span_start = None
    user_has_resp = False
    qpos, cands, feats = [], [], []
    n_pb = len(pb)

    for i, tid in enumerate(raw):
        if eos_id >= 0 and tid == eos_id:
            streams = [raw]
            closed = [-1]
            tables = [[{}, {}, {}], [{}, {}, {}]]
            seg_start = i + 1
            in_call = False
            lo = i + 1
            last_field = 0
            tail = b""
            span_start = None
            hdr_buf = None
            user_span_start = None
            user_has_resp = False
            continue

        if i > seg_start:
            add(0, i, seg_start)  # continuation at i is observed now; never touches i + 1

        if shdr >= 0 and tid == shdr:
            hdr_buf = bytearray()
            user_span_start = None
            user_has_resp = False
        elif hdr_buf is not None:
            if ehdr >= 0 and tid == ehdr:
                role_s = bytes(hdr_buf).strip()
                hdr_buf = None
                if role_s == b"user":
                    user_span_start = i + 1
                    user_has_resp = False
            elif 0 <= tid < n_pb and len(hdr_buf) < 32:
                hdr_buf.extend(pb[tid])

        if tid == response or tid == think:
            span_start = i + 1
            if tid == response:
                user_has_resp = True
        if tid == endresp or tid == endthink:
            render(seg_start if span_start is None else span_start, i)
            span_start = None
        if eot >= 0 and tid == eot:
            if user_span_start is not None and not user_has_resp:
                render(user_span_start, i)
            user_span_start = None
            user_has_resp = False
            hdr_buf = None

        if tid == call:
            in_call = True
            lo = i
            last_field = 0
            tail = b""
        if tid == endcall or (eot >= 0 and tid == eot):
            in_call = False
        if not in_call:
            continue

        if 0 <= tid < n_pb:
            tail = (tail + pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        rel_i = i - seg_start
        has_2 = rel_i >= 1
        has_3 = rel_i >= 2
        if has_2:
            r_m1 = raw[i - 1]
            qk2 = (r_m1 << 20) | tid
            qk3 = (((raw[i - 2] << 20) | r_m1) << 20) | tid if has_3 else -1
        else:
            qk2 = -1
            qk3 = -1

        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            for q in (
                t3.get(qk3) if has_3 else None,
                t2.get(qk2) if has_2 else None,
                t1.get(tid),
            ):
                if q is None:
                    continue
                it = (q,) if type(q) is int else reversed(q)
                for packed in it:
                    if packed in seen:
                        continue
                    seen.add(packed)
                    no = packed >> 24
                    j = packed & 0xFFFFFF
                    s = streams[no]
                    n = 1
                    min_j = seg_start if no == 0 else 0
                    limit = 120
                    d1 = rel_i + 1
                    if d1 < limit:
                        limit = d1
                    d2 = j - min_j
                    if d2 < limit:
                        limit = d2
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
        n_best = len(best)
        ln_nbest = (_lut[n_best] if n_best <= _lut_max else _math_log1p(n_best)) / 3.0
        d_lo = max(0, i - lo)
        ln_lo = min(1.0, (_lut[d_lo] if d_lo <= _lut_max else _math_log1p(d_lo)) / 6.0)
        lf1 = float(last_field == 1)
        lf2 = float(last_field == 2)
        lf3 = float(last_field == 3)
        lf4 = float(last_field == 4)
        lf5 = float(last_field == 5)

        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        for k, t_id in enumerate(ordered):
            r, e, rc, ec = best[t_id]
            r1, r2 = r[1], r[2]
            e1, e2 = e[1], e[2]
            bl = r1 if r1 >= e1 else e1
            ln_r1 = _lut[r1] if r1 <= _lut_max else _math_log1p(r1)
            ln_e1 = _lut[e1] if e1 <= _lut_max else _math_log1p(e1)
            if n_best >= 2:
                other_l = top2_len if bl == top1_len else top1_len
                ln_bl = ln_r1 if r1 >= e1 else ln_e1
                ln_oth = _lut[other_l] if other_l <= _lut_max else _math_log1p(other_l)
                riv_margin = ln_bl - ln_oth
            else:
                riv_margin = 0.0
            ii[k] = t_id
            ff[k] = [
                1.0,
                ln_r1,
                ln_e1,
                _lut[rc] if rc <= _lut_max else _math_log1p(rc),
                _lut[ec] if ec <= _lut_max else _math_log1p(ec),
                (_lut[r2] if r2 <= _lut_max else _math_log1p(r2)) / 10.0,
                (_lut[e2] if e2 <= _lut_max else _math_log1p(e2)) / 10.0,
                ln_nbest,
                ln_lo,
                lf1,
                lf2,
                lf3,
                lf4,
                lf5,
                rc * inv_rc,
                ec * inv_ec,
                riv_margin,
            ]
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.zeros((0,), dtype=np.int64),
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
        self.margin_weight = torch.nn.Parameter(torch.zeros(()))

    @staticmethod
    def margin(f: torch.Tensor) -> torch.Tensor:
        length = torch.maximum(f[:, :, 1], f[:, :, 2])
        valid = f[:, :, 0] != 0
        values, indices = length.masked_fill(~valid, -1.0).topk(2, dim=1)
        rival = values[:, :1].expand_as(length).scatter(1, indices[:, :1], values[:, 1:2])
        return torch.where(valid & (rival >= 0), length - rival, 0.0)

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        f_f = f.float()
        b = self.net(f_f).squeeze(-1) + 1.5 * torch.maximum(f_f[:, :, 1], f_f[:, :, 2])
        b = b + self.margin_weight * self.margin(f_f)
        return b.clamp(-20.0, 12.0).masked_fill(f_f[:, :, 0] == 0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    lp = logits.gather(1, c) - lse
    max_lp = (logits.max(1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        [
            f,
            (lp.clamp(min=-24.0) / 6.0)[:, :, None],
            max_lp[:, None, :].expand(-1, K, -1),
        ],
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus, eos_id: int = -1) -> torch.Tensor:
    """Applies causal RenderCopyV3 `logaddexp` bonus in-place on `logits` (`[T, V]`) and returns `logits`."""
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id)
    if len(pos) == 0:
        return logits
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = logits.index_select(0, z).float()
        f_en, lse, lp = enrich(rows, c, f)
        b = net(f_en)
        good = f[:, :, 0] != 0
        r, k = torch.where(good)
        if r.numel() > 0:
            logits[z[r], c[r, k]] = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(logits.dtype)
    return logits
