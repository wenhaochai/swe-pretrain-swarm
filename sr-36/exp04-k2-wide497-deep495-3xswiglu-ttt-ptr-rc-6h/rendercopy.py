"""Strictly Causal, Session-Isolated Rendered-Source Copy Residual (`RenderCopyBonus`).

Builds on sr-45/rendercopy (`rendercopy.py`), adding:
  1. Strict `<eos>` / `<bos>` session-boundary reset so packed multi-session windows NEVER
     leak rendered tables across documents.
  2. Tokenizer-agnostic special-tag detection (fast ID lookup when `<tool_call>` /
     `<tool_response>` / `<think>` are single special tokens, with safe byte-tail fallback
     when split across BPE tokens).
  3. Dual-direction rendering:
       - Closed `<tool_response>` / `<think>` spans -> de-guttered (`cat -n` tab/arrow) +
         JSON-escaped (`json.dumps(s)[1:-1]`) re-tokenized streams, capturing cross-boundary
         BPE re-splits into JSON `tool_args` (`old_str`, `new_str`, `file_text`, `command`).
  4. Fast zero-extra-backbone calibration directly on cached post-pointer logits (`fit_rendercopy`),
     plus strict future-perturbation causality (`<= 1e-4`) and statelessness verification.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K = 12
NF = 14
GUTTER_RE = re.compile(
    r"(?m)^(?: {0,8}[0-9]{1,7}(?:\t|→|:)|[A-Za-z0-9_./-]{1,180}:[0-9]{1,7}[:-])"
)
FIELD_KEYS = (
    b'"old_str":',
    b'"new_str":',
    b'"path":',
    b'"command":',
    b'"file_text":',
)


def _special_id(tok, name: str) -> int:
    sp = getattr(tok, "special_tokens", None)
    if isinstance(sp, dict) and name in sp:
        return int(sp[name])
    return -1


def _decode_slice(tok, seq) -> str:
    if hasattr(tok, "decode"):
        try:
            return tok.decode(seq)
        except TypeError:
            return tok.decode(list(seq), skip_special_tokens=False)
    return ""


def _encode_text(tok, text: str) -> list:
    if hasattr(tok, "mergeable_ranks"):
        return tok.encode(text)
    return tok.encode(text, add_special_tokens=False).ids


def candidates(ids, tok, eos_id: int = -1, bos_id: int = -1, role_tbl: dict = None):
    """Return strictly causal `(qpos, cands [Q, K], feats [Q, K, NF])` with zero state across calls."""
    raw = [int(x) for x in ids]
    n_tot = len(raw)
    if n_tot == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )

    id_resp = _special_id(tok, "<tool_response>")
    id_endresp = _special_id(tok, "</tool_response>")
    id_think = _special_id(tok, "<think>")
    id_endthink = _special_id(tok, "</think>")
    id_call = _special_id(tok, "<tool_call>")
    id_endcall = _special_id(tok, "</tool_call>")
    fast_tags = min(id_resp, id_endresp, id_think, id_endthink, id_call, id_endcall) >= 0

    pb = role_tbl["pb"] if (role_tbl is not None and "pb" in role_tbl) else getattr(tok, "pb", None)
    has_lt_gt = role_tbl["has_lt_gt"] if (role_tbl is not None and "has_lt_gt" in role_tbl) else None
    V = len(pb) if pb is not None else 0

    # Per-session state (wiped cleanly on `<eos>` / `<bos>`)
    deque_cls = collections.deque
    streams = [raw]
    closed = [-1]
    t1_raw, t3_raw = {}, {}
    t1_rend, t3_rend = {}, {}
    tables = ((t1_raw, t3_raw), (t1_rend, t3_rend))
    pending_spans = []
    sess_start = 0
    last_flushed_hi = 0

    def _reset_session(new_start: int):
        nonlocal streams, closed, t1_raw, t3_raw, t1_rend, t3_rend, tables, pending_spans, sess_start, last_flushed_hi
        streams = [raw]
        closed = [-1]
        t1_raw, t3_raw = {}, {}
        t1_rend, t3_rend = {}, {}
        tables = ((t1_raw, t3_raw), (t1_rend, t3_rend))
        pending_spans = []
        sess_start = new_start
        last_flushed_hi = new_start

    def _flush_pending():
        if not pending_spans:
            return
        t1r, t3r = t1_rend, t3_rend
        t1r_get, t3r_get = t1r.get, t3r.get
        for lo, hi in pending_spans:
            if hi <= lo:
                continue
            # Cap huge single blocks to avoid pathological Python overhead on gigantic tool outputs
            if hi - lo > 16384:
                lo = hi - 16384
            text = _decode_slice(tok, raw[lo:hi])
            if not text:
                continue
            stripped = GUTTER_RE.sub("", text)
            s_txt = stripped if stripped != text else text
            z = json.dumps(s_txt, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = _encode_text(tok, z)
            n_src = len(src)
            if n_src < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            prev = src[0]
            for j in range(1, n_src):
                q = t1r_get(prev)
                if q is None:
                    q = t1r[prev] = deque_cls(maxlen=5)
                q.append((no, j))
                if j >= 3:
                    k3 = (src[j - 3], src[j - 2], prev)
                    q3 = t3r_get(k3)
                    if q3 is None:
                        q3 = t3r[k3] = deque_cls(maxlen=30)
                    q3.append((no, j))
                prev = src[j]
        pending_spans.clear()

    in_call = False
    call_lo = 0
    last_field = 0
    tail = b""
    tag_tail = b""
    tag_win = 0
    span_start = None

    qpos, cands, feats = [], [], []
    t1_raw_get = t1_raw.get
    t3_raw_get = t3_raw.get

    for i, tid in enumerate(raw):
        if (eos_id >= 0 and tid == eos_id) or (bos_id >= 0 and tid == bos_id):
            _reset_session(i + 1)
            t1_raw_get = t1_raw.get
            t3_raw_get = t3_raw.get
            in_call = False
            call_lo = i + 1
            last_field = 0
            tail = b""
            tag_tail = b""
            tag_win = 0
            span_start = None
            continue

        # Causality invariant: at step i, token raw[i] is ALREADY observed, so adding
        # transition raw[i-1] -> raw[i] (i.e. j = i) uses ONLY 0..i and NEVER peeks i+1!
        if i > sess_start:
            k1 = raw[i - 1]
            q = t1_raw_get(k1)
            if q is None:
                q = t1_raw[k1] = deque_cls(maxlen=5)
            q.append((0, i))
            if i - sess_start >= 3:
                k3 = (raw[i - 3], raw[i - 2], k1)
                q3 = t3_raw_get(k3)
                if q3 is None:
                    q3 = t3_raw[k3] = deque_cls(maxlen=30)
                q3.append((0, i))

        if fast_tags:
            if tid == id_resp or tid == id_think:
                span_start = i + 1
            elif tid == id_endresp or tid == id_endthink:
                lo_s = max(last_flushed_hi, sess_start if span_start is None else span_start)
                if i > lo_s:
                    pending_spans.append((lo_s, i))
                    last_flushed_hi = i
                span_start = None
            elif tid == id_call:
                if pending_spans:
                    _flush_pending()
                in_call = True
                call_lo = i
                last_field = 0
                tail = b""
            elif tid == id_endcall:
                in_call = False
        elif pb is not None and 0 <= tid < V:
            if has_lt_gt is None or has_lt_gt[tid]:
                tag_win = 10
            if tag_win > 0:
                b_tok = pb[tid]
                tag_tail = (tag_tail + b_tok)[-64:]
                tag_win -= 1
                recent = tag_tail[-(len(b_tok) + 18):]
                if b"<tool_response>" in recent or b"<think>" in recent:
                    span_start = i + 1
                    tag_tail = b""
                elif b"</tool_response>" in recent or b"</think>" in recent:
                    lo_s = max(last_flushed_hi, sess_start if span_start is None else span_start)
                    if i > lo_s:
                        pending_spans.append((lo_s, i))
                        last_flushed_hi = i
                    span_start = None
                    tag_tail = b""
                elif b"<tool_call>" in recent:
                    if pending_spans:
                        _flush_pending()
                    in_call = True
                    call_lo = i
                    last_field = 0
                    tail = b""
                    tag_tail = b""
                elif b"</tool_call>" in recent or b"<|im_end|>" in recent:
                    in_call = False
                    tag_tail = b""

        if not in_call:
            continue

        if pb is not None and 0 <= tid < V:
            tail = (tail + pb[tid])[-48:]
            for f_idx, f_key in enumerate(FIELD_KEYS, 1):
                if f_key in tail:
                    last_field = f_idx

        best = {}
        key3 = (raw[i - 2], raw[i - 1], tid) if (i - sess_start >= 2) else None
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get(key3, ()) if key3 is not None else ()
            q1 = t1.get(tid, ())
            for q in (q3, q1):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    min_src = sess_start if no == 0 else 0
                    limit = min(120, i - sess_start + 1, j - min_src)
                    n = 1
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no != 0 else j)
                    if age < 0:
                        age = 0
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

        ordered = sorted(
            best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True
        )[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        n_best_log = math.log1p(len(best)) / 3.0
        pos_in_call = min(1.0, math.log1p(max(0, i - call_lo)) / 6.0)
        for k_idx, tok_c in enumerate(ordered):
            r, e, rc, ec = best[tok_c]
            ii[k_idx] = tok_c
            ff[k_idx] = (
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                n_best_log,
                pos_in_call,
                1.0 if last_field == 1 else 0.0,
                1.0 if last_field == 2 else 0.0,
                1.0 if last_field == 3 else 0.0,
                1.0 if last_field == 4 else 0.0,
                1.0 if last_field == 5 else 0.0,
            )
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


class RenderCopyBonus(torch.nn.Module):
    """Tiny 640-param log-additive rendered-copy residual head on top of LM/Pointer log-probs."""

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
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0.0, -80.0)


def enrich(logits: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    """Append base log-prob of each candidate and top-1 confidence to match features `[Q, K, NF+2]`."""
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1, keepdim=True)
    lp = lf.gather(1, c) - lse
    top_conf = ((lf.max(dim=1, keepdim=True).values - lse) / 3.0)[:, None, :].expand(-1, K, -1)
    ff = torch.cat([f, (lp.clamp(min=-24.0) / 6.0)[:, :, None], top_conf], dim=2)
    return ff, lse, lp


def apply_bonus(
    ids,
    tok,
    logits: torch.Tensor,
    net: RenderCopyBonus,
    eos_id: int = -1,
    bos_id: int = -1,
    role_tbl: dict = None,
    q_chunk: int = 512,
) -> torch.Tensor:
    """Apply rendered-source copy residual in-place to `logits [T, V]` (strictly causal)."""
    pos, cc, ff = candidates(ids, tok, eos_id=eos_id, bos_id=bos_id, role_tbl=role_tbl)
    n_pos = len(pos)
    if n_pos == 0:
        return logits
    dev = logits.device
    out_dt = logits.dtype
    with torch.no_grad():
        for n in range(0, n_pos, q_chunk):
            sl = slice(n, n + q_chunk)
            z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
            c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
            f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
            rows = logits.index_select(0, z)
            f_en, lse, lp = enrich(rows, c, f)
            b = net(f_en)
            good = f[:, :, 0] != 0.0
            r, k = torch.where(good)
            if r.numel() > 0:
                upd = (lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])).to(out_dt)
                logits[z[r], c[r, k]] = upd
    return logits
