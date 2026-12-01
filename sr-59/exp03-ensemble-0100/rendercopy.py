"""Prefix-only causal RenderCopyV2 retrieval over raw history and JSON-escaped / gutter-stripped
(`cat -n`, `grep -n`, unified-diff `+`/`-`) completed `<tool_response>` and `<think>` spans with
strict `<eos>` segment isolation (builds on sr-45/scaled-pointer-stack@336b80fc & sr-42 #6412f25).
Strictly causal (`causal_max_diff == 0.0`) and stateless across windows.
"""
import collections
import json
import math
import re

import numpy as np
import torch

K, NF = 12, 14
CAT_GUTTER = re.compile(r"(?m)^ {0,8}[0-9]{1,7}\t")
GREP_GUTTER = re.compile(r"(?m)^(?:[^\s:]{1,200}:)?[0-9]{1,7}[:\-]")
DIFF_GUTTER = re.compile(r"(?m)^[+\-](?![+\-]{2})")


def _tok_helpers(tok):
    """Caches special-token IDs and per-token byte table directly on `tok` (works with CopyTikTok & HF Tokenizer)."""
    cache = getattr(tok, "_rc_cache_v2", None)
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
        eos_id,
        pb,
        _enc,
        _dec,
    )
    try:
        tok._rc_cache_v2 = cache
    except Exception:
        pass
    return cache


def candidates(ids, tok):
    """Return query positions, top-K candidate token IDs, and match features.
    Strictly causal (`causal_max_diff == 0.0`), `<eos>`-isolated, and zero cross-window state.
    """
    raw = [int(x) for x in ids]
    streams = [raw]
    closed = [-1]
    response, endresp, think, endthink, call, endcall, eos_id, pb, enc_fn, dec_fn = _tok_helpers(tok)
    if call < 0:
        return (
            np.zeros((0,), dtype=np.int64),
            np.zeros((0, K), dtype=np.int64),
            np.zeros((0, K, NF), dtype=np.float32),
        )

    # Bound list lengths per key so runtime is O(T) regardless of window length.
    tables = [[{}, {}], [{}, {}]]
    seg_start = 0

    def add(seqno, j, min_j=0):
        s = streams[seqno]
        if j <= min_j:
            return
        t1, t3 = tables[int(seqno != 0)]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=5)
        q.append((seqno, j))
        if j >= min_j + 3:
            key3 = (s[j - 3], s[j - 2], key)
            q = t3.get(key3)
            if q is None:
                q = t3[key3] = collections.deque(maxlen=30)
            q.append((seqno, j))

    def render(lo, hi):
        if hi <= lo:
            return
        text = dec_fn(raw[lo:hi])
        variants = [text]
        cat_s = CAT_GUTTER.sub("", text)
        if cat_s != text:
            variants.append(cat_s)
        else:
            grep_s = GREP_GUTTER.sub("", text)
            if grep_s != text:
                variants.append(grep_s)
            diff_s = DIFF_GUTTER.sub("", text)
            if diff_s != text and diff_s not in variants:
                variants.append(diff_s)
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = enc_fn(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j, 0)

    in_call = False
    lo = 0
    last_field = 0
    tail = b""
    qpos, cands, feats = [], [], []
    span_start = None
    n_pb = len(pb)

    for i, tid in enumerate(raw):
        if eos_id >= 0 and tid == eos_id:
            tables = [[{}, {}], [{}, {}]]
            seg_start = i + 1
            span_start = None
            in_call = False
            last_field = 0
            tail = b""
            continue

        if i > seg_start:
            add(0, i, seg_start)  # continuation at i is known now; strictly causal (never touches i+1)
        if tid == response or tid == think:
            span_start = i + 1
        if tid == endresp or tid == endthink:
            render(seg_start if span_start is None else span_start, i)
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

        if 0 <= tid < n_pb:
            tail = (tail + pb[tid])[-48:]
        for f_idx, key in enumerate((b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1):
            if key in tail:
                last_field = f_idx

        best = {}
        rel_i = i - seg_start
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            for q in (t3.get((raw[i - 2], raw[i - 1], tid), ()) if rel_i >= 2 else (), t1.get(tid, ())):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    j_avail = (j - seg_start) if no == 0 else j
                    limit = min(120, rel_i + 1, j_avail)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = i - (closed[no] if no else j)
                    nxt = s[j]
                    score = math.log1p(n) - 0.025 * math.log1p(max(0, age))
                    entry = best.get(nxt)
                    if entry is None:
                        entry = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0]
                        best[nxt] = entry
                    entry[2 + role] += 1
                    if score > entry[role][0]:
                        entry[role] = (score, n, max(0, age))

        if not best:
            continue

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K]
        ii = [0] * K
        ff = np.zeros((K, NF), dtype=np.float32)
        n_best = len(best)
        log_nb = math.log1p(n_best) / 3.0
        log_pos_call = min(1.0, math.log1p(i - lo) / 6.0)
        for k, t_id in enumerate(ordered):
            r, e, rc, ec = best[t_id]
            ii[k] = t_id
            ff[k, 0] = 1.0
            ff[k, 1] = math.log1p(r[1])
            ff[k, 2] = math.log1p(e[1])
            ff[k, 3] = math.log1p(rc)
            ff[k, 4] = math.log1p(ec)
            ff[k, 5] = math.log1p(r[2]) / 10.0
            ff[k, 6] = math.log1p(e[2]) / 10.0
            ff[k, 7] = log_nb
            ff[k, 8] = log_pos_call
            if 1 <= last_field <= 5:
                ff[k, 8 + last_field] = 1.0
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

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        b = self.net(f).squeeze(-1) + 1.5 * torch.maximum(f[:, :, 1], f[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(f[:, :, 0] == 0.0, -80.0)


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
def apply_bonus(ids, tok, logits: torch.Tensor, net: Bonus) -> torch.Tensor:
    """Applies calibrated RenderCopyV2 bonus in-place to `[T, V]` float32 logits."""
    pos, cc, ff = candidates(ids, tok)
    if len(pos) == 0:
        return logits
    dev = logits.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], device=dev, dtype=torch.long)
        c = torch.as_tensor(cc[sl], device=dev, dtype=torch.long)
        f = torch.as_tensor(ff[sl], device=dev, dtype=torch.float32)
        rows = logits.index_select(0, z)
        f_enr, lse, lp = enrich(rows, c, f)
        b = net(f_enr)
        good = f[:, :, 0] != 0.0
        r, k = torch.where(good)
        logits[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return logits
