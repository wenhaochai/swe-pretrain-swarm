"""Dataset-Agnostic, <eos>-Safe, Strictly Causal Rendered-Source Copy Engine (`sr-44/exp04`).

Complements token-level `SessionPointer` and active-cursor `CopyGateMLP` by rendering completed
`<tool_response>...</tool_response>` and `<think>...</think>` prefix spans through:
  1. Generic line-number gutter stripping (`^ {0,8}[0-9]{1,7}[\t|] ?`),
  2. Standard RFC-8259 JSON string escaping (`json.dumps(s, ensure_ascii=False)[1:-1]`),
  3. Exact re-tokenization with the run's own `CopyTikTok` tokenizer (`tok.encode(z)`),

so that BPE boundary shifts between raw/guttered tool outputs and JSON-escaped `<tool_call>`
strings produce EXACT next-token BPE continuation matches!

Strict guarantees:
  - 100% strictly causal (only renders spans AFTER closing tag; never inspects token `i+1`).
  - 100% `<eos>`/`<bos>` safe (resets all prefix streams and hash tables at doc boundaries).
  - 100% stateless across `M.logits()` calls.
  - 100% dataset-agnostic (ZERO hardcoded tool names, field names, or repo names).
"""
import collections
import json
import math
import re
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

K_RC = 12
NF_RC = 14
_GUTTER_RE = re.compile(r"(?m)^ {0,8}[0-9]{1,7}(?:\t|\| ?|:)")
_DIFF_GUTTER_RE = re.compile(r"(?m)^[+-](?![+-]{2})")


def extract_rendered_candidates(ids, tok, eos_id: int = -1, bos_id: int = -1):
    """Strictly causal, `<eos>`-safe extraction of raw + JSON-rendered prefix copy candidates.

    Operates ONLY at `<tool_call>` positions. Returns `(qpos [M], cands [M, K], feats [M, K, NF])`.
    """
    raw = [int(x) for x in ids]
    starts = tok.special_tokens
    response = starts.get("<tool_response>", -999)
    endresp = starts.get("</tool_response>", -999)
    think = starts.get("<think>", -999)
    endthink = starts.get("</think>", -999)
    call = starts.get("<tool_call>", -999)
    endcall = starts.get("</tool_call>", -999)
    eot = starts.get("<|eot_id|>", -999)
    start_hdr = starts.get("<|start_header_id|>", -999)
    end_hdr = starts.get("<|end_header_id|>", -999)
    pb = tok.pb

    streams: List[List[int]] = [raw]
    closed: List[int] = [-1]
    tables: List[Tuple[dict, dict, dict]] = [({}, {}, {}), ({}, {}, {})]

    def reset_doc(cur_i: int):
        nonlocal streams, closed, tables
        streams = [raw]
        closed = [-1]
        tables = [({}, {}, {}), ({}, {}, {})]
        # Track document start so raw stream matches never cross doc boundaries
        return cur_i + 1

    doc_lo = 0

    def add(seqno: int, j: int, min_j: int = 1):
        s = streams[seqno]
        if j < min_j:
            return
        t1, t2, t3 = tables[1 if seqno != 0 else 0]
        key = s[j - 1]
        q = t1.get(key)
        if q is None:
            q = t1[key] = collections.deque(maxlen=10)
        q.append((seqno, j))
        if j >= min_j + 1:
            key2 = (s[j - 2], key)
            q2 = t2.get(key2)
            if q2 is None:
                q2 = t2[key2] = collections.deque(maxlen=16)
            q2.append((seqno, j))
        if j >= min_j + 2:
            key3 = (s[j - 3], s[j - 2], key)
            q3 = t3.get(key3)
            if q3 is None:
                q3 = t3[key3] = collections.deque(maxlen=30)
            q3.append((seqno, j))

    def render(lo: int, hi: int):
        if hi <= lo:
            return
        text = tok.decode(raw[lo:hi])
        if not text:
            return
        stripped = _GUTTER_RE.sub("", text)
        diff_stripped = _DIFF_GUTTER_RE.sub("", stripped)
        variants = []
        for s in (text, stripped, diff_stripped):
            if s and s not in variants:
                variants.append(s)
        for s in variants:
            z = json.dumps(s, ensure_ascii=False)[1:-1]
            if z == text:
                continue
            src = tok.encode(z)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed.append(hi)
            for j in range(1, len(src)):
                add(no, j, 1)

    in_call = False
    call_lo = 0
    in_json_str = False
    bs_parity = False
    tail = b""
    span_start: Optional[int] = None
    hdr_start: Optional[int] = None
    user_span_start: Optional[int] = None

    qpos: List[int] = []
    cands: List[List[int]] = []
    feats: List[np.ndarray] = []

    for i, tid in enumerate(raw):
        if tid == eos_id or tid == bos_id:
            doc_lo = reset_doc(i)
            in_call = False
            in_json_str = False
            bs_parity = False
            tail = b""
            span_start = None
            hdr_start = None
            user_span_start = None
            continue

        if i > doc_lo:
            add(0, i, doc_lo + 1)

        if tid == start_hdr:
            hdr_start = i + 1
        elif tid == end_hdr and hdr_start is not None:
            role_txt = tok.decode(raw[hdr_start:i]).strip().lower()
            hdr_start = None
            if role_txt == "user":
                user_span_start = i + 1
            else:
                user_span_start = None
        elif tid == eot and user_span_start is not None:
            render(max(doc_lo, user_span_start), i)
            user_span_start = None

        if tid == response or tid == think:
            span_start = i + 1
        elif tid == endresp or tid == endthink:
            render(doc_lo if span_start is None else max(doc_lo, span_start), i)
            span_start = None

        if tid == call:
            in_call = True
            call_lo = i
            in_json_str = False
            bs_parity = False
            tail = b""
        elif tid == endcall or tid == eot:
            in_call = False
            in_json_str = False
            bs_parity = False

        if not in_call:
            continue

        tb = pb[tid] if 0 <= tid < len(pb) else b""
        if tb:
            for ch in tb:
                if bs_parity:
                    bs_parity = False
                elif ch == 92:  # '\\'
                    bs_parity = True
                elif ch == 34:  # '"'
                    in_json_str = not in_json_str
            tail = (tail + tb)[-48:]

        # Dataset-agnostic RFC-8259 structural context features (NO hardcoded field/tool names)
        f_in_str = 1.0 if in_json_str else 0.0
        f_has_esc = 1.0 if (b"\\n" in tail or b"\\t" in tail or b'\\"' in tail or b"\\\\" in tail) else 0.0
        f_after_colon = 1.0 if (b'":' in tail[-24:] or b": " in tail[-16:]) else 0.0
        f_tok_len = min(1.0, len(tb) / 12.0)
        f_bs_open = 1.0 if bs_parity else 0.0

        best = {}
        k2 = (raw[i - 1], tid) if (i - doc_lo) >= 1 else None
        k3 = (raw[i - 2], raw[i - 1], tid) if (i - doc_lo) >= 2 else None
        for role, (t1, t2, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get(k3, ()) if k3 is not None else ()
            q2 = t2.get(k2, ()) if k2 is not None else ()
            q1 = t1.get(tid, ())
            for q in (q3, q2, q1):
                for no, j in reversed(q):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    n = 1
                    min_src = doc_lo if no == 0 else 0
                    limit = min(120, (i - doc_lo) + 1, j - min_src)
                    while n < limit and s[j - 1 - n] == raw[i - n]:
                        n += 1
                    age = max(0, i - (closed[no] if no != 0 else j))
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

        ordered = sorted(best, key=lambda x: max(best[x][0][0], best[x][1][0]), reverse=True)[:K_RC]
        ii = [0] * K_RC
        ff = np.zeros((K_RC, NF_RC), dtype=np.float32)
        log_nbest = math.log1p(len(best)) / 3.0
        log_off = min(1.0, math.log1p(max(0, i - call_lo)) / 6.0)
        for k, t in enumerate(ordered):
            r, e, rc, ec = best[t]
            ii[k] = t
            ff[k] = (
                1.0,
                math.log1p(r[1]),
                math.log1p(e[1]),
                math.log1p(rc),
                math.log1p(ec),
                math.log1p(r[2]) / 10.0,
                math.log1p(e[2]) / 10.0,
                log_nbest,
                log_off,
                f_in_str,
                f_has_esc,
                f_after_colon,
                f_tok_len,
                f_bs_open,
            )
        qpos.append(i)
        cands.append(ii)
        feats.append(ff)

    if not qpos:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, K_RC), dtype=np.int64),
            np.empty((0, K_RC, NF_RC), dtype=np.float32),
        )
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K_RC),
        np.asarray(feats, dtype=np.float32).reshape(-1, K_RC, NF_RC),
    )


class RenderCopyBonus(nn.Module):
    """Tiny residual log-space bonus MLP (~600 params) conditioned on rendered-copy + LM features."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NF_RC + 2, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.5)
        self.rival_margin = nn.Parameter(torch.zeros(1))

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        own_len = torch.maximum(f[:, :, 1], f[:, :, 2])
        valid = f[:, :, 0] > 0.0
        n_valid = valid.sum(dim=1, keepdim=True)
        masked_len = own_len.masked_fill(~valid, -1e9)
        top2_v, top2_i = torch.topk(masked_len, k=2, dim=1)
        is_top1 = torch.arange(f.shape[1], device=f.device).unsqueeze(0) == top2_i[:, 0:1]
        rival_len = torch.where(is_top1, top2_v[:, 1:2], top2_v[:, 0:1])
        margin = torch.where((n_valid > 1) & valid, own_len - rival_len, torch.zeros_like(own_len))
        b = self.net(f).squeeze(-1) + 1.5 * own_len + self.rival_margin * margin
        return b.clamp(-20.0, 12.0).masked_fill(~valid, -80.0)


def enrich_render_features(logits_rows: torch.Tensor, c: torch.Tensor, f: torch.Tensor):
    lse = torch.logsumexp(logits_rows, dim=-1, keepdim=True)
    lp = logits_rows.gather(1, c) - lse
    peak = (logits_rows.max(dim=1, keepdim=True).values - lse) / 3.0
    ff = torch.cat(
        (
            f,
            (lp.clamp(min=-24.0) / 6.0).unsqueeze(-1),
            peak.unsqueeze(1).expand(-1, K_RC, -1),
        ),
        dim=2,
    )
    return ff, lse, lp


@torch.no_grad()
def apply_render_bonus_to_logits(
    ids_1d, tok, logits_2d: torch.Tensor, net: RenderCopyBonus, eos_id: int = -1, bos_id: int = -1
) -> torch.Tensor:
    pos, cc, ff = extract_rendered_candidates(ids_1d, tok, eos_id=eos_id, bos_id=bos_id)
    if len(pos) == 0:
        return logits_2d
    out = logits_2d.clone()
    dev = out.device
    for n in range(0, len(pos), 512):
        sl = slice(n, n + 512)
        z = torch.as_tensor(pos[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff[sl], dtype=torch.float32, device=dev)
        rows = out.index_select(0, z)
        fe, lse, lp = enrich_render_features(rows, c, f)
        b = net(fe)
        good = fe[:, :, 0] != 0.0
        r, k = torch.where(good)
        out[z[r], c[r, k]] = lse[r, 0] + torch.logaddexp(lp[r, k], b[r, k])
    return out


def fit_render_bonus_cv(
    rows_feats: np.ndarray,
    rows_cands: np.ndarray,
    rows_lse: np.ndarray,
    rows_lp: np.ndarray,
    rows_tgt: np.ndarray,
    rows_tgt_lp: np.ndarray,
    rows_doc_idx: np.ndarray,
    rows_bytes: np.ndarray,
    device: torch.device,
    seed: int = 0,
    steps: int = 240,
    lr: float = 4e-3,
    min_gain_bpb: float = 0.00015,
    min_win_rate: float = 0.55,
) -> Tuple[Optional[RenderCopyBonus], Dict]:
    """2-Fold doc-grouped CV fit & safety gate for `RenderCopyBonus`."""
    t0 = time.perf_counter()
    N = len(rows_tgt)
    if N < 64:
        return None, {"enabled": False, "reason": "too_few_rows", "n_rows": int(N)}

    uniq_docs = np.unique(rows_doc_idx)
    if len(uniq_docs) < 2:
        return None, {"enabled": False, "reason": "too_few_docs", "n_rows": int(N)}

    ln2 = math.log(2.0)

    def _row_loss(net, fe_t, c_t, lp_t, tgt_t, tgt_lp_t):
        b = net(fe_t)  # [M, K]
        good = fe_t[:, :, 0] != 0.0
        # Exact new partition function: log(1 + sum_{k:good} exp(b_k))
        # Wait: exact scatter update replaces p(c_k) -> p(c_k) + exp(b_k) (in normalized prob space where Z_old = 1)
        # So Z_new = 1 + sum_{k:good} exp(b_k), and p_new(t) = (exp(tgt_lp) + sum_{k:c_k==t, good} exp(b_k)) / Z_new!
        b_valid = b.masked_fill(~good, -80.0)
        z_add = torch.exp(b_valid).sum(dim=1)  # [M]
        log_z_new = torch.log1p(z_add.clamp(min=0.0))
        match = (c_t == tgt_t[:, None]) & good
        b_match = b.masked_fill(~match, -80.0)
        # log(exp(tgt_lp) + sum exp(b_match))
        num_log = torch.logaddexp(tgt_lp_t, torch.logsumexp(b_match, dim=1))
        return -(num_log - log_z_new)

    def _train_one(tr_mask):
        with torch.enable_grad():
            torch.manual_seed(seed)
            net = RenderCopyBonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-2)
            fe_t = torch.from_numpy(rows_feats[tr_mask]).to(device=device, dtype=torch.float32)
            c_t = torch.from_numpy(rows_cands[tr_mask]).to(device=device, dtype=torch.long)
            lp_t = torch.from_numpy(rows_lp[tr_mask]).to(device=device, dtype=torch.float32)
            tgt_t = torch.from_numpy(rows_tgt[tr_mask]).to(device=device, dtype=torch.long)
            tlp_t = torch.from_numpy(rows_tgt_lp[tr_mask]).to(device=device, dtype=torch.float32)
            M = len(tgt_t)
            bs = min(M, 2048)
            for st in range(steps):
                if M > bs:
                    idx = torch.randint(0, M, (bs,), device=device)
                    loss = _row_loss(net, fe_t[idx], c_t[idx], lp_t[idx], tgt_t[idx], tlp_t[idx]).mean()
                else:
                    loss = _row_loss(net, fe_t, c_t, lp_t, tgt_t, tlp_t).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            return net.eval()

    # 2-fold CV grouped by document
    fold0_docs = set(uniq_docs[0::2].tolist())
    is_f0 = np.isin(rows_doc_idx, list(fold0_docs))
    cv_nll = np.zeros(N, dtype=np.float64)
    base_nll = -rows_tgt_lp.astype(np.float64)
    for val_mask in (is_f0, ~is_f0):
        tr_mask = ~val_mask
        if tr_mask.sum() < 16 or val_mask.sum() < 1:
            continue
        net_f = _train_one(tr_mask)
        with torch.no_grad():
            fe_v = torch.from_numpy(rows_feats[val_mask]).to(device=device, dtype=torch.float32)
            c_v = torch.from_numpy(rows_cands[val_mask]).to(device=device, dtype=torch.long)
            lp_v = torch.from_numpy(rows_lp[val_mask]).to(device=device, dtype=torch.float32)
            tgt_v = torch.from_numpy(rows_tgt[val_mask]).to(device=device, dtype=torch.long)
            tlp_v = torch.from_numpy(rows_tgt_lp[val_mask]).to(device=device, dtype=torch.float32)
            cv_nll[val_mask] = _row_loss(net_f, fe_v, c_v, lp_v, tgt_v, tlp_v).double().cpu().numpy()

    tot_bytes = float(max(1.0, rows_bytes.sum()))
    base_bpb = float(base_nll.sum() / (tot_bytes * ln2))
    cv_bpb = float(cv_nll.sum() / (tot_bytes * ln2))
    cv_gain = base_bpb - cv_bpb

    wins = 0
    for d in uniq_docs:
        dm = rows_doc_idx == d
        if cv_nll[dm].sum() < base_nll[dm].sum():
            wins += 1
    win_rate = float(wins) / float(max(1, len(uniq_docs)))

    enabled = (cv_gain >= min_gain_bpb) and (win_rate >= min_win_rate)
    final_net = _train_one(np.ones(N, dtype=np.bool_)) if enabled else None
    info = {
        "enabled": bool(enabled),
        "base_bpb": round(base_bpb, 6),
        "cv_bpb": round(cv_bpb, 6),
        "cv_gain_bpb": round(cv_gain, 6),
        "win_rate": round(win_rate, 3),
        "n_rows": int(N),
        "n_docs": int(len(uniq_docs)),
        "fit_s": round(time.perf_counter() - t0, 2),
    }
    return final_net, info
