"""Strictly prefix-causal Multi-Stream Gutter-Stripped Rendered Span Copy Bonus.

Extends completed-span rendered retrieval (sr-45/scaled-pointer-stack@336b80fc; Wolpert 1992;
Panthaplackel et al. 2020; Liu et al. 2024) to capture multi-token BPE merges across stripped
`cat -n` line boundaries in THREE rendered views of completed `<tool_response>` / `<think>` blocks:
  1. De-guttered raw stream (`GUTTER.sub('', text)`) -> matches heredoc / python raw blocks in `execute_bash`
  2. De-guttered 1st-order JSON (`json.dumps(s)[1:-1]`) -> matches `str_replace` / `create` JSON strings
  3. De-guttered 2nd-order JSON-in-bash (`json.dumps(z1)[1:-1]`) -> matches `python -c` / `sed` in `execute_bash`

Strictly stateless across windows and strictly prefix-only (`causal_max_diff == 0.0`):
  - Ordinary stream inserts `(0, i)` (`s[i-1] -> s[i]`) at query step `i` (never `i+1`).
  - Rendered streams are added only when `tid == </tool_response>` or `tid == </think>` closes at `i`.
"""

import collections
import json
import math
import re
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

K_CANDS = 12
N_FEATS = 15
_GUTTER_RE = re.compile(r"(?m)^[ \t]{0,8}[0-9]{1,7}\t")


def extract_render_candidates(ids, tok):
    """Return `(qpos [Q], cands [Q, K], feats [Q, K, N_FEATS])` using strictly prefix-closed spans."""
    raw = [int(x) for x in ids]
    n_tok = len(raw)
    if n_tok < 4:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, K_CANDS), dtype=np.int64),
            np.empty((0, K_CANDS, N_FEATS), dtype=np.float32),
        )

    sp = getattr(tok, "special_tokens", {})
    tr_en = sp.get("<tool_response>", -1)
    tr_ex = sp.get("</tool_response>", -1)
    th_en = sp.get("<think>", -1)
    th_ex = sp.get("</think>", -1)
    tc_en = sp.get("<tool_call>", -1)
    tc_ex = sp.get("</tool_call>", -1)
    eot_id = sp.get("<|eot_id|>", -1)
    eos_id = getattr(tok, "eos_id", -1)
    bos_id = getattr(tok, "bos_id", -1)

    streams = [raw]
    closed_at = [-1]
    stream_kind = [0]  # 0=raw, 1=deguttered/json1, 2=bash2
    # Role 0 = ordinary prefix, Role 1 = rendered deguttered/json1/bash2
    tables = [[{}, {}], [{}, {}]]

    def _reset_session():
        nonlocal streams, closed_at, stream_kind, tables
        streams = [raw]
        closed_at = [-1]
        stream_kind = [0]
        tables = [[{}, {}], [{}, {}]]

    def _add_pos(seqno: int, j: int, min_idx: int = 0):
        s = streams[seqno]
        if j <= min_idx:
            return
        role = 0 if seqno == 0 else 1
        t1, t3 = tables[role]
        key1 = s[j - 1]
        dq1 = t1.get(key1)
        if dq1 is None:
            dq1 = collections.deque(maxlen=6)
            t1[key1] = dq1
        dq1.append((seqno, j))
        if j - min_idx >= 3:
            key3 = (s[j - 3], s[j - 2], key1)
            dq3 = t3.get(key3)
            if dq3 is None:
                dq3 = collections.deque(maxlen=32)
                t3[key3] = dq3
            dq3.append((seqno, j))

    def _render_closed_span(lo: int, hi: int):
        if hi <= lo or (hi - lo) > 12288:
            return
        text = tok.decode(raw[lo:hi])
        if not text:
            return
        stripped = _GUTTER_RE.sub("", text)
        rendered_specs = []
        if stripped != text and stripped:
            rendered_specs.append((stripped, 1))
        for base_s in ([text, stripped] if (stripped != text and stripped) else [text]):
            z1 = json.dumps(base_s, ensure_ascii=False)[1:-1]
            if z1 != text and z1:
                rendered_specs.append((z1, 1))
                if len(base_s) <= 6144 and ("\n" in base_s or '"' in base_s or "\\" in base_s):
                    z2 = json.dumps(z1, ensure_ascii=False)[1:-1]
                    if z2 != z1 and z2:
                        rendered_specs.append((z2, 2))
        seen_str = set()
        for r_str, kind in rendered_specs:
            if r_str in seen_str:
                continue
            seen_str.add(r_str)
            src = tok.encode(r_str)
            if len(src) < 2:
                continue
            no = len(streams)
            streams.append(src)
            closed_at.append(hi)
            stream_kind.append(kind)
            for j in range(1, len(src)):
                _add_pos(no, j, 0)

    in_call = False
    call_lo = 0
    seg_lo = 0
    last_field = 0
    tail = b""
    span_start = None
    pb = tok.pb

    qpos, cands, feats = [], [], []
    for i, tid in enumerate(raw):
        if i > 0 and (raw[i - 1] == eos_id or tid == bos_id):
            _reset_session()
            seg_lo = i
            in_call = False
            span_start = None
            tail = b""
            last_field = 0

        if i > seg_lo:
            _add_pos(0, i, seg_lo)

        if tid == tr_en or tid == th_en:
            span_start = i + 1
        elif (tid == tr_ex or tid == th_ex) and span_start is not None:
            _render_closed_span(max(seg_lo, span_start), i)
            span_start = None

        if tid == tc_en:
            in_call = True
            call_lo = i
            last_field = 0
            tail = b""
        elif tid == tc_ex or tid == eot_id or tid == eos_id:
            in_call = False

        if not in_call:
            continue

        tail = (tail + pb[tid])[-48:]
        for f_idx, key_b in enumerate(
            (b'"old_str":', b'"new_str":', b'"path":', b'"command":', b'"file_text":'), 1
        ):
            if key_b in tail:
                last_field = f_idx

        best = {}
        cur_span = i - seg_lo
        for role, (t1, t3) in enumerate(tables):
            seen = set()
            q3 = t3.get((raw[i - 2], raw[i - 1], tid), ()) if cur_span >= 2 else ()
            q1 = t1.get(tid, ())
            for dq in (q3, q1):
                for no, j in reversed(dq):
                    if (no, j) in seen:
                        continue
                    seen.add((no, j))
                    s = streams[no]
                    s_min = seg_lo if no == 0 else 0
                    limit = min(128, cur_span + 1, j - s_min)
                    n_match = 1
                    while n_match < limit and s[j - 1 - n_match] == raw[i - n_match]:
                        n_match += 1
                    age = max(0, i - (closed_at[no] if no else j))
                    nxt = s[j]
                    sc = math.log1p(n_match) - 0.025 * math.log1p(age)
                    ent = best.get(nxt)
                    if ent is None:
                        ent = [(-9.0, 0, 0), (-9.0, 0, 0), 0, 0, 0]
                        best[nxt] = ent
                    ent[2 + role] += 1
                    if stream_kind[no] == 2:
                        ent[4] = 1
                    if sc > ent[role][0]:
                        ent[role] = (sc, n_match, age)

        if not best:
            continue

        ordered = sorted(
            best.keys(),
            key=lambda x: max(best[x][0][0], best[x][1][0]),
            reverse=True,
        )[:K_CANDS]
        row_ids = [0] * K_CANDS
        row_f = np.zeros((K_CANDS, N_FEATS), dtype=np.float32)
        n_distinct = math.log1p(len(best)) / 3.0
        call_rel = min(1.0, math.log1p(max(0, i - call_lo)) / 6.0)
        for k_i, cand_id in enumerate(ordered):
            r0, r1, rc0, rc1, has_b2 = best[cand_id]
            row_ids[k_i] = cand_id
            row_f[k_i] = (
                1.0,
                math.log1p(r0[1]),
                math.log1p(r1[1]),
                math.log1p(rc0),
                math.log1p(rc1),
                math.log1p(r0[2]) * 0.1,
                math.log1p(r1[2]) * 0.1,
                n_distinct,
                call_rel,
                float(has_b2),
                float(last_field == 1),
                float(last_field == 2),
                float(last_field == 3),
                float(last_field == 4),
                float(last_field == 5),
            )
        qpos.append(i)
        cands.append(row_ids)
        feats.append(row_f)

    if not qpos:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0, K_CANDS), dtype=np.int64),
            np.empty((0, K_CANDS, N_FEATS), dtype=np.float32),
        )
    return (
        np.asarray(qpos, dtype=np.int64),
        np.asarray(cands, dtype=np.int64).reshape(-1, K_CANDS),
        np.asarray(feats, dtype=np.float32).reshape(-1, K_CANDS, N_FEATS),
    )


class RenderedSpanBonus(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_FEATS + 2, 36),
            nn.SiLU(),
            nn.Linear(36, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.2)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        b = self.net(feats).squeeze(-1) + 1.45 * torch.maximum(feats[:, :, 1], feats[:, :, 2])
        return b.clamp(-20.0, 12.0).masked_fill(feats[:, :, 0] == 0.0, -80.0)


def enrich_render_features(logits_rows: torch.Tensor, cands: torch.Tensor, feats: torch.Tensor):
    lse = torch.logsumexp(logits_rows, dim=-1, keepdim=True)
    lp = logits_rows.gather(1, cands) - lse
    peak_gap = ((logits_rows.amax(dim=-1, keepdim=True) - lse) * (1.0 / 3.0))[:, None, :].expand(
        -1, K_CANDS, -1
    )
    ff = torch.cat((feats, (lp.clamp(min=-24.0) * (1.0 / 6.0))[:, :, None], peak_gap), dim=2)
    return ff, lse, lp


def apply_render_bonus_1d(ids_cpu_or_list, tok, logits_1d: torch.Tensor, bonus_net: RenderedSpanBonus) -> None:
    if bonus_net is None:
        return
    pos_np, cc_np, ff_np = extract_render_candidates(ids_cpu_or_list, tok)
    if len(pos_np) == 0:
        return
    dev = logits_1d.device
    for s in range(0, len(pos_np), 512):
        sl = slice(s, s + 512)
        z = torch.as_tensor(pos_np[sl], dtype=torch.long, device=dev)
        c = torch.as_tensor(cc_np[sl], dtype=torch.long, device=dev)
        f = torch.as_tensor(ff_np[sl], dtype=torch.float32, device=dev)
        rows = logits_1d.index_select(0, z).float()
        f_en, lse, lp = enrich_render_features(rows, c, f)
        b = bonus_net(f_en)
        good = f[:, :, 0] != 0.0
        r_ix, k_ix = torch.where(good)
        if r_ix.numel() > 0:
            # Aggregate multiple matches if needed; `c` per row has unique candidate IDs by construction!
            upd = lse[r_ix, 0] + torch.logaddexp(lp[r_ix, k_ix], b[r_ix, k_ix])
            logits_1d[z[r_ix], c[r_ix, k_ix]] = upd.to(logits_1d.dtype)


def apply_bonus_rows(logits_rows: torch.Tensor, cands: torch.Tensor, feats_en: torch.Tensor, lse: torch.Tensor, lp: torch.Tensor, bonus_net: RenderedSpanBonus) -> torch.Tensor:
    """Differentiable row-level log-prob update for fitting `RenderedSpanBonus` on cached pointer logits."""
    out = logits_rows - lse  # normalized log-probs [N, V]
    b = bonus_net(feats_en)  # [N, K]
    good = feats_en[:, :, 0] != 0.0
    # New unnormalized log-mass at each unique candidate k: logaddexp(lp, b) vs original lp
    new_lp = torch.where(good, torch.logaddexp(lp, b), lp)
    # Exact partition function update: 1 + sum_k (exp(new_lp_k) - exp(lp_k))
    # Work in log space via logaddexp over base mass (0.0) and added bonus mass!
    added_log_mass = torch.where(good, b, torch.full_like(b, float("-inf")))
    log_Z = torch.logaddexp(
        torch.zeros((logits_rows.shape[0], 1), dtype=torch.float32, device=logits_rows.device),
        torch.logsumexp(added_log_mass, dim=-1, keepdim=True),
    )
    out = out.scatter(1, cands, torch.where(good, new_lp, out.gather(1, cands)))
    return out - log_Z
