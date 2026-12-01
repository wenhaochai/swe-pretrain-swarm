"""Strictly Causal O(N log N) Multi-View Suffix + Transduced Copy Mixture.

Two-view causal copy index over a single scoring window:
  - View 0 (Raw): exact 64-bit doubling rolling-hash suffix matches at orders
    k in (1, 2, 3, 4, 6, 8, 12, 16), top-2 most recent occurrences (r in {0, 1}).
  - View 1 (Transduced): strictly causal extraction of completed <tool_response>,
    user, and <think> spans (including split-span recovery at window start),
    stripping optional cat -n line-number gutters and JSON-escaping into the
    model's exact CopyTikTok token space with causal availability timestamp
    avail = t_end, matched at orders k in (1..16), top-2 most recent sources.

Combined with neural logits via a compact (~650-param) probability-space
hybrid mixture gated by match order, recency, view/rank agreement, neural
agreement & predictive entropy, causal copy-hit streak, and causal role FSM.
All parameters are fitted strictly inside the timed run on unseen-repo
/data/train holdout sessions.
"""
from __future__ import annotations

import json
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ORDERS: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16)
TOP_R: int = 2
N_SLOTS: int = 2 * len(ORDERS) * TOP_R  # 32
N_FEATS: int = 18

# Strips cat -n / str_replace_editor line-number gutters: e.g. "   142\t"
GUTTER_RE = re.compile(r"(?:^|(?<=\n))[ ]{0,8}\d{1,7}\t")
# Strips grep -n / ripgrep file:line: prefixes and unified diff +/- line markers
GREP_RE = re.compile(r"(?:^|(?<=\n))[^\n\t:]{1,160}:\d{1,7}:")
DIFF_RE = re.compile(r"(?:^|(?<=\n))[+-](?![+-]{2})")


def _safe_tid(tok, name: str) -> int:
    if tok is None or not hasattr(tok, "token_to_id"):
        return -1
    tid = tok.token_to_id(name)
    return int(tid) if tid is not None else -1


def causal_role_ids(ids: np.ndarray, tok) -> np.ndarray:
    """Strictly causal O(T) role tagger depending ONLY on ids[:t+1] at each position t.

    Role codes:
      0 = tool_resp
      1 = sys
      2 = user
      3 = think
      4 = asst_reply (or default when chat tags absent)
      5 = tc_shell (inside <tool_call> before "arguments":)
      6 = tool_args (inside <tool_call> after "arguments":)
    """
    T = len(ids)
    out = np.full(T, 4, dtype=np.uint8)
    if T == 0 or tok is None:
        return out

    sh_id = _safe_tid(tok, "<|start_header_id|>")
    eh_id = _safe_tid(tok, "<|end_header_id|>")
    eot_id = _safe_tid(tok, "<|eot_id|>")
    tr_open = _safe_tid(tok, "<tool_response>")
    tr_close = _safe_tid(tok, "</tool_response>")
    th_open = _safe_tid(tok, "<think>")
    th_close = _safe_tid(tok, "</think>")
    tc_open = _safe_tid(tok, "<tool_call>")
    tc_close = _safe_tid(tok, "</tool_call>")

    if sh_id < 0 and tc_open < 0:
        return out

    pb = getattr(tok, "pb", None)
    has_pb = pb is not None
    has_id_to_b = hasattr(tok, "id_to_bytes")

    def _tok_b(t_id: int) -> bytes:
        if has_pb:
            return pb[t_id] if 0 <= t_id < len(pb) else b""
        if has_id_to_b:
            return tok.id_to_bytes(t_id)
        return tok.decode([t_id]).encode("utf-8", errors="ignore")

    cur_role = 4  # 1=sys, 2=user, 4=asst
    in_hdr = False
    hdr_buf = bytearray()
    in_tr = False
    in_th = False
    in_tc = False
    in_args = False
    tc_seen_arg_key = False
    tc_buf = bytearray()

    for i in range(T):
        tid = int(ids[i])
        if tid == sh_id:
            in_hdr = True
            hdr_buf.clear()
            in_tr = in_th = in_tc = in_args = tc_seen_arg_key = False
            out[i] = 1
            continue
        if tid == eh_id and in_hdr:
            in_hdr = False
            r_s = hdr_buf.decode("utf-8", errors="ignore").strip()
            if r_s == "system":
                cur_role = 1
            elif r_s == "user":
                cur_role = 2
            else:
                cur_role = 4
            out[i] = cur_role
            continue
        if in_hdr:
            hdr_buf.extend(_tok_b(tid))
            out[i] = 1
            continue
        if tid == eot_id:
            in_tr = in_th = in_tc = in_args = tc_seen_arg_key = False
            out[i] = cur_role
            continue
        if tid == tr_open:
            in_tr = True
            out[i] = 0
            continue
        if tid == tr_close:
            in_tr = False
            out[i] = 0
            continue
        if tid == th_open:
            in_th = True
            out[i] = 3
            continue
        if tid == th_close:
            in_th = False
            out[i] = 3
            continue
        if tid == tc_open:
            in_tc = True
            in_args = False
            tc_seen_arg_key = False
            tc_buf.clear()
            out[i] = 5
            continue
        if tid == tc_close:
            in_tc = False
            in_args = False
            tc_seen_arg_key = False
            out[i] = 5
            continue

        if in_tr:
            out[i] = 0
        elif in_th:
            out[i] = 3
        elif in_tc:
            if not in_args:
                tc_buf.extend(_tok_b(tid))
                if not tc_seen_arg_key:
                    if b'"arguments"' in tc_buf:
                        tc_seen_arg_key = True
                        idx_k = tc_buf.rfind(b'"arguments"') + 11
                        if b":" in tc_buf[idx_k:]:
                            in_args = True
                else:
                    if b":" in tc_buf[-16:]:
                        in_args = True
                if len(tc_buf) > 256:
                    del tc_buf[:-128]
            out[i] = 6 if in_args else 5
        else:
            out[i] = cur_role

    return out


def build_transduced_stream(ids: np.ndarray, tok) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal extraction of completed <tool_response>, user, and <think> spans -> JSON-escaped tokens.

    Every transduced token from a span ending at token position `t_end` receives
    causal availability timestamp `avail = t_end` (already in prefix ids[:t_end+1]).
    Handles split spans at the start of sliding windows (Window 1+) strictly causally.
    """
    T = len(ids)
    if T < 4 or tok is None or not hasattr(tok, "decode") or not hasattr(tok, "encode"):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    tr_open_id = _safe_tid(tok, "<tool_response>")
    tr_close_id = _safe_tid(tok, "</tool_response>")
    th_open_id = _safe_tid(tok, "<think>")
    th_close_id = _safe_tid(tok, "</think>")
    tc_open_id = _safe_tid(tok, "<tool_call>")
    tc_close_id = _safe_tid(tok, "</tool_call>")
    sh_id = _safe_tid(tok, "<|start_header_id|>")
    eh_id = _safe_tid(tok, "<|end_header_id|>")
    eot_id = _safe_tid(tok, "<|eot_id|>")
    bos_id = getattr(tok, "bos_id", -1)
    if bos_id is None:
        bos_id = -1

    if tr_close_id < 0 and eot_id < 0 and th_close_id < 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    trans_ids_list: List[np.ndarray] = []
    trans_avail_list: List[np.ndarray] = []

    def _push_escaped(txt_s: str, t_end: int):
        if not txt_s:
            return
        esc_txt = json.dumps(txt_s, ensure_ascii=False)[1:-1]
        if not esc_txt:
            return
        e_ids = tok.encode(esc_txt)
        if len(e_ids) >= 2:
            trans_ids_list.append(np.asarray(e_ids, dtype=np.int64))
            trans_avail_list.append(np.full(len(e_ids), t_end, dtype=np.int64))
            # Unique negative sentinel prevents rolling hashes from bridging distinct spans
            trans_ids_list.append(np.asarray([-1 - len(trans_ids_list)], dtype=np.int64))
            trans_avail_list.append(np.asarray([t_end], dtype=np.int64))

    def _emit_span(lo: int, hi: int, t_end: int, strip_gutter: bool):
        if hi - lo < 2:
            return
        raw_txt = tok.decode(ids[lo:hi].tolist())
        if not raw_txt:
            return
        cleaned = GUTTER_RE.sub("", raw_txt) if strip_gutter else raw_txt
        _push_escaped(cleaned, t_end)
        if strip_gutter:
            if "\n+" in cleaned or "\n-" in cleaned or cleaned.startswith(("+", "-")):
                diff_clean = DIFF_RE.sub("", cleaned)
                if diff_clean != cleaned:
                    _push_escaped(diff_clean, t_end)
            if ":" in cleaned and GREP_RE.search(cleaned):
                grep_clean = GREP_RE.sub("", cleaned)
                if grep_clean != cleaned:
                    _push_escaped(grep_clean, t_end)

    in_tr = False
    tr_start = 0
    in_th = False
    th_start = 0
    in_hdr = False
    hdr_start = 0
    in_user = False
    user_start = 0
    seen_any_tag = False
    # Skip leading BOS token if present for split-span recovery
    start_content = 1 if (T > 0 and int(ids[0]) == bos_id) else 0

    for i in range(T):
        tid = int(ids[i])
        if tid == sh_id:
            seen_any_tag = True
            in_hdr = True
            hdr_start = i + 1
            in_user = False
            in_tr = False
            in_th = False
        elif tid == eh_id and in_hdr:
            seen_any_tag = True
            in_hdr = False
            role_txt = tok.decode(ids[hdr_start:i].tolist()).strip()
            if role_txt == "user":
                in_user = True
                user_start = i + 1
        elif tid == eot_id:
            seen_any_tag = True
            if in_user:
                _emit_span(user_start, i, i, strip_gutter=True)
                in_user = False
            in_tr = False
            in_th = False
        elif tid == tr_open_id:
            seen_any_tag = True
            in_tr = True
            tr_start = i + 1
        elif tid == tr_close_id:
            if in_tr:
                _emit_span(tr_start, i, i, strip_gutter=True)
                in_tr = False
            elif not seen_any_tag and i > start_content:
                # Window started mid-<tool_response>: strictly causal split-span recovery!
                _emit_span(start_content, i, i, strip_gutter=True)
            seen_any_tag = True
        elif tid == th_open_id:
            seen_any_tag = True
            in_th = True
            th_start = i + 1
        elif tid == th_close_id:
            if in_th:
                _emit_span(th_start, i, i, strip_gutter=False)
                in_th = False
            elif not seen_any_tag and i > start_content:
                _emit_span(start_content, i, i, strip_gutter=False)
            seen_any_tag = True
        elif tid == tc_open_id or tid == tc_close_id:
            seen_any_tag = True

    if not trans_ids_list:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(trans_ids_list), np.concatenate(trans_avail_list)


def rolling_hashes(
    seq: torch.Tensor,
    orders: Tuple[int, ...] = ORDERS,
) -> Dict[int, torch.Tensor]:
    """Exact 64-bit doubling rolling hashes ending at each position t for each order k."""
    N = seq.shape[0]
    dev = seq.device
    if N == 0:
        return {k: torch.zeros(0, dtype=torch.int64, device=dev) for k in orders}

    # Mix token IDs with odd splitmix-style constant (wrapping mod 2^64 via int64)
    s = (seq.to(torch.int64) + 0x9E3779B9) * (-4658895280553007687)
    h: Dict[int, torch.Tensor] = {1: s}

    def shift_combine(hi: torch.Tensor, lo: torch.Tensor, shift: int, mult: int) -> torch.Tensor:
        out = torch.full((N,), -1, dtype=torch.int64, device=dev)
        if N > shift:
            out[shift:] = hi[:-shift] * mult + lo[shift:]
        return out

    p1 = 1000003
    p2 = ((p1 * p1) & 0x7FFFFFFFFFFFFFFF) | 1
    p4 = ((p2 * p2) & 0x7FFFFFFFFFFFFFFF) | 1
    p8 = ((p4 * p4) & 0x7FFFFFFFFFFFFFFF) | 1

    h[2] = shift_combine(h[1], h[1], 1, p1)
    h[3] = shift_combine(h[2], h[1], 1, p1)
    h[4] = shift_combine(h[2], h[2], 2, p2)
    h[6] = shift_combine(h[4], h[2], 2, p2)
    h[8] = shift_combine(h[4], h[4], 4, p4)
    h[12] = shift_combine(h[8], h[4], 4, p4)
    h[16] = shift_combine(h[8], h[8], 8, p8)
    return {k: h[k] for k in orders}


@torch.no_grad()
def multi_view_causal_match(
    ids_raw: torch.Tensor,
    ids_trans: torch.Tensor,
    avail_trans: torch.Tensor,
    orders: Tuple[int, ...] = ORDERS,
    top_r: int = TOP_R,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch O(N log N) strictly causal Multi-View Suffix Matcher.

    Returns (raw_tok, raw_dist, tr_tok, tr_dist) each of shape [T, K, top_r]:
      - *_tok: int64 candidate next-token ID (-1 if no match)
      - *_dist: int32 recency distance (>= 1 for raw, >= 0 for transduced)
    """
    T = int(ids_raw.shape[0])
    M = int(ids_trans.shape[0])
    dev = ids_raw.device
    K = len(orders)

    raw_tok = torch.full((T, K, top_r), -1, dtype=torch.long, device=dev)
    raw_dist = torch.zeros((T, K, top_r), dtype=torch.int32, device=dev)
    tr_tok = torch.full((T, K, top_r), -1, dtype=torch.long, device=dev)
    tr_dist = torch.zeros((T, K, top_r), dtype=torch.int32, device=dev)
    if T == 0:
        return raw_tok, raw_dist, tr_tok, tr_dist

    h_raw = rolling_hashes(ids_raw, orders)
    h_trans = rolling_hashes(ids_trans, orders) if M > 0 else None

    next_raw = torch.full((T,), -1, dtype=torch.long, device=dev)
    if T > 1:
        next_raw[:-1] = ids_raw[1:]

    if M > 0:
        next_trans = torch.full((M,), -1, dtype=torch.long, device=dev)
        if M > 1:
            next_trans[:-1] = ids_trans[1:]
        next_trans = torch.where(next_trans >= 0, next_trans, torch.full_like(next_trans, -1))
        # Causal tie-break key: transduced avail=t_end gets even (2*t_end), raw query t gets odd (2*t+1)
        # So transduced span ending at t_end <= t strictly precedes query at t!
        time_tr = avail_trans * 2
        time_q = torch.arange(T, dtype=torch.int64, device=dev) * 2 + 1
        time_all = torch.cat([time_tr, time_q], dim=0)
        is_query_all = torch.cat([
            torch.zeros(M, dtype=torch.bool, device=dev),
            torch.ones(T, dtype=torch.bool, device=dev),
        ], dim=0)
        idx_all = torch.cat([
            torch.arange(M, dtype=torch.long, device=dev),
            torch.arange(T, dtype=torch.long, device=dev),
        ], dim=0)
        time_order = torch.argsort(time_all, stable=True)
        is_q_ts = is_query_all[time_order]
        idx_ts = idx_all[time_order]
        avail_ts = time_all[time_order] // 2
        N_tot = M + T
        pos_range = torch.arange(N_tot, dtype=torch.long, device=dev)
        neg1_tot = torch.full((N_tot,), -1, dtype=torch.long, device=dev)

    for ki, k in enumerate(orders):
        # --- View 0: Raw self-match ---
        hk = h_raw[k]
        vals, order = torch.sort(hk, stable=True)
        for r in range(1, top_r + 1):
            if T <= r:
                break
            same = (vals[r:] == vals[:-r])
            cur_pos = order[r:]
            prev_pos = order[:-r]
            valid = same & (prev_pos >= (k - 1)) & (ids_raw[cur_pos] == ids_raw[prev_pos])
            if k >= 2:
                valid = valid & (ids_raw[(cur_pos - (k - 1)).clamp(min=0)] == ids_raw[(prev_pos - (k - 1)).clamp(min=0)])
            if valid.any():
                cp = cur_pos[valid]
                pp = prev_pos[valid]
                raw_tok[cp, ki, r - 1] = next_raw[pp]
                raw_dist[cp, ki, r - 1] = (cp - pp).to(torch.int32)

        # --- View 1: Transduced <tool_response>/user/<think> -> raw query match (top-2 sources!) ---
        if M > 0:
            hk_all = torch.cat([h_trans[k], hk], dim=0)[time_order]
            vals_m, ord_m = torch.sort(hk_all, stable=True)
            is_q_s = is_q_ts[ord_m]
            idx_s = idx_ts[ord_m]
            av_s = avail_ts[ord_m]

            # Valid transduced source: non-query, has full k-gram, has valid non-sentinel next token,
            # and all tokens in the k-gram are non-sentinel (checked by start token >= 0).
            src_idx_clamped = idx_s.clamp(max=M - 1)
            src_start_ok = ids_trans[(src_idx_clamped - (k - 1)).clamp(min=0)] >= 0
            is_src = (~is_q_s) & (idx_s >= (k - 1)) & (next_trans[src_idx_clamped] >= 0) & src_start_ok

            src_pos = torch.where(is_src, pos_range, neg1_tot)
            last_src = torch.cummax(src_pos, dim=0).values

            # Strictly-previous source before each position (for r=1 second-most-recent match!)
            prev_src = torch.cat([neg1_tot[:1], last_src[:-1]], dim=0)

            valid_q = is_q_s & (last_src >= 0)
            if valid_q.any():
                q_s_idx = torch.nonzero(valid_q).reshape(-1)
                ls0 = last_src[q_s_idx]
                same_h0 = (vals_m[ls0] == vals_m[q_s_idx])
                q0 = q_s_idx[same_h0]
                ls0 = ls0[same_h0]
                if q0.numel() > 0:
                    q_tp = idx_s[q0]
                    s_tp = idx_s[ls0]
                    ex0 = (ids_raw[q_tp] == ids_trans[s_tp])
                    if k >= 2:
                        ex0 = ex0 & (q_tp >= (k - 1)) & (
                            ids_raw[(q_tp - (k - 1)).clamp(min=0)] == ids_trans[(s_tp - (k - 1)).clamp(min=0)]
                        )
                    q0_ok = q0[ex0]
                    ls0_ok = ls0[ex0]
                    if q0_ok.numel() > 0:
                        q_tp_ok = idx_s[q0_ok]
                        s_tp_ok = idx_s[ls0_ok]
                        tr_tok[q_tp_ok, ki, 0] = next_trans[s_tp_ok]
                        tr_dist[q_tp_ok, ki, 0] = (av_s[q0_ok] - av_s[ls0_ok]).clamp(min=0).to(torch.int32)

                        if top_r >= 2:
                            ls1 = prev_src[ls0_ok]
                            ok1 = (ls1 >= 0)
                            if ok1.any():
                                q1 = q0_ok[ok1]
                                ls1 = ls1[ok1]
                                same_h1 = (vals_m[ls1] == vals_m[q1])
                                q1 = q1[same_h1]
                                ls1 = ls1[same_h1]
                                if q1.numel() > 0:
                                    q1_tp = idx_s[q1]
                                    s1_tp = idx_s[ls1]
                                    ex1 = (ids_raw[q1_tp] == ids_trans[s1_tp])
                                    if k >= 2:
                                        ex1 = ex1 & (
                                            ids_raw[(q1_tp - (k - 1)).clamp(min=0)]
                                            == ids_trans[(s1_tp - (k - 1)).clamp(min=0)]
                                        )
                                    if ex1.any():
                                        q1_ok = q1[ex1]
                                        ls1_ok = ls1[ex1]
                                        tr_tok[idx_s[q1_ok], ki, 1] = next_trans[idx_s[ls1_ok]]
                                        tr_dist[idx_s[q1_ok], ki, 1] = (
                                            (av_s[q1_ok] - av_s[ls1_ok]).clamp(min=0).to(torch.int32)
                                        )

    return raw_tok, raw_dist, tr_tok, tr_dist


@torch.no_grad()
def compute_static_copy_features(
    ids_raw: torch.Tensor,
    raw_tok: torch.Tensor,
    raw_dist: torch.Tensor,
    tr_tok: torch.Tensor,
    tr_dist: torch.Tensor,
    roles: torch.Tensor,
    orders: Tuple[int, ...] = ORDERS,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes static 100%-causal features & flattened [T, 32] candidate slots.

    Returns:
      cand_tok:   [T, 32] int64 (-1 = empty)
      cand_dist:  [T, 32] float32 (log1p(dist))
      static_f:   [T, 14] float32 (features independent of neural logits)
      best_tok:   [T] int64 (static longest-order top-1 candidate for neural agreement & streak)
    """
    T, K, R = raw_tok.shape
    dev = ids_raw.device
    ord_t = torch.tensor(orders, dtype=torch.float32, device=dev)  # [K]

    # Longest matching order per view (using r=0)
    raw_v0 = raw_tok[:, :, 0] >= 0  # [T, K]
    tr_v0 = tr_tok[:, :, 0] >= 0    # [T, K]

    raw_k_mat = torch.where(raw_v0, ord_t[None, :], torch.zeros_like(ord_t[None, :]))
    tr_k_mat = torch.where(tr_v0, ord_t[None, :], torch.zeros_like(ord_t[None, :]))
    max_k_raw, best_ki_raw = raw_k_mat.max(dim=-1)  # [T]
    max_k_tr, best_ki_tr = tr_k_mat.max(dim=-1)     # [T]
    has_raw = max_k_raw > 0
    has_tr = max_k_tr > 0
    has_any = has_raw | has_tr

    row_idx = torch.arange(T, device=dev)
    best_raw_tok0 = raw_tok[row_idx, best_ki_raw, 0]
    best_raw_tok1 = raw_tok[row_idx, best_ki_raw, 1]
    best_raw_dist = torch.where(has_raw, raw_dist[row_idx, best_ki_raw, 0].float(), torch.full((T,), 32768.0, device=dev))

    best_tr_tok0 = tr_tok[row_idx, best_ki_tr, 0]
    best_tr_tok1 = tr_tok[row_idx, best_ki_tr, 1]
    best_tr_dist = torch.where(has_tr, tr_dist[row_idx, best_ki_tr, 0].float(), torch.full((T,), 32768.0, device=dev))

    # Choose overall static best candidate (prefer strictly longer match; tie-break raw)
    use_tr_best = has_tr & (~has_raw | (max_k_tr > max_k_raw))
    best_tok = torch.where(use_tr_best, best_tr_tok0, best_raw_tok0)
    best_tok = torch.where(has_any, best_tok, torch.full_like(best_tok, -1))
    best_tok1 = torch.where(use_tr_best, best_tr_tok1, best_raw_tok1)

    agree_views = (has_raw & has_tr & (best_raw_tok0 == best_tr_tok0)).float()
    agree_r0_r1 = (has_any & (best_tok1 >= 0) & (best_tok == best_tok1)).float()
    conflict_r0_r1 = (has_any & (best_tok1 >= 0) & (best_tok != best_tok1)).float()

    # Strictly causal copy-hit streak: did best_tok[t-1] accurately predict ids_raw[t]?
    prev_hit = torch.zeros(T, dtype=torch.bool, device=dev)
    if T > 1:
        prev_hit[1:] = has_any[:-1] & (best_tok[:-1] == ids_raw[1:])
    last_miss = torch.cummax(torch.where(~prev_hit, row_idx, torch.full_like(row_idx, -1)), dim=0).values
    streak = (row_idx - last_miss).float()  # 0 on miss, 1, 2, 3... on consecutive hits

    in_args = (roles == 6).float()
    in_tc = ((roles == 5) | (roles == 6)).float()

    static_f = torch.stack([
        max_k_raw / 16.0,
        max_k_tr / 16.0,
        torch.maximum(max_k_raw, max_k_tr) / 16.0,
        has_raw.float(),
        has_tr.float(),
        agree_views,
        agree_r0_r1,
        conflict_r0_r1,
        torch.log1p(best_raw_dist.clamp(min=0.0)) / 11.0,
        torch.log1p(best_tr_dist.clamp(min=0.0)) / 11.0,
        prev_hit.float(),
        torch.log1p(streak) / 5.0,
        in_args,
        in_tc,
    ], dim=-1)  # [T, 14]

    # Flatten [T, 2, K, R] -> [T, 32]
    cand_tok = torch.cat([raw_tok.reshape(T, K * R), tr_tok.reshape(T, K * R)], dim=-1)
    cand_dist = torch.log1p(
        torch.cat([raw_dist.reshape(T, K * R), tr_dist.reshape(T, K * R)], dim=-1).float().clamp(min=0.0)
    )
    return cand_tok, cand_dist, static_f, best_tok


class MultiViewCopyMixer(nn.Module):
    """Compact (~650-param) probability-space hybrid copy mixture over 32 multi-view suffix slots."""

    def __init__(self, hidden_dim: int = 32, max_g: float = 0.992):
        super().__init__()
        self.max_g = float(max_g)
        # Initialize slot bias monotonically with order k so long matches start dominant
        init_bias = torch.zeros(2, len(ORDERS), TOP_R)
        for ki, k in enumerate(ORDERS):
            b = 0.85 * math.log(float(k))
            init_bias[:, ki, 0] = b
            init_bias[:, ki, 1] = b - 0.8
        self.slot_bias = nn.Parameter(init_bias.reshape(N_SLOTS))
        self.recency_raw = nn.Parameter(torch.full((4,), -1.2))  # softplus(-1.2) ~ 0.26
        self.neural_tilt = nn.Parameter(torch.tensor(0.35))

        self.gate_fc1 = nn.Linear(N_FEATS, hidden_dim)
        self.gate_fc2 = nn.Linear(hidden_dim, 1)
        self.gate_lin = nn.Linear(N_FEATS, 1, bias=False)
        nn.init.normal_(self.gate_fc1.weight, std=0.1)
        nn.init.zeros_(self.gate_fc1.bias)
        nn.init.normal_(self.gate_fc2.weight, std=0.05)
        nn.init.constant_(self.gate_fc2.bias, -3.5)  # start conservative (~0.029) so strong trunks never collapse gate
        nn.init.zeros_(self.gate_lin.weight)

    def _slot_weights_and_gate(
        self,
        cand_tok: torch.Tensor,          # [N, 32] int64
        cand_dist: torch.Tensor,         # [N, 32] float32 log1p(dist)
        cand_logp_n: torch.Tensor,       # [N, 32] float32 neural log-prob of each candidate
        static_f: torch.Tensor,          # [N, 14] float32
        best_logp_n: torch.Tensor,       # [N] float32 neural log-prob of static best candidate
        H_neural: torch.Tensor,          # [N] float32 neural entropy
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (w_slot [N, 32], g [N], has_any [N])."""
        valid = cand_tok >= 0
        has_any = valid.any(dim=-1)

        # Build per-slot recency decay [32] from 4 (view, rank) slopes
        r_slope = F.softplus(self.recency_raw)  # [4] = (raw_r0, raw_r1, tr_r0, tr_r1)
        K = len(ORDERS)
        slopes = torch.cat([
            r_slope[0:2].repeat(K),
            r_slope[2:4].repeat(K),
        ], dim=0)  # [32]

        tilt = F.softplus(self.neural_tilt)
        scores = self.slot_bias[None, :] - slopes[None, :] * cand_dist + tilt * cand_logp_n.clamp(min=-16.0)
        scores = scores.masked_fill(~valid, -1e9)
        w_slot = F.softmax(scores, dim=-1)
        w_slot = torch.where(has_any[:, None] & valid, w_slot, torch.zeros_like(w_slot))

        # Top-1 aggregated copy mass (approximated cleanly by max unique token mass)
        same_tok = (cand_tok[:, :, None] == cand_tok[:, None, :]) & valid[:, :, None] & valid[:, None, :]
        agg_w = (same_tok.float() * w_slot[:, None, :]).sum(dim=-1)
        p_copy_top1 = agg_w.max(dim=-1).values

        dyn_f = torch.stack([
            p_copy_top1,
            torch.exp(best_logp_n.clamp(min=-20.0, max=0.0)),
            best_logp_n.clamp(min=-15.0, max=0.0) / 15.0,
            H_neural.clamp(min=0.0, max=12.0) / 10.0,
        ], dim=-1)  # [N, 4]
        feats = torch.cat([static_f, dyn_f], dim=-1)  # [N, 18]
        g_logit = (self.gate_fc2(F.silu(self.gate_fc1(feats))) + self.gate_lin(feats)).squeeze(-1)
        g = torch.where(has_any, self.max_g * torch.sigmoid(g_logit), torch.zeros_like(g_logit))
        return w_slot, agg_w, same_tok, valid, g

    def loss_on_examples(
        self,
        cand_tok: torch.Tensor,       # [N, 32]
        cand_dist: torch.Tensor,      # [N, 32]
        cand_logp_raw: torch.Tensor,  # [N, 32] unscaled neural log_p (at temp=1)
        tgt_id: torch.Tensor,         # [N]
        tgt_logp_raw: torch.Tensor,   # [N]
        static_f: torch.Tensor,       # [N, 14]
        best_logp_raw: torch.Tensor,  # [N]
        H_neural: torch.Tensor,       # [N]
    ) -> torch.Tensor:
        """Exact mean NLL of the probability mixture on collected target examples."""
        w_slot, _, _, valid, g = self._slot_weights_and_gate(
            cand_tok, cand_dist, cand_logp_raw, static_f, best_logp_raw, H_neural
        )
        # Probability assigned by p_copy to exact target token tgt_id
        hit_tgt = valid & (cand_tok == tgt_id[:, None])
        p_copy_tgt = (w_slot * hit_tgt.float()).sum(dim=-1)  # [N]

        log1m_g = torch.log((1.0 - g).clamp(min=1e-7))
        log_n_part = log1m_g + tgt_logp_raw
        has_hit = p_copy_tgt > 1e-12
        log_c_part = torch.log(g.clamp(min=1e-7)) + torch.log(p_copy_tgt.clamp(min=1e-12))
        log_p_mix = torch.where(has_hit, torch.logaddexp(log_n_part, log_c_part), log_n_part)
        return -log_p_mix.mean()

    @torch.no_grad()
    def apply_to_logits(
        self,
        logits: torch.Tensor,    # [T, V] (any float dtype)
        ids_raw: torch.Tensor,   # [T] int64 on same device
        tok,
        chunk_size: int = 1024,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Applies the strictly causal MultiViewCopyMixer to neural logits [T, V].

        Returns calibrated log-probabilities [T, V] in `out_dtype` (clamped >= -60.0).
        """
        T, V = logits.shape
        dev = logits.device
        ids_np = ids_raw.detach().cpu().numpy().astype(np.int64, copy=False)
        roles_np = causal_role_ids(ids_np, tok)
        tr_np, av_np = build_transduced_stream(ids_np, tok)

        roles_t = torch.from_numpy(roles_np).to(dev)
        tr_t = torch.from_numpy(tr_np).to(dev)
        av_t = torch.from_numpy(av_np).to(dev)

        raw_tok, raw_dist, tr_tok, tr_dist = multi_view_causal_match(ids_raw, tr_t, av_t)
        cand_tok, cand_dist, static_f, best_tok = compute_static_copy_features(
            ids_raw, raw_tok, raw_dist, tr_tok, tr_dist, roles_t
        )

        out = torch.empty((T, V), dtype=out_dtype, device=dev)
        s_idx = torch.arange(N_SLOTS, device=dev)
        tri_gt = s_idx[None, :, None] > s_idx[None, None, :]  # [1, 32, 32]

        for a in range(0, T, chunk_size):
            b = min(T, a + chunk_size)
            lg = logits[a:b].float()
            log_p = F.log_softmax(lg, dim=-1)  # [B_c, V]
            # Predictive entropy H = -sum p * log_p
            H_c = -(torch.exp(log_p) * log_p).sum(dim=-1)  # [B_c]

            ct_c = cand_tok[a:b]          # [B_c, 32]
            cd_c = cand_dist[a:b]         # [B_c, 32]
            sf_c = static_f[a:b]          # [B_c, 14]
            bt_c = best_tok[a:b]          # [B_c]

            ct_safe = ct_c.clamp(min=0, max=V - 1)
            cand_lp = log_p.gather(1, ct_safe)
            cand_lp = torch.where(ct_c >= 0, cand_lp, torch.full_like(cand_lp, -20.0))

            bt_safe = bt_c.clamp(min=0, max=V - 1)
            best_lp = log_p.gather(1, bt_safe[:, None]).squeeze(-1)
            best_lp = torch.where(bt_c >= 0, best_lp, torch.full_like(best_lp, -20.0))

            _, agg_w, same_tok, valid, g = self._slot_weights_and_gate(
                ct_c, cd_c, cand_lp, sf_c, best_lp, H_c
            )
            log1m_g = torch.log((1.0 - g).clamp(min=1e-7))
            log_g = torch.log(g.clamp(min=1e-7))

            # Base log-probs scaled by (1 - g) across all V
            mix_lp = log_p + log1m_g[:, None]

            # Deduplicate candidate slots per row and apply exact logaddexp scatter!
            has_earlier_dup = (same_tok & tri_gt).any(dim=-1)
            is_first = valid & (~has_earlier_dup) & (g[:, None] > 1e-7)
            if is_first.any():
                r_idx, c_idx = torch.nonzero(is_first, as_tuple=True)
                v_idx = ct_c[r_idx, c_idx]
                base_v = mix_lp[r_idx, v_idx]
                copy_v = log_g[r_idx] + torch.log(agg_w[r_idx, c_idx].clamp(min=1e-12))
                mix_lp[r_idx, v_idx] = torch.logaddexp(base_v, copy_v)

            out[a:b] = mix_lp.clamp(min=-60.0, max=0.0).to(out_dtype)

        return out

    def export_state(self) -> Dict[str, object]:
        return {
            "max_g": self.max_g,
            "hidden_dim": int(self.gate_fc1.out_features),
            "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_state(cls, cfg: Dict[str, object], device: torch.device) -> "MultiViewCopyMixer":
        m = cls(hidden_dim=int(cfg.get("hidden_dim", 32)), max_g=float(cfg.get("max_g", 0.992)))
        m.load_state_dict(cfg["state_dict"])
        m.to(device).eval()
        return m


@torch.no_grad()
def collect_holdout_mixer_examples(
    logits: torch.Tensor,      # [T, V]
    ids_raw: torch.Tensor,     # [T] int64
    tok,
    target_mask: Optional[torch.Tensor] = None,  # [T-1] bool selecting scored positions (e.g. tool_args)
    chunk_size: int = 1024,
) -> Optional[Dict[str, torch.Tensor]]:
    """Extracts compact per-target-token tensors for fitting MultiViewCopyMixer on a holdout window."""
    T, V = logits.shape
    if T < 4:
        return None
    dev = logits.device
    ids_np = ids_raw.detach().cpu().numpy().astype(np.int64, copy=False)
    roles_np = causal_role_ids(ids_np, tok)
    tr_np, av_np = build_transduced_stream(ids_np, tok)

    roles_t = torch.from_numpy(roles_np).to(dev)
    tr_t = torch.from_numpy(tr_np).to(dev)
    av_t = torch.from_numpy(av_np).to(dev)

    raw_tok, raw_dist, tr_tok, tr_dist = multi_view_causal_match(ids_raw, tr_t, av_t)
    cand_tok, cand_dist, static_f, best_tok = compute_static_copy_features(
        ids_raw, raw_tok, raw_dist, tr_tok, tr_dist, roles_t
    )

    if target_mask is None:
        # Default: positions predicting tool_args tokens (or all tokens if none)
        m_args = roles_t[:-1] == 6
        sel = torch.nonzero(m_args).reshape(-1)
        if sel.numel() == 0:
            sel = torch.arange(T - 1, device=dev)
    else:
        sel = torch.nonzero(target_mask.to(dev)).reshape(-1)
    if sel.numel() == 0:
        return None

    tgt_id = ids_raw[sel + 1]
    cand_tok_s = cand_tok[sel]
    cand_dist_s = cand_dist[sel]
    static_f_s = static_f[sel]
    best_tok_s = best_tok[sel]

    N = sel.numel()
    cand_lp_out = torch.empty((N, N_SLOTS), dtype=torch.float32, device=dev)
    tgt_lp_out = torch.empty((N,), dtype=torch.float32, device=dev)
    best_lp_out = torch.empty((N,), dtype=torch.float32, device=dev)
    H_out = torch.empty((N,), dtype=torch.float32, device=dev)

    for a in range(0, N, chunk_size):
        b = min(N, a + chunk_size)
        pos_c = sel[a:b]
        log_p = F.log_softmax(logits[pos_c].float(), dim=-1)
        H_out[a:b] = -(torch.exp(log_p) * log_p).sum(dim=-1)
        tgt_lp_out[a:b] = log_p.gather(1, tgt_id[a:b, None]).squeeze(-1)
        ct_c = cand_tok_s[a:b]
        cl = log_p.gather(1, ct_c.clamp(min=0, max=V - 1))
        cand_lp_out[a:b] = torch.where(ct_c >= 0, cl, torch.full_like(cl, -20.0))
        bt_c = best_tok_s[a:b]
        bl = log_p.gather(1, bt_c.clamp(min=0, max=V - 1)[:, None]).squeeze(-1)
        best_lp_out[a:b] = torch.where(bt_c >= 0, bl, torch.full_like(bl, -20.0))

    return {
        "cand_tok": cand_tok_s.cpu(),
        "cand_dist": cand_dist_s.cpu(),
        "cand_logp": cand_lp_out.cpu(),
        "tgt_id": tgt_id.cpu(),
        "tgt_logp": tgt_lp_out.cpu(),
        "static_f": static_f_s.cpu(),
        "best_logp": best_lp_out.cpu(),
        "H_neural": H_out.cpu(),
    }


def fit_copy_mixer(
    batches: Sequence[Dict[str, torch.Tensor]],
    device: torch.device,
    steps: int = 240,
    lr: float = 0.015,
    wd: float = 2e-3,
    hidden_dim: int = 32,
) -> Tuple[Optional[MultiViewCopyMixer], float, float]:
    """Fits MultiViewCopyMixer on collected holdout examples (strictly train holdout!).

    Returns (mixer_or_None, base_nll, fitted_nll).
    Uses an internal 80/20 split of examples to verify generalization before accepting.
    """
    valid_b = [b for b in batches if b is not None and b["tgt_id"].numel() > 0]
    if not valid_b:
        return None, float("nan"), float("nan")

    data = {k: torch.cat([b[k] for b in valid_b], dim=0).to(device) for k in valid_b[0].keys()}
    N = int(data["tgt_id"].numel())
    base_nll = float((-data["tgt_logp"]).mean().item())
    if N < 64:
        return None, base_nll, base_nll

    # Deterministic 80/20 split (by window order -> unseen sessions in val!)
    n_tr = max(32, int(N * 0.8))
    tr = {k: v[:n_tr] for k, v in data.items()}
    va = {k: v[n_tr:] for k, v in data.items()}
    has_va = va["tgt_id"].numel() >= 32

    mixer = MultiViewCopyMixer(hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(mixer.parameters(), lr=lr, weight_decay=wd)

    best_va = float("inf")
    best_sd = None
    with torch.enable_grad():
        for step in range(steps):
            lr_now = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, steps))))
            for pg in opt.param_groups:
                pg["lr"] = lr_now
            opt.zero_grad(set_to_none=True)
            loss = mixer.loss_on_examples(
                tr["cand_tok"], tr["cand_dist"], tr["cand_logp"],
                tr["tgt_id"], tr["tgt_logp"], tr["static_f"], tr["best_logp"], tr["H_neural"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mixer.parameters(), 2.0)
            opt.step()
            if has_va and ((step + 1) % 20 == 0 or step == steps - 1):
                with torch.no_grad():
                    va_nll = float(mixer.loss_on_examples(
                        va["cand_tok"], va["cand_dist"], va["cand_logp"],
                        va["tgt_id"], va["tgt_logp"], va["static_f"], va["best_logp"], va["H_neural"],
                    ).item())
                if va_nll < best_va:
                    best_va = va_nll
                    best_sd = {k: v.detach().clone() for k, v in mixer.state_dict().items()}

    if best_sd is not None:
        mixer.load_state_dict(best_sd)

    # Final refit for 60 gentle steps on 100% of holdout examples if val improved
    va_base = float((-va["tgt_logp"]).mean().item()) if has_va else base_nll
    if has_va and best_va >= va_base - 1e-4:
        return None, base_nll, base_nll

    if has_va:
        opt2 = torch.optim.AdamW(mixer.parameters(), lr=lr * 0.25, weight_decay=wd)
        with torch.enable_grad():
            for _ in range(60):
                opt2.zero_grad(set_to_none=True)
                loss = mixer.loss_on_examples(
                    data["cand_tok"], data["cand_dist"], data["cand_logp"],
                    data["tgt_id"], data["tgt_logp"], data["static_f"], data["best_logp"], data["H_neural"],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mixer.parameters(), 2.0)
                opt2.step()

    with torch.no_grad():
        fit_nll = float(mixer.loss_on_examples(
            data["cand_tok"], data["cand_dist"], data["cand_logp"],
            data["tgt_id"], data["tgt_logp"], data["static_f"], data["best_logp"], data["H_neural"],
        ).item())

    mixer.eval()
    if fit_nll >= base_nll - 1e-4:
        return None, base_nll, base_nll
    return mixer, base_nll, fit_nll
