"""Strictly causal Multi-View Escape-Transduced Cursor + PPM* Copy Mixture.

Zero lookahead (`causal_max_diff == 0.0`), zero cross-call state, template-agnostic
(Llama-3 headers, ChatML, and raw XML tags). Combines:
  - View 0 (raw): exact token stream `ids[:t+1]`
  - View 1 (esc): RFC-8259 JSON-escaped renderings of causally closed
    `<tool_response>` (with `cat -n` line-number gutter & diff-prefix stripping),
    `<think>`, and `user` blocks, re-tokenized into the model's exact vocabulary.
  - Sticky edit cursors (beam of up to 6 active cursors with 1-token skip tolerance)
  - Longest-match multi-candidate PPM* distribution (orders L>=3 unbounded, fallback L=2)
  - Compact 33-parameter neural-gated 3-way probability mixture fitted on held-out
    `/data/train` sessions inside `train.py`:
      P_mix = pi_nn * P_nn + pi_cur * P_cur + pi_ppm * P_ppm
"""

import json
import math
import re
import numpy as np
import torch
import torch.nn.functional as F

K_CAND = 4
N_SCAN_FEATS = 8
N_GATE_FEATS = N_SCAN_FEATS + 2  # + [top1_nn_logp, nn_entropy]

_GUTTER_RE = re.compile(r"(?m)^[ \t]*\d+\t")
_GREP_RE = re.compile(r"(?m)^[a-zA-Z0-9_./-]{1,120}:\d+:")
_DIFF_RE = re.compile(r"(?m)^[+-]")
_SHIFT1 = 18
_SHIFT2 = 36


def _strip_block_wrappers(raw_sub: str, kind: str) -> str:
    s = raw_sub
    if kind == "tr":
        idx = s.find("<tool_response>")
        if idx >= 0:
            s = s[idx + 15:]
        eidx = s.rfind("</tool_response>")
        if eidx >= 0:
            s = s[:eidx]
    elif kind == "th":
        idx = s.find("<think>")
        if idx >= 0:
            s = s[idx + 7:]
        eidx = s.rfind("</think>")
        if eidx >= 0:
            s = s[:eidx]
    for tag in ("<|eot_id|>", "<|im_end|>"):
        if s.endswith(tag):
            s = s[:-len(tag)]
    return s


def _encode_tokens(tok, text: str):
    if hasattr(tok, "token_offsets") and hasattr(tok, "pb"):
        return tok.encode(text)
    return tok.encode(text, add_special_tokens=False).ids


def scan_causal_copy(ids_list, tok, role_tbl: dict, vocab_size: int):
    """Pure left-to-right causal scan (`0` lookahead) producing sparse copy candidates & features.

    Returns dict of numpy arrays (empty arrays with M=0 if no active positions matched):
      - `pos_idx`:    int64 [M]        token index t whose logits predict ids_list[t + 1]
      - `cand_ids`:   int64 [M, 4]     top-4 distinct candidate token ids (valid range [0, V))
      - `cand_cur_w`: float32 [M, 4]   cursor distribution over cand_ids (sums to 1 if active else 0)
      - `cand_ppm_w`: float32 [M, 4]   PPM* distribution over cand_ids (sums to 1 if active else 0)
      - `feats`:      float32 [M, 8]   strictly causal match features for mixture gate
    """
    T = len(ids_list)
    if T <= 3:
        return _empty_scan()

    pb = role_tbl["pb"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = int(role_tbl["eh_id"])
    eot_id = int(role_tbl["eot_id"])
    bos_id = int(role_tbl["bos_id"])
    eos_id = int(role_tbl["eos_id"])
    V = min(int(vocab_size), len(pb))

    # FSM state (strictly left-to-right on ids_list[:t+1])
    role = 0  # 0=unknown/init, 1=asst, 2=user, 3=sys, 4=tool
    sub = 0   # 0=none, 1=think, 2=tool_call, 3=tool_response
    in_hdr = False
    tag_win = 0
    tail = b""
    doc_start = 0

    # Active block capture for escape-transduced view
    blk_start = 0
    blk_kind = ""  # "", "tr", "th", "usr"

    # Multi-view causal indices
    raw_idx2 = {}
    raw_idx3 = {}
    esc_buf = []
    esc_idx2 = {}
    esc_idx3 = {}

    # Active sticky copy cursors: list of (vid, next_pos, streak, misses)
    # vid=0 -> ids_list, vid=1 -> esc_buf
    cursors = []

    out_pos = []
    out_cids = []
    out_cw = []
    out_pw = []
    out_feats = []

    _exp = math.exp
    _log1p = math.log1p

    def _index_closed_block(s_idx: int, e_idx: int, kind: str):
        if e_idx - s_idx < 3 or s_idx < doc_start:
            return
        # Cap byte decoding to 96KB per block to bound worst-case time
        raw_bytes = b"".join(pb[x] for x in ids_list[s_idx:e_idx] if 0 <= x < V)
        if len(raw_bytes) < 8:
            return
        if len(raw_bytes) > 98304:
            raw_bytes = raw_bytes[-98304:]
        raw_sub = _strip_block_wrappers(raw_bytes.decode("utf-8", errors="ignore"), kind)
        if len(raw_sub) < 8:
            return

        variants = []
        if kind == "tr":
            s1 = _GUTTER_RE.sub("", raw_sub)
            variants.append(s1)
            if s1 != raw_sub:
                variants.append(raw_sub)
            s_grep = _GREP_RE.sub("", s1)
            if s_grep != s1:
                variants.append(s_grep)
            s_diff = _DIFF_RE.sub("", s1)
            if s_diff != s1 and s_diff != s_grep:
                variants.append(s_diff)
        else:
            variants.append(raw_sub)

        for v in variants:
            if len(v) < 8:
                continue
            if len(v) > 65536:
                v = v[-65536:]
            esc_str = json.dumps(v)[1:-1]
            e_ids = _encode_tokens(tok, esc_str)
            n_e = len(e_ids)
            if n_e < 3:
                continue
            esc_buf.append(-1)  # sentinel prevents backward extension across blocks
            base = len(esc_buf)
            esc_buf.extend(e_ids)
            for j in range(2, n_e):
                p = base + j
                t_m2 = esc_buf[p - 2]
                t_m1 = esc_buf[p - 1]
                k2 = (t_m2 << _SHIFT1) | t_m1
                lst2 = esc_idx2.get(k2)
                if lst2 is None:
                    esc_idx2[k2] = [p]
                else:
                    lst2.append(p)
                    if len(lst2) > 6:
                        del lst2[0]
                if j >= 3:
                    k3 = (esc_buf[p - 3] << _SHIFT2) | k2
                    lst3 = esc_idx3.get(k3)
                    if lst3 is None:
                        esc_idx3[k3] = [p]
                    else:
                        lst3.append(p)
                        if len(lst3) > 8:
                            del lst3[0]

    for t in range(T - 1):
        tid = int(ids_list[t])

        # 1. Reset on document boundary
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
                doc_start = t + 1
                blk_start = t + 1
                blk_kind = ""
                raw_idx2.clear()
                raw_idx3.clear()
                esc_buf.clear()
                esc_idx2.clear()
                esc_idx3.clear()
                cursors.clear()
            continue

        # 2. Advance active cursors against observed token ids_list[t] (Pair-HMM 1-token edit grace)
        if cursors:
            new_cursors = []
            seen_c = set()
            for vid, npos, st, misses in cursors:
                buf = ids_list if vid == 0 else esc_buf
                blen = len(buf)
                if npos < blen and buf[npos] == tid:
                    ck = (vid, npos + 1)
                    if ck not in seen_c:
                        seen_c.add(ck)
                        new_cursors.append((vid, npos + 1, st + 1, 0))
                elif st >= 4 and npos + 1 < blen and buf[npos + 1] == tid:
                    # 1-token deletion in copy stream
                    ck = (vid, npos + 2)
                    if ck not in seen_c:
                        seen_c.add(ck)
                        new_cursors.append((vid, npos + 2, max(2, st - 1), 0))
                elif st >= 5 and misses == 0 and npos + 1 < blen:
                    # 1-token substitution / insertion grace: keep cursor alive 1 step for re-lock
                    for cand_np in (npos + 1, npos):
                        ck = (vid, cand_np)
                        if ck not in seen_c:
                            seen_c.add(ck)
                            new_cursors.append((vid, cand_np, max(3, st - 2), 1))
            new_cursors.sort(key=lambda x: (x[3], -x[2]))
            cursors = new_cursors[:6]

        # 3. Update raw causal n-gram index with observed ids_list[t]
        rel_t = t - doc_start
        if rel_t >= 2:
            k2 = (ids_list[t - 2] << _SHIFT1) | ids_list[t - 1]
            lst2 = raw_idx2.get(k2)
            if lst2 is None:
                raw_idx2[k2] = [t]
            else:
                lst2.append(t)
                if len(lst2) > 8:
                    del lst2[0]
            if rel_t >= 3:
                k3 = (ids_list[t - 3] << _SHIFT2) | k2
                lst3 = raw_idx3.get(k3)
                if lst3 is None:
                    raw_idx3[k3] = [t]
                else:
                    lst3.append(t)
                    if len(lst3) > 12:
                        del lst3[0]

        # 4. Update causal turn/tag FSM and close escape-transduced blocks strictly at <= t
        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                if blk_kind:
                    _index_closed_block(blk_start, t + 1, blk_kind)
                    blk_kind = ""
                in_hdr = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                if blk_kind:
                    _index_closed_block(blk_start, t + 1, blk_kind)
                    blk_kind = ""
                role = 0
                sub = 0
                in_hdr = False
                cursors.clear()
            elif tid == eh_id:
                in_hdr = False
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                    blk_kind = ""
                elif tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                    blk_start = t + 1
                    blk_kind = "usr"
                elif tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                    blk_kind = ""
                else:
                    role = 4
                    sub = 0
                    blk_start = t + 1
                    blk_kind = "tr"
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 18):]
                if b"<|im_start|>system" in recent:
                    if blk_kind:
                        _index_closed_block(blk_start, t + 1, blk_kind)
                    role, sub, blk_kind = 3, 0, ""
                elif b"<|im_start|>assistant" in recent:
                    if blk_kind:
                        _index_closed_block(blk_start, t + 1, blk_kind)
                    role, sub, blk_kind = 1, 0, ""
                elif b"<|im_start|>user" in recent:
                    if blk_kind:
                        _index_closed_block(blk_start, t + 1, blk_kind)
                    role, sub, blk_start, blk_kind = 2, 0, t + 1, "usr"
                elif b"<|im_start|>tool" in recent:
                    if blk_kind:
                        _index_closed_block(blk_start, t + 1, blk_kind)
                    role, sub, blk_start, blk_kind = 4, 0, t + 1, "tr"
                elif b"<think>" in recent:
                    sub = 1
                    blk_start = t + 1
                    blk_kind = "th"
                elif b"</think>" in recent:
                    if blk_kind == "th" or (role == 0 and blk_start < t):
                        _index_closed_block(blk_start, t + 1, "th")
                    sub = 0
                    blk_kind = ""
                elif b"<tool_call>" in recent:
                    if blk_kind:
                        _index_closed_block(blk_start, t + 1, blk_kind)
                        blk_kind = ""
                    sub = 2
                    cursors.clear()
                elif b"</tool_call>" in recent:
                    sub = 0
                    cursors.clear()
                elif b"<tool_response>" in recent:
                    sub = 3
                    blk_start = t + 1
                    blk_kind = "tr"
                elif b"</tool_response>" in recent:
                    if blk_kind == "tr" or (role == 0 and blk_start < t):
                        _index_closed_block(blk_start, t + 1, "tr")
                    sub = 0
                    blk_kind = ""

        # 5. Query ONLY inside <tool_call> (sub==2) or unknown window-prefix before first tag (role==0, sub==0)
        if not (sub == 2 or (role == 0 and sub == 0)) or rel_t < 2:
            continue

        # 5a. Cursor predictions
        cur_map = {}
        best_streak = 0
        cur_top_tok = -1
        cur_top_st = 0
        for vid, npos, st, misses in cursors:
            if st < 2 or misses > 0:
                continue
            buf = ids_list if vid == 0 else esc_buf
            if npos < len(buf):
                tk = buf[npos]
                if 0 <= tk < V:
                    w = _exp(0.35 * (st if st < 20 else 20))
                    cur_map[tk] = cur_map.get(tk, 0.0) + w
                    if st > best_streak:
                        best_streak = st
                    if st > cur_top_st:
                        cur_top_st = st
                        cur_top_tok = tk

        # 5b. Multi-view longest-match PPM* (orders L>=3 unbounded, fallback L=2)
        qk2 = (ids_list[t - 1] << _SHIFT1) | tid
        qk3 = (ids_list[t - 2] << _SHIFT2) | qk2

        best_L = 0
        best_is_esc = 0.0
        matches = []  # (L, rank_rec, vid, next_tok, pos)
        new_seeds = []

        for vid, idx3, idx2, buf, min_idx in (
            (0, raw_idx3, raw_idx2, ids_list, doc_start),
            (1, esc_idx3, esc_idx2, esc_buf, 0),
        ):
            cands3 = idx3.get(qk3)
            if cands3:
                for rec_r, p in enumerate(reversed(cands3)):
                    tok_p = buf[p]
                    if tok_p < 0 or tok_p >= V:
                        continue
                    L = 3
                    pi = p - 4
                    ti = t - 3
                    while L < 64 and pi >= min_idx and ti >= doc_start and buf[pi] == ids_list[ti]:
                        L += 1
                        pi -= 1
                        ti -= 1
                    matches.append((L, rec_r, vid, tok_p, p))
                    if L > best_L or (L == best_L and vid == 0 and best_is_esc > 0.0):
                        best_L = L
                        best_is_esc = 1.0 if vid == 1 else 0.0
                    if L >= 4:
                        new_seeds.append((L, vid, p))
            elif best_L < 3:
                cands2 = idx2.get(qk2)
                if cands2:
                    for rec_r, p in enumerate(reversed(cands2)):
                        tok_p = buf[p]
                        if tok_p < 0 or tok_p >= V:
                            continue
                        matches.append((2, rec_r, vid, tok_p, p))
                        if 2 > best_L:
                            best_L = 2
                            best_is_esc = 1.0 if vid == 1 else 0.0

        # Seed top cursors from strong suffix matches (L>=4)
        if new_seeds:
            new_seeds.sort(reverse=True)
            exist = {(vid, npos) for vid, npos, _, _ in cursors}
            for L, vid, p in new_seeds[:3]:
                if (vid, p) not in exist:
                    cursors.append((vid, p, 4 if L >= 4 else L, 0))
                    exist.add((vid, p))
            if len(cursors) > 6:
                cursors = cursors[:6]

        if not cur_map and not matches:
            continue

        # Aggregate PPM* multi-candidate distribution around best_L
        ppm_map = {}
        top_set = set()
        n_hits = 0
        if best_L >= 2:
            L_cut = best_L - 2 if best_L >= 4 else best_L
            for L, rec_r, vid, tok_p, _ in matches:
                if L >= L_cut:
                    w = _exp(1.15 * (L - best_L) - 0.12 * rec_r)
                    ppm_map[tok_p] = ppm_map.get(tok_p, 0.0) + w
                    if L >= best_L - 1:
                        n_hits += 1
                    if L == best_L:
                        top_set.add(tok_p)
        is_det = 1.0 if (best_L >= 2 and len(top_set) == 1) else 0.0

        # Normalize cursor and PPM* distributions and pick top-K distinct candidates
        c_sum = sum(cur_map.values())
        p_sum = sum(ppm_map.values())
        if c_sum > 0.0:
            inv_c = 1.0 / c_sum
            for k in cur_map:
                cur_map[k] *= inv_c
        if p_sum > 0.0:
            inv_p = 1.0 / p_sum
            for k in ppm_map:
                ppm_map[k] *= inv_p

        ppm_top_tok = max(ppm_map.items(), key=lambda kv: kv[1])[0] if ppm_map else -1
        cur_agrees = 1.0 if (cur_top_tok >= 0 and cur_top_tok == ppm_top_tok) else 0.0

        # Merge candidate priorities so slot 0 is the strongest candidate
        union_toks = set(cur_map.keys()) | set(ppm_map.keys())
        ranked = sorted(
            union_toks,
            key=lambda tk: -(1.25 * cur_map.get(tk, 0.0) + ppm_map.get(tk, 0.0)),
        )[:K_CAND]

        cids = [0, 0, 0, 0]
        cw = [0.0, 0.0, 0.0, 0.0]
        pw = [0.0, 0.0, 0.0, 0.0]
        cw_tot = 0.0
        pw_tot = 0.0
        for j, tk in enumerate(ranked):
            cids[j] = tk
            vc = cur_map.get(tk, 0.0)
            vp = ppm_map.get(tk, 0.0)
            cw[j] = vc
            pw[j] = vp
            cw_tot += vc
            pw_tot += vp
        if cw_tot > 0.0:
            inv = 1.0 / cw_tot
            cw = [x * inv for x in cw]
        if pw_tot > 0.0:
            inv = 1.0 / pw_tot
            pw = [x * inv for x in pw]

        out_pos.append(t)
        out_cids.append(cids)
        out_cw.append(cw)
        out_pw.append(pw)
        out_feats.append([
            _log1p(best_L),
            is_det,
            _log1p(best_streak),
            1.0 if best_streak >= 2 else 0.0,
            best_is_esc,
            1.0 if best_L == 2 else 0.0,
            _log1p(n_hits),
            cur_agrees,
        ])

    if not out_pos:
        return _empty_scan()
    return {
        "pos_idx": np.asarray(out_pos, dtype=np.int64),
        "cand_ids": np.asarray(out_cids, dtype=np.int64),
        "cand_cur_w": np.asarray(out_cw, dtype=np.float32),
        "cand_ppm_w": np.asarray(out_pw, dtype=np.float32),
        "feats": np.asarray(out_feats, dtype=np.float32),
    }


def _empty_scan():
    return {
        "pos_idx": np.zeros(0, dtype=np.int64),
        "cand_ids": np.zeros((0, K_CAND), dtype=np.int64),
        "cand_cur_w": np.zeros((0, K_CAND), dtype=np.float32),
        "cand_ppm_w": np.zeros((0, K_CAND), dtype=np.float32),
        "feats": np.zeros((0, N_SCAN_FEATS), dtype=np.float32),
    }


def default_copy_gate_cfg() -> dict:
    """Sensible conservative fallback weights (overwritten by holdout calibration inside train.py)."""
    # Features: [log1p(L), is_det, log1p(streak), has_cur, is_esc, is_L2, log1p(n_hits), cur_agrees, top1_nn_logp, nn_ent]
    W = [
        [0.0] * N_GATE_FEATS,                                             # nn baseline
        [0.0, 0.2, 0.75, 0.5, 0.0, 0.0, 0.0, 0.35, 0.10, 0.55],           # cursor
        [0.65, 0.75, 0.0, 0.0, 0.0, -0.8, 0.15, 0.25, 0.10, 0.45],        # ppm
    ]
    b = [1.8, -1.6, -2.0]
    return {"enabled": False, "W": W, "b": b, "min_pi_nn": 0.015}


def _compute_gate_probs(
    feats_8: torch.Tensor,
    top1_nn_logp: torch.Tensor,
    nn_ent: torch.Tensor,
    W: torch.Tensor,
    b: torch.Tensor,
    min_pi_nn: float,
):
    """Computes strictly causal 3-way mixture weights `(pi_nn, pi_cur, pi_ppm)` of shape `[M]`."""
    X = torch.cat([feats_8, top1_nn_logp.unsqueeze(1), nn_ent.unsqueeze(1)], dim=1)  # [M, 10]
    g = X @ W.t() + b.unsqueeze(0)  # [M, 3]
    has_cur = feats_8[:, 3] > 0.5
    has_ppm = feats_8[:, 0] > 0.01
    neg_inf = torch.full_like(g[:, 0], -1e9)
    g1 = torch.where(has_cur, g[:, 1], neg_inf)
    g2 = torch.where(has_ppm, g[:, 2], neg_inf)
    g_masked = torch.stack([g[:, 0], g1, g2], dim=1)
    pi = F.softmax(g_masked, dim=-1)
    if min_pi_nn > 0.0:
        # Smooth floor on neural weight to prevent catastrophic loss spikes on unexpected edits
        pi_nn = pi[:, 0] * (1.0 - min_pi_nn) + min_pi_nn
        scale = (1.0 - min_pi_nn)
        pi_cur = pi[:, 1] * scale
        pi_ppm = pi[:, 2] * scale
    else:
        pi_nn, pi_cur, pi_ppm = pi[:, 0], pi[:, 1], pi[:, 2]
    return pi_nn, pi_cur, pi_ppm


def apply_copy_mixture(logits_2d: torch.Tensor, scan_out: dict, copy_cfg: dict) -> torch.Tensor:
    """Applies strictly causal row-wise 3-way neural + cursor + PPM* probability mixture in-place on `logits_2d [T, V]`.

    Guaranteed `causal_max_diff == 0.0`: each row `t` depends ONLY on `logits_2d[t]` and `scan_out` at `t`.
    """
    pos_np = scan_out["pos_idx"]
    M = len(pos_np)
    if M == 0 or not copy_cfg or not copy_cfg.get("enabled", False):
        return logits_2d

    dev = logits_2d.device
    pos_idx = torch.from_numpy(pos_np).to(device=dev, dtype=torch.long)
    cand_ids = torch.from_numpy(scan_out["cand_ids"]).to(device=dev, dtype=torch.long)
    cand_cw = torch.from_numpy(scan_out["cand_cur_w"]).to(device=dev, dtype=torch.float32)
    cand_pw = torch.from_numpy(scan_out["cand_ppm_w"]).to(device=dev, dtype=torch.float32)
    feats_8 = torch.from_numpy(scan_out["feats"]).to(device=dev, dtype=torch.float32)

    W = torch.tensor(copy_cfg["W"], dtype=torch.float32, device=dev)
    b = torch.tensor(copy_cfg["b"], dtype=torch.float32, device=dev)
    min_pi_nn = float(copy_cfg.get("min_pi_nn", 0.015))

    # Process in slices of <= 2048 rows to bound peak VRAM
    CHUNK = 2048
    for s in range(0, M, CHUNK):
        e = min(M, s + CHUNK)
        p_sl = pos_idx[s:e]
        c_ids = cand_ids[s:e]       # [m, 4]
        c_cw = cand_cw[s:e]         # [m, 4]
        c_pw = cand_pw[s:e]         # [m, 4]
        f8 = feats_8[s:e]           # [m, 8]

        z_sub = logits_2d.index_select(0, p_sl).float()
        log_p = F.log_softmax(z_sub, dim=-1)
        # Neural entropy & top-1 candidate log-prob (strictly causal)
        probs = torch.exp(log_p)
        nn_ent = -(probs * log_p).sum(dim=-1).clamp(0.0, 12.0)
        cand_logp = torch.gather(log_p, 1, c_ids)  # [m, 4]
        top1_logp = cand_logp[:, 0].clamp(-12.0, 0.0)

        pi_nn, pi_cur, pi_ppm = _compute_gate_probs(f8, top1_logp, nn_ent, W, b, min_pi_nn)
        log_pi_nn = torch.log(pi_nn.clamp(min=1e-8))

        # Base log-probs scaled by pi_nn
        log_mix = log_p + log_pi_nn.unsqueeze(1)

        # Sparse exact logaddexp on the <= 4 distinct candidate tokens
        copy_mass = pi_cur.unsqueeze(1) * c_cw + pi_ppm.unsqueeze(1) * c_pw  # [m, 4]
        has_mass = copy_mass > 1e-12
        log_copy = torch.log(copy_mass.clamp(min=1e-12))
        mixed_cand = torch.where(
            has_mass,
            torch.logaddexp(cand_logp + log_pi_nn.unsqueeze(1), log_copy),
            cand_logp + log_pi_nn.unsqueeze(1),
        )
        log_mix.scatter_(1, c_ids, mixed_cand)
        logits_2d.index_copy_(0, p_sl, log_mix.to(logits_2d.dtype))

    return logits_2d


def fit_copy_gate_on_samples(samples: list, device, steps: int = 180, lr: float = 0.06, min_pi_nn: float = 0.015):
    """Fits the 33-parameter 3-way mixture gate `(W, b)` by minimizing exact held-out `tool_args` NLL.

    `samples`: list of dicts collected strictly from held-out `/data/train` sessions, each with:
      - `feats_8`:      float32 [m, 8]
      - `top1_nn_logp`: float32 [m]
      - `nn_ent`:       float32 [m]
      - `tgt_nn_logp`:  float32 [m]     neural log P_nn(y_true)
      - `tgt_cur_w`:    float32 [m]     cursor prob on y_true (0 if y_true not in cand_ids)
      - `tgt_ppm_w`:    float32 [m]     PPM* prob on y_true (0 if y_true not in cand_ids)
      - `n_bytes`:      float           total arg bytes for BPB reporting
    Returns `(cfg, stats)`.
    """
    if not samples:
        return default_copy_gate_cfg(), {"status": "empty"}

    f8 = torch.cat([s["feats_8"] for s in samples], dim=0).to(device=device, dtype=torch.float32)
    t1 = torch.cat([s["top1_nn_logp"] for s in samples], dim=0).to(device=device, dtype=torch.float32)
    ent = torch.cat([s["nn_ent"] for s in samples], dim=0).to(device=device, dtype=torch.float32)
    tgt_lp = torch.cat([s["tgt_nn_logp"] for s in samples], dim=0).to(device=device, dtype=torch.float32)
    tgt_cw = torch.cat([s["tgt_cur_w"] for s in samples], dim=0).to(device=device, dtype=torch.float32)
    tgt_pw = torch.cat([s["tgt_ppm_w"] for s in samples], dim=0).to(device=device, dtype=torch.float32)
    total_bytes = float(sum(s["n_bytes"] for s in samples))
    M = f8.shape[0]
    if M < 64 or total_bytes <= 0:
        return default_copy_gate_cfg(), {"status": "too_few", "M": int(M)}

    ln2 = math.log(2.0)
    base_bits = float((-tgt_lp).double().sum().item() / ln2)

    init_cfg = default_copy_gate_cfg()
    W = torch.tensor(init_cfg["W"], dtype=torch.float32, device=device, requires_grad=True)
    b = torch.tensor(init_cfg["b"], dtype=torch.float32, device=device, requires_grad=True)

    opt = torch.optim.Adam([W, b], lr=lr)
    best_loss = float("inf")
    best_W = W.detach().clone()
    best_b = b.detach().clone()

    for step in range(steps):
        opt.zero_grad()
        pi_nn, pi_cur, pi_ppm = _compute_gate_probs(f8, t1, ent, W, b, min_pi_nn)
        log_nn_term = tgt_lp + torch.log(pi_nn.clamp(min=1e-8))
        copy_p = pi_cur * tgt_cw + pi_ppm * tgt_pw
        has_c = copy_p > 1e-12
        log_mix_tgt = torch.where(
            has_c,
            torch.logaddexp(log_nn_term, torch.log(copy_p.clamp(min=1e-12))),
            log_nn_term,
        )
        # Small L2 regularization on W to prevent overfitting
        nll = -log_mix_tgt.mean()
        reg = 1e-3 * (W * W).sum()
        loss = nll + reg
        loss.backward()
        opt.step()
        cur_nll = float(nll.item())
        if cur_nll < best_loss:
            best_loss = cur_nll
            best_W = W.detach().clone()
            best_b = b.detach().clone()

    with torch.no_grad():
        pi_nn, pi_cur, pi_ppm = _compute_gate_probs(f8, t1, ent, best_W, best_b, min_pi_nn)
        log_nn_term = tgt_lp + torch.log(pi_nn.clamp(min=1e-8))
        copy_p = pi_cur * tgt_cw + pi_ppm * tgt_pw
        has_c = copy_p > 1e-12
        log_mix_tgt = torch.where(
            has_c,
            torch.logaddexp(log_nn_term, torch.log(copy_p.clamp(min=1e-12))),
            log_nn_term,
        )
        mix_bits = float((-log_mix_tgt).double().sum().item() / ln2)

    gain_bpb = (base_bits - mix_bits) / total_bytes
    enabled = gain_bpb >= 0.00025
    cfg = {
        "enabled": bool(enabled),
        "W": [[round(float(x), 5) for x in row] for row in best_W.cpu().tolist()],
        "b": [round(float(x), 5) for x in best_b.cpu().tolist()],
        "min_pi_nn": float(min_pi_nn),
    }
    stats = {
        "status": "enabled" if enabled else "kept_disabled",
        "M_matched_arg_toks": int(M),
        "total_arg_bytes": int(round(total_bytes)),
        "gain_bpb": round(gain_bpb, 6),
        "mean_pi_nn": round(float(pi_nn.mean().item()), 4),
        "mean_pi_cur": round(float(pi_cur.mean().item()), 4),
        "mean_pi_ppm": round(float(pi_ppm.mean().item()), 4),
    }
    return cfg, stats
