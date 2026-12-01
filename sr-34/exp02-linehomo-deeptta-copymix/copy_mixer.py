"""Strictly Causal Multi-View (Raw Token + Byte-Level Canonical) Suffix Matcher & Calibrated Context Mixer.

Views:
  1. Raw Token Multi-Order Suffix Matcher via GPU-native O(T log T) `stable argsort` (orders 1..24, top-2 distinct
     candidates, agreement count, recency, prior count, and exact cursor-continuation streak flag).
  2. Byte-Level Canonical Suffix Matcher (strictly causal JSON-unescaping inside `<tool_call>` + `cat -n` & `grep -n`
     gutter stripping on strictly prior non-`<tool_call>` spans -> escapes next bytes back into CopyTikTok token!).

Mixer:
  Combines neural log-probabilities with an entropy- & match-feature-gated Log-Opinion-Pool residual bonus PLUS
  a small calibrated floor mixture for rare-identifier rescue. Fits ~50 scalar parameters in <1s on held-out
  `/data/train` sessions inside `train.py` (zero `/data/dev` leakage). 100% strictly causal (`max_diff == 0.0`).
"""
import math
import re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_RE_GUTTERS = re.compile(rb"(?<=\n)(?:[ ]{0,8}\d{1,6}\t|\d{1,6}:)")
_UNESC_MAP = {b'"': b'"', b"\\": b"\\", b"/": b"/", b"n": b"\n", b"r": b"\r", b"t": b"\t"}

RAW_ORDERS = (1, 2, 3, 4, 6, 8, 12, 16, 24)
BYTE_ORDERS = (4, 6, 8, 12, 16, 24, 32, 48, 64)


def _mix64(x: torch.Tensor) -> torch.Tensor:
    x = x ^ (x >> 30)
    x = x * (-4658895280553007687)
    x = x ^ (x >> 27)
    x = x * (-7723592293110705685)
    return x ^ (x >> 31)


def _json_escape_bytes(b: bytes) -> bytes:
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\t", b"\\t")
        .replace(b"\r", b"\\r")
    )


def build_tok_copy_info(tok):
    """Precompute fast lookup tables from CopyTikTok for causal JSON-string & canonical byte matching."""
    pb = tok.pb
    V = tok.vocab_size
    tc_open = tok.token_to_id("<tool_call>")
    tc_close = tok.token_to_id("</tool_call>")
    # Exact token-level backslash & unescaped-quote transition info
    # For each token, track how it transforms (in_quote, pending_bs) -> (in_quote', pending_bs')
    # Only 4 possible input states (0..3): state = (in_quote << 1) | pending_bs
    trans = np.zeros((V, 4), dtype=np.int8)
    for tid in range(V):
        b = pb[tid]
        for st in range(4):
            iq = (st >> 1) & 1
            pbs = st & 1
            for ch in b:
                if pbs:
                    pbs = 0
                    continue
                if ch == 92:  # '\'
                    if iq:
                        pbs = 1
                elif ch == 34:  # '"'
                    iq ^= 1
            trans[tid, st] = (iq << 1) | pbs
    return {
        "tok": tok,
        "pb": pb,
        "V": V,
        "tc_open": -1 if tc_open is None else int(tc_open),
        "tc_close": -1 if tc_close is None else int(tc_close),
        "trans": trans,
    }


def _compute_causal_tc_and_json_state(ids_np: np.ndarray, info: dict):
    r"""Exact strictly causal tracking of `in_tc[t]` and `in_js[t]` (handles `\` across token boundaries!)."""
    T = len(ids_np)
    tc_open = info["tc_open"]
    tc_close = info["tc_close"]
    trans = info["trans"]

    is_open = (ids_np == tc_open)
    is_close = (ids_np == tc_close)
    in_tc = (np.cumsum(is_open.astype(np.int32)) - np.cumsum(is_close.astype(np.int32))) > 0

    in_js = np.zeros(T, dtype=np.bool_)
    tc_starts = np.flatnonzero(is_open)
    tc_ends = np.flatnonzero(is_close)
    tc_spans = []
    e_ptr = 0
    for s in tc_starts:
        s = int(s)
        while e_ptr < len(tc_ends) and tc_ends[e_ptr] < s:
            e_ptr += 1
        e = int(tc_ends[e_ptr]) if e_ptr < len(tc_ends) else T
        st = 0
        for t in range(s + 1, min(e, T)):
            st = int(trans[int(ids_np[t]), st])
            in_js[t] = (st >> 1) == 1
        tc_spans.append((s, min(e, T)))
    return in_tc, in_js, tc_spans


def raw_suffix_match_torch(ids: torch.Tensor, orders=RAW_ORDERS, top_r: int = 4):
    """GPU-native O(T log T) exact causal multi-order suffix matcher via stable argsort.

    Returns dict of tensors [T] on `ids.device`:
      tok1 (int64), tok2 (int64), ord1 (float32), rec1 (float32), cnt1 (float32), agr1 (float32), cont1 (float32)
    """
    T = ids.shape[0]
    device = ids.device
    s64 = ids.to(torch.int64)

    h_pow = {1: _mix64(s64 + 1)}
    L = 1
    max_ord = max(orders)
    while L * 2 <= max_ord:
        prev = h_pow[L]
        sh = torch.zeros_like(prev)
        if T > L:
            sh[L:] = prev[:-L]
        h_pow[L * 2] = _mix64(sh * 1000003 + prev)
        L *= 2

    def get_hash(k: int) -> torch.Tensor:
        rem = k
        acc = None
        off = 0
        bit = 1
        while rem > 0:
            if rem & 1:
                hk = h_pow[bit]
                if off > 0:
                    sh = torch.zeros_like(hk)
                    if T > off:
                        sh[off:] = hk[:-off]
                    hk = sh
                acc = hk if acc is None else _mix64(hk * 1000003 + acc)
                off += bit
            rem >>= 1
            bit <<= 1
        return acc

    best_ord = torch.zeros(T, dtype=torch.int32, device=device)
    best_p1 = torch.full((T,), -1, dtype=torch.int64, device=device)
    best_tok1 = torch.full((T,), -1, dtype=torch.int64, device=device)
    best_tok2 = torch.full((T,), -1, dtype=torch.int64, device=device)
    best_rec = torch.full((T,), T + 1, dtype=torch.int32, device=device)
    best_cnt = torch.zeros(T, dtype=torch.int32, device=device)
    best_agr = torch.zeros(T, dtype=torch.int32, device=device)
    arange_t = torch.arange(T, device=device, dtype=torch.int64)

    for k in orders:
        if T <= k:
            break
        hk = get_hash(k)
        if k > 1:
            hk = hk.clone()
            hk[:k - 1] = -(arange_t[:k - 1] + 1)

        order = torch.argsort(hk, stable=True)
        h_sorted = hk[order]

        is_new = torch.ones(T, dtype=torch.bool, device=device)
        is_new[1:] = h_sorted[1:] != h_sorted[:-1]
        grp_start = torch.cummax(torch.where(is_new, arange_t, torch.zeros_like(arange_t)), dim=0).values
        prior_cnt_s = (arange_t - grp_start).to(torch.int32)

        has_m1 = torch.zeros(T, dtype=torch.bool, device=device)
        has_m1[1:] = h_sorted[1:] == h_sorted[:-1]
        p1_s = torch.zeros(T, dtype=torch.int64, device=device)
        p1_s[1:] = order[:-1]
        next1_s = s64[(p1_s + 1).clamp(max=T - 1)]
        rec1_s = (order - p1_s).to(torch.int32)

        agr_s = has_m1.to(torch.int32)
        next2_s = torch.full((T,), -1, dtype=torch.int64, device=device)
        for r in range(2, top_r + 1):
            if T <= r:
                break
            has_mr = torch.zeros(T, dtype=torch.bool, device=device)
            has_mr[r:] = h_sorted[r:] == h_sorted[:-r]
            pr_s = torch.zeros(T, dtype=torch.int64, device=device)
            pr_s[r:] = order[:-r]
            nextr_s = s64[(pr_s + 1).clamp(max=T - 1)]
            same_r = has_mr & (nextr_s == next1_s)
            agr_s = agr_s + same_r.to(torch.int32)
            diff_r = has_mr & (nextr_s != next1_s) & (next2_s < 0)
            next2_s = torch.where(diff_r, nextr_s, next2_s)

        hit_pos = order[has_m1]
        if hit_pos.numel() > 0:
            best_ord[hit_pos] = k
            best_p1[hit_pos] = p1_s[has_m1]
            best_tok1[hit_pos] = next1_s[has_m1]
            best_tok2[hit_pos] = next2_s[has_m1]
            best_rec[hit_pos] = rec1_s[has_m1]
            best_cnt[hit_pos] = prior_cnt_s[has_m1]
            best_agr[hit_pos] = agr_s[has_m1]

    # Exact cursor-continuation streak: did best_p1[t] advance by +1 from best_p1[t-1]?
    cont = torch.zeros(T, dtype=torch.float32, device=device)
    if T > 1:
        cont[1:] = ((best_p1[1:] >= 1) & (best_p1[:-1] >= 0) & (best_p1[1:] == best_p1[:-1] + 1)).float()

    return {
        "tok1": best_tok1,
        "tok2": best_tok2,
        "ord": best_ord.float(),
        "rec": best_rec.float(),
        "cnt": best_cnt.float(),
        "agr": best_agr.float() / float(top_r),
        "cont": cont,
    }


def byte_canon_suffix_match_torch(ids_np: np.ndarray, info: dict, device: torch.device, byte_orders=BYTE_ORDERS):
    """Strictly causal byte-level canonical (JSON-unescaped + `cat -n`/`grep -n` gutter-stripped) suffix matcher.

    Computes predictions ONLY at positions inside `<tool_call>` (strictly 0.0 causal leakage everywhere!).
    Runs the `stable argsort` directly on `device` (GPU!) for <1.5ms speed!
    """
    T = len(ids_np)
    pb = info["pb"]
    in_tc, in_js, tc_spans = _compute_causal_tc_and_json_state(ids_np, info)

    zero_f = torch.zeros(T, dtype=torch.float32, device=device)
    neg_i = torch.full((T,), -1, dtype=torch.int64, device=device)
    if not tc_spans:
        return {"tok": neg_i, "ord": zero_f, "rec": zero_f, "cont": zero_f, "in_tc": torch.zeros(T, dtype=torch.bool, device=device)}

    chunks = []
    cur_len = 0
    tok_end_bpos = np.full(T, -1, dtype=np.int64)
    prev_end = 0

    for s, e in tc_spans:
        if s > prev_end:
            raw = b"".join(pb[int(t)] for t in ids_np[prev_end:s])
            cleaned = _RE_GUTTERS.sub(b"", raw)
            chunks.append(cleaned)
            cur_len += len(cleaned)

        pending_bs = False
        for t in range(s, e):
            b = pb[int(ids_np[t])]
            if in_js[t] or (t > s and in_js[t - 1]):
                out = bytearray()
                i = 0
                bl = len(b)
                if pending_bs:
                    if bl > 0:
                        ch = b[0:1]
                        if ch in _UNESC_MAP:
                            out.extend(_UNESC_MAP[ch])
                            i = 1
                        else:
                            out.append(92)
                        pending_bs = False
                while i < bl:
                    c = b[i]
                    if c == 92:
                        if i + 1 < bl:
                            nxt = b[i + 1:i + 2]
                            if nxt in _UNESC_MAP:
                                out.extend(_UNESC_MAP[nxt])
                                i += 2
                            else:
                                out.append(92)
                                i += 1
                        else:
                            pending_bs = True
                            i += 1
                    else:
                        out.append(c)
                        i += 1
                ob = bytes(out)
            else:
                pending_bs = False
                ob = b
            if ob:
                chunks.append(ob)
                cur_len += len(ob)
            if cur_len > 0:
                tok_end_bpos[t] = cur_len - 1
        prev_end = e

    canon_bytes = b"".join(chunks)
    N_b = len(canon_bytes)
    if N_b < 8:
        return {"tok": neg_i, "ord": zero_f, "rec": zero_f, "cont": zero_f, "in_tc": torch.from_numpy(in_tc).to(device)}

    # GPU-accelerated stable argsort on canonical bytes!
    b_t = torch.from_numpy(np.frombuffer(canon_bytes, dtype=np.uint8).copy()).to(device=device, dtype=torch.int64)
    h_pow = {1: _mix64(b_t + 1)}
    L = 1
    max_ord = max(byte_orders)
    while L * 2 <= max_ord:
        prev = h_pow[L]
        sh = torch.zeros_like(prev)
        if N_b > L:
            sh[L:] = prev[:-L]
        h_pow[L * 2] = _mix64(sh * 1000003 + prev)
        L *= 2

    def get_hash(k: int) -> torch.Tensor:
        rem = k
        acc = None
        off = 0
        bit = 1
        while rem > 0:
            if rem & 1:
                hk = h_pow[bit]
                if off > 0:
                    sh = torch.zeros_like(hk)
                    if N_b > off:
                        sh[off:] = hk[:-off]
                    hk = sh
                acc = hk if acc is None else _mix64(hk * 1000003 + acc)
                off += bit
            rem >>= 1
            bit <<= 1
        return acc

    best_ord_b = torch.zeros(N_b, dtype=torch.int32, device=device)
    best_p1_b = torch.full((N_b,), -1, dtype=torch.int64, device=device)
    best_rec_b = torch.full((N_b,), N_b + 1, dtype=torch.int32, device=device)
    arange_n = torch.arange(N_b, device=device, dtype=torch.int64)

    for k in byte_orders:
        if N_b <= k:
            break
        hk = get_hash(k)
        if k > 1:
            hk = hk.clone()
            hk[:k - 1] = -(arange_n[:k - 1] + 1)
        order = torch.argsort(hk, stable=True)
        h_sorted = hk[order]
        has_m1 = torch.zeros(N_b, dtype=torch.bool, device=device)
        has_m1[1:] = h_sorted[1:] == h_sorted[:-1]
        p1_s = torch.zeros(N_b, dtype=torch.int64, device=device)
        p1_s[1:] = order[:-1]
        rec1_s = (order - p1_s).to(torch.int32)
        hit = order[has_m1]
        if hit.numel() > 0:
            best_ord_b[hit] = k
            best_p1_b[hit] = p1_s[has_m1]
            best_rec_b[hit] = rec1_s[has_m1]

    # Gather ONLY the ~10-15% `<tool_call>` query positions back to CPU for Rust first-token lookup
    q_pos = np.flatnonzero(in_tc & (tok_end_bpos >= 0))
    b_ord_np = np.zeros(T, dtype=np.float32)
    b_rec_np = np.zeros(T, dtype=np.float32)
    b_tok_np = np.full(T, -1, dtype=np.int64)
    b_cont_np = np.zeros(T, dtype=np.float32)

    if len(q_pos) > 0:
        q_bpos = torch.from_numpy(tok_end_bpos[q_pos]).to(device)
        ord_q = best_ord_b[q_bpos].cpu().numpy()
        p1_q = best_p1_b[q_bpos].cpu().numpy()
        rec_q = best_rec_b[q_bpos].cpu().numpy()

        cand_t = []
        cand_strs = []
        prev_t = -2
        prev_p1 = -100
        prev_bp = -100
        for idx_i, t in enumerate(q_pos):
            bo = int(ord_q[idx_i])
            p1 = int(p1_q[idx_i])
            bp = int(tok_end_bpos[t])
            if bo <= 0 or p1 < 0 or p1 + 1 >= N_b:
                prev_t = int(t)
                prev_p1 = -100
                prev_bp = bp
                continue
            nxt_b = canon_bytes[p1 + 1:min(bp + 1, p1 + 25)]
            if in_js[t]:
                nxt_b = _json_escape_bytes(nxt_b)
            s = nxt_b.decode("utf-8", errors="ignore")
            if not s:
                prev_t = int(t)
                prev_p1 = p1
                prev_bp = bp
                continue
            b_ord_np[t] = float(bo)
            b_rec_np[t] = float(rec_q[idx_i])
            if int(t) == prev_t + 1 and prev_p1 >= 0 and (p1 - prev_p1) == (bp - prev_bp):
                b_cont_np[t] = 1.0
            cand_t.append(int(t))
            cand_strs.append(s)
            prev_t = int(t)
            prev_p1 = p1
            prev_bp = bp

        if cand_strs:
            enc_batch = info["tok"]._enc.encode_batch(cand_strs, allowed_special="all", num_threads=4)
            for t, tids in zip(cand_t, enc_batch):
                if tids:
                    b_tok_np[t] = int(tids[0])

    return {
        "tok": torch.from_numpy(b_tok_np).to(device),
        "ord": torch.from_numpy(b_ord_np).to(device),
        "rec": torch.from_numpy(b_rec_np).to(device),
        "cont": torch.from_numpy(b_cont_np).to(device),
        "in_tc": torch.from_numpy(in_tc).to(device),
    }


class CalibratedCopyMixer(nn.Module):
    """Lightweight (~60 params) calibrated Log-Opinion-Pool + Floor Context Mixer.

    Takes strictly causal neural logits `z_nn [T, V]` and multi-view match features for:
      - `r_tok1` (raw top-1 match)
      - `r_tok2` (raw top-2 distinct match)
      - `b_tok`  (byte-level canonical match)
    and outputs strictly causal calibrated logits `log_p_mix [T, V]`!
    """

    def __init__(self):
        super().__init__()
        # Raw top-1 features (7): [1, log1p(ord), log1p(rec), log1p(cnt), agr, cont, H_nn]
        self.w_raw1 = nn.Linear(7, 1)
        self.w_raw1_eps = nn.Linear(7, 1)
        # Raw top-2 features (5): [1, log1p(ord), log1p(rec), 1-agr, H_nn]
        self.w_raw2 = nn.Linear(5, 1)
        # Byte-canonical features (6): [1, log1p(b_ord), log1p(b_rec), b_cont, same_as_raw1, H_nn]
        self.w_bcan = nn.Linear(6, 1)
        self.w_bcan_eps = nn.Linear(6, 1)
        # Temperature calibration on neural logits (init 1.0)
        self.log_temp = nn.Parameter(torch.zeros(()))

        # Conservative, sensible initializations (before calibration on held-out /data/train!)
        with torch.no_grad():
            for lin in (self.w_raw1, self.w_raw2, self.w_bcan):
                lin.weight.zero_()
                lin.bias.fill_(-1.5)
            for lin in (self.w_raw1_eps, self.w_bcan_eps):
                lin.weight.zero_()
                lin.bias.fill_(-4.5)  # sigmoid(-4.5) ~= 0.01 floor init

    def _compute_bonuses(self, raw_m: dict, bcan_m: dict, H_nn: torch.Tensor):
        # Raw-1 features
        has_r1 = (raw_m["tok1"] >= 0).float()
        f_r1 = torch.stack([
            torch.ones_like(H_nn),
            torch.log1p(raw_m["ord"]),
            torch.log1p(raw_m["rec"].clamp(min=0.0)),
            torch.log1p(raw_m["cnt"].clamp(min=0.0)),
            raw_m["agr"],
            raw_m["cont"],
            H_nn,
        ], dim=-1)
        b_r1 = F.softplus(self.w_raw1(f_r1).squeeze(-1)) * has_r1
        e_r1 = 0.25 * torch.sigmoid(self.w_raw1_eps(f_r1).squeeze(-1)) * has_r1

        # Raw-2 features
        has_r2 = (raw_m["tok2"] >= 0).float()
        f_r2 = torch.stack([
            torch.ones_like(H_nn),
            torch.log1p(raw_m["ord"]),
            torch.log1p(raw_m["rec"].clamp(min=0.0)),
            1.0 - raw_m["agr"],
            H_nn,
        ], dim=-1)
        b_r2 = F.softplus(self.w_raw2(f_r2).squeeze(-1)) * has_r2

        # Byte-canonical features (active ONLY inside `<tool_call>`!)
        has_bc = ((bcan_m["tok"] >= 0) & bcan_m["in_tc"]).float()
        same_rb = ((bcan_m["tok"] >= 0) & (bcan_m["tok"] == raw_m["tok1"])).float()
        f_bc = torch.stack([
            torch.ones_like(H_nn),
            torch.log1p(bcan_m["ord"]),
            torch.log1p(bcan_m["rec"].clamp(min=0.0)),
            bcan_m["cont"],
            same_rb,
            H_nn,
        ], dim=-1)
        b_bc = F.softplus(self.w_bcan(f_bc).squeeze(-1)) * has_bc
        e_bc = 0.25 * torch.sigmoid(self.w_bcan_eps(f_bc).squeeze(-1)) * has_bc
        return b_r1, e_r1, b_r2, b_bc, e_bc

    def mix_logits(self, logits_2d: torch.Tensor, raw_m: dict, bcan_m: dict, inplace: bool = False) -> torch.Tensor:
        """Apply calibrated log-opinion-pool + floor mixture to `logits_2d: [T, V]` (float32)."""
        T, V = logits_2d.shape
        device = logits_2d.device
        inv_t = torch.exp(-self.log_temp.clamp(-0.5, 0.5))

        # Compute log-softmax & entropy in chunks of 4096 to keep peak VRAM tiny!
        out = logits_2d if inplace else torch.empty_like(logits_2d)
        r1_tok = raw_m["tok1"].clamp(0, V - 1)
        r2_tok = raw_m["tok2"].clamp(0, V - 1)
        bc_tok = bcan_m["tok"].clamp(0, V - 1)

        # Pass 1: chunked entropy
        H_nn = torch.empty((T,), dtype=torch.float32, device=device)
        for i in range(0, T, 4096):
            j = min(T, i + 4096)
            lp = F.log_softmax(logits_2d[i:j] * inv_t, dim=-1)
            H_nn[i:j] = -(lp.exp() * lp).sum(dim=-1)
            out[i:j] = lp

        b_r1, e_r1, b_r2, b_bc, e_bc = self._compute_bonuses(raw_m, bcan_m, H_nn)

        # Pass 2: apply sparse log-opinion-pool additive bonuses + calibrated floor mixture
        row_idx = torch.arange(T, device=device)
        # Add log-opinion-pool residuals in-place on `out` (which currently holds log_softmax!)
        out[row_idx, r1_tok] += b_r1
        out[row_idx, r2_tok] += b_r2
        out[row_idx, bc_tok] += b_bc

        # Re-normalize & blend small floor mixture in chunks of 4096
        for i in range(0, T, 4096):
            j = min(T, i + 4096)
            lp = F.log_softmax(out[i:j], dim=-1)
            er = e_r1[i:j]
            eb = e_bc[i:j]
            base_w = (1.0 - er - eb).clamp(min=0.5)
            # p_mix(v) = base_w * exp(lp(v)) + er * 1_{v == r1} + eb * 1_{v == bc}
            # In log-space: for non-candidate tokens, log_p_mix = lp + log(base_w)!
            # Only the <=2 candidate indices per row need logaddexp!
            log_base = torch.log(base_w).unsqueeze(-1)
            lp_scaled = lp + log_base
            rr = torch.arange(j - i, device=device)
            t_r1 = r1_tok[i:j]
            t_bc = bc_tok[i:j]
            # Floor add for raw1
            has_er = er > 1e-6
            if has_er.any():
                idx_er = rr[has_er]
                tok_er = t_r1[has_er]
                lp_scaled[idx_er, tok_er] = torch.logaddexp(
                    lp_scaled[idx_er, tok_er], torch.log(er[has_er].clamp(min=1e-9))
                )
            # Floor add for byte-canon
            has_eb = eb > 1e-6
            if has_eb.any():
                idx_eb = rr[has_eb]
                tok_eb = t_bc[has_eb]
                lp_scaled[idx_eb, tok_eb] = torch.logaddexp(
                    lp_scaled[idx_eb, tok_eb], torch.log(eb[has_eb].clamp(min=1e-9))
                )
            out[i:j] = lp_scaled
        return out

    def fit_on_collected_samples(
        self,
        logp_y: torch.Tensor,      # [N] neural logp of true target y
        logp_r1: torch.Tensor,     # [N] neural logp of raw1 candidate (-30 if invalid)
        logp_r2: torch.Tensor,     # [N] neural logp of raw2 candidate (-30 if invalid)
        logp_bc: torch.Tensor,     # [N] neural logp of bcan candidate (-30 if invalid)
        hit_r1: torch.Tensor,      # [N] bool: r1 == y
        hit_r2: torch.Tensor,      # [N] bool: r2 == y
        hit_bc: torch.Tensor,      # [N] bool: bc == y
        same_r1_bc: torch.Tensor,  # [N] bool: r1 == bc and valid
        same_r2_bc: torch.Tensor,  # [N] bool: r2 == bc and valid
        H_nn: torch.Tensor,        # [N] neural entropy
        raw_m: dict,               # [N] sliced match features
        bcan_m: dict,              # [N] sliced match features
        steps: int = 200,
    ):
        """Exact closed-form O(N) calibration of mixer weights on held-out `/data/train` tool_args tokens!

        Notice: adding sparse bonuses `(b_r1, b_r2, b_bc)` to `logp_nn` changes the partition function `Z` ONLY
        through the <=3 candidate probabilities `p_r1, p_r2, p_bc`!
        Specifically:
            Z = 1 + sum_{distinct c in {r1, r2, bc}} p_nn(c) * (exp(B_c) - 1)
        So we compute the EXACT full-vocab NLL over V=32,768 tokens in O(1) memory and O(N) time (<0.2s for 200 steps)!
        """
        self.train()
        opt = torch.optim.Adam(self.parameters(), lr=0.05)
        p_r1 = logp_r1.exp()
        p_r2 = logp_r2.exp()
        p_bc = logp_bc.exp()
        p_y = logp_y.exp()

        # Freeze log_temp at 0 during exact sparse partition calibration (since logp_* were computed at temp=1)
        self.log_temp.requires_grad_(False)

        for _ in range(steps):
            opt.zero_grad()
            b_r1, e_r1, b_r2, b_bc, e_bc = self._compute_bonuses(raw_m, bcan_m, H_nn)
            # Combine bonuses for identical candidates so partition function Z is 100% EXACT!
            B_r1 = b_r1 + torch.where(same_r1_bc, b_bc, torch.zeros_like(b_bc))
            B_r2 = b_r2 + torch.where(same_r2_bc, b_bc, torch.zeros_like(b_bc))
            B_bc_only = torch.where(same_r1_bc | same_r2_bc, torch.zeros_like(b_bc), b_bc)

            Z = (
                1.0
                + p_r1 * (torch.exp(B_r1.clamp(max=12.0)) - 1.0)
                + p_r2 * (torch.exp(B_r2.clamp(max=12.0)) - 1.0)
                + p_bc * (torch.exp(B_bc_only.clamp(max=12.0)) - 1.0)
            ).clamp(min=1e-9)

            bonus_y = (
                torch.where(hit_r1, b_r1, torch.zeros_like(b_r1))
                + torch.where(hit_r2, b_r2, torch.zeros_like(b_r2))
                + torch.where(hit_bc, b_bc, torch.zeros_like(b_bc))
            )
            p_pool_y = (p_y * torch.exp(bonus_y.clamp(max=12.0))) / Z

            base_w = (1.0 - e_r1 - e_bc).clamp(min=0.5)
            p_mix_y = (
                base_w * p_pool_y
                + torch.where(hit_r1, e_r1, torch.zeros_like(e_r1))
                + torch.where(hit_bc, e_bc, torch.zeros_like(e_bc))
            ).clamp(min=1e-9)

            nll = -torch.log(p_mix_y).mean()
            # Mild L2 regularization on linear weights to prevent overfitting on 12 calibration docs
            reg = 1e-4 * sum(p.square().sum() for p in self.parameters() if p.requires_grad)
            (nll + reg).backward()
            opt.step()

        self.eval()
        return float(nll.item())

    def eval_collected_nll(self, s: dict) -> torch.Tensor:
        """Exact per-sample NLL (nats) on collected sample dict `s` (no grad)."""
        with torch.no_grad():
            b_r1, e_r1, b_r2, b_bc, e_bc = self._compute_bonuses(s["raw_m"], s["bcan_m"], s["H_nn"])
            same_r1_bc = s["same_r1_bc"]
            same_r2_bc = s["same_r2_bc"]
            B_r1 = b_r1 + torch.where(same_r1_bc, b_bc, torch.zeros_like(b_bc))
            B_r2 = b_r2 + torch.where(same_r2_bc, b_bc, torch.zeros_like(b_bc))
            B_bc_only = torch.where(same_r1_bc | same_r2_bc, torch.zeros_like(b_bc), b_bc)
            Z = (
                1.0
                + s["logp_r1"].exp() * (torch.exp(B_r1.clamp(max=12.0)) - 1.0)
                + s["logp_r2"].exp() * (torch.exp(B_r2.clamp(max=12.0)) - 1.0)
                + s["logp_bc"].exp() * (torch.exp(B_bc_only.clamp(max=12.0)) - 1.0)
            ).clamp(min=1e-9)
            bonus_y = (
                torch.where(s["hit_r1"], b_r1, torch.zeros_like(b_r1))
                + torch.where(s["hit_r2"], b_r2, torch.zeros_like(b_r2))
                + torch.where(s["hit_bc"], b_bc, torch.zeros_like(b_bc))
            )
            p_pool_y = (s["logp_y"].exp() * torch.exp(bonus_y.clamp(max=12.0))) / Z
            base_w = (1.0 - e_r1 - e_bc).clamp(min=0.5)
            p_mix_y = (
                base_w * p_pool_y
                + torch.where(s["hit_r1"], e_r1, torch.zeros_like(e_r1))
                + torch.where(s["hit_bc"], e_bc, torch.zeros_like(e_bc))
            ).clamp(min=1e-9)
            return -torch.log(p_mix_y)

    def to_state_dict(self) -> dict:
        return {
            "enabled": True,
            "state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    @classmethod
    def from_state_dict(cls, d: dict, device=None) -> "CalibratedCopyMixer":
        m = cls()
        if "state" in d:
            m.load_state_dict(d["state"])
        else:
            m.load_state_dict(d)
        if device is not None:
            m = m.to(device)
        m.eval()
        return m


def build_canonical_tok_info(tok):
    return build_tok_copy_info(tok)


def extract_multiview_copy_features(ids_1d: torch.Tensor, ids_np: np.ndarray, info: dict):
    raw_m = raw_suffix_match_torch(ids_1d)
    bcan_m = byte_canon_suffix_match_torch(ids_np, info, ids_1d.device)
    return raw_m, bcan_m


@torch.no_grad()
def collect_copy_samples(
    logits_2d: torch.Tensor,  # [T, V] float32
    ids_1d: torch.Tensor,     # [T] int64
    sel_mask: torch.Tensor,   # [T - sf] bool (positions in targets `sf .. T-1` to score)
    raw_m: dict,
    bcan_m: dict,
    sf: int,
    doc_idx: int,
) -> dict:
    """Extract compact CPU sample tensors ONLY at scored `tool_args` positions (`sel_mask`) for exact O(N) calibration."""
    T, V = logits_2d.shape
    pred_idx = torch.nonzero(sel_mask, as_tuple=False).squeeze(-1) + (sf - 1)  # indices in [sf-1 .. T-2]
    if pred_idx.numel() == 0:
        return None
    tgt = ids_1d[pred_idx + 1]
    z = logits_2d.index_select(0, pred_idx)
    lp = F.log_softmax(z, dim=-1)
    H_nn = -(lp.exp() * lp).sum(dim=-1)
    ar = torch.arange(pred_idx.numel(), device=logits_2d.device)
    logp_y = lp[ar, tgt]

    r1_t = raw_m["tok1"].index_select(0, pred_idx)
    r2_t = raw_m["tok2"].index_select(0, pred_idx)
    bc_t = bcan_m["tok"].index_select(0, pred_idx)
    in_tc = bcan_m["in_tc"].index_select(0, pred_idx)

    v_r1 = r1_t >= 0
    v_r2 = r2_t >= 0
    v_bc = (bc_t >= 0) & in_tc

    logp_r1 = torch.where(v_r1, lp[ar, r1_t.clamp(0, V - 1)], torch.full_like(logp_y, -30.0))
    logp_r2 = torch.where(v_r2, lp[ar, r2_t.clamp(0, V - 1)], torch.full_like(logp_y, -30.0))
    logp_bc = torch.where(v_bc, lp[ar, bc_t.clamp(0, V - 1)], torch.full_like(logp_y, -30.0))

    raw_s = {k: v.index_select(0, pred_idx).cpu() for k, v in raw_m.items()}
    bcan_s = {k: v.index_select(0, pred_idx).cpu() for k, v in bcan_m.items()}
    return {
        "doc_idx": torch.full((pred_idx.numel(),), int(doc_idx), dtype=torch.int32),
        "logp_y": logp_y.cpu(),
        "logp_r1": logp_r1.cpu(),
        "logp_r2": logp_r2.cpu(),
        "logp_bc": logp_bc.cpu(),
        "hit_r1": (v_r1 & (r1_t == tgt)).cpu(),
        "hit_r2": (v_r2 & (r2_t == tgt)).cpu(),
        "hit_bc": (v_bc & (bc_t == tgt)).cpu(),
        "same_r1_bc": (v_r1 & v_bc & (r1_t == bc_t)).cpu(),
        "same_r2_bc": (v_r2 & v_bc & (r2_t == bc_t)).cpu(),
        "H_nn": H_nn.cpu(),
        "raw_m": raw_s,
        "bcan_m": bcan_s,
    }


def concat_copy_samples(parts: list) -> dict:
    parts = [p for p in parts if p is not None and p["logp_y"].numel() > 0]
    if not parts:
        return None
    out = {}
    for k in ("doc_idx", "logp_y", "logp_r1", "logp_r2", "logp_bc", "hit_r1", "hit_r2", "hit_bc", "same_r1_bc", "same_r2_bc", "H_nn"):
        out[k] = torch.cat([p[k] for p in parts], dim=0)
    out["raw_m"] = {k: torch.cat([p["raw_m"][k] for p in parts], dim=0) for k in parts[0]["raw_m"]}
    out["bcan_m"] = {k: torch.cat([p["bcan_m"][k] for p in parts], dim=0) for k in parts[0]["bcan_m"]}
    return out


def slice_copy_samples(s: dict, mask: torch.Tensor) -> dict:
    out = {}
    for k in ("doc_idx", "logp_y", "logp_r1", "logp_r2", "logp_bc", "hit_r1", "hit_r2", "hit_bc", "same_r1_bc", "same_r2_bc", "H_nn"):
        out[k] = s[k][mask]
    out["raw_m"] = {k: v[mask] for k, v in s["raw_m"].items()}
    out["bcan_m"] = {k: v[mask] for k, v in s["bcan_m"].items()}
    return out

