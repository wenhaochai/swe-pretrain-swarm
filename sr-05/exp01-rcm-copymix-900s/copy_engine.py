"""Strictly causal 6-slot Canonical Transducer PPM* + Skip-Cursor + Corpus N-Gram Copy Engine.

Mathematical causality guarantee (`causal_max_diff == 0.0` bit-for-bit):
  1. Document boundaries at position `t` depend only on `ids[b, t-1] == eos_id` (`<= t-1`).
  2. Escape context `cur_mode[b, t]` is computed via `cummax` over `ids[b, seg_start..t]` (`<= t`).
  3. Predecessor lookup uses stable lexicographic sorting of `(key(x_{<=t}), idx)`. For any fixed prefix
     `x_{0..t}`, the contiguous block of elements strictly preceding `(key[t], t)` with equal key is
     `{p < t : key[p] == key[t]}` in exact increasing order of `p`, invariant to all `x_{>t}`.
  4. Every matched position `p` satisfies `p <= t - 1`, so its continuation token `ids[p + 1]` satisfies
     `p + 1 <= t` (never reads `> t`).
  5. Corpus n-gram lookup queries `(ids[t-2], ids[t-1], ids[t])` and `(ids[t-1], ids[t])` within the
     current document (`<= t`).
"""

import re
import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


_RE_GUTTER_BYTES = re.compile(rb"^([\r\n]+) *[0-9]{1,6}\t$")


def _unescape_once(b: bytes) -> bytes:
    out = bytearray()
    i = 0
    n = len(b)
    while i < n:
        if b[i] == 92 and i + 1 < n:
            nx = b[i + 1]
            if nx == 110:      # 'n'
                out.append(10)
                i += 2
                continue
            if nx == 114:      # 'r'
                out.append(13)
                i += 2
                continue
            if nx == 116:      # 't'
                out.append(9)
                i += 2
                continue
            if nx == 34:       # '"'
                out.append(34)
                i += 2
                continue
            if nx == 92:       # '\\'
                out.append(92)
                i += 2
                continue
        out.append(b[i])
        i += 1
    return bytes(out)


def _escape_once(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_tables(tok, vocab_size: int):
    """Builds purely vocabulary-derived canonicalization & RFC-8259 escape-conjugation tables."""
    V = int(vocab_size)
    pb = tok.pb
    mergeable = tok.mergeable_ranks
    special_ids = set(tok.special_tokens.values())

    canon_tok = np.arange(V, dtype=np.int32)
    esc_mode = np.zeros(V, dtype=np.int32)  # 0=neutral, 1=raw/gutter/special, 2=esc1, 3=esc2
    raw_bytes_of = [b""] * V
    canon_map = {}

    for idx in range(min(V, len(pb))):
        b = pb[idx]
        if idx in special_ids:
            esc_mode[idx] = 1
            continue
        if not b:
            continue
        m = _RE_GUTTER_BYTES.match(b)
        if m:
            g1 = m.group(1)
            rb = b"\n" if (g1 == b"\n" or g1 == b"\r\n") else g1
            esc_mode[idx] = 1
        elif b"\\\\n" in b or b"\\\\t" in b or b'\\\\"' in b or b"\\\\\\\\" in b:
            rb = _unescape_once(_unescape_once(b))
            esc_mode[idx] = 3
        elif b"\\n" in b or b"\\t" in b or b'\\"' in b or b"\\\\" in b:
            rb = _unescape_once(b)
            esc_mode[idx] = 2
        elif any(c in b for c in (9, 10, 13, 34)):
            rb = b
            esc_mode[idx] = 1
        else:
            rb = b
            esc_mode[idx] = 0
        raw_bytes_of[idx] = rb
        canon_tok[idx] = canon_map.setdefault(rb, idx)

    conj_table = np.repeat(np.arange(V, dtype=np.int32)[:, None], 4, axis=1)
    phi_conj = np.full(V, -1, dtype=np.int64)

    for idx in range(min(V, len(pb))):
        if idx in special_ids:
            continue
        rb = raw_bytes_of[idx]
        if not rb:
            continue
        e1 = _escape_once(rb)
        e2 = _escape_once(e1)
        id_r = mergeable.get(rb, -1)
        id_1 = mergeable.get(e1, -1)
        id_2 = mergeable.get(e2, -1)
        if id_r >= 0:
            conj_table[idx, 1] = id_r
        if id_1 >= 0:
            conj_table[idx, 2] = id_1
        if id_2 >= 0:
            conj_table[idx, 3] = id_2

        if esc_mode[idx] == 1 and id_1 >= 0 and id_1 != idx:
            phi_conj[idx] = id_1
        elif esc_mode[idx] == 2 and id_r >= 0 and id_r != idx:
            phi_conj[idx] = id_r
        elif esc_mode[idx] == 3 and id_1 >= 0 and id_1 != idx:
            phi_conj[idx] = id_1

    return canon_tok, esc_mode, conj_table, phi_conj


def hash_ngram_key3(t2: np.ndarray, t1: np.ndarray, t0: np.ndarray) -> np.ndarray:
    """Deterministic 62-bit positive integer key for 3-gram `(t2, t1, t0)`."""
    return ((np.int64(1) << 48)
            | ((t2.astype(np.int64) & 0xFFFF) << 32)
            | ((t1.astype(np.int64) & 0xFFFF) << 16)
            | (t0.astype(np.int64) & 0xFFFF))


def hash_ngram_key2(t1: np.ndarray, t0: np.ndarray) -> np.ndarray:
    """Deterministic 62-bit positive integer key for 2-gram `(t1, t0)`."""
    return ((np.int64(2) << 48)
            | ((t1.astype(np.int64) & 0xFFFF) << 16)
            | (t0.astype(np.int64) & 0xFFFF))


def build_empty_corpus_table(n_slots: int = 524288) -> dict:
    return {
        "n_slots": int(n_slots),
        "keys": torch.zeros(n_slots, dtype=torch.int64),
        "tok0": torch.zeros(n_slots, dtype=torch.int32),
        "tok1": torch.zeros(n_slots, dtype=torch.int32),
        "prob0": torch.zeros(n_slots, dtype=torch.float16),
        "prob1": torch.zeros(n_slots, dtype=torch.float16),
        "log_tot": torch.zeros(n_slots, dtype=torch.float16),
    }


def pack_corpus_ngram_table(counter_dict: dict, n_slots: int = 524288, min_count: float = 2.0) -> dict:
    """Packs `{key_i64: Counter({next_tok: weighted_cnt})}` into an open-addressed 4-probe GPU table."""
    assert (n_slots & (n_slots - 1)) == 0
    mask = n_slots - 1
    keys = np.zeros(n_slots, dtype=np.int64)
    tok0 = np.zeros(n_slots, dtype=np.int32)
    tok1 = np.zeros(n_slots, dtype=np.int32)
    prob0 = np.zeros(n_slots, dtype=np.float16)
    prob1 = np.zeros(n_slots, dtype=np.float16)
    log_tot = np.zeros(n_slots, dtype=np.float16)

    items = []
    for k, sub in counter_dict.items():
        if isinstance(sub, tuple):
            tot, t0_, c0_, t1_, c1_ = sub
            if tot >= min_count:
                items.append((float(tot), int(k), [(int(t0_), float(c0_))] + ([(int(t1_), float(c1_))] if t1_ >= 0 and c1_ > 0 else [])))
        else:
            tot = sum(sub.values())
            if tot >= min_count:
                items.append((float(tot), int(k), sub.most_common(2)))
    items.sort(key=lambda x: -x[0])

    for tot, k, mc in items[: int(n_slots * 0.78)]:
        h = (((int(k) * 11400714819323198485) & 0xFFFFFFFFFFFFFFFF) >> 45) & mask
        placed = False
        for pr in range(4):
            slot = (h + pr) & mask
            if keys[slot] == 0:
                keys[slot] = k
                t0, c0 = mc[0]
                tok0[slot] = int(t0)
                prob0[slot] = np.float16(min(0.999, (c0 + 0.25) / (tot + 1.0)))
                if len(mc) > 1 and mc[1][0] >= 0:
                    t1, c1 = mc[1]
                    tok1[slot] = int(t1)
                    prob1[slot] = np.float16(min(0.999, c1 / (tot + 1.0)))
                else:
                    tok1[slot] = -1
                    prob1[slot] = np.float16(0.0)
                log_tot[slot] = np.float16(min(10.0, np.log1p(tot) * 0.15))
                placed = True
                break
        if not placed:
            continue

    return {
        "n_slots": int(n_slots),
        "keys": torch.from_numpy(keys),
        "tok0": torch.from_numpy(tok0),
        "tok1": torch.from_numpy(tok1),
        "prob0": torch.from_numpy(prob0),
        "prob1": torch.from_numpy(prob1),
        "log_tot": torch.from_numpy(log_tot),
    }


if HAS_TRITON:
    @triton.jit
    def _ppm_candidates_triton_kernel(
        ids_ptr,          # [N] int64
        cw_ptr,           # [N] int32
        doc_pos_ptr,      # [N] int32
        cur_mode_ptr,     # [N] int32
        order2_ptr,       # [N] int64
        skey2_ptr,        # [N] int64
        inv_r2_ptr,       # [N] int32
        order_sk_ptr,     # [N] int64
        skey_sk_ptr,      # [N] int64
        inv_rsk_ptr,      # [N] int32
        conj_ptr,         # [V * 4] int32
        ckeys_ptr,        # [C_SLOTS] int64
        ctok0_ptr,        # [C_SLOTS] int32
        ctok1_ptr,        # [C_SLOTS] int32
        cprob0_ptr,       # [C_SLOTS] float16
        cprob1_ptr,        # [C_SLOTS] float16
        clogt_ptr,        # [C_SLOTS] float16
        cand_ids_ptr,     # [N * 6] int64
        cand_val_ptr,     # [N * 6] float32
        feats_ptr,        # [N * 16] bfloat16
        N,
        C_MASK: tl.constexpr,
        HAS_CORP: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        valid_lane = idx < N

        safe_idx = tl.where(valid_lane, idx, 0)
        dpos = tl.load(doc_pos_ptr + safe_idx, mask=valid_lane, other=0)
        cmode = tl.load(cur_mode_ptr + safe_idx, mask=valid_lane, other=1)
        cur_tok = tl.load(ids_ptr + safe_idx, mask=valid_lane, other=0).to(tl.int32)

        # 4 register slots for in-window PPM* + skip-cursor candidates
        c0 = tl.full([BLOCK], -1, dtype=tl.int32)
        c1 = tl.full([BLOCK], -1, dtype=tl.int32)
        c2 = tl.full([BLOCK], -1, dtype=tl.int32)
        c3 = tl.full([BLOCK], -1, dtype=tl.int32)
        w0 = tl.zeros([BLOCK], dtype=tl.float32)
        w1 = tl.zeros([BLOCK], dtype=tl.float32)
        w2 = tl.zeros([BLOCK], dtype=tl.float32)
        w3 = tl.zeros([BLOCK], dtype=tl.float32)

        best_k_can = tl.zeros([BLOCK], dtype=tl.int32)
        best_k_raw = tl.zeros([BLOCK], dtype=tl.int32)
        best_dist = tl.full([BLOCK], 32768, dtype=tl.int32)
        best_conj = tl.zeros([BLOCK], dtype=tl.float32)
        hit_count = tl.zeros([BLOCK], dtype=tl.int32)

        r2 = tl.load(inv_r2_ptr + safe_idx, mask=valid_lane, other=0)
        my_k2 = tl.load(skey2_ptr + r2, mask=valid_lane, other=-999999)
        can_2gram = valid_lane & (dpos >= 1) & (my_k2 >= 0)

        # Scan up to 24 most recent exact 2-gram canonical matches p < idx
        for m in range(1, 25):
            rm = r2 - m
            ok_m = can_2gram & (rm >= 0)
            sk_m = tl.load(skey2_ptr + tl.maximum(rm, 0), mask=ok_m, other=-888888)
            match_m = ok_m & (sk_m == my_k2)
            p = tl.load(order2_ptr + tl.maximum(rm, 0), mask=match_m, other=0).to(tl.int32)
            p_dpos = tl.load(doc_pos_ptr + p, mask=match_m, other=0)
            max_back = tl.minimum(dpos, p_dpos) + 1  # max suffix length available

            # Compare backward k = 2 .. 31
            k_can = tl.where(match_m, 2, 0)
            still = match_m & (max_back > 2)
            for k in range(2, 32):
                chk = still & (k < max_back)
                ci = tl.load(cw_ptr + tl.maximum(safe_idx - k, 0), mask=chk, other=-1)
                cp = tl.load(cw_ptr + tl.maximum(p - k, 0), mask=chk, other=-2)
                eq = chk & (ci == cp)
                k_can = tl.where(eq, k + 1, k_can)
                still = eq

            # Raw match check up to 16
            k_raw = tl.zeros([BLOCK], dtype=tl.int32)
            still_r = match_m
            for kr in range(0, 16):
                chk_r = still_r & (kr < k_can)
                ri = tl.load(ids_ptr + tl.maximum(safe_idx - kr, 0), mask=chk_r, other=-1).to(tl.int32)
                rp = tl.load(ids_ptr + tl.maximum(p - kr, 0), mask=chk_r, other=-2).to(tl.int32)
                eq_r = chk_r & (ri == rp)
                k_raw = tl.where(eq_r, kr + 1, k_raw)
                still_r = eq_r

            # Strictly causal next token: p <= idx - 1 => p + 1 <= idx!
            raw_next = tl.load(ids_ptr + tl.minimum(p + 1, safe_idx), mask=match_m, other=0).to(tl.int32)
            conj_next = tl.load(conj_ptr + raw_next * 4 + cmode, mask=match_m, other=0)
            cand_tok = tl.where(cmode > 0, conj_next, raw_next)

            dist = safe_idx - p
            kc_cap = tl.minimum(k_can, 24).to(tl.float32)
            kr_cap = tl.minimum(k_raw, 16).to(tl.float32)
            wt = tl.where(
                match_m,
                tl.exp(0.62 * kc_cap + 0.22 * kr_cap - 0.10 * tl.log(1.0 + dist.to(tl.float32))),
                0.0,
            )

            is_better = match_m & (k_can > best_k_can)
            best_k_can = tl.where(is_better, k_can, best_k_can)
            best_k_raw = tl.where(is_better, k_raw, best_k_raw)
            best_dist = tl.where(is_better, dist, best_dist)
            best_conj = tl.where(is_better, tl.where(cand_tok != raw_next, 1.0, 0.0), best_conj)
            hit_count = tl.where(match_m, hit_count + 1, hit_count)

            # Accumulate into 4 distinct candidate registers (c0..c3)
            m0 = match_m & (c0 == cand_tok)
            m1 = match_m & (~m0) & (c1 == cand_tok)
            m2 = match_m & (~m0) & (~m1) & (c2 == cand_tok)
            m3 = match_m & (~m0) & (~m1) & (~m2) & (c3 == cand_tok)
            unplaced = match_m & (~m0) & (~m1) & (~m2) & (~m3)

            w0 = tl.where(m0, w0 + wt, w0)
            w1 = tl.where(m1, w1 + wt, w1)
            w2 = tl.where(m2, w2 + wt, w2)
            w3 = tl.where(m3, w3 + wt, w3)

            e0 = unplaced & (c0 < 0)
            e1 = unplaced & (~e0) & (c1 < 0)
            e2 = unplaced & (~e0) & (~e1) & (c2 < 0)
            e3 = unplaced & (~e0) & (~e1) & (~e2) & (c3 < 0)
            full_u = unplaced & (~e0) & (~e1) & (~e2) & (~e3)
            min_w = tl.minimum(tl.minimum(w0, w1), tl.minimum(w2, w3))
            can_rep = full_u & (wt > min_w)
            r0 = can_rep & (w0 == min_w)
            r1 = can_rep & (~r0) & (w1 == min_w)
            r2_slot = can_rep & (~r0) & (~r1) & (w2 == min_w)
            r3 = can_rep & (~r0) & (~r1) & (~r2_slot)

            c0 = tl.where(e0 | r0, cand_tok, c0)
            w0 = tl.where(e0 | r0, wt, w0)
            c1 = tl.where(e1 | r1, cand_tok, c1)
            w1 = tl.where(e1 | r1, wt, w1)
            c2 = tl.where(e2 | r2_slot, cand_tok, c2)
            w2 = tl.where(e2 | r2_slot, wt, w2)
            c3 = tl.where(e3 | r3, cand_tok, c3)
            w3 = tl.where(e3 | r3, wt, w3)

        # Skip-2 edit realignment scan (when contiguous match is short: best_k_can < 5)
        rsk = tl.load(inv_rsk_ptr + safe_idx, mask=valid_lane, other=0)
        my_ksk = tl.load(skey_sk_ptr + rsk, mask=valid_lane, other=-999999)
        can_skip = valid_lane & (dpos >= 3) & (my_ksk >= 0) & (best_k_can < 5)
        skip_hit = tl.zeros([BLOCK], dtype=tl.float32)

        for ms in range(1, 7):
            rms = rsk - ms
            ok_s = can_skip & (rms >= 0)
            sk_s = tl.load(skey_sk_ptr + tl.maximum(rms, 0), mask=ok_s, other=-888888)
            match_s = ok_s & (sk_s == my_ksk)
            ps = tl.load(order_sk_ptr + tl.maximum(rms, 0), mask=match_s, other=0).to(tl.int32)
            raw_ns = tl.load(ids_ptr + tl.minimum(ps + 1, safe_idx), mask=match_s, other=0).to(tl.int32)
            conj_ns = tl.load(conj_ptr + raw_ns * 4 + cmode, mask=match_s, other=0)
            cand_s = tl.where(cmode > 0, conj_ns, raw_ns)
            wts = tl.where(match_s, 2.2 / (1.0 + 0.005 * (safe_idx - ps).to(tl.float32)), 0.0)
            skip_hit = tl.where(match_s, 1.0, skip_hit)

            m0 = match_s & (c0 == cand_s)
            m1 = match_s & (~m0) & (c1 == cand_s)
            m2 = match_s & (~m0) & (~m1) & (c2 == cand_s)
            m3 = match_s & (~m0) & (~m1) & (~m2) & (c3 == cand_s)
            unp = match_s & (~m0) & (~m1) & (~m2) & (~m3)
            w0 = tl.where(m0, w0 + wts, w0)
            w1 = tl.where(m1, w1 + wts, w1)
            w2 = tl.where(m2, w2 + wts, w2)
            w3 = tl.where(m3, w3 + wts, w3)
            e0 = unp & (c0 < 0)
            e1 = unp & (~e0) & (c1 < 0)
            e2 = unp & (~e0) & (~e1) & (c2 < 0)
            e3 = unp & (~e0) & (~e1) & (~e2) & ((c3 < 0) | (wts > w3))
            c0 = tl.where(e0, cand_s, c0); w0 = tl.where(e0, wts, w0)
            c1 = tl.where(e1, cand_s, c1); w1 = tl.where(e1, wts, w1)
            c2 = tl.where(e2, cand_s, c2); w2 = tl.where(e2, wts, w2)
            c3 = tl.where(e3, cand_s, c3); w3 = tl.where(e3, wts, w3)

        # Sorting network on (w0..w3, c0..c3) descending
        sw = w1 > w0
        t_w = tl.where(sw, w0, w1); w0 = tl.where(sw, w1, w0); w1 = t_w
        t_c = tl.where(sw, c0, c1); c0 = tl.where(sw, c1, c0); c1 = t_c
        sw = w3 > w2
        t_w = tl.where(sw, w2, w3); w2 = tl.where(sw, w3, w2); w3 = t_w
        t_c = tl.where(sw, c2, c3); c2 = tl.where(sw, c3, c2); c3 = t_c
        sw = w2 > w0
        t_w = tl.where(sw, w0, w2); w0 = tl.where(sw, w2, w0); w2 = t_w
        t_c = tl.where(sw, c0, c2); c0 = tl.where(sw, c2, c0); c2 = t_c
        sw = w3 > w1
        t_w = tl.where(sw, w1, w3); w1 = tl.where(sw, w3, w1); w3 = t_w
        t_c = tl.where(sw, c1, c3); c1 = tl.where(sw, c3, c1); c3 = t_c
        sw = w2 > w1
        t_w = tl.where(sw, w1, w2); w1 = tl.where(sw, w2, w1); w2 = t_w
        t_c = tl.where(sw, c1, c2); c1 = tl.where(sw, c2, c1); c2 = t_c

        w_sum = w0 + w1 + w2 + w3 + 1e-6
        p0 = tl.where(c0 >= 0, w0 / w_sum, 0.0)
        p1 = tl.where(c1 >= 0, w1 / w_sum, 0.0)
        p2 = tl.where(c2 >= 0, w2 / w_sum, 0.0)
        p3 = tl.where(c3 >= 0, w3 / w_sum, 0.0)

        # Slots 4 & 5: Corpus 3-gram (with 2-gram fallback) lookup
        c4 = tl.full([BLOCK], -1, dtype=tl.int32)
        c5 = tl.full([BLOCK], -1, dtype=tl.int32)
        cp0 = tl.zeros([BLOCK], dtype=tl.float32)
        cp1 = tl.zeros([BLOCK], dtype=tl.float32)
        clt = tl.zeros([BLOCK], dtype=tl.float32)

        if HAS_CORP:
            t_m1 = tl.load(ids_ptr + tl.maximum(safe_idx - 1, 0), mask=valid_lane & (dpos >= 1), other=0).to(tl.int64)
            t_m2 = tl.load(ids_ptr + tl.maximum(safe_idx - 2, 0), mask=valid_lane & (dpos >= 2), other=0).to(tl.int64)
            t_m0 = cur_tok.to(tl.int64)

            k3 = ((tl.full([BLOCK], 1, dtype=tl.int64) << 48)
                  | ((t_m2 & 0xFFFF) << 32) | ((t_m1 & 0xFFFF) << 16) | (t_m0 & 0xFFFF))
            h3 = (((k3.to(tl.uint64) * tl.full([BLOCK], 11400714819323198485, dtype=tl.uint64)) >> 45).to(tl.int32)) & C_MASK
            found3 = tl.zeros([BLOCK], dtype=tl.int1)
            for pr in range(4):
                sl = (h3 + pr) & C_MASK
                q_ok = valid_lane & (dpos >= 2) & (~found3)
                kk = tl.load(ckeys_ptr + sl, mask=q_ok, other=-1)
                hit3 = q_ok & (kk == k3)
                c4 = tl.where(hit3, tl.load(ctok0_ptr + sl, mask=hit3, other=-1), c4)
                c5 = tl.where(hit3, tl.load(ctok1_ptr + sl, mask=hit3, other=-1), c5)
                cp0 = tl.where(hit3, tl.load(cprob0_ptr + sl, mask=hit3, other=0.0).to(tl.float32), cp0)
                cp1 = tl.where(hit3, tl.load(cprob1_ptr + sl, mask=hit3, other=0.0).to(tl.float32), cp1)
                clt = tl.where(hit3, tl.load(clogt_ptr + sl, mask=hit3, other=0.0).to(tl.float32), clt)
                found3 = found3 | hit3

            # 2-gram fallback when 3-gram missed
            k2c = ((tl.full([BLOCK], 2, dtype=tl.int64) << 48)
                   | ((t_m1 & 0xFFFF) << 16) | (t_m0 & 0xFFFF))
            h2c = (((k2c.to(tl.uint64) * tl.full([BLOCK], 11400714819323198485, dtype=tl.uint64)) >> 45).to(tl.int32)) & C_MASK
            found2 = found3
            for pr in range(4):
                sl = (h2c + pr) & C_MASK
                q_ok = valid_lane & (dpos >= 1) & (~found2)
                kk = tl.load(ckeys_ptr + sl, mask=q_ok, other=-1)
                hit2 = q_ok & (kk == k2c)
                c4 = tl.where(hit2, tl.load(ctok0_ptr + sl, mask=hit2, other=-1), c4)
                c5 = tl.where(hit2, tl.load(ctok1_ptr + sl, mask=hit2, other=-1), c5)
                cp0 = tl.where(hit2, tl.load(cprob0_ptr + sl, mask=hit2, other=0.0).to(tl.float32) * 0.7, cp0)
                cp1 = tl.where(hit2, tl.load(cprob1_ptr + sl, mask=hit2, other=0.0).to(tl.float32) * 0.7, cp1)
                clt = tl.where(hit2, tl.load(clogt_ptr + sl, mask=hit2, other=0.0).to(tl.float32) * 0.7, clt)
                found2 = found2 | hit2

            # Deduplicate c4, c5 against c0..c3 so all 6 valid slots are strictly distinct!
            dup4 = (c4 == c0) | (c4 == c1) | (c4 == c2) | (c4 == c3)
            c4 = tl.where(dup4, -1, c4)
            dup5 = (c5 == c0) | (c5 == c1) | (c5 == c2) | (c5 == c3) | (c5 == c4)
            c5 = tl.where(dup5, -1, c5)

        v0 = tl.where(c0 >= 0, 1.0, 0.0)
        v1 = tl.where(c1 >= 0, 1.0, 0.0)
        v2 = tl.where(c2 >= 0, 1.0, 0.0)
        v3 = tl.where(c3 >= 0, 1.0, 0.0)
        v4 = tl.where(c4 >= 0, 1.0, 0.0)
        v5 = tl.where(c5 >= 0, 1.0, 0.0)

        # Safe token IDs for embedding / scatter_add (masked by cand_valid when invalid)
        o0 = tl.where(c0 >= 0, c0, cur_tok).to(tl.int64)
        o1 = tl.where(c1 >= 0, c1, cur_tok).to(tl.int64)
        o2 = tl.where(c2 >= 0, c2, cur_tok).to(tl.int64)
        o3 = tl.where(c3 >= 0, c3, cur_tok).to(tl.int64)
        o4 = tl.where(c4 >= 0, c4, cur_tok).to(tl.int64)
        o5 = tl.where(c5 >= 0, c5, cur_tok).to(tl.int64)

        base6 = safe_idx * 6
        tl.store(cand_ids_ptr + base6 + 0, o0, mask=valid_lane)
        tl.store(cand_ids_ptr + base6 + 1, o1, mask=valid_lane)
        tl.store(cand_ids_ptr + base6 + 2, o2, mask=valid_lane)
        tl.store(cand_ids_ptr + base6 + 3, o3, mask=valid_lane)
        tl.store(cand_ids_ptr + base6 + 4, o4, mask=valid_lane)
        tl.store(cand_ids_ptr + base6 + 5, o5, mask=valid_lane)

        tl.store(cand_val_ptr + base6 + 0, v0, mask=valid_lane)
        tl.store(cand_val_ptr + base6 + 1, v1, mask=valid_lane)
        tl.store(cand_val_ptr + base6 + 2, v2, mask=valid_lane)
        tl.store(cand_val_ptr + base6 + 3, v3, mask=valid_lane)
        tl.store(cand_val_ptr + base6 + 4, v4, mask=valid_lane)
        tl.store(cand_val_ptr + base6 + 5, v5, mask=valid_lane)

        f0 = tl.log(1.0 + best_k_can.to(tl.float32)) * 0.28
        f1 = tl.log(1.0 + best_k_raw.to(tl.float32)) * 0.28
        f6 = tl.log(1.0 + hit_count.to(tl.float32)) * 0.30
        f7 = tl.where(best_k_can > 0, 1.0 / (1.0 + 0.005 * best_dist.to(tl.float32)), 0.0)
        f13 = tl.where(cmode == 1, 1.0, 0.0)
        f14 = tl.where(cmode == 2, 1.0, 0.0)
        f15 = tl.where(cmode == 3, 1.0, 0.0)

        base16 = safe_idx * 16
        tl.store(feats_ptr + base16 + 0, f0.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 1, f1.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 2, p0.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 3, p1.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 4, p2.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 5, p3.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 6, f6.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 7, f7.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 8, best_conj.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 9, skip_hit.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 10, cp0.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 11, cp1.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 12, clt.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 13, f13.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 14, f14.to(tl.bfloat16), mask=valid_lane)
        tl.store(feats_ptr + base16 + 15, f15.to(tl.bfloat16), mask=valid_lane)


def _ppm_candidates_cpu_reference(
    ids_flat: torch.Tensor,
    cw: torch.Tensor,
    doc_pos: torch.Tensor,
    cur_mode: torch.Tensor,
    order2: torch.Tensor,
    skey2: torch.Tensor,
    inv_r2: torch.Tensor,
    order_sk: torch.Tensor,
    skey_sk: torch.Tensor,
    inv_rsk: torch.Tensor,
    conj_table_2d: np.ndarray,
    corp_tbl: dict | None,
):
    """Exact CPU mirror of `_ppm_candidates_triton_kernel` for local CPU verification & causal_check."""
    N = int(ids_flat.numel())
    ids_np = ids_flat.cpu().numpy()
    cw_np = cw.cpu().numpy()
    dpos_np = doc_pos.cpu().numpy()
    cm_np = cur_mode.cpu().numpy()
    ord2_np = order2.cpu().numpy()
    sk2_np = skey2.cpu().numpy()
    ir2_np = inv_r2.cpu().numpy()
    ord_s_np = order_sk.cpu().numpy()
    sk_s_np = skey_sk.cpu().numpy()
    irs_np = inv_rsk.cpu().numpy()

    has_corp = corp_tbl is not None and int(corp_tbl["n_slots"]) > 0
    if has_corp:
        c_mask = int(corp_tbl["n_slots"]) - 1
        ckeys = corp_tbl["keys"].cpu().numpy()
        ctok0 = corp_tbl["tok0"].cpu().numpy()
        ctok1 = corp_tbl["tok1"].cpu().numpy()
        cprob0 = corp_tbl["prob0"].cpu().numpy().astype(np.float32)
        cprob1 = corp_tbl["prob1"].cpu().numpy().astype(np.float32)
        clogt = corp_tbl["log_tot"].cpu().numpy().astype(np.float32)
        MULT = np.uint64(11400714819323198485)
        MASK64 = np.uint64(0xFFFFFFFFFFFFFFFF)

    cand_ids = np.empty((N, 6), dtype=np.int64)
    cand_val = np.zeros((N, 6), dtype=np.float32)
    feats = np.zeros((N, 16), dtype=np.float32)

    for idx in range(N):
        dp = int(dpos_np[idx])
        cm = int(cm_np[idx])
        cur_t = int(ids_np[idx])
        cand_ids[idx, :] = cur_t

        scores = {}
        best_kc = 0
        best_kr = 0
        best_dist = 32768
        best_conj = 0.0
        hits = 0

        r2 = int(ir2_np[idx])
        mk2 = int(sk2_np[r2])
        if dp >= 1 and mk2 >= 0:
            for m in range(1, 25):
                rm = r2 - m
                if rm < 0 or int(sk2_np[rm]) != mk2:
                    break
                p = int(ord2_np[rm])
                p_dp = int(dpos_np[p])
                max_b = min(dp, p_dp) + 1
                kc = 2
                while kc < 32 and kc < max_b and cw_np[idx - kc] == cw_np[p - kc]:
                    kc += 1
                kr = 0
                while kr < 16 and kr < kc and ids_np[idx - kr] == ids_np[p - kr]:
                    kr += 1
                raw_nx = int(ids_np[p + 1])
                cand_t = int(conj_table_2d[raw_nx, cm]) if cm > 0 else raw_nx
                dist = idx - p
                wt = float(np.exp(0.62 * min(kc, 24) + 0.22 * min(kr, 16) - 0.10 * np.log1p(dist)))
                scores[cand_t] = scores.get(cand_t, 0.0) + wt
                hits += 1
                if kc > best_kc:
                    best_kc = kc
                    best_kr = kr
                    best_dist = dist
                    best_conj = 1.0 if cand_t != raw_nx else 0.0

        skip_hit = 0.0
        if dp >= 3 and best_kc < 5:
            rsk = int(irs_np[idx])
            mksk = int(sk_s_np[rsk])
            if mksk >= 0:
                for ms in range(1, 7):
                    rms = rsk - ms
                    if rms < 0 or int(sk_s_np[rms]) != mksk:
                        break
                    ps = int(ord_s_np[rms])
                    raw_ns = int(ids_np[ps + 1])
                    cand_s = int(conj_table_2d[raw_ns, cm]) if cm > 0 else raw_ns
                    wts = 2.2 / (1.0 + 0.005 * (idx - ps))
                    scores[cand_s] = scores.get(cand_s, 0.0) + wts
                    skip_hit = 1.0

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:4]
        w_sum = sum(v for _, v in ranked) + 1e-6
        chosen_set = set()
        for s_i, (ct, wt) in enumerate(ranked):
            cand_ids[idx, s_i] = ct
            cand_val[idx, s_i] = 1.0
            feats[idx, 2 + s_i] = wt / w_sum
            chosen_set.add(ct)

        cp0 = 0.0
        cp1 = 0.0
        clt = 0.0
        if has_corp and dp >= 1:
            c4 = -1
            c5 = -1
            found = False
            if dp >= 2:
                k3 = int((1 << 48) | ((int(ids_np[idx - 2]) & 0xFFFF) << 32)
                         | ((int(ids_np[idx - 1]) & 0xFFFF) << 16) | (cur_t & 0xFFFF))
                h3 = (((k3 * 11400714819323198485) & 0xFFFFFFFFFFFFFFFF) >> 45) & c_mask
                for pr in range(4):
                    sl = (h3 + pr) & c_mask
                    if int(ckeys[sl]) == k3:
                        c4, c5 = int(ctok0[sl]), int(ctok1[sl])
                        cp0, cp1, clt = float(cprob0[sl]), float(cprob1[sl]), float(clogt[sl])
                        found = True
                        break
            if not found:
                k2c = int((2 << 48) | ((int(ids_np[idx - 1]) & 0xFFFF) << 16) | (cur_t & 0xFFFF))
                h2c = (((k2c * 11400714819323198485) & 0xFFFFFFFFFFFFFFFF) >> 45) & c_mask
                for pr in range(4):
                    sl = (h2c + pr) & c_mask
                    if int(ckeys[sl]) == k2c:
                        c4, c5 = int(ctok0[sl]), int(ctok1[sl])
                        cp0, cp1, clt = float(cprob0[sl]) * 0.7, float(cprob1[sl]) * 0.7, float(clogt[sl]) * 0.7
                        break
            if c4 >= 0 and c4 not in chosen_set:
                cand_ids[idx, 4] = c4
                cand_val[idx, 4] = 1.0
                chosen_set.add(c4)
            if c5 >= 0 and c5 not in chosen_set:
                cand_ids[idx, 5] = c5
                cand_val[idx, 5] = 1.0

        feats[idx, 0] = np.log1p(best_kc) * 0.28
        feats[idx, 1] = np.log1p(best_kr) * 0.28
        feats[idx, 6] = np.log1p(hits) * 0.30
        feats[idx, 7] = (1.0 / (1.0 + 0.005 * best_dist)) if best_kc > 0 else 0.0
        feats[idx, 8] = best_conj
        feats[idx, 9] = skip_hit
        feats[idx, 10] = cp0
        feats[idx, 11] = cp1
        feats[idx, 12] = clt
        feats[idx, 13] = 1.0 if cm == 1 else 0.0
        feats[idx, 14] = 1.0 if cm == 2 else 0.0
        feats[idx, 15] = 1.0 if cm == 3 else 0.0

    dev = ids_flat.device
    return (
        torch.from_numpy(cand_ids).to(dev),
        torch.from_numpy(cand_val).to(dev),
        torch.from_numpy(feats).to(device=dev, dtype=torch.bfloat16),
    )


class CausalCopyEngine:
    """Device-resident strictly causal 6-slot copy & corpus-ngram engine."""

    def __init__(self, tok, vocab_size: int, device: torch.device, corp_tbl: dict | None = None):
        self.device = device
        self.vocab_size = int(vocab_size)
        canon_np, mode_np, conj_np, phi_np = build_transducer_tables(tok, vocab_size)
        self.conj_np = conj_np
        self.canon_tok = torch.from_numpy(canon_np).to(device=device, dtype=torch.int32)
        self.esc_mode = torch.from_numpy(mode_np).to(device=device, dtype=torch.int32)
        self.conj_flat = torch.from_numpy(conj_np.reshape(-1)).to(device=device, dtype=torch.int32)
        self.phi_conj = torch.from_numpy(phi_np).to(device=device, dtype=torch.long)
        self.set_corpus_table(corp_tbl)

    def set_corpus_table(self, corp_tbl: dict | None):
        if corp_tbl is None:
            self.has_corp = False
            self.corp_dev = None
            return
        n_slots = int(corp_tbl["n_slots"])
        # Check if table actually holds non-empty entries
        has_any = bool((corp_tbl["keys"] != 0).any().item())
        self.has_corp = has_any
        self.corp_dev = {
            "n_slots": n_slots,
            "keys": corp_tbl["keys"].to(device=self.device, dtype=torch.int64).contiguous(),
            "tok0": corp_tbl["tok0"].to(device=self.device, dtype=torch.int32).contiguous(),
            "tok1": corp_tbl["tok1"].to(device=self.device, dtype=torch.int32).contiguous(),
            "prob0": corp_tbl["prob0"].to(device=self.device, dtype=torch.float16).contiguous(),
            "prob1": corp_tbl["prob1"].to(device=self.device, dtype=torch.float16).contiguous(),
            "log_tot": corp_tbl["log_tot"].to(device=self.device, dtype=torch.float16).contiguous(),
        }

    @torch.no_grad()
    def compute(self, ids_2d: torch.Tensor, eos_id: int):
        """
        Args:
            ids_2d: `[B, T]` int64 token IDs on `self.device`.
        Returns:
            cu_seqlens: `[S+1]` int32 FA3 document boundaries
            max_seqlen: `int`
            doc_pos:    `[N]` int32 position within each document (`0, 1, ...`)
            doc_keep:   `[N]` bool (`doc_pos > 0`)
            cand_ids:   `[N, 6]` int64 candidate token IDs
            cand_valid: `[N, 6]` float32 (`1.0` if slot valid, else `0.0`)
            copy_feats: `[N, 16]` bfloat16 causal match/cursor/corpus features
        """
        B, T = ids_2d.shape
        N = B * T
        dev = ids_2d.device
        ids_flat = ids_2d.reshape(-1)

        starts_2d = torch.zeros((B, T), dtype=torch.bool, device=dev)
        starts_2d[:, 0] = True
        if T > 1 and eos_id >= 0:
            starts_2d[:, 1:] = ids_2d[:, :-1] == eos_id
        starts_flat = starts_2d.reshape(-1)

        pos_starts = torch.nonzero(starts_flat, as_tuple=False).reshape(-1).to(torch.int32)
        cu_seqlens = torch.cat([pos_starts, torch.tensor([N], dtype=torch.int32, device=dev)])
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item()) if N > 0 else 1

        # Global segment ID [0 .. S-1] and exact intra-document position [0 .. L_doc-1]
        seg_id = torch.cumsum(starts_flat.to(torch.int32), dim=0) - 1
        seg_start_idx = pos_starts.index_select(0, seg_id)
        flat_arange = torch.arange(N, dtype=torch.int32, device=dev)
        doc_pos = flat_arange - seg_start_idx
        doc_keep = doc_pos > 0

        # Strictly causal escape-context tracking within each document via cummax!
        raw_mode = self.esc_mode.index_select(0, ids_flat.clamp(0, self.vocab_size - 1))
        # At document start, default mode is 1 (raw) unless token 0 itself sets mode > 0
        eff_mode = torch.where(starts_flat & (raw_mode == 0), torch.ones_like(raw_mode), raw_mode)
        change_idx = torch.where(eff_mode > 0, flat_arange, seg_start_idx)
        last_mode_idx = torch.cummax(change_idx, dim=0).values
        cur_mode = eff_mode.index_select(0, last_mode_idx)

        cw = self.canon_tok.index_select(0, ids_flat.clamp(0, self.vocab_size - 1))
        cw_prev1 = torch.roll(cw, 1, dims=0)
        cw_prev3 = torch.roll(cw, 3, dims=0)

        neg_unique = -1 - flat_arange.to(torch.int64)
        key2 = torch.where(
            doc_pos >= 1,
            (seg_id.to(torch.int64) << 34)
            | ((cw_prev1.to(torch.int64) & 0x1FFFF) << 17)
            | (cw.to(torch.int64) & 0x1FFFF),
            neg_unique,
        )
        key_skip = torch.where(
            doc_pos >= 3,
            (seg_id.to(torch.int64) << 34)
            | ((cw_prev3.to(torch.int64) & 0x1FFFF) << 17)
            | (cw.to(torch.int64) & 0x1FFFF),
            neg_unique - N,
        )

        order2 = torch.argsort(key2, stable=True)
        skey2 = key2.index_select(0, order2)
        inv_r2 = torch.empty(N, dtype=torch.int32, device=dev)
        inv_r2.scatter_(0, order2, flat_arange)

        order_sk = torch.argsort(key_skip, stable=True)
        skey_sk = key_skip.index_select(0, order_sk)
        inv_rsk = torch.empty(N, dtype=torch.int32, device=dev)
        inv_rsk.scatter_(0, order_sk, flat_arange)

        if dev.type == "cuda" and HAS_TRITON:
            cand_ids = torch.empty((N, 6), dtype=torch.int64, device=dev)
            cand_val = torch.empty((N, 6), dtype=torch.float32, device=dev)
            feats = torch.empty((N, 16), dtype=torch.bfloat16, device=dev)
            BLOCK = 128
            grid = ((N + BLOCK - 1) // BLOCK,)
            if self.has_corp and self.corp_dev is not None:
                cd = self.corp_dev
                _ppm_candidates_triton_kernel[grid](
                    ids_flat, cw, doc_pos, cur_mode,
                    order2, skey2, inv_r2,
                    order_sk, skey_sk, inv_rsk,
                    self.conj_flat,
                    cd["keys"], cd["tok0"], cd["tok1"], cd["prob0"], cd["prob1"], cd["log_tot"],
                    cand_ids, cand_val, feats,
                    N,
                    C_MASK=int(cd["n_slots"]) - 1,
                    HAS_CORP=True,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
            else:
                dummy_i64 = skey2[:1]
                dummy_i32 = cw[:1]
                dummy_f16 = torch.zeros(1, dtype=torch.float16, device=dev)
                _ppm_candidates_triton_kernel[grid](
                    ids_flat, cw, doc_pos, cur_mode,
                    order2, skey2, inv_r2,
                    order_sk, skey_sk, inv_rsk,
                    self.conj_flat,
                    dummy_i64, dummy_i32, dummy_i32, dummy_f16, dummy_f16, dummy_f16,
                    cand_ids, cand_val, feats,
                    N,
                    C_MASK=0,
                    HAS_CORP=False,
                    BLOCK=BLOCK,
                    num_warps=4,
                )
        else:
            cand_ids, cand_val, feats = _ppm_candidates_cpu_reference(
                ids_flat, cw, doc_pos, cur_mode,
                order2, skey2, inv_r2,
                order_sk, skey_sk, inv_rsk,
                self.conj_np,
                self.corp_dev if self.has_corp else None,
            )

        return cu_seqlens, max_seqlen, doc_pos, doc_keep, cand_ids, cand_val, feats
