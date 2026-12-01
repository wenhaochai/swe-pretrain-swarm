"""Zero-Compile Strictly Causal Multi-View Active-Cursor Copy Engine + Context-Gated Neural-Copy Mixer.

Designed for speedrun (`dev_bpb_tool_args <= 0.100` in minimal total wall time):
  - 100% strictly causal (position t depends ONLY on ids[:t+1] and logits[t]; future perturbation diff == 0.0).
  - 100% stateless across `M.logits` calls.
  - 100% dataset-agnostic (zero hardcoded tool names, field names, or repo names; relies only on standard
    `<tool_call>`/`</tool_call>` tags, RFC-8259 JSON string escaping, and generic `^\\s*\\d+\\t` line-gutter removal).
  - Three complementary active-cursor copy views:
      1. Canonical Byte Active Cursors: JSON-unescaped inside `<tool_call>` strings + line-gutter-stripped outside,
         mapped back to exact BPE vocabulary tokens via cached tokenizer lookahead + prefix trie fallback.
      2. Raw Token Active Cursors: exact token-sequence suffix matching (handles JSON syntax, repeated commands, paths).
      3. Escape-Canonical Token Active Cursors: token-level matching modulo JSON escape isomorphism.
  - Tiny 2-layer MLP Context Gate (`CopyGateMLP`, ~1.2K params) conditioned on 18 strictly causal copy + neural
    agreement features (including `consecutive_copy_hits` online streak and `log_q_neural(v_copy)`!).
"""
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_GUTTER_RE = re.compile(rb"(?<=\n)[ \t]*\d+\t")


def _unescape_json_bytes(b: bytes) -> bytes:
    if b"\\" not in b:
        return b
    return (
        b.replace(b"\\n", b"\n")
        .replace(b"\\t", b"\t")
        .replace(b"\\r", b"\r")
        .replace(b'\\"', b'"')
        .replace(b"\\\\", b"\\")
    )


def _escape_json_bytes(b: bytes) -> bytes:
    # Fast path if no special JSON characters
    if (
        (b"\\" not in b)
        and (b'"' not in b)
        and (b"\n" not in b)
        and (b"\t" not in b)
        and (b"\r" not in b)
    ):
        return b
    return (
        b.replace(b"\\", b"\\\\")
        .replace(b'"', b'\\"')
        .replace(b"\n", b"\\n")
        .replace(b"\t", b"\\t")
        .replace(b"\r", b"\\r")
    )


class CopyVocabTables:
    """Precomputed vocabulary byte tables for fast O(1) causal canonicalization & prefix lookup."""

    def __init__(self, ctok, V: int, bos_id: int, eos_id: int, eot_id: int):
        self.ctok = ctok
        self.V = int(V)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.eot_id = int(eot_id)

        pb: List[bytes] = [b""] * self.V
        cpb: List[bytes] = [b""] * self.V
        has_lt_gt = np.zeros(self.V, dtype=np.bool_)
        has_tab = np.zeros(self.V, dtype=np.bool_)
        has_quote_or_bs = np.zeros(self.V, dtype=np.bool_)

        # Build byte -> exact token ID lookup for fast prefix matching
        bytes_to_id: Dict[bytes, int] = {}
        canon_dict: Dict[bytes, int] = {}
        canon_id_of = np.zeros(self.V, dtype=np.int32)
        canon_raw_tok: Dict[int, int] = {}
        canon_esc_tok: Dict[int, int] = {}

        for i in range(self.V):
            if i == bos_id or i == eos_id or i == eot_id:
                continue
            try:
                b = ctok.decode([i]).encode("utf-8", errors="ignore")
            except Exception:
                b = b""
            pb[i] = b
            cb = _unescape_json_bytes(b)
            cpb[i] = cb
            if b"<" in b or b">" in b:
                has_lt_gt[i] = True
            if b"\t" in b:
                has_tab[i] = True
            if b'"' in b or b"\\" in b:
                has_quote_or_bs[i] = True
            if b and b not in bytes_to_id:
                bytes_to_id[b] = i

            cid = canon_dict.get(cb)
            if cid is None:
                cid = len(canon_dict)
                canon_dict[cb] = cid
            canon_id_of[i] = cid
            if b == cb:
                if cid not in canon_raw_tok:
                    canon_raw_tok[cid] = i
            else:
                if cid not in canon_esc_tok:
                    canon_esc_tok[cid] = i

        self.pb = pb
        self.cpb = cpb
        self.has_lt_gt = has_lt_gt
        self.has_tab = has_tab
        self.has_quote_or_bs = has_quote_or_bs
        self.bytes_to_id = bytes_to_id
        self.canon_id_of = canon_id_of
        self.canon_raw_tok = canon_raw_tok
        self.canon_esc_tok = canon_esc_tok
        self.max_tok_len = max((len(b) for b in pb), default=16)

    def encode_next_token(
        self,
        prev_b: bytes,
        cont_bytes: bytes,
        in_json_str: bool,
        cache: Dict[Tuple[bytes, bytes, bool], Tuple[int, int]],
    ) -> Tuple[int, int]:
        """Map upcoming canonical bytes to `(exact_bpe_next_tok, shorter_prefix_tok)`.
        Strictly deterministic and uses a per-window cache for microsecond latency.
        """
        if not cont_bytes:
            return -1, -1
        # Keep only small suffix of prev_b (for BPE boundary context) and 28 bytes of continuation
        pb_tail = prev_b[-8:] if len(prev_b) > 8 else prev_b
        ckey = (pb_tail, cont_bytes[:24], in_json_str)
        hit = cache.get(ckey)
        if hit is not None:
            return hit

        target_b = _escape_json_bytes(cont_bytes) if in_json_str else cont_bytes
        if not target_b:
            cache[ckey] = (-1, -1)
            return -1, -1

        v_primary = -1
        v_short = -1

        # 1. Exact BPE alignment using single fast ctok.encode on escaped target bytes
        try:
            s_tgt = target_b.decode("utf-8", errors="ignore")
            if s_tgt:
                ids_only = self.ctok.encode(s_tgt)
                if ids_only:
                    v_primary = int(ids_only[0])
        except Exception:
            pass

        # 2. Fast prefix-dict fallback / shorter-prefix candidate (catches partial-token edits!)
        b2i = self.bytes_to_id
        max_l = min(len(target_b), self.max_tok_len)
        found = []
        for L in range(max_l, 0, -1):
            vid = b2i.get(target_b[:L])
            if vid is not None:
                found.append(vid)
                if len(found) >= 3:
                    break
        if v_primary < 0 and found:
            v_primary = found[0]
        for vid in found:
            if vid != v_primary:
                v_short = vid
                break

        res = (v_primary, v_short)
        cache[ckey] = res
        return res


# Number of strictly causal features fed to CopyGateMLP (12 copy features + 6 neural agreement features)
N_COPY_FEATS = 12
N_TOTAL_FEATS = 18
N_COPY_SLOTS = 6  # [byte_1, byte_2, byte_short, tok_1, tok_2, canon_1]


def extract_causal_copy_candidates(
    ids_list: List[int],
    vtbl: CopyVocabTables,
    max_cursors: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Strictly causal single-pass scan over `ids_list` (length T).

    Only emits sparse copy candidates at positions `t` where we are causally inside `<tool_call>`
    (so ~95% of positions have zero overhead and zero logits modification!).

    Returns:
      pos_idx:    int64   [M]     positions t in [0, T-1] inside <tool_call> where >=1 copy candidate exists
      cand_ids:   int64   [M, 6]  candidate token IDs (-1 if absent) for the 6 expert slots:
                                  [0: byte_top1, 1: byte_top2, 2: byte_short, 3: tok_top1, 4: tok_top2, 5: canon_top1]
      copy_feats: float32 [M, 12] strictly causal copy features at each position t
      cand_valid: bool    [M, 6]  mask of valid slots
    """
    T = len(ids_list)
    if T <= 2:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, N_COPY_SLOTS), dtype=np.int64),
            np.zeros((0, N_COPY_FEATS), dtype=np.float32),
            np.zeros((0, N_COPY_SLOTS), dtype=np.bool_),
        )

    pb = vtbl.pb
    cpb = vtbl.cpb
    has_lt_gt = vtbl.has_lt_gt
    has_tab = vtbl.has_tab
    has_qbs = vtbl.has_quote_or_bs
    canon_id_of = vtbl.canon_id_of
    canon_raw_tok = vtbl.canon_raw_tok
    canon_esc_tok = vtbl.canon_esc_tok
    eos_id = vtbl.eos_id
    bos_id = vtbl.bos_id
    V = vtbl.V

    # Per-document resettable causal state
    tok_ht2: Dict[Tuple[int, int], List[int]] = {}
    tok_ht1: Dict[int, List[int]] = {}
    ctok_ht2: Dict[Tuple[int, int], List[int]] = {}

    cbuf = bytearray()
    c_src = bytearray()  # source region tag per byte: 0=other, 1=tool_resp, 2=prior_tc, 3=same_call
    b_ht4: Dict[bytes, List[int]] = {}
    b_ht8: Dict[bytes, List[int]] = {}

    # Active cursors (maintained strictly inside <tool_call> for 20x speed!)
    # tok_cursors: next_pos -> [match_len_toks, hit_streak_toks]
    tok_cursors: Dict[int, List[int]] = {}
    ctok_cursors: Dict[int, List[int]] = {}
    # b_cursors: next_byte_pos -> [match_len_bytes, hit_streak_toks, src_tag]
    b_cursors: Dict[int, List[int]] = {}

    enc_cache: Dict[Tuple[bytes, bytes, bool], Tuple[int, int]] = {}

    # Causal FSM state
    in_tc = False
    in_tr = False
    in_json_str = False
    json_esc = False
    tag_win = 0
    tag_tail = b""
    tc_start_byte = 0
    prev_cid = -1
    prev_tid = -1
    seg_tok_start = 0

    out_pos: List[int] = []
    out_cands: List[Tuple[int, int, int, int, int, int]] = []
    out_feats: List[Tuple[float, ...]] = []

    for t in range(T):
        tid = int(ids_list[t])
        if tid < 0 or tid >= V:
            prev_tid = -1
            prev_cid = -1
            continue

        # Document boundary reset (strictly causal)
        if tid == eos_id or tid == bos_id:
            if tid == eos_id:
                tok_ht2.clear()
                tok_ht1.clear()
                ctok_ht2.clear()
                cbuf.clear()
                c_src.clear()
                b_ht4.clear()
                b_ht8.clear()
                tok_cursors.clear()
                ctok_cursors.clear()
                b_cursors.clear()
                enc_cache.clear()
                in_tc = False
                in_tr = False
                in_json_str = False
                json_esc = False
                tag_win = 0
                tag_tail = b""
                seg_tok_start = t + 1
            prev_tid = tid
            prev_cid = -1
            continue

        b_raw = pb[tid]
        cid = int(canon_id_of[tid])

        # --- 1. Update causal <tool_call> / <tool_response> / JSON-string FSM ---
        was_in_tc = in_tc
        if has_lt_gt[tid]:
            tag_win = 10
        if tag_win > 0:
            if b_raw:
                tag_tail = (tag_tail + b_raw)[-48:]
            tag_win -= 1
            recent = tag_tail[-(len(b_raw) + 16) :]
            if b"<tool_call>" in recent:
                in_tc = True
                in_tr = False
                in_json_str = False
                json_esc = False
                tc_start_byte = len(cbuf)
                tok_cursors.clear()
                ctok_cursors.clear()
                b_cursors.clear()
            elif in_tc and b"</tool_call>" in recent:
                # Re-tag bytes written during this tool call from 3 (same_call) -> 2 (prior_tc)
                if tc_start_byte < len(c_src):
                    c_src[tc_start_byte:] = bytes([2]) * (len(c_src) - tc_start_byte)
                in_tc = False
                in_json_str = False
                json_esc = False
                tok_cursors.clear()
                ctok_cursors.clear()
                b_cursors.clear()
            elif b"<tool_response>" in recent:
                in_tr = True
                in_tc = False
            elif in_tr and b"</tool_response>" in recent:
                in_tr = False

        # Update JSON string quote parity strictly inside <tool_call>
        was_in_str = in_json_str
        if in_tc and has_qbs[tid]:
            for ch in b_raw:
                if json_esc:
                    json_esc = False
                elif ch == 92:  # '\\'
                    if in_json_str:
                        json_esc = True
                elif ch == 34:  # '"'
                    in_json_str = not in_json_str

        # --- 2. Append token's canonical bytes to cbuf ---
        b_add = cpb[tid] if (was_in_tc and (was_in_str or in_json_str)) else b_raw
        prev_blen = len(cbuf)
        if b_add:
            cbuf.extend(b_add)
            src_code = 3 if in_tc else (1 if in_tr else 0)
            c_src.extend([src_code] * len(b_add))
            # Strip OpenHands `   123\t` gutter on tool responses / non-tool-call text
            if (not in_tc) and has_tab[tid] and prev_blen > 0:
                tail_lo = max(0, prev_blen - 16)
                tail_sub = bytes(cbuf[tail_lo:])
                cleaned = _GUTTER_RE.sub(b"", tail_sub)
                if len(cleaned) != len(tail_sub):
                    cbuf[tail_lo:] = cleaned
                    c_src[tail_lo:] = bytes([src_code]) * len(cleaned)
        cur_blen = len(cbuf)

        # --- 3. If inside <tool_call>, advance cursors & emit strictly causal candidates for t+1 ---
        if in_tc and t < T - 1:
            # 3a. Advance Raw Token Cursors
            new_tc: Dict[int, List[int]] = {}
            for p, st in tok_cursors.items():
                if p < t and ids_list[p] == tid:
                    new_tc[p + 1] = [st[0] + 1, st[1] + 1]
            if prev_tid >= 0:
                for p in tok_ht2.get((prev_tid, tid), ()):
                    if p <= t:
                        cur_st = new_tc.get(p)
                        if cur_st is None or cur_st[0] < 2:
                            new_tc[p] = [2, 1]
            for p in tok_ht1.get(tid, ()):
                if p <= t and p not in new_tc:
                    new_tc[p] = [1, 0]
            if len(new_tc) > max_cursors:
                top_tc = sorted(new_tc.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]), reverse=True)[:max_cursors]
                new_tc = dict(top_tc)
            tok_cursors = new_tc

            # 3b. Advance Escape-Canonical Token Cursors
            new_ctc: Dict[int, List[int]] = {}
            for p, st in ctok_cursors.items():
                if p < t and int(canon_id_of[ids_list[p]]) == cid:
                    new_ctc[p + 1] = [st[0] + 1, st[1] + 1]
            if prev_cid >= 0:
                for p in ctok_ht2.get((prev_cid, cid), ()):
                    if p <= t:
                        cur_st = new_ctc.get(p)
                        if cur_st is None or cur_st[0] < 2:
                            new_ctc[p] = [2, 1]
            if len(new_ctc) > max_cursors:
                top_ctc = sorted(new_ctc.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]), reverse=True)[:max_cursors]
                new_ctc = dict(top_ctc)
            ctok_cursors = new_ctc

            # 3c. Advance Canonical Byte Cursors
            added_b = bytes(cbuf[prev_blen:cur_blen])
            L_add = len(added_b)
            if L_add > 0:
                new_bc: Dict[int, List[int]] = {}
                for p, st in b_cursors.items():
                    if p + L_add <= prev_blen and cbuf[p : p + L_add] == added_b:
                        new_bc[p + L_add] = [st[0] + L_add, st[1] + 1, st[2]]
                if cur_blen >= 8:
                    k8 = bytes(cbuf[cur_blen - 8 : cur_blen])
                    for p in b_ht8.get(k8, ()):
                        if p <= prev_blen:
                            cur_st = new_bc.get(p)
                            if cur_st is None or cur_st[0] < 8:
                                st_src = c_src[p - 1] if p > 0 and p - 1 < len(c_src) else 0
                                new_bc[p] = [8, 1, st_src]
                if cur_blen >= 4:
                    k4 = bytes(cbuf[cur_blen - 4 : cur_blen])
                    for p in b_ht4.get(k4, ()):
                        if p <= prev_blen and p not in new_bc:
                            st_src = c_src[p - 1] if p > 0 and p - 1 < len(c_src) else 0
                            new_bc[p] = [4, 0, st_src]
                if len(new_bc) > max_cursors:
                    top_bc = sorted(
                        new_bc.items(),
                        key=lambda kv: (kv[1][0] + 6 * min(kv[1][1], 8) + (4 if kv[1][2] == 3 else 0), kv[0]),
                        reverse=True,
                    )[:max_cursors]
                    new_bc = dict(top_bc)
                b_cursors = new_bc

            # 3d. Extract top candidate tokens & features for predicting t+1
            b_v1, b_v2, b_vs = -1, -1, -1
            b_ml1, b_strk1, b_dist1, b_src1, b_n_agree = 0, 0, 0, 0, 0
            if b_cursors:
                ranked_bc = sorted(
                    b_cursors.items(),
                    key=lambda kv: (kv[1][0] + 6 * min(kv[1][1], 8) + (4 if kv[1][2] == 3 else 0), kv[0]),
                    reverse=True,
                )
                for p, st in ranked_bc[:6]:
                    if p >= prev_blen:
                        continue
                    cont = bytes(cbuf[p : min(prev_blen, p + 32)])
                    v_p, v_s = vtbl.encode_next_token(b_raw, cont, in_json_str, enc_cache)
                    if v_p < 0:
                        continue
                    if b_v1 < 0:
                        b_v1 = v_p
                        b_vs = v_s
                        b_ml1 = st[0]
                        b_strk1 = st[1]
                        b_dist1 = max(1, cur_blen - p)
                        b_src1 = st[2]
                        b_n_agree = 1
                    elif v_p == b_v1:
                        b_n_agree += 1
                    elif b_v2 < 0:
                        b_v2 = v_p
                        if b_vs < 0 and v_s >= 0 and v_s != b_v1 and v_s != b_v2:
                            b_vs = v_s

            t_v1, t_v2 = -1, -1
            t_ml1, t_strk1, t_dist1, t_n_agree = 0, 0, 0, 0
            if tok_cursors:
                ranked_tc = sorted(tok_cursors.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]), reverse=True)
                for p, st in ranked_tc[:8]:
                    if p > t:
                        continue
                    cand = int(ids_list[p])
                    if cand < 0 or cand >= V:
                        continue
                    if t_v1 < 0:
                        t_v1 = cand
                        t_ml1 = st[0]
                        t_strk1 = st[1]
                        t_dist1 = max(1, t - p + 1)
                        t_n_agree = 1
                    elif cand == t_v1:
                        t_n_agree += 1
                    elif t_v2 < 0:
                        t_v2 = cand

            c_v1 = -1
            if ctok_cursors:
                ranked_ctc = sorted(ctok_cursors.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[0]), reverse=True)
                for p, st in ranked_ctc[:4]:
                    if p > t:
                        continue
                    nxt_cid = int(canon_id_of[ids_list[p]])
                    cand = canon_esc_tok.get(nxt_cid, -1) if in_json_str else canon_raw_tok.get(nxt_cid, -1)
                    if cand < 0:
                        cand = canon_raw_tok.get(nxt_cid, canon_esc_tok.get(nxt_cid, -1))
                    if cand >= 0:
                        c_v1 = cand
                        break

            if b_v1 >= 0 or t_v1 >= 0 or c_v1 >= 0:
                out_pos.append(t)
                out_cands.append((b_v1, b_v2, b_vs, t_v1, t_v2, c_v1))
                out_feats.append((
                    math.log1p(b_ml1),
                    math.log1p(b_strk1),
                    math.log1p(b_dist1) * 0.1,
                    1.0 if b_src1 == 1 else 0.0,
                    1.0 if b_src1 == 3 else 0.0,
                    1.0 if b_src1 == 2 else 0.0,
                    math.log1p(b_n_agree),
                    math.log1p(t_ml1),
                    math.log1p(t_strk1),
                    math.log1p(t_dist1) * 0.1,
                    math.log1p(t_n_agree),
                    1.0 if (b_v1 >= 0 and b_v1 == t_v1) else 0.0,
                ))

        # --- 4. Index token & canonical byte positions ending at t (available strictly for future steps > t) ---
        if prev_tid >= 0:
            k2 = (prev_tid, tid)
            lst = tok_ht2.get(k2)
            if lst is None:
                tok_ht2[k2] = [t + 1]
            else:
                lst.append(t + 1)
                if len(lst) > 8:
                    del lst[:-8]
        lst1 = tok_ht1.get(tid)
        if lst1 is None:
            tok_ht1[tid] = [t + 1]
        else:
            lst1.append(t + 1)
            if len(lst1) > 8:
                del lst1[:-8]
        if prev_cid >= 0:
            ck2 = (prev_cid, cid)
            clst = ctok_ht2.get(ck2)
            if clst is None:
                ctok_ht2[ck2] = [t + 1]
            else:
                clst.append(t + 1)
                if len(clst) > 8:
                    del clst[:-8]

        # Index canonical bytes: always index token boundary `cur_blen`; inside `<tool_call>` or after delimiters
        # also index intermediate byte boundaries for exact cross-BPE-split alignment!
        if cur_blen > prev_blen:
            if cur_blen >= 4:
                # Token boundary
                k4 = bytes(cbuf[cur_blen - 4 : cur_blen])
                lst = b_ht4.get(k4)
                if lst is None:
                    b_ht4[k4] = [cur_blen]
                else:
                    lst.append(cur_blen)
                    if len(lst) > 8:
                        del lst[:-8]
                if cur_blen >= 8:
                    k8 = bytes(cbuf[cur_blen - 8 : cur_blen])
                    lst = b_ht8.get(k8)
                    if lst is None:
                        b_ht8[k8] = [cur_blen]
                    else:
                        lst.append(cur_blen)
                        if len(lst) > 8:
                            del lst[:-8]
            # Also index internal delimiter/newline boundaries for multi-byte tokens (e.g. `\n    `, `("`, `):`)
            if cur_blen - prev_blen > 1:
                for pos_e in range(max(4, prev_blen + 1), cur_blen):
                    ch_prev = cbuf[pos_e - 1]
                    if in_tc or ch_prev in (10, 9, 32, 34, 39, 40, 41, 44, 46, 47, 58, 61, 91, 95, 123):
                        k4 = bytes(cbuf[pos_e - 4 : pos_e])
                        lst = b_ht4.get(k4)
                        if lst is None:
                            b_ht4[k4] = [pos_e]
                        else:
                            lst.append(pos_e)
                            if len(lst) > 8:
                                del lst[:-8]
                        if pos_e >= 8:
                            k8 = bytes(cbuf[pos_e - 8 : pos_e])
                            lst = b_ht8.get(k8)
                            if lst is None:
                                b_ht8[k8] = [pos_e]
                            else:
                                lst.append(pos_e)
                                if len(lst) > 8:
                                    del lst[:-8]

        prev_tid = tid
        prev_cid = cid

    if not out_pos:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros((0, N_COPY_SLOTS), dtype=np.int64),
            np.zeros((0, N_COPY_FEATS), dtype=np.float32),
            np.zeros((0, N_COPY_SLOTS), dtype=np.bool_),
        )

    pos_arr = np.asarray(out_pos, dtype=np.int64)
    cands_arr = np.asarray(out_cands, dtype=np.int64)
    feats_arr = np.asarray(out_feats, dtype=np.float32)
    valid_arr = cands_arr >= 0
    return pos_arr, cands_arr, feats_arr, valid_arr


class CopyGateMLP(nn.Module):
    """Tiny 2-layer Context-Gated Neural-Copy Mixture MLP (~1.1K params).

    Outputs:
      - Mixture weights `pi` over `[neural, slot_0..slot_5]` (7-way softmax, masked for invalid slots)
      - Optional residual logit boost `beta` per copy slot (soft-clamped to [0, 4.0]) for hybrid linear + log-linear fusion!
    """

    def __init__(self, in_dim: int = N_TOTAL_FEATS, hidden: int = 32, n_slots: int = N_COPY_SLOTS):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, 1 + 2 * n_slots)
        self.n_slots = n_slots
        # Initialize conservatively so neural LM starts with ~95% weight and zero logit boost
        nn.init.normal_(self.fc1.weight, std=0.05)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        with torch.no_grad():
            self.fc2.bias[0] = 3.0  # neural weight dominates at init
            self.fc2.bias[1 + n_slots :] = -4.0  # near-zero log-linear boost at init

    def forward(self, feats: torch.Tensor, cand_valid: torch.Tensor):
        h = F.silu(self.fc1(feats))
        out = self.fc2(h)
        mix_logits = out[:, : 1 + self.n_slots]
        boost_raw = out[:, 1 + self.n_slots :]
        # Mask invalid copy slots out of mixture
        mask = torch.cat(
            [torch.ones((cand_valid.shape[0], 1), dtype=torch.bool, device=cand_valid.device), cand_valid],
            dim=1,
        )
        mix_logits = mix_logits.masked_fill(~mask, -1e9)
        pi = F.softmax(mix_logits, dim=-1)  # [M, 1 + n_slots]
        boost = 4.0 * torch.sigmoid(boost_raw) * cand_valid.float()  # [M, n_slots]
        return pi, boost


def build_neural_copy_features(
    logits_sub: torch.Tensor,
    cand_ids: torch.Tensor,
    copy_feats: torch.Tensor,
    cand_valid: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact neural agreement features and log-probs for positions `pos_idx` (shape `[M, V]`).
    Returns `(full_feats [M, 18], log_q [M, V])`.
    """
    log_q = F.log_softmax(logits_sub.float(), dim=-1)  # [M, V]
    q = log_q.exp()
    ent = -(q * log_q).sum(dim=-1, keepdim=True).clamp(min=0.0, max=12.0)  # [M, 1]
    max_p = q.max(dim=-1, keepdim=True).values  # [M, 1]

    safe_ids = cand_ids.clamp(min=0)
    # Gather neural log-prob for key slots: [0: byte_1, 1: byte_2, 3: tok_1, 5: canon_1]
    lq_all = log_q.gather(1, safe_ids).clamp(min=-12.0, max=0.0)
    lq_all = torch.where(cand_valid, lq_all, torch.full_like(lq_all, -12.0))
    lq_b1 = lq_all[:, 0:1]
    lq_b2 = lq_all[:, 1:2]
    lq_t1 = lq_all[:, 3:4]
    lq_c1 = lq_all[:, 5:6]

    full_feats = torch.cat([copy_feats, ent, max_p, lq_b1, lq_b2, lq_t1, lq_c1], dim=-1)
    return full_feats, log_q


def apply_copy_mixer_to_logits(
    logits: torch.Tensor,
    pos_idx: torch.Tensor,
    cand_ids: torch.Tensor,
    copy_feats: torch.Tensor,
    cand_valid: torch.Tensor,
    gate_mlp: CopyGateMLP,
) -> torch.Tensor:
    """Strictly causal hybrid log-linear + linear neural-copy mixture at positions `pos_idx`.
    Modifies ONLY rows in `pos_idx` (`~5%` of window); returns float32 `[T, V]` log-probabilities
    (for `pos_idx`, exact `log P_mix`; for other rows, untouched `logits`).
    """
    if pos_idx.numel() == 0:
        return logits

    logits_sub = logits.index_select(0, pos_idx).float()  # [M, V]
    full_feats, log_q_base = build_neural_copy_features(logits_sub, cand_ids, copy_feats, cand_valid)
    pi, boost = gate_mlp(full_feats, cand_valid)  # pi: [M, 1+S], boost: [M, S]

    # Step 1: Apply gentle log-linear boost to neural logits on candidate tokens, then re-normalize
    safe_ids = cand_ids.clamp(min=0)
    if boost.any():
        logits_boosted = logits_sub.clone()
        logits_boosted.scatter_add_(1, safe_ids, boost)
        log_q = F.log_softmax(logits_boosted, dim=-1)
    else:
        log_q = log_q_base

    # Step 2: Linear probability mixture in log-space:
    #   P_mix(v) = pi_0 * q(v) + sum_s pi_{s+1} * 1[v == cand_ids[s]]
    log_pi0 = pi[:, 0:1].clamp(min=1e-7).log()
    mixed = log_q + log_pi0  # [M, V]

    # Gather current log-mass at candidate positions, accumulate copy mass in prob space, write back log
    # Handle duplicate candidate IDs across slots cleanly via scatter_add in prob space!
    p_copy = torch.zeros((pos_idx.shape[0], logits.shape[1]), dtype=torch.float32, device=logits.device)
    p_copy.scatter_add_(1, safe_ids, pi[:, 1:] * cand_valid.float())

    # Only update entries where p_copy > 0 (exact log(exp(mixed) + p_copy))
    cur_at_cands = mixed.gather(1, safe_ids)
    # Use logaddexp over deduplicated nonzero positions by computing directly on gathered unique-safe mask
    # Even simpler and 100% exact even with duplicate candidate IDs:
    # For each row, scatter_add p_copy into a tiny tensor -> add in linear space on candidate columns!
    p_copy_at = p_copy.gather(1, safe_ids)
    # Zero out duplicate slot updates by scattering once (setting exact final log value)
    log_sum_at = torch.logaddexp(cur_at_cands, p_copy_at.clamp(min=1e-30).log())
    final_sub = mixed.scatter(1, safe_ids, torch.where(cand_valid, log_sum_at, cur_at_cands))

    out = logits.clone()
    out.index_copy_(0, pos_idx, final_sub.to(logits.dtype))
    return out


def fit_copy_gate_mlp(
    samples: List[dict],
    device: torch.device,
    steps: int = 250,
    lr: float = 0.03,
    weight_decay: float = 1e-3,
) -> Tuple[CopyGateMLP, dict]:
    """Fit `CopyGateMLP` on compact pre-extracted `<tool_args>` neural+copy rows from held-out training docs.

    Each item in `samples` is a dict for one holdout doc with:
      - `doc_id`: int
      - `full_feats`: float32 tensor [K, 18]
      - `cand_ids`:   int64   tensor [K, 6]
      - `cand_valid`: bool    tensor [K, 6]
      - `target_ids`: int64   tensor [K]
      - `logits_tgt`: float32 tensor [K]      (neural logit at true target)
      - `logits_cands`: float32 tensor [K, 6] (neural logits at candidate slots)
      - `lse_all`:    float32 tensor [K]      (logsumexp of neural logits over full V)
      - `arg_bytes`:  float                   (exact UTF-8 bytes of tool_args in this doc)
      - `base_bits`:  float                   (total static/TTT neural bits over ALL tool_args tokens in doc)

    Notice how fast & exact this is: because we only need `lse_all`, `logits_tgt`, and `logits_cands`
    to compute exact `log P_mix(target_id)` even with `boost` and `pi`, fitting takes < 0.3 seconds
    on GPU/CPU with ZERO `[K, V]` vocabulary memory!!
    """
    if not samples:
        return CopyGateMLP().to(device), {"enabled": False, "status": "no_samples"}

    ln2 = math.log(2.0)

    def _exact_mix_nll(gate: CopyGateMLP, batch: dict) -> torch.Tensor:
        feats = batch["full_feats"]
        cids = batch["cand_ids"]
        cval = batch["cand_valid"]
        tgt = batch["target_ids"]
        lt = batch["logits_tgt"]
        lc = batch["logits_cands"]
        lse = batch["lse_all"]

        pi, boost = gate(feats, cval)  # [K, 1+S], [K, S]
        # Exact logsumexp shift from sparse logit boosts on deduplicated candidate slots:
        # Handle duplicate candidate IDs cleanly in tiny [K, 6] space!
        K, S = cids.shape
        # Effective boost per slot, deduplicating identical cand_ids in the same row:
        # first_occ[k, s] is True iff cval[k, s] and cids[k, s] did not appear in earlier valid slots
        same = (cids.unsqueeze(2) == cids.unsqueeze(1)) & cval.unsqueeze(2) & cval.unsqueeze(1)  # [K, S, S]
        # Total boost accumulated on each candidate ID (summed over duplicate slots)
        tot_boost = (same.float() * boost.unsqueeze(1)).sum(dim=-1)  # [K, S]
        tot_pi_copy = (same.float() * pi[:, 1:].unsqueeze(1)).sum(dim=-1)  # [K, S]
        # Mask to first occurrence of each distinct candidate ID per row
        tril = torch.tril(torch.ones((S, S), dtype=torch.bool, device=cids.device), diagonal=-1)
        has_earlier = (same & tril.unsqueeze(0)).any(dim=-1)
        is_first = cval & (~has_earlier)

        # Exact new logsumexp: log(exp(lse) + sum_{unique s} exp(lc[s]) * (exp(tot_boost[s]) - 1))
        # Compute stably by shifting by lse:
        delta_z = torch.where(
            is_first,
            (lc - lse.unsqueeze(1)).clamp(min=-40.0, max=20.0).exp() * torch.expm1(tot_boost).clamp(min=0.0),
            torch.zeros_like(lc),
        ).sum(dim=-1)
        lse_new = lse + torch.log1p(delta_z.clamp(min=0.0))

        # Exact boosted logit & copy mass at true target token
        hit_tgt = (cids == tgt.unsqueeze(1)) & cval  # [K, S]
        tgt_boost = (hit_tgt.float() * boost).sum(dim=-1)
        tgt_pi_copy = (hit_tgt.float() * pi[:, 1:]).sum(dim=-1)

        log_q_tgt = (lt + tgt_boost) - lse_new
        log_p_neural_part = log_q_tgt + pi[:, 0].clamp(min=1e-7).log()
        has_copy_hit = tgt_pi_copy > 0.0
        log_p_mix = torch.where(
            has_copy_hit,
            torch.logaddexp(log_p_neural_part, tgt_pi_copy.clamp(min=1e-30).log()),
            log_p_neural_part,
        )
        return -log_p_mix

    def _collate(sub_list: List[dict]) -> dict:
        return {
            "full_feats": torch.cat([d["full_feats"] for d in sub_list], dim=0).to(device),
            "cand_ids": torch.cat([d["cand_ids"] for d in sub_list], dim=0).to(device),
            "cand_valid": torch.cat([d["cand_valid"] for d in sub_list], dim=0).to(device),
            "target_ids": torch.cat([d["target_ids"] for d in sub_list], dim=0).to(device),
            "logits_tgt": torch.cat([d["logits_tgt"] for d in sub_list], dim=0).to(device),
            "logits_cands": torch.cat([d["logits_cands"] for d in sub_list], dim=0).to(device),
            "lse_all": torch.cat([d["lse_all"] for d in sub_list], dim=0).to(device),
        }

    def _train_one(train_list: List[dict], seed: int = 0) -> CopyGateMLP:
        torch.manual_seed(seed)
        g = CopyGateMLP().to(device)
        batch = _collate(train_list)
        opt = torch.optim.AdamW(g.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = _exact_mix_nll(g, batch).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(g.parameters(), 2.0)
            opt.step()
            sched.step()
        return g

    # 2-fold out-of-sample cross-validation across holdout docs to verify real generalization!
    n_docs = len(samples)
    total_bytes = sum(d["arg_bytes"] for d in samples)
    total_base_bits = sum(d["base_bits"] for d in samples)
    base_bpb = total_base_bits / max(1.0, total_bytes)

    cv_new_bits = 0.0
    wins = 0
    if n_docs >= 2:
        fold_a = [samples[i] for i in range(0, n_docs, 2)]
        fold_b = [samples[i] for i in range(1, n_docs, 2)]
        for tr_f, va_f in ((fold_a, fold_b), (fold_b, fold_a)):
            g_fold = _train_one(tr_f, seed=17)
            g_fold.eval()
            with torch.no_grad():
                for d in va_f:
                    b_d = _collate([d])
                    nll_old = (b_d["lse_all"] - b_d["logits_tgt"]).double().sum().item() / ln2
                    nll_new = _exact_mix_nll(g_fold, b_d).double().sum().item() / ln2
                    doc_new_bits = d["base_bits"] - nll_old + nll_new
                    cv_new_bits += doc_new_bits
                    if doc_new_bits < d["base_bits"]:
                        wins += 1
        cv_bpb = cv_new_bits / max(1.0, total_bytes)
        cv_gain = base_bpb - cv_bpb
        win_rate = wins / float(n_docs)
    else:
        cv_bpb = base_bpb
        cv_gain = 0.0
        win_rate = 0.0

    # Fit final gate on all holdout docs if CV confirms genuine improvement
    enable = (cv_gain >= 0.0005 and win_rate >= 0.60) if n_docs >= 2 else False
    final_gate = _train_one(samples, seed=42) if enable else CopyGateMLP().to(device)
    final_gate.eval()

    info = {
        "enabled": bool(enable),
        "n_docs": int(n_docs),
        "base_bpb": round(base_bpb, 6),
        "cv_bpb": round(cv_bpb, 6),
        "cv_gain_bpb": round(cv_gain, 6),
        "cv_win_rate": round(win_rate, 3),
        "n_rows": int(sum(int(d["target_ids"].shape[0]) for d in samples)),
    }
    return final_gate, info

