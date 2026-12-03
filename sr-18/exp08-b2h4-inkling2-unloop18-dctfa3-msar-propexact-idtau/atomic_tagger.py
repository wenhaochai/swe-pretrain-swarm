"""Exact O(N) C-memmem CPU training role tagger (9+1 class Copy vs Gen + Extra EmptyArgsMask).

Eliminates all `re.DOTALL` `.*?` backtracking on multi-MB trajectories while preserving
exact byte-span alignment with `nanotb.eval_loss.tool_arg_mask` on primary `/data/train`
and adding optional `mask_empty_args` (`cat = 10 -> w = 0.0`) strictly for normalized `extra/`.
"""
from __future__ import annotations

import numpy as np


def _match_json_brace_bytes(buf: bytes, open_pos: int, limit: int) -> int:
    """Linear O(N) string-escape-aware matching '}' for `buf[open_pos] == ord('{')`."""
    depth = 0
    in_str = False
    esc = False
    for i in range(open_pos, limit):
        c = buf[i]
        if in_str:
            if esc:
                esc = False
            elif c == 92:  # '\\'
                esc = True
            elif c == 34:  # '"'
                in_str = False
        else:
            if c == 34:  # '"'
                in_str = True
            elif c == 123:  # '{'
                depth += 1
            elif c == 125:  # '}'
                depth -= 1
                if depth == 0:
                    return i + 1
    return -1


def _scan_tool_and_arg_spans_bytes(
    b_raw: bytes,
    start_pos: int,
    mask_empty_args: bool = False,
    foreign_eof_b: bytes | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """Single-pass O(N) extraction of `<tool_call>`, `arguments`, and masked-extra spans."""
    tc_spans: list[tuple[int, int]] = []
    arg_spans: list[tuple[int, int]] = []
    masked_spans: list[tuple[int, int]] = []
    n = len(b_raw)
    cur = start_pos
    while cur < n:
        ts = b_raw.find(b"<tool_call>", cur)
        if ts < 0:
            break
        end_tag = b_raw.find(b"</tool_call>", ts + 11)
        if end_tag < 0:
            break
        te = end_tag + 12
        cur = te
        if mask_empty_args and foreign_eof_b and foreign_eof_b in b_raw[ts + 11:end_tag]:
            masked_spans.append((ts, te))
            continue
        tc_spans.append((ts, te))
        ak = b_raw.find(b'"arguments"', ts + 11, end_tag)
        if ak < 0:
            continue
        colon = b_raw.find(b":", ak + 11, end_tag)
        if colon < 0:
            continue
        p = colon + 1
        while p < end_tag and b_raw[p] in (32, 9, 10, 13):
            p += 1
        if p < end_tag and b_raw[p] == 123:  # '{'
            a_end = _match_json_brace_bytes(b_raw, p, end_tag)
            if a_end > p:
                if mask_empty_args and b_raw[p + 1:a_end - 1].strip() == b"":
                    masked_spans.append((p, a_end))
                else:
                    arg_spans.append((p, a_end))
    return tc_spans, arg_spans, masked_spans


class AtomicThinkMixin:
    def __init__(self, tok):
        super().__init__(tok)
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)

    def think_prefix(self, body):
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow[body[i + 1:end]].any():
            return 0
        return end + (end < len(body))

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        mask_empty_args: bool = False,
        foreign_eof_b: bytes | None = None,
    ) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    skip = self.think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if not skip and b_raw.startswith(b"\n"):
                        pos = 1
                    if not skip and b_raw.startswith(b"<think>", pos):
                        end_t = b_raw.find(b"</think>", pos + 7)
                        pos = (end_t + 8) if end_t >= 0 else len(b_raw)

                    body_cat = loc_cat[skip:skip + len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans, arg_spans, masked_spans = _scan_tool_and_arg_spans_bytes(
                        b_raw, pos, mask_empty_args=mask_empty_args, foreign_eof_b=foreign_eof_b
                    )
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6
                    if masked_spans:
                        ms_arr = np.array([x[0] for x in masked_spans], dtype=np.int64)
                        me_arr = np.array([x[1] for x in masked_spans], dtype=np.int64)
                        jm = np.searchsorted(ms_arr, last_b, side="right") - 1
                        is_mk = is_sc & (jm >= 0) & (last_b < me_arr[np.clip(jm, 0, None)])
                        body_cat[is_mk] = 10

                full_cat[c_start:q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            in_ctx = first_q[inv_arg] < i_arg
            full_cat[arg_pos[in_ctx]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()
