"""Exact CPU training role tagger fast path, based on sr-30's 9-class tagger."""
import numpy as np
import re

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


class AtomicThinkMixin:
    def __init__(self, tok, *args, **kwargs):
        super().__init__(tok, *args, **kwargs)
        self.think_open = tok.token_to_id('<think>')
        self.think_close = tok.token_to_id('</think>')
        self.lf = tok.token_to_id('\n')
        # A literal '<' inside a noncanonical prefix could begin a split closing
        # tag. Fall back to byte-level matching if any such token occurs.
        self.slow = np.array([not p or b'<' in p for p in tok.pb], dtype=bool)

    def think_prefix(self, body):
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow[body[i+1:end]].any():
            return 0
        return end + (end < len(body))

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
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
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[skip:skip + len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    if getattr(self, "mask_empty_args", False):
                        arg_spans = [
                            (m.start(1), m.end(1))
                            for m in ARGS_B.finditer(b_raw, pos)
                            if b_raw[m.start(1):m.end(1)].strip() != b"{}"
                        ]
                    else:
                        arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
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

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8):
        # Scoped to the active `[w_lo, w_hi)` window so continuation chunks (`c_lo > 0`) never leak out-of-window antecedents.
        w_lo = max(0, int(c_lo))
        w_hi = min(n_ids, int(c_hi) + 1)
        w_len = w_hi - w_lo
        if w_len >= 2:
            w_cat = full_cat[w_lo:w_hi]
            arg_pos = np.flatnonzero(w_cat == 6)
            arg_pos = arg_pos[arg_pos >= 1]
            if len(arg_pos) > 0:
                ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
                canon_ids = self.canon_lut[ids64]
                bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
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

                first_q = np.full(U, w_len + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)

                is_copy = first_q[inv_arg] < i_arg
                w_cat[arg_pos[is_copy]] = 7

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(w_len, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                w_cat[src_tok_mask & ((w_cat == 0) | (w_cat == 3))] = 8

        return full_cat[c_lo:c_hi].copy()
