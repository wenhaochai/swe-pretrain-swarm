"""Exact CPU training role tagger fast path with 18-category (`0..17`) Axis B1 IT-AntecedentDamp support."""
import re
import numpy as np

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, demote_empty_args: bool = False) -> np.ndarray:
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
                    arg_spans = []
                    empty_arg_spans = []
                    for m in ARGS_B.finditer(b_raw, pos):
                        if demote_empty_args and (not m.group(1)[1:-1].strip()):
                            empty_arg_spans.append((m.start(1), m.end(1)))
                        else:
                            arg_spans.append((m.start(1), m.end(1)))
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
                    if empty_arg_spans:
                        es_arr = np.array([x[0] for x in empty_arg_spans], dtype=np.int64)
                        ee_arr = np.array([x[1] for x in empty_arg_spans], dtype=np.int64)
                        je = np.searchsorted(es_arr, last_b, side="right") - 1
                        is_earg = is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])
                        body_cat[is_earg] = 21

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

        # 18-category (`0..17`) Axis B1 (`IT-AntecedentDamp`) encoding:
        #   - `6, 7`: `args_synth` vs `args_copy` (transducer-canonicalized prequential bigram match)
        #   - `8, 12, 13`: causal First + Nearest antecedent `copy_src` (`k_intra == 1, 2, >=3`)
        #   - `0, 10, 11`: uncopied `tool_dead` (`k_intra == 1, 2, >=3`)
        #   - `14, 15, 16`: spurious hindsight `copy_src` from `tool_dead` (`k_intra == 1, 2, >=3`)
        #   - `17`: spurious hindsight `copy_src` from `think_dead` (`cat=3`)
        ids64 = np.asarray(ids_no_eos, dtype=np.int64) if n_ids >= 2 else None
        canon_ids = self.canon_lut[ids64] if ids64 is not None else None

        k_bin = np.zeros(n_ids, dtype=np.uint8)
        if n_ids >= 8 and canon_ids is not None:
            cu64 = canon_ids.astype(np.uint64)
            h8 = (
                cu64[:-7] * np.uint64(0x9E3779B97F4A7C15)
                ^ cu64[1:-6] * np.uint64(0xBF58476D1CE4E5B9)
                ^ cu64[2:-5] * np.uint64(0x94D049BB133111EB)
                ^ cu64[3:-4] * np.uint64(0xD6E8FEB86659FD93)
                ^ cu64[4:-3] * np.uint64(0xA5A3564E27F8865B)
                ^ cu64[5:-2] * np.uint64(0x880355F21E6D1965)
                ^ cu64[6:-1] * np.uint64(0xC2B2AE3D27D4EB4F)
                ^ cu64[7:] * np.uint64(0x27D4EB2F165667C5)
            )
            m8 = len(h8)
            order8 = np.argsort(h8, kind="mergesort")
            hs8 = h8[order8]
            ne8 = np.empty(m8, dtype=bool)
            ne8[0] = True
            if m8 > 1:
                ne8[1:] = hs8[1:] != hs8[:-1]
            g_starts = np.maximum.accumulate(np.where(ne8, np.arange(m8, dtype=np.int64), 0))
            rank8 = np.arange(m8, dtype=np.int64) - g_starts
            occ8 = np.zeros(m8, dtype=np.uint8)
            occ8[order8] = np.minimum(rank8, 2).astype(np.uint8)
            k_bin[7:] = occ8

        old_src_mask = np.zeros(n_ids, dtype=bool)
        it_src_mask = np.zeros(n_ids, dtype=bool)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2 and canon_ids is not None:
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

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                old_src_mask[valid_qc] = True
                old_src_mask[valid_qc + 1] = True

                cat_q0 = full_cat[q_c]
                cat_q1 = full_cat[q_c + 1]
                cand_m = (cat_q0 == 0) & ((cat_q1 == 0) | (cat_q1 == 2)) & rare_u[u_c]
                if np.any(cand_m):
                    qc_cand = q_c[cand_m]
                    uc_cand = u_c[cand_m]
                    first_src_q = np.full(U, n_ids + 1, dtype=np.int64)
                    np.minimum.at(first_src_q, uc_cand, qc_cand)

                    copy_rare_m = is_copy & rare_u[inv_arg]
                    if np.any(copy_rare_m):
                        u_qr = inv_arg[copy_rare_m]
                        i_qr = i_arg[copy_rare_m]
                        f_picks = first_src_q[u_qr]
                        f_ok = f_picks < i_qr
                        if np.any(f_ok):
                            qf = f_picks[f_ok]
                            it_src_mask[qf] = True
                            it_src_mask[qf + 1] = True

                        cand_packed = np.sort((uc_cand.astype(np.int64) << 32) | qc_cand.astype(np.int64))
                        qry_packed = (u_qr.astype(np.int64) << 32) | i_qr.astype(np.int64)
                        near_idx = np.searchsorted(cand_packed, qry_packed, side="left") - 1
                        near_ok = near_idx >= 0
                        if np.any(near_ok):
                            matched = cand_packed[np.maximum(near_idx, 0)]
                            same_u = near_ok & ((matched >> 32) == u_qr)
                            if np.any(same_u):
                                qn = matched[same_u] & 0xFFFFFFFF
                                it_src_mask[qn] = True
                                it_src_mask[qn + 1] = True

        cat_slice = full_cat[:n_ids]
        is_td = cat_slice == 0
        is_th = cat_slice == 3
        td_plain = is_td & (~old_src_mask)
        cat_slice[td_plain & (k_bin == 1)] = 10
        cat_slice[td_plain & (k_bin == 2)] = 11

        it_td = is_td & it_src_mask
        cat_slice[it_td & (k_bin == 0)] = 8
        cat_slice[it_td & (k_bin == 1)] = 12
        cat_slice[it_td & (k_bin == 2)] = 13
        cat_slice[is_th & it_src_mask] = 8

        spur_td = is_td & old_src_mask & (~it_src_mask)
        cat_slice[spur_td & (k_bin == 0)] = 14
        cat_slice[spur_td & (k_bin == 1)] = 15
        cat_slice[spur_td & (k_bin == 2)] = 16
        cat_slice[is_th & old_src_mask & (~it_src_mask)] = 17

        return full_cat[c_lo:c_hi].copy()
