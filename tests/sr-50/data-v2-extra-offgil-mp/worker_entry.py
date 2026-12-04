"""Torch-free pure-Python child worker for OffGILExtraWindowStream."""
import mmap
import os
import pickle
import re
import struct
import sys

import numpy as np
import tiktoken

SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_GOLDEN = 0.6180339887498949
HDR_BYTES = 64


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


class LiteCopyTikTok:
    def __init__(self, st: dict):
        self.pat_str = st["pat_str"]
        self.mergeable_ranks = st["mergeable_ranks"]
        self.system_bodies = st["system_bodies"]
        self.special_tokens = st["special_tokens"]
        self.bos_id = int(st["bos_id"])
        self.eos_id = int(st["eos_id"])
        self.vocab_size = int(st["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self._header_ids = self._enc.encode(SYSTEM_HEADER, allowed_special="all")

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER, start):
            start_body = start + len(SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[: len(prefix)] = prefix
        out[len(prefix) :] = tail
        return out


class LiteTagger:
    """Exact copy of control ToolArgsTokenTagger.tag_session_slice without importing train/torch."""

    def __init__(self, st: dict):
        self.pb = st["pb"]
        self.pb_lens = st["pb_lens"]
        self.sh_id = st["sh_id"]
        self.eh_id = st["eh_id"]
        self.eot_id = st["eot_id"]
        self.asst_ids = st["asst_ids"]
        self.user_ids = st["user_ids"]
        self.sys_ids = st["sys_ids"]
        self.canon_lut = st["canon_lut"]
        self.enabled = bool(st["enabled"])

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True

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
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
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

                full_cat[c_start : q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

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

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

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


def _unpack_tg(word: int) -> tuple:
    return (word & 0xFFFFFFFF), (word >> 32)


def _hygiene_bits(clean_exit: bool = False) -> int:
    has_heavy = int(("torch" in sys.modules) or ("triton" in sys.modules))
    return 1 | (has_heavy << 1) | (4 if clean_exit else 0)


def main():
    shm_fd, ctrl_r, ready_w, shm_size, ppid = map(int, sys.argv[1:6])
    n_bytes_raw = _read_exact(ctrl_r, 8)
    if not n_bytes_raw:
        return
    (cfg_len,) = struct.unpack("<Q", n_bytes_raw)
    cfg_raw = _read_exact(ctrl_r, cfg_len)
    if len(cfg_raw) != cfg_len:
        return
    cfg = pickle.loads(cfg_raw)

    sys.path.insert(0, cfg["es_dir"])
    import extra_stream as es

    mm = mmap.mmap(shm_fd, shm_size)
    os.close(shm_fd)
    hdr = np.ndarray((8,), dtype=np.int64, buffer=mm, offset=0)

    ctok = LiteCopyTikTok(cfg["tok"])
    tagger = LiteTagger(cfg["tagger"])
    wid = int(cfg["wid"])
    sched = list(cfg["sched"])
    rank = int(cfg["rank"])
    world = int(cfg["world"])
    max_T = int(cfg["max_T"])
    slot_bytes = 10 * max_T
    bos_id = ctok.bos_id
    eos_id = ctok.eos_id
    subset_paths = cfg["subset_paths"]
    lang_sorted_subs = cfg["lang_sorted_subs"]
    strip_stub_subs = cfg["strip_stub_subs"]
    lang_sorted_stride = int(cfg["lang_sorted_stride"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tool_call = bool(cfg["require_tool_call"])
    exclude_repos = cfg["exclude_repos"]

    def _stopped() -> bool:
        return bool(hdr[2]) or (os.getppid() != ppid)

    def _encode_one(text: str) -> np.ndarray:
        ids = ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = int(ids[0]) != bos_id
        need_eos = int(ids[-1]) != eos_id
        if need_bos or need_eos:
            out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
            p = 0
            if need_bos:
                out[0] = bos_id
                p = 1
            out[p : p + len(ids)] = ids
            if need_eos:
                out[-1] = eos_id
            return out
        return ids

    def _tag_doc_slice(ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(sub: str):
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip_stub = sub in strip_stub_subs
        mod = world * stride_mult
        pass_idx = 0
        while not _stopped():
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in es._open_gz_lines(path):
                if (line_idx & 63) == 0 and _stopped():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                hdr[3] += 1
                if not es._fast_accept_raw_line(raw, require_res1, require_think, require_tool_call):
                    continue
                try:
                    obj = es.json.loads(raw)
                except Exception:
                    continue
                if require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if exclude_repos:
                    rk = es.canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip_stub:
                    txt = es._strip_trailing_empty_args_turn(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tool_call and "<tool_call>" not in txt:
                    continue
                hdr[4] += 1
                yield txt
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_subset_docs(sub) for sub in uniq_subs}
    dead_subs = set()
    hdr[6] = _hygiene_bits(clean_exit=False)
    sched_pos = (rank + wid) % len(sched)
    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    pack_gen = -1
    doc_seq = wid * 1000003
    cur_slot = None

    def _acquire_slot() -> bool:
        nonlocal cur_slot
        if cur_slot is not None:
            return True
        tok_b = _read_exact(ctrl_r, 4)
        if len(tok_b) != 4 or _stopped():
            return False
        (s_idx,) = struct.unpack("<i", tok_b)
        if s_idx < 0:
            return False
        cur_slot = s_idx
        return True

    def _reset_pack(T: int, gen: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T, pack_gen
        pack_ids = np.full(T, bos_id, dtype=np.int64)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=bool)
        pack_pos = 0
        pack_T = T
        pack_gen = gen

    def _emit_window(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int, gen: int) -> bool:
        nonlocal cur_slot
        if not _acquire_slot():
            return False
        _, cur_gen = _unpack_tg(int(hdr[0]))
        if cur_gen != gen or _stopped():
            return not _stopped()
        base = HDR_BYTES + cur_slot * slot_bytes
        s_ids = np.ndarray((T,), dtype=np.int64, buffer=mm, offset=base)
        s_cats = np.ndarray((T,), dtype=np.uint8, buffer=mm, offset=base + 8 * max_T)
        s_elig = np.ndarray((T,), dtype=np.uint8, buffer=mm, offset=base + 9 * max_T)
        s_ids[:] = ids_1d
        s_cats[:] = cats_1d
        s_elig[:] = elig_1d.view(np.uint8)
        hdr[5] += 1
        hdr[6] = _hygiene_bits(clean_exit=False)
        os.write(ready_w, struct.pack("<iiii", wid, cur_slot, T, gen))
        cur_slot = None
        return True

    try:
        while not _stopped():
            # Acquire destination slot BEFORE reading/encoding next document so full-queue
            # backpressure matches native ExtraWindowStream line-for-line without burning CPU.
            if not _acquire_slot():
                break
            T, gen = _unpack_tg(int(hdr[0]))
            if pack_ids is None or pack_T != T or pack_gen != gen:
                _reset_pack(T, gen)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            if sub in dead_subs:
                if len(dead_subs) == len(uniq_subs):
                    break
                continue
            try:
                txt = next(iters[sub])
            except StopIteration:
                dead_subs.add(sub)
                if len(dead_subs) == len(uniq_subs):
                    break
                continue

            ids = _encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            # Re-check atomic (T, gen) word after potentially multi-ms encode
            cur_T, cur_gen = _unpack_tg(int(hdr[0]))
            if cur_gen != gen:
                _reset_pack(cur_T, cur_gen)
                continue

            if L >= T:
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank) % 1.0
                    off = int(phase * (L - T))
                w_ids = ids[off : off + T].copy()
                w_cats = _tag_doc_slice(ids, off, off + T)
                w_elig = np.ones(T, dtype=bool)
                if off > 0:
                    sf = min(2048, T // 4)
                    w_elig[:sf] = False
                if not _emit_window(w_ids, w_cats, w_elig, T, gen):
                    break
            else:
                cats = _tag_doc_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    es._pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit_window(pack_ids, pack_cats, pack_elig, T, gen):
                        break
                    T, gen = _unpack_tg(int(hdr[0]))
                    _reset_pack(T, gen)
                    if L >= T:
                        continue
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = True
                pack_pos += L
                if pack_pos >= T - 256:
                    es._pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    if not _emit_window(pack_ids, pack_cats, pack_elig, T, gen):
                        break
                    cur_T, cur_gen = _unpack_tg(int(hdr[0]))
                    _reset_pack(cur_T, cur_gen)
    finally:
        try:
            hdr[6] = int(hdr[6]) | _hygiene_bits(clean_exit=True)
            del hdr
            mm.close()
        except Exception:
            pass
        for fd in (ctrl_r, ready_w):
            try:
                os.close(fd)
            except OSError:
                pass


if __name__ == "__main__":
    main()
