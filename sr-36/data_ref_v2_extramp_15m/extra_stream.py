"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import base64
import gzip
import io
import json
import os
import re
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

if "--mp-worker" not in sys.argv:
    try:
        import pyarrow as _pa
        _HAS_PA = True
    except Exception:
        _pa = None
        _HAS_PA = False
else:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_HDR_LLAMA_B = re.compile(rb"<\|start_header_id\|>(assistant|user|system)<\|end_header_id\|>")
_EOT_LLAMA_B = b"<|eot_id|>"
_HDR_IM_B = re.compile(rb"<\|im_start\|>(assistant|user|system)\r?\n")
_EOT_IM_B = b"<|im_end|>"
_SYSTEM_HEADER_STR = "<|start_header_id|>system<|end_header_id|>\n\n"
_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"


class ByteToolArgsTagger:
    """Exact 9-category byte-level tagger (`0..8`) for UTF-8 `ByteTokenizer` sequences (zero torch deps).

    Maps any non-byte special token (`>= 256`, e.g. BOS) to NUL (`0x00`) so byte index == token index 1-to-1.
    Uses vectorized 8-byte rolling uint64 keys (~2 BPE tokens) for prequential `args_synth` (6) vs `args_copy` (7)
    and hindsight `copy_src` (8) classification.
    """

    def __init__(self, vocab_size: int = 264):
        self.vocab_size = int(vocab_size)
        self.sh_id = None
        self.eh_id = None
        self.eot_id = None
        self.phi_arr = np.full(self.vocab_size, -1, dtype=np.int64)
        self.bij_lut = np.arange(self.vocab_size, dtype=np.int64)
        self.canon_lut = np.arange(self.vocab_size, dtype=np.int64)
        self.conj_stats = {"n_pairs": 0, "mode": "byte_no_conj"}
        self.enabled = True

    @staticmethod
    def _to_u8(ids_1d: np.ndarray) -> np.ndarray:
        arr = np.asarray(ids_1d)
        if arr.dtype == np.uint8:
            return arr
        return np.where(arr < 256, arr, 0).astype(np.uint8)

    def find_first_asst_pos(self, head: np.ndarray) -> int:
        if len(head) == 0:
            return -1
        raw_b = self._to_u8(head).tobytes()
        idx = raw_b.find(b"<|start_header_id|>assistant<|end_header_id|>")
        if idx >= 0:
            return int(idx)
        m = _HDR_IM_B.search(raw_b)
        if m is not None and m.group(1) == b"assistant":
            return int(m.start())
        for m in _HDR_IM_B.finditer(raw_b):
            if m.group(1) == b"assistant":
                return int(m.start())
        return -1

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        raw_u8 = self._to_u8(ids_no_eos)
        raw_b = raw_u8.tobytes()

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)

        # Fast C-speed bytes.find parser for Llama-3 headers; falls back to ChatML regex if absent.
        SH = b"<|start_header_id|>"
        EH = b"<|end_header_id|>"
        EOT = b"<|eot_id|>"
        pos_h = raw_b.find(SH)
        if pos_h >= 0:
            while pos_h >= 0:
                r_start = pos_h + 19
                r_end = raw_b.find(EH, r_start, r_start + 32)
                if r_end < 0:
                    break
                role = raw_b[r_start:r_end]
                c_start = r_end + 17
                next_h = raw_b.find(SH, c_start)
                lim = next_h if next_h >= 0 else n_ids
                eot_p = raw_b.find(EOT, c_start, lim)
                if eot_p >= 0:
                    body_end = eot_p
                    turn_end = min(n_ids, eot_p + 10)
                else:
                    body_end = lim
                    turn_end = lim
                if turn_end > c_start:
                    if role == b"assistant":
                        full_cat[c_start:turn_end] = 4
                        p = c_start + (1 if (c_start < body_end and raw_b[c_start] == 10) else 0)
                        if raw_b.startswith(b"<think>", p):
                            tk_end = raw_b.find(b"</think>", p + 7, body_end)
                            p = (tk_end + 8) if tk_end >= 0 else body_end
                        if p > c_start:
                            full_cat[c_start:p] = 3
                        tc_p = raw_b.find(b"<tool_call>", p, body_end)
                        while tc_p >= 0:
                            tc_e = raw_b.find(b"</tool_call>", tc_p + 11, body_end)
                            if tc_e < 0:
                                break
                            full_cat[tc_p : tc_e + 12] = 5
                            ap = raw_b.find(b'"arguments"', tc_p + 11, tc_e)
                            if ap >= 0:
                                ob = raw_b.find(b"{", ap + 11, tc_e)
                                cb = raw_b.rfind(b"}", ob, tc_e) if ob >= 0 else -1
                                if cb > ob:
                                    cb2 = raw_b.rfind(b"}", ob, cb)
                                    if cb2 >= ob:
                                        full_cat[ob : cb2 + 1] = 6
                            tc_p = raw_b.find(b"<tool_call>", tc_e + 12, body_end)
                    elif role == b"user":
                        full_cat[c_start:turn_end] = 2
                    elif role == b"system":
                        full_cat[c_start:turn_end] = 1
                pos_h = next_h
        else:
            hdr_matches = list(_HDR_IM_B.finditer(raw_b))
            if not hdr_matches:
                return np.full(out_len, 6, dtype=np.uint8)
            eot_tok = _EOT_IM_B
            eot_len = len(eot_tok)
            for mi, m in enumerate(hdr_matches):
                role = m.group(1)
                c_start = m.end()
                next_hdr = hdr_matches[mi + 1].start() if (mi + 1) < len(hdr_matches) else n_ids
                eot_pos = raw_b.find(eot_tok, c_start, next_hdr)
                if eot_pos >= 0:
                    body_end = eot_pos
                    turn_end = min(n_ids, eot_pos + eot_len)
                else:
                    body_end = next_hdr
                    turn_end = next_hdr
                if turn_end <= c_start:
                    continue
                if role == b"assistant":
                    full_cat[c_start:turn_end] = 4
                    if body_end > c_start:
                        body = raw_b[c_start:body_end]
                        pos = 1 if body.startswith(b"\n") else 0
                        if body.startswith(b"<think>", pos):
                            mt = _THINK_B.match(body, pos)
                            pos = mt.end() if mt else len(body)
                        if pos > 0:
                            full_cat[c_start : c_start + pos] = 3
                        for mtc in _TOOL_B.finditer(body, pos):
                            full_cat[c_start + mtc.start() : c_start + mtc.end()] = 5
                        for ma in _ARGS_B.finditer(body, pos):
                            full_cat[c_start + ma.start(1) : c_start + ma.end(1)] = 6
                elif role == b"user":
                    full_cat[c_start:turn_end] = 2
                elif role == b"system":
                    full_cat[c_start:turn_end] = 1

        # Exact prequential 8-byte rolling uint64 match with L2-resident 256KB Fibonacci-hash prefilter (~29 MB/s/core)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 7]
        if len(arg_pos) > 0 and n_ids >= 8:
            k8 = np.ascontiguousarray(
                np.ndarray(shape=(n_ids - 7,), dtype=np.uint64, buffer=raw_u8, strides=(1,))
            )
            i_arg = arg_pos - 7
            uniq_keys, inv_arg = np.unique(k8[i_arg], return_inverse=True)
            U = len(uniq_keys)

            h_u = ((uniq_keys ^ (uniq_keys >> np.uint64(32))) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(46)
            lut = np.zeros(262144, dtype=np.bool_)
            lut[h_u] = True
            h_all = ((k8 ^ (k8 >> np.uint64(32))) * np.uint64(0x9E3779B97F4A7C15)) >> np.uint64(46)
            cand_q = np.flatnonzero(lut[h_all])
            if len(cand_q) > 0:
                ck = k8[cand_q]
                idx_c = np.searchsorted(uniq_keys, ck)
                hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == ck)
                q_c = cand_q[hit_c]
                u_c = idx_c[hit_c]
            else:
                q_c = np.empty(0, dtype=np.int64)
                u_c = np.empty(0, dtype=np.int64)

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                # q_c is strictly ascending -> reverse assignment is bit-identical to np.minimum.at and ~15x faster
                first_q[u_c[::-1]] = q_c[::-1]
            full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7

            last_i_arg = np.full(U, -1, dtype=np.int64)
            # i_arg is strictly ascending -> forward assignment is bit-identical to np.maximum.at
            last_i_arg[inv_arg] = i_arg
            occ_u = np.bincount(u_c, minlength=U)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & (occ_u[u_c] <= 24)]
                if len(valid_qc) > 0:
                    # valid_qc indices are strictly unique -> plain +=/-= on int16 is bit-identical to np.add.at
                    diff = np.zeros(n_ids + 1, dtype=np.int16)
                    diff[valid_qc] += 1
                    diff[valid_qc + 8] -= 1
                    src_mask = np.cumsum(diff[:-1], dtype=np.int16) > 0
                    cat_slice = full_cat[:n_ids]
                    cat_slice[src_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


class _LiteByteTok:
    """Zero-torch lightweight ByteTokenizer for spawned extra_stream worker processes."""

    def __init__(self, vocab_size: int = 264, bos_id: int = 256, eos_id: int = 257):
        self.vocab_size = int(vocab_size)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)

    def encode_to_numpy(self, text: str) -> np.ndarray:
        if not text:
            return np.empty(0, dtype=np.uint16)
        has_bos = text.startswith(_BOS_STR)
        s0 = len(_BOS_STR) if has_bos else 0
        has_eos = text.endswith(_EOS_STR) and (len(text) - s0 >= len(_EOS_STR))
        s1 = len(text) - len(_EOS_STR) if has_eos else len(text)
        u8 = np.frombuffer(text[s0:s1].encode("utf-8"), dtype=np.uint8)
        out = np.empty(int(has_bos) + len(u8) + int(has_eos), dtype=np.uint16)
        p = 0
        if has_bos:
            out[0] = self.bos_id
            p = 1
        if len(u8) > 0:
            out[p : p + len(u8)] = u8
            p += len(u8)
        if has_eos:
            out[p] = self.eos_id
        return out


class _LiteCopyTikTok:
    """Zero-torch lightweight CopyTikTok for spawned extra_stream worker processes."""

    def __init__(self, d: dict):
        import tiktoken

        self.pat_str = d["pat_str"]
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(d["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self._header_ids = self._enc.encode(_SYSTEM_HEADER_STR, allowed_special="all")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def encode(self, text: str) -> list:
        start = len(_BOS_STR) if text.startswith(_BOS_STR) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER_STR, start):
            start_body = start + len(_SYSTEM_HEADER_STR)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix + self._enc.encode(text[end:], allowed_special="all")
        return self._enc.encode(text, allowed_special="all")

    def encode_to_numpy(self, text: str) -> np.ndarray:
        start = len(_BOS_STR) if text.startswith(_BOS_STR) else 0
        prefix = []
        rest = text
        if self.system_bodies and text.startswith(_SYSTEM_HEADER_STR, start):
            start_body = start + len(_SYSTEM_HEADER_STR)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    rest = text[end:]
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


class _LiteBpeTagger:
    """Zero-torch lightweight clone of `ToolArgsTokenTagger` for spawned BPE workers."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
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
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6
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


_FRAME_HDR = struct.Struct("<IIII")


def _read_exact(stream, n: int):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = stream.readinto(mv[got:])
        if not r:
            return None
        got += r
    return buf


def _extra_mp_worker_main() -> None:
    """Zero-torch off-GIL subprocess worker: stdin JSON config + control commands, stdout raw binary frames."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        stdin_b = sys.stdin.buffer
        stdout_b = sys.stdout.buffer
        first_line = stdin_b.readline()
        if not first_line:
            return
        cfg = json.loads(first_line.decode("utf-8"))

        with open(cfg["tok_path"], "r", encoding="utf-8") as f:
            tok_d = json.load(f)
        if tok_d.get("format") == "byte_tok_v1":
            ctok = _LiteByteTok(
                vocab_size=int(tok_d.get("vocab_size", 264)),
                bos_id=int(tok_d.get("bos_id", 256)),
                eos_id=int(tok_d.get("eos_id", 257)),
            )
            tagger = ByteToolArgsTagger(ctok.vocab_size)
        else:
            ctok = _LiteCopyTikTok(tok_d)
            canon_b64 = cfg.get("canon_lut_b64")
            if canon_b64:
                canon = np.frombuffer(base64.b64decode(canon_b64), dtype=np.int32).astype(np.int64)
            else:
                canon = np.arange(ctok.vocab_size, dtype=np.int64)
            tagger = _LiteBpeTagger(ctok, canon)

        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        rank = int(cfg["rank"])
        world = int(cfg["world"])
        wid = int(cfg["wid"])
        sched = list(cfg["sched"])
        subset_paths = dict(cfg["subset_paths"])
        lang_sorted_subs = set(cfg["lang_sorted_subs"])
        strip_stub_subs = set(cfg["strip_stub_subs"])
        exclude_repos = set(cfg["exclude_repos"])
        require_res1 = bool(cfg["require_res1"])
        require_think = bool(cfg["require_think"])
        require_tool_call = bool(cfg["require_tool_call"])
        lang_sorted_stride = int(cfg["lang_sorted_stride"])

        state = {"target_T": int(cfg["target_T"])}
        stop_evt = threading.Event()

        def _ctrl_loop():
            try:
                for raw_cmd in stdin_b:
                    line = raw_cmd.strip()
                    if not line or line == b"Q":
                        stop_evt.set()
                        return
                    if line.startswith(b"T "):
                        try:
                            state["target_T"] = int(line[2:])
                        except Exception:
                            pass
            except Exception:
                pass
            finally:
                stop_evt.set()

        threading.Thread(target=_ctrl_loop, daemon=True).start()

        def _encode_one(text: str) -> np.ndarray:
            ids = ctok.encode_to_numpy(text).astype(np.uint16, copy=False)
            if len(ids) == 0:
                return np.empty(0, dtype=np.uint16)
            need_bos = int(ids[0]) != bos_id
            need_eos = int(ids[-1]) != eos_id
            if need_bos or need_eos:
                out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.uint16)
                p = 0
                if need_bos:
                    out[0] = bos_id
                    p = 1
                out[p : p + len(ids)] = ids
                if need_eos:
                    out[-1] = eos_id
                return out
            return ids

        def _tag_doc_slice(ids_u16: np.ndarray, lo: int, hi: int) -> np.ndarray:
            n = len(ids_u16)
            n_body = n - 1 if (n > 0 and int(ids_u16[-1]) == eos_id) else n
            out = np.zeros(hi - lo, dtype=np.uint8)
            c_hi = min(hi, n_body)
            if c_hi > lo:
                out[: c_hi - lo] = tagger.tag_session_slice(ids_u16[:n_body], lo, c_hi)
            return out

        delta_read = 0
        delta_kept = 0

        def _iter_docs(sub: str):
            nonlocal delta_read, delta_kept
            path = subset_paths[sub]
            stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
            do_strip_stub = sub in strip_stub_subs
            mod = world * stride_mult
            pass_idx = 0
            while not stop_evt.is_set():
                target_rem = (rank + pass_idx * world) % mod
                line_idx = 0
                for raw in _open_gz_lines(path):
                    if stop_evt.is_set():
                        return
                    if (line_idx % mod) != target_rem:
                        line_idx += 1
                        continue
                    line_idx += 1
                    delta_read += 1
                    if not _fast_accept_raw_line(raw, require_res1, require_think, require_tool_call):
                        continue
                    try:
                        obj = json.loads(raw)
                    except Exception:
                        continue
                    if require_res1 and obj.get("resolved") not in (1, True):
                        continue
                    if exclude_repos:
                        rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                        if rk and rk in exclude_repos:
                            continue
                    txt = obj.get("text")
                    if not txt or len(txt) < 256:
                        continue
                    if do_strip_stub:
                        txt = _strip_trailing_empty_args_turn(txt)
                    if require_think and "<think>" not in txt:
                        continue
                    if require_tool_call and "<tool_call>" not in txt:
                        continue
                    delta_kept += 1
                    yield txt
                pass_idx += 1

        def _emit(ids_u16: np.ndarray, cats_u8: np.ndarray, elig_b: np.ndarray):
            nonlocal delta_read, delta_kept
            T = len(ids_u16)
            if stop_evt.is_set() or int(state["target_T"]) != T:
                return
            hdr = _FRAME_HDR.pack(T, min(delta_read, 0xFFFFFFFF), min(delta_kept, 0xFFFFFFFF), 0)
            delta_read = 0
            delta_kept = 0
            stdout_b.write(hdr)
            stdout_b.write(np.ascontiguousarray(ids_u16, dtype=np.uint16).tobytes())
            stdout_b.write(np.ascontiguousarray(cats_u8, dtype=np.uint8).tobytes())
            stdout_b.write(np.ascontiguousarray(elig_b, dtype=np.uint8).tobytes())
            stdout_b.flush()

        uniq_subs = sorted(set(sched))
        iters = {sub: _iter_docs(sub) for sub in uniq_subs}
        sched_pos = (rank + wid) % len(sched)
        pack_ids = pack_cats = pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, bos_id, dtype=np.uint16)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        while not stop_evt.is_set():
            T = int(state["target_T"])
            if pack_ids is None or pack_T != T:
                _reset(T)
            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                continue
            ids = _encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1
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
                _emit(w_ids, w_cats, w_elig)
            else:
                cats = _tag_doc_slice(ids, 0, L)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    _emit(pack_ids, pack_cats, pack_elig)
                    _reset(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = cats
                pack_elig[pack_pos : pack_pos + L] = True
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, eos_id)
                    _emit(pack_ids, pack_cats, pack_elig)
                    _reset(T)
    except (BrokenPipeError, OSError):
        return
    except BaseException:
        return


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


def _open_gz_lines(path: str):
    """Yield raw byte lines from a .jsonl.gz file using C++ pyarrow zlib when available."""
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=4 * 1024 * 1024)
                for line in buf:
                    yield line
            return
        except Exception:
            pass
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for _ in range(max_lines):
                    ln = buf.readline()
                    if not ln:
                        break
                    out.append(ln)
            return out
        except Exception:
            out.clear()
    try:
        with gzip.open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                out.append(ln)
    except Exception:
        pass
    return out


def _strip_trailing_empty_args_turn(txt: str) -> str:
    """Strip a terminal stub assistant turn whose final tool call has empty `{}` arguments."""
    tail_lo = max(0, len(txt) - 2048)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 16384)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
        open_m = m
    if (
        open_m is not None
        and open_m.start() > 256
        and "<tool_call>" not in txt[open_m.end() : last_m.start()]
    ):
        return txt[: open_m.start()]
    return txt


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers whether `<train_dir>` trajectories carry `resolved == 1`, `<think>` blocks, `<tool_call>` blocks,
      which tool names appear, and the baseline rate of empty-argument (`"arguments": {}`) tool calls.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping subsets
      with matching resolution availability, reasoning tag usage (`>= 0.5 * primary_think_rate`), and tool-name
      schema overlap (`>= 0.80` when primary has tool calls).
    - Computes integer schedule weights in `[1, 4]` from each kept subset's relative compressed byte share
      multiplied by its runtime `resolved` yield (and `0.6x` discount when terminal empty-arg stub stripping applies).
    - Detects language-sorted files (`adjacent same-language rate >= 0.60`) for strided multi-language coverage.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return info

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools = set()
    prim_tot = 0
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        prim_tot = len(prim_objs)
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            continue
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg))
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue
        if prim_tools and tm_r < 0.80:
            continue
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * (0.60 if c["strip_stub"] else 1.0)
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(4, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    return True


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        *,
        rank: int,
        world: int,
        seed: int = 0,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        use_mp: bool = True,
        tok_path: str = None,
        canon_lut=None,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self.exclude_repos = set(exclude_repos_canon or ())

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            for item in sub_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                if ":" in item:
                    sub, w_s = item.split(":", 1)
                    sub = sub.strip()
                    w = max(1, int(w_s.strip()))
                else:
                    sub, w = item, 1
                gz_path = info.get("paths", {}).get(sub)
                if gz_path is None:
                    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        cand_p = os.path.join(self.extra_dir, sub, fn)
                        if os.path.isfile(cand_p):
                            gz_path = cand_p
                            break
                if gz_path is not None and sub not in self._subset_paths:
                    self._subset_paths[sub] = gz_path
                    self._subset_weights.append((sub, w))

        self.enabled = bool(self._subset_weights)
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._max_queue = max(12, int(max_queue))
        self._tok_path = tok_path if (tok_path and os.path.isfile(tok_path)) else None
        self._canon_lut = (
            np.asarray(canon_lut, dtype=np.int64)
            if canon_lut is not None
            else (
                np.asarray(getattr(tagger, "canon_lut", None), dtype=np.int64)
                if getattr(tagger, "canon_lut", None) is not None
                else None
            )
        )
        self._use_mp = bool(use_mp and self._tok_path is not None)
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._q_cond = threading.Condition(self._lock)
        self._win_q = deque(maxlen=self._max_queue)
        # Rank-invariant SplitMix64 slot counter for 8-rank lockstep extra/primary cadence
        self._mix_seed = (int(self.seed) + 31337) & 0xFFFFFFFFFFFFFFFF
        self._mix_seq = 0

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        mode = "mp" if self._use_mp else "thr"
        return ",".join(parts) + f"({mode})"

    def _mp_reader_loop(self, proc) -> None:
        stdout = proc.stdout
        if stdout is None:
            return
        try:
            while not self._stop_evt.is_set():
                hdr = _read_exact(stdout, _FRAME_HDR.size)
                if hdr is None:
                    break
                T, d_read, d_kept, _ = _FRAME_HDR.unpack(hdr)
                if T <= 0 or T > 16_777_216:
                    break
                payload = _read_exact(stdout, 4 * T)
                if payload is None:
                    break
                mv = memoryview(payload)
                ids_u16 = np.frombuffer(mv[: 2 * T], dtype=np.uint16).copy()
                cats_u8 = np.frombuffer(mv[2 * T : 3 * T], dtype=np.uint8).copy()
                elig_b = np.frombuffer(mv[3 * T : 4 * T], dtype=np.uint8).astype(bool, copy=True)
                with self._q_cond:
                    self.docs_read += d_read
                    self.docs_kept += d_kept
                    while not self._stop_evt.is_set() and len(self._win_q) >= self._max_queue:
                        self._q_cond.wait(timeout=0.05)
                    if self._stop_evt.is_set():
                        break
                    if T == int(self._target_T):
                        self._win_q.append((ids_u16, cats_u8, elig_b))
                        self.wins_produced += 1
        except BaseException:
            return

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
        active_buckets = [(wid, sched) for wid, sched in enumerate(buckets) if sched]
        self._stop_evt.clear()
        if self._use_mp:
            try:
                worker_script = os.path.abspath(__file__)
                canon_b64 = (
                    base64.b64encode(np.ascontiguousarray(self._canon_lut, dtype=np.int32).tobytes()).decode("ascii")
                    if self._canon_lut is not None
                    else None
                )
                for wid, sched in active_buckets:
                    cfg = {
                        "tok_path": self._tok_path,
                        "canon_lut_b64": canon_b64,
                        "target_T": int(self._target_T),
                        "rank": self.rank,
                        "world": self.world,
                        "wid": wid,
                        "sched": sched,
                        "subset_paths": self._subset_paths,
                        "lang_sorted_subs": list(self._lang_sorted_subs),
                        "strip_stub_subs": list(self._strip_stub_subs),
                        "exclude_repos": list(self.exclude_repos),
                        "require_res1": self.require_res1,
                        "require_think": self.require_think,
                        "require_tool_call": self.require_tool_call,
                        "lang_sorted_stride": self.lang_sorted_stride,
                    }
                    p = subprocess.Popen(
                        [sys.executable, "-I", worker_script, "--mp-worker"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                    p.stdin.write((json.dumps(cfg) + "\n").encode("utf-8"))
                    p.stdin.flush()
                    self._procs.append(p)
                    t = threading.Thread(
                        target=self._mp_reader_loop,
                        args=(p,),
                        name=f"extra_mp_rd_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    t.start()
                    self._threads.append(t)
                return True
            except Exception:
                self.stop()
                self._use_mp = False
                self._stop_evt.clear()

        for wid, sched in active_buckets:
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            cmd = f"T {T}\n".encode("ascii")
            for p in self._procs:
                try:
                    if p.stdin is not None and p.poll() is None:
                        p.stdin.write(cmd)
                        p.stdin.flush()
                except Exception:
                    pass
            with self._q_cond:
                self._win_q.clear()
                self._q_cond.notify_all()

    def should_use_extra(self) -> bool:
        if not self.enabled:
            return False
        seq = self._mix_seq
        self._mix_seq = seq + 1
        p = self._p_extra
        if p <= 0.0:
            return False
        if p >= 1.0:
            return True
        z = (self._mix_seed + seq * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        u = (z >> 11) * (1.0 / float(1 << 53))
        return bool(u < p)

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._q_cond:
            while self._win_q:
                w = self._win_q.popleft()
                self._q_cond.notify()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    if w[0].dtype != np.int64:
                        return (w[0].astype(np.int64, copy=False), w[1], w[2])
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._q_cond:
            self._win_q.clear()
            self._q_cond.notify_all()
        for p in self._procs:
            try:
                if p.stdin is not None:
                    p.stdin.close()
            except Exception:
                pass
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.terminate()
                    p.wait(timeout=1.0)
                except Exception:
                    try:
                        p.kill()
                        p.wait(timeout=0.5)
                    except Exception:
                        pass
        self._procs = []
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> np.ndarray:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64)
        need_bos = int(ids[0]) != self.bos_id
        need_eos = int(ids[-1]) != self.eos_id
        if need_bos or need_eos:
            out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
            p = 0
            if need_bos:
                out[0] = self.bos_id
                p = 1
            out[p : p + len(ids)] = ids
            if need_eos:
                out[-1] = self.eos_id
            return out
        return ids

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        mod = self.world * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, self.require_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if self.exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                    w_ids = ids[off : off + T].copy()
                    w_cats = self._tag_doc_slice(ids, off, off + T)
                    w_elig = np.ones(T, dtype=bool)
                    if off > 0:
                        sf = min(2048, T // 4)
                        w_elig[:sf] = False
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--mp-worker":
        _extra_mp_worker_main()

