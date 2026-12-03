#!/usr/bin/env python3
"""Zero-GPU-idle background streamer/tokenizer for /data/train/extra/.

Launched as an independent subprocess on rank 0 (no fork() after CUDA/NCCL init,
no GIL contention with GPU training ranks). Decompresses /data/train/extra/<sub >/sessions.jsonl.gz,
applies curated <think> and resolved filters, encodes with the freshly fitted CopyTikTok,
pre-tags with ToolArgsTokenTagger, and atomically publishes read-only mmap shards:
  t{tier}_{idx:04d}.tok.u16
  t{tier}_{idx:04d}.cat.u8
  t{tier}_{idx:04d}.off.npy
  t{tier}_{idx:04d}.ready.json  (atomic os.replace)
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# Ensure local submission modules import cleanly (no torch/triton/model/train import!)
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    from atomic_tagger import AtomicThinkMixin as _AtomicThinkMixin  # noqa: E402
except Exception:
    _AtomicThinkMixin = None


_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def _rfc8259_escape_bytes(b: bytes) -> bytes:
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


class _FastCopyTikTok:
    """Pure-Python/tiktoken CopyTikTok loader (0 torch/triton imports, bit-exact with model.CopyTikTok)."""

    prepend_bos = True

    def __init__(self, d: Dict):
        import tiktoken

        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.pat_str = d["pat_str"]
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(d["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)

    def encode(self, text: str) -> list:
        return self._enc.encode(text, allowed_special="all")

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return self._enc.encode_batch(texts, num_threads=max(1, int(num_threads)), allowed_special="all")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def build_canon_lut(self) -> np.ndarray:
        V = self.vocab_size
        canon_lut = np.arange(V, dtype=np.int64)
        bij_lut = np.full(V, -1, dtype=np.int64)
        specials_set = set(self.special_tokens.values())
        mr = self.mergeable_ranks

        fwd_edges = {}
        escaped_targets = set()
        for b_seq, tid in mr.items():
            if tid < 0 or tid >= V or tid in specials_set or not b_seq:
                continue
            b_esc = _rfc8259_escape_bytes(b_seq)
            if b_esc != b_seq:
                dst = mr.get(b_esc, -1)
                if 0 <= dst < V and dst != tid and dst not in specials_set:
                    fwd_edges[int(tid)] = int(dst)
                    escaped_targets.add(int(dst))

        for src, dst in sorted(fwd_edges.items()):
            if src not in escaped_targets and bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                canon_lut[dst] = src

        for src, dst in sorted(fwd_edges.items()):
            if src in escaped_targets:
                canon_lut[dst] = int(canon_lut[src])

        nl_id = mr.get(b"\n", -1)
        if 0 <= nl_id < V and nl_id not in specials_set:
            for b_seq, tid in mr.items():
                tid_i = int(tid)
                if 0 <= tid_i < V and tid_i not in specials_set and b_seq:
                    if _RE_GUTTER_BYTES.match(b_seq) is not None:
                        canon_lut[tid_i] = int(nl_id)
        return canon_lut


class _HFWorkerTokenizer:
    """Universal HuggingFace tokenizer.json adapter (e.g. stock 128K Inkling/Llama-3, zero torch imports)."""

    prepend_bos = False

    def __init__(self, path: str):
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(path)
        self.vocab_size = int(self._tok.get_vocab_size())
        bos = self._tok.token_to_id("<|begin_of_text|>")
        eos = self._tok.token_to_id("<|end_of_text|>")
        if eos is None:
            eos = self._tok.token_to_id("<|eot_id|>")
        self.bos_id = int(bos) if bos is not None else 0
        self.eos_id = int(eos) if eos is not None else self.bos_id
        try:
            dec = self._tok.decode_batch([[i] for i in range(self.vocab_size)], skip_special_tokens=False)
            pb = [s.encode("utf-8", errors="replace") for s in dec]
        except Exception:
            pb = [b""] * self.vocab_size
            for i in range(self.vocab_size):
                try:
                    pb[i] = self._tok.decode([i], skip_special_tokens=False).encode("utf-8", errors="replace")
                except Exception:
                    pb[i] = b""
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)

    def encode(self, text: str) -> list:
        return self._tok.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        return [enc.ids for enc in self._tok.encode_batch(texts, add_special_tokens=False)]

    def token_to_id(self, s: str):
        return self._tok.token_to_id(s)

    def build_canon_lut(self) -> np.ndarray:
        return np.arange(self.vocab_size, dtype=np.int64)


def _load_worker_tokenizer(path: str):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict) and "tokens_b64" in d and "pat_str" in d:
        return _FastCopyTikTok(d)
    return _HFWorkerTokenizer(path)


class _StandaloneBaseTagger:
    """Zero-torch pure-NumPy 9-class role tagger bit-exact with train.ToolArgsTokenTagger."""

    def __init__(self, tok, mask_empty_args: bool = False):
        self.mask_empty_args = bool(mask_empty_args)
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = tok.build_canon_lut()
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

    def tag_session_slice(
        self,
        ids_no_eos: np.ndarray,
        c_lo: int,
        c_hi: int,
        mask_empty_args: bool = None,
        copy_split: bool = True,
    ) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)
        eff_mask_empty = self.mask_empty_args if mask_empty_args is None else bool(mask_empty_args)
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
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)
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
                    body_cat = loc_cat[:len(body_ids)]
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
                        nonempty = []
                        empty = []
                        for s0, e0 in arg_spans:
                            if eff_mask_empty and b_raw[s0:e0].strip() == b"{}":
                                empty.append((s0, e0))
                            else:
                                nonempty.append((s0, e0))
                        if nonempty:
                            s_arr = np.array([x[0] for x in nonempty], dtype=np.int64)
                            e_arr = np.array([x[1] for x in nonempty], dtype=np.int64)
                            j = np.searchsorted(s_arr, last_b, side="right") - 1
                            body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6
                        if empty:
                            es_arr = np.array([x[0] for x in empty], dtype=np.int64)
                            ee_arr = np.array([x[1] for x in empty], dtype=np.int64)
                            je = np.searchsorted(es_arr, last_b, side="right") - 1
                            body_cat[is_sc & (je >= 0) & (last_b < ee_arr[np.clip(je, 0, None)])] = 1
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

        if copy_split:
            arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
            arg_pos = arg_pos[arg_pos >= 1]
            if len(arg_pos) > 0 and n_ids >= 2:
                ids64 = np.asarray(ids_no_eos, dtype=np.int64)
                canon_ids = np.asarray(self.canon_lut[ids64], dtype=np.int64)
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
                first_q = np.full(U, n_ids + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)
                full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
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


if _AtomicThinkMixin is not None:
    class _WorkerRoleTagger(_AtomicThinkMixin, _StandaloneBaseTagger):
        pass
else:
    _WorkerRoleTagger = _StandaloneBaseTagger


_RE_SYS = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>\n(.*?)<\|eot_id\|>", re.S)
_RE_TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_RE_TR = re.compile(r"<tool_response>(\n?)(.*?)</tool_response>", re.S)
_RE_TR_HDR = re.compile(r"^([A-Z][A-Z0-9_ ]{2,24}:\n)")
_RE_EXT = re.compile(r'[A-Za-z0-9_-]/[^/\s"\'`<>]*?\.([a-z][a-z0-9]{0,5})\b')
_RE_WS_ROOT = re.compile(r"(?<![A-Za-z0-9_.-])(/[a-zA-Z][a-zA-Z0-9_-]{2,20})(?=/[A-Za-z0-9_.-]|[\"\'\s,:;\)])")
_CHR4_BINS = 2048


def _iter_jsonl_gz_head(path: str, max_lines: int) -> Iterator[bytes]:
    """Read at most `max_lines` lines from a .jsonl.gz using small chunks (fast profiling)."""
    n = 0
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip") as s:
            rem = b""
            while n < max_lines:
                buf = s.read(256 << 10)
                if not buf:
                    break
                rem += buf
                parts = rem.split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    if ln:
                        yield ln
                        n += 1
                        if n >= max_lines:
                            return
            if rem and n < max_lines:
                yield rem
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                yield ln
                n += 1
                if n >= max_lines:
                    return


def _profile_jsonl_gz(path: str, max_docs: int = 24, res1_prefer: bool = False) -> Dict:
    """Fast runtime empirical profile of a sessions.jsonl.gz (zero hardcoded names/prompts)."""
    n_seen = 0
    n_used = 0
    n_think = 0
    n_res1 = 0
    sys_hashes = set()
    sys_body_counts: Counter = Counter()
    sys_bodies: Dict[str, str] = {}
    tool_counts: Counter = Counter()
    tool_arg_keys: Dict[str, Counter] = {}
    empty_tool_docs: Counter = Counter()
    empty_tool_after_docs: Counter = Counter()
    last_tool_counts: Counter = Counter()
    ext_counts: Counter = Counter()
    lang_counts: Counter = Counter()
    n_lang_seen = 0
    ws_tc_counts: Counter = Counter()
    ws_doc_counts: Counter = Counter()
    chr4 = np.zeros(_CHR4_BINS, dtype=np.float64)
    n_tr = 0
    n_tr_nl = 0
    n_tr_json = 0
    tr_json_key_chars: Counter = Counter()
    tr_hdr_counts: Counter = Counter()
    fallback_docs = []

    def _accum_doc(txt: str, lang_val: str = ""):
        nonlocal n_think, n_tr, n_tr_nl, n_tr_json, n_lang_seen
        if lang_val:
            lang_counts[lang_val] += 1
            n_lang_seen += 1
        if "<think>" in txt:
            n_think += 1
        m_sys = _RE_SYS.search(txt[:24000])
        if m_sys:
            sb = m_sys.group(1)
            sh = hashlib.sha1(sb.encode("utf-8", "ignore")).hexdigest()[:16]
            sys_hashes.add(sh)
            sys_body_counts[sh] += 1
            if sh not in sys_bodies:
                sys_bodies[sh] = sb
        doc_tools: List[str] = []
        seen_empty_first_end: Dict[str, int] = {}
        seen_ws_doc = set()
        doc_ext_counts: Counter = Counter()
        for m_tc in _RE_TC.finditer(txt):
            body = m_tc.group(1)
            for em in _RE_EXT.finditer(body[:1024]):
                doc_ext_counts[em.group(1)] += 1
            for wm in _RE_WS_ROOT.finditer(body):
                wr = wm.group(1)
                ws_tc_counts[wr] += 1
                seen_ws_doc.add(wr)
            try:
                tc = json.loads(body)
                nm = str(tc.get("name", ""))
                args_val = tc.get("arguments", "")
                if isinstance(args_val, str) and args_val.strip().startswith("{"):
                    try:
                        args_val = json.loads(args_val)
                    except Exception:
                        pass
                if nm:
                    tool_counts[nm] += 1
                    doc_tools.append(nm)
                    if isinstance(args_val, dict) and args_val:
                        kc = tool_arg_keys.setdefault(nm, Counter())
                        for ak in args_val.keys():
                            kc[str(ak)] += 1
                    elif (
                        args_val is None
                        or (isinstance(args_val, dict) and len(args_val) == 0)
                        or (isinstance(args_val, str) and args_val.strip() in ("", "{}"))
                    ):
                        if nm not in seen_empty_first_end:
                            seen_empty_first_end[nm] = m_tc.end()
                ab = (json.dumps(args_val, sort_keys=True) if isinstance(args_val, dict) else str(args_val)).encode("utf-8", "ignore")
            except Exception:
                ab = body.encode("utf-8", "ignore")
            n_ab = min(len(ab), 1024)
            for j in range(0, max(0, n_ab - 3), 4):
                chr4[zlib.crc32(ab[j:j + 4]) & (_CHR4_BINS - 1)] += 1.0
        for ek, ev in doc_ext_counts.items():
            ext_counts[ek] += min(ev, 5)
        for wr in seen_ws_doc:
            ws_doc_counts[wr] += 1
        for et_nm, end_pos in seen_empty_first_end.items():
            empty_tool_docs[et_nm] += 1
            if txt.find("<|start_header_id|>assistant<|end_header_id|>", end_pos) != -1:
                empty_tool_after_docs[et_nm] += 1
        if len(doc_tools) >= 2:
            last_tool_counts[doc_tools[-1]] += 1
        if n_tr < 64:
            for m_tr in _RE_TR.finditer(txt):
                n_tr += 1
                if m_tr.group(1) == "\n":
                    n_tr_nl += 1
                tr_body = m_tr.group(2)
                tr_strip = tr_body.strip()
                if tr_strip.startswith("{") and tr_strip.endswith("}"):
                    try:
                        d_tr = json.loads(tr_strip)
                        if isinstance(d_tr, dict):
                            str_fields = [(k, len(v)) for k, v in d_tr.items() if isinstance(v, str)]
                            if str_fields:
                                n_tr_json += 1
                                for k_f, l_f in str_fields:
                                    tr_json_key_chars[k_f] += max(1, l_f)
                    except Exception:
                        pass
                else:
                    mh = _RE_TR_HDR.match(tr_body)
                    if mh:
                        tr_hdr_counts[mh.group(1)] += 1
                if n_tr >= 64:
                    break

    max_lines = max_docs * 3
    for raw in _iter_jsonl_gz_head(path, max_lines=max_lines):
        n_seen += 1
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        txt = obj.get("text")
        if not isinstance(txt, str) or len(txt) < 128:
            continue
        res = obj.get("resolved", -1)
        try:
            res_i = int(res) if res is not None else -1
        except Exception:
            res_i = -1
        if res_i == 1:
            n_res1 += 1
        lg_raw = obj.get("language")
        lg_val = str(lg_raw).strip().lower() if isinstance(lg_raw, str) and lg_raw.strip() else ""
        if res1_prefer and res_i != 1:
            if len(fallback_docs) < max_docs:
                fallback_docs.append((txt, lg_val))
            continue
        n_used += 1
        _accum_doc(txt, lg_val)
        if n_used >= max_docs:
            break

    if n_used == 0 and fallback_docs:
        for txt, lg_val in fallback_docs[:max_docs]:
            n_used += 1
            _accum_doc(txt, lg_val)

    tot_tools = sum(tool_counts.values())
    tool_dist = {k: v / tot_tools for k, v in tool_counts.items()} if tot_tools > 0 else {}
    tot_last = sum(last_tool_counts.values())
    last_tool_dist = {k: v / tot_last for k, v in last_tool_counts.items()} if tot_last >= 4 else {}
    tot_ext = sum(ext_counts.values())
    ext_dist = {k: v / tot_ext for k, v in ext_counts.most_common(32)} if tot_ext > 0 else {}
    tot_lang = sum(lang_counts.values())
    lang_dist = {k: v / tot_lang for k, v in lang_counts.most_common(24)} if tot_lang > 0 else {}
    lang_cov = (n_lang_seen / n_used) if n_used > 0 else 0.0
    ext_ent = 0.0
    if tot_ext > 0:
        for v in ext_counts.values():
            p = v / tot_ext
            ext_ent -= p * math.log2(max(p, 1e-12))
    c_sum = float(chr4.sum())
    chr4_dist = (chr4 + 1e-6) / (c_sum + 1e-6 * _CHR4_BINS) if c_sum > 0 else (np.ones(_CHR4_BINS) / _CHR4_BINS)
    json_tr_rate = (n_tr_json / n_tr) if n_tr >= 4 else 0.0
    json_tr_key = tr_json_key_chars.most_common(1)[0][0] if (json_tr_rate >= 0.70 and tr_json_key_chars) else ""
    dom_hdr = ""
    dom_hdr_rate = 0.0
    if n_tr >= 4 and tr_hdr_counts:
        hk, hv = tr_hdr_counts.most_common(1)[0]
        if hv / n_tr >= 0.75:
            dom_hdr = hk
            dom_hdr_rate = hv / n_tr
    dom_sys_body = ""
    if n_used >= 4 and sys_body_counts:
        sk, sv = sys_body_counts.most_common(1)[0]
        if sv / n_used >= 0.50:
            dom_sys_body = sys_bodies.get(sk, "")
    arg_key_sets: Dict[str, set] = {}
    for t_nm, kc in tool_arg_keys.items():
        tot_tc = max(1, tool_counts.get(t_nm, 1))
        ks = {k for k, cnt in kc.items() if cnt / tot_tc >= 0.25}
        if ks:
            arg_key_sets[t_nm] = ks
    modal_ws_root = ""
    if n_used >= 4 and ws_tc_counts:
        top_ws = ws_tc_counts.most_common(2)
        r0, c0 = top_ws[0]
        c1 = top_ws[1][1] if len(top_ws) > 1 else 0
        if ws_doc_counts.get(r0, 0) >= 0.50 * n_used and c0 >= 2.0 * max(1, c1):
            modal_ws_root = r0
    return {
        "n_seen": n_seen,
        "n_used": n_used,
        "think_rate": (n_think / n_used) if n_used > 0 else 0.0,
        "res1_rate": (n_res1 / n_seen) if n_seen > 0 else 0.0,
        "sys_hashes": sys_hashes,
        "dom_sys_body": dom_sys_body,
        "tool_dist": tool_dist,
        "arg_key_sets": arg_key_sets,
        "empty_tool_docs": dict(empty_tool_docs),
        "empty_tool_after_docs": dict(empty_tool_after_docs),
        "last_tool_dist": last_tool_dist,
        "chr4_dist": chr4_dist,
        "has_tools": tot_tools > 0,
        "ext_entropy": ext_ent,
        "ext_dist": ext_dist,
        "lang_cov": lang_cov,
        "lang_dist": lang_dist,
        "tr_nl_rate": (n_tr_nl / n_tr) if n_tr > 0 else 1.0,
        "json_tr_rate": json_tr_rate,
        "json_tr_key": json_tr_key,
        "dom_tr_hdr": dom_hdr,
        "dom_tr_hdr_rate": dom_hdr_rate,
        "modal_ws_root": modal_ws_root,
        "ws_tc_counts": dict(ws_tc_counts),
    }


def _js_div_arrays(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(np.maximum(p, 1e-12) / np.maximum(m, 1e-12))))
    kl_qm = float(np.sum(q * np.log2(np.maximum(q, 1e-12) / np.maximum(m, 1e-12))))
    return 0.5 * (kl_pm + kl_qm)


def _js_div_dicts(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = set(p.keys()) | set(q.keys())
    if not keys:
        return 1.0
    eps = 1e-9
    pa = np.array([p.get(k, 0.0) + eps for k in keys], dtype=np.float64)
    qa = np.array([q.get(k, 0.0) + eps for k in keys], dtype=np.float64)
    pa /= pa.sum()
    qa /= qa.sum()
    return _js_div_arrays(pa, qa)


def _infer_tool_alias(
    src_tools: Dict[str, float],
    tgt_tools: Dict[str, float],
    src_arg_keys: Optional[Dict[str, set]] = None,
    tgt_arg_keys: Optional[Dict[str, set]] = None,
    extra_norm_v3: bool = False,
) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
    """Discover clean 1-to-1 token-boundary or non-empty schema tool aliases dynamically (0 hardcoded names)."""
    min_share = 0.08 if extra_norm_v3 else 0.12
    unmatched_src = [k for k, v in src_tools.items() if v >= min_share and tgt_tools.get(k, 0.0) < 0.02]
    unmatched_tgt = [k for k, v in tgt_tools.items() if v >= min_share and src_tools.get(k, 0.0) < 0.02]
    pairs: List[Tuple[str, str]] = []
    used_src = set()
    used_tgt = set()
    for ks in unmatched_src:
        ps = set(ks.lower().split("_"))
        cands = [
            kt for kt in unmatched_tgt
            if kt not in used_tgt and (ks.lower() in kt.lower().split("_") or kt.lower() in ps)
        ]
        if len(cands) == 1:
            pairs.append((ks, cands[0]))
            used_src.add(ks)
            used_tgt.add(cands[0])
    # Pass 2 (v3): 1-to-1 non-empty argument-key Jaccard match (never merges empty-arg tools like submit -> finish)
    if extra_norm_v3 and src_arg_keys and tgt_arg_keys:
        for ks in unmatched_src:
            if ks in used_src:
                continue
            sk = src_arg_keys.get(ks)
            if not sk:
                continue
            cands = []
            for kt in unmatched_tgt:
                if kt in used_tgt:
                    continue
                tk = tgt_arg_keys.get(kt)
                if not tk:
                    continue
                jacc = len(sk & tk) / max(1, len(sk | tk))
                if jacc >= 0.80:
                    cands.append(kt)
            if len(cands) == 1:
                pairs.append((ks, cands[0]))
                used_src.add(ks)
                used_tgt.add(cands[0])
    if not pairs:
        return src_tools, []
    rmap = dict(pairs)
    aliased: Dict[str, float] = {}
    for k, v in src_tools.items():
        nk = rmap.get(k, k)
        aliased[nk] = aliased.get(nk, 0.0) + v
    rules: List[Tuple[str, str]] = []
    for ks, kt in pairs:
        rules.append((f'"name": "{ks}"', f'"name": "{kt}"'))
        rules.append((f'"name":"{ks}"', f'"name":"{kt}"'))
    return aliased, rules


def _normalize_extra_text(txt: str, spec: Dict) -> str:
    """Apply runtime-discovered schema harmonization rules to an extra session text."""
    trunc_tools = spec.get("trunc_empty_tools")
    if trunc_tools and "<tool_call>" in txt and any(f'"{t}"' in txt for t in trunc_tools):
        tset = set(trunc_tools)
        for m_tc in _RE_TC.finditer(txt):
            body = m_tc.group(1)
            try:
                tc = json.loads(body)
                nm = str(tc.get("name", ""))
                if nm not in tset:
                    continue
                args_val = tc.get("arguments", "")
                if isinstance(args_val, str) and args_val.strip().startswith("{"):
                    try:
                        args_val = json.loads(args_val)
                    except Exception:
                        pass
                is_empty = (
                    args_val is None
                    or (isinstance(args_val, dict) and len(args_val) == 0)
                    or (isinstance(args_val, str) and args_val.strip() in ("", "{}"))
                )
                if is_empty:
                    eot_pos = txt.find("<|eot_id|>", m_tc.end())
                    if eot_pos != -1 and txt.find("<|start_header_id|>assistant<|end_header_id|>", eot_pos) != -1:
                        txt = txt[:eot_pos + len("<|eot_id|>")]
                    break
            except Exception:
                continue
    swap_sb = spec.get("swap_sys_body", "")
    if swap_sb and "<|start_header_id|>system<|end_header_id|>\n" in txt:
        rep_sys = f"<|start_header_id|>system<|end_header_id|>\n{swap_sb}<|eot_id|>"
        txt = _RE_SYS.sub(lambda _: rep_sys, txt, count=1)
    ws_sub = spec.get("ws_root_sub")
    if ws_sub:
        src_ws, tgt_ws = ws_sub
        if src_ws in txt:
            ws_re = spec.get("ws_root_re")
            if ws_re is not None:
                txt = ws_re.sub(tgt_ws, txt)
            else:
                txt = re.sub(
                    r"(?<![A-Za-z0-9_.-])" + re.escape(src_ws) + r"(?![A-Za-z0-9_-])",
                    tgt_ws,
                    txt,
                )
    for _old, _new in spec.get("alias_rules", ()):
        if _old in txt:
            txt = txt.replace(_old, _new)
    jkey = spec.get("json_tr_key", "")
    tr_nl = spec.get("tgt_tr_nl", True)
    if jkey and "<tool_response>" in txt:
        open_tag = "<tool_response>\n" if tr_nl else "<tool_response>"
        close_tag = "\n</tool_response>" if tr_nl else "</tool_response>"

        def _unwrap_m(m: re.Match) -> str:
            raw_b = m.group(2)
            st = raw_b.strip()
            if not (st.startswith("{") and st.endswith("}")):
                return m.group(0)
            try:
                d = json.loads(st)
                if not isinstance(d, dict) or jkey not in d or not isinstance(d[jkey], str):
                    return m.group(0)
                val = d[jkey]
                return f"{open_tag}{val.rstrip()}{close_tag}" if tr_nl else f"{open_tag}{val}{close_tag}"
            except Exception:
                return m.group(0)

        txt = _RE_TR.sub(_unwrap_m, txt)
    hdr_strip = spec.get("strip_tr_hdr", "")
    if hdr_strip and hdr_strip in txt:
        rep_tag = "<tool_response>\n" if tr_nl else "<tool_response>"
        txt = txt.replace(f"<tool_response>\n{hdr_strip}", rep_tag)
        txt = txt.replace(f"<tool_response>{hdr_strip}", rep_tag)
    return txt


def solve_tier_subset_weights(
    prim_prof: Dict,
    tier_items: List[Dict],
    lam_tool: float = 1.2,
    lam_reg: float = 0.12,
    w_min: float = 0.06,
) -> Dict[str, float]:
    """Solve convex JS-divergence + tool-fidelity domain-proportion weights (zero hardcoded names).

    Uses empirical `lang_dist` when both primary and all subsets in `tier_items` have >= 50%
    `language` field coverage; otherwise falls back seamlessly to syntactic path-extension `ext_dist`.
    """
    K = len(tier_items)
    if K == 0:
        return {}
    if K == 1:
        return {tier_items[0]["name"]: 1.0}

    use_lang = (
        float(prim_prof.get("lang_cov", 0.0)) >= 0.50
        and bool(prim_prof.get("lang_dist"))
        and all(float(s.get("lang_cov", 0.0)) >= 0.50 and bool(s.get("lang_dist")) for s in tier_items)
    )
    key = "lang_dist" if use_lang else "ext_dist"
    p_dict = prim_prof.get(key) or {}
    if not p_dict:
        # Pure tool-JS fallback if domain distributions unavailable
        js_v = np.array([float(s.get("js", 0.05)) for s in tier_items], dtype=np.float64)
        raw = np.exp(-js_v / 0.05)
        raw /= max(1e-12, float(raw.sum()))
        return {s["name"]: float(raw[i]) for i, s in enumerate(tier_items)}

    names = [s["name"] for s in tier_items]
    sub_ds = [s.get(key) or {} for s in tier_items]
    vocab = sorted(set(p_dict.keys()) | set().union(*(d.keys() for d in sub_ds)))
    if not vocab:
        return {n: 1.0 / K for n in names}

    p_tgt = np.array([float(p_dict.get(v, 0.0)) for v in vocab], dtype=np.float64)
    p_tgt = (p_tgt + 1e-9) / (p_tgt.sum() + 1e-9 * len(vocab))
    P = np.zeros((K, len(vocab)), dtype=np.float64)
    for i, d in enumerate(sub_ds):
        row = np.array([float(d.get(v, 0.0)) for v in vocab], dtype=np.float64)
        P[i] = (row + 1e-9) / (row.sum() + 1e-9 * len(vocab))
    js_vec = np.array([float(s.get("js", 0.0)) for s in tier_items], dtype=np.float64)

    def _proj_simplex_floor(v: np.ndarray, floor: float) -> np.ndarray:
        fl = min(float(floor), 1.0 / len(v))
        rem = 1.0 - fl * len(v)
        x = v - fl
        u = np.sort(x)[::-1]
        cssv = np.cumsum(u) - rem
        ind = np.arange(1, len(x) + 1)
        cond = (u - cssv / ind) > 0
        rho = ind[cond][-1]
        theta = cssv[cond][-1] / float(rho)
        return np.maximum(x - theta, 0.0) + fl

    w = np.ones(K, dtype=np.float64) / K
    for step in range(250):
        q = w @ P
        m = 0.5 * (p_tgt + q)
        g_js = 0.5 * (P @ np.log(np.maximum(q, 1e-12) / np.maximum(m, 1e-12)))
        g = g_js + float(lam_tool) * js_vec + 2.0 * float(lam_reg) * w
        lr = 0.35 / (1.0 + 0.015 * step)
        w = _proj_simplex_floor(w - lr * g, w_min)
    w = w / max(1e-12, float(w.sum()))
    return {names[i]: float(w[i]) for i in range(K)}


def _discover_extra_tiers(
    primary_jsonl: str,
    extra_root: str,
    naive_mode: bool = False,
    extra_norm_v3: bool = False,
    primary_profile: Optional[Dict] = None,
    return_weights: bool = False,
):
    """Runtime §1.2-compliant DSIR discovery of compatible extra/ sub-corpora (0 hardcoded names)."""
    t0 = time.perf_counter()
    if not os.path.isdir(extra_root) or not os.path.isfile(primary_jsonl):
        return ([], [], {}, {}) if return_weights else ([], [], {})
    tgt = _profile_jsonl_gz(primary_jsonl, max_docs=64 if extra_norm_v3 else 96, res1_prefer=True)
    if tgt["n_used"] == 0:
        return ([], [], {}, {}) if return_weights else ([], [], {})

    cand_dirs = sorted(
        d for d in os.listdir(extra_root)
        if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
    )
    if not cand_dirs:
        return ([], [], {}, {}) if return_weights else ([], [], {})

    n_doc_sub = 24 if extra_norm_v3 else 40

    def _prof_one(d_name: str) -> Tuple[str, Dict]:
        p = os.path.join(extra_root, d_name, "sessions.jsonl.gz")
        return d_name, _profile_jsonl_gz(p, max_docs=n_doc_sub, res1_prefer=not naive_mode)

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(cand_dirs)))) as ex:
        prof_list = list(ex.map(_prof_one, cand_dirs))

    tgt_tr_nl = tgt.get("tr_nl_rate", 1.0) >= 0.50
    tgt_is_json_tr = tgt.get("json_tr_rate", 0.0) >= 0.30
    tgt_dom_hdr = tgt.get("dom_tr_hdr", "")
    tgt_dom_sys_body = tgt.get("dom_sys_body", "")
    tgt_ws_root = tgt.get("modal_ws_root", "")
    tgt_ws_counts = tgt.get("ws_tc_counts", {})
    major_tgt_tools = [k for k, p in tgt["tool_dist"].items() if p >= 0.10]

    scored = []
    norm_specs: Dict[str, Dict] = {}
    for d, prof in prof_list:
        if prof["n_used"] == 0 or not prof["has_tools"]:
            continue
        td_raw = prof["tool_dist"]
        td = td_raw
        src_in_tgt = sum(v for k, v in td_raw.items() if tgt["tool_dist"].get(k, 0.0) >= 0.01)
        overlap = sum(min(tgt["tool_dist"].get(k, 0.0), v) for k, v in td.items())
        sub_rules: List[Tuple[str, str]] = []
        min_ov_try = 0.0 if extra_norm_v3 else 0.10
        if (not naive_mode) and min_ov_try <= overlap < 0.70:
            td_al, cand_rules = _infer_tool_alias(
                td,
                tgt["tool_dist"],
                src_arg_keys=prof.get("arg_key_sets"),
                tgt_arg_keys=tgt.get("arg_key_sets"),
                extra_norm_v3=extra_norm_v3,
            )
            if cand_rules:
                ov_al = sum(min(tgt["tool_dist"].get(k, 0.0), v) for k, v in td_al.items())
                if ov_al >= 0.65 and ov_al > overlap + 0.15:
                    td = td_al
                    overlap = ov_al
                    sub_rules = cand_rules
        if overlap < 0.35:
            continue
        if (not naive_mode) and extra_norm_v3 and len(major_tgt_tools) >= 2:
            # Require every major target tool (share >= 0.10) to have >= 0.05 subset support (drops single-tool subsets dynamically)
            if any(td.get(mk, 0.0) < 0.05 for mk in major_tgt_tools):
                continue
        if (not naive_mode) and tgt["think_rate"] >= 0.5 and prof["think_rate"] < 0.25 * tgt["think_rate"]:
            continue
        js_chr4 = _js_div_arrays(prof["chr4_dist"], tgt["chr4_dist"])
        js_tool = _js_div_dicts(td, tgt["tool_dist"])
        js_comb = 0.65 * js_chr4 + 0.35 * js_tool
        if (not naive_mode) and js_comb > (0.125 if extra_norm_v3 else 0.16):
            continue
        sys_exact = bool(prof["sys_hashes"] & tgt["sys_hashes"])
        aliased_in_tgt = sum(v for k, v in td.items() if tgt["tool_dist"].get(k, 0.0) >= 0.01)

        json_tr_key = ""
        strip_tr_hdr = ""
        swap_sys_body = ""
        ws_root_sub = None
        ws_root_re = None
        trunc_empty_tools: List[str] = []
        if extra_norm_v3 and (not naive_mode):
            # Identify empty-arg sentinel tools (demoted to cat=1 via mask_empty_args, NOT truncated,
            # because post-sentinel review turns hold dense real bash/editor tool calls: -0.0163 BPB 3/3 seeds).
            tgt_empty_docs = tgt.get("empty_tool_docs", {})
            tgt_empty_after = tgt.get("empty_tool_after_docs", {})
            sub_empty_after = prof.get("empty_tool_after_docs", {})
            min_et_docs = max(3, int(0.30 * prof["n_used"]))
            empty_sentinel_tools = set()
            for et_nm, n_et in prof.get("empty_tool_docs", {}).items():
                if n_et < min_et_docs:
                    continue
                after_rate = sub_empty_after.get(et_nm, 0) / max(1, n_et)
                if after_rate < 0.50:
                    continue
                tgt_share = tgt["tool_dist"].get(et_nm, 0.0)
                tgt_after_rate = tgt_empty_after.get(et_nm, 0) / max(1, tgt_empty_docs.get(et_nm, 0))
                if tgt_share < 0.01 or tgt_after_rate < 0.10:
                    empty_sentinel_tools.add(et_nm)
            sub_ws_root = prof.get("modal_ws_root", "")
            if (
                sub_ws_root
                and tgt_ws_root
                and sub_ws_root != tgt_ws_root
                and tgt_ws_counts.get(sub_ws_root, 0) < 0.05 * max(1, tgt_ws_counts.get(tgt_ws_root, 1))
            ):
                ws_root_sub = (sub_ws_root, tgt_ws_root)
                ws_root_re = re.compile(
                    r"(?<![A-Za-z0-9_.-])" + re.escape(sub_ws_root) + r"(?![A-Za-z0-9_-])"
                )
            if (not tgt_is_json_tr) and prof.get("json_tr_key"):
                json_tr_key = str(prof["json_tr_key"])
            if prof.get("dom_tr_hdr") and prof["dom_tr_hdr"] != tgt_dom_hdr:
                strip_tr_hdr = str(prof["dom_tr_hdr"])
            non_sentinel_tot = sum(v for k, v in td.items() if k not in empty_sentinel_tools)
            aliased_non_sentinel_in_tgt = (
                sum(v for k, v in td.items() if (k not in empty_sentinel_tools) and tgt["tool_dist"].get(k, 0.0) >= 0.01)
                / max(1e-9, non_sentinel_tot)
            )
            if (not sys_exact) and tgt_dom_sys_body and aliased_non_sentinel_in_tgt >= 0.95:
                swap_sys_body = tgt_dom_sys_body

        if sub_rules or json_tr_key or strip_tr_hdr or swap_sys_body or ws_root_sub or trunc_empty_tools:
            norm_specs[d] = {
                "alias_rules": sub_rules,
                "json_tr_key": json_tr_key,
                "strip_tr_hdr": strip_tr_hdr,
                "swap_sys_body": swap_sys_body,
                "ws_root_sub": ws_root_sub,
                "ws_root_re": ws_root_re,
                "trunc_empty_tools": trunc_empty_tools,
                "empty_sentinel_tools": sorted(empty_sentinel_tools) if (extra_norm_v3 and not naive_mode) else [],
                "tgt_tr_nl": tgt_tr_nl,
            }
        native_compat = (
            sys_exact
            or (
                extra_norm_v3
                and (not sub_rules)
                and (not json_tr_key)
                and (not strip_tr_hdr)
                and (not ws_root_sub)
                and (not trunc_empty_tools)
                and src_in_tgt >= 0.95
                and js_comb <= 0.125
            )
        )
        scored.append({
            "name": d,
            "js": js_comb,
            "js_chr4": js_chr4,
            "js_tool": js_tool,
            "overlap": overlap,
            "src_in_tgt": src_in_tgt,
            "think": prof["think_rate"],
            "res1": prof["res1_rate"],
            "sys_exact": sys_exact,
            "sys_swap": bool(swap_sys_body),
            "ws_swap": bool(ws_root_sub),
            "native_compat": native_compat,
            "aliased": bool(sub_rules),
            "json_tr": bool(json_tr_key),
            "strip_hdr": bool(strip_tr_hdr),
            "trunc_empty": len(trunc_empty_tools),
            "ext_entropy": prof["ext_entropy"],
            "ext_dist": prof.get("ext_dist", {}),
            "lang_cov": prof.get("lang_cov", 0.0),
            "lang_dist": prof.get("lang_dist", {}),
        })

    dt = time.perf_counter() - t0
    if not scored:
        print(f"[extra_discover] 0 compatible subsets found under {extra_root} in {dt:.2f}s", flush=True)
        return ([], [], {}, {}) if return_weights else ([], [], {})

    if naive_mode:
        t0_subs = [s["name"] for s in scored]
        print(f"[extra_discover naive] {len(t0_subs)} subsets in {dt:.2f}s: {t0_subs}", flush=True)
        return (t0_subs, [], {}, {}) if return_weights else (t0_subs, [], {})

    scored.sort(key=lambda s: (0 if s["native_compat"] else 1, s["js"]))
    # Tier-0: zero-repair native-tool-schema subsets (exact sys + 100% target-tool subsets);
    # Tier-1: schema-harmonized multi-tool subsets (annealed to 0 first before WSD cooldown).
    exact = [s for s in scored if s["native_compat"] and not s["aliased"]]
    non_exact = [s for s in scored if not (s["native_compat"] and not s["aliased"])]
    if exact and non_exact:
        t0_list = exact
        t1_list = non_exact
    else:
        k0 = max(1, (len(scored) + 1) // 2)
        t0_list = scored[:k0]
        t1_list = scored[k0:]
    # Lead each round-robin pool with highest extension-entropy subsets, breaking ties by lowest JS divergence
    t0_list.sort(key=lambda s: (-round(s["ext_entropy"], 1), s["js"]))
    t1_list.sort(key=lambda s: (int(s["aliased"] or s["json_tr"] or s["strip_hdr"]), -round(s["ext_entropy"], 1), s["js"]))

    has_full_dom = bool(
        isinstance(primary_profile, dict)
        and (primary_profile.get("lang_dist") or primary_profile.get("ext_dist"))
    )
    if has_full_dom:
        dom_ref = dict(tgt)
        for k_ov in ("lang_cov", "lang_dist", "ext_dist"):
            if k_ov in primary_profile and primary_profile[k_ov]:
                dom_ref[k_ov] = primary_profile[k_ov]
        t0_weights = solve_tier_subset_weights(dom_ref, t0_list)
        t1_weights = solve_tier_subset_weights(dom_ref, t1_list)
    else:
        t0_weights = {s["name"]: 1.0 / max(1, len(t0_list)) for s in t0_list}
        t1_weights = {s["name"]: 1.0 / max(1, len(t1_list)) for s in t1_list}

    summary = ", ".join(
        f"{s['name']}(js={s['js']:.3f},ov={s['overlap']:.2f},sit={s['src_in_tgt']:.2f},th={s['think']:.2f},"
        f"sys={int(s['sys_exact'])},swp={int(s['sys_swap'])},ws={int(s['ws_swap'])},al={int(s['aliased'])},jtr={int(s['json_tr'])},"
        f"hdr={int(s['strip_hdr'])},trc={int(s['trunc_empty'])},Hext={s['ext_entropy']:.2f})"
        for s in scored
    )
    t0_subs = [s["name"] for s in t0_list]
    t1_subs = [s["name"] for s in t1_list]
    w0_s = ",".join(f"{k}:{t0_weights.get(k,0):.2f}" for k in t0_subs)
    w1_s = ",".join(f"{k}:{t1_weights.get(k,0):.2f}" for k in t1_subs)
    print(
        f"[extra_discover curated v3={int(extra_norm_v3)}] {dt:.2f}s t0={t0_subs}({w0_s}) t1={t1_subs}({w1_s}) "
        f"norm={list(norm_specs.keys())} | {summary}",
        flush=True,
    )
    if return_weights:
        return t0_subs, t1_subs, norm_specs, {0: t0_weights, 1: t1_weights}
    return t0_subs, t1_subs, norm_specs


def _iter_jsonl_gz(path: str, stop_file: str) -> Iterator[bytes]:
    """Fast streaming line reader using pyarrow C++ gzip (fallback to stdlib gzip)."""
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip") as s:
            rem = b""
            while not (stop_file and os.path.exists(stop_file)):
                buf = s.read(8 << 20)
                if not buf:
                    break
                rem += buf
                parts = rem.split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    if ln:
                        yield ln
            if rem and not (stop_file and os.path.exists(stop_file)):
                yield rem
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for ln in f:
            if stop_file and os.path.exists(stop_file):
                break
            ln = ln.strip()
            if ln:
                yield ln


_HOLD_SKIP = ("__HOLD_SKIP__", -1, "")
_R2_SKIP = ("__R2_SKIP__", -2, "")
_DIV_SKIP = ("__DIV_SKIP__", -3, "")
_LANG_SKIP = ("__LANG_SKIP__", -4, "")
_RE_REPO_VER = re.compile(r"__\d+(?:\.\d+)*$")


def _canon_repo_key(s: str) -> str:
    """Canonicalize repo keys across `/data/train` (`org/repo`), workspace (`org__repo__1.0`), and `extra/` (`org_repo`)."""
    s = str(s or "").strip().lower()
    if not s:
        return ""
    s = _RE_REPO_VER.sub("", s)
    s = s.replace("/", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def _canon_repo_bytes(b: bytes) -> bytes:
    """Fast canonicalization of ASCII/UTF-8 repo_key header bytes matching `_canon_repo_key`."""
    b = b.strip().lower()
    if not b:
        return b""
    if b"__" in b or b"/" in b:
        return _canon_repo_key(b.decode("utf-8", errors="ignore")).encode("utf-8")
    return b


def _extract_repo_key_fast(hdr: bytes) -> Optional[bytes]:
    """Fast pre-JSON extraction of canonical `repo_key`/`repo` bytes from the JSON header before `"text":`."""
    pos = hdr.find(b'"repo_key"')
    key_len = 10
    if pos < 0:
        pos = hdr.find(b'"repo"')
        key_len = 6
        if pos < 0:
            return None
    colon = hdr.find(b":", pos + key_len)
    if colon < 0:
        return None
    q1 = hdr.find(b'"', colon + 1)
    if q1 < 0:
        return None
    q2 = hdr.find(b'"', q1 + 1)
    if q2 < 0:
        return None
    return _canon_repo_bytes(hdr[q1 + 1:q2])


def _extract_lang_fast(hdr: bytes) -> Optional[bytes]:
    """Fast pre-JSON extraction of lowercased `language`/`lang` header bytes before `"text":`."""
    pos = hdr.find(b'"language"')
    key_len = 10
    if pos < 0:
        pos = hdr.find(b'"lang"')
        key_len = 6
        if pos < 0:
            return None
    colon = hdr.find(b":", pos + key_len)
    if colon < 0:
        return None
    q1 = hdr.find(b'"', colon + 1)
    if q1 < 0:
        return None
    q2 = hdr.find(b'"', q1 + 1)
    if q2 < 0:
        return None
    return hdr[q1 + 1:q2].strip().lower()


def _discover_primary_langs(primary_jsonl: str, timeout_s: float = 20.0) -> set:
    """§1.2-compliant full-corpus runtime discovery of primary language support.

    Scans the entire `primary_jsonl` (via fast PyArrow gzip when available) rather
    than a head-only prefix, because training corpora may be language-ordered
    (e.g. a Python-only head followed by MultiLang tail). Fails open (`set()`) if
    the full scan does not complete within `timeout_s`, preventing partial-prefix
    language stripping.
    """
    if not primary_jsonl or not os.path.isfile(primary_jsonl):
        return set()
    counts: Counter = Counter()
    n_seen = 0
    t0 = time.perf_counter()

    def _iter_all_lines(path: str):
        try:
            import pyarrow as pa

            with pa.input_stream(path, compression="gzip", buffer_size=4194304) as st:
                rem = b""
                while True:
                    chunk = st.read(4194304)
                    if not chunk:
                        if rem:
                            yield rem
                        return
                    parts = (rem + chunk).split(b"\n")
                    rem = parts[-1]
                    for ln in parts[:-1]:
                        if ln:
                            yield ln
            return
        except Exception:
            pass
        with gzip.open(path, "rb") as fh:
            for ln in fh:
                if ln:
                    yield ln

    try:
        for raw in _iter_all_lines(primary_jsonl):
            n_seen += 1
            if (n_seen & 255) == 0 and (time.perf_counter() - t0) > float(timeout_s):
                # Never filter on a partial prefix of a potentially language-ordered corpus.
                return set()
            probe = raw if len(raw) <= 2048 else (raw[:1024] + b" " + raw[-1024:])
            lb = _extract_lang_fast(probe)
            if lb:
                counts[lb.decode("utf-8", errors="ignore")] += 1
            elif n_seen <= 64:
                try:
                    obj = json.loads(raw)
                    lg = str(obj.get("language") or obj.get("lang") or "").strip().lower()
                    if lg:
                        counts[lg] += 1
                except Exception:
                    pass
    except Exception:
        return set()
    tot = sum(counts.values())
    if tot < max(4, n_seen // 2):
        return set()
    min_cnt = max(1, int(0.01 * tot))
    return {k for k, v in counts.items() if v >= min_cnt}


def _parse_and_filter_line(
    raw: bytes,
    require_think: bool,
    res1_only: bool,
    hold_repos: Optional[set] = None,
    hold_repo_bytes: Optional[set] = None,
    r2_repos: Optional[set] = None,
    r2_repo_bytes: Optional[set] = None,
    r2_keep_u32: int = 0x1_0000_0000,
    repo_kept_counts: Optional[Counter] = None,
    repo_div_free: int = 8,
    allowed_langs: Optional[set] = None,
    allowed_lang_bytes: Optional[set] = None,
    min_chars: int = 256,
) -> Optional[Tuple[str, int, str]]:
    """Fast pre-filter before full JSON decode; returns (text, resolved, repo_key), skip sentinel, or None."""
    hdr_pos = raw.find(b'"text":')
    if allowed_lang_bytes and hdr_pos > 0:
        lb = _extract_lang_fast(raw[:hdr_pos])
        if lb and lb not in allowed_lang_bytes:
            return _LANG_SKIP
    if (hold_repo_bytes or r2_repo_bytes or (repo_kept_counts is not None and repo_div_free > 0)) and hdr_pos > 0:
        rk_b = _extract_repo_key_fast(raw[:hdr_pos])
        if rk_b:
            if hold_repo_bytes and rk_b in hold_repo_bytes:
                return _HOLD_SKIP
            if r2_repo_bytes and r2_keep_u32 < 0x1_0000_0000 and rk_b in r2_repo_bytes:
                if (zlib.crc32(raw[: min(len(raw), 512)]) & 0xFFFF_FFFF) >= r2_keep_u32:
                    return _R2_SKIP
            if repo_kept_counts is not None and repo_div_free > 0:
                cnt = repo_kept_counts.get(rk_b.decode("utf-8", errors="ignore"), 0)
                if cnt >= repo_div_free:
                    p_keep = (float(repo_div_free) / float(cnt + 1)) ** 0.5
                    if (zlib.crc32(raw[: min(len(raw), 512)] + b"#div") & 0xFFFF_FFFF) >= int(p_keep * 0x1_0000_0000):
                        return _DIV_SKIP
    if require_think and (b"<think>" not in raw):
        return None
    if res1_only and hdr_pos > 0:
        # Fast reject before json.loads when resolved is clearly 0 or -1
        hdr = raw[:hdr_pos]
        if b'"resolved": 0' in hdr or b'"resolved":0' in hdr or b'"resolved": -1' in hdr or b'"resolved":-1' in hdr:
            return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if allowed_langs:
        lg = str(obj.get("language") or obj.get("lang") or "").strip().lower()
        if lg and lg not in allowed_langs:
            return _LANG_SKIP
    rk = _canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
    if rk:
        if hold_repos and rk in hold_repos:
            return _HOLD_SKIP
        if r2_repos and r2_keep_u32 < 0x1_0000_0000 and rk in r2_repos:
            if (zlib.crc32(raw[: min(len(raw), 512)]) & 0xFFFF_FFFF) >= r2_keep_u32:
                return _R2_SKIP
        if repo_kept_counts is not None and repo_div_free > 0:
            cnt = repo_kept_counts.get(rk, 0)
            if cnt >= repo_div_free:
                p_keep = (float(repo_div_free) / float(cnt + 1)) ** 0.5
                if (zlib.crc32(raw[: min(len(raw), 512)] + b"#div") & 0xFFFF_FFFF) >= int(p_keep * 0x1_0000_0000):
                    return _DIV_SKIP
    res = obj.get("resolved", -1)
    try:
        res_i = int(res) if res is not None else -1
    except Exception:
        res_i = -1
    if res1_only and res_i != 1:
        return None
    txt = obj.get("text")
    if not isinstance(txt, str) or len(txt) < min_chars:
        return None
    if require_think and ("<think>" not in txt):
        return None
    return txt, res_i, rk


class _RoundRobinSubsetReader:
    """Streams subsets sequentially or round-robin in blocks of `rr_docs` docs."""

    def __init__(self, extra_root: str, subsets: List[str], stop_file: str, round_robin: bool, rr_docs: int = 256):
        self.extra_root = extra_root
        self.subsets = [s for s in subsets if s]
        self.stop_file = stop_file
        self.round_robin = bool(round_robin)
        self.rr_docs = max(16, int(rr_docs))

    def __iter__(self) -> Iterator[Tuple[str, bytes]]:
        paths = []
        for s in self.subsets:
            p = os.path.join(self.extra_root, s, "sessions.jsonl.gz")
            if os.path.isfile(p):
                paths.append((s, p))
        if not paths:
            return
        if not self.round_robin or len(paths) == 1:
            for s, p in paths:
                for raw in _iter_jsonl_gz(p, self.stop_file):
                    yield s, raw
            return
        iters = [(s, iter(_iter_jsonl_gz(p, self.stop_file))) for s, p in paths]
        while iters and not os.path.exists(self.stop_file):
            next_iters = []
            for s, it in iters:
                alive = True
                for _ in range(self.rr_docs):
                    if os.path.exists(self.stop_file):
                        alive = False
                        break
                    try:
                        yield s, next(it)
                    except StopIteration:
                        alive = False
                        break
                if alive:
                    next_iters.append((s, it))
            iters = next_iters


def _run_tier_stream(
    tier: int,
    subsets: List[str],
    extra_root: str,
    out_dir: str,
    stop_file: str,
    ctok,
    tagger,
    require_think: bool,
    res1_only: bool,
    round_robin: bool,
    enc_threads: int,
    shard_toks: int,
    max_toks: int,
    max_bytes_shared: List[int],
    bytes_lock: threading.Lock,
    max_total_bytes: int,
    hold_repos: Optional[set] = None,
    hold_repo_bytes: Optional[set] = None,
    norm_specs: Optional[Dict[str, Dict]] = None,
    r2_repos: Optional[set] = None,
    r2_repo_bytes: Optional[set] = None,
    r2_keep_u32: int = 0x1_0000_0000,
    mask_empty_args: bool = False,
    allowed_langs: Optional[set] = None,
    allowed_lang_bytes: Optional[set] = None,
    batch_docs: int = 48,
    subset_weights: Optional[Dict[str, float]] = None,
):
    if not subsets or max_toks <= 0:
        return
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    prepend_bos = bool(getattr(ctok, "prepend_bos", True))
    is_u32 = int(getattr(ctok, "vocab_size", 32768)) > 65535
    tok_dtype = np.uint32 if is_u32 else np.uint16
    tok_ext = ".tok.u32" if is_u32 else ".tok.u16"
    tok_dtype_tag = "u32" if is_u32 else "u16"
    tok_itemsize = 4 if is_u32 else 2
    t0 = time.perf_counter()
    shard_idx = 0
    tot_toks = 0
    tot_docs = 0
    tot_seen = 0
    tot_kept = 0
    tot_hold_skipped = 0
    tot_r2_skipped = 0
    tot_div_skipped = 0
    tot_lang_skipped = 0
    repo_kept_counts: Counter = Counter()

    tok_chunks: List[np.ndarray] = []
    cat_chunks: List[np.ndarray] = []
    off_rows: List[Tuple[int, int]] = []
    cur_pos = 0
    cur_res1 = 0
    cur_subsets = set()

    def _flush_shard() -> bool:
        nonlocal shard_idx, tok_chunks, cat_chunks, off_rows, cur_pos, cur_res1, cur_subsets
        if cur_pos <= 0 or not off_rows:
            return True
        est_b = cur_pos * (tok_itemsize + 1) + len(off_rows) * 16 + 4096
        with bytes_lock:
            if max_bytes_shared[0] + est_b > max_total_bytes:
                return False
            max_bytes_shared[0] += est_b

        prefix = os.path.join(out_dir, f"t{tier}_{shard_idx:04d}")
        tok_arr = np.concatenate(tok_chunks)
        cat_arr = np.concatenate(cat_chunks)
        off_arr = np.asarray(off_rows, dtype=np.int64)

        tok_path = prefix + tok_ext
        cat_path = prefix + ".cat.u8"
        off_path = prefix + ".off.npy"
        tok_arr.tofile(tok_path)
        cat_arr.tofile(cat_path)
        np.save(off_path, off_arr)

        meta = {
            "tier": int(tier),
            "shard_idx": int(shard_idx),
            "prefix": prefix,
            "tok_path": tok_path,
            "tok_dtype": tok_dtype_tag,
            "cat_path": cat_path,
            "off_path": off_path,
            "n_docs": int(len(off_rows)),
            "n_toks": int(cur_pos),
            "n_res1": int(cur_res1),
            "subsets": sorted(cur_subsets),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        tmp_meta = prefix + ".ready.json.tmp"
        fin_meta = prefix + ".ready.json"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_meta, fin_meta)

        shard_idx += 1
        tok_chunks = []
        cat_chunks = []
        off_rows = []
        cur_pos = 0
        cur_res1 = 0
        cur_subsets = set()
        return True

    sub_kept_docs: Counter = Counter()
    sub_kept_toks: Counter = Counter()
    pending_texts: List[str] = []
    pending_res: List[int] = []
    pending_subs: List[str] = []
    hit_cap = False

    def _process_batch() -> bool:
        nonlocal tot_toks, tot_docs, cur_pos, cur_res1, hit_cap
        if not pending_texts:
            return True
        enc_list = ctok.encode_batch(pending_texts, num_threads=enc_threads)
        for ids_raw, res_i, sub_name in zip(enc_list, pending_res, pending_subs):
            n_body = len(ids_raw)
            if n_body < 64:
                continue
            # Assemble [BOS, body..., EOS] (CopyTikTok) or [body..., EOS] (HF tokenizer)
            if prepend_bos:
                n_full = n_body + 2
                ids_full = np.empty(n_full, dtype=tok_dtype)
                ids_full[0] = bos_id
                ids_full[1:1 + n_body] = np.asarray(ids_raw, dtype=tok_dtype)
                ids_full[1 + n_body] = eos_id
            else:
                n_full = n_body + 1
                ids_full = np.empty(n_full, dtype=tok_dtype)
                ids_full[:n_body] = np.asarray(ids_raw, dtype=tok_dtype)
                ids_full[n_body] = eos_id

            # Tag exact same way as pretag_corpus_parallel (ids_no_eos = ids_full[:-1], length n_full)
            ids_no_eos = ids_full[:-1].astype(np.int64, copy=False)
            cats_full = tagger.tag_session_slice(ids_no_eos, 0, n_full, mask_empty_args=mask_empty_args)
            if len(cats_full) != n_full:
                tmp_c = np.zeros(n_full, dtype=np.uint8)
                k = min(n_full, len(cats_full))
                tmp_c[:k] = cats_full[:k]
                cats_full = tmp_c

            tok_chunks.append(ids_full)
            cat_chunks.append(cats_full)
            off_rows.append((cur_pos, cur_pos + n_full))
            cur_pos += n_full
            tot_toks += n_full
            tot_docs += 1
            sub_kept_toks[sub_name] += n_full
            if res_i == 1:
                cur_res1 += 1
            cur_subsets.add(sub_name)

            eff_shard_toks = min(shard_toks, 4_000_000) if shard_idx == 0 else shard_toks
            if cur_pos >= eff_shard_toks:
                if not _flush_shard():
                    hit_cap = True
                    return False
            if tot_toks >= max_toks:
                _flush_shard()
                hit_cap = True
                return False
        pending_texts.clear()
        pending_res.clear()
        pending_subs.clear()
        return True

    def _handle_raw(sub_name: str, raw: bytes) -> bool:
        """Filter one raw line; returns True if kept, False if skipped."""
        nonlocal tot_seen, tot_kept, tot_hold_skipped, tot_r2_skipped, tot_div_skipped, tot_lang_skipped
        tot_seen += 1
        parsed = _parse_and_filter_line(
            raw,
            require_think=require_think,
            res1_only=res1_only,
            hold_repos=hold_repos,
            hold_repo_bytes=hold_repo_bytes,
            r2_repos=r2_repos,
            r2_repo_bytes=r2_repo_bytes,
            r2_keep_u32=r2_keep_u32,
            repo_kept_counts=repo_kept_counts,
            repo_div_free=8,
            allowed_langs=allowed_langs,
            allowed_lang_bytes=allowed_lang_bytes,
        )
        if parsed is None:
            return False
        if parsed is _HOLD_SKIP:
            tot_hold_skipped += 1
            return False
        if parsed is _R2_SKIP:
            tot_r2_skipped += 1
            return False
        if parsed is _DIV_SKIP:
            tot_div_skipped += 1
            return False
        if parsed is _LANG_SKIP:
            tot_lang_skipped += 1
            return False
        tot_kept += 1
        sub_kept_docs[sub_name] += 1
        txt, res_i, rk = parsed
        if rk:
            repo_kept_counts[rk] += 1
        if norm_specs and sub_name in norm_specs:
            txt = _normalize_extra_text(txt, norm_specs[sub_name])
        pending_texts.append(txt)
        pending_res.append(res_i)
        pending_subs.append(sub_name)
        return True

    use_weighted = bool(subset_weights and round_robin and len(subsets) > 1)
    if use_weighted:
        # Kept-doc deficit scheduler: matches target domain/tool weights w_s on KEPT docs
        # (eliminating raw-line survival-rate distortion where high-res1 subsets swamp lower-res1 subsets).
        live_iters: Dict[str, Iterator[bytes]] = {}
        live_w: Dict[str, float] = {}
        for s in subsets:
            p = os.path.join(extra_root, s, "sessions.jsonl.gz")
            if os.path.isfile(p):
                live_iters[s] = iter(_iter_jsonl_gz(p, stop_file))
                live_w[s] = max(1e-4, float(subset_weights.get(s, 1.0 / max(1, len(subsets)))))
        chunk_kept = 4
        max_raw_per_turn = 96
        while live_iters and not os.path.exists(stop_file) and not hit_cap:
            w_sum = sum(live_w[s] for s in live_iters)
            k_sum = max(1, sum(sub_kept_docs[s] for s in live_iters))
            best_s = max(
                live_iters.keys(),
                key=lambda s: (live_w[s] / w_sum) - (sub_kept_docs[s] / float(k_sum)),
            )
            it = live_iters[best_s]
            got_kept = 0
            raw_tries = 0
            exhausted = False
            while got_kept < chunk_kept and raw_tries < max_raw_per_turn:
                if os.path.exists(stop_file) or hit_cap:
                    break
                try:
                    raw = next(it)
                except StopIteration:
                    exhausted = True
                    break
                raw_tries += 1
                if _handle_raw(best_s, raw):
                    got_kept += 1
                    if len(pending_texts) >= batch_docs:
                        if not _process_batch():
                            break
            if exhausted:
                del live_iters[best_s]
                live_w.pop(best_s, None)
    else:
        reader = _RoundRobinSubsetReader(extra_root, subsets, stop_file, round_robin=round_robin, rr_docs=16)
        for sub_name, raw in reader:
            if os.path.exists(stop_file) or hit_cap:
                break
            if _handle_raw(sub_name, raw):
                if len(pending_texts) >= batch_docs:
                    if not _process_batch():
                        break

    if not hit_cap and not os.path.exists(stop_file):
        _process_batch()
        _flush_shard()

    dt = max(1e-3, time.perf_counter() - t0)
    sub_share_s = ",".join(
        f"{s}:{sub_kept_docs[s]}({sub_kept_toks[s]/1e6:.1f}M)" for s in subsets if sub_kept_docs[s] > 0
    )
    print(
        f"[extra_worker t{tier}] done in {dt:.1f}s: shards={shard_idx} docs={tot_docs} "
        f"(kept {tot_kept}/{tot_seen}, hold_skip={tot_hold_skipped}, r2_skip={tot_r2_skipped}, div_skip={tot_div_skipped}, lang_skip={tot_lang_skipped}, uniq_repos={len(repo_kept_counts)}) "
        f"toks={tot_toks/1e6:.1f}M ({tot_toks/dt/1e6:.2f}M tok/s) subsets={subsets} dist=[{sub_share_s}]",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok_json", type=str, required=True)
    ap.add_argument("--primary_jsonl", type=str, default="")
    ap.add_argument("--extra_root", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--stop_file", type=str, required=True)
    ap.add_argument("--tier0_subsets", type=str, default="auto")
    ap.add_argument("--tier1_subsets", type=str, default="auto")
    ap.add_argument("--t0_require_think", type=int, default=1)
    ap.add_argument("--t0_res1_only", type=int, default=1)
    ap.add_argument("--t0_round_robin", type=int, default=1)
    ap.add_argument("--t1_require_think", type=int, default=1)
    ap.add_argument("--t1_res1_only", type=int, default=1)
    ap.add_argument("--t1_round_robin", type=int, default=1)
    ap.add_argument("--shard_toks_m", type=float, default=18.0)
    ap.add_argument("--max_toks_t0_b", type=float, default=1.35)
    ap.add_argument("--max_toks_t1_b", type=float, default=3.50)
    ap.add_argument("--max_gb", type=float, default=16.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--hold_repos_file", type=str, default="")
    ap.add_argument("--extra_norm_v3", type=int, default=0)
    ap.add_argument("--mask_empty_args", type=int, default=0)
    ap.add_argument("--r2_repos_file", type=str, default="")
    ap.add_argument("--r2_keep", type=float, default=1.0)
    ap.add_argument("--excl_nonsub10", type=int, default=0)
    ap.add_argument("--lang_match", type=int, default=0)
    ap.add_argument("--trunc_empty_sentinel", type=int, default=0)
    ap.add_argument("--primary_profile_json", type=str, default="")
    ap.add_argument("--domain_match", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    try:
        if not args.extra_root or not os.path.isdir(args.extra_root):
            print(f"[extra_worker] extra_root={args.extra_root!r} not found; exiting cleanly", flush=True)
            return
        def _load_repo_keys_file(path: str) -> set:
            out = set()
            if not path or not os.path.isfile(path):
                return out
            with open(path, "r", encoding="utf-8") as fh:
                raw_txt = fh.read().strip()
            if not raw_txt:
                return out
            if raw_txt[0] in "[{":
                try:
                    obj = json.loads(raw_txt)
                    items = obj.keys() if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
                    for x in items:
                        rk = _canon_repo_key(str(x))
                        if rk:
                            out.add(rk)
                    return out
                except Exception:
                    pass
            for ln in raw_txt.splitlines():
                rk = _canon_repo_key(ln)
                if rk:
                    out.add(rk)
            return out

        hold_repos = _load_repo_keys_file(args.hold_repos_file)
        hold_repo_bytes = {rk.encode("utf-8") for rk in hold_repos} if hold_repos else None

        r2_keep = max(0.0, min(1.0, float(args.r2_keep)))
        r2_repos = _load_repo_keys_file(args.r2_repos_file) if r2_keep < 0.999999 else set()
        r2_repo_bytes = {rk.encode("utf-8") for rk in r2_repos} if r2_repos else None
        r2_keep_u32 = 0x1_0000_0000 if not r2_repos else int(round(r2_keep * 0x1_0000_0000))

        primary_profile = None
        if args.primary_profile_json and os.path.isfile(args.primary_profile_json):
            try:
                with open(args.primary_profile_json, "r", encoding="utf-8") as fh:
                    primary_profile = json.load(fh)
            except Exception as exc:
                print(f"[extra_worker] warning: failed loading primary_profile_json: {exc}", flush=True)

        raw_t0 = args.tier0_subsets.strip()
        raw_t1 = args.tier1_subsets.strip()
        norm_specs: Dict[str, Dict] = {}
        tier_weights: Dict[int, Dict[str, float]] = {}
        extra_norm_v3 = bool(args.extra_norm_v3)
        dom_mode = int(args.domain_match)
        if raw_t0 in ("auto", "auto_naive"):
            t0_subs, t1_subs, norm_specs, tier_weights = _discover_extra_tiers(
                args.primary_jsonl,
                args.extra_root,
                naive_mode=(raw_t0 == "auto_naive"),
                extra_norm_v3=extra_norm_v3,
                primary_profile=primary_profile if dom_mode == 1 else None,
                return_weights=True,
            )
            if bool(args.trunc_empty_sentinel):
                for _sp in norm_specs.values():
                    _sents = _sp.get("empty_sentinel_tools") or []
                    if _sents and not _sp.get("trunc_empty_tools"):
                        _sp["trunc_empty_tools"] = list(_sents)
            if raw_t1 == "none":
                t1_subs = []
            elif bool(args.excl_nonsub10):
                t1_subs = [
                    s for s in t1_subs
                    if not (
                        s in norm_specs
                        and (norm_specs[s].get("alias_rules") or norm_specs[s].get("json_tr_key") or norm_specs[s].get("strip_tr_hdr"))
                    )
                ]
        else:
            t0_subs = [s.strip() for s in raw_t0.split(",") if s.strip()]
            t1_subs = [s.strip() for s in raw_t1.split(",") if s.strip()]

        if dom_mode == 0:
            t0_w = None
            t1_w = None
        elif dom_mode == 2:
            t0_w = {s: 1.0 / max(1, len(t0_subs)) for s in t0_subs} if t0_subs else None
            t1_w = {s: 1.0 / max(1, len(t1_subs)) for s in t1_subs} if t1_subs else None
        else:
            t0_w = {s: float(tier_weights.get(0, {}).get(s, 1.0 / max(1, len(t0_subs)))) for s in t0_subs} if t0_subs else None
            t1_w = {s: float(tier_weights.get(1, {}).get(s, 1.0 / max(1, len(t1_subs)))) for s in t1_subs} if t1_subs else None
        if not t0_subs and not t1_subs:
            print("[extra_worker] no compatible extra subsets selected; exiting cleanly", flush=True)
            return
        ctok = _load_worker_tokenizer(args.tok_json)
        use_mask_empty = bool(args.mask_empty_args)
        tagger = _WorkerRoleTagger(ctok, mask_empty_args=use_mask_empty)
        shard_toks = max(1_000_000, int(round(args.shard_toks_m * 1e6)))
        max_toks_t0 = int(round(max(0.0, args.max_toks_t0_b) * 1e9))
        max_toks_t1 = int(round(max(0.0, args.max_toks_t1_b) * 1e9))
        max_total_bytes = int(round(max(0.5, args.max_gb) * (1 << 30)))
        shared_bytes = [0]
        bytes_lock = threading.Lock()

        n_active = int(bool(t0_subs and max_toks_t0 > 0)) + int(bool(t1_subs and max_toks_t1 > 0))
        thr_each = max(1, int(args.threads) // max(1, n_active))

        allowed_langs = _discover_primary_langs(args.primary_jsonl) if bool(args.lang_match) else set()
        allowed_lang_bytes = {lg.encode("utf-8") for lg in allowed_langs} if allowed_langs else None
        if allowed_langs:
            print(f"[extra_worker] runtime primary-lang filter active: {sorted(allowed_langs)}", flush=True)

        threads = []
        if t0_subs and max_toks_t0 > 0:
            th0 = threading.Thread(
                target=_run_tier_stream,
                args=(
                    0, t0_subs, args.extra_root, args.out_dir, args.stop_file,
                    ctok, tagger, bool(args.t0_require_think), bool(args.t0_res1_only),
                    bool(args.t0_round_robin), thr_each, shard_toks, max_toks_t0,
                    shared_bytes, bytes_lock, max_total_bytes, hold_repos, hold_repo_bytes, norm_specs,
                    r2_repos, r2_repo_bytes, r2_keep_u32, use_mask_empty, allowed_langs, allowed_lang_bytes,
                ),
                kwargs={"subset_weights": t0_w},
                daemon=False,
            )
            th0.start()
            threads.append(th0)
        if t1_subs and max_toks_t1 > 0:
            th1 = threading.Thread(
                target=_run_tier_stream,
                args=(
                    1, t1_subs, args.extra_root, args.out_dir, args.stop_file,
                    ctok, tagger, bool(args.t1_require_think), bool(args.t1_res1_only),
                    bool(args.t1_round_robin), thr_each, shard_toks, max_toks_t1,
                    shared_bytes, bytes_lock, max_total_bytes, hold_repos, hold_repo_bytes, norm_specs,
                    r2_repos, r2_repo_bytes, r2_keep_u32, use_mask_empty, allowed_langs, allowed_lang_bytes,
                ),
                kwargs={"subset_weights": t1_w},
                daemon=False,
            )
            th1.start()
            threads.append(th1)
        for th in threads:
            th.join()
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
