"""In-sandbox tokenizer fitting and parallel FRAC pre-tokenizer for Main Line v2 (`v1_130m`).

Reads ONLY sandbox-mounted `/data/train` (`tokens.bin`, `offsets.npy`, `sessions.jsonl.gz`,
`extra/<subset>/{sessions.jsonl.gz,stats.json}`) and `/data/tokenizer/tokenizer.json`
(with `/task/tokenizer/tokenizer.json` fallback).

At any `0 < FRAC <= 1.0`:
  1. Fits deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V = 32,768`, `seed = 0`),
     bit-identical to `nanotb_overtrain_inkling/custom_tok.json`.
  2. Discovers `train` + all natural-sorted `extra/*` subsets (`1,756,559` total sessions),
     permutes all sessions with `perm = np.random.default_rng(seed).permutation(N_sess)`
     (identical to `train_ot_ink.py` / `w7877`), and selects `sel = perm[:round(FRAC * N_sess)]`.
  3. Overlaps `CopyTikTok` fitting on rank 0 with multi-rank C++ `pyarrow.input_stream` gzip
     decompression + `16 MiB` zero-copy newline scanning of all `extra/*/sessions.jsonl.gz`
     sources into bounded raw chunks under `$TMPDIR`, dynamically work-stealing `CopyTikTok`
     uint16 encoding + vectorized PyArrow `ToolArgsTokenTagger` uint8 tagging across all ranks
     and assembling exact `src_{sk:02d}.{u16,u8,offs.npy}` memmaps in `perm[:k_sess]` order.
"""
from __future__ import annotations

import collections
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import base64
import errno
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import pickle
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Optional, TYPE_CHECKING

import numpy as np

import source_bytes as SB

if TYPE_CHECKING:
    import model as M

_pa = None
_pc = None
_HAS_PA = False


def _ensure_pyarrow() -> bool:
    """Lazy-loads PyArrow strictly inside torch-free worker subprocesses (avoids C++ static thread destructor clash with Gloo/PyTorch)."""
    global _pa, _pc, _HAS_PA
    if _HAS_PA:
        return True
    try:
        import pyarrow as pa_mod
        import pyarrow.compute as pc_mod
        _pa = pa_mod
        _pc = pc_mod
        _HAS_PA = True
        return True
    except Exception:
        return False

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
EMPTY_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}<]*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_RE_TH_END = re.compile(rb"</think>")
_RE_TC_OPEN = re.compile(rb"<tool_call>")
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)

CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]
BOS_LITERAL = "<|begin_of_text|>"
SYSTEM_HEADER_LITERAL = "<|start_header_id|>system<|end_header_id|>"
_DEFAULT_SRC_BOS_ID = 128000
_DEFAULT_SRC_EOS_ID = 128001
_CHUNK_DOCS = 128


class _LiteCopyTikTok:
    """Torch-free fast loader & encoder mirror of `model.CopyTikTok` for spawned worker processes."""

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict[bytes, int],
        special_tokens: dict[str, int],
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies=None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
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
        self._header_ids = self._enc.encode(SYSTEM_HEADER_LITERAL, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        start = len(BOS_LITERAL) if text.startswith(BOS_LITERAL) else 0
        if self.system_bodies and text.startswith(SYSTEM_HEADER_LITERAL, start):
            start_body = start + len(SYSTEM_HEADER_LITERAL)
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

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    @classmethod
    def load(cls, path: str) -> "_LiteCopyTikTok":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {
            base64.b64decode(b64): idx
            for idx, b64 in enumerate(d["tokens_b64"])
            if b64 is not None
        }
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )


def _nat_key(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class SourceDecoder:
    """Byte-exact decoder for `train/tokens.bin` + `tokenizer.json`."""

    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._packed = SB.PackedBytes(pb)
        self.bos_id = spec_s.get("<|begin_of_text|>", _DEFAULT_SRC_BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", _DEFAULT_SRC_EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        return self._packed.text(toks[lo:hi]), has_bos, has_eos


def _sample_gz_lines(path: str, max_lines: int = 24) -> list[bytes]:
    out: list[bytes] = []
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


def discover_schema_matched_extra_gz(
    train_dir: str,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> list[str]:
    """Identical runtime discovery used by `build_store.py` (`extra_stream.auto_discover_subsets`) when fitting `CopyTikTok`."""
    extra_dir = os.path.join(train_dir, "extra")
    if not os.path.isdir(extra_dir):
        return []

    prim_path = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_path = p
            break

    prim_tools: set[str] = set()
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    require_res1 = True
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        require_res1 = bool(any(o.get("resolved") in (1, True) for o in prim_objs))
        for obj in prim_objs:
            if require_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    require_think = bool(prim_think_rate >= 0.50)
    require_tool_call = bool(prim_tc_rate >= 0.50)

    kept_paths: list[str] = []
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
        tc_tot = 0
        tc_match = 0
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            if require_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            if "<think>" in txt:
                n_think += 1
            tcs = _TOOL_NAME_RE.findall(txt)
            if tcs:
                n_tc_docs += 1
                tc_tot += len(tcs)
                if prim_tools:
                    tc_match += sum(1 for t in tcs if t in prim_tools)
        if n_tot == 0 or n_elig == 0:
            continue
        if require_think and (n_think / n_elig) < max(0.25, 0.50 * prim_think_rate):
            continue
        if require_tool_call:
            if n_tc_docs == 0:
                continue
            if prim_tools and tc_tot > 0 and (tc_match / tc_tot) < 0.80:
                continue
        kept_paths.append(gz_path)
    return kept_paths


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    scan = s[user_start : user_start + 32768] if user_start > 0 else s[:32768]
    c: collections.Counter[str] = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


ISO_SNAKE_QFIX_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"_]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"_]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\_]?_{0,4}[\p{L}][\p{L}\p{N}_]{0,31}|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}_]+|_+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)

_RE_GUTTER_LINE_STR = re.compile(r"([\r\n]+) *[0-9]{1,6}\t")
_RE_TC_SPAN_STR = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def _rfc8259_escape_str(s: str) -> str:
    return (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int = 32768,
    fit_docs: int = 2800,
    seed: int = 0,
    pat_str: str | None = None,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
    conj_frac: float = 0.0,
    rr_tc: bool = False,
    extra_gz_paths: list[str] | None = None,
    d8_sysmacro: bool = False,
    vocab_align: int = 128,
) -> M.CopyTikTok:
    """Fits deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V=32,768`, `seed=0`), bit-exact to `build_store.py`."""
    import model as M
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    if pat_str is None:
        pat_str = M.ISO_HOMO_COPY_BPE_PAT

    avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_cap = 1.50 if rr_tc else 0.30
    tc_budget = int(raw_budget * max(0.0, min(tc_cap, float(tc_frac))))
    conj_budget = int(raw_budget * max(0.0, min(1.00, float(conj_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts: list[str] = []
    overflow: list[str] = []
    seen_repos: set[int] = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = _extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans: list[str] = []
    tc_bytes = 0
    if tc_budget > 0:
        if rr_tc:
            per_doc_tc: list[list[str]] = []
            for s in texts:
                doc_sp: list[str] = []
                pos_tc = 0
                while True:
                    p0 = s.find("<tool_call>", pos_tc)
                    if p0 < 0:
                        break
                    p1 = s.find("</tool_call>", p0 + 11)
                    if p1 < 0:
                        break
                    doc_sp.append(s[p0 : p1 + 12])
                    pos_tc = p1 + 12
                if doc_sp:
                    per_doc_tc.append(doc_sp)
            rr_pool: list[str] = []
            rnd = 0
            while True:
                added = False
                for doc_sp in per_doc_tc:
                    if rnd < len(doc_sp):
                        rr_pool.append(doc_sp[rnd])
                        added = True
                if not added:
                    break
                rnd += 1
            k_rr = 0
            while rr_pool and tc_bytes < tc_budget:
                span = rr_pool[k_rr % len(rr_pool)]
                tc_spans.append(span)
                tc_bytes += len(span)
                k_rr += 1
        else:
            for s in texts:
                pos_tc = 0
                while tc_bytes < tc_budget:
                    p0 = s.find("<tool_call>", pos_tc)
                    if p0 < 0:
                        break
                    p1 = s.find("</tool_call>", p0 + 11)
                    if p1 < 0:
                        break
                    span = s[p0 : p1 + 12]
                    tc_spans.append(span)
                    tc_bytes += len(span)
                    pos_tc = p1 + 12
                if tc_bytes >= tc_budget:
                    break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[: min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    sys_counts: collections.Counter[str] = collections.Counter()
    sys_sample_texts: list[str] = []
    prim_scan_n = 256 if d8_sysmacro else 128
    for idx in cand_idxs[:prim_scan_n]:
        lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if src_dec.eot_id is None:
            continue
        ends = np.flatnonzero(src_toks[lo : min(hi, lo + 16384)] == src_dec.eot_id)
        if len(ends):
            pref, _, _ = src_dec.decode_body(src_toks, lo, lo + int(ends[0]))
            if pref.startswith(M.SYSTEM_HEADER):
                body = pref[len(M.SYSTEM_HEADER) :]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < 4:
                        sys_sample_texts.append(pref + "<|eot_id|>\nhello")
    if extra_gz_paths:
        eot_s = "<|eot_id|>"
        hdr_s = M.SYSTEM_HEADER
        gz_scan_lines = 32 if d8_sysmacro else 16
        gz_sample_cap = 8 if d8_sysmacro else 6
        for gz_p in extra_gz_paths:
            for raw_ln in _sample_gz_lines(gz_p, max_lines=gz_scan_lines):
                try:
                    rec = json.loads(raw_ln)
                except Exception:
                    continue
                txt = rec.get("text") if isinstance(rec, dict) else None
                if not isinstance(txt, str) or not txt:
                    continue
                p_hdr = txt.find(hdr_s, 0, 128)
                if p_hdr < 0:
                    continue
                b0 = p_hdr + len(hdr_s)
                b1 = txt.find(eot_s, b0, b0 + 32768)
                if b1 < 0:
                    continue
                body = txt[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
                    if len(sys_sample_texts) < gz_sample_cap:
                        sys_sample_texts.append(hdr_s + body + eot_s + "\nhello")
    max_macros = 16 if d8_sysmacro else 4
    bodies = [body for body, n in sys_counts.most_common(max_macros) if n >= 4]
    if d8_sysmacro:
        for bd in bodies:
            sys_sample_texts.append(M.SYSTEM_HEADER + bd + "<|eot_id|>\nhello")

    chunks: list[str] = []
    per_doc_conj: list[list[str]] = []
    strip_bd = not bool(d8_sysmacro)
    for s in texts:
        sc = s
        if strip_bd:
            for bd in bodies:
                if bd in sc:
                    sc = sc.replace(bd, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j : j + 4096])
        if conj_budget > 0:
            ctx_only = _RE_TC_SPAN_STR.sub("\n", sc) if "<tool_call>" in sc else sc
            ungut = _RE_GUTTER_LINE_STR.sub(r"\1", ctx_only)
            esc = _rfc8259_escape_str(ungut)
            doc_cj = [esc[j : j + 4096] for j in range(0, len(esc), 4096) if esc[j : j + 4096].strip()]
            if doc_cj:
                per_doc_conj.append(doc_cj)
    for span in tc_spans:
        chunks.append(span)
    if conj_budget > 0 and per_doc_conj:
        cj_pool: list[str] = []
        rnd_c = 0
        while True:
            added_c = False
            for doc_cj in per_doc_conj:
                if rnd_c < len(doc_cj):
                    cj_pool.append(doc_cj[rnd_c])
                    added_c = True
            if not added_c:
                break
            rnd_c += 1
        cj_bytes = 0
        k_cj = 0
        while cj_pool and cj_bytes < conj_budget:
            ch_c = cj_pool[k_cj % len(cj_pool)]
            chunks.append(ch_c)
            cj_bytes += len(ch_c)
            k_cj += 1

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        va = max(1, int(vocab_align))
        vocab_size = min(int(target_vocab), ((nxt + va - 1) // va) * va)

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    for s in list(texts[: min(8, len(texts))]) + sys_sample_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        ids_np = ctok.encode_to_numpy(s).tolist()
        assert ids_np == ids, "CopyTikTok encode_to_numpy mismatch!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


CAT_HYG_RESP = 9
CAT_HYG_THINK = 10
RES0_CAT_OFFSET = 11
CAT_MASKED = 22
CAT_PAD = 23
DISK_THINK_SRC = 250
DISK_HYG_THINK_SRC = 251


def _find_contiguous_runs(mask_1d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(mask_1d)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = mask_1d.view(np.int8)
    padded[-1] = 0
    diff = np.diff(padded)
    return np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)


def _detect_think_loop_tok(tok_span: np.ndarray, min_gram: int = 8, max_lag: int = 512) -> int | None:
    n = len(tok_span)
    if n < 256:
        return None
    seen: dict[bytes, int] = {}
    step = 4
    for i in range(0, n - min_gram, step):
        key = tok_span[i : i + min_gram].tobytes()
        prev = seen.get(key)
        if prev is not None and 0 < (i - prev) <= max_lag:
            return i
        seen[key] = i
    return None


class ToolArgsTokenTagger:
    """Exact 9-category escape-aware 2-gram prequential + hindsight copy-source tagger (`data_ref` v2).

    Accelerated with session-level PyArrow `pc.take` byte gather, literal `<think>`/`<tool_call>`
    fastsearch bounds, single session-wide `np.searchsorted`, and `uint32` canonical 2-gram L1
    prefiltering (`0` byte diff vs reference `tag_session_slice`).
    """

    def __init__(
        self,
        tok,
        canon_lut: np.ndarray | None = None,
        stage12_hygiene: bool = False,
        encode_think_src_disk: bool = False,
        mask_empty_args: bool = False,
        pretc_think: bool = False,
    ):
        self.stage12_hygiene = bool(stage12_hygiene)
        self.encode_think_src_disk = bool(encode_think_src_disk)
        self.mask_empty_args = bool(mask_empty_args)
        self.pretc_think = bool(pretc_think)
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        if canon_lut is None:
            import model as M
            phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
            self.phi_arr = phi_train
            self.bij_lut = bij_lut
            self.canon_lut = canon_lut
            self.conj_stats = conj_stats
        else:
            self.phi_arr = None
            self.bij_lut = None
            self.canon_lut = canon_lut
            self.conj_stats = {}
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )
        self.canon_u32 = self.canon_lut.astype(np.uint32)
        self._has_c0 = np.zeros(len(self.canon_u32), dtype=bool)
        self._has_c1 = np.zeros(len(self.canon_u32), dtype=bool)
        if _HAS_PA and _pc is not None:
            pb_offs = np.zeros(len(self.pb) + 1, dtype=np.int64)
            pb_offs[1:] = np.cumsum(self.pb_lens, dtype=np.int64)
            self._pa_pb = _pa.Array.from_buffers(
                _pa.large_binary(),
                len(self.pb),
                [None, _pa.py_buffer(pb_offs), _pa.py_buffer(b"".join(self.pb))],
            )
        else:
            self._pa_pb = None
        self._asst0 = int(self.asst_ids[0]) if len(self.asst_ids) >= 1 else -1
        self._user0 = int(self.user_ids[0]) if len(self.user_ids) >= 1 else -1
        self._sys0 = int(self.sys_ids[0]) if len(self.sys_ids) >= 1 else -1
        self._asst_extra = [int(x) for x in self.asst_ids[1:]]
        self._user_extra = [int(x) for x in self.user_ids[1:]]
        self._sys_extra = [int(x) for x in self.sys_ids[1:]]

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

    def tag_full_session(self, arr_u16: np.ndarray, has_eos: bool) -> np.ndarray:
        """Bit-exact full-session tagger operating directly on `uint16` token IDs (`L` incl. optional EOS)."""
        L = len(arr_u16)
        if L == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = (L - 1) if has_eos else L
        if not self.enabled or n_ids == 0:
            return np.full(L, 6, dtype=np.uint8)

        ids = arr_u16[:n_ids]
        sh_positions = np.flatnonzero(ids == self.sh_id)
        if len(sh_positions) == 0:
            return np.full(L, 6, dtype=np.uint8)
        eots = np.flatnonzero(ids == self.eot_id)
        eots_list = eots.tolist()
        n_eots = len(eots_list)

        full_cat = np.zeros(L, dtype=np.uint8)
        eh = self.eh_id
        la = len(self.asst_ids)
        lu = len(self.user_ids)
        ls = len(self.sys_ids)
        eot_ptr = 0
        asst_turns: list[tuple[int, int]] = []

        for p in sh_positions.tolist():
            if p + 1 < n_ids:
                r0 = int(ids[p + 1])
                if r0 == self._asst0 and p + 1 + la < n_ids and int(ids[p + 1 + la]) == eh:
                    ok = True
                    for k, rk in enumerate(self._asst_extra, 1):
                        if int(ids[p + 1 + k]) != rk:
                            ok = False
                            break
                    if ok:
                        c_start = p + 2 + la
                        while eot_ptr < n_eots and eots_list[eot_ptr] < c_start:
                            eot_ptr += 1
                        if eot_ptr < n_eots:
                            q = eots_list[eot_ptr]
                            has_eot = True
                        else:
                            q = n_ids - 1
                            has_eot = False
                        if c_start <= q:
                            body_end = q if has_eot else (q + 1)
                            full_cat[c_start : q + 1] = 4
                            if body_end > c_start:
                                asst_turns.append((c_start, body_end))
                        continue
                if lu > 0 and r0 == self._user0 and p + 1 + lu < n_ids and int(ids[p + 1 + lu]) == eh:
                    ok = True
                    for k, rk in enumerate(self._user_extra, 1):
                        if int(ids[p + 1 + k]) != rk:
                            ok = False
                            break
                    if ok:
                        c_start = p + 2 + lu
                        while eot_ptr < n_eots and eots_list[eot_ptr] < c_start:
                            eot_ptr += 1
                        q = eots_list[eot_ptr] if eot_ptr < n_eots else (n_ids - 1)
                        if q >= c_start:
                            full_cat[c_start : q + 1] = 2
                        continue
                if ls > 0 and r0 == self._sys0 and p + 1 + ls < n_ids and int(ids[p + 1 + ls]) == eh:
                    ok = True
                    for k, rk in enumerate(self._sys_extra, 1):
                        if int(ids[p + 1 + k]) != rk:
                            ok = False
                            break
                    if ok:
                        c_start = p + 2 + ls
                        while eot_ptr < n_eots and eots_list[eot_ptr] < c_start:
                            eot_ptr += 1
                        q = eots_list[eot_ptr] if eot_ptr < n_eots else (n_ids - 1)
                        if q >= c_start:
                            full_cat[c_start : q + 1] = 1
                        continue

        if asst_turns:
            if len(asst_turns) == 1:
                cs0, be0 = asst_turns[0]
                all_body_ids = np.ascontiguousarray(ids[cs0:be0], dtype=np.uint16)
                turn_tok_bounds = [(0, be0 - cs0, cs0, be0)]
            else:
                slices = [ids[cs:be] for cs, be in asst_turns]
                all_body_ids = np.ascontiguousarray(np.concatenate(slices), dtype=np.uint16)
                turn_tok_bounds = []
                cur = 0
                for cs, be in asst_turns:
                    ln_t = be - cs
                    turn_tok_bounds.append((cur, cur + ln_t, cs, be))
                    cur += ln_t

            n_bt = len(all_body_ids)
            if self._pa_pb is not None and _pc is not None:
                keys = _pa.Array.from_buffers(_pa.uint16(), n_bt, [None, _pa.py_buffer(all_body_ids)])
                vals = _pc.take(self._pa_pb, keys, boundscheck=False)
                _, offs_buf, data_buf = vals.buffers()
                tok_offs = np.frombuffer(offs_buf, dtype=np.int64, count=n_bt + 1)
                raw_view = memoryview(data_buf)[: int(tok_offs[-1])] if data_buf is not None else memoryview(b"")
            else:
                pb = self.pb
                raw_bytes = b"".join(pb[int(t)] for t in all_body_ids)
                raw_view = memoryview(raw_bytes)
                tok_offs = np.empty(n_bt + 1, dtype=np.int64)
                tok_offs[0] = 0
                tok_offs[1:] = np.cumsum(self.pb_lens[all_body_ids], dtype=np.int64)

            lens_all = tok_offs[1:] - tok_offs[:-1]
            last_b_all = tok_offs[1:] - 1
            valid_all = lens_all > 0
            all_cat = np.full(n_bt, 4, dtype=np.uint8)

            think_s: list[int] = []
            think_e: list[int] = []
            tc_s: list[int] = []
            tc_e: list[int] = []
            arg_s: list[int] = []
            arg_e: list[int] = []
            emp_s: list[int] = []
            emp_e: list[int] = []
            sc_mask = np.zeros(n_bt, dtype=bool)

            th_end_s = _RE_TH_END.search
            tc_open_s = _RE_TC_OPEN.search
            tool_fi = TOOL_B.finditer
            args_fi = ARGS_B.finditer
            emp_fi = EMPTY_ARGS_B.finditer
            mask_emp = self.mask_empty_args
            pretc_th = self.pretc_think

            for t_lo, t_hi, cs, be in turn_tok_bounds:
                b0 = int(tok_offs[t_lo])
                b1 = int(tok_offs[t_hi])
                if b1 <= b0:
                    continue
                pos = b0
                if raw_view[pos] == 10:
                    pos += 1
                has_think_tag = False
                if b1 - pos >= 7 and raw_view[pos : pos + 7] == b"<think>":
                    has_think_tag = True
                    m_end = th_end_s(raw_view, pos + 7, b1)
                    pos = m_end.end() if m_end is not None else b1
                th_end = pos
                if pos < b1:
                    m_tc = tc_open_s(raw_view, pos, b1)
                    if m_tc is not None:
                        tc0 = m_tc.start()
                        sc_mask[t_lo:t_hi] = valid_all[t_lo:t_hi] & (last_b_all[t_lo:t_hi] >= pos)
                        first_tc_span0 = -1
                        for m in tool_fi(raw_view, tc0, b1):
                            if first_tc_span0 < 0:
                                first_tc_span0 = m.start()
                            tc_s.append(m.start())
                            tc_e.append(m.end())
                        if pretc_th and (not has_think_tag) and first_tc_span0 > pos:
                            th_end = first_tc_span0
                        for m in args_fi(raw_view, tc0, b1):
                            arg_s.append(m.start(1))
                            arg_e.append(m.end(1))
                        if mask_emp and first_tc_span0 >= 0:
                            for m in emp_fi(raw_view, first_tc_span0, b1):
                                emp_s.append(m.start())
                                emp_e.append(m.end())
                if th_end > b0:
                    think_s.append(b0)
                    think_e.append(th_end)

            if think_s:
                ths = np.array(think_s, dtype=np.int64)
                the = np.array(think_e, dtype=np.int64)
                jth = np.searchsorted(ths, last_b_all, side="right") - 1
                is_th = valid_all & (jth >= 0) & (last_b_all < the[np.maximum(jth, 0)])
                all_cat[is_th] = 3

            if tc_s:
                ts_arr = np.array(tc_s, dtype=np.int64)
                te_arr = np.array(tc_e, dtype=np.int64)
                jt = np.searchsorted(ts_arr, last_b_all, side="right") - 1
                is_tc = sc_mask & (jt >= 0) & (last_b_all < te_arr[np.maximum(jt, 0)])
                all_cat[is_tc] = 5

            if arg_s:
                s_arr = np.array(arg_s, dtype=np.int64)
                e_arr = np.array(arg_e, dtype=np.int64)
                ja = np.searchsorted(s_arr, last_b_all, side="right") - 1
                is_arg = sc_mask & (ja >= 0) & (last_b_all < e_arr[np.maximum(ja, 0)])
                all_cat[is_arg] = 6

            if emp_s:
                es_arr = np.array(emp_s, dtype=np.int64)
                ee_arr = np.array(emp_e, dtype=np.int64)
                je = np.searchsorted(es_arr, last_b_all, side="right") - 1
                is_emp = sc_mask & (je >= 0) & (last_b_all < ee_arr[np.maximum(je, 0)])
                all_cat[is_emp] = 1

            for t_lo, t_hi, cs, be in turn_tok_bounds:
                full_cat[cs:be] = all_cat[t_lo:t_hi]

        cat_slice = full_cat[:n_ids]
        if self.stage12_hygiene:
            resp_starts, resp_ends = _find_contiguous_runs(cat_slice == 0)
            think_starts, think_ends = _find_contiguous_runs(cat_slice == 3)
        else:
            resp_starts = resp_ends = think_starts = think_ends = None

        arg_pos = np.flatnonzero(cat_slice == 6)
        if len(arg_pos) > 0 and arg_pos[0] == 0:
            arg_pos = arg_pos[1:]
        if len(arg_pos) > 0 and n_ids >= 2:
            canon_ids = self.canon_u32[ids]
            i_arg = arg_pos - 1
            c0_arg = canon_ids[i_arg]
            c1_arg = canon_ids[arg_pos]
            arg_keys = (c0_arg << np.uint32(16)) | c1_arg
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            has_c0 = self._has_c0
            has_c1 = self._has_c1
            u_c0 = uniq_keys >> np.uint32(16)
            u_c1 = uniq_keys & np.uint32(0xFFFF)
            has_c0[u_c0] = True
            has_c1[u_c1] = True
            cand_q = np.flatnonzero(has_c0[canon_ids[:-1]] & has_c1[canon_ids[1:]])
            has_c0[u_c0] = False
            has_c1[u_c1] = False

            if len(cand_q) > 0:
                cand_bg = (canon_ids[cand_q] << np.uint32(16)) | canon_ids[cand_q + 1]
                idx_sub = np.searchsorted(uniq_keys, cand_bg)
                hit_sub = (idx_sub < U) & (uniq_keys[np.minimum(idx_sub, U - 1)] == cand_bg)
                q_c = cand_q[hit_sub]
                u_c = idx_sub[hit_sub]
            else:
                q_c = cand_q
                u_c = cand_q

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                if len(valid_qc) > 0:
                    src_tok_mask = np.zeros(n_ids, dtype=bool)
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                    if self.encode_think_src_disk:
                        cat_slice[src_tok_mask & (cat_slice == 0)] = 8
                        cat_slice[src_tok_mask & (cat_slice == 3)] = DISK_THINK_SRC
                    else:
                        cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        if self.stage12_hygiene and resp_starts is not None and think_starts is not None:
            for r0, r1 in zip(resp_starts.tolist(), resp_ends.tolist()):
                if (r1 - r0) > 3072:
                    sub = cat_slice[r0 + 1024 : r1 - 1024]
                    sub[sub == 0] = CAT_HYG_RESP
            for t0, t1 in zip(think_starts.tolist(), think_ends.tolist()):
                t_len = t1 - t0
                if t_len > 2560:
                    loop_idx = _detect_think_loop_tok(ids[t0:t1])
                    if loop_idx is not None:
                        cut = t0 + max(384, loop_idx)
                    else:
                        cut = t0 + min(2560, t_len - 256)
                    if cut < t1:
                        sub_t = cat_slice[cut:t1]
                        sub_t[sub_t == 3] = CAT_HYG_THINK
                        if self.encode_think_src_disk:
                            sub_t[sub_t == DISK_THINK_SRC] = DISK_HYG_THINK_SRC

        return full_cat

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)
        total_len = max(n_ids, c_hi)
        arr_u16 = np.zeros(total_len, dtype=np.uint16)
        arr_u16[:n_ids] = np.asarray(ids_no_eos, dtype=np.uint16)
        full_cat = self.tag_full_session(arr_u16, has_eos=(total_len > n_ids))
        return full_cat[c_lo:c_hi].copy()


def resolve_tokenizer_json(data_dir: str) -> str:
    cands = [
        os.path.join(data_dir, "tokenizer", "tokenizer.json"),
        os.environ.get("NANOTB_TOKENIZER", ""),
        "/data/tokenizer/tokenizer.json",
        "/task/tokenizer/tokenizer.json",
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError("Could not locate tokenizer.json under --data/tokenizer or /task/tokenizer")


def _count_gz_lines_fallback(gz_path: str) -> int:
    n = 0
    if _HAS_PA:
        with _pa.input_stream(gz_path, compression="gzip") as raw:
            buf = io.BufferedReader(raw, buffer_size=4 << 20)
            for ln in buf:
                if ln.strip():
                    n += 1
        return n
    with gzip.open(gz_path, "rb") as f:
        for ln in f:
            if ln.strip():
                n += 1
    return n


def discover_all_sources(train_dir: str, include_extra: bool = True) -> list[dict]:
    """Discovers primary `train` + natural-sorted `extra/<sub_name>` sources (`1,756,559` sessions on full sandbox)."""
    offs_p = os.path.join(train_dir, "offsets.npy")
    toks_p = os.path.join(train_dir, "tokens.bin")
    offs = np.load(offs_p)
    n_train = int(len(offs))
    sources = [{
        "sk": 0,
        "name": "train",
        "kind": "bin",
        "tokens_bin": toks_p,
        "offsets_npy": offs_p,
        "gz_path": "",
        "sessions": n_train,
        "has_res1": True,
        "resolved_est": n_train,
        "size_bytes": int(os.path.getsize(toks_p)) // 2 if os.path.isfile(toks_p) else 1,
    }]
    extra_dir = os.path.join(train_dir, "extra")
    if include_extra and os.path.isdir(extra_dir):
        subs = []
        for d in os.listdir(extra_dir):
            sd = os.path.join(extra_dir, d)
            gz = os.path.join(sd, "sessions.jsonl.gz")
            if os.path.isdir(sd) and os.path.isfile(gz):
                subs.append(d)
        subs.sort(key=_nat_key)
        for sub in subs:
            sd = os.path.join(extra_dir, sub)
            gz = os.path.join(sd, "sessions.jsonl.gz")
            st_p = os.path.join(sd, "stats.json")
            if os.path.isfile(st_p):
                with open(st_p, encoding="utf-8") as sf:
                    st_obj = json.load(sf)
                n_s = int(st_obj["sessions"])
                res_v = st_obj.get("resolved")
                if isinstance(res_v, dict):
                    res1_cnt = int(res_v.get("1", res_v.get(1, 0)) or 0)
                elif isinstance(res_v, (int, float)):
                    res1_cnt = int(res_v)
                else:
                    res1_cnt = 0
                has_res1 = res1_cnt > 0
                resolved_est = min(n_s, res1_cnt) if has_res1 else 0
            else:
                n_s = _count_gz_lines_fallback(gz)
                has_res1 = True
                resolved_est = n_s
            sources.append({
                "sk": len(sources),
                "name": sub,
                "kind": "gz",
                "tokens_bin": "",
                "offsets_npy": "",
                "gz_path": gz,
                "sessions": n_s,
                "has_res1": has_res1,
                "resolved_est": resolved_est,
                "size_bytes": int(os.path.getsize(gz)),
            })
    return sources



# --- Zero-Hardcoding Runtime Universal Schema Transduction (UST) ---
_BOS_LIT = "<|begin_of_text|>"
_EOS_LIT = "<|end_of_text|>"


def strip_bos_eos_text(text: str) -> str:
    """Strip literal BOS/EOS wrappers so extra JSONL matches SourceDecoder.decode_body()."""
    if text.startswith(_BOS_LIT):
        text = text[len(_BOS_LIT):]
    if text.endswith(_EOS_LIT):
        text = text[:-len(_EOS_LIT)]
    return text

_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_EMPTY_ARGS = re.compile(r'"arguments"\s*:\s*\{\s*\}')


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `org/repo`, `org__repo__1.0`, and `org_repo`."""
    if not s:
        return ""
    c = _RE_VER_SUFFIX.sub("", str(s).strip().lower())
    return c.replace("/", "_").replace("__", "_")

_RE_TC_FULL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_RE_RESP_LBL = re.compile(r"<tool_response>([A-Z_]{4,20}:\r?\n)")
_RE_UPPER_SENTINEL = re.compile(r"\b[A-Z][A-Z0-9_]{15,}\b")
_RE_ABS_PATH = re.compile(r"(?:^|[\s\"'=])(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)")
_SYS_IGNORE_DIRS = frozenset(("tmp", "etc", "usr", "var", "proc", "dev", "opt", "bin", "lib", "root", "home"))
_PATH_BOUND_TAIL = r'(?=[/"\'`\s<>:;,\)\]\}]|\.(?=\s|$)|$)'
_RE_IDENT_DISC = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
_RE_PATH_LIKE = re.compile(r"^/[A-Za-z0-9_./~-]+$")
_RE_NUM_LINE = re.compile(r"^(\s*)(\d+)(\t|: )(.*)$")
_RE_XML_CLOSE = re.compile(r"</([a-zA-Z_][a-zA-Z0-9_-]*)>\s*$")
_RE_PAREN_FOOTER = re.compile(r"^\([^)\n]{8,180}\)$")
_RE_THINK = re.compile(r"<think>[\s\S]*?</think>")
_RE_TR_FULL = re.compile(r"<tool_response>([\s\S]*?)</tool_response>")
_RE_TC_SPAN = re.compile(r"<tool_call>(\s*)(\{[\s\S]*?\})(\s*)</tool_call>")
_RE_SHELL_SYNTAX = re.compile(
    r"(&&|\|\||[|;<>`]|2>&1|\s--?[a-zA-Z0-9]|\./|/[a-zA-Z0-9_.-]+|\$\(|\$[A-Z_]|==|\n)"
)


def _is_path_val(v) -> bool:
    if not isinstance(v, str) or len(v) < 2 or len(v) > 512 or "\n" in v or " " in v:
        return False
    return bool(_RE_PATH_LIKE.match(v))


def _is_glob_val(v) -> bool:
    if not isinstance(v, str) or not (1 <= len(v) <= 200) or "\n" in v or " " in v or "\t" in v:
        return False
    return ("*" in v) or ("?" in v)


def _is_range_pair(v) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 2
        and isinstance(v[0], int) and not isinstance(v[0], bool)
        and isinstance(v[1], int) and not isinstance(v[1], bool)
        and v[0] >= 1
        and (v[1] >= v[0] or v[1] == -1)
    )


def _is_shell_cmd(v) -> bool:
    if not isinstance(v, str) or not v.strip() or _is_path_val(v):
        return False
    return bool(_RE_SHELL_SYNTAX.search(v))


def _parse_numbered_resp(resp: str) -> Optional[dict]:
    """Detect numbered file-view responses (e.g. `cat -n` tab gutter or `1: ` colon gutter)."""
    if not resp or "\n" not in resp:
        return None
    lines = resp.splitlines()
    first_idx = -1
    first_ln = -1
    sep = None
    widths = []
    n_num = 0
    for i, ln in enumerate(lines[:60]):
        m = _RE_NUM_LINE.match(ln)
        if m:
            if first_idx < 0:
                first_idx = i
                first_ln = int(m.group(2))
                sep = m.group(3)
            if m.group(3) == sep:
                n_num += 1
                widths.append(len(m.group(1)) + len(m.group(2)))
        elif first_idx >= 0 and n_num >= 2:
            break
        elif i >= 12 and first_idx < 0:
            return None
    if n_num < 2:
        return None
    pre_lines = lines[:first_idx]
    pad_w = int(statistics.median(widths)) if (widths and any(w > len(str(first_ln)) for w in widths)) else 0
    return {
        "first_idx": first_idx,
        "first_ln": first_ln,
        "n_num": n_num,
        "sep": sep,
        "pad_w": pad_w,
        "pre_lines": pre_lines,
    }


def _diff_lines_hit_prior(a_str: str, b_str: str, prior_blob: str) -> tuple:
    """Compare ONLY lines unique to `a_str` vs `b_str` against prior `<tool_response>` context."""
    a_lines = [ln.strip() for ln in a_str.splitlines() if len(ln.strip()) >= 8]
    b_lines = [ln.strip() for ln in b_str.splitlines() if len(ln.strip()) >= 8]
    a_set, b_set = set(a_lines), set(b_lines)
    a_only = [ln for ln in a_lines if ln not in b_set]
    b_only = [ln for ln in b_lines if ln not in a_set]
    ae = 1 if a_only else 0
    ah = 1 if (a_only and any(ln in prior_blob for ln in a_only[:4])) else 0
    be = 1 if b_only else 0
    bh = 1 if (b_only and any(ln in prior_blob for ln in b_only[:4])) else 0
    return ae, ah, be, bh


def _profile_role_ops(docs_txt_rk: list, turn_end: Optional[str]) -> dict:
    """Zero-hardcoding functional-role discovery (`shell_exec`, `file_view`, `file_edit`, `file_create`).

    Infers dispatched subcommands, semantic argument roles, exact modal JSON key order, `<tool_call>`
    wrapper whitespace, numbered `file_view` response headers/gutters/XML wrappers, and recurring
    edit boilerplate suffixes purely from turn-paired `(tool_call, tool_response, prior_responses)` data.
    """
    calls_by_tool: dict = collections.defaultdict(list)
    tc_wrap_ctr: collections.Counter = collections.Counter()
    json_sep_ctr: collections.Counter = collections.Counter()
    total_calls = 0

    for txt, _rk in docs_txt_rk:
        turns = txt.split(turn_end) if turn_end else [txt]
        prior_resps = []
        start_ti = 1 if len(turns) > 1 else 0
        for ti in range(start_ti, len(turns)):
            t_cur = turns[ti]
            t_clean = _RE_THINK.sub("", t_cur) if "<think>" in t_cur else t_cur
            tcs = []
            if "<tool_call>" in t_clean:
                pos_c = 0
                n_tc = len(t_clean)
                while pos_c < n_tc:
                    i_c = t_clean.find("<tool_call>", pos_c)
                    if i_c < 0:
                        break
                    j_c = t_clean.find("</tool_call>", i_c + 11)
                    if j_c < 0:
                        break
                    inner_c = t_clean[i_c + 11:j_c]
                    b0 = inner_c.find("{")
                    b1 = inner_c.rfind("}")
                    if b0 >= 0 and b1 > b0:
                        raw_js = inner_c[b0:b1 + 1]
                        try:
                            o = json.loads(raw_js)
                        except Exception:
                            o = None
                        if isinstance(o, dict) and isinstance(o.get("name"), str) and isinstance(o.get("arguments"), dict):
                            tc_wrap_ctr[(inner_c[:b0], inner_c[b1 + 1:])] += 1
                            json_sep_ctr[(", ", ": ") if '": ' in raw_js else (",", ":")] += 1
                            tcs.append((o["name"], o["arguments"]))
                    pos_c = j_c + 12
            if tcs:
                # Collect paired responses across either 1 multi-response turn OR K consecutive single-response tool turns
                trs = []
                look = ti + 1
                while look < len(turns) and len(trs) < len(tcs) and "<tool_response>" in turns[look]:
                    t_r = turns[look]
                    pos_r = 0
                    while len(trs) < len(tcs):
                        i_r = t_r.find("<tool_response>", pos_r)
                        if i_r < 0:
                            break
                        j_r = t_r.find("</tool_response>", i_r + 15)
                        if j_r < 0:
                            break
                        trs.append(t_r[i_r + 15:j_r])
                        pos_r = j_r + 16
                    look += 1
                paired = trs if len(trs) == len(tcs) else [None] * len(tcs)
                prior_blob = "\n".join(prior_resps[-20:])
                for (nm, args), resp in zip(tcs, paired):
                    total_calls += 1
                    calls_by_tool[nm].append((args, resp, prior_blob))
                for r in trs:
                    if r:
                        prior_resps.append(r[:16384])
            elif "<tool_response>" in t_cur:
                pos_r = 0
                while True:
                    i_r = t_cur.find("<tool_response>", pos_r)
                    if i_r < 0:
                        break
                    j_r = t_cur.find("</tool_response>", i_r + 15)
                    if j_r < 0:
                        break
                    r_txt = t_cur[i_r + 15:j_r]
                    if r_txt:
                        prior_resps.append(r_txt[:16384])
                    pos_r = j_r + 16

    # Expand dispatched multi-op tools (e.g. a single tool whose enum discriminator selects distinct arg schemas)
    atomic_calls: dict = {}
    for nm, clist in calls_by_tool.items():
        if len(clist) < 3:
            continue
        key_vals: dict = collections.defaultdict(list)
        for args, _, _ in clist:
            for k, v in args.items():
                key_vals[k].append(v)
        disc_key = None
        for k, vs in key_vals.items():
            if len(vs) < 0.85 * len(clist):
                continue
            str_ok = [v for v in vs if isinstance(v, str) and _RE_IDENT_DISC.match(v)]
            if len(str_ok) < 0.95 * len(vs):
                continue
            uniq = set(str_ok)
            if 2 <= len(uniq) <= 12:
                sigs_by_val: dict = {}
                for args, _, _ in clist:
                    dv = args.get(k)
                    if isinstance(dv, str):
                        rem = tuple(sorted(ak for ak in args.keys() if ak != k))
                        sigs_by_val.setdefault(dv, collections.Counter())[rem] += 1
                dom_sigs = {ctr.most_common(1)[0][0] for ctr in sigs_by_val.values() if ctr}
                if len(dom_sigs) >= 2:
                    disc_key = k
                    break
        if disc_key is not None:
            by_dv: dict = collections.defaultdict(list)
            for args, resp, pb in clist:
                dv = args.get(disc_key)
                if isinstance(dv, str):
                    by_dv[dv].append((args, resp, pb))
            for dv, dlist in by_dv.items():
                if len(dlist) >= 2:
                    atomic_calls[(nm, disc_key, dv)] = dlist
        else:
            atomic_calls[(nm, None, None)] = clist

    role_ops: dict = {}
    for op_id, clist in atomic_calls.items():
        nm, disc_key, disc_val = op_id
        n = len(clist)
        kstats: dict = collections.defaultdict(lambda: {
            "n": 0, "path": 0, "glob": 0, "range_pair": 0, "int": 0, "int_vals": [],
            "bool": 0, "str": 0, "lens": [], "multi": 0, "shell": 0,
            "ln0_elig": 0, "ln0_hit": 0,
        })
        key_order_ctr: collections.Counter = collections.Counter()
        num_resps = []
        resp_hdr_cands: collections.Counter = collections.Counter()
        resp_xml_cands: collections.Counter = collections.Counter()
        resp_suffix_cands: collections.Counter = collections.Counter()
        paren_footer_n = 0
        resp_total = 0

        for args, resp, _prior_blob in clist:
            key_order_ctr[tuple(args.keys())] += 1
            parsed_r = _parse_numbered_resp(resp) if resp else None
            if resp is not None:
                resp_total += 1
                if parsed_r:
                    num_resps.append(parsed_r)
                    body_check = resp
                    m_xc = _RE_XML_CLOSE.search(resp)
                    if m_xc and parsed_r["pre_lines"]:
                        tag = m_xc.group(1)
                        if any(f"<{tag}>" in pl for pl in parsed_r["pre_lines"]):
                            resp_xml_cands[tag] += 1
                            i0_x = resp.find(f"<{tag}>")
                            i1_x = resp.rfind(f"</{tag}>")
                            if i0_x >= 0 and i1_x > i0_x:
                                body_check = resp[i0_x + len(tag) + 2:i1_x]
                    bc_s = body_check.rstrip()
                    if bc_s:
                        last_ln = bc_s.rsplit("\n", 1)[-1].strip()
                        if _RE_PAREN_FOOTER.match(last_ln) and not _RE_NUM_LINE.match(last_ln):
                            paren_footer_n += 1
                rs = resp.rstrip()
                if rs.endswith(")"):
                    lp = rs.rfind(" (")
                    if lp > 0 and 15 <= len(rs) - lp <= 120:
                        resp_suffix_cands[rs[lp:]] += 1

            call_paths = [v for k, v in args.items() if k != disc_key and _is_path_val(v)]
            if parsed_r and call_paths and parsed_r["pre_lines"]:
                p0 = call_paths[0]
                pre_txt = "\n".join(parsed_r["pre_lines"]) + "\n"
                idx_p = pre_txt.find(p0)
                if idx_p >= 0 and "<" not in pre_txt[:idx_p]:
                    resp_hdr_cands[(pre_txt[:idx_p], pre_txt[idx_p + len(p0):])] += 1

            for k, v in args.items():
                if k == disc_key:
                    continue
                st = kstats[k]
                st["n"] += 1
                if isinstance(v, bool):
                    st["bool"] += 1
                elif isinstance(v, int):
                    st["int"] += 1
                    st["int_vals"].append(v)
                    if parsed_r:
                        st["ln0_elig"] += 1
                        if v == parsed_r["first_ln"]:
                            st["ln0_hit"] += 1
                elif _is_range_pair(v):
                    st["range_pair"] += 1
                elif isinstance(v, str):
                    st["str"] += 1
                    st["lens"].append(len(v))
                    if "\n" in v:
                        st["multi"] += 1
                    if _is_glob_val(v):
                        st["glob"] += 1
                    if _is_path_val(v):
                        st["path"] += 1
                    elif _is_shell_cmd(v):
                        st["shell"] += 1

        keys_info = {}
        for k, st in kstats.items():
            kn = max(1, st["n"])
            keys_info[k] = {
                "pres": st["n"] / n,
                "path_r": st["path"] / kn,
                "glob_r": st["glob"] / kn,
                "range_r": st["range_pair"] / kn,
                "int_r": st["int"] / kn,
                "int_med": float(statistics.median(st["int_vals"])) if st["int_vals"] else 0.0,
                "bool_r": st["bool"] / kn,
                "str_r": st["str"] / kn,
                "med_len": float(statistics.median(st["lens"])) if st["lens"] else 0.0,
                "multi_r": st["multi"] / kn,
                "shell_r": st["shell"] / kn,
                "ln0_r": st["ln0_hit"] / max(1, st["ln0_elig"]),
            }

        path_ks = [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["path_r"] >= 0.70]
        range_ks = [k for k, ki in keys_info.items() if ki["range_r"] >= 0.70]
        int_ks = [k for k, ki in keys_info.items() if ki["int_r"] >= 0.70]
        code_ks = [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["str_r"] >= 0.80 and ki["path_r"] < 0.30]
        shell_ks = sorted(
            [k for k, ki in keys_info.items() if ki["pres"] >= 0.70 and ki["shell_r"] >= 0.55 and ki["path_r"] < 0.30],
            key=lambda k: -keys_info[k]["shell_r"],
        )

        num_resp_rate = len(num_resps) / max(1, resp_total)
        role = None
        role_meta = {}

        if len(path_ks) == 1 and len(code_ks) == 2:
            k1, k2 = code_ks[0], code_ks[1]
            e1 = h1 = e2 = h2 = 0
            for args, _, pb in clist:
                v1, v2 = args.get(k1), args.get(k2)
                if isinstance(v1, str) and isinstance(v2, str) and pb:
                    ae, ah, be, bh = _diff_lines_hit_prior(v1, v2, pb)
                    e1 += ae; h1 += ah; e2 += be; h2 += bh
            r1 = h1 / max(1, e1)
            r2 = h2 / max(1, e2)
            if abs(r1 - r2) >= 0.15 and max(r1, r2) >= 0.30:
                role = "file_edit"
                old_k, new_k = (k1, k2) if r1 > r2 else (k2, k1)
                role_meta = {"path_k": path_ks[0], "old_k": old_k, "new_k": new_k}
        elif len(path_ks) == 1 and len(code_ks) == 0:
            if range_ks or int_ks or num_resp_rate >= 0.30:
                role = "file_view"
                off_k, lim_k = None, None
                if len(int_ks) >= 2:
                    ranked = sorted(int_ks, key=lambda k: (-keys_info[k]["ln0_r"], -keys_info[k]["int_med"]))
                    off_k, lim_k = ranked[0], ranked[1]
                elif len(int_ks) == 1:
                    if keys_info[int_ks[0]]["ln0_r"] >= 0.40:
                        off_k = int_ks[0]
                    else:
                        lim_k = int_ks[0]
                role_meta = {
                    "path_k": path_ks[0],
                    "range_k": range_ks[0] if range_ks else None,
                    "offset_k": off_k,
                    "limit_k": lim_k,
                }
        elif len(path_ks) == 1 and len(code_ks) == 1:
            ck = code_ks[0]
            if keys_info[ck]["multi_r"] >= 0.30 or keys_info[ck]["med_len"] >= 40:
                role = "file_create"
                role_meta = {"path_k": path_ks[0], "text_k": ck}
        elif disc_key is None and len(shell_ks) >= 1 and len(path_ks) == 0:
            if len(shell_ks) == 1 or (keys_info[shell_ks[0]]["shell_r"] - keys_info[shell_ks[1]]["shell_r"] >= 0.25):
                ck = shell_ks[0]
                wd_ks = [k for k, ki in keys_info.items() if k != ck and ki["path_r"] >= 0.70]
                role = "shell_exec"
                role_meta = {
                    "cmd_k": ck,
                    "timeout_k": int_ks[0] if int_ks else None,
                    "timeout_med": keys_info[int_ks[0]]["int_med"] if int_ks else 0.0,
                    "workdir_k": wd_ks[0] if wd_ks else None,
                }

        # Auxiliary shell-lowerable roles (file_glob, file_search) inferred strictly from value shapes
        if not role and disc_key is None:
            glob_ks = [
                k for k, ki in keys_info.items()
                if ki["pres"] >= 0.70 and ki["str_r"] >= 0.85 and ki["glob_r"] >= 0.60 and ki["multi_r"] < 0.05
            ]
            if len(glob_ks) == 1:
                gk = glob_ks[0]
                opt_pks = [k for k, ki in keys_info.items() if k != gk and ki["path_r"] >= 0.70]
                other_req = [k for k, ki in keys_info.items() if k != gk and k not in opt_pks and ki["pres"] >= 0.70]
                if not other_req:
                    role = "file_glob"
                    role_meta = {"pat_k": gk, "path_k": opt_pks[0] if opt_pks else None}
            if not role:
                pat_ks = [
                    k for k, ki in keys_info.items()
                    if ki["pres"] >= 0.80 and ki["str_r"] >= 0.85 and ki["path_r"] < 0.30
                    and ki["multi_r"] < 0.10 and 1.0 <= ki["med_len"] <= 120.0
                ]
                opt_pks = [
                    k for k, ki in keys_info.items()
                    if k not in pat_ks and ki["path_r"] >= 0.70 and ki["pres"] >= 0.20
                ]
                if len(pat_ks) == 1 and len(opt_pks) >= 1:
                    pk = pat_ks[0]
                    opt_inc = [
                        k for k, ki in keys_info.items()
                        if k != pk and k not in opt_pks and ki["glob_r"] >= 0.50
                    ]
                    other_req = [
                        k for k, ki in keys_info.items()
                        if k != pk and k not in opt_pks and k not in opt_inc and ki["pres"] >= 0.70
                    ]
                    if not other_req:
                        role = "file_search"
                        role_meta = {
                            "pat_k": pk,
                            "path_k": opt_pks[0],
                            "inc_k": opt_inc[0] if opt_inc else None,
                        }

        if not role:
            continue

        # Learn modal key order covering all role keys (plus discriminator if present)
        # Prefer the most frequent key tuple that contains the richest set of keys
        all_role_keys = [k for k in (disc_key, *role_meta.values()) if isinstance(k, str) and k in kstats or k == disc_key]
        best_order = list(key_order_ctr.most_common(1)[0][0]) if key_order_ctr else list(all_role_keys)
        for tup, _cnt in key_order_ctr.most_common(8):
            if all(rk_i in tup for rk_i in all_role_keys):
                best_order = list(tup)
                break
        for rk_i in all_role_keys:
            if rk_i not in best_order:
                best_order.append(rk_i)

        hdr_tpl = None
        if resp_hdr_cands:
            ht, hc = resp_hdr_cands.most_common(1)[0]
            if hc >= 0.50 * max(1, len(num_resps)):
                hdr_tpl = [ht[0], ht[1]]
        gutter_sep = collections.Counter(r["sep"] for r in num_resps).most_common(1)[0][0] if num_resps else None
        gutter_w = int(statistics.median(r["pad_w"] for r in num_resps)) if num_resps else 0
        xml_tag = None
        if resp_xml_cands:
            xt, xc = resp_xml_cands.most_common(1)[0]
            if xc >= 0.50 * max(1, len(num_resps)):
                xml_tag = xt
        strip_suf = None
        if resp_suffix_cands:
            sf, sc = resp_suffix_cands.most_common(1)[0]
            if sc >= 0.40 * max(1, resp_total):
                strip_suf = sf
        strip_paren_footer = bool(num_resps and paren_footer_n >= 0.30 * len(num_resps))

        prof = {
            "op_id": [nm, disc_key, disc_val],
            "n_calls": int(n),
            "role": role,
            "role_meta": role_meta,
            "key_order": best_order,
            "hdr_tpl": hdr_tpl,
            "gutter_sep": gutter_sep,
            "gutter_w": int(gutter_w),
            "xml_tag": xml_tag,
            "strip_suf": strip_suf,
            "strip_paren_footer": strip_paren_footer,
        }
        if role not in role_ops or n > role_ops[role]["n_calls"]:
            role_ops[role] = prof

    tc_wrap = list(tc_wrap_ctr.most_common(1)[0][0]) if tc_wrap_ctr else ["\n", "\n"]
    json_seps = list(json_sep_ctr.most_common(1)[0][0]) if json_sep_ctr else [", ", ": "]
    return {
        "total_calls": int(total_calls),
        "role_ops": role_ops,
        "tc_wrap": tc_wrap,
        "json_seps": json_seps,
    }


def _reformat_file_view_resp(resp: str, path_val: str, rule: dict) -> str:
    """Reformat a numbered file-view `<tool_response>` into target header + gutter format."""
    if not resp:
        return resp
    xml_tag = rule.get("src_xml_tag")
    body = resp
    is_numbered_body = True
    if xml_tag:
        o_tag = f"<{xml_tag}>"
        c_tag = f"</{xml_tag}>"
        i0 = resp.find(o_tag)
        if i0 < 0:
            # Generic fallback for alternate XML envelope (e.g. directory listing) when primary XML tag is absent
            m_alt = _RE_XML_CLOSE.search(resp)
            if m_alt:
                alt_tag = m_alt.group(1)
                a0 = resp.find(f"<{alt_tag}>")
                a1 = resp.rfind(f"</{alt_tag}>")
                if a0 >= 0 and a1 > a0:
                    body = resp[a0 + len(alt_tag) + 2:a1]
                    is_numbered_body = False
                else:
                    return resp
            else:
                return resp
        else:
            i1 = resp.rfind(c_tag)
            if i1 <= i0:
                return resp
            body = resp[i0 + len(o_tag):i1]
    elif rule.get("tgt_hdr_tpl") is not None or rule.get("src_gutter_rx") is not None:
        pr = _parse_numbered_resp(resp)
        if pr is None:
            return resp
        lines = resp.splitlines()
        body = "\n".join(lines[pr["first_idx"]:])

    g_rx = rule.get("_src_gutter_rx")
    tgt_sep = rule.get("tgt_gutter_sep")
    tgt_w = int(rule.get("tgt_gutter_w", 0))
    if g_rx is not None and tgt_sep is not None:
        if tgt_w > 0:
            def _sub_ln(m, _w=tgt_w, _s=tgt_sep):
                return f"{int(m.group(2)):>{_w}d}{_s}{m.group(3)}"
        else:
            def _sub_ln(m, _s=tgt_sep):
                return f"{m.group(2)}{_s}{m.group(3)}"
        body = g_rx.sub(_sub_ln, body)

    # Strip trailing structural parenthetical footer inside numbered views (e.g. EOF notice)
    if rule.get("src_strip_paren_footer"):
        bs = body.rstrip()
        if bs:
            nl_i = bs.rfind("\n")
            last_ln = (bs[nl_i + 1:] if nl_i >= 0 else bs).strip()
            if _RE_PAREN_FOOTER.match(last_ln) and not _RE_NUM_LINE.match(last_ln):
                body = (bs[:nl_i].rstrip("\n") + "\n") if nl_i >= 0 else ""

    # Trim single leading/trailing newline inside XML content wrapper so header joins cleanly
    if body.startswith("\n"):
        body = body[1:]
    hdr = rule.get("tgt_hdr_tpl")
    if is_numbered_body and hdr and path_val:
        return f"{hdr[0]}{path_val}{hdr[1]}{body}"
    return body


def _transduce_role_turns(body: str, turn_end: str, rt_role: dict) -> str:
    """Turn-paired C-speed zero-hardcoding `<tool_call>` + `<tool_response>` functional transduction."""
    if "<tool_call>" not in body:
        return body
    turns = body.split(turn_end) if turn_end else [body]
    by_name = rt_role["_by_name"]
    by_disc = rt_role["_by_disc"]
    pre_ws, post_ws = rt_role["tc_wrap"][0], rt_role["tc_wrap"][1]
    j_seps = (rt_role["json_seps"][0], rt_role["json_seps"][1])
    any_strip_sufs = rt_role["_strip_sufs"]
    n_turns = len(turns)
    pending_queue: collections.deque = collections.deque()

    for ti in range(n_turns):
        t_cur = turns[ti]
        # 1. Rewrite paired `<tool_response>` blocks across either 1 multi-response turn OR K consecutive tool turns
        if "<tool_response>" in t_cur:
            out_r = []
            pos_r = 0
            changed_r = False
            n_tr_len = len(t_cur)
            while pos_r < n_tr_len:
                i_r = t_cur.find("<tool_response>", pos_r)
                if i_r < 0:
                    break
                s_r = i_r + 15
                j_r = t_cur.find("</tool_response>", s_r)
                if j_r < 0:
                    break
                inner = t_cur[s_r:j_r]
                new_inner = inner
                if pending_queue:
                    rule_r, path_r = pending_queue.popleft()
                    if rule_r is not None:
                        if rule_r["role"] == "file_view" and rule_r.get("_do_view_resp"):
                            new_inner = _reformat_file_view_resp(new_inner, path_r, rule_r)
                        ssuf = rule_r.get("src_strip_suf")
                        if ssuf and new_inner.rstrip().endswith(ssuf):
                            rs = new_inner.rstrip()
                            new_inner = rs[:-len(ssuf)] + new_inner[len(rs):]
                elif any_strip_sufs:
                    rs = new_inner.rstrip()
                    for ssuf in any_strip_sufs:
                        if rs.endswith(ssuf):
                            new_inner = rs[:-len(ssuf)] + new_inner[len(rs):]
                            break
                if new_inner is not inner:
                    out_r.append(t_cur[pos_r:s_r])
                    out_r.append(new_inner)
                    pos_r = j_r
                    changed_r = True
                else:
                    pos_r = j_r + 16
            if changed_r:
                out_r.append(t_cur[pos_r:])
                t_cur = "".join(out_r)
                turns[ti] = t_cur
            continue

        # Any non-tool-response turn resets the pending FIFO response queue
        if pending_queue:
            pending_queue.clear()

        # 2. Rewrite `<tool_call>` JSON spans in assistant turns (skipping inside `<think>...</think>`)
        if "<tool_call>" not in t_cur:
            continue
        think_end = t_cur.rfind("</think>")
        search_from = think_end + 8 if think_end >= 0 else 0
        if t_cur.find("<tool_call>", search_from) < 0:
            continue

        out_c = []
        pos_c = 0
        scan_c = search_from
        n_c = len(t_cur)
        call_pairs = []
        changed_c = False
        while scan_c < n_c:
            i_c = t_cur.find("<tool_call>", scan_c)
            if i_c < 0:
                break
            j_c = t_cur.find("</tool_call>", i_c + 11)
            if j_c < 0:
                break
            scan_c = j_c + 12
            inner_c = t_cur[i_c + 11:j_c]
            b0 = inner_c.find("{")
            b1 = inner_c.rfind("}")
            if b0 < 0 or b1 <= b0:
                call_pairs.append((None, ""))
                continue
            try:
                obj = json.loads(inner_c[b0:b1 + 1])
            except Exception:
                call_pairs.append((None, ""))
                continue
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str) or not isinstance(obj.get("arguments"), dict):
                call_pairs.append((None, ""))
                continue
            nm = obj["name"]
            args = obj["arguments"]
            rule = None
            if nm in by_disc:
                dk, dv_map = by_disc[nm]
                dv = args.get(dk)
                if isinstance(dv, str):
                    rule = dv_map.get(dv)
            if rule is None:
                rule = by_name.get(nm)
            if rule is None:
                call_pairs.append((None, ""))
                continue

            role = rule["role"]
            sm = rule["src_meta"]
            tm = rule["tgt_meta"]
            new_args = {}
            path_val = ""
            if rule.get("tgt_disc_key") and rule.get("tgt_disc_val") is not None:
                new_args[rule["tgt_disc_key"]] = rule["tgt_disc_val"]

            ok_map = True
            if role == "shell_exec":
                cmd_v = args.get(sm["cmd_k"])
                if not isinstance(cmd_v, str):
                    ok_map = False
                else:
                    if sm.get("workdir_k") and isinstance(args.get(sm["workdir_k"]), str):
                        wd_v = args[sm["workdir_k"]].strip()
                        if wd_v:
                            if tm.get("workdir_k"):
                                new_args[tm["workdir_k"]] = wd_v
                            else:
                                cmd_v = f"cd {shlex.quote(wd_v)} && {cmd_v}"
                    new_args[tm["cmd_k"]] = cmd_v
                    if tm.get("timeout_k") and sm.get("timeout_k") and sm["timeout_k"] in args:
                        tv = args[sm["timeout_k"]]
                        if isinstance(tv, (int, float)) and not isinstance(tv, bool):
                            scale = float(rule.get("timeout_scale", 1.0))
                            new_args[tm["timeout_k"]] = max(1, int(round(tv * scale)))
            elif role == "file_search":
                pat_v = args.get(sm["pat_k"])
                if not isinstance(pat_v, str) or not pat_v:
                    ok_map = False
                else:
                    pv = args.get(sm["path_k"]) if sm.get("path_k") else None
                    inc_v = args.get(sm["inc_k"]) if sm.get("inc_k") else None
                    parts = ["grep", "-rn"]
                    if isinstance(inc_v, str) and inc_v.strip():
                        parts.append(f"--include={shlex.quote(inc_v.strip())}")
                    parts.append("--")
                    parts.append(shlex.quote(pat_v))
                    parts.append(shlex.quote(pv.strip() if (isinstance(pv, str) and pv.strip()) else "."))
                    new_args[tm["cmd_k"]] = " ".join(parts)
            elif role == "file_glob":
                pat_v = args.get(sm["pat_k"])
                if not isinstance(pat_v, str) or not pat_v:
                    ok_map = False
                else:
                    pv = args.get(sm["path_k"]) if sm.get("path_k") else None
                    root_arg = shlex.quote(pv.strip() if (isinstance(pv, str) and pv.strip()) else ".")
                    flag = "-path" if "/" in pat_v else "-name"
                    p_arg = pat_v if (flag == "-name" or pat_v.startswith("*")) else f"*{pat_v}"
                    new_args[tm["cmd_k"]] = f"find {root_arg} {flag} {shlex.quote(p_arg)}"
            elif role == "file_view":
                pv = args.get(sm["path_k"])
                if not isinstance(pv, str):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    if tm.get("range_k"):
                        if sm.get("range_k") and _is_range_pair(args.get(sm["range_k"])):
                            new_args[tm["range_k"]] = args[sm["range_k"]]
                        else:
                            off_v = args.get(sm["offset_k"]) if sm.get("offset_k") else None
                            lim_v = args.get(sm["limit_k"]) if sm.get("limit_k") else None
                            has_off = isinstance(off_v, int) and not isinstance(off_v, bool) and off_v >= 1
                            has_lim = isinstance(lim_v, int) and not isinstance(lim_v, bool) and lim_v >= 1
                            if has_off and has_lim:
                                new_args[tm["range_k"]] = [off_v, off_v + lim_v - 1]
                            elif has_off and off_v > 1:
                                new_args[tm["range_k"]] = [off_v, -1]
                            elif has_lim:
                                new_args[tm["range_k"]] = [1, lim_v]
                    elif sm.get("range_k") and _is_range_pair(args.get(sm["range_k"])):
                        r0, r1 = args[sm["range_k"]]
                        if tm.get("offset_k"):
                            new_args[tm["offset_k"]] = r0
                        if tm.get("limit_k") and r1 >= r0:
                            new_args[tm["limit_k"]] = r1 - r0 + 1
            elif role == "file_edit":
                pv = args.get(sm["path_k"])
                ov = args.get(sm["old_k"])
                nv = args.get(sm["new_k"])
                if not (isinstance(pv, str) and isinstance(ov, str) and isinstance(nv, str)):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    new_args[tm["old_k"]] = ov
                    new_args[tm["new_k"]] = nv
            elif role == "file_create":
                pv = args.get(sm["path_k"])
                tv = args.get(sm["text_k"])
                if not (isinstance(pv, str) and isinstance(tv, str)):
                    ok_map = False
                else:
                    path_val = pv
                    new_args[tm["path_k"]] = pv
                    new_args[tm["text_k"]] = tv
            else:
                ok_map = False

            if not ok_map:
                call_pairs.append((None, ""))
                continue

            # Reorder arguments to match target's learned modal JSON key order
            ord_args = {}
            for k_ord in rule["tgt_key_order"]:
                if k_ord in new_args:
                    ord_args[k_ord] = new_args[k_ord]
            for k_rem, v_rem in new_args.items():
                if k_rem not in ord_args:
                    ord_args[k_rem] = v_rem

            new_js = json.dumps(
                {"name": rule["tgt_name"], "arguments": ord_args},
                ensure_ascii=False,
                separators=j_seps,
            )
            out_c.append(t_cur[pos_c:i_c])
            out_c.append(f"<tool_call>{pre_ws}{new_js}{post_ws}</tool_call>")
            pos_c = j_c + 12
            changed_c = True
            call_pairs.append((rule, path_val))

        if changed_c:
            out_c.append(t_cur[pos_c:])
            turns[ti] = "".join(out_c)
        if call_pairs:
            pending_queue = collections.deque(call_pairs)

    return turn_end.join(turns) if turn_end else turns[0]


def _unwrap_json_tool_responses(body: str, key: str, pair_keys: Optional[tuple] = None) -> str:
    """Zero-hardcoding C-speed unwrapper for JSON-dict `<tool_response>{...}</tool_response>` payloads.

    Supports both primary single-key unwrapping (`obj[key]`) and runtime-discovered truncated
    head/tail pair unwrapping (`obj[kh] + "\\n...\\n" + obj[kt]`) with zero hardcoded key names.
    """
    if (not key and not pair_keys) or "<tool_response>" not in body:
        return body
    out = []
    pos = 0
    n = len(body)
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    kh, kt = (pair_keys[0], pair_keys[1]) if (pair_keys and len(pair_keys) == 2) else (None, None)
    while pos < n:
        i = body.find(open_tag, pos)
        if i < 0:
            out.append(body[pos:])
            break
        out.append(body[pos:i + 15])
        s = i + 15
        j = body.find(close_tag, s)
        if j < 0:
            out.append(body[s:])
            break
        inner = body[s:j]
        inner_s = inner.strip()
        if inner_s.startswith("{") and inner_s.endswith("}"):
            try:
                obj = json.loads(inner_s)
                if isinstance(obj, dict):
                    val = obj.get(key) if key else None
                    if isinstance(val, str):
                        inner = val
                    elif kh and kt:
                        vh, vt = obj.get(kh), obj.get(kt)
                        if isinstance(vh, str) and isinstance(vt, str):
                            inner = vh + "\n...\n" + vt
            except Exception:
                pass
        out.append(inner)
        out.append(close_tag)
        pos = j + 16
    return "".join(out)


def _analyze_schema_sample(docs_txt_rk: list, turn_end_tok: Optional[str] = None) -> dict:
    """Purely structural, zero-hardcoding profile of chat framing, tool signatures, responses, and path roots."""
    n_docs = len(docs_txt_rk)
    if turn_end_tok is None and n_docs > 0:
        for cand in ("<|eot_id|>", "<|im_end|>"):
            if sum(1 for t, _ in docs_txt_rk if cand in t[:65536]) >= 0.85 * n_docs:
                turn_end_tok = cand
                break

    sys_ctr: collections.Counter = collections.Counter()
    tools: dict = collections.defaultdict(collections.Counter)
    term_ctr: collections.Counter = collections.Counter()
    final_sentinel_ctr: collections.Counter = collections.Counter()
    nonfinal_sentinel_ctr: collections.Counter = collections.Counter()
    ends_term = 0
    term_multi_docs = 0
    n_tc_docs = 0
    resp_tot = 0
    resp_lbl_ctr: collections.Counter = collections.Counter()
    resp_json_sampled = 0
    resp_json_n = 0
    resp_json_str_keys: collections.Counter = collections.Counter()
    resp_json_str_chars: collections.Counter = collections.Counter()
    resp_json_pair_ctr: collections.Counter = collections.Counter()
    path_samples = []

    for txt, rk in docs_txt_rk:
        body = txt
        if turn_end_tok:
            p = txt.find(turn_end_tok)
            if p >= 0:
                sys_ctr[txt[:p + len(turn_end_tok)]] += 1
                body = txt[p + len(turn_end_tok):]
        # Skip initial user prompt turn and <think>...</think> deliberation before counting executed tool calls
        tc_body = body
        if turn_end_tok:
            u_end = body.find(turn_end_tok)
            if u_end >= 0 and (u_end + len(turn_end_tok) < len(body)):
                tc_body = body[u_end + len(turn_end_tok):]
        if "<think>" in tc_body:
            tc_body = re.sub(r"<think>.*?</think>", "", tc_body, flags=re.DOTALL)
        parsed_tcs = []
        for raw_tc in _RE_TC_FULL.findall(tc_body):
            try:
                obj = json.loads(raw_tc)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            nm = obj.get("name")
            args = obj.get("arguments")
            if isinstance(nm, str) and nm and isinstance(args, dict):
                ks = tuple(sorted(str(k) for k in args.keys()))
                tools[nm][ks] += 1
                parsed_tcs.append((nm, args))
                for v in args.values():
                    if isinstance(v, str) and "/" in v and len(v) > 2:
                        if v.startswith("/"):
                            path_samples.append((rk, v))
                        else:
                            for pm in _RE_ABS_PATH.finditer(v[:1024]):
                                pcand = pm.group(1)
                                if len(pcand) > 2:
                                    path_samples.append((rk, pcand))
        if parsed_tcs:
            n_tc_docs += 1
            last_nm, last_args = parsed_tcs[-1]
            term_ctr[last_nm] += 1
            if sum(1 for nm_i, _ in parsed_tcs if nm_i == last_nm) >= 2:
                term_multi_docs += 1
            if turn_end_tok and body.rstrip().endswith("</tool_call>" + turn_end_tok):
                ends_term += 1
            fin_toks = set()
            for v in last_args.values():
                if isinstance(v, str):
                    fin_toks.update(_RE_UPPER_SENTINEL.findall(v))
            for tok in fin_toks:
                final_sentinel_ctr[tok] += 1
            nonfin_toks = set()
            for _, nf_args in parsed_tcs[:-1]:
                for v in nf_args.values():
                    if isinstance(v, str):
                        nonfin_toks.update(_RE_UPPER_SENTINEL.findall(v))
            for tok in nonfin_toks:
                nonfinal_sentinel_ctr[tok] += 1

        resp_tot += body.count("<tool_response>")
        for m in _RE_RESP_LBL.finditer(body):
            resp_lbl_ctr[m.group(1)] += 1

        r_pos = 0
        r_seen_doc = 0
        while r_seen_doc < 24:
            ri = body.find("<tool_response>", r_pos)
            if ri < 0:
                break
            rs = ri + 15
            rj = body.find("</tool_response>", rs)
            if rj < 0:
                break
            r_seen_doc += 1
            resp_json_sampled += 1
            inner_s = body[rs:rj].strip()
            if inner_s.startswith("{") and inner_s.endswith("}"):
                try:
                    robj = json.loads(inner_s)
                    if isinstance(robj, dict):
                        resp_json_n += 1
                        str_ks_ord = []
                        for rk_j, rv_j in robj.items():
                            if isinstance(rv_j, str):
                                sk = str(rk_j)
                                resp_json_str_keys[sk] += 1
                                resp_json_str_chars[sk] += len(rv_j)
                                str_ks_ord.append((sk, len(rv_j)))
                        if len(str_ks_ord) >= 2:
                            # Record ordered pair of the two largest string fields (captures head/tail split payloads)
                            top2 = sorted(range(len(str_ks_ord)), key=lambda idx: -str_ks_ord[idx][1])[:2]
                            top2.sort()
                            resp_json_pair_ctr[(str_ks_ord[top2[0]][0], str_ks_ord[top2[1]][0])] += 1
                except Exception:
                    pass
            r_pos = rj + 16

    top_sys, top_sys_n = sys_ctr.most_common(1)[0] if sys_ctr else (None, 0)
    sys_turn = top_sys if (n_docs >= 8 and top_sys_n >= 0.85 * n_docs) else None
    # Also detect dynamic-prefix system turns (e.g. git status/commits embedded per repo) via shared header prefix
    sys_hdr_ctr: collections.Counter = collections.Counter()
    for st_k, st_c in sys_ctr.items():
        if len(st_k) >= 32:
            sys_hdr_ctr[st_k[:32]] += st_c
    top_shdr, top_shdr_n = sys_hdr_ctr.most_common(1)[0] if sys_hdr_ctr else (None, 0)
    sys_hdr_prefix = top_shdr if (n_docs >= 8 and top_shdr_n >= 0.85 * n_docs) else None
    valid_tools = {k: dict(v) for k, v in tools.items() if sum(v.values()) >= 3}
    top_term, top_term_n = term_ctr.most_common(1)[0] if term_ctr else (None, 0)
    top_term_tot_calls = sum(tools[top_term].values()) if top_term else 0
    # Dedicated terminal tool requires >=2 distinct tools, ends >=80% of sessions, and <=3.0 calls/doc (handles 2-phase review harnesses)
    term_tool = (
        top_term
        if (
            len(valid_tools) >= 2
            and n_tc_docs >= 8
            and top_term_n >= 0.80 * n_tc_docs
            and top_term_tot_calls > 0
            and top_term_tot_calls <= 3.0 * n_tc_docs
        )
        else None
    )

    return {
        "turn_end": turn_end_tok,
        "sys_turn": sys_turn,
        "sys_hdr_prefix": sys_hdr_prefix,
        "tools": valid_tools,
        "n_tc_docs": int(n_tc_docs),
        "term_tool": term_tool,
        "ends_on_term": bool(n_tc_docs >= 8 and ends_term >= 0.85 * n_tc_docs),
        "term_multi_docs": int(term_multi_docs),
        "final_sentinel_ctr": dict(final_sentinel_ctr),
        "nonfinal_sentinel_ctr": dict(nonfinal_sentinel_ctr),
        "resp_tot": int(resp_tot),
        "resp_lbl_ctr": dict(resp_lbl_ctr),
        "resp_json_sampled": int(resp_json_sampled),
        "resp_json_n": int(resp_json_n),
        "resp_json_str_keys": dict(resp_json_str_keys),
        "resp_json_str_chars": dict(resp_json_str_chars),
        "resp_json_pair_ctr": dict(resp_json_pair_ctr),
        "path_samples": path_samples,
    }


def build_target_schema_profile(docs_txt_rk: list) -> dict:
    """Learn target dataset's structural schema directly from `/data/train` at runtime (zero hardcoding)."""
    prof = _analyze_schema_sample(docs_txt_rk, turn_end_tok=None)
    fmt_ctr: collections.Counter = collections.Counter()
    shape_ctr: collections.Counter = collections.Counter()
    n_rk_paths = 0
    n_non_sys_paths = 0
    for rk, val in prof["path_samples"]:
        sp = val.split("/")
        if len(sp) >= 3 and sp[1] and sp[1] not in _SYS_IGNORE_DIRS:
            n_non_sys_paths += 1
            if rk and "_" in rk:
                org, repo = rk.split("_", 1)
                n_rk_paths += 1
                pref = f"{org}__{repo}"
                if sp[2].lower().startswith(pref.lower()):
                    fmt_ctr[(sp[1], sp[2][len(pref):])] += 1
            # Metadata-free shape fallback: detect `/<root>/<org>__<repo>[__<ver>]/...` even if repo_key metadata is pending
            m_ver = _RE_VER_SUFFIX.search(sp[2])
            suf = m_ver.group(0) if m_ver else ""
            stem = sp[2][:m_ver.start()] if m_ver else sp[2]
            if "__" in stem:
                shape_ctr[(sp[1], suf)] += 1
    top_fmt, top_fmt_n = fmt_ctr.most_common(1)[0] if fmt_ctr else (None, 0)
    if n_rk_paths >= 20 and top_fmt_n >= 0.75 * n_rk_paths:
        root_fmt = top_fmt
    else:
        top_sh, top_sh_n = shape_ctr.most_common(1)[0] if shape_ctr else (None, 0)
        root_fmt = top_sh if (n_non_sys_paths >= 20 and top_sh_n >= 0.75 * n_non_sys_paths) else None
    has_resp_lbl = (sum(prof["resp_lbl_ctr"].values()) >= 0.05 * max(1, prof["resp_tot"]))
    has_json_resp = (prof["resp_json_n"] >= 0.05 * max(1, prof["resp_json_sampled"]))
    uses_think = (sum(1 for t, _ in docs_txt_rk if "<think>" in t) >= 0.80 * max(1, len(docs_txt_rk)))
    # Learn assistant turn header directly from `/data/train` (zero hardcoding):
    # first line after `turn_end` in turns that emit `<tool_call>`.
    asst_hdr_ctr: collections.Counter = collections.Counter()
    te_tok = prof["turn_end"]
    if te_tok:
        for t, _ in docs_txt_rk[:64]:
            for seg in t.split(te_tok)[1:]:
                if "<tool_call>" not in seg:
                    continue
                nl = seg.find("\n")
                if 0 < nl <= 80:
                    asst_hdr_ctr[seg[:nl + 1]] += 1
    asst_hdr = None
    if asst_hdr_ctr:
        top_hdr, top_hdr_n = asst_hdr_ctr.most_common(1)[0]
        if top_hdr_n >= 0.70 * sum(asst_hdr_ctr.values()):
            asst_hdr = top_hdr
    role_prof = _profile_role_ops(docs_txt_rk, turn_end=prof["turn_end"])
    tot_t_calls = sum(sum(v.values()) for v in prof["tools"].values())
    emp_t_calls = sum(int(v.get((), 0)) for v in prof["tools"].values())
    empty_args_rate = (float(emp_t_calls) / float(tot_t_calls)) if tot_t_calls >= 10 else 1.0
    return {
        "turn_end": prof["turn_end"],
        "asst_hdr": asst_hdr,
        "sys_turn": prof["sys_turn"],
        "tools": prof["tools"],
        "empty_args_rate": empty_args_rate,
        "term_tool": prof["term_tool"],
        "ends_on_term": prof["ends_on_term"],
        "term_multi_frac": float(prof["term_multi_docs"]) / float(max(1, prof["n_tc_docs"])),
        "root_fmt": root_fmt,
        "has_resp_lbl": bool(has_resp_lbl),
        "has_json_resp": bool(has_json_resp),
        "uses_think": bool(uses_think),
        "role_ops": role_prof["role_ops"],
        "tc_wrap": role_prof["tc_wrap"],
        "json_seps": role_prof["json_seps"],
    }


def fit_subset_alignment_spec(target_prof: Optional[dict], sub_docs_txt_rk: list) -> Optional[dict]:
    """Test injective structural tool isomorphism between an extra subset and `/data/train`.

    Supports both multi-tool twins and single-tool shell twins (`len(sp["tools"]) >= 1`) whose
    argument-key signature maps uniquely (1-to-1) to a non-terminal target tool, while automatically
    discovering JSON-wrapped `<tool_response>` unwrapping and synthetic session-final sentinel stripping.
    """
    if not target_prof or not target_prof.get("sys_turn") or not target_prof.get("turn_end"):
        return None
    turn_end = target_prof["turn_end"]
    sp = _analyze_schema_sample(sub_docs_txt_rk, turn_end_tok=turn_end)
    tgt_hdr = target_prof["sys_turn"][:32]
    has_compat_sys = bool(sp["sys_turn"] or (sp.get("sys_hdr_prefix") == tgt_hdr))
    if not has_compat_sys or len(sp["tools"]) < 1:
        return None

    t_tools = target_prof["tools"]
    s_tools = sp["tools"]
    tmap = {}
    used_t = set()

    # 1. Exact tool-name + overlapping argument-signature matches
    for u, u_ctr in s_tools.items():
        if u in t_tools:
            u_ks = {k for k in u_ctr.keys() if k}
            t_ks = {k for k in t_tools[u].keys() if k}
            if (not u_ks and () in t_tools[u]) or (u_ks & t_ks) or (u == target_prof["term_tool"]):
                tmap[u] = u
                used_t.add(u)

    # 2. Unique session-final terminal tool bijection
    u_rem = [u for u in s_tools if u not in tmap]
    if sp["term_tool"] in u_rem and target_prof["term_tool"] and (target_prof["term_tool"] not in used_t):
        tmap[sp["term_tool"]] = target_prof["term_tool"]
        used_t.add(target_prof["term_tool"])
        u_rem.remove(sp["term_tool"])

    # 3. Unique non-terminal argument-key signature inclusion bijection
    iso_failed = False
    for u in list(u_rem):
        u_tot = sum(s_tools[u].values())
        u_freq_ks = {k for k, c in s_tools[u].items() if k and c >= 0.10 * u_tot}
        if not u_freq_ks:
            iso_failed = True
            break
        cands = [
            v for v in t_tools
            if (v not in used_t)
            and (v != target_prof["term_tool"])
            and u_freq_ks.issubset({k for k in t_tools[v].keys() if k})
        ]
        if len(cands) != 1:
            iso_failed = True
            break
        tmap[u] = cands[0]
        used_t.add(cands[0])
        u_rem.remove(u)

    # 4. Zero-hardcoding Universal Schema Transduction (UST) fallback when key-signature isomorphism fails
    role_trans = None
    if iso_failed or u_rem:
        t_ops = target_prof.get("role_ops") or {}
        if not t_ops:
            return None
        s_rprof = _profile_role_ops(sub_docs_txt_rk, turn_end=turn_end)
        s_ops = s_rprof.get("role_ops") or {}
        tot_c = int(s_rprof.get("total_calls", 0))
        matched_pairs = [(r, r) for r in sorted(s_ops.keys()) if r in t_ops]
        if "shell_exec" in t_ops:
            for aux_r in ("file_search", "file_glob"):
                if aux_r in s_ops and aux_r not in t_ops:
                    matched_pairs.append((aux_r, "shell_exec"))
        mapped_calls = sum(int(s_ops[sr]["n_calls"]) for sr, _tr in matched_pairs)
        if tot_c < 20 or len(matched_pairs) < 2 or mapped_calls < 0.95 * tot_c:
            return None
        rules = []
        for sr, tr in matched_pairs:
            sp_r = s_ops[sr]
            tp_r = t_ops[tr]
            t_scale = 1.0
            if sr == "shell_exec":
                s_tm = float(sp_r["role_meta"].get("timeout_med", 0.0))
                t_tm = float(tp_r["role_meta"].get("timeout_med", 0.0))
                if s_tm > 0.0 and t_tm > 0.0:
                    ratio = s_tm / t_tm
                    if ratio >= 500.0:
                        t_scale = 0.001
                    elif ratio <= 0.002:
                        t_scale = 1000.0
            s_suf = sp_r.get("strip_suf")
            if s_suf and s_suf == tp_r.get("strip_suf"):
                s_suf = None
            rules.append({
                "role": sr,
                "src_op": sp_r["op_id"],
                "tgt_name": tp_r["op_id"][0],
                "tgt_disc_key": tp_r["op_id"][1],
                "tgt_disc_val": tp_r["op_id"][2],
                "tgt_key_order": tp_r["key_order"],
                "src_meta": sp_r["role_meta"],
                "tgt_meta": tp_r["role_meta"],
                "timeout_scale": t_scale,
                "src_xml_tag": sp_r.get("xml_tag"),
                "src_gutter_sep": sp_r.get("gutter_sep"),
                "tgt_hdr_tpl": tp_r.get("hdr_tpl"),
                "tgt_gutter_sep": tp_r.get("gutter_sep"),
                "tgt_gutter_w": int(tp_r.get("gutter_w", 0)),
                "src_strip_suf": s_suf,
                "src_strip_paren_footer": bool(
                    sp_r.get("strip_paren_footer", False) and not tp_r.get("strip_paren_footer", False)
                ),
            })
        role_trans = {
            "tc_wrap": target_prof.get("tc_wrap") or ["\n", "\n"],
            "json_seps": target_prof.get("json_seps") or [", ", ": "],
            "mapped_share": round(mapped_calls / max(1, tot_c), 4),
            "rules": rules,
        }
        tmap = {}

    path_mode = None
    sub_root_dir = None
    root_fmt = target_prof.get("root_fmt")
    if root_fmt and sp["path_samples"]:
        t_dir, t_suf = root_fmt
        n_p = 0
        n_exact = 0
        n_short = 0
        dir_ctr: collections.Counter = collections.Counter()
        for rk, val in sp["path_samples"]:
            sp_v = val.split("/")
            if len(sp_v) < 2 or not sp_v[1] or sp_v[1] in _SYS_IGNORE_DIRS:
                continue
            n_p += 1
            dir_ctr[sp_v[1]] += 1
            if rk and "_" in rk and len(sp_v) >= 3:
                org, repo = rk.split("_", 1)
                if sp_v[1] == t_dir and sp_v[2] == f"{org}__{repo}{t_suf}":
                    n_exact += 1
                elif sp_v[1] == t_dir and sp_v[2] == repo:
                    n_short += 1
        if n_p >= 10:
            if n_short >= 0.50 * n_p:
                path_mode = "short_repo"
            elif n_exact < 0.70 * n_p:
                top_d, top_dn = dir_ctr.most_common(1)[0]
                if top_d != t_dir and len(top_d) >= 4 and top_dn >= 0.70 * n_p:
                    path_mode = "const_root"
                    sub_root_dir = top_d
                elif n_short > 0:
                    path_mode = "short_repo"
            elif n_short > 0:
                path_mode = "short_repo"

    resp_lbl = None
    if (not target_prof.get("has_resp_lbl")) and sp["resp_lbl_ctr"]:
        lbl, ln_c = max(sp["resp_lbl_ctr"].items(), key=lambda kv: kv[1])
        if ln_c >= 0.50 * max(1, sp["resp_tot"]):
            resp_lbl = lbl

    # Zero-hardcoding JSON `<tool_response>` wrapper key (+ truncated head/tail pair) discovery
    resp_json_key = None
    resp_json_pair_keys = None
    if (
        (not target_prof.get("has_json_resp"))
        and sp["resp_json_sampled"] >= 8
        and sp["resp_json_n"] >= 0.50 * sp["resp_json_sampled"]
    ):
        cand_keys = [
            k for k, cnt in sp["resp_json_str_keys"].items()
            if cnt >= 0.40 * sp["resp_json_n"]
        ]
        if cand_keys:
            resp_json_key = max(cand_keys, key=lambda k: sp["resp_json_str_chars"].get(k, 0))
        pair_cands = [
            (pair, cnt)
            for pair, cnt in (sp.get("resp_json_pair_ctr") or {}).items()
            if cnt >= 2
            and (resp_json_key is None or (pair[0] != resp_json_key and pair[1] != resp_json_key))
        ]
        if pair_cands:
            best_pair = max(
                pair_cands,
                key=lambda kv: (kv[1], sp["resp_json_str_chars"].get(kv[0][0], 0) + sp["resp_json_str_chars"].get(kv[0][1], 0)),
            )[0]
            resp_json_pair_keys = [best_pair[0], best_pair[1]]

    # Zero-hardcoding session-final synthetic sentinel turn discovery (when subset lacks dedicated term_tool)
    term_sentinel_tok = None
    n_tc_docs = sp["n_tc_docs"]
    if target_prof.get("term_tool") and (sp["term_tool"] is None) and n_tc_docs >= 8:
        nf_ctr = sp["nonfinal_sentinel_ctr"]
        cand_sents = [
            (tok, cnt)
            for tok, cnt in sp["final_sentinel_ctr"].items()
            if cnt >= 0.50 * n_tc_docs and nf_ctr.get(tok, 0) <= 0.05 * n_tc_docs
        ]
        if cand_sents:
            term_sentinel_tok = max(cand_sents, key=lambda kv: (kv[1], len(kv[0])))[0]

    swap_sys = bool(sp["sys_turn"] != target_prof["sys_turn"])
    renames = {u: v for u, v in tmap.items() if u != v}
    strip_post_term = bool(target_prof.get("ends_on_term") and (not sp["ends_on_term"]) and sp["term_tool"])
    # Keep post-first-term review loops (sr-37 #cc2e9cd 3/3-seed OOS win: keep_rev 2.98734 vs strip_rev 3.00364,
    # -0.01630 BPB — review loops hold high-density real tool_args; empty `{}` terminal calls are masked by mask_empty_args).
    strip_after_first_term = False
    raw_term_tool = None

    # Falsified 2/2 seeds (+0.04225 OOS BPB worse on 32 unseen Primary repos; consistent with sr-37 Round-12 C1/C2):
    # wrapping raw non-thinking prose in synthetic `<think>` tags hurts OOS generalization vs genuine `<think>` subsets.
    wrap_think = False
    asst_hdr = target_prof.get("asst_hdr")

    if not (swap_sys or renames or role_trans or path_mode or resp_lbl or resp_json_key or resp_json_pair_keys or term_sentinel_tok or strip_post_term or strip_after_first_term or wrap_think):
        return None

    return {
        "turn_end": turn_end,
        "asst_hdr": asst_hdr,
        "wrap_think": wrap_think,
        "target_sys_turn": target_prof["sys_turn"] if swap_sys else None,
        "swap_sys": swap_sys,
        "renames": renames,
        "role_trans": role_trans,
        "target_root_fmt": list(root_fmt) if (root_fmt and path_mode) else None,
        "path_mode": path_mode,
        "sub_root_dir": sub_root_dir,
        "resp_lbl": resp_lbl,
        "resp_json_key": resp_json_key,
        "resp_json_pair_keys": resp_json_pair_keys,
        "term_sentinel_tok": term_sentinel_tok,
        "strip_post_term": strip_post_term,
        "strip_after_first_term": strip_after_first_term,
        "raw_term_tool": raw_term_tool,
    }


def compile_align_runtime(spec: Optional[dict]) -> Optional[dict]:
    """Precompile regexes once per cursor/probe for <0.5ms/doc C-speed normalization."""
    if not spec:
        return None
    rt = dict(spec)
    rt["_rename_rxs"] = [
        (re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")' + re.escape(u) + r'(")'), v)
        for u, v in (spec.get("renames") or {}).items()
    ]
    rtr = spec.get("role_trans")
    if rtr and rtr.get("rules"):
        by_name = {}
        by_disc = {}
        strip_sufs = []
        for raw_rule in rtr["rules"]:
            rule = dict(raw_rule)
            s_nm, s_dk, s_dv = rule["src_op"]
            if rule["role"] == "file_view":
                s_sep = rule.get("src_gutter_sep")
                t_sep = rule.get("tgt_gutter_sep")
                t_w = int(rule.get("tgt_gutter_w", 0))
                if s_sep and t_sep and (s_sep != t_sep or t_w > 0):
                    rule["_src_gutter_rx"] = re.compile(
                        r"^([ \t]*)(\d+)" + re.escape(s_sep) + r"(.*)$",
                        re.MULTILINE,
                    )
                else:
                    rule["_src_gutter_rx"] = None
                rule["_do_view_resp"] = bool(
                    rule.get("src_xml_tag") or rule.get("tgt_hdr_tpl") or rule.get("_src_gutter_rx")
                )
            else:
                rule["_src_gutter_rx"] = None
                rule["_do_view_resp"] = False
            if rule.get("src_strip_suf"):
                strip_sufs.append(rule["src_strip_suf"])
            if s_dk is not None and s_dv is not None:
                if s_nm not in by_disc:
                    by_disc[s_nm] = (s_dk, {})
                by_disc[s_nm][1][s_dv] = rule
            else:
                by_name[s_nm] = rule
        rt["_role_rt"] = {
            "tc_wrap": rtr.get("tc_wrap") or ["\n", "\n"],
            "json_seps": rtr.get("json_seps") or [", ", ": "],
            "_by_name": by_name,
            "_by_disc": by_disc,
            "_strip_sufs": strip_sufs,
        }
    else:
        rt["_role_rt"] = None
    if spec.get("strip_after_first_term") and spec.get("raw_term_tool"):
        rt["_first_term_rx"] = re.compile(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"' + re.escape(str(spec["raw_term_tool"])) + r'"[\s\S]*?</tool_call>'
        )
    else:
        rt["_first_term_rx"] = None
    if spec.get("path_mode") == "const_root" and spec.get("sub_root_dir"):
        sub_pref = "/" + str(spec["sub_root_dir"])
        rt["_const_root_pref"] = sub_pref
        rt["_const_root_rx"] = re.compile(re.escape(sub_pref) + _PATH_BOUND_TAIL)
    else:
        rt["_const_root_pref"] = None
        rt["_const_root_rx"] = None
    rt["_short_rx_cache"] = {}
    return rt

def align_extra_session(text: str, rk: str, rt_spec: Optional[dict]) -> str:
    """Deterministic zero-hardcoding target-schema normalization (<0.5ms/session)."""
    if not rt_spec:
        return text
    turn_end = rt_spec["turn_end"]
    p = text.find(turn_end, 0, 65536) if turn_end else -1
    if p >= 0:
        sys_part = rt_spec["target_sys_turn"] if rt_spec.get("swap_sys") else text[:p + len(turn_end)]
        body = text[p + len(turn_end):]
    else:
        sys_part = ""
        body = text

    # Strip off-policy multi-submit review loop at the first terminal tool call (before tool rename)
    ft_rx = rt_spec.get("_first_term_rx")
    if ft_rx is not None and turn_end:
        m_ft = ft_rx.search(body)
        if m_ft is not None:
            e_ft = m_ft.end()
            te_pos = body.find(turn_end, e_ft, min(len(body), e_ft + 32))
            if te_pos >= 0:
                body = body[:te_pos + len(turn_end)]
            else:
                body = body[:e_ft] + turn_end

    sentinel_tok = rt_spec.get("term_sentinel_tok")
    if sentinel_tok and turn_end and (sentinel_tok in body[-4096:]):
        last_tc_s = body.rfind("<tool_call>")
        if last_tc_s >= 0 and (sentinel_tok in body[last_tc_s:]):
            prev_end = body.rfind(turn_end, 0, last_tc_s)
            if prev_end >= 0:
                body = body[:prev_end + len(turn_end)]

    if rt_spec.get("strip_post_term") and turn_end:
        tc_end_mk = "</tool_call>" + turn_end
        last_tc = body.rfind(tc_end_mk)
        if last_tc >= 0:
            after_tc = body[last_tc + len(tc_end_mk):]
            if after_tc and len(after_tc) < 600 and ("<tool_response>" in after_tc) and ("<tool_call>" not in after_tc):
                body = body[:last_tc + len(tc_end_mk)]

    resp_json_key = rt_spec.get("resp_json_key")
    resp_json_pair_keys = rt_spec.get("resp_json_pair_keys")
    if resp_json_key or resp_json_pair_keys:
        body = _unwrap_json_tool_responses(body, resp_json_key or "", pair_keys=resp_json_pair_keys)

    resp_lbl = rt_spec.get("resp_lbl")
    if resp_lbl:
        body = body.replace("<tool_response>" + resp_lbl, "<tool_response>")

    for rx_u, tgt_v in rt_spec.get("_rename_rxs", ()):
        body = rx_u.sub(lambda m, _v=tgt_v: m.group(1) + _v + m.group(2), body)

    role_rt = rt_spec.get("_role_rt")
    if role_rt is not None:
        body = _transduce_role_turns(body, turn_end, role_rt)

    rfmt = rt_spec.get("target_root_fmt")
    if rfmt and rk and "_" in rk:
        t_dir, t_suf = rfmt[0], rfmt[1]
        org, repo = rk.split("_", 1)
        tgt_root = f"/{t_dir}/{org}__{repo}{t_suf}"
        pmode = rt_spec.get("path_mode")
        if pmode == "const_root":
            cpref = rt_spec.get("_const_root_pref")
            crx = rt_spec.get("_const_root_rx")
            if cpref and crx and (cpref in body) and (tgt_root not in body):
                body = crx.sub(lambda _: tgt_root, body)
        elif pmode == "short_repo" and len(repo) >= 2 and (repo not in _SYS_IGNORE_DIRS) and repo != t_dir:
            src_short = f"/{t_dir}/{repo}"
            if (src_short in body) and (tgt_root not in body):
                cache = rt_spec["_short_rx_cache"]
                srx = cache.get(src_short)
                if srx is None:
                    if len(cache) > 512:
                        cache.clear()
                    srx = re.compile(re.escape(src_short) + _PATH_BOUND_TAIL)
                    cache[src_short] = srx
                body = srx.sub(lambda _: tgt_root, body)

    return sys_part + body


def _sample_ust_docs_from_gz(gz_path: str, max_docs: int = 96) -> list[tuple[str, str]]:
    docs: list[tuple[str, str]] = []
    for raw_ln in _sample_gz_lines(gz_path, max_lines=max_docs):
        try:
            rec = json.loads(raw_ln)
        except Exception:
            continue
        if not isinstance(rec, dict):
            continue
        txt = strip_bos_eos_text(rec.get("text") or "")
        if not txt:
            continue
        rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
        docs.append((txt, rk))
    return docs


def _fit_all_ust_specs(
    train_dir: str,
    sources: list[dict],
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    is_cpu_only: bool = False,
) -> dict[str, dict]:
    prim_docs: list[tuple[str, str]] = []
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p):
            prim_docs = _sample_ust_docs_from_gz(p, max_docs=(32 if is_cpu_only else 128))
            break
    if not prim_docs and len(src_offs) > 0:
        n_take = min(len(src_offs), 32 if is_cpu_only else 128)
        step = max(1, len(src_offs) // n_take)
        for idx in range(0, len(src_offs), step):
            if len(prim_docs) >= n_take:
                break
            body, _, _ = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
            if body:
                prim_docs.append((strip_bos_eos_text(body), ""))

    target_prof = build_target_schema_profile(prim_docs)
    if not target_prof:
        return {}

    specs: dict[str, dict] = {
        "_meta": {
            "mask_empty_args": bool(float(target_prof.get("empty_args_rate", 1.0)) < 0.02),
            "target_empty_args_rate": round(float(target_prof.get("empty_args_rate", 1.0)), 6),
        }
    }
    for s in sources:
        if s.get("kind") != "gz":
            continue
        gz_p = str(s.get("gz_path") or "")
        if not gz_p or not os.path.isfile(gz_p):
            continue
        sub_docs = _sample_ust_docs_from_gz(gz_p, max_docs=(32 if is_cpu_only else 96))
        if not sub_docs:
            continue
        spec = fit_subset_alignment_spec(target_prof, sub_docs)
        if spec is not None:
            specs[str(int(s["sk"]))] = spec
    return specs



def _write_raw_chunk_atomic(chunks_dir: str, sk: int, cid: int, raw_docs: list[tuple[bytes, int]]) -> None:
    m = len(raw_docs)
    hdr = np.empty(m + 1, dtype=np.int32)
    hdr[0] = m
    flags = bytearray(m)
    bodies: list[bytes] = []
    for i, (b_utf8, flg) in enumerate(raw_docs):
        hdr[i + 1] = len(b_utf8)
        flags[i] = flg
        bodies.append(b_utf8)
    tmp_p = os.path.join(chunks_dir, f"tmp_{sk:02d}_{cid:05d}.raw")
    rdy_p = os.path.join(chunks_dir, f"rdy_{sk:02d}_{cid:05d}.raw")
    with open(tmp_p, "wb") as f:
        f.write(hdr.tobytes())
        f.write(flags)
        f.write(b"".join(bodies))
    os.replace(tmp_p, rdy_p)


def _read_raw_chunk(path: str) -> list[tuple[str, str, bool, bool, bool, bool]]:
    with open(path, "rb") as f:
        buf = f.read()
    m = int(np.frombuffer(buf, dtype=np.int32, count=1)[0])
    lens = np.frombuffer(buf, dtype=np.int32, count=m + 1)[1:]
    flags_off = 4 * (m + 1)
    flags = buf[flags_off : flags_off + m]
    pos = flags_off + m
    out: list[tuple[str, str, bool, bool, bool, bool]] = []
    for i in range(m):
        ln = int(lens[i])
        raw_b = buf[pos : pos + ln]
        pos += ln
        fl = flags[i]
        if fl & 16:
            nul = raw_b.find(b"\x00")
            if nul >= 0:
                rk = raw_b[:nul].decode("utf-8", "surrogatepass")
                s = raw_b[nul + 1 :].decode("utf-8", "surrogatepass")
            else:
                rk = ""
                s = raw_b.decode("utf-8", "surrogatepass")
        else:
            rk = ""
            s = raw_b.decode("utf-8", "surrogatepass")
        out.append((s, rk, bool(fl & 1), bool(fl & 2), bool(fl & 4), bool(fl & 8)))
    return out


def _extract_gz_chunks_task(task: dict) -> dict:
    """Streams `.jsonl.gz` via C++ `pyarrow.input_stream` + `16 MiB` newline scan into atomic `.raw` chunks."""
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    sk = int(task["sk"])
    name = str(task["name"])
    gz_path = str(task["gz_path"])
    chunks_dir = str(task["chunks_dir"])
    tmp_dir = str(task["tmp_dir"])
    abort_flag = str(task["abort_flag"])
    d1_res1 = bool(task.get("d1_res1", False))
    d_ust = bool(task.get("d_ust", False))
    need_pool = bool(task.get("need_pool", d1_res1 or d_ust))
    k_sess_base = int(task.get("k_sess_base", 0))
    sorted_lines: np.ndarray = task["sorted_lines"]
    perm_pos_sorted: np.ndarray | None = task.get("perm_pos_sorted")
    n_want = int(len(sorted_lines))
    ppos_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.ppos.npy")
    if n_want == 0:
        if need_pool:
            np.save(ppos_out_path, np.zeros(0, dtype=np.int64))
        return {"sk": sk, "name": name, "docs": 0, "chunks": 0, "gz_s": 0.0}

    bos_len = len(BOS_LITERAL)
    ptr = 0
    next_want = int(sorted_lines[0])
    line_no = 0
    cid = 0
    cur_docs: list[tuple[bytes, int]] = []
    kept_ppos_list: list[int] = []
    rem = bytearray()

    def _consume_line(raw_ln: bytes | bytearray):
        nonlocal ptr, next_want, cid
        if d1_res1:
            assert perm_pos_sorted is not None
            pp = int(perm_pos_sorted[ptr])
            in_base = pp < k_sess_base
            if not in_base:
                hdr = raw_ln[:256]
                tp = hdr.find(b'"text":')
                if tp > 0:
                    pre = hdr[:tp]
                    if (b'"resolved": 0,' in pre) or (b'"resolved": -1,' in pre) or (b'"resolved": null,' in pre):
                        ptr += 1
                        if ptr < n_want:
                            next_want = int(sorted_lines[ptr])
                        return
            rec = json.loads(raw_ln)
            keep_d1 = rec.get("resolved") == 1
            if keep_d1:
                kept_ppos_list.append(pp)
            if keep_d1 or in_base:
                t = rec["text"]
                body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                body_b = body.encode("utf-8", "surrogatepass")
                if d_ust:
                    rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
                    payload_b = rk.encode("utf-8", "surrogatepass") + b"\x00" + body_b
                    flg = 19 | (4 if keep_d1 else 0) | (8 if in_base else 0)
                else:
                    payload_b = body_b
                    flg = 3 | (4 if keep_d1 else 0) | (8 if in_base else 0)
                cur_docs.append((payload_b, flg))
                if len(cur_docs) >= _CHUNK_DOCS:
                    _write_raw_chunk_atomic(chunks_dir, sk, cid, cur_docs)
                    cur_docs.clear()
                    cid += 1
        elif d_ust:
            assert perm_pos_sorted is not None
            pp = int(perm_pos_sorted[ptr])
            in_base = pp < k_sess_base
            kept_ppos_list.append(pp)
            rec = json.loads(raw_ln)
            t = rec["text"]
            body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
            rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "")
            payload_b = rk.encode("utf-8", "surrogatepass") + b"\x00" + body.encode("utf-8", "surrogatepass")
            flg = 23 | (8 if in_base else 0)
            cur_docs.append((payload_b, flg))
            if len(cur_docs) >= _CHUNK_DOCS:
                _write_raw_chunk_atomic(chunks_dir, sk, cid, cur_docs)
                cur_docs.clear()
                cid += 1
        else:
            rec = json.loads(raw_ln)
            t = rec["text"]
            body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
            cur_docs.append((body.encode("utf-8", "surrogatepass"), 15))
            if len(cur_docs) >= _CHUNK_DOCS:
                _write_raw_chunk_atomic(chunks_dir, sk, cid, cur_docs)
                cur_docs.clear()
                cid += 1
        ptr += 1
        if ptr < n_want:
            next_want = int(sorted_lines[ptr])

    stream_ctx = (
        _pa.input_stream(gz_path, compression="gzip")
        if _HAS_PA
        else gzip.open(gz_path, "rb")
    )
    read_sz = 16 << 20
    has_unterminated = False
    with stream_ctx as stream:
        while ptr < n_want:
            if (cid & 7) == 0 and os.path.exists(abort_flag):
                return {"sk": sk, "name": name, "docs": ptr, "chunks": cid, "gz_s": round(time.perf_counter() - t0, 2)}
            buf = stream.read(read_sz)
            if not buf:
                break
            pos = 0
            n_buf = len(buf)
            while pos < n_buf:
                nl = buf.find(b"\n", pos)
                if nl < 0:
                    has_unterminated = True
                    if line_no == next_want:
                        rem.extend(buf[pos:])
                    break
                has_unterminated = False
                if line_no == next_want:
                    if rem:
                        rem.extend(buf[pos:nl])
                        _consume_line(rem)
                        rem.clear()
                    else:
                        _consume_line(buf[pos:nl])
                    if ptr >= n_want:
                        line_no += 1
                        pos = nl + 1
                        break
                line_no += 1
                pos = nl + 1

    if ptr < n_want and has_unterminated and line_no == next_want and rem:
        _consume_line(rem)
        rem.clear()

    if ptr != n_want:
        raise RuntimeError(f"Source {name}: expected {n_want} selected lines, decoded {ptr}")

    if cur_docs:
        _write_raw_chunk_atomic(chunks_dir, sk, cid, cur_docs)
        cur_docs.clear()
        cid += 1

    if need_pool:
        np.save(ppos_out_path, np.asarray(kept_ppos_list, dtype=np.int64))

    return {
        "sk": sk,
        "name": name,
        "docs": len(kept_ppos_list) if need_pool else n_want,
        "chunks": cid,
        "gz_s": round(time.perf_counter() - t0, 2),
    }


def _extract_gz_tasks_batch(tasks: list[dict]) -> list[dict]:
    return [_extract_gz_chunks_task(t) for t in tasks]


def _spawn_clean_worker(mode: str, payload, work_dir: str, tag: str) -> tuple[subprocess.Popen, str, str]:
    """Spawns a torch-free Python worker via `execve` without importing `__main__` (`train.py`)."""
    cfg_p = os.path.join(work_dir, f"wcfg_{tag}.pkl")
    out_p = os.path.join(work_dir, f"wout_{tag}.pkl")
    with open(cfg_p, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    script_p = os.path.abspath(__file__)
    script_dir = os.path.dirname(script_p)
    env = os.environ.copy()
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{script_dir}:{prev_pp}" if prev_pp else script_dir
    proc = subprocess.Popen([sys.executable, script_p, "--dataprep-worker", mode, cfg_p, out_p], env=env)
    return proc, cfg_p, out_p


def _join_clean_worker(w_handle: tuple[subprocess.Popen, str, str]):
    proc, cfg_p, out_p = w_handle
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"data_prep worker ({out_p}) failed with exit code {rc}")
    with open(out_p, "rb") as f:
        res = pickle.load(f)
    for p in (cfg_p, out_p):
        try:
            os.unlink(p)
        except OSError:
            pass
    return res


def _encode_worker_loop(cfg: dict) -> dict:
    """Persistent multi-source worker: claims `rdy_*` chunks atomically via `os.rename`, encodes & tags."""
    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    worker_uid = int(cfg["worker_uid"])
    ctok_path = str(cfg["ctok_path"])
    canon_lut_path = str(cfg["canon_lut_path"])
    tok_json = str(cfg["tok_json"])
    chunks_dir = str(cfg["chunks_dir"])
    prod_done_flags: list[str] = list(cfg["prod_done_flags"])
    abort_flag = str(cfg["abort_flag"])
    bin_info: dict | None = cfg.get("bin_info")

    while not os.path.isfile(ctok_path):
        if os.path.exists(abort_flag):
            return {"worker_uid": worker_uid, "chunks": 0, "docs": 0, "tokens": 0, "elapsed_s": 0.0}
        time.sleep(0.02)

    ctok = _LiteCopyTikTok.load(ctok_path)
    canon_lut = np.load(canon_lut_path)
    d1_res1_enc = bool(cfg.get("d1_res1", False))
    d_ust_enc = bool(cfg.get("d_ust", False))
    need_pool_enc = bool(cfg.get("need_pool", d1_res1_enc or d_ust_enc))
    ust_specs_path = str(cfg.get("ust_specs_path") or "")
    all_ust_specs: dict = {}
    mask_empty_args = False
    if d_ust_enc and ust_specs_path and os.path.isfile(ust_specs_path):
        with open(ust_specs_path, "r", encoding="utf-8") as f_sp:
            all_ust_specs = json.load(f_sp)
        mask_empty_args = bool((all_ust_specs.get("_meta") or {}).get("mask_empty_args", False))

    tagger = ToolArgsTokenTagger(
        ctok,
        canon_lut=canon_lut,
        stage12_hygiene=bool(cfg.get("stage12_hygiene", False)),
        encode_think_src_disk=bool(cfg.get("d4_wincats", False)),
        mask_empty_args=mask_empty_args,
        pretc_think=bool(cfg.get("pretc_think", False)),
    )
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    enc_fn = ctok.encode_to_numpy if use_enc_np else (lambda s: np.asarray(ctok.encode(s), dtype=np.uint16))
    pool = ThreadPoolExecutor(max_workers=2) if use_enc_np else None
    tls = threading.local()

    src_dec: SourceDecoder | None = None
    src_offs: np.ndarray | None = None
    src_toks: np.ndarray | None = None
    bin_sorted_lines: np.ndarray | None = None
    bin_ppos_sorted: np.ndarray | None = None
    k_sess_base_enc = int(cfg.get("k_sess_base", 0))

    chunks_done = 0
    docs_done = 0
    toks_done = 0

    try:
        while True:
            if os.path.exists(abort_flag):
                break
            all_prod_done = all(os.path.exists(pf) for pf in prod_done_flags)
            rdy_names = [
                e.name for e in os.scandir(chunks_dir)
                if e.name.startswith("rdy_")
            ]
            if not rdy_names:
                if all_prod_done:
                    # Re-scan once after observing all_prod_done: no new rdy_* can appear after this point.
                    rdy_names = [
                        e.name for e in os.scandir(chunks_dir)
                        if e.name.startswith("rdy_")
                    ]
                    if not rdy_names:
                        break
                else:
                    time.sleep(0.015)
                    continue

            rdy_names.sort()
            n_rdy = len(rdy_names)
            off = (worker_uid * 37 + chunks_done * 13) % n_rdy
            claimed_wrk = None
            claimed_name = None
            for step_i in range(n_rdy):
                nm = rdy_names[(off + step_i) % n_rdy]
                src_p = os.path.join(chunks_dir, nm)
                wrk_p = os.path.join(chunks_dir, f"wrk_{worker_uid:03d}_{nm[4:]}")
                try:
                    os.rename(src_p, wrk_p)
                    claimed_wrk = wrk_p
                    claimed_name = nm
                    break
                except FileNotFoundError:
                    continue

            if claimed_wrk is None or claimed_name is None:
                continue

            # Parse `rdy_{sk:02d}_{cid:05d}.{raw|binmeta}`
            stem, ext = os.path.splitext(claimed_name[4:])
            sk_s, cid_s = stem.split("_")
            sk = int(sk_s)
            cid = int(cid_s)

            if ext == ".binmeta":
                assert bin_info is not None
                if src_dec is None:
                    src_dec = SourceDecoder(tok_json)
                    src_offs = np.load(bin_info["offsets_npy"])
                    tot_b = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
                    src_toks = (
                        np.memmap(bin_info["tokens_bin"], dtype=np.uint32, mode="r", shape=(tot_b,))
                        if tot_b > 0
                        else np.zeros(0, dtype=np.uint32)
                    )
                    bin_sorted_lines = np.load(bin_info["want_npy"])
                    if need_pool_enc and "ppos_npy" in bin_info and os.path.isfile(bin_info["ppos_npy"]):
                        bin_ppos_sorted = np.load(bin_info["ppos_npy"])
                with open(claimed_wrk, "rb") as bf:
                    lh = np.frombuffer(bf.read(), dtype=np.int32, count=2)
                lo_k, hi_k = int(lh[0]), int(lh[1])
                assert src_offs is not None and src_toks is not None and bin_sorted_lines is not None
                docs = []
                for k_rel, idx in enumerate(bin_sorted_lines[lo_k:hi_k]):
                    ii = int(idx)
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    in_b = (int(bin_ppos_sorted[lo_k + k_rel]) < k_sess_base_enc) if (need_pool_enc and bin_ppos_sorted is not None) else True
                    docs.append((body, "", hb, he, True, in_b))
                ust_spec_sk = None
            else:
                docs = _read_raw_chunk(claimed_wrk)
                ust_spec_sk = all_ust_specs.get(str(sk)) if d_ust_enc else None

            m = len(docs)
            if ust_spec_sk is not None:
                need_rk_sk = bool(ust_spec_sk.get("path_mode"))

                def _enc_chunk_doc(d_item: tuple[str, str, bool, bool, bool, bool]):
                    raw_body, rk, hb, he, keep_d1, in_base = d_item
                    if keep_d1:
                        rt_map = getattr(tls, "rt_map", None)
                        if rt_map is None:
                            rt_map = {}
                            tls.rt_map = rt_map
                        rt = rt_map.get(sk)
                        if rt is None:
                            rt = compile_align_runtime(ust_spec_sk)
                            rt_map[sk] = rt
                        aln_body = align_extra_session(raw_body, rk if need_rk_sk else "", rt)
                        ids = enc_fn(aln_body)
                        if in_base:
                            raw_n = int(len(ids)) if (aln_body == raw_body) else int(len(enc_fn(raw_body)))
                        else:
                            raw_n = 0
                    else:
                        ids = np.empty(0, dtype=np.uint16)
                        raw_n = int(len(enc_fn(raw_body))) if in_base else 0
                    return ids, raw_n, hb, he, keep_d1, in_base

                if pool is not None and m >= 8:
                    enc_res = list(pool.map(_enc_chunk_doc, docs))
                else:
                    enc_res = [_enc_chunk_doc(d_it) for d_it in docs]
            else:
                bodies = [d[0] for d in docs]
                if pool is not None and m >= 8:
                    enc_ids_list = list(pool.map(ctok.encode_to_numpy, bodies))
                elif use_enc_np:
                    enc_ids_list = [ctok.encode_to_numpy(s) for s in bodies]
                else:
                    enc_ids_list = [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]
                enc_res = [
                    (ids, int(len(ids)) if in_b else 0, hb, he, keep_d1, in_b)
                    for ids, (_, _, hb, he, keep_d1, in_b) in zip(enc_ids_list, docs)
                ]

            kept_lens: list[int] = []
            base_tok_chunk = 0
            tok_parts: list[np.ndarray] = []
            cat_parts: list[np.ndarray] = []
            for ids, raw_n, hb, he, keep_d1, in_base in enc_res:
                if in_base:
                    base_tok_chunk += raw_n + int(hb) + int(he)
                if keep_d1:
                    n_ids = int(len(ids))
                    L = n_ids + int(hb) + int(he)
                    arr = np.empty(L, dtype=np.uint16)
                    pos = 0
                    if hb:
                        arr[0] = bos_id
                        pos = 1
                    if n_ids > 0:
                        arr[pos : pos + n_ids] = ids
                        pos += n_ids
                    if he:
                        arr[pos] = eos_id
                    cats = tagger.tag_full_session(arr, he)
                    kept_lens.append(L)
                    tok_parts.append(arr)
                    cat_parts.append(cats)

            u16_p = os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.u16")
            u8_p = os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.u8")
            len_tmp = os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.len.tmp.npy")
            len_p = os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.len.npy")

            with open(u16_p, "wb") as ft:
                if tok_parts:
                    ft.write(np.concatenate(tok_parts).tobytes())
            with open(u8_p, "wb") as fc:
                if cat_parts:
                    fc.write(np.concatenate(cat_parts).tobytes())
            lens_payload = np.asarray([base_tok_chunk, *kept_lens], dtype=np.int64)
            np.save(len_tmp, lens_payload)
            os.replace(len_tmp, len_p)
            try:
                os.unlink(claimed_wrk)
            except OSError:
                pass

            chunks_done += 1
            docs_done += len(kept_lens)
            toks_done += int(sum(kept_lens))
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    return {
        "worker_uid": worker_uid,
        "chunks": chunks_done,
        "docs": docs_done,
        "tokens": toks_done,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _concat_files_fast(dst_path: str, part_paths: list[str], unlink_parts: bool = True) -> None:
    use_sf = hasattr(os, "sendfile")
    with open(dst_path, "wb") as out_f:
        out_fd = out_f.fileno()
        for p in part_paths:
            sz = os.path.getsize(p)
            if sz > 0:
                with open(p, "rb") as in_f:
                    if use_sf:
                        in_fd = in_f.fileno()
                        off = 0
                        while off < sz:
                            try:
                                sent = os.sendfile(out_fd, in_fd, off, min(1 << 26, sz - off))
                            except OSError as e:
                                if e.errno in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
                                    use_sf = False
                                    in_f.seek(off)
                                    shutil.copyfileobj(in_f, out_f, length=4 << 20)
                                    break
                                raise
                            if sent == 0:
                                in_f.seek(off)
                                shutil.copyfileobj(in_f, out_f, length=4 << 20)
                                break
                            off += sent
                    else:
                        shutil.copyfileobj(in_f, out_f, length=4 << 20)
            if unlink_parts:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def _encode_one_source_task(task: dict) -> dict:
    """Single-source encoder used for fast inline `is_cpu_only` preflight and backward compatibility."""
    import model as M
    os.environ["RAYON_NUM_THREADS"] = "2"
    os.environ["OMP_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    sk = int(task["sk"])
    name = str(task["name"])
    kind = str(task["kind"])
    ctok_path = str(task["ctok_path"])
    tok_json = str(task["tok_json"])
    tmp_dir = str(task["tmp_dir"])
    sorted_lines = np.load(task["lines_npy"]) if "lines_npy" in task else np.asarray(task["sorted_lines"], dtype=np.int64)
    perm_pos_sorted = task.get("perm_pos_sorted")
    d1_res1 = bool(task.get("d1_res1", False))
    d_ust = bool(task.get("d_ust", False))
    need_pool = bool(task.get("need_pool", d1_res1 or d_ust))
    ust_specs_path = str(task.get("ust_specs_path") or "")
    k_sess_base = int(task.get("k_sess_base", 0))
    n_want = int(len(sorted_lines))

    u16_path = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
    u8_path = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
    offs_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy")
    ppos_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.ppos.npy")

    if n_want == 0:
        open(u16_path, "wb").close()
        open(u8_path, "wb").close()
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        if need_pool:
            np.save(ppos_out_path, np.zeros(0, dtype=np.int64))
        return {"sk": sk, "name": name, "docs": 0, "tokens": 0, "base_tokens": 0, "elapsed_s": 0.0}

    ust_spec = None
    mask_empty_args = False
    if d_ust and ust_specs_path and os.path.isfile(ust_specs_path):
        with open(ust_specs_path, "r", encoding="utf-8") as f_sp:
            all_sp = json.load(f_sp)
        mask_empty_args = bool((all_sp.get("_meta") or {}).get("mask_empty_args", False))
        if kind == "gz":
            ust_spec = all_sp.get(str(sk))

    ctok = task.get("ctok_obj") or M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(
        ctok,
        stage12_hygiene=bool(task.get("stage12_hygiene", False)),
        encode_think_src_disk=bool(task.get("d4_wincats", False)),
        mask_empty_args=mask_empty_args,
        pretc_think=bool(task.get("pretc_think", False)),
    )
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    enc_fn = ctok.encode_to_numpy if use_enc_np else (lambda s: np.asarray(ctok.encode(s), dtype=np.uint16))
    tls = threading.local()
    need_rk = bool(ust_spec is not None and ust_spec.get("path_mode"))
    kept_lens: list[int] = []
    kept_ppos: list[int] = []
    base_tokens = 0
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    batch_items: list[tuple[str, str, bool, bool, bool, bool, int]] = []
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and n_want >= 16) else None

    def _enc_single_item(b_it: tuple[str, str, bool, bool, bool, bool, int]):
        raw_body, rk, hb, he, keep_d1, in_base, ppos = b_it
        if ust_spec is not None:
            if keep_d1:
                rt = getattr(tls, "rt", None)
                if rt is None:
                    rt = compile_align_runtime(ust_spec)
                    tls.rt = rt
                aln_body = align_extra_session(raw_body, rk if need_rk else "", rt)
                ids = enc_fn(aln_body)
                if in_base:
                    raw_n = int(len(ids)) if (aln_body == raw_body) else int(len(enc_fn(raw_body)))
                else:
                    raw_n = 0
            else:
                ids = np.empty(0, dtype=np.uint16)
                raw_n = int(len(enc_fn(raw_body))) if in_base else 0
        else:
            ids = enc_fn(raw_body)
            raw_n = int(len(ids)) if in_base else 0
        return ids, raw_n, hb, he, keep_d1, in_base, ppos

    def _flush_batch(ft, fc):
        nonlocal buf_toks, base_tokens
        if not batch_items:
            return
        if pool is not None:
            enc_res = list(pool.map(_enc_single_item, batch_items))
        else:
            enc_res = [_enc_single_item(it) for it in batch_items]
        for ids, raw_n, hb, he, keep_d1, in_base, ppos in enc_res:
            if in_base:
                base_tokens += raw_n + int(hb) + int(he)
            if keep_d1:
                n_ids = int(len(ids))
                L = n_ids + int(hb) + int(he)
                arr = np.empty(L, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if n_ids > 0:
                    arr[pos : pos + n_ids] = ids
                    pos += n_ids
                if he:
                    arr[pos] = eos_id
                cats = tagger.tag_full_session(arr, he)
                kept_lens.append(L)
                kept_ppos.append(ppos)
                tok_parts.append(arr)
                cat_parts.append(cats)
                buf_toks += L
        batch_items.clear()
        if buf_toks >= (4 << 20):
            ft.write(np.concatenate(tok_parts).tobytes())
            fc.write(np.concatenate(cat_parts).tobytes())
            tok_parts.clear()
            cat_parts.clear()
            buf_toks = 0

    try:
        with open(u16_path, "wb") as ft, open(u8_path, "wb") as fc:
            if kind == "bin":
                src_dec = SourceDecoder(tok_json)
                src_offs = np.load(task["offsets_npy"])
                total_src_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
                src_toks = (
                    np.memmap(task["tokens_bin"], dtype=np.uint32, mode="r", shape=(total_src_toks,))
                    if total_src_toks > 0
                    else np.zeros(0, dtype=np.uint32)
                )
                for k, idx in enumerate(sorted_lines):
                    ii = int(idx)
                    pp = int(perm_pos_sorted[k]) if perm_pos_sorted is not None else k
                    in_base = (pp < k_sess_base) if need_pool else True
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    batch_items.append((body, "", hb, he, True, in_base, pp))
                    if len(batch_items) >= 32:
                        _flush_batch(ft, fc)
                _flush_batch(ft, fc)
            else:
                gz_path = str(task["gz_path"])
                ptr = 0
                next_want = int(sorted_lines[0])
                bos_len = len(BOS_LITERAL)
                stream_ctx = (
                    _pa.input_stream(gz_path, compression="gzip")
                    if _HAS_PA
                    else gzip.open(gz_path, "rb")
                )
                with stream_ctx as raw_in:
                    for line_no, raw_ln in enumerate(io.BufferedReader(raw_in, buffer_size=4 << 20)):
                        if line_no < next_want:
                            continue
                        pp = int(perm_pos_sorted[ptr]) if perm_pos_sorted is not None else ptr
                        in_base = (pp < k_sess_base) if need_pool else True
                        if d1_res1 and not in_base:
                            hdr = raw_ln[:256]
                            tp = hdr.find(b'"text":')
                            if tp > 0:
                                pre = hdr[:tp]
                                if (b'"resolved": 0,' in pre) or (b'"resolved": -1,' in pre) or (b'"resolved": null,' in pre):
                                    ptr += 1
                                    if ptr >= n_want:
                                        break
                                    next_want = int(sorted_lines[ptr])
                                    continue
                        rec = json.loads(raw_ln)
                        keep_d1 = (rec.get("resolved") == 1) if d1_res1 else True
                        if keep_d1 or in_base:
                            t = rec["text"]
                            body = t[bos_len:] if t.startswith(BOS_LITERAL) else t
                            rk = canon_repo_key(rec.get("repo_key") or rec.get("repo") or "") if need_rk else ""
                            batch_items.append((body, rk, True, True, keep_d1, in_base, pp))
                            if len(batch_items) >= 32:
                                _flush_batch(ft, fc)
                        ptr += 1
                        if ptr >= n_want:
                            break
                        next_want = int(sorted_lines[ptr])
                _flush_batch(ft, fc)
                if ptr != n_want:
                    raise RuntimeError(f"Source {name}: expected {n_want} selected lines, decoded {ptr}")

            if tok_parts:
                ft.write(np.concatenate(tok_parts).tobytes())
                fc.write(np.concatenate(cat_parts).tobytes())
    finally:
        if pool is not None:
            pool.shutdown(wait=True)

    if need_pool:
        np.save(ppos_out_path, np.asarray(kept_ppos, dtype=np.int64))
    if len(kept_lens) == 0:
        np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
        tok_sum = 0
    else:
        lens_arr = np.asarray(kept_lens, dtype=np.int64)
        ends = np.cumsum(lens_arr, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        np.save(offs_out_path, np.stack([starts, ends], axis=1))
        tok_sum = int(ends[-1])
    return {
        "sk": sk,
        "name": name,
        "docs": len(kept_lens),
        "tokens": tok_sum,
        "base_tokens": int(base_tokens),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def build_packed_plan(lengths: np.ndarray, T: int, seed: int = 0):
    """Eval-aligned <eos>-isolated CSR window packing (`target_n = sum(lengths) // T`)."""
    T = int(T)
    tot_toks = int(np.sum(lengths, dtype=np.int64))
    target_n = tot_toks // T
    if target_n <= 0:
        raise RuntimeError(f"Stream tokens {tot_toks} < seq_len {T}")

    w0_full: list[tuple[int, int, int]] = []
    cont_pool: list[tuple[int, int, int]] = []
    eos_sub: list[tuple[int, int, int, int]] = []

    for k, L_raw in enumerate(lengths):
        L = int(L_raw)
        if L <= 0:
            continue
        if L == T:
            w0_full.append((k, 0, T))
        elif L < T:
            eos_sub.append((L, 0, k, 0))
        else:
            w0_full.append((k, 0, T))
            q, r = divmod(L, T)
            for m in range(1, q):
                cont_pool.append((k, m * T, T))
            if r > 0:
                eos_sub.append((r, 1, k, q * T))

    eos_sub.sort(key=lambda x: (-x[0], x[1]))
    M_seg = 1
    n_sub = len(eos_sub)
    while M_seg < max(1, n_sub):
        M_seg <<= 1
    seg = np.full(2 * M_seg, T, dtype=np.int32)
    bins: list[list[tuple[int, int, int]]] = []
    bin_used: list[int] = []
    n_bins = 0

    for length, _, k, a in eos_sub:
        node = 1
        while node < M_seg:
            left = node << 1
            node = left if seg[left] >= length else (left + 1)
        b_idx = node - M_seg
        if b_idx >= n_bins:
            n_bins = b_idx + 1
            bins.append([])
            bin_used.append(0)
        bins[b_idx].append((k, a, length))
        u = bin_used[b_idx] + length
        bin_used[b_idx] = u
        seg[node] = T - u
        node >>= 1
        while node >= 1:
            lc = seg[node << 1]
            rc = seg[(node << 1) + 1]
            nw = lc if lc >= rc else rc
            if seg[node] == nw:
                break
            seg[node] = nw
            node >>= 1

    min_fill = min(256, max(16, T // 64))
    inc_bins = [(T - u, bi) for bi, u in enumerate(bin_used) if T - u >= min_fill]
    inc_bins.sort(key=lambda x: -x[0])

    D_seg = 1
    while D_seg < max(1, len(inc_bins)):
        D_seg <<= 1
    d_seg = np.zeros(2 * D_seg, dtype=np.int32)
    donors: list[list[int]] = []
    n_donors = 0

    def _d_update(idx: int, val: int) -> None:
        node = D_seg + idx
        d_seg[node] = val
        node >>= 1
        while node >= 1:
            lc = d_seg[node << 1]
            rc = d_seg[(node << 1) + 1]
            nw = lc if lc >= rc else rc
            if d_seg[node] == nw:
                break
            d_seg[node] = nw
            node >>= 1

    leftover_slices: list[tuple[tuple[int, int, int], int]] = []
    for gap, bi in inc_bins:
        if d_seg[1] >= gap:
            node = 1
            while node < D_seg:
                left = node << 1
                node = left if d_seg[left] >= gap else (left + 1)
            di = node - D_seg
            dk, da, drem = donors[di]
            bins[bi].append((dk, da, gap))
            bin_used[bi] += gap
            new_rem = drem - gap
            donors[di] = [dk, da + gap, new_rem]
            _d_update(di, new_rem if new_rem >= min_fill else 0)
            if 0 < new_rem < min_fill:
                leftover_slices.append(((dk, da + gap, new_rem), new_rem))
        elif cont_pool:
            dk, da, dlen = cont_pool.pop()
            bins[bi].append((dk, da, gap))
            bin_used[bi] += gap
            new_rem = dlen - gap
            if new_rem >= min_fill and n_donors < D_seg:
                di = n_donors
                n_donors += 1
                donors.append([dk, da + gap, new_rem])
                _d_update(di, new_rem)
            elif new_rem > 0:
                leftover_slices.append(((dk, da + gap, new_rem), new_rem))

    donor_wins: list[tuple[list[tuple[int, int, int]], int]] = []
    for di in range(n_donors):
        dk, da, drem = donors[di]
        if drem >= min_fill:
            donor_wins.append(([(dk, da, drem)], drem))
    for sl, drem in leftover_slices:
        donor_wins.append(([sl], drem))

    bin_order = sorted(range(n_bins), key=lambda i: -bin_used[i])
    donor_wins.sort(key=lambda x: -x[1])

    cand_wins: list[list[tuple[int, int, int]]] = []
    n_segs = 0
    for item in w0_full:
        if len(cand_wins) >= target_n:
            break
        cand_wins.append([item])
        n_segs += 1
    for item in cont_pool:
        if len(cand_wins) >= target_n:
            break
        cand_wins.append([item])
        n_segs += 1
    for bi in bin_order:
        if len(cand_wins) >= target_n:
            break
        cand_wins.append(bins[bi])
        n_segs += len(bins[bi])
    for dw, _ in donor_wins:
        if len(cand_wins) >= target_n:
            break
        cand_wins.append(dw)
        n_segs += len(dw)

    if len(cand_wins) != target_n:
        raise RuntimeError(f"Packed windows {len(cand_wins)} != target_n {target_n}")

    shuf = np.random.default_rng(int(seed) + 7919).permutation(target_n)
    win_off = np.empty(target_n + 1, dtype=np.int32)
    seg_k = np.empty(n_segs, dtype=np.int32)
    seg_a = np.empty(n_segs, dtype=np.int32)
    seg_len = np.empty(n_segs, dtype=np.int32)
    p = 0
    real_kept = 0
    for wi, c_idx in enumerate(shuf):
        wsegs = cand_wins[int(c_idx)]
        win_off[wi] = p
        u = 0
        for sk_i, sa_i, sl_i in wsegs:
            seg_k[p] = sk_i
            seg_a[p] = sa_i
            seg_len[p] = sl_i
            p += 1
            u += sl_i
        real_kept += u
    win_off[target_n] = p
    return win_off, seg_k, seg_a, seg_len, int(real_kept)


class FracInklingStream:
    """Exact `InklingStream` over pre-tokenized per-source memmaps ordered by `perm[:k_sess]`."""

    def __init__(
        self,
        tok_mmaps: list[np.ndarray],
        cat_mmaps: list[np.ndarray],
        start: np.ndarray,
        length: np.ndarray,
        src: np.ndarray,
        T: int,
        total_universe_sessions: int,
        bos_id: int = 0,
        eos_id: int = -1,
        canon_lut: np.ndarray | None = None,
        win_copy_fix: bool = False,
        d4_wincats: bool = False,
        crop_warm: int = 0,
        crop_warm_args_only: bool = True,
        tc_open_id: int | None = None,
        tc_close_id: int | None = None,
        doc_pack: bool = False,
        pack_seed: int = 0,
    ):
        self.toks = tok_mmaps
        self.cats = cat_mmaps
        self.start = start
        self.len = length
        self.src = src
        self.sessions = int(len(self.len))
        self.total_universe_sessions = int(total_universe_sessions)
        self.T = int(T)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.canon_lut = None if canon_lut is None else np.asarray(canon_lut, dtype=np.uint32)
        self._v_canon = (int(self.canon_lut.max()) + 1) if (self.canon_lut is not None and len(self.canon_lut) > 0) else 0
        self.win_copy_fix = bool(win_copy_fix)
        self.d4_wincats = bool(d4_wincats)
        self.crop_warm = max(0, int(crop_warm))
        self.crop_warm_args_only = bool(crop_warm_args_only)
        self.tc_open_id = None if tc_open_id is None else int(tc_open_id)
        self.tc_close_id = None if tc_close_id is None else int(tc_close_id)
        self.doc_pack = bool(doc_pack)
        if self.doc_pack:
            self.cum = None
            self.tokens = int(np.sum(self.len, dtype=np.int64))
            self.win_off, self.seg_k, self.seg_a, self.seg_len, self.packed_real_tokens = build_packed_plan(
                self.len, self.T, seed=int(pack_seed)
            )
            self.n = int(len(self.win_off) - 1)
        else:
            self.cum = np.concatenate([[0], np.cumsum(self.len, dtype=np.int64)])
            self.tokens = int(self.cum[-1])
            self.win_off = self.seg_k = self.seg_a = self.seg_len = None
            self.packed_real_tokens = self.tokens
            self.n = self.tokens // self.T
        if self.n <= 0:
            raise RuntimeError(f"Stream tokens {self.tokens} < seq_len {self.T}")

    def _recalibrate_segment_cats(
        self, seg_t: np.ndarray, seg_c: np.ndarray, a: int, take: int, full_L: int
    ) -> None:
        if not (self.d4_wincats or self.win_copy_fix):
            return
        if not self.d4_wincats and a == 0:
            return
        if self.d4_wincats and a == 0 and take == full_L:
            seg_c[(seg_c == DISK_THINK_SRC) | (seg_c == DISK_HYG_THINK_SRC)] = 8
            return
        m = (take - 1) if (take > 0 and self.eos_id >= 0 and int(seg_t[take - 1]) == self.eos_id) else take
        if m < 2:
            if m == 1:
                v0 = int(seg_c[0])
                if v0 == 7:
                    seg_c[0] = 6
                elif self.d4_wincats:
                    if v0 == 8:
                        seg_c[0] = 0
                    elif v0 == DISK_THINK_SRC:
                        seg_c[0] = 3
                    elif v0 == DISK_HYG_THINK_SRC:
                        seg_c[0] = CAT_HYG_THINK
            if self.d4_wincats and m < take:
                sub_tail = seg_c[m:]
                sub_tail[(sub_tail == DISK_THINK_SRC) | (sub_tail == DISK_HYG_THINK_SRC)] = 8
            return
        if a > 0 and seg_c[0] == 7:
            seg_c[0] = 6
        if self.canon_lut is None:
            if self.d4_wincats:
                seg_c[(seg_c == DISK_THINK_SRC) | (seg_c == DISK_HYG_THINK_SRC)] = 8
            return
        c_sub = seg_c[:m]
        arg_pos = np.flatnonzero((c_sub[1:] == 6) | (c_sub[1:] == 7)) + 1
        if len(arg_pos) == 0:
            if self.d4_wincats:
                c_sub[c_sub == 8] = 0
                c_sub[c_sub == DISK_THINK_SRC] = 3
                c_sub[c_sub == DISK_HYG_THINK_SRC] = CAT_HYG_THINK
                if m < take:
                    sub_tail = seg_c[m:]
                    sub_tail[(sub_tail == DISK_THINK_SRC) | (sub_tail == DISK_HYG_THINK_SRC)] = 8
            return

        canon_ids = self.canon_lut[seg_t[:m]]
        i_arg = arg_pos - 1
        c_a0 = canon_ids[i_arg]
        c_a1 = canon_ids[arg_pos]
        arg_keys = (c_a0 << np.uint32(16)) | c_a1
        uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
        U = len(uniq_keys)

        pres0 = np.zeros(self._v_canon, dtype=bool)
        pres1 = np.zeros(self._v_canon, dtype=bool)
        pres0[c_a0] = True
        pres1[c_a1] = True
        cand_q = np.flatnonzero(pres0[canon_ids[:-1]] & pres1[canon_ids[1:]])
        if len(cand_q) > 0:
            cand_bg = (canon_ids[cand_q] << np.uint32(16)) | canon_ids[cand_q + 1]
            idx_c = np.searchsorted(uniq_keys, cand_bg)
            hit = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
            q_c = cand_q[hit]
            u_c = idx_c[hit]
        else:
            q_c = np.empty(0, dtype=np.int64)
            u_c = np.empty(0, dtype=np.int64)

        if a > 0:
            first_q = np.full(U, m + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)
            no_ante = first_q[inv_arg] >= i_arg
            if np.any(no_ante):
                op = arg_pos[no_ante]
                seg_c[op[seg_c[op] == 7]] = 6

        if self.d4_wincats:
            has_src = (c_sub == 8) | (c_sub == DISK_THINK_SRC) | (c_sub == DISK_HYG_THINK_SRC)
            if np.any(has_src):
                last_i_arg = np.full(U, -1, dtype=np.int64)
                np.maximum.at(last_i_arg, inv_arg, i_arg)
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                keep = np.zeros(m, dtype=bool)
                if len(q_c) > 0:
                    vqc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    keep[vqc] = True
                    keep[vqc + 1] = True
                drop = has_src & (~keep)
                if np.any(drop):
                    c_sub[drop & (c_sub == 8)] = 0
                    c_sub[drop & (c_sub == DISK_THINK_SRC)] = 3
                    c_sub[drop & (c_sub == DISK_HYG_THINK_SRC)] = CAT_HYG_THINK
                c_sub[(c_sub == DISK_THINK_SRC) | (c_sub == DISK_HYG_THINK_SRC)] = 8
            if m < take:
                sub_tail = seg_c[m:]
                sub_tail[(sub_tail == DISK_THINK_SRC) | (sub_tail == DISK_HYG_THINK_SRC)] = 8

    def _apply_crop_warm(self, seg_t: np.ndarray, seg_c: np.ndarray, a: int, take: int) -> None:
        if a <= 0 or self.crop_warm <= 0 or take <= 1:
            return
        if not self.crop_warm_args_only:
            # D5b (`#6465da3`): all-category cold-start mask `seg_c[1 : 1 + min(take - 1, crop_warm)] = CAT_MASKED`
            seg_c[1 : 1 + min(take - 1, self.crop_warm)] = CAT_MASKED
            return
        warm_hi = min(take, self.crop_warm)
        if warm_hi <= 1:
            return
        sub_c = seg_c[1:warm_hi]
        sub_c[(sub_c != 6) & (sub_c != 7)] = CAT_MASKED
        if self.tc_open_id is not None and self.tc_close_id is not None:
            sub_t = seg_t[:warm_hi]
            opens = np.flatnonzero(sub_t == self.tc_open_id)
            closes = np.flatnonzero(sub_t == self.tc_close_id)
            first_open = int(opens[0]) if len(opens) > 0 else warm_hi
            first_close = int(closes[0]) if len(closes) > 0 else -1
            if (first_close >= 0 and first_close < first_open) or len(opens) == 0:
                cut = min(warm_hi, (first_close + 1) if first_close >= 0 else warm_hi)
                if cut > 1:
                    seg_c[1:cut] = CAT_MASKED

    def window(self, w: int) -> tuple[np.ndarray, np.ndarray]:
        out_t = np.empty(self.T, dtype=np.int64)
        out_c = np.empty(self.T, dtype=np.uint8)
        need_post = self.d4_wincats or self.win_copy_fix or (self.crop_warm > 0)
        if self.doc_pack:
            assert self.win_off is not None and self.seg_k is not None and self.seg_a is not None and self.seg_len is not None
            p0 = int(self.win_off[w])
            p1 = int(self.win_off[w + 1])
            pos = 0
            for p in range(p0, p1):
                k = int(self.seg_k[p])
                a = int(self.seg_a[p])
                ln = int(self.seg_len[p])
                s0 = int(self.start[k]) + a
                sk = int(self.src[k])
                seg_t = out_t[pos : pos + ln]
                seg_c = out_c[pos : pos + ln]
                seg_t[:] = self.toks[sk][s0 : s0 + ln]
                seg_c[:] = self.cats[sk][s0 : s0 + ln]
                if need_post:
                    self._recalibrate_segment_cats(seg_t, seg_c, a, ln, int(self.len[k]))
                    self._apply_crop_warm(seg_t, seg_c, a, ln)
                pos += ln
            if pos < self.T:
                if pos > 0 and int(out_t[pos - 1]) != self.eos_id:
                    out_t[pos] = self.eos_id
                    out_c[pos] = CAT_PAD
                    pos += 1
                if pos < self.T:
                    out_t[pos : self.T] = self.bos_id
                    out_c[pos : self.T] = CAT_PAD
            return out_t, out_c

        assert self.cum is not None
        lo, hi = w * self.T, (w + 1) * self.T
        k = int(np.searchsorted(self.cum, lo, "right")) - 1
        pos = lo
        first_seg = True
        while pos < hi:
            a = pos - int(self.cum[k])
            full_L = int(self.len[k])
            take = min(full_L - a, hi - pos)
            s0 = int(self.start[k] + a)
            sk = int(self.src[k])
            dst0 = pos - lo
            seg_t = out_t[dst0 : dst0 + take]
            seg_c = out_c[dst0 : dst0 + take]
            seg_t[:] = self.toks[sk][s0 : s0 + take]
            seg_c[:] = self.cats[sk][s0 : s0 + take]
            if need_post:
                self._recalibrate_segment_cats(seg_t, seg_c, a, take, full_L)
                if first_seg:
                    self._apply_crop_warm(seg_t, seg_c, a, take)
            first_seg = False
            pos += take
            k += 1
        return out_t, out_c


def build_sandbox_frac_store(
    data_dir: str,
    out_dir: str,
    seed: int,
    frac: float,
    T: int,
    B: int,
    rank: int,
    world: int,
    use_ddp: bool,
    is_cpu_only: bool = False,
    stage12_hygiene: bool = False,
    win_copy_fix: bool = False,
    d4_wincats: bool = False,
    crop_warm: int = 0,
    crop_warm_args_only: bool = True,
    doc_pack: bool = False,
    snake_qfix: bool = False,
    d8_sysmacro: bool = False,
    homoconj_bpe: bool = False,
    smem_49k: bool = False,
    d1_res1: bool = False,
    force_include_extra: bool = False,
    d_ust: bool = False,
    pretc_think: bool = False,
):
    """Fits `CopyTikTok` (`seed=0`) and builds the bit-exact `FRAC` mmap store across all DDP ranks."""
    import model as M
    import torch.distributed as dist

    if not (0.0 < frac <= 1.0):
        raise ValueError(f"FRAC must satisfy 0 < FRAC <= 1.0, got {frac}")

    t0 = time.perf_counter()
    train_dir = os.path.join(data_dir, "train")
    tok_json = resolve_tokenizer_json(data_dir)
    ctok_out_path = os.path.join(out_dir, "custom_tok.json")

    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    eff_frac = min(frac, 0.02) if (is_smoke_lane and frac > 0.02) else frac
    sources = discover_all_sources(train_dir, include_extra=(force_include_extra or not is_cpu_only))
    src_counts = [int(s["sessions"]) for s in sources]
    N_sess = int(sum(src_counts))
    perm = np.random.default_rng(int(seed)).permutation(N_sess)
    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
    tok_pat_str = ISO_SNAKE_QFIX_PAT if snake_qfix else None
    tok_target_vocab = 49152 if smem_49k else 32768
    tok_vocab_align = 2048 if smem_49k else 128
    ust_fit_s = 0.0
    ust_aligned_sources = 0

    # Fast single-process path for CPU preflight (`preflight.py`, `include_extra=False`)
    if is_cpu_only and not use_ddp and not force_include_extra:
        k_sess = min(N_sess, max(64, int(B) * 8))
        k_cand = k_sess
        ust_pool = False
        need_pool = bool(d1_res1)
        sel_base = perm[:k_sess]
        sel_cand = perm[:k_cand]
        per_source_plan: list[tuple[np.ndarray, np.ndarray]] = []
        for s in sources:
            sk = int(s["sk"])
            g0, g1 = int(g_bounds[sk]), int(g_bounds[sk + 1])
            sel_src = (sel_cand if bool(s["has_res1"]) else sel_base) if d1_res1 else sel_base
            mask = (sel_src >= g0) & (sel_src < g1)
            perm_pos = np.flatnonzero(mask)
            local_idx = sel_src[perm_pos] - g0
            order = np.argsort(local_idx, kind="mergesort")
            sorted_lines = local_idx[order].astype(np.int64)
            perm_pos_sorted = perm_pos[order].astype(np.int64)
            per_source_plan.append((perm_pos_sorted, sorted_lines))

        os.makedirs(out_dir, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
        canon_lut_path = os.path.join(tmp_dir, "canon_lut.npy")
        ust_specs_path = os.path.join(tmp_dir, "ust_specs.json")
        t_fit = time.perf_counter()
        src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
        n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
        src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
        src_dec = SourceDecoder(tok_json)
        ctok = fit_copy_tokenizer(
            src_toks,
            src_offs,
            src_dec,
            target_vocab=tok_target_vocab,
            fit_docs=256,
            seed=0,
            pat_str=tok_pat_str,
            slice_toks=4096,
            max_mb=48.0,
            tc_frac=(0.60 if homoconj_bpe else 0.10),
            conj_frac=(0.30 if homoconj_bpe else 0.0),
            rr_tc=bool(homoconj_bpe),
            extra_gz_paths=[],
            d8_sysmacro=bool(d8_sysmacro),
            vocab_align=tok_vocab_align,
        )
        _, _, canon_lut_r0, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        np.save(canon_lut_path, canon_lut_r0)
        ctok.save(ctok_out_path)
        fit_s = round(time.perf_counter() - t_fit, 2)
        if d_ust:
            t_ust = time.perf_counter()
            ust_specs = _fit_all_ust_specs(
                train_dir=train_dir,
                sources=sources,
                src_toks=src_toks,
                src_offs=src_offs,
                src_dec=src_dec,
                is_cpu_only=True,
            )
            with open(ust_specs_path, "w", encoding="utf-8") as f_ust:
                json.dump(ust_specs, f_ust)
            ust_fit_s = round(time.perf_counter() - t_ust, 2)
            ust_aligned_sources = sum(1 for k in ust_specs if not str(k).startswith("_"))
        all_stats = []
        for s in sources:
            sk = int(s["sk"])
            ppos_sk, sorted_lines = per_source_plan[sk]
            if sk == 0 and len(sorted_lines) > 0:
                np.save(os.path.join(tmp_dir, "want_00.npy"), sorted_lines)
            all_stats.append(_encode_one_source_task({
                **s,
                "ctok_path": ctok_out_path,
                "ctok_obj": ctok,
                "tok_json": tok_json,
                "tmp_dir": tmp_dir,
                "sorted_lines": sorted_lines,
                "perm_pos_sorted": ppos_sk,
                "d1_res1": bool(d1_res1),
                "d_ust": bool(d_ust),
                "need_pool": bool(need_pool),
                "ust_specs_path": ust_specs_path,
                "pretc_think": bool(pretc_think),
                "k_sess_base": int(k_sess),
                "stage12_hygiene": bool(stage12_hygiene),
                "d4_wincats": bool(d4_wincats),
            }))
    else:
        # Broadcast `tmp_dir` (and optional ~0.5s runtime UST specs) so Ranks 1..world-1 start streaming `.jsonl.gz`
        # via C++ `pyarrow.input_stream` while Rank 0 fits `CopyTikTok`.
        src_offs_r0 = None
        src_toks_r0 = None
        src_dec_r0 = None
        if rank == 0:
            os.makedirs(out_dir, exist_ok=True)
            if os.path.exists(ctok_out_path):
                os.unlink(ctok_out_path)
            tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
            chunks_dir = os.path.join(tmp_dir, "chunks")
            os.makedirs(chunks_dir, exist_ok=True)
            ust_specs_path = os.path.join(tmp_dir, "ust_specs.json")
            if d_ust:
                t_ust = time.perf_counter()
                src_offs_r0 = np.load(os.path.join(train_dir, "offsets.npy"))
                n_tr_toks_r0 = int(src_offs_r0[-1, 1]) if len(src_offs_r0) > 0 else 0
                src_toks_r0 = (
                    np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks_r0,))
                    if n_tr_toks_r0 > 0
                    else np.zeros(0, dtype=np.uint32)
                )
                src_dec_r0 = SourceDecoder(tok_json)
                ust_specs = _fit_all_ust_specs(
                    train_dir=train_dir,
                    sources=sources,
                    src_toks=src_toks_r0,
                    src_offs=src_offs_r0,
                    src_dec=src_dec_r0,
                    is_cpu_only=(is_cpu_only and not force_include_extra),
                )
                ust_tmp_p = ust_specs_path + ".tmp"
                with open(ust_tmp_p, "w", encoding="utf-8") as f_ust:
                    json.dump(ust_specs, f_ust)
                os.replace(ust_tmp_p, ust_specs_path)
                ust_fit_s = round(time.perf_counter() - t_ust, 2)
                ust_aligned_sources = sum(1 for k in ust_specs if not str(k).startswith("_"))
            init_bcast = [tmp_dir, ust_fit_s, ust_aligned_sources]
        else:
            init_bcast = [None, 0.0, 0]

        if use_ddp:
            dist.broadcast_object_list(init_bcast, src=0)
        tmp_dir = str(init_bcast[0])
        ust_fit_s = float(init_bcast[1])
        ust_aligned_sources = int(init_bcast[2])
        ust_specs_path = os.path.join(tmp_dir, "ust_specs.json")
        chunks_dir = os.path.join(tmp_dir, "chunks")
        abort_flag = os.path.join(chunks_dir, "abort.flag")
        canon_lut_path = os.path.join(tmp_dir, "canon_lut.npy")

        if is_cpu_only and not force_include_extra:
            k_sess = min(N_sess, max(64, int(B) * 8))
            k_cand = k_sess
            ust_pool = False
        else:
            k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))
            ust_pool = bool(d_ust and ust_aligned_sources > 0)
            if d1_res1:
                n_d1_est = max(1, sum(int(s["resolved_est"]) for s in sources))
                f_d1 = n_d1_est / float(N_sess)
                mult_cand = 1.46 if ust_pool else 1.35
                cand_frac = min(1.0, mult_cand * ((k_sess + 64.0) / float(N_sess)) / f_d1)
                k_cand = max(k_sess, min(N_sess, int(round(cand_frac * N_sess))))
            elif ust_pool:
                k_cand = max(k_sess, min(N_sess, int(round(1.08 * k_sess)) + 64))
            else:
                k_cand = k_sess
        need_pool = bool(d1_res1 or ust_pool)
        sel_base = perm[:k_sess]
        sel_cand = perm[:k_cand]

        per_source_plan = []
        for s in sources:
            sk = int(s["sk"])
            g0, g1 = int(g_bounds[sk]), int(g_bounds[sk + 1])
            sel_src = (sel_cand if bool(s["has_res1"]) else sel_base) if d1_res1 else (sel_cand if ust_pool else sel_base)
            mask = (sel_src >= g0) & (sel_src < g1)
            perm_pos = np.flatnonzero(mask)
            local_idx = sel_src[perm_pos] - g0
            order = np.argsort(local_idx, kind="mergesort")
            sorted_lines = local_idx[order].astype(np.int64)
            perm_pos_sorted = perm_pos[order].astype(np.int64)
            per_source_plan.append((perm_pos_sorted, sorted_lines))

        # Partition non-empty `.jsonl.gz` sources across `gz_ranks` by compressed byte size (LPT)
        gz_ranks = list(range(1, world)) if world > 1 else [0]
        rank_loads = {r: 0 for r in gz_ranks}
        rank_gz_tasks: dict[int, list[dict]] = {r: [] for r in gz_ranks}
        gz_sources_nonempty = [
            s for s in sources
            if s["kind"] == "gz" and len(per_source_plan[int(s["sk"])][1]) > 0
        ]
        for s in sorted(gz_sources_nonempty, key=lambda x: int(x["size_bytes"]), reverse=True):
            sk = int(s["sk"])
            best_r = min(gz_ranks, key=lambda r: rank_loads[r])
            rank_gz_tasks[best_r].append({
                "sk": sk,
                "name": s["name"],
                "gz_path": s["gz_path"],
                "chunks_dir": chunks_dir,
                "tmp_dir": tmp_dir,
                "abort_flag": abort_flag,
                "sorted_lines": per_source_plan[sk][1],
                "perm_pos_sorted": per_source_plan[sk][0],
                "d1_res1": bool(d1_res1),
                "d_ust": bool(ust_pool),
                "need_pool": bool(need_pool),
                "k_sess_base": int(k_sess),
            })
            rank_loads[best_r] += int(s["size_bytes"])

        bin_source = next((s for s in sources if s["kind"] == "bin"), None)
        bin_info = None
        has_bin_chunks = False
        if bin_source is not None:
            sk0 = int(bin_source["sk"])
            sl0 = per_source_plan[sk0][1]
            want0_npy = os.path.join(tmp_dir, f"want_{sk0:02d}.npy")
            ppos0_npy = os.path.join(tmp_dir, f"ppos_{sk0:02d}.npy")
            if len(sl0) > 0:
                has_bin_chunks = True
                bin_info = {
                    "tokens_bin": bin_source["tokens_bin"],
                    "offsets_npy": bin_source["offsets_npy"],
                    "want_npy": want0_npy,
                    "ppos_npy": ppos0_npy,
                }

        prod_done_flags: list[str] = []
        if has_bin_chunks:
            prod_done_flags.append(os.path.join(chunks_dir, "prod_bin.done"))
        for r in gz_ranks:
            if rank_gz_tasks[r]:
                prod_done_flags.append(os.path.join(chunks_dir, f"prod_gz_{r}.done"))

        total_cores = max(
            4,
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 16),
        )
        cores_per_rank = max(2, total_cores // max(1, world))
        gz_handles: list[tuple[subprocess.Popen, str, str]] = []
        enc_handles: list[tuple[subprocess.Popen, str, str]] = []
        fit_s = 0.0
        my_gz_stats: list[dict] = []

        try:
            # Start `.jsonl.gz` streaming workers immediately on `gz_ranks` (`1..world-1` when `world > 1`)
            my_gz_list = rank_gz_tasks.get(rank, [])
            if my_gz_list and world > 1:
                gz_workers = min(len(my_gz_list), max(1, cores_per_rank // 2))
                for gw_i in range(gz_workers):
                    gz_handles.append(
                        _spawn_clean_worker("gz_batch", my_gz_list[gw_i::gz_workers], chunks_dir, f"gz_r{rank}_{gw_i}")
                    )

            if rank == 0:
                # Publish `sk=0` (`train/tokens.bin`) chunk metadata (< 5 ms), then fit `CopyTikTok`
                if has_bin_chunks and bin_source is not None:
                    sk0 = int(bin_source["sk"])
                    pp0, sl0 = per_source_plan[sk0]
                    np.save(os.path.join(tmp_dir, f"want_{sk0:02d}.npy"), sl0)
                    if need_pool:
                        np.save(os.path.join(tmp_dir, f"ppos_{sk0:02d}.npy"), pp0)
                    n0 = len(sl0)
                    n_c0 = (n0 + _CHUNK_DOCS - 1) // _CHUNK_DOCS
                    for cid in range(n_c0):
                        lo_k = cid * _CHUNK_DOCS
                        hi_k = min(n0, (cid + 1) * _CHUNK_DOCS)
                        tmp_bm = os.path.join(chunks_dir, f"tmp_{sk0:02d}_{cid:05d}.binmeta")
                        rdy_bm = os.path.join(chunks_dir, f"rdy_{sk0:02d}_{cid:05d}.binmeta")
                        with open(tmp_bm, "wb") as bf:
                            bf.write(np.array([lo_k, hi_k], dtype=np.int32).tobytes())
                        os.replace(tmp_bm, rdy_bm)
                    open(os.path.join(chunks_dir, "prod_bin.done"), "wb").close()

                t_fit = time.perf_counter()
                src_offs = src_offs_r0 if src_offs_r0 is not None else np.load(os.path.join(train_dir, "offsets.npy"))
                n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
                src_toks = (
                    src_toks_r0
                    if src_toks_r0 is not None
                    else (
                        np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
                        if n_tr_toks > 0
                        else np.zeros(0, dtype=np.uint32)
                    )
                )
                src_dec = src_dec_r0 if src_dec_r0 is not None else SourceDecoder(tok_json)
                if is_cpu_only and not force_include_extra:
                    extra_gz_p = []
                elif d8_sysmacro:
                    extra_gz_p = [str(s["gz_path"]) for s in sources if s.get("gz_path")]
                else:
                    extra_gz_p = discover_schema_matched_extra_gz(train_dir)
                fit_docs = 256 if is_cpu_only else 2800
                ctok_r0 = fit_copy_tokenizer(
                    src_toks,
                    src_offs,
                    src_dec,
                    target_vocab=tok_target_vocab,
                    fit_docs=fit_docs,
                    seed=0,
                    pat_str=tok_pat_str,
                    slice_toks=4096,
                    max_mb=48.0,
                    tc_frac=(0.60 if homoconj_bpe else 0.10),
                    conj_frac=(0.30 if homoconj_bpe else 0.0),
                    rr_tc=bool(homoconj_bpe),
                    extra_gz_paths=extra_gz_p,
                    d8_sysmacro=bool(d8_sysmacro),
                    vocab_align=tok_vocab_align,
                )
                _, _, canon_lut_r0, _ = M.build_transducer_conjugate_tables(ctok_r0, ctok_r0.vocab_size)
                canon_tmp_p = os.path.join(tmp_dir, "canon_lut.tmp.npy")
                np.save(canon_tmp_p, canon_lut_r0)
                os.replace(canon_tmp_p, canon_lut_path)
                ctok_tmp_p = ctok_out_path + ".tmp"
                ctok_r0.save(ctok_tmp_p)
                os.replace(ctok_tmp_p, ctok_out_path)
                fit_s = round(time.perf_counter() - t_fit, 2)

                # Standalone `world == 1` starts `.jsonl.gz` readers right after `fit_copy_tokenizer`
                if my_gz_list and world == 1:
                    gz_workers = min(len(my_gz_list), max(1, min(4, cores_per_rank // 2)))
                    for gw_i in range(gz_workers):
                        gz_handles.append(
                            _spawn_clean_worker("gz_batch", my_gz_list[gw_i::gz_workers], chunks_dir, f"gz_r{rank}_{gw_i}")
                        )

                enc_workers = min(4, max(1, (cores_per_rank - (2 if my_gz_list else 0)) // 2))
                for w_i in range(enc_workers):
                    enc_handles.append(_spawn_clean_worker(
                        "enc",
                        {
                            "worker_uid": rank * 16 + w_i,
                            "ctok_path": ctok_out_path,
                            "canon_lut_path": canon_lut_path,
                            "tok_json": tok_json,
                            "chunks_dir": chunks_dir,
                            "prod_done_flags": prod_done_flags,
                            "abort_flag": abort_flag,
                            "bin_info": bin_info,
                            "d1_res1": bool(d1_res1),
                            "d_ust": bool(d_ust),
                            "ust_specs_path": ust_specs_path,
                            "pretc_think": bool(pretc_think),
                            "k_sess_base": int(k_sess),
                            "stage12_hygiene": bool(stage12_hygiene),
                            "d4_wincats": bool(d4_wincats),
                        },
                        chunks_dir,
                        f"enc_r{rank}_{w_i}",
                    ))
            else:
                # Pre-spawn persistent encode+tag workers on Ranks 1..world-1 while Rank 0 fits `CopyTikTok`
                enc_workers = min(4, max(1, (cores_per_rank - (2 if my_gz_list else 0)) // 2))
                for w_i in range(enc_workers):
                    enc_handles.append(_spawn_clean_worker(
                        "enc",
                        {
                            "worker_uid": rank * 16 + w_i,
                            "ctok_path": ctok_out_path,
                            "canon_lut_path": canon_lut_path,
                            "tok_json": tok_json,
                            "chunks_dir": chunks_dir,
                            "prod_done_flags": prod_done_flags,
                            "abort_flag": abort_flag,
                            "bin_info": bin_info,
                            "d1_res1": bool(d1_res1),
                            "d_ust": bool(d_ust),
                            "ust_specs_path": ust_specs_path,
                            "pretc_think": bool(pretc_think),
                            "k_sess_base": int(k_sess),
                            "stage12_hygiene": bool(stage12_hygiene),
                            "d4_wincats": bool(d4_wincats),
                        },
                        chunks_dir,
                        f"enc_r{rank}_{w_i}",
                    ))
                while not os.path.isfile(ctok_out_path):
                    if os.path.exists(abort_flag):
                        raise RuntimeError("Aborted while waiting for CopyTikTok on rank 0")
                    for gh in gz_handles:
                        rc = gh[0].poll()
                        if rc is not None and rc != 0:
                            raise RuntimeError(f"gz worker ({gh[2]}) failed early with exit code {rc}")
                    time.sleep(0.05)

            ctok = M.CopyTikTok.load(ctok_out_path)

            if my_gz_list:
                for gh in gz_handles:
                    my_gz_stats.extend(_join_clean_worker(gh))
                open(os.path.join(chunks_dir, f"prod_gz_{rank}.done"), "wb").close()

            for eh in enc_handles:
                _join_clean_worker(eh)
        except Exception:
            try:
                open(abort_flag, "wb").close()
            except OSError:
                pass
            raise
        finally:
            for h in gz_handles + enc_handles:
                if h[0].poll() is None:
                    try:
                        h[0].terminate()
                        h[0].wait(timeout=5.0)
                    except Exception:
                        try:
                            h[0].kill()
                        except Exception:
                            pass

        if use_ddp:
            fit_bcast = [fit_s]
            dist.broadcast_object_list(fit_bcast, src=0)
            fit_s = float(fit_bcast[0])
            gathered_gz: list[list[dict]] = [[] for _ in range(world)]
            dist.all_gather_object(gathered_gz, my_gz_stats)
            flat_gz = [x for sub_l in gathered_gz for x in sub_l]
            dist.barrier()
        else:
            flat_gz = list(my_gz_stats)

        gz_stats_map = {int(x["sk"]): float(x["gz_s"]) for x in flat_gz}
        gz_chunks_map = {int(x["sk"]): int(x["chunks"]) for x in flat_gz}
        gz_docs_map = {int(x["sk"]): int(x["docs"]) for x in flat_gz}

        # Stage 3: Parallel `os.sendfile` assembly of `src_{sk:02d}.{u16,u8,offs.npy}` across all ranks
        my_sk_stats: list[dict] = []
        for s in sources:
            sk = int(s["sk"])
            if sk % world != rank:
                continue
            t_asm = time.perf_counter()
            n_want = len(per_source_plan[sk][1])
            u16_path = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
            u8_path = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
            offs_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy")
            if n_want == 0:
                open(u16_path, "wb").close()
                open(u8_path, "wb").close()
                np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
                if need_pool and s["kind"] == "gz":
                    ppos_empty = os.path.join(tmp_dir, f"src_{sk:02d}.ppos.npy")
                    if not os.path.isfile(ppos_empty):
                        np.save(ppos_empty, np.zeros(0, dtype=np.int64))
                my_sk_stats.append({"sk": sk, "name": s["name"], "docs": 0, "tokens": 0, "base_tokens": 0, "elapsed_s": 0.0})
                continue

            if s["kind"] == "bin":
                n_c = (n_want + _CHUNK_DOCS - 1) // _CHUNK_DOCS
                expected_kept = n_want
            else:
                n_c = gz_chunks_map.get(sk, (n_want + _CHUNK_DOCS - 1) // _CHUNK_DOCS)
                expected_kept = gz_docs_map.get(sk, n_want) if need_pool else n_want

            if n_c == 0:
                open(u16_path, "wb").close()
                open(u8_path, "wb").close()
                np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
                my_sk_stats.append({
                    "sk": sk, "name": s["name"], "docs": 0, "tokens": 0, "base_tokens": 0,
                    "elapsed_s": round(gz_stats_map.get(sk, 0.0) + (time.perf_counter() - t_asm), 2),
                })
                continue

            u16_parts = [os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.u16") for cid in range(n_c)]
            u8_parts = [os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.u8") for cid in range(n_c)]
            len_parts = [os.path.join(chunks_dir, f"enc_{sk:02d}_{cid:05d}.len.npy") for cid in range(n_c)]

            lens_list = []
            base_tok_sk = 0
            for lp in len_parts:
                if not os.path.isfile(lp):
                    raise RuntimeError(f"Missing encoded chunk length file: {lp}")
                arr_lp = np.load(lp)
                base_tok_sk += int(arr_lp[0])
                if len(arr_lp) > 1:
                    lens_list.append(arr_lp[1:])
                try:
                    os.unlink(lp)
                except OSError:
                    pass
            lens = np.concatenate(lens_list) if lens_list else np.zeros(0, dtype=np.int64)
            if len(lens) != expected_kept:
                raise RuntimeError(f"Source {s['name']} doc count mismatch: expected {expected_kept}, got {len(lens)}")

            _concat_files_fast(u16_path, u16_parts, unlink_parts=True)
            _concat_files_fast(u8_path, u8_parts, unlink_parts=True)

            if len(lens) == 0:
                np.save(offs_out_path, np.zeros((0, 2), dtype=np.int64))
                tok_sum_sk = 0
            else:
                ends = np.cumsum(lens, dtype=np.int64)
                starts = np.empty_like(ends)
                starts[0] = 0
                if len(ends) > 1:
                    starts[1:] = ends[:-1]
                np.save(offs_out_path, np.stack([starts, ends], axis=1))
                tok_sum_sk = int(ends[-1])
            my_sk_stats.append({
                "sk": sk,
                "name": s["name"],
                "docs": int(len(lens)),
                "tokens": tok_sum_sk,
                "base_tokens": int(base_tok_sk),
                "elapsed_s": round(gz_stats_map.get(sk, 0.0) + (time.perf_counter() - t_asm), 2),
            })

        if use_ddp:
            gathered_stats: list[list[dict]] = [[] for _ in range(world)]
            dist.all_gather_object(gathered_stats, my_sk_stats)
            all_stats = [x for sub_l in gathered_stats for x in sub_l]
            dist.barrier()
        else:
            all_stats = my_sk_stats

        if rank == 0:
            shutil.rmtree(chunks_dir, ignore_errors=True)
        if use_ddp:
            dist.barrier()

    all_stats.sort(key=lambda x: int(x["sk"]))
    tok_mmaps: list[np.ndarray] = []
    cat_mmaps: list[np.ndarray] = []

    if need_pool:
        target_tokens = sum(int(x.get("base_tokens", 0)) for x in all_stats)
        pool_ppos_parts: list[np.ndarray] = []
        pool_src_parts: list[np.ndarray] = []
        pool_start_parts: list[np.ndarray] = []
        pool_len_parts: list[np.ndarray] = []
        for sk, (perm_pos_sorted, _) in enumerate(per_source_plan):
            offs_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
            u16_p = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
            u8_p = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
            if len(offs_sk) == 0:
                tok_mmaps.append(np.zeros(0, dtype=np.uint16))
                cat_mmaps.append(np.zeros(0, dtype=np.uint8))
                continue
            n_t = int(offs_sk[-1, 1])
            tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
            cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))
            ppos_sk = (
                perm_pos_sorted
                if sources[sk]["kind"] == "bin"
                else np.load(os.path.join(tmp_dir, f"src_{sk:02d}.ppos.npy"))
            )
            n_d = len(offs_sk)
            pool_ppos_parts.append(ppos_sk)
            pool_src_parts.append(np.full(n_d, sk, dtype=np.int16))
            pool_start_parts.append(offs_sk[:, 0])
            pool_len_parts.append(offs_sk[:, 1] - offs_sk[:, 0])

        if not pool_ppos_parts:
            raise RuntimeError("Candidate pool produced zero eligible sessions across all sources")
        pool_ppos = np.concatenate(pool_ppos_parts)
        ord_pool = np.argsort(pool_ppos, kind="mergesort")
        pool_src = np.concatenate(pool_src_parts)[ord_pool]
        pool_start = np.concatenate(pool_start_parts)[ord_pool]
        pool_len = np.concatenate(pool_len_parts)[ord_pool]
        pool_tokens = int(pool_len.sum())
        if pool_tokens <= 0:
            raise RuntimeError("Candidate pool produced zero tokens")

        src_epochs = [pool_src]
        start_epochs = [pool_start]
        len_epochs = [pool_len]
        acc_tokens = pool_tokens
        ep = 1
        n_pool = len(pool_len)
        while acc_tokens < target_tokens:
            ep_ord = np.random.default_rng(int(seed) + 10007 * ep).permutation(n_pool)
            src_epochs.append(pool_src[ep_ord])
            start_epochs.append(pool_start[ep_ord])
            len_epochs.append(pool_len[ep_ord])
            acc_tokens += pool_tokens
            ep += 1

        seq_src = np.concatenate(src_epochs) if len(src_epochs) > 1 else pool_src
        seq_start = np.concatenate(start_epochs) if len(start_epochs) > 1 else pool_start
        seq_len = np.concatenate(len_epochs) if len(len_epochs) > 1 else pool_len

        if target_tokens > 0:
            cum_seq = np.cumsum(seq_len, dtype=np.int64)
            n_need = int(np.searchsorted(cum_seq, target_tokens, side="left")) + 1
            stream_src = seq_src[:n_need].copy()
            stream_start = seq_start[:n_need].copy()
            stream_len = seq_len[:n_need].copy()
            overshoot = int(cum_seq[n_need - 1]) - target_tokens
            if overshoot > 0:
                stream_len[-1] -= overshoot
        else:
            stream_src = seq_src
            stream_start = seq_start
            stream_len = seq_len
    else:
        stream_start = np.empty(k_sess, dtype=np.int64)
        stream_len = np.empty(k_sess, dtype=np.int64)
        stream_src = np.empty(k_sess, dtype=np.int16)

        for sk, (perm_pos_sorted, _) in enumerate(per_source_plan):
            offs_sk = np.load(os.path.join(tmp_dir, f"src_{sk:02d}.offs.npy"))
            u16_p = os.path.join(tmp_dir, f"src_{sk:02d}.u16")
            u8_p = os.path.join(tmp_dir, f"src_{sk:02d}.u8")
            if len(offs_sk) == 0:
                tok_mmaps.append(np.zeros(0, dtype=np.uint16))
                cat_mmaps.append(np.zeros(0, dtype=np.uint8))
                continue
            n_t = int(offs_sk[-1, 1])
            tok_mmaps.append(np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_t,)))
            cat_mmaps.append(np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_t,)))
            stream_src[perm_pos_sorted] = sk
            stream_start[perm_pos_sorted] = offs_sk[:, 0]
            stream_len[perm_pos_sorted] = offs_sk[:, 1] - offs_sk[:, 0]

    canon_lut_stream = np.load(canon_lut_path) if (d4_wincats or win_copy_fix) else None
    stream = FracInklingStream(
        tok_mmaps=tok_mmaps,
        cat_mmaps=cat_mmaps,
        start=stream_start,
        length=stream_len,
        src=stream_src,
        T=T,
        total_universe_sessions=N_sess,
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        canon_lut=canon_lut_stream,
        win_copy_fix=bool(win_copy_fix),
        d4_wincats=bool(d4_wincats),
        crop_warm=int(crop_warm),
        crop_warm_args_only=bool(crop_warm_args_only),
        tc_open_id=ctok.token_to_id("<tool_call>"),
        tc_close_id=ctok.token_to_id("</tool_call>"),
        doc_pack=bool(doc_pack),
        pack_seed=int(seed),
    )
    prep_info = {
        "frac_requested": float(frac),
        "frac_effective": float(eff_frac),
        "smoke_lane": bool(is_smoke_lane),
        "d1_res1": bool(d1_res1),
        "smem_49k": bool(smem_49k),
        "vocab_size": int(ctok.vocab_size),
        "d_ust": bool(d_ust),
        "ust_aligned_sources": int(ust_aligned_sources),
        "ust_fit_s": float(ust_fit_s),
        "pretc_think": bool(pretc_think),
        "sources_count": len(sources),
        "source_names": [s["name"] for s in sources],
        "universe_sessions": N_sess,
        "selected_sessions": stream.sessions,
        "selected_tokens": stream.tokens,
        "windows": stream.n,
        "fit_tok_s": fit_s,
        "prep_total_s": round(time.perf_counter() - t0, 2),
        "slowest_source_s": max((float(x["elapsed_s"]) for x in all_stats), default=0.0),
        "tmp_dir": tmp_dir,
    }
    return ctok, ctok_out_path, stream, tmp_dir, prep_info


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--dataprep-worker":
    _ensure_pyarrow()
    _mode, _cfg_p, _out_p = sys.argv[2], sys.argv[3], sys.argv[4]
    with open(_cfg_p, "rb") as _f:
        _payload = pickle.load(_f)
    if _mode == "gz_batch":
        _res = _extract_gz_tasks_batch(_payload)
    elif _mode == "enc":
        _res = _encode_worker_loop(_payload)
    else:
        raise ValueError(f"Unknown dataprep worker mode: {_mode}")
    _tmp_o = _out_p + ".tmp"
    with open(_tmp_o, "wb") as _f:
        pickle.dump(_res, _f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(_tmp_o, _out_p)
    sys.exit(0)


