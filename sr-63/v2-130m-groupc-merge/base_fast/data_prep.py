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
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

import source_bytes as SB

from typing import TYPE_CHECKING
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
    ):
        self.stage12_hygiene = bool(stage12_hygiene)
        self.encode_think_src_disk = bool(encode_think_src_disk)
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
            sc_mask = np.zeros(n_bt, dtype=bool)

            th_end_s = _RE_TH_END.search
            tc_open_s = _RE_TC_OPEN.search
            tool_fi = TOOL_B.finditer
            args_fi = ARGS_B.finditer

            for t_lo, t_hi, cs, be in turn_tok_bounds:
                b0 = int(tok_offs[t_lo])
                b1 = int(tok_offs[t_hi])
                if b1 <= b0:
                    continue
                pos = b0
                if raw_view[pos] == 10:
                    pos += 1
                if b1 - pos >= 7 and raw_view[pos : pos + 7] == b"<think>":
                    m_end = th_end_s(raw_view, pos + 7, b1)
                    pos = m_end.end() if m_end is not None else b1
                if pos > b0:
                    think_s.append(b0)
                    think_e.append(pos)
                if pos < b1:
                    m_tc = tc_open_s(raw_view, pos, b1)
                    if m_tc is not None:
                        tc0 = m_tc.start()
                        sc_mask[t_lo:t_hi] = valid_all[t_lo:t_hi] & (last_b_all[t_lo:t_hi] >= pos)
                        for m in tool_fi(raw_view, tc0, b1):
                            tc_s.append(m.start())
                            tc_e.append(m.end())
                        for m in args_fi(raw_view, tc0, b1):
                            arg_s.append(m.start(1))
                            arg_e.append(m.end(1))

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


def _read_raw_chunk(path: str) -> list[tuple[str, bool, bool, bool, bool]]:
    with open(path, "rb") as f:
        buf = f.read()
    m = int(np.frombuffer(buf, dtype=np.int32, count=1)[0])
    lens = np.frombuffer(buf, dtype=np.int32, count=m + 1)[1:]
    flags_off = 4 * (m + 1)
    flags = buf[flags_off : flags_off + m]
    pos = flags_off + m
    out: list[tuple[str, bool, bool, bool, bool]] = []
    for i in range(m):
        ln = int(lens[i])
        s = buf[pos : pos + ln].decode("utf-8", "surrogatepass")
        pos += ln
        fl = flags[i]
        out.append((s, bool(fl & 1), bool(fl & 2), bool(fl & 4), bool(fl & 8)))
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
    k_sess_base = int(task.get("k_sess_base", 0))
    sorted_lines: np.ndarray = task["sorted_lines"]
    perm_pos_sorted: np.ndarray | None = task.get("perm_pos_sorted")
    n_want = int(len(sorted_lines))
    ppos_out_path = os.path.join(tmp_dir, f"src_{sk:02d}.ppos.npy")
    if n_want == 0:
        if d1_res1:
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
                flg = 3 | (4 if keep_d1 else 0) | (8 if in_base else 0)
                cur_docs.append((body.encode("utf-8", "surrogatepass"), flg))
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

    if d1_res1:
        np.save(ppos_out_path, np.asarray(kept_ppos_list, dtype=np.int64))

    return {
        "sk": sk,
        "name": name,
        "docs": len(kept_ppos_list) if d1_res1 else n_want,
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
    tagger = ToolArgsTokenTagger(
        ctok,
        canon_lut=canon_lut,
        stage12_hygiene=bool(cfg.get("stage12_hygiene", False)),
        encode_think_src_disk=bool(cfg.get("d4_wincats", False)),
    )
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    pool = ThreadPoolExecutor(max_workers=2) if use_enc_np else None

    src_dec: SourceDecoder | None = None
    src_offs: np.ndarray | None = None
    src_toks: np.ndarray | None = None
    bin_sorted_lines: np.ndarray | None = None
    bin_ppos_sorted: np.ndarray | None = None
    d1_res1_enc = bool(cfg.get("d1_res1", False))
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
                    if d1_res1_enc and "ppos_npy" in bin_info:
                        bin_ppos_sorted = np.load(bin_info["ppos_npy"])
                with open(claimed_wrk, "rb") as bf:
                    lh = np.frombuffer(bf.read(), dtype=np.int32, count=2)
                lo_k, hi_k = int(lh[0]), int(lh[1])
                assert src_offs is not None and src_toks is not None and bin_sorted_lines is not None
                docs = []
                for k_rel, idx in enumerate(bin_sorted_lines[lo_k:hi_k]):
                    ii = int(idx)
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    in_b = (int(bin_ppos_sorted[lo_k + k_rel]) < k_sess_base_enc) if (d1_res1_enc and bin_ppos_sorted is not None) else True
                    docs.append((body, hb, he, True, in_b))
            else:
                docs = _read_raw_chunk(claimed_wrk)

            m = len(docs)
            bodies = [d[0] for d in docs]
            if pool is not None and m >= 8:
                enc_list = list(pool.map(ctok.encode_to_numpy, bodies))
            elif use_enc_np:
                enc_list = [ctok.encode_to_numpy(s) for s in bodies]
            else:
                enc_list = [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]

            kept_lens: list[int] = []
            base_tok_chunk = 0
            tok_parts: list[np.ndarray] = []
            cat_parts: list[np.ndarray] = []
            for ids, (_, hb, he, keep_d1, in_base) in zip(enc_list, docs):
                n_ids = int(len(ids))
                L = n_ids + int(hb) + int(he)
                if in_base:
                    base_tok_chunk += L
                if keep_d1:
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
        if d1_res1:
            np.save(ppos_out_path, np.zeros(0, dtype=np.int64))
        return {"sk": sk, "name": name, "docs": 0, "tokens": 0, "base_tokens": 0, "elapsed_s": 0.0}

    ctok = task.get("ctok_obj") or M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(
        ctok,
        stage12_hygiene=bool(task.get("stage12_hygiene", False)),
        encode_think_src_disk=bool(task.get("d4_wincats", False)),
    )
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    use_enc_np = hasattr(getattr(ctok, "_enc", None), "encode_to_numpy")
    kept_lens: list[int] = []
    kept_ppos: list[int] = []
    base_tokens = 0
    tok_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []
    buf_toks = 0
    batch_items: list[tuple[str, bool, bool, bool, bool, int]] = []
    pool = ThreadPoolExecutor(max_workers=3) if (use_enc_np and n_want >= 16) else None

    def _flush_batch(ft, fc):
        nonlocal buf_toks, base_tokens
        if not batch_items:
            return
        bodies = [b[0] for b in batch_items]
        if pool is not None:
            enc_list = list(pool.map(ctok.encode_to_numpy, bodies))
        elif use_enc_np:
            enc_list = [ctok.encode_to_numpy(s) for s in bodies]
        else:
            enc_list = [np.asarray(ctok.encode(s), dtype=np.uint16) for s in bodies]
        for ids, (_, hb, he, keep_d1, in_base, ppos) in zip(enc_list, batch_items):
            n_ids = int(len(ids))
            L = n_ids + int(hb) + int(he)
            if in_base:
                base_tokens += L
            if keep_d1:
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
                    in_base = (pp < k_sess_base) if d1_res1 else True
                    body, hb, he = src_dec.decode_body(src_toks, int(src_offs[ii, 0]), int(src_offs[ii, 1]))
                    batch_items.append((body, hb, he, True, in_base, pp))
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
                        in_base = (pp < k_sess_base) if d1_res1 else True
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
                            batch_items.append((body, True, True, keep_d1, in_base, pp))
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

    if d1_res1:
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
    if is_cpu_only and not force_include_extra:
        k_sess = min(N_sess, max(64, int(B) * 8))
        k_cand = k_sess
    else:
        k_sess = max(1, min(N_sess, int(round(eff_frac * N_sess))))
        if d1_res1:
            n_d1_est = max(1, sum(int(s["resolved_est"]) for s in sources))
            f_d1 = n_d1_est / float(N_sess)
            cand_frac = min(1.0, 1.35 * ((k_sess + 64.0) / float(N_sess)) / f_d1)
            k_cand = max(k_sess, min(N_sess, int(round(cand_frac * N_sess))))
        else:
            k_cand = k_sess
    sel_base = perm[:k_sess]
    sel_cand = perm[:k_cand]

    g_bounds = np.concatenate([[0], np.cumsum(src_counts, dtype=np.int64)])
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

    tok_pat_str = ISO_SNAKE_QFIX_PAT if snake_qfix else None
    tok_target_vocab = 49152 if smem_49k else 32768
    tok_vocab_align = 2048 if smem_49k else 128

    # Fast single-process path for CPU preflight (`preflight.py`, `include_extra=False`)
    if is_cpu_only and not use_ddp and not force_include_extra:
        os.makedirs(out_dir, exist_ok=True)
        tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
        canon_lut_path = os.path.join(tmp_dir, "canon_lut.npy")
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
                "k_sess_base": int(k_sess),
                "stage12_hygiene": bool(stage12_hygiene),
                "d4_wincats": bool(d4_wincats),
            }))
    else:
        # Broadcast `tmp_dir` immediately (`t ~ 0.02s`) so Ranks 1..world-1 start streaming `.jsonl.gz`
        # via C++ `pyarrow.input_stream` while Rank 0 fits `CopyTikTok`.
        if rank == 0:
            os.makedirs(out_dir, exist_ok=True)
            if os.path.exists(ctok_out_path):
                os.unlink(ctok_out_path)
            tmp_dir = tempfile.mkdtemp(prefix="nanotb_v2_store_")
            chunks_dir = os.path.join(tmp_dir, "chunks")
            os.makedirs(chunks_dir, exist_ok=True)
            init_bcast = [tmp_dir]
        else:
            init_bcast = [None]

        if use_ddp:
            dist.broadcast_object_list(init_bcast, src=0)
        tmp_dir = str(init_bcast[0])
        chunks_dir = os.path.join(tmp_dir, "chunks")
        abort_flag = os.path.join(chunks_dir, "abort.flag")
        canon_lut_path = os.path.join(tmp_dir, "canon_lut.npy")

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
                    if d1_res1:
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
                src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
                n_tr_toks = int(src_offs[-1, 1]) if len(src_offs) > 0 else 0
                src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r", shape=(n_tr_toks,))
                src_dec = SourceDecoder(tok_json)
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
                if d1_res1 and s["kind"] == "gz":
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
                expected_kept = gz_docs_map.get(sk, n_want) if d1_res1 else n_want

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

    if d1_res1:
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
            raise RuntimeError("D1 filter produced zero eligible sessions across all sources")
        pool_ppos = np.concatenate(pool_ppos_parts)
        ord_pool = np.argsort(pool_ppos, kind="mergesort")
        pool_src = np.concatenate(pool_src_parts)[ord_pool]
        pool_start = np.concatenate(pool_start_parts)[ord_pool]
        pool_len = np.concatenate(pool_len_parts)[ord_pool]
        pool_tokens = int(pool_len.sum())
        if pool_tokens <= 0:
            raise RuntimeError("D1 filter produced zero tokens")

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


