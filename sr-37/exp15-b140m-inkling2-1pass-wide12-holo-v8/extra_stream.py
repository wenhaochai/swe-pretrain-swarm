"""Zero-Idle Parallel Multi-File `/data/train/extra/` Streamer v6 (Group B Phase-3 Portable Data Engine):
Trunk-Agnostic Dual-Tokenizer (`CopyTikTok 32K` + `MarinTok/HF 128K`), Head+Tail Key-Order-Invariant
Byte Prefilter, Dynamic Split-Tool Schema Normalizer v2, O(1) `arg_cs` `best-of-K` Window Selection,
Antecedent-Consistent `cat=7 -> cat=6` Retagging, and Disjoint Multi-Window Trajectory Tiling.

Group B Phase-3 portable data engine (`sr-37`), strictly compliant with README.md §1.2 (zero hardcoded
subset names, tool names, argument key names, workspace paths, or prompt lengths) and the 2026-12-02
owner directives:
  1. Dual-Tokenizer Zero-Dependency Workers: automatically detects HF `tokenizers.Tokenizer` JSON
     (e.g. `/data/tokenizer/tokenizer.json` `MarinTok 128K`, writing `uint32` shards + exact offset-based
     `tag_hf_encoding` `cat=0..7` with 24-bit bigram copy promotion, zero dependency on `model.py`/`train.py`)
     or `CopyTikTok` (`uint16` shards + `ToolArgsTokenTagger`).
  2. Head+Tail Byte Prefilter: inspects both `ln[:min(p_txt, 1024)]` AND `ln[-1024:]` for `"resolved": 1`,
     `"repo"`/`"repo_key"`, and `"language"`/`"lang"`, guaranteeing invariance to hidden-eval JSON key order.
  3. Runtime Target-Signature Extraction & Parallel Zero-Hardcoding Subset Discovery across `native`,
     `schema_norm`, `split_tool_norm` (optional via `allow_split_tool`), and `single_tool_norm`.
  4. O(1) `arg_cs` Block Prefix-Sum (`B=64`) in `ExtraShardPool`: enables threshold-free continuous
     `best-of-K` (`argdense_k >= 1`) `tool_args` window selection in `< 2 us` per candidate with zero GPU stall.
  5. Antecedent-consistent 24-bit bigram `cat=7 -> cat=6` retagging on `sf > 0` continuation windows
     for both `CopyTikTok` (`canon_lut`) and `MarinTok` (identity token IDs).
"""

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Dict, List, Optional, Sequence, Set, Tuple
import zlib

import numpy as np

# --------------------------------------------------------------------- canonical repo_key & markers
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT = "<|eot_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"

_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_RK_B = re.compile(rb'"(?:repo_key|repo)"\s*:\s*"([^"]+)"')
_RE_LANG_B = re.compile(rb'"(?:language|lang)"\s*:\s*"([^"]+)"')
_RE_TC_BLOCK = re.compile(r"<tool_call>(\s*)(\{.*?\})(\s*)</tool_call>", re.S)
_RE_TR_BLOCK = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
_RE_TR_BANNER = re.compile(r"<tool_response>\s*([A-Z][A-Z0-9_]{2,20}:)\s*\n?")
_RE_WS_ROOT = re.compile(r"(?<![A-Za-z0-9_.-])(/[a-z][a-z0-9_-]{2,24})(?=/|\"|'|\s|$)")
_RE_UPPER_SENTINEL = re.compile(r"^\s*(?:echo\s+['\"]?)?([A-Z][A-Z0-9_]{15,})\b")
_WS_REPO_VER_RE = re.compile(
    rb"/workspace/([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)__(?:[0-9][A-Za-z0-9_.-]*)(?=/|\s|['\"`,;:)\]}]|$)"
)
_WS_REPO_FALLBACK_RE = re.compile(
    rb"/workspace/([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)(?=/|\s|['\"`,;:)\]}]|$)"
)
_IGNORE_ROOTS = frozenset({
    "/usr", "/bin", "/etc", "/var", "/tmp", "/dev", "/opt", "/lib", "/proc", "/sys",
    "/root", "/home", "/mnt", "/sbin", "/run", "/boot", "/srv", "/media", "/nix",
})
_LANG_ALIASES = {
    "py": "python",
    "ts": "typescript",
    "js": "javascript",
    "c++": "cpp",
    "cxx": "cpp",
    "golang": "go",
}


def _meta_slices(ln: bytes) -> Tuple[bytes, bytes]:
    """Return `(head, tail)` metadata byte slices invariant to JSON key ordering."""
    n = len(ln)
    if n <= 2048:
        return ln, b""
    p_txt = ln.find(b'"text"')
    hdr = ln[: min(p_txt, 1024)] if p_txt > 0 else ln[:1024]
    tail = ln[-1024:]
    return hdr, tail


def _is_resolved_1_bytes(hdr: bytes, tail: bytes) -> bool:
    return (
        (b'"resolved": 1' in hdr)
        or (b'"resolved":1' in hdr)
        or (b'"resolved": 1' in tail)
        or (b'"resolved":1' in tail)
    )


def _search_meta_re(pat: re.Pattern, hdr: bytes, tail: bytes):
    m = pat.search(hdr)
    if m is None and tail:
        m = pat.search(tail)
    return m


# --------------------------------------------------------------------- standalone HF Tokenizer tagger (MarinTok 128K)
_RE_HF_TURN = re.compile(
    r"<\|start_header_id\|>(system|user|assistant|tool)<\|end_header_id\|>\s*",
    re.DOTALL,
)
_RE_HF_THINK = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_RE_HF_TR = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_RE_HF_TC = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_RE_HF_ARGS_KEY = re.compile(r'"arguments"\s*:\s*')


def _find_json_obj_span(s: str, start: int):
    n = len(s)
    while start < n and s[start] in " \t\r\n":
        start += 1
    if start >= n or s[start] != "{":
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, n):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return (start, i + 1)
    return None


def tag_hf_encoding(text: str, ids: np.ndarray, offsets, mask_empty_args: bool = True) -> np.ndarray:
    """Tag HF-tokenized `ids` (length N, body without BOS/EOS) into `uint8` categories `0..7`."""
    n_tok = len(ids)
    cats = np.zeros(n_tok, dtype=np.uint8)
    if n_tok == 0 or not offsets:
        return cats

    starts = np.fromiter((o[0] for o in offsets), dtype=np.int64, count=n_tok)

    def _fill(c_lo: int, c_hi: int, val: int):
        if c_hi <= c_lo:
            return
        i0 = int(np.searchsorted(starts, c_lo, side="left"))
        i1 = int(np.searchsorted(starts, c_hi, side="left"))
        if i1 > i0:
            cats[i0:i1] = val

    turns = list(_RE_HF_TURN.finditer(text))
    for ti, m in enumerate(turns):
        role = m.group(1)
        body_lo = m.end()
        body_hi = turns[ti + 1].start() if (ti + 1 < len(turns)) else len(text)
        if role == "user":
            _fill(body_lo, body_hi, 1)
        elif role == "tool":
            _fill(body_lo, body_hi, 2)
        elif role == "assistant":
            _fill(body_lo, body_hi, 4)

    for m in _RE_HF_TR.finditer(text):
        _fill(m.start(), m.end(), 2)
    for m in _RE_HF_THINK.finditer(text):
        _fill(m.start(), m.end(), 3)

    for m in _RE_HF_TC.finditer(text):
        _fill(m.start(), m.end(), 5)
        inner = m.group(1)
        base = m.start(1)
        ma = _RE_HF_ARGS_KEY.search(inner)
        if ma is not None:
            sp = _find_json_obj_span(inner, ma.end())
            if sp is not None:
                a0, a1 = sp
                if mask_empty_args and inner[a0:a1].strip() == "{}":
                    continue
                _fill(base + a0, base + a1, 6)

    p6 = np.flatnonzero(cats == 6)
    p6 = p6[p6 >= 1]
    if len(p6) > 0 and n_tok >= 2:
        id64 = ids.astype(np.int64, copy=False)
        bg = (id64[:-1] << 24) | id64[1:]
        i6 = p6 - 1
        uniq, inv = np.unique(bg[i6], return_inverse=True)
        U = len(uniq)
        idx_c = np.searchsorted(uniq, bg)
        hit = (idx_c < U) & (uniq[np.minimum(idx_c, U - 1)] == bg)
        q_c = np.flatnonzero(hit)
        u_c = idx_c[q_c]
        first_q = np.full(U, n_tok + 1, dtype=np.int64)
        if len(q_c) > 0:
            np.minimum.at(first_q, u_c, q_c)
        has_ant = first_q[inv] < i6
        if np.any(has_ant):
            cats[p6[has_ant]] = 7

    return cats


def _is_hf_tokenizer_json(tok_path: str) -> bool:
    if not tok_path or not tok_path.endswith(".json") or not os.path.isfile(tok_path):
        return False
    try:
        with open(tok_path, "rb") as f:
            head = f.read(4096)
        if b'"copy_tiktok"' in head:
            return False
        return (b'"version"' in head) and (
            (b'"added_tokens"' in head)
            or (b'"normalizer"' in head)
            or (b'"pre_tokenizer"' in head)
            or (b'"model"' in head)
        )
    except Exception:
        return False


def _canon_lang(s: str) -> str:
    if not s:
        return ""
    x = s.strip().lower()
    return _LANG_ALIASES.get(x, x)


def canon_repo_key(s: str) -> str:
    """Canonicalize `org/repo`, `org__repo__1.0`, and `org_repo` into a single `org_repo` key."""
    if not s:
        return ""
    x = str(s).strip().lower()
    x = _RE_VER_SUFFIX.sub("", x)
    x = x.replace("/", "_").replace("__", "_")
    return x


def _short_repo_slug(repo_key: str) -> str:
    if not repo_key:
        return ""
    rk = _RE_VER_SUFFIX.sub("", str(repo_key).strip())
    if "/" in rk:
        return rk.rsplit("/", 1)[-1]
    if "__" in rk:
        return rk.rsplit("__", 1)[-1]
    if "_" in rk:
        return rk.split("_", 1)[1]
    return ""


def fast_extract_sub10_indices(src_toks: np.ndarray, src_offs: np.ndarray, src_dec) -> np.ndarray:
    """~3.5s exact tokens.bin sub10 filter (`sha1(repo_key).endswith('0')`), overlapping gzip meta scan."""
    pb = src_dec.pb
    ws_ids = np.array([i for i, b in enumerate(pb) if b"workspace" in b], dtype=np.int32)
    is_ws = np.zeros(len(pb), dtype=bool)
    is_ws[ws_ids] = True
    n_docs = len(src_offs)
    kept: List[int] = []
    for i in range(n_docs):
        lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
        a = min(hi, lo + 1550)
        b = min(hi, lo + 4500)
        found = ""
        for seg_a, seg_b in ((a, b), (lo, min(hi, lo + 16384))):
            if seg_b <= seg_a:
                continue
            hits = np.flatnonzero(is_ws[src_toks[seg_a:seg_b]])
            for h in hits:
                p = seg_a + int(h)
                chunk = b"".join(map(pb.__getitem__, src_toks[max(lo, p - 2) : min(hi, p + 36)].tolist()))
                m = _WS_REPO_VER_RE.search(chunk) or _WS_REPO_FALLBACK_RE.search(chunk)
                if m:
                    found = f"{m.group(1).decode('utf-8', 'ignore')}_{m.group(2).decode('utf-8', 'ignore')}".lower()
                    break
            if found:
                break
        if found and hashlib.sha1(found.encode("utf-8")).hexdigest().endswith("0"):
            kept.append(i)
    return np.asarray(kept, dtype=np.int64)


def strip_bos_eos_markers(txt: str) -> str:
    """Matches `SourceDecoder.decode_body()` by stripping literal outer BOS/EOS markers."""
    if txt.startswith(_BOS_STR):
        txt = txt[len(_BOS_STR):]
    if txt.endswith(_EOS_STR):
        txt = txt[:-len(_EOS_STR)]
    return txt


# --------------------------------------------------------------------- value-type & key-token helpers (zero hardcoding)
def _key_tokens(k: str) -> Set[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1_\2", k).lower()
    toks = [t for t in re.split(r"[^a-z0-9]+", s) if t]
    out = set(toks)
    for t in toks:
        if len(t) >= 3:
            out.add(t[:3])
    return out


def _key_sim(k1: str, k2: str) -> float:
    if k1 == k2:
        return 1.0
    t1, t2 = _key_tokens(k1), _key_tokens(k2)
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / float(len(t1 | t2))


def _classify_val(v) -> str:
    """Data-driven coarse value type for schema key matching (zero hardcoded key names)."""
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, int):
        return "int"
    if isinstance(v, list):
        if len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            return "int_pair"
        return "list"
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return "str_short"
        if "\n" not in s and len(s) <= 240 and (s.startswith("/") or ("/" in s and " " not in s)):
            return "path"
        if "\n" in v or len(v) > 120:
            return "str_long"
        return "str_short"
    return "other"


def _dominant_val_types(calls: Sequence[dict]) -> Dict[str, str]:
    counts: Dict[str, Counter] = defaultdict(Counter)
    for c in calls:
        for k, v in c.items():
            counts[k][_classify_val(v)] += 1
    out: Dict[str, str] = {}
    for k, ctr in counts.items():
        tot = sum(ctr.values())
        if ctr["path"] >= 0.55 * tot:
            out[k] = "path"
        elif ctr["int_pair"] >= 0.55 * tot:
            out[k] = "int_pair"
        elif ctr["int"] >= 0.70 * tot:
            out[k] = "int"
        elif ctr["bool"] >= 0.70 * tot:
            out[k] = "bool"
        elif ctr["str_long"] >= 0.25 * tot:
            out[k] = "str_long"
        else:
            out[k] = ctr.most_common(1)[0][0]
    return out


def _val_type_compat(t_src: str, t_tgt: str) -> float:
    if t_src == t_tgt:
        return 1.0
    if {t_src, t_tgt} <= {"str_long", "str_short"}:
        return 0.75
    if {t_src, t_tgt} == {"path", "str_short"}:
        return 0.35
    return 0.0


# --------------------------------------------------------------------- runtime signature & schema discovery
def _extract_tool_calls_and_stats(
    texts: Sequence[str], max_calls_per_doc: int = 32
) -> Tuple[Dict[str, List[dict]], Counter, Dict[str, Counter], float, float, str, str, float, Tuple[str, str]]:
    """Extract per-tool call dicts, frequencies, empty/sentinel/multi-terminal rates, and `<tool_call>` ws."""
    tool_calls: Dict[str, List[dict]] = defaultdict(list)
    tool_counts: Counter = Counter()
    tool_arg_keys: Dict[str, Counter] = {}
    last_tc_names: Counter = Counter()
    last_empty_names: Counter = Counter()
    ws_pairs: Counter = Counter()
    n_calls = 0
    n_empty = 0
    n_docs_with_tc = 0
    n_sentinel_tail = 0

    for raw in texts:
        all_matches = list(_RE_TC_BLOCK.finditer(raw))
        if not all_matches:
            continue
        n_docs_with_tc += 1
        ws_pairs[(all_matches[0].group(1), all_matches[0].group(3))] += 1
        try:
            last_obj = json.loads(all_matches[-1].group(2))
            if isinstance(last_obj, dict):
                l_name = last_obj.get("name")
                if isinstance(l_name, str) and l_name:
                    last_tc_names[l_name] += 1
                l_args = last_obj.get("arguments")
                if isinstance(l_args, str):
                    l_args = json.loads(l_args)
                if isinstance(l_args, dict):
                    if len(l_args) == 0 and isinstance(l_name, str) and l_name:
                        last_empty_names[l_name] += 1
                    elif len(l_args) == 1:
                        v0 = next(iter(l_args.values()))
                        if isinstance(v0, str) and _RE_UPPER_SENTINEL.match(v0):
                            n_sentinel_tail += 1
        except Exception:
            pass

        matches = all_matches
        if len(matches) > max_calls_per_doc:
            k_h = max_calls_per_doc // 2
            matches = matches[:k_h] + matches[-(max_calls_per_doc - k_h):]
        for m in matches:
            try:
                obj = json.loads(m.group(2))
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            if not isinstance(name, str) or not name:
                continue
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            tool_counts[name] += 1
            n_calls += 1
            kc = tool_arg_keys.setdefault(name, Counter())
            if isinstance(args, dict):
                tool_calls[name].append(args)
                if len(args) == 0:
                    n_empty += 1
                for k in args.keys():
                    kc[str(k)] += 1

    empty_rate = float(n_empty) / float(max(1, n_calls))
    sentinel_rate = float(n_sentinel_tail) / float(max(1, n_docs_with_tc))
    terminal_tool = ""
    if last_tc_names and n_docs_with_tc > 0:
        top_last, top_last_cnt = last_tc_names.most_common(1)[0]
        if top_last_cnt >= max(2, int(0.40 * n_docs_with_tc)):
            terminal_tool = top_last

    # Bug #5 zero-hardcoding detector: modal empty-args terminal tool appearing BEFORE another assistant turn
    src_empty_term = ""
    multi_term_rate = 0.0
    if last_empty_names and n_docs_with_tc > 0:
        top_t, top_c = last_empty_names.most_common(1)[0]
        if top_c >= max(2, int(0.45 * n_docs_with_tc)):
            src_empty_term = top_t
            pat = re.compile(
                r'<tool_call>\s*\{\s*"name"\s*:\s*"'
                + re.escape(top_t)
                + r'"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
            )
            n_multi = 0
            for raw in texts:
                i0 = raw.find(_SYS_HDR)
                lo_s = (raw.find(_EOT, i0) + len(_EOT)) if (0 <= i0 <= 64 and raw.find(_EOT, i0) > i0) else 0
                m0 = pat.search(raw, lo_s)
                if m0 is not None and raw.find(_ASST_HDR, m0.end()) > 0:
                    n_multi += 1
            multi_term_rate = float(n_multi) / float(max(1, n_docs_with_tc))

    modal_ws = ws_pairs.most_common(1)[0][0] if ws_pairs else ("\n", "\n")
    return (
        tool_calls,
        tool_counts,
        tool_arg_keys,
        empty_rate,
        sentinel_rate,
        terminal_tool,
        src_empty_term,
        multi_term_rate,
        modal_ws,
    )


def _extract_primary_subcommands(tool_calls: Dict[str, List[dict]]) -> List[dict]:
    """Extract primary `(tool, enum_key=enum_val)` subcommands with req/opt keys, vtypes, and causal key_order."""
    tot = sum(len(v) for v in tool_calls.values())
    if tot <= 0:
        return []
    subcommands: List[dict] = []
    for nm, calls in tool_calls.items():
        if len(calls) < max(3, int(0.005 * tot)):
            continue
        kc: Counter = Counter()
        val_sets: Dict[str, Counter] = defaultdict(Counter)
        for c in calls:
            for k, v in c.items():
                kc[k] += 1
                if isinstance(v, str) and 1 <= len(v) <= 32 and " " not in v and "/" not in v:
                    val_sets[k][v] += 1
        enum_k = None
        for k, cnt in kc.items():
            if cnt >= 0.95 * len(calls) and 2 <= len(val_sets[k]) <= 12 and sum(val_sets[k].values()) >= 0.90 * cnt:
                enum_k = k
                break
        if enum_k:
            by_val: Dict[str, List[dict]] = defaultdict(list)
            for c in calls:
                ev = c.get(enum_k)
                if isinstance(ev, str):
                    by_val[ev].append(c)
            for ev, scalls in by_val.items():
                if len(scalls) < 2:
                    continue
                skc: Counter = Counter()
                kpos: Dict[str, List[int]] = defaultdict(list)
                for c in scalls:
                    for idx_k, k in enumerate(c.keys()):
                        kpos[k].append(idx_k)
                        if k != enum_k:
                            skc[k] += 1
                req = sorted(k for k, cnt in skc.items() if cnt >= 0.80 * len(scalls))
                opt = sorted(k for k, cnt in skc.items() if 0.05 * len(scalls) <= cnt < 0.80 * len(scalls))
                key_order = sorted(kpos.keys(), key=lambda k: sum(kpos[k]) / float(len(kpos[k])))
                subcommands.append({
                    "tool": nm,
                    "enum_key": enum_k,
                    "enum_val": ev,
                    "req": req,
                    "opt": opt,
                    "vtypes": _dominant_val_types(scalls),
                    "key_order": key_order,
                    "count": len(scalls),
                })
        else:
            kpos = defaultdict(list)
            for c in calls:
                for idx_k, k in enumerate(c.keys()):
                    kpos[k].append(idx_k)
            req = sorted(k for k, cnt in kc.items() if cnt >= 0.80 * len(calls))
            opt = sorted(k for k, cnt in kc.items() if 0.05 * len(calls) <= cnt < 0.80 * len(calls))
            key_order = sorted(kpos.keys(), key=lambda k: sum(kpos[k]) / float(len(kpos[k])))
            subcommands.append({
                "tool": nm,
                "enum_key": None,
                "enum_val": None,
                "req": req,
                "opt": opt,
                "vtypes": _dominant_val_types(calls),
                "key_order": key_order,
                "count": len(calls),
            })
    return subcommands


def _frequent_key_sets(tool_counts: Counter, tool_arg_keys: Dict[str, Counter]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    tot = sum(tool_counts.values())
    if tot <= 0:
        return out
    for name, cnt in tool_counts.items():
        if cnt < max(2, int(0.005 * tot)):
            continue
        kc = tool_arg_keys.get(name) or Counter()
        keys = sorted(k for k, v in kc.items() if v >= max(1, int(0.10 * cnt)))
        out[name] = keys
    return out


def _detect_modal_ws_root(texts: Sequence[str]) -> Tuple[str, bool]:
    """Detect modal non-system root dir and `__<ver>` double-underscore workspace style."""
    doc_counts: Counter = Counter()
    tot_counts: Counter = Counter()
    tc_counts: Counter = Counter()
    dunder_ver = 0
    for raw in texts:
        i_sys = raw.find(_EOT)
        body = raw[i_sys + len(_EOT):] if i_sys >= 0 else raw
        body = body[:20000]
        seen = set()
        for m in _RE_WS_ROOT.finditer(body):
            r = m.group(1)
            if r not in _IGNORE_ROOTS:
                seen.add(r)
                tot_counts[r] += 1
        for r in seen:
            doc_counts[r] += 1
        for m_b in _RE_TC_BLOCK.finditer(body):
            for m in _RE_WS_ROOT.finditer(m_b.group(0)):
                r = m.group(1)
                if r not in _IGNORE_ROOTS:
                    tc_counts[r] += 1
        for m_b in _RE_TR_BLOCK.finditer(body):
            for m in _RE_WS_ROOT.finditer(m_b.group(0)):
                r = m.group(1)
                if r not in _IGNORE_ROOTS:
                    tc_counts[r] += 1
        if re.search(r"/[a-z][a-z0-9_-]{2,24}/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__\d+(?:\.\d+)*", body):
            dunder_ver += 1
    min_docs = max(2, int(0.20 * len(texts)))
    cands = [r for r, c in doc_counts.items() if c >= min_docs]
    if not cands:
        return "", False
    top_root = max(cands, key=lambda r: (tc_counts[r] > 0, tc_counts[r], tot_counts[r], doc_counts[r]))
    return top_root, (dunder_ver >= max(2, int(0.25 * len(texts))))


def _detect_tr_format(texts: Sequence[str]) -> Tuple[str, float, float]:
    """Detect `<tool_response>` uppercase banner rate and JSON-envelope rate."""
    n_tr = 0
    n_json = 0
    banners: Counter = Counter()
    for raw in texts:
        checked = 0
        for m_tr in _RE_TR_BLOCK.finditer(raw):
            checked += 1
            if checked > 10:
                break
            n_tr += 1
            body = m_tr.group(1)
            if body.startswith("{") and body.endswith("}"):
                try:
                    d = json.loads(body)
                    if isinstance(d, dict):
                        n_json += 1
                except Exception:
                    pass
            m_b = _RE_TR_BANNER.match(raw, m_tr.start())
            if m_b:
                banners[m_b.group(1)] += 1
    if n_tr == 0:
        return "", 0.0, 0.0
    b_top, b_cnt = banners.most_common(1)[0] if banners else ("", 0)
    return b_top, float(b_cnt) / float(n_tr), float(n_json) / float(n_tr)


def extract_openhands_sys_block(sample_texts: Sequence[str]) -> str:
    """Extract the dominant primary `<system>` prompt block at runtime."""
    counts: Dict[str, int] = {}
    for raw in sample_texts:
        txt = strip_bos_eos_markers(raw)
        i0 = txt.find(_SYS_HDR)
        if i0 < 0 or i0 > 64:
            continue
        i1 = txt.find(_EOT, i0)
        if i1 <= i0:
            continue
        blk = txt[i0:i1 + len(_EOT)]
        if len(blk) >= 100:
            counts[blk] = counts.get(blk, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: kv[1])[0]


def extract_primary_signature_from_gz(gz_path: str, max_docs: int = 120) -> Tuple[dict, List[str]]:
    """Extract primary target signature and resolved=1 repo keys directly from `/data/train/sessions.jsonl.gz`."""
    texts: List[str] = []
    res1_repos: Set[str] = set()
    if not gz_path or not os.path.isfile(gz_path):
        return {}, []
    n_seen = 0
    for ln in _iter_gz_lines(gz_path):
        n_seen += 1
        hdr, tail = _meta_slices(ln)
        is_r1 = _is_resolved_1_bytes(hdr, tail)
        if is_r1:
            mr = _search_meta_re(_RE_RK_B, hdr, tail)
            if mr is not None:
                rk_c = canon_repo_key(mr.group(1).decode("utf-8", "ignore"))
                if rk_c:
                    res1_repos.add(rk_c)
        if len(texts) < max_docs:
            try:
                obj = json.loads(ln)
                t = obj.get("text", "")
                if t and len(t) >= 128:
                    texts.append(strip_bos_eos_markers(t))
            except Exception:
                pass
        elif n_seen >= 20000:
            break
    return extract_primary_signature(texts), sorted(res1_repos)


def extract_primary_signature(sample_texts: Sequence[str]) -> dict:
    """Data-driven extraction of primary `/data/train` harness signature (zero hardcoded literals)."""
    cleaned = [strip_bos_eos_markers(t) for t in sample_texts if t]
    if not cleaned:
        return {
            "sys_block": "",
            "think_rate": 0.0,
            "tool_counts": {},
            "tool_keys": {},
            "subcommands": [],
            "empty_tool": "",
            "empty_args_rate": 0.0,
            "ws_root": "",
            "ws_dunder_ver": False,
            "obs_banner": "",
            "obs_banner_rate": 0.0,
            "json_tr_rate": 0.0,
            "tc_open_ws": "\n",
            "tc_close_ws": "\n",
        }
    sys_block = extract_openhands_sys_block(cleaned)
    think_rate = sum(1 for t in cleaned if "<think>" in t) / float(len(cleaned))
    (
        tool_calls,
        tc,
        tak,
        empty_rate,
        _,
        terminal_tool,
        _,
        _,
        (tc_open_ws, tc_close_ws),
    ) = _extract_tool_calls_and_stats(cleaned)
    tool_keys = _frequent_key_sets(tc, tak)
    subcommands = _extract_primary_subcommands(tool_calls)
    empty_tools = [t for t, ks in tool_keys.items() if len(ks) == 0]
    empty_tool = terminal_tool or (empty_tools[0] if len(empty_tools) == 1 else "")
    ws_root, ws_dunder_ver = _detect_modal_ws_root(cleaned)
    obs_banner, obs_banner_rate, json_tr_rate = _detect_tr_format(cleaned)
    return {
        "sys_block": sys_block,
        "think_rate": float(think_rate),
        "tool_counts": dict(tc),
        "tool_keys": tool_keys,
        "subcommands": subcommands,
        "empty_tool": empty_tool,
        "empty_args_rate": float(empty_rate),
        "ws_root": ws_root,
        "ws_dunder_ver": bool(ws_dunder_ver),
        "obs_banner": obs_banner,
        "obs_banner_rate": float(obs_banner_rate),
        "json_tr_rate": float(json_tr_rate),
        "tc_open_ws": tc_open_ws,
        "tc_close_ws": tc_close_ws,
    }


def peek_extra_system_bodies(extra_root: str, lines_per_sub: int = 32) -> List[str]:
    """Quick `<0.15s` parallel peek of `<system>` blocks in `extra/*` so `SystemBodyMacro` covers native extra prompts."""
    if not extra_root or not os.path.isdir(extra_root):
        return []
    cands = sorted(
        os.path.join(extra_root, d, "sessions.jsonl.gz")
        for d in os.listdir(extra_root)
        if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
    )
    if not cands:
        return []

    def _peek(gz_path: str) -> List[str]:
        out: List[str] = []
        n = 0
        for ln in _iter_gz_lines(gz_path):
            n += 1
            if n > lines_per_sub:
                break
            if (b'"resolved": 1' not in ln[:600]) and (b'"resolved":1' not in ln[:600]):
                continue
            try:
                t = json.loads(ln).get("text", "")
                if t and "<think>" in t:
                    out.append(strip_bos_eos_markers(t[:40000]))
            except Exception:
                pass
        return out

    samples: List[str] = []
    with ThreadPoolExecutor(max_workers=min(8, len(cands))) as ex:
        for chunk in ex.map(_peek, cands):
            samples.extend(chunk)
    return samples


def _match_split_tool_schemas(
    sub_calls: Dict[str, List[dict]],
    sub_counts: Counter,
    sub_empty_rate: float,
    target_sig: dict,
) -> Tuple[str, Dict[str, dict]]:
    """Solve injective split-tool -> primary `(tool, enum_key=enum_val)` subcommand matching (zero hardcoding)."""
    subcommands = target_sig.get("subcommands") or []
    tgt_keys = target_sig.get("tool_keys") or {}
    tgt_empty_tool = str(target_sig.get("empty_tool") or "")
    tot_calls = sum(len(v) for v in sub_calls.values())
    if not subcommands or tot_calls <= 0:
        return "incompatible", {}

    tgt_tools = set(tgt_keys.keys())
    exact_identity: Set[str] = set()
    cand_edges = []

    for src_nm, calls in sub_calls.items():
        if len(calls) < max(2, int(0.005 * tot_calls)):
            continue
        if src_nm in tgt_tools:
            exact_identity.add(src_nm)
            continue
        kc: Counter = Counter()
        for c in calls:
            for k in c:
                kc[k] += 1
        src_req = {k for k, cnt in kc.items() if cnt >= 0.70 * len(calls)}
        src_all = {k for k, cnt in kc.items() if cnt >= 0.05 * len(calls)}
        src_vtypes = _dominant_val_types(calls)
        src_int_keys = sorted(k for k in src_all if src_vtypes.get(k) == "int")

        if len(src_req) == 0 and sub_empty_rate >= 0.02 and tgt_empty_tool:
            cand_edges.append((0.85, src_nm, -1, {}, None))
            continue

        for sc_idx, sc in enumerate(subcommands):
            if sc["tool"] in exact_identity:
                continue
            t_req = set(sc.get("req") or [])
            t_opt = set(sc.get("opt") or [])
            t_vt = sc.get("vtypes") or {}
            if not t_req:
                continue
            kmap: Dict[str, str] = {}
            used: Set[str] = set()
            sim_sum = 0.0
            ok = True
            for tk in sorted(t_req):
                cands = []
                for sk in src_all:
                    if sk in used:
                        continue
                    vt_c = _val_type_compat(src_vtypes.get(sk, "other"), t_vt.get(tk, "other"))
                    if vt_c <= 0.0:
                        continue
                    ks = _key_sim(tk, sk)
                    if ks < 0.25:
                        if not (
                            len(t_req) == 2
                            and len(src_req) == 2
                            and src_vtypes.get(sk) == "str_long"
                            and t_vt.get(tk) == "str_long"
                        ):
                            continue
                    cands.append((0.65 * ks + 0.35 * vt_c, sk))
                cands.sort(reverse=True)
                if not cands:
                    ok = False
                    break
                sim_sum += cands[0][0]
                kmap[cands[0][1]] = tk
                used.add(cands[0][1])
            if not ok:
                continue

            int_pair_spec = None
            for tk in sorted(t_opt):
                if t_vt.get(tk) == "int_pair":
                    rem_ints = [k for k in src_int_keys if k not in used]
                    if len(rem_ints) == 2:
                        k_a, k_b = rem_ints
                        if any(tok in _key_tokens(k_b) for tok in ("off", "sta", "beg", "fro")):
                            k_a, k_b = k_b, k_a
                        int_pair_spec = [k_a, k_b, tk]
                        used.add(k_a)
                        used.add(k_b)
                else:
                    cands = [(_key_sim(tk, sk), sk) for sk in src_all if sk not in used]
                    cands.sort(reverse=True)
                    if cands and cands[0][0] >= 0.50:
                        kmap[cands[0][1]] = tk
                        used.add(cands[0][1])

            # Reject dropping required source keys except booleans or prose description alongside matched command/code
            unmatched_req = src_req - set(kmap.keys())
            n_bad_drop = 0
            for uk in unmatched_req:
                uvt = src_vtypes.get(uk, "other")
                if uvt == "bool":
                    continue
                vals = [c.get(uk) for c in calls if isinstance(c.get(uk), str)]
                has_spaces = sum(
                    1 for v in vals if " " in v.strip() and not v.strip().startswith("/")
                ) / float(max(1, len(vals)))
                if (
                    uvt == "str_short"
                    and has_spaces >= 0.80
                    and len(kmap) >= 1
                    and any(t_vt.get(tv) in ("str_long", "str_short") for tv in kmap.values())
                ):
                    continue
                n_bad_drop += 1
            if n_bad_drop > 0:
                continue

            avg_sim = sim_sum / float(max(1, len(t_req)))
            nm_bonus = 0.20 * max(_key_sim(src_nm, sc["tool"]), _key_sim(src_nm, sc.get("enum_val") or ""))
            range_bonus = 0.10 if int_pair_spec is not None else 0.0
            card_bonus = 0.05 * len(t_req)
            score = avg_sim + nm_bonus + range_bonus + card_bonus
            if score >= 0.55:
                cand_edges.append((score, src_nm, sc_idx, kmap, int_pair_spec))

    cand_edges.sort(key=lambda x: x[0], reverse=True)
    used_src: Set[str] = set()
    used_sc: Set[int] = set()
    rewrite_map: Dict[str, dict] = {}
    for score, src_nm, sc_idx, kmap, int_pair_spec in cand_edges:
        if src_nm in used_src:
            continue
        if sc_idx >= 0 and sc_idx in used_sc:
            continue
        used_src.add(src_nm)
        if sc_idx >= 0:
            used_sc.add(sc_idx)
            sc = subcommands[sc_idx]
            rewrite_map[src_nm] = {
                "target_tool": sc["tool"],
                "enum_key": sc["enum_key"],
                "enum_val": sc["enum_val"],
                "kmap": kmap,
                "key_order": list(sc.get("key_order") or []),
                "int_pair_spec": int_pair_spec,
            }
        else:
            rewrite_map[src_nm] = {
                "target_tool": tgt_empty_tool,
                "enum_key": None,
                "enum_val": None,
                "kmap": {},
                "key_order": [],
                "int_pair_spec": None,
            }

    mapped_calls = sum(len(sub_calls[k]) for k in (exact_identity | set(rewrite_map.keys())))
    cov = mapped_calls / float(tot_calls)
    if cov >= 0.70 and rewrite_map and any(v["enum_key"] is not None for v in rewrite_map.values()):
        return "split_tool_norm", rewrite_map
    return "incompatible", {}


def _match_tool_schemas(
    sub_calls: Dict[str, List[dict]],
    sub_counts: Counter,
    sub_keys: Dict[str, List[str]],
    sub_empty_rate: float,
    target_sig: dict,
    allow_single_tool: bool = True,
    allow_split_tool: bool = True,
) -> Tuple[str, Dict[str, str], Dict[str, dict]]:
    """Derive injective tool-name / split-tool mapping (zero hardcoded names).

    Returns `(mode, tool_map, rewrite_map)` where `mode` is one of:
    `"native"`, `"schema_norm"`, `"single_tool_norm"`, `"split_tool_norm"`, `"incompatible"`.
    """
    tgt_keys = target_sig.get("tool_keys") or {}
    if not sub_counts or not tgt_keys:
        return "incompatible", {}, {}
    sub_tot = sum(sub_counts.values())
    tgt_set = set(tgt_keys.keys())

    exact_share = sum(c for n, c in sub_counts.items() if n in tgt_set) / float(max(1, sub_tot))
    if exact_share >= 0.85:
        return "native", {}, {}

    # Single-tool exact key-set match (e.g. single shell tool `{"command"}` <-> target `{"command"}`)
    if allow_single_tool and len(sub_keys) == 1:
        s_name = next(iter(sub_keys.keys()))
        sk = set(sub_keys[s_name])
        if len(sk) >= 1 and (sub_counts[s_name] / float(max(1, sub_tot))) >= 0.90:
            exact_key_tgts = [t_name for t_name, tk_list in tgt_keys.items() if set(tk_list) == sk]
            if len(exact_key_tgts) == 1:
                t_match = exact_key_tgts[0]
                tmap = {} if s_name == t_match else {s_name: t_match}
                return "single_tool_norm", tmap, {}

    # Direct multi-tool JSON argument-key bijection (`schema_norm`)
    tool_map: Dict[str, str] = {}
    used_tgt: set = set()
    multi_key_matched = False

    for s_name in sorted(sub_keys.keys(), key=lambda k: -sub_counts[k]):
        if s_name in tgt_keys:
            used_tgt.add(s_name)
            sk, tk = set(sub_keys[s_name]), set(tgt_keys[s_name])
            if len(sk & tk) >= 2:
                multi_key_matched = True

    unmatched_sub = [n for n in sorted(sub_keys.keys(), key=lambda k: -sub_counts[k]) if n not in tgt_keys]
    still_unmatched = []
    for s_name in unmatched_sub:
        sk = set(sub_keys[s_name])
        if not sk:
            still_unmatched.append(s_name)
            continue
        best_t = None
        best_jac = 0.0
        for t_name, tk_list in tgt_keys.items():
            if t_name in used_tgt:
                continue
            tk = set(tk_list)
            if not tk:
                continue
            jac = len(sk & tk) / float(len(sk | tk))
            if jac > best_jac:
                best_jac = jac
                best_t = t_name
        if best_t is not None and best_jac >= 0.50:
            tool_map[s_name] = best_t
            used_tgt.add(best_t)
            if len(sk & set(tgt_keys[best_t])) >= 2:
                multi_key_matched = True
        else:
            still_unmatched.append(s_name)

    unused_tgt = [t for t in tgt_keys.keys() if t not in used_tgt]
    if len(still_unmatched) == 1 and len(unused_tgt) == 1:
        s_term = still_unmatched[0]
        if sub_counts[s_term] / float(max(1, sub_tot)) <= 0.15:
            tool_map[s_term] = unused_tgt[0]
            used_tgt.add(unused_tgt[0])
            still_unmatched = []

    covered = sum(
        c for n, c in sub_counts.items()
        if (n in tgt_set) or (n in tool_map)
    ) / float(max(1, sub_tot))
    if multi_key_matched and covered >= 0.90 and len(tool_map) > 0:
        return "schema_norm", tool_map, {}
    if exact_share >= 0.50 and multi_key_matched:
        return "native", {}, {}

    # Split-tool -> primary enum-dispatched subcommand normalizer (unlocks c1/c2/c6/c7 zero-hardcoding!)
    if allow_split_tool:
        smode, rmap = _match_split_tool_schemas(sub_calls, sub_counts, sub_empty_rate, target_sig)
        if smode == "split_tool_norm" and rmap:
            return smode, {}, rmap

    return "incompatible", {}, {}


def _iter_gz_lines(path: str):
    """Stream lines from gzip JSONL via `pyarrow.input_stream` (~150 MB/s), fallback to gzip."""
    try:
        import pyarrow as pa
        st = pa.input_stream(path, compression="gzip", buffer_size=8 << 20)
        rem = b""
        try:
            while True:
                chunk = st.read(4 << 20)
                if not chunk:
                    break
                if rem:
                    chunk = rem + chunk
                    rem = b""
                pos = 0
                while True:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        rem = chunk[pos:]
                        break
                    yield chunk[pos:nl]
                    pos = nl + 1
            if rem:
                yield rem
        finally:
            st.close()
    except Exception:
        import gzip
        with gzip.open(path, "rb") as f:
            for ln in f:
                yield ln.rstrip(b"\r\n")


def _probe_one_subset(
    sub: str,
    gz_path: str,
    target_sig: dict,
    train_res1_repos: set,
    base_py_stride: int,
    allow_single_tool: bool = True,
    allow_split_tool: bool = True,
    max_probe_res1: int = 64,
    max_probe_lines: int = 360,
) -> Optional[dict]:
    if not os.path.isfile(gz_path):
        return None
    texts: List[str] = []
    langs: Counter = Counter()
    n_seen = 0
    n_res1 = 0
    n_think = 0
    n_deficit = 0
    for ln in _iter_gz_lines(gz_path):
        n_seen += 1
        if n_seen > max_probe_lines or n_res1 >= max_probe_res1:
            break
        hdr, tail = _meta_slices(ln)
        if not _is_resolved_1_bytes(hdr, tail):
            continue
        n_res1 += 1
        mr = _search_meta_re(_RE_RK_B, hdr, tail)
        rk_c = canon_repo_key(mr.group(1).decode("utf-8", "ignore")) if mr is not None else ""
        if rk_c and train_res1_repos and (rk_c not in train_res1_repos):
            n_deficit += 1
        ml = _search_meta_re(_RE_LANG_B, hdr, tail)
        lang = _canon_lang(ml.group(1).decode("utf-8", "ignore")) if ml is not None else ""
        if lang:
            langs[lang] += 1
        if b"<think>" in ln:
            n_think += 1
        if len(texts) < 32:
            try:
                obj = json.loads(ln)
                t = obj.get("text", "")
                if t and len(t) >= 128:
                    texts.append(strip_bos_eos_markers(t))
            except Exception:
                pass

    if n_res1 == 0 or not texts:
        return None
    think_rate = n_think / float(n_res1)
    (
        sub_calls,
        tc,
        tak,
        sub_empty_rate,
        sub_sentinel_rate,
        _,
        src_empty_term,
        multi_term_rate,
        _,
    ) = _extract_tool_calls_and_stats(texts)
    sub_keys = _frequent_key_sets(tc, tak)
    mode, tool_map, rewrite_map = _match_tool_schemas(
        sub_calls,
        tc,
        sub_keys,
        sub_empty_rate,
        target_sig,
        allow_single_tool=allow_single_tool,
        allow_split_tool=allow_split_tool,
    )
    sub_sys = extract_openhands_sys_block(texts)
    src_ws_root, src_ws_dunder = _detect_modal_ws_root(texts)
    obs_banner, obs_rate, sub_json_tr_rate = _detect_tr_format(texts)

    dom_lang, dom_cnt = langs.most_common(1)[0] if langs else ("", 0)
    dom_lang_frac = float(dom_cnt) / float(max(1, sum(langs.values())))
    deficit_frac = float(n_deficit) / float(max(1, n_res1))

    if base_py_stride > 1 and dom_lang and dom_lang_frac >= 0.85:
        dom_stride = max(base_py_stride, 6)
    else:
        dom_stride = 1

    tgt_ws_root = str(target_sig.get("ws_root", ""))
    tgt_ws_dunder = bool(target_sig.get("ws_dunder_ver", False))
    ws_rewrite = bool(src_ws_root and tgt_ws_root and src_ws_root != tgt_ws_root)
    short_ws_rewrite = bool(
        src_ws_root and tgt_ws_root and (src_ws_root == tgt_ws_root) and tgt_ws_dunder and (not src_ws_dunder)
    )
    strip_obs = bool(
        obs_banner and obs_rate >= 0.40 and float(target_sig.get("obs_banner_rate", 0.0)) < 0.10
    )
    unwrap_json_tr = bool(
        sub_json_tr_rate >= 0.50 and float(target_sig.get("json_tr_rate", 0.0)) < 0.10
    )
    tgt_empty_tool = str(target_sig.get("empty_tool", ""))
    rewrite_sentinel_tc = bool(
        mode == "single_tool_norm" and sub_sentinel_rate >= 0.25 and bool(tgt_empty_tool)
    )
    # Post-submit review loops (e.g. SWE-agent `submit` -> `git diff`/`pytest`/edits -> `submit`) contain
    # >10 real grounded bash/edit calls per session (14% making real fixes) and improve unseen-repo BPB;
    # keep them intact by default (opt-in `strip_review_tail=True` only), while `mask_empty_args` zeroes
    # redundant empty `{}` arguments.
    strip_review_tail_tool = ""
    replace_sys = bool(target_sig.get("sys_block") and sub_sys and sub_sys != target_sig.get("sys_block"))

    tgt_empty_rate = float(target_sig.get("empty_args_rate", 0.0))
    mask_empty_args = bool(
        (sub_empty_rate >= tgt_empty_rate + 0.02)
        or rewrite_sentinel_tc
        or (mode in ("schema_norm", "single_tool_norm", "split_tool_norm"))
    )

    # Mode-stratified sampling weight & off-header Tier-R2 novelty thinning (empirically ordered by 3-seed OOS BPB)
    if mode == "native" and not replace_sys:
        mode_base_w = 1.00
        r2_keep_prob = 1.00
    elif mode == "schema_norm":
        mode_base_w = 0.90
        r2_keep_prob = 0.45
    elif mode == "native":
        mode_base_w = 0.85
        r2_keep_prob = 0.35
    elif mode == "split_tool_norm":
        mode_base_w = 0.65
        r2_keep_prob = 0.25
    else:
        mode_base_w = 0.45
        r2_keep_prob = 0.20

    auto_w = mode_base_w * (1.0 + 0.25 * (1.0 - dom_lang_frac) + 0.25 * deficit_frac)

    return {
        "subset": sub,
        "path": gz_path,
        "n_res1_probe": int(n_res1),
        "think_rate": round(think_rate, 3),
        "mode": mode,
        "tool_map": tool_map,
        "rewrite_map": rewrite_map,
        "src_ws_root": src_ws_root if ws_rewrite else "",
        "short_ws_root": src_ws_root if short_ws_rewrite else "",
        "tgt_ws_root": tgt_ws_root,
        "tgt_ws_dunder_ver": tgt_ws_dunder,
        "obs_banner": obs_banner if strip_obs else "",
        "unwrap_json_tr": unwrap_json_tr,
        "rewrite_sentinel_tc": rewrite_sentinel_tc,
        "strip_review_tail_tool": strip_review_tail_tool,
        "multi_term_rate": round(multi_term_rate, 3),
        "tgt_empty_tool": tgt_empty_tool if rewrite_sentinel_tc else "",
        "tc_open_ws": str(target_sig.get("tc_open_ws", "\n")),
        "tc_close_ws": str(target_sig.get("tc_close_ws", "\n")),
        "mask_empty_args": mask_empty_args,
        "empty_args_rate": round(sub_empty_rate, 3),
        "replace_sys": replace_sys,
        "dom_lang": dom_lang,
        "dom_lang_frac": round(dom_lang_frac, 3),
        "dom_stride": int(dom_stride),
        "deficit_frac": round(deficit_frac, 3),
        "r2_keep_prob": round(r2_keep_prob, 3),
        "auto_weight": round(auto_w, 3),
    }


def discover_extra_subsets(
    extra_root: str,
    target_sig: dict,
    explicit_subsets: Optional[Sequence[str]] = None,
    train_res1_repos: Optional[Sequence[str]] = None,
    base_py_stride: int = 2,
    require_think: bool = True,
    allow_single_tool: bool = True,
    allow_split_tool: bool = True,
) -> List[dict]:
    """Parallel zero-hardcoding discovery of compatible `extra/*` subsets & their schema rewrites."""
    if not os.path.isdir(extra_root):
        return []
    res1_set = {canon_repo_key(r) for r in (train_res1_repos or []) if r}
    auto_mode = (not explicit_subsets) or (len(explicit_subsets) == 1 and explicit_subsets[0].lower() == "auto")
    if auto_mode:
        cands = sorted(
            d for d in os.listdir(extra_root)
            if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
        )
    else:
        cands = [
            s.strip() for s in explicit_subsets
            if s.strip() and os.path.isfile(os.path.join(extra_root, s.strip(), "sessions.jsonl.gz"))
        ]
    if not cands:
        return []

    def _run(s):
        return _probe_one_subset(
            s,
            os.path.join(extra_root, s, "sessions.jsonl.gz"),
            target_sig,
            res1_set,
            base_py_stride=base_py_stride,
            allow_single_tool=allow_single_tool,
            allow_split_tool=allow_split_tool,
        )

    specs: List[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, len(cands))) as ex:
        for sp in ex.map(_run, cands):
            if sp is None:
                continue
            if sp["n_res1_probe"] < 8:
                continue
            if require_think and float(target_sig.get("think_rate", 0.0)) >= 0.50:
                if sp["think_rate"] < 0.50 * float(target_sig["think_rate"]):
                    continue
            if auto_mode and sp["mode"] == "incompatible":
                continue
            specs.append(sp)
    specs.sort(key=lambda sp: (-float(sp.get("auto_weight", 1.0)), str(sp.get("subset", ""))))
    return specs


# --------------------------------------------------------------------- deterministic schema & output rewrite
def _repo_to_workspace_path(repo_key: str, tgt_ws_root: str, dunder_ver: bool) -> str:
    root = tgt_ws_root.rstrip("/")
    if not root:
        return ""
    rk = (repo_key or "").strip()
    if not rk:
        return f"{root}/repo__1.0" if dunder_ver else f"{root}/repo"
    if not dunder_ver:
        return f"{root}/{rk}"
    if "__" in rk:
        return f"{root}/{rk}__1.0" if not _RE_VER_SUFFIX.search(rk) else f"{root}/{rk}"
    if "/" in rk:
        org, name = rk.split("/", 1)
        return f"{root}/{org}__{name}__1.0"
    if "_" in rk:
        org, name = rk.split("_", 1)
        return f"{root}/{org}__{name}__1.0"
    return f"{root}/{rk}__1.0"


def _unwrap_json_tool_responses(txt: str) -> str:
    """Losslessly unwrap JSON-envelope `<tool_response>{...}</tool_response>` into raw stdout text."""
    if _TR_OPEN not in txt:
        return txt

    def _repl(m: re.Match) -> str:
        body = m.group(1)
        if not (body.startswith("{") and body.endswith("}")):
            return m.group(0)
        try:
            d = json.loads(body)
        except Exception:
            return m.group(0)
        if not isinstance(d, dict):
            return m.group(0)
        if "output" in d and isinstance(d["output"], str):
            out_s = d["output"]
        elif ("output_head" in d) or ("output_tail" in d):
            h = str(d.get("output_head") or "")
            t = str(d.get("output_tail") or "")
            out_s = (h + "\n...[truncated]...\n" + t) if (h and t) else (h or t)
        else:
            strs = [v for v in d.values() if isinstance(v, str)]
            if not strs:
                return m.group(0)
            out_s = max(strs, key=len)
        return f"{_TR_OPEN}{out_s}{_TR_CLOSE}"

    return _RE_TR_BLOCK.sub(_repl, txt)


def _rewrite_tail_sentinel_tc(
    txt: str, tgt_empty_tool: str, tc_open_ws: str = "\n", tc_close_ws: str = "\n"
) -> str:
    """Replace synthetic uppercase-sentinel terminal shell call with target empty-arg terminal call."""
    if not tgt_empty_tool:
        return txt
    last_open = txt.rfind("<tool_call>")
    if last_open < 0:
        return txt
    last_close = txt.find("</tool_call>", last_open)
    if last_close < 0:
        return txt
    inner = txt[last_open + len("<tool_call>") : last_close].strip()
    try:
        obj = json.loads(inner)
    except Exception:
        return txt
    if not isinstance(obj, dict):
        return txt
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return txt
    if isinstance(args, dict) and len(args) == 1:
        v0 = next(iter(args.values()))
        if isinstance(v0, str) and _RE_UPPER_SENTINEL.match(v0):
            payload = json.dumps({"name": tgt_empty_tool, "arguments": {}}, ensure_ascii=False)
            rep = f"<tool_call>{tc_open_ws}{payload}{tc_close_ws}</tool_call>"
            return txt[:last_open] + rep + txt[last_close + len("</tool_call>") :]
    return txt


def _truncate_post_review_tail(txt: str, pat_rev: re.Pattern) -> str:
    """Truncate right after the first terminal call's `<|eot_id|>` when followed by a review assistant turn."""
    i0 = txt.find(_SYS_HDR)
    lo_s = (txt.find(_EOT, i0) + len(_EOT)) if (0 <= i0 <= 64 and txt.find(_EOT, i0) > i0) else 0
    m_rev = pat_rev.search(txt, lo_s)
    if m_rev is not None and txt.find(_ASST_HDR, m_rev.end()) > 0:
        cut = m_rev.end()
        if txt.startswith(_EOT, cut):
            cut += len(_EOT)
        return txt[:cut]
    return txt


def _apply_split_tool_rewrite(
    txt: str, rewrite_map: Dict[str, dict], tc_open_ws: str = "\n", tc_close_ws: str = "\n"
) -> str:
    """Rewrite split-tool `<tool_call>` blocks into primary enum-dispatched calls in exact causal key order."""
    if not rewrite_map or "<tool_call>" not in txt:
        return txt

    def _repl(m: re.Match) -> str:
        try:
            obj = json.loads(m.group(2))
        except Exception:
            return m.group(0)
        if not isinstance(obj, dict):
            return m.group(0)
        nm = obj.get("name")
        if not isinstance(nm, str):
            return m.group(0)
        rule = rewrite_map.get(nm)
        if not rule:
            return m.group(0)
        args = obj.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return m.group(0)
        if not isinstance(args, dict):
            return m.group(0)

        raw_args: Dict[str, object] = {}
        ek = rule.get("enum_key")
        if ek is not None:
            raw_args[ek] = rule.get("enum_val")
        for sk, tk in (rule.get("kmap") or {}).items():
            if sk in args:
                raw_args[tk] = args[sk]
        ips = rule.get("int_pair_spec")
        if ips is not None and len(ips) == 3:
            k_a, k_b, tk_rng = ips
            va, vb = args.get(k_a), args.get(k_b)
            if isinstance(va, int) and not isinstance(va, bool) and isinstance(vb, int) and not isinstance(vb, bool):
                if va >= 0 and vb > 0:
                    raw_args[tk_rng] = [va, va + vb - 1]

        new_args: Dict[str, object] = {}
        for k in rule.get("key_order") or ():
            if k in raw_args:
                new_args[k] = raw_args[k]
        for k, v in raw_args.items():
            if k not in new_args:
                new_args[k] = v

        payload = json.dumps({"name": rule["target_tool"], "arguments": new_args}, ensure_ascii=False)
        return f"<tool_call>{tc_open_ws}{payload}{tc_close_ws}</tool_call>"

    return _RE_TC_BLOCK.sub(_repl, txt)


def apply_schema_norm(
    txt: str,
    repo_key: str,
    oh_sys_block: str = "",
    tool_map: Optional[Dict[str, str]] = None,
    rewrite_map: Optional[Dict[str, dict]] = None,
    src_ws_root: str = "",
    short_ws_root: str = "",
    tgt_ws_root: str = "",
    tgt_ws_dunder_ver: bool = True,
    obs_banner: str = "",
    unwrap_json_tr: bool = False,
    rewrite_sentinel_tc: bool = False,
    strip_review_tail_tool: str = "",
    tgt_empty_tool: str = "",
    tc_open_ws: str = "\n",
    tc_close_ws: str = "\n",
    replace_sys: bool = True,
) -> str:
    """Apply dynamically-discovered lossless schema, split-tool, review-loop, & tool-output normalization."""
    txt = strip_bos_eos_markers(txt)
    if replace_sys and oh_sys_block:
        i0 = txt.find(_SYS_HDR)
        if 0 <= i0 <= 64:
            i1 = txt.find(_EOT, i0)
            if i1 > i0:
                txt = txt[:i0] + oh_sys_block + txt[i1 + len(_EOT):]
    if strip_review_tail_tool:
        pat_rev = re.compile(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"'
            + re.escape(strip_review_tail_tool)
            + r'"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
        )
        txt = _truncate_post_review_tail(txt, pat_rev)
    if rewrite_sentinel_tc and tgt_empty_tool:
        txt = _rewrite_tail_sentinel_tc(txt, tgt_empty_tool, tc_open_ws=tc_open_ws, tc_close_ws=tc_close_ws)
    if rewrite_map:
        txt = _apply_split_tool_rewrite(txt, rewrite_map, tc_open_ws=tc_open_ws, tc_close_ws=tc_close_ws)
    elif tool_map:
        for src_name, dst_name in tool_map.items():
            pat = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(src_name) + r'"')
            txt = pat.sub(r'\1"' + dst_name + '"', txt)
    if unwrap_json_tr:
        txt = _unwrap_json_tool_responses(txt)
    if obs_banner:
        pat_obs = re.compile(r"<tool_response>\s*" + re.escape(obs_banner) + r"\s*\n?")
        txt = pat_obs.sub("<tool_response>", txt)
    if src_ws_root and tgt_ws_root and (src_ws_root in txt):
        dst_ws = _repo_to_workspace_path(repo_key, tgt_ws_root, tgt_ws_dunder_ver)
        if dst_ws:
            pat_ws = re.compile(re.escape(src_ws_root) + r"(?![A-Za-z0-9_-])")
            txt = pat_ws.sub(dst_ws, txt)
    elif short_ws_root and tgt_ws_root:
        slug = _short_repo_slug(repo_key)
        if slug and len(slug) >= 2:
            src_slug_path = f"{short_ws_root.rstrip('/')}/{slug}"
            if src_slug_path in txt:
                dst_ws = _repo_to_workspace_path(repo_key, tgt_ws_root, tgt_ws_dunder_ver)
                if dst_ws and dst_ws != src_slug_path:
                    pat_sw = re.compile(re.escape(src_slug_path) + r"(?![A-Za-z0-9_-])")
                    txt = pat_sw.sub(dst_ws, txt)
    return txt


def parse_subset_weights(spec: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not spec or spec.strip().lower() == "auto":
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            k, v = tok.split(":", 1)
            try:
                out[k.strip()] = max(0.05, float(v.strip()))
            except ValueError:
                pass
        else:
            out[tok] = 1.0
    return out


# --------------------------------------------------------------------- worker process (CPU-only)
def _shm_has_headroom(out_dir: str) -> bool:
    try:
        u = shutil.disk_usage(out_dir)
        min_free = min(12 << 30, int(0.18 * u.total))
        return u.free >= max(64 << 20, min_free)
    except OSError:
        return True


def _extra_worker_main(cfg: dict) -> None:
    try:
        os.nice(10)
    except Exception:
        pass

    subset = str(cfg["subset"])
    path = str(cfg["path"])
    out_dir = str(cfg["out_dir"])
    tok_path = str(cfg["tok_path"])
    stop_flag = str(cfg["stop_flag"])
    parent_pid = int(cfg.get("parent_pid", 0))
    oh_sys_block = str(cfg.get("oh_sys_block", ""))
    oh_norm = bool(cfg.get("oh_norm", True))
    tool_map = dict(cfg.get("tool_map") or {})
    rewrite_map = dict(cfg.get("rewrite_map") or {})
    src_ws_root = str(cfg.get("src_ws_root", ""))
    short_ws_root = str(cfg.get("short_ws_root", ""))
    tgt_ws_root = str(cfg.get("tgt_ws_root", ""))
    tgt_ws_dunder_ver = bool(cfg.get("tgt_ws_dunder_ver", True))
    obs_banner = str(cfg.get("obs_banner", ""))
    unwrap_json_tr = bool(cfg.get("unwrap_json_tr", False))
    rewrite_sentinel_tc = bool(cfg.get("rewrite_sentinel_tc", False))
    strip_review_tail_tool = str(cfg.get("strip_review_tail_tool", ""))
    tgt_empty_tool = str(cfg.get("tgt_empty_tool", ""))
    tc_open_ws = str(cfg.get("tc_open_ws", "\n"))
    tc_close_ws = str(cfg.get("tc_close_ws", "\n"))
    mask_empty_args = bool(cfg.get("mask_empty_args", False))
    replace_sys = bool(cfg.get("replace_sys", False))
    do_norm = oh_norm and (
        bool(tool_map)
        or bool(rewrite_map)
        or bool(src_ws_root)
        or bool(short_ws_root)
        or bool(obs_banner)
        or unwrap_json_tr
        or rewrite_sentinel_tc
        or bool(strip_review_tail_tool)
        or replace_sys
    )

    only_res1 = bool(cfg.get("only_res1", True))
    require_think = bool(cfg.get("require_think", True))
    dom_lang = _canon_lang(str(cfg.get("dom_lang", "")))
    dom_stride = max(1, int(cfg.get("dom_stride", 1)))
    r2_keep_prob = float(cfg.get("r2_keep_prob", 1.0))
    repo_pps_cap = max(0, int(cfg.get("repo_pps_cap", 8)))
    shard_toks = max(200_000, int(cfg.get("shard_toks", 6_000_000)))
    max_toks = int(cfg.get("max_toks", 200_000_000))
    sub10_match = bool(cfg.get("sub10_match", False))

    try:
        fsize_gib = max(0.05, float(os.path.getsize(path)) / float(1 << 30)) if os.path.exists(path) else 1.0
    except OSError:
        fsize_gib = 1.0
    est_surv_toks = fsize_gib * (80_000_000.0 if sub10_match else 1_250_000_000.0)
    if max_toks > 0 and est_surv_toks > float(max_toks):
        p_eof_thin = max(0.02, min(1.0, (0.95 * float(max_toks)) / est_surv_toks))
        crc_eof_thresh = int(round(p_eof_thin * 4294967295.0))
    else:
        p_eof_thin = 1.0
        crc_eof_thresh = 0xFFFFFFFF
    crc_seed = (int(cfg.get("seed", 0)) * 2654435761 + zlib_crc32_str(subset)) & 0xFFFFFFFF
    holdout_repos = {canon_repo_key(r) for r in cfg.get("holdout_repos", []) if r}
    train_res1_repos = {canon_repo_key(r) for r in cfg.get("train_res1_repos", []) if r}
    enc_threads = max(1, int(cfg.get("enc_threads", 2)))
    batch_docs = max(4, int(cfg.get("batch_docs", 32)))
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + (zlib_crc32_str(subset) & 0xFFFF))

    tool_res = [
        (re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(sn) + r'"'), r'\1"' + dn + '"')
        for sn, dn in tool_map.items()
    ]
    obs_re = re.compile(r"<tool_response>\s*" + re.escape(obs_banner) + r"\s*\n?") if obs_banner else None
    ws_re = re.compile(re.escape(src_ws_root) + r"(?![A-Za-z0-9_-])") if (src_ws_root and tgt_ws_root) else None
    rev_re = (
        re.compile(
            r'<tool_call>\s*\{\s*"name"\s*:\s*"'
            + re.escape(strip_review_tail_tool)
            + r'"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
        )
        if strip_review_tail_tool
        else None
    )

    use_hf_tok = _is_hf_tokenizer_json(tok_path)
    if use_hf_tok:
        from tokenizers import Tokenizer as _HFTokenizer

        hf_tok = _HFTokenizer.from_file(tok_path)
        ctok = None
        tagger = None
        bos_id = int(
            cfg.get("bos_id")
            if cfg.get("bos_id") is not None
            else (hf_tok.token_to_id(_BOS_STR) if hf_tok.token_to_id(_BOS_STR) is not None else 128000)
        )
        eos_id = int(
            cfg.get("eos_id")
            if cfg.get("eos_id") is not None
            else (hf_tok.token_to_id(_EOS_STR) if hf_tok.token_to_id(_EOS_STR) is not None else 128001)
        )
        vocab_sz = int(hf_tok.get_vocab_size())
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        if script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import model as M
        import train as T

        hf_tok = None
        ctok = M.CopyTikTok.load(tok_path)
        tagger = T.ToolArgsTokenTagger(ctok, mask_empty_args=mask_empty_args)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        vocab_sz = int(getattr(ctok, "vocab_size", 32768))
    use_u32 = vocab_sz > 65535
    tok_dtype = np.uint32 if use_u32 else np.uint16
    tok_ext = ".toks.u32" if use_u32 else ".toks.u16"

    tok_buf: List[np.ndarray] = []
    cat_buf: List[np.ndarray] = []
    doc_lens: List[int] = []
    buf_toks = 0
    total_written_toks = 0
    shard_idx = 0

    batch_texts: List[str] = []
    repo_seen_counts: Dict[str, int] = {}
    n_seen = 0
    n_dom_r2 = 0
    n_accepted = 0
    n_deficit_acc = 0
    n_nondom_acc = 0
    n_holdout_rej = 0

    def flush_shard():
        nonlocal tok_buf, cat_buf, doc_lens, buf_toks, total_written_toks, shard_idx
        if not tok_buf:
            return
        if not _shm_has_headroom(out_dir):
            tok_buf = []
            cat_buf = []
            doc_lens = []
            buf_toks = 0
            return
        toks_arr = np.concatenate(tok_buf).astype(tok_dtype, copy=False)
        cats_arr = np.concatenate(cat_buf).astype(np.uint8, copy=False)
        offs_arr = np.zeros(len(doc_lens) + 1, dtype=np.int64)
        np.cumsum(np.asarray(doc_lens, dtype=np.int64), out=offs_arr[1:])

        stem = os.path.join(out_dir, f"{subset}_s{shard_idx:04d}")
        toks_arr.tofile(stem + tok_ext)
        cats_arr.tofile(stem + ".cats.u8")
        offs_arr.tofile(stem + ".offs.i64")
        meta = {
            "subset": subset,
            "shard_idx": shard_idx,
            "n_docs": len(doc_lens),
            "n_toks": int(len(toks_arr)),
            "stem": stem,
            "tok_dtype": "u32" if use_u32 else "u16",
            "oh_norm": bool(do_norm),
            "mask_empty_args": bool(mask_empty_args),
            "n_deficit": int(n_deficit_acc),
            "n_nondom": int(n_nondom_acc),
            "n_holdout_rej": int(n_holdout_rej),
        }
        tmp_rdy = stem + ".ready.tmp"
        rdy = stem + ".ready"
        with open(tmp_rdy, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_rdy, rdy)

        total_written_toks += int(len(toks_arr))
        shard_idx += 1
        tok_buf = []
        cat_buf = []
        doc_lens = []
        buf_toks = 0

    def flush_batch():
        nonlocal batch_texts, buf_toks
        if not batch_texts:
            return
        if len(batch_texts) > 1:
            perm = rng.permutation(len(batch_texts))
            batch_texts = [batch_texts[int(i)] for i in perm]
        if use_hf_tok:
            cur_texts = batch_texts
            batch_texts = []
            encs = hf_tok.encode_batch(cur_texts, add_special_tokens=False)
            for txt_i, enc in zip(cur_texts, encs):
                ids_raw = enc.ids
                if not ids_raw or len(ids_raw) < 32:
                    continue
                n = len(ids_raw) + 2
                arr = np.empty(n, dtype=tok_dtype)
                arr[0] = bos_id
                arr[1:-1] = np.asarray(ids_raw, dtype=tok_dtype)
                arr[-1] = eos_id
                cats = np.zeros(n, dtype=np.uint8)
                cats[1:-1] = tag_hf_encoding(txt_i, arr[1:-1], enc.offsets, mask_empty_args=mask_empty_args)
                tok_buf.append(arr)
                cat_buf.append(cats)
                doc_lens.append(n)
                buf_toks += n
                if buf_toks >= shard_toks:
                    flush_shard()
        else:
            try:
                enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
            except Exception:
                enc_list = [ctok.encode(x) for x in batch_texts]
            batch_texts = []
            for ids_raw in enc_list:
                if not ids_raw or len(ids_raw) < 32:
                    continue
                n = len(ids_raw) + 2
                arr = np.empty(n, dtype=tok_dtype)
                arr[0] = bos_id
                arr[1:-1] = np.asarray(ids_raw, dtype=tok_dtype)
                arr[-1] = eos_id
                cats = tagger.tag_session_slice(arr[:-1].astype(np.int64), 0, n)
                tok_buf.append(arr)
                cat_buf.append(cats)
                doc_lens.append(n)
                buf_toks += n
                if buf_toks >= shard_toks:
                    flush_shard()

    if not os.path.exists(path):
        return

    for ln in _iter_gz_lines(path):
        if os.path.exists(stop_flag):
            break
        if (n_seen & 63) == 0:
            if parent_pid > 1 and os.getppid() != parent_pid:
                break
            if not _shm_has_headroom(out_dir):
                break
        if max_toks > 0 and (total_written_toks + buf_toks) >= max_toks:
            break
        n_seen += 1
        hdr, tail = _meta_slices(ln)
        if only_res1 and not _is_resolved_1_bytes(hdr, tail):
            continue
        if crc_eof_thresh < 0xFFFFFFFF:
            if (zlib.crc32(hdr, crc_seed) & 0xFFFFFFFF) > crc_eof_thresh:
                continue

        mr = _search_meta_re(_RE_RK_B, hdr, tail)
        rk_raw = mr.group(1).decode("utf-8", "ignore") if mr is not None else ""
        rk_c = canon_repo_key(rk_raw)

        if rk_c and rk_c in holdout_repos:
            n_holdout_rej += 1
            continue
        if sub10_match and rk_c:
            if not hashlib.sha1(rk_c.encode("utf-8")).hexdigest().endswith("0"):
                continue

        ml = _search_meta_re(_RE_LANG_B, hdr, tail)
        lang = _canon_lang(ml.group(1).decode("utf-8", "ignore")) if ml is not None else ""
        is_dom_lang = bool(dom_lang) and (lang == dom_lang)
        is_deficit = bool(rk_c) and bool(train_res1_repos) and (rk_c not in train_res1_repos)

        if not is_deficit:
            if is_dom_lang and dom_stride > 1:
                n_dom_r2 += 1
                if (n_dom_r2 % dom_stride) != 1:
                    continue
            if r2_keep_prob < 0.999 and rk_c and bool(train_res1_repos):
                if float(rng.random()) >= r2_keep_prob:
                    continue

        if repo_pps_cap > 0 and rk_c:
            k_seen = repo_seen_counts.get(rk_c, 0) + 1
            repo_seen_counts[rk_c] = k_seen
            if k_seen > repo_pps_cap:
                if float(rng.random()) >= math.sqrt(float(repo_pps_cap) / float(k_seen)):
                    continue

        if require_think and (b"<think>" not in ln):
            continue

        try:
            obj = json.loads(ln)
        except Exception:
            continue
        txt = obj.get("text", "")
        if not txt or len(txt) < 128:
            continue
        if require_think and ("<think>" not in txt):
            continue
        rk2_raw = obj.get("repo_key") or obj.get("repo") or rk_raw
        rk2_c = canon_repo_key(rk2_raw)
        if rk2_c and rk2_c in holdout_repos:
            n_holdout_rej += 1
            continue

        txt = strip_bos_eos_markers(txt)
        if do_norm:
            if replace_sys and oh_sys_block:
                i0 = txt.find(_SYS_HDR)
                if 0 <= i0 <= 64:
                    i1 = txt.find(_EOT, i0)
                    if i1 > i0:
                        txt = txt[:i0] + oh_sys_block + txt[i1 + len(_EOT):]
            if rev_re is not None:
                txt = _truncate_post_review_tail(txt, rev_re)
            if rewrite_sentinel_tc and tgt_empty_tool:
                txt = _rewrite_tail_sentinel_tc(txt, tgt_empty_tool, tc_open_ws=tc_open_ws, tc_close_ws=tc_close_ws)
            if rewrite_map:
                txt = _apply_split_tool_rewrite(txt, rewrite_map, tc_open_ws=tc_open_ws, tc_close_ws=tc_close_ws)
            else:
                for pat, rep in tool_res:
                    txt = pat.sub(rep, txt)
            if unwrap_json_tr:
                txt = _unwrap_json_tool_responses(txt)
            if obs_re is not None:
                txt = obs_re.sub("<tool_response>", txt)
            if ws_re is not None and (src_ws_root in txt):
                dst_ws = _repo_to_workspace_path(rk2_raw, tgt_ws_root, tgt_ws_dunder_ver)
                if dst_ws:
                    txt = ws_re.sub(dst_ws, txt)
            elif short_ws_root and tgt_ws_root:
                slug = _short_repo_slug(rk2_raw)
                if slug and len(slug) >= 2:
                    src_slug_path = f"{short_ws_root.rstrip('/')}/{slug}"
                    if src_slug_path in txt:
                        dst_ws = _repo_to_workspace_path(rk2_raw, tgt_ws_root, tgt_ws_dunder_ver)
                        if dst_ws and dst_ws != src_slug_path:
                            pat_sw = re.compile(re.escape(src_slug_path) + r"(?![A-Za-z0-9_-])")
                            txt = pat_sw.sub(dst_ws, txt)

        n_accepted += 1
        if is_deficit:
            n_deficit_acc += 1
        if not is_dom_lang:
            n_nondom_acc += 1
        batch_texts.append(txt)
        if len(batch_texts) >= batch_docs:
            flush_batch()

    flush_batch()
    if buf_toks >= max(64_000, shard_toks // 6):
        flush_shard()


def zlib_crc32_str(s: str) -> int:
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


def _avail_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 8)


# --------------------------------------------------------------------- rank-0 subprocess manager
class ExtraShardStreamer:
    """Rank-0 multi-file isolated subprocess controller writing atomic shards to `/dev/shm`.

    Automatically scales concurrency and encoding threads to `len(os.sched_getaffinity(0))` so both
    2-4 core CPU smoke containers and 64-128 core `8xH100` nodes run at `0.000s` GPU stall.
    """

    def __init__(
        self,
        extra_root: str,
        explicit_subsets: Sequence[str],
        target_sig: dict,
        tok_path: str,
        oh_norm: bool = True,
        allow_single_tool: bool = True,
        allow_split_tool: bool = True,
        only_res1: bool = True,
        require_think: bool = True,
        base_py_stride: int = 2,
        repo_pps_cap: int = 8,
        shard_toks: int = 6_000_000,
        max_toks_per_subset: int = 400_000_000,
        sub10_match: bool = False,
        holdout_repos: Optional[Sequence[str]] = None,
        train_res1_repos: Optional[Sequence[str]] = None,
        primary_sessions_gz: Optional[str] = None,
        enc_threads: int = 0,
        seed: int = 0,
    ):
        shm_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
        self.out_dir = tempfile.mkdtemp(prefix="extra_shm_", dir=shm_base)
        self.stop_flag = os.path.join(self.out_dir, "STOP")
        self._lock = threading.Lock()
        self.procs: List[Tuple[str, subprocess.Popen]] = []
        self._seen_ready: set = set()
        self._reported_err: set = set()
        self.subset_specs: List[dict] = []
        self.subsets: List[str] = []
        self.auto_weights: Dict[str, float] = {}
        self.discovery_done = False
        self._stopped = False

        this_file = os.path.abspath(__file__)
        parent_pid = os.getpid()
        n_cpus = _avail_cpus()
        max_conc = max(1, min(12, n_cpus // 2 if n_cpus <= 12 else min(12, max(4, n_cpus // 6))))
        eff_enc_threads = int(enc_threads) if int(enc_threads) > 0 else (1 if n_cpus <= 12 else max(2, min(4, n_cpus // 24)))

        hold_list = sorted({canon_repo_key(r) for r in (holdout_repos or []) if r})
        res1_list_init = sorted({canon_repo_key(r) for r in (train_res1_repos or []) if r})

        def _bg_discover_and_spawn():
            try:
                t_d0 = time.perf_counter()
                eff_sig = dict(target_sig) if target_sig else {}
                res1_list = list(res1_list_init)
                if primary_sessions_gz and os.path.isfile(primary_sessions_gz) and (not res1_list or not eff_sig):
                    gz_sig, gz_res1 = extract_primary_signature_from_gz(primary_sessions_gz, max_docs=120)
                    if gz_sig:
                        eff_sig = gz_sig
                    if not res1_list and gz_res1:
                        res1_list = sorted({canon_repo_key(r) for r in gz_res1 if r})
                oh_sys_block = str(eff_sig.get("sys_block", ""))
                specs = discover_extra_subsets(
                    extra_root=extra_root,
                    target_sig=eff_sig,
                    explicit_subsets=explicit_subsets,
                    train_res1_repos=res1_list,
                    base_py_stride=base_py_stride,
                    require_think=require_think,
                    allow_single_tool=allow_single_tool,
                    allow_split_tool=allow_split_tool,
                )
                with self._lock:
                    if self._stopped or os.path.exists(self.stop_flag):
                        self.discovery_done = True
                        return
                    self.subset_specs = list(specs)
                    self.subsets = [str(sp["subset"]) for sp in specs]
                    self.auto_weights = {str(sp["subset"]): float(sp.get("auto_weight", 1.0)) for sp in specs}

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["TOKENIZERS_PARALLELISM"] = "false"

                cfgs_to_run: List[Tuple[str, str]] = []
                for sp in specs:
                    sub = str(sp["subset"])
                    gz_path = str(sp.get("path") or os.path.join(extra_root, sub, "sessions.jsonl.gz"))
                    if not os.path.exists(gz_path):
                        continue
                    cfg = {
                        "subset": sub,
                        "path": gz_path,
                        "out_dir": self.out_dir,
                        "tok_path": tok_path,
                        "stop_flag": self.stop_flag,
                        "parent_pid": parent_pid,
                        "seed": int(seed),
                        "oh_sys_block": oh_sys_block,
                        "oh_norm": bool(oh_norm),
                        "tool_map": dict(sp.get("tool_map") or {}),
                        "rewrite_map": dict(sp.get("rewrite_map") or {}),
                        "src_ws_root": str(sp.get("src_ws_root", "")),
                        "short_ws_root": str(sp.get("short_ws_root", "")),
                        "tgt_ws_root": str(sp.get("tgt_ws_root", "")),
                        "tgt_ws_dunder_ver": bool(sp.get("tgt_ws_dunder_ver", True)),
                        "obs_banner": str(sp.get("obs_banner", "")),
                        "unwrap_json_tr": bool(sp.get("unwrap_json_tr", False)),
                        "rewrite_sentinel_tc": bool(sp.get("rewrite_sentinel_tc", False)),
                        "strip_review_tail_tool": str(sp.get("strip_review_tail_tool", "")),
                        "tgt_empty_tool": str(sp.get("tgt_empty_tool", "")),
                        "tc_open_ws": str(sp.get("tc_open_ws", "\n")),
                        "tc_close_ws": str(sp.get("tc_close_ws", "\n")),
                        "mask_empty_args": bool(sp.get("mask_empty_args", False)),
                        "replace_sys": bool(sp.get("replace_sys", False)),
                        "only_res1": bool(only_res1),
                        "require_think": bool(require_think),
                        "dom_lang": str(sp.get("dom_lang", "")),
                        "dom_stride": int(sp.get("dom_stride", 1)),
                        "r2_keep_prob": float(sp.get("r2_keep_prob", 1.0)),
                        "repo_pps_cap": int(repo_pps_cap),
                        "shard_toks": int(shard_toks),
                        "max_toks": int(max_toks_per_subset),
                        "sub10_match": bool(sub10_match),
                        "holdout_repos": hold_list,
                        "train_res1_repos": res1_list,
                        "enc_threads": int(eff_enc_threads),
                    }
                    cfg_path = os.path.join(self.out_dir, f"cfg_{sub}.json")
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f)
                    cfgs_to_run.append((sub, cfg_path))

                desc = [
                    f"{sp['subset']}({sp['mode']},n_rw={len(sp.get('rewrite_map') or sp.get('tool_map') or {})},"
                    f"rev={int(bool(sp.get('strip_review_tail_tool')))},json_tr={int(sp['unwrap_json_tr'])},"
                    f"mask_ea={int(sp['mask_empty_args'])},r2={sp['r2_keep_prob']},w={sp['auto_weight']})"
                    for sp in specs
                ]
                print(
                    f"[extra-v6] async discovery ({time.perf_counter() - t_d0:.2f}s) {len(cfgs_to_run)} subsets "
                    f"(max_conc={max_conc}, enc_th={eff_enc_threads}, cpus={n_cpus}): "
                    f"{', '.join(desc)} holdout={len(hold_list)} res1={len(res1_list)}",
                    flush=True,
                )

                active: List[Tuple[str, subprocess.Popen]] = []
                idx_next = 0
                while idx_next < len(cfgs_to_run) and not (self._stopped or os.path.exists(self.stop_flag)):
                    active = [(s, pr) for (s, pr) in active if pr.poll() is None]
                    if len(active) < max_conc:
                        sub, cfg_path = cfgs_to_run[idx_next]
                        idx_next += 1
                        err_f = open(os.path.join(self.out_dir, f"worker_{sub}.err"), "wb")
                        p = subprocess.Popen(
                            [sys.executable, this_file, "--worker", cfg_path],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=err_f,
                        )
                        err_f.close()
                        active.append((sub, p))
                        with self._lock:
                            self.procs.append((sub, p))
                            self.discovery_done = True
                    else:
                        time.sleep(0.25)
                with self._lock:
                    self.discovery_done = True
            except Exception:
                traceback.print_exc()
                with self._lock:
                    self.discovery_done = True

        self._launch_thread = threading.Thread(target=_bg_discover_and_spawn, daemon=True)
        self._launch_thread.start()

    def get_auto_weights(self) -> Dict[str, float]:
        with self._lock:
            return dict(self.auto_weights)

    def poll_new_shards(self) -> List[dict]:
        new_meta: List[dict] = []
        if not os.path.isdir(self.out_dir):
            return new_meta
        for fn in sorted(os.listdir(self.out_dir)):
            if not fn.endswith(".ready") or fn in self._seen_ready:
                continue
            full = os.path.join(self.out_dir, fn)
            try:
                with open(full, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self._seen_ready.add(fn)
                new_meta.append(meta)
            except Exception:
                continue
        with self._lock:
            procs = list(self.procs)
        for sub, p in procs:
            rc = p.poll()
            if rc is not None and rc != 0 and sub not in self._reported_err:
                self._reported_err.add(sub)
                err_p = os.path.join(self.out_dir, f"worker_{sub}.err")
                msg = ""
                try:
                    with open(err_p, "r", encoding="utf-8", errors="replace") as ef:
                        msg = ef.read()[-600:].strip()
                except Exception:
                    pass
                print(f"[extra-v5] WARNING worker {sub} exited rc={rc}: {msg}", flush=True)
        return new_meta

    def alive_count(self) -> int:
        with self._lock:
            procs = list(self.procs)
        return sum(1 for _, p in procs if p.poll() is None)

    def stop_workers(self) -> None:
        with self._lock:
            self._stopped = True
        try:
            with open(self.stop_flag, "w", encoding="utf-8") as f:
                f.write("1")
        except Exception:
            pass
        try:
            self._launch_thread.join(timeout=2.0)
        except Exception:
            pass
        with self._lock:
            procs = list(self.procs)
        for _, p in procs:
            try:
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.terminate()
                except Exception:
                    pass
        for _, p in procs:
            try:
                p.wait(timeout=2.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def stop_and_cleanup(self) -> None:
        self.stop_workers()
        try:
            shutil.rmtree(self.out_dir, ignore_errors=True)
        except Exception:
            pass


# --------------------------------------------------------------------- all-rank thread-safe shard pool
def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047 : T : 2048] = eos_id


class ExtraShardPool:
    """Thread-safe all-rank memmap pool sampling weighted balanced windows across mounted subsets,
    with disjoint multi-window trajectory tiling for `>T` sessions and 2048-segmented tail padding."""

    def __init__(
        self,
        bos_id: int,
        eos_id: int,
        seed: int = 0,
        ctx_warmup: int = 4096,
        subset_weights: Optional[Dict[str, float]] = None,
        extra_cat_offset: int = 0,
        canon_lut: Optional[np.ndarray] = None,
        argdense_k: int = 1,
        intra_doc_argdense: bool = True,
        win_sample_mode: str = "prop_exact",
        prop_exact_alpha: float = 0.05,
        rank: int = 0,
        world_size: int = 1,
        deck_seed: Optional[int] = None,
    ):
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.ctx_warmup = int(ctx_warmup)
        self.extra_cat_offset = int(extra_cat_offset)
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64) if canon_lut is not None else None
        self.argdense_k = max(1, int(argdense_k))
        self.intra_doc_argdense = bool(intra_doc_argdense)
        self.win_sample_mode = str(win_sample_mode)
        self.prop_exact_alpha = max(0.0, float(prop_exact_alpha))
        self.world_size = max(1, int(world_size))
        self.rank = int(rank) % self.world_size
        self._deck_seed = int(seed if deck_seed is None else deck_seed)
        self.subset_weights = dict(subset_weights or {})
        self._rng = np.random.default_rng(int(seed))
        self._lock = threading.Lock()
        self._by_sub: Dict[str, List[dict]] = {}
        self._pending_segs: Dict[str, deque] = {}
        self._mounted_stems: set = set()
        self.total_shards = 0
        self.total_docs = 0
        self.total_toks = 0
        self.bins_sampled = 0
        self.bins_by_sub: Dict[str, int] = {}

    def set_argdense_k(self, k: int) -> None:
        with self._lock:
            self.argdense_k = max(1, int(k))

    def update_subset_weights(self, weights: Dict[str, float]) -> None:
        with self._lock:
            for k, v in (weights or {}).items():
                self.subset_weights[str(k)] = max(0.05, float(v))

    def has_shards(self) -> bool:
        with self._lock:
            return self.total_shards > 0

    @staticmethod
    def _build_arg_cs(cats: np.ndarray) -> np.ndarray:
        """Compact block-64 `int32` prefix sum of `(cats >= 6)` for O(1) `best-of-K` scoring."""
        n = len(cats)
        n_blk = (n + 63) // 64
        pad_n = n_blk * 64
        is_arg = (cats == 6) | (cats == 7)
        if pad_n > n:
            buf = np.zeros(pad_n, dtype=np.uint8)
            buf[:n] = is_arg
            blk = buf.reshape(n_blk, 64).sum(axis=1, dtype=np.int32)
        else:
            blk = is_arg.reshape(n_blk, 64).sum(axis=1, dtype=np.int32)
        cs = np.zeros(n_blk + 1, dtype=np.int32)
        np.cumsum(blk, out=cs[1:])
        return cs

    @staticmethod
    def _seg_arg_density(sh: dict, a: int, b: int) -> float:
        cs = sh["arg_cs"]
        i0 = a >> 6
        i1 = min(len(cs) - 1, (b + 63) >> 6)
        if i1 <= i0:
            return 0.0
        return float(cs[i1] - cs[i0]) / float(max(64, (i1 - i0) << 6))

    def _sample_prop_lo(self, sh: dict, a: int, dlen: int, T: int, alpha: float) -> int:
        """Exact `PropExact` window start sampling (`p(s) ~ n_args(s) + alpha * mean`) via block-64 `arg_cs`."""
        span = dlen - T
        if span <= 0:
            return a
        cs = sh["arg_cs"]
        cs_max = len(cs) - 1
        grid_lo = np.arange(0, span + 1, 64, dtype=np.int64)
        i0 = (a + grid_lo) >> 6
        i1 = np.minimum(cs_max, (a + grid_lo + T + 63) >> 6)
        counts = np.maximum(0, cs[i1] - cs[i0]).astype(np.float64)
        tot = float(counts.sum())
        if tot <= 0.0:
            return a + int(self._rng.integers(0, span + 1))
        w = counts + float(alpha) * (tot / float(len(counts)))
        cdf = np.cumsum(w)
        idx = int(np.searchsorted(cdf, float(self._rng.random()) * float(cdf[-1]), side="right"))
        if idx >= len(grid_lo):
            idx = len(grid_lo) - 1
        jit = int(self._rng.integers(0, 64))
        return a + min(span, int(grid_lo[idx]) + jit)

    def mount_shards(self, meta_list: Sequence[dict]) -> int:
        added = 0
        with self._lock:
            for m in meta_list:
                stem = str(m["stem"])
                if stem in self._mounted_stems:
                    continue
                is_u32 = (str(m.get("tok_dtype", "u16")) == "u32") or os.path.exists(stem + ".toks.u32")
                t_path = stem + (".toks.u32" if is_u32 else ".toks.u16")
                c_path = stem + ".cats.u8"
                o_path = stem + ".offs.i64"
                if not (os.path.exists(t_path) and os.path.exists(c_path) and os.path.exists(o_path)):
                    continue
                toks = np.memmap(t_path, dtype=(np.uint32 if is_u32 else np.uint16), mode="r")
                cats = np.memmap(c_path, dtype=np.uint8, mode="r")
                offs = np.fromfile(o_path, dtype=np.int64)
                if len(offs) < 2:
                    continue
                sub = str(m["subset"])
                rec = {
                    "subset": sub,
                    "stem": stem,
                    "toks": toks,
                    "cats": cats,
                    "offs": offs,
                    "arg_cs": self._build_arg_cs(cats),
                    "n_docs": len(offs) - 1,
                }
                self._by_sub.setdefault(sub, []).append(rec)
                self._pending_segs.setdefault(sub, deque())
                self._mounted_stems.add(stem)
                self.total_shards += 1
                self.total_docs += rec["n_docs"]
                self.total_toks += int(len(toks))
                added += 1
        return added

    def summary(self) -> dict:
        with self._lock:
            return {
                "total_shards": int(self.total_shards),
                "total_docs": int(self.total_docs),
                "total_toks": int(self.total_toks),
                "bins_sampled": int(self.bins_sampled),
                "subsets": {k: len(v) for k, v in sorted(self._by_sub.items())},
                "bins_by_sub": dict(sorted(self.bins_by_sub.items())),
            }

    @staticmethod
    def _retag_window_copy_to_synth(
        win_ids: np.ndarray,
        c_seg: np.ndarray,
        sf: int,
        canon_lut: Optional[np.ndarray],
        force: bool = False,
    ) -> None:
        """Antecedent-consistent `cat=7 -> cat=6` re-tagging on mid-document windows (24-bit hash)."""
        if (sf <= 0 and not force) or len(win_ids) < 2:
            return
        if sf == 0 and len(c_seg) > 0 and c_seg[0] == 7:
            c_seg[0] = 6
        rel7 = np.flatnonzero(c_seg == 7)
        if len(rel7) == 0:
            return
        p7 = sf + rel7
        p7_m = p7 >= 1
        if not np.all(p7_m):
            rel7 = rel7[p7_m]
            p7 = p7[p7_m]
            if len(rel7) == 0:
                return
        if canon_lut is not None:
            canon = canon_lut[np.clip(win_ids, 0, len(canon_lut) - 1)]
        else:
            canon = win_ids.astype(np.int64, copy=False)
        bg = (canon[:-1] << 24) | canon[1:]
        i7 = p7 - 1
        uniq, inv = np.unique(bg[i7], return_inverse=True)
        U = len(uniq)
        idx_c = np.searchsorted(uniq, bg)
        hit = (idx_c < U) & (uniq[np.minimum(idx_c, U - 1)] == bg)
        q_c = np.flatnonzero(hit)
        u_c = idx_c[q_c]
        first_q = np.full(U, len(win_ids) + 1, dtype=np.int64)
        if len(q_c) > 0:
            np.minimum.at(first_q, u_c, q_c)
        no_ant = ~(first_q[inv] < i7)
        if np.any(no_ant):
            c_seg[rel7[no_ant]] = 6

    @staticmethod
    def _copy_seg_into(
        ids: np.ndarray,
        cats: np.ndarray,
        elig: np.ndarray,
        pos: int,
        sh: dict,
        a_lo: int,
        a_hi: int,
        sf: int,
        orphan_damp: bool,
        orphan_prefix: int,
        extra_cat_offset: int = 0,
        canon_lut: Optional[np.ndarray] = None,
        is_mid_doc: bool = False,
    ) -> int:
        L = a_hi - a_lo
        ids[pos : pos + L] = sh["toks"][a_lo:a_hi]
        if sf < L:
            elig[pos + sf : pos + L] = True
            need_retag = (sf > 0) or is_mid_doc
            if need_retag or (orphan_damp and sf > 0 and orphan_prefix > sf) or extra_cat_offset > 0:
                c_seg = np.array(sh["cats"][a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                if need_retag:
                    ExtraShardPool._retag_window_copy_to_synth(
                        ids[pos : pos + L], c_seg, sf, canon_lut, force=is_mid_doc
                    )
                if orphan_damp and sf > 0 and orphan_prefix > sf:
                    damp_end = min(len(c_seg), orphan_prefix - sf)
                    if damp_end > 0:
                        pre = c_seg[:damp_end]
                        pre[pre == 7] = 9
                if extra_cat_offset > 0:
                    c_seg = c_seg + np.uint8(extra_cat_offset)
                cats[pos + sf : pos + L] = c_seg
            else:
                cats[pos + sf : pos + L] = sh["cats"][a_lo + sf : a_hi]
        return pos + L

    def _pop_shard_doc(self, shards: List[dict]) -> Tuple[dict, int, int]:
        """Draw one document from a randomly chosen mounted shard via globally rank-disjoint per-shard epoch decks."""
        sh = shards[int(self._rng.integers(0, len(shards)))]
        dk = sh.get("_deck")
        if not dk:
            n_docs = int(sh["n_docs"])
            ep = int(sh.get("_epoch", 0))
            if self.world_size > 1:
                stem_key = os.path.basename(str(sh["stem"])).encode("utf-8")
                h64 = int.from_bytes(hashlib.blake2b(stem_key, digest_size=8).digest(), "little")
                ep_seed = (int(self._deck_seed) ^ h64 ^ (ep * 0x9E3779B97F4A7C15)) & ((1 << 64) - 1)
                perm = np.random.default_rng(ep_seed).permutation(n_docs)
                mine = perm[self.rank :: self.world_size]
                if len(mine) == 0:
                    mine = np.array([int(perm[(self.rank + ep) % n_docs])], dtype=np.int64)
                dk = mine.tolist()
            else:
                dk = self._rng.permutation(n_docs).tolist()
            sh["_deck"] = dk
            sh["_epoch"] = ep + 1
        d_idx = dk.pop()
        return sh, int(sh["offs"][d_idx]), int(sh["offs"][d_idx + 1])

    def sample_bin_arrays(
        self,
        T: int,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        argdense_k: Optional[int] = None,
        intra_doc_argdense: Optional[bool] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble one packed length-`T` `(ids, cats, elig)` bin.

        When `intra_doc_argdense=True` (default, Phase-3 Round-6/7 verified `W3`): draws each session
        unbiased from a per-shard without-replacement deck first (zero cross-doc/cross-repo bias),
        then selects the densest of `K` random phase windows inside long (`>= T + 2048`) sessions in
        O(1) via `arg_cs`. When `False`, uses legacy cross-doc `best-of-K` + disjoint `>T` tiling.
        """
        with self._lock:
            if not self._by_sub:
                return None
            eff_k = max(1, int(self.argdense_k if argdense_k is None else argdense_k))
            use_intra = self.intra_doc_argdense if intra_doc_argdense is None else bool(intra_doc_argdense)
            subs = list(self._by_sub.keys())
            if len(subs) == 1:
                sub = subs[0]
            else:
                ws = np.array([self.subset_weights.get(s, 1.0) for s in subs], dtype=np.float64)
                ws /= ws.sum()
                sub = subs[int(self._rng.choice(len(subs), p=ws))]
            shards = self._by_sub[sub]
            pend = self._pending_segs.setdefault(sub, deque())

            ids = np.full(T, self.bos_id, dtype=np.int64)
            cats = np.zeros(T, dtype=np.uint8)
            elig = np.zeros(T, dtype=bool)
            warm = min(max(0, self.ctx_warmup), T // 8)
            stride = max(1, T - warm)
            pos = 0
            off = self.extra_cat_offset
            clut = self.canon_lut

            if use_intra:
                n_tries = 0
                while pos < T and n_tries < 64:
                    n_tries += 1
                    rem = T - pos
                    sh, a, b = self._pop_shard_doc(shards)
                    dlen = b - a
                    if dlen < 32:
                        continue
                    if dlen <= rem:
                        pos = self._copy_seg_into(
                            ids, cats, elig, pos, sh, a, b, 0, orphan_damp, orphan_prefix, off, clut
                        )
                    elif pos == 0:
                        if self.win_sample_mode == "prop_exact" and dlen >= T + 2048:
                            lo = self._sample_prop_lo(sh, a, dlen, T, self.prop_exact_alpha)
                        elif eff_k > 1 and dlen >= T + 2048:
                            best_lo = a
                            best_dens = -1.0
                            slack = dlen - T + 1
                            for _ in range(eff_k):
                                lo_c = a + int(self._rng.integers(0, slack))
                                dens = self._seg_arg_density(sh, lo_c, lo_c + T)
                                if dens > best_dens:
                                    best_dens = dens
                                    best_lo = lo_c
                            lo = best_lo
                        else:
                            lo = a + int(self._rng.integers(0, dlen - T + 1))
                        pos = self._copy_seg_into(
                            ids,
                            cats,
                            elig,
                            0,
                            sh,
                            lo,
                            lo + T,
                            0,
                            orphan_damp,
                            orphan_prefix,
                            off,
                            clut,
                            is_mid_doc=(lo > a),
                        )
                        break
                    else:
                        if rem >= 1024:
                            pos = self._copy_seg_into(
                                ids, cats, elig, pos, sh, a, a + rem, 0, orphan_damp, orphan_prefix, off, clut
                            )
                        break
                _pad_tail_2048(ids, pos, T, self.eos_id)
                self.bins_sampled += 1
                self.bins_by_sub[sub] = self.bins_by_sub.get(sub, 0) + 1
                return ids, cats, elig

            if pend:
                sh0, a0, b0, sf0 = pend[0]
                if (b0 - a0) <= T:
                    pend.popleft()
                    pos = self._copy_seg_into(
                        ids, cats, elig, pos, sh0, a0, b0, sf0, orphan_damp, orphan_prefix, off, clut
                    )

            n_tries = 0
            while pos < T and n_tries < 64:
                n_tries += 1
                if pend:
                    sh_p, a_p, b_p, sf_p = pend[0]
                    if (b_p - a_p) <= (T - pos):
                        pend.popleft()
                        pos = self._copy_seg_into(
                            ids, cats, elig, pos, sh_p, a_p, b_p, sf_p, orphan_damp, orphan_prefix, off, clut
                        )
                        continue
                rem = T - pos
                if eff_k > 1:
                    best_cand = None
                    best_dens = -1.0
                    for _ in range(eff_k):
                        sh_c = shards[int(self._rng.integers(0, len(shards)))]
                        d_c = int(self._rng.integers(0, sh_c["n_docs"]))
                        a_c = int(sh_c["offs"][d_c])
                        b_c = int(sh_c["offs"][d_c + 1])
                        if (b_c - a_c) < 32:
                            continue
                        dens = self._seg_arg_density(sh_c, a_c, min(b_c, a_c + rem))
                        if dens > best_dens:
                            best_dens = dens
                            best_cand = (sh_c, a_c, b_c)
                    if best_cand is None:
                        continue
                    sh, a, b = best_cand
                else:
                    sh = shards[int(self._rng.integers(0, len(shards)))]
                    d_idx = int(self._rng.integers(0, sh["n_docs"]))
                    a = int(sh["offs"][d_idx])
                    b = int(sh["offs"][d_idx + 1])
                dlen = b - a
                if dlen < 32:
                    continue
                if dlen <= rem:
                    pos = self._copy_seg_into(
                        ids, cats, elig, pos, sh, a, b, 0, orphan_damp, orphan_prefix, off, clut
                    )
                elif pos == 0:
                    m_win = (dlen - T + stride - 1) // stride
                    slack = T + m_win * stride - dlen
                    phase = int(self._rng.integers(0, slack + 1)) if slack > 0 else 0
                    hi0 = T - phase
                    pos = self._copy_seg_into(
                        ids, cats, elig, 0, sh, a, a + hi0, 0, orphan_damp, orphan_prefix, off, clut
                    )
                    if len(pend) < 256:
                        prev = hi0
                        while prev < dlen:
                            hi_k = min(dlen, prev + stride)
                            lo_k = max(0, prev - warm)
                            pend.append((sh, a + lo_k, a + hi_k, prev - lo_k))
                            prev = hi_k
                    if pos >= T:
                        break
                else:
                    if rem >= 1024:
                        pos = self._copy_seg_into(
                            ids, cats, elig, pos, sh, a, a + rem, 0, orphan_damp, orphan_prefix, off, clut
                        )
                        if len(pend) < 256 and rem < dlen:
                            prev = rem
                            while prev < dlen:
                                hi_k = min(dlen, prev + stride)
                                lo_k = max(0, prev - warm)
                                pend.append((sh, a + lo_k, a + hi_k, prev - lo_k))
                                prev = hi_k
                    break

            _pad_tail_2048(ids, pos, T, self.eos_id)
            self.bins_sampled += 1
            self.bins_by_sub[sub] = self.bins_by_sub.get(sub, 0) + 1
            return ids, cats, elig


def extra_mix_prob_at(
    t_frac: float,
    base_prob: float,
    anneal_start: float,
    anneal_end: float,
    n_shards: int,
    min_shards_full: int = 4,
) -> float:
    """Cosine WSD cooldown of `p_extra -> 0.00` over `[anneal_start, anneal_end]`, scaled by mounted shards."""
    if base_prob <= 0.0 or n_shards <= 0:
        return 0.0
    if t_frac >= anneal_end:
        return 0.0
    ramp = min(1.0, float(n_shards) / float(max(1, min_shards_full)))
    p = float(base_prob) * ramp
    if t_frac <= anneal_start:
        return p
    span = max(1e-6, float(anneal_end) - float(anneal_start))
    u = min(1.0, max(0.0, (float(t_frac) - float(anneal_start)) / span))
    return p * 0.5 * (1.0 + math.cos(math.pi * u))


# --------------------------------------------------------------------- primary R1Safe-Quality worker (CPU-only)
def compute_r1safe_probs(
    lengths: np.ndarray,
    res_arr: np.ndarray,
    repo_ids: np.ndarray,
    is_prim: np.ndarray,
    tier_a_frac: float = 0.75,
    repo_alpha: float = 0.50,
    r1_res0_rel: float = 0.65,
    r2_res0_rel: float = 0.16,
    dup_rel: float = 0.22,
    len_exp: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Compute exact zero-`/mean_q` R1Safe-Quality session sampling distributions `(p_body, p_cool)`.

    - Tier-R1 (repos with 0 resolved sessions): keep at `r1_res0_rel` (0.65) to preserve repo diversity.
    - Tier-R2 (repos with >=1 resolved session): `res=1` -> 1.0, `res=0` -> `r2_res0_rel` (0.16).
    - Duplicate `instance_id`: multiplied by `dup_rel` (0.22).
    - Repo balancing: `repo_w[r] = repo_toks[r] ** (-repo_alpha)` WITHOUT dividing by per-repo `mean_q`
      (fixes the `/mean_q` sampler inversion bug that inflated Tier-R1 `res=0` above `res=1`).
    - `p_body`: bisected inclusion probabilities `p_inc` (`sum(p_inc * L) / sum(L) == tier_a_frac`),
      combined with gentle length tempering `L ** len_exp` (1-win-per-session bias against giant failed loops).
    - `p_cool`: clean `resolved=1` repo-balanced cooldown distribution (matches Eval's `resolved=1` target).
    """
    N = len(lengths)
    L = np.maximum(1.0, lengths.astype(np.float64))
    res = (res_arr > 0)
    prim = (is_prim > 0)
    rids = repo_ids.astype(np.int64)
    n_repos = int(rids.max()) + 1 if N > 0 else 1

    repo_toks = np.bincount(rids, weights=L, minlength=n_repos).astype(np.float64)
    repo_toks = np.maximum(repo_toks, 1.0)
    repo_w = np.power(repo_toks, -float(repo_alpha))
    repo_w /= max(1e-12, float(np.median(repo_w[repo_toks > 1.0])) if np.any(repo_toks > 1.0) else 1.0)

    repo_has_res1 = np.bincount(rids, weights=res.astype(np.float64), minlength=n_repos) > 0.0
    is_r1_res0 = (~res) & (~repo_has_res1[rids])
    is_r2_res0 = (~res) & repo_has_res1[rids]

    q_raw = np.ones(N, dtype=np.float64)
    q_raw[is_r1_res0] *= max(float(r2_res0_rel), float(r1_res0_rel))
    q_raw[is_r2_res0] *= float(r2_res0_rel)
    q_raw[~prim] *= float(dup_rel)

    # Zero `/mean_q` inversion: direct `repo_w[r] * q_raw`
    score = repo_w[rids] * q_raw
    tot_L = float(L.sum())
    target_L = float(tier_a_frac) * tot_L
    lo, hi = 0.0, 1.0
    while float((np.minimum(1.0, hi * score) * L).sum()) < target_L and hi < 1e12:
        hi *= 2.0
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if float((np.minimum(1.0, mid * score) * L).sum()) < target_L:
            lo = mid
        else:
            hi = mid
    p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score)

    # Session draw weights for 1-win-per-session sampling (`len_exp=0.25` prevents 200K loops dominating)
    w_body = p_inc * np.power(L, float(len_exp))
    s_body = float(w_body.sum())
    p_body = (w_body / s_body) if s_body > 0.0 else np.full(N, 1.0 / max(1, N), dtype=np.float64)

    # Clean `res=1` repo-balanced cooldown distribution (fallback to p_body if no res=1 present)
    q_cool = np.where(res, 1.0, 0.0) * np.where(prim, 1.0, float(dup_rel))
    w_cool = repo_w[rids] * q_cool * np.power(L, float(len_exp))
    s_cool = float(w_cool.sum())
    p_cool = (w_cool / s_cool) if s_cool > 0.0 else p_body.copy()

    stats = {
        "n_sessions": int(N),
        "n_res1": int(res.sum()),
        "n_r1_res0": int(is_r1_res0.sum()),
        "n_r2_res0": int(is_r2_res0.sum()),
        "n_repos": int(n_repos),
        "mean_p_res1": float(p_inc[res].mean()) if np.any(res) else 0.0,
        "mean_p_r1_res0": float(p_inc[is_r1_res0].mean()) if np.any(is_r1_res0) else 0.0,
        "mean_p_r2_res0": float(p_inc[is_r2_res0].mean()) if np.any(is_r2_res0) else 0.0,
        "kept_res1_tok_share": float((p_inc[res] * L[res]).sum() / max(1.0, (p_inc * L).sum())),
    }
    return p_body.astype(np.float64), p_cool.astype(np.float64), stats


def _primary_meta_worker_main(cfg: dict) -> None:
    """Zero-torch background worker scanning `/data/train/sessions.jsonl.gz` to build `primary_meta.npz`."""
    try:
        os.nice(12)
    except Exception:
        pass
    sessions_gz = str(cfg["sessions_gz"])
    offsets_npy = str(cfg["offsets_npy"])
    out_npz = str(cfg["out_npz"])
    stop_flag = str(cfg.get("stop_flag", ""))
    parent_pid = int(cfg.get("parent_pid", 0))
    if not (os.path.isfile(sessions_gz) and os.path.isfile(offsets_npy)):
        return
    offs = np.load(offsets_npy)
    if offs.ndim != 2 or offs.shape[1] != 2 or len(offs) == 0:
        return
    n_exp = int(offs.shape[0])
    lengths = np.maximum(1, (offs[:, 1] - offs[:, 0]).astype(np.int64))

    res_arr = np.zeros(n_exp, dtype=np.uint8)
    repo_ids = np.zeros(n_exp, dtype=np.int32)
    iid_ids = np.full(n_exp, -1, dtype=np.int32)
    repo_map: Dict[bytes, int] = {}
    iid_map: Dict[bytes, int] = {}

    re_res = re.compile(rb'"resolved"\s*:\s*(1|0|true|false|null)\b')
    re_repo = re.compile(rb'"repo(?:_key)?"\s*:\s*"([^"]+)"')
    re_iid = re.compile(rb'"instance_id"\s*:\s*"([^"]+)"')

    cmd = ["pigz", "-dc", sessions_gz] if shutil.which("pigz") else ["gzip", "-dc", sessions_gz]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 22)
    n_seen = 0
    try:
        assert proc.stdout is not None
        for i, ln in enumerate(proc.stdout):
            if (i & 1023) == 0:
                if stop_flag and os.path.exists(stop_flag):
                    proc.terminate()
                    return
                if parent_pid > 0:
                    try:
                        os.kill(parent_pid, 0)
                    except OSError:
                        proc.terminate()
                        return
            if i >= n_exp:
                n_seen = i + 1
                break
            p_txt = ln.find(b'"text"')
            head = ln[: min(p_txt if p_txt >= 0 else 1024, 1024)]
            tail = ln[-1024:]
            mr = re_res.search(head) or re_res.search(tail)
            if mr and mr.group(1) in (b"1", b"true"):
                res_arr[i] = 1
            mp_r = re_repo.search(head) or re_repo.search(tail)
            rk = mp_r.group(1).lower() if mp_r else b"__unknown__"
            rid = repo_map.get(rk)
            if rid is None:
                rid = len(repo_map)
                repo_map[rk] = rid
            repo_ids[i] = rid
            mi = re_iid.search(head) or re_iid.search(tail)
            if mi:
                ik = mi.group(1)
                iid = iid_map.get(ik)
                if iid is None:
                    iid = len(iid_map)
                    iid_map[ik] = iid
                iid_ids[i] = iid
            n_seen = i + 1
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    if n_seen != n_exp:
        return
    # Prefer the first resolved=1 session as the primary copy for any duplicate instance_id
    is_prim = np.ones(n_exp, dtype=np.uint8)
    best_for_iid: Dict[int, int] = {}
    for i in range(n_exp):
        iid = int(iid_ids[i])
        if iid < 0:
            continue
        prev = best_for_iid.get(iid)
        if prev is None:
            best_for_iid[iid] = i
        elif res_arr[i] == 1 and res_arr[prev] == 0:
            is_prim[prev] = 0
            best_for_iid[iid] = i
        else:
            is_prim[i] = 0
    p_body, p_cool, stats = compute_r1safe_probs(
        lengths=lengths,
        res_arr=res_arr,
        repo_ids=repo_ids,
        is_prim=is_prim,
        tier_a_frac=float(cfg.get("tier_a_frac", 0.75)),
        repo_alpha=float(cfg.get("repo_alpha", 0.50)),
        r1_res0_rel=float(cfg.get("r1_res0_rel", 0.65)),
        r2_res0_rel=float(cfg.get("r2_res0_rel", 0.16)),
        dup_rel=float(cfg.get("dup_rel", 0.22)),
        len_exp=float(cfg.get("len_exp", 0.25)),
    )
    tmp_npz = out_npz + ".tmp.npz"
    np.savez(
        tmp_npz,
        p_body=p_body,
        p_cool=p_cool,
        res_arr=res_arr,
        stats_json=np.frombuffer(json.dumps(stats).encode("utf-8"), dtype=np.uint8),
    )
    os.replace(tmp_npz, out_npz)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        try:
            with open(sys.argv[2], "r", encoding="utf-8") as _f:
                _cfg = json.load(_f)
            _extra_worker_main(_cfg)
        except Exception:
            traceback.print_exc()
    elif len(sys.argv) == 3 and sys.argv[1] == "--primary-meta-worker":
        try:
            with open(sys.argv[2], "r", encoding="utf-8") as _f:
                _cfg = json.load(_f)
            _primary_meta_worker_main(_cfg)
        except Exception:
            traceback.print_exc()
