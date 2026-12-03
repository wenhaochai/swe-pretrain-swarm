"""Zero-Hardcoding Universal Schema Transducer (`UST`) + Streaming Extra-Corpus Engine (`README.md §1.2`).

Designed for Group B (`sr-22`) across BOTH the 24L Hybrid GAU trunk AND the `Inkling 2 Mini`
(`loop_num_passes=1` / `/opt/start/inkling_ref/`) trunk:

1. **Runtime Primary-Corpus Structural & Causal-Prefix Profiling (`profile_primary_corpus`)**:
   - Inspects only `train_dir/tokens.bin` + `offsets.npy` (`<0.15s`, zero hardcoded tool names, parameter
     names, subcommand strings, view headers, or subset directory names).
   - Automatically discovers from `/data/train`:
     * Modal system prompt body (`sys_prompt`) for 1-token `system_bodies` macro alignment,
     * Primary shell execution tool + command key + 8,192-bin command byte 3-gram distribution,
     * Primary terminal empty-arg completion tool,
     * Primary multi-subcommand file editor tool + command/path keys + `view` (range key, `cat -n`
       response header template, and tab gutter width), `edit` (`old` vs `new` string keys disambiguated
       purely by causal prefix presence `val in text[:call_pos]`), and `create` (`content` key),
     * Modal working-root path convention (`/<root>/<owner__repo__ver>`) and assistant 3-gram distribution.

2. **All-Rank Parallel `zlib` Subset Probing + Universal Schema Transduction (`discover_extra_subsets_ddp`)**:
   - Shards `train_dir/extra/*` discovery across all DDP ranks (`<1.1s` wall across 8 ranks, wrapped in
     N7-safe `try/except` before `dist.all_gather_object`).
   - Infers per-subset tool transduction rules (`native`, `term`, `exec`, `view`, `edit`, `create`) and
     `<tool_response>` line-number gutter style (`arrow`, `pipe`, `colon`, `tab`, `native_catn`) with
     zero hardcoded names.
   - Unlocks all compatible `<think>` SWE subsets across thousands of unique repositories, while
     automatically rejecting incompatible or zero-`<think>` subsets.

3. **Exact Unmapped/Empty `<tool_call>` Token Masking + Trunk-Agnostic Loader Adapters**:
   - Masks any residual unmapped auxiliary `<tool_call>` or empty-arg span at exact UTF-8 token
     boundaries (`elig = False`) while preserving `<tool_response>` observations in the causal context.
   - Supports both `CopyTikTok` (`uint16`, `pb_lens`) and `MarinTok` (`uint32`, `offsets`), and exposes
     both `ExtraStreamEngine.pop_bin(T)` (for `MHGAU` `StageLoader`) and `InklingExtraLoader` (drop-in
     replacement for `Inkling 2 Mini` / `/opt/start/inkling_ref/` `Loader`).
"""

from __future__ import annotations

import collections
import dataclasses
import json
import math
import os
import queue
import re
import threading
import time
import traceback
import zlib
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist


SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
USER_HDR = "<|start_header_id|>user<|end_header_id|>\n"
ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
EOT_STR = "<|eot_id|>"

def _iter_tool_calls(txt: str, start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, int, str]]:
    """Linear-time `O(N)` `<tool_call>{...}</tool_call>` scanner (`0` regex backtracking on source files)."""
    lim = len(txt) if end is None else min(len(txt), end)
    pos = start
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    open_len = len(open_tag)
    close_len = len(close_tag)
    while pos < lim:
        s = txt.find(open_tag, pos, lim)
        if s < 0:
            return
        j_s = s + open_len
        while j_s < lim and txt[j_s] in " \t\r\n":
            j_s += 1
        if j_s >= lim or txt[j_s] != "{":
            pos = s + open_len
            continue
        e = txt.find(close_tag, j_s + 2, min(lim, j_s + 131072))
        if e < 0:
            pos = s + open_len
            continue
        j_e = e
        while j_e > j_s and txt[j_e - 1] in " \t\r\n":
            j_e -= 1
        if txt[j_e - 1] != "}":
            pos = s + open_len
            continue
        yield s, e + close_len, txt[j_s:j_e]
        pos = e + close_len
_EMPTY_ARGS_RE = re.compile(rb'"arguments"\s*:\s*\{\s*\}')
_WS_VER_RE = re.compile(
    r"(/(?!(?:tmp|var|usr|bin|etc|opt|lib|lib64|dev|proc|sys|run|sbin|home|root)(?=/))[a-z][a-z0-9_-]{2,23}/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+(__[0-9]+\.[0-9]+))(?=/|\s|\"|'|$)"
)
_ABS_ROOT_RE = re.compile(
    r'(?:^|["\s=])(/(?!(?:tmp|var|usr|bin|etc|opt|lib|lib64|dev|proc|sys|run|sbin|home|root)(?=/|["\s]|$))[a-z][a-z0-9_-]{2,23})(?=/|["\s]|$)'
)
_SENTINEL_RE = re.compile(r"</?\|[A-Za-z0-9_:-]+\|>")
_XML_WRAP_OPEN_RE = re.compile(r"^<[A-Za-z0-9_:-]+>(?:.*</[A-Za-z0-9_:-]+>)?$")
_XML_WRAP_CLOSE_RE = re.compile(r"^</[A-Za-z0-9_:-]+>$")
_PREAMBLE_UPPER_RE = re.compile(r"^[A-Z][A-Z0-9_ ]{2,23}:\s*$")
_TR_UPPER_PREAMBLE_RE = re.compile(r"<tool_response>[ \t]*\r?\n?[A-Z][A-Z0-9_ ]{2,23}:[ \t]*\r?\n")


def _iter_turn_batches(
    txt: str, start: int = 0, end: Optional[int] = None
) -> Iterator[Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, int, int]]]]:
    """Yield `(tc_list, tr_list)` per assistant tool turn in linear `O(N)` time.

    Handles both single-call turns (`K = 1`) and parallel-call turns (`K >= 2`), pairing
    `tc_list[j]` (`(tc_s, tc_e, tc_json)`) 1-to-1 in FIFO order with `tr_list[j]`
    (`(tr_tag_s, tr_body_s, tr_body_e, tr_tag_e)`).
    """
    lim = len(txt) if end is None else min(len(txt), end)
    all_tcs = list(_iter_tool_calls(txt, start, lim))
    n = len(all_tcs)
    i = 0
    tr_open = "<tool_response>"
    tr_close = "</tool_response>"
    tr_open_len = len(tr_open)
    tr_close_len = len(tr_close)
    while i < n:
        batch_tcs = [all_tcs[i]]
        j = i + 1
        while j < n:
            gap_s = all_tcs[j - 1][1]
            gap_e = all_tcs[j][0]
            if (
                gap_e - gap_s < 64
                and txt.find(tr_open, gap_s, gap_e) < 0
                and txt.find(ASST_HDR, gap_s, gap_e) < 0
            ):
                batch_tcs.append(all_tcs[j])
                j += 1
            else:
                break
        search_s = batch_tcs[-1][1]
        next_tc_s = all_tcs[j][0] if j < n else lim
        next_asst_s = txt.find(ASST_HDR, search_s, next_tc_s)
        search_lim = next_asst_s if next_asst_s >= 0 else next_tc_s
        batch_trs: List[Tuple[int, int, int, int]] = []
        p = search_s
        while len(batch_trs) < len(batch_tcs) and p < search_lim:
            ts = txt.find(tr_open, p, search_lim)
            if ts < 0:
                break
            cs = ts + tr_open_len
            body_s = cs + (1 if (cs < lim and txt[cs] == "\n") else 0)
            te = txt.find(tr_close, body_s, next_tc_s)
            if te < 0:
                break
            batch_trs.append((ts, body_s, te, te + tr_close_len))
            p = te + tr_close_len
        yield batch_tcs, batch_trs
        i = j

# View `<tool_response>` header & numbered-line detectors (structural, zero tool-name assumptions)
_CAT_N_HDR_PREFIX_RE = re.compile(r"^([^\n]*?)(/[A-Za-z0-9_./-]+)(:?\s*)\n")
_ARROW_LINE_RE = re.compile(r"^[ \t]*(\d+)->(.*)$")
_PIPE_LINE_RE = re.compile(r"^[ \t]*0*(\d+)\|\s?(.*)$")
_COLON_LINE_RE = re.compile(r"^(\d+):\s?(.*)$")
_TAB_LINE_RE = re.compile(r"^[ \t]*(\d+)\t(.*)$")
_ANY_NUM_LINE_RE = re.compile(r"^[ \t]*0*(\d+)(?:->|\|\s?|\t|:\s)(.*)$")

# Fast byte-level pre-filters on raw JSONL lines before `json.loads`
_RES1_PATTERNS = (b'"resolved":1', b'"resolved": 1', b'"resolved":true', b'"resolved": true')
_REPO_KEY_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]{1,160})"')
_REPO_BYTES_RE = re.compile(rb'"repo"\s*:\s*"([^"]{1,160})"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"]{1,48})"')

_DSIR_BINS = 8192
_GZIP_MAGIC_RE = re.compile(rb"\x1f\x8b\x08[\x00-\x1f]")


def canon_repo_key(s: str) -> str:
    """Canonicalize `owner/repo`, `owner__repo`, `owner_repo`, or `/<root>/owner__repo__1.0` -> `owner_repo`."""
    if not s:
        return ""
    x = s.strip().strip("/").lower()
    if "/" in x:
        p0, p_rest = x.split("/", 1)
        if "__" in p_rest and "__" not in p0:
            x = p_rest
    x = re.sub(r"__[0-9]+(?:\.[0-9]+)*$", "", x)
    x = x.replace("/", "_")
    x = re.sub(r"_+", "_", x)
    return x


def _make_ver_slug(repo_or_key: str, ver_suffix: str) -> str:
    if not repo_or_key:
        return ""
    x = repo_or_key.strip().strip("/").replace("/", "__")
    if re.search(r"__[0-9]+\.[0-9]+$", x):
        return x
    if "__" not in x:
        if "_" in x:
            x = x.replace("_", "__", 1)
        else:
            return ""
    return x + (ver_suffix if ver_suffix else "")


def compute_user_prompt_fp(text: str) -> int:
    """64-bit fingerprint of normalized first user message for exact holdout decontamination."""
    u0 = text.find(USER_HDR)
    if u0 < 0:
        return 0
    s = u0 + len(USER_HDR)
    e = text.find(EOT_STR, s, s + 16384)
    body = text[s : (e if e > s else s + 2048)].strip()
    if not body:
        return 0
    norm = re.sub(r"/[A-Za-z0-9_./-]+", "<P>", body[:1024])
    norm = " ".join(norm.lower().split())[:512]
    b = norm.encode("utf-8", errors="ignore")
    h1 = zlib.crc32(b) & 0xFFFFFFFF
    h2 = zlib.crc32(b[::-1] + b"#p") & 0xFFFFFFFF
    fp = (h1 << 32) | h2
    return fp if fp != 0 else 1


def _hash_3grams(raw: bytes) -> Optional[np.ndarray]:
    n = len(raw)
    if n < 3:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.uint32)
    return ((arr[:-2] * 73856093) ^ (arr[1:-1] * 19349663) ^ (arr[2:] * 83492791)) & (_DSIR_BINS - 1)


def _accum_3gram_bytes(raw: bytes, counts: np.ndarray) -> None:
    h = _hash_3grams(raw)
    if h is not None:
        counts += np.bincount(h, minlength=_DSIR_BINS)


def _score_3gram_ll(s: str, log_p: np.ndarray) -> float:
    h = _hash_3grams(s.encode("utf-8", "ignore")[:512])
    if h is None or len(h) == 0:
        return -99.0
    return float(log_p[h].mean())


def _accum_dsir_3grams(text: str, counts: np.ndarray, max_Assistant_turns: int = 8) -> None:
    """Accumulate hashed byte 3-grams over assistant turns (`<think>` + `<tool_call>`) for DSIR."""
    pos = 0
    turns = 0
    step = len(ASST_HDR)
    while turns < max_Assistant_turns:
        idx = text.find(ASST_HDR, pos)
        if idx < 0:
            break
        s = idx + step
        e = text.find(EOT_STR, s, s + 8192)
        if e < 0:
            e = min(len(text), s + 2048)
        seg = text[s:e].encode("utf-8", errors="ignore")[:2048]
        _accum_3gram_bytes(seg, counts)
        pos = e + len(EOT_STR)
        turns += 1


def _looks_like_concrete_file_path(s: str) -> bool:
    """Structural check for a concrete Unix file/dir path (rejecting globs, URLs, and whitespace prose)."""
    if not isinstance(s, str):
        return False
    s = s.strip()
    if len(s) < 2 or len(s) > 320 or "\n" in s or " " in s or "*" in s or "?" in s or "://" in s:
        return False
    if s.startswith("/") or s.startswith("./") or s.startswith("../"):
        return True
    if "/" in s:
        return True
    base = s.rsplit("/", 1)[-1]
    if "." in base:
        ext = base.rsplit(".", 1)[-1]
        if 1 <= len(ext) <= 8 and ext.isalnum() and any(c.isalpha() for c in ext):
            return True
    return False


def _detect_view_style_and_span(tr_body: str) -> Tuple[str, int, int, int]:
    """Inspect a `<tool_response>` body for numbered file lines.

    Returns `(style, n_matched_lines, first_line_no, last_line_no)` where `style` is one of
    `("native_catn", "arrow", "pipe", "colon", "tab", "")`.
    """
    lines = tr_body.splitlines()
    if not lines:
        return "", 0, 0, 0
    start_idx = 0
    has_catn_hdr = False
    if len(lines) >= 2 and _CAT_N_HDR_PREFIX_RE.match(lines[0] + "\n"):
        if _TAB_LINE_RE.match(lines[1]):
            has_catn_hdr = True
            start_idx = 1
    else:
        # Skip up to 6 leading XML wrapper or prose header lines (`<path>...</path>`, `<type>file</type>`, `<content>`, `OBSERVATION:`)
        while start_idx < min(len(lines), 6):
            ls = lines[start_idx].strip()
            if (
                not ls
                or _XML_WRAP_OPEN_RE.match(ls)
                or _PREAMBLE_UPPER_RE.match(ls)
                or ls.startswith("Here's ")
            ):
                start_idx += 1
            else:
                break

    sample = [
        ln
        for ln in lines[start_idx : start_idx + 40]
        if ln.strip()
        and not _XML_WRAP_CLOSE_RE.match(ln.strip())
        and not ln.strip().startswith("(End of file")
    ]
    if not sample:
        return "", 0, 0, 0

    best_style = ""
    best_cnt = 0
    for st_name, rx in (
        ("tab", _TAB_LINE_RE),
        ("arrow", _ARROW_LINE_RE),
        ("pipe", _PIPE_LINE_RE),
        ("colon", _COLON_LINE_RE),
    ):
        cnt = sum(1 for ln in sample if rx.match(ln))
        if cnt > best_cnt:
            best_cnt = cnt
            best_style = st_name

    if best_cnt < max(1, int(0.5 * len(sample))):
        return "", 0, 0, 0

    if has_catn_hdr and best_style == "tab":
        best_style = "native_catn"

    rx_map = {
        "native_catn": _TAB_LINE_RE,
        "tab": _TAB_LINE_RE,
        "arrow": _ARROW_LINE_RE,
        "pipe": _PIPE_LINE_RE,
        "colon": _COLON_LINE_RE,
    }
    rx_use = rx_map[best_style]
    first_no = 0
    last_no = 0
    for ln in lines[start_idx : start_idx + 16]:
        m = rx_use.match(ln)
        if m:
            first_no = int(m.group(1))
            break
    for ln in reversed(lines[start_idx:][-24:]):
        m = rx_use.match(ln)
        if m:
            last_no = int(m.group(1))
            break
    return best_style, best_cnt, first_no, last_no


@dataclasses.dataclass
class PrimaryCorpusProfile:
    sys_prompt: str
    has_think: bool
    think_rate: float
    tool_names: Set[str]
    tgt_exec_tool: str
    tgt_exec_key: str
    exec_log_p: np.ndarray
    tgt_term_tool: str
    tgt_editor_tool: str
    tgt_cmd_key: str
    tgt_path_key: str
    tgt_view_cmd: str
    tgt_range_key: str
    tgt_edit_cmd: str
    tgt_old_key: str
    tgt_new_key: str
    tgt_create_cmd: str
    tgt_content_key: str
    tgt_view_hdr_tpl: str
    tgt_gutter_width: int
    empty_args_rate: float
    tr_json_rate: float
    ws_root: str
    ws_ver_suffix: str
    uses_ws_ver: bool
    sentinels: Set[str]
    dsir_log_p: np.ndarray
    tr_upper_preamble_rate: float = 0.0
    tr_trunc_line: str = "[...]"
    modal_lang: bytes = b""
    target_nonmodal_share: float = 0.0


@dataclasses.dataclass
class ExtraSubsetSpec:
    name: str
    gz_path: str
    gz_bytes: int
    member_offsets: List[int]
    family: str
    think_rate: float
    native_tool_share: float
    mapped_tool_share: float
    ust_rules: Dict[str, tuple]
    view_style: str
    tr_is_json: bool
    uses_ws_ver: bool
    foreign_abs_root: str
    mask_unmapped_tc: bool
    mask_empty_args: bool
    require_res1: bool
    dsir_kl: float
    lang_ent: float
    dominant_lang: bytes
    sampling_weight: float
    tr_main_key: str = ""
    nonmodal_share: float = 0.0


_TR_TRUNC_LINE_RE = re.compile(r"(?:^|\n)(\[\.\.\.[^\n]{3,120}\.\.\.\])(?=\n|$)")


def _is_wrapped_tr_json_dict(d: object) -> Tuple[bool, str]:
    """Structural check for a JSON-wrapped `<tool_response>` envelope dict (zero hardcoded key names).

    Returns `(is_envelope, single_str_key)` where `single_str_key` is set iff `d` has exactly 1 string field.
    """
    if not isinstance(d, dict) or not (1 <= len(d) <= 6):
        return False, ""
    str_keys: List[str] = []
    has_scalar_meta = False
    for k, v in d.items():
        if not isinstance(k, str):
            return False, ""
        if isinstance(v, str):
            str_keys.append(k)
        elif v is None or isinstance(v, (int, float, bool)):
            has_scalar_meta = True
        elif isinstance(v, dict) and len(d) <= 3:
            has_scalar_meta = True
        else:
            return False, ""
    if not str_keys:
        return False, ""
    if len(d) == 1 or has_scalar_meta:
        return True, (str_keys[0] if len(str_keys) == 1 else "")
    return False, ""


def _unwrap_json_tr_body(b_str: str, main_key: str, trunc_line: str) -> Optional[str]:
    """Unwrap a single-field or head/tail-elided JSON `<tool_response>` envelope into plain terminal text."""
    if not (b_str.startswith("{") and b_str.endswith("}")):
        return None
    try:
        j_tr = json.loads(b_str)
    except Exception:
        return None
    if not isinstance(j_tr, dict):
        return None
    if main_key and isinstance(j_tr.get(main_key), str):
        out = j_tr[main_key]
        return out if out.endswith("\n") else (out + "\n")
    if main_key:
        pref = main_key + "_"
        parts = [v for k, v in j_tr.items() if isinstance(k, str) and k.startswith(pref) and isinstance(v, str)]
        if len(parts) == 2:
            h_s, t_s = parts[0], parts[1]
            sep_l = "" if (not h_s or h_s.endswith("\n")) else "\n"
            sep_r = "\n" if (not t_s or not t_s.startswith("\n")) else ""
            out = f"{h_s}{sep_l}{trunc_line}{sep_r}{t_s}"
            return out if out.endswith("\n") else (out + "\n")
    ok, sk = _is_wrapped_tr_json_dict(j_tr)
    if ok and sk and isinstance(j_tr.get(sk), str):
        out = j_tr[sk]
        return out if out.endswith("\n") else (out + "\n")
    return None


def _tok_bos_eos(tok) -> Tuple[int, int]:
    bos = int(getattr(tok, "bos_id", 128000))
    eos = int(getattr(tok, "eos_id", 128001))
    return bos, eos


def _tok_decode(tok, ids_slice) -> str:
    if hasattr(ids_slice, "tolist"):
        ids_list = ids_slice.tolist()
    else:
        ids_list = list(ids_slice)
    return tok.decode(ids_list)


def profile_primary_corpus(
    toks: np.ndarray,
    offs: np.ndarray,
    ctok,
    excl_set: Optional[Set[int]] = None,
    max_docs: int = 96,
    seed: int = 0,
) -> PrimaryCorpusProfile:
    """Profile `/data/train` tool/schema/response structure at runtime (`<0.3s`, zero hardcoded strings)."""
    n_total = len(offs)
    excl = excl_set or set()
    elig = [i for i in range(n_total) if i not in excl]
    if not elig:
        elig = list(range(n_total))
    rng = np.random.default_rng(seed + 31337)
    if len(elig) > max_docs:
        chosen = np.sort(rng.choice(elig, size=int(max_docs), replace=False))
    else:
        chosen = elig

    sys_counts = collections.Counter()
    tool_counts = collections.Counter()
    exec1_by_key: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    exec_cmd_samples: List[Tuple[str, str, str]] = []
    final_empty_counts = collections.Counter()
    root_counts = collections.Counter()
    ver_suf_counts = collections.Counter()
    trunc_line_counts = collections.Counter()
    sentinels: Set[str] = set()
    dsir_counts = np.zeros(_DSIR_BINS, dtype=np.int64)

    # Multi-arg tool schema accumulators: tool -> stats
    t_arg_keys: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    t_path_hits: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    t_val_sets: Dict[str, Dict[str, collections.Counter]] = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    # Records `(tool, targs, prefix_str, tr_body)` for multi-arg calls to infer subcommand roles
    multi_records: List[Tuple[str, dict, str, str]] = []

    n_docs = 0
    n_think = 0
    n_tc_tot = 0
    n_tc_empty = 0
    n_tr_tot = 0
    n_tr_json = 0
    n_tr_upper = 0
    n_ws_ver_docs = 0
    bos_id, eos_id = _tok_bos_eos(ctok)

    for idx in chosen:
        slo, shi = int(offs[int(idx), 0]), int(offs[int(idx), 1])
        if shi - slo <= 4:
            continue
        a_lo = slo + (1 if int(toks[slo]) == bos_id else 0)
        a_hi = shi - (1 if int(toks[shi - 1]) == eos_id else 0)
        if a_hi <= a_lo:
            continue
        # Contiguous prefix slice (up to 24,576 tokens) preserves exact causal prefix presence (`v in prefix`)
        head_hi = min(a_hi, a_lo + 24576)
        text = _tok_decode(ctok, toks[a_lo:head_hi])
        tail_text = _tok_decode(ctok, toks[max(head_hi, a_hi - 2048) : a_hi]) if a_hi > head_hi else ""
        if not text:
            continue
        n_docs += 1
        s0 = text.find(SYS_HDR)
        if s0 >= 0:
            bs = s0 + len(SYS_HDR)
            be = text.find(EOT_STR, bs, bs + 32768)
            if be > bs:
                sys_counts[text[bs:be]] += 1
        if "<think>" in text:
            n_think += 1
        _accum_dsir_3grams(text, dsir_counts)

        doc_has_ver = False
        for batch_tcs, batch_trs in _iter_turn_batches(text):
            for b_i, (tc_s, tc_e, raw_call) in enumerate(batch_tcs):
                try:
                    obj = json.loads(raw_call)
                except Exception:
                    continue
                tname = obj.get("name")
                targs = obj.get("arguments")
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except Exception:
                        targs = {}
                if not isinstance(tname, str) or not isinstance(targs, dict):
                    continue
                n_tc_tot += 1
                tool_counts[tname] += 1

                tr_body = ""
                if b_i < len(batch_trs):
                    _, tr_bs, tr_be, _ = batch_trs[b_i]
                    tr_body = text[tr_bs:tr_be]

                if len(targs) == 0:
                    n_tc_empty += 1
                elif len(targs) == 1:
                    k0, v0 = next(iter(targs.items()))
                    if isinstance(v0, str) and not _looks_like_concrete_file_path(v0):
                        exec1_by_key[tname][k0] += 1
                        if len(exec_cmd_samples) < 3000:
                            exec_cmd_samples.append((tname, k0, v0))

                if len(targs) >= 2:
                    for k, v in targs.items():
                        t_arg_keys[tname][k] += 1
                        if isinstance(v, str):
                            if _looks_like_concrete_file_path(v):
                                t_path_hits[tname][k] += 1
                            if len(v) <= 32 and "\n" not in v:
                                t_val_sets[tname][k][v] += 1
                    if len(multi_records) < 3000:
                        multi_records.append((tname, targs, text[:tc_s], tr_body))

                mw = _WS_VER_RE.search(raw_call)
                if mw:
                    doc_has_ver = True
                    ver_suf_counts[mw.group(2)] += 1
                mr = _ABS_ROOT_RE.search(raw_call)
                if mr:
                    root_counts[mr.group(1)] += 1

        # Check final `<tool_call>` of the trajectory for terminal empty-argument completion tool
        scan_tail = tail_text if tail_text else text
        last_tc_raw = None
        for _, _, m_raw in _iter_tool_calls(scan_tail):
            last_tc_raw = m_raw
        if last_tc_raw is not None:
            try:
                l_obj = json.loads(last_tc_raw)
                l_name = l_obj.get("name")
                l_args = l_obj.get("arguments")
                if isinstance(l_args, str):
                    l_args = json.loads(l_args)
                if isinstance(l_name, str) and isinstance(l_args, dict):
                    if tail_text:
                        n_tc_tot += 1
                        tool_counts[l_name] += 1
                    final_empty_counts[l_name] += 1
            except Exception:
                pass

        if doc_has_ver:
            n_ws_ver_docs += 1

        # Inspect `<tool_response>` JSON wrapping rate and truncation marker line
        tr_pos = 0
        while True:
            ts = text.find("<tool_response>", tr_pos)
            if ts < 0:
                break
            cs = ts + len("<tool_response>")
            ce = text.find("</tool_response>", cs, cs + 65536)
            if ce < 0:
                break
            body = text[cs:ce].strip()
            if body:
                if n_tr_tot < 1500:
                    n_tr_tot += 1
                    if body.startswith("{") and body.endswith("}") and len(body) <= 32768:
                        try:
                            ok_env, _ = _is_wrapped_tr_json_dict(json.loads(body))
                            if ok_env:
                                n_tr_json += 1
                        except Exception:
                            pass
                    first_nl = body.find("\n")
                    first_ln = body[:first_nl] if first_nl >= 0 else body
                    if _PREAMBLE_UPPER_RE.match(first_ln):
                        n_tr_upper += 1
                for m_tr in _TR_TRUNC_LINE_RE.finditer(body):
                    trunc_line_counts[m_tr.group(1)] += 1
            tr_pos = ce + 15

        for sm in _SENTINEL_RE.findall(text):
            sentinels.add(sm)

    sys_prompt = sys_counts.most_common(1)[0][0] if sys_counts else ""
    think_rate = float(n_think) / float(max(1, n_docs))
    min_tool_cnt = max(2, int(0.01 * n_tc_tot))
    tool_names = {t for t, c in tool_counts.items() if c >= min_tool_cnt}

    # 1. Primary shell execution tool + command key + 8,192-bin command byte 3-gram distribution
    tgt_exec_tool, tgt_exec_key = "", ""
    best_exec_cnt = 0
    for tname, kcnt in exec1_by_key.items():
        k_top, c_top = kcnt.most_common(1)[0]
        if c_top > best_exec_cnt:
            best_exec_cnt = c_top
            tgt_exec_tool = tname
            tgt_exec_key = k_top
    exec_3g = np.zeros(_DSIR_BINS, dtype=np.int64)
    for tname, k0, v0 in exec_cmd_samples:
        if tname == tgt_exec_tool and k0 == tgt_exec_key:
            _accum_3gram_bytes(v0.encode("utf-8", "ignore")[:512], exec_3g)
    exec_sm = exec_3g.astype(np.float64) + 0.5
    exec_log_p = np.log(exec_sm / exec_sm.sum()).astype(np.float32)

    # 2. Primary multi-subcommand file editor tool + subcommands (`view`, `edit`, `create`)
    tgt_editor_tool, tgt_cmd_key, tgt_path_key = "", "", ""
    best_ed_cnt = 0
    for tname, kcnt in t_arg_keys.items():
        tot_t = tool_counts[tname]
        if tot_t < max(5, int(0.03 * max(1, n_tc_tot))):
            continue
        p_cands = [k for k, c in t_path_hits[tname].items() if c >= 0.85 * tot_t]
        c_cands = [
            k for k, c in kcnt.items()
            if k not in p_cands and c >= 0.90 * tot_t and 2 <= len(t_val_sets[tname][k]) <= 12
        ]
        if p_cands and c_cands and tot_t > best_ed_cnt:
            best_ed_cnt = tot_t
            tgt_editor_tool = tname
            tgt_path_key = max(p_cands, key=lambda k: t_path_hits[tname][k])
            tgt_cmd_key = max(c_cands, key=lambda k: kcnt[k])

    # 3. Primary terminal completion tool (modal final-turn tool distinct from `exec` and `editor`)
    tgt_term_tool = ""
    for cand_term, cand_cnt in final_empty_counts.most_common():
        if cand_term in (tgt_exec_tool, tgt_editor_tool):
            continue
        if cand_cnt >= max(2, int(0.15 * n_docs)):
            tgt_term_tool = cand_term
            tool_names.add(cand_term)
            break

    tgt_view_cmd, tgt_range_key = "", ""
    tgt_edit_cmd, tgt_old_key, tgt_new_key = "", "", ""
    tgt_create_cmd, tgt_content_key = "", ""
    tgt_view_hdr_tpl = ""
    tgt_gutter_width = 6

    if tgt_editor_tool:
        by_sub: Dict[str, List[Tuple[dict, str, str]]] = collections.defaultdict(list)
        for tname, targs, pref, tr_b in multi_records:
            if tname == tgt_editor_tool:
                sc = targs.get(tgt_cmd_key)
                if isinstance(sc, str):
                    by_sub[sc].append((targs, pref, tr_b))

        hdr_tpl_counts = collections.Counter()
        gutter_w_counts = collections.Counter()

        for sc, recs in by_sub.items():
            n_r = len(recs)
            if n_r < 1:
                continue
            other_k = collections.Counter()
            list2_k = collections.Counter()
            int_k = collections.Counter()
            str_k = collections.Counter()
            in_pref_k = collections.Counter()
            nl_str_k = collections.Counter()
            n_numbered_tr = 0

            for targs, pref, tr_b in recs:
                if tr_b:
                    st_v, n_ln, _, _ = _detect_view_style_and_span(tr_b)
                    if st_v and n_ln >= 1:
                        n_numbered_tr += 1
                for k, v in targs.items():
                    if k in (tgt_cmd_key, tgt_path_key):
                        continue
                    other_k[k] += 1
                    if (
                        isinstance(v, list)
                        and len(v) == 2
                        and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
                    ):
                        list2_k[k] += 1
                    elif isinstance(v, int) and not isinstance(v, bool):
                        int_k[k] += 1
                    elif isinstance(v, str):
                        str_k[k] += 1
                        if len(v) >= 6 and v in pref:
                            in_pref_k[k] += 1
                        if "\n" in v:
                            nl_str_k[k] += 1

            mand_str = [k for k, c in str_k.items() if c >= 0.85 * n_r]
            mand_int = [k for k, c in int_k.items() if c >= 0.50 * n_r]

            # View subcommand: 0 mandatory extra string args + numbered `<tool_response>` lines
            if len(mand_str) == 0 and len(mand_int) == 0 and n_numbered_tr >= max(2, int(0.45 * n_r)) and not tgt_view_cmd:
                tgt_view_cmd = sc
                if list2_k:
                    tgt_range_key = list2_k.most_common(1)[0][0]
                for targs, _, tr_b in recs:
                    if not tr_b:
                        continue
                    p_val = str(targs.get(tgt_path_key, ""))
                    first_nl = tr_b.find("\n")
                    if first_nl > 0 and p_val and p_val in tr_b[:first_nl]:
                        hdr_tpl_counts[tr_b[:first_nl].replace(p_val, "{path}", 1)] += 1
                    for ln_s in tr_b.splitlines()[1:8]:
                        if "\t" in ln_s:
                            lhs = ln_s.split("\t", 1)[0]
                            if lhs.strip().isdigit():
                                gutter_w_counts[len(lhs)] += 1
                continue

            # Edit subcommand: exact 2 mandatory string args, `old` causally precedes call (`v in prefix`)
            if len(mand_str) == 2 and not tgt_edit_cmd:
                k1, k2 = mand_str[0], mand_str[1]
                r1 = float(in_pref_k[k1]) / float(max(1, str_k[k1]))
                r2 = float(in_pref_k[k2]) / float(max(1, str_k[k2]))
                if abs(r1 - r2) >= 0.15:
                    tgt_edit_cmd = sc
                    tgt_old_key, tgt_new_key = (k1, k2) if r1 > r2 else (k2, k1)
                    continue

            # Create subcommand: exact 1 mandatory content string arg and 0 mandatory line-number int args
            if len(mand_str) == 1 and len(mand_int) == 0 and not tgt_create_cmd:
                k1 = mand_str[0]
                if n_r == 1 or float(nl_str_k[k1]) / float(max(1, str_k[k1])) >= 0.15:
                    tgt_create_cmd = sc
                    tgt_content_key = k1

        if hdr_tpl_counts:
            tgt_view_hdr_tpl = hdr_tpl_counts.most_common(1)[0][0]
        if gutter_w_counts:
            tgt_gutter_width = int(gutter_w_counts.most_common(1)[0][0])

    ws_root = root_counts.most_common(1)[0][0] if root_counts else ""
    ws_ver_suffix = ver_suf_counts.most_common(1)[0][0] if ver_suf_counts else ""
    uses_ws_ver = bool(ws_root) and ((float(n_ws_ver_docs) / float(max(1, n_docs))) >= 0.35)

    smoothed = dsir_counts.astype(np.float64) + 1.0
    dsir_log_p = np.log(smoothed / smoothed.sum()).astype(np.float32)

    return PrimaryCorpusProfile(
        sys_prompt=sys_prompt,
        has_think=(think_rate >= 0.50),
        think_rate=think_rate,
        tool_names=tool_names,
        tgt_exec_tool=tgt_exec_tool,
        tgt_exec_key=tgt_exec_key,
        exec_log_p=exec_log_p,
        tgt_term_tool=tgt_term_tool,
        tgt_editor_tool=tgt_editor_tool,
        tgt_cmd_key=tgt_cmd_key,
        tgt_path_key=tgt_path_key,
        tgt_view_cmd=tgt_view_cmd,
        tgt_range_key=tgt_range_key,
        tgt_edit_cmd=tgt_edit_cmd,
        tgt_old_key=tgt_old_key,
        tgt_new_key=tgt_new_key,
        tgt_create_cmd=tgt_create_cmd,
        tgt_content_key=tgt_content_key,
        tgt_view_hdr_tpl=tgt_view_hdr_tpl,
        tgt_gutter_width=tgt_gutter_width,
        empty_args_rate=float(n_tc_empty) / float(max(1, n_tc_tot)),
        tr_json_rate=float(n_tr_json) / float(max(1, n_tr_tot)),
        ws_root=ws_root,
        ws_ver_suffix=ws_ver_suffix,
        uses_ws_ver=uses_ws_ver,
        sentinels=sentinels,
        dsir_log_p=dsir_log_p,
        tr_upper_preamble_rate=float(n_tr_upper) / float(max(1, n_tr_tot)),
        tr_trunc_line=(trunc_line_counts.most_common(1)[0][0] if trunc_line_counts else "[...]"),
    )


def _discover_gzip_member_offsets(gz_path: str, n_probes: int = 4) -> List[int]:
    """Scan interior windows of a `.jsonl.gz` file for concatenated multi-member gzip boundaries."""
    try:
        fsize = os.path.getsize(gz_path)
    except OSError:
        return [0]
    offsets = [0]
    if fsize < (64 << 20) or n_probes <= 1:
        return offsets
    win_bytes = 262144
    with open(gz_path, "rb") as f:
        for k in range(1, n_probes):
            target = (fsize * k) // n_probes
            f.seek(target)
            buf = f.read(win_bytes)
            for m in _GZIP_MAGIC_RE.finditer(buf):
                cand_off = target + m.start()
                if cand_off - offsets[-1] < (8 << 20):
                    continue
                f.seek(cand_off)
                probe = f.read(32768)
                try:
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    out = dec.decompress(probe)
                    if len(out) >= 512 and (b'{"' in out or b"<|" in out):
                        offsets.append(cand_off)
                        break
                except Exception:
                    continue
    return offsets


def _iter_gz_lines(
    gz_path: str,
    start_offset: int = 0,
    chunk_size: int = 262144,
    stop_evt: Optional[threading.Event] = None,
) -> Iterator[bytes]:
    """Pure-Python `zlib` multi-member `.jsonl.gz` line iterator (`0` subprocesses, seeks any member)."""
    with open(gz_path, "rb") as f:
        if start_offset > 0:
            f.seek(start_offset)
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        pending = b""
        skip_partial = False
        buf = b""
        eof = False
        while True:
            if stop_evt is not None and stop_evt.is_set():
                return
            if not buf and not eof:
                buf = f.read(chunk_size)
                if not buf:
                    eof = True
            if not buf and eof:
                return
            try:
                out = dec.decompress(buf, 1 << 20)
            except zlib.error:
                return
            if dec.eof:
                rem = dec.unused_data
                dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                buf = rem
                eof = False
            else:
                buf = dec.unconsumed_tail
            if not out:
                if eof and not buf:
                    return
                continue
            if skip_partial:
                nl = out.find(b"\n")
                if nl < 0:
                    continue
                out = out[nl + 1 :]
                skip_partial = False
            data = pending + out if pending else out
            lines = data.split(b"\n")
            pending = lines.pop()
            if len(pending) > (8 << 20):
                pending = b""
                skip_partial = True
            for ln in lines:
                if ln:
                    yield ln


def _probe_fast_lines(gz_path: str, offsets: List[int], max_lines: int = 72) -> List[bytes]:
    """Read `max_lines` raw JSONL lines across up to 2 gzip member offsets in `<0.04s`."""
    out: List[bytes] = []
    use_offs = [offsets[0], offsets[-1]] if len(offsets) >= 2 else (offsets[:1] if offsets else [0])
    per_off = max(16, (max_lines + len(use_offs) - 1) // len(use_offs))
    for off in use_offs:
        got = 0
        for ln in _iter_gz_lines(gz_path, start_offset=off, chunk_size=131072):
            out.append(ln)
            got += 1
            if got >= per_off or len(out) >= max_lines:
                break
        if len(out) >= max_lines:
            break
    return out


def _transduce_view_response(tr_body: str, path_str: str, view_style: str, prof: PrimaryCorpusProfile) -> str:
    """Rewrite a foreign line-numbered `<tool_response>` into primary `cat -n` gutter format."""
    if view_style == "native_catn" or not tr_body:
        return tr_body
    rx_map = {
        "arrow": _ARROW_LINE_RE,
        "pipe": _PIPE_LINE_RE,
        "colon": _COLON_LINE_RE,
        "tab": _TAB_LINE_RE,
    }
    rx = rx_map.get(view_style, _ANY_NUM_LINE_RE)
    gw = int(prof.tgt_gutter_width)
    out_lines: List[str] = []
    if prof.tgt_view_hdr_tpl and path_str:
        out_lines.append(prof.tgt_view_hdr_tpl.replace("{path}", path_str))

    matched = 0
    for ln in tr_body.splitlines():
        s_strip = ln.strip()
        if matched == 0 and (
            not s_strip
            or _XML_WRAP_OPEN_RE.match(s_strip)
            or _PREAMBLE_UPPER_RE.match(s_strip)
            or s_strip.startswith("Here's ")
        ):
            continue
        if (
            _XML_WRAP_CLOSE_RE.match(s_strip)
            or s_strip.startswith("(End of file")
            or s_strip.startswith("(Showing lines")
        ):
            continue
        m = rx.match(ln)
        if m:
            matched += 1
            num_i = int(m.group(1))
            out_lines.append(f"{num_i:{gw}d}\t{m.group(2)}")
        else:
            out_lines.append(ln)
    if matched == 0:
        return tr_body
    return "\n".join(out_lines)


def _apply_ust_rule(tname: str, targs: dict, rule: tuple, prof: PrimaryCorpusProfile) -> Optional[Tuple[str, dict, str]]:
    """Apply a discovered `UST` rule `(kind, ...)` -> `(mapped_tool_name, mapped_args, view_path_or_empty)`."""
    kind = rule[0]
    if kind == "native":
        vp = ""
        if tname == prof.tgt_editor_tool and targs.get(prof.tgt_cmd_key) == prof.tgt_view_cmd:
            p_raw = targs.get(prof.tgt_path_key)
            if isinstance(p_raw, str):
                vp = p_raw
        return tname, targs, vp

    if kind == "term":
        if not prof.tgt_term_tool:
            return None
        return prof.tgt_term_tool, {}, ""

    if kind == "exec":
        if not prof.tgt_exec_tool or not prof.tgt_exec_key:
            return None
        cmd_val = targs.get(rule[1])
        if not isinstance(cmd_val, str):
            return None
        return prof.tgt_exec_tool, {prof.tgt_exec_key: cmd_val}, ""

    if not prof.tgt_editor_tool or not prof.tgt_cmd_key or not prof.tgt_path_key:
        return None

    if kind == "view" and prof.tgt_view_cmd:
        _, pk, sk, ek, mode = rule
        pv = targs.get(pk)
        if not isinstance(pv, str):
            return None
        new_args = {prof.tgt_cmd_key: prof.tgt_view_cmd, prof.tgt_path_key: pv}
        if prof.tgt_range_key and sk:
            if mode == "list2":
                rv = targs.get(sk)
                if isinstance(rv, list) and len(rv) == 2:
                    new_args[prof.tgt_range_key] = rv
            elif sk in targs or (ek and ek in targs):
                sv = targs.get(sk, 1)
                ev = targs.get(ek, None) if ek else None
                if isinstance(sv, int) and not isinstance(sv, bool):
                    s_line = max(1, int(sv))
                    if isinstance(ev, int) and not isinstance(ev, bool) and ev > 0:
                        e_line = (s_line + int(ev) - 1) if mode == "offset_limit" else int(ev)
                    else:
                        e_line = -1
                    new_args[prof.tgt_range_key] = [s_line, e_line]
        return prof.tgt_editor_tool, new_args, pv

    if kind == "edit" and prof.tgt_edit_cmd and prof.tgt_old_key and prof.tgt_new_key:
        _, pk, ok, nk = rule
        pv, ov, nv = targs.get(pk), targs.get(ok), targs.get(nk)
        if not (isinstance(pv, str) and isinstance(ov, str) and isinstance(nv, str)):
            return None
        return (
            prof.tgt_editor_tool,
            {
                prof.tgt_cmd_key: prof.tgt_edit_cmd,
                prof.tgt_path_key: pv,
                prof.tgt_old_key: ov,
                prof.tgt_new_key: nv,
            },
            "",
        )

    if kind == "create" and prof.tgt_create_cmd and prof.tgt_content_key:
        _, pk, ck = rule
        pv, cv = targs.get(pk), targs.get(ck)
        if not (isinstance(pv, str) and isinstance(cv, str)):
            return None
        return (
            prof.tgt_editor_tool,
            {
                prof.tgt_cmd_key: prof.tgt_create_cmd,
                prof.tgt_path_key: pv,
                prof.tgt_content_key: cv,
            },
            "",
        )

    return None


def normalize_extra_text_ex(
    raw_text: str,
    repo: str,
    repo_key: str,
    spec: ExtraSubsetSpec,
    prof: PrimaryCorpusProfile,
    antiloop_k: int = 3,
) -> Tuple[str, bool]:
    """Transduce a foreign `extra/` trajectory into primary-corpus schema & formatting.

    Returns `(norm_text, has_masked_tc)` where `has_masked_tc` is `True` iff `norm_text` still contains
    an unmapped `<tool_call>` (not in `prof.tool_names`) or an empty-args `<tool_call>` requiring loss masking.
    When `antiloop_k >= 2`, returns `("", True)` if `>= antiloop_k` consecutive turns emit identical `<tool_call>`s.
    """
    txt = raw_text

    # 1. Swap foreign system prompt body to primary `sys_prompt` (aligns 1-token `system_bodies` macro!)
    if prof.sys_prompt:
        s0 = txt.find(SYS_HDR)
        if 0 <= s0 <= 64:
            bs = s0 + len(SYS_HDR)
            be = txt.find(EOT_STR, bs, bs + 65536)
            if be > bs and txt[bs:be] != prof.sys_prompt:
                txt = txt[:bs] + prof.sys_prompt + txt[be:]

    # 2. Strip foreign thinking/role sentinels absent from primary `/data/train`
    if "<|" in txt:
        def _strip_foreign_sentinel(m: re.Match) -> str:
            tok_s = m.group(0)
            return tok_s if tok_s in prof.sentinels else ""
        txt = _SENTINEL_RE.sub(_strip_foreign_sentinel, txt)

    # 3. Canonicalize working directory BEFORE `<tool_call>`/`<tool_response>` transduction so both
    #    transduced `path` arguments and synthesized `cat -n` headers carry `<ws_root>/<owner__repo__ver>`!
    if prof.uses_ws_ver and not spec.uses_ws_ver:
        ver_slug = _make_ver_slug(repo_key or repo, prof.ws_ver_suffix)
        if ver_slug:
            target_ws = f"{prof.ws_root}/{ver_slug}"
            if spec.foreign_abs_root and spec.foreign_abs_root != prof.ws_root:
                txt = txt.replace(spec.foreign_abs_root + "/", target_ws + "/")
                if spec.foreign_abs_root in txt:
                    txt = re.sub(
                        re.escape(spec.foreign_abs_root) + r"(?![A-Za-z0-9_-])",
                        target_ws,
                        txt,
                    )
            elif repo or repo_key:
                bare_repo = (repo.strip("/").split("/")[-1]) if repo else (
                    repo_key.split("__", 1)[-1] if "__" in repo_key else (
                        repo_key.split("_", 1)[-1] if "_" in repo_key else ""
                    )
                )
                if bare_repo:
                    src_ws = f"{prof.ws_root}/{bare_repo}"
                    if src_ws in txt:
                        txt = txt.replace(src_ws + "/", target_ws + "/")
                        if src_ws in txt:
                            txt = re.sub(
                                re.escape(src_ws) + r"(?![A-Za-z0-9_-])",
                                target_ws,
                                txt,
                            )

    # 3b. Strip foreign uppercase `<tool_response>` preamble headers (e.g. `<LABEL>:\n`) when absent in primary
    if prof.tr_upper_preamble_rate < 0.05 and "<tool_response>" in txt:
        txt = _TR_UPPER_PREAMBLE_RE.sub("<tool_response>\n", txt)

    # 4. Single-pass linear `<tool_call>` + `<tool_response>` turn-batch transduction (`O(len(txt))`,
    #    supporting both single-call turns and parallel multi-call turns!) + verbatim `<tool_call>` anti-loop
    need_tc_pass = bool(spec.ust_rules) or spec.tr_is_json or spec.mask_unmapped_tc or spec.mask_empty_args
    has_masked_tc = False
    check_loop = int(antiloop_k) >= 2
    if (need_tc_pass or check_loop) and ("<tool_call>" in txt or (spec.tr_is_json and "<tool_response>" in txt)):
        out_parts: List[str] = []
        last_idx = 0
        prev_turn_sig = ""
        rep_run = 0
        for batch_tcs, batch_trs in _iter_turn_batches(txt):
            view_paths: List[str] = []
            turn_calls: List[str] = []
            for tc_s, tc_e, tc_json in batch_tcs:
                if need_tc_pass:
                    out_parts.append(txt[last_idx:tc_s])
                raw_call_full = txt[tc_s:tc_e]
                mapped_call_str = raw_call_full
                vp = ""
                is_mapped_primary = False
                is_empty_args = False

                if need_tc_pass:
                    try:
                        c_obj = json.loads(tc_json)
                        tname = c_obj.get("name")
                        targs = c_obj.get("arguments")
                        if isinstance(targs, str):
                            try:
                                targs = json.loads(targs)
                            except Exception:
                                targs = {}
                        if isinstance(tname, str) and isinstance(targs, dict):
                            rule = spec.ust_rules.get(tname)
                            if rule is not None:
                                res_u = _apply_ust_rule(tname, targs, rule, prof)
                                if res_u is not None:
                                    new_name, new_args, vp = res_u
                                    is_mapped_primary = new_name in prof.tool_names
                                    is_empty_args = (len(new_args) == 0 and new_name != prof.tgt_term_tool)
                                    if rule[0] != "native" or not isinstance(c_obj.get("arguments"), dict):
                                        mapped_call_str = (
                                            "<tool_call>\n"
                                            + json.dumps({"name": new_name, "arguments": new_args}, ensure_ascii=False)
                                            + "\n</tool_call>"
                                        )
                            else:
                                is_mapped_primary = tname in prof.tool_names
                                is_empty_args = len(targs) == 0
                    except Exception:
                        pass

                    if (spec.mask_unmapped_tc and not is_mapped_primary) or (spec.mask_empty_args and is_empty_args):
                        has_masked_tc = True

                    out_parts.append(mapped_call_str)
                    view_paths.append(vp)
                    last_idx = tc_e
                if check_loop:
                    turn_calls.append(mapped_call_str.strip())

            if check_loop and turn_calls:
                sig = "\x1f".join(turn_calls)
                if sig == prev_turn_sig:
                    rep_run += 1
                    if rep_run >= int(antiloop_k):
                        return "", True
                else:
                    prev_turn_sig = sig
                    rep_run = 1

            if need_tc_pass:
                need_tr_rewrite = spec.tr_is_json or (
                    bool(spec.view_style) and spec.view_style != "native_catn" and any(view_paths)
                )
                if need_tr_rewrite and batch_trs:
                    for b_i, (tr_ts, tr_bs, tr_be, tr_te) in enumerate(batch_trs):
                        vp_i = view_paths[b_i] if b_i < len(view_paths) else ""
                        do_view = bool(vp_i and spec.view_style and spec.view_style != "native_catn")
                        if not (do_view or spec.tr_is_json):
                            continue
                        out_parts.append(txt[last_idx:tr_ts])
                        tr_body = txt[tr_bs:tr_be]
                        if spec.tr_is_json:
                            unwrapped = _unwrap_json_tr_body(
                                tr_body.strip(), spec.tr_main_key, prof.tr_trunc_line
                            )
                            if unwrapped is not None:
                                tr_body = unwrapped
                        if do_view:
                            tr_body = _transduce_view_response(
                                tr_body.rstrip("\n"), vp_i, spec.view_style, prof
                            ) + "\n"
                        out_parts.append("<tool_response>\n")
                        out_parts.append(tr_body)
                        out_parts.append("</tool_response>")
                        last_idx = tr_te

        if need_tc_pass:
            out_parts.append(txt[last_idx:])
            txt = "".join(out_parts)

    return txt, has_masked_tc


def normalize_extra_text(
    raw_text: str,
    repo: str,
    repo_key: str,
    spec: ExtraSubsetSpec,
    prof: PrimaryCorpusProfile,
) -> str:
    """Backwards-compatible string wrapper around `normalize_extra_text_ex`."""
    txt, _ = normalize_extra_text_ex(raw_text, repo, repo_key, spec, prof, antiloop_k=0)
    return txt


def _probe_single_subset(
    sub_name: str,
    gz_path: str,
    prof: PrimaryCorpusProfile,
    probe_lines: int = 24,
    min_mapped_share: float = 0.75,
) -> Optional[ExtraSubsetSpec]:
    """Infer zero-hardcoding `UST` tool rules, response gutter style, and post-transduction DSIR KL."""
    try:
        gz_bytes = os.path.getsize(gz_path)
    except OSError:
        return None
    if gz_bytes < 4096:
        return None

    raw_lines: List[bytes] = []
    for ln in _iter_gz_lines(gz_path, start_offset=0, chunk_size=65536):
        raw_lines.append(ln)
        if len(raw_lines) >= probe_lines:
            break
    if len(raw_lines) < 6:
        return None

    # Instant O(bytes) `<think>` gate before `json.loads` or gzip-member seeking (`~0.015s` on rejected subsets)
    if prof.has_think:
        raw_think = sum(1 for ln in raw_lines if b"<think>" in ln)
        if float(raw_think) / float(len(raw_lines)) < 0.50:
            return None

    parsed_docs: List[Tuple[str, str, str]] = []
    lang_counts = collections.Counter()
    n_res1 = 0

    tool_counts = collections.Counter()
    empty_counts = collections.Counter()
    final_empty_counts = collections.Counter()
    arg_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    str_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    int_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    list2_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    path_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    in_pref_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    nl_counts: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    len_sums: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    exec_ll_sums: Dict[str, Dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    exec_ll_n: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    view_tr_styles: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    view_tr_hits = collections.Counter()
    # Disambiguate `(start_line, limit)` vs `(start_line, end_line)` from `<tool_response>` line counts
    int_pair_limit_votes: Dict[str, int] = collections.defaultdict(int)
    int_pair_end_votes: Dict[str, int] = collections.defaultdict(int)
    int_start_key_votes: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    int_min_val: Dict[str, Dict[str, int]] = collections.defaultdict(dict)

    root_counts = collections.Counter()
    n_think = 0
    n_ws_ver = 0
    n_tc_tot = 0
    n_tc_empty = 0
    n_tr_tot = 0
    n_tr_json = 0
    tr_json_main_keys = collections.Counter()

    for ln in raw_lines:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        txt = obj.get("text")
        if not isinstance(txt, str) or len(txt) < 128:
            continue
        repo = str(obj.get("repo") or "")
        rk = str(obj.get("repo_key") or "")
        parsed_docs.append((txt, repo, rk))
        if obj.get("resolved") in (1, True):
            n_res1 += 1
        lang = obj.get("language")
        if isinstance(lang, str) and lang:
            lang_counts[lang.encode("utf-8", errors="ignore")] += 1
        if "<think>" in txt:
            n_think += 1
        if _WS_VER_RE.search(txt[:32768]):
            n_ws_ver += 1

        last_empty_tool = ""
        last_was_empty = False
        for batch_tcs, batch_trs in _iter_turn_batches(txt):
            for b_i, (tc_s, tc_e, tc_json) in enumerate(batch_tcs):
                try:
                    c_obj = json.loads(tc_json)
                except Exception:
                    continue
                tname = c_obj.get("name")
                targs = c_obj.get("arguments")
                if isinstance(targs, str):
                    try:
                        targs = json.loads(targs)
                    except Exception:
                        targs = {}
                if not isinstance(tname, str) or not isinstance(targs, dict):
                    continue

                n_tc_tot += 1
                tool_counts[tname] += 1
                mr = _ABS_ROOT_RE.search(tc_json)
                if mr:
                    root_counts[mr.group(1)] += 1

                tr_body = ""
                if b_i < len(batch_trs):
                    _, tr_bs, tr_be, _ = batch_trs[b_i]
                    tr_body = txt[tr_bs:tr_be]
                    if n_tr_tot < 600:
                        b_strip = tr_body.strip()
                        if b_strip:
                            n_tr_tot += 1
                            if b_strip.startswith("{") and b_strip.endswith("}") and len(b_strip) <= 131072:
                                try:
                                    ok_env, s_key = _is_wrapped_tr_json_dict(json.loads(b_strip))
                                    if ok_env:
                                        n_tr_json += 1
                                        if s_key:
                                            tr_json_main_keys[s_key] += 1
                                except Exception:
                                    pass

                if len(targs) == 0:
                    n_tc_empty += 1
                    empty_counts[tname] += 1
                    last_empty_tool = tname
                    last_was_empty = True
                    continue
                last_was_empty = False

                st_v, n_ln, ln_first, ln_last = ("", 0, 0, 0)
                if tr_body:
                    st_v, n_ln, ln_first, ln_last = _detect_view_style_and_span(tr_body)
                    if st_v and n_ln >= 1:
                        view_tr_hits[tname] += 1
                        view_tr_styles[tname][st_v] += 1

                cur_ints: List[Tuple[str, int]] = []
                for k, v in targs.items():
                    arg_counts[tname][k] += 1
                    if isinstance(v, str):
                        str_counts[tname][k] += 1
                        len_sums[tname][k] += len(v)
                        if _looks_like_concrete_file_path(v):
                            path_counts[tname][k] += 1
                        else:
                            if "\n" not in v:
                                if len(v) >= 4 and txt.find(v, 0, tc_s) >= 0:
                                    in_pref_counts[tname][k] += 1
                            else:
                                # Gutter-prefixed `<tool_response>` lines (`1\t...`, `1: ...`) split multi-line `old`
                                # strings across gutters, so check whether ALL informative lines exist in `txt[:tc_s]`.
                                info_lns = [x for x in (ln.strip() for ln in v.splitlines()) if len(x) >= 4][:12]
                                if info_lns and all(txt.find(x, 0, tc_s) >= 0 for x in info_lns):
                                    in_pref_counts[tname][k] += 1
                            if "\n" in v:
                                nl_counts[tname][k] += 1
                            s_str = v.strip()
                            if len(s_str) >= 8 and not s_str.startswith("{") and "://" not in s_str[:16]:
                                exec_ll_sums[tname][k] += _score_3gram_ll(s_str, prof.exec_log_p)
                                exec_ll_n[tname][k] += 1
                    elif isinstance(v, int) and not isinstance(v, bool):
                        int_counts[tname][k] += 1
                        prev_m = int_min_val[tname].get(k)
                        int_min_val[tname][k] = v if prev_m is None else min(prev_m, v)
                        cur_ints.append((k, v))
                    elif (
                        isinstance(v, list)
                        and len(v) == 2
                        and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
                    ):
                        list2_counts[tname][k] += 1

                if len(cur_ints) == 2 and n_ln >= 2 and ln_last > ln_first and ln_first > 1:
                    (ik1, v1), (ik2, v2) = cur_ints[0], cur_ints[1]
                    m1 = abs(v1 - ln_first) <= 1
                    m2 = abs(v2 - ln_first) <= 1
                    v_other = None
                    if m1 and not m2:
                        int_start_key_votes[tname][ik1] += 1
                        v_other = v2
                    elif m2 and not m1:
                        int_start_key_votes[tname][ik2] += 1
                        v_other = v1
                    if v_other is not None:
                        obs_cnt = ln_last - ln_first + 1
                        if abs(v_other - obs_cnt) < abs(v_other - ln_last):
                            int_pair_limit_votes[tname] += 1
                        elif abs(v_other - ln_last) < abs(v_other - obs_cnt):
                            int_pair_end_votes[tname] += 1

        if last_was_empty and last_empty_tool:
            final_empty_counts[last_empty_tool] += 1

    n_docs = len(parsed_docs)
    if n_docs < 6 or n_tc_tot < 8:
        return None

    think_rate = float(n_think) / float(n_docs)
    if prof.has_think and think_rate < 0.50:
        return None

    # Modal final-turn empty-arg completion tool for this subset (prevents mid-trajectory `inspect_*` false matches)
    sub_term_cand = ""
    if final_empty_counts:
        tc_cand, tc_cnt = final_empty_counts.most_common(1)[0]
        if tc_cnt >= max(2, int(0.15 * n_docs)):
            sub_term_cand = tc_cand

    ust_rules: Dict[str, tuple] = {}
    overall_view_styles = collections.Counter()

    for tname, tot in tool_counts.items():
        if tname in prof.tool_names:
            ust_rules[tname] = ("native",)
            for st_k, st_c in view_tr_styles[tname].items():
                overall_view_styles[st_k] += st_c
            continue

        # 1. Terminal empty-arg tool
        if tname == sub_term_cand and empty_counts[tname] >= 0.85 * tot and prof.tgt_term_tool:
            ust_rules[tname] = ("term",)
            continue

        p_cands = [k for k, c in path_counts[tname].items() if c >= 0.85 * tot]

        # 2. Shell execution tool: mandatory non-path string key matching primary `tgt_exec_key` or shell 3-gram LL
        if not p_cands and prof.tgt_exec_tool:
            mand_nonpath = [
                k for k, c in str_counts[tname].items()
                if c >= 0.90 * tot and path_counts[tname][k] < 0.10 * c
            ]
            best_ek = ""
            best_ll = -99.0
            for k in mand_nonpath:
                n_e = exec_ll_n[tname][k]
                mean_ll = (exec_ll_sums[tname][k] / float(n_e)) if n_e >= 3 else -99.0
                if k == prof.tgt_exec_key and (mean_ll >= -8.5 or tot >= 3):
                    best_ek = k
                    best_ll = max(mean_ll, -7.0)
                    break
                if n_e >= 3 and mean_ll > best_ll:
                    best_ll = mean_ll
                    best_ek = k
            if best_ek and best_ll >= -7.8:
                ust_rules[tname] = ("exec", best_ek)
                continue

        # 3. File-targeted tools (`view`, `edit`, `create`)
        if len(p_cands) == 1 and prof.tgt_editor_tool:
            pk = p_cands[0]
            other_mand_str = [
                k for k, c in str_counts[tname].items() if k != pk and c >= 0.90 * tot
            ]

            # 3a. View tool: no mandatory extra string args (rejects `grep(path, pattern)`!) + numbered `<tool_response>`
            if len(other_mand_str) == 0 and view_tr_hits[tname] >= max(1, int(0.40 * tot)):
                l2_cands = [k for k, c in list2_counts[tname].items() if c >= 1]
                int_cands = [k for k, _ in int_counts[tname].most_common(2)]
                if l2_cands:
                    ust_rules[tname] = ("view", pk, l2_cands[0], "", "list2")
                elif len(int_cands) >= 2:
                    # Order `(start_key, second_key)` via observed `ln_first` match votes, with `int_min_val` tiebreaker
                    k_a, k_b = int_cands[0], int_cands[1]
                    sv_a = int_start_key_votes[tname].get(k_a, 0)
                    sv_b = int_start_key_votes[tname].get(k_b, 0)
                    if sv_b > sv_a or (
                        sv_b == sv_a and int_min_val[tname].get(k_b, 999) < int_min_val[tname].get(k_a, 999)
                    ):
                        k_a, k_b = k_b, k_a
                    mode_v = "end_line" if int_pair_end_votes[tname] > int_pair_limit_votes[tname] else "offset_limit"
                    ust_rules[tname] = ("view", pk, k_a, k_b, mode_v)
                elif len(int_cands) == 1:
                    ust_rules[tname] = ("view", pk, int_cands[0], "", "offset_limit")
                else:
                    ust_rules[tname] = ("view", pk, "", "", "none")
                for st_k, st_c in view_tr_styles[tname].items():
                    overall_view_styles[st_k] += st_c
                continue

            # 3b. Edit tool: exact 2 mandatory string args, `old` causally precedes `<tool_call>` (`v in prefix`)
            if len(other_mand_str) == 2 and tot >= 2:
                k1, k2 = other_mand_str[0], other_mand_str[1]
                r1 = float(in_pref_counts[tname][k1]) / float(max(1, str_counts[tname][k1]))
                r2 = float(in_pref_counts[tname][k2]) / float(max(1, str_counts[tname][k2]))
                if max(r1, r2) >= 0.45 and abs(r1 - r2) >= 0.10:
                    ok, nk = (k1, k2) if r1 > r2 else (k2, k1)
                    ust_rules[tname] = ("edit", pk, ok, nk)
                    continue

            # 3c. Create/write tool: exact 1 mandatory multi-line content string arg
            if len(other_mand_str) == 1 and tot >= 1:
                ck = other_mand_str[0]
                nl_r = float(nl_counts[tname][ck]) / float(max(1, str_counts[tname][ck]))
                mean_l = float(len_sums[tname][ck]) / float(max(1, str_counts[tname][ck]))
                if nl_r >= 0.35 and mean_l >= 40.0:
                    ust_rules[tname] = ("create", pk, ck)
                    continue

    native_share = sum(c for t, c in tool_counts.items() if t in prof.tool_names) / float(max(1, n_tc_tot))
    mapped_share = sum(c for t, c in tool_counts.items() if t in ust_rules) / float(max(1, n_tc_tot))
    if mapped_share < min_mapped_share:
        return None

    rule_kinds = {r[0] for r in ust_rules.values()}
    if rule_kinds <= {"native"} and native_share >= 0.80:
        family = "native"
    elif any(k in rule_kinds for k in ("view", "edit", "create")) or (
        "native" in rule_kinds and len(ust_rules) >= 2
    ):
        family = "ust_editor"
    else:
        family = "ust_exec_only"

    view_style = overall_view_styles.most_common(1)[0][0] if overall_view_styles else "native_catn"
    tr_json_rate = float(n_tr_json) / float(max(1, n_tr_tot))
    tr_is_json = (tr_json_rate >= 0.50) and (prof.tr_json_rate < 0.10)
    tr_main_key = (tr_json_main_keys.most_common(1)[0][0] if (tr_is_json and tr_json_main_keys) else "")
    uses_ws_ver = (float(n_ws_ver) / float(n_docs)) >= 0.35
    foreign_abs_root = root_counts.most_common(1)[0][0] if root_counts else ""
    empty_rate = float(n_tc_empty) / float(max(1, n_tc_tot))
    mask_empty_args = (empty_rate > max(0.03, prof.empty_args_rate + 0.02))
    mask_unmapped_tc = (mapped_share < 0.999)
    res1_rate = float(n_res1) / float(n_docs)
    require_res1 = (res1_rate >= 0.10)
    offsets = _discover_gzip_member_offsets(gz_path, n_probes=4)

    tmp_spec = ExtraSubsetSpec(
        name=sub_name,
        gz_path=gz_path,
        gz_bytes=gz_bytes,
        member_offsets=offsets,
        family=family,
        think_rate=think_rate,
        native_tool_share=native_share,
        mapped_tool_share=mapped_share,
        ust_rules=ust_rules,
        view_style=view_style,
        tr_is_json=tr_is_json,
        uses_ws_ver=uses_ws_ver,
        foreign_abs_root=foreign_abs_root,
        mask_unmapped_tc=mask_unmapped_tc,
        mask_empty_args=mask_empty_args,
        require_res1=require_res1,
        dsir_kl=0.0,
        lang_ent=0.0,
        dominant_lang=b"",
        sampling_weight=1.0,
        tr_main_key=tr_main_key,
    )

    # Measure post-transduction assistant 3-gram KL(primary || transduced_subset)
    sub_3g = np.zeros(_DSIR_BINS, dtype=np.int64)
    for txt, repo, rk in parsed_docs[:24]:
        ntxt = normalize_extra_text(txt[:32768], repo, rk, tmp_spec, prof)
        _accum_dsir_3grams(ntxt, sub_3g)
    p = np.exp(prof.dsir_log_p.astype(np.float64))
    q_sm = sub_3g.astype(np.float64) + 1.0
    q = q_sm / q_sm.sum()
    dsir_kl = float(np.sum(p * (prof.dsir_log_p.astype(np.float64) - np.log(q))))
    dsir_kl = max(0.0, dsir_kl)

    tot_lang = sum(lang_counts.values())
    if tot_lang > 0:
        dominant_lang = lang_counts.most_common(1)[0][0]
        probs = [c / float(tot_lang) for c in lang_counts.values()]
        lang_ent = -sum(pr * math.log(max(1e-12, pr)) for pr in probs)
        if prof.modal_lang:
            nm_cnt = sum(c for lg, c in lang_counts.items() if lg.lower() != prof.modal_lang)
            nonmodal_share = float(nm_cnt) / float(tot_lang)
        else:
            nonmodal_share = 0.0
    else:
        dominant_lang = b""
        lang_ent = 1.0
        nonmodal_share = 0.0

    # Principled structural prior x DSIR importance weight (`family` inferred from schema completeness)
    fam_prior = {
        "native": 1.00,
        "ust_editor": 0.55,
        "ust_exec_only": 0.25,
    }.get(family, 0.25)
    weight = fam_prior * math.exp(-0.55 * min(3.0, dsir_kl))
    if mask_empty_args:
        weight *= 0.85
    if prof.target_nonmodal_share > 0.0 and nonmodal_share > prof.target_nonmodal_share:
        weight *= 1.0 + 0.65 * (nonmodal_share - prof.target_nonmodal_share)

    tmp_spec.dsir_kl = round(dsir_kl, 4)
    tmp_spec.lang_ent = round(lang_ent, 4)
    tmp_spec.dominant_lang = dominant_lang
    tmp_spec.nonmodal_share = round(nonmodal_share, 4)
    tmp_spec.sampling_weight = float(weight)
    return tmp_spec


def discover_extra_subsets_ddp(
    train_dir: str,
    prof: PrimaryCorpusProfile,
    rank: int,
    world: int,
    use_ddp: bool,
    probe_lines: int = 24,
    extra_dir: str = "",
) -> Tuple[List[ExtraSubsetSpec], dict]:
    """Discover and probe `train_dir/extra/*/*.jsonl.gz` in parallel across all DDP ranks (`<1.1s` wall).

    Wrapped in N7-safe `try/except` so every rank unconditionally reaches `dist.all_gather_object`.
    """
    t0 = time.perf_counter()
    extra_root = extra_dir if extra_dir else os.path.join(train_dir, "extra")
    candidates: List[Tuple[str, str]] = []
    empty_reason = ""
    if (not use_ddp) or world <= 1 or rank == 0:
        try:
            if not os.path.isdir(extra_root):
                empty_reason = "no_extra_dir"
            else:
                entries = sorted(os.listdir(extra_root))
                for name in entries:
                    sub_dir = os.path.join(extra_root, name)
                    if not os.path.isdir(sub_dir):
                        continue
                    try:
                        gz_files = sorted(f for f in os.listdir(sub_dir) if f.endswith(".jsonl.gz"))
                    except OSError:
                        continue
                    for gf in gz_files:
                        sub_id = name if len(gz_files) == 1 else f"{name}/{gf[:-9]}"
                        candidates.append((sub_id, os.path.join(sub_dir, gf)))
                if not candidates:
                    empty_reason = "no_jsonl_gz"
        except Exception as exc:
            traceback.print_exc()
            candidates = []
            empty_reason = f"listdir_err:{type(exc).__name__}"

    if use_ddp and world > 1:
        bcast_box = [(candidates, empty_reason) if rank == 0 else None]
        dist.broadcast_object_list(bcast_box, src=0)
        candidates, empty_reason = bcast_box[0]

    if not candidates:
        return [], {"enabled": False, "reason": empty_reason or "no_jsonl_gz", "probe_s": 0.0, "n_kept": 0}

    local_specs: List[ExtraSubsetSpec] = []
    local_err: Optional[str] = None
    try:
        my_cands = [c for i, c in enumerate(candidates) if (i % max(1, world)) == rank]
        for sub_id, gz_path in my_cands:
            sp = _probe_single_subset(sub_id, gz_path, prof, probe_lines=probe_lines)
            if sp is not None:
                local_specs.append(sp)
    except Exception as exc:
        local_err = f"rank{rank}:{type(exc).__name__}:{exc}"
        traceback.print_exc()

    if use_ddp and world > 1:
        gathered: List[Tuple[List[ExtraSubsetSpec], Optional[str]]] = [([], None) for _ in range(world)]
        dist.all_gather_object(gathered, (local_specs, local_err))
        all_specs = [sp for lst, _ in gathered for sp in lst]
        errs = [e for _, e in gathered if e]
    else:
        all_specs = local_specs
        errs = [local_err] if local_err else []

    # Sort deterministically by `(family_rank, dsir_kl, name)` so every rank has an identical spec list
    fam_order = {"native": 0, "ust_editor": 1, "ust_exec_only": 2}
    all_specs.sort(key=lambda s: (fam_order.get(s.family, 3), s.dsir_kl, s.name))
    tot_w = sum(s.sampling_weight for s in all_specs)
    if tot_w > 0.0:
        for s in all_specs:
            s.sampling_weight = float(s.sampling_weight / tot_w)

    probe_s = time.perf_counter() - t0
    summary = {
        "enabled": len(all_specs) > 0,
        "reason": "ok" if all_specs else "none_compatible",
        "probe_s": round(probe_s, 3),
        "n_candidates": len(candidates),
        "n_kept": len(all_specs),
        "probe_errs": errs,
        "kept": [
            {
                "sub": s.name,
                "fam": s.family,
                "w": round(s.sampling_weight, 4),
                "kl": s.dsir_kl,
                "map": round(s.mapped_tool_share, 3),
                "vstyle": s.view_style,
                "rules": {k: v[0] for k, v in s.ust_rules.items()},
                "m_offs": len(s.member_offsets),
            }
            for s in all_specs
        ],
    }
    return all_specs, summary


def _compute_masked_tc_token_mask(
    norm_text: str,
    body_ids: np.ndarray,
    pb_lens: Optional[np.ndarray],
    tok_offsets: Optional[Sequence[Tuple[int, int]]],
    allowed_tools: Set[str],
    term_tool: str,
    mask_unmapped: bool,
    mask_empty_args: bool,
) -> Optional[np.ndarray]:
    """Return `keep_mask` (`bool[len(body_ids)]`, `False` on unmapped or empty-args `<tool_call>` spans)."""
    masked_char_spans: List[Tuple[int, int]] = []
    for tc_s, tc_e, tc_json in _iter_tool_calls(norm_text):
        should_mask = False
        try:
            c_obj = json.loads(tc_json)
            tname = c_obj.get("name")
            targs = c_obj.get("arguments")
            if isinstance(targs, str):
                targs = json.loads(targs)
            if isinstance(tname, str) and isinstance(targs, dict):
                if mask_unmapped and (tname not in allowed_tools):
                    should_mask = True
                elif mask_empty_args and len(targs) == 0 and tname != term_tool:
                    should_mask = True
            else:
                should_mask = True
        except Exception:
            should_mask = True
        if should_mask:
            masked_char_spans.append((tc_s, tc_e))

    if not masked_char_spans:
        return None

    n_tok = len(body_ids)
    if pb_lens is not None:
        # Exact UTF-8 byte boundary alignment (`CopyTikTok`)
        norm_bytes = norm_text.encode("utf-8")
        # Convert char spans -> UTF-8 byte spans monotonically in O(len(norm_text))
        byte_spans: List[Tuple[int, int]] = []
        c_cur = 0
        b_cur = 0
        for cs, ce in masked_char_spans:
            if cs > c_cur:
                b_cur += len(norm_text[c_cur:cs].encode("utf-8"))
                c_cur = cs
            bs = b_cur
            b_cur += len(norm_text[c_cur:ce].encode("utf-8"))
            c_cur = ce
            byte_spans.append((bs, b_cur))
        lens = pb_lens[body_ids]
        tok_end = np.cumsum(lens, dtype=np.int64)
        if int(tok_end[-1]) != len(norm_bytes):
            return None
        tok_start = tok_end - lens
        keep = np.ones(n_tok, dtype=bool)
        for bs, be in byte_spans:
            i0 = int(np.searchsorted(tok_end, bs, side="right"))
            i1 = int(np.searchsorted(tok_start, be, side="left"))
            if i1 > i0:
                keep[i0:i1] = False
        return keep

    if tok_offsets is not None and len(tok_offsets) == n_tok:
        # Exact character offset alignment (`MarinTok` / HF `Tokenizer`)
        off_arr = np.asarray(tok_offsets, dtype=np.int64)
        tok_start = off_arr[:, 0]
        tok_end = off_arr[:, 1]
        keep = np.ones(n_tok, dtype=bool)
        for cs, ce in masked_char_spans:
            i0 = int(np.searchsorted(tok_end, cs, side="right"))
            i1 = int(np.searchsorted(tok_start, ce, side="left"))
            if i1 > i0:
                keep[i0:i1] = False
        return keep

    return None


def _fallback_tag_assistant_spans(
    norm_text: str,
    n_total_toks: int,
    b_off: int,
    n_body_toks: int,
    tok_offsets: Optional[Sequence[Tuple[int, int]]],
) -> np.ndarray:
    """Lightweight tokenizer-agnostic category tagger when `ToolArgsTokenTagger` is not supplied (`MarinTok`).

    Tags assistant prose/`<think>` as `4` and `<tool_call>` spans as `7`, keeping system/user/`<tool_response>` at `0`.
    """
    cats = np.zeros(n_total_toks, dtype=np.uint8)
    if tok_offsets is None or len(tok_offsets) != n_body_toks:
        cats[:] = 4
        return cats
    off_arr = np.asarray(tok_offsets, dtype=np.int64)
    ts = off_arr[:, 0]
    te = off_arr[:, 1]
    pos = 0
    step = len(ASST_HDR)
    while True:
        idx = norm_text.find(ASST_HDR, pos)
        if idx < 0:
            break
        s = idx + step
        e = norm_text.find(EOT_STR, s)
        if e < 0:
            e = len(norm_text)
        i0 = int(np.searchsorted(te, s, side="right"))
        i1 = int(np.searchsorted(ts, min(len(norm_text), e + len(EOT_STR)), side="left"))
        if i1 > i0:
            cats[b_off + i0 : b_off + i1] = 4
        for tc_s, tc_e, _ in _iter_tool_calls(norm_text, s, e):
            j0 = int(np.searchsorted(te, tc_s, side="right"))
            j1 = int(np.searchsorted(ts, tc_e, side="left"))
            if j1 > j0:
                cats[b_off + j0 : b_off + j1] = 7
        pos = e + len(EOT_STR)
    return cats


def _pad_tail_2048_local(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos >= T:
        return
    if pos > 0 and ids[pos - 1] != eos_id:
        ids[pos] = eos_id
        pos += 1
    p = pos + 2047
    while p < T:
        ids[p] = eos_id
        p += 2048


class ExtraStreamEngine:
    """Background per-rank `.jsonl.gz` streaming + `UST` normalization + reservoir bin assembler."""

    def __init__(
        self,
        specs: List[ExtraSubsetSpec],
        prof: PrimaryCorpusProfile,
        ctok,
        tagger,
        holdout_canon_repos: Set[str],
        holdout_prompt_fps: Set[int],
        primary_canon_repos: Set[str],
        rank: int,
        world: int,
        seed: int = 0,
        max_reservoir_docs: int = 384,
        overlap_keep_prob: float = 0.20,
        orphan_damp: bool = True,
        orphan_prefix: int = 384,
        ctx_warmup: int = -1,
        primary_res1_prompt_fps: Optional[Set[int]] = None,
        allow_think_wrap: bool = False,
        antiloop_k: int = 3,
        lang_rebalance: bool = True,
        extra_argdense_k: int = 3,
        prop_prefix: float = 0.15,
    ):
        self.specs = list(specs)
        self.prof = prof
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id, self.eos_id = _tok_bos_eos(ctok)
        self.has_fast_np_tok = hasattr(ctok, "encode_to_numpy") and hasattr(ctok, "pb")
        self.pb_lens = (
            np.array([len(b) for b in ctok.pb], dtype=np.int32) if self.has_fast_np_tok else None
        )
        vocab_sz = int(getattr(ctok, "vocab_size", 128256))
        self.id_dtype = np.uint16 if (vocab_sz <= 65535 and max(self.bos_id, self.eos_id) <= 65535) else np.uint32

        self.holdout_canon_repos: Set[str] = set(holdout_canon_repos)
        self.holdout_prompt_fps: Set[int] = set(holdout_prompt_fps)
        self.primary_canon_repos: Set[str] = set(primary_canon_repos)
        self.primary_res1_prompt_fps: Set[int] = set(primary_res1_prompt_fps) if primary_res1_prompt_fps else set()
        self.allow_think_wrap = bool(allow_think_wrap)
        self.antiloop_k = int(antiloop_k)
        self.lang_rebalance = bool(lang_rebalance)
        self.extra_argdense_k = max(1, int(extra_argdense_k))
        self.prop_prefix = min(1.0, max(0.0, float(prop_prefix)))

        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.max_reservoir_docs = max(32, int(max_reservoir_docs))
        self.overlap_keep_u8 = max(1, min(255, int(round(overlap_keep_prob * 256.0))))
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.ctx_warmup = int(ctx_warmup)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._paused = False
        # Each entry: `[ids_arr, cats_u8, keep_mask_or_None, canon_rk, prompt_fp, uses]`
        self._docs: List[list] = []
        self._pack_rng = np.random.default_rng(self.seed + 9001 + self.rank * 7919)

        self.accepted_docs = 0
        self.novel_repo_docs = 0
        self.sampled_bins = 0
        self.holdout_dropped = 0
        self.prim_prompt_dropped = 0
        self.loop_dropped = 0
        self.modal_lang_docs = 0
        self.nonmodal_lang_docs = 0
        self.subset_accepted: Dict[str, int] = collections.Counter()

        self._playlist = self._build_rank_playlist()
        self._worker = threading.Thread(target=self._producer_loop, daemon=True)
        if self.specs:
            self._worker.start()

    def _build_rank_playlist(self) -> List[Tuple[ExtraSubsetSpec, int]]:
        if not self.specs:
            return []
        rng = np.random.default_rng(self.seed + 4242 + self.rank * 131)
        items: List[Tuple[ExtraSubsetSpec, int]] = []
        for sp in self.specs:
            n_copies = max(1, int(round(sp.sampling_weight * 28.0)))
            m_offs = sp.member_offsets if sp.member_offsets else [0]
            rot = (self.rank * max(1, len(m_offs) // max(1, self.world))) % len(m_offs)
            for c in range(n_copies):
                off = m_offs[(rot + c) % len(m_offs)]
                items.append((sp, off))
        rng.shuffle(items)
        return items

    def update_holdout_guards(
        self,
        new_holdout_repos: Set[str],
        new_holdout_fps: Set[int],
        new_primary_repos: Optional[Set[str]] = None,
    ) -> int:
        """Atomically tighten holdout guards after async metadata completion and purge matching docs."""
        with self._lock:
            self.holdout_canon_repos.update(new_holdout_repos)
            self.holdout_prompt_fps.update(new_holdout_fps)
            if new_primary_repos is not None:
                self.primary_canon_repos.update(new_primary_repos)
            before = len(self._docs)
            self._docs = [
                d for d in self._docs
                if (not d[3] or d[3] not in self.holdout_canon_repos)
                and (d[4] == 0 or d[4] not in self.holdout_prompt_fps)
            ]
            purged = before - len(self._docs)
            self.holdout_dropped += purged
            return purged

    def set_paused(self, paused: bool) -> None:
        self._paused = bool(paused)

    def stop(self) -> None:
        self._stop_evt.set()
        if self._worker.is_alive():
            self._worker.join(timeout=1.5)

    def reservoir_size(self) -> int:
        with self._lock:
            return len(self._docs)

    def stats_dict(self) -> dict:
        with self._lock:
            res_n = len(self._docs)
            by_sub = dict(self.subset_accepted)
        tot_l = self.modal_lang_docs + self.nonmodal_lang_docs
        nm_share = round(float(self.nonmodal_lang_docs) / float(tot_l), 4) if tot_l > 0 else 0.0
        return {
            "reservoir": res_n,
            "accepted_docs": int(self.accepted_docs),
            "novel_repo_docs": int(self.novel_repo_docs),
            "sampled_bins": int(self.sampled_bins),
            "holdout_dropped": int(self.holdout_dropped),
            "prim_prompt_dropped": int(self.prim_prompt_dropped),
            "loop_dropped": int(self.loop_dropped),
            "nonmodal_doc_share": nm_share,
            "by_sub": by_sub,
        }

    def _park_doc(self, entry: list) -> bool:
        while not self._stop_evt.is_set():
            if self._paused:
                time.sleep(0.05)
                continue
            with self._lock:
                n = len(self._docs)
                if n < self.max_reservoir_docs:
                    self._docs.append(entry)
                    return True
                used_idxs = [i for i, d in enumerate(self._docs) if d[5] >= 1]
                if used_idxs:
                    evict_i = max(used_idxs, key=lambda i: self._docs[i][5])
                    self._docs[evict_i] = entry
                    return True
            time.sleep(0.015)
        return False

    def _encode_doc(self, norm_text: str) -> Tuple[np.ndarray, Optional[Sequence[Tuple[int, int]]]]:
        if self.has_fast_np_tok:
            return self.ctok.encode_to_numpy(norm_text), None
        if hasattr(self.ctok, "tk"):
            enc = self.ctok.tk.encode(norm_text, add_special_tokens=False)
            return np.asarray(enc.ids, dtype=np.int64), enc.offsets
        ids_list = self.ctok.encode(norm_text)
        offs = self.ctok.offsets(norm_text) if hasattr(self.ctok, "offsets") else None
        return np.asarray(ids_list, dtype=np.int64), offs

    def _producer_loop(self) -> None:
        pl_idx = 0
        n_pl = len(self._playlist)
        if n_pl == 0:
            return
        gens = {}
        line_ctrs = {}
        pass_ctrs = {}
        modal_seen_ctr = 0
        modal_b = self.prof.modal_lang.lower() if self.prof.modal_lang else b""
        tgt_nm = float(self.prof.target_nonmodal_share)
        try:
            while not self._stop_evt.is_set():
                if self._paused:
                    time.sleep(0.05)
                    continue
                sp, start_off = self._playlist[pl_idx % n_pl]
                pl_idx += 1
                key = (sp.name, int(start_off))
                gen = gens.get(key)
                if gen is None:
                    gen = _iter_gz_lines(sp.gz_path, start_offset=start_off, stop_evt=self._stop_evt)
                    gens[key] = gen
                    line_ctrs[key] = 0
                    pass_ctrs.setdefault(key, 0)
                sorted_single = (sp.lang_ent < 0.60 and len(sp.member_offsets) <= 1)
                stride = (
                    max(3, min(8, int(round(float(max(0, sp.gz_bytes)) / float(80 << 20)))))
                    if sorted_single
                    else 1
                )
                pass_mod = int(pass_ctrs.get(key, 0)) % stride
                accepted_in_turn = 0
                hit_eof = True

                for ln in gen:
                    if self._stop_evt.is_set() or self._paused:
                        hit_eof = False
                        break
                    l_idx = line_ctrs[key]
                    line_ctrs[key] = l_idx + 1
                    if (l_idx % self.world) != self.rank:
                        continue
                    if stride > 1 and (((l_idx // self.world) % stride) != pass_mod):
                        continue
                    n_b = len(ln)
                    if n_b < 256 or n_b > 420000:
                        continue
                    head_b = ln[:420]

                    if sp.require_res1 and not any(p in head_b for p in _RES1_PATTERNS):
                        continue

                    # Closed-loop `py_stride=2` modal-language decimation on raw bytes before `json.loads`
                    if self.lang_rebalance and modal_b and tgt_nm > 0.02:
                        tot_la = self.modal_lang_docs + self.nonmodal_lang_docs
                        if tot_la >= 16 and (float(self.nonmodal_lang_docs) / float(tot_la)) < tgt_nm:
                            ml_fast = _LANG_BYTES_RE.search(head_b)
                            if ml_fast is not None and ml_fast.group(1).lower() == modal_b:
                                modal_seen_ctr += 1
                                if (modal_seen_ctr & 1) == 1:
                                    continue

                    m_rk = _REPO_KEY_BYTES_RE.search(head_b) or _REPO_BYTES_RE.search(head_b)
                    c_rk_fast = ""
                    if m_rk:
                        try:
                            c_rk_fast = canon_repo_key(m_rk.group(1).decode("utf-8", "ignore"))
                        except Exception:
                            c_rk_fast = ""
                        if c_rk_fast:
                            with self._lock:
                                in_hold = c_rk_fast in self.holdout_canon_repos
                            if in_hold:
                                self.holdout_dropped += 1
                                continue
                            if c_rk_fast in self.primary_canon_repos:
                                ml = _LANG_BYTES_RE.search(head_b)
                                is_dom_lang = (not sp.dominant_lang) or (
                                    ml is not None and ml.group(1) == sp.dominant_lang
                                )
                                if is_dom_lang and (zlib.crc32(head_b[:96]) & 0xFF) >= self.overlap_keep_u8:
                                    continue

                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue

                    if sp.require_res1 and obj.get("resolved") not in (1, True):
                        continue
                    raw_repo = str(obj.get("repo") or "")
                    raw_rk = str(obj.get("repo_key") or "")
                    c_rk = canon_repo_key(raw_rk or raw_repo) or c_rk_fast
                    is_novel = (not c_rk) or (c_rk not in self.primary_canon_repos)

                    raw_text = obj.get("text")
                    if not isinstance(raw_text, str) or len(raw_text) < 128:
                        continue
                    if self.prof.has_think and (not self.allow_think_wrap) and ("<think>" not in raw_text):
                        continue
                    pfp = compute_user_prompt_fp(raw_text)
                    with self._lock:
                        if (c_rk and c_rk in self.holdout_canon_repos) or (
                            pfp != 0 and pfp in self.holdout_prompt_fps
                        ):
                            self.holdout_dropped += 1
                            continue
                    if pfp != 0 and pfp in self.primary_res1_prompt_fps:
                        self.prim_prompt_dropped += 1
                        continue

                    if not m_rk and not is_novel:
                        if (zlib.crc32(c_rk.encode("utf-8") + head_b[:48]) & 0xFF) >= self.overlap_keep_u8:
                            continue

                    norm_text, has_masked_tc = normalize_extra_text_ex(
                        raw_text, raw_repo, raw_rk, sp, self.prof, antiloop_k=self.antiloop_k
                    )
                    if not norm_text:
                        self.loop_dropped += 1
                        continue
                    body_ids, tok_offs = self._encode_doc(norm_text)
                    if len(body_ids) < 32:
                        continue

                    prepend_bos = int(body_ids[0]) != self.bos_id
                    append_eos = int(body_ids[-1]) != self.eos_id
                    b_off = 1 if prepend_bos else 0
                    L = len(body_ids) + b_off + (1 if append_eos else 0)
                    ids_arr = np.empty(L, dtype=self.id_dtype)
                    if prepend_bos:
                        ids_arr[0] = self.bos_id
                    ids_arr[b_off : b_off + len(body_ids)] = body_ids
                    if append_eos:
                        ids_arr[-1] = self.eos_id

                    if self.tagger is not None:
                        ids_no_eos = ids_arr[:-1].astype(np.int64)
                        cats_u8 = self.tagger.tag_session_slice(ids_no_eos, 0, L)
                    else:
                        cats_u8 = _fallback_tag_assistant_spans(norm_text, L, b_off, len(body_ids), tok_offs)

                    keep_mask = None
                    if has_masked_tc:
                        m_sub = _compute_masked_tc_token_mask(
                            norm_text,
                            body_ids.astype(np.int64),
                            self.pb_lens,
                            tok_offs,
                            self.prof.tool_names,
                            self.prof.tgt_term_tool,
                            sp.mask_unmapped_tc,
                            sp.mask_empty_args,
                        )
                        if m_sub is not None:
                            keep_mask = np.ones(L, dtype=bool)
                            keep_mask[b_off : b_off + len(body_ids)] = m_sub[: len(body_ids)]

                    arg_blk_cs = None
                    if L > 4096 and self.extra_argdense_k >= 2:
                        n_blks = (L + 255) >> 8
                        arg_blk_cs = np.zeros(n_blks + 1, dtype=np.int32)
                        m_arg = (cats_u8 == 6) | (cats_u8 == 7)
                        if keep_mask is not None:
                            m_arg = m_arg & keep_mask
                        full_b = L >> 8
                        if full_b > 0:
                            arg_blk_cs[1 : 1 + full_b] = m_arg[: full_b << 8].reshape(full_b, 256).sum(axis=1, dtype=np.int32)
                        if (L & 255) > 0:
                            arg_blk_cs[1 + full_b] = int(m_arg[full_b << 8 :].sum())
                        np.cumsum(arg_blk_cs, out=arg_blk_cs)

                    if not self._park_doc([ids_arr, cats_u8, keep_mask, c_rk, pfp, 0, arg_blk_cs]):
                        return
                    self.accepted_docs += 1
                    if is_novel:
                        self.novel_repo_docs += 1
                    doc_lang = obj.get("language")
                    if isinstance(doc_lang, str) and doc_lang and modal_b:
                        if doc_lang.encode("utf-8", "ignore").lower() == modal_b:
                            self.modal_lang_docs += 1
                        else:
                            self.nonmodal_lang_docs += 1
                    with self._lock:
                        self.subset_accepted[sp.name] += 1
                    accepted_in_turn += 1
                    if accepted_in_turn >= 12:
                        hit_eof = False
                        break

                if hit_eof:
                    gens.pop(key, None)
                    pass_ctrs[key] = int(pass_ctrs.get(key, 0)) + 1
        finally:
            for g in list(gens.values()):
                try:
                    g.close()
                except Exception:
                    pass

    def pop_bin_ex(self, T: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, int]]:
        """Non-blocking assembly of one `T`-token bin `(ids_i64, cats_u8, elig_bool, pos_end)`."""
        T = int(T)
        raw_warm = (T // 8) if self.ctx_warmup < 0 else self.ctx_warmup
        warm = min(max(0, raw_warm), T // 4)
        picked_segs = []
        rem = T
        with self._lock:
            n_avail = len(self._docs)
            if n_avail < 8:
                return None
            for _ in range(min(12, n_avail)):
                if rem < 64:
                    break
                idx = int(self._pack_rng.integers(0, n_avail))
                if self._docs[idx][5] > 0 and n_avail >= 16:
                    idx2 = int(self._pack_rng.integers(0, n_avail))
                    if self._docs[idx2][5] < self._docs[idx][5]:
                        idx = idx2
                d = self._docs[idx]
                d[5] += 1
                ids_arr, cats_u8, keep_m = d[0], d[1], d[2]
                doc_len = len(ids_arr)
                if doc_len <= rem:
                    picked_segs.append((ids_arr, cats_u8, keep_m, 0, doc_len, False))
                    rem -= doc_len
                else:
                    if len(picked_segs) == 0:
                        max_start = doc_len - T
                        if max_start <= 0:
                            a_lo = 0
                        elif self.prop_prefix > 0.0 and float(self._pack_rng.random()) < self.prop_prefix:
                            a_lo = 0
                        elif self.extra_argdense_k >= 2 and len(d) >= 7 and d[6] is not None:
                            blk_cs = d[6]
                            max_b = len(blk_cs) - 1
                            S_ex = max(1, T // 2)
                            n_win_ex = min(24, max(2, (max_start + S_ex - 1) // S_ex + 1))
                            cands_lo = []
                            vals_ex = []
                            p_ex = 2.0 if self.extra_argdense_k >= 3 else 1.4
                            for w_i in range(n_win_ex):
                                if w_i == 0:
                                    c_lo = 0
                                elif w_i == n_win_ex - 1:
                                    c_lo = max_start
                                else:
                                    base_c = int(round(w_i * max_start / float(n_win_ex - 1)))
                                    jit = int(self._pack_rng.integers(-min(256, S_ex // 4), min(256, S_ex // 4) + 1))
                                    c_lo = min(max_start, max(1, base_c + jit))
                                sf = warm if c_lo > 0 else 0
                                b0 = min(max_b, (c_lo + sf) >> 8)
                                b1 = min(max_b, (c_lo + T + 255) >> 8)
                                cnt = max(0, int(blk_cs[b1] - blk_cs[b0]))
                                cands_lo.append(c_lo)
                                vals_ex.append(float(cnt) ** p_ex)
                            tot_ex = sum(vals_ex)
                            if tot_ex <= 0.0:
                                a_lo = int(self._pack_rng.integers(0, max_start + 1))
                            else:
                                fl_ex = 0.02 * (tot_ex / float(len(vals_ex))) + 1e-9
                                ws_ex = [v + fl_ex for v in vals_ex]
                                sum_ws = sum(ws_ex)
                                fp_h = ((int(d[4]) ^ (idx * 2654435761)) & 0xFFFFFFFF) / 4294967296.0
                                u_ex = ((fp_h + float(d[5]) * 0.6180339887498949) % 1.0) * sum_ws
                                acc_ex = 0.0
                                a_lo = cands_lo[-1]
                                for c_lo, w_ex in zip(cands_lo, ws_ex):
                                    acc_ex += w_ex
                                    if u_ex <= acc_ex:
                                        a_lo = c_lo
                                        break
                        else:
                            a_lo = int(self._pack_rng.integers(0, max_start + 1))
                        picked_segs.append((ids_arr, cats_u8, keep_m, a_lo, a_lo + T, a_lo > 0))
                        rem = 0
                    break

        if not picked_segs:
            return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        for ids_arr, cats_u8, keep_m, a_lo, a_hi, is_mid_slice in picked_segs:
            L = a_hi - a_lo
            ids[pos : pos + L] = ids_arr[a_lo:a_hi]
            elig[pos : pos + L] = True if keep_m is None else keep_m[a_lo:a_hi]
            if is_mid_slice and warm > 0:
                elig[pos : pos + min(L, warm)] = False
            if self.orphan_damp and is_mid_slice and self.orphan_prefix > 0:
                c_seg = np.array(cats_u8[a_lo:a_hi], dtype=np.uint8, copy=True)
                damp_end = min(L, self.orphan_prefix)
                pre = c_seg[:damp_end]
                pre[pre == 7] = 9
                cats[pos : pos + L] = c_seg
            else:
                cats[pos : pos + L] = cats_u8[a_lo:a_hi]
            pos += L

        _pad_tail_2048_local(ids, pos, T, self.eos_id)
        self.sampled_bins += 1
        return ids, cats, elig, pos

    def pop_bin(self, T: int) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Non-blocking assembly of one `T`-token bin `(ids_i64, cats_u8, elig_bool)` from the per-rank reservoir."""
        res = self.pop_bin_ex(T)
        return None if res is None else (res[0], res[1], res[2])


class USTExtraCurriculumAdapter:
    """Pass-gated + `E_proj`-scaled curriculum adapter bridging `ExtraStreamEngine` (`UST-13`) to `StageLoader`."""

    def __init__(
        self,
        engine: ExtraStreamEngine,
        p_plateau: float = 0.36,
        mid_start: float = 0.58,
        cool_start: float = 0.76,
        cool_p: float = 0.0,
        extra_role_gate: bool = True,
        rank: int = 0,
        seed: int = 0,
        min_pass: float = 0.80,
        ramp_passes: float = 0.20,
        p_max: float = 0.52,
    ):
        self.engine = engine
        self.p_plateau = max(0.0, min(0.95, float(p_plateau)))
        self.mid_start = float(mid_start)
        self.cool_start = max(self.mid_start + 1e-4, float(cool_start))
        self.cool_p = max(0.0, min(0.95, float(cool_p)))
        self.extra_role_gate = bool(extra_role_gate)
        self.min_pass = max(0.0, float(min_pass))
        self.ramp_passes = max(1e-4, float(ramp_passes))
        self.p_max = max(self.p_plateau, min(0.90, float(p_max)))
        self.enabled = bool(len(engine.specs) > 0 and (self.p_plateau > 0.0 or self.cool_p > 0.0))
        self._t_frac = 0.0
        self._pass_est = 0.0
        self._proj_passes = 0.0
        self._stopped = False
        self._mix_rng = np.random.default_rng((int(seed), 77113, int(rank)))
        self.toks_train = 0
        self.toks_extra = 0
        self.bins_train = 0
        self.bins_extra = 0

    def effective_plateau_p(self) -> float:
        if self._proj_passes > 0.10 and self.p_plateau > 0.0:
            sc = min(1.45, max(0.85, math.sqrt(self._proj_passes / 1.60)))
            return min(self.p_max, self.p_plateau * sc)
        return self.p_plateau

    def current_p(self) -> float:
        if not self.enabled or self._stopped:
            return 0.0
        tf = self._t_frac
        if tf >= self.cool_start:
            return self.cool_p
        p_eff = self.effective_plateau_p()
        if tf <= self.mid_start:
            base_p = p_eff
        else:
            prog = min(1.0, max(0.0, (tf - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)))
            base_p = p_eff + (self.cool_p - p_eff) * prog
        if self.min_pass <= 0.0:
            return base_p
        if self._pass_est <= self.min_pass:
            return 0.0
        g_pass = min(1.0, (self._pass_est - self.min_pass) / self.ramp_passes)
        return base_p * g_pass

    def _sync_engine_state(self) -> None:
        if not self.enabled or self._stopped:
            return
        if self._t_frac >= self.cool_start and self.cool_p <= 0.0:
            self.stop()
            return
        p_now = self.current_p()
        if p_now > 0.0:
            self.engine.set_paused(False)
        else:
            warm_target = min(96, self.engine.max_reservoir_docs)
            self.engine.set_paused(self.engine.reservoir_size() >= warm_target)

    def set_progress(self, t_frac: float, pass_est: float, proj_passes: float = 0.0) -> None:
        self._t_frac = float(t_frac)
        self._pass_est = float(pass_est)
        self._proj_passes = float(proj_passes)
        self._sync_engine_state()

    def set_t_frac(self, t_frac: float) -> None:
        self._t_frac = float(t_frac)
        self._sync_engine_state()

    def start(self) -> None:
        if self.enabled and not self._stopped:
            self._sync_engine_state()

    def stop(self) -> None:
        if not self._stopped:
            self._stopped = True
            self.engine.stop()

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        T = int(T)
        p_now = self.current_p()
        if p_now <= 0.0 or float(self._mix_rng.random()) >= p_now:
            self.toks_train += T
            self.bins_train += 1
            return "train", None
        popped = self.engine.pop_bin_ex(T)
        if popped is None:
            self.toks_train += T
            self.bins_train += 1
            return "train", None
        ids, cats, elig, pos_end = popped
        cats_in = np.full(T, 1, dtype=np.uint8)
        if pos_end > 0:
            cats_in[:pos_end] = cats[:pos_end]
        cats_out = (cats + 10).astype(np.uint8) if self.extra_role_gate else cats
        abs_blk = np.full(T, -1, dtype=np.int32)
        self.toks_extra += T
        self.bins_extra += 1
        return "ust13", (ids, cats_out, elig, cats_in, abs_blk)

    def stats(self) -> dict:
        st = self.engine.stats_dict()
        tot_b = max(1, self.bins_train + self.bins_extra)
        st.update({
            "toks_train": int(self.toks_train),
            "toks_extra": int(self.toks_extra),
            "bins_train": int(self.bins_train),
            "bins_extra": int(self.bins_extra),
            "extra_bin_frac": round(float(self.bins_extra) / float(tot_b), 4),
            "n_subsets": len(self.engine.specs),
            "subsets": [sp.name for sp in self.engine.specs],
        })
        return st


class InklingExtraLoader:
    """Trunk-agnostic drop-in replacement for `Loader` in `Inkling 2 Mini` (`/opt/start/inkling_ref/`).

    Matches `Loader.next(device) -> (ids_flat, cu_seqlens, max_seqlen)` while exposing:
      - `self.uniq`: unique token IDs in the global step for sparse embedding gradient all-reduce, and
      - `self.loss_mask`: `[B_local * (T - 1)]` float32 next-token loss weight vector masking unmapped
        `<tool_call>` spans (`elig == False`) and weighting assistant/tool-arg targets cleanly.
    """

    def __init__(
        self,
        toks: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        doc_boundaries_fn,
        extra_eng: Optional[ExtraStreamEngine] = None,
        extra_p_ref: Optional[List[float]] = None,
        cat_weight_lut: Optional[np.ndarray] = None,
        start_step: int = 0,
    ):
        self.toks, self.T = toks, int(T)
        self.n = max(1, len(toks) // self.T)
        rng = np.random.default_rng(data_seed)
        while True:
            a = int(rng.integers(1, max(2, self.n)))
            if math.gcd(a, self.n) == 1:
                break
        self.a, self.b = a, int(rng.integers(0, self.n))
        self.B, self.bl = int(B), max(1, int(B) // max(1, int(world)))
        self.rank, self.world = int(rank), max(1, int(world))
        self.lo = self.rank * self.bl
        self.doc_boundaries_fn = doc_boundaries_fn
        self.extra_eng = extra_eng
        self.extra_p_ref = extra_p_ref if extra_p_ref is not None else [0.0]
        # Default category weights (`0:dead=0.0`, `1..3:ctx/think=0.25`, `4..9:reply/tool_args=1.0`, `9:orphan=0.35`)
        if cat_weight_lut is None:
            self.cat_lut = np.array(
                [0.0, 0.05, 0.05, 0.25, 0.50, 0.75, 1.0, 1.0, 0.25, 0.35], dtype=np.float32
            )
        else:
            self.cat_lut = np.asarray(cat_weight_lut, dtype=np.float32)
        self._mix_rng = np.random.default_rng(data_seed + 5150 + self.rank * 997)
        self.q: queue.Queue = queue.Queue(maxsize=4)
        self.step = int(start_step)
        self._stop_evt = threading.Event()
        self.uniq: Optional[torch.Tensor] = None
        self.loss_mask: Optional[torch.Tensor] = None
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stop_evt.set()

    def _primary_window(self, i: int) -> np.ndarray:
        w = (self.a * (i % self.n) + self.b) % self.n
        return np.asarray(self.toks[w * self.T : (w + 1) * self.T], dtype=np.int64)

    def _run(self) -> None:
        s = self.step
        while not self._stop_evt.is_set():
            p_ex = float(self.extra_p_ref[0]) if self.extra_eng is not None else 0.0
            loc_ids = []
            loc_w = []
            for j in range(self.bl):
                use_ex = (
                    self.extra_eng is not None
                    and p_ex > 0.0
                    and float(self._mix_rng.random()) < p_ex
                )
                popped = self.extra_eng.pop_bin(self.T) if use_ex else None
                if popped is not None:
                    ids_j, cats_j, elig_j = popped
                    # Next-token targets at `1..T-1`
                    w_j = np.where(elig_j[1:], self.cat_lut[np.minimum(cats_j[1:], len(self.cat_lut) - 1)], 0.0)
                else:
                    ids_j = self._primary_window(s * self.B + self.lo + j)
                    w_j = np.ones(self.T - 1, dtype=np.float32)
                loc_ids.append(ids_j)
                loc_w.append(w_j.astype(np.float32, copy=False))
            ids_np = np.stack(loc_ids)
            w_np = np.concatenate(loc_w)
            uniq_t = torch.from_numpy(np.unique(ids_np))
            t = torch.from_numpy(ids_np)
            cu, mx = self.doc_boundaries_fn(t)
            w_t = torch.from_numpy(w_np)
            if torch.cuda.is_available():
                item = (t.flatten().pin_memory(), cu.pin_memory(), mx, uniq_t.pin_memory(), w_t.pin_memory())
            else:
                item = (t.flatten(), cu, mx, uniq_t, w_t)
            self.q.put(item)
            s += 1

    def next(self, device) -> Tuple[torch.Tensor, torch.Tensor, int]:
        ids, cu, mx, uniq, w_t = self.q.get()
        self.uniq = uniq.to(device, non_blocking=True)
        self.loss_mask = w_t.to(device, non_blocking=True)
        return ids.to(device, non_blocking=True), cu.to(device, non_blocking=True), mx


def choose_adaptive_p_extra_peak(
    primary_active_tokens: int,
    step_budget_s: float,
    est_tok_per_s: float = 730_000.0,
    max_primary_passes: float = 3.50,
    explicit_p_max: float = -1.0,
    anneal_start: float = 0.62,
    anneal_end: float = 0.82,
) -> float:
    """Compute peak `extra/` bin fraction as a continuous function of primary corpus size & wall budget."""
    if explicit_p_max >= 0.0:
        return float(min(0.85, max(0.0, explicit_p_max)))
    if not math.isfinite(step_budget_s) or step_budget_s <= 0.0 or primary_active_tokens <= 0:
        return 0.35
    total_est_toks = max(1.0, float(step_budget_s) * float(est_tok_per_s))
    eff_tier_a_toks = max(1.0, 0.75 * float(primary_active_tokens))
    eff_passes = total_est_toks / eff_tier_a_toks
    if eff_passes <= 0.50:
        return 0.0
    if eff_passes < 1.15:
        return float(0.28 * (eff_passes - 0.50) / 0.65)
    primary_cap = float(max_primary_passes) * float(primary_active_tokens)
    raw_shortfall = max(0.0, 1.0 - (primary_cap / total_est_toks))
    eff_area = max(0.25, 0.5 * (float(anneal_start) + float(anneal_end)))
    if raw_shortfall <= 0.02:
        return 0.28
    p_peak = raw_shortfall / eff_area
    return float(min(0.55, max(0.28, p_peak)))


def compute_extra_p_schedule(
    t_frac: float,
    p_peak: float,
    anneal_start: float = 0.72,
    anneal_end: float = 0.92,
) -> float:
    """Hold `p_peak` during trunk learning, then linearly anneal to `0.0` so final SWA/cooldown sees 100% primary."""
    if p_peak <= 0.0 or t_frac >= anneal_end:
        return 0.0
    if t_frac <= anneal_start:
        return float(p_peak)
    span = max(1e-6, float(anneal_end) - float(anneal_start))
    return float(p_peak) * max(0.0, 1.0 - (float(t_frac) - float(anneal_start)) / span)
