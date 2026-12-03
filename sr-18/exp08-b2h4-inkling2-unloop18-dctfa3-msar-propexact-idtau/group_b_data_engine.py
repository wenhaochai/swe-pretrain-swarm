"""Trunk-agnostic, zero-hardcoding Group B Data Engine v3 (`UST-13` + Post-UST DSIR + `Anti-Loop(k=3)`).

Complies strictly with README.md §1.2 and Owner Step-3 Data Directives (2026-12-02 14:30/15:10/15:40 UTC):
  - Strictly train-split-only data access.
  - Zero hardcoded subset names, repository names, language names, tool names, argument names,
    subcommand names, workspace paths, observation headers, EOF sentinels, or split-specific
    byte/token offsets. Every rule is a pure runtime function of `--data`.
  - Strictly linear-time `O(N)` `str.find` block parsing (zero `.*?` `re.DOTALL` backtracking on multi-MB trajectories).
  - Universal Schema & Gutter Transduction (`UST-13`) across single-call and parallel multi-call turns
    (`_iter_turn_batches`), mapping structurally isomorphic `exec`, `term`, `view`, `edit`, and `create`
    tools + numbered `<tool_response>` gutters into the runtime-discovered `/data/train` conventions,
    while masking unmapped auxiliary calls and `>= k` identical `<tool_call>` retry loops (`cat=10`, `w=0.0`).
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import math
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np


_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT = "<|eot_id|>"
_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"
_TH_OPEN = "<think>"
_TH_CLOSE = "</think>"

_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")
# Generic root-anchored POSIX mount inside user/assistant turns & tool calls (excludes XML tags, URLs, & OS dirs)
_RE_GENERIC_MOUNT = re.compile(
    r"(?<![A-Za-z0-9_<./-])(/(?!(?:usr|bin|sbin|etc|lib|lib64|tmp|var|opt|dev|proc|sys|root|home|run)\b)[a-z][a-z0-9_-]{2,20})(?:/([A-Za-z0-9._-]+))?"
)
_RE_EXT_HINT = re.compile(r"\.([a-zA-Z0-9]{1,6})(?=[\s\"'`:),]|$)")
_RE_OBS_HDR = re.compile(r"^([A-Z][A-Z0-9_]{3,24}:\n)")
_RE_EOF_SENTINEL = re.compile(r"\b([A-Z][A-Z0-9_]{20,})\b")
_RE_PATH_LIKE = re.compile(r"^(?:/|\./|\.\./|[A-Za-z0-9_.-]+/)[A-Za-z0-9_./-]+$")
_RE_TRUNC_LINE = re.compile(r"(?:^|\n)(\[\.\.\.[^\n]{3,120}\.\.\.\])(?=\n|$)")

# Numbered `<tool_response>` gutter styles (pure punctuation geometry, zero hardcoded words)
_VIEW_STYLE_RES = {
    "native_catn": re.compile(r"^ *(\d+)\t(.*)$"),
    "arrow": re.compile(r"^ *(\d+)\s*(?:→|->)\s?(.*)$"),
    "pipe": re.compile(r"^ *(\d+)\s*\|\s?(.*)$"),
    "colon": re.compile(r"^ *(\d+):\s?(.*)$"),
}

_DSIR_BINS = 4096


def _accum_3gram_bytes(raw_b: bytes, counts: np.ndarray) -> None:
    """Vectorized 4096-bin polynomial rolling byte 3-gram accumulator."""
    n = len(raw_b)
    if n < 3:
        return
    arr = np.frombuffer(raw_b, dtype=np.uint8).astype(np.int64)
    h = ((arr[:-2] * 131 + arr[1:-1]) * 131 + arr[2:]) & (_DSIR_BINS - 1)
    counts += np.bincount(h, minlength=_DSIR_BINS)


def _score_3gram_ll(s: str, log_p: Sequence[float]) -> float:
    raw_b = s.encode("utf-8", errors="ignore")[:512]
    n = len(raw_b)
    if n < 3 or not log_p:
        return -8.3
    arr = np.frombuffer(raw_b, dtype=np.uint8).astype(np.int64)
    h = ((arr[:-2] * 131 + arr[1:-1]) * 131 + arr[2:]) & (_DSIR_BINS - 1)
    lp = np.asarray(log_p, dtype=np.float32)
    return float(lp[h].mean())


def _accum_assistant_dsir_3grams(txt: str, counts: np.ndarray) -> None:
    """Accumulate assistant-turn byte 3-grams (capped to 32 KB after `</system>`) for post-UST DSIR KL."""
    sp = _extract_system_span(txt)
    bs = sp[1] if sp is not None else 0
    lim = min(len(txt), bs + 32768)
    for t0, t1 in _iter_tag_bodies(txt, _ASST_HDR, _EOT, bs, lim):
        _accum_3gram_bytes(txt[t0:t1].encode("utf-8", errors="ignore")[:4096], counts)


def _looks_like_concrete_file_path(s: str) -> bool:
    if not s or len(s) > 320 or "\n" in s or " " in s.strip() or "://" in s[:16]:
        return False
    st = s.strip()
    if _RE_PATH_LIKE.match(st):
        return True
    # Bare filename with extension (`setup.py`, `Cargo.toml`)
    if "." in st and "/" not in st and 3 <= len(st) <= 80:
        base, ext = st.rsplit(".", 1)
        if base and ext.isalnum() and 1 <= len(ext) <= 8 and base.replace("_", "").replace("-", "").replace(".", "").isalnum():
            return True
    return False


def _detect_view_style_and_span(tr_body: str) -> Tuple[str, int, int, int]:
    """Detect numbered file-view gutter style (`native_catn`, `arrow`, `pipe`, `colon`) and `(count, first_ln, last_ln)`."""
    s = tr_body.strip("\n")
    if not s:
        return ("", 0, 0, 0)
    lines = s.splitlines()
    if not lines:
        return ("", 0, 0, 0)
    # Allow optional 1-line header preamble (`Here's the result of running cat -n ...`)
    sample = lines[:40]
    best_style = ""
    best_cnt = 0
    best_rx = None
    start_idx = 0
    for st_name, rx in _VIEW_STYLE_RES.items():
        off = -1
        for cand_off in range(min(6, len(sample))):
            if rx.match(sample[cand_off]):
                off = cand_off
                break
        if off < 0:
            continue
        cnt = 0
        prev_no = None
        contiguous = True
        for ln in sample[off:off + 24]:
            m = rx.match(ln)
            if not m:
                break
            no = int(m.group(1))
            if prev_no is not None and no != prev_no + 1:
                contiguous = False
                break
            prev_no = no
            cnt += 1
        if contiguous and cnt > best_cnt and (cnt >= 2 or (cnt == 1 and len(lines) <= off + 3 and st_name != "colon")):
            best_style = st_name
            best_cnt = cnt
            best_rx = rx
            start_idx = off
    if not best_style or best_rx is None:
        return ("", 0, 0, 0)
    first_no = 0
    last_no = 0
    for ln in lines[start_idx:start_idx + 8]:
        m = best_rx.match(ln)
        if m:
            first_no = int(m.group(1))
            break
    for ln in reversed(lines[start_idx:][-24:]):
        m = best_rx.match(ln)
        if m:
            last_no = int(m.group(1))
            break
    return (best_style, best_cnt, first_no, last_no)


def _transduce_view_response(
    tr_body: str,
    src_style: str,
    file_path: str,
    hdr_tpl: str,
    gutter_w: int,
) -> str:
    """Convert foreign numbered `<tool_response>` lines (and XML wrappers) into primary `cat -n` tab gutter format."""
    rx = _VIEW_STYLE_RES.get(src_style) or _VIEW_STYLE_RES["native_catn"]
    lead_nl = "\n" if tr_body.startswith("\n") else ""
    trail_nl = "\n" if tr_body.endswith("\n") else ""
    core = tr_body.strip("\n")
    if not core:
        return tr_body
    lines = core.splitlines()
    start_idx = -1
    for cand_off in range(min(6, len(lines))):
        if rx.match(lines[cand_off]):
            start_idx = cand_off
            break
    if start_idx < 0:
        return tr_body

    # Drop trailing XML closing tags / EOF summary lines after the numbered block
    end_idx = len(lines)
    while end_idx > start_idx + 1:
        tail_s = lines[end_idx - 1].strip()
        if not tail_s or (tail_s.startswith("</") and tail_s.endswith(">")) or (tail_s.startswith("(") and tail_s.endswith(")")):
            end_idx -= 1
        else:
            break

    out_lines: List[str] = []
    has_prim_hdr = (
        start_idx == 1
        and not (lines[0].lstrip().startswith("<") and lines[0].rstrip().endswith(">"))
    )
    if has_prim_hdr:
        out_lines.append(lines[0])
    elif hdr_tpl and file_path:
        out_lines.append(hdr_tpl.replace("{path}", file_path))

    converted = 0
    w = max(1, int(gutter_w))
    for ln in lines[start_idx:end_idx]:
        m = rx.match(ln)
        if m:
            out_lines.append(f"{int(m.group(1)):>{w}d}\t{m.group(2)}")
            converted += 1
        else:
            out_lines.append(ln)
    if converted == 0:
        return tr_body
    return lead_nl + "\n".join(out_lines) + trail_nl


def _extract_system_span(txt: str, max_end: int = 131072) -> Optional[Tuple[int, int]]:
    """Linear-time `O(1)` extraction of `(start, end)` of `<|start_header_id|>system...<|eot_id|>`."""
    i = txt.find(_SYS_HDR, 0, max_end)
    if i < 0:
        return None
    j = txt.find(_EOT, i + len(_SYS_HDR), max_end)
    if j < 0:
        return None
    return (i, j + len(_EOT))


def _iter_tag_bodies(txt: str, open_tag: str, close_tag: str, start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, int]]:
    """Strictly `O(N)` non-backtracking iterator yielding `(body_start, body_end)` inside `open_tag ... close_tag`."""
    lim = len(txt) if end is None else min(len(txt), end)
    pos = start
    olen = len(open_tag)
    clen = len(close_tag)
    while pos < lim:
        i = txt.find(open_tag, pos, lim)
        if i < 0:
            break
        b0 = i + olen
        j = txt.find(close_tag, b0, lim)
        if j < 0:
            break
        yield (b0, j)
        pos = j + clen


def _iter_turn_batches(
    txt: str, start: int = 0, end: Optional[int] = None
) -> Iterator[Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, int, int]]]]:
    """Yield `(batch_tcs, batch_trs)` pairing each assistant turn's `<tool_call>`s (single or parallel) with following `<tool_response>`s.

    `batch_tcs`: list of `(tc_tag_start, tc_tag_end, tc_body_stripped)`
    `batch_trs`: list of `(tr_tag_start, tr_body_start, tr_body_end, tr_tag_end)`
    """
    lim = len(txt) if end is None else min(len(txt), end)
    pos = start
    alen = len(_ASST_HDR)
    elen = len(_EOT)
    tcl_o, tcl_c = len(_TC_OPEN), len(_TC_CLOSE)
    trl_o, trl_c = len(_TR_OPEN), len(_TR_CLOSE)
    while pos < lim:
        a0 = txt.find(_ASST_HDR, pos, lim)
        if a0 < 0:
            break
        ab0 = a0 + alen
        ae0 = txt.find(_EOT, ab0, lim)
        if ae0 < 0:
            break
        next_a0 = txt.find(_ASST_HDR, ae0 + elen, lim)
        tr_win_end = lim if next_a0 < 0 else next_a0

        # Collect `<tool_call>` blocks inside `[ab0, ae0]` skipping `<think>...</think>`
        tcs: List[Tuple[int, int, str]] = []
        cur = ab0
        while cur < ae0:
            ith = txt.find(_TH_OPEN, cur, ae0)
            itc = txt.find(_TC_OPEN, cur, ae0)
            if itc < 0:
                break
            if ith >= 0 and ith < itc:
                jth = txt.find(_TH_CLOSE, ith + len(_TH_OPEN), ae0)
                if jth < 0:
                    break
                cur = jth + len(_TH_CLOSE)
                continue
            jtc = txt.find(_TC_CLOSE, itc + tcl_o, ae0)
            if jtc < 0:
                break
            tcs.append((itc, jtc + tcl_c, txt[itc + tcl_o:jtc].strip()))
            cur = jtc + tcl_c

        trs: List[Tuple[int, int, int, int]] = []
        if tcs:
            rcur = ae0 + elen
            while rcur < tr_win_end:
                itr = txt.find(_TR_OPEN, rcur, tr_win_end)
                if itr < 0:
                    break
                rbs = itr + trl_o
                jtr = txt.find(_TR_CLOSE, rbs, tr_win_end)
                if jtr < 0:
                    break
                trs.append((itr, rbs, jtr, jtr + trl_c))
                rcur = jtr + trl_c
            yield (tcs, trs)

        pos = next_a0 if next_a0 >= 0 else lim


def _strip_think_fast(sub: str) -> str:
    """Linear-time `O(N)` removal of `<think>...</think>` blocks."""
    if _TH_OPEN not in sub:
        return sub
    out: List[str] = []
    pos = 0
    n = len(sub)
    while pos < n:
        i = sub.find(_TH_OPEN, pos)
        if i < 0:
            out.append(sub[pos:])
            break
        out.append(sub[pos:i])
        j = sub.find(_TH_CLOSE, i + len(_TH_OPEN))
        if j < 0:
            break
        pos = j + len(_TH_CLOSE)
    return "".join(out)


def canon_repo_key(raw: Optional[str]) -> str:
    """Canonicalize repository identifiers across `org/repo`, `path:org__repo__x.y`, and `org_repo`."""
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("/", "_").replace("__", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def format_workspace_dir(doc: dict, ws_root: str, ver_suffix: str = "") -> str:
    """Construct target workspace directory matching primary `/data/train` convention discovered at runtime."""
    if not ws_root:
        return ""
    repo = doc.get("repo") or doc.get("repo_key") or ""
    s = str(repo).strip()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    if "/" in s:
        org, name = s.split("/", 1)
        slug = f"{org}__{name}"
    elif "__" in s:
        slug = s
    elif "_" in s:
        org, name = s.split("_", 1)
        slug = f"{org}__{name}"
    else:
        slug = s or "repo"
    return f"{ws_root}/{slug}{ver_suffix}"


def _canon_stratum_token(raw: str) -> str:
    """Pure structural canonicalization of metadata stratum keys (zero hardcoded language names)."""
    s = raw.strip().lower()
    if s.endswith("script") and len(s) > 6:
        s = s[0] + "s"
    s = s.replace("+", "p")
    while len(s) > 1 and s[-1].isdigit():
        s = s[:-1]
    return s or "other"


def infer_stratum_from_doc(doc: dict, ext_to_stratum: Optional[Dict[str, str]] = None) -> str:
    """Runtime stratum key from metadata `language` or learned `(file_extension -> stratum)` map."""
    lang = doc.get("language")
    if lang and str(lang).strip().lower() not in ("none", "null", "unknown", ""):
        return _canon_stratum_token(str(lang))
    txt = doc.get("text", "")
    if txt:
        exts = collections.Counter(
            m.group(1).lower()
            for m in _RE_EXT_HINT.finditer(txt[:16384])
            if not m.group(1).isdigit()
        )
        if exts:
            if ext_to_stratum:
                for ext, _ in exts.most_common(6):
                    if ext in ext_to_stratum:
                        return ext_to_stratum[ext]
            top = exts.most_common(1)[0][0]
            return f"ext_{top}"
    return "other"


@dataclass
class PrimaryProfile:
    modal_system_block: str
    system_blocks: List[str]
    primary_tools: Dict[str, Set[str]]       # tool_name -> union of observed argument keys
    bash_tool_name: str                      # discovered single-key shell tool on primary
    editor_tool_name: str                    # discovered multi-key file editor tool on primary
    finish_tool_name: str                    # discovered terminal turn tool on primary
    ws_root: str                             # discovered workspace mount root on primary
    ws_ver_suffix: str                       # discovered version suffix on primary
    ext_to_stratum: Dict[str, str]           # runtime learned file-extension -> metadata stratum map
    primary_obs_prefixes: Set[str]           # <tool_response> uppercase prefixes native to primary
    primary_eof_markers: Set[str]            # ALL-CAPS sentinels native to primary
    r2_repos: Set[str]                       # primary repos with >= 1 resolved==1 trajectory
    r1_deficit_repos: Set[str]               # primary repos with 0 resolved==1 trajectories (res0_only)
    all_primary_repos: Set[str]
    stratum_token_share: Dict[str, float]    # P_train(g)
    stratum_res1_share: Dict[str, float]     # fraction of tokens in stratum g with resolved==1
    median_res1_len: float                   # median token/char length of resolved==1 primary trajectories
    # Zero-hardcoding UST-13 subcommand & role keys inferred from primary `/data/train`
    bash_cmd_key: str = ""
    ed_cmd_key: str = ""
    ed_path_key: str = ""
    ed_view_cmd: str = ""
    ed_range_key: str = ""
    ed_edit_cmd: str = ""
    ed_old_key: str = ""
    ed_new_key: str = ""
    ed_create_cmd: str = ""
    ed_content_key: str = ""
    view_hdr_tpl: str = ""
    view_gutter_width: int = 6
    tr_trunc_line: str = "[...]"
    exec_log_p: List[float] = field(default_factory=list)
    dsir_log_p: List[float] = field(default_factory=list)


@dataclass
class ExtraSubsetSignature:
    name: str
    path: str
    admitted: bool
    reject_reason: str
    family: str                              # "native", "twin_multi", "ust_editor", "twin_bash", or "rejected"
    think_rate: float
    single_call_rate: float
    has_resolved_labels: bool
    bash_alias: Optional[str]
    obs_prefix: Optional[str]                # dynamically discovered <tool_response> prefix to strip (or None)
    unwrap_json_response: bool
    foreign_eof_marker: Optional[str]        # dynamically discovered foreign EOF sentinel line/arg (or None)
    rewrite_mount_root: Optional[str]
    swap_system_prompt: bool
    rescued_r1_probe: int
    new_r0_probe: int
    non_dominant_stratum_rate: float
    mixture_weight: float
    ust_rules: Dict[str, List[str]] = field(default_factory=dict)
    view_style: str = "native_catn"
    mapped_tool_share: float = 1.0
    dsir_kl: float = 0.0


def _iter_jsonl_gz_fast(path: str, max_lines: int = 0) -> Iterable[bytes]:
    """Stream lines from `.jsonl.gz` via C `gzip -dc` subprocess outside the Python GIL."""
    proc = None
    try:
        proc = subprocess.Popen(
            ["gzip", "-dc", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        assert proc.stdout is not None
        for i, line in enumerate(proc.stdout):
            if max_lines > 0 and i >= max_lines:
                break
            yield line
    finally:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass


def _fast_header_meta(raw_line: bytes) -> dict:
    """Parse session metadata without decoding the multi-100KB `text` field (~25x faster metadata scan)."""
    idx = raw_line.find(b', "text":')
    if idx < 0:
        idx = raw_line.find(b',"text":')
    if idx > 0:
        try:
            return json.loads(raw_line[:idx] + b"}")
        except Exception:
            pass
    try:
        d = json.loads(raw_line)
        return {k: v for k, v in d.items() if k != "text"}
    except Exception:
        return {}


def discover_primary_profile(
    train_dir: str,
    probe_full_docs: int = 96,
    meta_max_docs: int = 2400,
    holdout_repos: Optional[Set[str]] = None,
    precomputed_meta: Optional[Tuple[Sequence[str], np.ndarray, Sequence[str], np.ndarray]] = None,
    precomputed_sys_blocks: Optional[List[str]] = None,
) -> PrimaryProfile:
    """Discover all primary `/data/train` structural invariants, UST role keys & DSIR statistics at runtime."""
    hold = holdout_repos or set()
    gz_path = os.path.join(train_dir, "sessions.jsonl.gz")
    if not os.path.isfile(gz_path):
        gz_path = os.path.join(train_dir, "traces.jsonl.gz")
    off_path = os.path.join(train_dir, "offsets.npy")
    lens: Optional[np.ndarray] = None
    if os.path.isfile(off_path):
        offs = np.load(off_path)
        lens = (offs[:, 1] - offs[:, 0]).astype(np.float64)

    sys_counter: collections.Counter = collections.Counter()
    tool_arg_keys: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    tool_arities: Dict[str, List[int]] = collections.defaultdict(list)
    tool_counts: collections.Counter = collections.Counter()
    last_tool_counts: collections.Counter = collections.Counter()
    ws_roots: collections.Counter = collections.Counter()
    ver_suffixes: collections.Counter = collections.Counter()
    ext_stratum_cooc: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    obs_hdr_cnt: collections.Counter = collections.Counter()
    eof_cnt: collections.Counter = collections.Counter()
    trunc_line_cnt: collections.Counter = collections.Counter()

    # UST-13 structural schema accumulators
    exec1_by_key: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    exec_cmd_samples: List[Tuple[str, str, str]] = []
    t_path_hits: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    t_val_sets: Dict[str, Dict[str, collections.Counter]] = collections.defaultdict(
        lambda: collections.defaultdict(collections.Counter)
    )
    multi_records: List[Tuple[str, dict, str, str]] = []
    dsir_counts = np.zeros(_DSIR_BINS, dtype=np.int64)

    n_probed = 0
    tot_prim_resps = 0

    for raw in _iter_jsonl_gz_fast(gz_path, max_lines=probe_full_docs):
        try:
            d = json.loads(raw)
        except Exception:
            continue
        if canon_repo_key(d.get("repo") or d.get("repo_key")) in hold:
            continue
        n_probed += 1
        txt = d.get("text", "")
        if not txt:
            continue
        sp_sys = _extract_system_span(txt)
        if sp_sys is not None:
            sys_counter[txt[sp_sys[0]:sp_sys[1]]] += 1
        prim_body_start = sp_sys[1] if sp_sys is not None else 0

        _accum_assistant_dsir_3grams(txt, dsir_counts)

        lang_raw = d.get("language")
        g_doc = _canon_stratum_token(str(lang_raw)) if (lang_raw and str(lang_raw).strip()) else ""
        if g_doc:
            for me in _RE_EXT_HINT.finditer(txt[prim_body_start:prim_body_start + 16384]):
                ext = me.group(1).lower()
                if not ext.isdigit() and ext not in ("json", "md", "txt", "yml", "yaml", "toml", "xml", "lock"):
                    ext_stratum_cooc[ext][g_doc] += 1

        scan_lim = min(len(txt), 262144)
        calls_in_doc: List[str] = []
        for batch_tcs, batch_trs in _iter_turn_batches(txt, 0, scan_lim):
            for b_i, (tc_s, _tc_e, c_raw) in enumerate(batch_tcs):
                try:
                    obj = json.loads(c_raw)
                    nm = str(obj.get("name", ""))
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    if not nm or not isinstance(args, dict):
                        continue
                except Exception:
                    continue

                tool_counts[nm] += 1
                tool_arities[nm].append(len(args))
                for k in args.keys():
                    tool_arg_keys[nm][k] += 1
                calls_in_doc.append(nm)

                tr_body = ""
                if b_i < len(batch_trs):
                    _, rbs, rbe, _ = batch_trs[b_i]
                    tr_body = txt[rbs:rbe]

                if len(args) == 1:
                    k0, v0 = next(iter(args.items()))
                    if isinstance(v0, str) and not _looks_like_concrete_file_path(v0):
                        exec1_by_key[nm][k0] += 1
                        if len(exec_cmd_samples) < 2500:
                            exec_cmd_samples.append((nm, k0, v0))
                elif len(args) >= 2:
                    for k, v in args.items():
                        if isinstance(v, str):
                            if _looks_like_concrete_file_path(v):
                                t_path_hits[nm][k] += 1
                            if len(v) <= 32 and "\n" not in v:
                                t_val_sets[nm][k][v] += 1
                    if len(multi_records) < 2500:
                        multi_records.append((nm, args, txt[:tc_s], tr_body))

        # Check tail of long docs for terminal completion tool
        if len(txt) > scan_lim:
            tail_last = None
            for b0, b1 in _iter_tag_bodies(txt, _TC_OPEN, _TC_CLOSE, max(scan_lim, len(txt) - 16384), len(txt)):
                tail_last = txt[b0:b1].strip()
            if tail_last:
                try:
                    lo = json.loads(tail_last)
                    lnm = str(lo.get("name", ""))
                    if lnm:
                        calls_in_doc.append(lnm)
                        tool_counts[lnm] += 1
                except Exception:
                    pass
        if calls_in_doc:
            last_tool_counts[calls_in_doc[-1]] += 1

        for r0, r1 in _iter_tag_bodies(txt, _TR_OPEN, _TR_CLOSE, 0, scan_lim):
            tot_prim_resps += 1
            body = txt[r0:min(r1, r0 + 512)]
            if body.startswith("\n"):
                body = body[1:]
            mo = _RE_OBS_HDR.match(body)
            if mo:
                obs_hdr_cnt[mo.group(1)] += 1
            for mtr in _RE_TRUNC_LINE.finditer(txt[r0:min(r1, r0 + 16384)]):
                trunc_line_cnt[mtr.group(1)] += 1
        for ms in _RE_EOF_SENTINEL.finditer(txt[-4096:]):
            eof_cnt[ms.group(1)] += 1

        for mw in _RE_GENERIC_MOUNT.finditer(txt[prim_body_start:prim_body_start + 24576]):
            root = mw.group(1)
            sub = mw.group(2) or ""
            ws_roots[root] += 1
            if sub:
                mv = _RE_VER_TAIL.search(sub)
                if mv:
                    ver_suffixes[mv.group(0)] += 1

    modal_sys = sys_counter.most_common(1)[0][0] if sys_counter else ""
    top_sys = list(precomputed_sys_blocks) if precomputed_sys_blocks else [s for s, c in sys_counter.most_common(4) if c >= 2]
    if modal_sys and modal_sys not in top_sys:
        top_sys.insert(0, modal_sys)
    ws_root = ws_roots.most_common(1)[0][0] if ws_roots else ""
    ws_ver = ver_suffixes.most_common(1)[0][0] if ver_suffixes else ""

    ext_to_stratum: Dict[str, str] = {}
    for ext, cnts in ext_stratum_cooc.items():
        top_g, top_c = cnts.most_common(1)[0]
        if top_c >= 3 and top_c / max(sum(cnts.values()), 1) >= 0.60:
            ext_to_stratum[ext] = top_g

    prim_obs = {k for k, c in obs_hdr_cnt.items() if c / max(tot_prim_resps, 1) >= 0.10}
    prim_eof = {k for k, c in eof_cnt.items() if c / max(n_probed, 1) >= 0.10}
    tr_trunc_line = trunc_line_cnt.most_common(1)[0][0] if trunc_line_cnt else "[...]"

    # 1. Primary shell execution tool + command key + 4096-bin 3-gram distribution
    bash_tool = ""
    bash_cmd_key = ""
    best_exec_cnt = 0
    for nm, kcnt in exec1_by_key.items():
        k_top, c_top = kcnt.most_common(1)[0]
        if c_top > best_exec_cnt:
            best_exec_cnt = c_top
            bash_tool = nm
            bash_cmd_key = k_top

    # 2. Primary multi-subcommand file editor tool + subcommand/path keys
    editor_tool = ""
    ed_cmd_key = ""
    ed_path_key = ""
    best_ed_cnt = 0
    tot_tc_all = sum(tool_counts.values())
    for nm, kcnt in tool_arg_keys.items():
        tot_t = tool_counts[nm]
        if tot_t < max(5, int(0.02 * max(1, tot_tc_all))):
            continue
        p_cands = [k for k, c in t_path_hits[nm].items() if c >= 0.80 * tot_t]
        c_cands = [
            k for k, c in kcnt.items()
            if k not in p_cands and c >= 0.88 * tot_t and 2 <= len(t_val_sets[nm][k]) <= 12
        ]
        if p_cands and c_cands and tot_t > best_ed_cnt:
            best_ed_cnt = tot_t
            editor_tool = nm
            ed_path_key = max(p_cands, key=lambda k: t_path_hits[nm][k])
            ed_cmd_key = max(c_cands, key=lambda k: kcnt[k])

    # 3. Primary terminal completion tool (modal final-turn tool distinct from bash & editor)
    finish_tool = ""
    for cand_nm, _cand_c in last_tool_counts.most_common():
        if cand_nm not in (bash_tool, editor_tool):
            finish_tool = cand_nm
            break
    if not finish_tool and last_tool_counts:
        finish_tool = last_tool_counts.most_common(1)[0][0]

    core_tool_keys: Dict[str, Set[str]] = {}
    for nm, tot_c in tool_counts.most_common():
        if tot_c < 2 and nm != finish_tool:
            continue
        core_tool_keys[nm] = {k for k, kc in tool_arg_keys[nm].items() if kc / max(tot_c, 1) >= 0.05}
        if not bash_tool and nm != finish_tool and tot_c >= 5:
            ars = sorted(tool_arities[nm])
            if ars and ars[len(ars) // 2] == 1:
                bash_tool = nm
        elif not editor_tool and nm != finish_tool and tot_c >= 5:
            ars = sorted(tool_arities[nm])
            if ars and ars[len(ars) // 2] >= 2:
                editor_tool = nm

    # 4. Infer primary editor subcommands (`view`, `edit`, `create`) & `cat -n` header/gutter width
    ed_view_cmd, ed_range_key = "", ""
    ed_edit_cmd, ed_old_key, ed_new_key = "", "", ""
    ed_create_cmd, ed_content_key = "", ""
    view_hdr_tpl = ""
    view_gutter_width = 6

    if editor_tool and ed_cmd_key and ed_path_key:
        by_sub: Dict[str, List[Tuple[dict, str, str]]] = collections.defaultdict(list)
        for nm, targs, pref, tr_b in multi_records:
            if nm == editor_tool:
                sc = targs.get(ed_cmd_key)
                if isinstance(sc, str):
                    by_sub[sc].append((targs, pref, tr_b))
        hdr_tpl_counts: collections.Counter = collections.Counter()
        gutter_w_counts: collections.Counter = collections.Counter()
        for sc, recs in by_sub.items():
            n_r = len(recs)
            if n_r < 1:
                continue
            list2_k: collections.Counter = collections.Counter()
            int_k: collections.Counter = collections.Counter()
            str_k: collections.Counter = collections.Counter()
            in_pref_k: collections.Counter = collections.Counter()
            nl_str_k: collections.Counter = collections.Counter()
            n_numbered_tr = 0
            for targs, pref, tr_b in recs:
                if tr_b:
                    st_v, n_ln, _, _ = _detect_view_style_and_span(tr_b)
                    if st_v and n_ln >= 1:
                        n_numbered_tr += 1
                for k, v in targs.items():
                    if k in (ed_cmd_key, ed_path_key):
                        continue
                    if isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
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
            if len(mand_str) == 0 and len(mand_int) == 0 and n_numbered_tr >= max(2, int(0.45 * n_r)) and not ed_view_cmd:
                ed_view_cmd = sc
                if list2_k:
                    ed_range_key = list2_k.most_common(1)[0][0]
                for targs, _, tr_b in recs:
                    if not tr_b:
                        continue
                    tb_clean = tr_b.lstrip("\n")
                    p_val = str(targs.get(ed_path_key, ""))
                    first_nl = tb_clean.find("\n")
                    if first_nl > 0 and p_val and p_val in tb_clean[:first_nl]:
                        hdr_tpl_counts[tb_clean[:first_nl].replace(p_val, "{path}", 1)] += 1
                    for ln_s in tb_clean.splitlines()[1:8]:
                        if "\t" in ln_s:
                            lhs = ln_s.split("\t", 1)[0]
                            if lhs.strip().isdigit():
                                gutter_w_counts[len(lhs)] += 1
                continue
            if len(mand_str) == 2 and not ed_edit_cmd:
                k1, k2 = mand_str[0], mand_str[1]
                r1 = float(in_pref_k[k1]) / float(max(1, str_k[k1]))
                r2 = float(in_pref_k[k2]) / float(max(1, str_k[k2]))
                if abs(r1 - r2) >= 0.15:
                    ed_edit_cmd = sc
                    ed_old_key, ed_new_key = (k1, k2) if r1 > r2 else (k2, k1)
                    continue
            if len(mand_str) == 1 and len(mand_int) == 0 and not ed_create_cmd:
                k1 = mand_str[0]
                if n_r == 1 or float(nl_str_k[k1]) / float(max(1, str_k[k1])) >= 0.15:
                    ed_create_cmd = sc
                    ed_content_key = k1
        if hdr_tpl_counts:
            view_hdr_tpl = hdr_tpl_counts.most_common(1)[0][0]
        if gutter_w_counts:
            view_gutter_width = int(gutter_w_counts.most_common(1)[0][0])

    exec_3g = np.zeros(_DSIR_BINS, dtype=np.int64)
    for nm, k0, v0 in exec_cmd_samples:
        if nm == bash_tool and k0 == bash_cmd_key:
            _accum_3gram_bytes(v0.encode("utf-8", errors="ignore")[:512], exec_3g)
    exec_sm = exec_3g.astype(np.float64) + 0.5
    exec_log_p = [round(float(x), 5) for x in np.log(exec_sm / exec_sm.sum())]

    dsir_sm = dsir_counts.astype(np.float64) + 1.0
    dsir_log_p = [round(float(x), 5) for x in np.log(dsir_sm / dsir_sm.sum())]

    all_repos: Set[str] = set()
    r2_repos: Set[str] = set()
    stratum_tok = collections.defaultdict(lambda: [0.0, 0.0])
    res1_lens: List[float] = []

    if precomputed_meta is not None:
        p_repos, p_res, p_strata, p_lens = precomputed_meta
        for rk_raw, r_val, g, w_len in zip(p_repos, p_res, p_strata, p_lens):
            rk = canon_repo_key(rk_raw)
            if rk in hold:
                continue
            if rk:
                all_repos.add(rk)
            r = 1 if int(r_val) == 1 else 0
            if r == 1 and rk:
                r2_repos.add(rk)
            wl = float(w_len)
            stratum_tok[g][r] += wl
            if r == 1:
                res1_lens.append(wl)
    else:
        for i, raw in enumerate(_iter_jsonl_gz_fast(gz_path, max_lines=meta_max_docs)):
            meta = _fast_header_meta(raw)
            rk = canon_repo_key(meta.get("repo") or meta.get("repo_key"))
            if rk in hold:
                continue
            if rk:
                all_repos.add(rk)
            r = 1 if meta.get("resolved") == 1 else 0
            if r == 1 and rk:
                r2_repos.add(rk)
            g = infer_stratum_from_doc(meta, ext_to_stratum)
            w_len = float(lens[i]) if (lens is not None and i < len(lens)) else float(len(raw))
            stratum_tok[g][r] += w_len
            if r == 1:
                res1_lens.append(w_len)

    r1_deficit_repos = all_repos - r2_repos
    tot_tok = max(sum(v[0] + v[1] for v in stratum_tok.values()), 1.0)
    stratum_share = {g: (v[0] + v[1]) / tot_tok for g, v in stratum_tok.items()}
    stratum_r1 = {g: v[1] / max(v[0] + v[1], 1.0) for g, v in stratum_tok.items()}
    med_r1 = float(np.median(res1_lens)) if res1_lens else 32768.0

    return PrimaryProfile(
        modal_system_block=modal_sys,
        system_blocks=top_sys,
        primary_tools=core_tool_keys,
        bash_tool_name=bash_tool,
        editor_tool_name=editor_tool,
        finish_tool_name=finish_tool,
        ws_root=ws_root,
        ws_ver_suffix=ws_ver,
        ext_to_stratum=ext_to_stratum,
        primary_obs_prefixes=prim_obs,
        primary_eof_markers=prim_eof,
        r2_repos=r2_repos,
        r1_deficit_repos=r1_deficit_repos,
        all_primary_repos=all_repos,
        stratum_token_share=stratum_share,
        stratum_res1_share=stratum_r1,
        median_res1_len=med_r1,
        bash_cmd_key=bash_cmd_key,
        ed_cmd_key=ed_cmd_key,
        ed_path_key=ed_path_key,
        ed_view_cmd=ed_view_cmd,
        ed_range_key=ed_range_key,
        ed_edit_cmd=ed_edit_cmd,
        ed_old_key=ed_old_key,
        ed_new_key=ed_new_key,
        ed_create_cmd=ed_create_cmd,
        ed_content_key=ed_content_key,
        view_hdr_tpl=view_hdr_tpl,
        view_gutter_width=view_gutter_width,
        tr_trunc_line=tr_trunc_line,
        exec_log_p=exec_log_p,
        dsir_log_p=dsir_log_p,
    )


def compute_mposc_doc_weights(
    strata: Sequence[str],
    resolved: np.ndarray,
    doc_lens: np.ndarray,
    primary: PrimaryProfile,
    t_frac: float,
    cd_start: float = 0.75,
    beta_trunk: float = 1.8,
    beta_cooldown: float = 4.2,
    max_within_mult: float = 5.0,
    len_damp_power: float = 0.5,
    keep_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-document sampling probabilities under Margin-Preserving Outcome-Stratified Curriculum (`MP-OSC`)."""
    n = len(resolved)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if keep_mask is None:
        keep_mask = np.ones(n, dtype=bool)

    if t_frac <= cd_start:
        beta = float(beta_trunk)
    else:
        alpha = min(1.0, max(0.0, (t_frac - cd_start) / max(1.0 - cd_start, 1e-6)))
        beta = float(beta_trunk + alpha * (beta_cooldown - beta_trunk))

    med_len = max(float(primary.median_res1_len), 1.0)
    raw = np.zeros(n, dtype=np.float64)
    by_g: Dict[str, List[int]] = collections.defaultdict(list)
    base_mass_by_g: Dict[str, float] = collections.defaultdict(float)

    for i in range(n):
        if not keep_mask[i]:
            continue
        g = strata[i]
        by_g[g].append(i)
        li = max(float(doc_lens[i]), 1.0)
        base_mass_by_g[g] += li
        if int(resolved[i]) == 1:
            raw[i] = beta * li
        else:
            damp = (med_len / max(li, med_len)) ** len_damp_power
            raw[i] = damp * li

    tot_base = max(sum(base_mass_by_g.values()), 1.0)
    probs = np.zeros(n, dtype=np.float64)

    for g, idxs in by_g.items():
        target_g = base_mass_by_g[g] / tot_base
        arr_idx = np.asarray(idxs, dtype=np.int64)
        w_g = raw[arr_idx].copy()
        s_g = w_g.sum()
        if s_g <= 0:
            w_g[:] = 1.0 / len(arr_idx)
        else:
            w_g /= s_g
        base_g = np.maximum(doc_lens[arr_idx].astype(np.float64), 1.0)
        base_g /= base_g.sum()
        cap = max_within_mult * base_g
        excess_mask = w_g > cap
        if np.any(excess_mask) and not np.all(excess_mask):
            capped_sum = cap[excess_mask].sum()
            rem_budget = max(0.0, 1.0 - capped_sum)
            free_sum = w_g[~excess_mask].sum()
            w_g[excess_mask] = cap[excess_mask]
            if free_sum > 0:
                w_g[~excess_mask] *= rem_budget / free_sum
        probs[arr_idx] = target_g * w_g

    tot_p = probs.sum()
    if tot_p > 0:
        probs /= tot_p
    return probs


def _apply_ust_rule(
    rule: Sequence[str],
    targs: dict,
    primary: PrimaryProfile,
) -> Optional[Tuple[str, dict, str]]:
    """Apply a discovered UST rule, returning `(new_tool_name, new_args, view_file_path_or_empty)` or `None`."""
    if not rule:
        return None
    kind = rule[0]
    if kind == "native":
        return None
    if kind == "term":
        if not primary.finish_tool_name:
            return None
        return (primary.finish_tool_name, {}, "")
    if kind == "exec":
        src_k = rule[1] if len(rule) > 1 else ""
        dir_k = rule[2] if len(rule) > 2 else ""
        cmd_v = targs.get(src_k)
        if not isinstance(cmd_v, str) or not primary.bash_tool_name or not primary.bash_cmd_key:
            return None
        if dir_k:
            dv = targs.get(dir_k)
            if isinstance(dv, str):
                dv_s = dv.strip()
                if dv_s and _looks_like_concrete_file_path(dv_s) and not cmd_v.lstrip().startswith("cd "):
                    cmd_v = f"cd {shlex.quote(dv_s)} && {cmd_v}"
        return (primary.bash_tool_name, {primary.bash_cmd_key: cmd_v}, "")
    if not primary.editor_tool_name or not primary.ed_cmd_key or not primary.ed_path_key:
        return None
    if kind == "view":
        pk = rule[1] if len(rule) > 1 else ""
        k1 = rule[2] if len(rule) > 2 else ""
        k2 = rule[3] if len(rule) > 3 else ""
        mode = rule[4] if len(rule) > 4 else "none"
        pv = targs.get(pk)
        if not isinstance(pv, str) or not primary.ed_view_cmd:
            return None
        new_a: dict = {primary.ed_cmd_key: primary.ed_view_cmd, primary.ed_path_key: pv}
        if primary.ed_range_key:
            if mode == "list2":
                rv = targs.get(k1)
                if isinstance(rv, list) and len(rv) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in rv):
                    new_a[primary.ed_range_key] = [int(rv[0]), int(rv[1])]
            elif mode in ("offset_limit", "end_line") and k1:
                v_start = targs.get(k1)
                v_sec = targs.get(k2) if k2 else None
                if isinstance(v_start, int) and not isinstance(v_start, bool):
                    s_ln = max(1, int(v_start))
                    if isinstance(v_sec, int) and not isinstance(v_sec, bool) and v_sec > 0:
                        e_ln = int(v_sec) if mode == "end_line" else (s_ln + int(v_sec) - 1)
                        if e_ln >= s_ln:
                            new_a[primary.ed_range_key] = [s_ln, e_ln]
                    elif s_ln > 1:
                        new_a[primary.ed_range_key] = [s_ln, -1]
        return (primary.editor_tool_name, new_a, pv)
    if kind == "edit":
        pk = rule[1] if len(rule) > 1 else ""
        ok = rule[2] if len(rule) > 2 else ""
        nk = rule[3] if len(rule) > 3 else ""
        pv, ov, nv = targs.get(pk), targs.get(ok), targs.get(nk)
        if (
            not isinstance(pv, str)
            or not isinstance(ov, str)
            or not isinstance(nv, str)
            or not primary.ed_edit_cmd
            or not primary.ed_old_key
            or not primary.ed_new_key
        ):
            return None
        return (
            primary.editor_tool_name,
            {
                primary.ed_cmd_key: primary.ed_edit_cmd,
                primary.ed_path_key: pv,
                primary.ed_old_key: ov,
                primary.ed_new_key: nv,
            },
            "",
        )
    if kind == "create":
        pk = rule[1] if len(rule) > 1 else ""
        ck = rule[2] if len(rule) > 2 else ""
        pv, cv = targs.get(pk), targs.get(ck)
        if (
            not isinstance(pv, str)
            or not isinstance(cv, str)
            or not primary.ed_create_cmd
            or not primary.ed_content_key
        ):
            return None
        return (
            primary.editor_tool_name,
            {
                primary.ed_cmd_key: primary.ed_create_cmd,
                primary.ed_path_key: pv,
                primary.ed_content_key: cv,
            },
            "",
        )
    return None


def discover_extra_subsets(
    extra_root: str,
    primary: PrimaryProfile,
    probe_docs: int = 32,
    meta_scan_docs: int = 600,
    holdout_repos: Optional[Set[str]] = None,
    min_mapped_share: float = 0.75,
) -> List[ExtraSubsetSignature]:
    """Single-pass parallel C `gzip -dc` UST-13 structural discovery across `extra_root/*` (`0` hardcoded names)."""
    hold = holdout_repos or set()
    if not os.path.isdir(extra_root):
        return []

    dominant_stratum = max(primary.stratum_token_share.items(), key=lambda kv: kv[1])[0] if primary.stratum_token_share else ""
    prim_tool_names = set(primary.primary_tools.keys())
    if primary.finish_tool_name:
        prim_tool_names.add(primary.finish_tool_name)
    prim_sys_set = set(primary.system_blocks) if primary.system_blocks else ({primary.modal_system_block} if primary.modal_system_block else set())
    has_dsir_ref = len(primary.dsir_log_p) == _DSIR_BINS
    dsir_ref_lp = np.asarray(primary.dsir_log_p, dtype=np.float64) if has_dsir_ref else None
    dsir_ref_p = np.exp(dsir_ref_lp) if dsir_ref_lp is not None else None

    subdirs = [
        (sub, os.path.join(extra_root, sub, "sessions.jsonl.gz"))
        for sub in sorted(os.listdir(extra_root))
        if os.path.isfile(os.path.join(extra_root, sub, "sessions.jsonl.gz"))
    ]
    if not subdirs:
        return []

    probe_n = max(16, int(probe_docs))
    total_read = max(probe_n, int(meta_scan_docs))

    def _probe_one(item: Tuple[str, str]) -> Optional[ExtraSubsetSignature]:
        sub, gz_path = item
        n_docs = 0
        n_think = 0
        n_has_res = 0
        raw_seen = 0
        raw_think_hits = 0
        tot_turns_with_calls = 0
        single_call_turns = 0
        tot_calls = 0

        tool_counts: collections.Counter = collections.Counter()
        empty_counts: collections.Counter = collections.Counter()
        final_empty_counts: collections.Counter = collections.Counter()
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
        view_tr_hits: collections.Counter = collections.Counter()
        int_pair_limit_votes: Dict[str, int] = collections.defaultdict(int)
        int_pair_end_votes: Dict[str, int] = collections.defaultdict(int)
        int_start_key_votes: Dict[str, Dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
        int_min_val: Dict[str, Dict[str, int]] = collections.defaultdict(dict)

        obs_hdrs: collections.Counter = collections.Counter()
        eof_markers: collections.Counter = collections.Counter()
        json_resp_hits = 0
        tot_resps = 0
        mount_roots: collections.Counter = collections.Counter()
        sys_matches_primary = 0
        sample_docs: List[dict] = []

        rescued_r1: Set[str] = set()
        new_r0: Set[str] = set()
        non_dom = 0
        scanned = 0

        for line_idx, raw in enumerate(_iter_jsonl_gz_fast(gz_path, max_lines=total_read)):
            if line_idx < probe_n:
                raw_seen += 1
                if b"<think>" in raw and b"</think>" in raw:
                    raw_think_hits += 1
                if raw_seen == 8 and raw_think_hits < 4:
                    meta0 = _fast_header_meta(raw)
                    has_r0 = meta0.get("resolved") in (0, 1, True, False)
                    reason0 = f"low_think_rate={raw_think_hits / raw_seen:.2f}" if has_r0 else "no_resolved_supervision"
                    return ExtraSubsetSignature(
                        sub, gz_path, False, reason0, "rejected",
                        raw_think_hits / raw_seen, 0.0, has_r0, None, None, False, None, None, False, 0, 0, 0.0, 0.0
                    )
                try:
                    d = json.loads(raw)
                except Exception:
                    continue
                rk = canon_repo_key(d.get("repo") or d.get("repo_key"))
                if rk in hold:
                    continue
                txt = d.get("text", "")
                if not isinstance(txt, str) or len(txt) < 128:
                    continue
                n_docs += 1
                sp_sys = _extract_system_span(txt)
                body_start = sp_sys[1] if sp_sys is not None else 0
                if len(sample_docs) < 8:
                    sample_docs.append({"text": txt[:body_start + 24576], "repo": d.get("repo"), "repo_key": d.get("repo_key")})
                if d.get("resolved") in (0, 1, True, False):
                    n_has_res += 1
                if _TH_OPEN in txt and _TH_CLOSE in txt:
                    n_think += 1
                if sp_sys is not None and txt[sp_sys[0]:sp_sys[1]] in prim_sys_set:
                    sys_matches_primary += 1

                # Fast early abort if first 10 probed docs lack `<think>` or `resolved` labels
                if n_docs == 10:
                    if (n_has_res / n_docs) < 0.50:
                        return ExtraSubsetSignature(
                            sub, gz_path, False, "no_resolved_supervision", "rejected",
                            n_think / n_docs, 0.0, False, None, None, False, None, None, False, 0, 0, 0.0, 0.0
                        )
                    if (n_think / n_docs) < 0.50:
                        return ExtraSubsetSignature(
                            sub, gz_path, False, f"low_think_rate={n_think / n_docs:.2f}", "rejected",
                            n_think / n_docs, 0.0, True, None, None, False, None, None, False, 0, 0, 0.0, 0.0
                        )

                scan_lim = min(len(txt), 229376)
                last_empty_tool = ""
                last_was_empty = False
                for batch_tcs, batch_trs in _iter_turn_batches(txt, 0, scan_lim):
                    if batch_tcs:
                        tot_turns_with_calls += 1
                        if len(batch_tcs) == 1:
                            single_call_turns += 1
                    for b_i, (tc_s, _tc_e, tc_json) in enumerate(batch_tcs):
                        try:
                            c_obj = json.loads(tc_json)
                            tname = c_obj.get("name")
                            targs = c_obj.get("arguments")
                            if isinstance(targs, str):
                                targs = json.loads(targs)
                            if not isinstance(tname, str) or not isinstance(targs, dict):
                                continue
                        except Exception:
                            continue

                        tot_calls += 1
                        tool_counts[tname] += 1
                        tr_body = ""
                        if b_i < len(batch_trs):
                            _, rbs, rbe, _ = batch_trs[b_i]
                            tr_body = txt[rbs:rbe]

                        if len(targs) == 0:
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
                                        info_lns = [x for x in (ln.strip() for ln in v.splitlines()) if len(x) >= 4][:12]
                                        if info_lns and all(txt.find(x, 0, tc_s) >= 0 for x in info_lns):
                                            in_pref_counts[tname][k] += 1
                                    if "\n" in v:
                                        nl_counts[tname][k] += 1
                                    s_str = v.strip()
                                    if len(s_str) >= 8 and not s_str.startswith("{") and "://" not in s_str[:16] and primary.exec_log_p:
                                        exec_ll_sums[tname][k] += _score_3gram_ll(s_str, primary.exec_log_p)
                                        exec_ll_n[tname][k] += 1
                            elif isinstance(v, int) and not isinstance(v, bool):
                                int_counts[tname][k] += 1
                                prev_m = int_min_val[tname].get(k)
                                int_min_val[tname][k] = v if prev_m is None else min(prev_m, v)
                                cur_ints.append((k, v))
                            elif isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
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

                for r0, r1 in _iter_tag_bodies(txt, _TR_OPEN, _TR_CLOSE, 0, scan_lim):
                    tot_resps += 1
                    body = txt[r0:min(r1, r0 + 512)]
                    if body.startswith("\n"):
                        body = body[1:]
                    mo = _RE_OBS_HDR.match(body)
                    if mo and mo.group(1) not in primary.primary_obs_prefixes:
                        obs_hdrs[mo.group(1)] += 1
                    bs = body.lstrip()
                    if bs.startswith("{"):
                        full_b = txt[r0:r1].strip()
                        if full_b.startswith("{") and full_b.endswith("}") and len(full_b) <= 131072:
                            try:
                                robj = json.loads(full_b)
                                if isinstance(robj, dict) and any(isinstance(v, str) for v in robj.values()) and len(robj) <= 6:
                                    json_resp_hits += 1
                            except Exception:
                                pass

                tail_slice = txt[-32768:]
                last_tc_i = tail_slice.rfind(_TC_OPEN)
                if last_tc_i >= 0:
                    doc_eofs = {
                        ms.group(1)
                        for ms in _RE_EOF_SENTINEL.finditer(tail_slice[last_tc_i:])
                        if ms.group(1) not in primary.primary_eof_markers
                    }
                    for tok_s in doc_eofs:
                        eof_markers[tok_s] += 1

                for mw in _RE_GENERIC_MOUNT.finditer(txt[body_start:body_start + 24576]):
                    mount_roots[mw.group(1)] += 1

                meta = d
            else:
                meta = _fast_header_meta(raw)
                rk = canon_repo_key(meta.get("repo") or meta.get("repo_key"))
                if rk in hold:
                    continue

            scanned += 1
            if meta.get("resolved") == 1 and rk:
                if rk in primary.r1_deficit_repos:
                    rescued_r1.add(rk)
                elif rk not in primary.all_primary_repos:
                    new_r0.add(rk)
            g = infer_stratum_from_doc(meta, primary.ext_to_stratum)
            if g != dominant_stratum and g != "other":
                non_dom += 1

        if n_docs < 4:
            return None

        think_rate = n_think / n_docs
        single_rate = single_call_turns / max(tot_turns_with_calls, 1)
        has_res = (n_has_res / n_docs) >= 0.50

        if not has_res:
            return ExtraSubsetSignature(
                sub, gz_path, False, "no_resolved_supervision", "rejected",
                think_rate, single_rate, has_res, None, None, False, None, None, False, 0, 0, 0.0, 0.0
            )
        if think_rate < 0.85:
            return ExtraSubsetSignature(
                sub, gz_path, False, f"low_think_rate={think_rate:.2f}", "rejected",
                think_rate, single_rate, has_res, None, None, False, None, None, False, 0, 0, 0.0, 0.0
            )

        # Infer zero-hardcoding UST-13 rules per observed tool
        sub_term_cand = ""
        if final_empty_counts:
            tc_cand, tc_cnt = final_empty_counts.most_common(1)[0]
            if tc_cnt >= max(2, int(0.12 * n_docs)):
                sub_term_cand = tc_cand

        ust_rules: Dict[str, List[str]] = {}
        overall_view_styles: collections.Counter = collections.Counter()
        bash_candidates: collections.Counter = collections.Counter()

        for tname, tot in tool_counts.items():
            if tname in prim_tool_names:
                ust_rules[tname] = ["native"]
                if tname == primary.bash_tool_name:
                    bash_candidates[tname] += tot
                for st_k, st_c in view_tr_styles[tname].items():
                    overall_view_styles[st_k] += st_c
                continue

            if tname == sub_term_cand and empty_counts[tname] >= 0.85 * tot and primary.finish_tool_name:
                ust_rules[tname] = ["term"]
                continue

            p_cands = [k for k, c in path_counts[tname].items() if c >= 0.85 * tot]

            # Shell execution tool: mandatory non-path string key matching primary `bash_cmd_key` or shell 3-gram LL
            if not p_cands and primary.bash_tool_name and primary.bash_cmd_key:
                mand_nonpath = [
                    k for k, c in str_counts[tname].items()
                    if c >= 0.90 * tot and path_counts[tname][k] < 0.10 * c
                ]
                best_ek = ""
                best_ll = -99.0
                for k in mand_nonpath:
                    n_e = exec_ll_n[tname][k]
                    mean_ll = (exec_ll_sums[tname][k] / float(n_e)) if n_e >= 3 else -99.0
                    if k == primary.bash_cmd_key and (mean_ll >= -8.5 or tot >= 3):
                        best_ek = k
                        best_ll = max(mean_ll, -7.0)
                        break
                    if n_e >= 3 and mean_ll > best_ll:
                        best_ll = mean_ll
                        best_ek = k
                if best_ek and best_ll >= -7.8:
                    opt_dir_k = ""
                    best_dir_cnt = 0
                    for dk, dc in str_counts[tname].items():
                        if (
                            dk != best_ek
                            and dc >= 2
                            and path_counts[tname][dk] >= 0.80 * dc
                            and nl_counts[tname][dk] == 0
                            and dc > best_dir_cnt
                        ):
                            best_dir_cnt = dc
                            opt_dir_k = dk
                    ust_rules[tname] = ["exec", best_ek, opt_dir_k] if opt_dir_k else ["exec", best_ek]
                    bash_candidates[tname] += tot
                    continue

            # Single-purpose file tools (`view`, `edit`, `create`)
            if len(p_cands) == 1 and primary.editor_tool_name:
                pk = p_cands[0]
                other_mand_str = [k for k, c in str_counts[tname].items() if k != pk and c >= 0.90 * tot]

                # View tool: 0 mandatory extra string args + numbered `<tool_response>` lines
                if len(other_mand_str) == 0 and view_tr_hits[tname] >= max(1, int(0.40 * tot)):
                    l2_cands = [k for k, c in list2_counts[tname].items() if c >= 1]
                    int_cands = [k for k, _ in int_counts[tname].most_common(2)]
                    if l2_cands:
                        ust_rules[tname] = ["view", pk, l2_cands[0], "", "list2"]
                    elif len(int_cands) >= 2:
                        k_a, k_b = int_cands[0], int_cands[1]
                        sv_a = int_start_key_votes[tname].get(k_a, 0)
                        sv_b = int_start_key_votes[tname].get(k_b, 0)
                        if sv_b > sv_a or (
                            sv_b == sv_a and int_min_val[tname].get(k_b, 999) < int_min_val[tname].get(k_a, 999)
                        ):
                            k_a, k_b = k_b, k_a
                        mode_v = "end_line" if int_pair_end_votes[tname] > int_pair_limit_votes[tname] else "offset_limit"
                        ust_rules[tname] = ["view", pk, k_a, k_b, mode_v]
                    elif len(int_cands) == 1:
                        ust_rules[tname] = ["view", pk, int_cands[0], "", "offset_limit"]
                    else:
                        ust_rules[tname] = ["view", pk, "", "", "none"]
                    for st_k, st_c in view_tr_styles[tname].items():
                        overall_view_styles[st_k] += st_c
                    continue

                # Edit tool: 2 mandatory string args with causal prefix asymmetry (`old in prefix`)
                if len(other_mand_str) == 2 and tot >= 2:
                    k1, k2 = other_mand_str[0], other_mand_str[1]
                    r1 = float(in_pref_counts[tname][k1]) / float(max(1, str_counts[tname][k1]))
                    r2 = float(in_pref_counts[tname][k2]) / float(max(1, str_counts[tname][k2]))
                    if max(r1, r2) >= 0.40 and abs(r1 - r2) >= 0.10:
                        ok, nk = (k1, k2) if r1 > r2 else (k2, k1)
                        ust_rules[tname] = ["edit", pk, ok, nk]
                        continue

                # Create/write tool: 1 mandatory multi-line content string arg
                if len(other_mand_str) == 1 and tot >= 1:
                    ck = other_mand_str[0]
                    nl_r = float(nl_counts[tname][ck]) / float(max(1, str_counts[tname][ck]))
                    mean_l = float(len_sums[tname][ck]) / float(max(1, str_counts[tname][ck]))
                    if nl_r >= 0.30 and mean_l >= 32.0:
                        ust_rules[tname] = ["create", pk, ck]
                        continue

        native_share = sum(c for t, c in tool_counts.items() if t in prim_tool_names) / float(max(1, tot_calls))
        mapped_share = sum(c for t, c in tool_counts.items() if t in ust_rules) / float(max(1, tot_calls))
        if mapped_share < min_mapped_share or not bash_candidates:
            return ExtraSubsetSignature(
                sub, gz_path, False, f"low_mapped_share={mapped_share:.2f}", "rejected",
                think_rate, single_rate, has_res, None, None, False, None, None, False,
                0, 0, 0.0, 0.0, ust_rules, "native_catn", mapped_share, 0.0
            )

        bash_alias = bash_candidates.most_common(1)[0][0]
        obs_prefix: Optional[str] = None
        if obs_hdrs:
            top_obs, top_obs_c = obs_hdrs.most_common(1)[0]
            if top_obs_c / max(tot_resps, 1) >= 0.20:
                obs_prefix = top_obs

        foreign_eof: Optional[str] = None
        if eof_markers:
            top_eof, top_eof_c = eof_markers.most_common(1)[0]
            if top_eof_c / max(n_docs, 1) >= 0.50:
                foreign_eof = top_eof

        unwrap_json = (json_resp_hits / max(tot_resps, 1)) >= 0.20
        top_mount = mount_roots.most_common(1)[0][0] if mount_roots else primary.ws_root
        rewrite_mount = top_mount if (top_mount and primary.ws_root and top_mount != primary.ws_root) else None
        swap_sys = (sys_matches_primary / n_docs) < 0.80
        view_style = overall_view_styles.most_common(1)[0][0] if overall_view_styles else "native_catn"

        rule_kinds = {r[0] for r in ust_rules.values()}
        has_native_editor = primary.editor_tool_name in tool_counts and tool_counts[primary.editor_tool_name] >= max(1, int(0.04 * tot_calls))
        if rule_kinds <= {"native"} and native_share >= 0.85 and has_native_editor and obs_prefix is None and rewrite_mount is None:
            family = "native"
        elif has_native_editor and rule_kinds <= {"native", "exec", "term"}:
            family = "twin_multi"
        elif any(k in rule_kinds for k in ("view", "edit", "create")):
            family = "ust_editor"
        else:
            family = "twin_bash"

        tmp_sig = ExtraSubsetSignature(
            name=sub,
            path=gz_path,
            admitted=True,
            reject_reason="",
            family=family,
            think_rate=think_rate,
            single_call_rate=single_rate,
            has_resolved_labels=has_res,
            bash_alias=bash_alias,
            obs_prefix=obs_prefix,
            unwrap_json_response=unwrap_json,
            foreign_eof_marker=foreign_eof,
            rewrite_mount_root=rewrite_mount,
            swap_system_prompt=swap_sys,
            rescued_r1_probe=len(rescued_r1),
            new_r0_probe=len(new_r0),
            non_dominant_stratum_rate=non_dom / max(scanned, 1),
            mixture_weight=1.0,
            ust_rules=ust_rules,
            view_style=view_style,
            mapped_tool_share=mapped_share,
            dsir_kl=0.0,
        )

        # Measure post-UST assistant 3-gram KL(primary || transduced_subset)
        dsir_kl = 0.0
        if dsir_ref_p is not None and dsir_ref_lp is not None and sample_docs:
            sub_3g = np.zeros(_DSIR_BINS, dtype=np.int64)
            for sdoc in sample_docs:
                ntxt = normalize_extra_text(sdoc, tmp_sig, primary)
                _accum_assistant_dsir_3grams(ntxt, sub_3g)
            q_sm = sub_3g.astype(np.float64) + 1.0
            q = q_sm / q_sm.sum()
            dsir_kl = max(0.0, float(np.sum(dsir_ref_p * (dsir_ref_lp - np.log(q)))))

        non_dom_rate = non_dom / max(scanned, 1)
        fam_prior = {
            "native": 1.35,
            "twin_multi": 1.05,
            "ust_editor": 0.78,
            "twin_bash": 0.58,
        }.get(family, 0.58)
        dsir_factor = math.exp(-0.45 * min(2.5, dsir_kl))
        rescue_boost = (
            1.0
            + 0.70 * min(1.0, len(rescued_r1) / 150.0)
            + 0.45 * min(1.0, len(new_r0) / 300.0)
            + 0.55 * non_dom_rate
        )
        tmp_sig.dsir_kl = round(dsir_kl, 4)
        tmp_sig.mixture_weight = float(fam_prior * dsir_factor * rescue_boost)
        return tmp_sig

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(subdirs))) as ex:
        sigs = [r for r in ex.map(_probe_one, subdirs) if r is not None]

    tot_w = sum(s.mixture_weight for s in sigs if s.admitted)
    if tot_w > 0:
        for s in sigs:
            if s.admitted:
                s.mixture_weight /= tot_w
    return sigs


def _unwrap_single_tool_response(
    body: str,
    obs_prefix: Optional[str],
    unwrap_json: bool,
    foreign_eof_marker: Optional[str],
    trunc_line: str = "[...]",
) -> str:
    lead_nl = "\n" if body.startswith("\n") else ""
    out = body[1:] if lead_nl else body
    if obs_prefix and out.startswith(obs_prefix):
        out = out[len(obs_prefix):]
    if unwrap_json:
        s = out.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    if "output" in obj and isinstance(obj["output"], str):
                        out = obj["output"]
                    else:
                        str_items = [(k, v) for k, v in obj.items() if isinstance(v, str) and v]
                        if len(str_items) == 1:
                            out = str_items[0][1]
                        elif len(str_items) >= 2:
                            out = f"\n{trunc_line}\n".join(v for _, v in str_items[:2])
            except Exception:
                pass
    if foreign_eof_marker and foreign_eof_marker in out:
        out = "\n".join(ln for ln in out.splitlines() if foreign_eof_marker not in ln)
    return lead_nl + out


def normalize_extra_text(doc: dict, sig: ExtraSubsetSignature, primary: PrimaryProfile) -> str:
    """Deterministically transduce an admitted `extra/` trajectory into primary `/data/train` conventions in `O(N)`."""
    txt = doc.get("text", "")
    if not txt:
        return ""

    # 1. Canonicalize `<system>` header to primary modal system block when not already a primary system block
    if sig.swap_system_prompt and primary.modal_system_block:
        prim_sys_set = set(primary.system_blocks) if primary.system_blocks else {primary.modal_system_block}
        sp_sys = _extract_system_span(txt)
        if sp_sys is not None and txt[sp_sys[0]:sp_sys[1]] not in prim_sys_set:
            txt = txt[:sp_sys[0]] + primary.modal_system_block + txt[sp_sys[1]:]

    # 2. UST-13 turn-batch `<tool_call>` + `<tool_response>` transduction (single & parallel calls)
    ust_rules = sig.ust_rules or {}
    need_ust_calls = any(r and r[0] != "native" for r in ust_rules.values())
    need_tr_edit = bool(
        sig.obs_prefix
        or sig.unwrap_json_response
        or sig.foreign_eof_marker
        or (sig.view_style and sig.view_style != "native_catn")
    )

    if need_ust_calls or need_tr_edit:
        edits: List[Tuple[int, int, str]] = []
        for batch_tcs, batch_trs in _iter_turn_batches(txt):
            view_paths_by_idx: Dict[int, str] = {}
            for b_i, (tc_s, tc_e, tc_json) in enumerate(batch_tcs):
                if not need_ust_calls:
                    continue
                try:
                    c_obj = json.loads(tc_json)
                    tname = c_obj.get("name")
                    targs = c_obj.get("arguments")
                    was_str_args = isinstance(targs, str)
                    if was_str_args:
                        targs = json.loads(targs)
                    if not isinstance(tname, str) or not isinstance(targs, dict):
                        continue
                except Exception:
                    continue
                rule = ust_rules.get(tname)
                if not rule or rule[0] == "native":
                    continue
                mapped = _apply_ust_rule(rule, targs, primary)
                if mapped is None:
                    continue
                new_nm, new_args, view_path = mapped
                if view_path:
                    view_paths_by_idx[b_i] = view_path
                new_payload = json.dumps({"name": new_nm, "arguments": new_args}, ensure_ascii=False)
                # Preserve surrounding whitespace inside `<tool_call>...</tool_call>`
                raw_inner = txt[tc_s + len(_TC_OPEN):tc_e - len(_TC_CLOSE)]
                lead_ws = "\n" if raw_inner.startswith("\n") else ""
                trail_ws = "\n" if raw_inner.endswith("\n") else ""
                edits.append((tc_s, tc_e, f"{_TC_OPEN}{lead_ws}{new_payload}{trail_ws}{_TC_CLOSE}"))

            for b_i, (tr_s, rbs, rbe, tr_e) in enumerate(batch_trs):
                orig_b = txt[rbs:rbe]
                new_b = orig_b
                if sig.obs_prefix or sig.unwrap_json_response or sig.foreign_eof_marker:
                    new_b = _unwrap_single_tool_response(
                        new_b, sig.obs_prefix, sig.unwrap_json_response, sig.foreign_eof_marker, primary.tr_trunc_line
                    )
                vpath = view_paths_by_idx.get(b_i, "")
                if vpath:
                    new_b = _transduce_view_response(
                        new_b, sig.view_style, vpath, primary.view_hdr_tpl, primary.view_gutter_width
                    )
                if new_b != orig_b:
                    edits.append((tr_s, tr_e, f"{_TR_OPEN}{new_b}{_TR_CLOSE}"))

        if edits:
            edits.sort(key=lambda x: x[0])
            out_parts: List[str] = []
            cur = 0
            for es, ee, rep in edits:
                if es < cur:
                    continue
                out_parts.append(txt[cur:es])
                out_parts.append(rep)
                cur = ee
            out_parts.append(txt[cur:])
            txt = "".join(out_parts)
    elif sig.bash_alias and primary.bash_tool_name and sig.bash_alias != primary.bash_tool_name:
        txt = txt.replace(f'"name": "{sig.bash_alias}"', f'"name": "{primary.bash_tool_name}"')
        txt = txt.replace(f'"name":"{sig.bash_alias}"', f'"name":"{primary.bash_tool_name}"')

    # 3. Canonicalize workspace mount path
    target_ws = format_workspace_dir(doc, primary.ws_root, primary.ws_ver_suffix)
    if target_ws:
        if sig.rewrite_mount_root:
            root_esc = re.escape(sig.rewrite_mount_root)
            txt = re.sub(rf"{root_esc}(?=[^A-Za-z0-9_-]|$)", target_ws, txt)
        elif primary.ws_ver_suffix:
            sp_post = _extract_system_span(txt)
            bs_post = sp_post[1] if sp_post is not None else 0
            if primary.ws_ver_suffix not in txt[bs_post:bs_post + 16384]:
                repo_raw = str(doc.get("repo") or doc.get("repo_key") or "").strip()
                if repo_raw:
                    short = repo_raw.split("/")[-1]
                    if short and primary.ws_root:
                        flat = f"{primary.ws_root}/{short}"
                        if flat in txt:
                            txt = txt.replace(flat, target_ws)

    return txt


def mask_unmapped_and_loop_cats(
    norm_text: str,
    body_ids: np.ndarray,
    cats: np.ndarray,
    pb_lens: Optional[np.ndarray],
    primary: PrimaryProfile,
    bos_offset: int = 1,
    loop_k: int = 3,
) -> np.ndarray:
    """Zero loss weight (`cat=10`) on unmapped foreign `<tool_call>`s and `>= loop_k` repeated identical calls.

    Preserves 100% of causal prefix tokens while preventing gradient updates on non-primary tool names
    or degenerate retry loops (`Anti-Loop(k=3)`).
    """
    if pb_lens is None or len(body_ids) == 0:
        return cats

    allowed_tools = set(primary.primary_tools.keys())
    if primary.finish_tool_name:
        allowed_tools.add(primary.finish_tool_name)
    if primary.bash_tool_name:
        allowed_tools.add(primary.bash_tool_name)
    if primary.editor_tool_name:
        allowed_tools.add(primary.editor_tool_name)

    masked_char_spans: List[Tuple[int, int]] = []
    call_counts: Dict[str, int] = collections.defaultdict(int)
    tcl_o, tcl_c = len(_TC_OPEN), len(_TC_CLOSE)

    for b0, b1 in _iter_tag_bodies(norm_text, _TC_OPEN, _TC_CLOSE):
        tc_s = b0 - tcl_o
        tc_e = b1 + tcl_c
        raw_c = norm_text[b0:b1].strip()
        should_mask = False
        try:
            c_obj = json.loads(raw_c)
            tname = c_obj.get("name")
            targs = c_obj.get("arguments")
            if isinstance(targs, str):
                targs = json.loads(targs)
            if not isinstance(tname, str) or not isinstance(targs, dict):
                should_mask = True
            elif allowed_tools and tname not in allowed_tools:
                should_mask = True
            elif loop_k > 0:
                sig_key = f"{tname}:{json.dumps(targs, sort_keys=True, ensure_ascii=False)}"
                call_counts[sig_key] += 1
                if call_counts[sig_key] >= loop_k:
                    should_mask = True
        except Exception:
            should_mask = True

        if should_mask:
            masked_char_spans.append((tc_s, tc_e))

    if not masked_char_spans:
        return cats

    norm_bytes = norm_text.encode("utf-8")
    lens = pb_lens[np.asarray(body_ids, dtype=np.int64)]
    tok_end = np.cumsum(lens, dtype=np.int64)
    if len(tok_end) == 0 or int(tok_end[-1]) != len(norm_bytes):
        return cats

    tok_start = tok_end - lens
    out_cats = cats.copy()
    c_cur = 0
    b_cur = 0
    n_cats = len(out_cats)
    for cs, ce in masked_char_spans:
        if cs > c_cur:
            b_cur += len(norm_text[c_cur:cs].encode("utf-8"))
            c_cur = cs
        bs = b_cur
        b_cur += len(norm_text[c_cur:ce].encode("utf-8"))
        c_cur = ce
        i0 = int(np.searchsorted(tok_end, bs, side="right")) + bos_offset
        i1 = int(np.searchsorted(tok_start, b_cur, side="left")) + bos_offset
        i0 = max(0, min(n_cats, i0))
        i1 = max(i0, min(n_cats, i1))
        if i1 > i0:
            out_cats[i0:i1] = 10
    return out_cats


# Role categories for standalone tokenizer-agnostic span tagging:
CAT_CONTEXT = 0
CAT_THINK = 1
CAT_REPLY = 2
CAT_TOOL_ENV = 3
CAT_TOOL_ARGS = 4
CAT_EMPTY_ARGS = 10


def extract_char_role_spans(
    text: str,
    mask_empty_args: bool = True,
    foreign_eof_marker: Optional[str] = None,
) -> List[Tuple[int, int, int]]:
    """Strictly `O(N)` `str.find` span tagger returning sorted `(char_start, char_end, cat)` for assistant turns."""
    spans: List[Tuple[int, int, int]] = []
    for t_start, t_end in _iter_tag_bodies(text, _ASST_HDR, _EOT):
        cursor = t_start
        while cursor < t_end:
            i_th = text.find(_TH_OPEN, cursor, t_end)
            i_tc = text.find(_TC_OPEN, cursor, t_end)
            if i_th < 0 and i_tc < 0:
                spans.append((cursor, t_end, CAT_REPLY))
                break
            if i_th >= 0 and (i_tc < 0 or i_th < i_tc):
                if i_th > cursor:
                    spans.append((cursor, i_th, CAT_REPLY))
                j_th = text.find(_TH_CLOSE, i_th + len(_TH_OPEN), t_end)
                if j_th < 0:
                    spans.append((i_th, t_end, CAT_THINK))
                    break
                end_th = j_th + len(_TH_CLOSE)
                spans.append((i_th, end_th, CAT_THINK))
                cursor = end_th
            else:
                if i_tc > cursor:
                    spans.append((cursor, i_tc, CAT_REPLY))
                j_tc = text.find(_TC_CLOSE, i_tc + len(_TC_OPEN), t_end)
                if j_tc < 0:
                    spans.append((i_tc, t_end, CAT_REPLY))
                    break
                end_tc = j_tc + len(_TC_CLOSE)
                k_arg = text.find('"arguments"', i_tc + len(_TC_OPEN), j_tc)
                colon = text.find(":", k_arg + 11, j_tc) if k_arg >= 0 else -1
                outer_brace = text.rfind("}", colon + 1, j_tc) if colon >= 0 else -1
                if colon >= 0 and outer_brace > colon:
                    arg_s = colon + 1
                    while arg_s < outer_brace and text[arg_s].isspace():
                        arg_s += 1
                    arg_e = outer_brace
                    arg_str = text[arg_s:arg_e].strip()
                    is_empty_or_foreign = (
                        arg_str in ("{}", "{ }", "")
                        or (foreign_eof_marker is not None and foreign_eof_marker in arg_str)
                    )
                    spans.append((i_tc, arg_s, CAT_TOOL_ENV))
                    spans.append((
                        arg_s,
                        arg_e,
                        CAT_EMPTY_ARGS if (is_empty_or_foreign and mask_empty_args) else CAT_TOOL_ARGS,
                    ))
                    spans.append((arg_e, end_tc, CAT_TOOL_ENV))
                else:
                    spans.append((i_tc, end_tc, CAT_TOOL_ENV))
                cursor = end_tc
    return spans


def map_char_spans_to_token_weights(
    tok_char_ends: np.ndarray,
    tok_byte_lens: np.ndarray,
    spans: List[Tuple[int, int, int]],
    w_context: float = 0.04,
    w_think: float = 0.18,
    w_reply: float = 0.20,
    w_tool_env: float = 0.55,
    w_tool_args: float = 1.00,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized `O(N_tok + N_spans)` mapping from character role spans to `(token_cats, token_loss_weights)`."""
    n = len(tok_char_ends)
    cats = np.zeros(n, dtype=np.uint8)
    if spans and n > 0:
        starts = np.array([s[0] for s in spans], dtype=np.int64)
        ends = np.array([s[1] for s in spans], dtype=np.int64)
        scats = np.array([s[2] for s in spans], dtype=np.uint8)
        i_s = np.searchsorted(tok_char_ends, starts, side="right")
        i_e = np.searchsorted(tok_char_ends, ends, side="right")
        for a, b, c in zip(i_s, i_e, scats):
            if b > a:
                cats[a:b] = c

    lut = np.zeros(16, dtype=np.float32)
    lut[CAT_CONTEXT] = w_context
    lut[CAT_THINK] = w_think
    lut[CAT_REPLY] = w_reply
    lut[CAT_TOOL_ENV] = w_tool_env
    lut[CAT_TOOL_ARGS] = w_tool_args
    lut[CAT_EMPTY_ARGS] = 0.0

    role_w = lut[cats]
    byte_scale = np.where((cats == CAT_TOOL_ARGS) | (cats == CAT_TOOL_ENV), np.maximum(tok_byte_lens, 1.0), 1.0)
    weights = (role_w * byte_scale).astype(np.float32)
    return cats, weights
