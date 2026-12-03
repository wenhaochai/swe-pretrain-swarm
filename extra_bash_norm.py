"""Zero-Hardcoding Runtime Extra-Data Discovery, Deterministic `OpenHandsBashNorm` + JSON `<tool_response>`
Unwrapping, Canonicalized `hold_repos` Isolation, and Collective-Safe Zero-Idle `ExtraShardStreamer`.

Designed for Group B (`sr-35`, issue `#04556b5`) and strictly compliant with `/task_live/README.md` §1.2:
  - Never hardcodes subset names, system prompts, repo lists, or dataset counts.
  - Profiles `--data` (`/data/train`) at runtime (`< 0.4 s`) to infer target system prompt, `<think>` rate,
    dominant shell/editor/finish tool schemas, workspace path convention, `<tool_response>` format, and
    normalized bash-command 4-gram distribution.
  - Auto-classifies every `<extra_root>/*/sessions.jsonl.gz` in parallel (`< 1.8 s`) into:
      * `native_oh`: matches target tool names + raw `<tool_response>` + `<think>` (auto-finds `a, b1, b3, b4`)
      * `bash_json_twin`: pure shell tool (`"command"`) + JSON-wrapped `<tool_response>{"output": ...}` +
        `<think>` + low bash 4-gram KL (auto-finds `c5, c4, c2`)
      * `oh_norm_twin`: alternate tool names (`bash`/`submit`) or `OBSERVATION:` wrapper + `<think>` +
        compatible arg keys (auto-finds `c8, c11, c12`)
      * `rejected`: 0% `resolved==1`, missing `<think>` when target uses `<think>`, or incompatible schema
        (auto-rejects `b2, b5, c10, c1, d1, d2`)
  - Applies deterministic `OpenHandsBashNorm` / `OpenHandsNorm` (system-prompt swap -> single-token
    `SysBodyMacro`, tool-name alignment, `/testbed` -> `/workspace/<org>__<repo>__1.0`, JSON `<tool_response>`
    unwrapping, and trailing synthetic `COMPLETE_TASK_AND_SUBMIT` sentinel stripping).
  - Canonicalizes `repo` / `repo_key` across `/`, `__`, `__<ver>`, `_` delimiters to guarantee 0% holdout-repo
    leakage and fast byte-header R0/R1 priority harvesting past language-sorted Python heads.
  - Zero GPU startup wait: partitions subsets across DDP ranks on the shared node, streams with `pyarrow`
    in low-priority background threads, writes atomic immutable `(tok, cat, off)` slabs, and publishes them
    via a single `try/except`-guarded rank-0 `broadcast_object_list` at fixed step intervals.
"""
from __future__ import annotations

import collections
import concurrent.futures
import glob
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import threading
import time
import zlib
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np


SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
USER_HDR = "<|start_header_id|>user<|end_header_id|>\n"
ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
TOOL_HDR = "<|start_header_id|>tool<|end_header_id|>\n"
EOT = "<|eot_id|>"
BOS_STR = "<|begin_of_text|>"

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_NON_ALNUM_SEP_RE = re.compile(r"[/_]+")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_PATH_NORM_RE = re.compile(r"(?:/workspace/[^\s'\"`;|&]+|/testbed(?:/[^\s'\"`;|&]+)?)")
_REPO_KEY_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]{1,200})"')
_REPO_BYTES_RE = re.compile(rb'"repo"\s*:\s*"([^"]{1,200})"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"]{1,40})"')
_RESOLVED_1_RE = re.compile(rb'"resolved"\s*:\s*(?:1\b|true\b)')
_RESOLVED_0_RE = re.compile(rb'"resolved"\s*:\s*(?:0\b|false\b)')

_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_TRUNC_LINE_RE = re.compile(r"(?:^|\n)([ \t]*\[[^\n]{8,96}\][ \t]*)(?:\n|$)")
_EMPTY_TERM_CACHE: Dict[str, re.Pattern] = {}

_USER_HDR_BYTES = b"<|start_header_id|>user<|end_header_id|>"
_USER_HDR_STR = "<|start_header_id|>user<|end_header_id|>"
_EOT_BYTES = b"<|eot_id|>"
_JSON_ESC_MAP = {
    b"n": b" ", b"r": b" ", b"t": b" ",
    b'"': b'"', b"/": b"/", b"\\": b"\\", b"b": b"\x08", b"f": b" ",
}
_JSON_ESC_RE = re.compile(rb'\\(["\\/bfnrt])')


def extract_raw_user_crc(raw: bytes) -> int:
    """Fast pre-`json.loads` CRC32 of the first 320 whitespace-normalized user-prompt bytes.
    Returns 0 if the user header is absent, too short, or contains `\\u` escapes (triggering exact fallback)."""
    idx = raw.find(_USER_HDR_BYTES)
    if idx < 0:
        return 0
    s = raw[idx + len(_USER_HDR_BYTES) : idx + len(_USER_HDR_BYTES) + 2048]
    eot = s.find(_EOT_BYTES)
    if eot >= 0:
        s = s[:eot]
    if b"\\u" in s[:900]:
        return 0
    s = _JSON_ESC_RE.sub(lambda m: _JSON_ESC_MAP[m.group(1)], s)
    norm = b" ".join(s.split())[:320]
    return (zlib.crc32(norm) & 0xFFFFFFFF) if len(norm) >= 16 else 0


def extract_text_user_crc(text: str) -> int:
    """Exact CRC32 of the first 320 whitespace-normalized user-prompt bytes from decoded session text."""
    idx = text.find(_USER_HDR_STR)
    if idx < 0:
        return 0
    s = text[idx + len(_USER_HDR_STR) : idx + len(_USER_HDR_STR) + 2048]
    eot = s.find(EOT)
    if eot >= 0:
        s = s[:eot]
    norm = b" ".join(s.encode("utf-8", "replace").split())[:320]
    return (zlib.crc32(norm) & 0xFFFFFFFF) if len(norm) >= 16 else 0


def _hdr_bytes(raw: bytes) -> bytes:
    """Head+tail byte slice invariant to JSONL key ordering (e.g. 'text' preceding 'resolved'/'repo')."""
    if len(raw) <= 1280:
        return raw
    return raw[:640] + b"\n" + raw[-640:]


def _empty_term_pattern(tool_name: str) -> re.Pattern:
    pat = _EMPTY_TERM_CACHE.get(tool_name)
    if pat is None:
        esc = re.escape(tool_name)
        pat = re.compile(
            rf'<tool_call>\s*\{{\s*"name"\s*:\s*"{esc}"\s*,\s*"arguments"\s*:\s*\{{\s*\}}\s*\}}\s*</tool_call>',
            re.DOTALL,
        )
        _EMPTY_TERM_CACHE[tool_name] = pat
    return pat


def _truncate_before_first_empty_term(text: str, tool_names: Sequence[str]) -> str:
    """Truncates `text` right before the FIRST post-system assistant turn issuing an empty-`{}` terminal call."""
    first_asst = text.find(ASST_HDR)
    if first_asst < 0:
        return text
    best_hit = -1
    for tname in tool_names:
        if not tname:
            continue
        m = _empty_term_pattern(tname).search(text, first_asst)
        if m is not None and (best_hit < 0 or m.start() < best_hit):
            best_hit = m.start()
    if best_hit < first_asst:
        return text
    asst_start = text.rfind(ASST_HDR, first_asst, best_hit)
    if asst_start < first_asst:
        return text
    return text[:asst_start]


def _pad_tail_2048_extra(ids: np.ndarray, pos: int, T: int, bos_id: int, eos_id: int):
    if pos < T:
        ids[pos:] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def canon_repo(s: Optional[str]) -> str:
    """Canonicalizes repository identifiers across `org/repo`, `org__repo__1.0`, and `org_repo` formats."""
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    s = _NON_ALNUM_SEP_RE.sub("_", s).strip("_")
    return s


def workspace_slug_from_meta(repo: str, repo_key: str) -> str:
    """Formats a `/workspace/<org>__<repo>__1.0` slug from raw session metadata."""
    raw = (repo or "").strip()
    if "/" in raw:
        parts = [p for p in raw.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[0]}__{parts[1]}__1.0"
    c = canon_repo(repo or repo_key)
    if "_" in c:
        idx = c.find("_")
        return f"{c[:idx]}__{c[idx + 1:]}__1.0"
    return f"{c or 'repo'}__1.0"


def _open_gz_lines(path: str):
    """Streams raw UTF-8 byte lines from `.jsonl.gz` using `pyarrow` when available (3-5x faster than Python gzip)."""
    try:
        import pyarrow as pa

        stream = pa.input_stream(path, compression="gzip")
        buf = b""
        while True:
            chunk = stream.read(1 << 20)
            if not chunk:
                if buf:
                    yield buf
                break
            buf += chunk
            parts = buf.split(b"\n")
            buf = parts.pop()
            for line in parts:
                if line:
                    yield line
        stream.close()
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for line in f:
            line = line.rstrip(b"\r\n")
            if line:
                yield line


def _extract_sys_body(text: str) -> str:
    s = text.find(SYS_HDR)
    if s < 0:
        return ""
    s += len(SYS_HDR)
    e = text.find(EOT, s, s + 32768)
    return text[s:e] if e > s else ""


def _update_cmd_4grams(cmd: str, counter: collections.Counter, max_chars: int = 240):
    c = _PATH_NORM_RE.sub("/REPO", cmd.strip())[:max_chars]
    if len(c) < 4:
        return
    for i in range(len(c) - 3):
        counter[c[i:i + 4]] += 1


def _kl_4gram(target_probs: Dict[str, float], sub_counts: collections.Counter, eps: float = 1e-6) -> float:
    tot = sum(sub_counts.values())
    if tot <= 0 or not target_probs:
        return 9.99
    inv = 1.0 / float(tot)
    kl = 0.0
    for k, p in target_probs.items():
        q = sub_counts.get(k, 0) * inv
        kl += p * math.log((p + eps) / (q + eps))
    return float(kl)


@dataclass
class TargetProfile:
    sys_prompt: str
    has_think: bool
    think_rate: float
    bash_tool: str
    edit_tool: str
    finish_tool: str
    tool_names: Set[str]
    uses_workspace_ver: bool
    tool_resp_is_json: bool
    cmd_4g_probs: Dict[str, float]
    finish_has_args: bool = True
    n_sampled: int = 0
    role_shares: Dict[str, float] = field(default_factory=dict)
    arg_keys: Set[str] = field(default_factory=set)
    trunc_marker: str = ""


@dataclass
class SubsetInfo:
    name: str
    path: str
    family: str  # "native_oh" | "bash_json_twin" | "oh_norm_twin" | "rejected"
    src_bash_tool: str
    src_submit_tool: str
    has_testbed: bool
    json_resp_rate: float
    obs_prefix_rate: float
    think_rate: float
    cmd_4g_kl: float
    res1_rate: float
    weight: float
    reason: str = ""
    role_shares: Dict[str, float] = field(default_factory=dict)
    arg_key_jaccard: float = 0.0


def profile_target_corpus(train_dir: str, max_docs: int = 64, max_scan: int = 320) -> TargetProfile:
    """Profiles `/data/train/sessions.jsonl.gz` at runtime (`< 1.0 s`) with zero hardcoded assumptions."""
    sess_path = os.path.join(train_dir, "sessions.jsonl.gz")
    if not os.path.isfile(sess_path):
        return TargetProfile(
            sys_prompt="",
            has_think=False,
            think_rate=0.0,
            bash_tool="",
            edit_tool="",
            finish_tool="",
            tool_names=set(),
            uses_workspace_ver=False,
            tool_resp_is_json=False,
            cmd_4g_probs={},
            n_sampled=0,
        )

    sys_counts = collections.Counter()
    bash_name_counts = collections.Counter()
    edit_name_counts = collections.Counter()
    finish_name_counts = collections.Counter()
    all_tool_counts = collections.Counter()
    arg_key_counts = collections.Counter()
    trunc_counts = collections.Counter()
    cmd_4g = collections.Counter()
    n_docs = 0
    n_think = 0
    n_ws_ver = 0
    n_resp = 0
    n_resp_json = 0
    n_empty_args = 0
    n_nonempty_finish = 0
    n_nonempty_calls = 0

    for idx, raw in enumerate(_open_gz_lines(sess_path)):
        if idx >= max_scan or n_docs >= max_docs:
            break
        # Prefer resolved==1 if present, but accept all if resolved is missing
        hdr0 = _hdr_bytes(raw)
        if _RESOLVED_0_RE.search(hdr0) and not _RESOLVED_1_RE.search(hdr0):
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        text = rec.get("text") or ""
        if not text:
            continue
        n_docs += 1
        sb = _extract_sys_body(text)
        if sb:
            sys_counts[sb] += 1
        if "<think>" in text:
            n_think += 1
        if "/workspace/" in text and "__" in text:
            n_ws_ver += 1
        for m in _TOOL_CALL_RE.finditer(text):
            try:
                obj = json.loads(m.group(1))
            except Exception:
                continue
            name = obj.get("name")
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            if not isinstance(name, str) or not isinstance(args, dict):
                continue
            all_tool_counts[name] += 1
            if args:
                n_nonempty_calls += 1
                for ak in args.keys():
                    if isinstance(ak, str):
                        arg_key_counts[ak] += 1
            if "path" in args and ("command" in args or "old_str" in args or "file_text" in args or "view_range" in args or "new_str" in args):
                edit_name_counts[name] += 1
            elif "command" in args and isinstance(args["command"], str) and "path" not in args:
                bash_name_counts[name] += 1
                _update_cmd_4grams(args["command"], cmd_4g)
            elif "message" in args and len(args) <= 2:
                finish_name_counts[name] += 1
                n_nonempty_finish += 1
            elif len(args) == 0:
                n_empty_args += 1
        doc_trunc_seen = set()
        for m in _TOOL_RESP_RE.finditer(text):
            body = m.group(1).lstrip()
            if not body:
                continue
            n_resp += 1
            if body.startswith("{") and '"output"' in body[:200]:
                n_resp_json += 1
            for tm in _TRUNC_LINE_RE.finditer(body):
                cand_t = tm.group(1).strip()
                if 8 <= len(cand_t) <= 96 and ("truncat" in cand_t.lower() or "omit" in cand_t.lower() or "clip" in cand_t.lower()):
                    if cand_t not in doc_trunc_seen:
                        doc_trunc_seen.add(cand_t)
                        trunc_counts[cand_t] += 1

    top_sys = sys_counts.most_common(1)[0][0] if sys_counts else ""
    think_rate = n_think / max(1, n_docs)
    bash_tool = bash_name_counts.most_common(1)[0][0] if bash_name_counts else ""
    edit_tool = edit_name_counts.most_common(1)[0][0] if edit_name_counts else ""
    finish_tool = finish_name_counts.most_common(1)[0][0] if finish_name_counts else ""
    tot_calls = max(1, sum(all_tool_counts.values()))
    top_tools = {k for k, v in all_tool_counts.items() if v >= max(2, int(0.005 * tot_calls))}
    top_tools.update({t for t in (bash_tool, edit_tool, finish_tool) if t})
    role_shares = {
        "bash": sum(bash_name_counts.values()) / float(tot_calls),
        "edit": sum(edit_name_counts.values()) / float(tot_calls),
        "finish": (sum(finish_name_counts.values()) + n_empty_args) / float(tot_calls),
    }
    min_ak = max(2, int(0.01 * max(1, n_nonempty_calls)))
    arg_keys = {k for k, v in arg_key_counts.items() if v >= min_ak}
    trunc_marker = ""
    if trunc_counts:
        cand_m, cand_n = trunc_counts.most_common(1)[0]
        if cand_n >= 3:
            trunc_marker = cand_m

    tot_4g = sum(cmd_4g.values())
    top_4g = cmd_4g.most_common(4000)
    top_sum = max(1, sum(v for _, v in top_4g))
    cmd_4g_probs = {k: v / float(top_sum) for k, v in top_4g} if tot_4g > 0 else {}

    return TargetProfile(
        sys_prompt=top_sys,
        has_think=(think_rate >= 0.50),
        think_rate=float(think_rate),
        bash_tool=bash_tool,
        edit_tool=edit_tool,
        finish_tool=finish_tool,
        tool_names=top_tools,
        uses_workspace_ver=(n_ws_ver / max(1, n_docs) >= 0.40),
        tool_resp_is_json=(n_resp_json / max(1, n_resp) >= 0.50),
        cmd_4g_probs=cmd_4g_probs,
        finish_has_args=(n_nonempty_finish >= n_empty_args),
        n_sampled=n_docs,
        role_shares=role_shares,
        arg_keys=arg_keys,
        trunc_marker=trunc_marker,
    )


def _probe_one_subset(
    args_tuple: Tuple[str, str, TargetProfile, int, int]
) -> SubsetInfo:
    name, path, prof, probe_res1, max_scan = args_tuple
    n_scanned = 0
    n_res1 = 0
    n_res0 = 0
    n_think = 0
    n_testbed = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_obs = 0
    tool_counts = collections.Counter()
    bash_counts = collections.Counter()
    edit_counts = collections.Counter()
    submit_counts = collections.Counter()
    arg_key_counts = collections.Counter()
    cmd_4g = collections.Counter()
    n_nonempty_calls = 0

    try:
        for raw in _open_gz_lines(path):
            if n_scanned >= max_scan or n_res1 >= probe_res1:
                break
            n_scanned += 1
            hdr = _hdr_bytes(raw)
            is_r1 = bool(_RESOLVED_1_RE.search(hdr))
            is_r0 = bool(_RESOLVED_0_RE.search(hdr))
            if is_r0 and not is_r1:
                n_res0 += 1
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            r_val = rec.get("resolved")
            if r_val not in (1, True):
                n_res0 += 1
                continue
            text = rec.get("text") or ""
            if not text:
                continue
            n_res1 += 1
            if "<think>" in text:
                n_think += 1
            if "/testbed" in text:
                n_testbed += 1
            for m in _TOOL_CALL_RE.finditer(text):
                try:
                    obj = json.loads(m.group(1))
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
                tool_counts[tname] += 1
                if targs:
                    n_nonempty_calls += 1
                    for ak in targs.keys():
                        if isinstance(ak, str):
                            arg_key_counts[ak] += 1
                if "path" in targs and ("command" in targs or "old_str" in targs or "file_text" in targs or "view_range" in targs or "new_str" in targs):
                    edit_counts[tname] += 1
                elif "command" in targs and isinstance(targs["command"], str) and "path" not in targs:
                    bash_counts[tname] += 1
                    _update_cmd_4grams(targs["command"], cmd_4g)
                elif len(targs) == 0 or ("message" in targs and len(targs) <= 2):
                    submit_counts[tname] += 1
            for m in _TOOL_RESP_RE.finditer(text):
                body = m.group(1).lstrip()
                if not body:
                    continue
                n_resp += 1
                if body.startswith("{") and ('"output"' in body[:200] or '"output_head"' in body[:200]):
                    n_resp_json += 1
                elif body.startswith("OBSERVATION:"):
                    n_resp_obs += 1
            # Fast early reject for 0%-think subsets (e.g. b2, b5, c10, c3, c9)
            if prof.has_think and n_res1 >= 6 and n_think == 0:
                return SubsetInfo(
                    name, path, "rejected", "", "", bool(n_testbed), 0.0, 0.0, 0.0, 9.99,
                    n_res1 / max(1, n_scanned), 0.0, "low_think(0.00)"
                )
    except Exception as exc:
        return SubsetInfo(name, path, "rejected", "", "", False, 0.0, 0.0, 0.0, 9.99, 0.0, 0.0, f"err:{exc}")

    if n_res1 < 4:
        return SubsetInfo(
            name, path, "rejected", "", "", False, 0.0, 0.0, 0.0, 9.99,
            n_res1 / max(1, n_scanned), 0.0, f"no_res1({n_res1}/{n_scanned})"
        )

    think_rate = n_think / float(n_res1)
    if prof.has_think and think_rate < 0.50:
        return SubsetInfo(
            name, path, "rejected", "", "", bool(n_testbed), 0.0, 0.0, think_rate, 9.99,
            n_res1 / max(1, n_scanned), 0.0, f"low_think({think_rate:.2f})"
        )

    tot_calls = max(1, sum(tool_counts.values()))
    bash_share = sum(bash_counts.values()) / float(tot_calls)
    edit_share = sum(edit_counts.values()) / float(tot_calls)
    submit_share = sum(submit_counts.values()) / float(tot_calls)
    native_match = sum(v for k, v in tool_counts.items() if k in prof.tool_names) / float(tot_calls)
    compat_share = bash_share + edit_share + submit_share
    sub_role_shares = {"bash": bash_share, "edit": edit_share, "finish": submit_share}
    min_ak = max(2, int(0.01 * max(1, n_nonempty_calls)))
    sub_arg_keys = {k for k, v in arg_key_counts.items() if v >= min_ak}
    ak_union = prof.arg_keys | sub_arg_keys
    arg_key_jaccard = (len(prof.arg_keys & sub_arg_keys) / float(len(ak_union))) if ak_union else 1.0

    src_bash = bash_counts.most_common(1)[0][0] if bash_counts else ""
    src_submit = submit_counts.most_common(1)[0][0] if submit_counts else ""
    json_resp_rate = n_resp_json / float(max(1, n_resp))
    obs_prefix_rate = n_resp_obs / float(max(1, n_resp))
    cmd_kl = _kl_4gram(prof.cmd_4g_probs, cmd_4g) if cmd_4g else 9.99
    res1_rate = n_res1 / float(max(1, n_scanned))
    has_testbed = (n_testbed / float(n_res1)) >= 0.30

    family = "rejected"
    reason = ""
    if native_match >= 0.80 and json_resp_rate < 0.50 and obs_prefix_rate < 0.50:
        family = "native_oh"
        reason = "native_schema"
    elif bash_share >= 0.85 and json_resp_rate >= 0.50:
        family = "bash_json_twin"
        reason = f"bash_json(kl={cmd_kl:.2f})"
    elif compat_share >= 0.85 and json_resp_rate < 0.50 and obs_prefix_rate >= 0.30 and arg_key_jaccard >= 0.25:
        family = "oh_norm_twin"
        reason = f"oh_norm(kl={cmd_kl:.2f},ak={arg_key_jaccard:.2f})"
    else:
        reason = f"schema_mismatch(nat={native_match:.2f},compat={compat_share:.2f},ak={arg_key_jaccard:.2f},kl={cmd_kl:.2f})"

    # Smooth data-driven sampling weight from bash-command proximity (lower KL -> higher weight)
    weight = 0.0
    if family != "rejected":
        weight = float(math.exp(-0.45 * min(cmd_kl, 4.0)))
        if family == "native_oh":
            weight *= 1.15
        elif family == "bash_json_twin":
            weight *= 1.05
        else:
            weight *= 0.90

    return SubsetInfo(
        name=name,
        path=path,
        family=family,
        src_bash_tool=src_bash,
        src_submit_tool=src_submit,
        has_testbed=has_testbed,
        json_resp_rate=float(json_resp_rate),
        obs_prefix_rate=float(obs_prefix_rate),
        think_rate=float(think_rate),
        cmd_4g_kl=float(cmd_kl),
        res1_rate=float(res1_rate),
        weight=weight,
        reason=reason,
        role_shares=sub_role_shares,
        arg_key_jaccard=float(arg_key_jaccard),
    )


def _passes_major_tool_coverage(
    info: SubsetInfo,
    prof: TargetProfile,
    families: str,
    major_tool_min_p: float,
    major_tool_min_sup: float,
) -> bool:
    """Data-driven §1.2 major-role coverage guard: every role with target share >= `major_tool_min_p`
    must have >= `major_tool_min_sup` support in the subset (auto-drops bash-only subsets when target
    heavily uses a file-editor tool, unless caller explicitly requests `bash_only` or sets `min_sup <= 0`)."""
    if major_tool_min_sup <= 0.0 or families in ("bash_only", "native+bash", "native+bash_raw"):
        return True
    for role, p_tgt in (prof.role_shares or {}).items():
        if p_tgt >= major_tool_min_p:
            if float((info.role_shares or {}).get(role, 0.0)) < major_tool_min_sup:
                return False
    return True


def discover_extra_subsets(
    extra_root: str,
    prof: TargetProfile,
    families: str = "all",
    probe_res1: int = 16,
    max_scan: int = 120,
    max_workers: int = 8,
    major_tool_min_p: float = 0.10,
    major_tool_min_sup: float = 0.05,
) -> List[SubsetInfo]:
    """Runtime-discovers and classifies every `<extra_root>/*/sessions.jsonl.gz` in parallel (`~2 s`)."""
    if not extra_root or not os.path.isdir(extra_root) or families == "none":
        return []
    paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not paths:
        return []

    tasks = [(os.path.basename(os.path.dirname(p)), p, prof, int(probe_res1), int(max_scan)) for p in paths]
    infos: List[SubsetInfo] = []
    try:
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
            for info in ex.map(_probe_one_subset, tasks):
                infos.append(info)
    except Exception:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
            for info in ex.map(_probe_one_subset, tasks):
                infos.append(info)

    allowed = {
        "native": {"native_oh"},
        "native+bash": {"native_oh", "bash_json_twin"},
        "native+bash_raw": {"native_oh", "bash_json_twin"},
        "bash_only": {"bash_json_twin"},
        "all": {"native_oh", "bash_json_twin", "oh_norm_twin"},
    }.get(families, {"native_oh", "bash_json_twin", "oh_norm_twin"})

    kept = [
        s for s in infos
        if s.family in allowed and s.weight > 0.0
        and _passes_major_tool_coverage(s, prof, families, float(major_tool_min_p), float(major_tool_min_sup))
    ]
    kept.sort(key=lambda s: (-s.weight, s.cmd_4g_kl, s.name))
    return kept


def discover_extra_subsets_ddp(
    extra_root: str,
    prof: TargetProfile,
    rank: int,
    world: int,
    dist_mod=None,
    families: str = "all",
    probe_res1: int = 16,
    max_scan: int = 120,
    major_tool_min_p: float = 0.10,
    major_tool_min_sup: float = 0.05,
) -> List[SubsetInfo]:
    """DDP-parallel discovery: each rank probes `1/world` of subsets (~1.5 s wall, zero extra processes!)."""
    if not extra_root or not os.path.isdir(extra_root) or families == "none":
        return []
    paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not paths:
        return []
    my_tasks = [
        (os.path.basename(os.path.dirname(p)), p, prof, int(probe_res1), int(max_scan))
        for i, p in enumerate(paths) if (i % max(1, world)) == rank
    ]
    local_infos = [_probe_one_subset(t) for t in my_tasks]
    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and world > 1:
        gathered = [None for _ in range(world)]
        dist_mod.all_gather_object(gathered, local_infos)
        infos = [x for sub in gathered for x in (sub or [])]
    else:
        infos = local_infos

    allowed = {
        "native": {"native_oh"},
        "native+bash": {"native_oh", "bash_json_twin"},
        "native+bash_raw": {"native_oh", "bash_json_twin"},
        "bash_only": {"bash_json_twin"},
        "all": {"native_oh", "bash_json_twin", "oh_norm_twin"},
    }.get(families, {"native_oh", "bash_json_twin", "oh_norm_twin"})

    kept = [
        s for s in infos
        if s.family in allowed and s.weight > 0.0
        and _passes_major_tool_coverage(s, prof, families, float(major_tool_min_p), float(major_tool_min_sup))
    ]
    kept.sort(key=lambda s: (-s.weight, s.cmd_4g_kl, s.name))
    return kept


def _make_json_unwrapper(trunc_marker: str):
    mid_sep = f"\n{trunc_marker}\n" if trunc_marker else "\n...\n"

    def _unwrap(match: re.Match) -> str:
        body = match.group(1)
        s = body.lstrip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    out = obj.get("output")
                    if isinstance(out, str):
                        return f"<tool_response>{out}</tool_response>"
                    oh = obj.get("output_head")
                    ot = obj.get("output_tail")
                    if isinstance(oh, str) or isinstance(ot, str):
                        h_s = oh if isinstance(oh, str) else ""
                        t_s = ot if isinstance(ot, str) else ""
                        mid = mid_sep if (h_s and t_s) else ""
                        return f"<tool_response>{h_s}{mid}{t_s}</tool_response>"
            except Exception:
                pass
        return match.group(0)

    return _unwrap


def _strip_obs_tool_response(match: re.Match) -> str:
    body = match.group(1)
    if body.startswith("OBSERVATION:\n"):
        return f"<tool_response>{body[13:]}</tool_response>"
    if body.startswith("\nOBSERVATION:\n"):
        return f"<tool_response>{body[14:]}</tool_response>"
    return match.group(0)


def _strip_terminal_submit_turn(text: str) -> str:
    """Drops a synthetic final assistant+tool turn containing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."""
    first_asst = text.find(ASST_HDR)
    if first_asst < 0:
        return text
    idx = text.rfind(_SUBMIT_SENTINEL)
    if idx < first_asst:
        return text
    asst_start = text.rfind(ASST_HDR, first_asst, idx)
    if asst_start < first_asst:
        return text
    return text[:asst_start]


def normalize_extra_session(
    text: str,
    repo: str,
    repo_key: str,
    info: SubsetInfo,
    prof: TargetProfile,
    apply_bash_norm: bool = True,
    trunc_first_empty_term: bool = True,
) -> str:
    """Deterministic `OpenHandsBashNorm` + `OpenHandsNorm` aligning extra sessions to target schema."""
    if not text:
        return text

    # Native OpenHands subsets: align system prompt (`SysBodyMacro` 1-tok hit), strip off-policy empty terminal calls,
    # and align `/workspace/<repo>` slug if non-matching
    if info.family == "native_oh":
        if trunc_first_empty_term and prof.finish_has_args:
            t_names = tuple(t for t in (info.src_submit_tool, prof.finish_tool) if t)
            if t_names:
                text = _truncate_before_first_empty_term(text, t_names)
        sys_swapped = False
        if prof.sys_prompt:
            s = text.find(SYS_HDR)
            if s >= 0:
                body_s = s + len(SYS_HDR)
                body_e = text.find(EOT, body_s, body_s + 32768)
                if body_e > body_s and text[body_s:body_e] != prof.sys_prompt:
                    text = text[:body_s] + prof.sys_prompt + text[body_e:]
                    sys_swapped = True
        if sys_swapped and prof.uses_workspace_ver and "/workspace/" in text:
            ws_slug = workspace_slug_from_meta(repo, repo_key)
            short_repo = (
                repo.rsplit("/", 1)[-1]
                if "/" in repo
                else (repo_key.rsplit("__", 1)[-1] if "__" in repo_key else repo_key.rsplit("_", 1)[-1])
            )
            if short_repo and ws_slug and short_repo != ws_slug:
                old_ws = f"/workspace/{short_repo}"
                new_ws = f"/workspace/{ws_slug}"
                if old_ws in text and new_ws not in text:
                    for suf in ("/", '"', "'", " ", "\n", "\\", ")"):
                        text = text.replace(old_ws + suf, new_ws + suf)
        return text

    if info.family == "bash_json_twin" and not apply_bash_norm:
        return text

    # Rule 0 (double-submit review-loop truncation, sr-38@90c1a7bd):
    # Truncate before FIRST post-system empty-`{}` terminal tool turn when target terminal tool takes args.
    if trunc_first_empty_term and prof.finish_has_args and info.src_submit_tool:
        text = _truncate_before_first_empty_term(text, (info.src_submit_tool, prof.finish_tool))

    # Rule 1: Swap system prompt -> target system prompt (`SysBodyMacro` single-token compression!)
    if prof.sys_prompt:
        s = text.find(SYS_HDR)
        if s >= 0:
            body_s = s + len(SYS_HDR)
            body_e = text.find(EOT, body_s, body_s + 32768)
            if body_e > body_s:
                text = text[:body_s] + prof.sys_prompt + text[body_e:]

    # Rule 2: Align tool names (`"bash"` -> `"execute_bash"`, `"submit"` -> `"finish"`)
    if info.src_bash_tool and info.src_bash_tool != prof.bash_tool:
        text = text.replace(f'{{"name": "{info.src_bash_tool}", ', f'{{"name": "{prof.bash_tool}", ')
        text = text.replace(f'{{"name":"{info.src_bash_tool}",', f'{{"name":"{prof.bash_tool}",')
    if info.src_submit_tool and info.src_submit_tool != prof.finish_tool and info.src_submit_tool != info.src_bash_tool:
        text = text.replace(f'{{"name": "{info.src_submit_tool}", ', f'{{"name": "{prof.finish_tool}", ')
        text = text.replace(f'{{"name":"{info.src_submit_tool}",', f'{{"name":"{prof.finish_tool}",')

    # Rule 3: Align `/testbed` -> `/workspace/<org>__<repo>__1.0`
    if info.has_testbed and prof.uses_workspace_ver and "/testbed" in text:
        ws = f"/workspace/{workspace_slug_from_meta(repo, repo_key)}"
        text = text.replace("/testbed", ws)

    # Rule 4: Unwrap JSON `{"returncode": ..., "output": "..."}` or `OBSERVATION:\n` in `<tool_response>`
    if info.json_resp_rate >= 0.50 and not prof.tool_resp_is_json:
        text = _TOOL_RESP_RE.sub(_make_json_unwrapper(prof.trunc_marker), text)
    elif info.obs_prefix_rate >= 0.30:
        text = _TOOL_RESP_RE.sub(_strip_obs_tool_response, text)

    # Rule 5: Strip synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` sentinel turn
    if _SUBMIT_SENTINEL in text:
        text = _strip_terminal_submit_turn(text)

    return text


def compute_extra_mix_prob(
    frac: float,
    p_max: float = 0.65,
    ramp_in_end: float = 0.05,
    anneal_start: float = 0.70,
    anneal_end: float = 0.88,
) -> float:
    """Smooth extra-data mixing schedule: 0 -> p_max -> cosine 0.00 -> pure `/data/train` WSD cooldown."""
    if p_max <= 0.0:
        return 0.0
    f = float(frac)
    if f >= anneal_end:
        return 0.0
    if f < ramp_in_end and ramp_in_end > 0.0:
        return float(p_max * max(0.0, f / ramp_in_end))
    if f <= anneal_start:
        return float(p_max)
    u = (f - anneal_start) / max(1e-6, anneal_end - anneal_start)
    return float(0.5 * p_max * (1.0 + math.cos(math.pi * min(1.0, max(0.0, u)))))


@dataclass
class _SlabHandle:
    slab_id: str
    subset: str
    family: str
    weight: float
    n_docs: int
    n_toks: int
    r01_frac: float
    toks: np.ndarray
    cats: np.ndarray
    offs: np.ndarray


class ExtraShardStreamer:
    """Collective-Safe, Zero-Idle Multi-Rank Background Extra-Data Streamer.

    - Partitions discovered subsets across all `world` ranks on the shared node (`0` redundant gzip work).
    - Uses fast byte-header pre-filtering (`resolved == 1`, zero `hold_repos_canon` leakage, 100% R0/R1 +
      strided Python-head R2) to sprint past language-sorted Python heads into multilingual R1 rescues.
    - Tokenizes with the exact fitted `CopyTikTok` (`SysBodyMacro`) and tags with `ToolArgsTokenTagger`.
    - Writes atomic immutable `(tok.npy, cat.npy, off.npy, meta.json)` slabs to a shared local temp dir.
    - Synchronizes slab catalog across ranks via ONE `try/except`-guarded rank-0 `broadcast_object_list`.
    """

    def __init__(
        self,
        subsets: List[SubsetInfo],
        prof: TargetProfile,
        tok,
        tagger,
        hold_repos_canon: Set[str],
        train_all_repos_canon: Set[str],
        train_res0_only_canon: Set[str],
        slab_dir: str,
        rank: int,
        world: int,
        seed: int = 0,
        apply_bash_norm: bool = True,
        slab_target_toks: int = 2_500_000,
        max_total_toks: int = 450_000_000,
        r2_py_stride: int = 4,
        encode_batch_size: int = 16,
        role_gate: bool = True,
        ctx_warmup: int = -1,
        trunc_first_empty_term: bool = True,
        skip_user_crcs: Optional[Iterable[int]] = None,
        dedup_extra_prompts: bool = True,
    ):
        self.subsets = list(subsets)
        self.prof = prof
        self.tok = tok
        self.tagger = tagger
        self.hold_repos_canon = set(hold_repos_canon)
        self.train_all_repos_canon = set(train_all_repos_canon)
        self.train_res0_only_canon = set(train_res0_only_canon)
        self.dedup_extra_prompts = bool(dedup_extra_prompts)
        self._skip_user_crcs: Set[int] = (
            {int(c) for c in skip_user_crcs if int(c) != 0}
            if (self.dedup_extra_prompts and skip_user_crcs is not None)
            else set()
        )
        self.slab_dir = str(slab_dir)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.apply_bash_norm = bool(apply_bash_norm)
        self.role_gate = bool(role_gate)
        self.ctx_warmup = int(ctx_warmup)
        self.trunc_first_empty_term = bool(trunc_first_empty_term)
        self.mask_empty_args = bool(prof.finish_has_args)
        self.slab_target_toks = int(max(65536, slab_target_toks))
        self.max_rank_toks = int(max(262144, max_total_toks // self.world))
        self.r2_py_stride = max(1, int(r2_py_stride))
        self.encode_batch_size = max(1, int(encode_batch_size))

        self.bos_id = int(tok.bos_id)
        self.eos_id = int(tok.eos_id)
        self._stop_evt = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._slabs: List[_SlabHandle] = []
        self._slab_ids: Set[str] = set()
        self._slab_lock = threading.RLock()
        self._slab_weights = np.zeros(0, dtype=np.float64)
        self.total_local_docs = 0
        self.total_local_toks = 0
        self.total_local_r0 = 0
        self.total_local_r1 = 0
        self.total_local_r2 = 0
        self.total_local_holdout_blocked = 0
        self.total_local_dup_skipped = 0
        self._assign_subsets()

    def _assign_subsets(self):
        """Partitions subsets across `world` ranks without redundant gzip decoding."""
        self._assigned: List[Tuple[SubsetInfo, int, int]] = []  # (info, line_mod, line_rem)
        n = len(self.subsets)
        if n == 0:
            return
        if n >= self.world:
            for i, info in enumerate(self.subsets):
                if i % self.world == self.rank:
                    self._assigned.append((info, 1, 0))
        else:
            # Fewer subsets than ranks: share files with disjoint line strides
            info = self.subsets[self.rank % n]
            group_ranks = [r for r in range(self.world) if (r % n) == (self.rank % n)]
            mod = len(group_ranks)
            rem = group_ranks.index(self.rank)
            self._assigned.append((info, mod, rem))

    def start(self):
        if not self._assigned or self._thr is not None:
            return
        os.makedirs(self.slab_dir, exist_ok=True)
        self._thr = threading.Thread(target=self._worker_loop, name=f"extra_r{self.rank}", daemon=True)
        self._thr.start()

    def stop(self):
        self._stop_evt.set()
        if self._thr is not None:
            self._thr.join(timeout=3.0)
            self._thr = None

    def cleanup(self):
        self.stop()
        if self.rank == 0 and self.slab_dir and os.path.isdir(self.slab_dir):
            shutil.rmtree(self.slab_dir, ignore_errors=True)

    def _write_slab(
        self,
        seq_id: int,
        info: SubsetInfo,
        tok_chunks: List[np.ndarray],
        cat_chunks: List[np.ndarray],
        n_r01: int,
        slab_crcs: Optional[List[int]] = None,
    ):
        if not tok_chunks:
            return
        offs = np.empty((len(tok_chunks), 2), dtype=np.int64)
        cur = 0
        for i, arr in enumerate(tok_chunks):
            L = len(arr)
            offs[i, 0] = cur
            offs[i, 1] = cur + L
            cur += L
        toks_all = np.concatenate(tok_chunks)
        cats_all = np.concatenate(cat_chunks)
        slab_id = f"r{self.rank:02d}_{seq_id:04d}_{info.name}"
        base = os.path.join(self.slab_dir, slab_id)
        np.save(base + ".tok.npy", toks_all)
        np.save(base + ".cat.npy", cats_all)
        np.save(base + ".off.npy", offs)
        meta = {
            "slab_id": slab_id,
            "subset": info.name,
            "family": info.family,
            "weight": float(info.weight),
            "n_docs": int(len(tok_chunks)),
            "n_toks": int(cur),
            "r01_frac": float(n_r01 / max(1, len(tok_chunks))),
            "crcs": [int(c) for c in slab_crcs] if slab_crcs else [],
        }
        tmp_meta = base + ".meta.tmp"
        fin_meta = base + ".meta.json"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_meta, fin_meta)

    def _flush_batch(
        self,
        pending: List[Tuple[str, int]],
        tok_chunks: List[np.ndarray],
        cat_chunks: List[np.ndarray],
    ) -> Tuple[int, int]:
        if not pending:
            return 0, 0
        texts = [t for t, _ in pending]
        tiers = [ti for _, ti in pending]
        # 2 threads inside background worker (96 CPU node = 12 cores/rank -> zero contention with GPU loader)
        encoded = self.tok.encode_batch(texts, num_threads=2)
        added_toks = 0
        added_r01 = 0
        bos_id = self.bos_id
        eos_id = self.eos_id
        for ids, tier in zip(encoded, tiers):
            if not ids:
                continue
            if ids[0] == bos_id:
                ids = ids[1:]
            if len(ids) < 64:
                continue
            arr = np.asarray(ids, dtype=np.uint16)
            cats = self.tagger.tag_session_slice(arr, 0, len(arr))
            # Surgically mask empty `{}` `<tool_args>` spans (e.g. `finish(arguments={})`) + enclosing shell -> cat=1 (0.0 loss)
            if self.mask_empty_args:
                arg_mask = (cats == 6) | (cats == 7)
                if np.any(arg_mask):
                    # Find contiguous runs of cat in (6, 7) of length <= 4 tokens
                    padded = np.empty(len(arg_mask) + 2, dtype=np.bool_)
                    padded[0] = False
                    padded[1:-1] = arg_mask
                    padded[-1] = False
                    starts = np.flatnonzero(~padded[:-1] & padded[1:])
                    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
                    n_c = len(cats)
                    for s_i, e_i in zip(starts, ends):
                        if (e_i - s_i) <= 4:
                            dec = self.tok.decode(arr[s_i:e_i].tolist()).strip()
                            if dec in ("{}", "{ }", ""):
                                cats[s_i:e_i] = 1
                                j = int(s_i) - 1
                                while j >= max(0, int(s_i) - 18) and cats[j] == 5:
                                    cats[j] = 1
                                    j -= 1
                                j = int(e_i)
                                while j < min(n_c, int(e_i) + 8) and cats[j] == 5:
                                    cats[j] = 1
                                    j += 1
            # Append EOS token (cat=4 assistant/eot boundary) matching /data/train tokens.bin layout
            arr_eos = np.empty(len(arr) + 1, dtype=np.uint16)
            arr_eos[:-1] = arr
            arr_eos[-1] = eos_id
            cat_eos = np.empty(len(arr) + 1, dtype=np.uint8)
            cat_eos[:-1] = cats
            cat_eos[-1] = 4
            if self.role_gate:
                cat_eos = (cat_eos + 10).astype(np.uint8)
            tok_chunks.append(arr_eos)
            cat_chunks.append(cat_eos)
            added_toks += len(arr_eos)
            if tier in (0, 1):
                added_r01 += 1
        pending.clear()
        return added_toks, added_r01

    def _worker_loop(self):
        try:
            try:
                os.nice(10)
            except Exception:
                pass
            seq_id = 0
            r2_counter = 0
            # Interleave across assigned subsets one slab at a time if multiple subsets assigned
            gens = []
            for info, mod, rem in self._assigned:
                gens.append([info, mod, rem, iter(_open_gz_lines(info.path)), 0, False])

            while not self._stop_evt.is_set() and self.total_local_toks < self.max_rank_toks:
                any_alive = False
                for g in gens:
                    if self._stop_evt.is_set() or self.total_local_toks >= self.max_rank_toks:
                        break
                    info, mod, rem, it, lidx, done = g
                    if done:
                        continue
                    any_alive = True
                    tok_chunks: List[np.ndarray] = []
                    cat_chunks: List[np.ndarray] = []
                    pending: List[Tuple[str, int]] = []
                    slab_crcs: List[int] = []
                    slab_toks = 0
                    slab_r01 = 0

                    while slab_toks < self.slab_target_toks and not self._stop_evt.is_set():
                        try:
                            raw = next(it)
                        except StopIteration:
                            g[5] = True
                            break
                        cur_idx = lidx
                        lidx += 1
                        if mod > 1 and (cur_idx % mod) != rem:
                            continue

                        # Fast byte-level pre-filter BEFORE `json.loads`
                        hdr = _hdr_bytes(raw)
                        if not _RESOLVED_1_RE.search(hdr):
                            continue
                        m_rk = _REPO_KEY_BYTES_RE.search(hdr)
                        m_rp = _REPO_BYTES_RE.search(hdr)
                        raw_r = (m_rk.group(1) if m_rk else (m_rp.group(1) if m_rp else b"")).decode("utf-8", "ignore")
                        cr = canon_repo(raw_r)
                        if cr and cr in self.hold_repos_canon:
                            self.total_local_holdout_blocked += 1
                            continue

                        ucrc = extract_raw_user_crc(raw) if self.dedup_extra_prompts else 0
                        if ucrc != 0 and ucrc in self._skip_user_crcs:
                            self.total_local_dup_skipped += 1
                            continue

                        if cr and cr not in self.train_all_repos_canon:
                            tier = 0
                        elif cr and cr in self.train_res0_only_canon:
                            tier = 1
                        else:
                            tier = 2
                            # EOF-uniform CRC32 thinning on Python R2 sessions so worker sprints into multilingual R1 tail
                            m_lg = _LANG_BYTES_RE.search(hdr)
                            lang_b = m_lg.group(1).lower() if m_lg else b""
                            if lang_b in (b"python", b"py", b"") and self.r2_py_stride > 1:
                                hv_r2 = zlib.crc32(raw_r.encode("utf-8", "ignore"), (cur_idx ^ self.seed) & 0xFFFFFFFF)
                                if (hv_r2 % self.r2_py_stride) != 0:
                                    continue

                        try:
                            rec = json.loads(raw)
                        except Exception:
                            continue
                        if rec.get("resolved") not in (1, True):
                            continue
                        rp_exact = rec.get("repo") or ""
                        rk_exact = rec.get("repo_key") or ""
                        c1 = canon_repo(rp_exact)
                        c2 = canon_repo(rk_exact)
                        if (c1 and c1 in self.hold_repos_canon) or (c2 and c2 in self.hold_repos_canon):
                            self.total_local_holdout_blocked += 1
                            continue
                        text = rec.get("text") or ""
                        if not text:
                            continue
                        if self.dedup_extra_prompts:
                            if ucrc == 0:
                                ucrc = extract_text_user_crc(text)
                            if ucrc != 0 and ucrc in self._skip_user_crcs:
                                self.total_local_dup_skipped += 1
                                continue
                        if self.prof.has_think and "<think>" not in text:
                            continue

                        norm_text = normalize_extra_session(
                            text, rp_exact, rk_exact, info, self.prof,
                            apply_bash_norm=self.apply_bash_norm,
                            trunc_first_empty_term=self.trunc_first_empty_term,
                        )
                        if "<tool_call>" not in norm_text:
                            continue

                        if self.dedup_extra_prompts and ucrc != 0:
                            self._skip_user_crcs.add(ucrc)
                            slab_crcs.append(ucrc)

                        if tier == 0:
                            self.total_local_r0 += 1
                        elif tier == 1:
                            self.total_local_r1 += 1
                        else:
                            self.total_local_r2 += 1
                        pending.append((norm_text, tier))
                        if len(pending) >= self.encode_batch_size:
                            at, ar = self._flush_batch(pending, tok_chunks, cat_chunks)
                            slab_toks += at
                            slab_r01 += ar
                            self.total_local_toks += at
                            if self.total_local_toks >= self.max_rank_toks:
                                break

                    g[4] = lidx
                    if pending and not self._stop_evt.is_set():
                        at, ar = self._flush_batch(pending, tok_chunks, cat_chunks)
                        slab_toks += at
                        slab_r01 += ar
                        self.total_local_toks += at
                    if tok_chunks:
                        self.total_local_docs += len(tok_chunks)
                        self._write_slab(seq_id, info, tok_chunks, cat_chunks, slab_r01, slab_crcs=slab_crcs)
                        seq_id += 1
                if not any_alive:
                    break
        except BaseException:
            # Never crash training if background stream hits an I/O issue
            return

    def sync_slabs(self, dist_mod=None) -> int:
        """Collective-safe slab catalog sync. All ranks receive identical slab list via rank-0 broadcast."""
        new_metas: List[dict] = []
        if self.rank == 0:
            try:
                if os.path.isdir(self.slab_dir):
                    for fn in sorted(os.listdir(self.slab_dir)):
                        if not fn.endswith(".meta.json"):
                            continue
                        sid = fn[:-10]
                        if sid in self._slab_ids:
                            continue
                        with open(os.path.join(self.slab_dir, fn), "r", encoding="utf-8") as f:
                            new_metas.append(json.load(f))
            except Exception:
                new_metas = []

        if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized():
            box = [new_metas]
            dist_mod.broadcast_object_list(box, src=0)
            new_metas = box[0]

        if new_metas:
            loaded = []
            for m in new_metas:
                sid = m["slab_id"]
                if sid in self._slab_ids:
                    continue
                if self.dedup_extra_prompts:
                    mcrcs = m.get("crcs")
                    if mcrcs:
                        self._skip_user_crcs.update(int(c) for c in mcrcs if int(c) != 0)
                base = os.path.join(self.slab_dir, sid)
                try:
                    toks = np.load(base + ".tok.npy", mmap_mode="r")
                    cats = np.load(base + ".cat.npy", mmap_mode="r")
                    offs = np.load(base + ".off.npy", mmap_mode="r")
                    # R0/R1-rich slabs get up to +60% sampling weight boost
                    eff_w = float(m["weight"]) * (1.0 + 0.60 * float(m.get("r01_frac", 0.0)))
                    loaded.append(
                        _SlabHandle(
                            slab_id=sid,
                            subset=m["subset"],
                            family=m["family"],
                            weight=max(1e-4, eff_w),
                            n_docs=int(m["n_docs"]),
                            n_toks=int(m["n_toks"]),
                            r01_frac=float(m.get("r01_frac", 0.0)),
                            toks=toks,
                            cats=cats,
                            offs=offs,
                        )
                    )
                except Exception:
                    continue
            if loaded:
                with self._slab_lock:
                    for h in loaded:
                        if h.slab_id not in self._slab_ids:
                            self._slab_ids.add(h.slab_id)
                            self._slabs.append(h)
                    ws = np.array([h.weight for h in self._slabs], dtype=np.float64)
                    self._slab_weights = ws / max(1e-12, ws.sum())
        with self._slab_lock:
            return len(self._slabs)

    def stats_summary(self) -> Tuple[int, int, int]:
        with self._slab_lock:
            n_slabs = len(self._slabs)
            n_docs = sum(h.n_docs for h in self._slabs)
            n_toks = sum(h.n_toks for h in self._slabs)
            return n_slabs, n_docs, n_toks

    def sample_packed_bin(self, T: int, rng: np.random.Generator):
        """Assembles a `T`-token packed bin `(ids, cats, elig, cats_in, abs_blk)` matching `assemble_and_tag_bin_fast`."""
        with self._slab_lock:
            n_slabs = len(self._slabs)
            if n_slabs == 0:
                return None
            slabs = list(self._slabs)
            probs = self._slab_weights.copy()

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        cats_in = np.full(T, 1, dtype=np.uint8)
        abs_blk = np.full(T, -1, dtype=np.int32)

        raw_warm = (T // 8) if self.ctx_warmup < 0 else self.ctx_warmup
        warm_max = min(max(0, raw_warm), T // 4)
        pos = 0
        bos_id = self.bos_id
        eos_id = self.eos_id
        attempts = 0
        while pos < T - 32 and attempts < 32:
            attempts += 1
            h = slabs[int(rng.choice(n_slabs, p=probs))]
            if h.n_docs <= 0:
                continue
            di = int(rng.integers(0, h.n_docs))
            lo = int(h.offs[di, 0])
            hi = int(h.offs[di, 1])
            dlen = hi - lo
            if dlen <= 8:
                continue
            rem = T - pos
            # Write BOS + doc slice (matching `assemble_and_tag_bin_fast` convention)
            if rem <= 2:
                break
            ids[pos] = bos_id
            cats[pos] = 0
            cats_in[pos] = 1
            elig[pos] = False
            abs_blk[pos] = 0
            pos += 1
            rem -= 1
            take = min(dlen, rem)
            # Eval-aligned prop15 arg-dense window selection for long extra/ mega-sessions (Group B #6a0f1be)
            if dlen > rem and pos == 1:
                S_w = max(1, rem // 2)
                n_win = (dlen - rem + S_w - 1) // S_w + 1
                if n_win > 1:
                    if n_win <= 12:
                        cand_w = list(range(n_win))
                    else:
                        cand_w = [int(x) for x in rng.choice(n_win, size=6, replace=False)]
                    cand_offs = []
                    cand_cnts = []
                    tot_c = 0
                    for w_c in cand_w:
                        if w_c == 0:
                            c_off, c_sf = 0, 0
                        elif w_c == n_win - 1:
                            c_off, c_sf = dlen - rem, min(warm_max, rem // 4)
                        else:
                            c_off, c_sf = w_c * S_w, min(warm_max, rem // 4)
                        sl = h.cats[lo + c_off + c_sf : lo + c_off + rem : 16]
                        c_val = int(np.count_nonzero((sl == 6) | (sl == 7) | (sl == 16) | (sl == 17)))
                        cand_offs.append(c_off)
                        cand_cnts.append(c_val)
                        tot_c += c_val
                    if tot_c > 0:
                        fl = 0.15 * (float(tot_c) / float(len(cand_cnts)))
                        ws = np.asarray([float(c) + fl for c in cand_cnts], dtype=np.float64)
                        ws /= ws.sum()
                        off = cand_offs[int(rng.choice(len(cand_offs), p=ws))]
                    else:
                        off = cand_offs[int(rng.integers(0, len(cand_offs)))]
                else:
                    off = 0
            else:
                off = 0
            s_lo = lo + off
            s_hi = s_lo + take
            seg_ids = h.toks[s_lo:s_hi]
            ids[pos:pos + take] = seg_ids
            c_slice = np.array(h.cats[s_lo:s_hi], dtype=np.uint8, copy=(off > 0))
            if off > 0 and getattr(self.tagger, "canon_lut", None) is not None:
                from data_utils import retag_window_antecedents_
                retag_window_antecedents_(seg_ids, c_slice, self.tagger.canon_lut, copy_cat=7, synth_cat=6)
                retag_window_antecedents_(seg_ids, c_slice, self.tagger.canon_lut, copy_cat=17, synth_cat=16)
            cats[pos:pos + take] = c_slice
            cats_in[pos:pos + take] = c_slice
            sf = min(warm_max, take // 4) if off > 0 else 0
            if sf < take:
                elig[pos + sf:pos + take] = True
            abs_blk[pos:pos + take] = (np.arange(off + 1, off + 1 + take, dtype=np.int64) >> 6).astype(np.int32)
            # Ensure final token of cropped doc is EOS if truncated
            if take < dlen and ids[pos + take - 1] != eos_id:
                ids[pos + take - 1] = eos_id
                cats[pos + take - 1] = 4
            pos += take

        _pad_tail_2048_extra(ids, pos, T, bos_id, eos_id)
        return ids, cats, elig, cats_in, abs_blk
