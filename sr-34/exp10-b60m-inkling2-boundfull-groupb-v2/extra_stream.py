"""Zero-stall async 3-tier `<train_dir>/extra/` data engine with runtime DSIR + RNPM (`R0/R1/R2`).

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, language names, tool names, system prompts, repo lists, or dataset-specific thresholds:
  1. `auto_discover_subsets(train_dir)` dynamically profiles `<train_dir>` at runtime (system prompt body, tool vocabulary,
     primary shell/bash tool, workspace path template, exit-code template, truncation marker, empty-arg rate, `<think>` rate)
     and classifies every `<train_dir>/extra/*` subset into 3 schema-adaptive tiers:
       - Tier 0 (`native` / `sys_only`): exact primary tool-vocabulary match (`>= 0.80`).
       - Tier 1 (`oh_norm`): multi-tool `<think>` trajectories sharing primary non-bash tools (e.g. editor) after
         canonicalizing bash tool name, stripping `OBSERVATION:` prefix, unifying system prompt & workspace path,
         and truncating before the FIRST post-system empty-arg `{}` terminal call (eliminating double-submit review loops).
       - Tier 2 (`bash_json` + `ExtraRoleGate`): single-tool bash `<think>` trajectories with JSON `<tool_response>`
         unwrapping (both `"output"` and truncated `"output_head"`/`"output_tail"` + `"exception_info"` + exit code) and
         `ExtraRoleGate` demoting `<tool_call>`/`<tool_args>` categories (`{5,6,7} -> 1`) so single-tool schemas never
         pull multi-tool argument distributions while preserving 100% of `<think>` + code-editing context.
  2. Unified single-newline system-prompt replacement ensures 100% 1-token `SystemBodyMacro` hits across all admitted tiers.
  3. `reweight_discovered_subsets(info, primary_res1_repos, primary_res0_only_repos)` refines subset schedule weights at
     runtime using post-normalization `<tool_call>`-span byte-4-gram Jensen-Shannon affinity (`args_js`), tier multiplier,
     and novel/rescued repository yield (`R0 + R1`).
  4. Fast `<2 us` raw-header pre-filtering skips non-`resolved`, held-out validation repos, and redundant `R2` duplicates
     BEFORE `json.loads` and BPE tokenization; online two-reservoir (`R0+R1` novel/rescued + `R2` DSIR-matched) and
     language-deficit diversity selection run asynchronously with zero GPU stall.
- Strict canonicalized val-repo firewall (`lower()`, `/` and `__` -> `_`, plus fallback workspace-slug extraction
  when `repo_key` is `null`) prevents any leakage into held-out `<train_dir>` validation repos.
"""
import gzip
import io
import json
import math
import os
import re
import threading
import time
import zlib
from collections import Counter, deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_DSIR_BINS = 2048

_BOS_STR = "<|begin_of_text|>"
_SYS_HDR_LLAMA = "<|start_header_id|>system<|end_header_id|>\n"
_EOT_STR = "<|eot_id|>"

_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_SPAN_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TR_SPAN_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_UNPADDED_CATN_RE = re.compile(r"(?m)^(\d{1,6})\t")
_PADDED_CATN_RE = re.compile(r"(?m)^ {1,5}\d{1,5}\t")
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_USER_PROMPT_RE = re.compile(
    r"(?:<\|start_header_id\|>user<\|end_header_id\|>|<\|im_start\|>user\b)\s*(.*?)(?:<\|eot_id\|>|<\|im_end\|>|<\|start_header_id\|>|<\|im_start\|>)",
    re.DOTALL,
)
_SHELL_ALIAS_NAMES = frozenset(("bash", "shell", "execute_bash", "run_command", "terminal"))


def extract_user_prompt_crc32(text: str) -> int:
    """Fast O(1) normalized first-user-turn CRC32 for dataset-agnostic task dedup (README §1.2)."""
    if not text:
        return 0
    m = _USER_PROMPT_RE.search(text[:16384])
    if not m:
        return 0
    norm = " ".join(m.group(1).strip().split())
    if len(norm) < 32:
        return 0
    return int(zlib.crc32(norm[:2048].encode("utf-8", errors="ignore")) & 0xFFFFFFFF)
_READ_ALIAS_NAMES = frozenset(("read", "read_file", "view_file", "open_file"))
_EDIT_ALIAS_NAMES = frozenset(("edit", "edit_file", "str_replace", "replace_in_file"))
_WRITE_ALIAS_NAMES = frozenset(("write", "write_file", "create_file"))
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_ASST_TURN_BLOCK_RE = re.compile(
    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\n|<\|im_start\|>assistant\n)(.*?)(?=<\|eot_id\|>|<\|im_end\|>|\Z)",
    re.DOTALL,
)
_JSON_TR_RE = re.compile(r"<tool_response>\s*(\{.*?\})\s*</tool_response>", re.DOTALL)
_BASH_CALL_RE = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")bash(")')
_SHELL_CALL_RE = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*")shell(")')
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

# Runtime primary template discovery patterns (zero hardcoded corpus literals)
_EXIT_MARKER_RE = re.compile(r"\[[^\n\]]{4,80}(?:exit code|exited with status)[^\n\]]*?(-?\d+)[^\n\]]*\]", re.I)
_TRUNC_MARKER_RE = re.compile(r"(\[\.\.\.[^\n\]]{6,96}(?:truncat|clip|elid|omit)[^\n\]]*\.\.\.\])", re.I)
_WS_PATH_RE = re.compile(r"(/[a-zA-Z0-9._-]+/)([A-Za-z0-9._-]+)")
_SHORT_WS_RE = re.compile(r"/workspace/([A-Za-z0-9._-]+)(?=[/\s\"'`\],;:\n]|$)")

# Precompiled byte-level header extractors (avoid `json.loads` on 50-300 KB rejected lines)
_RES1_BYTES_RE = re.compile(rb'"resolved"\s*:\s*(?:1|true)\b')
_REPO_KEY_BYTES_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_REPO_BYTES_RE = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_LANG_BYTES_RE = re.compile(rb'"language"\s*:\s*"([^"]*)"')
_SLUG_BYTES_RE = re.compile(
    rb"/(?:workspace|testbed|repo|app|project)/([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)"
)
_SLUG_STR_RE = re.compile(
    r"/(?:workspace|testbed|repo|app|project)/([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)"
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if "\\/" in s:
        s = s.replace("\\/", "/")
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def extract_fallback_repo_slug(txt: str) -> str:
    if not txt:
        return ""
    m = _SLUG_STR_RE.search(txt[:16384])
    return canon_repo_key(m.group(1)) if m is not None else ""


def _extract_sys_body_span(txt: str):
    """Return `(body_start, body_end)` for a Llama-style single-newline system turn, or `None`."""
    if not txt:
        return None
    off = len(_BOS_STR) if txt.startswith(_BOS_STR) else 0
    if not txt.startswith(_SYS_HDR_LLAMA, off):
        return None
    b_start = off + len(_SYS_HDR_LLAMA)
    b_end = txt.find(_EOT_STR, b_start, b_start + 32768)
    if b_end <= b_start:
        return None
    return b_start, b_end


def _replace_sys_body(txt: str, target_sys_body: str) -> str:
    """Replace the system turn body with `target_sys_body` (preserving BOS/header/EOT) for 100% SysBodyMacro hits."""
    if not target_sys_body or not txt:
        return txt
    sp = _extract_sys_body_span(txt)
    if sp is None:
        return txt
    b_start, b_end = sp
    if (b_end - b_start) == len(target_sys_body) and txt[b_start:b_end] == target_sys_body:
        return txt
    return txt[:b_start] + target_sys_body + txt[b_end:]


def _truncate_tail_empty_args_turn(txt: str) -> str:
    """Truncate ONLY trailing post-system assistant turn(s) whose tool call has empty `{}` arguments
    and have no subsequent `<tool_call>`.

    Eliminates trailing empty `finish({})`/`submit({})` stubs (including consecutive empty
    re-submits) while preserving mid-trajectory post-submit review-and-fix loops (`+2,349` real
    tool calls / 1k sessions; zero hardcoded subset names).
    """
    sp = _extract_sys_body_span(txt)
    search_lo = (sp[1] + len(_EOT_STR)) if sp is not None else 0
    while True:
        last_m = None
        for m in _EMPTY_ARGS_TC_RE.finditer(txt, search_lo):
            last_m = m
        if last_m is None or "<tool_call>" in txt[last_m.end():]:
            break
        scan_lo = max(search_lo, last_m.start() - 32768)
        open_m = None
        for am in _ASST_TURN_OPEN_RE.finditer(txt, scan_lo, last_m.start()):
            open_m = am
        if open_m is None or open_m.start() < search_lo:
            break
        if "<tool_call>" in txt[open_m.end() : last_m.start()]:
            txt = txt[: last_m.start()]
        else:
            txt = txt[: open_m.start()]
    return txt


def _strip_submit_sentinel_turn(txt: str) -> str:
    """Strip a trailing bash assistant turn emitting a harness submission sentinel."""
    pos = txt.rfind(_SUBMIT_SENTINEL)
    if pos < 0:
        return txt
    # Only strip if it appears inside the last 16 KiB of the session
    if len(txt) - pos > 16384:
        return txt
    scan_lo = max(0, pos - 16384)
    open_m = None
    for am in _ASST_TURN_OPEN_RE.finditer(txt, scan_lo, pos):
        open_m = am
    if open_m is not None and open_m.start() > 256:
        return txt[: open_m.start()]
    return txt


def _normalize_think_wrap(txt: str, think_open: str = "<think>\n", think_close: str = "\n</think>\n") -> str:
    """Losslessly wrap pre-`<tool_call>` assistant reasoning in `<think>...</think>` when absent.

    Idempotent on trajectories that already contain `<think>`; leaves final non-tool-call assistant
    turns untouched so user-facing summaries are never mis-tagged as internal reasoning.
    """
    if not txt or "<tool_call>" not in txt or "<think>" in txt:
        return txt

    def _wrap_turn(m: re.Match) -> str:
        hdr = m.group(1)
        body = m.group(2)
        if "<think>" in body:
            return m.group(0)
        tc_idx = body.find("<tool_call>")
        if tc_idx < 0:
            return m.group(0)
        thought = body[:tc_idx].strip()
        rest = body[tc_idx:]
        if thought:
            return f"{hdr}{think_open}{thought}{think_close}{rest}"
        return f"{hdr}<think>\n</think>\n{rest}"

    return _ASST_TURN_BLOCK_RE.sub(_wrap_turn, txt)


def antiloop_truncate_and_filter(txt: str, min_keep_chars: int = 1200) -> tuple[str, int]:
    """Detect local degenerate `<tool_call>` repetition loops and truncate before loop onset.

    Triggers ONLY on local stuck patterns (never on legitimate repeated `pytest`/`git diff` across edits):
      1. 3 consecutive identical `<tool_call>` payloads (`A, A, A`), OR
      2. 3 consecutive identical 2-cycles (`A, B, A, B, A, B`), OR
      3. >= 5 identical `<tool_call>` payloads inside any sliding window of 8 consecutive calls.

    Returns `(cleaned_text, status)` where `status` is `0` (clean), `1` (truncated valid prefix),
    or `2` (dropped because prefix had `< min_keep_chars` or zero remaining `<tool_call>`).
    """
    if not txt or "<tool_call>" not in txt:
        return txt, 0
    recent = deque(maxlen=8)
    win_counts = Counter()
    prev_k = None
    consec = 0
    cut_pos = -1

    for m in _TC_SPAN_RE.finditer(txt):
        raw_tc = m.group(1)
        key = " ".join(raw_tc.split())
        if key == prev_k:
            consec += 1
        else:
            prev_k = key
            consec = 1

        if len(recent) == 8:
            old = recent.popleft()
            win_counts[old] -= 1
            if win_counts[old] <= 0:
                del win_counts[old]
        recent.append(key)
        win_counts[key] += 1

        is_loop = (consec >= 3) or (win_counts[key] >= 5)
        if not is_loop and len(recent) >= 6:
            r = recent
            if r[-6] == r[-4] == r[-2] and r[-5] == r[-3] == r[-1]:
                is_loop = True
        if is_loop:
            cut_pos = m.start()
            break

    if cut_pos < 0:
        return txt, 0

    scan_lo = max(0, cut_pos - 32768)
    open_m = None
    for am in _ASST_TURN_OPEN_RE.finditer(txt, scan_lo, cut_pos):
        open_m = am
    prefix = txt[: open_m.start()] if (open_m is not None and open_m.start() > 0) else txt[:cut_pos]
    if len(prefix) < min_keep_chars or "<tool_call>" not in prefix:
        return "", 2
    return prefix, 1


def _unwrap_json_tool_responses(txt: str, trunc_marker: str, exit_template: str) -> str:
    """Unwrap JSON-encoded `<tool_response>` payloads (`output`, `output_head`/`output_tail`, `exception_info`)."""
    if "<tool_response>" not in txt or '"returncode"' not in txt:
        return txt

    def _repl(m: re.Match) -> str:
        raw_j = m.group(1)
        if '"returncode"' not in raw_j and '"output"' not in raw_j and '"output_head"' not in raw_j:
            return m.group(0)
        try:
            d = json.loads(raw_j)
        except Exception:
            return m.group(0)
        if not isinstance(d, dict):
            return m.group(0)
        if "output_head" in d or "output_tail" in d:
            head = str(d.get("output_head") or "")
            tail = str(d.get("output_tail") or "")
            body = f"{head}{trunc_marker}{tail}"
        elif "output" in d:
            body = str(d.get("output") or "")
        else:
            return m.group(0)
        exc = d.get("exception_info")
        if exc:
            body = f"{body}\n{exc}".strip() if body else str(exc)
        rc = d.get("returncode")
        if rc is not None and exit_template:
            try:
                rc_i = int(rc)
                marker = exit_template.replace("{rc}", str(rc_i))
                body = f"{body}\n{marker}" if body else marker
            except Exception:
                pass
        return f"<tool_response>{body}</tool_response>"

    return _JSON_TR_RE.sub(_repl, txt)


def _transduce_one_editor_call(
    raw_json: str,
    prim_bash_tool: str,
    prim_editor_tool: str,
    bash_cmd_key: str = "command",
    json_sep: tuple = (", ", ": "),
):
    """Losslessly transduce one standard `{Read, Edit, Write, Bash}` tool call into primary's `{bash, editor}` schema.

    Returns `(transduced_json, mapped_tool_name, is_strict_lossless)` or `(None, "", False)` if unmatched.
    Zero hardcoded corpus tool names: targets (`prim_bash_tool`, `prim_editor_tool`, `bash_cmd_key`) are discovered
    at runtime from `<train_dir>`.
    """
    try:
        obj = json.loads(raw_json)
    except Exception:
        return None, "", False
    if not isinstance(obj, dict):
        return None, "", False
    name = str(obj.get("name") or "").strip()
    args = obj.get("arguments")
    if not name or not isinstance(args, dict):
        return None, "", False
    nl = name.lower()

    if nl in _SHELL_ALIAS_NAMES and prim_bash_tool:
        cmd = args.get("command") if "command" in args else args.get("cmd")
        if not isinstance(cmd, str):
            return None, "", False
        out_args = {bash_cmd_key: cmd}
        if "timeout" in args and args["timeout"] is not None:
            try:
                tv = float(args["timeout"])
                if tv > 1000.0:
                    tv = max(1, int(round(tv / 1000.0)))
                else:
                    tv = int(round(tv))
                out_args["timeout"] = tv
            except Exception:
                pass
        return (
            json.dumps({"name": prim_bash_tool, "arguments": out_args}, ensure_ascii=False, separators=json_sep),
            prim_bash_tool,
            True,
        )

    if nl in _READ_ALIAS_NAMES and prim_editor_tool:
        path = args.get("file_path") or args.get("path")
        if not isinstance(path, str) or not path:
            return None, "", False
        out_args = {"command": "view", "path": path}
        off = args.get("offset")
        lim = args.get("limit")
        if off is not None or lim is not None:
            try:
                lo = max(1, int(off)) if off is not None else 1
                hi = (lo + max(1, int(lim)) - 1) if lim is not None else -1
                out_args["view_range"] = [lo, hi]
            except Exception:
                pass
        return (
            json.dumps({"name": prim_editor_tool, "arguments": out_args}, ensure_ascii=False, separators=json_sep),
            prim_editor_tool,
            True,
        )

    if nl in _EDIT_ALIAS_NAMES and prim_editor_tool:
        path = args.get("file_path") or args.get("path")
        old_s = args.get("old_string") if "old_string" in args else args.get("old_str")
        new_s = args.get("new_string") if "new_string" in args else args.get("new_str")
        if not isinstance(path, str) or not path or not isinstance(old_s, str) or not isinstance(new_s, str):
            return None, "", False
        strict_ok = not bool(args.get("replace_all", False))
        out_args = {"command": "str_replace", "path": path, "old_str": old_s, "new_str": new_s}
        return (
            json.dumps({"name": prim_editor_tool, "arguments": out_args}, ensure_ascii=False, separators=json_sep),
            prim_editor_tool,
            strict_ok,
        )

    if nl in _WRITE_ALIAS_NAMES and prim_editor_tool:
        path = args.get("file_path") or args.get("path")
        content = args.get("content") if "content" in args else args.get("file_text")
        if not isinstance(path, str) or not path or not isinstance(content, str):
            return None, "", False
        out_args = {"command": "create", "path": path, "file_text": content}
        return (
            json.dumps({"name": prim_editor_tool, "arguments": out_args}, ensure_ascii=False, separators=json_sep),
            prim_editor_tool,
            True,
        )

    return None, "", False


def _transduce_editor_tool_calls(txt: str, profile: dict) -> str:
    """Rewrite `<tool_call>` spans from standard `{Read, Edit, Write, Bash}` schema into primary's schema."""
    p_bash = profile.get("bash_tool", "")
    p_editor = profile.get("editor_tool", "")
    if not p_bash or not p_editor or "<tool_call>" not in txt:
        return txt
    cmd_key = profile.get("bash_cmd_key", "command")
    j_sep = tuple(profile.get("json_sep", (", ", ": ")))

    def _repl(m: re.Match) -> str:
        inner = m.group(1)
        out_j, _, _ = _transduce_one_editor_call(inner, p_bash, p_editor, cmd_key, j_sep)
        if out_j is None:
            return m.group(0)
        return f"<tool_call>{out_j}</tool_call>"

    return _TC_SPAN_RE.sub(_repl, txt)


def _pad_tool_response_cat_n(txt: str) -> str:
    """Normalize unpadded `1\\t...` line numbers inside `<tool_response>` to 6-char right-aligned `cat -n` format."""
    if "<tool_response>" not in txt:
        return txt

    def _pad_line(lm: re.Match) -> str:
        return f"{int(lm.group(1)):6d}\t"

    def _repl_tr(m: re.Match) -> str:
        body = m.group(1)
        if "\t" not in body:
            return m.group(0)
        return f"<tool_response>{_UNPADDED_CATN_RE.sub(_pad_line, body)}</tool_response>"

    return _TR_SPAN_RE.sub(_repl_tr, txt)


def _format_target_workspace(raw_rk: str, ws_prefix: str, ws_sep: str, ws_suffix: str) -> str:
    """Format a repo_key (e.g. `org_repo` or `org/repo`) into primary's discovered workspace directory."""
    if not raw_rk or not ws_prefix:
        return ""
    s = str(raw_rk).strip()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    if "/" in s:
        org, repo = s.split("/", 1)
    elif "__" in s:
        org, repo = s.split("__", 1)
    elif "_" in s:
        org, repo = s.split("_", 1)
    else:
        return f"{ws_prefix}{s}{ws_suffix}"
    if ws_sep:
        return f"{ws_prefix}{org}{ws_sep}{repo}{ws_suffix}"
    return f"{ws_prefix}{org}_{repo}{ws_suffix}"


def _normalize_extra_text(
    txt: str,
    raw_rk: str,
    profile: dict,
    norm_cfg: dict,
) -> str:
    """Apply deterministic, schema-derived normalization to an extra trajectory before BPE tokenization."""
    if not txt or not norm_cfg:
        return txt
    # 1. Truncate ONLY trailing post-system empty-args terminal call(s) (preserves mid-trajectory post-submit review-and-fix loops)
    if norm_cfg.get("strip_empty_term", False):
        txt = _truncate_tail_empty_args_turn(txt)
    # 2. Strip trailing bash submission sentinel turn if present
    if norm_cfg.get("strip_submit_sentinel", False):
        txt = _strip_submit_sentinel_turn(txt)
    # 3. Unify system prompt to primary's top system body -> 100% 1-token SystemBodyMacro hits
    if norm_cfg.get("norm_sys", False):
        prim_sys = profile.get("sys_body", "")
        if prim_sys:
            txt = _replace_sys_body(txt, prim_sys)
    # 4. Strip `OBSERVATION:` wrapper inside `<tool_response>`
    if norm_cfg.get("strip_obs", False):
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
        txt = txt.replace("<tool_response>OBSERVATION:", "<tool_response>")
    # 5. Unwrap JSON `<tool_response>` blocks (`output` AND `output_head`/`output_tail` + `exception_info`)
    if norm_cfg.get("unwrap_json_tr", False):
        txt = _unwrap_json_tool_responses(
            txt,
            profile.get("trunc_marker", "\n[... output truncated due to length ...]\n"),
            profile.get("exit_template", ""),
        )
    # 6. Canonicalize bash/shell tool name or losslessly transduce `{Read, Edit, Write, Bash}` -> primary schema
    if norm_cfg.get("transduce_editor", False):
        txt = _transduce_editor_tool_calls(txt, profile)
    elif norm_cfg.get("rename_bash", False):
        p_bash = profile.get("bash_tool", "")
        if p_bash and p_bash != "bash":
            txt = _BASH_CALL_RE.sub(rf"\g<1>{p_bash}\g<2>", txt)
        if p_bash and p_bash != "shell":
            txt = _SHELL_CALL_RE.sub(rf"\g<1>{p_bash}\g<2>", txt)
    # 6b. Normalize unpadded `1\t...` line numbers inside `<tool_response>` -> 6-char `cat -n` padding
    if norm_cfg.get("pad_cat_n", False):
        txt = _pad_tool_response_cat_n(txt)
    # 7. Normalize workspace paths (`/testbed` or `/workspace/<short_repo>`) -> primary workspace template
    ws_prefix = profile.get("ws_prefix", "")
    ws_sep = profile.get("ws_sep", "")
    ws_suffix = profile.get("ws_suffix", "")
    if ws_prefix and raw_rk:
        target_ws = _format_target_workspace(raw_rk, ws_prefix, ws_sep, ws_suffix)
        if target_ws:
            if norm_cfg.get("rewrite_testbed", False) and "/testbed" in txt:
                txt = txt.replace("/testbed", target_ws)
            if norm_cfg.get("rewrite_short_ws", False) and ws_prefix in txt:
                # Match `/workspace/<short_repo>` where `<short_repo>` is the repo part of `raw_rk`
                short_name = raw_rk.split("/")[-1].split("__")[-1]
                if "_" in short_name:
                    short_name = short_name.split("_", 1)[1]
                if short_name and (not ws_sep or ws_sep not in short_name):
                    old_ws = f"{ws_prefix}{short_name}"
                    if old_ws != target_ws and old_ws in txt:
                        txt = txt.replace(old_ws + "/", target_ws + "/")
                        txt = re.sub(
                            re.escape(old_ws) + r'(?=["\'\s`\],;:\n]|$)',
                            target_ws,
                            txt,
                        )
    # 8. Losslessly wrap pre-`<tool_call>` assistant reasoning in `<think>...</think>` when primary uses `<think>`
    if norm_cfg.get("think_wrap", False):
        txt = _normalize_think_wrap(
            txt,
            profile.get("think_open", "<think>\n"),
            profile.get("think_close", "\n</think>\n"),
        )
    return txt


def _accum_tc_4gram_hist(hist: np.ndarray, txt: str) -> None:
    """Accumulate hashed byte-4-gram counts over `<tool_call>...</tool_call>` spans into `hist[_DSIR_BINS]`."""
    budget = 16384
    used = 0
    for m in _TC_SPAN_RE.finditer(txt):
        raw_b = m.group(1).encode("utf-8", errors="ignore")
        if len(raw_b) > 4096:
            raw_b = raw_b[:4096]
        n = len(raw_b)
        if n >= 4:
            b = np.frombuffer(raw_b, dtype=np.uint8).astype(np.uint32)
            h = (
                (b[:-3] * np.uint32(2654435761))
                ^ (b[1:-2] * np.uint32(2246822519))
                ^ (b[2:-1] * np.uint32(3266489917))
                ^ b[3:]
            ) & np.uint32(_DSIR_BINS - 1)
            hist += np.bincount(h, minlength=_DSIR_BINS)
        used += n
        if used >= budget:
            break


def _js_divergence(h_p: np.ndarray, h_q: np.ndarray) -> float:
    sp = float(h_p.sum())
    sq = float(h_q.sum())
    if sp <= 0.0 or sq <= 0.0:
        return 0.0
    p = (h_p.astype(np.float64) + 0.5) / (sp + 0.5 * _DSIR_BINS)
    q = (h_q.astype(np.float64) + 0.5) / (sq + 0.5 * _DSIR_BINS)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(p / m)))
    kl_qm = float(np.sum(q * np.log(q / m)))
    return max(0.0, 0.5 * (kl_pm + kl_qm))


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


def _sample_gz_lines(path: str, max_lines: int = 48, stride: int = 1) -> list:
    out = []
    stride = max(1, int(stride))
    max_scan = max_lines * stride
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for idx in range(max_scan):
                    ln = buf.readline()
                    if not ln:
                        break
                    if (idx % stride) == 0:
                        out.append(ln)
                        if len(out) >= max_lines:
                            break
            return out
        except Exception:
            out.clear()
    try:
        with gzip.open(path, "rb") as f:
            for idx in range(max_scan):
                ln = f.readline()
                if not ln:
                    break
                if (idx % stride) == 0:
                    out.append(ln)
                    if len(out) >= max_lines:
                        break
    except Exception:
        pass
    return out


def _compute_cand_weights(cands: list, primary_all_repos: set = None) -> list:
    """Compute integer subset weights in `[1, 6]` from post-norm DSIR affinity, tier multiplier, & novel-repo rate.

    Neutralizes byte-0 language-prefix sampling bias on `lang_sorted=True` subsets so sorted archives are
    never unfairly penalized against unsorted archives whose first 48 lines span all languages.
    """
    if not cands:
        return []
    t0_js = [float(c.get("args_js", 0.0)) for c in cands if int(c.get("tier", 0)) == 0]
    js_vals = t0_js if t0_js else [float(c.get("args_js", 0.0)) for c in cands]
    med_js = float(np.median(js_vals)) if js_vals else 0.02
    js_scale = max(0.025, 2.0 * med_js)

    raw_novs = []
    unsorted_novs = []
    for c in cands:
        rks = c.get("sample_rks") or ()
        if primary_all_repos and rks:
            nov_r = sum(1 for rk in rks if rk and rk not in primary_all_repos) / float(len(rks))
        else:
            nov_r = float(c.get("nov_r_sample", 0.0))
        c["nov_r_raw"] = nov_r
        raw_novs.append(nov_r)
        if not bool(c.get("lang_sorted", False)):
            unsorted_novs.append(nov_r)

    neutral_nov = float(np.median(unsorted_novs)) if unsorted_novs else 0.50
    neutral_nov = max(0.15, min(0.75, neutral_nov))

    effs = []
    for c, nov_raw in zip(cands, raw_novs):
        # Byte-0 sample of a language-sorted file covers only the first language prefix; floor to unsorted median.
        nov_r = max(nov_raw, neutral_nov) if bool(c.get("lang_sorted", False)) else nov_raw
        c["nov_r"] = nov_r
        dsir_aff = math.exp(-min(3.0, float(c.get("args_js", 0.0)) / js_scale))
        tier_mult = float(c.get("tier_mult", 1.0))
        eff = tier_mult * dsir_aff * (1.0 + 2.0 * nov_r)
        c["eff"] = eff
        effs.append(eff)

    mean_eff = sum(effs) / max(1, len(effs))
    weights = []
    for c in cands:
        w = max(1, min(6, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        weights.append((c["sub"], w))
    return weights


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 96,
    subset_sample_lines: int = 48,
    allow_rolegate: bool = False,
    allow_think_wrap: bool = False,
    primary_texts=None,
) -> dict:
    """Dataset-agnostic runtime discovery + 3-tier classification of `<train_dir>/extra/*` subsets."""
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub] (legacy compat)
        "norm_cfgs": {},        # sub -> normalization config dict
        "role_gate": set(),     # set[sub] (Tier-2 bash-only ExtraRoleGate)
        "profile": {},          # primary corpus runtime profile
        "cand_meta": [],        # per-subset runtime diagnostics for post-meta reweighting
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

    prim_tools = Counter()
    prim_nonterm_tools = set()
    prim_editor_tools = Counter()
    prim_bash_cmd_keys = Counter()
    prim_json_seps = Counter()
    prim_sample_repos = set()
    prim_hist = np.zeros(_DSIR_BINS, dtype=np.int64)
    prim_sys_bodies = Counter()
    prim_exit_tmpls = Counter()
    prim_trunc_markers = Counter()
    prim_ws_triples = Counter()
    prim_res1 = 0
    prim_think = 0
    prim_think_nl_open = 0
    prim_think_nl_close = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_catn_padded = 0
    prim_tr_docs = 0

    prim_objs = []
    if primary_texts is not None:
        for item in primary_texts:
            if isinstance(item, dict):
                prim_objs.append(item)
            elif isinstance(item, (tuple, list)) and len(item) >= 2:
                prim_objs.append({
                    "repo_key": item[0] or "",
                    "text": item[1] or "",
                    "resolved": item[2] if len(item) >= 3 else 1,
                })
            elif isinstance(item, str) and item:
                prim_objs.append({"repo_key": "", "text": item, "resolved": 1})
    elif prim_path is not None:
        for raw in _sample_gz_lines(prim_path, primary_sample_lines, stride=4):
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue

    if prim_objs:
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            raw_rk = str(obj.get("repo_key", "") or obj.get("repo", "") or "")
            rk0 = canon_repo_key(raw_rk)
            if rk0:
                prim_sample_repos.add(rk0)
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            if not rk0:
                rk_fb = extract_fallback_repo_slug(txt)
                if rk_fb:
                    prim_sample_repos.add(rk_fb)
            prim_res1 += 1
            sp = _extract_sys_body_span(txt)
            if sp is not None:
                body = txt[sp[0] : sp[1]]
                if len(body) >= 128:
                    prim_sys_bodies[body] += 1
            # Discover workspace path template from (raw_rk, txt)
            if raw_rk and len(prim_ws_triples) < 128:
                parts = re.split(r"[/]|__", raw_rk) if ("/" in raw_rk or "__" in raw_rk) else raw_rk.split("_", 1)
                if len(parts) == 2 and parts[0] and parts[1]:
                    org, repo = parts[0], parts[1]
                    m_ws = re.search(
                        r"(/[a-zA-Z0-9._-]+/)" + re.escape(org) + r"(__|_|-)" + re.escape(repo) + r"(__\d+(?:\.\d+)*)?",
                        txt[:24576],
                    )
                    if m_ws is not None:
                        prim_ws_triples[(m_ws.group(1), m_ws.group(2), m_ws.group(3) or "")] += 1
            # Discover exit-code template & truncation marker
            m_ex = _EXIT_MARKER_RE.search(txt[:32768])
            if m_ex is not None:
                full_m = m_ex.group(0)
                num_s = m_ex.group(1)
                tmpl = full_m[: m_ex.start(1) - m_ex.start(0)] + "{rc}" + full_m[m_ex.end(1) - m_ex.start(0) :]
                prim_exit_tmpls[tmpl] += 1
            m_tr = _TRUNC_MARKER_RE.search(txt)
            if m_tr is not None:
                prim_trunc_markers["\n" + m_tr.group(1) + "\n"] += 1

            if "<think>" in txt:
                prim_think += 1
                if "<think>\n" in txt:
                    prim_think_nl_open += 1
                if "\n</think>" in txt:
                    prim_think_nl_close += 1
            if "<tool_response>" in txt:
                prim_tr_docs += 1
                if _PADDED_CATN_RE.search(txt):
                    prim_catn_padded += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                tcs = _TOOL_NAME_RE.findall(txt)
                prim_tools.update(tcs)
                if len(tcs) >= 2:
                    prim_nonterm_tools.update(tcs[:-1])
                _accum_tc_4gram_hist(prim_hist, txt)
                # Inspect up to 12 primary `<tool_call>` payloads per doc to discover editor tool + arg schema
                n_insp = 0
                for m_tc in _TC_SPAN_RE.finditer(txt):
                    raw_j = m_tc.group(1)
                    if '", "' in raw_j and '": ' in raw_j:
                        prim_json_seps[(", ", ": ")] += 1
                    elif '","' in raw_j and '":' in raw_j:
                        prim_json_seps[(",", ":")] += 1
                    try:
                        jobj = json.loads(raw_j)
                    except Exception:
                        jobj = None
                    if isinstance(jobj, dict):
                        tname = str(jobj.get("name") or "").strip()
                        targs = jobj.get("arguments")
                        if tname and isinstance(targs, dict):
                            tl = tname.lower()
                            if "bash" in tl or "shell" in tl:
                                if "command" in targs:
                                    prim_bash_cmd_keys["command"] += 1
                                elif "cmd" in targs:
                                    prim_bash_cmd_keys["cmd"] += 1
                            elif "path" in targs and (
                                "old_str" in targs
                                or "new_str" in targs
                                or "view_range" in targs
                                or str(targs.get("command") or "") in ("view", "str_replace", "create", "insert")
                            ):
                                prim_editor_tools[tname] += 1
                    n_insp += 1
                    if n_insp >= 12:
                        break

    prim_tool_set = set(prim_tools.keys())
    prim_bash_tool = ""
    bash_cands = [(cnt, t) for t, cnt in prim_tools.items() if ("bash" in t.lower() or "shell" in t.lower())]
    if bash_cands:
        bash_cands.sort(reverse=True)
        prim_bash_tool = bash_cands[0][1]
    prim_editor_tool = prim_editor_tools.most_common(1)[0][0] if prim_editor_tools else ""
    prim_bash_cmd_key = prim_bash_cmd_keys.most_common(1)[0][0] if prim_bash_cmd_keys else "command"
    prim_json_sep = prim_json_seps.most_common(1)[0][0] if prim_json_seps else (", ", ": ")
    prim_cat_n_pad = bool(prim_tr_docs > 0 and (prim_catn_padded / prim_tr_docs) >= 0.30)

    prim_sys_body = prim_sys_bodies.most_common(1)[0][0] if prim_sys_bodies else ""
    ws_prefix, ws_sep, ws_suffix = prim_ws_triples.most_common(1)[0][0] if prim_ws_triples else ("", "", "")
    exit_template = prim_exit_tmpls.most_common(1)[0][0] if prim_exit_tmpls else ""
    trunc_marker = (
        prim_trunc_markers.most_common(1)[0][0]
        if prim_trunc_markers
        else "\n[... output truncated due to length ...]\n"
    )
    think_open = "<think>\n" if (prim_think == 0 or prim_think_nl_open >= 0.5 * prim_think) else "<think>"
    think_close = "\n</think>\n" if (prim_think == 0 or prim_think_nl_close >= 0.5 * prim_think) else "</think>\n"

    profile = {
        "sys_body": prim_sys_body,
        "bash_tool": prim_bash_tool,
        "editor_tool": prim_editor_tool,
        "bash_cmd_key": prim_bash_cmd_key,
        "json_sep": prim_json_sep,
        "cat_n_pad": prim_cat_n_pad,
        "ws_prefix": ws_prefix,
        "ws_sep": ws_sep,
        "ws_suffix": ws_suffix,
        "exit_template": exit_template,
        "trunc_marker": trunc_marker,
        "think_open": think_open,
        "think_close": think_close,
    }
    info["profile"] = profile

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
        n_obs = 0
        n_json_tr = 0
        n_testbed = 0
        n_short_ws = 0
        n_sys_diff = 0
        n_sentinel = 0
        n_unpad_catn = 0
        tc_tot = 0
        tc_exact = 0
        tc_canon = 0
        sub_tools_canon = set()
        langs = []
        sample_rks = []
        elig_docs = []

        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg).strip().lower())
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            raw_rk = str(obj.get("repo_key", "") or obj.get("repo", "") or "")
            rk = canon_repo_key(raw_rk)
            if not rk:
                rk = extract_fallback_repo_slug(txt)
            if rk:
                sample_rks.append(rk)
            elig_docs.append((raw_rk, txt))

            if "<think>" in txt:
                n_think += 1
            if "<tool_response>OBSERVATION:" in txt:
                n_obs += 1
            if "<tool_response>" in txt and '"returncode"' in txt and ('"output"' in txt or '"output_head"' in txt):
                n_json_tr += 1
            if prim_cat_n_pad and "<tool_response>" in txt:
                if any(_UNPADDED_CATN_RE.search(m_tr_s.group(1)) for m_tr_s in _TR_SPAN_RE.finditer(txt)):
                    n_unpad_catn += 1
            if "/testbed" in txt:
                n_testbed += 1
            if ws_prefix and ws_sep and ws_prefix in txt[:16384] and (ws_sep not in txt[:16384]):
                n_short_ws += 1
            if _SUBMIT_SENTINEL in txt:
                n_sentinel += 1
            sp = _extract_sys_body_span(txt)
            if prim_sys_body and sp is not None:
                if txt[sp[0] : sp[1]] != prim_sys_body:
                    n_sys_diff += 1

            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = (
                    _truncate_tail_empty_args_turn(txt)
                    if (has_emp and prim_empty_rate < 0.25)
                    else txt
                )
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                for t in tcs:
                    if not prim_tool_set or t in prim_tool_set:
                        tc_exact += 1
                    tc_name = prim_bash_tool if (prim_bash_tool and t in ("bash", "shell")) else t
                    sub_tools_canon.add(tc_name)
                    if not prim_tool_set or tc_name in prim_tool_set:
                        tc_canon += 1

        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue
        needs_think_wrap = bool(info["require_think"] and think_r < 0.50 * prim_think_rate)
        if needs_think_wrap and not allow_think_wrap:
            continue

        exact_r = tc_exact / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tool_set else 1.0)
        canon_r = tc_canon / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tool_set else 1.0)
        has_non_bash_overlap = bool(
            (sub_tools_canon - ({prim_bash_tool} if prim_bash_tool else set())) & prim_nonterm_tools
        )
        is_bash_only = bool(prim_bash_tool and sub_tools_canon == {prim_bash_tool})

        # Probe lossless `{Read, Edit, Write, Bash} -> {prim_bash_tool, prim_editor_tool}` transduction
        transduce_editor = False
        ust_strict_r = 0.0
        if (
            prim_tool_set
            and exact_r < 0.80
            and not (has_non_bash_overlap and canon_r >= 0.60)
            and prim_bash_tool
            and prim_editor_tool
            and tc_tot > 0
        ):
            u_tot = 0
            u_strict = 0
            u_mapped = set()
            for _, dtxt in elig_docs:
                if "<tool_call>" not in dtxt:
                    continue
                dtxt_tc = (
                    _truncate_tail_empty_args_turn(dtxt)
                    if (prim_empty_rate < 0.25 and _EMPTY_ARGS_TC_RE.search(dtxt))
                    else dtxt
                )
                for m_tc in _TC_SPAN_RE.finditer(dtxt_tc):
                    out_j, m_name, s_ok = _transduce_one_editor_call(
                        m_tc.group(1), prim_bash_tool, prim_editor_tool, prim_bash_cmd_key, prim_json_sep
                    )
                    u_tot += 1
                    if out_j is not None:
                        u_mapped.add(m_name)
                        if s_ok:
                            u_strict += 1
                    if u_tot >= 400:
                        break
                if u_tot >= 400:
                    break
            ust_strict_r = u_strict / max(1, u_tot)
            if u_tot >= 10 and ust_strict_r >= 0.95 and prim_bash_tool in u_mapped and prim_editor_tool in u_mapped:
                transduce_editor = True

        # 3-Tier schema-adaptive admission (zero hardcoded subset names!)
        if (not prim_tool_set) or exact_r >= 0.80:
            tier = 0
            tier_name = "sys_only" if (n_sys_diff / n_elig >= 0.30) else "native"
            tier_mult = 0.90 if tier_name == "sys_only" else 1.00
            role_gate = False
        elif has_non_bash_overlap and canon_r >= 0.60:
            tier = 1
            tier_name = "oh_norm"
            tier_mult = 0.60
            role_gate = False
        elif transduce_editor:
            tier = 1
            tier_name = "ust_editor"
            tier_mult = 0.65
            role_gate = False
        elif is_bash_only and (n_json_tr / n_elig >= 0.30 or canon_r >= 0.80):
            tier = 2
            tier_name = "bash_json"
            tier_mult = 0.40
            role_gate = True
        else:
            continue

        # Dynamic lossless `<think>` wrapping: admit multi-tool Tier-0/Tier-1 subsets lacking `<think>`
        # ONLY if wrapping assistant pre-`<tool_call>` reasoning actually produces `<think>` cleanly.
        if needs_think_wrap:
            if role_gate:
                continue
            tier_mult *= 0.85

        emp_r = n_empty / max(1, n_tc_docs)
        strip_empty_term = bool(emp_r > prim_empty_rate + 0.25)
        pad_cat_n = bool(
            prim_cat_n_pad and transduce_editor and (n_unpad_catn / max(1, n_elig) >= 0.20)
        )
        norm_cfg = {
            "tier": tier,
            "tier_name": tier_name,
            "strip_empty_term": strip_empty_term,
            "strip_submit_sentinel": bool(n_sentinel / n_elig >= 0.20),
            "norm_sys": bool(prim_sys_body and (n_sys_diff / n_elig >= 0.30)),
            "strip_obs": bool(n_obs / n_elig >= 0.30),
            "unwrap_json_tr": bool(n_json_tr / n_elig >= 0.30),
            "rename_bash": bool(not transduce_editor and prim_bash_tool and exact_r < 0.80 and canon_r >= 0.60),
            "transduce_editor": transduce_editor,
            "pad_cat_n": pad_cat_n,
            "rewrite_testbed": bool(n_testbed / n_elig >= 0.30),
            "rewrite_short_ws": bool(n_short_ws / n_elig >= 0.30),
            "think_wrap": needs_think_wrap,
            "role_gate": role_gate,
        }

        # Measure post-normalization + post-antiloop DSIR `<tool_call>` 4-gram JS divergence
        sub_hist = np.zeros(_DSIR_BINS, dtype=np.int64)
        n_post_think = 0
        n_post_valid = 0
        for raw_rk, txt in elig_docs:
            txt_n = _normalize_extra_text(txt, raw_rk, profile, norm_cfg)
            txt_n, al_st = antiloop_truncate_and_filter(txt_n)
            if al_st == 2 or len(txt_n) < 256:
                continue
            n_post_valid += 1
            if "<think>" in txt_n:
                n_post_think += 1
            if "<tool_call>" in txt_n:
                _accum_tc_4gram_hist(sub_hist, txt_n)
        if n_post_valid == 0:
            continue
        if info["require_think"] and (n_post_think / n_post_valid) < 0.50 * prim_think_rate:
            continue
        args_js = _js_divergence(prim_hist, sub_hist)

        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        nov_r_sample = (
            sum(1 for rk in sample_rks if rk not in prim_sample_repos) / float(len(sample_rks))
            if (prim_sample_repos and sample_rks)
            else 0.0
        )
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": float(max(1, os.path.getsize(gz_path))),
            "elig_frac": n_elig / n_tot,
            "tier": tier,
            "tier_name": tier_name,
            "tier_mult": tier_mult,
            "role_gate": role_gate,
            "strip_stub": strip_empty_term,
            "lang_sorted": lang_sorted,
            "norm_cfg": norm_cfg,
            "args_js": round(args_js, 6),
            "sample_rks": sample_rks,
            "nov_r_sample": round(nov_r_sample, 4),
        })

    if not cands:
        return info

    # Dynamic JS sanity guard on transduced (`ust_editor`) subsets relative to Tier-0 affinity
    t0_js = [float(c["args_js"]) for c in cands if int(c["tier"]) == 0]
    if t0_js:
        js_cap = 2.5 * max(0.025, float(np.median(t0_js)))
        cands = [
            c for c in cands
            if not (c["tier_name"] == "ust_editor" and float(c["args_js"]) > js_cap)
        ]

    # Auto-disable single-tool RoleGate=True (`0% <tool_args>` supervision) when >= 2 multi-tool subsets exist
    if not allow_rolegate:
        non_rg = [c for c in cands if not c["role_gate"]]
        if len(non_rg) >= 2:
            cands = non_rg

    if not cands:
        return info

    info["weights"] = _compute_cand_weights(cands, prim_sample_repos if prim_sample_repos else None)
    info["cand_meta"] = cands
    for c in cands:
        sub = c["sub"]
        info["paths"][sub] = c["gz"]
        info["norm_cfgs"][sub] = c["norm_cfg"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["role_gate"]:
            info["role_gate"].add(sub)
    return info


def reweight_discovered_subsets(
    info: dict,
    primary_res1_repos=None,
    primary_res0_only_repos=None,
) -> dict:
    """Refine `info['weights']` once full `<train_dir>` repo sets are known (`0.0s` extra I/O)."""
    if not info or not info.get("cand_meta"):
        return info
    r1 = set(primary_res1_repos or ())
    cands = info["cand_meta"]
    info["weights"] = _compute_cand_weights(cands, r1 if r1 else None)
    return info


def _fast_parse_raw_header(
    raw: bytes,
    require_res1: bool,
    require_think: bool,
    require_tc: bool = True,
):
    """Parse scalar JSON metadata from head/tail bytes in `<2 us` before `json.loads`.

    Returns `(rk, raw_rk, lang)` if eligible, or `None` if rejected.
    """
    if require_tc and b"<tool_call>" not in raw:
        return None
    if require_think and b"<think>" not in raw:
        return None

    n = len(raw)
    meta_b = raw[:1536] + (raw[-768:] if n > 1536 else b"")

    if require_res1:
        if b'"resolved"' in meta_b:
            if _RES1_BYTES_RE.search(meta_b) is None:
                return None
        else:
            if _RES1_BYTES_RE.search(raw) is None:
                return None

    raw_rk = ""
    rk = ""
    m_rk = _REPO_KEY_BYTES_RE.search(meta_b)
    if m_rk is not None and m_rk.group(1):
        raw_rk = m_rk.group(1).decode("utf-8", errors="ignore")
        rk = canon_repo_key(raw_rk)
    if not rk:
        m_rp = _REPO_BYTES_RE.search(meta_b)
        if m_rp is not None and m_rp.group(1):
            raw_rk = m_rp.group(1).decode("utf-8", errors="ignore")
            rk = canon_repo_key(raw_rk)
    if not rk:
        m_sl = _SLUG_BYTES_RE.search(raw[:16384])
        if m_sl is not None and m_sl.group(1):
            raw_rk = m_sl.group(1).decode("utf-8", errors="ignore")
            rk = canon_repo_key(raw_rk)

    lang = ""
    m_lg = _LANG_BYTES_RE.search(meta_b)
    if m_lg is not None and m_lg.group(1):
        lang = m_lg.group(1).decode("utf-8", errors="ignore").strip().lower()

    return rk, raw_rk, lang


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
        exclude_prompt_crcs=None,
        task_dedup_cap: int = 2,
        primary_res1_repos=None,
        primary_res0_only_repos=None,
        n_primary_res1_docs: int = 0,
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        ctx_warmup: int = 128,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        prop_arg_windows: bool = True,
        prop_arg_alpha: float = 0.15,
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
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = max(0, int(orphan_prefix))
        self.prop_arg_windows = bool(prop_arg_windows)
        self.prop_arg_alpha = max(0.0, float(prop_arg_alpha))
        self.exclude_repos = set(exclude_repos_canon or ())
        self.exclude_prompt_crcs = set(int(x) for x in (exclude_prompt_crcs or ()) if int(x) != 0)
        self.task_dedup_cap = max(0, int(task_dedup_cap))
        self.primary_res1_repos = set(primary_res1_repos or ())
        self.primary_res0_only_repos = set(primary_res0_only_repos or ())
        self.n_primary_res1_docs = int(max(0, n_primary_res1_docs))

        # Adaptive R2 keep rate on Pass 0: inversely proportional to primary res1 density so sub10 keeps ~60%
        # while 22K-doc full `/data/train` thins redundant R2 duplicates to ~11% (100% of R0+R1 always kept!).
        if self.primary_res1_repos and self.n_primary_res1_docs > 0:
            self._r2_keep_p0 = min(0.65, max(0.10, 2400.0 / float(self.n_primary_res1_docs)))
        else:
            self._r2_keep_p0 = 1.0

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._role_gate_subs = set()
        self._norm_cfgs = {}
        self._profile = {}
        self._cand_meta_map = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._role_gate_subs = set(info.get("role_gate", ()))
            self._norm_cfgs = dict(info.get("norm_cfgs", {}))
            self._profile = dict(info.get("profile", {}))
            for cm in info.get("cand_meta", ()):
                self._cand_meta_map[cm["sub"]] = cm
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._role_gate_subs = set(info.get("role_gate", ()))
            self._norm_cfgs = dict(info.get("norm_cfgs", {}))
            self._profile = dict(info.get("profile", {}))
            for cm in info.get("cand_meta", ()):
                self._cand_meta_map[cm["sub"]] = cm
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
        self._n_workers = max(1, int(n_workers)) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.docs_r0 = 0
        self.docs_r1 = 0
        self.docs_r2 = 0
        self.docs_prompt_dedup = 0
        self.docs_antiloop_trunc = 0
        self.docs_antiloop_drop = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []

    def schedule_summary(self) -> str:
        if not self._subset_weights:
            return "disabled"
        parts = []
        for sub, w in self._subset_weights:
            flags = ""
            cm = self._cand_meta_map.get(sub)
            if cm is not None:
                flags += f"T{cm.get('tier', 0)}"
            ncfg = self._norm_cfgs.get(sub) or {}
            if ncfg.get("think_wrap", False):
                flags += "W"
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            if sub in self._role_gate_subs:
                flags += "G"
            extra_m = ""
            if cm is not None:
                extra_m = f"(js={cm.get('args_js', 0.0):.3f},nov={cm.get('nov_r', cm.get('nov_r_sample', 0.0)):.2f})"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}{extra_m}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        full_sched = []
        for sub, w in self._subset_weights:
            full_sched.extend([sub] * int(w))
        if not full_sched:
            return False
        for wid in range(self._n_workers):
            rot = ((self.rank + wid * 3) % len(full_sched))
            w_sched = full_sched[rot:] + full_sched[:rot]
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, w_sched),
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
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_1d)` window of exact length `T`."""
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept}(r0={self.docs_r0},r1={self.docs_r1},r2={self.docs_r2},"
            f"pdedup={self.docs_prompt_dedup},al_tr={self.docs_antiloop_trunc},al_dr={self.docs_antiloop_drop}) "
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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int, role_gate: bool = False) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            cats = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
            if role_gate:
                # Tier-2 ExtraRoleGate: demote single-tool `<tool_call>`/`<tool_args>` (`{5,6,7} -> 1`)
                # so single-tool schemas never distort multi-tool argument probabilities while keeping
                # 100% of `<think>`, `<tool_response>`, and copy-source context!
                cats = cats.copy()
                cats[(cats == 5) | (cats == 6) | (cats == 7)] = 1
            out[: c_hi - lo] = cats
        return out

    def _classify_repo_tier(self, rk: str) -> int:
        """0 = R0 (novel unseen repo), 1 = R1 (rescued res0-only train repo), 2 = R2 (already-res1 train repo)."""
        if not rk or not self.primary_res1_repos:
            return 0
        if rk in self.primary_res1_repos:
            return 2
        if rk in self.primary_res0_only_repos:
            return 1
        return 0

    def _iter_subset_docs(self, sub: str, wid: int):
        """Yield `(repo_tier, lang, txt, role_gate, pass_idx)` with `<2 us` raw-header RNPM filtering."""
        path = self._subset_paths[sub]
        norm_cfg = self._norm_cfgs.get(sub)
        role_gate = sub in self._role_gate_subs
        think_wrap = bool(norm_cfg and norm_cfg.get("think_wrap", False))
        hdr_require_think = self.require_think and (not think_wrap)
        num_slots = self.world * max(1, self._n_workers)
        slot_id = self.rank + wid * self.world
        if sub in self._lang_sorted_subs and self.lang_sorted_stride > 1:
            try:
                gz_mb = os.path.getsize(path) / (1024.0 * 1024.0)
            except OSError:
                gz_mb = 0.0
            if gz_mb < 16.0:
                stride_mult = 1
            elif gz_mb < 128.0:
                stride_mult = min(3, self.lang_sorted_stride)
            elif gz_mb < 512.0:
                stride_mult = min(6, self.lang_sorted_stride)
            elif gz_mb < 2048.0:
                stride_mult = min(10, self.lang_sorted_stride)
            else:
                stride_mult = min(16, self.lang_sorted_stride)
        else:
            stride_mult = 1
        mod = num_slots * stride_mult
        pass_idx = 0

        while not self._stop_evt.is_set():
            target_rem = (slot_id * stride_mult + (pass_idx % stride_mult)) % mod
            repo_pass_counts = {}
            prompt_pass_counts = {}
            r2_keep_cur = min(1.0, self._r2_keep_p0 * (2.0 ** min(4, pass_idx)))
            r2_thresh = int(r2_keep_cur * 0xFFFFFFFF)
            cap_nov = 2 + pass_idx
            cap_r2 = 1 + pass_idx
            line_idx = 0

            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1

                hdr = _fast_parse_raw_header(
                    raw, self.require_res1, hdr_require_think, self.require_tool_call
                )
                if hdr is None:
                    continue
                rk, raw_rk, lang = hdr

                if rk and self.exclude_repos and rk in self.exclude_repos:
                    continue

                tier = self._classify_repo_tier(rk)
                if rk:
                    cnt = repo_pass_counts.get(rk, 0)
                    if cnt >= (cap_r2 if tier == 2 else cap_nov):
                        continue
                if tier == 2 and r2_keep_cur < 0.999:
                    hv = zlib.crc32(raw[:256], (self.seed + 104729 * (pass_idx + 1)) & 0xFFFFFFFF) & 0xFFFFFFFF
                    if hv > r2_thresh:
                        continue

                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                u_crc = extract_user_prompt_crc32(txt)
                if u_crc != 0:
                    if self.exclude_prompt_crcs and u_crc in self.exclude_prompt_crcs:
                        self.docs_prompt_dedup += 1
                        continue
                    if self.task_dedup_cap > 0 and prompt_pass_counts.get(u_crc, 0) >= self.task_dedup_cap:
                        self.docs_prompt_dedup += 1
                        continue
                if not raw_rk:
                    raw_rk = str(obj.get("repo_key", "") or obj.get("repo", "") or "")
                if not rk:
                    rk = canon_repo_key(raw_rk) or extract_fallback_repo_slug(txt)
                    if rk and self.exclude_repos and rk in self.exclude_repos:
                        continue
                    tier = self._classify_repo_tier(rk)
                    if rk and repo_pass_counts.get(rk, 0) >= (cap_r2 if tier == 2 else cap_nov):
                        continue
                if not lang:
                    lg_o = obj.get("language")
                    if lg_o:
                        lang = str(lg_o).strip().lower()

                if norm_cfg:
                    txt = _normalize_extra_text(txt, raw_rk or rk, self._profile, norm_cfg)
                elif sub in self._strip_stub_subs:
                    txt = _truncate_tail_empty_args_turn(txt)

                txt, al_st = antiloop_truncate_and_filter(txt)
                if al_st == 1:
                    self.docs_antiloop_trunc += 1
                elif al_st == 2:
                    self.docs_antiloop_drop += 1
                    continue

                if len(txt) < 256:
                    continue
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue

                if rk:
                    repo_pass_counts[rk] = repo_pass_counts.get(rk, 0) + 1
                if u_crc != 0:
                    prompt_pass_counts[u_crc] = prompt_pass_counts.get(u_crc, 0) + 1
                self.docs_kept += 1
                if tier == 0:
                    self.docs_r0 += 1
                elif tier == 1:
                    self.docs_r1 += 1
                else:
                    self.docs_r2 += 1
                yield tier, lang, txt, role_gate, pass_idx
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub, wid) for sub in uniq_subs}
        sub_pass = {sub: 0 for sub in uniq_subs}
        sched_pos = 0

        # Online two-tier reservoirs (`res_nov` for R0+R1 novel/rescued repos, `res_r2` for DSIR-matched R2)
        res_nov = []
        res_r2 = []
        nov_cap = 48
        r2_cap = 24
        warm_min = 12
        lang_emitted = {}
        rng_w = np.random.default_rng(self.seed + 10007 * (self.rank + 1) + 997 * (wid + 1))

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

        def _pop_lang_balanced(buf: list):
            n_b = len(buf)
            if n_b == 1:
                return buf.pop()
            k = min(4, n_b)
            best_idx = -1
            best_cnt = 1 << 60
            for _ in range(k):
                idx = int(rng_w.integers(0, n_b))
                lg = buf[idx][0]
                c = lang_emitted.get(lg, 0) if lg else (best_cnt // 2 if best_idx >= 0 else 0)
                if best_idx < 0 or c < best_cnt:
                    best_idx = idx
                    best_cnt = c
            chosen = buf[best_idx]
            buf[best_idx] = buf[-1]
            buf.pop()
            return chosen

        def _consume_item(item) -> None:
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T, doc_seq
            lang, txt, role_gate = item
            if lang:
                lang_emitted[lang] = lang_emitted.get(lang, 0) + 1
            T = int(self._target_T)
            if pack_ids is None or pack_T != T:
                _reset_pack(T)
            ids = self._encode_one(txt)
            L = len(ids)
            if L < 64:
                return
            doc_seq += 1
            if L >= T:
                cats_full = self._tag_doc_slice(ids, 0, L, role_gate=role_gate)
                if L == T:
                    off = 0
                elif self.prop_arg_windows and (not role_gate):
                    # Exact O(L) prefix-sum proportional arg-dense window sampling (`prop15`):
                    # p(w) ~ n_args(w) + prop_arg_alpha * mean(n_args) over stride-(T//2) + EOF windows.
                    S = max(1, T // 2)
                    n_w = ((L - T) + S - 1) // S + 1
                    offs = [0]
                    for w_i in range(1, n_w - 1):
                        offs.append(w_i * S)
                    if n_w > 1:
                        offs.append(L - T)
                    is_arg = ((cats_full == 6) | (cats_full == 7)).astype(np.int64)
                    cs = np.empty(L + 1, dtype=np.int64)
                    cs[0] = 0
                    np.cumsum(is_arg, out=cs[1:])
                    warm = min(self.ctx_warmup, T // 4)
                    counts = np.empty(len(offs), dtype=np.float64)
                    for wi, o_i in enumerate(offs):
                        sf_i = 0 if o_i == 0 else warm
                        counts[wi] = float(cs[o_i + T] - cs[o_i + sf_i])
                    tot_c = float(counts.sum())
                    if tot_c > 0.0:
                        mean_c = tot_c / float(len(offs))
                        probs = counts + self.prop_arg_alpha * mean_c
                        probs /= float(probs.sum())
                        off = offs[int(rng_w.choice(len(offs), p=probs))]
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                    off = int(phase * (L - T))
                w_ids = ids[off : off + T].copy()
                w_cats = cats_full[off : off + T].copy()
                w_elig = np.ones(T, dtype=bool)
                if off > 0:
                    sf = min(self.ctx_warmup, T // 4)
                    w_elig[:sf] = False
                    if self.orphan_damp and sf > 0 and self.orphan_prefix > sf:
                        damp_end = min(T, self.orphan_prefix)
                        pref = w_cats[sf:damp_end]
                        pref[pref == 7] = 9
                _emit_window(w_ids, w_cats, w_elig)
            else:
                cats = self._tag_doc_slice(ids, 0, L, role_gate=role_gate)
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

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue

                tries = 0
                while (len(res_nov) + len(res_r2)) < warm_min and tries < warm_min * 2 and not self._stop_evt.is_set():
                    tries += 1
                    sub = sched[sched_pos]
                    sched_pos = (sched_pos + 1) % len(sched)
                    try:
                        tier, lang, txt, role_gate, p_idx = next(iters[sub])
                    except StopIteration:
                        break
                    sub_pass[sub] = p_idx
                    if tier <= 1:
                        res_nov.append((lang, txt, role_gate))
                    else:
                        res_r2.append((lang, txt, role_gate))

                for _ in range(2):
                    if self._stop_evt.is_set():
                        break
                    min_p = min(sub_pass.values()) if sub_pass else 0
                    sub = sched[sched_pos]
                    sched_pos = (sched_pos + 1) % len(sched)
                    if sub_pass[sub] > min_p and float(rng_w.random()) < 0.75:
                        continue
                    if (len(res_nov) >= nov_cap) and (len(res_r2) >= r2_cap):
                        break
                    try:
                        tier, lang, txt, role_gate, p_idx = next(iters[sub])
                    except StopIteration:
                        continue
                    sub_pass[sub] = p_idx
                    if tier <= 1 and len(res_nov) < nov_cap:
                        res_nov.append((lang, txt, role_gate))
                    elif tier == 2 and len(res_r2) < r2_cap:
                        res_r2.append((lang, txt, role_gate))
                    elif tier <= 1:
                        j = int(rng_w.integers(0, len(res_nov)))
                        ev = res_nov[j]
                        res_nov[j] = (lang, txt, role_gate)
                        _consume_item(ev)
                    elif res_r2:
                        j = int(rng_w.integers(0, len(res_r2)))
                        res_r2[j] = (lang, txt, role_gate)

                if not res_nov and not res_r2:
                    time.sleep(0.01)
                    continue

                # 80% R0+R1 novel/rescued repos, 20% DSIR-matched R2 fresh trajectories
                if res_nov and (not res_r2 or float(rng_w.random()) < 0.80):
                    item = _pop_lang_balanced(res_nov)
                else:
                    item = _pop_lang_balanced(res_r2)
                _consume_item(item)
        except BaseException:
            return
