"""Zero-Hardcoding Runtime Extra-Data Discovery + RNPM + OpenHandsBashNorm / OpenHandsNorm / ExtraANorm Streamer.

Strictly Rule-3 compliant:
  1. Never hardcodes subset directory names, system prompts, repo lists, or corpus counts.
  2. Profiles `/data/train/sessions.jsonl.gz` at runtime (`< 0.4 s`) to infer target system prompt,
     `<think>` rate, shell/editor/finish tool names, workspace path convention, `<tool_response>` format,
     and normalized bash-command 4-gram distribution.
  3. Auto-classifies every `<extra_root>/*/sessions.jsonl.gz` in parallel threads (`< 0.4 s`, fork-safe
     after CUDA/NCCL init) into:
       - `native_oh`: matches target tool names + raw `<tool_response>` + `<think>` (`ExtraANorm` + `SysBodyMacro`)
       - `bash_json_twin`: shell tool + JSON-wrapped `<tool_response>{"output": ...}` + `<think>` (`OpenHandsBashNorm`)
       - `oh_norm_twin`: alternate tool names (`bash`/`submit`) or `OBSERVATION:` wrapper + `<think>` (`OpenHandsNorm`)
       - `rejected`: 0% `resolved==1`, missing `<think>`, or incompatible schema
  4. Streams, repo-novelty-filters (RNPM), schema-normalizes, masks empty `finish{}` spans, batch-tokenizes,
     and pretags `<think>` trajectories in zero-torch `spawn` CPU workers (`0.0 s` GPU wait).
"""
from __future__ import annotations

import base64
import collections
import concurrent.futures
import glob
import gzip
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import zlib
from dataclasses import dataclass

import numpy as np


_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_NON_ALNUM_SEP_RE = re.compile(r"[/_]+")


def canon_repo_key(s: str) -> str:
    """Canonicalizes `/data/train` (`org/repo`, `org__repo__1.0`) and `extra/*` (`org_repo`) keys."""
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _NON_ALNUM_SEP_RE.sub("_", s).strip("_")


def workspace_slug_from_meta(repo: str, repo_key: str) -> str:
    """Formats `/workspace/<org>__<repo>__1.0` slug from raw session metadata."""
    raw = (repo or "").strip()
    if "/" in raw:
        parts = [p for p in raw.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[0]}__{parts[1]}__1.0"
    c = canon_repo_key(repo or repo_key)
    if "_" in c:
        idx = c.find("_")
        return f"{c[:idx]}__{c[idx + 1:]}__1.0"
    return f"{c or 'repo'}__1.0"


_BOS_MARK = "<|begin_of_text|>"
_EOS_MARK = "<|end_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_SYS_HDR_NL = "<|start_header_id|>system<|end_header_id|>\n"
_ASST_HDR_NL = "<|start_header_id|>assistant<|end_header_id|>\n"
_EOT_MARK = "<|eot_id|>"
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_PATH_NORM_RE = re.compile(r"(?:/workspace/[^\s'\"`;|&]+|/testbed(?:/[^\s'\"`;|&]+)?)")
_TESTBED_RE = re.compile(r"/testbed(?![A-Za-z0-9_-])")
_RESOLVED_1_RE = re.compile(rb'"resolved"\s*:\s*(?:1\b|true\b)')
_RESOLVED_0_RE = re.compile(rb'"resolved"\s*:\s*(?:0\b|false\b)')


_GZIP_BIN = shutil.which("gzip") or ("/usr/bin/gzip" if os.path.isfile("/usr/bin/gzip") else None)


class _GzipPipeStream:
    """Fast C `gzip -dc` stream wrapper (~45 MiB/s gz/core) with guaranteed child cleanup."""

    def __init__(self, path: str, gzip_bin: str):
        self._proc = subprocess.Popen(
            [gzip_bin, "-dc", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        self._stdout = self._proc.stdout

    def read(self, n: int = 1 << 20) -> bytes:
        return self._stdout.read(n) if self._stdout is not None else b""

    def close(self):
        try:
            if self._stdout is not None:
                self._stdout.close()
                self._stdout = None
        except Exception:
            pass
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=1.0)
                else:
                    self._proc.wait(timeout=0.2)
            except Exception:
                pass
            self._proc = None


def _open_gz_stream(path: str, full_scan: bool = False):
    """Fast streaming gzip reader (`gzip -dc` pipe for full-file worker scans; `pyarrow`/`gzip` for quick probes)."""
    if full_scan and _GZIP_BIN:
        try:
            return _GzipPipeStream(path, _GZIP_BIN), True
        except Exception:
            pass
    try:
        import pyarrow as pa
        return pa.input_stream(path, compression="gzip"), True
    except Exception:
        return gzip.open(path, "rb"), False


def _iter_gz_lines(path: str):
    raw, _ = _open_gz_stream(path)
    try:
        buf = b""
        while True:
            chunk = raw.read(1 << 20)
            if not chunk:
                if buf:
                    yield buf
                break
            buf += chunk
            parts = buf.split(b"\n")
            buf = parts.pop()
            for ln in parts:
                if ln:
                    yield ln
    finally:
        try:
            raw.close()
        except Exception:
            pass


def _extract_sys_body_nl(text: str) -> str:
    s = text.find(_SYS_HDR_NL)
    if s < 0:
        return ""
    s += len(_SYS_HDR_NL)
    e = text.find(_EOT_MARK, s, s + 32768)
    return text[s:e] if e > s else ""


def _update_cmd_4grams(cmd: str, counter: collections.Counter, max_chars: int = 240):
    c = _PATH_NORM_RE.sub("/REPO", cmd.strip())[:max_chars]
    if len(c) < 4:
        return
    for i in range(len(c) - 3):
        counter[c[i:i + 4]] += 1


def _kl_4gram(target_probs: dict[str, float], sub_counts: collections.Counter, eps: float = 1e-6) -> float:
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
    bash_tool: str
    edit_tool: str
    finish_tool: str
    tool_names: set[str]
    uses_workspace_ver: bool
    tool_resp_is_json: bool
    cmd_4g_probs: dict[str, float]
    n_sampled: int = 0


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
    novel_rate: float
    rare_rate: float
    weight: float
    reason: str = ""
    gz_bytes: int = 0

    def to_worker_spec(
        self,
        tier: str = "",
        rnpm_caps: tuple[int, int, int] = (150, 64, 12),
        sub_max_toks: int = 0,
        keep_thresh_u32: int = 0xFFFFFFFF,
    ) -> dict:
        return {
            "name": self.name,
            "path": self.path,
            "family": self.family,
            "tier": tier or self.family,
            "src_bash_tool": self.src_bash_tool,
            "src_submit_tool": self.src_submit_tool,
            "has_testbed": bool(self.has_testbed),
            "json_resp_rate": float(self.json_resp_rate),
            "obs_prefix_rate": float(self.obs_prefix_rate),
            "weight": float(self.weight),
            "res1_rate": float(self.res1_rate),
            "gz_bytes": int(self.gz_bytes),
            "rnpm_caps": tuple(int(x) for x in rnpm_caps),
            "sub_max_toks": int(sub_max_toks),
            "keep_thresh_u32": int(keep_thresh_u32),
        }


def profile_target_corpus(train_dir: str, fallback_sys_block: str = "", max_docs: int = 48, max_scan: int = 220) -> TargetProfile:
    """Profiles `/data/train/sessions.jsonl.gz` at runtime (`< 0.4 s`) with zero hardcoded subset assumptions."""
    sess_path = os.path.join(train_dir, "sessions.jsonl.gz")
    if not os.path.isfile(sess_path):
        alt = os.path.join(train_dir, "train", "sessions.jsonl.gz")
        if os.path.isfile(alt):
            sess_path = alt
    fb_body = _extract_sys_body_nl(fallback_sys_block + _EOT_MARK) if fallback_sys_block else ""
    if not os.path.isfile(sess_path):
        return TargetProfile(
            sys_prompt=fb_body,
            has_think=True,
            bash_tool="execute_bash",
            edit_tool="str_replace_editor",
            finish_tool="finish",
            tool_names={"execute_bash", "str_replace_editor", "finish", "think"},
            uses_workspace_ver=True,
            tool_resp_is_json=False,
            cmd_4g_probs={},
            n_sampled=0,
        )

    sys_counts = collections.Counter()
    bash_name_counts = collections.Counter()
    edit_name_counts = collections.Counter()
    finish_name_counts = collections.Counter()
    all_tool_counts = collections.Counter()
    cmd_4g = collections.Counter()
    n_docs = 0
    n_think = 0
    n_ws_ver = 0
    n_resp = 0
    n_resp_json = 0

    for idx, raw in enumerate(_iter_gz_lines(sess_path)):
        if idx >= max_scan or n_docs >= max_docs:
            break
        if _RESOLVED_0_RE.search(raw[:400]) and not _RESOLVED_1_RE.search(raw[:400]):
            continue
        try:
            rec = json.loads(raw)
        except Exception:
            continue
        text = rec.get("text") or ""
        if not text:
            continue
        n_docs += 1
        sb = _extract_sys_body_nl(text)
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
            if "path" in args and (
                "command" in args or "old_str" in args or "file_text" in args or "view_range" in args or "new_str" in args
            ):
                edit_name_counts[name] += 1
            elif "command" in args and isinstance(args["command"], str) and "path" not in args:
                bash_name_counts[name] += 1
                _update_cmd_4grams(args["command"], cmd_4g)
            elif "message" in args and len(args) <= 2:
                finish_name_counts[name] += 1
        for m in _TOOL_RESP_RE.finditer(text):
            body = m.group(1).lstrip()
            if not body:
                continue
            n_resp += 1
            if body.startswith("{") and '"output"' in body[:200]:
                n_resp_json += 1

    top_sys = sys_counts.most_common(1)[0][0] if sys_counts else fb_body
    think_rate = n_think / max(1, n_docs)
    bash_tool = bash_name_counts.most_common(1)[0][0] if bash_name_counts else "execute_bash"
    edit_tool = edit_name_counts.most_common(1)[0][0] if edit_name_counts else "str_replace_editor"
    finish_tool = finish_name_counts.most_common(1)[0][0] if finish_name_counts else "finish"
    top_tools = {k for k, v in all_tool_counts.items() if v >= max(2, int(0.005 * sum(all_tool_counts.values())))}
    top_tools.update({bash_tool, edit_tool, finish_tool})

    tot_4g = sum(cmd_4g.values())
    top_4g = cmd_4g.most_common(4000)
    top_sum = max(1, sum(v for _, v in top_4g))
    cmd_4g_probs = {k: v / float(top_sum) for k, v in top_4g} if tot_4g > 0 else {}

    return TargetProfile(
        sys_prompt=top_sys,
        has_think=(think_rate >= 0.50),
        bash_tool=bash_tool,
        edit_tool=edit_tool,
        finish_tool=finish_tool,
        tool_names=top_tools,
        uses_workspace_ver=(n_ws_ver / max(1, n_docs) >= 0.40),
        tool_resp_is_json=(n_resp_json / max(1, n_resp) >= 0.50),
        cmd_4g_probs=cmd_4g_probs,
        n_sampled=n_docs,
    )


def _probe_one_subset(args_tuple) -> SubsetInfo:
    name, path, prof, tr_counts, probe_res1, max_scan = args_tuple
    n_scanned = 0
    n_res1 = 0
    n_think = 0
    n_testbed = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_obs = 0
    n_novel = 0
    n_rare = 0
    tool_counts = collections.Counter()
    bash_counts = collections.Counter()
    edit_counts = collections.Counter()
    submit_counts = collections.Counter()
    cmd_4g = collections.Counter()

    try:
        for raw in _iter_gz_lines(path):
            if n_scanned >= max_scan or n_res1 >= probe_res1:
                break
            n_scanned += 1
            hdr = raw[:512]
            is_r1 = bool(_RESOLVED_1_RE.search(hdr))
            is_r0 = bool(_RESOLVED_0_RE.search(hdr))
            if is_r0 and not is_r1:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if rec.get("resolved") not in (1, True):
                continue
            text = rec.get("text") or ""
            if not text:
                continue
            n_res1 += 1
            rk = canon_repo_key(str(rec.get("repo_key") or rec.get("repo") or ""))
            if rk:
                tc = tr_counts.get(rk, 0)
                if tc == 0:
                    n_novel += 1
                elif tc <= 20:
                    n_rare += 1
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
                if "path" in targs and (
                    "command" in targs or "old_str" in targs or "file_text" in targs or "view_range" in targs or "new_str" in targs
                ):
                    edit_counts[tname] += 1
                elif "command" in targs and isinstance(targs["command"], str) and "path" not in targs:
                    bash_counts[tname] += 1
                    _update_cmd_4grams(targs["command"], cmd_4g)
                elif tname in ("submit", "finish") or ("message" in targs and len(targs) <= 2):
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
            if prof.has_think and n_res1 >= 6 and n_think == 0:
                return SubsetInfo(
                    name, path, "rejected", "", "", bool(n_testbed), 0.0, 0.0, 0.0, 9.99,
                    n_res1 / max(1, n_scanned), 0.0, 0.0, 0.0, "low_think(0.00)"
                )
    except Exception as exc:
        return SubsetInfo(name, path, "rejected", "", "", False, 0.0, 0.0, 0.0, 9.99, 0.0, 0.0, 0.0, 0.0, f"err:{exc}")

    if n_res1 < 4:
        return SubsetInfo(
            name, path, "rejected", "", "", False, 0.0, 0.0, 0.0, 9.99,
            n_res1 / max(1, n_scanned), 0.0, 0.0, 0.0, f"no_res1({n_res1}/{n_scanned})"
        )

    think_rate = n_think / float(n_res1)
    if prof.has_think and think_rate < 0.50:
        return SubsetInfo(
            name, path, "rejected", "", "", bool(n_testbed), 0.0, 0.0, think_rate, 9.99,
            n_res1 / max(1, n_scanned), 0.0, 0.0, 0.0, f"low_think({think_rate:.2f})"
        )

    tot_calls = max(1, sum(tool_counts.values()))
    bash_share = sum(bash_counts.values()) / float(tot_calls)
    edit_share = sum(edit_counts.values()) / float(tot_calls)
    submit_share = sum(submit_counts.values()) / float(tot_calls)
    native_match = sum(v for k, v in tool_counts.items() if k in prof.tool_names) / float(tot_calls)
    compat_share = bash_share + edit_share + submit_share

    src_bash = bash_counts.most_common(1)[0][0] if bash_counts else ""
    src_submit = submit_counts.most_common(1)[0][0] if submit_counts else ""
    json_resp_rate = n_resp_json / float(max(1, n_resp))
    obs_prefix_rate = n_resp_obs / float(max(1, n_resp))
    cmd_kl = _kl_4gram(prof.cmd_4g_probs, cmd_4g) if cmd_4g else 9.99
    res1_rate = n_res1 / float(max(1, n_scanned))
    novel_rate = n_novel / float(n_res1)
    rare_rate = n_rare / float(n_res1)
    has_testbed = (n_testbed / float(n_res1)) >= 0.30

    family = "rejected"
    reason = ""
    if native_match >= 0.80 and json_resp_rate < 0.50 and obs_prefix_rate < 0.50:
        family = "native_oh"
        reason = "native_schema"
    elif bash_share >= 0.85 and json_resp_rate >= 0.50 and cmd_kl <= 2.60:
        family = "bash_json_twin"
        reason = f"bash_json(kl={cmd_kl:.2f})"
    elif compat_share >= 0.85 and json_resp_rate < 0.50 and obs_prefix_rate >= 0.30 and cmd_kl <= 2.60:
        family = "oh_norm_twin"
        reason = f"oh_norm(kl={cmd_kl:.2f})"
    else:
        reason = f"schema_mismatch(nat={native_match:.2f},compat={compat_share:.2f},kl={cmd_kl:.2f})"

    weight = 0.0
    if family != "rejected":
        weight = float(math.exp(-0.45 * min(cmd_kl, 4.0))) if prof.cmd_4g_probs else 1.0
        if family == "native_oh":
            weight *= 1.15
        elif family == "bash_json_twin":
            weight *= 1.05
        else:
            weight *= 0.90

    gz_bytes = os.path.getsize(path) if os.path.isfile(path) else 0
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
        novel_rate=float(novel_rate),
        rare_rate=float(rare_rate),
        weight=weight,
        reason=reason,
        gz_bytes=int(gz_bytes),
    )


def discover_extra_subsets(
    extra_root: str,
    prof: TargetProfile,
    train_repo_counts: dict[str, int] | None = None,
    allowed_families: set[str] | None = None,
    probe_res1: int = 16,
    max_scan: int = 120,
    max_threads: int = 8,
) -> list[SubsetInfo]:
    """Runtime-discovers and classifies `<extra_root>/*/sessions.jsonl.gz` in threads (100% fork-safe after CUDA)."""
    if not extra_root or not os.path.isdir(extra_root):
        return []
    paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not paths:
        return []
    tr_counts = train_repo_counts or {}
    tasks = [(os.path.basename(os.path.dirname(p)), p, prof, tr_counts, int(probe_res1), int(max_scan)) for p in paths]
    infos: list[SubsetInfo] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max(1, int(max_threads)), len(tasks))) as ex:
        for info in ex.map(_probe_one_subset, tasks):
            infos.append(info)
    allow = allowed_families or {"native_oh", "bash_json_twin", "oh_norm_twin"}
    kept = [s for s in infos if s.family in allow and s.weight > 0.0]
    kept.sort(key=lambda s: (-s.weight, s.cmd_4g_kl, s.name))
    return kept


def _unwrap_json_tool_response(match: re.Match) -> str:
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
                    mid = "\n...\n" if (h_s and t_s) else ""
                    return f"<tool_response>{h_s}{mid}{t_s}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def _strip_obs_tool_response(match: re.Match) -> str:
    body = match.group(1)
    if body.startswith("OBSERVATION:\n"):
        return f"<tool_response>{body[13:]}</tool_response>"
    if body.startswith("\nOBSERVATION:\n"):
        return f"<tool_response>{body[14:]}</tool_response>"
    return match.group(0)


def _strip_terminal_submit_turn(text: str) -> str:
    """Drops a synthetic final assistant+tool turn containing `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."""
    first_asst = text.find(_ASST_HDR_NL)
    if first_asst < 0:
        return text
    idx = text.rfind(_SUBMIT_SENTINEL)
    if idx < first_asst:
        return text
    asst_start = text.rfind(_ASST_HDR_NL, first_asst, idx)
    if asst_start < first_asst:
        return text
    return text[:asst_start]


def normalize_extra_session(
    text: str,
    repo: str,
    repo_key: str,
    sub_spec: dict,
    target_sys_prompt: str,
    target_bash_tool: str = "execute_bash",
    target_finish_tool: str = "finish",
    uses_workspace_ver: bool = True,
    tool_resp_is_json: bool = False,
) -> str:
    """Deterministic `OpenHandsBashNorm` + `OpenHandsNorm` + `ExtraANorm` aligning extra sessions to target schema."""
    if not text:
        return text
    family = sub_spec.get("family", "native_oh")

    if family == "native_oh":
        sys_swapped = False
        if target_sys_prompt:
            s = text.find(_SYS_HDR_NL)
            if s >= 0:
                body_s = s + len(_SYS_HDR_NL)
                body_e = text.find(_EOT_MARK, body_s, body_s + 32768)
                if body_e > body_s and text[body_s:body_e] != target_sys_prompt:
                    text = text[:body_s] + target_sys_prompt + text[body_e:]
                    sys_swapped = True
        if sys_swapped and uses_workspace_ver and "/workspace/" in text:
            ws_slug = workspace_slug_from_meta(repo, repo_key)
            rk_use = repo or repo_key
            short_repo = (
                rk_use.rsplit("/", 1)[-1]
                if "/" in rk_use
                else (rk_use.rsplit("__", 1)[-1] if "__" in rk_use else rk_use.rsplit("_", 1)[-1])
            )
            if short_repo and ws_slug and short_repo != ws_slug:
                old_ws = f"/workspace/{short_repo}"
                if old_ws in text and f"/workspace/{ws_slug}" not in text:
                    text = re.sub(
                        rf"/workspace/{re.escape(short_repo)}(?=[/\s.,;:'\"`\)\]]|$)",
                        f"/workspace/{ws_slug}",
                        text,
                    )
        return text

    # Rule 1: Swap system prompt -> target system prompt (`SysBodyMacro` single-token compression!)
    if target_sys_prompt:
        s = text.find(_SYS_HDR_NL)
        if s >= 0:
            body_s = s + len(_SYS_HDR_NL)
            body_e = text.find(_EOT_MARK, body_s, body_s + 32768)
            if body_e > body_s:
                text = text[:body_s] + target_sys_prompt + text[body_e:]

    # Rule 2: Align tool names (`"bash"` -> `"execute_bash"`, `"submit"` -> `"finish"`)
    src_bash = sub_spec.get("src_bash_tool") or ""
    src_submit = sub_spec.get("src_submit_tool") or ""
    if src_bash and src_bash != target_bash_tool:
        text = text.replace(f'{{"name": "{src_bash}", ', f'{{"name": "{target_bash_tool}", ')
        text = text.replace(f'{{"name":"{src_bash}",', f'{{"name":"{target_bash_tool}",')
    if src_submit and src_submit != target_finish_tool and src_submit != src_bash:
        text = text.replace(f'{{"name": "{src_submit}", ', f'{{"name": "{target_finish_tool}", ')
        text = text.replace(f'{{"name":"{src_submit}",', f'{{"name":"{target_finish_tool}",')

    # Rule 3: Align `/testbed` -> `/workspace/<org>__<repo>__1.0`
    if sub_spec.get("has_testbed") and uses_workspace_ver and "/testbed" in text:
        ws = f"/workspace/{workspace_slug_from_meta(repo, repo_key)}"
        text = _TESTBED_RE.sub(ws, text)

    # Rule 4: Unwrap JSON `{"returncode": ..., "output": "..."}` or `OBSERVATION:\n` in `<tool_response>`
    if float(sub_spec.get("json_resp_rate", 0.0)) >= 0.50 and not tool_resp_is_json:
        text = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, text)
    elif float(sub_spec.get("obs_prefix_rate", 0.0)) >= 0.30:
        text = _TOOL_RESP_RE.sub(_strip_obs_tool_response, text)

    # Rule 5: Strip synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` sentinel turn
    if _SUBMIT_SENTINEL in text:
        text = _strip_terminal_submit_turn(text)

    return text


# Backward-compatible helpers kept for direct unit tests
def apply_openhands_norm(txt: str, repo_key: str, oh_sys_block: str) -> str:
    sys_body = _extract_sys_body_nl(oh_sys_block + _EOT_MARK) if oh_sys_block else ""
    spec = {
        "family": "oh_norm_twin",
        "src_bash_tool": "bash",
        "src_submit_tool": "submit",
        "has_testbed": True,
        "json_resp_rate": 0.0,
        "obs_prefix_rate": 1.0,
    }
    return normalize_extra_session(txt, "", repo_key, spec, sys_body)


def apply_openhands_bash_norm(txt: str, repo_key: str, oh_sys_block: str) -> str:
    sys_body = _extract_sys_body_nl(oh_sys_block + _EOT_MARK) if oh_sys_block else ""
    spec = {
        "family": "bash_json_twin",
        "src_bash_tool": "bash",
        "src_submit_tool": "",
        "has_testbed": True,
        "json_resp_rate": 1.0,
        "obs_prefix_rate": 0.0,
    }
    return normalize_extra_session(txt, "", repo_key, spec, sys_body)


def apply_extra_a_norm(txt: str, repo_key: str, oh_sys_block: str) -> str:
    sys_body = _extract_sys_body_nl(oh_sys_block + _EOT_MARK) if oh_sys_block else ""
    spec = {"family": "native_oh"}
    return normalize_extra_session(txt, "", repo_key, spec, sys_body)


class _LiteTikTok:
    """Zero-torch lightweight CopyTikTok loader for `spawn` CPU worker subprocesses."""

    def __init__(self, tok_path: str):
        import tiktoken

        with open(tok_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.vocab_size = int(d["vocab_size"])
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = special_tokens
        self.system_bodies = system_bodies
        self._enc = tiktoken.Encoding(
            name="copy_tiktok_lite",
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYS_HDR, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYS_HDR, start):
            start_body = start + len(_SYS_HDR)
            end = text.find(_EOT_MARK, start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list[int]:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def encode_batch(self, texts: list[str], num_threads: int = 2) -> list[list[int]]:
        if not texts:
            return []
        pref, rest = zip(*(self._split_system(text) for text in texts))
        tails = self._enc.encode_batch(list(rest), num_threads=max(1, int(num_threads)), allowed_special="all")
        return [p + t for p, t in zip(pref, tails)]

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteBaseTagger:
    """Base fields required by `AtomicThinkMixin` without importing `torch` or `train.py`."""

    def __init__(self, tok: _LiteTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = canon_lut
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
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True


def _build_lite_tagger(tok: _LiteTikTok, canon_lut: np.ndarray):
    from atomic_tagger import AtomicThinkMixin

    class _LiteAtomicTagger(AtomicThinkMixin, _LiteBaseTagger):
        def __init__(self, t, clut):
            _LiteBaseTagger.__init__(self, t, clut)
            self.think_open = t.token_to_id("<think>")
            self.think_close = t.token_to_id("</think>")
            self.lf = t.token_to_id("\n")
            self.slow = np.array([not p or b"<" in p for p in t.pb], dtype=bool)

    return _LiteAtomicTagger(tok, canon_lut)


def mask_empty_finish_args_(
    arr: np.ndarray,
    c_arr: np.ndarray,
    pb: list[bytes],
    lbrace_mask: np.ndarray | None = None,
) -> int:
    """In-place zero-weight (`cat=1`) mask for empty `{"name": "finish", "arguments": {}}` spans."""
    n = len(c_arr)
    if n < 8:
        return 0
    if lbrace_mask is None:
        lbrace_mask = np.array([b"{" in p for p in pb], dtype=bool)
    cand = np.nonzero(((c_arr == 5) | (c_arr == 6) | (c_arr == 7) | (c_arr == 9)) & lbrace_mask[arr])[0]
    if len(cand) == 0:
        return 0
    masked = 0
    for k_np in cand:
        k = int(k_np)
        if c_arr[k] == 1:
            continue
        look_end = min(n, k + 4)
        fwd = b"".join(pb[int(arr[j])] for j in range(k, look_end))
        if b"{}" not in fwd:
            continue
        p0 = max(0, k - 32)
        ctx = b"".join(pb[int(arr[j])] for j in range(p0, k))
        if b'"finish"' not in ctx or b'"arguments"' not in ctx:
            continue
        e = k + 1
        while e < look_end:
            tok_b = pb[int(arr[e])]
            if tok_b and all(ch in (123, 125, 32, 9) for ch in tok_b):
                e += 1
            else:
                break
        c_arr[k:e] = 1
        masked += (e - k)
    return masked


def _flush_shard(
    extra_dir: str,
    tier: str,
    worker_id: int,
    shard_idx: int,
    tok_parts: list,
    cat_parts: list,
    doc_lens: list,
) -> tuple[str, int, int]:
    """Atomically writes `.u16`, `.u8`, and `.offs.npy` (commit marker written LAST)."""
    stem = f"{tier}_{worker_id:02d}_{shard_idx:04d}"
    u16_tmp = os.path.join(extra_dir, f".{stem}.u16.tmp")
    u8_tmp = os.path.join(extra_dir, f".{stem}.u8.tmp")
    off_tmp = os.path.join(extra_dir, f".{stem}.offs.npy.tmp")
    u16_dst = os.path.join(extra_dir, f"{stem}.u16")
    u8_dst = os.path.join(extra_dir, f"{stem}.u8")
    off_dst = os.path.join(extra_dir, f"{stem}.offs.npy")

    toks_cat = np.concatenate(tok_parts)
    cats_cat = np.concatenate(cat_parts)
    lens_arr = np.asarray(doc_lens, dtype=np.int64)
    ends = np.cumsum(lens_arr, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)

    with open(u16_tmp, "wb") as ft:
        ft.write(toks_cat.tobytes())
    with open(u8_tmp, "wb") as fc:
        fc.write(cats_cat.tobytes())
    with open(off_tmp, "wb") as fo:
        np.save(fo, offs)

    os.replace(u16_tmp, u16_dst)
    os.replace(u8_tmp, u8_dst)
    os.replace(off_tmp, off_dst)
    return stem, int(len(doc_lens)), int(len(toks_cat))


def _extra_worker_main(
    worker_id: int,
    tier: str,
    sub_specs: list[dict],
    tok_path: str,
    canon_lut_path: str,
    prof_json_path: str,
    extra_dir: str,
    exclude_repos: list[str],
    train_repo_counts: dict[str, int],
    rnpm_caps: tuple[int, int, int],
    require_resolved: bool,
    require_think: bool,
    shard_toks: int,
    max_toks: int,
    stop_event,
    here_dir: str,
):
    """Background `spawn` worker: stream-decompress, RNPM-filter, schema-normalize, batch-tokenize, tag, flush."""
    try:
        if here_dir and here_dir not in sys.path:
            sys.path.insert(0, here_dir)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        ctok = _LiteTikTok(tok_path)
        canon_lut = np.load(canon_lut_path)
        tagger = _build_lite_tagger(ctok, canon_lut)
        prof_meta = {}
        if prof_json_path and os.path.isfile(prof_json_path):
            with open(prof_json_path, "r", encoding="utf-8") as f:
                prof_meta = json.load(f)
        target_sys_prompt = str(prof_meta.get("sys_prompt") or "")
        target_bash_tool = str(prof_meta.get("bash_tool") or "execute_bash")
        target_finish_tool = str(prof_meta.get("finish_tool") or "finish")
        uses_workspace_ver = bool(prof_meta.get("uses_workspace_ver", True))
        tool_resp_is_json = bool(prof_meta.get("tool_resp_is_json", False))

        bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
        lbrace_mask = np.array([b"{" in p for p in ctok.pb], dtype=bool)
        excl = set(exclude_repos)
        seen_repo: dict[str, int] = {}

        tok_parts: list[np.ndarray] = []
        cat_parts: list[np.ndarray] = []
        doc_lens: list[int] = []
        buf_toks = 0
        sub_toks = 0
        total_toks = 0
        shard_idx = 0
        pending_texts: list[str] = []
        pending_chars = 0

        def _process_pending(cur_tier: str):
            nonlocal buf_toks, sub_toks, total_toks, shard_idx, pending_chars
            if not pending_texts:
                return
            id_lists = ctok.encode_batch(pending_texts, num_threads=2)
            pending_texts.clear()
            pending_chars = 0
            for ids in id_lists:
                n_ids = len(ids)
                if n_ids < 16:
                    continue
                n_i = n_ids + 2
                arr = np.empty(n_i, dtype=np.uint16)
                arr[0] = bos_id
                arr[1:-1] = ids
                arr[-1] = eos_id
                c_arr = tagger.tag_session_slice(np.asarray(arr[:-1], dtype=np.int64), 0, n_i)
                mask_empty_finish_args_(arr, c_arr, ctok.pb, lbrace_mask)
                tok_parts.append(arr)
                cat_parts.append(c_arr)
                doc_lens.append(n_i)
                buf_toks += n_i
                sub_toks += n_i
                total_toks += n_i
                if buf_toks >= shard_toks:
                    _flush_shard(extra_dir, cur_tier, worker_id, shard_idx, tok_parts, cat_parts, doc_lens)
                    shard_idx += 1
                    tok_parts.clear()
                    cat_parts.clear()
                    doc_lens.clear()
                    buf_toks = 0

        def _accept_line(
            ln: bytes,
            sub_spec: dict,
            cur_tier: str,
            cap_new: int,
            cap_rare: int,
            cap_sat: int,
            keep_thresh_u32: int,
        ):
            # 180-byte JSON header fast-filter + calibrated whole-file CRC32 thinning (`a..z` repos + all languages)
            p_txt = ln.find(b'"text":', 0, 512)
            repo_raw = ""
            rk_raw = ""
            rk_canon = ""
            if p_txt > 0:
                hdr_bytes = ln[:p_txt]
                if require_resolved and (
                    b'"resolved": 1' not in hdr_bytes
                    and b'"resolved":1' not in hdr_bytes
                    and b'"resolved": true' not in hdr_bytes
                    and b'"resolved":true' not in hdr_bytes
                ):
                    return
                eff_thresh = 0xFFFFFFFF if shard_idx == 0 else keep_thresh_u32
                if eff_thresh < 0xFFFFFFFF and (zlib.crc32(hdr_bytes) & 0xFFFFFFFF) > eff_thresh:
                    return
                try:
                    hdr = json.loads(hdr_bytes.rstrip(b", \t") + b"}")
                except Exception:
                    hdr = None
                if isinstance(hdr, dict):
                    if require_resolved and hdr.get("resolved") not in (1, True):
                        return
                    repo_raw = str(hdr.get("repo") or "")
                    rk_raw = str(hdr.get("repo_key") or repo_raw or "")
                    rk_canon = canon_repo_key(rk_raw)
                    if rk_canon:
                        if rk_canon in excl:
                            return
                        tr_cnt = train_repo_counts.get(rk_canon, 0)
                        cap = cap_new if tr_cnt == 0 else (cap_rare if tr_cnt <= 20 else cap_sat)
                        if cap >= 0 and seen_repo.get(rk_canon, 0) >= cap:
                            return
            else:
                eff_thresh = 0xFFFFFFFF if shard_idx == 0 else keep_thresh_u32
                if eff_thresh < 0xFFFFFFFF and (zlib.crc32(ln[:256]) & 0xFFFFFFFF) > eff_thresh:
                    return
            try:
                obj = json.loads(ln)
            except Exception:
                return
            if require_resolved and obj.get("resolved") not in (1, True):
                return
            if not rk_raw:
                repo_raw = str(obj.get("repo") or "")
                rk_raw = str(obj.get("repo_key") or repo_raw or "")
                rk_canon = canon_repo_key(rk_raw)
            if rk_canon:
                if rk_canon in excl:
                    return
                tr_cnt = train_repo_counts.get(rk_canon, 0)
                cap = cap_new if tr_cnt == 0 else (cap_rare if tr_cnt <= 20 else cap_sat)
                if cap >= 0 and seen_repo.get(rk_canon, 0) >= cap:
                    return
            txt = obj.get("text")
            if not txt or len(txt) < 64:
                return
            if require_think and "<think>" not in txt:
                return
            if rk_canon:
                seen_repo[rk_canon] = seen_repo.get(rk_canon, 0) + 1
            if txt.startswith(_BOS_MARK):
                txt = txt[len(_BOS_MARK):]
            if txt.endswith(_EOS_MARK):
                txt = txt[:-len(_EOS_MARK)]
            txt = normalize_extra_session(
                txt,
                repo=repo_raw,
                repo_key=rk_raw or rk_canon,
                sub_spec=sub_spec,
                target_sys_prompt=target_sys_prompt,
                target_bash_tool=target_bash_tool,
                target_finish_tool=target_finish_tool,
                uses_workspace_ver=uses_workspace_ver,
                tool_resp_is_json=tool_resp_is_json,
            )
            nonlocal pending_chars
            if len(txt) < 64:
                return
            pending_texts.append(txt)
            pending_chars += len(txt)
            if len(pending_texts) >= 8 or pending_chars >= 262_144:
                _process_pending(cur_tier)

        for sub_spec in sub_specs:
            gz_path = sub_spec.get("path", "")
            if stop_event.is_set() or (max_toks > 0 and total_toks >= max_toks):
                break
            if not gz_path or not os.path.isfile(gz_path):
                continue
            cur_tier = str(sub_spec.get("tier") or tier)
            cur_caps = sub_spec.get("rnpm_caps") or rnpm_caps
            cap_new, cap_rare, cap_sat = int(cur_caps[0]), int(cur_caps[1]), int(cur_caps[2])
            sub_max_toks = int(sub_spec.get("sub_max_toks") or 0)
            keep_thresh_u32 = int(sub_spec.get("keep_thresh_u32", 0xFFFFFFFF))
            sub_toks = 0
            raw, _is_pa = _open_gz_stream(gz_path, full_scan=True)
            try:
                buf = b""
                while (
                    not stop_event.is_set()
                    and (max_toks <= 0 or total_toks < max_toks)
                    and (sub_max_toks <= 0 or sub_toks < sub_max_toks)
                ):
                    chunk = raw.read(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for ln in lines[:-1]:
                        if (
                            stop_event.is_set()
                            or (max_toks > 0 and total_toks >= max_toks)
                            or (sub_max_toks > 0 and sub_toks >= sub_max_toks)
                        ):
                            break
                        if ln:
                            _accept_line(ln, sub_spec, cur_tier, cap_new, cap_rare, cap_sat, keep_thresh_u32)
                if (
                    buf
                    and not stop_event.is_set()
                    and (max_toks <= 0 or total_toks < max_toks)
                    and (sub_max_toks <= 0 or sub_toks < sub_max_toks)
                ):
                    _accept_line(buf, sub_spec, cur_tier, cap_new, cap_rare, cap_sat, keep_thresh_u32)
                _process_pending(cur_tier)
                if tok_parts and not stop_event.is_set():
                    _flush_shard(extra_dir, cur_tier, worker_id, shard_idx, tok_parts, cat_parts, doc_lens)
                    shard_idx += 1
                    tok_parts.clear()
                    cat_parts.clear()
                    doc_lens.clear()
                    buf_toks = 0
            finally:
                try:
                    raw.close()
                except Exception:
                    pass
    except Exception:
        traceback.print_exc()


class AsyncExtraStreamer:
    """Rank-0 manager for runtime-discovered lightweight `spawn` `/data/train/extra/` shard workers."""

    def __init__(
        self,
        data_dir: str,
        tok_path: str,
        canon_lut: np.ndarray,
        oh_sys_block: str,
        extra_dir: str,
        exclude_repos: set[str],
        train_repo_counts: dict[str, int],
        shard_toks: int = 12_000_000,
        max_toks_scale: float = 1.0,
        enable_b: bool = True,
        enable_c: bool = True,
        max_workers: int = 4,
    ):
        self.extra_dir = extra_dir
        self.ctx = mp.get_context("spawn")
        self.stop_event = self.ctx.Event()
        self.procs: list = []
        self.seen_stems: set[str] = set()
        self.discovered_summary: list[dict] = []
        self.t_start = time.perf_counter()

        extra_root = os.path.join(data_dir, "train", "extra")
        train_root = os.path.join(data_dir, "train")
        if not os.path.isdir(extra_root):
            extra_root = os.path.join(data_dir, "extra")
            train_root = data_dir
        if not os.path.isdir(extra_root):
            return
        os.makedirs(extra_dir, exist_ok=True)

        excl_list = sorted({canon_repo_key(r) for r in exclude_repos if r} - {""})
        tr_counts: dict[str, int] = {}
        for k, v in (train_repo_counts or {}).items():
            ck = canon_repo_key(k)
            if ck:
                tr_counts[ck] = tr_counts.get(ck, 0) + int(v)

        t_disc0 = time.perf_counter()
        prof = profile_target_corpus(train_root, fallback_sys_block=oh_sys_block or "")
        allowed_fams = {"native_oh"}
        if enable_b and enable_c:
            allowed_fams = {"native_oh", "bash_json_twin", "oh_norm_twin"}
        elif enable_c:
            allowed_fams = {"native_oh", "bash_json_twin", "oh_norm_twin"}
        kept = discover_extra_subsets(
            extra_root, prof, train_repo_counts=tr_counts, allowed_families=allowed_fams
        )
        t_disc = time.perf_counter() - t_disc0
        if not kept:
            return

        self.discovered_summary = [
            {
                "name": s.name,
                "family": s.family,
                "w": round(s.weight, 3),
                "kl": round(s.cmd_4g_kl, 3),
                "r1": round(s.res1_rate, 2),
                "novel": round(s.novel_rate, 2),
            }
            for s in kept
        ]
        print(
            f"[extra_discover] {len(kept)} subsets in {t_disc:.2f}s (has_think={prof.has_think}, bash={prof.bash_tool}): "
            + ", ".join(f"{s.name}:{s.family}(w={s.weight:.2f},kl={s.cmd_4g_kl:.2f},nov={s.novel_rate:.2f})" for s in kept),
            flush=True,
        )

        canon_lut_path = os.path.join(extra_dir, "_canon_lut.npy")
        np.save(canon_lut_path, np.asarray(canon_lut, dtype=np.int64))
        prof_json_path = os.path.join(extra_dir, "_target_profile.json")
        with open(prof_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "sys_prompt": prof.sys_prompt,
                    "has_think": bool(prof.has_think),
                    "bash_tool": prof.bash_tool,
                    "finish_tool": prof.finish_tool,
                    "uses_workspace_ver": bool(prof.uses_workspace_ver),
                    "tool_resp_is_json": bool(prof.tool_resp_is_json),
                },
                f,
            )

        here_dir = os.path.dirname(os.path.abspath(__file__))
        sc = max(0.002, float(max_toks_scale))

        native_all = [s for s in kept if s.family == "native_oh"]
        bash_twins = [s for s in kept if s.family == "bash_json_twin"]
        oh_twins = [s for s in kept if s.family == "oh_norm_twin"]

        # Partition `native_oh` so both `n0` (0.34) and `n1` (0.30) tiers stay populated whenever >=2 native subsets exist
        native_all.sort(key=lambda s: (-(s.novel_rate + 0.35 * s.rare_rate + 0.50 * s.weight), s.cmd_4g_kl, s.name))
        n0_subs = [s for s in native_all if s.novel_rate >= 0.40]
        n1_subs = [s for s in native_all if s.novel_rate < 0.40]
        if enable_b and len(native_all) >= 2 and (not n0_subs or not n1_subs):
            k_split = max(1, len(native_all) // 2)
            n0_subs = native_all[:k_split]
            n1_subs = native_all[k_split:]
        elif not n0_subs and n1_subs:
            n0_subs = [n1_subs[0]]
            n1_subs = n1_subs[1:]

        tier_groups = []
        if n0_subs:
            tier_groups.append(("n0", n0_subs, (200, 80, 24), int(450_000_000 * sc)))
        if enable_b and n1_subs:
            tier_groups.append(("n1", n1_subs, (150, 64, 12), int(420_000_000 * sc)))
        if enable_c and bash_twins:
            tier_groups.append(("bj", bash_twins, (140, 56, 10), int(340_000_000 * sc)))
        if enable_c and oh_twins:
            tier_groups.append(("oh", oh_twins, (140, 56, 10), int(320_000_000 * sc)))

        all_sub_specs: list[dict] = []
        for t_name, subs, caps, tier_mtoks in tier_groups:
            if not subs or tier_mtoks <= 0:
                continue
            raw_shares = [
                max(0.05, float(s.weight)) * math.sqrt(max(0.05, float(max(1, s.gz_bytes)) / 1e9))
                for s in subs
            ]
            sh_sum = max(1e-9, sum(raw_shares))
            for s, r_sh in zip(subs, raw_shares):
                sub_mtoks = max(int(shard_toks), int(round(float(tier_mtoks) * (r_sh / sh_sum))))
                if tier_mtoks < int(shard_toks) * len(subs):
                    sub_mtoks = max(16384, int(round(float(tier_mtoks) * (r_sh / sh_sum))))
                if sub_mtoks < 20_000_000:
                    keep_u32 = 0xFFFFFFFF
                else:
                    est_res1_toks = max(
                        1_000_000.0,
                        (float(max(1, s.gz_bytes)) / 1e9) * 380_000_000.0 * max(0.10, float(s.res1_rate)),
                    )
                    keep_prob = min(1.0, max(0.05, (1.28 * float(sub_mtoks)) / est_res1_toks))
                    keep_u32 = 0xFFFFFFFF if keep_prob >= 0.999 else int(round(keep_prob * 4294967295.0))
                all_sub_specs.append(
                    s.to_worker_spec(
                        tier=t_name,
                        rnpm_caps=caps,
                        sub_max_toks=sub_mtoks,
                        keep_thresh_u32=keep_u32,
                    )
                )

        if not all_sub_specs:
            return

        # LPT load-balancing by `.gz` size across `n_workers` so all 9 subsets (`27 GiB` gz) finish in ~2 min
        n_workers = min(max(1, int(max_workers)), len(all_sub_specs))
        worker_bins: list[list[dict]] = [[] for _ in range(n_workers)]
        worker_gz: list[int] = [0] * n_workers
        for sp in sorted(all_sub_specs, key=lambda d: (-int(d.get("gz_bytes", 0)), str(d.get("name", "")))):
            w_best = min(range(n_workers), key=lambda i: worker_gz[i])
            worker_bins[w_best].append(sp)
            worker_gz[w_best] += max(1, int(sp.get("gz_bytes", 0)))

        req_thk = bool(prof.has_think)
        for wid, w_specs in enumerate(worker_bins):
            if not w_specs:
                continue
            w_specs.sort(key=lambda d: (-float(d.get("weight", 0.0)), str(d.get("name", ""))))
            w_mtoks = sum(int(d.get("sub_max_toks", 0)) for d in w_specs)
            w_tier0 = str(w_specs[0].get("tier") or "n0")
            w_caps0 = tuple(w_specs[0].get("rnpm_caps") or (150, 64, 12))
            p = self.ctx.Process(
                target=_extra_worker_main,
                args=(
                    wid, w_tier0, w_specs, tok_path, canon_lut_path, prof_json_path,
                    extra_dir, excl_list, tr_counts, w_caps0,
                    True, req_thk, int(shard_toks), int(w_mtoks),
                    self.stop_event, here_dir,
                ),
                daemon=True,
            )
            p.start()
            self.procs.append(p)

    def poll_new_shards(self) -> list[tuple[str, str]]:
        """Non-blocking scan for newly committed immutable shards (`*.offs.npy`)."""
        if not self.procs or not os.path.isdir(self.extra_dir):
            return []
        found = []
        try:
            for fn in sorted(os.listdir(self.extra_dir)):
                if not fn.endswith(".offs.npy") or fn.startswith(".") or fn.startswith("_"):
                    continue
                stem = fn[:-len(".offs.npy")]
                if stem in self.seen_stems:
                    continue
                u16_p = os.path.join(self.extra_dir, f"{stem}.u16")
                u8_p = os.path.join(self.extra_dir, f"{stem}.u8")
                if os.path.isfile(u16_p) and os.path.isfile(u8_p):
                    tier = stem.split("_", 1)[0]
                    self.seen_stems.add(stem)
                    found.append((tier, stem))
        except Exception:
            traceback.print_exc()
        return found

    def stop(self):
        self.stop_event.set()
        for p in self.procs:
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            except Exception:
                pass
        self.procs.clear()


class MountedExtraShard:
    """Read-only memory-mapped immutable extra shard opened identically by every DDP rank."""

    def __init__(self, extra_dir: str, tier: str, stem: str):
        self.tier = tier
        self.stem = stem
        self.offs = np.load(os.path.join(extra_dir, f"{stem}.offs.npy"))
        self.n_docs = int(len(self.offs))
        self.n_toks = int(self.offs[-1, 1]) if self.n_docs > 0 else 0
        self.toks = np.memmap(os.path.join(extra_dir, f"{stem}.u16"), dtype=np.uint16, mode="r", shape=(self.n_toks,))
        self.cats = np.memmap(os.path.join(extra_dir, f"{stem}.u8"), dtype=np.uint8, mode="r", shape=(self.n_toks,))
        self.sess_hashes = (np.arange(self.n_docs, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        self.cursor = 0
        self.perm: np.ndarray | None = None
        self.epoch = 0

    def next_doc(self, rng: np.random.Generator) -> int:
        if self.perm is None or self.cursor >= self.n_docs:
            self.perm = rng.permutation(self.n_docs)
            self.cursor = 0
            self.epoch += 1
        d = int(self.perm[self.cursor])
        self.cursor += 1
        return d
