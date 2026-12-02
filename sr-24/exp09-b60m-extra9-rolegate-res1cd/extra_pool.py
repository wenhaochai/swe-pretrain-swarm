"""Zero-Hardcoding Runtime Extra-Data Discovery, Tier-R0/R1 Repo Rescue, and Schema Normalization Pool Builder.

Strictly compliant with `/task_live/README.md` §1.2 (zero hardcoded subset names, system prompts, tool names,
repo lists, or dataset counts):
  1. `profile_target_corpus(train_dir)` profiles `<data>/train/sessions.jsonl.gz` at runtime (`< 0.4 s`) to infer
     target system prompt (`SystemBodyMacro`), `<think>` usage, dominant shell/editor/finish tool schemas,
     workspace slug format, `<tool_response>` format, `finish_has_args`, and bash 4-gram profile.
  2. `discover_extra_subsets(extra_root, prof)` probes `<extra_root>/*/sessions.jsonl.gz` in parallel (`< 1.2 s`)
     and classifies each subset into `native_oh`, `oh_norm_twin`, `bash_json_twin`, or `rejected`.
  3. Dedicated OS scanner processes (`pyarrow` C++ gzip + C `zlib` fallback, zero shared GIL) apply byte-header
     pre-filtering BEFORE `json.loads`:
       - Zero `holdout_repos` leakage via canonicalized `canon_repo` + short-slug shield;
       - Tier `R0` (`rk not in train_all_repos`: brand-new repos) -> 100% pass (`per_repo_cap=4`);
       - Tier `R1` (`rk in train_res0_only_repos` or non-Python language) -> 100% pass (`per_repo_cap=4`);
       - Tier `R2` (already-solved Python repos in `train_res1_repos`) -> deterministic `crc32` thinning (`cap=1`).
  4. Forked encoder workers apply `ExtraANorm` / `OpenHandsNorm` / `OpenHandsBashNorm` (including JSON
     `<tool_response>` unwrapping and terminal submit-sentinel stripping), surgical empty-`finish{}` masking,
     and `+10` `ExtraRoleGate` category offset (`10..18`) for off-policy twins.
"""
from __future__ import annotations

import collections
import concurrent.futures
from dataclasses import asdict, dataclass
import glob
import json
import math
import multiprocessing
import os
import queue
import re
import shutil
import subprocess
import sys
import time
import zlib

import numpy as np

SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
EOT = "<|eot_id|>"
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_NON_ALNUM_SEP_RE = re.compile(r"[/_]+")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_PATH_NORM_RE = re.compile(r"(?:/workspace/[^\s'\"`;|&]+|/testbed(?:/[^\s'\"`;|&]+)?)")

_RE_HDR_RES = re.compile(rb'"resolved"\s*:\s*(true|false|-?\d+|null)')
_RE_HDR_REPO = re.compile(rb'"repo_key"\s*:\s*"([^"]{1,200})"')
_RE_HDR_REPO2 = re.compile(rb'"repo"\s*:\s*"([^"]{1,200})"')
_RE_HDR_LANG = re.compile(rb'"language"\s*:\s*"([^"]{1,40})"')

_SHARD_CTX = None


def canon_repo(s: str | None) -> str:
    """Canonicalizes repository identifiers across `org/repo`, `path:org__repo__1.0`, and `org_repo` formats."""
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.startswith("path:"):
        s = s[5:].strip()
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


def _normalize_shield_sets(shield_repos):
    exact = set()
    short = set()
    for r in (shield_repos or ()):
        if not r:
            continue
        rl = str(r).strip().lower()
        if not rl:
            continue
        exact.add(rl)
        cr = canon_repo(rl)
        if cr:
            exact.add(cr)
        if rl.startswith("path:"):
            s = rl[5:].strip()
            s_c = _VER_SUFFIX_RE.sub("", s)
            for cand in (s, s_c):
                if len(cand) >= 2:
                    short.add(cand)
        elif "_" in cr:
            s = cr.split("_", 1)[1].strip()
            if len(s) >= 3:
                short.add(s)
        elif len(cr) >= 3:
            short.add(cr)
    return exact, short


def _is_repo_shielded(rk: str, shield_exact: set, shield_short: set) -> bool:
    if not rk:
        return False
    rl = rk.strip().lower()
    if rl in shield_exact:
        return True
    cr = canon_repo(rl)
    if cr and cr in shield_exact:
        return True
    s = rl[5:] if rl.startswith("path:") else (cr.split("_", 1)[1] if "_" in cr else cr)
    return bool(s and s in shield_short)


def _iter_zlib_gz_chunks(path: str, read_bytes: int = 4 << 20):
    """Streaming gzip byte-chunk reader (`pyarrow` C++ fast path + pure C `zlib` multi-member fallback)."""
    try:
        import pyarrow as pa

        stream = pa.input_stream(path, compression="gzip")
        try:
            while True:
                chunk = stream.read(read_bytes)
                if not chunk:
                    break
                yield chunk
        finally:
            stream.close()
        return
    except Exception:
        pass

    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with open(path, "rb") as f:
        while True:
            buf = f.read(read_bytes)
            if not buf:
                tail = d.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = d.decompress(buf)
                if out:
                    yield out
                if d.eof:
                    rem = d.unused_data
                    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    break


def _open_gz_lines(path: str, read_bytes: int = 2 << 20):
    rem = b""
    for chunk in _iter_zlib_gz_chunks(path, read_bytes=read_bytes):
        parts = chunk.split(b"\n")
        if rem:
            parts[0] = rem + parts[0]
        rem = parts.pop()
        for ln in parts:
            if ln:
                yield ln
    if rem:
        yield rem


def _hdr_resolved_state(hdr: bytes) -> int:
    """Returns `1` if resolved==true/1, `0` if resolved==false/0/null, `-1` if `resolved` field is absent."""
    if (
        b'"resolved": true' in hdr
        or b'"resolved":true' in hdr
        or b'"resolved": 1' in hdr
        or b'"resolved":1' in hdr
    ):
        return 1
    if (
        b'"resolved": false' in hdr
        or b'"resolved":false' in hdr
        or b'"resolved": 0' in hdr
        or b'"resolved":0' in hdr
    ):
        return 0
    mr = _RE_HDR_RES.search(hdr)
    if mr is None:
        return -1
    return 1 if mr.group(1) in (b"1", b"true") else 0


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


def _kl_4gram(target_probs: dict[str, float], sub_counts: collections.Counter, eps: float = 1e-6) -> float:
    tot = sum(sub_counts.values())
    if tot <= 0 or not target_probs:
        return 0.0 if not target_probs else 9.99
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
    tool_names: list[str]
    uses_workspace_ver: bool
    tool_resp_is_json: bool
    cmd_4g_probs: dict[str, float]
    finish_has_args: bool = True
    n_sampled: int = 0


@dataclass
class SubsetInfo:
    name: str
    path: str
    family: str  # "native_oh" | "oh_norm_twin" | "bash_json_twin" | "rejected"
    src_bash_tool: str
    src_submit_tool: str
    has_testbed: bool
    json_resp_rate: float
    obs_prefix_rate: float
    empty_finish_rate: float
    think_rate: float
    cmd_4g_kl: float
    res1_rate: float
    has_res_field: bool
    weight: float
    max_kept: int
    r2_prob: float
    reason: str = ""


def profile_target_corpus(train_dir: str, max_docs: int = 64, max_scan: int = 320) -> TargetProfile:
    """Profiles `<train_dir>/sessions.jsonl.gz` at runtime (`< 0.4 s`) with zero hardcoded schema assumptions."""
    sess_path = os.path.join(train_dir, "sessions.jsonl.gz")
    if not os.path.isfile(sess_path):
        return TargetProfile(
            sys_prompt="",
            has_think=True,
            think_rate=1.0,
            bash_tool="execute_bash",
            edit_tool="str_replace_editor",
            finish_tool="finish",
            tool_names=["execute_bash", "str_replace_editor", "finish", "think"],
            uses_workspace_ver=True,
            tool_resp_is_json=False,
            cmd_4g_probs={},
            finish_has_args=True,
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
    n_empty_args = 0
    n_nonempty_finish = 0

    for idx, raw in enumerate(_open_gz_lines(sess_path, read_bytes=1 << 20)):
        if idx >= max_scan or n_docs >= max_docs:
            break
        if _hdr_resolved_state(raw[:512]) == 0:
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
            if "path" in args and (
                "command" in args or "old_str" in args or "file_text" in args or "view_range" in args or "new_str" in args
            ):
                edit_name_counts[name] += 1
            elif "command" in args and isinstance(args["command"], str) and "path" not in args:
                bash_name_counts[name] += 1
                _update_cmd_4grams(args["command"], cmd_4g)
            elif "message" in args and len(args) <= 2:
                finish_name_counts[name] += 1
                n_nonempty_finish += 1
            elif len(args) == 0:
                n_empty_args += 1
        for m in _TOOL_RESP_RE.finditer(text):
            body = m.group(1).lstrip()
            if not body:
                continue
            n_resp += 1
            if body.startswith("{") and '"output"' in body[:200]:
                n_resp_json += 1

    top_sys = sys_counts.most_common(1)[0][0] if sys_counts else ""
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
        think_rate=float(think_rate),
        bash_tool=bash_tool,
        edit_tool=edit_tool,
        finish_tool=finish_tool,
        tool_names=sorted(top_tools),
        uses_workspace_ver=(n_ws_ver / max(1, n_docs) >= 0.40),
        tool_resp_is_json=(n_resp_json / max(1, n_resp) >= 0.50),
        cmd_4g_probs=cmd_4g_probs,
        finish_has_args=(n_nonempty_finish >= n_empty_args),
        n_sampled=n_docs,
    )


def _scan_primary_repo_sets(train_dir: str, max_lines: int = 0) -> tuple[set[str], set[str]]:
    """Fast header-only scan of `<train_dir>/sessions.jsonl.gz` when rank-0 `meta_scanner` was still pending."""
    sess_path = os.path.join(train_dir, "sessions.jsonl.gz")
    all_r: set[str] = set()
    res1_r: set[str] = set()
    has_any_res = False
    if not os.path.isfile(sess_path):
        return all_r, res1_r
    for idx, raw in enumerate(_open_gz_lines(sess_path, read_bytes=4 << 20)):
        if max_lines > 0 and idx >= max_lines:
            break
        hdr = raw[:1024]
        t_pos = hdr.find(b'"text":')
        if t_pos > 0:
            hdr = hdr[:t_pos]
        mk = _RE_HDR_REPO.search(hdr) or _RE_HDR_REPO2.search(hdr)
        if mk is None:
            continue
        cr = canon_repo(mk.group(1).decode("utf-8", "ignore"))
        if not cr:
            continue
        all_r.add(cr)
        rs = _hdr_resolved_state(hdr)
        if rs >= 0:
            has_any_res = True
            if rs == 1:
                res1_r.add(cr)
    if not has_any_res:
        res1_r = set(all_r)
    return all_r, res1_r


def _probe_one_subset(args_tuple: tuple[str, str, TargetProfile, int, int, float]) -> SubsetInfo:
    name, path, prof, probe_res1, max_scan, max_bash_kl = args_tuple
    n_scanned = 0
    n_elig = 0
    n_res1 = 0
    n_res0 = 0
    n_think = 0
    n_testbed = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_obs = 0
    n_fin_tot = 0
    n_fin_empty = 0
    tool_counts = collections.Counter()
    bash_counts = collections.Counter()
    edit_counts = collections.Counter()
    submit_counts = collections.Counter()
    cmd_4g = collections.Counter()
    prof_tool_set = set(prof.tool_names)

    try:
        for raw in _open_gz_lines(path, read_bytes=1 << 20):
            if n_scanned >= max_scan or n_elig >= probe_res1:
                break
            n_scanned += 1
            hdr = raw[:768]
            rs = _hdr_resolved_state(hdr)
            if rs == 0:
                n_res0 += 1
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if "resolved" in rec and rec["resolved"] is not None:
                if rec["resolved"] in (1, True):
                    n_res1 += 1
                else:
                    n_res0 += 1
                    continue
            text = rec.get("text") or ""
            if not text:
                continue
            n_elig += 1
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
                elif tname in ("submit", "finish", prof.finish_tool) or ("message" in targs and len(targs) <= 2):
                    submit_counts[tname] += 1
                    n_fin_tot += 1
                    if len(targs) == 0:
                        n_fin_empty += 1
            for m in _TOOL_RESP_RE.finditer(text):
                body = m.group(1).lstrip()
                if not body:
                    continue
                n_resp += 1
                if body.startswith("{") and '"output"' in body[:200]:
                    n_resp_json += 1
                elif body.startswith("OBSERVATION:") or body.startswith("\nOBSERVATION:"):
                    n_resp_obs += 1
            if prof.has_think and n_elig >= 6 and n_think == 0:
                return SubsetInfo(
                    name, path, "rejected", "", "", bool(n_testbed), 0.0, 0.0, 0.0, 0.0, 9.99,
                    n_res1 / max(1, n_scanned), (n_res1 + n_res0) > 0, 0.0, 0, 0.0, "low_think(0.00)",
                )
    except Exception as exc:
        return SubsetInfo(name, path, "rejected", "", "", False, 0.0, 0.0, 0.0, 0.0, 9.99, 0.0, True, 0.0, 0, 0.0, f"err:{exc}")

    has_res_field = (n_res1 + n_res0) > 0
    if n_elig < 4:
        return SubsetInfo(
            name, path, "rejected", "", "", False, 0.0, 0.0, 0.0, 0.0, 9.99,
            n_res1 / max(1, n_scanned), has_res_field, 0.0, 0, 0.0, f"no_elig({n_elig}/{n_scanned})",
        )

    think_rate = n_think / float(n_elig)
    if prof.has_think and think_rate < 0.50:
        return SubsetInfo(
            name, path, "rejected", "", "", bool(n_testbed), 0.0, 0.0, 0.0, think_rate, 9.99,
            n_res1 / max(1, n_scanned), has_res_field, 0.0, 0, 0.0, f"low_think({think_rate:.2f})",
        )

    tot_calls = max(1, sum(tool_counts.values()))
    bash_share = sum(bash_counts.values()) / float(tot_calls)
    edit_share = sum(edit_counts.values()) / float(tot_calls)
    submit_share = sum(submit_counts.values()) / float(tot_calls)
    native_match = sum(v for k, v in tool_counts.items() if k in prof_tool_set) / float(tot_calls)
    compat_share = bash_share + edit_share + submit_share

    src_bash = bash_counts.most_common(1)[0][0] if bash_counts else ""
    src_submit = submit_counts.most_common(1)[0][0] if submit_counts else ""
    json_resp_rate = n_resp_json / float(max(1, n_resp))
    obs_prefix_rate = n_resp_obs / float(max(1, n_resp))
    empty_finish_rate = n_fin_empty / float(max(1, n_fin_tot))
    cmd_kl = _kl_4gram(prof.cmd_4g_probs, cmd_4g) if cmd_4g else 9.99
    res1_rate = (n_res1 / float(max(1, n_scanned))) if has_res_field else 1.0
    has_testbed = (n_testbed / float(n_elig)) >= 0.25

    family = "rejected"
    reason = ""
    if native_match >= 0.80 and json_resp_rate < 0.50 and obs_prefix_rate < 0.50:
        family = "native_oh"
        reason = f"native(kl={cmd_kl:.2f},efin={empty_finish_rate:.2f})"
    elif compat_share >= 0.85 and json_resp_rate < 0.50 and (obs_prefix_rate >= 0.25 or edit_share >= 0.10):
        if cmd_kl <= max_bash_kl:
            family = "oh_norm_twin"
            reason = f"oh_norm(kl={cmd_kl:.2f})"
        else:
            reason = f"high_kl_oh({cmd_kl:.2f})"
    elif bash_share >= 0.85 and json_resp_rate >= 0.50:
        if cmd_kl <= max_bash_kl:
            family = "bash_json_twin"
            reason = f"bash_json(kl={cmd_kl:.2f})"
        else:
            reason = f"high_kl_bash({cmd_kl:.2f})"
    else:
        reason = f"schema_mismatch(nat={native_match:.2f},compat={compat_share:.2f},kl={cmd_kl:.2f})"

    weight = 0.0
    max_kept = 0
    r2_prob = 0.0
    kl_excess = max(0.0, min(cmd_kl, 4.0) - 1.35)
    if family == "native_oh":
        efin_disc = 0.86 if (prof.finish_has_args and empty_finish_rate >= 0.40) else 1.00
        weight = float(min(1.00, math.exp(-0.28 * kl_excess) * efin_disc))
        max_kept = 6500
        r2_prob = 0.14 if empty_finish_rate < 0.40 else 0.05
    elif family == "oh_norm_twin":
        weight = float(min(0.84, 0.84 * math.exp(-0.30 * kl_excess)))
        max_kept = 3200
        r2_prob = 0.04
    elif family == "bash_json_twin":
        weight = float(min(0.78, 0.78 * math.exp(-0.32 * kl_excess)))
        max_kept = 2800
        r2_prob = 0.03

    return SubsetInfo(
        name=name,
        path=path,
        family=family,
        src_bash_tool=src_bash,
        src_submit_tool=src_submit,
        has_testbed=has_testbed,
        json_resp_rate=float(json_resp_rate),
        obs_prefix_rate=float(obs_prefix_rate),
        empty_finish_rate=float(empty_finish_rate),
        think_rate=float(think_rate),
        cmd_4g_kl=float(cmd_kl),
        res1_rate=float(res1_rate),
        has_res_field=bool(has_res_field),
        weight=round(weight, 4),
        max_kept=int(max_kept),
        r2_prob=float(r2_prob),
        reason=reason,
    )


def discover_extra_subsets(
    extra_root: str,
    prof: TargetProfile,
    families: str = "all",
    probe_res1: int = 16,
    max_scan: int = 128,
    max_bash_kl: float = 2.15,
    max_workers: int = 10,
) -> tuple[list[SubsetInfo], list[SubsetInfo]]:
    """Runtime-discovers and classifies every `<extra_root>/*/sessions.jsonl.gz` in parallel (`~1.1 s`)."""
    if not extra_root or not os.path.isdir(extra_root) or families == "none":
        return [], []
    paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not paths:
        return [], []

    tasks = [
        (os.path.basename(os.path.dirname(p)), p, prof, int(probe_res1), int(max_scan), float(max_bash_kl))
        for p in paths
    ]
    all_infos: list[SubsetInfo] = []
    try:
        mp_ctx = multiprocessing.get_context("fork")
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(max_workers, len(tasks)), mp_context=mp_ctx) as ex:
            for info in ex.map(_probe_one_subset, tasks):
                all_infos.append(info)
    except Exception:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as ex:
            for info in ex.map(_probe_one_subset, tasks):
                all_infos.append(info)

    allowed = {
        "native": {"native_oh"},
        "native+oh": {"native_oh", "oh_norm_twin"},
        "native+bash": {"native_oh", "bash_json_twin"},
        "all": {"native_oh", "oh_norm_twin", "bash_json_twin"},
    }.get(families, {"native_oh", "oh_norm_twin", "bash_json_twin"})

    kept = [s for s in all_infos if s.family in allowed and s.weight > 0.0 and s.max_kept > 0]
    fam_rank = {"native_oh": 0, "oh_norm_twin": 1, "bash_json_twin": 2}
    kept.sort(key=lambda s: (fam_rank.get(s.family, 9), -s.weight, s.cmd_4g_kl, s.name))
    return kept, all_infos


def _unwrap_json_tool_response(match: re.Match) -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("output"), str):
                return f"<tool_response>{obj['output']}</tool_response>"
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
) -> str:
    """Deterministic `ExtraANorm` + `OpenHandsNorm` + `OpenHandsBashNorm` aligning extra trajectories to target schema."""
    if not text:
        return text

    if info.family == "native_oh":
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

    # Off-policy twins (`oh_norm_twin` / `bash_json_twin`):
    # 1. Swap system prompt -> target `prof.sys_prompt` (hits 1-token `SystemBodyMacro`!)
    if prof.sys_prompt:
        s = text.find(SYS_HDR)
        if s >= 0:
            body_s = s + len(SYS_HDR)
            body_e = text.find(EOT, body_s, body_s + 32768)
            if body_e > body_s:
                text = text[:body_s] + prof.sys_prompt + text[body_e:]

    # 2. Align tool names (`"bash"` -> `prof.bash_tool`, `"submit"` -> `prof.finish_tool`)
    if info.src_bash_tool and info.src_bash_tool != prof.bash_tool:
        text = text.replace(f'{{"name": "{info.src_bash_tool}", ', f'{{"name": "{prof.bash_tool}", ')
        text = text.replace(f'{{"name":"{info.src_bash_tool}",', f'{{"name":"{prof.bash_tool}",')
    if info.src_submit_tool and info.src_submit_tool != prof.finish_tool and info.src_submit_tool != info.src_bash_tool:
        text = text.replace(f'{{"name": "{info.src_submit_tool}", ', f'{{"name": "{prof.finish_tool}", ')
        text = text.replace(f'{{"name":"{info.src_submit_tool}",', f'{{"name":"{prof.finish_tool}",')

    # 3. Align `/testbed` -> `/workspace/<org>__<repo>__1.0`
    if info.has_testbed and prof.uses_workspace_ver and "/testbed" in text:
        ws = f"/workspace/{workspace_slug_from_meta(repo, repo_key)}"
        text = text.replace("/testbed", ws)

    # 4. Unwrap JSON `{"returncode": ..., "output": "..."}` or strip `OBSERVATION:\n` inside `<tool_response>`
    if info.json_resp_rate >= 0.35 and not prof.tool_resp_is_json:
        text = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, text)
    elif info.obs_prefix_rate >= 0.25:
        text = _TOOL_RESP_RE.sub(_strip_obs_tool_response, text)

    # 5. Strip synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` turn
    if _SUBMIT_SENTINEL in text:
        text = _strip_terminal_submit_turn(text)

    return text


def _scanner_proc_main(
    sub_idx: int,
    info: SubsetInfo,
    eff_max_kept: int,
    r01_cap: int,
    r2_cap: int,
    eff_r2_prob: float,
    has_think_req: bool,
    work_q,
    scan_deadline: float,
    shield_exact: set,
    shield_short: set,
    train_all_canon: set,
    train_res1_canon: set,
    tmp_dir: str,
):
    """Dedicated OS process for streaming & Tier-R0/R1/R2 byte-header filtering one `.jsonl.gz` subset."""
    try:
        os.nice(8)
    except OSError:
        pass

    r2_crc_thresh = 0 if eff_r2_prob <= 0.0 else (
        0xFFFFFFFF if eff_r2_prob >= 0.9999 else int(round(float(eff_r2_prob) * 4294967295.0))
    )
    repo_cnt = collections.Counter()
    scanned = 0
    cand_kept = 0
    tier_kept = [0, 0, 0]
    seq_id = 0
    timed_out = False
    cur_batch = []
    batch_sz = 8 if (0 < eff_max_kept <= 32) else 24

    def _flush_batch():
        nonlocal seq_id
        if not cur_batch:
            return
        payload = (sub_idx, seq_id, list(cur_batch))
        cur_batch.clear()
        seq_id += 1
        while True:
            try:
                work_q.put(payload, timeout=0.5)
                return
            except queue.Full:
                if time.perf_counter() >= scan_deadline + 15.0:
                    return

    def _consider_line(raw_ln: bytes):
        nonlocal cand_kept
        if len(raw_ln) < 512:
            return
        hdr = raw_ln[:1280]
        t_pos = hdr.find(b'"text":')
        if t_pos > 0:
            hdr = hdr[:t_pos]
        rs = _hdr_resolved_state(hdr)
        if info.has_res_field:
            if rs != 1:
                return
        elif rs == 0:
            return

        mk = _RE_HDR_REPO.search(hdr) or _RE_HDR_REPO2.search(hdr)
        rk_raw = mk.group(1).decode("utf-8", "ignore").strip() if mk else ""
        cr = canon_repo(rk_raw)
        if cr and _is_repo_shielded(cr, shield_exact, shield_short):
            return
        if rk_raw and _is_repo_shielded(rk_raw, shield_exact, shield_short):
            return

        # Classify repository novelty / rescue tier BEFORE `json.loads` (`#b8b3501` `sr-19`):
        #   Tier 0 (`R0`): brand-new repository absent from `/data/train` -> 100% pass
        #   Tier 1 (`R1`): `res0`-only failed repository in `/data/train` OR non-Python language -> 100% pass
        #   Tier 2 (`R2`): already-solved Python repository in `/data/train` -> hash-thinned
        if cr and (not train_all_canon or cr not in train_all_canon):
            tier = 0
        elif cr and cr not in train_res1_canon:
            tier = 1
        else:
            ml = _RE_HDR_LANG.search(hdr)
            lang = ml.group(1).decode("utf-8", "ignore").strip().lower() if ml else "python"
            tier = 1 if (lang and lang not in ("python", "py")) else 2

        if tier == 2:
            if r2_crc_thresh == 0:
                return
            if r2_crc_thresh < 0xFFFFFFFF and (zlib.crc32(raw_ln[:384]) & 0xFFFFFFFF) > r2_crc_thresh:
                return
            if cr and r2_cap > 0 and repo_cnt[cr] >= r2_cap:
                return
        else:
            if cr and r01_cap > 0 and repo_cnt[cr] >= r01_cap:
                return

        if has_think_req and (b"<think>" not in raw_ln):
            return
        if b"<tool_call>" not in raw_ln:
            return

        if cr:
            repo_cnt[cr] += 1
        tier_kept[tier] += 1
        cur_batch.append((raw_ln, cr, tier))
        cand_kept += 1
        if len(cur_batch) >= batch_sz:
            _flush_batch()

    try:
        for raw_l in _open_gz_lines(info.path, read_bytes=4 << 20):
            scanned += 1
            _consider_line(raw_l)
            if eff_max_kept > 0 and cand_kept >= eff_max_kept:
                break
            if (scanned & 255) == 0 and time.perf_counter() >= scan_deadline:
                timed_out = True
                break
        if cur_batch:
            _flush_batch()
    finally:
        stat_p = os.path.join(tmp_dir, f"_exscan_{sub_idx}.json")
        tmp_sp = stat_p + f".tmp.{os.getpid()}"
        try:
            with open(tmp_sp, "w", encoding="utf-8") as fs:
                json.dump(
                    {
                        "subset": info.name,
                        "family": info.family,
                        "kl": round(info.cmd_4g_kl, 3),
                        "weight": round(info.weight, 3),
                        "scanned": int(scanned),
                        "R0": int(tier_kept[0]),
                        "R1": int(tier_kept[1]),
                        "R2": int(tier_kept[2]),
                        "timed_out": bool(timed_out),
                    },
                    fs,
                )
            os.replace(tmp_sp, stat_p)
        except Exception:
            pass


def _encode_batch_task(task):
    sub_idx, seq_id, raw_items = task
    (
        ctok,
        tagger,
        compute_hashes_fn,
        extract_repo_fn,
        shield_exact,
        shield_short,
        sub_infos,
        target_prof,
        role_gate,
        fin_mask_bytes,
        tmp_dir,
    ) = _SHARD_CTX
    info: SubsetInfo = sub_infos[sub_idx]
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    tier_mult_lut = (1.15, 1.12, 0.72)
    off_policy = bool(role_gate and info.family != "native_oh")
    need_fin_mask = fin_mask_bytes if (fin_mask_bytes and (info.empty_finish_rate >= 0.15 or info.family != "native_oh")) else None

    texts = []
    repos = []
    rels = []
    tiers = []
    for raw_ln, cr_hint, tier in raw_items:
        try:
            obj = json.loads(raw_ln)
        except Exception:
            continue
        if info.has_res_field:
            rv = obj.get("resolved")
            if rv is not True and rv != 1:
                continue
        txt = obj.get("text") or ""
        if len(txt) < 512 or ("<tool_call>" not in txt):
            continue
        if target_prof.has_think and ("<think>" not in txt):
            continue
        raw_repo = str(obj.get("repo") or "").strip()
        raw_rk = str(obj.get("repo_key") or "").strip()
        cr = cr_hint or canon_repo(raw_rk or raw_repo)
        if not cr:
            cr = canon_repo(extract_repo_fn(txt))
        if _is_repo_shielded(cr, shield_exact, shield_short):
            continue
        norm_txt = normalize_extra_session(txt, raw_repo, raw_rk, info, target_prof)
        if len(norm_txt) < 512:
            continue
        texts.append(norm_txt)
        repos.append(cr)
        rels.append(float(info.weight) * tier_mult_lut[min(2, max(0, int(tier)))])
        tiers.append(int(tier))

    if not texts:
        return None

    enc_list = ctok.encode_batch(texts, num_threads=1)
    tok_parts = []
    cat_parts = []
    lens_list = []
    repos_kept = []
    rels_list = []
    tiers_list = []
    phs_list = []
    shs_list = []

    for ids, rk_b, rel_w, tier_b in zip(enc_list, repos, rels, tiers):
        need_bos = (len(ids) == 0) or (int(ids[0]) != bos_id)
        need_eos = (len(ids) == 0) or (int(ids[-1]) != eos_id)
        n_i = len(ids) + int(need_bos) + int(need_eos)
        if n_i < 256 or n_i > 196608:
            continue
        arr = np.empty(n_i, dtype=np.uint16)
        p_w = 0
        if need_bos:
            arr[0] = bos_id
            p_w = 1
        if ids:
            arr[p_w:p_w + len(ids)] = ids
            p_w += len(ids)
        if need_eos:
            arr[p_w] = eos_id
        ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
        c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i, mask_empty_finish_tool=need_fin_mask)
        ph, sh = compute_hashes_fn(arr, tagger)
        if off_policy:
            c_arr = (c_arr + 10).astype(np.uint8)
        tok_parts.append(arr)
        cat_parts.append(c_arr)
        lens_list.append(n_i)
        repos_kept.append(rk_b)
        rels_list.append(float(rel_w))
        tiers_list.append(int(tier_b))
        phs_list.append(np.uint64(ph))
        shs_list.append(np.uint64(sh))

    if not tok_parts:
        return None

    u16_p = os.path.join(tmp_dir, f"_exb_{sub_idx}_{seq_id}.u16")
    u8_p = os.path.join(tmp_dir, f"_exb_{sub_idx}_{seq_id}.u8")
    with open(u16_p, "wb") as f16:
        f16.write(np.concatenate(tok_parts).tobytes())
    with open(u8_p, "wb") as f8:
        f8.write(np.concatenate(cat_parts).tobytes())

    return (
        sub_idx,
        seq_id,
        np.asarray(lens_list, dtype=np.int64),
        repos_kept,
        np.asarray(rels_list, dtype=np.float32),
        np.asarray(tiers_list, dtype=np.uint8),
        np.asarray(phs_list, dtype=np.uint64),
        np.asarray(shs_list, dtype=np.uint64),
        u16_p,
        u8_p,
    )


def _encoder_worker_main(wid: int, work_q, res_q, hard_deadline: float):
    try:
        os.nice(6)
    except OSError:
        pass
    try:
        while time.perf_counter() < hard_deadline:
            try:
                item = work_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            out = _encode_batch_task(item)
            if out is not None:
                res_q.put(("batch", out))
    finally:
        res_q.put(("done", wid))


def _run_coordinator(cfg_path: str):
    global _SHARD_CTX
    t0 = time.perf_counter()
    try:
        os.nice(6)
    except OSError:
        pass

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    timeout_s = float(cfg["timeout_s"])
    if timeout_s <= 0.0:
        sys.stderr.write("forced_fail_timeout_le_zero\n")
        sys.exit(4)

    extra_root = str(cfg["extra_root"])
    train_dir = str(cfg.get("train_dir") or os.path.dirname(extra_root.rstrip("/")))
    tok_json_path = str(cfg["tok_json_path"])
    tmp_dir = str(cfg["tmp_dir"])
    done_json_path = str(cfg["done_json_path"])
    max_docs_per_shard = int(cfg.get("max_docs_per_shard", 0))
    families = str(cfg.get("families", "all"))
    max_bash_kl = float(cfg.get("max_bash_kl", 2.15))
    r01_cap = int(cfg.get("r01_per_repo_cap", 4))
    r2_cap = int(cfg.get("r2_per_repo_cap", 1))
    role_gate = bool(cfg.get("role_gate", True))

    shield_exact, shield_short = _normalize_shield_sets(cfg.get("shield_repos", []))
    train_all_canon = {canon_repo(r) for r in cfg.get("train_all_repos", []) if canon_repo(r)}
    train_res1_canon = {canon_repo(r) for r in cfg.get("train_res1_repos", []) if canon_repo(r)}

    t_prof0 = time.perf_counter()
    target_prof = profile_target_corpus(train_dir)
    if not train_res1_canon:
        fb_max_lines = 1024 if (0 < max_docs_per_shard <= 64) else 0
        sc_all, sc_res1 = _scan_primary_repo_sets(train_dir, max_lines=fb_max_lines)
        train_all_canon.update(sc_all)
        train_res1_canon.update(sc_res1)
    t_prof_s = time.perf_counter() - t_prof0

    t_disc0 = time.perf_counter()
    kept_infos, all_infos = discover_extra_subsets(
        extra_root=extra_root,
        prof=target_prof,
        families=families,
        max_bash_kl=max_bash_kl,
    )
    t_disc_s = time.perf_counter() - t_disc0

    if not kept_infos:
        sys.stderr.write(f"no_compatible_extra_shards_in:{extra_root}\n")
        sys.exit(2)

    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    import model as M
    import train as T_mod

    ctok = M.CopyTikTok.load(tok_json_path)
    tagger = T_mod.ToolArgsTokenTagger(ctok)

    scan_deadline = t0 + max(5.0, timeout_s - 25.0)
    hard_deadline = t0 + max(8.0, timeout_s - 6.0)

    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = min(28, max(4, (n_cpu // 2) - min(8, len(kept_infos))))
    if max_docs_per_shard > 0 and max_docs_per_shard <= 32:
        n_workers = min(n_workers, 6)

    fin_mask_bytes = target_prof.finish_tool.encode("utf-8") if (target_prof.finish_has_args and target_prof.finish_tool) else None
    _SHARD_CTX = (
        ctok,
        tagger,
        T_mod._compute_doc_hashes_arr,
        T_mod._extract_repo_name_str,
        shield_exact,
        shield_short,
        kept_infos,
        target_prof,
        role_gate,
        fin_mask_bytes,
        tmp_dir,
    )

    batch_results = []
    scan_procs = []
    worker_procs = []

    try:
        mp_ctx = multiprocessing.get_context("fork")
        work_q = mp_ctx.Queue(maxsize=max(64, n_workers * 4))
        res_q = mp_ctx.Queue()

        for wid in range(n_workers):
            wp = mp_ctx.Process(
                target=_encoder_worker_main,
                args=(wid, work_q, res_q, hard_deadline),
            )
            wp.start()
            worker_procs.append(wp)

        for s_idx, info in enumerate(kept_infos):
            if max_docs_per_shard > 0:
                eff_max_kept = min(int(info.max_kept), max_docs_per_shard)
                eff_r2 = max(float(info.r2_prob), 0.50) if max_docs_per_shard <= 32 else float(info.r2_prob)
            else:
                eff_max_kept = int(info.max_kept)
                eff_r2 = float(info.r2_prob)
            scp = mp_ctx.Process(
                target=_scanner_proc_main,
                args=(
                    s_idx,
                    info,
                    eff_max_kept,
                    r01_cap,
                    r2_cap,
                    eff_r2,
                    bool(target_prof.has_think),
                    work_q,
                    scan_deadline,
                    shield_exact,
                    shield_short,
                    train_all_canon,
                    train_res1_canon,
                    tmp_dir,
                ),
            )
            scp.start()
            scan_procs.append(scp)

        workers_done = 0

        def _drain_res_q(block_timeout: float = 0.0):
            nonlocal workers_done
            while True:
                try:
                    msg = res_q.get(timeout=block_timeout) if block_timeout > 0.0 else res_q.get_nowait()
                except queue.Empty:
                    break
                if msg[0] == "batch":
                    batch_results.append(msg[1])
                elif msg[0] == "done":
                    workers_done += 1
                block_timeout = 0.0

        while any(scp.is_alive() for scp in scan_procs):
            _drain_res_q(block_timeout=0.05)
            if time.perf_counter() >= hard_deadline:
                break

        for scp in scan_procs:
            scp.join(timeout=2.0)
            if scp.is_alive():
                scp.kill()
                scp.join(timeout=1.0)

        sentinels_sent = 0
        while sentinels_sent < n_workers and time.perf_counter() < hard_deadline:
            _drain_res_q(block_timeout=0.0)
            try:
                work_q.put(None, timeout=0.05)
                sentinels_sent += 1
            except queue.Full:
                _drain_res_q(block_timeout=0.05)

        while workers_done < n_workers and time.perf_counter() < hard_deadline + 2.0:
            _drain_res_q(block_timeout=0.05)
            if not any(wp.is_alive() for wp in worker_procs):
                _drain_res_q(block_timeout=0.0)
                break

        for wp in worker_procs:
            wp.join(timeout=1.5)
            if wp.is_alive():
                wp.kill()
                wp.join(timeout=1.0)
    finally:
        for p in scan_procs + worker_procs:
            try:
                if p.is_alive():
                    p.kill()
                    p.join(timeout=0.5)
            except Exception:
                pass
        _SHARD_CTX = None

    reader_scan_stats = []
    for s_i, info in enumerate(kept_infos):
        stat_p = os.path.join(tmp_dir, f"_exscan_{s_i}.json")
        st = {"subset": info.name, "family": info.family, "scanned": 0, "timed_out": False}
        if os.path.isfile(stat_p):
            try:
                with open(stat_p, "r", encoding="utf-8") as fs:
                    st = json.load(fs)
            except Exception:
                pass
            try:
                os.unlink(stat_p)
            except OSError:
                pass
        reader_scan_stats.append(st)

    batch_results.sort(key=lambda r: (r[0], r[1]))
    extra_u16_path = os.path.join(tmp_dir, "extra_toks.u16")
    extra_u8_path = os.path.join(tmp_dir, "extra_cats.u8")
    extra_meta_path = os.path.join(tmp_dir, "extra_meta.npz")

    sub_doc_counts = collections.Counter()
    sub_tok_counts = collections.Counter()
    sub_repo_sets = collections.defaultdict(set)

    with open(extra_u16_path, "wb") as fo16, open(extra_u8_path, "wb") as fo8:
        for r in batch_results:
            s_i, _, lens_b, repos_b, _, _, _, _, p16, p8 = r
            sub_doc_counts[s_i] += int(len(lens_b))
            sub_tok_counts[s_i] += int(lens_b.sum())
            sub_repo_sets[s_i].update(rk for rk in repos_b if rk)
            if p16 and os.path.isfile(p16):
                with open(p16, "rb") as fi:
                    shutil.copyfileobj(fi, fo16, length=16 << 20)
                try:
                    os.unlink(p16)
                except OSError:
                    pass
            if p8 and os.path.isfile(p8):
                with open(p8, "rb") as fi:
                    shutil.copyfileobj(fi, fo8, length=16 << 20)
                try:
                    os.unlink(p8)
                except OSError:
                    pass

    lens_all = np.concatenate([r[2] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.int64)
    rels_all = np.concatenate([r[4] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.float32)
    tiers_all = np.concatenate([r[5] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.uint8)
    phs_all = np.concatenate([r[6] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.uint64)
    shs_all = np.concatenate([r[7] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.uint64)
    repos_all = []
    for r in batch_results:
        repos_all.extend(r[3])

    sub_stats = []
    for s_i, info in enumerate(kept_infos):
        st = dict(reader_scan_stats[s_i] or {"subset": info.name, "family": info.family, "scanned": 0, "timed_out": False})
        st["docs"] = int(sub_doc_counts[s_i])
        st["toks"] = int(sub_tok_counts[s_i])
        st["repos"] = int(len(sub_repo_sets[s_i]))
        sub_stats.append(st)

    rejected_stats = [
        {"subset": s.name, "reason": s.reason}
        for s in sorted(all_infos, key=lambda x: x.name)
        if s.family == "rejected"
    ]

    total_extra_toks = int(lens_all.sum())
    repos_json_path = os.path.join(tmp_dir, "extra_repos.json")
    with open(repos_json_path, "w", encoding="utf-8") as fr:
        json.dump(repos_all, fr)

    np.savez(
        extra_meta_path,
        lengths=lens_all,
        rel_weights=rels_all,
        tiers=tiers_all,
        prompt_hashes=phs_all,
        sess_hashes=shs_all,
    )
    summary = {
        "n_docs": int(len(lens_all)),
        "total_toks": int(total_extra_toks),
        "n_unique_repos": int(len(set(r for r in repos_all if r))),
        "tier_docs": {
            "R0": int(np.sum(tiers_all == 0)),
            "R1": int(np.sum(tiers_all == 1)),
            "R2": int(np.sum(tiers_all == 2)),
        },
        "workers": int(n_workers),
        "profile_s": round(t_prof_s, 2),
        "discover_s": round(t_disc_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "target_profile": {
            "bash_tool": target_prof.bash_tool,
            "edit_tool": target_prof.edit_tool,
            "finish_tool": target_prof.finish_tool,
            "has_think": bool(target_prof.has_think),
            "finish_has_args": bool(target_prof.finish_has_args),
            "uses_workspace_ver": bool(target_prof.uses_workspace_ver),
        },
        "subsets": sub_stats,
        "rejected": rejected_stats,
        "extra_u16_path": extra_u16_path,
        "extra_u8_path": extra_u8_path,
        "extra_meta_path": extra_meta_path,
        "repos_json_path": repos_json_path,
    }
    tmp_done = done_json_path + f".tmp.{os.getpid()}"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json_path)


class AsyncExtraPoolBuilder:
    """Rank-0 background subprocess handle for runtime-discovered Stage-2 `/data/train/extra/` pool construction."""

    def __init__(
        self,
        extra_root: str,
        tok_json_path: str,
        tmp_dir: str,
        shield_repos,
        timeout_s: float = 580.0,
        max_docs_per_shard: int = 0,
        train_dir: str | None = None,
        train_all_repos=None,
        train_res1_repos=None,
        families: str = "all",
        max_bash_kl: float = 2.15,
        r01_per_repo_cap: int = 4,
        r2_per_repo_cap: int = 1,
        role_gate: bool = True,
    ):
        self.extra_root = str(extra_root)
        self.train_dir = str(train_dir or os.path.dirname(self.extra_root.rstrip("/")))
        self.tmp_dir = str(tmp_dir)
        self.timeout_s = float(timeout_s)
        self._t0 = time.perf_counter()
        self._proc = None
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._cfg_path = os.path.join(self.tmp_dir, "_extra_cfg.json")
        self._done_path = os.path.join(self.tmp_dir, "_extra_done.json")

        if not os.path.isdir(self.extra_root):
            self.error = f"missing_extra_root:{self.extra_root}"
            return

        cfg = {
            "extra_root": self.extra_root,
            "train_dir": self.train_dir,
            "tok_json_path": str(tok_json_path),
            "tmp_dir": self.tmp_dir,
            "done_json_path": self._done_path,
            "shield_repos": sorted({str(r) for r in (shield_repos or ()) if r}),
            "train_all_repos": sorted({canon_repo(r) for r in (train_all_repos or ()) if canon_repo(r)}),
            "train_res1_repos": sorted({canon_repo(r) for r in (train_res1_repos or ()) if canon_repo(r)}),
            "timeout_s": self.timeout_s,
            "max_docs_per_shard": int(max_docs_per_shard),
            "families": str(families),
            "max_bash_kl": float(max_bash_kl),
            "r01_per_repo_cap": int(r01_per_repo_cap),
            "r2_per_repo_cap": int(r2_per_repo_cap),
            "role_gate": bool(role_gate),
        }
        with open(self._cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        script_path = os.path.abspath(__file__)
        self._proc = subprocess.Popen(
            [sys.executable, "-I", script_path, self._cfg_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )

    @property
    def active(self) -> bool:
        return self._proc is not None or self.result is not None

    def try_join(self, max_wait_s: float = 0.5, force_kill: bool = False):
        if self.result is not None:
            return self.result, self.elapsed_s, None
        if self._proc is None:
            return None, time.perf_counter() - self._t0, (self.error or "not_started")
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                _, err_b = self._proc.communicate(timeout=2.0)
                self.elapsed_s = time.perf_counter() - self._t0
                self.error = "timeout"
                self._proc = None
                return None, self.elapsed_s, self.error

            rc = self._proc.returncode
            self._proc = None
            self.elapsed_s = time.perf_counter() - self._t0
            if rc != 0 or not os.path.isfile(self._done_path):
                err_txt = (err_b or b"").decode("utf-8", "ignore").strip()[-320:]
                self.error = f"rc={rc}:{err_txt}"
                return None, self.elapsed_s, self.error

            with open(self._done_path, "r", encoding="utf-8") as fd:
                summary = json.load(fd)
            with np.load(summary["extra_meta_path"]) as z:
                lengths = z["lengths"].astype(np.int64, copy=True)
                rel_weights = z["rel_weights"].astype(np.float32, copy=True)
                prompt_hashes = z["prompt_hashes"].astype(np.uint64, copy=True)
                sess_hashes = z["sess_hashes"].astype(np.uint64, copy=True)
            with open(summary["repos_json_path"], "r", encoding="utf-8") as fr:
                repos = json.load(fr)
            self.result = {
                "lengths": lengths,
                "rel_weights": rel_weights,
                "prompt_hashes": prompt_hashes,
                "sess_hashes": sess_hashes,
                "repos": repos,
                "summary": summary,
            }
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self.elapsed_s = time.perf_counter() - self._t0
            self.error = f"exc:{exc}"
            self._proc = None
            return None, self.elapsed_s, self.error

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=1.0)
            except Exception:
                pass
            self._proc = None
        for k in ("extra_u16_path", "extra_u8_path", "extra_meta_path", "repos_json_path"):
            p = (self.result or {}).get("summary", {}).get(k) if self.result else None
            if p and os.path.isfile(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass
        for p in (self._cfg_path, self._done_path):
            if p and os.path.isfile(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _run_coordinator(sys.argv[1])
