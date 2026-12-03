"""Zero-Hardcoding Runtime Extra-Data Discovery, Asymmetric `OpenHandsNorm` / `OpenHandsBashNorm`
Normalization, `ExtraANorm` Empty-Args Demotion, and Zero-Idle Per-Rank `ExtraRoleGate` Streamer.

Compliant with `/task/README.md` §1.2 (zero hardcoded subset names, system prompts, repo lists, or counts):
  1. `profile_target_corpus(data_dir, modal_sys_body)`: profiles `--data` at runtime (`< 0.15s` via `pyarrow`)
     to infer target `<system>` prompt, `<think>` usage, dominant shell/editor/finish tool names,
     `/workspace/<org>__<repo>__<ver>` path convention, `<tool_response>` format, bash 4-gram distribution,
     and whether `finish` uses non-empty arguments.
  2. `discover_extra_subsets_ddp(...)`: probes `<extra_dir>/*/sessions.jsonl.gz` across DDP ranks (`< 0.4s`,
     `try/except`-guarded before collectives) to auto-classify every discovered subset into:
       - `native_oh`: native target tool names + raw `<tool_response>` + `<think>`
       - `oh_norm_twin`: multi-tool (`str_replace_editor`) with alternate shell/submit names or `OBSERVATION:`
       - `bash_json_twin`: shell-centric with JSON `<tool_response>{"output": ...}` and low bash 4-gram KL
       - `rejected`: 0% `resolved==1`, low `<think>` when target uses `<think>`, or incompatible schema
     Also auto-detects language-sorted headers (`is_lang_sorted`) and heavy `"think"` tool-call rates at runtime.
  3. `select_member_subsets(subsets, family_mode, member_idx)`: routes cross-member asymmetric families
     (`editor_plus_native` on `M0` vs `bash_plus_native` on `M1`) for ensemble log-mixture decorrelation,
     with graceful fallback if only one family (or no `extra/`) exists.
  4. `ExtraRolePool`: per-rank zero-stall background thread with `pyarrow` C++ gzip decompression, 180-byte
     header filtering, `0%` `hold_repos` leakage, `ExtraANorm` empty-`{}` `<tool_args>` demotion (`cat 6/7 -> 5`),
     and `ExtraRoleGate` (`0..9 -> 10..19`) `uint8` category shift.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
import glob
import gzip
import json
import math
import os
import queue
import re
import threading
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from bpe_buffer import worker_encoder

_SYS_HDR_CANDS = (
    "<|start_header_id|>system<|end_header_id|>\n",
    "<|im_start|>system\n",
    "<|start_header_id|>system<|end_header_id|>",
    "<|im_start|>system",
)
_ASST_HDR_CANDS = (
    "<|start_header_id|>assistant<|end_header_id|>\n",
    "<|im_start|>assistant\n",
    "<|start_header_id|>assistant<|end_header_id|>",
    "<|im_start|>assistant",
)
_END_TURN_CANDS = ("<|eot_id|>", "<|im_end|>")
_BOS = "<|begin_of_text|>"
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_NON_ALNUM_SEP_RE = re.compile(r"[/_]+")
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_PATH_NORM_RE = re.compile(r"(?:/workspace/[^\s'\"`;|&]+|/testbed(?:/[^\s'\"`;|&]+)?)")
_RESOLVED_1_RE = re.compile(rb'"resolved"\s*:\s*(?:1\b|true\b)')
_RESOLVED_0_RE = re.compile(rb'"resolved"\s*:\s*(?:0\b|false\b)')
_EMPTY_TERM_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:finish|submit)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ECHO_SUBMIT_RE = re.compile(r"<tool_call>[^<]*COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT")
_OBS_PREFIX_RE = re.compile(r"<tool_response>\s*OBSERVATION:\s*")


@dataclass
class TargetProfile:
    sys_prompt: str = ""
    has_think: bool = True
    think_rate: float = 1.0
    bash_tool: str = "execute_bash"
    edit_tool: str = "str_replace_editor"
    finish_tool: str = "finish"
    tool_names: Set[str] = field(default_factory=lambda: {"execute_bash", "str_replace_editor", "think", "finish"})
    uses_workspace_ver: bool = True
    tool_resp_is_json: bool = False
    cmd_4g_probs: Dict[str, float] = field(default_factory=dict)
    finish_has_args: bool = True
    n_sampled: int = 0


@dataclass
class SubsetInfo:
    name: str
    path: str
    family: str
    src_bash_tool: str = ""
    src_submit_tool: str = ""
    has_testbed: bool = False
    json_resp_rate: float = 0.0
    obs_prefix_rate: float = 0.0
    think_rate: float = 0.0
    cmd_4g_kl: float = 9.99
    res1_rate: float = 0.0
    is_lang_sorted: bool = False
    has_think_tool_spam: bool = False
    weight: float = 0.0
    reason: str = ""


class _PyArrowLineReader:
    """GIL-releasing C++ gzip line reader via `pyarrow` (`3-5x` faster than `gzip.open`), with stdlib fallback."""

    def __init__(self, path: str, chunk_bytes: int = 1 << 20):
        self.path = path
        self.chunk_bytes = int(chunk_bytes)
        self._pa_stream = None
        self._gz = None
        self._buf = b""
        self._lines: collections.deque = collections.deque()
        self._eof = False
        if path.endswith(".gz"):
            try:
                import pyarrow as pa

                self._pa_stream = pa.input_stream(path, compression="gzip")
            except Exception:
                self._gz = gzip.open(path, "rb")
        else:
            self._gz = open(path, "rb")

    def readline(self) -> bytes:
        while not self._lines and not self._eof:
            if self._pa_stream is not None:
                chunk = self._pa_stream.read(self.chunk_bytes)
                if not chunk:
                    self._eof = True
                    if self._buf:
                        self._lines.append(self._buf)
                        self._buf = b""
                    break
                data = self._buf + chunk
                parts = data.split(b"\n")
                self._buf = parts.pop()
                for p in parts:
                    if p:
                        self._lines.append(p)
            else:
                line = self._gz.readline()
                if not line:
                    self._eof = True
                    break
                line = line.rstrip(b"\r\n")
                if line:
                    return line
        return self._lines.popleft() if self._lines else b""

    def close(self):
        if self._pa_stream is not None:
            try:
                self._pa_stream.close()
            except Exception:
                pass
            self._pa_stream = None
        if self._gz is not None:
            try:
                self._gz.close()
            except Exception:
                pass
            self._gz = None


def _iter_lines_fast(path: str, max_lines: int = 0):
    rdr = _PyArrowLineReader(path, chunk_bytes=1 << 19)
    try:
        n = 0
        while True:
            if max_lines > 0 and n >= max_lines:
                break
            line = rdr.readline()
            if not line:
                break
            n += 1
            yield line
    finally:
        rdr.close()


def canon_repo_key(s: Optional[str]) -> str:
    """Canonicalizes `/data/train` `repo` (`a/b`), workspace (`a__b__1.0`), and `extra/*` `repo_key` (`a_b`)."""
    if not s:
        return ""
    out = str(s).strip().lower()
    if out.endswith(".git"):
        out = out[:-4]
    out = _VER_SUFFIX_RE.sub("", out)
    return _NON_ALNUM_SEP_RE.sub("_", out).strip("_")


def workspace_slug_from_meta(repo: str, repo_key: str) -> str:
    """Formats a `/workspace/<org>__<repo>__1.0` slug from raw session metadata."""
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


def _find_sys_span(text: str):
    for hdr in _SYS_HDR_CANDS:
        s = text.find(hdr)
        if s >= 0:
            b = s + len(hdr)
            best_e = -1
            for et in _END_TURN_CANDS:
                e = text.find(et, b, b + 32780)
                if e > b and (best_e < 0 or e < best_e):
                    best_e = e
            if best_e > b:
                return hdr, b, best_e
    return "", -1, -1


def _extract_sys_body(text: str) -> str:
    _, b, e = _find_sys_span(text)
    return text[b:e] if (b >= 0 and e > b) else ""


def _update_cmd_4grams(cmd: str, counter: collections.Counter, max_chars: int = 240):
    c = _PATH_NORM_RE.sub("/REPO", cmd.strip())[:max_chars]
    if len(c) < 4:
        return
    for i in range(len(c) - 3):
        counter[c[i : i + 4]] += 1


def _kl_4gram(target_probs: Dict[str, float], sub_counts: collections.Counter) -> float:
    tot = sum(sub_counts.values())
    if not target_probs or tot <= 0:
        return 0.0
    eps = 1e-6
    kl = 0.0
    for g, p in target_probs.items():
        q = max(eps, sub_counts.get(g, 0) / float(tot))
        kl += p * math.log(max(eps, p) / q)
    return float(max(0.0, kl))


def profile_target_corpus(
    data_dir: str,
    modal_sys_body: str = "",
    max_docs: int = 64,
    max_scan: int = 160,
    sample_texts: Optional[Sequence[str]] = None,
) -> TargetProfile:
    """Profiles `--data` (`/data/train`) at runtime (`< 0.15s`) with zero hardcoded corpus assumptions.

    When `sample_texts` is provided (uniformly strided across the full primary corpus),
    we profile directly from those texts so language-ordered primary corpora are sampled
    representatively instead of only from the head of `sessions.jsonl.gz`.
    """
    sess_path = ""
    if sample_texts is None:
        d_root = str(data_dir or "")
        for _cand in (
            os.path.join(d_root, "sessions.jsonl.gz"),
            os.path.join(d_root, "train", "sessions.jsonl.gz"),
            os.path.join(d_root, "sessions.jsonl"),
            os.path.join(d_root, "train", "sessions.jsonl"),
        ):
            if _cand and os.path.isfile(_cand):
                sess_path = _cand
                break
        if not sess_path:
            return TargetProfile(sys_prompt=modal_sys_body or "")

    sys_counts: collections.Counter = collections.Counter()
    bash_name_counts: collections.Counter = collections.Counter()
    edit_name_counts: collections.Counter = collections.Counter()
    finish_name_counts: collections.Counter = collections.Counter()
    all_tool_counts: collections.Counter = collections.Counter()
    cmd_4g: collections.Counter = collections.Counter()
    n_docs = 0
    n_think = 0
    n_ws_ver = 0
    n_resp = 0
    n_resp_json = 0
    n_empty_args = 0
    n_nonempty_finish = 0

    def _ingest_text(text: str):
        nonlocal n_docs, n_think, n_ws_ver, n_resp, n_resp_json, n_empty_args, n_nonempty_finish
        if not text:
            return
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

    try:
        if sample_texts is not None:
            for text in sample_texts:
                if n_docs >= max_docs:
                    break
                _ingest_text(str(text or ""))
        else:
            for raw in _iter_lines_fast(sess_path, max_lines=max_scan):
                if n_docs >= max_docs:
                    break
                if _RESOLVED_0_RE.search(raw[:400]) and not _RESOLVED_1_RE.search(raw[:400]):
                    continue
                try:
                    rec = json.loads(raw)
                except Exception:
                    continue
                _ingest_text(rec.get("text") or "")
    except Exception:
        pass

    if n_docs == 0:
        return TargetProfile(sys_prompt=modal_sys_body or "")

    top_sys = modal_sys_body or (sys_counts.most_common(1)[0][0] if sys_counts else "")
    think_rate = n_think / float(max(1, n_docs))
    bash_tool = bash_name_counts.most_common(1)[0][0] if bash_name_counts else "execute_bash"
    edit_tool = edit_name_counts.most_common(1)[0][0] if edit_name_counts else "str_replace_editor"
    finish_tool = finish_name_counts.most_common(1)[0][0] if finish_name_counts else "finish"
    top_tools = {k for k, v in all_tool_counts.items() if v >= max(2, int(0.005 * sum(all_tool_counts.values())))}
    top_tools.update({bash_tool, edit_tool, finish_tool})

    top_4g = cmd_4g.most_common(3000)
    top_sum = max(1, sum(v for _, v in top_4g))
    cmd_4g_probs = {k: v / float(top_sum) for k, v in top_4g} if cmd_4g else {}

    return TargetProfile(
        sys_prompt=top_sys,
        has_think=(think_rate >= 0.50),
        think_rate=float(think_rate),
        bash_tool=bash_tool,
        edit_tool=edit_tool,
        finish_tool=finish_tool,
        tool_names=top_tools,
        uses_workspace_ver=(n_ws_ver / float(max(1, n_docs)) >= 0.40),
        tool_resp_is_json=(n_resp_json / float(max(1, n_resp)) >= 0.50),
        cmd_4g_probs=cmd_4g_probs,
        finish_has_args=(n_nonempty_finish >= n_empty_args),
        n_sampled=n_docs,
    )


def _probe_one_subset(name: str, path: str, prof: TargetProfile, probe_res1: int = 16, max_scan: int = 120) -> SubsetInfo:
    n_scanned = 0
    n_res1 = 0
    n_has_res_field = 0
    n_think = 0
    n_testbed = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_obs = 0
    n_think_spam = 0
    head_langs: collections.Counter = collections.Counter()
    tool_counts: collections.Counter = collections.Counter()
    bash_counts: collections.Counter = collections.Counter()
    edit_counts: collections.Counter = collections.Counter()
    submit_counts: collections.Counter = collections.Counter()
    cmd_4g: collections.Counter = collections.Counter()

    try:
        for raw in _iter_lines_fast(path, max_lines=max_scan):
            if n_res1 >= probe_res1:
                break
            n_scanned += 1
            hdr = raw[:512]
            is_r1 = bool(_RESOLVED_1_RE.search(hdr))
            is_r0 = bool(_RESOLVED_0_RE.search(hdr))
            if is_r1 or is_r0:
                n_has_res_field += 1
            if n_scanned <= 28:
                m_lang = re.search(rb'"language"\s*:\s*"([^"]{1,40})"', hdr)
                if m_lang:
                    head_langs[m_lang.group(1).decode("utf-8", errors="ignore").strip().lower()] += 1
            if is_r0 and not is_r1:
                continue
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            if "resolved" in rec and rec.get("resolved") not in (1, True):
                continue
            text = rec.get("text") or ""
            if not text:
                continue
            n_res1 += 1
            if "<think>" in text:
                n_think += 1
            if "/testbed" in text:
                n_testbed += 1
            think_calls_here = 0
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
                if tname == "think":
                    think_calls_here += 1
                if "path" in targs and (
                    "command" in targs or "old_str" in targs or "file_text" in targs or "view_range" in targs or "new_str" in targs
                ):
                    edit_counts[tname] += 1
                elif "command" in targs and isinstance(targs["command"], str) and "path" not in targs:
                    bash_counts[tname] += 1
                    _update_cmd_4grams(targs["command"], cmd_4g)
                elif tname in ("submit", "finish") or ("message" in targs and len(targs) <= 2):
                    submit_counts[tname] += 1
            if think_calls_here > 2:
                n_think_spam += 1
            for m in _TOOL_RESP_RE.finditer(text):
                body = m.group(1).lstrip()
                if not body:
                    continue
                n_resp += 1
                if body.startswith("{") and '"output"' in body[:200]:
                    n_resp_json += 1
                elif body.startswith("OBSERVATION:"):
                    n_resp_obs += 1
            if prof.has_think and n_res1 >= 6 and n_think == 0:
                return SubsetInfo(name=name, path=path, family="rejected", reason="low_think(0.00)")
    except Exception as exc:
        return SubsetInfo(name=name, path=path, family="rejected", reason=f"err:{type(exc).__name__}")

    if n_res1 < 3:
        return SubsetInfo(name=name, path=path, family="rejected", reason=f"low_res1({n_res1}/{n_scanned})")

    think_rate = n_think / float(n_res1)
    if prof.has_think and think_rate < 0.50:
        return SubsetInfo(name=name, path=path, family="rejected", think_rate=think_rate, reason=f"low_think({think_rate:.2f})")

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
    cmd_kl = _kl_4gram(prof.cmd_4g_probs, cmd_4g) if cmd_4g else 0.50
    res1_rate = n_res1 / float(max(1, n_scanned))
    has_testbed = (n_testbed / float(n_res1)) >= 0.30

    tot_lang = sum(head_langs.values())
    top_lang_frac = (head_langs.most_common(1)[0][1] / float(tot_lang)) if tot_lang >= 8 else 0.0
    is_lang_sorted = top_lang_frac >= 0.88
    has_think_spam = (n_think_spam / float(n_res1)) >= 0.15

    family = "rejected"
    reason = ""
    if native_match >= 0.80 and json_resp_rate < 0.50 and obs_prefix_rate < 0.50:
        family = "native_oh"
        reason = "native_schema"
    elif bash_share >= 0.85 and json_resp_rate >= 0.50 and cmd_kl <= 2.60:
        family = "bash_json_twin"
        reason = f"bash_json(kl={cmd_kl:.2f})"
    elif compat_share >= 0.85 and json_resp_rate < 0.50 and (obs_prefix_rate >= 0.25 or edit_share >= 0.05):
        family = "oh_norm_twin"
        reason = f"oh_norm(kl={cmd_kl:.2f})"
    else:
        reason = f"schema_mismatch(nat={native_match:.2f},compat={compat_share:.2f},kl={cmd_kl:.2f})"

    weight = 0.0
    if family != "rejected":
        weight = float(math.exp(-0.45 * min(cmd_kl, 4.0)))
        if family == "native_oh":
            weight *= 1.15
        elif family == "bash_json_twin":
            weight *= 1.05
        else:
            weight *= 0.95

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
        is_lang_sorted=bool(is_lang_sorted),
        has_think_tool_spam=bool(has_think_spam),
        weight=weight,
        reason=reason,
    )


def discover_extra_subsets_ddp(
    extra_dir: str,
    prof: TargetProfile,
    rank: int = 0,
    world: int = 1,
    dist_mod=None,
    probe_res1: int = 16,
    max_scan: int = 120,
) -> List[SubsetInfo]:
    """Collective-safe DDP-parallel subset discovery (`< 0.4s` wall, `try/except`-guarded before collectives)."""
    paths: List[str] = []
    if extra_dir and os.path.isdir(extra_dir):
        for fn in sorted(os.listdir(extra_dir)):
            sub_dir = os.path.join(extra_dir, fn)
            if not os.path.isdir(sub_dir):
                continue
            for cand in ("sessions.jsonl.gz", "train.jsonl.gz", "sessions.jsonl", "train.jsonl"):
                cand_p = os.path.join(sub_dir, cand)
                if os.path.isfile(cand_p):
                    paths.append(cand_p)
                    break
    if not paths:
        return []

    local_infos: List[SubsetInfo] = []
    try:
        w = max(1, int(world))
        for i, p in enumerate(paths):
            if (i % w) != int(rank):
                continue
            sub_name = os.path.basename(os.path.dirname(p))
            local_infos.append(_probe_one_subset(sub_name, p, prof, probe_res1=probe_res1, max_scan=max_scan))
    except Exception:
        pass

    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and int(world) > 1:
        gathered = [None for _ in range(int(world))]
        dist_mod.all_gather_object(gathered, local_infos)
        infos = [x for sub in gathered for x in (sub or [])]
    else:
        infos = local_infos

    kept = [s for s in infos if s.family != "rejected" and s.weight > 0.0]
    kept.sort(key=lambda s: (-s.weight, s.cmd_4g_kl, s.name))
    return kept


def select_member_subsets(
    discovered: Sequence[SubsetInfo],
    family_mode: str = "all",
    member_idx: int = 0,
    explicit_sources: Optional[Sequence[str]] = None,
    n_members: int = 3,
) -> List[SubsetInfo]:
    """Builds a high-coverage interleaved subset schedule for member `member_idx` (zero hardcoded names).

    In `comp_k3` mode (default for heterogeneous K=3 ensembles):
      - Anchors the top-weight native target-schema subset(s) (`min(2, len(natives))`) in EVERY member.
      - Complements the remaining discovered subsets (natives + all normalized twins) across `n_members`
        so each member covers `>= 75%` of all compatible subsets, the ensemble union is 100% (zero
        dropped subsets globally), and every member drops a distinct non-anchor slice for diversity.
    """
    if not discovered:
        return []
    by_name = {s.name: s for s in discovered}
    if explicit_sources:
        out_exp = [by_name[n] for n in explicit_sources if n in by_name]
        if out_exp:
            return out_exp

    natives = [s for s in discovered if s.family == "native_oh"]
    editors = [s for s in discovered if s.family == "oh_norm_twin"]
    bashes = [s for s in discovered if s.family == "bash_json_twin"]
    mode = str(family_mode or "all").strip().lower()

    if mode == "comp_k3":
        k_ens = max(1, int(n_members))
        n_tot = len(discovered)
        if k_ens <= 1 or n_tot <= 3:
            kept_all = list(discovered)
        else:
            anchor_n = min(2, len(natives)) if natives else 1
            anchors = list(natives[:anchor_n]) if natives else [discovered[0]]
            anchor_names = {s.name for s in anchors}
            # Interleave remaining natives, editors, bashes so disjoint drops spread across families
            rem_nat = [s for s in natives[anchor_n:]]
            rem_ed = [s for s in editors if s.name not in anchor_names]
            rem_ba = [s for s in bashes if s.name not in anchor_names]
            pool: List[SubsetInfo] = []
            for idx_p in range(max(len(rem_nat), len(rem_ed), len(rem_ba))):
                if idx_p < len(rem_ba):
                    pool.append(rem_ba[idx_p])
                if idx_p < len(rem_ed):
                    pool.append(rem_ed[idx_p])
                if idx_p < len(rem_nat):
                    pool.append(rem_nat[idx_p])
            max_drops_per_member = max(1, min(len(pool) // k_ens, n_tot // 4))
            drop_indices = {
                i for i in range(len(pool))
                if (i % k_ens) == (int(member_idx) % k_ens)
            }
            if len(drop_indices) > max_drops_per_member:
                drop_indices = set(sorted(drop_indices)[:max_drops_per_member])
            kept_all = anchors + [s for i, s in enumerate(pool) if i not in drop_indices]

        k_nat = [s for s in kept_all if s.family == "native_oh"]
        k_aux = [s for s in kept_all if s.family != "native_oh"]
        # Deterministic per-member rotation so members encounter subsets in different phases
        if len(k_nat) > 1:
            r_n = int(member_idx) % len(k_nat)
            k_nat = k_nat[r_n:] + k_nat[:r_n]
        if len(k_aux) > 1:
            r_a = int(member_idx) % len(k_aux)
            k_aux = k_aux[r_a:] + k_aux[:r_a]
        if not k_nat:
            return k_aux
        if not k_aux:
            return k_nat
        # Interleave so every kept native & twin appears in the cycle while keeping natives >= 55% of slots
        sched: List[SubsetInfo] = []
        ni, ai = 0, 0
        n_slots = max(len(k_nat) + len(k_aux), 2 * len(k_aux) + 1)
        while len(sched) < n_slots:
            sched.append(k_nat[ni % len(k_nat)])
            ni += 1
            if len(sched) < n_slots and ((len(sched) % 2) == 1 or ni >= len(k_nat)):
                sched.append(k_aux[ai % len(k_aux)])
                ai += 1
        return sched

    # Deterministic per-member ordering diversity on shared `native_oh` subsets
    if (member_idx % 2) == 1 and len(natives) > 1:
        natives = list(reversed(natives))

    if mode == "native":
        aux = []
    elif mode == "editor_plus_native":
        aux = list(editors) if editors else list(bashes)
    elif mode == "bash_plus_native":
        aux = list(bashes) if bashes else list(editors)
    else:
        aux = list(editors) + list(bashes)

    if not natives:
        return list(aux) if aux else list(discovered)
    if not aux:
        return list(natives)

    # Interleave native + normalized twin subsets so every selected subset appears in the cycle
    sched = []
    ni, ai = 0, 0
    n_slots = max(len(natives) + len(aux), 2 * len(aux) + 1)
    while len(sched) < n_slots:
        sched.append(natives[ni % len(natives)])
        ni += 1
        if len(sched) < n_slots and ((len(sched) % 2) == 1 or ni >= len(natives)):
            sched.append(aux[ai % len(aux)])
            ai += 1
    return sched


def _unwrap_json_tool_response(match: re.Match) -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out = obj.get("output")
                if not isinstance(out, str):
                    out = obj.get("stdout")
                if isinstance(out, str):
                    return f"<tool_response>{out}</tool_response>"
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
    asst_hdr = ""
    first_asst = -1
    for cand in _ASST_HDR_CANDS:
        p = text.find(cand)
        if p >= 0 and (first_asst < 0 or p < first_asst):
            first_asst = p
            asst_hdr = cand
    if first_asst < 0:
        return text
    idx = text.rfind(_SUBMIT_SENTINEL)
    if idx < first_asst:
        return text
    asst_start = text.rfind(asst_hdr, first_asst, idx)
    if asst_start < first_asst:
        return text
    return text[:asst_start]


def _strip_empty_term_and_review_loop(text: str, search_lo: int = 0) -> str:
    """Tail-only Bug #5 fix (`#277e9a4`, `@sr-38@44416406`): strip ONLY a trailing empty-dict
    `finish{}`/`submit{}` or `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` turn when NO subsequent
    `<tool_call>` follows it. Removes 100% of trailing empty stubs (`a/c8/c11/c12`) while
    preserving 100% of real post-submit `execute_bash`/`str_replace_editor` review calls
    (`1,019/309/160` real calls per 100 docs in `c8/c11/c12`).
    """
    if search_lo <= 0:
        _, sb, end = _find_sys_span(text)
        if end > 0:
            search_lo = end
    tail_lo = max(search_lo, len(text) - 2048)
    tail = text[tail_lo:]
    if ('"finish"' in tail) or ('"submit"' in tail):
        last_m = None
        for last_m in _EMPTY_TERM_TC_RE.finditer(text, tail_lo):
            pass
        if last_m is not None and ("<tool_call>" not in text[last_m.end():]):
            cut = -1
            for cand in _ASST_HDR_CANDS:
                p = text.rfind(cand, search_lo, last_m.start())
                if p >= search_lo and p > cut:
                    cut = p
            if cut < search_lo or (last_m.start() - cut) > 2048:
                cut = last_m.start()
            text = text[:cut].rstrip()
            if text and not text.endswith(("<|eot_id|>", "<|im_end|>")):
                text = text + "<|eot_id|>"
            tail_lo = max(search_lo, len(text) - 2048)
            tail = text[tail_lo:]
    if _SUBMIT_SENTINEL in tail:
        last_ec = None
        for last_ec in _ECHO_SUBMIT_RE.finditer(text, tail_lo):
            pass
        if last_ec is not None and ("<tool_call>" not in text[last_ec.end():]):
            cut = -1
            for cand in _ASST_HDR_CANDS:
                p = text.rfind(cand, search_lo, last_ec.start())
                if p >= search_lo and p > cut:
                    cut = p
            if cut < search_lo or (last_ec.start() - cut) > 2048:
                cut = last_ec.start()
            text = text[:cut].rstrip()
            if text and not text.endswith(("<|eot_id|>", "<|im_end|>")):
                text = text + "<|eot_id|>"
        else:
            text = _strip_terminal_submit_turn(text)
    return text


def normalize_extra_text(
    text: str,
    info: Optional[SubsetInfo],
    prof: Optional[TargetProfile],
    repo: str = "",
    repo_key: str = "",
    modal_sys_body: str = "",
) -> str:
    """Applies `OpenHandsNorm` / `OpenHandsBashNorm` + exact single-`\n` `<system>` macro swap + Bug #5 truncation."""
    if not text:
        return text
    sys_target = modal_sys_body or (prof.sys_prompt if prof is not None else "")

    # Swap `<system>` body -> exact target modal system prompt (`SystemBodyMacro` 1-token compression!)
    # Strip 1 leading `\n` from `sys_target` when `hdr` already consumed `\n`, avoiding `\n\n` mismatch.
    sys_swapped = False
    search_lo = 0
    if sys_target:
        hdr, sb, end = _find_sys_span(text)
        if sb >= 0 and end > sb:
            if hdr.endswith("\n"):
                repl = sys_target[1:] if sys_target.startswith("\n") else sys_target
            else:
                repl = sys_target if sys_target.startswith("\n") else ("\n" + sys_target)
            if text[sb:end] != repl:
                text = text[:sb] + repl + text[end:]
                sys_swapped = True
            search_lo = sb + len(repl)

    uses_ws_ver = True if prof is None else bool(prof.uses_workspace_ver)
    if info is None or info.family == "native_oh":
        if sys_swapped and uses_ws_ver and (repo or repo_key) and "/workspace/" in text:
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
        if "OBSERVATION:" in text:
            text = _OBS_PREFIX_RE.sub("<tool_response>", text)
        return _strip_empty_term_and_review_loop(text, search_lo=search_lo)

    bash_tgt = prof.bash_tool if prof is not None else "execute_bash"
    fin_tgt = prof.finish_tool if prof is not None else "finish"
    if info.src_bash_tool and info.src_bash_tool != bash_tgt and f'"{info.src_bash_tool}"' in text:
        text = re.sub(
            r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(info.src_bash_tool) + r'"(\s*,)',
            r'\1"' + bash_tgt + r'"\2',
            text,
        )
    if info.src_submit_tool and info.src_submit_tool != fin_tgt and info.src_submit_tool != info.src_bash_tool and f'"{info.src_submit_tool}"' in text:
        text = re.sub(
            r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(info.src_submit_tool) + r'"(\s*,)',
            r'\1"' + fin_tgt + r'"\2',
            text,
        )

    if info.has_testbed and uses_ws_ver and "/testbed" in text:
        ws = f"/workspace/{workspace_slug_from_meta(repo, repo_key)}"
        text = text.replace("/testbed", ws)

    tgt_resp_json = False if prof is None else bool(prof.tool_resp_is_json)
    if info.json_resp_rate >= 0.50 and not tgt_resp_json:
        text = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, text)
    elif info.obs_prefix_rate >= 0.25 or "OBSERVATION:" in text:
        text = _OBS_PREFIX_RE.sub("<tool_response>", text)
        text = _TOOL_RESP_RE.sub(_strip_obs_tool_response, text)

    return _strip_empty_term_and_review_loop(text, search_lo=search_lo)


def demote_empty_tool_args_inplace(cats_u8: np.ndarray, ids_no_eos: np.ndarray, ctok) -> int:
    """`ExtraANorm`: demotes short empty `{}` `<tool_args>` spans (`cat 6/7` -> `cat 5` `tc_shell`)."""
    is_arg = (cats_u8 == 6) | (cats_u8 == 7)
    if not np.any(is_arg):
        return 0
    # Fast transition finder on `is_arg` (`len == len(ids_no_eos) + 1` or `len(ids_no_eos)`)
    n_tok = len(ids_no_eos)
    m = is_arg[:n_tok]
    if not np.any(m):
        return 0
    padded = np.empty(n_tok + 2, dtype=bool)
    padded[0] = False
    padded[1 : n_tok + 1] = m
    padded[n_tok + 1] = False
    diff = padded[1:] != padded[:-1]
    edges = np.flatnonzero(diff)
    demoted = 0
    for k in range(0, len(edges), 2):
        s = int(edges[k])
        e = int(edges[k + 1])
        if e - s > 4:
            continue
        try:
            span_txt = ctok.decode(ids_no_eos[s:e].tolist()).strip()
        except Exception:
            continue
        if span_txt in ("{}", "{ }", ""):
            cats_u8[s:e] = 5
            demoted += 1
    return demoted


def build_repo_tier_sets(active_meta, train_excl_set: set):
    """Builds `(hold_repos, all_repos, res0_only_repos)` strictly from `/data/train` metadata."""
    hold_repos = set()
    all_repos = set()
    res1_repos = set()
    res0_repos = set()
    if active_meta is None:
        return hold_repos, all_repos, set()
    res_arr, repos, _ = active_meta
    n = len(repos)
    excl = train_excl_set or set()
    for i in range(n):
        rk = canon_repo_key(repos[i])
        if not rk:
            continue
        all_repos.add(rk)
        if i in excl:
            hold_repos.add(rk)
            continue
        r = int(res_arr[i]) if i < len(res_arr) else -1
        if r == 1:
            res1_repos.add(rk)
        elif r == 0:
            res0_repos.add(rk)
    res0_only_repos = (res0_repos - res1_repos) - hold_repos
    return hold_repos, all_repos, res0_only_repos


def _parse_extra_header_fast(raw_line: bytes, require_think: bool = True):
    """~1 us key-order-invariant JSON header parser checking head+tail metadata before full parse."""
    meta_scan = raw_line[:1024] + (raw_line[-1024:] if len(raw_line) > 1024 else b"")
    if b'"resolved"' in meta_scan and not _RESOLVED_1_RE.search(meta_scan):
        return None
    if require_think and (b"<think>" not in raw_line):
        return None
    p_txt = raw_line.find(b'"text":')
    if p_txt <= 0 or p_txt > 1536:
        p_txt = raw_line.find(b'"text" :')
        if p_txt <= 0 or p_txt > 1536:
            try:
                obj = json.loads(raw_line)
                return {k: v for k, v in obj.items() if k != "text"} if isinstance(obj, dict) else None
            except Exception:
                return None
    hdr_b = raw_line[:p_txt]
    trimmed = hdr_b.rstrip(b", \t\r\n")
    try:
        return json.loads(trimmed + b"}")
    except Exception:
        return None


def _pad_tail_2048_extra(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        ids[pos:T] = eos_id


class ExtraRolePool:
    """Per-rank zero-stall daemon pool feeding `Tier R0/R1` + `Tier R2` `ExtraRoleGate` (`cats 10..19`) windows."""

    def __init__(
        self,
        extra_dir: str,
        sources,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        hold_repos: set,
        all_repos: set,
        res0_only_repos: set,
        r01_frac: float = 0.70,
        q_cap: int = 24,
        max_windows_per_sess: int = 2,
        phase_offset: int = 0,
        target_profile: Optional[TargetProfile] = None,
        subset_schedule: Optional[Sequence[SubsetInfo]] = None,
    ):
        self.extra_dir = str(extra_dir or "")
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.phase_offset = int(phase_offset)
        self.ctok = ctok
        self.tagger = tagger
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.modal_sys_body = next(iter((getattr(ctok, "system_bodies", None) or {}).keys()), "")
        self.prof = target_profile or TargetProfile(sys_prompt=self.modal_sys_body)
        if self.modal_sys_body and not self.prof.sys_prompt:
            self.prof.sys_prompt = self.modal_sys_body
        self.mask_empty_args = bool(self.prof.finish_has_args)
        self.r01_frac = float(min(max(r01_frac, 0.0), 1.0))
        self.max_windows_per_sess = max(1, int(max_windows_per_sess))

        self._tier_lock = threading.Lock()
        self._hold_repos = frozenset(hold_repos or ())
        self._all_repos = frozenset(all_repos or ())
        self._res0_only_repos = frozenset(res0_only_repos or ())

        # Deduplicate open file handles while preserving interleaved schedule order
        self.source_infos: List[SubsetInfo] = []
        self.schedule_indices: List[int] = []
        seen_idx: Dict[str, int] = {}

        if subset_schedule:
            for s_info in subset_schedule:
                if not os.path.isfile(s_info.path):
                    continue
                if s_info.name not in seen_idx:
                    seen_idx[s_info.name] = len(self.source_infos)
                    self.source_infos.append(s_info)
                self.schedule_indices.append(seen_idx[s_info.name])
        elif self.extra_dir and os.path.isdir(self.extra_dir):
            cand_names = [str(x).strip() for x in (sources or []) if str(x).strip()]
            if not cand_names:
                cand_names = sorted(os.listdir(self.extra_dir))
            for s_clean in cand_names:
                sub_d = os.path.join(self.extra_dir, s_clean)
                if not os.path.isdir(sub_d):
                    continue
                found_p = ""
                for cand_fn in ("sessions.jsonl.gz", "train.jsonl.gz", "sessions.jsonl", "train.jsonl"):
                    cp = os.path.join(sub_d, cand_fn)
                    if os.path.isfile(cp):
                        found_p = cp
                        break
                if found_p:
                    if s_clean not in seen_idx:
                        info = _probe_one_subset(s_clean, found_p, self.prof, probe_res1=12, max_scan=96)
                        if info.family == "rejected":
                            continue
                        seen_idx[s_clean] = len(self.source_infos)
                        self.source_infos.append(info)
                    if s_clean in seen_idx:
                        self.schedule_indices.append(seen_idx[s_clean])

        self.enabled = len(self.source_infos) > 0
        self.q_r01 = queue.Queue(maxsize=max(4, int(q_cap)))
        self.q_r2 = queue.Queue(maxsize=max(4, int(q_cap)))
        self._stop_evt = threading.Event()
        self._thr = None

        self._rng_pack = np.random.default_rng((self.seed, self.rank, 909091))
        self._pending_slices = []

        self._stats_lock = threading.Lock()
        self._stats = {
            "enabled": self.enabled,
            "sources": [self.source_infos[i].name for i in self.schedule_indices],
            "families": {s.name: s.family for s in self.source_infos},
            "lines_scanned": 0,
            "dropped_holdout": 0,
            "think_tool_strided": 0,
            "empty_args_demoted": 0,
            "r0_sessions": 0,
            "r1_sessions": 0,
            "r2_sessions": 0,
            "r2_skipped_full": 0,
            "r2_lang_strided": 0,
            "windows_served": 0,
            "windows_r01": 0,
            "windows_r2": 0,
            "windows_fallback_core": 0,
            "src_sessions": {s.name: 0 for s in self.source_infos},
            "errors": 0,
        }

    def update_repo_tiers(self, hold_repos: set, all_repos: set, res0_only_repos: set):
        with self._tier_lock:
            self._hold_repos = frozenset(hold_repos or ())
            self._all_repos = frozenset(all_repos or ())
            self._res0_only_repos = frozenset(res0_only_repos or ())

    def start(self):
        if not self.enabled or self._thr is not None:
            return
        self._stop_evt.clear()
        self._thr = threading.Thread(target=self._reader_loop, daemon=True)
        self._thr.start()

    def stop(self):
        self._stop_evt.set()
        for q in (self.q_r01, self.q_r2):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def get_stats(self) -> dict:
        with self._stats_lock:
            d = dict(self._stats)
            d["src_sessions"] = dict(self._stats["src_sessions"])
            d["families"] = dict(self._stats["families"])
        d["q_r01_len"] = self.q_r01.qsize()
        d["q_r2_len"] = self.q_r2.qsize()
        return d

    def _encode_and_tag(self, enc, text: str, s_info: Optional[SubsetInfo], repo: str = "", repo_key: str = ""):
        if text:
            text = normalize_extra_text(
                text, s_info, self.prof, repo=repo, repo_key=repo_key, modal_sys_body=self.modal_sys_body
            )
        ids_body = enc(text) if text else None
        if ids_body is None or len(ids_body) < 8:
            return None
        has_bos = int(ids_body[0]) == self.bos_id
        has_eos = int(ids_body[-1]) == self.eos_id
        n_i = len(ids_body) + int(not has_bos) + int(not has_eos)
        if n_i < 16:
            return None
        arr = np.empty(n_i, dtype=np.uint16)
        p_w = 0
        if not has_bos:
            arr[0] = self.bos_id
            p_w = 1
        arr[p_w : p_w + len(ids_body)] = ids_body
        p_w += len(ids_body)
        if not has_eos:
            arr[p_w] = self.eos_id

        ids_no_eos = np.asarray(arr[: n_i - 1], dtype=np.int64)
        c_arr = self.tagger.tag_session_slice(ids_no_eos, 0, n_i)
        if self.mask_empty_args:
            n_dem = demote_empty_tool_args_inplace(c_arr, ids_no_eos, self.ctok)
            if n_dem > 0:
                with self._stats_lock:
                    self._stats["empty_args_demoted"] += int(n_dem)
        # Shift 0..9 -> 10..19 for zero-overhead ExtraRoleGate!
        c_extra = np.minimum(c_arr.astype(np.uint16) + 10, 19).astype(np.uint8)
        return arr, c_extra

    def _reader_loop(self):
        enc = worker_encoder(self.ctok)
        streams = []
        for s_info in self.source_infos:
            try:
                fsize = os.path.getsize(s_info.path)
            except OSError:
                fsize = 0
            if fsize >= 512 * 1024 * 1024 and s_info.is_lang_sorted:
                thin_stride = 4
            elif fsize >= 512 * 1024 * 1024:
                thin_stride = 2
            else:
                thin_stride = 1
            streams.append({
                "info": s_info,
                "name": s_info.name,
                "path": s_info.path,
                "fh": None,
                "line_idx": 0,
                "pass_idx": 0,
                "thin_stride": thin_stride,
                "lang_r2_ctr": 0,
                "think_spam_ctr": 0,
                "head_dom_lang": "",
            })

        def _open_stream(st, is_wrap: bool = False):
            if st["fh"] is not None:
                st["fh"].close()
            if is_wrap:
                st["pass_idx"] = int(st["pass_idx"]) + 1
            st["fh"] = _PyArrowLineReader(st["path"])
            st["line_idx"] = 0

        try:
            for st in streams:
                _open_stream(st)

            sched = self.schedule_indices or list(range(len(streams)))
            s_cursor = (self.rank + self.phase_offset) % len(sched)
            req_think = bool(self.prof.has_think)
            while not self._stop_evt.is_set():
                r01_full = self.q_r01.full()
                r2_full = self.q_r2.full()
                if r01_full and r2_full:
                    self._stop_evt.wait(0.025)
                    continue

                with self._tier_lock:
                    hold_repos = self._hold_repos
                    all_repos = self._all_repos
                    res0_only = self._res0_only_repos

                st = streams[sched[s_cursor]]
                s_cursor = (s_cursor + 1) % len(sched)
                s_info: SubsetInfo = st["info"]
                s_name = st["name"]

                accepted_here = False
                thin_s = int(st["thin_stride"])
                for _ in range(96 * thin_s):
                    if self._stop_evt.is_set():
                        break
                    raw_line = st["fh"].readline()
                    if not raw_line:
                        _open_stream(st, is_wrap=True)
                        raw_line = st["fh"].readline()
                        if not raw_line:
                            break
                    l_idx = st["line_idx"]
                    st["line_idx"] = l_idx + 1
                    if self.world > 1 and ((l_idx + self.phase_offset) % self.world) != self.rank:
                        continue
                    if thin_s > 1:
                        q_idx = (l_idx + self.phase_offset) // self.world
                        if (q_idx % thin_s) != (int(st["pass_idx"]) % thin_s):
                            continue

                    with self._stats_lock:
                        self._stats["lines_scanned"] += 1

                    hdr = _parse_extra_header_fast(raw_line, require_think=req_think)
                    if hdr is None:
                        continue

                    if s_info.has_think_tool_spam and (
                        raw_line.count(b'\\"name\\": \\"think\\"')
                        + raw_line.count(b'\\"name\\":\\"think\\"')
                        + raw_line.count(b'"name": "think"')
                        + raw_line.count(b'"name":"think"')
                    ) > 2:
                        st["think_spam_ctr"] += 1
                        if (st["think_spam_ctr"] % 4) != 1:
                            with self._stats_lock:
                                self._stats["think_tool_strided"] += 1
                            continue

                    raw_repo = str(hdr.get("repo") or "")
                    raw_rk = str(hdr.get("repo_key") or "")
                    rk = canon_repo_key(raw_rk or raw_repo)
                    if rk and rk in hold_repos:
                        with self._stats_lock:
                            self._stats["dropped_holdout"] += 1
                        continue

                    if rk and rk not in all_repos:
                        tier = 0
                    elif rk and rk in res0_only:
                        tier = 1
                    else:
                        tier = 2

                    if tier in (0, 1):
                        if self.q_r01.full():
                            continue
                    else:
                        if self.q_r2.full():
                            with self._stats_lock:
                                self._stats["r2_skipped_full"] += 1
                            continue
                        if s_info.is_lang_sorted:
                            lang = str(hdr.get("language") or "").strip().lower()
                            if lang and not st["head_dom_lang"]:
                                st["head_dom_lang"] = lang
                            if lang and lang == st["head_dom_lang"]:
                                st["lang_r2_ctr"] += 1
                                if (st["lang_r2_ctr"] % 3) != 1:
                                    with self._stats_lock:
                                        self._stats["r2_lang_strided"] += 1
                                    continue

                    try:
                        obj = json.loads(raw_line)
                        text = obj.get("text", "")
                        if not raw_repo:
                            raw_repo = str(obj.get("repo") or "")
                        if not raw_rk:
                            raw_rk = str(obj.get("repo_key") or "")
                    except Exception:
                        with self._stats_lock:
                            self._stats["errors"] += 1
                        continue
                    if not isinstance(text, str) or len(text) < 64:
                        continue

                    res = self._encode_and_tag(enc, text, s_info, repo=raw_repo, repo_key=raw_rk)
                    if res is None:
                        continue
                    arr_u16, cats_u8 = res
                    target_q = self.q_r01 if tier in (0, 1) else self.q_r2
                    try:
                        target_q.put_nowait((arr_u16, cats_u8, tier))
                        with self._stats_lock:
                            if tier == 0:
                                self._stats["r0_sessions"] += 1
                            elif tier == 1:
                                self._stats["r1_sessions"] += 1
                            else:
                                self._stats["r2_sessions"] += 1
                            self._stats["src_sessions"][s_name] = self._stats["src_sessions"].get(s_name, 0) + 1
                        accepted_here = True
                        break
                    except queue.Full:
                        break
                if not accepted_here:
                    time.sleep(0.001)
        except Exception:
            with self._stats_lock:
                self._stats["errors"] += 1
        finally:
            for st in streams:
                if st["fh"] is not None:
                    st["fh"].close()
                    st["fh"] = None

    def _pull_session_nowait(self):
        prefer_r01 = float(self._rng_pack.random()) < self.r01_frac
        order = (self.q_r01, self.q_r2) if prefer_r01 else (self.q_r2, self.q_r01)
        for q in order:
            try:
                return q.get_nowait()
            except queue.Empty:
                continue
        return None

    def _enqueue_session_slices(self, arr_u16: np.ndarray, cats_u8: np.ndarray, tier: int, T: int):
        n = len(arr_u16)
        if n <= T:
            self._pending_slices.append((arr_u16, cats_u8, 0, tier))
            return
        self._pending_slices.append((arr_u16[:T], cats_u8[:T], 0, tier))
        if self.max_windows_per_sess >= 2 and n >= T + 256:
            max_sf = n - T
            if max_sf <= 1:
                sf = 1
            else:
                if float(self._rng_pack.random()) < 0.5:
                    sf = max_sf
                else:
                    sf = int(self._rng_pack.integers(1, max_sf + 1))
            self._pending_slices.append((arr_u16[sf : sf + T], cats_u8[sf : sf + T], sf, tier))

    def pop_window_nowait(self, T: int, orphan_damp: bool = True, orphan_prefix: int = 4096):
        """Non-blocking pack of one `(ids_1d, cats_1d, elig_1d)` window (`cats` in `10..19`), or `None`."""
        if not self.enabled or self._stop_evt.is_set():
            return None

        ids = np.empty(T, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        has_r01 = False

        while pos < T:
            if not self._pending_slices:
                item = self._pull_session_nowait()
                if item is None:
                    break
                arr_u16, cats_u8, tier = item
                self._enqueue_session_slices(arr_u16, cats_u8, tier, T)
            seg_ids, seg_cats, sf, tier = self._pending_slices.pop(0)
            L = len(seg_ids)
            rem = T - pos
            if L > rem:
                take_ids = seg_ids[:rem]
                take_cats = seg_cats[:rem]
                if L - rem >= 512:
                    self._pending_slices.insert(0, (seg_ids[rem:], seg_cats[rem:], sf + rem, tier))
                L = rem
            else:
                take_ids = seg_ids
                take_cats = seg_cats

            ids[pos : pos + L] = take_ids
            if sf > 0 and orphan_damp and orphan_prefix > 0:
                c_copy = take_cats.copy()
                p_end = min(L, int(orphan_prefix))
                c_copy[:p_end] = np.where(c_copy[:p_end] == 17, 19, c_copy[:p_end])
                cats[pos : pos + L] = c_copy
            else:
                cats[pos : pos + L] = take_cats
            elig[pos : pos + L] = True
            if tier in (0, 1):
                has_r01 = True
            pos += L

        if pos < max(64, T // 4):
            if pos > 0:
                self._pending_slices.insert(
                    0,
                    (ids[:pos].astype(np.uint16), cats[:pos].copy(), 0, 0 if has_r01 else 2),
                )
            with self._stats_lock:
                self._stats["windows_fallback_core"] += 1
            return None

        _pad_tail_2048_extra(ids, pos, T, self.eos_id)
        with self._stats_lock:
            self._stats["windows_served"] += 1
            if has_r01:
                self._stats["windows_r01"] += 1
            else:
                self._stats["windows_r2"] += 1
        return ids, cats, elig
