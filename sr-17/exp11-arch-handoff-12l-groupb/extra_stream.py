"""Zero-hardcoding (`README.md §1.2`) per-rank streaming & transduction pipeline for `<data>/extra/`.

Design invariants:
- 100% runtime statistical profiling of `<primary_dir>` (uniformly sampled across the full corpus) and
  collective-safe parallel DDP discovery across `<extra_dir>/*/sessions.jsonl.gz` — ZERO hardcoded subset
  directory names, repo names, tool/field names, workspace path literals, language literals, or sentinels.
- Per-rank independent streaming + structural schema transduction + `CopyTikTok` + `ToolArgsTokenTagger`
  (`demote_empty_args=True, empty_arg_cat=20`) daemon threads (`0` cross-rank IPC during training,
  `0` `fork()`-after-CUDA hazards, `0` `/tmp` disk bloat).
- `RNPM` Repo-Novelty Priority + leak-free `canon_repo` AND 63-bit `prompt_hash` holdout isolation +
  cross-corpus primary `prompt_hash` duplicate thinning.
- Non-blocking `try_sample_bin(...)` preserving `StageLoader`'s exact bin contract across `8K -> 16K -> 32K`.
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import glob
import gzip
import io
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time

import numpy as np

try:
    import pyarrow as _pa
except Exception:
    _pa = None

import data_utils as DU


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>\n"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
_EOT = "<|eot_id|>"

_RE_REPO_B = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_RE_REPO_KEY_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_RES1_B = re.compile(rb'"resolved"\s*:\s*(?:1|true)\b')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')

_TOOL_CALL_STR_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TOOL_RESP_STR_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TRUNC_MARKER_RE = re.compile(r"(\[\.\.\.[^\n\]]{5,96}\.\.\.\])")
_RESP_PREFIX_RE = re.compile(r"^\n?([A-Z][A-Z0-9_ ]{2,24}:\n)")
_UPPER_SENTINEL_RE = re.compile(r"\b([A-Z][A-Z0-9_]{18,64})\b")
_INSTR_BLOCK_RE = re.compile(r"\n*<instructions>.*?</instructions>\n*", re.DOTALL)
_ABS_MOUNT_RE = re.compile(r"(?<![A-Za-z0-9_.-])/([A-Za-z0-9_-]{3,24})(?:/([A-Za-z0-9_.-]{2,120}))?")
_VER_SUFFIX_RE = re.compile(r"(__\d+(?:\.\d+)*)$")
_EMPTY_DICT_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)

# Standard POSIX FHS root directories (not task mount roots)
_POSIX_SYS_DIRS = frozenset({
    "bin", "boot", "dev", "etc", "home", "lib", "lib32", "lib64",
    "media", "mnt", "opt", "proc", "root", "run", "sbin", "srv",
    "sys", "tmp", "usr", "var",
})


def canon_repo(raw: str) -> str:
    """Canonicalize `org/repo`, `org__repo__<ver>`, `org_repo` -> normalized alphanumeric key."""
    if not raw:
        return ""
    s = raw.strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    parts = s.split("__")
    if len(parts) >= 3 and any(ch.isdigit() for ch in parts[-1]):
        s = "__".join(parts[:2])
    elif len(parts) == 2 and "/" in parts[0]:
        s = parts[0]
    s = s.replace("__", "/").replace("_", "/").replace("-", "")
    segs = [p for p in s.split("/") if p]
    if len(segs) >= 2:
        return "".join(ch for ch in (segs[0] + segs[1]) if ch.isalnum())
    return "".join(ch for ch in s if ch.isalnum())


def _to_canon_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    out = []
    for x in items:
        if not x:
            continue
        s = x.decode("utf-8", "ignore") if isinstance(x, (bytes, bytearray)) else str(x)
        cs = canon_repo(s)
        if cs:
            out.append(cs)
    return frozenset(out)


def _to_int_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    out = []
    for x in items:
        try:
            v = int(x)
            if v > 0:
                out.append(v)
        except Exception:
            continue
    return frozenset(out)


def _build_mount_slug(repo: str, repo_key: str, ver_suffix: str) -> str:
    """Build `<org>__<repo><ver_suffix>` from session metadata without hardcoded version literals."""
    r = (repo or "").strip().strip("/")
    if "/" in r:
        org, name = r.split("/", 1)
        name = name.split("/")[0]
        if org and name:
            return f"{org}__{name}{ver_suffix}"
    rk = (repo_key or "").strip()
    if "__" in rk:
        ps = [p for p in rk.split("__") if p]
        if len(ps) >= 3:
            return "__".join(ps[:3])
        if len(ps) == 2:
            return f"{ps[0]}__{ps[1]}{ver_suffix}"
    if "_" in rk:
        org, name = rk.split("_", 1)
        if org and name:
            return f"{org}__{name}{ver_suffix}"
    base = (r or rk or "repo").replace("/", "__")
    return f"{base}{ver_suffix}"


def _parse_res_bytes(tok: bytes) -> int:
    if tok in (b"1", b"true"):
        return 1
    if tok in (b"0", b"false"):
        return 0
    return -1


def parse_resolved(raw_val) -> int:
    if raw_val is None:
        return -1
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def _open_gz_line_stream(path: str):
    """Open gzipped JSONL via `pyarrow.input_stream` (~180 MB/s C++ GIL-free), `zcat`, or `gzip`."""
    if _pa is not None:
        try:
            raw = _pa.input_stream(path, compression="gzip", buffer_size=512 * 1024)
            buf = io.BufferedReader(raw, buffer_size=512 * 1024)
            return raw, buf
        except Exception:
            pass
    zcat_bin = shutil.which("zcat")
    if zcat_bin:
        proc = subprocess.Popen(
            [zcat_bin, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        return proc, proc.stdout
    return None, gzip.open(path, "rb")


def _close_stream(proc, fh):
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    if proc is not None:
        if hasattr(proc, "terminate"):
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=0.5)
                except Exception:
                    pass
        elif hasattr(proc, "close"):
            try:
                proc.close()
            except Exception:
                pass


def _iter_gz_lines_bounded(path: str, max_lines: int):
    proc, fh = None, None
    try:
        proc, fh = _open_gz_line_stream(path)
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            yield ln
    finally:
        _close_stream(proc, fh)


def _update_cmd_4grams(cmd: str, counts: Counter, limit: int = 256) -> None:
    s = " ".join(cmd.strip().split())[:limit]
    if len(s) < 4:
        return
    for i in range(len(s) - 3):
        counts[s[i : i + 4]] += 1


def _kl_4gram(target_probs: dict, src_counts: Counter, top_k: int = 512) -> float:
    tot = sum(src_counts.values())
    if tot < 64 or not target_probs:
        return 9.99
    q = {k: v / tot for k, v in src_counts.most_common(top_k)}
    vocab = set(target_probs.keys()) | set(q.keys())
    eps = 1e-6
    kl_pq = 0.0
    kl_qp = 0.0
    for g in vocab:
        p_i = float(target_probs.get(g, eps))
        q_i = float(q.get(g, eps))
        kl_pq += p_i * math.log(p_i / q_i)
        kl_qp += q_i * math.log(q_i / p_i)
    return 0.5 * (kl_pq + kl_qp)


@dataclass
class TargetProfile:
    sys_prompt: str
    tool_names: set
    shell_tool: str
    editor_tool: str
    term_tool: str
    term_has_args: bool
    mount_root: str
    mount_uses_dunder: bool
    mount_ver_suffix: str
    has_think: bool
    tool_resp_is_json: bool
    truncation_marker: str
    resp_prefixes: set
    upper_sentinels: set
    cmd_4g_probs: dict


@dataclass
class SubsetInfo:
    name: str
    path: str
    family: str  # "native_schema" | "shell_json_twin" | "prefixed_twin" | "rejected"
    src_shell_tool: str
    src_term_tool: str
    src_mount_root: str
    src_resp_prefix: str
    src_term_sentinel: str
    has_empty_term_args: bool
    json_resp_rate: float
    trunc_json_resp_rate: float
    resp_prefix_rate: float
    think_rate: float
    cmd_4g_kl: float
    res1_rate: float
    weight: float
    reason: str


def _scan_mount_roots_in_str(s: str, root_counts: Counter, dunder_counts: Counter, ver_counts: Counter) -> None:
    for m in _ABS_MOUNT_RE.finditer(s):
        rdir = m.group(1)
        if not rdir or rdir.lower() in _POSIX_SYS_DIRS:
            continue
        root_path = "/" + rdir
        root_counts[root_path] += 1
        sub = m.group(2) or ""
        if "__" in sub:
            dunder_counts[root_path] += 1
            mv = _VER_SUFFIX_RE.search(sub)
            if mv:
                ver_counts[mv.group(1)] += 1


def _is_json_output_dict(body_stripped: str):
    """Return `(is_json_dict, is_multi_part)` for `<tool_response>` bodies without field-name literals."""
    if not body_stripped.startswith("{"):
        return False, False
    try:
        obj = json.loads(body_stripped)
    except Exception:
        return False, False
    if not isinstance(obj, dict) or len(obj) == 0 or len(obj) > 8:
        return False, False
    str_keys = [k for k, v in obj.items() if isinstance(v, str)]
    if len(str_keys) == 1:
        return True, False
    if len(str_keys) == 2 and len(os.path.commonprefix(str_keys)) >= 3:
        return True, True
    return False, False


def profile_texts_structural(texts: list) -> TargetProfile:
    """Infer target harness conventions purely structurally from primary `/data/train` trajectories."""
    sys_counts = Counter()
    tool_counts = Counter()
    final_tool_counts = Counter()
    final_tool_nonempty = Counter()
    single_str_tool_counts = Counter()
    multi_path_tool_counts = Counter()
    tool_key_totals = Counter()
    mount_roots = Counter()
    mount_dunder = Counter()
    mount_vers = Counter()
    think_hits = 0
    resp_json_hits = 0
    resp_total = 0
    trunc_counts = Counter()
    resp_prefix_counts = Counter()
    upper_sentinels = Counter()
    shell_strs_by_tool = {}
    n_seen = 0

    for text in texts:
        if not isinstance(text, str) or len(text) < 32:
            continue
        n_seen += 1
        s_idx = text.find(_SYS_HDR)
        if s_idx >= 0:
            b_start = s_idx + len(_SYS_HDR)
            b_end = text.find(_EOT, b_start, b_start + 32768)
            if b_end > b_start:
                sys_counts[text[b_start:b_end]] += 1
        if "<think>" in text:
            think_hits += 1
        for mt in _TRUNC_MARKER_RE.finditer(text):
            trunc_counts[mt.group(1)] += 1

        parsed_calls = []
        for m in _TOOL_CALL_STR_RE.finditer(text):
            try:
                tc = json.loads(m.group(1))
            except Exception:
                continue
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name") or "")
            targs = tc.get("arguments")
            if not tname or not isinstance(targs, dict):
                continue
            parsed_calls.append((tname, targs, m.group(1)))
            tool_counts[tname] += 1
            tool_key_totals[tname] += len(targs)
            str_vals = [v for v in targs.values() if isinstance(v, str)]
            for sv in str_vals:
                _scan_mount_roots_in_str(sv, mount_roots, mount_dunder, mount_vers)
            if len(targs) == 1 and len(str_vals) == 1:
                single_str_tool_counts[tname] += 1
                shell_strs_by_tool.setdefault(tname, []).append(str_vals[0])
            elif len(targs) >= 2 and any("/" in sv for sv in str_vals):
                multi_path_tool_counts[tname] += 1

        if parsed_calls:
            last_tname, last_targs, last_raw = parsed_calls[-1]
            final_tool_counts[last_tname] += 1
            if len(last_targs) > 0:
                final_tool_nonempty[last_tname] += 1
            for us in _UPPER_SENTINEL_RE.findall(last_raw):
                upper_sentinels[us] += 1

        for m in _TOOL_RESP_STR_RE.finditer(text):
            body = m.group(1)
            if not body or not body.strip():
                continue
            resp_total += 1
            mp = _RESP_PREFIX_RE.match(body)
            if mp:
                resp_prefix_counts[mp.group(1)] += 1
            is_j, _ = _is_json_output_dict(body.lstrip())
            if is_j:
                resp_json_hits += 1

    # Structural role assignment (zero tool-name literals)
    term_tool = ""
    best_term_cnt = 0
    for tname, fcnt in final_tool_counts.items():
        tot_t = max(1, tool_counts[tname])
        avg_k = tool_key_totals[tname] / float(tot_t)
        if fcnt >= 2 and (fcnt / float(tot_t)) >= 0.45 and avg_k <= 2.2 and fcnt > best_term_cnt:
            best_term_cnt = fcnt
            term_tool = tname

    shell_tool = ""
    best_shell_cnt = 0
    for tname, scnt in single_str_tool_counts.items():
        if tname == term_tool:
            continue
        tot_t = max(1, tool_counts[tname])
        if (scnt / float(tot_t)) >= 0.65 and scnt > best_shell_cnt:
            best_shell_cnt = scnt
            shell_tool = tname

    editor_tool = ""
    best_edit_cnt = 0
    for tname, ecnt in multi_path_tool_counts.items():
        if tname in (term_tool, shell_tool):
            continue
        tot_t = max(1, tool_counts[tname])
        if (ecnt / float(tot_t)) >= 0.25 and ecnt > best_edit_cnt:
            best_edit_cnt = ecnt
            editor_tool = tname

    cmd_4g = Counter()
    if shell_tool and shell_tool in shell_strs_by_tool:
        for s_cmd in shell_strs_by_tool[shell_tool]:
            _update_cmd_4grams(s_cmd, cmd_4g)
    tot_4g = max(1, sum(cmd_4g.values()))

    mount_root = ""
    uses_dunder = False
    ver_suffix = ""
    if mount_roots:
        top_root, top_rcnt = mount_roots.most_common(1)[0]
        if top_rcnt >= max(2, n_seen // 6):
            mount_root = top_root
            uses_dunder = mount_dunder[top_root] >= max(1, top_rcnt // 3)
            if uses_dunder and mount_vers:
                ver_suffix = mount_vers.most_common(1)[0][0]

    term_tot = max(1, final_tool_counts[term_tool]) if term_tool else 0
    term_has_args = (final_tool_nonempty[term_tool] >= max(1, int(0.5 * term_tot))) if term_tool else False

    resp_prefixes = {
        pfx for pfx, cnt in resp_prefix_counts.items()
        if cnt >= max(2, resp_total // 10)
    }
    prim_sentinels = {
        us for us, cnt in upper_sentinels.items()
        if cnt >= max(2, n_seen // 10)
    }

    return TargetProfile(
        sys_prompt=sys_counts.most_common(1)[0][0] if sys_counts else "",
        tool_names=set(tool_counts.keys()),
        shell_tool=shell_tool,
        editor_tool=editor_tool,
        term_tool=term_tool,
        term_has_args=bool(term_has_args),
        mount_root=mount_root,
        mount_uses_dunder=bool(uses_dunder),
        mount_ver_suffix=ver_suffix,
        has_think=(think_hits >= max(1, n_seen // 2)) if n_seen > 0 else True,
        tool_resp_is_json=(resp_json_hits >= max(1, resp_total // 2)) if resp_total > 0 else False,
        truncation_marker=trunc_counts.most_common(1)[0][0] if trunc_counts else "",
        resp_prefixes=resp_prefixes,
        upper_sentinels=prim_sentinels,
        cmd_4g_probs={k: v / tot_4g for k, v in cmd_4g.most_common(512)},
    )


def _profile_to_dict(prof: TargetProfile, require_res1: bool = True, modal_lang: str = "") -> dict:
    d = asdict(prof)
    d["tool_names"] = sorted(prof.tool_names)
    d["resp_prefixes"] = sorted(prof.resp_prefixes)
    d["upper_sentinels"] = sorted(prof.upper_sentinels)
    d["require_res1"] = bool(require_res1)
    d["modal_lang"] = str(modal_lang or "").strip().lower()
    return d


def _profile_from_dict(d: dict) -> TargetProfile:
    return TargetProfile(
        sys_prompt=str(d.get("sys_prompt") or ""),
        tool_names=set(d.get("tool_names") or ()),
        shell_tool=str(d.get("shell_tool") or ""),
        editor_tool=str(d.get("editor_tool") or ""),
        term_tool=str(d.get("term_tool") or ""),
        term_has_args=bool(d.get("term_has_args", False)),
        mount_root=str(d.get("mount_root") or ""),
        mount_uses_dunder=bool(d.get("mount_uses_dunder", False)),
        mount_ver_suffix=str(d.get("mount_ver_suffix") or ""),
        has_think=bool(d.get("has_think", True)),
        tool_resp_is_json=bool(d.get("tool_resp_is_json", False)),
        truncation_marker=str(d.get("truncation_marker") or ""),
        resp_prefixes=set(d.get("resp_prefixes") or ()),
        upper_sentinels=set(d.get("upper_sentinels") or ()),
        cmd_4g_probs=dict(d.get("cmd_4g_probs") or {}),
    )


def _subset_info_from_dict(d: dict) -> SubsetInfo:
    return SubsetInfo(
        name=str(d["name"]),
        path=str(d["path"]),
        family=str(d["family"]),
        src_shell_tool=str(d.get("src_shell_tool") or ""),
        src_term_tool=str(d.get("src_term_tool") or ""),
        src_mount_root=str(d.get("src_mount_root") or ""),
        src_resp_prefix=str(d.get("src_resp_prefix") or ""),
        src_term_sentinel=str(d.get("src_term_sentinel") or ""),
        has_empty_term_args=bool(d.get("has_empty_term_args", False)),
        json_resp_rate=float(d.get("json_resp_rate", 0.0)),
        trunc_json_resp_rate=float(d.get("trunc_json_resp_rate", 0.0)),
        resp_prefix_rate=float(d.get("resp_prefix_rate", 0.0)),
        think_rate=float(d.get("think_rate", 1.0)),
        cmd_4g_kl=float(d.get("cmd_4g_kl", 0.0)),
        res1_rate=float(d.get("res1_rate", 1.0)),
        weight=float(d.get("weight", 1.0)),
        reason=str(d.get("reason") or ""),
    )


def _probe_one_subset(args_tuple) -> SubsetInfo:
    """Zero-hardcoding structural subset analyzer (`<extra_dir>/<name>/sessions.jsonl.gz`)."""
    name, path, prof, probe_res1, max_scan = args_tuple
    n_scanned = 0
    n_res1 = 0
    n_think = 0
    n_resp = 0
    n_resp_json = 0
    n_resp_trunc_json = 0
    resp_prefix_counts = Counter()
    mount_roots = Counter()
    mount_dunder = Counter()
    mount_vers = Counter()
    tool_counts = Counter()
    single_str_counts = Counter()
    multi_path_counts = Counter()
    final_tool_counts = Counter()
    final_tool_empty = Counter()
    tool_key_totals = Counter()
    final_sentinels = Counter()
    shell_strs_by_tool = {}

    try:
        for raw in _iter_gz_lines_bounded(path, max_scan * 4):
            n_scanned += 1
            if n_scanned > max_scan and n_res1 >= 4:
                break
            hdr_probe = raw if len(raw) <= 1024 else (raw[:512] + raw[-512:])
            if not _RE_RES1_B.search(hdr_probe):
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
            if "<think>" in text:
                n_think += 1

            parsed_calls = []
            for m in _TOOL_CALL_STR_RE.finditer(text):
                try:
                    tc = json.loads(m.group(1))
                except Exception:
                    continue
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name") or "")
                targs = tc.get("arguments")
                if not tname or not isinstance(targs, dict):
                    continue
                parsed_calls.append((tname, targs, m.group(1)))
                tool_counts[tname] += 1
                tool_key_totals[tname] += len(targs)
                str_vals = [v for v in targs.values() if isinstance(v, str)]
                for sv in str_vals:
                    _scan_mount_roots_in_str(sv, mount_roots, mount_dunder, mount_vers)
                if len(targs) == 1 and len(str_vals) == 1:
                    single_str_counts[tname] += 1
                    shell_strs_by_tool.setdefault(tname, []).append(str_vals[0])
                elif len(targs) >= 2 and any("/" in sv for sv in str_vals):
                    multi_path_counts[tname] += 1

            if parsed_calls:
                lt_name, lt_args, lt_raw = parsed_calls[-1]
                final_tool_counts[lt_name] += 1
                if len(lt_args) == 0:
                    final_tool_empty[lt_name] += 1
                seen_us = set(_UPPER_SENTINEL_RE.findall(lt_raw))
                for us in seen_us:
                    if us not in prof.upper_sentinels:
                        final_sentinels[us] += 1

            for m in _TOOL_RESP_STR_RE.finditer(text):
                body = m.group(1)
                if not body or not body.strip():
                    continue
                n_resp += 1
                mp = _RESP_PREFIX_RE.match(body)
                if mp and mp.group(1) not in prof.resp_prefixes:
                    resp_prefix_counts[mp.group(1)] += 1
                is_j, is_multi = _is_json_output_dict(body.lstrip())
                if is_j:
                    n_resp_json += 1
                    if is_multi:
                        n_resp_trunc_json += 1

            if prof.has_think and n_res1 >= 6 and n_think == 0:
                return SubsetInfo(
                    name, path, "rejected", "", "", "", "", "", False,
                    0.0, 0.0, 0.0, 0.0, 9.99, n_res1 / max(1, n_scanned), 0.0, "low_think(0.00)",
                )
            if n_res1 >= probe_res1:
                break
    except Exception as exc:
        return SubsetInfo(
            name, path, "rejected", "", "", "", "", "", False,
            0.0, 0.0, 0.0, 0.0, 9.99, 0.0, 0.0, f"err:{exc}",
        )

    if n_res1 < 4:
        return SubsetInfo(
            name, path, "rejected", "", "", "", "", "", False,
            0.0, 0.0, 0.0, 0.0, 9.99, n_res1 / max(1, n_scanned), 0.0, f"no_res1({n_res1}/{n_scanned})",
        )

    think_rate = n_think / float(n_res1)
    if prof.has_think and think_rate < 0.50:
        return SubsetInfo(
            name, path, "rejected", "", "", "", "", "", False,
            0.0, 0.0, 0.0, think_rate, 9.99, n_res1 / max(1, n_scanned), 0.0, f"low_think({think_rate:.2f})",
        )

    # Structural role identification on subset
    src_term = ""
    best_term_c = 0
    for tname, fcnt in final_tool_counts.items():
        tot_t = max(1, tool_counts[tname])
        avg_k = tool_key_totals[tname] / float(tot_t)
        if (fcnt / float(tot_t)) >= 0.45 and avg_k <= 2.2 and fcnt > best_term_c:
            best_term_c = fcnt
            src_term = tname

    src_shell = ""
    best_sh_c = 0
    for tname, scnt in single_str_counts.items():
        if tname == src_term:
            continue
        tot_t = max(1, tool_counts[tname])
        if (scnt / float(tot_t)) >= 0.65 and scnt > best_sh_c:
            best_sh_c = scnt
            src_shell = tname

    src_editor_cnt = 0
    for tname, ecnt in multi_path_counts.items():
        if tname not in (src_term, src_shell):
            # Require editor schema compatibility with target `prof.editor_tool` when both exist
            if (not prof.tool_names) or (tname in prof.tool_names):
                src_editor_cnt += ecnt

    cmd_4g = Counter()
    if src_shell and src_shell in shell_strs_by_tool:
        for s_cmd in shell_strs_by_tool[src_shell]:
            _update_cmd_4grams(s_cmd, cmd_4g)
    cmd_kl = _kl_4gram(prof.cmd_4g_probs, cmd_4g) if cmd_4g else 9.99

    tot_calls = max(1, sum(tool_counts.values()))
    shell_share = (tool_counts[src_shell] / float(tot_calls)) if src_shell else 0.0
    term_share = (tool_counts[src_term] / float(tot_calls)) if src_term else 0.0
    editor_share = src_editor_cnt / float(tot_calls)
    native_match = (
        sum(v for k, v in tool_counts.items() if k in prof.tool_names) / float(tot_calls)
        if prof.tool_names
        else 1.0
    )
    compat_share = shell_share + editor_share + term_share

    json_resp_rate = n_resp_json / float(max(1, n_resp))
    trunc_json_rate = n_resp_trunc_json / float(max(1, n_resp))

    src_resp_prefix = ""
    resp_prefix_rate = 0.0
    if resp_prefix_counts:
        top_pfx, top_pcnt = resp_prefix_counts.most_common(1)[0]
        resp_prefix_rate = top_pcnt / float(max(1, n_resp))
        if resp_prefix_rate >= 0.30:
            src_resp_prefix = top_pfx

    src_mount_root = ""
    if mount_roots:
        top_mr, top_mcnt = mount_roots.most_common(1)[0]
        if top_mcnt >= max(2, n_res1 // 3):
            src_mount_root = top_mr

    src_term_sentinel = ""
    if final_sentinels:
        top_us, top_ucnt = final_sentinels.most_common(1)[0]
        if top_ucnt >= max(2, int(0.30 * n_res1)):
            src_term_sentinel = top_us

    has_empty_term = False
    if src_term and final_tool_counts[src_term] > 0:
        has_empty_term = (final_tool_empty[src_term] / float(final_tool_counts[src_term])) >= 0.30

    res1_rate = n_res1 / float(max(1, n_scanned))
    family = "rejected"
    if native_match >= 0.80 and json_resp_rate < 0.50 and resp_prefix_rate < 0.30:
        family = "native_schema"
        reason = "native_empty_term" if has_empty_term else "native_schema"
    elif shell_share >= 0.85 and json_resp_rate >= 0.50:
        family = "shell_json_twin"
        reason = f"shell_json(kl={cmd_kl:.2f},trunc={trunc_json_rate:.2f})"
    elif compat_share >= 0.85 and json_resp_rate < 0.50 and resp_prefix_rate >= 0.30:
        family = "prefixed_twin"
        reason = f"prefixed_twin(kl={cmd_kl:.2f})"
    else:
        reason = f"schema_mismatch(nat={native_match:.2f},compat={compat_share:.2f},kl={cmd_kl:.2f})"

    weight = 0.0
    if family != "rejected":
        weight = float(math.exp(-0.45 * min(cmd_kl, 4.0)))
        if family == "native_schema":
            weight *= 1.15
        elif family == "shell_json_twin":
            weight *= 1.08
        else:
            weight *= 0.92

    return SubsetInfo(
        name=name,
        path=path,
        family=family,
        src_shell_tool=src_shell,
        src_term_tool=src_term,
        src_mount_root=src_mount_root,
        src_resp_prefix=src_resp_prefix,
        src_term_sentinel=src_term_sentinel,
        has_empty_term_args=bool(has_empty_term),
        json_resp_rate=float(json_resp_rate),
        trunc_json_resp_rate=float(trunc_json_rate),
        resp_prefix_rate=float(resp_prefix_rate),
        think_rate=float(think_rate),
        cmd_4g_kl=float(cmd_kl),
        res1_rate=float(res1_rate),
        weight=weight,
        reason=reason,
    )


def _check_lang_sorted(path: str, max_lines: int = 32) -> bool:
    """Detect language-sorted shards at runtime so modal pacing reaches tail non-modal languages."""
    langs = []
    for ln in _iter_gz_lines_bounded(path, max_lines):
        ml = _RE_LANG_B.search(ln if len(ln) <= 1024 else (ln[:512] + ln[-512:]))
        if ml:
            lg = ml.group(1).decode("ascii", "ignore").strip().lower()
            if lg:
                langs.append(lg)
    if len(langs) < 4:
        return False
    adj_same = sum(1 for a, b in zip(langs, langs[1:]) if a == b) / float(len(langs) - 1)
    return adj_same >= 0.65


def discover_extra_subsets(
    primary_dir: str,
    extra_dir: str,
    primary_lines: int = 96,
    subset_lines: int = 32,
    prim_sample_texts: list = None,
    prim_has_res1: bool = None,
    prim_modal_lang: str = "",
    rank: int = 0,
    world: int = 1,
    dist_mod=None,
    families: str = "all",
) -> dict:
    """Zero-hardcoding runtime target profiling + collective-safe parallel DDP discovery across `<extra_dir>/*`."""
    info = {
        "profile": {},
        "a_subsets": [],
        "b_subsets": [],
        "repo_cap_subsets": [],
        "lang_sorted": [],
        "subset_meta": {},
    }
    if not extra_dir or not os.path.isdir(extra_dir) or families == "none":
        return info

    # 1. Profile primary corpus uniformly from `prim_sample_texts` (or fallback to `sessions.jsonl.gz` if needed)
    prof_dict = None
    if rank == 0:
        try:
            txts = list(prim_sample_texts) if prim_sample_texts else []
            if not txts and primary_dir:
                sess_p = os.path.join(primary_dir, "sessions.jsonl.gz")
                if os.path.isfile(sess_p):
                    for raw in _iter_gz_lines_bounded(sess_p, max(64, int(primary_lines) * 2)):
                        try:
                            rec = json.loads(raw)
                        except Exception:
                            continue
                        if rec.get("resolved") not in (1, True, None):
                            continue
                        t_s = rec.get("text")
                        if isinstance(t_s, str) and len(t_s) >= 32:
                            txts.append(t_s)
                            if len(txts) >= int(primary_lines):
                                break
            prof = profile_texts_structural(txts)
            req_res1 = True if prim_has_res1 is None else bool(prim_has_res1)
            prof_dict = _profile_to_dict(prof, require_res1=req_res1, modal_lang=prim_modal_lang)
        except Exception:
            prof_dict = _profile_to_dict(profile_texts_structural([]), require_res1=True, modal_lang=prim_modal_lang)

    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and world > 1:
        box = [prof_dict]
        dist_mod.broadcast_object_list(box, src=0)
        prof_dict = box[0]

    prof = _profile_from_dict(prof_dict)
    info["profile"] = prof_dict

    # 2. Collective-safe parallel discovery across all `<extra_dir>/*/sessions.jsonl.gz`
    paths = sorted(glob.glob(os.path.join(extra_dir, "*", "sessions.jsonl.gz")))
    if not paths:
        return info
    w = max(1, int(world))
    probe_r1 = max(8, int(subset_lines) // 2)
    max_sc = max(80, int(subset_lines) * 4)
    my_tasks = [
        (os.path.basename(os.path.dirname(p)), p, prof, probe_r1, max_sc)
        for i, p in enumerate(paths)
        if (i % w) == int(rank)
    ]
    try:
        if w == 1 and len(my_tasks) > 1:
            with ThreadPoolExecutor(max_workers=min(8, len(my_tasks))) as ex:
                local_infos = list(ex.map(_probe_one_subset, my_tasks))
        else:
            local_infos = [_probe_one_subset(t) for t in my_tasks]
    except Exception:
        local_infos = []

    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and w > 1:
        gathered = [None for _ in range(w)]
        dist_mod.all_gather_object(gathered, local_infos)
        all_infos = [x for sub in gathered for x in (sub or [])]
    else:
        all_infos = local_infos

    allowed = {
        "native": {"native_schema"},
        "native+bash": {"native_schema", "shell_json_twin"},
        "bash_only": {"shell_json_twin"},
        "all": {"native_schema", "shell_json_twin", "prefixed_twin"},
    }.get(families, {"native_schema", "shell_json_twin", "prefixed_twin"})

    kept = [s for s in all_infos if s.family in allowed and s.weight > 0.0]
    kept.sort(key=lambda s: (-s.weight, s.cmd_4g_kl, s.name))
    if not kept:
        return info

    a_list = []
    b_list = []
    repo_cap = []
    subset_meta = {}
    for s in kept:
        subset_meta[s.name] = asdict(s)
        if s.family == "native_schema":
            a_list.append(s.name)
            if s.res1_rate >= 0.95 and s.has_empty_term_args:
                repo_cap.append(s.name)
        else:
            b_list.append(s.name)

    if not a_list and len(b_list) >= 2:
        a_list = b_list[:1]
        b_list = b_list[1:]

    ls_subs = []
    if rank == 0:
        try:
            with ThreadPoolExecutor(max_workers=min(8, max(1, len(kept)))) as ex:
                ls_flags = list(ex.map(lambda s: (s.name, _check_lang_sorted(s.path, 32)), kept))
            ls_subs = [nm for nm, is_ls in ls_flags if is_ls]
        except Exception:
            ls_subs = []
    if dist_mod is not None and dist_mod.is_available() and dist_mod.is_initialized() and w > 1:
        box_ls = [ls_subs]
        dist_mod.broadcast_object_list(box_ls, src=0)
        ls_subs = box_ls[0]

    info["a_subsets"] = a_list
    info["b_subsets"] = b_list
    info["repo_cap_subsets"] = repo_cap
    info["lang_sorted"] = ls_subs
    info["subset_meta"] = subset_meta
    return info


def _make_json_tool_response_unwrapper(trunc_marker: str):
    """Unwrap both single-string JSON responses and head+tail truncated JSON responses structurally."""
    def _unwrap(match: re.Match) -> str:
        body = match.group(1)
        s = body.lstrip()
        if not s.startswith("{"):
            return match.group(0)
        try:
            obj = json.loads(s)
        except Exception:
            return match.group(0)
        if not isinstance(obj, dict) or len(obj) == 0 or len(obj) > 8:
            return match.group(0)
        str_items = [(k, v) for k, v in obj.items() if isinstance(v, str)]
        if len(str_items) == 1:
            return f"<tool_response>{str_items[0][1]}</tool_response>"
        if len(str_items) == 2 and len(os.path.commonprefix([str_items[0][0], str_items[1][0]])) >= 3:
            h_s, t_s = str_items[0][1], str_items[1][1]
            if h_s and t_s:
                mid = trunc_marker if trunc_marker else "..."
                sep_l = "" if h_s.endswith("\n") else "\n"
                sep_r = "" if t_s.startswith("\n") else "\n"
                return f"<tool_response>{h_s}{sep_l}{mid}{sep_r}{t_s}</tool_response>"
            return f"<tool_response>{h_s or t_s}</tool_response>"
        return match.group(0)
    return _unwrap


def _make_prefix_stripper(prefix: str):
    nl_prefix = "\n" + prefix
    p_len = len(prefix)
    nlp_len = len(nl_prefix)

    def _strip(match: re.Match) -> str:
        body = match.group(1)
        if body.startswith(prefix):
            return f"<tool_response>{body[p_len:]}</tool_response>"
        if body.startswith(nl_prefix):
            return f"<tool_response>{body[nlp_len:]}</tool_response>"
        return match.group(0)
    return _strip


def _strip_terminal_sentinel_turn(text: str, sentinel: str) -> str:
    first_asst = text.find(_ASST_HDR)
    if first_asst < 0:
        return text
    idx = text.rfind(sentinel)
    if idx < first_asst:
        return text
    if "<tool_call>" in text[idx:]:
        return text
    asst_start = text.rfind(_ASST_HDR, first_asst, idx)
    if asst_start <= first_asst:
        return text
    return text[:asst_start]


def _strip_user_sentinel_instructions(text: str, sentinel: str) -> str:
    u = text.find(_USER_HDR)
    if u < 0:
        return text
    u_end = text.find(_EOT, u)
    if u_end <= u:
        return text
    u_body = text[u:u_end]
    if "<instructions>" not in u_body or sentinel not in u_body:
        return text

    def _drop_if_sentinel(m: re.Match) -> str:
        return "\n" if sentinel in m.group(0) else m.group(0)

    cleaned = _INSTR_BLOCK_RE.sub(_drop_if_sentinel, u_body)
    return text[:u] + cleaned + text[u_end:]


def _strip_tail_empty_terminal_turn(text: str, allowed_term_names: frozenset) -> str:
    """Truncate ONLY trailing empty-`{}` terminal assistant turn(s) when no `<tool_call>` follows."""
    first_asst = text.find(_ASST_HDR)
    if first_asst < 0:
        return text
    while True:
        last_m = None
        for m in _EMPTY_DICT_CALL_RE.finditer(text, first_asst):
            if (not allowed_term_names) or (m.group(1) in allowed_term_names):
                last_m = m
        if last_m is None or "<tool_call>" in text[last_m.end():]:
            break
        asst_start = text.rfind(_ASST_HDR, first_asst, last_m.start())
        if asst_start <= first_asst:
            break
        text = text[:asst_start]
    return text


def normalize_extra_session(
    text: str,
    repo: str,
    repo_key: str,
    info: SubsetInfo,
    prof: TargetProfile,
) -> str:
    """Runtime-parameterized structural transduction of an `<extra>` trajectory into `prof`'s target format."""
    if not text:
        return text

    # 1. Align system prompt -> `prof.sys_prompt` (100% `SystemBodyMacro` 1-token hit)
    sys_swapped = False
    if prof.sys_prompt:
        s = text.find(_SYS_HDR)
        if s >= 0:
            body_s = s + len(_SYS_HDR)
            body_e = text.find(_EOT, body_s, body_s + 32768)
            if body_e > body_s and text[body_s:body_e] != prof.sys_prompt:
                text = text[:body_s] + prof.sys_prompt + text[body_e:]
                sys_swapped = True

    term_names = frozenset(t for t in (prof.term_tool, info.src_term_tool) if t)

    # 2. Native-schema subsets: align unversioned mount slug & strip trailing empty terminal stub if target uses args
    if info.family == "native_schema":
        if (
            (sys_swapped or info.has_empty_term_args)
            and prof.mount_root
            and prof.mount_uses_dunder
            and (prof.mount_root + "/") in text
        ):
            ws_slug = _build_mount_slug(repo, repo_key, prof.mount_ver_suffix)
            short_repo = (
                repo.rsplit("/", 1)[-1]
                if "/" in repo
                else (repo_key.rsplit("__", 1)[-1] if "__" in repo_key else repo_key.rsplit("_", 1)[-1])
            )
            if short_repo and ws_slug and short_repo != ws_slug:
                old_ws = f"{prof.mount_root}/{short_repo}"
                new_ws = f"{prof.mount_root}/{ws_slug}"
                if old_ws in text and new_ws not in text:
                    for suf in ("/", '"', "'", " ", "\n", "\\", ")", ":", ";"):
                        text = text.replace(old_ws + suf, new_ws + suf)
        if prof.term_has_args and info.has_empty_term_args:
            text = _strip_tail_empty_terminal_turn(text, term_names)
        return text

    # 3. Align shell & terminal tool names
    if info.src_shell_tool and prof.shell_tool and info.src_shell_tool != prof.shell_tool:
        text = text.replace(f'{{"name": "{info.src_shell_tool}", ', f'{{"name": "{prof.shell_tool}", ')
        text = text.replace(f'{{"name":"{info.src_shell_tool}",', f'{{"name":"{prof.shell_tool}",')
    if (
        info.src_term_tool
        and prof.term_tool
        and info.src_term_tool != prof.term_tool
        and info.src_term_tool != info.src_shell_tool
    ):
        text = text.replace(f'{{"name": "{info.src_term_tool}", ', f'{{"name": "{prof.term_tool}", ')
        text = text.replace(f'{{"name":"{info.src_term_tool}",', f'{{"name":"{prof.term_tool}",')

    # 4. Align mount root (`info.src_mount_root` -> `prof.mount_root/<slug>`)
    if (
        info.src_mount_root
        and prof.mount_root
        and info.src_mount_root != prof.mount_root
        and info.src_mount_root in text
    ):
        if prof.mount_uses_dunder:
            new_mount = f"{prof.mount_root}/{_build_mount_slug(repo, repo_key, prof.mount_ver_suffix)}"
        else:
            new_mount = prof.mount_root
        text = text.replace(info.src_mount_root, new_mount)

    # 5. Unwrap JSON `<tool_response>` dicts OR strip subset-specific `<tool_response>` header prefix
    if info.json_resp_rate >= 0.50 and not prof.tool_resp_is_json:
        text = _TOOL_RESP_STR_RE.sub(_make_json_tool_response_unwrapper(prof.truncation_marker), text)
    elif info.src_resp_prefix and info.resp_prefix_rate >= 0.30:
        text = _TOOL_RESP_STR_RE.sub(_make_prefix_stripper(info.src_resp_prefix), text)

    # 6. Strip runtime-discovered terminal echo-sentinel turn + user-prompt sentinel `<instructions>`
    if info.src_term_sentinel and info.src_term_sentinel in text:
        text = _strip_terminal_sentinel_turn(text, info.src_term_sentinel)
        text = _strip_user_sentinel_instructions(text, info.src_term_sentinel)

    # 7. Strip trailing empty-`{}` terminal turn if target corpus expects non-empty terminal args
    if prof.term_has_args:
        text = _strip_tail_empty_terminal_turn(text, term_names)

    return text


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Encode normalized session `text` into CopyTikTok uint16 ids with exact single-BOS/EOS + SystemBodyMacro."""
    prefix, rest = ctok._split_system(text)
    has_bos = text.startswith(_BOS_STR)
    has_eos = text.endswith(_EOS_STR)
    tail = ctok._enc.encode_to_numpy(rest, allowed_special="all") if rest else np.empty(0, dtype=np.int64)
    start = 0 if has_bos else 1
    end = 0 if has_eos else 1
    mid = start + len(prefix)
    stop = mid + len(tail)
    ids = np.empty(stop + end, dtype=np.uint16)
    if start:
        ids[0] = ctok.bos_id
    if len(prefix):
        ids[start:mid] = prefix
    if len(tail):
        ids[mid:stop] = tail
    if end:
        ids[stop] = ctok.eos_id
    return ids


_ANTILOOP_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_ANTILOOP_TC_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_ANTILOOP_WS_RE = re.compile(r"\s+")


def truncate_extra_antiloop(text: str, max_dup_tc: int = 3, max_asst_turns: int = 72) -> tuple[str, bool]:
    """Zero-hardcoding (`§1.2`) structural anti-loop truncation on `<tool_call>` blocks and runaway turn counts.
    Truncates cleanly right before `<|start_header_id|>assistant` of the offending turn so the preceding `<|eot_id|>`
    stays intact and zero orphan `<tool_response>` turns can ever be created.
    """
    if max_dup_tc <= 0 and max_asst_turns <= 0:
        return text, False
    first_asst = text.find(_ANTILOOP_ASST_HDR)
    if first_asst < 0:
        return text, False
    pos = first_asst
    turn_idx = 0
    seen_tc = {}
    while pos >= 0:
        next_asst = text.find(_ANTILOOP_ASST_HDR, pos + len(_ANTILOOP_ASST_HDR))
        turn_end = next_asst if next_asst >= 0 else len(text)
        turn_idx += 1
        if max_asst_turns > 0 and turn_idx > max_asst_turns and pos > first_asst:
            return text[:pos], True
        if max_dup_tc > 0:
            turn_slice = text[pos:turn_end]
            if "<tool_call>" in turn_slice:
                for m in _ANTILOOP_TC_RE.finditer(turn_slice):
                    canon_tc = _ANTILOOP_WS_RE.sub(" ", m.group(1)).strip()
                    if len(canon_tc) >= 4:
                        c = seen_tc.get(canon_tc, 0) + 1
                        seen_tc[canon_tc] = c
                        if c >= max_dup_tc and pos > first_asst:
                            return text[:pos], True
        pos = next_asst
    return text, False


class _TierProducer:
    """Background daemon streaming & transducing `<extra_dir>/*/sessions.jsonl.gz` per rank."""

    def __init__(
        self,
        name: str,
        subset_infos: list,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        res0_prob: float = 0.0,
        unk_prob: float = 0.5,
        r2_prob: float = 1.0,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        hold_prompt_hashes=None,
        train_prompt_hashes=None,
        max_queue: int = 64,
        min_tokens: int = 64,
        profile_dict: dict = None,
        repo_cap_subsets=None,
        lang_sorted_subsets=None,
        use_modal_pace: bool = True,
        antiloop_k: int = 3,
        max_asst_turns: int = 72,
        extra_prompt_cap: int = 2,
    ):
        self.name = name
        self.subset_infos = [s for s in subset_infos if os.path.isfile(s.path)]
        self.paths = [s.path for s in self.subset_infos]
        p_dict = dict(profile_dict) if isinstance(profile_dict, dict) else {}
        self.prof = _profile_from_dict(p_dict)
        if not self.prof.sys_prompt:
            sb = getattr(ctok, "system_bodies", None)
            if isinstance(sb, dict) and sb:
                body0 = next(iter(sb.keys()))
                if isinstance(body0, str) and body0:
                    self.prof.sys_prompt = body0[1:] if body0.startswith("\n") else body0
        self.require_res1 = bool(p_dict.get("require_res1", True))
        modal_s = str(p_dict.get("modal_lang") or "").strip().lower()
        self.modal_lang_s = modal_s
        self.modal_lang_b = modal_s.encode("utf-8") if modal_s else b""
        self.prim_tools = frozenset(self.prof.tool_names)

        cap_set = set(repo_cap_subsets or ())
        ls_set = set(lang_sorted_subsets or ()) if use_modal_pace else set()
        self.repo_cap_flags = [s.name in cap_set for s in self.subset_infos]
        self.modal_pace_probs = []
        for s in self.subset_infos:
            if s.name in ls_set:
                fbytes = max(1, os.path.getsize(s.path))
                self.modal_pace_probs.append(min(1.0, max(0.12, 600_000_000.0 / float(fbytes))))
            else:
                self.modal_pace_probs.append(1.0)

        if self.subset_infos:
            ws = np.array([max(0.05, float(s.weight)) for s in self.subset_infos], dtype=np.float64)
            self.src_probs = ws / float(ws.sum())
        else:
            self.src_probs = np.zeros(0, dtype=np.float64)

        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.r2_prob = float(r2_prob)
        self.hold_repos = _to_canon_frozenset(hold_repos)
        self.train_res1_repos = _to_canon_frozenset(train_res1_repos)
        self.train_all_repos = _to_canon_frozenset(train_all_repos)
        self.hold_prompt_hashes = _to_int_frozenset(hold_prompt_hashes)
        self.train_prompt_hashes = _to_int_frozenset(train_prompt_hashes)
        self.min_tokens = int(min_tokens)
        self.a_max_per_repo = 4
        self.antiloop_k = int(antiloop_k)
        self.max_asst_turns = int(max_asst_turns)
        self.extra_prompt_cap = int(extra_prompt_cap)
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0
        self.hold_rejected = 0
        self.dup_prompt_dropped = 0
        self.extra_ph_cap_dropped = 0
        self.antiloop_truncated = 0
        self.zero_args_dropped = 0
        self.r0_kept = 0
        self.r1_kept = 0
        self.r2_kept = 0
        self.r2_dropped = 0
        self.norm_docs = 0
        self.empty_arg_toks_masked = 0
        self.a_repo_cap_dropped = 0
        self.nonmodal_kept = 0

    @property
    def active(self) -> bool:
        return len(self.subset_infos) > 0

    def start(self):
        if not self.subset_infos or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.request_stop()
        if self._thr is not None:
            self._thr.join(timeout=5.0)
            self._thr = None

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "tier1" else 8821))
        n_src = len(self.subset_infos)
        streams = []
        line_counts = [0] * n_src
        a_repo_counts = [{} for _ in range(n_src)]
        seen_extra_ph = {}
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]
        w_min = float(self.src_probs.min()) if n_src > 0 else 1.0
        sched = []
        for i in range(n_src):
            reps = max(1, min(6, int(round(float(self.src_probs[i]) / max(1e-6, w_min)))))
            sched.extend([i] * reps)
        rng.shuffle(sched)
        sched_len = max(1, len(sched))

        def open_one(idx: int):
            return _open_gz_line_stream(self.paths[idx])

        try:
            for i in range(n_src):
                streams.append(list(open_one(i)))

            s_ptr = self.rank % sched_len
            while not self._stop_evt.is_set():
                src_idx = sched[s_ptr]
                s_ptr = (s_ptr + 1) % sched_len
                proc, fh = streams[src_idx]
                raw = fh.readline() if fh is not None else b""
                if not raw:
                    _close_stream(proc, fh)
                    if self._stop_evt.is_set():
                        break
                    self.loops += 1
                    line_counts[src_idx] = 0
                    a_repo_counts[src_idx].clear()
                    streams[src_idx] = list(open_one(src_idx))
                    continue

                lc = line_counts[src_idx]
                line_counts[src_idx] = lc + 1
                if (lc & 31) == 0:
                    time.sleep(0)
                if (lc % self.world) != rank_offsets[src_idx]:
                    continue

                sub_info = self.subset_infos[src_idx]
                use_repo_cap = self.repo_cap_flags[src_idx]

                # Pre-json.loads byte-header filter (resolved + modal-lang pacing + repo RNPM + holdout isolation)
                head = raw[:640]
                m_res = _RE_RES_B.search(head)
                res_checked = False
                if m_res is not None:
                    res_val = _parse_res_bytes(m_res.group(1))
                    res_checked = True
                    if self.require_res1:
                        if res_val == 0:
                            if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                                continue
                        elif res_val < 0:
                            if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                                continue

                m_lang = _RE_LANG_B.search(head)
                is_nonmodal = (
                    (m_lang is not None)
                    and bool(self.modal_lang_b)
                    and (m_lang.group(1).lower() not in (b"", self.modal_lang_b))
                )
                mp_prob = self.modal_pace_probs[src_idx]
                if (not is_nonmodal) and (m_lang is not None) and mp_prob < 1.0 and rng.random() >= mp_prob:
                    continue

                m_repo = _RE_REPO_KEY_B.search(head) or _RE_REPO_B.search(head)
                repo_checked = False
                rk = ""
                tier_tag = 0
                if m_repo is not None:
                    rk = canon_repo(m_repo.group(1).decode("utf-8", "ignore"))
                    repo_checked = True
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (
                            self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)
                        ):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                if not res_checked and self.require_res1:
                    res_val = parse_resolved(obj.get("resolved", -1))
                    if res_val == 0:
                        if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                            continue
                    elif res_val < 0:
                        if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                            continue

                if m_lang is None:
                    lang_s = str(obj.get("language") or "").strip().lower()
                    is_nonmodal = bool(lang_s) and bool(self.modal_lang_s) and (lang_s != self.modal_lang_s)

                repo_s = str(obj.get("repo") or "")
                rk_s = str(obj.get("repo_key") or repo_s or "")
                if not repo_checked:
                    rk = canon_repo(rk_s) if rk_s else ""
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (
                            self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)
                        ):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32 or len(text) > 786432:
                    continue
                norm_text = normalize_extra_session(text, repo_s, rk_s, sub_info, self.prof)
                was_norm = (norm_text != text)
                text = norm_text
                if self.antiloop_k > 0 or self.max_asst_turns > 0:
                    text, did_trunc = truncate_extra_antiloop(
                        text, max_dup_tc=self.antiloop_k, max_asst_turns=self.max_asst_turns
                    )
                    if did_trunc:
                        self.antiloop_truncated += 1

                # Exact 63-bit normalized user-prompt hash check against holdout, primary `/data/train`, and cross-subset extra cap
                if self.hold_prompt_hashes or self.train_prompt_hashes or self.extra_prompt_cap > 0:
                    u_idx = text.find(_USER_HDR)
                    if u_idx >= 0:
                        u_s = u_idx + len(_USER_HDR)
                        u_e = text.find(_EOT, u_s, u_s + 16384)
                        u_span = text[u_s : (u_e if u_e > u_s else u_s + 2048)].encode("utf-8", "ignore")
                        ph = DU._hash_norm_prompt_bytes(u_span)
                        if ph > 0:
                            if self.hold_prompt_hashes and ph in self.hold_prompt_hashes:
                                self.hold_rejected += 1
                                continue
                            if self.train_prompt_hashes and ph in self.train_prompt_hashes:
                                # Exact duplicate issue already present in primary `/data/train`: thin aggressively
                                if rng.random() >= min(0.10, self.r2_prob):
                                    self.dup_prompt_dropped += 1
                                    continue
                                tier_tag = 2
                            if self.extra_prompt_cap > 0:
                                if len(seen_extra_ph) > 250_000:
                                    seen_extra_ph.clear()
                                c_ph = seen_extra_ph.get(ph, 0)
                                if c_ph >= self.extra_prompt_cap:
                                    self.extra_ph_cap_dropped += 1
                                    continue
                                seen_extra_ph[ph] = c_ph + 1

                try:
                    ids_u16 = encode_extra_text(text, self.ctok)
                    if len(ids_u16) < self.min_tokens or len(ids_u16) > 196608:
                        continue
                    cats_u8 = self.tagger.tag_session_slice(
                        ids_u16.astype(np.int64),
                        0,
                        len(ids_u16),
                        demote_empty_args=True,
                        empty_arg_cat=20,
                    )
                    n_emp_toks = int(np.sum(cats_u8 == 20))
                    if self.prim_tools and "<tool_call>" in text:
                        for m_tc in _TC_NAME_RE.finditer(text):
                            t_nm = m_tc.group(1)
                            if t_nm not in self.prim_tools:
                                tc_end = text.find("</tool_call>", m_tc.end())
                                if tc_end > m_tc.start():
                                    k_tail = len(self.ctok._enc.encode_to_numpy(text[m_tc.start() :], allowed_special="all"))
                                    k_after = len(self.ctok._enc.encode_to_numpy(text[tc_end:], allowed_special="all"))
                                    lo_m = max(0, len(cats_u8) - k_tail - 4)
                                    hi_m = min(len(cats_u8), max(lo_m + 1, len(cats_u8) - k_after + 2))
                                    sl_c = cats_u8[lo_m:hi_m]
                                    m67 = (sl_c == 6) | (sl_c == 7)
                                    if m67.any():
                                        sl_c[m67] = 5
                    if self.antiloop_k > 0 and int(np.sum((cats_u8 == 6) | (cats_u8 == 7))) < 2:
                        self.zero_args_dropped += 1
                        continue
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        self.toks_produced += int(len(ids_u16))
                        self.empty_arg_toks_masked += n_emp_toks
                        if use_repo_cap and rk:
                            a_repo_counts[src_idx][rk] = a_repo_counts[src_idx].get(rk, 0) + 1
                        if was_norm:
                            self.norm_docs += 1
                        if is_nonmodal:
                            self.nonmodal_kept += 1
                        if tier_tag == 0:
                            self.r0_kept += 1
                        elif tier_tag == 1:
                            self.r1_kept += 1
                        else:
                            self.r2_kept += 1
                        if self.q.qsize() >= 4:
                            time.sleep(0.002)
                        break
                    except queue.Full:
                        continue
        finally:
            for proc, fh in streams:
                _close_stream(proc, fh)


class _TierPacker:
    """Packs variable-length `(ids_u16, cats_u8)` sessions into exact-partition `T`-token bins."""

    def __init__(
        self,
        producer: _TierProducer,
        ctx_warmup: int,
        seed: int,
        pool_cap: int = 16,
        cat_offset: int = 0,
        prop_exact: bool = True,
        prop_alpha: float = 0.05,
        max_wins_per_doc: int = 2,
    ):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.cat_offset = int(cat_offset)
        self.prop_exact = bool(prop_exact)
        self.prop_alpha = max(0.0, float(prop_alpha))
        self.max_wins_per_doc = max(0, int(max_wins_per_doc))
        self._cur_T = -1
        self._full_segs = []
        self._short_segs = []

    def _reset_for_T(self, T: int):
        if self._cur_T != T:
            self._full_segs.clear()
            self._short_segs.clear()
            self._cur_T = int(T)

    def _enqueue_session(self, ids_u16: np.ndarray, cats_u8: np.ndarray, T: int):
        L = int(len(ids_u16))
        if L <= 1:
            return
        if L <= T:
            self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        warm = (T // 8) if self.ctx_warmup < 0 else min(max(0, self.ctx_warmup), T - 1)
        stride = max(1, T - warm)
        pos = 0
        cov_end = 0
        cand_full = []
        cand_cnts = []
        while True:
            end = min(L, pos + T)
            if end == L and end - pos < T:
                pos = max(0, L - T)
                end = L
            sf = max(0, cov_end - pos)
            if end - pos == T:
                if self.prop_exact:
                    seg_sup = cats_u8[pos + sf : end]
                    n_a = int(np.sum((seg_sup == 6) | (seg_sup == 7)))
                    if n_a >= 2:
                        cand_full.append((ids_u16, cats_u8, pos, end, sf))
                        cand_cnts.append(n_a)
                else:
                    self._full_segs.append((ids_u16, cats_u8, pos, end, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, pos, end, sf))
            cov_end = end
            if end >= L:
                break
            pos += stride
        if self.prop_exact and cand_full:
            if self.max_wins_per_doc <= 0 or len(cand_full) <= self.max_wins_per_doc:
                self._full_segs.extend(cand_full)
            else:
                arr_c = np.asarray(cand_cnts, dtype=np.float64)
                wt = arr_c + self.prop_alpha * float(arr_c.mean())
                wt = wt / float(wt.sum())
                chosen = self.rng.choice(len(cand_full), size=self.max_wins_per_doc, replace=False, p=wt)
                for ci in chosen:
                    self._full_segs.append(cand_full[int(ci)])

    def _refill(self, T: int):
        self._reset_for_T(T)
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            idx = int(self.rng.integers(0, n_full))
            segs.append(self._full_segs.pop(idx))
        else:
            rem = T
            while rem > 0 and self._short_segs:
                best_i = -1
                n_s = len(self._short_segs)
                start_i = int(self.rng.integers(0, n_s))
                for k in range(min(n_s, 12)):
                    cand = (start_i + k) % n_s
                    _, _, lo, hi, _ = self._short_segs[cand]
                    if (hi - lo) <= rem:
                        best_i = cand
                        break
                if best_i < 0:
                    break
                seg = self._short_segs.pop(best_i)
                segs.append(seg)
                rem -= (seg[3] - seg[2])
            if not segs:
                if self._full_segs:
                    segs.append(self._full_segs.pop(int(self.rng.integers(0, len(self._full_segs)))))
                else:
                    return None

        co = self.cat_offset
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.full(T, co, dtype=np.uint8)
        cats_in = np.full(T, 1, dtype=np.uint8)
        abs_blk = np.full(T, -1, dtype=np.int32)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = hi - lo
            ids[pos : pos + L] = doc_ids[lo:hi]
            cats_in[pos : pos + L] = doc_cats[lo:hi]
            if sf < L:
                elig_tgt[pos + sf : pos + L] = True
                seg_c = doc_cats[lo + sf : hi]
                # Keep `cat == 20` (masked empty `{}` arguments) unshifted in 21-cat LUT
                cats[pos + sf : pos + L] = np.where(seg_c < 10, seg_c + co, seg_c) if co else seg_c
            pos += L
        DU._pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt, cats_in, abs_blk


class ExtraCurriculumManager:
    """Two-tier `<data>/extra/` curriculum controller (`Tier 1: native_schema` + `Tier 2: transduced twins`)."""

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = 128,
        a_subsets: str = "auto",
        b_subsets: str = "auto",
        p_a_plateau: float = 0.22,
        p_b_plateau: float = 0.12,
        warm_end: float = 0.22,
        mid_start: float = 0.58,
        cool_start: float = 0.76,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        a_r2_prob: float = 0.25,
        b_r2_prob: float = 0.05,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        hold_prompt_hashes=None,
        train_prompt_hashes=None,
        extra_role_gate: bool = True,
        disc_info: dict = None,
        use_modal_pace: bool = True,
        antiloop_k: int = 3,
        max_asst_turns: int = 72,
        extra_prompt_cap: int = 2,
        extra_prop_exact: bool = True,
        extra_max_wins_per_doc: int = 2,
    ):
        self.extra_dir = extra_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.p_a_plateau = float(p_a_plateau)
        self.p_b_plateau = float(p_b_plateau)
        self.warm_end = max(0.0, float(warm_end))
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.extra_role_gate = bool(extra_role_gate)
        self.t_frac = 0.0
        d_info = disc_info if isinstance(disc_info, dict) else {}
        prof_dict = d_info.get("profile") or {}
        cap_subs = d_info.get("repo_cap_subsets") or []
        ls_subs = d_info.get("lang_sorted") or []
        sub_meta = d_info.get("subset_meta") or {}

        a_csv = ",".join(d_info.get("a_subsets") or []) if str(a_subsets).strip().lower() == "auto" else str(a_subsets)
        b_csv = ",".join(d_info.get("b_subsets") or []) if str(b_subsets).strip().lower() == "auto" else str(b_subsets)
        self.a_subsets_resolved = a_csv
        self.b_subsets_resolved = b_csv

        def resolve_infos(csv_str: str, default_family: str):
            out = []
            if not extra_dir or not os.path.isdir(extra_dir):
                return out
            for s in csv_str.split(","):
                s = s.strip()
                if not s:
                    continue
                p = os.path.join(extra_dir, s, "sessions.jsonl.gz")
                if not os.path.isfile(p):
                    continue
                if s in sub_meta:
                    out.append(_subset_info_from_dict(sub_meta[s]))
                else:
                    out.append(
                        SubsetInfo(
                            name=s, path=p, family=default_family,
                            src_shell_tool="", src_term_tool="", src_mount_root="",
                            src_resp_prefix="", src_term_sentinel="",
                            has_empty_term_args=False,
                            json_resp_rate=0.0, trunc_json_resp_rate=0.0,
                            resp_prefix_rate=0.0, think_rate=1.0,
                            cmd_4g_kl=0.5, res1_rate=1.0, weight=1.0, reason="manual",
                        )
                    )
            return out

        a_infos = resolve_infos(a_csv, "native_schema")
        b_infos = resolve_infos(b_csv, "shell_json_twin")
        hold_c = _to_canon_frozenset(hold_repos)
        res1_c = _to_canon_frozenset(train_res1_repos)
        all_c = _to_canon_frozenset(train_all_repos)
        hold_ph = _to_int_frozenset(hold_prompt_hashes)
        train_ph = _to_int_frozenset(train_prompt_hashes)
        cat_off = 10 if self.extra_role_gate else 0

        q_cap = 12
        self.prod_a = _TierProducer(
            "tier1", a_infos, ctok, tagger, rank, world, seed + 101,
            res0_prob=0.0, unk_prob=0.0, r2_prob=a_r2_prob,
            hold_repos=hold_c, train_res1_repos=res1_c, train_all_repos=all_c,
            hold_prompt_hashes=hold_ph, train_prompt_hashes=train_ph,
            max_queue=q_cap, profile_dict=prof_dict, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, use_modal_pace=use_modal_pace,
            antiloop_k=antiloop_k, max_asst_turns=max_asst_turns, extra_prompt_cap=extra_prompt_cap,
        )
        self.prod_b = _TierProducer(
            "tier2", b_infos, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, r2_prob=b_r2_prob,
            hold_repos=hold_c, train_res1_repos=res1_c, train_all_repos=all_c,
            hold_prompt_hashes=hold_ph, train_prompt_hashes=train_ph,
            max_queue=q_cap, profile_dict=prof_dict, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, use_modal_pace=use_modal_pace,
            antiloop_k=antiloop_k, max_asst_turns=max_asst_turns, extra_prompt_cap=extra_prompt_cap,
        )
        self.pack_a = _TierPacker(
            self.prod_a, ctx_warmup=ctx_warmup, seed=seed + 303, pool_cap=20, cat_offset=cat_off,
            prop_exact=extra_prop_exact, max_wins_per_doc=extra_max_wins_per_doc,
        )
        self.pack_b = _TierPacker(
            self.prod_b, ctx_warmup=ctx_warmup, seed=seed + 404, pool_cap=20, cat_offset=cat_off,
            prop_exact=extra_prop_exact, max_wins_per_doc=extra_max_wins_per_doc,
        )
        self._mix_rng = np.random.default_rng((seed, rank, 61613))
        self._b_stopped = False
        self._a_stopped = False

        self.bins_train = 0
        self.bins_a = 0
        self.bins_b = 0
        self.toks_train = 0
        self.toks_a = 0
        self.toks_b = 0

    @property
    def enabled(self) -> bool:
        return self.prod_a.active or self.prod_b.active

    def start(self):
        if self.prod_a.active and (self.p_a_plateau > 0.0 or self.cool_p_a > 0.0):
            self.prod_a.start()
        if self.prod_b.active and self.p_b_plateau > 0.0:
            self.prod_b.start()

    def set_t_frac(self, tf: float):
        self.t_frac = float(tf)
        if (not self._b_stopped) and self.t_frac >= self.cool_start:
            self._b_stopped = True
            self.prod_b.request_stop()
        if (not self._a_stopped) and self.cool_p_a <= 0.0 and self.t_frac >= self.cool_start:
            self._a_stopped = True
            self.prod_a.request_stop()

    def mix_probs(self, tf: float = None):
        t = self.t_frac if tf is None else float(tf)
        if self.warm_end > 0.0 and t < self.warm_end:
            pa, pb = 0.0, 0.0
        elif t < self.mid_start:
            pa, pb = self.p_a_plateau, self.p_b_plateau
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            pa = self.p_a_plateau * (1.0 - alpha) + self.cool_p_a * alpha
            pb = self.p_b_plateau * (1.0 - alpha)
        else:
            pa, pb = self.cool_p_a, 0.0
        if not self.prod_a.active or self._a_stopped:
            pa = 0.0
        if not self.prod_b.active or self._b_stopped:
            pb = 0.0
        return pa, pb

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        pa, pb = self.mix_probs()
        if pa <= 0.0 and pb <= 0.0:
            self.bins_train += 1
            self.toks_train += T
            return "train", None

        u = float(self._mix_rng.random())
        if u < pa:
            out = self.pack_a.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_a += 1
                self.toks_a += T
                return "a", out
        elif u < pa + pb:
            out = self.pack_b.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_b += 1
                self.toks_b += T
                return "b", out

        self.bins_train += 1
        self.toks_train += T
        return "train", None

    def stop(self):
        self._b_stopped = True
        self._a_stopped = True
        self.prod_a.stop()
        self.prod_b.stop()

    def stats(self) -> dict:
        tot_b = max(1, self.bins_train + self.bins_a + self.bins_b)
        return {
            "bins_train": int(self.bins_train),
            "bins_a": int(self.bins_a),
            "bins_b": int(self.bins_b),
            "share_train": round(self.bins_train / float(tot_b), 4),
            "share_a": round(self.bins_a / float(tot_b), 4),
            "share_b": round(self.bins_b / float(tot_b), 4),
            "toks_train_rank": int(self.toks_train),
            "toks_a_rank": int(self.toks_a),
            "toks_b_rank": int(self.toks_b),
            "prod_a_docs": int(self.prod_a.docs_produced),
            "prod_b_docs": int(self.prod_b.docs_produced),
            "prod_a_err": int(self.prod_a.errors),
            "prod_b_err": int(self.prod_b.errors),
            "hold_rej": int(self.prod_a.hold_rejected + self.prod_b.hold_rejected),
            "dup_prompt_drop": int(self.prod_a.dup_prompt_dropped + self.prod_b.dup_prompt_dropped),
            "extra_ph_cap_drop": int(self.prod_a.extra_ph_cap_dropped + self.prod_b.extra_ph_cap_dropped),
            "antiloop_trunc": int(self.prod_a.antiloop_truncated + self.prod_b.antiloop_truncated),
            "zero_args_drop": int(self.prod_a.zero_args_dropped + self.prod_b.zero_args_dropped),
            "norm_docs": int(self.prod_a.norm_docs + self.prod_b.norm_docs),
            "empty_arg_toks_masked": int(self.prod_a.empty_arg_toks_masked + self.prod_b.empty_arg_toks_masked),
            "a_repo_cap_drop": int(self.prod_a.a_repo_cap_dropped + self.prod_b.a_repo_cap_dropped),
            "nonmodal_kept": int(self.prod_a.nonmodal_kept + self.prod_b.nonmodal_kept),
            "a_r0_r1_r2_drop": (
                int(self.prod_a.r0_kept),
                int(self.prod_a.r1_kept),
                int(self.prod_a.r2_kept),
                int(self.prod_a.r2_dropped),
            ),
            "b_r0_r1_r2_drop": (
                int(self.prod_b.r0_kept),
                int(self.prod_b.r1_kept),
                int(self.prod_b.r2_kept),
                int(self.prod_b.r2_dropped),
            ),
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
        }
