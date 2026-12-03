"""Zero-Stall Async `/data/train/extra/` §1.2-Compliant Structural-UST + Post-UST DSIR Streamer & Pool.

Strictly reads `/data/train/extra/` only (zero held-out evaluation reads).
Runs as a standalone background process launched by rank 0 (`subprocess.Popen` with
`CUDA_VISIBLE_DEVICES=""`: zero post-CUDA fork hazard, zero GPU VRAM, zero GIL contention with rank 0).

Key design invariants:
  1. 100% `README.md §1.2`-compliant zero-hardcoding runtime discovery & Structural UST
     (`--auto_discover_dir` + `--target_profile_json`):
     ZERO hardcoded subset names, tool names, argument names, prompt sizes, prompt hashes, or repo lists.
     Learns the primary `/data/train` tool/path/response schema (`EXEC`, `EDIT`, `VIEW`, `CREATE`,
     terminal role, workspace root convention, `<tool_response>` envelope) at runtime, builds a per-subset
     structural transducer (`coverage >= 0.88`), rejects non-`<think>` subsets (`admit_thinkwrap = False`),
     truncates Period-1 (`AAA`) and Period-2 (`ABABAB`) verbatim `<tool_call>` loops, deduplicates repeated
     user prompts via CRC32 (`task_dedup_cap = 2`), and allocates per-subset shard quotas via Post-UST
     `<tool_args>` byte-2gram DSIR log-likelihood (`temp = 2.0`) * `(1 - post_dup_rate)^2`.
  2. Parallel per-file `pyarrow.input_stream` (`8 MiB` buffer) reader threads with fast byte-level
     `"resolved": 1` & `<think>` pre-filters BEFORE `json.loads`, scanning accepted files with strided
     multi-language coverage (`py_stride = 2` on early Python-heavy prefixes when `n_seen` grows) and
     zero GPU startup stall.
  3. Strict `repo_key not in exclude_repos` filtering preserves 100% repo-disjoint holdout validation.
  4. Lock-free `ExtraShardPool` samples uniformly across ALL `.ready` DSIR-proportioned shards with
     `i % world == rank` partitioning, `O(1)` Best-of-3 `<tool_args>`-dense windowing, continuation-window
     `cat=7 -> cat=6` antecedent-consistency re-tagging, and zero collectives.
"""
import argparse
import collections
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import zlib

import numpy as np

_SYS_START = "<|start_header_id|>system<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_TOOL_HDR = "<|start_header_id|>tool<|end_header_id|>"
_EOT = "<|eot_id|>"

_RE_ABS_TOP_PATH = re.compile(r'(?<=["\s=:(])/([A-Za-z][A-Za-z0-9_-]{1,23})/([A-Za-z0-9_.-]+)')
_RE_UNIFIED_HUNK = re.compile(r"@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@")
_RE_PY_HINT = re.compile(r"\.py\b|pytest\b|Traceback \(most recent call last\)")


def _iter_tc_spans(text: str, start_pos: int = 0):
    """Strictly `O(N)` non-backtracking iterator yielding `(span_start, span_end, inner_stripped)` for `<tool_call>...</tool_call>`."""
    open_tag = "<tool_call>"
    close_tag = "</tool_call>"
    olen = len(open_tag)
    clen = len(close_tag)
    pos = int(start_pos)
    while True:
        i0 = text.find(open_tag, pos)
        if i0 < 0:
            break
        i1 = text.find(close_tag, i0 + olen)
        if i1 < 0:
            break
        # Handle nested literal `<tool_call>` mentions inside system/user text by taking the innermost `<tool_call>` before `i1`
        inner_i0 = text.rfind(open_tag, i0 + olen, i1)
        if inner_i0 >= 0:
            i0 = inner_i0
        body = text[i0 + olen:i1].strip()
        yield i0, i1 + clen, body
        pos = i1 + clen


def _iter_tr_bodies(text: str):
    """Strictly `O(N)` non-backtracking iterator yielding inner `<tool_response>...</tool_response>` bodies."""
    open_tag = "<tool_response>"
    close_tag = "</tool_response>"
    olen = len(open_tag)
    clen = len(close_tag)
    pos = 0
    while True:
        i0 = text.find(open_tag, pos)
        if i0 < 0:
            break
        i1 = text.find(close_tag, i0 + olen)
        if i1 < 0:
            break
        yield text[i0 + olen:i1]
        pos = i1 + clen


# ==============================================================================
# 1. Zero-Hardcoding Structural Schema Learner & Universal Schema Transducer (UST)
# ==============================================================================
def _strip_bos_eos(text: str) -> str:
    if text.startswith("<|begin_of_text|>"):
        text = text[len("<|begin_of_text|>"):]
    if text.endswith("<|end_of_text|>"):
        text = text[:-len("<|end_of_text|>")]
    return text


def _extract_sys_header(text: str) -> str:
    i0 = text.find(_SYS_START)
    if 0 <= i0 < 64:
        i1 = text.find(_EOT, i0)
        if i1 > i0:
            return text[i0:i1 + len(_EOT)]
    return ""


def _replace_sys_header(text: str, target_sys_hdr: str) -> str:
    if not target_sys_hdr:
        return text
    i0 = text.find(_SYS_START)
    if 0 <= i0 < 64:
        i1 = text.find(_EOT, i0)
        if i1 > i0:
            return text[:i0] + target_sys_hdr + text[i1 + len(_EOT):]
    return text


def _extract_user_prompt_crc32(text: str) -> int:
    u0 = text.find(_USER_HDR)
    if u0 < 0:
        return 0
    b0 = u0 + len(_USER_HDR)
    u1 = text.find(_EOT, b0)
    if u1 <= b0:
        return 0
    norm = re.sub(r"\s+", " ", text[b0:min(u1, b0 + 2048)].strip())
    if len(norm) < 24:
        return 0
    return int(zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def _unwrap_arguments_obj(obj: dict) -> tuple[str | None, dict | None]:
    if not isinstance(obj, dict):
        return None, None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None, None
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return name, None
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return name, None
    return name, args


def _profile_tool_signatures(texts: list, max_docs: int = 160) -> dict:
    """Purely structural per-tool argument profile (zero hardcoded tool or key names)."""
    stats = {}
    n_used = 0
    for txt in texts:
        if not txt or len(txt) < 256:
            continue
        n_used += 1
        if n_used > max_docs:
            break
        tcs = [b for _, _, b in _iter_tc_spans(txt) if b.startswith("{")]
        n_tc = len(tcs)
        for idx, raw_j in enumerate(tcs):
            try:
                obj = json.loads(raw_j)
            except Exception:
                continue
            name, args = _unwrap_arguments_obj(obj)
            if name is None or args is None:
                continue
            st = stats.get(name)
            if st is None:
                st = {
                    "count": 0,
                    "last_count": 0,
                    "empty_count": 0,
                    "n_keys_sum": 0,
                    "key_orders": collections.Counter(),
                    "key_stats": {},
                }
                stats[name] = st
            st["count"] += 1
            if idx == n_tc - 1:
                st["last_count"] += 1
            if len(args) == 0:
                st["empty_count"] += 1
            st["n_keys_sum"] += len(args)
            st["key_orders"][tuple(args.keys())] += 1
            for k, v in args.items():
                ks = st["key_stats"].get(k)
                if ks is None:
                    ks = {
                        "count": 0, "str": 0, "int": 0, "list": 0, "bool": 0,
                        "len_sum": 0, "nl": 0, "slash": 0, "abs_path": 0, "glob_star": 0,
                        "sh_meta": 0, "hunk": 0, "sr_block": 0,
                        "val_counts": collections.Counter(),
                    }
                    st["key_stats"][k] = ks
                ks["count"] += 1
                if isinstance(v, bool):
                    ks["bool"] += 1
                elif isinstance(v, int):
                    ks["int"] += 1
                elif isinstance(v, list):
                    ks["list"] += 1
                elif isinstance(v, str):
                    ks["str"] += 1
                    ks["len_sum"] += len(v)
                    if "\n" in v:
                        ks["nl"] += 1
                    is_url = v.startswith(("http://", "https://"))
                    if "*" in v:
                        ks["glob_star"] += 1
                    if ("/" in v) and (not is_url) and ("*" not in v):
                        ks["slash"] += 1
                    if v.startswith("/") and ("\n" not in v) and (" " not in v.strip()) and ("*" not in v):
                        ks["abs_path"] += 1
                    if any(tok in v for tok in ("&&", "||", "|", ";", "cd ", "python", "pytest", "git ", "grep ", "find ")):
                        ks["sh_meta"] += 1
                    if _RE_UNIFIED_HUNK.search(v[:4096]):
                        ks["hunk"] += 1
                    if ("<<<<<" in v) and ("=====" in v) and (">>>>>" in v):
                        ks["sr_block"] += 1
                    if len(v) <= 24 and ("\n" not in v) and ("/" not in v) and (" " not in v):
                        ks["val_counts"][v] += 1
    return stats


def _classify_key_roles(ks_map: dict, total_calls: int) -> dict:
    """Identify structural roles (`path_key`, `enum_key`, `str_keys`, `range_key`, `int_keys`)."""
    path_key = None
    best_path_sc = 0.0
    enum_key = None
    enum_vals = collections.Counter()
    range_key = None
    int_keys = []
    str_keys = []

    for k, ks in ks_map.items():
        cnt = max(1, ks["count"])
        freq = ks["count"] / float(max(1, total_calls))
        if ks["list"] / float(cnt) >= 0.7:
            range_key = k
            continue
        if ks["int"] / float(cnt) >= 0.7:
            int_keys.append(k)
            continue
        if ks["str"] / float(cnt) < 0.6:
            continue
        mean_len = ks["len_sum"] / float(max(1, ks["str"]))
        abs_rate = ks["abs_path"] / float(max(1, ks["str"]))
        slash_rate = ks["slash"] / float(max(1, ks["str"]))
        nl_rate = ks["nl"] / float(max(1, ks["str"]))
        if abs_rate >= 0.35 or (slash_rate >= 0.65 and nl_rate < 0.05 and mean_len < 160):
            sc = freq * (abs_rate + 0.5 * slash_rate)
            if sc > best_path_sc:
                best_path_sc = sc
                path_key = k
            continue
        n_distinct = len(ks["val_counts"])
        top_cov = sum(ks["val_counts"].values()) / float(max(1, ks["str"]))
        if freq >= 0.75 and 2 <= n_distinct <= 8 and top_cov >= 0.90 and mean_len <= 18:
            enum_key = k
            enum_vals = ks["val_counts"]
            continue
        str_keys.append((k, ks, mean_len, nl_rate, freq))

    return {
        "path_key": path_key,
        "enum_key": enum_key,
        "enum_vals": enum_vals,
        "range_key": range_key,
        "int_keys": int_keys,
        "str_keys": str_keys,
    }


def _learn_primary_schema(texts: list) -> dict:
    """Learn `/data/train`'s structural tool/path/response schema from `sample_texts`."""
    prof = _profile_tool_signatures(texts, max_docs=200)
    tot_all = sum(st["count"] for st in prof.values())
    exec_tool = None
    edit_tool = None
    view_tool = None
    create_tool = None

    empty_tool = None
    for name, st in sorted(prof.items(), key=lambda kv: -kv[1]["count"]):
        cnt = st["count"]
        if empty_tool is None and cnt >= 2 and (
            (st["empty_count"] / float(max(1, cnt))) >= 0.50
            or (st["last_count"] / float(max(1, cnt))) >= 0.65
        ):
            empty_tool = name
        if cnt < max(3, int(0.005 * max(1, tot_all))):
            continue
        roles = _classify_key_roles(st["key_stats"], cnt)
        if roles["path_key"] is None and len(roles["str_keys"]) >= 1:
            k0, ks0, mlen0, _, freq0 = max(roles["str_keys"], key=lambda x: x[4])
            sh_rate = ks0["sh_meta"] / float(max(1, ks0["str"]))
            if freq0 >= 0.85 and (sh_rate >= 0.20 or (mlen0 >= 18 and st["n_keys_sum"] / float(cnt) <= 1.5)):
                if exec_tool is None:
                    exec_tool = {
                        "name": name,
                        "cmd_key": k0,
                        "key_order": list(st["key_orders"].most_common(1)[0][0]),
                    }
                    continue
        if roles["path_key"] is not None:
            if roles["enum_key"] is not None:
                sub_ops = {}
                ek = roles["enum_key"]
                pk = roles["path_key"]
                for txt in texts[:200]:
                    for _, _, raw_j in _iter_tc_spans(txt):
                        if not raw_j.startswith("{"):
                            continue
                        try:
                            _, a = _unwrap_arguments_obj(json.loads(raw_j))
                        except Exception:
                            continue
                        if not a or ek not in a or pk not in a:
                            continue
                        ev = a.get(ek)
                        if not isinstance(ev, str):
                            continue
                        other_k = [k for k in a.keys() if k not in (ek, pk)]
                        so = sub_ops.setdefault(ev, collections.Counter())
                        so[tuple(other_k)] += 1
                view_ev = None
                create_ev = None
                replace_ev = None
                str_key_names = {x[0] for x in roles["str_keys"]}
                old_k = None
                new_k = None
                content_k = None
                for ev, kc in sub_ops.items():
                    top_other = list(kc.most_common(1)[0][0])
                    str_others = [k for k in top_other if k in str_key_names]
                    if len(str_others) == 0:
                        if view_ev is None or roles["enum_vals"][ev] > roles["enum_vals"][view_ev]:
                            view_ev = ev
                    elif len(str_others) == 2 and replace_ev is None:
                        replace_ev = ev
                        old_k, new_k = str_others[0], str_others[1]
                    elif len(str_others) == 1 and create_ev is None:
                        create_ev = ev
                        content_k = str_others[0]
                if edit_tool is None and (replace_ev is not None or view_ev is not None):
                    edit_tool = {
                        "name": name,
                        "mode": "multiplex",
                        "enum_key": ek,
                        "path_key": pk,
                        "range_key": roles["range_key"],
                        "view_ev": view_ev,
                        "replace_ev": replace_ev,
                        "create_ev": create_ev,
                        "old_key": old_k,
                        "new_key": new_k,
                        "content_key": content_k if content_k else new_k,
                    }
            else:
                s_keys = roles["str_keys"]
                if len(s_keys) == 0 and view_tool is None:
                    view_tool = {"name": name, "path_key": roles["path_key"], "int_keys": roles["int_keys"]}
                elif len(s_keys) == 2 and edit_tool is None:
                    edit_tool = {
                        "name": name,
                        "mode": "split",
                        "path_key": roles["path_key"],
                        "old_key": s_keys[0][0],
                        "new_key": s_keys[1][0],
                    }
                elif len(s_keys) == 1 and create_tool is None:
                    create_tool = {"name": name, "path_key": roles["path_key"], "content_key": s_keys[0][0]}

    term_counts = collections.Counter()
    top_dirs = collections.Counter()
    slug_with_ver = 0
    slug_tot = 0
    json_tr = 0
    tot_tr = 0
    tr_prefixes = collections.Counter()

    for txt in texts[:200]:
        if not txt or len(txt) < 256:
            continue
        last_asst = txt.rfind(_ASST_HDR)
        if last_asst >= 0:
            tail = txt[last_asst:]
            m_last = [b for _, _, b in _iter_tc_spans(tail) if b.startswith("{")]
            if not m_last:
                term_counts["plain_text"] += 1
            else:
                try:
                    tn, ta = _unwrap_arguments_obj(json.loads(m_last[-1]))
                    if tn is not None and ta is not None and len(ta) == 0:
                        term_counts[f"empty_tool:{tn}"] += 1
                    else:
                        term_counts["action_tool"] += 1
                except Exception:
                    pass
        for m in _RE_ABS_TOP_PATH.finditer(txt[:24576]):
            d1, d2 = m.group(1), m.group(2)
            if d1 in ("usr", "bin", "etc", "lib", "lib64", "var", "proc", "sys", "dev", "tmp", "opt", "root", "home"):
                continue
            top_dirs[d1] += 1
            slug_tot += 1
            if "__" in d2:
                slug_with_ver += 1
        for raw_tr in _iter_tr_bodies(txt):
            body = raw_tr.strip()
            if not body:
                continue
            tot_tr += 1
            if body.startswith("{") and body.endswith("}"):
                json_tr += 1
            first_ln = body.split("\n", 1)[0]
            if len(first_ln) <= 40 and first_ln.endswith(":"):
                tr_prefixes[first_ln] += 1

    ws_top = top_dirs.most_common(1)[0][0] if top_dirs else None
    ws_uses_ver = (slug_with_ver / float(max(1, slug_tot))) >= 0.40
    term_mode = term_counts.most_common(1)[0][0] if term_counts else "plain_text"
    json_tr_rate = json_tr / float(max(1, tot_tr))
    prim_tr_prefixes = {k for k, v in tr_prefixes.items() if v >= max(3, int(0.02 * max(1, tot_tr)))}

    return {
        "exec_tool": exec_tool,
        "edit_tool": edit_tool,
        "view_tool": view_tool,
        "create_tool": create_tool,
        "empty_tool": empty_tool,
        "known_tools": list(prof.keys()),
        "ws_top": ws_top,
        "ws_uses_ver": bool(ws_uses_ver),
        "term_mode": term_mode,
        "json_tr_rate": float(json_tr_rate),
        "prim_tr_prefixes": sorted(prim_tr_prefixes),
    }


def _build_subset_transducer(sub_texts: list, prim_schema: dict) -> dict:
    """Build a purely structural per-subset UST mapping onto `prim_schema`."""
    prof = _profile_tool_signatures(sub_texts, max_docs=80)
    tot_calls = sum(st["count"] for st in prof.values())
    if tot_calls == 0:
        return {"coverage": 0.0, "tool_map": {}}

    p_known = set(prim_schema.get("known_tools") or [])
    p_exec = prim_schema.get("exec_tool")
    p_edit = prim_schema.get("edit_tool")
    p_empty = prim_schema.get("empty_tool")
    p_term = prim_schema.get("term_mode", "plain_text")

    tool_map = {}
    covered_calls = 0

    for name, st in prof.items():
        cnt = st["count"]
        if name in p_known:
            tool_map[name] = {"kind": "identity"}
            covered_calls += cnt
            continue
        last_rate = st["last_count"] / float(max(1, cnt))
        empty_rate = st["empty_count"] / float(max(1, cnt))
        if empty_rate >= 0.85 and p_empty:
            tool_map[name] = {"kind": "rename_empty", "target": p_empty}
            covered_calls += cnt
            continue
        if last_rate >= 0.70 and (empty_rate >= 0.50 or st["n_keys_sum"] / float(max(1, cnt)) <= 1.1):
            if p_term == "plain_text":
                tool_map[name] = {"kind": "drop_tail_stub"}
            elif p_term.startswith("empty_tool:"):
                tool_map[name] = {"kind": "rename_empty", "target": p_term.split(":", 1)[1]}
            elif p_empty:
                tool_map[name] = {"kind": "rename_empty", "target": p_empty}
            else:
                tool_map[name] = {"kind": "drop_tail_stub"}
            covered_calls += cnt
            continue

        roles = _classify_key_roles(st["key_stats"], cnt)
        req_strs = [s for s in roles["str_keys"] if s[4] >= 0.60]
        pk_cand = roles["path_key"]
        pk_freq = (st["key_stats"][pk_cand]["count"] / float(max(1, cnt))) if pk_cand else 0.0

        # 1. Check command/shell execution FIRST only when there is no required file path (`pk_freq < 0.75`, e.g. optional `workdir`)
        if pk_freq < 0.75 and len(req_strs) >= 1 and p_exec is not None:
            k0, ks0, mlen0, _, freq0 = max(req_strs, key=lambda x: (x[1]["sh_meta"] / float(max(1, x[1]["str"])), x[4]))
            sh_rate = ks0["sh_meta"] / float(max(1, ks0["str"]))
            if freq0 >= 0.80 and (sh_rate >= 0.18 or (pk_cand is None and mlen0 >= 18 and len(req_strs) == 1)):
                opt_wd = pk_cand
                if opt_wd is None:
                    for k_other, ks_other in st["key_stats"].items():
                        if k_other == k0:
                            continue
                        if ks_other["abs_path"] / float(max(1, ks_other["str"])) >= 0.30 or ks_other["slash"] / float(max(1, ks_other["str"])) >= 0.50:
                            opt_wd = k_other
                            break
                tool_map[name] = {
                    "kind": "to_exec",
                    "cmd_key": k0,
                    "workdir_key": opt_wd,
                    "target_name": p_exec["name"],
                    "target_cmd_key": p_exec["cmd_key"],
                }
                covered_calls += cnt
                continue

        # 2. Path-anchored file tools (`multiplex`, `view`, `str_replace`, `patch`, `line_edit`, `create`, `search`)
        if roles["path_key"] is not None and p_edit is not None:
            pk = roles["path_key"]
            if roles["enum_key"] is not None:
                tool_map[name] = {
                    "kind": "rename_multiplex",
                    "target_name": p_edit["name"],
                    "src_path_key": pk,
                    "dst_path_key": p_edit["path_key"],
                    "src_enum_key": roles["enum_key"],
                    "dst_enum_key": p_edit.get("enum_key", roles["enum_key"]),
                }
                covered_calls += cnt
                continue
            if len(req_strs) == 0:
                int_ks = roles["int_keys"]
                tool_map[name] = {
                    "kind": "view_to_primary",
                    "src_path_key": pk,
                    "int_keys": int_ks[:2],
                    "src_range_key": roles["range_key"],
                }
                covered_calls += cnt
                continue
            if len(req_strs) == 2:
                k_a, ks_a, mlen_a, nl_a, _ = req_strs[0]
                k_b, ks_b, mlen_b, nl_b, _ = req_strs[1]
                if max(nl_a, nl_b) >= 0.10 or max(mlen_a, mlen_b) >= 32:
                    key_order = list(st["key_orders"].most_common(1)[0][0])
                    ordered_pair = [k for k in key_order if k in (k_a, k_b)]
                    old_src, new_src = (ordered_pair[0], ordered_pair[1]) if len(ordered_pair) == 2 else (k_a, k_b)
                    tool_map[name] = {
                        "kind": "replace_to_primary",
                        "src_path_key": pk,
                        "src_old_key": old_src,
                        "src_new_key": new_src,
                    }
                    covered_calls += cnt
                    continue
            if len(req_strs) == 1:
                k_only, ks_only, mlen_only, nl_only, _ = req_strs[0]
                hunk_rate = (ks_only["hunk"] + ks_only["sr_block"]) / float(max(1, ks_only["str"]))
                star_rate = ks_only["glob_star"] / float(max(1, ks_only["str"]))
                if hunk_rate >= 0.25 and p_exec is not None:
                    tool_map[name] = {
                        "kind": "patch_to_exec",
                        "src_path_key": pk,
                        "src_patch_key": k_only,
                        "target_name": p_exec["name"],
                        "target_cmd_key": p_exec["cmd_key"],
                    }
                    covered_calls += cnt
                    continue
                if len(roles["int_keys"]) >= 1 and p_exec is not None:
                    tool_map[name] = {
                        "kind": "line_edit_to_exec",
                        "src_path_key": pk,
                        "src_text_key": k_only,
                        "int_keys": roles["int_keys"][:2],
                        "target_name": p_exec["name"],
                        "target_cmd_key": p_exec["cmd_key"],
                    }
                    covered_calls += cnt
                    continue
                if nl_only >= 0.15 or mlen_only >= 80:
                    tool_map[name] = {
                        "kind": "create_to_primary",
                        "src_path_key": pk,
                        "src_content_key": k_only,
                    }
                    covered_calls += cnt
                    continue
                if p_exec is not None:
                    tool_map[name] = {
                        "kind": "glob_to_exec" if star_rate >= 0.35 else "search_to_exec",
                        "src_query_key": k_only,
                        "src_path_key": pk,
                        "target_name": p_exec["name"],
                        "target_cmd_key": p_exec["cmd_key"],
                    }
                    covered_calls += cnt
                    continue

        if roles["path_key"] is None and len(req_strs) == 1 and p_exec is not None:
            k_only, ks_only, mlen_only, nl_only, _ = req_strs[0]
            star_rate = ks_only["glob_star"] / float(max(1, ks_only["str"]))
            if star_rate >= 0.35 or (nl_only < 0.05 and mlen_only < 96 and len(roles["int_keys"]) == 0):
                tool_map[name] = {
                    "kind": "glob_to_exec" if star_rate >= 0.35 else "search_to_exec",
                    "src_query_key": k_only,
                    "src_path_key": None,
                    "target_name": p_exec["name"],
                    "target_cmd_key": p_exec["cmd_key"],
                }
                covered_calls += cnt
                continue

    top_dirs = collections.Counter()
    json_tr = 0
    tot_tr = 0
    tr_prefixes = collections.Counter()
    for txt in sub_texts[:80]:
        for m in _RE_ABS_TOP_PATH.finditer(txt[:24576]):
            d1 = m.group(1)
            if d1 not in ("usr", "bin", "etc", "lib", "lib64", "var", "proc", "sys", "dev", "tmp", "opt", "root", "home"):
                top_dirs[d1] += 1
        for raw_tr in _iter_tr_bodies(txt):
            body = raw_tr.strip()
            if not body:
                continue
            tot_tr += 1
            if body.startswith("{") and body.endswith("}"):
                json_tr += 1
            first_ln = body.split("\n", 1)[0]
            if len(first_ln) <= 40 and first_ln.endswith(":"):
                tr_prefixes[first_ln] += 1

    ws_src_top = top_dirs.most_common(1)[0][0] if top_dirs else None
    sub_json_tr_rate = json_tr / float(max(1, tot_tr))
    unwrap_json_tr = (sub_json_tr_rate >= 0.40) and (float(prim_schema.get("json_tr_rate", 0.0)) < 0.10)
    p_pref = set(prim_schema.get("prim_tr_prefixes") or [])
    strip_prefixes = [
        k for k, v in tr_prefixes.items()
        if (v >= max(3, int(0.10 * max(1, tot_tr)))) and (k not in p_pref)
    ]

    return {
        "coverage": float(covered_calls / float(max(1, tot_calls))),
        "tool_map": tool_map,
        "ws_src_top": ws_src_top,
        "unwrap_json_tr": bool(unwrap_json_tr),
        "strip_prefixes": strip_prefixes,
    }


def _unwrap_json_tool_response(body: str) -> str:
    s = body.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return body
    try:
        obj = json.loads(s)
    except Exception:
        return body
    if not isinstance(obj, dict):
        return body
    str_fields = [(k, v) for k, v in obj.items() if isinstance(v, str) and v]
    if not str_fields:
        return ""
    str_fields.sort(key=lambda kv: -len(kv[1]))
    parts = [v for _, v in str_fields[:2]]
    return "\n".join(parts)


def transduce_extra_doc(text: str, prim_schema: dict, sub_tr: dict) -> str | None:
    """Apply zero-hardcoding Structural UST to align a foreign extra session to `prim_schema`."""
    tmap = sub_tr.get("tool_map") or {}
    p_edit = prim_schema.get("edit_tool")
    p_exec = prim_schema.get("exec_tool")
    p_view = prim_schema.get("view_tool")
    p_create = prim_schema.get("create_tool")

    # 1. Strip trailing terminal stub turn if mapped to `drop_tail_stub`
    last_asst = text.rfind(_ASST_HDR)
    if last_asst > 0:
        tail = text[last_asst:]
        tcs_tail = [(s0, s1, b) for s0, s1, b in _iter_tc_spans(tail) if b.startswith("{")]
        if len(tcs_tail) == 1:
            tc_s0, tc_s1, tc_b = tcs_tail[0]
            try:
                tn_last, _ = _unwrap_arguments_obj(json.loads(tc_b))
            except Exception:
                tn_last = None
            if tn_last and tmap.get(tn_last, {}).get("kind") == "drop_tail_stub":
                pre_tc = tail[len(_ASST_HDR):tc_s0].strip()
                t0_i = pre_tc.find("<think>")
                t1_i = pre_tc.find("</think>", t0_i + 7) if t0_i >= 0 else -1
                after_think = (pre_tc[:t0_i] + pre_tc[t1_i + 8:]).strip() if (t0_i >= 0 and t1_i >= 0) else pre_tc
                if after_think:
                    eot_tail = tail.find(_EOT, tc_s1)
                    end_sfx = _EOT if eot_tail >= 0 else ""
                    text = text[:last_asst] + _ASST_HDR + "\n" + pre_tc + end_sfx
                else:
                    text = text[:last_asst].rstrip()

    # 2. Rewrite `<tool_call>` JSON payloads to `prim_schema` (`O(N)` span splicer)
    def _rewrite_tc_body(orig_span: str, raw_j: str) -> str:
        if not raw_j.startswith("{"):
            return orig_span
        try:
            obj = json.loads(raw_j)
        except Exception:
            return orig_span
        name, args = _unwrap_arguments_obj(obj)
        if name is None or args is None:
            return orig_span
        rule = tmap.get(name)
        if rule is None:
            return orig_span
        kind = rule["kind"]
        if kind == "identity":
            if isinstance(obj.get("arguments"), str):
                return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
            return orig_span
        if kind == "rename_empty":
            return "<tool_call>\n" + json.dumps({"name": rule["target"], "arguments": {}}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "to_exec":
            cmd = str(args.get(rule["cmd_key"], ""))
            wd_k = rule.get("workdir_key")
            if wd_k and isinstance(args.get(wd_k), str) and args[wd_k]:
                cmd = f"cd {args[wd_k]} && {cmd}"
            new_obj = {"name": rule["target_name"], "arguments": {rule["target_cmd_key"]: cmd}}
            return "<tool_call>\n" + json.dumps(new_obj, ensure_ascii=False) + "\n</tool_call>"
        if kind == "rename_multiplex":
            new_args = {}
            for k, v in args.items():
                if k == rule["src_enum_key"]:
                    new_args[rule["dst_enum_key"]] = v
                elif k == rule["src_path_key"]:
                    new_args[rule["dst_path_key"]] = v
                else:
                    new_args[k] = v
            return "<tool_call>\n" + json.dumps({"name": rule["target_name"], "arguments": new_args}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "view_to_primary":
            pth = str(args.get(rule["src_path_key"], ""))
            rng_val = None
            if rule.get("src_range_key") and isinstance(args.get(rule["src_range_key"]), list):
                rng_val = args[rule["src_range_key"]]
            elif len(rule.get("int_keys") or []) >= 2:
                k1, k2 = rule["int_keys"][0], rule["int_keys"][1]
                if isinstance(args.get(k1), int) and isinstance(args.get(k2), int):
                    v1, v2 = int(args[k1]), int(args[k2])
                    rng_val = [v1, v2 if v2 >= v1 else v1 + max(1, v2)]
            if p_edit and p_edit.get("mode") == "multiplex" and p_edit.get("view_ev"):
                na = {p_edit["enum_key"]: p_edit["view_ev"], p_edit["path_key"]: pth}
                if rng_val is not None and p_edit.get("range_key"):
                    na[p_edit["range_key"]] = rng_val
                return "<tool_call>\n" + json.dumps({"name": p_edit["name"], "arguments": na}, ensure_ascii=False) + "\n</tool_call>"
            if p_view:
                return "<tool_call>\n" + json.dumps({"name": p_view["name"], "arguments": {p_view["path_key"]: pth}}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "replace_to_primary" and p_edit:
            pth = str(args.get(rule["src_path_key"], ""))
            old_s = str(args.get(rule["src_old_key"], ""))
            new_s = str(args.get(rule["src_new_key"], ""))
            if p_edit.get("mode") == "multiplex" and p_edit.get("replace_ev"):
                na = {
                    p_edit["enum_key"]: p_edit["replace_ev"],
                    p_edit["path_key"]: pth,
                    p_edit["old_key"]: old_s,
                    p_edit["new_key"]: new_s,
                }
                return "<tool_call>\n" + json.dumps({"name": p_edit["name"], "arguments": na}, ensure_ascii=False) + "\n</tool_call>"
            if p_edit.get("mode") == "split":
                na = {p_edit["path_key"]: pth, p_edit["old_key"]: old_s, p_edit["new_key"]: new_s}
                return "<tool_call>\n" + json.dumps({"name": p_edit["name"], "arguments": na}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "create_to_primary":
            pth = str(args.get(rule["src_path_key"], ""))
            cnt_s = str(args.get(rule["src_content_key"], ""))
            if p_edit and p_edit.get("mode") == "multiplex" and p_edit.get("create_ev") and p_edit.get("content_key"):
                na = {
                    p_edit["enum_key"]: p_edit["create_ev"],
                    p_edit["path_key"]: pth,
                    p_edit["content_key"]: cnt_s,
                }
                return "<tool_call>\n" + json.dumps({"name": p_edit["name"], "arguments": na}, ensure_ascii=False) + "\n</tool_call>"
            if p_create:
                na = {p_create["path_key"]: pth, p_create["content_key"]: cnt_s}
                return "<tool_call>\n" + json.dumps({"name": p_create["name"], "arguments": na}, ensure_ascii=False) + "\n</tool_call>"
            if p_exec:
                cmd = f"cat <<'EOF' > {pth}\n{cnt_s}\nEOF"
                return "<tool_call>\n" + json.dumps({"name": p_exec["name"], "arguments": {p_exec["cmd_key"]: cmd}}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "patch_to_exec" and p_exec:
            pth = str(args.get(rule["src_path_key"], ""))
            ptxt = str(args.get(rule["src_patch_key"], ""))
            cmd = f"patch -p0 {pth} <<'EOF'\n{ptxt}\nEOF"
            return "<tool_call>\n" + json.dumps({"name": p_exec["name"], "arguments": {p_exec["cmd_key"]: cmd}}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "line_edit_to_exec" and p_exec:
            pth = str(args.get(rule["src_path_key"], ""))
            txt_s = str(args.get(rule["src_text_key"], ""))
            iks = rule.get("int_keys") or []
            l_info = " ".join(f"{k}={args.get(k)}" for k in iks if k in args)
            cmd = f"python3 -c 'import pathlib; p=pathlib.Path({pth!r})' # {l_info}\ncat <<'EOF'\n{txt_s}\nEOF"
            return "<tool_call>\n" + json.dumps({"name": p_exec["name"], "arguments": {p_exec["cmd_key"]: cmd}}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "search_to_exec" and p_exec:
            q_s = str(args.get(rule["src_query_key"], ""))
            pk = rule.get("src_path_key")
            tgt_dir = str(args.get(pk) or ".") if pk else "."
            cmd = f"grep -rn -- {q_s!r} {tgt_dir}"
            return "<tool_call>\n" + json.dumps({"name": p_exec["name"], "arguments": {p_exec["cmd_key"]: cmd}}, ensure_ascii=False) + "\n</tool_call>"
        if kind == "glob_to_exec" and p_exec:
            q_s = str(args.get(rule["src_query_key"], ""))
            pk = rule.get("src_path_key")
            tgt_dir = str(args.get(pk) or ".") if pk else "."
            cmd = f"find {tgt_dir} -path {q_s!r}"
            return "<tool_call>\n" + json.dumps({"name": p_exec["name"], "arguments": {p_exec["cmd_key"]: cmd}}, ensure_ascii=False) + "\n</tool_call>"
        return orig_span

    if tmap:
        out_parts = []
        last_i = 0
        for s0, s1, raw_j in _iter_tc_spans(text):
            out_parts.append(text[last_i:s0])
            out_parts.append(_rewrite_tc_body(text[s0:s1], raw_j))
            last_i = s1
        if last_i > 0:
            out_parts.append(text[last_i:])
            text = "".join(out_parts)

    # 3. Unwrap JSON `<tool_response>` and strip foreign wrapper prefixes (`O(N)` `str.find` splicer)
    unwrap_tr = bool(sub_tr.get("unwrap_json_tr", False))
    strip_pref = sub_tr.get("strip_prefixes") or []
    if unwrap_tr or strip_pref:
        tr_open = "<tool_response>"
        tr_close = "</tool_response>"
        tr_parts = []
        pos_tr = 0
        while True:
            i0 = text.find(tr_open, pos_tr)
            if i0 < 0:
                break
            i1 = text.find(tr_close, i0 + len(tr_open))
            if i1 < 0:
                break
            tr_parts.append(text[pos_tr:i0])
            b_raw = text[i0 + len(tr_open):i1]
            lead_nl = "\n" if b_raw.startswith("\n") else ""
            tail_nl = "\n" if b_raw.endswith("\n") else ""
            b = b_raw.strip()
            if unwrap_tr:
                b = _unwrap_json_tool_response(b)
            for pf in strip_pref:
                if b.startswith(pf + "\n"):
                    b = b[len(pf) + 1:]
                elif b.startswith(pf + " "):
                    b = b[len(pf) + 1:]
            tr_parts.append(tr_open + lead_nl + b + tail_nl + tr_close)
            pos_tr = i1 + len(tr_close)
        if pos_tr > 0:
            tr_parts.append(text[pos_tr:])
            text = "".join(tr_parts)

    # 4. Normalize foreign top-level workspace root prefix (`/<ws_src_top>/...` -> `/<ws_dst_top>/...`)
    ws_src = sub_tr.get("ws_src_top")
    ws_dst = prim_schema.get("ws_top")
    if ws_src and ws_dst and ws_src != ws_dst and (f"/{ws_src}/" in text):
        ws_pat = sub_tr.get("_ws_pat")
        if ws_pat is None:
            ws_pat = re.compile(rf'(?<=["\s=:(])/{re.escape(ws_src)}/')
            sub_tr["_ws_pat"] = ws_pat
        text = ws_pat.sub(f"/{ws_dst}/", text)
    return text


# ==============================================================================
# 2. Strict Period-1 (`AAA`) / Period-2 (`ABABAB`) AntiLoop & Post-UST DSIR
# ==============================================================================
def truncate_verbatim_tool_loops(
    text: str,
    max_repeats: int = 2,
    max_dup_frac: float = 0.14,
    min_chars_after_trunc: int = 1024,
) -> str | None:
    """Truncate before stuck Period-1 (`AA`), Period-2 (`ABAB`), or `>= max_repeats+1` global `<tool_call>` loops."""
    orig_len = len(text)
    u_pos = text.find(_USER_HDR)
    s_from = u_pos if u_pos >= 0 else 0
    seen_counts = collections.Counter()
    hist = []
    cut_pos = -1

    for s0, _, raw_j in _iter_tc_spans(text, s_from):
        tc_norm = re.sub(r"\s+", " ", raw_j)
        seen_counts[tc_norm] += 1
        is_p1 = (len(hist) >= 1 and hist[-1] == tc_norm)
        is_p2 = (len(hist) >= 3 and hist[-2] == tc_norm and hist[-1] == hist[-3])
        is_glob = (seen_counts[tc_norm] > max_repeats)
        if is_p1 or is_p2 or is_glob:
            asst_start = text.rfind(_ASST_HDR, s_from, s0)
            if asst_start > s_from:
                cut_pos = asst_start
                break
        hist.append(tc_norm)

    min_keep = min(int(min_chars_after_trunc), max(256, orig_len // 2))
    if cut_pos > 0:
        text = text[:cut_pos].rstrip()
        if len(text) < min_keep:
            return None

    rem_tcs = [re.sub(r"\s+", " ", raw_j) for _, _, raw_j in _iter_tc_spans(text, s_from)]
    if not rem_tcs:
        return None if cut_pos > 0 else text
    n_dup = len(rem_tcs) - len(set(rem_tcs))
    if (n_dup / float(len(rem_tcs))) > float(max_dup_frac):
        return None
    return text


def _extract_args_byte_2grams(text: str, bins: int = 2048, max_calls: int = 24) -> np.ndarray:
    vec = np.zeros(bins, dtype=np.float64)
    for ci, (_, _, raw_j) in enumerate(_iter_tc_spans(text)):
        if ci >= max_calls:
            break
        if not raw_j.startswith("{"):
            continue
        try:
            _, args = _unwrap_arguments_obj(json.loads(raw_j))
        except Exception:
            continue
        if not args:
            continue
        b = json.dumps(args, ensure_ascii=False).encode("utf-8", errors="ignore")[:768]
        if len(b) < 2:
            continue
        b0 = np.frombuffer(b[:-1], dtype=np.uint8).astype(np.uint32)
        b1 = np.frombuffer(b[1:], dtype=np.uint8).astype(np.uint32)
        h = ((b0 * 2654435761) ^ (b1 * 2246822519)) % bins
        np.add.at(vec, h, 1.0)
    return vec


def _build_tool_args_bigram_model(texts: list, bins: int = 2048) -> list:
    counts = np.ones(bins, dtype=np.float64) * 0.5
    for txt in texts[:384]:
        if txt and len(txt) >= 256:
            counts += _extract_args_byte_2grams(txt, bins=bins, max_calls=20)
    probs = counts / float(counts.sum())
    return np.log(probs).tolist()


def _score_post_ust_dsir(texts: list, logp_prim: np.ndarray, bins: int = 2048) -> tuple[float, float]:
    """Return `(llr_vs_sub_bg, post_dup_rate)` on transduced + loop-truncated docs."""
    sub_counts = np.ones(bins, dtype=np.float64) * 0.5
    tc_tot = 0
    tc_dup = 0
    for txt in texts:
        sub_counts += _extract_args_byte_2grams(txt, bins=bins, max_calls=20)
        seen = set()
        for _, _, raw_j in _iter_tc_spans(txt):
            tc_tot += 1
            k = re.sub(r"\s+", " ", raw_j)
            if k in seen:
                tc_dup += 1
            else:
                seen.add(k)
    tot_bg = float(sub_counts.sum())
    if tot_bg <= float(bins) * 0.5 + 1.0:
        return -5.0, 1.0
    p_sub = sub_counts / tot_bg
    logp_sub = np.log(p_sub)
    # Cross-entropy score `<p_sub, log p_prim>` (higher = closer to primary `<tool_args>` distribution)
    neg_ce = float(np.sum(p_sub * logp_prim))
    # Also penalize excessive self-concentration (KL(p_sub || p_prim) = sum p_sub (log p_sub - log p_prim))
    neg_kl = -float(np.sum(p_sub * (logp_sub - logp_prim)))
    dup_rate = tc_dup / float(max(1, tc_tot))
    return 0.5 * neg_ce + 0.5 * neg_kl, float(dup_rate)


def build_target_profile(sample_texts: list, all_train_repos: set, res1_train_repos: set, excl_repos: set) -> dict:
    """Compute runtime target schema, Post-UST DSIR reference, and prompt CRC32s strictly from `/data/train`."""
    sys_counts = {}
    sys_hdr_by_h = {}
    n_think = 0
    n_valid = 0
    n_tc_args = 0
    n_empty_args = 0
    prompt_crcs = set()

    clean_samples = []
    for txt in sample_texts:
        if not txt or len(txt) < 256:
            continue
        txt_s = _strip_bos_eos(txt)
        clean_samples.append(txt_s)
        n_valid += 1
        if "<think>" in txt_s:
            n_think += 1
        sh = _extract_sys_header(txt_s)
        if sh:
            h = hashlib.sha1(sh.encode("utf-8", errors="ignore")).hexdigest()[:16]
            sys_counts[h] = sys_counts.get(h, 0) + 1
            sys_hdr_by_h.setdefault(h, sh)
        crc = _extract_user_prompt_crc32(txt_s)
        if crc:
            prompt_crcs.add(int(crc))
        for _, _, raw_j in _iter_tc_spans(txt_s):
            if not raw_j.startswith("{"):
                continue
            try:
                _, a = _unwrap_arguments_obj(json.loads(raw_j))
            except Exception:
                continue
            if a is not None:
                n_tc_args += 1
                if len(a) == 0:
                    n_empty_args += 1

    top_sys_hdr = ""
    sys_hashes = []
    if sys_counts:
        ranked_sys = sorted(sys_counts.items(), key=lambda kv: -kv[1])
        top_sys_hdr = sys_hdr_by_h[ranked_sys[0][0]]
        thr = max(1, int(0.05 * max(1, n_valid)))
        sys_hashes = [h for h, c in ranked_sys if c >= thr]

    prim_schema = _learn_primary_schema(clean_samples)
    dsir_logp = _build_tool_args_bigram_model(clean_samples, bins=2048)

    return {
        "n_valid": int(n_valid),
        "think_rate": float(n_think / max(1, n_valid)),
        "empty_args_rate": float(n_empty_args / max(1, n_tc_args)) if n_tc_args > 0 else 1.0,
        "top_sys_hdr": top_sys_hdr,
        "sys_hashes": sys_hashes,
        "top_tools": list(prim_schema.get("known_tools") or []),
        "prim_schema": prim_schema,
        "dsir_logp": dsir_logp,
        "prim_prompt_crcs": sorted(prompt_crcs),
        "all_train_repos": sorted(str(r).lower() for r in all_train_repos if r),
        "res1_train_repos": sorted(str(r).lower() for r in res1_train_repos if r),
        "excl_repos": sorted(str(r).lower() for r in excl_repos if r),
    }


# ==============================================================================
# 3. Parallel Subset Discovery, Post-UST DSIR Weighting & Streaming Shard Writer
# ==============================================================================
def _iter_gz_lines(path: str, buf_mb: int = 8):
    """Fast gzip line iterator via `pyarrow.input_stream` with `gzip` fallback."""
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip", buffer_size=buf_mb << 20) as st:
            buf = b""
            rd = max(1, buf_mb // 2) << 20
            while True:
                chunk = st.read(rd)
                if not chunk:
                    if buf:
                        yield buf
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines.pop()
                for ln in lines:
                    if ln:
                        yield ln
    except Exception:
        import gzip
        with gzip.open(path, "rb") as f:
            for ln in f:
                if ln:
                    yield ln


def _probe_extra_file(
    path: str,
    target_sys_hashes: set,
    prim_schema: dict,
    dsir_logp: np.ndarray,
    all_train_repos: set,
    res1_train_repos: set,
    min_think_rate: float = 0.25,
    admit_thinkwrap: bool = False,
    max_res1: int = 48,
    max_scan_lines: int = 1600,
    probe_stride: int = 2,
) -> dict:
    """Fast strided runtime compatibility, Structural-UST & Post-UST DSIR probe."""
    n_lines = 0
    n_res1 = 0
    n_think = 0
    n_sys_match = 0
    n_new_repo = 0
    n_rescue_repo = 0
    raw_texts = []
    stride = max(1, int(probe_stride))
    for ln in _iter_gz_lines(path, buf_mb=2):
        n_lines += 1
        if n_lines > max_scan_lines or n_res1 >= max_res1:
            break
        if n_lines >= 240 and n_res1 == 0:
            break
        if (not admit_thinkwrap) and n_res1 >= 14 and (n_think / float(n_res1)) < 0.5 * float(min_think_rate):
            break
        if stride > 1 and ((n_lines - 1) % stride) != 0 and n_lines > 24:
            continue
        head = ln[:512]
        if (b'"resolved": 1' not in head) and (b'"resolved":1' not in head):
            continue
        try:
            row = json.loads(ln)
        except Exception:
            continue
        if row.get("resolved", 0) != 1:
            continue
        txt = row.get("text", "")
        if not txt or len(txt) < 256:
            continue
        txt = _strip_bos_eos(txt)
        n_res1 += 1
        if "<think>" in txt:
            n_think += 1
        sh = _extract_sys_header(txt)
        if sh:
            h = hashlib.sha1(sh.encode("utf-8", errors="ignore")).hexdigest()[:16]
            if h in target_sys_hashes:
                n_sys_match += 1
        rk = str(row.get("repo_key") or "").lower()
        if rk:
            if rk not in all_train_repos:
                n_new_repo += 1
            elif rk not in res1_train_repos:
                n_rescue_repo += 1
        raw_texts.append(txt)

    think_rate = n_think / max(1, n_res1)
    sys_match_rate = n_sys_match / max(1, n_res1)
    novel_rate = (n_new_repo + n_rescue_repo) / max(1, n_res1)
    need_ust = (n_res1 >= 5) and (admit_thinkwrap or think_rate >= float(min_think_rate))
    sub_tr = _build_subset_transducer(raw_texts, prim_schema) if need_ust else {"coverage": 0.0, "tool_map": {}}
    ust_cov = float(sub_tr.get("coverage", 0.0))

    post_texts = []
    if ust_cov >= 0.50:
        for rt in raw_texts:
            td = transduce_extra_doc(rt, prim_schema, sub_tr)
            if td:
                td = truncate_verbatim_tool_loops(td, max_repeats=2, max_dup_frac=0.14, min_chars_after_trunc=768)
                if td:
                    post_texts.append(td)

    if post_texts and dsir_logp.size == 2048:
        dsir_sc, post_dup = _score_post_ust_dsir(post_texts, dsir_logp, bins=2048)
    else:
        dsir_sc, post_dup = -5.0, 1.0

    return {
        "path": path,
        "name": os.path.basename(os.path.dirname(path)),
        "n_res1": int(n_res1),
        "n_post": int(len(post_texts)),
        "think_rate": float(think_rate),
        "sys_match_rate": float(sys_match_rate),
        "ust_coverage": float(ust_cov),
        "dup_tc_rate": float(post_dup),
        "novel_rate": float(novel_rate),
        "dsir_score": float(dsir_sc),
        "sub_tr": sub_tr,
    }


def discover_extra_tiers(
    extra_root: str,
    profile: dict,
    max_workers: int = 8,
    min_ust_cov: float = 0.88,
    max_post_dup_tc: float = 0.14,
    dsir_temp: float = 2.0,
    admit_thinkwrap: bool = False,
):
    """Dynamically discover, transduce, and DSIR-weight all genuine-`<think>` extra subsets."""
    env_cap = int(os.environ.get("NANOTB_CPU_THREADS", "0") or 0)
    if env_cap > 0:
        max_workers = min(max_workers, env_cap)
    cand_paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not cand_paths:
        return [], [], []

    t_sys = set(profile.get("sys_hashes") or [])
    t_think = float(profile.get("think_rate", 0.5))
    prim_schema = profile.get("prim_schema") or {}
    dsir_logp = np.asarray(profile.get("dsir_logp") or [], dtype=np.float64)
    all_repos = set(profile.get("all_train_repos") or [])
    res1_repos = set(profile.get("res1_train_repos") or [])

    min_tr = 0.50 * t_think
    stats = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(cand_paths))) as ex:
        futs = [
            ex.submit(
                _probe_extra_file,
                p,
                t_sys,
                prim_schema,
                dsir_logp,
                all_repos,
                res1_repos,
                min_tr,
                admit_thinkwrap,
            )
            for p in cand_paths
        ]
        for fu in futs:
            try:
                stats.append(fu.result())
            except Exception:
                pass

    admitted = []
    for st in stats:
        st["needs_thinkwrap"] = False
        st["dsir_weight"] = 0.0
        if st["n_res1"] < 5 or st["n_post"] < 3:
            st["tier"] = "reject:low_res1"
            continue
        if st["think_rate"] < 0.50 * t_think:
            if not admit_thinkwrap:
                st["tier"] = "reject:low_think"
                continue
            st["needs_thinkwrap"] = True
        if st["ust_coverage"] < float(min_ust_cov):
            st["tier"] = "reject:ust_cov"
            continue
        if st["dup_tc_rate"] > float(max_post_dup_tc):
            st["tier"] = "reject:high_dup_loop"
            continue
        st["tier"] = "t0" if st["sys_match_rate"] >= 0.50 else "t1"
        admitted.append(st)

    if admitted:
        scores = np.asarray([s["dsir_score"] for s in admitted], dtype=np.float64)
        logits = (scores - float(scores.max())) * float(dsir_temp)
        raw_w = np.exp(np.clip(logits, -20.0, 0.0))
        for i, s in enumerate(admitted):
            clean_mult = max(0.25, (1.0 - float(s["dup_tc_rate"])) ** 2)
            # Mildly boost repo-novel subsets while anchoring on Post-UST `<tool_args>` DSIR
            nov_mult = 0.85 + 0.30 * float(s["novel_rate"])
            raw_w[i] *= clean_mult * nov_mult
        tot_w = float(raw_w.sum())
        for i, s in enumerate(admitted):
            s["dsir_weight"] = float(raw_w[i] / max(1e-12, tot_w))

    t0_list = sorted([s for s in admitted if s["tier"] == "t0"], key=lambda s: -s["dsir_weight"])
    t1_list = sorted([s for s in admitted if s["tier"] == "t1"], key=lambda s: -s["dsir_weight"])
    return [s["path"] for s in t0_list], [s["path"] for s in t1_list], stats


def _retag_continuation_c7_to_c6_1d(
    win_ids: np.ndarray,
    win_cats: np.ndarray,
    canon_lut: np.ndarray | None,
) -> np.ndarray:
    """Demote `cat=7` (`copied_args`) to `cat=6` (`synth_args`) if no matching canonical 2-gram precedes it in-window."""
    if canon_lut is None:
        return win_cats
    n = int(len(win_ids))
    if n < 3 or not np.any(win_cats == 7):
        return win_cats
    out = win_cats.copy()
    c_ids = canon_lut[np.asarray(win_ids, dtype=np.int64)].astype(np.uint32, copy=False)
    bg = (c_ids[:-1] << 16) | c_ids[1:]
    _, first_idx = np.unique(bg, return_index=True)
    is_first = np.zeros(n - 1, dtype=bool)
    is_first[first_idx] = True
    # Position `i` (`1 <= i < n`) has preceding 2-gram `(i-1, i)` = `bg[i-1]`.
    # If `is_first[i-1]` is True, `(c_ids[i-1], c_ids[i])` NEVER appeared earlier in this window!
    c7_pos = np.flatnonzero(out[1:] == 7) + 1
    if c7_pos.size > 0:
        orphan = is_first[c7_pos - 1]
        if np.any(orphan):
            out[c7_pos[orphan]] = 6
    return out


def _encode_and_tag_batch(texts: list, ctok, tagger, demote_empty_args: bool = False):
    """Encode + 9-category pretag a batch of texts -> `(toks_u16, cats_u8, offs_i64)`."""
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)
    env_cap = int(os.environ.get("NANOTB_CPU_THREADS", "0") or 0)
    n_thr = max(1, min(env_cap if env_cap > 0 else 8, len(texts)))
    enc_list = ctok.encode_batch(texts, num_threads=n_thr)
    tok_parts = []
    cat_parts = []
    lens = []
    for ids_body in enc_list:
        if not ids_body or len(ids_body) < 16:
            continue
        n_no_eos = 1 + len(ids_body)
        n_full = n_no_eos + 1
        t_arr = np.empty(n_full, dtype=np.uint16)
        t_arr[0] = bos_id
        t_arr[1:n_no_eos] = ids_body
        t_arr[-1] = eos_id
        cat_arr = tagger.tag_session_slice(
            np.asarray(t_arr[:n_no_eos], dtype=np.int64), 0, n_full, demote_empty_args=demote_empty_args
        )
        tok_parts.append(t_arr)
        cat_parts.append(cat_arr)
        lens.append(n_full)
    if not tok_parts:
        return None
    toks_cat = np.concatenate(tok_parts)
    cats_cat = np.concatenate(cat_parts)
    ends = np.cumsum(np.asarray(lens, dtype=np.int64))
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)
    return toks_cat, cats_cat, offs


def _write_shard_atomic(out_dir: str, tier: str, shard_idx: int, toks: np.ndarray, cats: np.ndarray, offs: np.ndarray):
    stem = os.path.join(out_dir, f"{tier}_{shard_idx:06d}")
    tmp_tok = stem + ".u16.tmp"
    tmp_cat = stem + ".u8.tmp"
    tmp_off = stem + ".offs.tmp.npy"
    toks.tofile(tmp_tok)
    cats.tofile(tmp_cat)
    np.save(tmp_off, offs)
    os.replace(tmp_tok, stem + ".u16")
    os.replace(tmp_cat, stem + ".u8")
    os.replace(tmp_off, stem + ".offs.npy")
    tmp_rdy = stem + ".ready.tmp"
    with open(tmp_rdy, "w", encoding="utf-8") as f:
        json.dump({"n_docs": int(len(offs)), "n_toks": int(len(toks)), "tier": tier, "idx": int(shard_idx)}, f)
    os.replace(tmp_rdy, stem + ".ready")


class _AtomicCounter:
    def __init__(self):
        self._lock = threading.Lock()
        self._val = 0

    def next_if_below(self, limit: int) -> int:
        with self._lock:
            if self._val >= limit:
                return -1
            v = self._val
            self._val += 1
            return v


class _SharedRepoCounter:
    """Thread-safe online per-repo + prompt-CRC32 counter for sqrt-PPS throttling & prompt dedup."""

    def __init__(self, init_prompt_crcs=None):
        self._lock = threading.Lock()
        self._counts = {}
        self._prompt_counts = {int(c): 1 for c in (init_prompt_crcs or [])}

    def allow_and_inc(self, rk: str, prompt_crc: int, repo_pps_cap: int, prompt_cap: int, rng) -> bool:
        with self._lock:
            if prompt_crc and prompt_cap > 0:
                pc = self._prompt_counts.get(prompt_crc, 0)
                if pc >= prompt_cap:
                    return False
            if repo_pps_cap > 0 and rk:
                kc = self._counts.get(rk, 0) + 1
                if kc > repo_pps_cap and float(rng.random()) >= math.sqrt(float(repo_pps_cap) / float(kc)):
                    return False
                self._counts[rk] = kc
            if prompt_crc and prompt_cap > 0:
                self._prompt_counts[prompt_crc] = self._prompt_counts.get(prompt_crc, 0) + 1
            return True


def _file_worker(
    tier: str,
    path: str,
    file_idx: int,
    out_dir: str,
    ctok,
    tagger,
    prim_schema: dict,
    sub_tr: dict,
    exclude_repos: set,
    res1_train_repos: set,
    r2_keep_prob: float,
    sub10_match: bool,
    think_only: bool,
    replace_sys: bool,
    target_sys_hdr: str,
    docs_per_shard: int,
    file_shard_quota: int,
    tier_max_shards: int,
    counter: _AtomicCounter,
    repo_counter: _SharedRepoCounter,
    repo_pps_cap: int,
    prompt_dedup_cap: int,
    py_stride: int,
    stop_ev: threading.Event,
    parent_pid: int,
    seed: int,
    demote_empty_args: bool = False,
):
    """Per-subset streaming UST + AntiLoop + PromptDedup worker writing up to `file_shard_quota` shards."""
    if not os.path.isfile(path) or file_shard_quota <= 0:
        return
    rng = np.random.default_rng(seed + (101 if tier == "t0" else 202) + 37 * file_idx)
    buf_texts = []
    n_seen = 0
    py_seen = 0
    written_by_file = 0

    for ln in _iter_gz_lines(path, buf_mb=8):
        if stop_ev.is_set() or written_by_file >= file_shard_quota:
            break
        n_seen += 1
        if (n_seen & 63) == 0 and parent_pid > 1 and os.getppid() != parent_pid:
            stop_ev.set()
            break
        head = ln[:512]
        if (b'"resolved": 1' not in head) and (b'"resolved":1' not in head):
            continue
        if think_only and (b"<think>" not in ln):
            continue
        try:
            row = json.loads(ln)
        except Exception:
            continue
        rk = str(row.get("repo_key") or "").lower()
        if rk and rk in exclude_repos:
            continue
        if sub10_match and rk:
            if not hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0"):
                continue
        if row.get("resolved", 0) != 1:
            continue
        if r2_keep_prob < 0.999 and rk and (rk in res1_train_repos):
            if float(rng.random()) >= r2_keep_prob:
                continue
        txt = row.get("text", "")
        if not txt or len(txt) < 256:
            continue
        txt = _strip_bos_eos(txt)
        if think_only and ("<think>" not in txt):
            continue
        # Multi-language balance (`py_stride=2`): thin Python-dominant prefixes after initial warm buffer
        if py_stride > 1 and written_by_file >= 1 and _RE_PY_HINT.search(txt[:4096]):
            py_seen += 1
            if (py_seen % py_stride) != 0:
                continue
        p_crc = _extract_user_prompt_crc32(txt)
        if not repo_counter.allow_and_inc(rk, p_crc, repo_pps_cap, prompt_dedup_cap, rng):
            continue

        txt = transduce_extra_doc(txt, prim_schema, sub_tr)
        if not txt or len(txt) < 256:
            continue
        txt = truncate_verbatim_tool_loops(txt, max_repeats=2, max_dup_frac=0.14, min_chars_after_trunc=1024)
        if not txt or len(txt) < 256:
            continue
        if replace_sys and target_sys_hdr:
            txt = _replace_sys_header(txt, target_sys_hdr)
        buf_texts.append(txt)
        if len(buf_texts) >= docs_per_shard:
            try:
                if shutil.disk_usage(out_dir).free < (16 << 30):
                    stop_ev.set()
                    buf_texts.clear()
                    break
            except OSError:
                pass
            sh_id = counter.next_if_below(tier_max_shards)
            if sh_id < 0:
                buf_texts.clear()
                break
            if len(buf_texts) > 1:
                perm = rng.permutation(len(buf_texts))
                buf_texts = [buf_texts[int(i)] for i in perm]
            packed = _encode_and_tag_batch(buf_texts, ctok, tagger, demote_empty_args=demote_empty_args)
            buf_texts.clear()
            if packed is not None:
                _write_shard_atomic(out_dir, tier, sh_id, *packed)
                written_by_file += 1

    if buf_texts and (not stop_ev.is_set()) and written_by_file < file_shard_quota:
        sh_id = counter.next_if_below(tier_max_shards)
        if sh_id >= 0:
            packed = _encode_and_tag_batch(buf_texts, ctok, tagger, demote_empty_args=demote_empty_args)
            if packed is not None:
                _write_shard_atomic(out_dir, tier, sh_id, *packed)


class ExtraShardPool:
    """Lock-free rank-local reader over atomic `(t0_*, t1_*)` DSIR-proportioned shards."""

    def __init__(
        self,
        shard_dir: str,
        rank: int,
        world: int,
        bos_id: int,
        eos_id: int,
        seed: int = 0,
        canon_lut: np.ndarray | None = None,
    ):
        self.shard_dir = shard_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.canon_lut = canon_lut
        self.rng = np.random.default_rng((int(seed), 8811 + int(rank)))
        self._state = {
            "t0": {"shards": [], "known": set(), "queue": [], "toks": None, "cats": None, "offs": None, "doc_order": [], "doc_pos": 0, "scan_t": 0.0},
            "t1": {"shards": [], "known": set(), "queue": [], "toks": None, "cats": None, "offs": None, "doc_order": [], "doc_pos": 0, "scan_t": 0.0},
        }
        self.bins_served = {"t0": 0, "t1": 0}

    def _refresh(self, tier: str):
        st = self._state[tier]
        now = time.perf_counter()
        if now - st["scan_t"] < 1.5 and st["shards"]:
            return
        st["scan_t"] = now
        if not os.path.isdir(self.shard_dir):
            return
        found = sorted(glob.glob(os.path.join(self.shard_dir, f"{tier}_*.ready")))
        if len(found) > len(st["shards"]):
            all_stems = [p[:-len(".ready")] for p in found]
            new_stems = [s for s in all_stems if s not in st["known"]]
            st["shards"] = all_stems
            if new_stems:
                st["known"].update(new_stems)
                if len(new_stems) > 1:
                    perm = self.rng.permutation(len(new_stems))
                    new_stems = [new_stems[int(i)] for i in perm]
                st["queue"] = new_stems + st["queue"]

    def _load_next_shard(self, tier: str) -> bool:
        st = self._state[tier]
        self._refresh(tier)
        if not st["shards"]:
            return False
        if not st["queue"]:
            perm = self.rng.permutation(len(st["shards"]))
            st["queue"] = [st["shards"][int(i)] for i in perm]
        stem = st["queue"].pop(0)
        try:
            offs = np.load(stem + ".offs.npy")
            n_toks = int(offs[-1, 1]) if len(offs) > 0 else 0
            if n_toks <= 0:
                return False
            toks = np.memmap(stem + ".u16", dtype=np.uint16, mode="r", shape=(n_toks,))
            cats = np.memmap(stem + ".u8", dtype=np.uint8, mode="r", shape=(n_toks,))
        except Exception:
            return False
        mine = [i for i in range(len(offs)) if (i % self.world) == self.rank]
        if not mine:
            mine = list(range(len(offs)))
        if len(mine) > 1:
            self.rng.shuffle(mine)
        for k_mm in ("toks", "cats"):
            old_mm = st.get(k_mm)
            if old_mm is not None and hasattr(old_mm, "_mmap") and old_mm._mmap is not None:
                try:
                    old_mm._mmap.close()
                except Exception:
                    pass
            st[k_mm] = None
        st["toks"] = toks
        st["cats"] = cats
        st["offs"] = offs
        st["doc_order"] = mine
        st["doc_pos"] = 0
        return True

    def shard_counts(self) -> tuple[int, int]:
        return len(self._state["t0"]["shards"]), len(self._state["t1"]["shards"])

    def sample_bin(self, tier: str, T: int):
        """Pack one `T`-token bin `(ids, cats, elig_tgt)` from `tier`, or return `None` if no shard is ready yet."""
        st = self._state[tier]
        if st["toks"] is None or st["doc_pos"] >= len(st["doc_order"]):
            if not self._load_next_shard(tier):
                return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        attempts = 0
        while pos < T and attempts < 64:
            attempts += 1
            if st["doc_pos"] >= len(st["doc_order"]):
                if not self._load_next_shard(tier):
                    break
            d_idx = st["doc_order"][st["doc_pos"]]
            st["doc_pos"] += 1
            slo, shi = int(st["offs"][d_idx, 0]), int(st["offs"][d_idx, 1])
            L = shi - slo
            if L <= 2:
                continue
            rem = T - pos
            if L <= rem:
                ids[pos:pos + L] = st["toks"][slo:shi]
                cats[pos:pos + L] = st["cats"][slo:shi]
                elig_tgt[pos + 1:pos + L] = True
                pos += L
            else:
                if pos == 0:
                    max_off = L - T
                    if max_off > 0:
                        c_doc = np.asarray(st["cats"][slo:shi], dtype=np.uint8)
                        arg_ps = np.empty(L + 1, dtype=np.int32)
                        arg_ps[0] = 0
                        np.cumsum(((c_doc == 6) | (c_doc == 7) | (c_doc == 9)).astype(np.int32), out=arg_ps[1:])
                        step_w = max(64, T // 2)
                        jit = int(self.rng.integers(0, min(step_w, max_off) + 1)) if max_off >= 2 else 0
                        cands = [0]
                        for s_o in range(jit, max_off, step_w):
                            if s_o > cands[-1]:
                                cands.append(s_o)
                        if max_off > cands[-1]:
                            cands.append(max_off)
                        scs = [max(0, int(arg_ps[co + T] - arg_ps[co])) for co in cands]
                        mean_sc = sum(scs) / float(len(scs))
                        fl_w = 0.15 * max(1.0, mean_sc)
                        ws = [float(sc) + fl_w for sc in scs]
                        tot_w = sum(ws)
                        u_w = float(self.rng.random()) * tot_w
                        acc_w = 0.0
                        off = cands[-1]
                        for co, w_i in zip(cands, ws):
                            acc_w += w_i
                            if u_w <= acc_w:
                                off = int(co)
                                break
                    else:
                        off = 0
                    w_ids = np.asarray(st["toks"][slo + off:slo + off + T], dtype=np.int64)
                    w_cats = np.asarray(st["cats"][slo + off:slo + off + T], dtype=np.uint8)
                    if off > 0 and self.canon_lut is not None:
                        w_cats = _retag_continuation_c7_to_c6_1d(w_ids, w_cats, self.canon_lut)
                    ids[0:T] = w_ids
                    cats[0:T] = w_cats
                    elig_tgt[1:T] = True
                    pos = T
                else:
                    ids[pos:T] = st["toks"][slo:slo + rem]
                    cats[pos:T] = st["cats"][slo:slo + rem]
                    if rem > 1:
                        elig_tgt[pos + 1:T] = True
                    pos = T
        if pos < max(32, T // 8):
            return None
        if pos < T:
            ids[pos:T] = self.eos_id
        self.bins_served[tier] += 1
        return ids, cats, elig_tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--auto_discover_dir", type=str, default="")
    ap.add_argument("--target_profile_json", type=str, default="")
    ap.add_argument("--docs_per_shard", type=int, default=192)
    ap.add_argument("--max_shards_t0", type=int, default=72)
    ap.add_argument("--max_shards_t1", type=int, default=48)
    ap.add_argument("--t0_r2_keep", type=float, default=1.0)
    ap.add_argument("--t1_r2_keep", type=float, default=0.35)
    ap.add_argument("--repo_pps_cap", type=int, default=8)
    ap.add_argument("--prompt_dedup_cap", type=int, default=2)
    ap.add_argument("--py_stride", type=int, default=2)
    ap.add_argument("--sub10_match", type=int, default=0)
    ap.add_argument("--parent_pid", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import model as M
    import train as TMOD

    os.makedirs(args.out_dir, exist_ok=True)
    t0_start = time.perf_counter()
    profile = {}
    if args.target_profile_json and os.path.isfile(args.target_profile_json):
        with open(args.target_profile_json, "r", encoding="utf-8") as f:
            profile = json.load(f)

    excl = set(str(r).lower() for r in (profile.get("excl_repos") or []) if r)
    res1_train_repos = set(str(r).lower() for r in (profile.get("res1_train_repos") or []) if r)
    prim_schema = profile.get("prim_schema") or {}
    target_sys_hdr = str(profile.get("top_sys_hdr") or "")
    think_only = bool(float(profile.get("think_rate", 0.5)) >= 0.5)
    # Keep empty `{}` args supervised (`demote_empty_args=False` won `-2.91 mBPB` copy in nanotb/390)
    demote_empty_args = False
    prim_crcs = profile.get("prim_prompt_crcs") or []

    t0_paths, t1_paths, disc_stats = discover_extra_tiers(args.auto_discover_dir, profile)
    st_by_path = {st["path"]: st for st in disc_stats}
    dt_disc = time.perf_counter() - t0_start
    print(
        f"[extra_stream] ust_dsir_discover dt={dt_disc:.2f}s cand={len(disc_stats)} "
        f"admitted={len(t0_paths)+len(t1_paths)} "
        f"t0={[os.path.basename(os.path.dirname(p)) for p in t0_paths]} "
        f"t1={[os.path.basename(os.path.dirname(p)) for p in t1_paths]} "
        f"excl={len(excl)} sub10={int(args.sub10_match)} py_stride={int(args.py_stride)}",
        flush=True,
    )
    for st in sorted(disc_stats, key=lambda x: x["name"]):
        print(
            f"  [disc] {st['name']:6s} -> {st.get('tier','?'):18s} "
            f"res1={st['n_res1']:2d} think={st['think_rate']:.2f} "
            f"sys={st['sys_match_rate']:.2f} ust_cov={st['ust_coverage']:.2f} "
            f"post_dup={st['dup_tc_rate']:.2f} dsir={st['dsir_score']:.3f} w={st.get('dsir_weight',0.0):.3f}",
            flush=True,
        )
    if not t0_paths and not t1_paths:
        return

    ctok = M.CopyTikTok.load(args.tok_path)
    tagger = TMOD.ToolArgsTokenTagger(ctok)
    stop_ev = threading.Event()
    c_t0 = _AtomicCounter()
    c_t1 = _AtomicCounter()
    repo_counter = _SharedRepoCounter(init_prompt_crcs=prim_crcs)

    def _alloc_quotas(paths: list, max_sh: int) -> list[int]:
        if not paths or max_sh <= 0:
            return []
        ws = np.asarray([max(1e-4, float(st_by_path[p].get("dsir_weight", 0.01))) for p in paths], dtype=np.float64)
        ws = ws / float(ws.sum())
        # Give every admitted subset at least 1 shard and allocate remaining quota by Post-UST DSIR weight
        quotas = [max(1, int(round(float(max_sh) * float(w) * 1.15))) for w in ws]
        return quotas

    q_t0 = _alloc_quotas(t0_paths, int(args.max_shards_t0))
    q_t1 = _alloc_quotas(t1_paths, int(args.max_shards_t1))

    threads = []
    for fi, (p, fq) in enumerate(zip(t0_paths, q_t0)):
        threads.append(threading.Thread(
            target=_file_worker,
            args=(
                "t0", p, fi, args.out_dir, ctok, tagger, prim_schema, st_by_path[p]["sub_tr"],
                excl, res1_train_repos, float(args.t0_r2_keep), bool(args.sub10_match), think_only,
                False, "", int(args.docs_per_shard), int(fq), int(args.max_shards_t0), c_t0,
                repo_counter, int(args.repo_pps_cap), int(args.prompt_dedup_cap), int(args.py_stride),
                stop_ev, int(args.parent_pid), int(args.seed), demote_empty_args,
            ),
            daemon=True,
        ))
    for fi, (p, fq) in enumerate(zip(t1_paths, q_t1)):
        threads.append(threading.Thread(
            target=_file_worker,
            args=(
                "t1", p, fi, args.out_dir, ctok, tagger, prim_schema, st_by_path[p]["sub_tr"],
                excl, res1_train_repos, float(args.t1_r2_keep), bool(args.sub10_match), think_only,
                True, target_sys_hdr, int(args.docs_per_shard), int(fq), int(args.max_shards_t1), c_t1,
                repo_counter, int(args.repo_pps_cap), int(args.prompt_dedup_cap), int(args.py_stride),
                stop_ev, int(args.parent_pid), int(args.seed), demote_empty_args,
            ),
            daemon=True,
        ))
    for th in threads:
        th.start()
    for th in threads:
        th.join()


if __name__ == "__main__":
    main()
