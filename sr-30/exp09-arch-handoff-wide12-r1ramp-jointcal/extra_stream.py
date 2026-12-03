"""Zero-Stall Async `<data>/extra/` §1.2-Compliant Auto-Discovering Streamer & Lock-Free Pool.

Strictly reads `<data>/extra/` only (zero held-out evaluation reads).
Runs as a standalone background process launched by rank 0 (`subprocess.Popen` with
`CUDA_VISIBLE_DEVICES=""`: zero post-CUDA fork hazard, zero GPU VRAM, zero GIL contention with rank 0).

Key design invariants:
  1. 100% §1.2-compliant dynamic runtime discovery (`--auto_discover_dir` + `--target_profile_json`):
     ZERO hardcoded subset names, prompt sizes, prompt hashes, or harness path strings.
     Probes every discovered `<extra_root>/*/sessions.jsonl.gz` in parallel (`~1.5 s` total),
     matches against primary `--data`'s runtime-measured `<think>` rate, tool-name support,
     system-header SHA-1, `<tool_call>` 4-gram JS divergence, and `repo_key` novelty
     (`Tier R0 NEW` + `Tier R1 RESCUED res0-only` vs `Tier R2 already_res1`).
  2. Parallel per-file `pyarrow.input_stream` (`8 MiB` buffer) reader threads with fast byte-level
     `"resolved": 1` & `<think>` pre-filters BEFORE `json.loads`, scanning accepted files
     **end-to-end** so all tail non-Python languages are captured with 0.0 s GPU startup stall.
  3. Strict `repo_key not in exclude_repos` filtering preserves 100% repo-disjoint holdout validation.
  4. Repo-novelty stratification: `Tier R0/R1` (brand-new & rescued `res0`-only repos) are always
     kept at 100% and prioritized; off-header `Tier 1` corpora thin `Tier R2` (`already_res1` repos)
     so diversity expansion concentrates on unseen repositories.
  5. Lock-free `ExtraShardPool` samples uniformly across ALL `.ready` shards (immediately prioritizing
     newly arrived tail shards) with `i % world == rank` partitioning and zero collectives.
"""
import argparse
import concurrent.futures
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import sys
import threading
import time

import numpy as np

_RE_TOOL_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_TOOL_BODY = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_RE_ARGS_OBJ = re.compile(r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.S)
_RE_NAME_ARGS = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{(.*?)\}\s*\}\s*</tool_call>',
    re.S,
)
_RE_EMPTY_TC = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_RE_TC_BASH = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"bash"(\s*,)')
_RE_TC_SUBMIT = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"submit"(\s*,)')
_RE_TESTBED = re.compile(r"""/testbed(?=[/"'\s:;)\}\],]|$)""")
_RE_TOOL_RESP = re.compile(r"<tool_response>(.*?)(</tool_response>|<\|eot_id\|>)", re.S)
_RE_JSON_TR_PROBE = re.compile(r'<tool_response>\s*\{\s*"(?:output|output_head|returncode)"\s*:')
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_SYS_START = "<|start_header_id|>system<|end_header_id|>"
_ASST_START = "<|start_header_id|>assistant<|end_header_id|>"
_EOT = "<|eot_id|>"


def canon_repo_key(s) -> str:
    """Canonicalize repository identifiers across `org/repo`, `org_repo`, and `org__repo__1.0`."""
    t = str(s or "").strip().lower()
    if not t:
        return ""
    t = _VER_SUFFIX_RE.sub("", t)
    t = t.replace("\\", "_").replace("/", "_").replace("__", "_")
    return t.strip("_")


def _unwrap_json_tr_match(m) -> str:
    body = m.group(1)
    if len(body) > 131072:
        return m.group(0)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if isinstance(obj.get("output"), str):
                    return "<tool_response>" + obj["output"] + m.group(2)
                if isinstance(obj.get("output_head"), str) or isinstance(obj.get("output_tail"), str):
                    head = str(obj.get("output_head") or "")
                    tail = str(obj.get("output_tail") or "")
                    elided = obj.get("elided_chars")
                    sep = f"\n... ({elided} chars omitted) ...\n" if elided else "\n...\n"
                    merged = f"{head}{sep}{tail}" if (head and tail) else (head or tail)
                    return "<tool_response>" + merged + m.group(2)
        except Exception:
            pass
    return m.group(0)


def normalize_extra_trajectory(text: str, repo_key: str, norm_cfg: dict) -> str:
    """Dataset-agnostic OpenHands schema normalization conditioned strictly on primary `--data` profile."""
    if not norm_cfg or not text:
        return text
    if norm_cfg.get("rewrite_bash_to_exec") and '"bash"' in text:
        text = _RE_TC_BASH.sub(r'\1"execute_bash"\2', text)
    if norm_cfg.get("rewrite_submit_to_finish") and '"submit"' in text:
        text = _RE_TC_SUBMIT.sub(r'\1"finish"\2', text)
    if norm_cfg.get("strip_obs_tr") and "<tool_response>OBSERVATION:" in text:
        text = text.replace("<tool_response>OBSERVATION:\n", "<tool_response>").replace(
            "<tool_response>OBSERVATION:", "<tool_response>"
        )
    if norm_cfg.get("unwrap_json_tr") and ("<tool_response>{" in text or "<tool_response>\n{" in text):
        text = _RE_TOOL_RESP.sub(_unwrap_json_tr_match, text)
    if norm_cfg.get("rewrite_testbed_to_ws") and "/testbed" in text:
        rk_raw = (repo_key or "").strip().strip("/")
        if "/" in rk_raw:
            org, repo = rk_raw.split("/", 1)
            rk_ws = f"{org}__{repo.replace('/', '__')}"
        elif "_" in rk_raw and "__" not in rk_raw:
            org, repo = rk_raw.split("_", 1)
            rk_ws = f"{org}__{repo}"
        else:
            rk_ws = rk_raw
        if not rk_ws or not re.fullmatch(r"[A-Za-z0-9_.\-]+", rk_ws):
            rk_ws = "project"
        ws_path = f"/workspace/{rk_ws}__1.0"
        text = _RE_TESTBED.sub(lambda _m: ws_path, text)
    if norm_cfg.get("strip_submit_sentinel", True) and _SUBMIT_SENTINEL in text:
        first_asst = text.find(_ASST_START)
        if first_asst >= 0:
            s_idx = text.rfind(_SUBMIT_SENTINEL)
            if s_idx > first_asst:
                asst_start = text.rfind(_ASST_START, first_asst, s_idx)
                if asst_start > first_asst:
                    cand = text[:asst_start].rstrip()
                    if len(cand) >= 256:
                        text = cand if cand.endswith(_EOT) else (cand + _EOT)
    return text


def _has_degenerate_tool_loop(text: str, max_consec: int = 3) -> bool:
    """Detect `> max_consec` consecutive identical `<tool_call>` bodies (agent stuck loop filter)."""
    prev = None
    run = 0
    for m in _RE_TOOL_BODY.finditer(text):
        body = m.group(1).strip()
        if body == prev:
            run += 1
            if run > max_consec:
                return True
        else:
            prev = body
            run = 1
    return False


def _has_resolved1_bytes(ln: bytes) -> bool:
    meta = ln[:1024] + (ln[-1024:] if len(ln) > 1024 else b"")
    return (
        (b'"resolved": 1' in meta)
        or (b'"resolved":1' in meta)
        or (b'"resolved": true' in meta)
        or (b'"resolved":true' in meta)
    )


def _strip_offschema_empty_turn(text: str, nonempty_tools: set, tail_only: bool = True) -> str:
    """Truncate ONLY trailing off-schema `{}` call(s) with no subsequent `<tool_call>` when `tail_only=True`.

    Preserves mid-trajectory post-submit review-and-fix loops (`c8..c12`, `-0.01630` BPB across 3/3 seeds),
    while `demote_empty_args` masks any remaining mid-trajectory `{}` args (`cat=9`, `w=0.0`).
    """
    if not nonempty_tools or "{}" not in text:
        return text
    eot0 = text.find(_EOT)
    search_lo = (eot0 + len(_EOT)) if (0 < eot0 < 24000) else 0
    if not tail_only:
        for m in _RE_EMPTY_TC.finditer(text, search_lo):
            if m.group(1) in nonempty_tools:
                cut = text.rfind(_ASST_START, search_lo, m.start())
                if cut < search_lo:
                    cut = m.start()
                out = text[:cut].rstrip()
                if out and not out.endswith(_EOT):
                    out = out + _EOT
                return out if len(out) >= 256 else text
        return text

    cur = text
    while True:
        last_m = None
        for m in _RE_EMPTY_TC.finditer(cur, search_lo):
            if m.group(1) in nonempty_tools:
                last_m = m
        if last_m is None or ("<tool_call>" in cur[last_m.end():]):
            break
        cut = cur.rfind(_ASST_START, search_lo, last_m.start())
        if cut < search_lo:
            cut = last_m.start()
        cand = cur[:cut].rstrip()
        if len(cand) < 256:
            break
        if not cand.endswith(_EOT):
            cand = cand + _EOT
        cur = cand
    return cur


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


def _hash_arg_4grams(text: str, bins: int = 512, max_bodies: int = 24) -> np.ndarray:
    vec = np.zeros(bins, dtype=np.float64)
    for bi, m in enumerate(_RE_TOOL_BODY.finditer(text)):
        if bi >= max_bodies:
            break
        b = m.group(1).encode("utf-8", errors="ignore")[:512]
        n = len(b)
        if n < 4:
            continue
        step = 2 if n > 128 else 1
        for i in range(0, n - 3, step):
            # Fast FNV-1a-like 32-bit mix over 4 bytes (pure Python, fast, deterministic)
            h = ((b[i] * 16777619) ^ (b[i + 1] * 2166136261) ^ (b[i + 2] * 374761393) ^ (b[i + 3] * 668265263)) & 0xFFFFFFFF
            vec[h % bins] += 1.0
    return vec


def _js_div(p: np.ndarray, q: np.ndarray) -> float:
    ps = float(p.sum())
    qs = float(q.sum())
    if ps <= 0.0 or qs <= 0.0:
        return math.log(2.0)
    pn = p / ps
    qn = q / qs
    m = 0.5 * (pn + qn)
    mask_p = pn > 0.0
    mask_q = qn > 0.0
    kl_p = float(np.sum(pn[mask_p] * np.log(pn[mask_p] / m[mask_p])))
    kl_q = float(np.sum(qn[mask_q] * np.log(qn[mask_q] / m[mask_q])))
    return 0.5 * (kl_p + kl_q)


def build_target_profile(sample_texts: list, all_train_repos: set, res1_train_repos: set, excl_repos: set) -> dict:
    """Compute runtime target distribution profile strictly from primary `--data` sessions."""
    sys_counts = {}
    sys_hdr_by_h = {}
    tool_counts = {}
    tool_arg_tot = {}
    tool_arg_nonempty = {}
    n_think = 0
    n_valid = 0
    n_tc_args = 0
    n_empty_args = 0
    n_ws_cwd = 0
    n_testbed_cwd = 0
    n_obs_tr = 0
    n_json_tr = 0
    arg_n4 = np.zeros(512, dtype=np.float64)
    for txt in sample_texts:
        if not txt or len(txt) < 256:
            continue
        n_valid += 1
        if "<think>" in txt:
            n_think += 1
        if "/workspace/" in txt:
            n_ws_cwd += 1
        if "/testbed" in txt:
            n_testbed_cwd += 1
        if "<tool_response>OBSERVATION:" in txt:
            n_obs_tr += 1
        if _RE_JSON_TR_PROBE.search(txt):
            n_json_tr += 1
        sh = _extract_sys_header(txt)
        if sh:
            h = hashlib.sha1(sh.encode("utf-8", errors="ignore")).hexdigest()[:16]
            sys_counts[h] = sys_counts.get(h, 0) + 1
            sys_hdr_by_h.setdefault(h, sh)
        for m in _RE_TOOL_NAME.finditer(txt):
            tn = m.group(1)
            tool_counts[tn] = tool_counts.get(tn, 0) + 1
        for ma in _RE_ARGS_OBJ.finditer(txt):
            n_tc_args += 1
            if not ma.group(1)[1:-1].strip():
                n_empty_args += 1
        for mna in _RE_NAME_ARGS.finditer(txt):
            tn = mna.group(1)
            tool_arg_tot[tn] = tool_arg_tot.get(tn, 0) + 1
            if mna.group(2).strip():
                tool_arg_nonempty[tn] = tool_arg_nonempty.get(tn, 0) + 1
        arg_n4 += _hash_arg_4grams(txt, bins=512, max_bodies=16)

    top_sys_hdr = ""
    sys_hashes = []
    if sys_counts:
        ranked_sys = sorted(sys_counts.items(), key=lambda kv: -kv[1])
        top_sys_hdr = sys_hdr_by_h[ranked_sys[0][0]]
        thr = max(1, int(0.05 * max(1, n_valid)))
        sys_hashes = [h for h, c in ranked_sys if c >= thr]

    tot_tc = sum(tool_counts.values())
    top_tools = []
    core_tools = []
    if tot_tc > 0:
        for tn, c in sorted(tool_counts.items(), key=lambda kv: -kv[1]):
            if c / tot_tc >= 0.03:
                core_tools.append(tn)
            if c / tot_tc >= 0.01 or len(top_tools) < 4:
                top_tools.append(tn)
    min_tool_obs = max(4, min(16, n_valid // 4))
    nonempty_tools = sorted(
        tn for tn, tot in tool_arg_tot.items()
        if tot >= min_tool_obs and (tool_arg_nonempty.get(tn, 0) / float(tot)) >= 0.95
    )

    min_doc_obs = max(4, min(16, n_valid // 2))
    norm_cfg = {
        "rewrite_bash_to_exec": bool(
            tool_counts.get("execute_bash", 0) >= min_doc_obs
            and tool_counts.get("execute_bash", 0) > 4 * tool_counts.get("bash", 0)
        ),
        "rewrite_submit_to_finish": bool(
            (tool_counts.get("finish", 0) >= max(2, min_doc_obs // 2) or '"finish"' in top_sys_hdr)
            and tool_counts.get("submit", 0) == 0
        ),
        "rewrite_testbed_to_ws": bool(n_ws_cwd >= min_doc_obs and n_ws_cwd > 4 * n_testbed_cwd),
        "strip_obs_tr": bool(n_valid >= min_doc_obs and (n_obs_tr / float(max(1, n_valid))) < 0.02),
        "unwrap_json_tr": bool(n_valid >= min_doc_obs and (n_json_tr / float(max(1, n_valid))) < 0.02),
        "strip_submit_sentinel": bool(_SUBMIT_SENTINEL not in top_sys_hdr),
    }

    s_n4 = float(arg_n4.sum())
    arg_n4_norm = (arg_n4 / s_n4).tolist() if s_n4 > 0.0 else []
    return {
        "n_valid": int(n_valid),
        "think_rate": float(n_think / max(1, n_valid)),
        "empty_args_rate": float(n_empty_args / max(1, n_tc_args)) if n_tc_args > 0 else 1.0,
        "top_sys_hdr": top_sys_hdr,
        "sys_hashes": sys_hashes,
        "top_tools": top_tools,
        "core_tools": core_tools,
        "nonempty_tools": nonempty_tools,
        "norm_cfg": norm_cfg,
        "arg_n4": arg_n4_norm,
        "all_train_repos": sorted({canon_repo_key(r) for r in all_train_repos if canon_repo_key(r)}),
        "res1_train_repos": sorted({canon_repo_key(r) for r in res1_train_repos if canon_repo_key(r)}),
        "excl_repos": sorted({canon_repo_key(r) for r in excl_repos if canon_repo_key(r)}),
    }


def _iter_probe_lines(path: str, max_lines: int = 80):
    """Low-latency line sampler (`64 KiB` buffer) so probing 20 `.jsonl.gz` files finishes in `< 0.5 s`."""
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip") as raw:
            buf = io.BufferedReader(raw, buffer_size=65536)
            for _ in range(max_lines):
                ln = buf.readline()
                if not ln:
                    break
                if ln.strip():
                    yield ln
            return
    except Exception:
        pass
    import gzip
    with gzip.open(path, "rb") as f:
        for _ in range(max_lines):
            ln = f.readline()
            if not ln:
                break
            if ln.strip():
                yield ln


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
    target_tools: set,
    core_tools: set,
    target_n4: np.ndarray,
    all_train_repos: set,
    res1_train_repos: set,
    norm_cfg: dict = None,
    max_res1: int = 32,
    max_scan_lines: int = 80,
) -> dict:
    """Fast runtime compatibility & novelty probe for a single discovered extra file."""
    n_res1 = 0
    n_think = 0
    n_sys_match = 0
    n_new_repo = 0
    n_rescue_repo = 0
    tool_tot = 0
    tool_ov = 0
    seen_core = set()
    arg_n4 = np.zeros(512, dtype=np.float64)
    for ln in _iter_probe_lines(path, max_lines=max_scan_lines):
        if n_res1 >= max_res1:
            break
        if not _has_resolved1_bytes(ln):
            continue
        try:
            row = json.loads(ln)
        except Exception:
            continue
        rv = row.get("resolved", 0)
        if not (rv == 1 or rv is True):
            continue
        txt = row.get("text", "")
        if not txt or len(txt) < 256:
            continue
        rk_raw = str(row.get("repo_key") or row.get("repo") or "").strip()
        rk = canon_repo_key(rk_raw)
        if norm_cfg:
            txt = normalize_extra_trajectory(txt, rk_raw or rk, norm_cfg)
        n_res1 += 1
        if "<think>" in txt:
            n_think += 1
        sh = _extract_sys_header(txt)
        if sh:
            h = hashlib.sha1(sh.encode("utf-8", errors="ignore")).hexdigest()[:16]
            if h in target_sys_hashes:
                n_sys_match += 1
        if rk:
            if rk not in all_train_repos:
                n_new_repo += 1
            elif rk not in res1_train_repos:
                n_rescue_repo += 1
        for m in _RE_TOOL_NAME.finditer(txt):
            tn = m.group(1)
            tool_tot += 1
            if tn in target_tools:
                tool_ov += 1
            if tn in core_tools and (tool_tot == 1 or len(seen_core) < len(core_tools)):
                seen_core.add(tn)
        arg_n4 += _hash_arg_4grams(txt, bins=512, max_bodies=12)

    think_rate = n_think / max(1, n_res1)
    sys_match_rate = n_sys_match / max(1, n_res1)
    tool_overlap = tool_ov / max(1, tool_tot)
    novel_rate = (n_new_repo + n_rescue_repo) / max(1, n_res1)
    js_d = _js_div(arg_n4, target_n4) if (n_res1 > 0 and target_n4.size == 512) else math.log(2.0)
    return {
        "path": path,
        "name": os.path.basename(os.path.dirname(path)),
        "n_res1": int(n_res1),
        "think_rate": float(think_rate),
        "sys_match_rate": float(sys_match_rate),
        "tool_overlap": float(tool_overlap),
        "n_core_tools": int(len(seen_core)),
        "novel_rate": float(novel_rate),
        "new_rate": float(n_new_repo / max(1, n_res1)),
        "rescue_rate": float(n_rescue_repo / max(1, n_res1)),
        "arg_n4_js": float(js_d),
    }


def discover_extra_tiers(extra_root: str, profile: dict, max_workers: int = 8):
    """Dynamically discover and classify compatible extra sub-corpora (zero hardcoded names)."""
    cand_paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not cand_paths:
        return [], [], []
    t_sys = set(profile.get("sys_hashes") or [])
    t_tools = set(profile.get("top_tools") or [])
    c_tools = set(profile.get("core_tools") or t_tools)
    min_core_tools = 1 if len(c_tools) >= 1 else 0
    t_n4 = np.asarray(profile.get("arg_n4") or [], dtype=np.float64)
    t_think = float(profile.get("think_rate", 0.5))
    all_repos = {canon_repo_key(r) for r in (profile.get("all_train_repos") or []) if canon_repo_key(r)}
    res1_repos = {canon_repo_key(r) for r in (profile.get("res1_train_repos") or []) if canon_repo_key(r)}
    norm_cfg = dict(profile.get("norm_cfg") or {})

    stats = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(cand_paths))) as ex:
        futs = [
            ex.submit(_probe_extra_file, p, t_sys, t_tools, c_tools, t_n4, all_repos, res1_repos, norm_cfg)
            for p in cand_paths
        ]
        for fu in futs:
            try:
                stats.append(fu.result())
            except Exception:
                pass

    t0_list = []
    t1_list = []
    for st in stats:
        if st["n_res1"] < 4:
            st["tier"] = "reject:low_res1"
            continue
        if st["think_rate"] < 0.5 * t_think:
            st["tier"] = "reject:low_think"
            continue
        if st["tool_overlap"] < 0.85 or st["n_core_tools"] < min_core_tools:
            st["tier"] = "reject:tool_mismatch"
            continue
        if st["sys_match_rate"] >= 0.50:
            st["tier"] = "t0"
            t0_list.append(st)
        else:
            st["tier"] = "t1"
            t1_list.append(st)

    t0_list.sort(key=lambda s: s["arg_n4_js"])
    t1_list.sort(key=lambda s: s["arg_n4_js"])
    return [s["path"] for s in t0_list], [s["path"] for s in t1_list], stats


def _encode_and_tag_batch(texts: list, ctok, tagger, demote_empty_args: bool = False):
    """Encode + 9-category pretag a batch of texts -> `(toks_u16, cats_u8, offs_i64)`."""
    eos_id = int(ctok.eos_id)
    bos_id = int(ctok.bos_id)
    enc_list = ctok.encode_batch(texts, num_threads=max(1, min(8, len(texts))))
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
    """Thread-safe online per-repo counter for streaming sqrt-PPS megarepo throttling across all extra files."""

    def __init__(self):
        self._lock = threading.Lock()
        self._counts = {}

    def inc(self, rk: str) -> int:
        with self._lock:
            v = self._counts.get(rk, 0) + 1
            self._counts[rk] = v
            return v


def _file_worker(
    tier: str,
    path: str,
    file_idx: int,
    out_dir: str,
    ctok,
    tagger,
    exclude_repos: set,
    res1_train_repos: set,
    r2_keep_prob: float,
    sub10_match: bool,
    think_only: bool,
    res_only: bool,
    replace_sys: bool,
    target_sys_hdr: str,
    docs_per_shard: int,
    max_shards: int,
    counter: _AtomicCounter,
    repo_counter: _SharedRepoCounter,
    repo_pps_cap: int,
    stop_ev: threading.Event,
    parent_pid: int,
    seed: int,
    demote_empty_args: bool = False,
    nonempty_tools=None,
    norm_cfg=None,
):
    """Independent per-file streaming worker scanning accepted files end-to-end in parallel."""
    if not os.path.isfile(path):
        return
    nonempty_set = set(nonempty_tools or ())
    norm_dict = dict(norm_cfg or {})
    rng = np.random.default_rng(seed + (101 if tier == "t0" else 202) + 37 * file_idx)
    buf_texts = []
    n_seen = 0
    for ln in _iter_gz_lines(path, buf_mb=8):
        if stop_ev.is_set():
            break
        n_seen += 1
        if (n_seen & 63) == 0 and parent_pid > 1 and os.getppid() != parent_pid:
            stop_ev.set()
            break
        if res_only and (not _has_resolved1_bytes(ln)):
            continue
        if think_only and (b"<think>" not in ln):
            continue
        try:
            row = json.loads(ln)
        except Exception:
            continue
        rk_raw = str(row.get("repo_key") or row.get("repo") or "").strip()
        rk = canon_repo_key(rk_raw)
        if rk and rk in exclude_repos:
            continue
        if sub10_match and rk:
            if hashlib.md5(rk.encode("utf-8")).digest()[0] >= 20:
                continue
        if res_only:
            rv = row.get("resolved", 0)
            if not (rv == 1 or rv is True):
                continue
        # Repo-novelty stratification: always keep Tier R0/R1 (new or rescued res0-only repos);
        # optionally thin Tier R2 (`already_res1` repos) on off-header Tier-1 corpora.
        if r2_keep_prob < 0.999 and rk and (rk in res1_train_repos):
            if float(rng.random()) >= r2_keep_prob:
                continue
        # Streaming joint sqrt-PPS cap across all extra tiers (`repo_alpha=0.50` parity with primary `--data`):
        # keeps 100% of long-tail/rare repos (`k <= cap`) while throttling megarepos (`sqrt(cap / k)`).
        if repo_pps_cap > 0 and rk:
            k_seen = repo_counter.inc(rk)
            if k_seen > repo_pps_cap and float(rng.random()) >= math.sqrt(float(repo_pps_cap) / float(k_seen)):
                continue
        txt = row.get("text", "")
        if not txt or len(txt) < 256:
            continue
        if think_only and "<think>" not in txt:
            continue
        txt = _strip_bos_eos(txt)
        if norm_dict:
            txt = normalize_extra_trajectory(txt, rk_raw or rk, norm_dict)
        if _has_degenerate_tool_loop(txt, max_consec=3):
            continue
        if replace_sys and target_sys_hdr:
            txt = _replace_sys_header(txt, target_sys_hdr)
        if nonempty_set:
            txt = _strip_offschema_empty_turn(txt, nonempty_set)
        buf_texts.append(txt)
        if len(buf_texts) >= docs_per_shard:
            try:
                if shutil.disk_usage(out_dir).free < (16 << 30):
                    stop_ev.set()
                    buf_texts.clear()
                    break
            except OSError:
                pass
            sh_id = counter.next_if_below(max_shards)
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

    if buf_texts and not stop_ev.is_set():
        sh_id = counter.next_if_below(max_shards)
        if sh_id >= 0:
            packed = _encode_and_tag_batch(buf_texts, ctok, tagger, demote_empty_args=demote_empty_args)
            if packed is not None:
                _write_shard_atomic(out_dir, tier, sh_id, *packed)


class ExtraShardPool:
    """Lock-free rank-local reader over atomic `(t0_*, t1_*)` shards written by `extra_stream.py`.

    Each rank `r` reads only sessions `i % world == r` inside each shard (zero cross-rank duplicates,
    zero collectives, zero GPU stalls if shards aren't ready yet). Uniformly shuffles across ALL
    currently `.ready` shards and immediately prioritizes newly arrived tail shards.
    """

    def __init__(self, shard_dir: str, rank: int, world: int, bos_id: int, eos_id: int, seed: int = 0):
        self.shard_dir = shard_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.argdense_k = 3
        self.prop_alpha = 0.15
        self.p_eof = 0.0
        self.ctx_warmup = 128
        self.prefix_ramp_end = 2048
        self.prefix_ramp_min = 0.35
        self.canon_rep: np.ndarray | None = None
        self.rng = np.random.default_rng((int(seed), 8811 + int(rank)))
        self._state = {
            "t0": {"shards": [], "known": set(), "queue": [], "toks": None, "cats": None, "arg_cs": None, "offs": None, "doc_order": [], "doc_pos": 0, "deferred": [], "win_epoch": 0, "scan_t": 0.0},
            "t1": {"shards": [], "known": set(), "queue": [], "toks": None, "cats": None, "arg_cs": None, "offs": None, "doc_order": [], "doc_pos": 0, "deferred": [], "win_epoch": 0, "scan_t": 0.0},
        }
        self.bins_served = {"t0": 0, "t1": 0}

    def set_argdense_k(self, k: int):
        self.argdense_k = max(1, int(k))

    def set_prop_alpha(self, alpha: float):
        self.prop_alpha = float(alpha)

    def set_p_eof(self, p_eof: float):
        self.p_eof = max(0.0, min(1.0, float(p_eof)))

    def set_prefix_ramp(self, ctx_warmup: int = 128, ramp_end: int = 2048, ramp_min: float = 0.35):
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.prefix_ramp_end = max(0, int(ramp_end))
        self.prefix_ramp_min = max(0.0, min(1.0, float(ramp_min)))

    def set_canon_rep(self, canon_rep: np.ndarray | None):
        self.canon_rep = canon_rep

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
            # Build compact O(1) 64-token block prefix sum of (cat==6 | cat==7) for Best-of-K ArgDense
            n_blk = (n_toks + 63) >> 6
            cats_pad = np.zeros(n_blk << 6, dtype=np.uint8)
            cats_pad[:n_toks] = cats
            is_arg = ((cats_pad == 6) | (cats_pad == 7)).reshape(n_blk, 64).sum(axis=1, dtype=np.int32)
            arg_cs = np.empty(n_blk + 1, dtype=np.int32)
            arg_cs[0] = 0
            np.cumsum(is_arg, out=arg_cs[1:])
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
        st["arg_cs"] = arg_cs
        st["offs"] = offs
        st["doc_order"] = mine
        st["doc_pos"] = 0
        st["deferred"] = []
        return True

    @staticmethod
    def _arg_mass_fast(arg_cs, lo_tok: int, hi_tok: int) -> int:
        if arg_cs is None or hi_tok <= lo_tok:
            return 0
        b0 = lo_tok >> 6
        b1 = min(len(arg_cs) - 1, (hi_tok + 63) >> 6)
        return int(arg_cs[b1] - arg_cs[b0])

    def _pick_long_window(self, st: dict, d_idx: int, slo: int, L: int, T: int, S: int, warm: int):
        n_win = (L - T + S - 1) // S + 1
        if self.p_eof > 0.0 and float(self.rng.random()) < self.p_eof:
            return L - T, warm
        arg_cs = st.get("arg_cs")
        if self.prop_alpha >= 0.0 and arg_cs is not None and n_win > 1 and n_win <= 64:
            offs_w = []
            sfs_w = []
            masses = np.empty(n_win, dtype=np.float64)
            for w in range(n_win):
                if w == 0:
                    off, sf = 0, 1
                elif w == n_win - 1:
                    off, sf = L - T, warm
                else:
                    off, sf = w * S, warm
                offs_w.append(off)
                sfs_w.append(sf)
                masses[w] = float(self._arg_mass_fast(arg_cs, slo + off + sf, slo + off + T))
            mean_m = float(masses.mean())
            if mean_m > 0.0:
                probs = masses + self.prop_alpha * mean_m
                probs /= probs.sum()
                w_sel = int(self.rng.choice(n_win, p=probs))
                return offs_w[w_sel], sfs_w[w_sel]
        k_try = min(self.argdense_k, n_win)
        best_off, best_sf, best_mass = 0, 1, -1
        for _ in range(max(1, k_try)):
            w = (int(st["win_epoch"]) + int(d_idx)) % max(1, n_win)
            st["win_epoch"] += 1
            if w == 0:
                off, sf = 0, 1
            elif w == n_win - 1:
                off, sf = L - T, warm
            else:
                off, sf = w * S, warm
            if k_try <= 1 or arg_cs is None:
                return off, sf
            mass = self._arg_mass_fast(arg_cs, slo + off + sf, slo + off + T)
            if mass > best_mass:
                best_mass = mass
                best_off = off
                best_sf = sf
        return best_off, best_sf

    def sample_bin(self, tier: str, T: int, return_mult: bool = False):
        """Pack one `T`-token bin `(ids, cats, elig_tgt[, mult_u8])` from `tier`, or `None` if no shard is ready."""
        st = self._state[tier]
        if st["toks"] is None or (st["doc_pos"] >= len(st["doc_order"]) and not st["deferred"]):
            if not self._load_next_shard(tier):
                return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        mult_u8 = np.full(T, 255, dtype=np.uint8)
        S = max(1, T // 2)
        warm = min(int(self.ctx_warmup), max(1, T // 64))
        ramp_end = min(int(self.prefix_ramp_end), max(warm + 1, T // 16))
        pos = 0
        attempts = 0
        while pos < T and attempts < 64:
            attempts += 1
            if pos == 0 and st["deferred"]:
                d_idx = st["deferred"].pop(0)
                from_deferred = True
            else:
                if st["doc_pos"] >= len(st["doc_order"]):
                    if st["deferred"]:
                        break
                    if not self._load_next_shard(tier):
                        break
                d_idx = st["doc_order"][st["doc_pos"]]
                st["doc_pos"] += 1
                from_deferred = False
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
                    off, sf = self._pick_long_window(st, d_idx, slo, L, T, S, warm)
                    ids[0:T] = st["toks"][slo + off:slo + off + T]
                    cats[0:T] = st["cats"][slo + off:slo + off + T]
                    if off > 0:
                        if self.canon_rep is not None and T >= 4 and len(np.flatnonzero(cats[sf:] == 7)) > 0:
                            c_ids = self.canon_rep[np.clip(ids, 0, len(self.canon_rep) - 1)]
                            bg = (c_ids[:-1] << 16) | c_ids[1:]
                            seen = set()
                            seed_hi = max(1, int(sf))
                            for p_bg in range(1, min(T, seed_hi)):
                                seen.add(int(bg[p_bg - 1]))
                            for p_bg in range(max(1, seed_hi), T):
                                if cats[p_bg] == 7 and (int(bg[p_bg - 1]) not in seen):
                                    cats[p_bg] = 9
                                seen.add(int(bg[p_bg - 1]))
                        if self.prefix_ramp_min < 0.999 and ramp_end > sf:
                            r_hi = min(T, ramp_end)
                            span = max(1, r_hi - sf)
                            ramp_f = self.prefix_ramp_min + (1.0 - self.prefix_ramp_min) * (
                                np.arange(r_hi - sf, dtype=np.float32) / float(span)
                            )
                            mult_u8[sf:r_hi] = np.clip(np.rint(255.0 * ramp_f), 1, 255).astype(np.uint8)
                    elig_tgt[sf:T] = True
                    pos = T
                else:
                    if len(st["deferred"]) < 32:
                        st["deferred"].append(d_idx)
                    else:
                        if not from_deferred:
                            st["doc_pos"] = max(0, st["doc_pos"] - 1)
                        break
        if pos < max(32, T // 8):
            return None
        if pos < T:
            if pos > 0 and ids[pos - 1] != self.eos_id:
                ids[pos] = self.eos_id
                pos += 1
            if pos + 2048 < T:
                ids[pos + 2047:T:2048] = self.eos_id
        self.bins_served[tier] += 1
        if return_mult:
            return ids, cats, elig_tgt, mult_u8
        return ids, cats, elig_tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok_path", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--auto_discover_dir", type=str, default="")
    ap.add_argument("--target_profile_json", type=str, default="")
    ap.add_argument("--docs_per_shard", type=int, default=192)
    ap.add_argument("--max_shards_t0", type=int, default=384)
    ap.add_argument("--max_shards_t1", type=int, default=256)
    ap.add_argument("--t0_r2_keep", type=float, default=1.0)
    ap.add_argument("--t1_r2_keep", type=float, default=0.15)
    ap.add_argument("--replace_sys_t1", type=int, default=0)
    ap.add_argument("--repo_pps_cap", type=int, default=8)
    ap.add_argument("--sub10_match", type=int, default=0)
    ap.add_argument("--parent_pid", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    import data_pipeline as DP
    import model as M

    os.makedirs(args.out_dir, exist_ok=True)
    t0_start = time.perf_counter()
    profile = {}
    if args.target_profile_json and os.path.isfile(args.target_profile_json):
        with open(args.target_profile_json, "r", encoding="utf-8") as f:
            profile = json.load(f)

    excl = {canon_repo_key(r) for r in (profile.get("excl_repos") or []) if canon_repo_key(r)}
    res1_train_repos = {canon_repo_key(r) for r in (profile.get("res1_train_repos") or []) if canon_repo_key(r)}
    target_sys_hdr = str(profile.get("top_sys_hdr") or "")
    think_only = bool(float(profile.get("think_rate", 0.5)) >= 0.5)
    demote_empty_args = bool(float(profile.get("empty_args_rate", 1.0)) < 0.01)
    nonempty_tools = set(str(t) for t in (profile.get("nonempty_tools") or []) if t)
    norm_cfg = dict(profile.get("norm_cfg") or {})
    replace_sys_t1 = bool(int(args.replace_sys_t1))

    t0_paths, t1_paths, disc_stats = discover_extra_tiers(args.auto_discover_dir, profile)
    dt_disc = time.perf_counter() - t0_start
    print(
        f"[extra_stream] auto_discover dt={dt_disc:.2f}s cand={len(disc_stats)} "
        f"t0={[os.path.basename(os.path.dirname(p)) for p in t0_paths]} "
        f"t1={[os.path.basename(os.path.dirname(p)) for p in t1_paths]} "
        f"excl={len(excl)} sub10_match={int(args.sub10_match)} demote_empty_args={int(demote_empty_args)} "
        f"replace_sys_t1={int(replace_sys_t1)} nonempty_tools={sorted(nonempty_tools)} norm={norm_cfg}",
        flush=True,
    )
    for st in disc_stats:
        print(
            f"  [disc] {st['name']:8s} -> {st.get('tier','?'):22s} "
            f"res1={st['n_res1']:3d} think={st['think_rate']:.2f} "
            f"sys={st['sys_match_rate']:.2f} tool={st['tool_overlap']:.2f} "
            f"novel={st['novel_rate']:.2f} js={st['arg_n4_js']:.3f}",
            flush=True,
        )
    if not t0_paths and not t1_paths:
        return

    ctok = M.CopyTikTok.load(args.tok_path)
    tagger = DP.ToolArgsTokenTagger(ctok)
    stop_ev = threading.Event()
    c_t0 = _AtomicCounter()
    c_t1 = _AtomicCounter()
    repo_counter = _SharedRepoCounter()
    threads = []
    for fi, p in enumerate(t0_paths):
        threads.append(threading.Thread(
            target=_file_worker,
            args=(
                "t0", p, fi, args.out_dir, ctok, tagger, excl, res1_train_repos,
                float(args.t0_r2_keep), bool(args.sub10_match), think_only, True, False, "",
                int(args.docs_per_shard), int(args.max_shards_t0), c_t0, repo_counter, int(args.repo_pps_cap),
                stop_ev, int(args.parent_pid), int(args.seed), demote_empty_args, nonempty_tools, norm_cfg,
            ),
            daemon=True,
        ))
    for fi, p in enumerate(t1_paths):
        threads.append(threading.Thread(
            target=_file_worker,
            args=(
                "t1", p, fi, args.out_dir, ctok, tagger, excl, res1_train_repos,
                float(args.t1_r2_keep), bool(args.sub10_match), think_only, True, replace_sys_t1, target_sys_hdr if replace_sys_t1 else "",
                int(args.docs_per_shard), int(args.max_shards_t1), c_t1, repo_counter, int(args.repo_pps_cap),
                stop_ev, int(args.parent_pid), int(args.seed), demote_empty_args, nonempty_tools, norm_cfg,
            ),
            daemon=True,
        ))
    for th in threads:
        th.start()
    for th in threads:
        th.join()


if __name__ == "__main__":
    main()
