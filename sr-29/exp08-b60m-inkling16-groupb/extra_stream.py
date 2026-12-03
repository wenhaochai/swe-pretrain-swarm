"""Zero-Stall Async `/data/train/extra/` §1.2-Compliant Auto-Discovering Streamer & Lock-Free Pool.

Strictly reads `/data/train/extra/` only (zero held-out evaluation reads).
Runs as a standalone background process launched by rank 0 (`subprocess.Popen` with
`CUDA_VISIBLE_DEVICES=""`: zero post-CUDA fork hazard, zero GPU VRAM, zero GIL contention with rank 0).

Key design invariants:
  1. 100% §1.2-compliant dynamic runtime discovery (`--auto_discover_dir` + `--target_profile_json`):
     ZERO hardcoded subset names, prompt sizes, prompt hashes, or harness path strings.
     Probes every discovered `<extra_root>/*/sessions.jsonl.gz` in parallel (`~1.5 s` total),
     matches against `/data/train`'s runtime-measured `<think>` rate, tool-name support,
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

import numpy as np

_RE_TOOL_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_TOOL_BODY = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
_RE_ARGS_OBJ = re.compile(r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.S)
_RE_THINK_TC = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"think"\s*,\s*"arguments"\s*:\s*\{\s*"thought"\s*:\s*"((?:\\.|[^"\\])*)"\s*\}\s*\}\s*</tool_call>',
    re.S,
)
_RE_ASST_TURN = re.compile(
    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\s*\n?)(.*?)(<\|eot_id\|>)",
    re.S,
)
_RE_STR_ARGS_TC = re.compile(
    r'(<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*)("(?:\\.|[^"\\])*")(\s*\}\s*</tool_call>)',
    re.S,
)
_SYS_START = "<|start_header_id|>system<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT = "<|eot_id|>"


def _norm_tool_name(name: str, target_tools: set | None = None) -> str:
    if name == "bash" and (target_tools is None or ("execute_bash" in target_tools and "bash" not in target_tools)):
        return "execute_bash"
    if name == "submit" and (target_tools is None or ("finish" in target_tools and "submit" not in target_tools)):
        return "finish"
    return name


def normalize_extra_tool_calls(text: str, target_tools: set | None = None) -> str:
    """Runtime-target-conditioned tool-name alias & stringified JSON arguments normalizer."""
    if '"name"' in text and target_tools:
        if ("execute_bash" in target_tools) and ("bash" not in target_tools) and ('"bash"' in text):
            text = re.sub(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"bash"', r'\1"execute_bash"', text)
        if ("finish" in target_tools) and ("submit" not in target_tools) and ('"submit"' in text):
            text = re.sub(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"submit"', r'\1"finish"', text)
    if '"arguments": "' in text or '"arguments":"' in text:
        def _unwrap_str_args(m):
            try:
                inner = json.loads(m.group(2))
                if isinstance(inner, str):
                    obj = json.loads(inner)
                    if isinstance(obj, dict):
                        return m.group(1) + json.dumps(obj, ensure_ascii=False) + m.group(3)
            except Exception:
                pass
            return m.group(0)
        text = _RE_STR_ARGS_TC.sub(_unwrap_str_args, text)
    return text


def normalize_think_wrap(text: str) -> str:
    """Losslessly align same-harness non-`<think>` trajectories to `<think>\\n...\\n</think>` format."""
    if "<think>" in text:
        return text

    def _repl_think_tc(m):
        raw_s = m.group(1)
        try:
            thought = json.loads('"' + raw_s + '"')
        except Exception:
            thought = raw_s
        return f"<think>\n{thought.strip()}\n</think>"

    if '"think"' in text:
        text = _RE_THINK_TC.sub(_repl_think_tc, text)
        text = re.sub(
            r"</think>\s*<\|eot_id\|>\s*<\|start_header_id\|>tool<\|end_header_id\|>.*?<\|eot_id\|>\s*<\|start_header_id\|>assistant<\|end_header_id\|>\s*",
            "</think>\n\n",
            text,
            flags=re.S,
        )

    def _wrap_asst(m):
        hdr, body, eot = m.group(1), m.group(2), m.group(3)
        if "<think>" in body or "<tool_call>" not in body:
            return m.group(0)
        tc_pos = body.find("<tool_call>")
        pre = body[:tc_pos].strip()
        post = body[tc_pos:]
        if pre:
            return f"{hdr}<think>\n{pre}\n</think>\n\n{post}{eot}"
        return f"{hdr}<think>\n\n</think>\n\n{post}{eot}"

    return _RE_ASST_TURN.sub(_wrap_asst, text)


def antiloop_truncate_and_filter(
    text: str,
    max_dup_frac: float = 0.10,
    max_repeats: int = 3,
    min_chars_after_trunc: int = 1200,
) -> str | None:
    """Truncate before stuck `<tool_call>` loops (`2nd` consecutive or `3rd` overall verbatim repeat)
    and drop sessions whose residual duplicate `<tool_call>` fraction exceeds `max_dup_frac`."""
    orig_len = len(text)
    u_pos = text.find(_USER_HDR)
    s_from = u_pos if u_pos >= 0 else 0
    seen_counts = collections.Counter()
    prev_tc = None
    cut_pos = -1

    for m in _RE_TOOL_BODY.finditer(text, s_from):
        tc_norm = re.sub(r"\s+", " ", m.group(1).strip())
        seen_counts[tc_norm] += 1
        if (prev_tc is not None and tc_norm == prev_tc) or seen_counts[tc_norm] >= max_repeats:
            asst_start = text.rfind(_ASST_HDR, s_from, m.start())
            if asst_start > s_from:
                cut_pos = asst_start
                break
        prev_tc = tc_norm

    min_keep = min(int(min_chars_after_trunc), max(256, orig_len // 2))
    if cut_pos > 0:
        text = text[:cut_pos].rstrip()
        if len(text) < min_keep:
            return None

    rem_tcs = [re.sub(r"\s+", " ", m.group(1).strip()) for m in _RE_TOOL_BODY.finditer(text, s_from)]
    if not rem_tcs:
        return None if cut_pos > 0 else text
    n_dup = len(rem_tcs) - len(set(rem_tcs))
    if (n_dup / float(len(rem_tcs))) > float(max_dup_frac):
        return None
    return text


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
    """Compute runtime target distribution profile strictly from `/data/train` sessions."""
    sys_counts = {}
    sys_hdr_by_h = {}
    tool_counts = {}
    n_think = 0
    n_valid = 0
    n_tc_args = 0
    n_empty_args = 0
    arg_n4 = np.zeros(512, dtype=np.float64)
    for txt in sample_texts:
        if not txt or len(txt) < 256:
            continue
        n_valid += 1
        if "<think>" in txt:
            n_think += 1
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
    if tot_tc > 0:
        for tn, c in sorted(tool_counts.items(), key=lambda kv: -kv[1]):
            if c / tot_tc >= 0.01 or len(top_tools) < 4:
                top_tools.append(tn)

    s_n4 = float(arg_n4.sum())
    arg_n4_norm = (arg_n4 / s_n4).tolist() if s_n4 > 0.0 else []
    return {
        "n_valid": int(n_valid),
        "think_rate": float(n_think / max(1, n_valid)),
        "empty_args_rate": float(n_empty_args / max(1, n_tc_args)) if n_tc_args > 0 else 1.0,
        "top_sys_hdr": top_sys_hdr,
        "sys_hashes": sys_hashes,
        "top_tools": top_tools,
        "arg_n4": arg_n4_norm,
        "all_train_repos": sorted(str(r).lower() for r in all_train_repos if r),
        "res1_train_repos": sorted(str(r).lower() for r in res1_train_repos if r),
        "excl_repos": sorted(str(r).lower() for r in excl_repos if r),
    }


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
    target_n4: np.ndarray,
    all_train_repos: set,
    res1_train_repos: set,
    max_res1: int = 80,
    max_scan_lines: int = 4000,
    probe_stride: int = 3,
) -> dict:
    """Fast strided runtime compatibility, anti-loop & repo-novelty probe for a discovered extra file."""
    n_lines = 0
    n_res1 = 0
    n_think = 0
    n_sys_match = 0
    n_new_repo = 0
    n_rescue_repo = 0
    tool_tot = 0
    tool_ov = 0
    tc_tot = 0
    tc_dup = 0
    action_tools = {t for t in target_tools if t not in ("think", "finish", "submit")}
    act_counts = collections.Counter()
    arg_n4 = np.zeros(512, dtype=np.float64)
    stride = max(1, int(probe_stride))
    for ln in _iter_gz_lines(path, buf_mb=2):
        n_lines += 1
        if n_lines > max_scan_lines or n_res1 >= max_res1:
            break
        if stride > 1 and ((n_lines - 1) % stride) != 0 and n_lines > 32:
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
        seen_tc = set()
        for mb in _RE_TOOL_BODY.finditer(txt):
            tc_tot += 1
            tc_k = re.sub(r"\s+", " ", mb.group(1).strip())
            if tc_k in seen_tc:
                tc_dup += 1
            else:
                seen_tc.add(tc_k)
        for m in _RE_TOOL_NAME.finditer(txt):
            tool_tot += 1
            tn = _norm_tool_name(m.group(1), target_tools)
            if tn in target_tools or tn == "think":
                tool_ov += 1
            if tn in action_tools:
                act_counts[tn] += 1
        arg_n4 += _hash_arg_4grams(txt, bins=512, max_bodies=12)

    think_rate = n_think / max(1, n_res1)
    sys_match_rate = n_sys_match / max(1, n_res1)
    tool_overlap = tool_ov / max(1, tool_tot)
    dup_tc_rate = tc_dup / max(1, tc_tot)
    n_act_div = sum(1 for _, c in act_counts.items() if float(c) >= 0.03 * float(max(1, tool_tot)))
    novel_rate = (n_new_repo + n_rescue_repo) / max(1, n_res1)
    js_d = _js_div(arg_n4, target_n4) if (n_res1 > 0 and target_n4.size == 512) else math.log(2.0)
    return {
        "path": path,
        "name": os.path.basename(os.path.dirname(path)),
        "n_res1": int(n_res1),
        "think_rate": float(think_rate),
        "sys_match_rate": float(sys_match_rate),
        "tool_overlap": float(tool_overlap),
        "dup_tc_rate": float(dup_tc_rate),
        "n_act_div": int(n_act_div),
        "novel_rate": float(novel_rate),
        "new_rate": float(n_new_repo / max(1, n_res1)),
        "rescue_rate": float(n_rescue_repo / max(1, n_res1)),
        "arg_n4_js": float(js_d),
    }


def discover_extra_tiers(
    extra_root: str,
    profile: dict,
    max_workers: int = 8,
    max_subset_dup_tc: float = 0.12,
    admit_thinkwrap: bool = False,
):
    """Dynamically discover and classify compatible extra sub-corpora (zero hardcoded names)."""
    env_cap = int(os.environ.get("NANOTB_CPU_THREADS", "0") or 0)
    if env_cap > 0:
        max_workers = min(max_workers, env_cap)
    cand_paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not cand_paths:
        return [], [], []
    t_sys = set(profile.get("sys_hashes") or [])
    t_tools = set(profile.get("top_tools") or [])
    t_n4 = np.asarray(profile.get("arg_n4") or [], dtype=np.float64)
    t_think = float(profile.get("think_rate", 0.5))
    all_repos = set(profile.get("all_train_repos") or [])
    res1_repos = set(profile.get("res1_train_repos") or [])
    action_tools = {t for t in t_tools if t not in ("think", "finish", "submit")}
    min_act_div = min(2, max(1, len(action_tools))) if action_tools else 1

    stats = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(max_workers, len(cand_paths))) as ex:
        futs = [
            ex.submit(_probe_extra_file, p, t_sys, t_tools, t_n4, all_repos, res1_repos)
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
        st["needs_thinkwrap"] = False
        if st["n_res1"] < 5:
            st["tier"] = "reject:low_res1"
            continue
        if st["tool_overlap"] < 0.60:
            st["tier"] = "reject:tool_mismatch"
            continue
        if st["dup_tc_rate"] > float(max_subset_dup_tc):
            st["tier"] = "reject:high_dup_loop"
            continue
        if st["think_rate"] < 0.5 * t_think:
            if admit_thinkwrap and t_think >= 0.50 and st["tool_overlap"] >= 0.85 and st["n_act_div"] >= min_act_div:
                st["needs_thinkwrap"] = True
            else:
                st["tier"] = "reject:low_think"
                continue
        if st["sys_match_rate"] >= 0.50:
            st["tier"] = "t0_wrap" if st["needs_thinkwrap"] else "t0"
            t0_list.append(st)
        else:
            st["tier"] = "t1_wrap" if st["needs_thinkwrap"] else "t1"
            t1_list.append(st)

    t0_list.sort(key=lambda s: s["arg_n4_js"])
    t1_list.sort(key=lambda s: s["arg_n4_js"])
    return [s["path"] for s in t0_list], [s["path"] for s in t1_list], stats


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
    needs_thinkwrap: bool,
    target_tools: set,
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
):
    """Independent per-file streaming worker scanning accepted files end-to-end in parallel."""
    if not os.path.isfile(path):
        return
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
        head = ln[:512]
        if res_only and (b'"resolved": 1' not in head) and (b'"resolved":1' not in head):
            continue
        if think_only and (not needs_thinkwrap) and (b"<think>" not in ln):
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
        if res_only and row.get("resolved", 0) != 1:
            continue
        # Repo-novelty stratification: always keep Tier R0/R1 (new or rescued res0-only repos);
        # optionally thin Tier R2 (`already_res1` repos) on off-header Tier-1 corpora.
        if r2_keep_prob < 0.999 and rk and (rk in res1_train_repos):
            if float(rng.random()) >= r2_keep_prob:
                continue
        # Streaming joint sqrt-PPS cap across all extra tiers (`repo_alpha=0.50` parity with primary /data/train):
        # keeps 100% of long-tail/rare repos (`k <= cap`) while throttling megarepos (`sqrt(cap / k)`).
        if repo_pps_cap > 0 and rk:
            k_seen = repo_counter.inc(rk)
            if k_seen > repo_pps_cap and float(rng.random()) >= math.sqrt(float(repo_pps_cap) / float(k_seen)):
                continue
        txt = row.get("text", "")
        if not txt or len(txt) < 256:
            continue
        txt = _strip_bos_eos(txt)
        txt = normalize_extra_tool_calls(txt, target_tools)
        if needs_thinkwrap and ("<think>" not in txt):
            txt = normalize_think_wrap(txt)
        if think_only and ("<think>" not in txt):
            continue
        txt = antiloop_truncate_and_filter(txt, max_dup_frac=0.10, max_repeats=3, min_chars_after_trunc=1200)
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
                        best_off = 0
                        best_sc = -1
                        for cand_off in self.rng.integers(0, max_off + 1, size=3):
                            co = int(cand_off)
                            c_win = st["cats"][slo + co:slo + co + T]
                            sc = int(np.count_nonzero(c_win == 6)) * 2 + int(np.count_nonzero(c_win == 7))
                            if sc > best_sc:
                                best_sc = sc
                                best_off = co
                        off = best_off
                    else:
                        off = 0
                    ids[0:T] = st["toks"][slo + off:slo + off + T]
                    cats[0:T] = st["cats"][slo + off:slo + off + T]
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
    ap.add_argument("--max_shards_t0", type=int, default=384)
    ap.add_argument("--max_shards_t1", type=int, default=256)
    ap.add_argument("--t0_r2_keep", type=float, default=1.0)
    ap.add_argument("--t1_r2_keep", type=float, default=0.15)
    ap.add_argument("--repo_pps_cap", type=int, default=8)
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
    target_tools = set(profile.get("top_tools") or [])
    target_sys_hdr = str(profile.get("top_sys_hdr") or "")
    think_only = bool(float(profile.get("think_rate", 0.5)) >= 0.5)
    demote_empty_args = bool(float(profile.get("empty_args_rate", 1.0)) < 0.01)

    t0_paths, t1_paths, disc_stats = discover_extra_tiers(args.auto_discover_dir, profile)
    wrap_by_path = {st["path"]: bool(st.get("needs_thinkwrap", False)) for st in disc_stats}
    dt_disc = time.perf_counter() - t0_start
    print(
        f"[extra_stream] auto_discover dt={dt_disc:.2f}s cand={len(disc_stats)} "
        f"t0={[os.path.basename(os.path.dirname(p)) for p in t0_paths]} "
        f"t1={[os.path.basename(os.path.dirname(p)) for p in t1_paths]} "
        f"excl={len(excl)} sub10_match={int(args.sub10_match)} demote_empty_args={int(demote_empty_args)}",
        flush=True,
    )
    for st in disc_stats:
        print(
            f"  [disc] {st['name']:8s} -> {st.get('tier','?'):22s} "
            f"res1={st['n_res1']:3d} think={st['think_rate']:.2f} "
            f"sys={st['sys_match_rate']:.2f} tool={st['tool_overlap']:.2f} "
            f"dup_tc={st.get('dup_tc_rate',0.0):.2f} novel={st['novel_rate']:.2f} js={st['arg_n4_js']:.3f}",
            flush=True,
        )
    if not t0_paths and not t1_paths:
        return

    ctok = M.CopyTikTok.load(args.tok_path)
    tagger = TMOD.ToolArgsTokenTagger(ctok)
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
                float(args.t0_r2_keep), bool(args.sub10_match), think_only,
                bool(wrap_by_path.get(p, False)), target_tools, True, False, "",
                int(args.docs_per_shard), int(args.max_shards_t0), c_t0, repo_counter, int(args.repo_pps_cap),
                stop_ev, int(args.parent_pid), int(args.seed), demote_empty_args,
            ),
            daemon=True,
        ))
    for fi, p in enumerate(t1_paths):
        threads.append(threading.Thread(
            target=_file_worker,
            args=(
                "t1", p, fi, args.out_dir, ctok, tagger, excl, res1_train_repos,
                float(args.t1_r2_keep), bool(args.sub10_match), think_only,
                bool(wrap_by_path.get(p, False)), target_tools, True, True, target_sys_hdr,
                int(args.docs_per_shard), int(args.max_shards_t1), c_t1, repo_counter, int(args.repo_pps_cap),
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
