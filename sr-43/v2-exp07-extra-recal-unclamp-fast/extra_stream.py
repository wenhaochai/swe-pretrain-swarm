"""Zero-stall async background `<train_dir>/extra/` streaming & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, system prompts, repo lists, or dataset-specific byte thresholds:
  when `subsets="auto"` (the default), `auto_discover_subsets(train_dir)` inspects runtime samples of the primary
  split and every `<train_dir>/extra/*` directory, selecting only schema-isomorphic subsets (matching `<think>` usage
  and `<tool_call>` tool-name vocabulary) and computing relative yield weights, language-sorting stride flags, and
  empty-argument stub-turn stripping purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig)` window queue while GPU trains
  on `<train_dir>`; `try_pop_window(T)` is strictly non-blocking and falls back seamlessly if the queue is empty or
  when `p_extra == 0.0` (WSD cooldown + SWA).
- Strict canonicalized val-repo exclusion (`lower()`, `/` and `__` -> `_`) prevents any leakage into held-out
  `<train_dir>` validation repos used for SWA / temperature calibration.
"""
import gzip
import hashlib
import io
import json
import os
import pickle
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque

import numpy as np

_PKT_HDR = struct.Struct("<IIII")
_PKT_MAGIC = 0x45585731
_SYS_HDR_STR = "<|start_header_id|>system<|end_header_id|>"
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_OPEN_BINS = 8
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_SYS_BODY_RE = re.compile(
    r"(?:<\|start_header_id\|>system<\|end_header_id\|>|<\|im_start\|>system\b)\s*(.*?)(?:<\|eot_id\|>|<\|im_end\|>)",
    re.S,
)
_TC_BLOCK_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_ACK_FOLLOW_RE = re.compile(
    r"\s*(?:<\|eot_id\|>|<\|im_end\|>)\s*"
    r"(?:<\|start_header_id\|>tool<\|end_header_id\|>|<\|im_start\|>tool\b)\s*"
    r"<tool_response>([^<]{0,160})</tool_response>\s*"
    r"(?:<\|eot_id\|>|<\|im_end\|>)\s*"
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)\s*",
    re.S,
)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def _sys_prompt_hash(txt: str) -> str:
    m = _SYS_BODY_RE.search(txt[:32768])
    if m is None:
        return ""
    body = m.group(1).strip()
    return hashlib.md5(body.encode("utf-8", errors="ignore")).hexdigest()[:12] if body else ""


def _measure_args_density(txt: str, prim_tools: set) -> float:
    if not txt or "<tool_call>" not in txt:
        return 0.0
    args_ch = 0
    for m in _TC_BLOCK_RE.finditer(txt):
        try:
            j = json.loads(m.group(1))
            nm = j.get("name", "")
            if prim_tools and nm not in prim_tools:
                continue
            ag = j.get("arguments")
            if isinstance(ag, dict) and ag:
                args_ch += len(json.dumps(ag))
        except Exception:
            continue
    return args_ch / float(max(1, len(txt)))


def _rewrite_non_primary_reasoning_tools(txt: str, rewrite_tools: set) -> str:
    """Losslessly fold non-primary single-string reasoning tool calls (+ short ack turn) into `<think>` blocks."""
    if not rewrite_tools or "<tool_call>" not in txt:
        return txt
    out = []
    pos = 0
    n = len(txt)
    changed = False
    for m in _TC_BLOCK_RE.finditer(txt):
        if m.start() < pos:
            continue
        raw_j = m.group(1)
        try:
            j = json.loads(raw_j)
        except Exception:
            continue
        nm = j.get("name", "")
        if nm not in rewrite_tools:
            continue
        ag = j.get("arguments")
        if not isinstance(ag, dict) or len(ag) != 1:
            continue
        val = next(iter(ag.values()))
        if not isinstance(val, str):
            continue
        out.append(txt[pos : m.start()])
        out.append(f"<think>\n{val.strip()}\n</think>\n")
        after = m.end()
        ack_m = _ACK_FOLLOW_RE.match(txt, after)
        if ack_m is not None:
            pos = ack_m.end()
        else:
            pos = after
        changed = True
    if not changed:
        return txt
    if pos < n:
        out.append(txt[pos:])
    return "".join(out)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = -1) -> None:
    """Exact `_PAD_STRIDE`-spaced `<eos>` tail padding (<=32 varlen segments, zero consecutive-EOS explosion)."""
    if pos < T:
        if bos_id >= 0:
            ids[pos:T] = bos_id
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_tile_end = ((pos // _PAD_STRIDE) + 1) * _PAD_STRIDE - 1
        if first_tile_end < T:
            ids[first_tile_end:T:_PAD_STRIDE] = eos_id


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


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    if _HAS_PA:
        try:
            with _pa.input_stream(path, compression="gzip") as raw:
                buf = io.BufferedReader(raw, buffer_size=64 * 1024)
                for _ in range(max_lines):
                    ln = buf.readline()
                    if not ln:
                        break
                    out.append(ln)
            return out
        except Exception:
            out.clear()
    try:
        with gzip.open(path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                out.append(ln)
    except Exception:
        pass
    return out


def _strip_trailing_empty_args_turn(txt: str) -> str:
    """Strip a terminal stub assistant turn whose final tool call has empty `{}` arguments."""
    tail_lo = max(0, len(txt) - 2048)
    last_m = None
    for m in _EMPTY_ARGS_TC_RE.finditer(txt, tail_lo):
        last_m = m
    if last_m is None or "<tool_call>" in txt[last_m.end() :]:
        return txt
    search_lo = max(0, last_m.start() - 16384)
    open_m = None
    for m in _ASST_TURN_OPEN_RE.finditer(txt, search_lo, last_m.start()):
        open_m = m
    if (
        open_m is not None
        and open_m.start() > 256
        and "<tool_call>" not in txt[open_m.end() : last_m.start()]
    ):
        return txt[: open_m.start()]
    return txt


def _extract_tool_schemas(txt: str):
    """Return list of `(tool_name, tuple(sorted(arg_keys)))` for non-empty `<tool_call>` JSON blocks."""
    out = []
    for m in _TC_BLOCK_RE.finditer(txt):
        try:
            d = json.loads(m.group(1))
        except Exception:
            continue
        if not isinstance(d, dict):
            continue
        nm = d.get("name")
        ag = d.get("arguments")
        if isinstance(nm, str) and nm and isinstance(ag, dict) and len(ag) > 0:
            out.append((nm, tuple(sorted(str(k) for k in ag.keys()))))
    return out


def _apply_tool_rename(txt: str, rename_map: dict) -> str:
    """Canonicalize schema-matched tool names in system prompt tool declarations and `<tool_call>` JSON."""
    if not rename_map:
        return txt
    for old_nm, new_nm in rename_map.items():
        if not old_nm or not new_nm or old_nm == new_nm:
            continue
        p_sp = f'"name": "{old_nm}"'
        if p_sp in txt:
            txt = txt.replace(p_sp, f'"name": "{new_nm}"')
        p_ns = f'"name":"{old_nm}"'
        if p_ns in txt:
            txt = txt.replace(p_ns, f'"name":"{new_nm}"')
    return txt


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers whether `<train_dir>` trajectories carry `resolved == 1`, `<think>` blocks, `<tool_call>` blocks,
      which tool names appear, and the baseline rate of empty-argument (`"arguments": {}`) tool calls.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping subsets
      with matching resolution availability, reasoning tag usage (`>= 0.5 * primary_think_rate`), and tool-name
      schema overlap (`>= 0.80` when primary has tool calls).
    - Computes integer schedule weights in `[1, 4]` from each kept subset's relative compressed byte share
      multiplied by its runtime `resolved` yield (and `0.6x` discount when terminal empty-arg stub stripping applies).
    - Detects language-sorted files (`adjacent same-language rate >= 0.60`) for strided multi-language coverage.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "has_think": set(),     # set[sub] with native <think> tags
        "rewrite_tools": {},    # sub -> set[tool_name] non-primary single-string tools folded to <think>
        "tool_rename": {},      # sub -> dict[old_name, primary_name] schema-canonicalized tool aliases
        "sys_matched": set(),   # set[sub] sharing primary system prompt hash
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

    sub_targets = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                sub_targets.append((sub, p))
                break

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=8) as _pool:
        prim_fut = _pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path is not None else None
        sub_futs = [(sub, gz_path, _pool.submit(_sample_gz_lines, gz_path, subset_sample_lines)) for sub, gz_path in sub_targets]
        prim_raw = prim_fut.result() if prim_fut is not None else []
        sub_samples = [(sub, gz_path, fut.result()) for sub, gz_path, fut in sub_futs]

    prim_tools = set()
    prim_tool_counts = {}
    prim_tc_tot = 0
    prim_schema_counts = {}
    prim_nonempty_tool_counts = {}
    prim_nonempty_tot = 0
    prim_sys_hashes = set()
    prim_tot = 0
    prim_res1 = 0
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    prim_args_dens_sum = 0.0
    if prim_raw:
        prim_objs = []
        for raw in prim_raw:
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        prim_tot = len(prim_objs)
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_res1 += 1
            sh = _sys_prompt_hash(txt)
            if sh:
                prim_sys_hashes.add(sh)
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                for tn in _TOOL_NAME_RE.findall(txt):
                    prim_tools.add(tn)
                    prim_tool_counts[tn] = prim_tool_counts.get(tn, 0) + 1
                    prim_tc_tot += 1
                for tn, schema in _extract_tool_schemas(txt):
                    tmap = prim_schema_counts.get(schema)
                    if tmap is None:
                        tmap = {}
                        prim_schema_counts[schema] = tmap
                    tmap[tn] = tmap.get(tn, 0) + 1
                    prim_nonempty_tool_counts[tn] = prim_nonempty_tool_counts.get(tn, 0) + 1
                    prim_nonempty_tot += 1
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if txt:
                prim_args_dens_sum += _measure_args_density(txt, prim_tools)

    prim_major_tools = {
        tn for tn, c in prim_nonempty_tool_counts.items() if c / max(1, prim_nonempty_tot) >= 0.05
    }
    prim_unique_schema = {}
    for schema, tmap in prim_schema_counts.items():
        tot_sc = sum(tmap.values())
        best_t, best_c = max(tmap.items(), key=lambda kv: kv[1])
        if tot_sc >= 2 and (best_c / tot_sc) >= 0.90:
            prim_unique_schema[schema] = best_t

    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    prim_args_dens = prim_args_dens_sum / max(1, prim_res1) if prim_res1 > 0 else 0.10
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
    for sub, gz_path, lines in sub_samples:
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_sys_match = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        args_dens_sum = 0.0
        sub_tool_counts = {}
        sub_ack_str_counts = {}
        sub_tool_schemas = {}
        elig_tc_txts = []
        langs = []
        for raw in lines:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            n_tot += 1
            lg = obj.get("language")
            if lg:
                langs.append(str(lg))
            if info["require_res1"] and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            n_elig += 1
            sh = _sys_prompt_hash(txt)
            if sh and sh in prim_sys_hashes:
                n_sys_match += 1
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                elig_tc_txts.append(txt_for_tc)
                for tn, schema in _extract_tool_schemas(txt_for_tc):
                    smap = sub_tool_schemas.get(tn)
                    if smap is None:
                        smap = {}
                        sub_tool_schemas[tn] = smap
                    smap[schema] = smap.get(schema, 0) + 1
        if n_tot == 0 or n_elig == 0:
            continue
        # Dataset-agnostic argument-schema tool canonicalization: map unknown subset tool names whose
        # non-empty argument-key schemas unambiguously (>=90%) match a unique primary tool schema.
        sub_rename = {}
        if prim_tools and prim_unique_schema:
            for st, smap in sub_tool_schemas.items():
                if st in prim_tools:
                    continue
                tot_s = sum(smap.values())
                if tot_s < 2:
                    continue
                pt_votes = {}
                for schema, cnt in smap.items():
                    pt = prim_unique_schema.get(schema)
                    if pt is not None:
                        pt_votes[pt] = pt_votes.get(pt, 0) + cnt
                if pt_votes:
                    best_pt, best_cnt = max(pt_votes.items(), key=lambda kv: kv[1])
                    if (best_cnt / tot_s) >= 0.90 and best_pt not in sub_tool_schemas:
                        sub_rename[st] = best_pt

        for txt_for_tc in elig_tc_txts:
            if sub_rename:
                txt_for_tc = _apply_tool_rename(txt_for_tc, sub_rename)
            tcs = _TOOL_NAME_RE.findall(txt_for_tc)
            tc_tot += len(tcs)
            for t in tcs:
                sub_tool_counts[t] = sub_tool_counts.get(t, 0) + 1
                if not prim_tools or t in prim_tools:
                    tc_match += 1
            if "<think>" not in txt_for_tc and info["require_think"]:
                for m_tc in _TC_BLOCK_RE.finditer(txt_for_tc):
                    try:
                        j_tc = json.loads(m_tc.group(1))
                    except Exception:
                        continue
                    tn = j_tc.get("name", "")
                    ag = j_tc.get("arguments")
                    if tn and isinstance(ag, dict) and len(ag) == 1 and isinstance(next(iter(ag.values())), str):
                        if _ACK_FOLLOW_RE.match(txt_for_tc, m_tc.end()) is not None:
                            sub_ack_str_counts[tn] = sub_ack_str_counts.get(tn, 0) + 1
            args_dens_sum += _measure_args_density(txt_for_tc, prim_tools)

        think_r = n_think / n_elig
        sys_match_r = n_sys_match / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        has_native_think = bool(think_r >= 0.50 * prim_think_rate)
        # Accept subsets with native <think> OR exact primary system prompt + tool-schema match
        if info["require_think"] and not has_native_think and sys_match_r < 0.50:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue
        if prim_tools and tm_r < 0.80:
            continue
        # When schema-canonicalizing aliased tools, require the full major primary tool suite to be present
        if sub_rename and len(prim_major_tools) >= 2 and not prim_major_tools.issubset(sub_tool_counts.keys()):
            continue
        # Detect single-string ack-only scratchpad tools in non-native-<think> subsets dynamically
        rw_tools = set()
        if info["require_think"] and not has_native_think and tc_tot > 0:
            for tn, cnt in sub_tool_counts.items():
                if cnt < 2:
                    continue
                ack_r = sub_ack_str_counts.get(tn, 0) / float(cnt)
                sub_rate = cnt / float(tc_tot)
                prim_rate = prim_tool_counts.get(tn, 0) / float(max(1, prim_tc_tot))
                if ack_r >= 0.70 and prim_rate < 0.02 and sub_rate >= max(0.005, 2.5 * prim_rate):
                    rw_tools.add(tn)
        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        args_dens = args_dens_sum / max(1, n_elig)
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "has_think": has_native_think,
            "sys_match_r": sys_match_r,
            "args_dens": args_dens,
            "rewrite_tools": rw_tools,
            "tool_rename": sub_rename,
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        dens_mult = (max(0.01, c["args_dens"]) / max(0.01, prim_args_dens)) ** 0.65
        sys_mult = 1.25 if c["sys_match_r"] >= 0.50 else 0.80
        stub_mult = 0.75 if c["strip_stub"] else 1.0
        c["eff"] = ((c["sz"] / max(1.0, mean_sz)) ** 0.5) * c["elig_frac"] * dens_mult * sys_mult * stub_mult
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(5, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["has_think"]:
            info["has_think"].add(sub)
        if c["sys_match_r"] >= 0.50:
            info["sys_matched"].add(sub)
        if c["rewrite_tools"]:
            info["rewrite_tools"][sub] = set(c["rewrite_tools"])
        if c["tool_rename"]:
            info["tool_rename"][sub] = dict(c["tool_rename"])
    return info


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tc: bool = True) -> bool:
    if require_tc and b"<tool_call>" not in raw:
        return False
    if require_think and b"<think>" not in raw:
        return False
    if require_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    return True


class _WorkerTok:
    """Zero-torch CopyTikTok reconstruction for isolated `close_fds=True` worker subprocesses."""

    def __init__(self, cfg: dict):
        import tiktoken

        self.system_bodies = cfg["system_bodies"]
        self.bos_id = int(cfg["bos_id"])
        self.eos_id = int(cfg["eos_id"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=cfg["pat_str"],
            mergeable_ranks=cfg["mergeable_ranks"],
            special_tokens=cfg["special_tokens"],
        )
        self._header_ids = self._enc.encode(_SYS_HDR_STR, allowed_special="all")

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYS_HDR_STR, start):
            start_body = start + len(_SYS_HDR_STR)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode_to_numpy(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        if hasattr(self._enc, "encode_to_numpy"):
            tail = self._enc.encode_to_numpy(rest, allowed_special="all")
        else:
            tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        if not prefix:
            return tail
        out = np.empty(len(prefix) + len(tail), dtype=tail.dtype)
        out[: len(prefix)] = prefix
        out[len(prefix) :] = tail
        return out


class _WorkerTagger:
    """Bit-exact zero-torch 9-category ToolArgsTokenTagger for isolated worker subprocesses."""

    def __init__(self, cfg: dict):
        self.pb_obj = np.asarray(cfg["pb"], dtype=object)
        self.pb_lens = cfg["pb_lens"]
        self.sh_id = cfg["sh_id"]
        self.eh_id = cfg["eh_id"]
        self.eot_id = cfg["eot_id"]
        self.asst_ids = cfg["asst_ids"]
        self.user_ids = cfg["user_ids"]
        self.sys_ids = cfg["sys_ids"]
        self.canon_lut = cfg["canon_lut"]
        self.enabled = bool(cfg["enabled"])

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

    def _tag_turns_fast(self, ids_no_eos: np.ndarray, alloc_len: int):
        n_ids = len(ids_no_eos)
        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return None

        full_cat = np.zeros(alloc_len, dtype=np.uint8)
        pb_obj = self.pb_obj
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0
        asst_spans = []

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                full_cat[c_start : q + 1] = 4
                if body_end > c_start:
                    asst_spans.append((c_start, body_end))
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

        if asst_spans:
            all_asst_ids = (
                ids_no_eos[asst_spans[0][0] : asst_spans[0][1]]
                if len(asst_spans) == 1
                else np.concatenate([ids_no_eos[cs:be] for cs, be in asst_spans])
            )
            b_all = b"".join(pb_obj[all_asst_ids].tolist())
            all_lens = pb_lens[all_asst_ids]
            all_cum = np.empty(len(all_asst_ids) + 1, dtype=np.int64)
            all_cum[0] = 0
            np.cumsum(all_lens, out=all_cum[1:])
            tok_off = 0
            for c_start, body_end in asst_spans:
                n_t = body_end - c_start
                b0 = int(all_cum[tok_off])
                b1 = int(all_cum[tok_off + n_t])
                cum_end = all_cum[tok_off + 1 : tok_off + n_t + 1]
                lens = all_lens[tok_off : tok_off + n_t]
                tok_off += n_t
                if b1 <= b0:
                    continue

                pos = b0 + 1 if b_all[b0] == 10 else b0
                if b1 - pos >= 7 and b_all[pos : pos + 7] == b"<think>":
                    mt = _THINK_B.match(b_all, pos, b1)
                    pos = mt.end() if mt else b1

                body_cat = full_cat[c_start:body_end]
                if pos > b0:
                    i_th = int(np.searchsorted(cum_end, pos, side="right"))
                    if i_th > 0:
                        if np.all(lens[:i_th] > 0):
                            body_cat[:i_th] = 3
                        else:
                            body_cat[:i_th][lens[:i_th] > 0] = 3

                if pos < b1 and b_all.find(b"<tool_call>", pos, b1) >= 0:
                    has_zero = not bool(np.all(lens > 0))
                    for m in _TOOL_B.finditer(b_all, pos, b1):
                        i0 = int(np.searchsorted(cum_end, m.start() + 1, side="left"))
                        i1 = int(np.searchsorted(cum_end, m.end(), side="right"))
                        if i1 > i0:
                            if has_zero:
                                body_cat[i0:i1][lens[i0:i1] > 0] = 5
                            else:
                                body_cat[i0:i1] = 5
                    for m in _ARGS_B.finditer(b_all, pos, b1):
                        i0 = int(np.searchsorted(cum_end, m.start(1) + 1, side="left"))
                        i1 = int(np.searchsorted(cum_end, m.end(1), side="right"))
                        if i1 > i0:
                            if has_zero:
                                body_cat[i0:i1][lens[i0:i1] > 0] = 6
                            else:
                                body_cat[i0:i1] = 6
        return full_cat

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)
        full_cat = self._tag_turns_fast(ids_no_eos, max(n_ids, c_hi))
        if full_cat is None:
            return np.full(out_len, 6, dtype=np.uint8)

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            if len(self.canon_lut) <= 65536:
                c32 = canon_ids.astype(np.uint32, copy=False)
                bg_canon = (c32[:-1] << np.uint32(16)) | c32[1:]
            else:
                bg_canon = (canon_ids[:-1] << 20) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()

    def tag_session_with_span_ref(self, ids_no_eos: np.ndarray, full_len: int = None):
        """Exact 9-category tagger + per-token window-local distance metadata `span_ref` (`int32`),
        100% bit-identical to `train.ToolArgsTokenTagger.tag_session_with_span_ref`."""
        n_ids = len(ids_no_eos)
        out_len = n_ids if full_len is None else int(full_len)
        span_ref = np.full(out_len, -1, dtype=np.int32)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8), span_ref
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8), span_ref

        full_cat = self._tag_turns_fast(ids_no_eos, max(n_ids, out_len))
        if full_cat is None:
            return np.full(out_len, 6, dtype=np.uint8), span_ref

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            if len(self.canon_lut) <= 65536:
                c32 = canon_ids.astype(np.uint32, copy=False)
                bg_canon = (c32[:-1] << np.uint32(16)) | c32[1:]
            else:
                bg_canon = (canon_ids[:-1] << 20) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            if len(q_c) > 0:
                uq_s = np.sort((u_c.astype(np.int64) << 32) | (q_c.astype(np.int64) & 0xFFFFFFFF))
                key_arg = (inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF)
                idx_self = np.searchsorted(uq_s, key_arg, side="left")
                has_prev = idx_self > 0
                prev_idx = np.maximum(0, idx_self - 1)
                same_u = has_prev & ((uq_s[prev_idx] >> 32) == inv_arg)
                if np.any(same_u):
                    prev_q = (uq_s[prev_idx[same_u]] & 0xFFFFFFFF).astype(np.int64)
                    ap_cpy = arg_pos[same_u]
                    full_cat[ap_cpy] = 7
                    valid_ap = ap_cpy < out_len
                    if np.any(valid_ap):
                        span_ref[ap_cpy[valid_ap]] = np.minimum(
                            0x3FFFFFFF, (ap_cpy[valid_ap] - prev_q[valid_ap])
                        ).astype(np.int32)

                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                m_v = (q_c < last_i_arg[u_c]) & rare_u[u_c]
                if np.any(m_v):
                    q_v = q_c[m_v]
                    u_v = u_c[m_v]
                    arg_uq = np.sort((inv_arg.astype(np.int64) << 32) | (i_arg.astype(np.int64) & 0xFFFFFFFF))
                    key_src = (u_v.astype(np.int64) << 32) | ((q_v.astype(np.int64) + 1) & 0xFFFFFFFF)
                    idx_cons = np.minimum(len(arg_uq) - 1, np.searchsorted(arg_uq, key_src, side="left"))
                    min_arg_pos = ((arg_uq[idx_cons] & 0xFFFFFFFF).astype(np.int64)) + 1

                    earliest_ap = np.full(n_ids, n_ids + 1, dtype=np.int64)
                    np.minimum.at(earliest_ap, q_v, min_arg_pos)
                    np.minimum.at(earliest_ap, q_v + 1, min_arg_pos)

                    cat_slice = full_cat[:n_ids]
                    orig_elig = (cat_slice == 0) | (cat_slice == 3)
                    is_src = (earliest_ap <= n_ids) & orig_elig
                    if np.any(is_src):
                        s_pos = np.flatnonzero(is_src)
                        orig_3 = (cat_slice[s_pos] == 3).astype(np.int32)
                        cat_slice[s_pos] = 8
                        vs = s_pos < out_len
                        if np.any(vs):
                            sp_v = s_pos[vs]
                            lead = np.minimum(0x1FFFFFFF, earliest_ap[sp_v] - sp_v).astype(np.int32)
                            span_ref[sp_v] = (lead << 1) | orig_3[vs]

        return full_cat[:out_len].copy(), span_ref


def recalibrate_window_cats(c_sub: np.ndarray, ref_sub: np.ndarray, sf: int = 0, L: int = None) -> np.ndarray:
    """O(L) exact window-local recalibration of `cat=7` (`args_copy -> args_synth`) and `cat=8` (`copy_src -> 0/3`)."""
    out = np.asarray(c_sub, dtype=np.uint8).copy()
    if len(out) == 0:
        return out
    if L is None:
        L = int(sf) + len(out)
    k_arr = np.arange(int(sf), int(sf) + len(out), dtype=np.int32)
    m7 = (out == 7) & (ref_sub > k_arr)
    if np.any(m7):
        out[m7] = 6
    m8 = (out == 8) & (ref_sub >= 0)
    if np.any(m8):
        drop8 = m8 & ((k_arr + (ref_sub >> 1)) >= int(L))
        if np.any(drop8):
            out[drop8] = np.where((ref_sub[drop8] & 1) != 0, 3, 0).astype(np.uint8)
    return out


def _read_exact(pipe, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = pipe.readinto(mv[got:])
        if not r:
            return b""
        got += r
    return bytes(buf)


class ExtraWindowStream:
    """Per-rank non-blocking out-of-process feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        max_queue: int = 40,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        use_mp: bool = True,
        prefix_min_warm: int = 128,
        prefix_ramp_end: int = 4096,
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
        self.exclude_repos = set(exclude_repos_canon or ())
        self.prefix_min_warm = int(prefix_min_warm)
        self.prefix_ramp_end = int(prefix_ramp_end)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._has_think_subs = set()
        self._rewrite_tools = {}
        self._tool_rename = {}
        self._sys_matched_subs = set()

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._has_think_subs = set(info.get("has_think", ()))
            self._rewrite_tools = {k: set(v) for k, v in (info.get("rewrite_tools") or {}).items()}
            self._tool_rename = {k: dict(v) for k, v in (info.get("tool_rename") or {}).items()}
            self._sys_matched_subs = set(info.get("sys_matched", ()))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._has_think_subs = set(info.get("has_think", ()))
            self._rewrite_tools = {k: set(v) for k, v in (info.get("rewrite_tools") or {}).items()}
            self._tool_rename = {k: dict(v) for k, v in (info.get("tool_rename") or {}).items()}
            self._sys_matched_subs = set(info.get("sys_matched", ()))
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
        self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0
        self._p_extra = 0.0
        self._target_T = int(target_T)
        self._max_queue = max(12, int(max_queue))
        self._use_mp = bool(use_mp)
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=self._max_queue)
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Subprocess worker state (fork-free `subprocess.Popen(close_fds=True)`: zero CUDA/NCCL/Gloo
        # fork hazards, zero torch import in workers, zero Python GIL contention on GPU main process)
        self._mp_procs = []
        self._drain_thrs = []
        self._cfg_path = None

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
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
            if sub in self._lang_sorted_subs:
                flags += "L"
            if sub in self._strip_stub_subs:
                flags += "S"
            if sub in self._rewrite_tools:
                flags += "R"
            if sub in self._tool_rename:
                flags += "C"
            if sub in self._sys_matched_subs:
                flags += "P"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def _build_worker_cfg(self, buckets: list) -> dict:
        return {
            "tok": {
                "pat_str": self.ctok.pat_str,
                "mergeable_ranks": self.ctok.mergeable_ranks,
                "special_tokens": self.ctok.special_tokens,
                "system_bodies": getattr(self.ctok, "system_bodies", {}),
                "bos_id": int(self.bos_id),
                "eos_id": int(self.eos_id),
            },
            "tag": {
                "pb": self.tagger.pb,
                "pb_lens": self.tagger.pb_lens,
                "sh_id": self.tagger.sh_id,
                "eh_id": self.tagger.eh_id,
                "eot_id": self.tagger.eot_id,
                "asst_ids": self.tagger.asst_ids,
                "user_ids": self.tagger.user_ids,
                "sys_ids": self.tagger.sys_ids,
                "canon_lut": self.tagger.canon_lut,
                "enabled": bool(self.tagger.enabled),
            },
            "subset_paths": dict(self._subset_paths),
            "lang_sorted_subs": sorted(self._lang_sorted_subs),
            "strip_stub_subs": sorted(self._strip_stub_subs),
            "has_think_subs": sorted(self._has_think_subs),
            "rewrite_tools": {k: sorted(v) for k, v in self._rewrite_tools.items()},
            "tool_rename": {k: dict(v) for k, v in self._tool_rename.items()},
            "exclude_repos": sorted(self.exclude_repos),
            "rank": int(self.rank),
            "world": int(self.world),
            "seed": int(self.seed),
            "require_res1": bool(self.require_res1),
            "require_think": bool(self.require_think),
            "require_tool_call": bool(self.require_tool_call),
            "lang_sorted_stride": int(self.lang_sorted_stride),
            "prefix_min_warm": int(self.prefix_min_warm),
            "prefix_ramp_end": int(self.prefix_ramp_end),
            "buckets": buckets,
        }

    def start(self) -> bool:
        if not self.enabled or self._threads or self._mp_procs:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if (
            self._use_mp
            and hasattr(self.ctok, "mergeable_ranks")
            and hasattr(self.tagger, "canon_lut")
            and os.path.isfile(os.path.abspath(__file__))
        ):
            try:
                cfg = self._build_worker_cfg(buckets)
                fd, cfg_path = tempfile.mkstemp(prefix=f"extra_cfg_r{self.rank}_", suffix=".pkl")
                with os.fdopen(fd, "wb") as f:
                    pickle.dump(cfg, f, protocol=pickle.HIGHEST_PROTOCOL)
                self._cfg_path = cfg_path
                worker_env = dict(os.environ)
                worker_env["CUDA_VISIBLE_DEVICES"] = ""
                worker_env["OMP_NUM_THREADS"] = "1"
                worker_env["MKL_NUM_THREADS"] = "1"
                worker_env["OPENBLAS_NUM_THREADS"] = "1"
                worker_env["RAYON_NUM_THREADS"] = "1"
                worker_script = os.path.abspath(__file__)
                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    p = subprocess.Popen(
                        [sys.executable, worker_script, cfg_path, str(wid), str(int(self._target_T))],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        close_fds=True,
                        env=worker_env,
                    )
                    self._mp_procs.append(p)
                    dt = threading.Thread(
                        target=self._pipe_drain_loop,
                        args=(p,),
                        name=f"extra_drain_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    dt.start()
                    self._drain_thrs.append(dt)
                return True
            except Exception:
                self.stop()

        for wid, sched in enumerate(buckets):
            if not sched:
                continue
            t = threading.Thread(
                target=self._producer_loop,
                args=(wid, sched),
                name=f"extra_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)
        return True

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def get_prob(self) -> float:
        return self._p_extra if self.enabled else 0.0

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            msg = f"{T}\n".encode("ascii")
            for p in self._mp_procs:
                if p.stdin is not None and p.poll() is None:
                    try:
                        p.stdin.write(msg)
                        p.stdin.flush()
                    except Exception:
                        pass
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
        for p in self._mp_procs:
            try:
                if p.stdin is not None:
                    try:
                        p.stdin.write(b"0\n")
                        p.stdin.flush()
                    except Exception:
                        pass
                    try:
                        p.stdin.close()
                    except Exception:
                        pass
            except Exception:
                pass
            if p.poll() is None:
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in self._mp_procs:
            try:
                p.wait(timeout=1.0)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
        self._mp_procs = []
        for dt in self._drain_thrs:
            dt.join(timeout=1.0)
        self._drain_thrs = []
        if self._cfg_path:
            try:
                os.unlink(self._cfg_path)
            except OSError:
                pass
            self._cfg_path = None
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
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

    def _tag_doc_slice(self, ids: np.ndarray, lo: int, hi: int) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        out = np.zeros(hi - lo, dtype=np.uint8)
        c_hi = min(hi, n_body)
        if c_hi > lo:
            out[: c_hi - lo] = self.tagger.tag_session_slice(ids[:n_body], lo, c_hi)
        return out

    def _tag_doc_full(self, ids: np.ndarray):
        n = len(ids)
        if n <= 0:
            return np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.int32)
        n_body = n - 1 if int(ids[-1]) == self.eos_id else n
        return self.tagger.tag_session_with_span_ref(ids[:n_body], n)

    def _build_long_doc_windows(
        self, ids: np.ndarray, cats_doc: np.ndarray, refs_doc: np.ndarray, T: int, doc_seq: int, out_dtype=np.int64
    ):
        """Eval-aligned `w==0` + non-dump stride-`T//2` windowing with exact `span_ref` window-local
        `cat=7/8` recalibration and CopySafe orphan-only prefix ramp (matched 1:1 to `assemble_and_tag_bin_fast`).
        """
        L = len(ids)
        if L == T:
            return [(ids[:T].astype(out_dtype, copy=True), cats_doc[:T].copy(), np.full(T, 255, dtype=np.uint8))]

        half_T = max(1, T // 2)
        n_win = (L - T + half_T - 1) // half_T + 1
        warm_hi = (
            min(T, max(2, (self.prefix_ramp_end * T) // 32768))
            if self.prefix_ramp_end > 0
            else min(2048, T // 4)
        )
        cand_los = []
        for w_i in range(n_win):
            lo_c = 0 if w_i == 0 else (max(1, L - T) if w_i == n_win - 1 else w_i * half_T)
            sf_c = 0 if lo_c == 0 else min(warm_hi, lo_c)
            if w_i == 0:
                cand_los.append(0)
            else:
                sl = cats_doc[lo_c + sf_c : lo_c + T]
                if np.any((sl == 6) | (sl == 7)):
                    cand_los.append(lo_c)

        m_cand = len(cand_los)
        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
        if m_cand <= 1:
            offs_list = [(cand_los[0], 0)]
        elif L < T + half_T:
            offs_list = [(cand_los[min(m_cand - 1, int(phase * m_cand))], 0)]
        elif m_cand == 2:
            o1, o2 = cand_los[0], cand_los[1]
            ov = max(0, (o1 + T) - o2)
            offs_list = [(o1, 0), (o2, ov)] if (o2 - o1 >= half_T) else [(cand_los[int(phase * 2)], 0)]
        else:
            i1 = min(m_cand - 1, int(phase * m_cand))
            i2 = (i1 + max(1, m_cand // 2)) % m_cand
            o1, o2 = (cand_los[i1], cand_los[i2]) if cand_los[i1] <= cand_los[i2] else (cand_los[i2], cand_los[i1])
            if o2 - o1 >= half_T:
                offs_list = [(o1, 0), (o2, max(0, (o1 + T) - o2))]
            else:
                offs_list = [(cand_los[i1], 0)]

        out_wins = []
        for off, ov_hard in offs_list:
            prepend_bos = (off > 0) and (int(ids[off]) != self.bos_id) and (T >= 2)
            if prepend_bos:
                dst_p = 1
                Lb = T - 1
                w_ids = np.empty(T, dtype=out_dtype)
                w_ids[0] = self.bos_id
                w_ids[1:] = ids[off : off + Lb].astype(out_dtype, copy=False)
            else:
                dst_p = 0
                Lb = T
                w_ids = ids[off : off + T].astype(out_dtype, copy=True)

            w_cats = np.zeros(T, dtype=np.uint8)
            w_elig = np.zeros(T, dtype=np.uint8)
            raw_c = cats_doc[off : off + Lb].copy()
            is_cropped = (off > 0) or ((off + Lb) < L)

            if off <= 0 and ov_hard <= 0:
                if is_cropped:
                    raw_c = recalibrate_window_cats(raw_c, refs_doc[off : off + Lb], sf=0, L=Lb)
                w_cats[dst_p : dst_p + Lb] = raw_c
                w_elig[dst_p : dst_p + Lb] = 255
            elif self.prefix_ramp_end > 0:
                w_lo = min(Lb, max(int(ov_hard), max(2, (self.prefix_min_warm * T) // 32768)))
                w_hi = min(Lb, max(w_lo, (self.prefix_ramp_end * T) // 32768))
                if is_cropped and w_lo < Lb:
                    ref_sl = refs_doc[off + w_lo : off + Lb]
                    orphan_pref = None
                    if w_hi > w_lo:
                        k_pref = np.arange(w_lo, w_hi, dtype=np.int32)
                        orphan_pref = (raw_c[w_lo:w_hi] == 7) & (ref_sl[: w_hi - w_lo] > k_pref)
                    raw_c[w_lo:Lb] = recalibrate_window_cats(raw_c[w_lo:Lb], ref_sl, sf=w_lo, L=Lb)
                    if w_hi > w_lo:
                        ramp = np.linspace(64.0, 255.0, w_hi - w_lo).round().astype(np.uint8)
                        if orphan_pref is not None and np.any(orphan_pref):
                            ramp[orphan_pref] = 0
                        w_elig[dst_p + w_lo : dst_p + w_hi] = ramp
                elif w_hi > w_lo:
                    ramp = np.linspace(64.0, 255.0, w_hi - w_lo).round().astype(np.uint8)
                    w_elig[dst_p + w_lo : dst_p + w_hi] = ramp
                if Lb > w_hi:
                    w_elig[dst_p + w_hi : dst_p + Lb] = 255
                w_cats[dst_p : dst_p + Lb] = raw_c
            else:
                sf_leg = min(max(1, Lb // 2), max(int(ov_hard), min(2048, T // 4) if off > 0 else 0))
                if is_cropped and sf_leg < Lb:
                    raw_c[sf_leg:Lb] = recalibrate_window_cats(
                        raw_c[sf_leg:Lb], refs_doc[off + sf_leg : off + Lb], sf=sf_leg, L=Lb
                    )
                w_cats[dst_p : dst_p + Lb] = raw_c
                if sf_leg < Lb:
                    w_elig[dst_p + sf_leg : dst_p + Lb] = 255

            out_wins.append((w_ids, w_cats, w_elig))
        return out_wins

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        sub_req_think = self.require_think and (sub in self._has_think_subs)
        rw_tools = self._rewrite_tools.get(sub)
        rename_map = self._tool_rename.get(sub)
        mod = self.world * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, sub_req_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if self.exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if rename_map:
                    txt = _apply_tool_rename(txt, rename_map)
                if rw_tools:
                    txt = _rewrite_non_primary_reasoning_tools(txt, rw_tools)
                if sub_req_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _pipe_drain_loop(self, proc: subprocess.Popen) -> None:
        """Lightweight receiver thread: reads raw binary packets from isolated subprocess stdout pipe."""
        pipe = proc.stdout
        if pipe is None:
            return
        hdr_sz = _PKT_HDR.size
        try:
            while not self._stop_evt.is_set():
                with self._lock:
                    full = len(self._win_q) >= (self._max_queue - 2)
                if full:
                    self._stop_evt.wait(0.015)
                    continue
                hdr_b = _read_exact(pipe, hdr_sz)
                if not hdr_b:
                    break
                magic, T, d_read, d_kept = _PKT_HDR.unpack(hdr_b)
                if magic != _PKT_MAGIC or T <= 0:
                    break
                payload = _read_exact(pipe, 6 * T)
                if not payload:
                    break
                self.docs_read += int(d_read)
                self.docs_kept += int(d_kept)
                if T != int(self._target_T):
                    continue
                ids_i64 = np.frombuffer(payload, dtype=np.uint32, count=T, offset=0).astype(np.int64)
                cats_u8 = np.frombuffer(payload, dtype=np.uint8, count=T, offset=4 * T).copy()
                elig_u8 = np.frombuffer(payload, dtype=np.uint8, count=T, offset=5 * T).copy()
                with self._lock:
                    self._win_q.append((ids_i64, cats_u8, elig_u8))
                    self.wins_produced += 1
        except Exception:
            return

    def _make_window_elig_u8(self, T: int, off: int, ov_hard: int, w_cats: np.ndarray = None) -> np.ndarray:
        w_elig = np.full(T, 255, dtype=np.uint8)
        if off <= 0 and ov_hard <= 0:
            return w_elig
        if self.prefix_ramp_end > 0:
            w_lo = min(T, max(int(ov_hard), max(2, (self.prefix_min_warm * T) // 32768)))
            w_elig[:w_lo] = 0
            w_hi = min(T, max(w_lo, (self.prefix_ramp_end * T) // 32768))
            if w_hi > w_lo:
                ramp = np.linspace(64.0, 255.0, w_hi - w_lo).round().astype(np.uint8)
                if w_cats is not None and off > 0:
                    # CopySafe: mask args_copy (cat==7) inside continuation prefix whose antecedent may precede `off`
                    ramp[w_cats[w_lo:w_hi] == 7] = 0
                w_elig[w_lo:w_hi] = ramp
        else:
            sf_leg = min(max(1, T // 2), max(int(ov_hard), min(2048, T // 4) if off > 0 else 0))
            if sf_leg > 0:
                w_elig[:sf_leg] = 0
        return w_elig

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        open_bins = []
        pack_T = 0
        doc_seq = wid * 1000003

        def _new_bin(T: int):
            return [
                np.full(T, self.bos_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ]

        def _reset_pack(T: int):
            nonlocal open_bins, pack_T
            open_bins = []
            pack_T = T

        def _emit_window(ids_1d, cats_1d, elig_1d):
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                cats_doc, refs_doc = self._tag_doc_full(ids)
                if L >= T:
                    for w_ids, w_cats, w_elig in self._build_long_doc_windows(
                        ids, cats_doc, refs_doc, T, doc_seq, out_dtype=np.int64
                    ):
                        _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = cats_doc
                    best_i = -1
                    best_rem = T + 1
                    for bi, b in enumerate(open_bins):
                        rem = T - b[3]
                        if rem >= L and rem < best_rem:
                            best_rem = rem
                            best_i = bi
                    if best_i < 0:
                        if len(open_bins) >= _OPEN_BINS:
                            full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                            fb = open_bins.pop(full_i)
                            _pad_tail_2048(fb[0], fb[3], T, self.eos_id, self.bos_id)
                            _emit_window(fb[0], fb[1], fb[2])
                        open_bins.append(_new_bin(T))
                        best_i = len(open_bins) - 1
                    b = open_bins[best_i]
                    bp = b[3]
                    b[0][bp : bp + L] = ids
                    b[1][bp : bp + L] = cats
                    b[2][bp : bp + L] = 255
                    bp += L
                    b[3] = bp
                    if bp >= T - 256:
                        open_bins.pop(best_i)
                        _pad_tail_2048(b[0], bp, T, self.eos_id, self.bos_id)
                        _emit_window(b[0], b[1], b[2])
        except BaseException:
            return


def _run_subprocess_worker(cfg_path: str, wid: int, init_T: int) -> None:
    """Isolated zero-torch worker process (`subprocess.Popen(..., close_fds=True)`):
    streams raw binary `(ids_u32, cats_u8, elig_u8)` packets over stdout with zero fork hazards."""
    try:
        os.nice(5)
    except Exception:
        pass
    with open(cfg_path, "rb") as f:
        cfg = pickle.load(f)
    sched = cfg["buckets"][wid]
    if not sched:
        return

    s = ExtraWindowStream.__new__(ExtraWindowStream)
    s.ctok = _WorkerTok(cfg["tok"])
    s.tagger = _WorkerTagger(cfg["tag"])
    s.bos_id = int(cfg["tok"]["bos_id"])
    s.eos_id = int(cfg["tok"]["eos_id"])
    s.rank = int(cfg["rank"])
    s.world = int(cfg["world"])
    s.seed = int(cfg["seed"])
    s.require_res1 = bool(cfg["require_res1"])
    s.require_think = bool(cfg["require_think"])
    s.require_tool_call = bool(cfg["require_tool_call"])
    s.lang_sorted_stride = int(cfg["lang_sorted_stride"])
    s.exclude_repos = set(cfg["exclude_repos"])
    s.prefix_min_warm = int(cfg["prefix_min_warm"])
    s.prefix_ramp_end = int(cfg["prefix_ramp_end"])
    s._subset_paths = dict(cfg["subset_paths"])
    s._lang_sorted_subs = set(cfg["lang_sorted_subs"])
    s._strip_stub_subs = set(cfg["strip_stub_subs"])
    s._has_think_subs = set(cfg["has_think_subs"])
    s._rewrite_tools = {k: set(v) for k, v in cfg["rewrite_tools"].items()}
    s._tool_rename = {k: dict(v) for k, v in (cfg.get("tool_rename") or {}).items()}
    s._stop_evt = threading.Event()
    s.docs_read = 0
    s.docs_kept = 0

    target_T_box = [int(init_T)]

    def _ctrl_loop():
        try:
            for line in sys.stdin.buffer:
                txt = line.strip()
                if not txt:
                    continue
                val = int(txt)
                if val <= 0:
                    s._stop_evt.set()
                    os._exit(0)
                target_T_box[0] = val
        except Exception:
            pass
        s._stop_evt.set()
        os._exit(0)

    threading.Thread(target=_ctrl_loop, daemon=True).start()

    out = sys.stdout.buffer
    uniq_subs = sorted(set(sched))
    iters = {sub: s._iter_subset_docs(sub) for sub in uniq_subs}
    sched_pos = (s.rank + wid) % len(sched)
    open_bins = []
    pack_T = 0
    doc_seq = wid * 1000003
    last_r = 0
    last_k = 0

    def _new_bin(T: int):
        return [
            np.full(T, s.bos_id, dtype=np.uint32),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
            0,
        ]

    def _reset_pack(T: int):
        nonlocal open_bins, pack_T
        open_bins = []
        pack_T = T

    def _write_pkt(ids_u32: np.ndarray, cats_u8: np.ndarray, elig_u8: np.ndarray) -> bool:
        nonlocal last_r, last_k
        dr = s.docs_read - last_r
        dk = s.docs_kept - last_k
        last_r = s.docs_read
        last_k = s.docs_kept
        T_len = len(ids_u32)
        hdr = _PKT_HDR.pack(_PKT_MAGIC, T_len, dr, dk)
        try:
            out.write(hdr)
            out.write(ids_u32.tobytes())
            out.write(cats_u8.tobytes())
            out.write(elig_u8.tobytes())
            out.flush()
            return True
        except (BrokenPipeError, OSError):
            s._stop_evt.set()
            return False

    try:
        while not s._stop_evt.is_set():
            T = int(target_T_box[0])
            if pack_T != T:
                _reset_pack(T)

            sub = sched[sched_pos]
            sched_pos = (sched_pos + 1) % len(sched)
            try:
                txt = next(iters[sub])
            except StopIteration:
                continue

            ids = s._encode_one(txt)
            L = len(ids)
            if L < 64:
                continue
            doc_seq += 1

            cats_doc, refs_doc = s._tag_doc_full(ids)
            if L >= T:
                for w_ids, w_cats, w_elig in s._build_long_doc_windows(
                    ids, cats_doc, refs_doc, T, doc_seq, out_dtype=np.uint32
                ):
                    if s._stop_evt.is_set() or int(target_T_box[0]) != T:
                        break
                    if not _write_pkt(w_ids, w_cats, w_elig):
                        return
            else:
                cats = cats_doc
                best_i = -1
                best_rem = T + 1
                for bi, b in enumerate(open_bins):
                    rem = T - b[3]
                    if rem >= L and rem < best_rem:
                        best_rem = rem
                        best_i = bi
                if best_i < 0:
                    if len(open_bins) >= _OPEN_BINS:
                        full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                        fb = open_bins.pop(full_i)
                        _pad_tail_2048(fb[0], fb[3], T, s.eos_id, s.bos_id)
                        if not _write_pkt(fb[0], fb[1], fb[2]):
                            return
                    open_bins.append(_new_bin(T))
                    best_i = len(open_bins) - 1
                b = open_bins[best_i]
                bp = b[3]
                b[0][bp : bp + L] = ids.astype(np.uint32, copy=False)
                b[1][bp : bp + L] = cats
                b[2][bp : bp + L] = 255
                bp += L
                b[3] = bp
                if bp >= T - 256:
                    open_bins.pop(best_i)
                    _pad_tail_2048(b[0], bp, T, s.eos_id, s.bos_id)
                    if not _write_pkt(b[0], b[1], b[2]):
                        return
    except BaseException:
        return


if __name__ == "__main__":
    if len(sys.argv) >= 4:
        _run_subprocess_worker(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

