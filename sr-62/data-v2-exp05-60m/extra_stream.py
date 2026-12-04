"""Zero-stall out-of-process `<train_dir>/extra/` streaming, Zero-Hardcoding Value-Statistical
Universal Schema Transducer v2 (UST-v2), post-transduction `<tool_call>` JSD weighting,
anti-loop truncation, per-prompt CRC32 dedup, Weyl-QMC arg-dense windowing & 9-category tagging.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- ZERO hardcoded subset names, tool names, argument field names, path prefixes, response wrapper keys,
  or language names: `auto_discover_subsets(train_dir)` profiles stratified samples of the primary split
  and every `<train_dir>/extra/*` subset in parallel at runtime, inferring:
    1. Target primary roles (`EXEC`, `EDIT`, `VIEW`, `CREATE`, `TERM`), modal JSON key emission order,
       workspace root/version-slug conventions, and `<tool_response>` format purely from value statistics
       (`path_r`, `str_r`, `int_r`, `rng_r`, `sp_r`, `nl_r`, `sym_d`, `prior_match_r`, `last_rate`),
    2. Lossless cross-harness transduction (modal primary key order, `VIEW` range conversion,
       `EXEC` `cwd` prepend, foreign workspace root/slug normalization, value-driven JSON `<tool_response>`
       unwrapping, learned foreign `<tool_response>` header prefix stripping, modal primary system-body
       macro collapse),
    3. Post-transduction `<tool_call>` hashed byte-4-gram negative-JSD z-score weighting combined with
       runtime language-diversity & purity,
    4. Anti-loop repetitive-tail truncation, per-prompt CRC32 dedup, holdout repo + holdout prompt CRC
       exclusion, and window-scoped `[lo, hi)` `args_synth` vs `args_copy` tagging on mid-doc slices.
- Zero GIL contention & zero GPU startup stall: CUDA-free `subprocess.Popen([sys.executable, "-I", ...])`
  workers stream binary `(ids, cats, elig)` frames over OS pipes with stride-2048 tail padding (`<= 11`
  `cu_seqlens` segments on padded windows).
"""
import atexit
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import mmap
import os
import pickle
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import weakref
import zlib

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_VER_SUFFIX_CAP_RE = re.compile(r"(__\d+(?:\.\d+)*)$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"
_USR_MARK = "<|start_header_id|>user<|end_header_id|>"
_ASST_MARK = "<|start_header_id|>assistant<|end_header_id|>"
_EOT_TAG = "<|eot_id|>"
_CTRL_STRUCT = struct.Struct("<qqq")
_FRAME_HDR = struct.Struct("<IIII")
_FRAME_MAGIC = 0x45585732
_TAG_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TAG_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_TAG_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TC_SPAN_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TC_FULL_RE = re.compile(r"(<tool_call>\s*)(\{.*?\})(\s*</tool_call>)", re.DOTALL)
_TR_FULL_RE = re.compile(r"(<tool_response>)(.*?)(</tool_response>)", re.DOTALL)
_TR_PREFIX_RE = re.compile(r"^([A-Z][A-Z0-9_ ]{1,24}:\n)")
_PATH_PREFIX_RE = re.compile(r"(/[A-Za-z0-9_.-]+/)(?:[A-Za-z0-9_.-]+)")
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_EMPTY_TAIL_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def extract_user_prompt_crc(text: str) -> int:
    """Compute unsigned CRC32 of the first user turn strictly via chat template tags."""
    if not text:
        return 0
    u0 = text.find(_USR_MARK)
    if u0 < 0:
        return 0
    b0 = u0 + len(_USR_MARK)
    b1 = text.find(_EOT_TAG, b0, b0 + 32768)
    if b1 < 0:
        b1 = min(len(text), b0 + 8192)
    span = text[b0:b1].strip()
    if len(span) < 16:
        return 0
    return int(zlib.crc32(span.encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def _pad_tail_64(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Pad `bos_id`-initialized tail with `BN=64` Triton tile-aligned `eos_id` markers (`0` FA3 far-field padding)."""
    if pos < T:
        if pos > 0 and int(ids[pos - 1]) != eos_id:
            ids[pos] = eos_id
            pos += 1
        first_63 = ((pos >> 6) + 1) * 64 - 1
        if first_63 < T:
            ids[first_63:T:64] = eos_id


def _make_prefix_ramp_u8(L: int, off: int, ctx_warmup: int, ramp_end: int, ramp_floor: float) -> np.ndarray:
    """Build `uint8` (`0..255`) per-token loss-eligibility ramp for a window starting at `off`."""
    w = np.full(L, 255, dtype=np.uint8)
    if off <= 0:
        return w
    sf_zero = min(max(0, int(ctx_warmup)), L // 4, off)
    if sf_zero > 0:
        w[:sf_zero] = 0
    r_end = min(max(0, int(ramp_end)), L // 4, off)
    if r_end > sf_zero:
        fl = max(0.0, min(1.0, float(ramp_floor)))
        n_r = r_end - sf_zero
        ramp = np.linspace(fl * 255.0, 255.0, n_r, endpoint=False, dtype=np.float32)
        w[sf_zero:r_end] = np.clip(np.rint(ramp), 1, 255).astype(np.uint8)
    return w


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


def _sample_gz_objs(path: str, max_lines: int = 48, require_res1: bool = False, max_elig: int = 24) -> list:
    out = []
    n_elig = 0
    raws = _sample_gz_lines(path, max_lines=max_lines)
    for ln in raws:
        try:
            obj = json.loads(ln)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        out.append(obj)
        if (not require_res1) or (obj.get("resolved") in (1, True)):
            n_elig += 1
            if n_elig >= max_elig:
                break
    return out


def _extract_system_body(txt: str):
    p_hdr = txt.find(_SYSTEM_HEADER, 0, 128)
    if p_hdr < 0:
        return None
    b0 = p_hdr + len(_SYSTEM_HEADER)
    b1 = txt.find(_EOT_TAG, b0, b0 + 40960)
    if b1 < 0:
        return None
    return b0, b1, txt[b0:b1]


def _replace_system_body(txt: str, target_body: str) -> str:
    if not target_body:
        return txt
    info = _extract_system_body(txt)
    if info is None:
        return txt
    b0, b1, cur_body = info
    if cur_body == target_body:
        return txt
    return txt[:b0] + target_body + txt[b1:]


def _strip_trailing_empty_args_turn(txt: str) -> str:
    """Strip a terminal stub assistant turn whose final tool call has empty `{}` arguments."""
    if '"arguments": {}' not in txt and '"arguments":{}' not in txt and '"arguments": { }' not in txt:
        return txt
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
    # Fallback: trim just the trailing empty-args stub call if within 480 chars of end
    if (len(txt) - last_m.start()) < 480:
        return txt[: last_m.start()].rstrip() + _EOT_TAG
    return txt


def _unwrap_json_tool_response(match: re.Match) -> str:
    """Value-driven JSON `<tool_response>` unwrapper with zero hardcoded field names."""
    body = match.group(2)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                str_vals = [v for v in obj.values() if isinstance(v, str) and v]
                if not str_vals:
                    return match.group(0)
                if len(str_vals) == 1:
                    return match.group(1) + str_vals[0] + match.group(3)
                longest = max(str_vals, key=len)
                tot_len = sum(len(v) for v in str_vals)
                long_vals = [v for v in str_vals if len(v) >= 120]
                if len(long_vals) >= 2 and len(longest) < 0.80 * tot_len:
                    top2_set = set(id(v) for v in sorted(long_vals, key=len, reverse=True)[:2])
                    ordered = [v for v in long_vals if id(v) in top2_set][:2]
                    return match.group(1) + ordered[0] + "\n...\n" + ordered[1] + match.group(3)
                return match.group(1) + longest + match.group(3)
        except Exception:
            pass
    return match.group(0)


def _is_path_str(v) -> bool:
    if not isinstance(v, str) or not v or "\n" in v or len(v) > 320:
        return False
    s = v.strip()
    return s.startswith("/") and len(s) >= 3 and " " not in s


def _is_range_val(v) -> bool:
    return (
        isinstance(v, list)
        and len(v) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    )


def _code_sym_density(s: str) -> float:
    if not s:
        return 0.0
    sym = sum(1 for ch in s if ch in "/|&><=$;'\"`\\-_()[]{}*?:.")
    return sym / float(len(s))


def _extract_calls_with_context(texts: list, max_calls_per_doc: int = 32) -> list:
    """Return list of (doc_idx, call_idx, is_last, name, args_dict, prior_tail)."""
    recs = []
    for di, t in enumerate(texts):
        if not isinstance(t, str) or "<tool_call>" not in t:
            continue
        matches = list(_TC_FULL_RE.finditer(t))
        n_m = len(matches)
        if n_m > max_calls_per_doc:
            # Keep head + tail so last_rate and multi-turn edits stay accurate
            sel = matches[: max_calls_per_doc - 4] + matches[-4:]
        else:
            sel = matches
        last_start = matches[-1].start() if matches else -1
        for ci, m in enumerate(sel):
            try:
                d = json.loads(m.group(2))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            nm = d.get("name")
            args = d.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if not isinstance(nm, str) or not nm or not isinstance(args, dict):
                continue
            lo = max(0, m.start() - 16000)
            recs.append((di, ci, m.start() == last_start, nm, args, t[lo : m.start()]))
    return recs


def _profile_tool_signatures(recs: list) -> dict:
    """Group calls by tool name and compute purely structural/value-based statistics per key."""
    by_tool = {}
    for _, _, is_last, nm, args, prior in recs:
        by_tool.setdefault(nm, []).append((is_last, args, prior))

    stats = {}
    for nm, calls in by_tool.items():
        n = len(calls)
        last_rate = sum(1 for il, _, _ in calls if il) / float(n)
        sig_cnt = Counter(tuple(sorted(a.keys())) for _, a, _ in calls)
        order_cnt = {}
        for _, a, _ in calls:
            sk = tuple(sorted(a.keys()))
            order_cnt.setdefault(sk, Counter())[tuple(a.keys())] += 1

        key_stats = {}
        all_keys = set(k for _, a, _ in calls for k in a.keys())
        for k in all_keys:
            vals = [a[k] for _, a, _ in calls if k in a]
            nv = len(vals)
            str_vals = [v for v in vals if isinstance(v, str)]
            int_vals = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
            bool_vals = [v for v in vals if isinstance(v, bool)]
            rng_vals = [v for v in vals if _is_range_val(v)]
            path_r = sum(1 for v in str_vals if _is_path_str(v)) / float(max(1, nv))
            nl_r = sum(1 for v in str_vals if "\n" in v) / float(max(1, nv))
            sp_r = sum(1 for v in str_vals if " " in v) / float(max(1, nv))
            mean_len = (sum(len(v) for v in str_vals) / float(len(str_vals))) if str_vals else 0.0
            sym_d = (sum(_code_sym_density(v) for v in str_vals) / float(len(str_vals))) if str_vals else 0.0
            uniq_str = set(str_vals)
            prior_hits = 0
            prior_tot = 0
            for _, a, prior in calls:
                if k in a and isinstance(a[k], str) and len(a[k]) >= 6:
                    lines = [ln.strip() for ln in a[k].splitlines() if len(ln.strip()) >= 12]
                    if lines:
                        for ln in lines[:12]:
                            prior_tot += 1
                            if ln in prior:
                                prior_hits += 1
                    else:
                        prior_tot += 1
                        if a[k][:120] in prior:
                            prior_hits += 1
            prior_match_r = prior_hits / float(max(1, prior_tot))
            key_stats[k] = {
                "freq": nv / float(n),
                "str_r": len(str_vals) / float(nv),
                "int_r": len(int_vals) / float(nv),
                "bool_r": len(bool_vals) / float(nv),
                "rng_r": len(rng_vals) / float(nv),
                "path_r": path_r,
                "nl_r": nl_r,
                "sp_r": sp_r,
                "mean_len": mean_len,
                "sym_d": sym_d,
                "n_uniq_str": len(uniq_str),
                "max_str_len": max((len(v) for v in str_vals), default=0),
                "prior_match_r": prior_match_r,
                "min_int": min(int_vals) if int_vals else None,
                "max_int": max(int_vals) if int_vals else None,
                "uniq_int": len(set(int_vals)),
            }
        stats[nm] = {
            "count": n,
            "last_rate": last_rate,
            "sig_cnt": sig_cnt,
            "order_cnt": order_cnt,
            "key_stats": key_stats,
            "calls": calls,
        }
    return stats


def _identify_edit_subroles(ks: dict, candidate_keys: list):
    """From calls with a path key + 2 non-path text keys, identify (path_k, old_k, new_k) structurally."""
    path_ks = [k for k in candidate_keys if ks[k]["path_r"] >= 0.60]
    if len(path_ks) != 1:
        return None
    path_k = path_ks[0]
    rem = [k for k in candidate_keys if k != path_k and ks[k]["str_r"] >= 0.80 and ks[k]["bool_r"] < 0.2]
    text_ks = [
        k for k in rem
        if not (ks[k]["n_uniq_str"] <= 6 and ks[k]["max_str_len"] <= 24 and ks[k]["nl_r"] < 0.05)
    ]
    if len(text_ks) != 2:
        return None
    k0, k1 = text_ks
    if ks[k0]["prior_match_r"] >= ks[k1]["prior_match_r"]:
        old_k, new_k = k0, k1
    else:
        old_k, new_k = k1, k0
    return {"path_k": path_k, "old_k": old_k, "new_k": new_k}


def _learn_primary_schema(prim_texts: list) -> dict:
    """Learn complete target tool, modal key order, workspace root, system body, and response schema from primary split."""
    recs = _extract_calls_with_context(prim_texts)
    tstats = _profile_tool_signatures(recs)

    schema = {
        "prim_tools": sorted(tstats.keys()),
        "exec": None,
        "edit": None,
        "view": None,
        "create": None,
        "term_role": None,
        "ws_top": "",
        "ws_uses_ver_slug": False,
        "ws_ver_suffix": "",
        "prim_sys_tops": [],
        "json_tr_rate": 0.0,
        "prim_tr_prefixes": [],
        "modal_sys_body": "",
    }

    # 0. Modal primary system body (collapses alien extra system bodies into CopyTikTok's 1-token SystemBodyMacro)
    sys_cnt = Counter()
    for t in prim_texts:
        if not isinstance(t, str):
            continue
        sb = _extract_system_body(t)
        if sb is not None and 128 <= len(sb[2]) <= 32768:
            sys_cnt[sb[2]] += 1
    if sys_cnt:
        top_body, top_n = sys_cnt.most_common(1)[0]
        if top_n >= max(2, int(0.20 * len(prim_texts))):
            schema["modal_sys_body"] = top_body

    # 1. Workspace root pattern + version suffix + common non-workspace system prefixes
    top_cnt = Counter()
    all_top_doc_cnt = Counter()
    ver_suffix_cnt = Counter()
    ver_slug_hits = 0
    path_tot = 0
    for t in prim_texts:
        if not isinstance(t, str):
            continue
        seen_tops = set()
        for m_p in _PATH_PREFIX_RE.finditer(t):
            cand = m_p.group(1).rstrip("/")
            if len(cand) >= 4:
                seen_tops.add(cand)
        for c in seen_tops:
            all_top_doc_cnt[c] += 1
    for _, _, _, _, args, _ in recs:
        for v in args.values():
            if _is_path_str(v):
                path_tot += 1
                parts = v.strip().split("/")
                if len(parts) >= 3 and parts[1]:
                    top_cnt["/" + parts[1]] += 1
                    if "__" in parts[2]:
                        ver_slug_hits += 1
                        msuf = _VER_SUFFIX_CAP_RE.search(parts[2])
                        if msuf is not None:
                            ver_suffix_cnt[msuf.group(1)] += 1
    if top_cnt:
        schema["ws_top"] = top_cnt.most_common(1)[0][0]
        schema["ws_uses_ver_slug"] = (ver_slug_hits / float(max(1, path_tot))) >= 0.40
        if schema["ws_uses_ver_slug"] and ver_suffix_cnt:
            schema["ws_ver_suffix"] = ver_suffix_cnt.most_common(1)[0][0]
    n_pd = max(1, len(prim_texts))
    schema["prim_sys_tops"] = sorted(
        k for k, v in all_top_doc_cnt.items()
        if k != schema["ws_top"] and (v / float(n_pd)) >= 0.10
    )

    # 2. Tool-response format statistics (JSON wrapping + modal uppercase header prefixes)
    n_tr = 0
    n_jtr = 0
    tr_pref_cnt = Counter()
    for t in prim_texts:
        if not isinstance(t, str):
            continue
        for m in _TR_FULL_RE.finditer(t):
            n_tr += 1
            body = m.group(2)
            if body.lstrip().startswith("{"):
                n_jtr += 1
            mp = _TR_PREFIX_RE.match(body)
            if mp is not None:
                tr_pref_cnt[mp.group(1)] += 1
    schema["json_tr_rate"] = n_jtr / float(max(1, n_tr))
    schema["prim_tr_prefixes"] = sorted(
        k for k, v in tr_pref_cnt.items() if (v / float(max(1, n_tr))) >= 0.05
    )

    # 3. Terminal role (high last_rate)
    for nm, st in tstats.items():
        if st["last_rate"] >= 0.80 and st["count"] >= 2:
            schema["term_role"] = {"tool": nm}

    # 4. EXEC role (most frequent non-terminal tool with 1 dominant non-path space-string arg)
    exec_cands = []
    for nm, st in tstats.items():
        if schema["term_role"] and nm == schema["term_role"]["tool"]:
            continue
        ks = st["key_stats"]
        main_str_ks = [
            k for k, v in ks.items()
            if v["freq"] >= 0.90 and v["str_r"] >= 0.90 and v["path_r"] < 0.20 and v["sp_r"] >= 0.30
        ]
        path_ks = [k for k, v in ks.items() if v["path_r"] >= 0.50]
        if len(main_str_ks) == 1 and not path_ks:
            cmd_k = main_str_ks[0]
            int_ks = [k for k, v in ks.items() if k != cmd_k and v["int_r"] >= 0.80]
            exec_cands.append((st["count"], nm, cmd_k, int_ks[0] if int_ks else None))
    if exec_cands:
        exec_cands.sort(reverse=True)
        _, nm, cmd_k, int_k = exec_cands[0]
        schema["exec"] = {"tool": nm, "cmd_k": cmd_k, "int_k": int_k}

    # 5. EDIT / VIEW / CREATE roles (including unified multi-mode tools with an enum discriminator)
    for nm, st in tstats.items():
        if (schema["exec"] and nm == schema["exec"]["tool"]) or (
            schema["term_role"] and nm == schema["term_role"]["tool"]
        ):
            continue
        ks = st["key_stats"]
        disc_ks = [
            k for k, v in ks.items()
            if v["freq"] >= 0.90 and v["str_r"] >= 0.90 and v["path_r"] < 0.10
            and 1 <= v["n_uniq_str"] <= 8 and v["max_str_len"] <= 24 and v["nl_r"] < 0.05
        ]
        disc_k = disc_ks[0] if disc_ks else None

        groups = {}
        for _, a, prior in st["calls"]:
            dv = a.get(disc_k) if disc_k else None
            sk = tuple(sorted(a.keys()))
            groups.setdefault((dv, sk), []).append((False, a, prior))

        for (dv, sk), gcalls in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            gstats = _profile_tool_signatures([(0, 0, False, nm, a, pr) for _, a, pr in gcalls])[nm]
            gks = gstats["key_stats"]
            non_disc = [k for k in sk if k != disc_k]
            key_order = list(gstats["order_cnt"][sk].most_common(1)[0][0])

            ed = _identify_edit_subroles(gks, non_disc)
            if ed is not None and schema["edit"] is None:
                schema["edit"] = {
                    "tool": nm,
                    "disc_k": disc_k,
                    "disc_v": dv,
                    "path_k": ed["path_k"],
                    "old_k": ed["old_k"],
                    "new_k": ed["new_k"],
                    "key_order": key_order,
                }
                continue

            path_ks = [k for k in non_disc if gks[k]["path_r"] >= 0.60]
            if len(path_ks) != 1:
                continue
            path_k = path_ks[0]
            others = [k for k in non_disc if k != path_k]
            rng_ks = [k for k in others if gks[k]["rng_r"] >= 0.80]
            txt_ks = [k for k in others if gks[k]["str_r"] >= 0.80 and gks[k]["mean_len"] >= 20]
            if (len(others) == 0 or (len(others) == 1 and len(rng_ks) == 1)) and not txt_ks:
                if schema["view"] is None or (schema["view"]["range_k"] is None and rng_ks):
                    schema["view"] = {
                        "tool": nm,
                        "disc_k": disc_k,
                        "disc_v": dv,
                        "path_k": path_k,
                        "range_k": rng_ks[0] if rng_ks else None,
                        "key_order": key_order,
                    }
            elif len(others) == 1 and len(txt_ks) == 1 and schema["create"] is None:
                schema["create"] = {
                    "tool": nm,
                    "disc_k": disc_k,
                    "disc_v": dv,
                    "path_k": path_k,
                    "text_k": txt_ks[0],
                    "key_order": key_order,
                }
    return schema


def _build_subset_transducer(sub_texts: list, prim: dict, enable_ust_v2: bool = True) -> dict:
    """Learn purely value-statistical mapping from a subset's tools/paths/responses to `prim`."""
    recs = _extract_calls_with_context(sub_texts)
    if not recs:
        return {
            "coverage": 0.0,
            "native_rate": 0.0,
            "tool_map": {},
            "ws_src_top": "",
            "unwrap_json_tr": False,
            "strip_tr_prefix": "",
        }
    tstats = _profile_tool_signatures(recs)
    tot_calls = sum(s["count"] for s in tstats.values())
    prim_set = set(prim.get("prim_tools") or ())

    # 1. Detect foreign workspace root prefix by doc-frequency, excluding primary system prefixes
    prim_excl = set(prim.get("prim_sys_tops") or ())
    ws_dst_top = prim.get("ws_top", "")
    if ws_dst_top:
        prim_excl.add(ws_dst_top)
    doc_tops = Counter()
    tok_tops = Counter()
    seen_by_doc = {}
    n_docs_with_prim_ws = 0
    for di, _, _, _, args, _ in recs:
        sd = seen_by_doc.setdefault(di, set())
        for v in args.values():
            if isinstance(v, str):
                for m_p in _PATH_PREFIX_RE.finditer(v):
                    cand = m_p.group(1).rstrip("/")
                    if len(cand) >= 4:
                        if cand == ws_dst_top:
                            sd.add("__PRIM_WS__")
                        elif cand not in prim_excl:
                            tok_tops[cand] += 1
                            sd.add(cand)
    for sd in seen_by_doc.values():
        if "__PRIM_WS__" in sd:
            n_docs_with_prim_ws += 1
        for c in sd:
            if c != "__PRIM_WS__":
                doc_tops[c] += 1
    ws_src_top = ""
    n_docs_with_calls = max(1, len(seen_by_doc))
    if enable_ust_v2 and doc_tops and (n_docs_with_prim_ws / float(n_docs_with_calls)) < 0.40:
        best_c, best_df = max(doc_tops.items(), key=lambda kv: (kv[1], tok_tops[kv[0]]))
        if (best_df / float(n_docs_with_calls)) >= 0.25:
            ws_src_top = best_c

    # 2. Detect JSON tool_response wrapping & modal foreign header prefix mismatch
    n_tr = 0
    n_jtr = 0
    sub_tr_pref = Counter()
    prim_tr_prefs = set(prim.get("prim_tr_prefixes") or ())
    for t in sub_texts:
        if not isinstance(t, str):
            continue
        for m in _TR_FULL_RE.finditer(t):
            n_tr += 1
            body = m.group(2)
            if body.lstrip().startswith("{"):
                n_jtr += 1
            mp = _TR_PREFIX_RE.match(body)
            if mp is not None:
                sub_tr_pref[mp.group(1)] += 1
    unwrap_json_tr = (n_jtr / float(max(1, n_tr)) >= 0.30) and (float(prim.get("json_tr_rate", 0.0)) < 0.05)
    strip_tr_prefix = ""
    if sub_tr_pref:
        cand_p, cand_n = sub_tr_pref.most_common(1)[0]
        if (cand_n / float(max(1, n_tr))) >= 0.30 and cand_p not in prim_tr_prefs:
            strip_tr_prefix = cand_p

    # 3. Structural tool-role transducer
    tool_map = {}
    mapped_calls = 0
    native_calls = 0

    for nm, st in tstats.items():
        if nm in prim_set:
            tool_map[nm] = {"role": "NATIVE"}
            mapped_calls += st["count"]
            native_calls += st["count"]
            continue
        if not enable_ust_v2:
            continue

        ks = st["key_stats"]
        all_ks = list(ks.keys())

        if prim.get("edit") is not None:
            ed = _identify_edit_subroles(ks, all_ks)
            if ed is not None:
                tool_map[nm] = {"role": "EDIT", **ed}
                mapped_calls += st["count"]
                continue

        path_ks = [k for k in all_ks if ks[k]["path_r"] >= 0.60]
        req_path_ks = [k for k in path_ks if ks[k]["freq"] >= 0.85]
        non_path_str_ks = [k for k in all_ks if k not in path_ks and ks[k]["str_r"] >= 0.50]
        int_ks = [k for k in all_ks if ks[k]["int_r"] >= 0.80]
        if prim.get("view") is not None and len(req_path_ks) == 1 and not non_path_str_ks:
            start_k = count_k = None
            if len(int_ks) == 2:
                k0, k1 = int_ks
                if (ks[k0]["uniq_int"], -(ks[k0]["min_int"] or 0)) >= (
                    ks[k1]["uniq_int"],
                    -(ks[k1]["min_int"] or 0),
                ):
                    start_k, count_k = k0, k1
                else:
                    start_k, count_k = k1, k0
            elif len(int_ks) == 1:
                count_k = int_ks[0]
            tool_map[nm] = {
                "role": "VIEW",
                "path_k": req_path_ks[0],
                "start_k": start_k,
                "count_k": count_k,
            }
            mapped_calls += st["count"]
            continue

        if prim.get("create") is not None and len(req_path_ks) == 1 and len(non_path_str_ks) == 1:
            tk = non_path_str_ks[0]
            if ks[tk]["nl_r"] >= 0.50 and ks[tk]["mean_len"] >= 80:
                tool_map[nm] = {"role": "CREATE", "path_k": req_path_ks[0], "text_k": tk}
                mapped_calls += st["count"]
                continue

        if prim.get("exec") is not None and not req_path_ks:
            req_str_ks = [
                k for k in all_ks
                if ks[k]["freq"] >= 0.90 and ks[k]["str_r"] >= 0.90 and ks[k]["path_r"] < 0.25
            ]
            if req_str_ks:
                p_ck = prim["exec"]["cmd_k"]
                if p_ck in req_str_ks:
                    cmd_k = p_ck
                else:
                    cmd_k = max(req_str_ks, key=lambda k: (ks[k]["sym_d"], ks[k]["mean_len"]))
                if ks[cmd_k]["sp_r"] >= 0.65 and ks[cmd_k]["mean_len"] >= 40:
                    opt_path_ks = [k for k in path_ks if ks[k]["freq"] < 0.85]
                    opt_int_ks = [k for k in int_ks if ks[k]["freq"] < 0.95]
                    tool_map[nm] = {
                        "role": "EXEC",
                        "cmd_k": cmd_k,
                        "cwd_k": opt_path_ks[0] if opt_path_ks else None,
                        "int_k": opt_int_ks[0] if opt_int_ks else None,
                    }
                    mapped_calls += st["count"]
                    continue

        if st["last_rate"] >= 0.35 and len(all_ks) == 0:
            tool_map[nm] = {"role": "DROP_TAIL_STUB"}
            mapped_calls += st["count"]

    return {
        "coverage": mapped_calls / float(max(1, tot_calls)),
        "native_rate": native_calls / float(max(1, tot_calls)),
        "tool_map": tool_map,
        "ws_src_top": ws_src_top,
        "unwrap_json_tr": unwrap_json_tr,
        "strip_tr_prefix": strip_tr_prefix,
    }


def transduce_extra_doc(
    text: str,
    repo_key: str,
    prim: dict,
    sub_tr: dict,
    *,
    enable_sys_norm: bool = True,
    enable_tr_norm: bool = True,
    strip_empty_stubs: bool = True,
) -> str:
    """Lossless schema transduction driven purely by runtime-learned `prim` + `sub_tr`."""
    # 0. Collapse alien system prompt into primary's modal SystemBodyMacro
    if enable_sys_norm and prim:
        modal_sb = prim.get("modal_sys_body", "")
        if modal_sb:
            text = _replace_system_body(text, modal_sb)

    # 1. Strip learned foreign `<tool_response>` header prefix if mismatched
    if enable_tr_norm and sub_tr:
        strip_pref = sub_tr.get("strip_tr_prefix", "")
        if strip_pref:
            needle = "<tool_response>" + strip_pref
            if needle in text:
                text = text.replace(needle, "<tool_response>")

    # 2. Workspace root / slug normalization from learned `ws_src_top` / `ws_top` / `ws_ver_suffix`
    if prim:
        ws_dst_top = prim.get("ws_top", "")
        ws_src_top = sub_tr.get("ws_src_top", "") if sub_tr else ""
        ws_uses_slug = bool(prim.get("ws_uses_ver_slug", False))
        ws_ver_suf = str(prim.get("ws_ver_suffix", ""))
        if ws_dst_top:
            if ws_src_top and ws_src_top in text:
                if ws_uses_slug and repo_key:
                    if "/" in repo_key:
                        ws_slug = repo_key.replace("/", "__", 1)
                    elif "_" in repo_key:
                        ws_slug = repo_key.replace("_", "__", 1)
                    else:
                        ws_slug = repo_key
                    if ws_ver_suf and not ws_slug.endswith(ws_ver_suf):
                        ws_slug += ws_ver_suf
                    dst_ws = f"{ws_dst_top}/{ws_slug}"
                else:
                    dst_ws = ws_dst_top
                text = text.replace(ws_src_top, dst_ws)
            elif ws_uses_slug and repo_key and ("/" in repo_key or "_" in repo_key):
                org, short = repo_key.split("/", 1) if "/" in repo_key else repo_key.split("_", 1)
                if org and short:
                    src_ws = f"{ws_dst_top}/{short}"
                    if src_ws in text:
                        dst_ws = f"{ws_dst_top}/{org}__{short}{ws_ver_suf}"
                        text = re.sub(re.escape(src_ws) + r"(?![A-Za-z0-9_-])", dst_ws, text)

    # 3. Value-driven JSON `<tool_response>` unwrapping
    if enable_tr_norm and sub_tr and sub_tr.get("unwrap_json_tr", False):
        if "<tool_response>{" in text or "<tool_response>\n{" in text:
            text = _TR_FULL_RE.sub(_unwrap_json_tool_response, text)

    # 4. Structural `<tool_call>` transduction (EXEC / EDIT / VIEW / CREATE / DROP_TAIL_STUB)
    tmap = sub_tr.get("tool_map") if sub_tr else None
    has_non_native = bool(tmap) and any(v.get("role") != "NATIVE" for v in tmap.values())
    if has_non_native and "<tool_call>" in text:
        def _xform_tc(m):
            try:
                d = json.loads(m.group(2))
            except Exception:
                return m.group(0)
            if not isinstance(d, dict):
                return m.group(0)
            nm = d.get("name")
            args = d.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    return m.group(0)
            if not isinstance(nm, str) or not isinstance(args, dict):
                return m.group(0)
            spec = tmap.get(nm)
            if spec is None:
                return m.group(0)
            role = spec["role"]
            if role == "NATIVE":
                return m.group(0)
            if role == "DROP_TAIL_STUB":
                return ""
            if role == "EXEC":
                pe = prim.get("exec")
                if not pe:
                    return m.group(0)
                cmd = str(args.get(spec["cmd_k"], ""))
                cwd_k = spec.get("cwd_k")
                if cwd_k and isinstance(args.get(cwd_k), str) and args[cwd_k]:
                    cmd = f"cd {args[cwd_k]} && {cmd}"
                out_args = {pe["cmd_k"]: cmd}
                if pe["int_k"] and spec.get("int_k") and spec["int_k"] in args:
                    out_args[pe["int_k"]] = args[spec["int_k"]]
                return (
                    m.group(1)
                    + json.dumps({"name": pe["tool"], "arguments": out_args}, ensure_ascii=False)
                    + m.group(3)
                )
            if role == "EDIT":
                pe = prim.get("edit")
                if not pe:
                    return m.group(0)
                raw = {
                    pe["path_k"]: args.get(spec["path_k"], ""),
                    pe["old_k"]: args.get(spec["old_k"], ""),
                    pe["new_k"]: args.get(spec["new_k"], ""),
                }
                if pe["disc_k"]:
                    raw[pe["disc_k"]] = pe["disc_v"]
                out_args = {k: raw[k] for k in pe["key_order"] if k in raw}
                for k, v in raw.items():
                    if k not in out_args:
                        out_args[k] = v
                return (
                    m.group(1)
                    + json.dumps({"name": pe["tool"], "arguments": out_args}, ensure_ascii=False)
                    + m.group(3)
                )
            if role == "VIEW":
                pv = prim.get("view")
                if not pv:
                    return m.group(0)
                raw = {pv["path_k"]: args.get(spec["path_k"], "")}
                if pv["disc_k"]:
                    raw[pv["disc_k"]] = pv["disc_v"]
                sk, ck = spec.get("start_k"), spec.get("count_k")
                if pv["range_k"] and (sk in args or ck in args):
                    try:
                        st_v = int(args.get(sk, 1) or 1)
                    except Exception:
                        st_v = 1
                    try:
                        ct_v = int(args.get(ck, 100) or 100)
                    except Exception:
                        ct_v = 100
                    if st_v < 1:
                        st_v = 1
                    raw[pv["range_k"]] = [st_v, st_v + max(1, ct_v) - 1]
                out_args = {k: raw[k] for k in pv["key_order"] if k in raw}
                for k, v in raw.items():
                    if k not in out_args:
                        out_args[k] = v
                return (
                    m.group(1)
                    + json.dumps({"name": pv["tool"], "arguments": out_args}, ensure_ascii=False)
                    + m.group(3)
                )
            if role == "CREATE":
                pc = prim.get("create")
                if not pc:
                    return m.group(0)
                raw = {
                    pc["path_k"]: args.get(spec["path_k"], ""),
                    pc["text_k"]: args.get(spec["text_k"], ""),
                }
                if pc["disc_k"]:
                    raw[pc["disc_k"]] = pc["disc_v"]
                out_args = {k: raw[k] for k in pc["key_order"] if k in raw}
                for k, v in raw.items():
                    if k not in out_args:
                        out_args[k] = v
                return (
                    m.group(1)
                    + json.dumps({"name": pc["tool"], "arguments": out_args}, ensure_ascii=False)
                    + m.group(3)
                )
            return m.group(0)

        text = _TC_FULL_RE.sub(_xform_tc, text)

    if strip_empty_stubs:
        text = _strip_trailing_empty_args_turn(text)
    return text


def _tc_byte4gram_probs(texts: list, bins: int = 4096) -> np.ndarray:
    """Laplace-smoothed hashed byte-4-gram distribution strictly over `<tool_call>...</tool_call>` spans."""
    hist = np.zeros(bins, dtype=np.float64)
    mask = np.uint32(bins - 1)
    for t in texts:
        if "<tool_call>" not in t:
            continue
        for m in _TC_SPAN_RE.finditer(t):
            raw_b = m.group(1).strip().encode("utf-8", errors="ignore")
            if len(raw_b) < 4:
                continue
            b = np.frombuffer(raw_b, dtype=np.uint8)
            h = (
                (b[:-3].astype(np.uint32) * np.uint32(16777619))
                ^ (b[1:-2].astype(np.uint32) * np.uint32(65599))
                ^ (b[2:-1].astype(np.uint32) * np.uint32(257))
                ^ b[3:].astype(np.uint32)
            ) & mask
            hist += np.bincount(h, minlength=bins)
    tot = float(hist.sum())
    if tot <= 0.0:
        return np.full(bins, 1.0 / float(bins), dtype=np.float64)
    return (hist + 0.5) / (tot + 0.5 * float(bins))


def _neg_jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(np.maximum(p, 1e-15) / np.maximum(m, 1e-15))))
    kl_qm = float(np.sum(q * np.log(np.maximum(q, 1e-15) / np.maximum(m, 1e-15))))
    return -0.5 * (kl_pm + kl_qm)


def antiloop_truncate_text(text: str) -> str:
    """Truncates an extra trajectory right before an assistant turn emitting a 2nd consecutive or 3rd overall
    verbatim `<tool_call>` payload (after >= 2 valid prior tool calls), using strictly structural tags."""
    p0 = text.find(_ASST_MARK)
    if p0 < 0:
        return text
    p1 = text.find(_ASST_MARK, p0 + len(_ASST_MARK))
    if p1 < 0:
        return text
    p2 = text.find(_ASST_MARK, p1 + len(_ASST_MARK))
    if p2 < 0:
        return text

    starts = [p0, p1, p2]
    cur = p2 + len(_ASST_MARK)
    while True:
        nxt = text.find(_ASST_MARK, cur)
        if nxt < 0:
            break
        starts.append(nxt)
        cur = nxt + len(_ASST_MARK)

    prev_sig = None
    sig_counts = {}
    n_prior_calls = 0
    n_turns = len(starts)
    for i, a_pos in enumerate(starts):
        a_end = starts[i + 1] if (i + 1 < n_turns) else len(text)
        seg = text[a_pos + len(_ASST_MARK) : a_end]
        if "<tool_call>" not in seg:
            prev_sig = None
            continue
        calls = [m.group(1).strip() for m in _TC_SPAN_RE.finditer(seg)]
        calls = [c for c in calls if c]
        if not calls:
            prev_sig = None
            continue
        sig = "\n".join(calls)
        cnt_prev = sig_counts.get(sig, 0)
        if n_prior_calls >= 2 and (sig == prev_sig or cnt_prev >= 2):
            cut = text[:a_pos]
            if text.endswith(_EOS_STR) and not cut.endswith(_EOS_STR):
                cut = cut + _EOS_STR
            return cut
        sig_counts[sig] = cnt_prev + 1
        prev_sig = sig
        n_prior_calls += 1
    return text


def auto_discover_subsets(
    train_dir: str,
    sample_lines: int = 48,
    primary_sample_texts: list = None,
    enable_schema_align: bool = True,
    enable_sys_norm: bool = True,
    enable_tr_norm: bool = True,
    multilang_boost: float = 1.6,
    enable_ust_v2: bool = True,
    enable_jsd_weight: bool = True,
    min_ust_cov: float = 0.90,
) -> dict:
    """Dataset-agnostic parallel runtime profiling + UST-v2 induction + post-UST `<tool_call>` JSD weighting."""
    extra_dir = os.path.join(train_dir, "extra")
    out = {
        "weights": [],
        "paths": {},
        "lang_sorted": [],
        "strip_stub": [],
        "prim_schema": {},
        "transducers": {},
        "jsd_scores": {},
        "enable_sys_norm": bool(enable_sys_norm),
        "enable_tr_norm": bool(enable_tr_norm),
        "require_res1": True,
        "require_think": True,
        "require_tool_call": True,
    }
    if not os.path.isdir(extra_dir):
        return out

    # 1. Sample primary split metadata + stratified texts
    prim_gz = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        cand = os.path.join(train_dir, fn)
        if os.path.isfile(cand):
            prim_gz = cand
            break

    prim_objs = _sample_gz_objs(prim_gz, max_lines=sample_lines, require_res1=False, max_elig=sample_lines) if prim_gz else []
    prim_has_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
    out["require_res1"] = bool(prim_has_res1) if prim_objs else True

    prim_langs = Counter(
        str(o.get("language") or "").strip().lower()
        for o in prim_objs
        if o.get("language") and ((not out["require_res1"]) or (o.get("resolved") in (1, True)))
    )
    modal_lang = prim_langs.most_common(1)[0][0] if prim_langs else ""

    prim_texts = []
    if primary_sample_texts:
        prim_texts.extend(t for t in primary_sample_texts if isinstance(t, str) and t)
    for o in prim_objs:
        if (not out["require_res1"]) or (o.get("resolved") in (1, True)):
            t = o.get("text")
            if isinstance(t, str) and t:
                prim_texts.append(t)

    prim_think_rate = (
        sum(1 for t in prim_texts if "<think>" in t) / float(len(prim_texts)) if prim_texts else 1.0
    )
    prim_tc_rate = (
        sum(1 for t in prim_texts if "<tool_call>" in t) / float(len(prim_texts)) if prim_texts else 1.0
    )
    prim_empty_rate = (
        sum(1 for t in prim_texts if _EMPTY_ARGS_TC_RE.search(t)) / float(max(1, len(prim_texts)))
        if prim_texts
        else 0.0
    )
    out["require_think"] = bool(prim_think_rate >= 0.50)
    out["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    prim_schema = _learn_primary_schema(prim_texts) if prim_texts else {}
    out["prim_schema"] = prim_schema
    prim_tc_probs = _tc_byte4gram_probs(prim_texts) if (prim_texts and enable_jsd_weight) else None

    # 2. Discover candidate subsets & sample them in parallel (`ThreadPoolExecutor`)
    cand_subs = []
    for name in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, name)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            cand = os.path.join(sub_dir, fn)
            if os.path.isfile(cand):
                gz_path = cand
                break
        if gz_path is not None:
            cand_subs.append((name, gz_path))
    if not cand_subs:
        return out

    req_r1 = bool(out["require_res1"])
    with ThreadPoolExecutor(max_workers=min(12, len(cand_subs))) as ex:
        sampled = list(
            ex.map(
                lambda sp: (sp[0], sp[1], _sample_gz_objs(sp[1], max_lines=sample_lines, require_res1=req_r1, max_elig=24)),
                cand_subs,
            )
        )

    use_ust = bool(enable_schema_align and enable_ust_v2)
    accepted = []
    for name, gz_path, objs in sampled:
        if not objs:
            continue
        elig = [o for o in objs if (not req_r1) or (o.get("resolved") in (1, True))]
        if not elig:
            continue
        elig_frac = len(elig) / float(len(objs))
        elig_txts = [str(o.get("text") or "") for o in elig if isinstance(o.get("text"), str) and o.get("text")]
        if not elig_txts:
            continue

        think_r = sum(1 for t in elig_txts if "<think>" in t) / float(len(elig_txts))
        tc_r = sum(1 for t in elig_txts if "<tool_call>" in t) / float(len(elig_txts))
        if out["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if out["require_tool_call"] and tc_r < 0.50 * prim_tc_rate:
            continue

        if prim_schema and prim_schema.get("prim_tools"):
            sub_tr = _build_subset_transducer(elig_txts, prim_schema, enable_ust_v2=use_ust)
            cov = float(sub_tr["coverage"])
            nat_r = float(sub_tr["native_rate"])
        else:
            sub_tr = {
                "coverage": 1.0,
                "native_rate": 1.0,
                "tool_map": {},
                "ws_src_top": "",
                "unwrap_json_tr": False,
                "strip_tr_prefix": "",
            }
            cov, nat_r = 1.0, 1.0

        if cov < float(min_ust_cov):
            continue

        # Detect language sorting & non-dominant language richness purely from runtime metadata
        langs = [str(o.get("language") or "").strip().lower() for o in objs if o.get("language")]
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / float(max(1, len(langs) - 1))
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = adj_same >= 0.65
        non_mod = (
            sum(1 for lg in langs if lg != modal_lang) / float(len(langs))
            if (langs and modal_lang)
            else 0.0
        )

        # Detect trailing empty-args stub calls
        sub_empty_r = sum(1 for t in elig_txts if _EMPTY_ARGS_TC_RE.search(t)) / float(len(elig_txts))
        strip_stub = (prim_empty_rate < 0.15) and (sub_empty_r >= 0.30)

        # Post-transduction `<tool_call>` byte-4-gram JSD affinity
        neg_jsd = 0.0
        if prim_tc_probs is not None:
            post_txts = [
                transduce_extra_doc(
                    t_s,
                    str(o.get("repo_key", "") or o.get("repo", "")),
                    prim_schema,
                    sub_tr,
                    enable_sys_norm=bool(enable_sys_norm),
                    enable_tr_norm=bool(enable_tr_norm),
                    strip_empty_stubs=strip_stub,
                )
                for o, t_s in zip(elig[:16], elig_txts[:16])
            ]
            neg_jsd = _neg_jsd(prim_tc_probs, _tc_byte4gram_probs(post_txts))

        out["paths"][name] = gz_path
        out["transducers"][name] = sub_tr
        out["jsd_scores"][name] = round(float(neg_jsd), 5)
        if lang_sorted:
            out["lang_sorted"].append(name)
        if strip_stub:
            out["strip_stub"].append(name)

        try:
            fsize = os.path.getsize(gz_path)
        except OSError:
            fsize = 0
        accepted.append(
            {
                "name": name,
                "cov": cov,
                "nat_r": nat_r,
                "elig_frac": elig_frac,
                "non_mod": non_mod,
                "neg_jsd": neg_jsd,
                "fsize": fsize,
            }
        )

    if not accepted:
        return out

    # Compute JSD z-score multiplier across accepted subsets
    jsd_mults = {item["name"]: 1.0 for item in accepted}
    if enable_jsd_weight and prim_tc_probs is not None and len(accepted) >= 2:
        vals = np.array([item["neg_jsd"] for item in accepted], dtype=np.float64)
        sd = float(vals.std())
        if sd > 1e-6:
            z = np.clip((vals - float(vals.mean())) / sd, -2.5, 2.5)
            w_raw = np.exp(0.45 * z)
            w_norm = np.clip(w_raw / float(w_raw.mean()), 0.50, 2.00)
            for item, wv in zip(accepted, w_norm.tolist()):
                jsd_mults[item["name"]] = float(wv)

    raw_scores = []
    for item in accepted:
        name = item["name"]
        # Pure runtime structural score: native bonus + purity + language diversity + post-UST JSD affinity
        nat_bonus = 1.15 if item["nat_r"] >= 0.95 else 0.90
        div_bonus = 1.0 + max(0.0, float(multilang_boost) - 1.0) * item["non_mod"]
        size_factor = 1.0 if item["fsize"] >= 8 * 1024 * 1024 else 0.70
        score = nat_bonus * (0.45 + 0.55 * item["elig_frac"]) * div_bonus * size_factor * jsd_mults[name]
        raw_scores.append((name, score))

    mean_sc = sum(sc for _, sc in raw_scores) / float(len(raw_scores))
    for name, sc in raw_scores:
        w = int(round(2.5 * sc / max(1e-6, mean_sc)))
        w = max(1, min(6, w))
        out["weights"].append((name, w))

    return out


def _fast_accept_raw_line(raw: bytes, require_res1: bool, require_think: bool, require_tool_call: bool) -> bool:
    if require_res1:
        if (
            b'"resolved": 1' not in raw
            and b'"resolved":1' not in raw
            and b'"resolved": true' not in raw
            and b'"resolved":true' not in raw
        ):
            return False
    if require_think and b"<think>" not in raw:
        return False
    if require_tool_call and b"<tool_call>" not in raw:
        return False
    return True


def _splitmix64(x: int) -> int:
    x = (int(x) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def elide_dead_obs_3gram(
    ids: np.ndarray,
    cats: np.ndarray,
    canon_lut: np.ndarray,
    *,
    eos_id: int = -1,
    turn_left_pad: int = 1024,
    turn_right_pad: int = 128,
    c8_pad: int = 24,
    min_drop: int = 256,
    max_copy_lag: int = 32768,
    max_occ: int = 8,
    do_elide: bool = True,
):
    """Causal Band-Safe 3-Gram Dead-Observation Elision + clean 3-gram `cat 8` demotion.

    1. Upgrades `cat 8` (copy-source antecedent) protection & weighting to exact reachable 3-gram
       canonical `<tool_args>` antecedents (`occ <= max_occ`), demoting false-positive 2-gram
       speckles back to `cat 0`.
    2. When `do_elide=True`, elides ONLY interior dead `<tool_response>` runs (`cat == 0`) outside:
       - `turn_left_pad` (= `W_local`) tokens BEFORE every non-`tool_response` token (exact causal
         sliding-window local context for every assistant query),
       - `turn_right_pad` tokens AFTER every non-`tool_response` token (preserving `<tool_response>`
         opening structure & header transitions),
       - `±c8_pad` tokens around every true 3-gram `cat 8` antecedent (for `sconv k=4` + line syntax
         read by global attention layers `L3, L9`),
       - the first 64 tokens (BOS + initial system header) and any trailing `eos_id`.
    """
    L_full = len(ids)
    if L_full == 0:
        return ids, cats
    has_eos = (eos_id >= 0) and (int(ids[-1]) == int(eos_id))
    n_body = L_full - 1 if has_eos else L_full
    if n_body < 8:
        return ids, cats

    body_ids = ids[:n_body]
    c_out = cats[:n_body].copy()
    is_arg = (c_out == 6) | (c_out == 7)
    arg_pos = np.flatnonzero(is_arg)
    arg_pos = arg_pos[arg_pos >= 2]

    # Step 1: exact 3-gram canonical antecedent identification (demote noisy 2-gram cat-8 speckles -> 0)
    c_out[c_out == 8] = 0
    if len(arg_pos) > 0 and n_body >= 3:
        canon_ids = canon_lut[np.asarray(body_ids, dtype=np.int64)]
        tg = (canon_ids[:-2] << 32) | (canon_ids[1:-1] << 16) | canon_ids[2:]
        i_arg = arg_pos - 2
        uniq_k, inv_a = np.unique(tg[i_arg], return_inverse=True)
        U = len(uniq_k)
        idx_c = np.searchsorted(uniq_k, tg)
        hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == tg)
        q_c = np.flatnonzero(hit_c)
        if len(q_c) > 0:
            u_c = idx_c[q_c]
            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= int(max_occ)
            last_i = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i, inv_a, i_arg)
            lag_ok = (q_c < last_i[u_c]) & ((last_i[u_c] - q_c) <= int(max_copy_lag)) & rare_u[u_c]
            vq = q_c[lag_ok]
            if len(vq) > 0:
                src3 = np.zeros(n_body, dtype=bool)
                src3[vq] = True
                src3[vq + 1] = True
                src3[vq + 2] = True
                c_out[src3 & ((c_out == 0) | (c_out == 3))] = 8

    if not do_elide or n_body < max(64, int(min_drop) + int(turn_left_pad)):
        if has_eos:
            full_c = np.empty(L_full, dtype=np.uint8)
            full_c[:n_body] = c_out
            full_c[n_body] = 0
            return ids, full_c
        return ids, c_out

    # Step 2: O(L) asymmetric prefix-sum dilation for causal band-safe protection
    turn_core = (c_out != 0) & (c_out != 8)
    c8_core = c_out == 8
    diff = np.zeros(n_body + 1, dtype=np.int32)
    diff[0] += 1
    diff[min(n_body, 64)] -= 1

    tc_idx = np.flatnonzero(turn_core)
    if len(tc_idx) > 0:
        tl = int(turn_left_pad)
        tr = int(turn_right_pad)
        np.add.at(diff, np.maximum(0, tc_idx - tl), 1)
        np.add.at(diff, np.minimum(n_body, tc_idx + tr + 1), -1)
    c8_idx = np.flatnonzero(c8_core)
    if len(c8_idx) > 0:
        cp = int(c8_pad)
        np.add.at(diff, np.maximum(0, c8_idx - cp), 1)
        np.add.at(diff, np.minimum(n_body, c8_idx + cp + 1), -1)
    keep = np.cumsum(diff[:-1]) > 0

    # Keep short dead gaps (< min_drop) intact to avoid micro-fragmentation
    dead = ~keep
    if not np.any(dead):
        if has_eos:
            full_c = np.empty(L_full, dtype=np.uint8)
            full_c[:n_body] = c_out
            full_c[n_body] = 0
            return ids, full_c
        return ids, c_out

    padded = np.empty(n_body + 2, dtype=np.uint8)
    padded[0] = 0
    padded[1:-1] = dead.view(np.uint8)
    padded[-1] = 0
    edges = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    dropped_any = False
    md = int(min_drop)
    for st, en in zip(starts, ends):
        if (en - st) < md:
            keep[st:en] = True
        else:
            dropped_any = True

    if not dropped_any:
        if has_eos:
            full_c = np.empty(L_full, dtype=np.uint8)
            full_c[:n_body] = c_out
            full_c[n_body] = 0
            return ids, full_c
        return ids, c_out

    new_ids_b = body_ids[keep]
    new_cats_b = c_out[keep]
    if has_eos:
        nb = len(new_ids_b)
        out_ids = np.empty(nb + 1, dtype=ids.dtype)
        out_ids[:nb] = new_ids_b
        out_ids[nb] = eos_id
        out_cats = np.empty(nb + 1, dtype=np.uint8)
        out_cats[:nb] = new_cats_b
        out_cats[nb] = 0
        return out_ids, out_cats
    return new_ids_b.copy(), new_cats_b.copy()


def _retag_window_scoped_copy(ids_win: np.ndarray, cats_win: np.ndarray, canon_lut: np.ndarray, eos_id: int) -> np.ndarray:
    """Bidirectional window-scoped `6/7/8` re-tagging inside `[0, n_body)` (demotes orphaned `7->6` and `8->0`)."""
    n = len(ids_win)
    n_body = n - 1 if (n > 0 and int(ids_win[-1]) == eos_id) else n
    if n_body < 2:
        return cats_win
    out = cats_win.copy()
    body_c = out[:n_body]
    is_7 = body_c == 7
    is_8 = body_c == 8
    if not np.any(is_7) and not np.any(is_8):
        return out
    body_c[is_7] = 6
    arg_pos = np.flatnonzero(body_c == 6)
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0:
        if np.any(is_8):
            body_c[is_8] = 0
        return out
    canon_ids = canon_lut[ids_win[:n_body]]
    i_arg = arg_pos - 1
    arg_keys = (canon_ids[i_arg] << 16) | canon_ids[i_arg + 1]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    pres2 = np.zeros(65536, dtype=np.bool_)
    pres2[uniq_keys & 0xFFFF] = True
    cand_q = np.flatnonzero(pres2[canon_ids[1:] & 0xFFFF])
    first_q = np.full(U, n_body + 1, dtype=np.int64)
    q_c = np.empty(0, dtype=np.int64)
    u_c = np.empty(0, dtype=np.int64)
    if len(cand_q) > 0:
        cand_bg = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
        idx_c = np.searchsorted(uniq_keys, cand_bg)
        hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
        if np.any(hit_c):
            q_c = cand_q[hit_c]
            u_c = idx_c[hit_c]
            np.minimum.at(first_q, u_c, q_c)
    body_c[arg_pos[first_q[inv_arg] < i_arg]] = 7
    if np.any(is_8):
        src_win = np.zeros(n_body, dtype=np.bool_)
        if len(q_c) > 0:
            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)
            rare_u = np.bincount(u_c, minlength=U) <= 24
            valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
            if len(valid_qc) > 0:
                src_win[valid_qc] = True
                src_win[valid_qc + 1] = True
        body_c[is_8 & (~src_win)] = 0
    return out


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
        hold_prompt_crcs=None,
        max_queue: int = 64,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        argdense_gamma: float = 1.5,
        ctx_warmup: int = 128,
        prefix_ramp_end: int = 4096,
        prefix_ramp_floor: float = 0.25,
        antiloop: bool = True,
        task_dedup_cap: int = 2,
        win_scope_tag: bool = True,
        open_bins: int = 8,
        use_subprocess: bool = True,
        elide_dead_obs: bool = False,
        elide_turn_left_pad: int = 1024,
        elide_turn_right_pad: int = 128,
        elide_c8_pad: int = 24,
        elide_min_drop: int = 256,
        elide_max_copy_lag: int = 32768,
        elide_max_occ: int = 8,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.use_subprocess = bool(use_subprocess)
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.require_res1 = bool(require_res1)
        self.require_think = bool(require_think)
        self.require_tool_call = True
        self.lang_sorted_stride = max(1, int(lang_sorted_stride))
        self._argdense_gamma = max(0.0, float(argdense_gamma))
        self.ctx_warmup = max(0, int(ctx_warmup))
        self.prefix_ramp_end = max(0, int(prefix_ramp_end))
        self.prefix_ramp_floor = max(0.0, min(1.0, float(prefix_ramp_floor)))
        self.antiloop = bool(antiloop)
        self.task_dedup_cap = max(0, int(task_dedup_cap))
        self.win_scope_tag = bool(win_scope_tag)
        self.open_bins = max(1, int(open_bins))
        self.elide_dead_obs = bool(elide_dead_obs)
        self.elide_turn_left_pad = max(0, int(elide_turn_left_pad))
        self.elide_turn_right_pad = max(0, int(elide_turn_right_pad))
        self.elide_c8_pad = max(0, int(elide_c8_pad))
        self.elide_min_drop = max(16, int(elide_min_drop))
        self.elide_max_copy_lag = max(256, int(elide_max_copy_lag))
        self.elide_max_occ = max(1, int(elide_max_occ))
        self.exclude_repos = set(exclude_repos_canon or ())
        self.hold_prompt_crcs = set(int(x) for x in (hold_prompt_crcs or ()) if int(x) != 0)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._prim_schema = {}
        self._transducers = {}
        self._enable_sys_norm = True
        self._enable_tr_norm = True

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._prim_schema = dict(info.get("prim_schema") or {})
            self._transducers = dict(info.get("transducers") or {})
            self._enable_sys_norm = bool(info.get("enable_sys_norm", True))
            self._enable_tr_norm = bool(info.get("enable_tr_norm", True))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._prim_schema = dict(info.get("prim_schema") or {})
            self._transducers = dict(info.get("transducers") or {})
            self._enable_sys_norm = bool(info.get("enable_sys_norm", True))
            self._enable_tr_norm = bool(info.get("enable_tr_norm", True))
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
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._win_q = deque(maxlen=max(16, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))
        self._coin_seed = _splitmix64(int(self.seed) ^ 0xA5A5A5A55A5A5A5A)
        self._coin_seq = 0

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._ipc_dir = None
        self._ctrl_mm = None
        self._ctrl_fd = -1

    def _can_use_subprocess(self) -> bool:
        return (
            self.use_subprocess
            and hasattr(self.ctok, "mergeable_ranks")
            and hasattr(self.ctok, "pat_str")
            and hasattr(self.ctok, "special_tokens")
            and hasattr(self.tagger, "canon_lut")
            and os.path.isfile(os.path.abspath(__file__))
        )

    def _write_ctrl_state(self) -> None:
        mm = self._ctrl_mm
        if mm is not None:
            try:
                _CTRL_STRUCT.pack_into(
                    mm,
                    0,
                    int(self._target_T),
                    int(round(float(self._argdense_gamma) * 1_000_000.0)),
                    1 if self._stop_evt.is_set() else 0,
                )
            except Exception:
                pass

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
            tr = self._transducers.get(sub) or {}
            if tr.get("tool_map") and any(v.get("role") != "NATIVE" for v in tr["tool_map"].values()):
                flags += "U"
            if tr.get("ws_src_top"):
                flags += "W"
            if tr.get("unwrap_json_tr"):
                flags += "J"
            elif tr.get("strip_tr_prefix"):
                flags += "P"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self._can_use_subprocess():
            try:
                shm_base = "/dev/shm" if (os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK)) else None
                self._ipc_dir = tempfile.mkdtemp(prefix=f"nanotb_ex_r{self.rank}_", dir=shm_base)
                ctrl_path = os.path.join(self._ipc_dir, "ctrl.bin")
                self._ctrl_fd = os.open(ctrl_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
                os.write(self._ctrl_fd, b"\x00" * _CTRL_STRUCT.size)
                self._ctrl_mm = mmap.mmap(self._ctrl_fd, _CTRL_STRUCT.size, access=mmap.ACCESS_WRITE)
                self._write_ctrl_state()

                cfg_path = os.path.join(self._ipc_dir, "cfg.pkl")
                resolved_info = {
                    "weights": list(self._subset_weights),
                    "paths": dict(self._subset_paths),
                    "lang_sorted": sorted(self._lang_sorted_subs),
                    "strip_stub": sorted(self._strip_stub_subs),
                    "prim_schema": dict(self._prim_schema),
                    "transducers": dict(self._transducers),
                    "enable_sys_norm": bool(self._enable_sys_norm),
                    "enable_tr_norm": bool(self._enable_tr_norm),
                    "require_res1": bool(self.require_res1),
                    "require_think": bool(self.require_think),
                    "require_tool_call": bool(self.require_tool_call),
                }
                worker_cfg = {
                    "tok": {
                        "pat_str": self.ctok.pat_str,
                        "mergeable_ranks": dict(self.ctok.mergeable_ranks),
                        "special_tokens": dict(self.ctok.special_tokens),
                        "system_bodies": dict(getattr(self.ctok, "system_bodies", None) or {}),
                        "vocab_size": int(self.ctok.vocab_size),
                        "bos_id": int(self.bos_id),
                        "eos_id": int(self.eos_id),
                    },
                    "tag": {
                        "sh_id": self.tagger.sh_id,
                        "eh_id": self.tagger.eh_id,
                        "eot_id": self.tagger.eot_id,
                        "asst_ids": list(self.tagger.asst_ids),
                        "user_ids": list(self.tagger.user_ids),
                        "sys_ids": list(self.tagger.sys_ids),
                        "canon_lut": np.asarray(self.tagger.canon_lut, dtype=np.int64),
                        "enabled": bool(self.tagger.enabled),
                    },
                    "train_dir": self.train_dir,
                    "rank": int(self.rank),
                    "world": int(self.world),
                    "seed": int(self.seed),
                    "resolved_info": resolved_info,
                    "exclude_repos_canon": sorted(self.exclude_repos),
                    "hold_prompt_crcs": sorted(self.hold_prompt_crcs),
                    "target_T": int(self._target_T),
                    "require_res1": bool(self.require_res1),
                    "require_think": bool(self.require_think),
                    "lang_sorted_stride": int(self.lang_sorted_stride),
                    "argdense_gamma": float(self._argdense_gamma),
                    "ctx_warmup": int(self.ctx_warmup),
                    "prefix_ramp_end": int(self.prefix_ramp_end),
                    "prefix_ramp_floor": float(self.prefix_ramp_floor),
                    "antiloop": bool(self.antiloop),
                    "task_dedup_cap": int(self.task_dedup_cap),
                    "win_scope_tag": bool(self.win_scope_tag),
                    "open_bins": int(self.open_bins),
                    "elide_dead_obs": bool(self.elide_dead_obs),
                    "elide_turn_left_pad": int(self.elide_turn_left_pad),
                    "elide_turn_right_pad": int(self.elide_turn_right_pad),
                    "elide_c8_pad": int(self.elide_c8_pad),
                    "elide_min_drop": int(self.elide_min_drop),
                    "elide_max_copy_lag": int(self.elide_max_copy_lag),
                    "elide_max_occ": int(self.elide_max_occ),
                    "buckets": buckets,
                    "ctrl_path": ctrl_path,
                }
                with open(cfg_path, "wb") as fp:
                    pickle.dump(worker_cfg, fp, protocol=pickle.HIGHEST_PROTOCOL)

                w_env = os.environ.copy()
                w_env["OMP_NUM_THREADS"] = "1"
                w_env["OPENBLAS_NUM_THREADS"] = "1"
                w_env["MKL_NUM_THREADS"] = "1"
                w_env["CUDA_VISIBLE_DEVICES"] = ""
                script_path = os.path.abspath(__file__)

                for wid, sched in enumerate(buckets):
                    if not sched:
                        continue
                    proc = subprocess.Popen(
                        [sys.executable, "-I", script_path, "--worker", cfg_path, str(wid)],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        env=w_env,
                    )
                    self._procs.append(proc)
                    t = threading.Thread(
                        target=self._pipe_reader_loop,
                        args=(wid, sched, proc),
                        name=f"extra_ipc_r{self.rank}_w{wid}",
                        daemon=True,
                    )
                    t.start()
                    self._threads.append(t)

                self_ref = weakref.ref(self)
                atexit.register(lambda: (self_ref() is not None and self_ref().stop()))
                return True
            except Exception:
                self._cleanup_ipc()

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

    def set_argdense_gamma(self, g: float) -> None:
        self._argdense_gamma = max(0.0, float(g))
        self._write_ctrl_state()

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
            self._write_ctrl_state()
            with self._lock:
                self._win_q.clear()

    def should_use_extra(self, step_key: int = -1, slot_j: int = 0) -> bool:
        """Rank-synchronized SplitMix64 Bernoulli draw (zero 8-rank KVLO straggler desync)."""
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if step_key >= 0:
            h = _splitmix64(
                self._coin_seed
                ^ ((int(step_key) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
                ^ ((int(slot_j) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF)
            )
        else:
            self._coin_seq += 1
            h = _splitmix64(self._coin_seed ^ self._coin_seq)
        u = (h >> 11) * (1.0 / float(1 << 53))
        return u < p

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

    def _cleanup_ipc(self) -> None:
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in self._procs:
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
            try:
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        self._procs = []
        if self._ctrl_mm is not None:
            try:
                self._ctrl_mm.close()
            except Exception:
                pass
            self._ctrl_mm = None
        if self._ctrl_fd >= 0:
            try:
                os.close(self._ctrl_fd)
            except OSError:
                pass
            self._ctrl_fd = -1
        if self._ipc_dir is not None:
            shutil.rmtree(self._ipc_dir, ignore_errors=True)
            self._ipc_dir = None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        self._write_ctrl_state()
        self._cleanup_ipc()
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
            if self.win_scope_tag and lo > 0 and hasattr(self.tagger, "canon_lut"):
                out = _retag_window_scoped_copy(ids[lo:hi], out, self.tagger.canon_lut, self.eos_id)
        return out

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        sub_tr = self._transducers.get(sub)
        mod = self.world * stride_mult
        pass_idx = 0
        while not self._stop_evt.is_set():
            target_rem = (self.rank + pass_idx * self.world) % mod
            line_idx = 0
            prompt_seen = {}
            for raw in _open_gz_lines(path):
                if self._stop_evt.is_set():
                    return
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                self.docs_read += 1
                if not _fast_accept_raw_line(
                    raw, self.require_res1, self.require_think, self.require_tool_call
                ):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if self.require_res1 and obj.get("resolved") not in (1, True):
                    continue
                rk_raw = str(obj.get("repo_key", "") or obj.get("repo", ""))
                if self.exclude_repos:
                    rk = canon_repo_key(rk_raw)
                    if rk and rk in self.exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if self.hold_prompt_crcs or self.task_dedup_cap > 0:
                    pcrc = extract_user_prompt_crc(txt)
                    if pcrc != 0:
                        if pcrc in self.hold_prompt_crcs:
                            continue
                        if self.task_dedup_cap > 0:
                            cur_c = prompt_seen.get(pcrc, 0)
                            if cur_c >= self.task_dedup_cap:
                                continue
                            prompt_seen[pcrc] = cur_c + 1
                txt = transduce_extra_doc(
                    txt,
                    rk_raw,
                    self._prim_schema,
                    sub_tr,
                    enable_sys_norm=self._enable_sys_norm,
                    enable_tr_norm=self._enable_tr_norm,
                    strip_empty_stubs=do_strip_stub,
                )
                if self.antiloop:
                    txt = antiloop_truncate_text(txt)
                if len(txt) < 256:
                    continue
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _pick_qmc_offset(self, ids: np.ndarray, full_cats: np.ndarray, T: int, doc_seq: int, gamma: float) -> int:
        L = len(ids)
        max_lo = L - T
        if max_lo <= 0:
            return 0
        S = max(1, T // 2)
        n_win = (L - T + S - 1) // S + 1
        u = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
        if gamma <= 0.0 or n_win <= 1:
            w_idx = int(u * n_win) % n_win
            return 0 if w_idx == 0 else (max_lo if w_idx == n_win - 1 else w_idx * S)
        is_arg = ((full_cats == 6) | (full_cats == 7)).astype(np.int32)
        cs = np.empty(L + 1, dtype=np.int32)
        cs[0] = 0
        np.cumsum(is_arg, out=cs[1:])
        offs = np.empty(n_win, dtype=np.int64)
        cnts = np.empty(n_win, dtype=np.float64)
        sf_probe = min(max(0, self.ctx_warmup), T // 4)
        for w_i in range(n_win):
            off = 0 if w_i == 0 else (max_lo if w_i == n_win - 1 else w_i * S)
            offs[w_i] = off
            sf = min(sf_probe, off) if off > 0 else 0
            cnts[w_i] = float(cs[off + T] - cs[off + sf])
        pw = np.power(cnts, gamma)
        mean_pw = float(pw.mean())
        w = pw + (0.02 * mean_pw if mean_pw > 0.0 else 1.0)
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        sel = int(np.searchsorted(cdf, u, side="right"))
        if sel >= n_win:
            sel = n_win - 1
        return int(offs[sel])

    def _select_long_window(self, ids: np.ndarray, T: int, doc_seq: int, gamma: float, full_cats=None):
        L = len(ids)
        if L == T:
            off = 0
            w_cats = full_cats.copy() if full_cats is not None else self._tag_doc_slice(ids, 0, T)
        elif gamma > 0.0:
            if full_cats is None:
                full_cats = self._tag_doc_slice(ids, 0, L)
            off = self._pick_qmc_offset(ids, full_cats, T, doc_seq, gamma)
            w_cats = full_cats[off : off + T].copy()
            if self.win_scope_tag and off > 0 and hasattr(self.tagger, "canon_lut"):
                w_cats = _retag_window_scoped_copy(ids[off : off + T], w_cats, self.tagger.canon_lut, self.eos_id)
        else:
            phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
            off = int(phase * (L - T))
            if full_cats is not None:
                w_cats = full_cats[off : off + T].copy()
                if self.win_scope_tag and off > 0 and hasattr(self.tagger, "canon_lut"):
                    w_cats = _retag_window_scoped_copy(ids[off : off + T], w_cats, self.tagger.canon_lut, self.eos_id)
            else:
                w_cats = self._tag_doc_slice(ids, off, off + T)
        w_ids = ids[off : off + T].copy()
        w_elig = _make_prefix_ramp_u8(
            T, off, self.ctx_warmup, self.prefix_ramp_end, self.prefix_ramp_floor
        )
        # Eval-isomorphic BOS attention sink on shifted windows (matches nanotb/bpb.py:76)
        if off > 0 and self.ctx_warmup >= 1 and len(w_ids) >= 2:
            w_ids[0] = self.bos_id
            w_elig[0] = 0
        # CopySafe prefix masking: when win_scope_tag is off, a cat==7 token inside [0, ramp_end)
        # of an off>0 continuation slice may have its antecedent before window start; mask it cleanly.
        if off > 0 and not self.win_scope_tag:
            ramp_hi = min(T, max(self.ctx_warmup, self.prefix_ramp_end))
            if ramp_hi > 0:
                w_elig[:ramp_hi][w_cats[:ramp_hi] == 7] = 0
        return w_ids, w_cats, w_elig

    def _new_pack_bin(self, T: int):
        return [
            np.full(T, self.bos_id, dtype=np.int64),
            np.zeros(T, dtype=np.uint8),
            np.zeros(T, dtype=np.uint8),
            0,
        ]

    def _pack_short_doc(self, open_list: list, ids: np.ndarray, cats: np.ndarray, T: int, emit_fn) -> bool:
        """Online K-open-bin Best-Fit packing (`open_bins=8` lifts extra `elig_frac` from ~0.82 to ~0.96+)."""
        L = len(ids)
        max_open = self.open_bins
        best_i = -1
        best_rem = T + 1
        for i, b in enumerate(open_list):
            rem = T - (b[3] + L)
            if rem >= 0 and rem < best_rem:
                best_rem = rem
                best_i = i

        if best_i >= 0:
            b = open_list[best_i]
        elif len(open_list) < max_open:
            b = self._new_pack_bin(T)
            open_list.append(b)
            best_i = len(open_list) - 1
        else:
            # Flush fullest open bin to reclaim a slot cleanly
            full_i = max(range(len(open_list)), key=lambda i: open_list[i][3])
            fb = open_list.pop(full_i)
            _pad_tail_64(fb[0], fb[3], T, self.eos_id)
            if not emit_fn(fb[0], fb[1], fb[2], T):
                return False
            b = self._new_pack_bin(T)
            open_list.append(b)
            best_i = len(open_list) - 1

        p = b[3]
        b[0][p : p + L] = ids
        b[1][p : p + L] = cats
        b[2][p : p + L] = 255
        b[3] = p + L

        if b[3] >= T - 256:
            fb = open_list.pop(best_i)
            _pad_tail_64(fb[0], fb[3], T, self.eos_id)
            if not emit_fn(fb[0], fb[1], fb[2], T):
                return False
        return True

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        open_list = []
        pack_T = 0
        doc_seq = wid * 1000003

        def _emit_window(ids_1d, cats_1d, elig_1d, T: int) -> bool:
            with self._lock:
                self._win_q.append((ids_1d, cats_1d, elig_1d))
                self.wins_produced += 1
            return True

        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_T != T:
                    open_list = []
                    pack_T = T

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

                full_cats = None
                if self.elide_dead_obs and hasattr(self.tagger, "canon_lut"):
                    full_cats = self._tag_doc_slice(ids, 0, L)
                    ids, full_cats = elide_dead_obs_3gram(
                        ids, full_cats, self.tagger.canon_lut,
                        eos_id=self.eos_id,
                        turn_left_pad=self.elide_turn_left_pad,
                        turn_right_pad=self.elide_turn_right_pad,
                        c8_pad=self.elide_c8_pad,
                        min_drop=self.elide_min_drop,
                        max_copy_lag=self.elide_max_copy_lag,
                        max_occ=self.elide_max_occ,
                        do_elide=True,
                    )
                    L = len(ids)
                    if L < 64:
                        continue

                if L >= T:
                    w_ids, w_cats, w_elig = self._select_long_window(
                        ids, T, doc_seq, float(self._argdense_gamma), full_cats=full_cats
                    )
                    _emit_window(w_ids, w_cats, w_elig, T)
                else:
                    cats = full_cats if full_cats is not None else self._tag_doc_slice(ids, 0, L)
                    self._pack_short_doc(open_list, ids, cats, T, _emit_window)
        except BaseException:
            return

    def _pipe_reader_loop(self, wid: int, sched: list, proc: subprocess.Popen) -> None:
        got_any = False
        try:
            if proc.stdout is None:
                return
            fd = proc.stdout.fileno()
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.015)
                    continue
                hdr_b = _read_exact_fd(fd, _FRAME_HDR.size)
                if hdr_b is None:
                    break
                magic, frame_T, d_read, d_kept = _FRAME_HDR.unpack(hdr_b)
                if magic != _FRAME_MAGIC or frame_T <= 0 or frame_T > 262144:
                    break
                n_bytes = 6 * frame_T
                pay_b = _read_exact_fd(fd, n_bytes)
                if pay_b is None:
                    break
                got_any = True
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                if frame_T != int(self._target_T):
                    continue
                ids = np.frombuffer(pay_b, dtype=np.uint32, count=frame_T, offset=0).astype(np.int64)
                cats = np.frombuffer(pay_b, dtype=np.uint8, count=frame_T, offset=4 * frame_T).copy()
                elig = np.frombuffer(pay_b, dtype=np.uint8, count=frame_T, offset=5 * frame_T).copy()
                with self._lock:
                    if frame_T == int(self._target_T):
                        self._win_q.append((ids, cats, elig))
                        self.wins_produced += 1
        except BaseException:
            pass
        if not got_any and not self._stop_evt.is_set():
            self._producer_loop(wid, sched)

    def _worker_stdout_loop(self, wid: int, sched: list, ctrl_mm, out_buf) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        open_list = []
        pack_T = 0
        doc_seq = wid * 1000003
        last_read = 0
        last_kept = 0

        def _sync_ctrl() -> bool:
            t_ctrl, g_x1e6, stop_flag = _CTRL_STRUCT.unpack_from(ctrl_mm, 0)
            if stop_flag != 0:
                self._stop_evt.set()
                return False
            if t_ctrl > 0:
                self._target_T = int(t_ctrl)
            self._argdense_gamma = max(0.0, float(g_x1e6) * 1e-6)
            return True

        def _emit_ipc(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray, T: int) -> bool:
            nonlocal last_read, last_kept
            if not _sync_ctrl():
                return False
            d_read = max(0, int(self.docs_read - last_read))
            d_kept = max(0, int(self.docs_kept - last_kept))
            last_read = int(self.docs_read)
            last_kept = int(self.docs_kept)
            hdr = _FRAME_HDR.pack(_FRAME_MAGIC, int(T), d_read, d_kept)
            out_buf.write(hdr)
            out_buf.write(ids_1d.astype(np.uint32, copy=False).tobytes())
            out_buf.write(cats_1d.tobytes())
            out_buf.write(elig_1d.tobytes())
            out_buf.flush()
            return True

        try:
            while _sync_ctrl():
                T = int(self._target_T)
                if pack_T != T:
                    open_list = []
                    pack_T = T

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt = next(iters[sub])
                except StopIteration:
                    continue

                if not _sync_ctrl():
                    break
                T = int(self._target_T)
                if pack_T != T:
                    open_list = []
                    pack_T = T

                ids = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1

                full_cats = None
                if self.elide_dead_obs and hasattr(self.tagger, "canon_lut"):
                    full_cats = self._tag_doc_slice(ids, 0, L)
                    ids, full_cats = elide_dead_obs_3gram(
                        ids, full_cats, self.tagger.canon_lut,
                        eos_id=self.eos_id,
                        turn_left_pad=self.elide_turn_left_pad,
                        turn_right_pad=self.elide_turn_right_pad,
                        c8_pad=self.elide_c8_pad,
                        min_drop=self.elide_min_drop,
                        max_copy_lag=self.elide_max_copy_lag,
                        max_occ=self.elide_max_occ,
                        do_elide=True,
                    )
                    L = len(ids)
                    if L < 64:
                        continue

                if L >= T:
                    w_ids, w_cats, w_elig = self._select_long_window(
                        ids, T, doc_seq, float(self._argdense_gamma), full_cats=full_cats
                    )
                    if not _emit_ipc(w_ids, w_cats, w_elig, T):
                        break
                else:
                    cats = full_cats if full_cats is not None else self._tag_doc_slice(ids, 0, L)
                    if not self._pack_short_doc(open_list, ids, cats, T, _emit_ipc):
                        break
        except BaseException:
            return


def _read_exact_fd(fd: int, n: int):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        try:
            chunk = os.read(fd, n - got)
        except InterruptedError:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        c_len = len(chunk)
        mv[got : got + c_len] = chunk
        got += c_len
    return buf


class _FastTikTok:
    """CUDA-free, torch-free exact replica of `CopyTikTok` for isolated worker subprocesses."""

    def __init__(self, tok_cfg: dict):
        import tiktoken

        self.pat_str = tok_cfg["pat_str"]
        self.mergeable_ranks = tok_cfg["mergeable_ranks"]
        self.system_bodies = {str(k): int(v) for k, v in (tok_cfg.get("system_bodies") or {}).items()}
        self.special_tokens = dict(tok_cfg["special_tokens"])
        self.bos_id = int(tok_cfg["bos_id"])
        self.eos_id = int(tok_cfg["eos_id"])
        self.vocab_size = int(tok_cfg["vocab_size"])
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=self.mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in self.mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    def _split_system(self, text: str):
        start = len(_BOS_STR) if text.startswith(_BOS_STR) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER, start):
            start_body = start + len(_SYSTEM_HEADER)
            end = text.find(_EOT_TAG, start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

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


class _FastTokenTagger:
    """Bit-exact torch-free replica of `ToolArgsTokenTagger.tag_session_slice` for worker subprocesses."""

    def __init__(self, tok: _FastTikTok, tag_cfg: dict):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tag_cfg["sh_id"]
        self.eh_id = tag_cfg["eh_id"]
        self.eot_id = tag_cfg["eot_id"]
        self.asst_ids = list(tag_cfg["asst_ids"])
        self.user_ids = list(tag_cfg["user_ids"])
        self.sys_ids = list(tag_cfg["sys_ids"])
        self.canon_lut = np.asarray(tag_cfg["canon_lut"], dtype=np.int64)
        self.enabled = bool(tag_cfg["enabled"])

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

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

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
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = _TAG_THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in _TAG_TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _TAG_ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6

                full_cat[c_start : q + 1] = loc_cat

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

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            i_arg = arg_pos - 1

            arg_keys = (canon_ids[i_arg] << 16) | canon_ids[i_arg + 1]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            pres2 = np.zeros(65536, dtype=np.bool_)
            pres2[uniq_keys & 0xFFFF] = True
            cand_q = np.flatnonzero(pres2[canon_ids[1:] & 0xFFFF])

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            q_c = np.empty(0, dtype=np.int64)
            u_c = np.empty(0, dtype=np.int64)
            if len(cand_q) > 0:
                cand_bg = (canon_ids[cand_q] << 16) | canon_ids[cand_q + 1]
                idx_c = np.searchsorted(uniq_keys, cand_bg)
                hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == cand_bg)
                if np.any(hit_c):
                    q_c = cand_q[hit_c]
                    u_c = idx_c[hit_c]
                    np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            if len(q_c) > 0:
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                if len(valid_qc) > 0:
                    src_tok_mask = np.zeros(n_ids, dtype=bool)
                    src_tok_mask[valid_qc] = True
                    src_tok_mask[valid_qc + 1] = True
                    cat_slice = full_cat[:n_ids]
                    cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def _set_pdeathsig() -> None:
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.prctl(1, int(signal.SIGTERM), 0, 0, 0)
        except Exception:
            pass


def _run_subprocess_worker(cfg_path: str, wid: int) -> None:
    _set_pdeathsig()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with open(cfg_path, "rb") as fp:
        cfg = pickle.load(fp)
    buckets = cfg["buckets"]
    if wid < 0 or wid >= len(buckets) or not buckets[wid]:
        return
    ctrl_fd = os.open(cfg["ctrl_path"], os.O_RDONLY)
    ctrl_mm = mmap.mmap(ctrl_fd, _CTRL_STRUCT.size, access=mmap.ACCESS_READ)
    try:
        tok = _FastTikTok(cfg["tok"])
        tag = _FastTokenTagger(tok, cfg["tag"])
        stream = ExtraWindowStream(
            train_dir=cfg["train_dir"],
            ctok=tok,
            tagger=tag,
            rank=cfg["rank"],
            world=cfg["world"],
            seed=cfg["seed"],
            subsets="auto",
            discovered_info=cfg["resolved_info"],
            exclude_repos_canon=cfg["exclude_repos_canon"],
            hold_prompt_crcs=cfg.get("hold_prompt_crcs"),
            max_queue=16,
            target_T=cfg["target_T"],
            require_res1=cfg["require_res1"],
            require_think=cfg["require_think"],
            lang_sorted_stride=cfg["lang_sorted_stride"],
            n_workers=1,
            argdense_gamma=cfg["argdense_gamma"],
            ctx_warmup=cfg["ctx_warmup"],
            prefix_ramp_end=cfg["prefix_ramp_end"],
            prefix_ramp_floor=cfg["prefix_ramp_floor"],
            antiloop=cfg.get("antiloop", True),
            task_dedup_cap=cfg.get("task_dedup_cap", 2),
            win_scope_tag=cfg.get("win_scope_tag", True),
            open_bins=cfg.get("open_bins", 8),
            use_subprocess=False,
            elide_dead_obs=cfg.get("elide_dead_obs", False),
            elide_turn_left_pad=cfg.get("elide_turn_left_pad", 1024),
            elide_turn_right_pad=cfg.get("elide_turn_right_pad", 128),
            elide_c8_pad=cfg.get("elide_c8_pad", 24),
            elide_min_drop=cfg.get("elide_min_drop", 256),
            elide_max_copy_lag=cfg.get("elide_max_copy_lag", 32768),
            elide_max_occ=cfg.get("elide_max_occ", 8),
        )
        stream._worker_stdout_loop(wid, buckets[wid], ctrl_mm, sys.stdout.buffer)
    finally:
        try:
            ctrl_mm.close()
        except Exception:
            pass
        try:
            os.close(ctrl_fd)
        except OSError:
            pass


def serialize_tok_cfg(ctok) -> dict:
    return {
        "pat_str": ctok.pat_str,
        "mergeable_ranks": dict(ctok.mergeable_ranks),
        "special_tokens": dict(ctok.special_tokens),
        "system_bodies": dict(getattr(ctok, "system_bodies", None) or {}),
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
    }


def serialize_tagger_cfg(tagger) -> dict:
    return {
        "sh_id": tagger.sh_id,
        "eh_id": tagger.eh_id,
        "eot_id": tagger.eot_id,
        "asst_ids": list(tagger.asst_ids),
        "user_ids": list(tagger.user_ids),
        "sys_ids": list(tagger.sys_ids),
        "canon_lut": np.asarray(tagger.canon_lut, dtype=np.int64),
        "enabled": bool(tagger.enabled),
    }


def _run_pretag_subprocess(cfg_path: str) -> None:
    _set_pdeathsig()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    with open(cfg_path, "rb") as fp:
        cfg = pickle.load(fp)
    tok = _FastTikTok(cfg["tok"])
    tag = _FastTokenTagger(tok, cfg["tag"])
    eos_id = int(cfg["eos_id"])
    total_toks = int(cfg["total_toks"])
    d0, d1 = int(cfg["d0"]), int(cfg["d1"])
    if d1 <= d0 or total_toks <= 0:
        return
    toks = np.memmap(cfg["merged_path"], dtype=np.uint16, mode="r", shape=(total_toks,))
    offs = np.load(cfg["offs_path"], mmap_mode="r")
    fd_out = os.open(cfg["cats_path"], os.O_WRONLY)
    try:
        buf_parts = []
        buf_start = int(offs[d0, 0])
        buf_bytes = 0
        for s_idx in range(d0, d1):
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 0:
                continue
            has_eos = int(toks[shi - 1]) == eos_id
            ids_no_eos = np.asarray(toks[slo : shi - int(has_eos)], dtype=np.int64)
            c_arr = tag.tag_session_slice(ids_no_eos, 0, L)
            buf_parts.append(c_arr)
            buf_bytes += L
            if buf_bytes >= (8 << 20):
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
                buf_start += len(raw_b)
                buf_parts.clear()
                buf_bytes = 0
        if buf_parts:
            raw_b = np.concatenate(buf_parts).tobytes()
            os.pwrite(fd_out, raw_b, buf_start)
    finally:
        os.close(fd_out)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _run_subprocess_worker(sys.argv[2], int(sys.argv[3]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "--pretag":
        _run_pretag_subprocess(sys.argv[2])
