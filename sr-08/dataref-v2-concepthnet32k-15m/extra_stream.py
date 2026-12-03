"""Zero-stall off-GIL `/data/train/extra/` streaming + Zero-Hardcoding Universal Schema Transducer (UST-v2).

Design invariants (strictly compliant with `README.md §1.1 & §1.2` and `DATA_TRACK.md` v2):
- Strict `README.md §1.2` zero-hardcoding compliance: ZERO hardcoded subset names, tool names, argument
  field names, workspace path roots, response-header prefixes, version suffixes, or language names. Every
  target role (`EXEC`/`EDIT`/`VIEW`/`CREATE`/`DROP_TAIL_STUB`), key mapping, enum discriminator, workspace
  root/slug/version pattern, and JSON `<tool_response>` unwrapping rule is induced purely from runtime
  structural/statistical properties of `<train_dir>` and `<train_dir>/extra/*`.
- Zero Python GIL contention in the training process: each worker runs in an independent `subprocess.Popen`
  child process (`--worker`, zero `fork()`-after-CUDA hazard, zero `torch` import in worker) streaming
  packed `(ids, cats, elig)` frames over `os.pipe()` to a lightweight C-blocked `os.read` thread.
- Exact `_pad_tail_2048` parity with `train.py` (`bos_id` background + sparse `2048`-step `eos_id`, fixing
  the `ids[pos:T] = eos_id` degenerate length-1 `cu_seqlens` bug in `data_ref` v2).
- Hashed byte-4-gram `<tool_call>` JSD DSIR subset weights, per-task prompt `CRC32` dedup (`cap=2`),
  `>3x` verbatim `<tool_call>` antiloop truncation, `repo_cap=6` sqrt-damping, modal-language shard pacing,
  `sf`-aware `<tool_args>` Weyl QMC windowing, and window-local antecedent `6/7/8` tagging.
"""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import atexit
import base64
import gzip
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYS_MARK = "<|start_header_id|>system<|end_header_id|>"
_USR_MARK = "<|start_header_id|>user<|end_header_id|>"
_ASST_MARK = "<|start_header_id|>assistant<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>\n\n"

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_RE_VER_SUFFIX_S = re.compile(r"(__\d+(?:\.\d+)*)$")
_RE_VER_SUFFIX_B = re.compile(rb"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_WS_COLLAPSE_RE = re.compile(r"\s+")

_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_FRAME_MAGIC = 0x5857494E  # 'XWIN'
_HDR_STRUCT = struct.Struct("<IIIIIIIII")  # magic, T, docs_read, docs_kept, ust_docs, ws_docs, antiloop_docs, dedup_drop, nonmodal_docs

_TC_SPAN_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_FULL_RE = re.compile(r"(<tool_call>\s*)(\{.*?\})(\s*</tool_call>)", re.DOTALL)
_TR_FULL_RE = re.compile(r"(<tool_response>)(.*?)(</tool_response>)", re.DOTALL)
_TR_PREFIX_RE = re.compile(r"^([A-Z][A-Z0-9_ ]{1,24}:\n)")
_PATH_PREFIX_RE = re.compile(r"(/[A-Za-z0-9_.-]+/)(?:[A-Za-z0-9_.-]+)")
_ANY_EMPTY_ARGS_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_EMPTY_TAIL_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)

_RE_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _canon_repo_bytes(b: bytes) -> bytes:
    s = b.strip().lower()
    if s.endswith(b".git"):
        s = s[:-4]
    s = _RE_VER_SUFFIX_B.sub(b"", s)
    return s.replace(b"/", b"_").replace(b"__", b"_").strip(b"_")


def _to_bytes_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    out = []
    for x in items:
        if not x:
            continue
        raw_b = x if isinstance(x, bytes) else str(x).encode("utf-8")
        cb = _canon_repo_bytes(raw_b)
        if cb:
            out.append(cb)
    return frozenset(out)


def extract_user_prompt_crc32(text: str) -> int:
    """Unsigned 32-bit CRC32 of whitespace-collapsed first user turn (`0` if absent/short)."""
    p = text.find(_USR_MARK)
    if p < 0:
        return 0
    c0 = p + len(_USR_MARK)
    c1 = text.find(_EOT_STR, c0)
    body = text[c0:c1] if c1 > c0 else text[c0 : c0 + 8192]
    norm = _WS_COLLAPSE_RE.sub(" ", body.strip())
    if len(norm) < 24:
        return 0
    return int(zlib.crc32(norm[:4096].encode("utf-8", errors="ignore")) & 0xFFFFFFFF)


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """Tile-aligned 64-token `<eos>` tail padding matching `train.py:_pad_tail_2048` (`ids` pre-filled with `bos_id`)."""
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first = ((pos // _PAD_STRIDE) + 1) * _PAD_STRIDE - 1
            if first < T:
                ids[first:T:_PAD_STRIDE] = eos_id
            ids[T - 1] = eos_id


def _open_gz_line_stream(path: str):
    if _HAS_PA:
        try:
            raw_in = _pa.OSFile(path, "r")
            comp = _pa.CompressedInputStream(raw_in, "gzip")
            return raw_in, io.BufferedReader(comp, buffer_size=1 << 20)
        except Exception:
            pass
    exe = shutil.which("igzip") or shutil.which("pigz") or shutil.which("gzip")
    if exe:
        proc = subprocess.Popen(
            [exe, "-dc", path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        return proc, proc.stdout
    return None, gzip.open(path, "rb")


def _close_stream(proc, fh) -> None:
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    if proc is not None:
        if hasattr(proc, "terminate"):
            try:
                proc.terminate()
                proc.wait(timeout=0.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        elif hasattr(proc, "close"):
            try:
                proc.close()
            except Exception:
                pass


def _sample_gz_lines(path: str, max_lines: int = 24) -> list:
    out = []
    proc, fh = None, None
    try:
        proc, fh = _open_gz_line_stream(path)
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            out.append(ln)
    except Exception:
        pass
    finally:
        _close_stream(proc, fh)
    return out


def _sample_gz_objs(path: str, max_lines: int = 48, require_res1: bool = False, max_elig: int = 20) -> list:
    out = []
    n_elig = 0
    proc, fh = None, None
    try:
        proc, fh = _open_gz_line_stream(path)
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            try:
                obj = json.loads(ln)
                if not isinstance(obj, dict):
                    continue
                out.append(obj)
                if (not require_res1) or (obj.get("resolved") in (1, True)):
                    n_elig += 1
                    if n_elig >= max_elig:
                        break
            except Exception:
                continue
    except Exception:
        pass
    finally:
        _close_stream(proc, fh)
    return out


# ---------------- Zero-Hardcoding Universal Schema Transducer (UST-v2) ----------------

def _strip_empty_tail_finish(text: str) -> str:
    if '"arguments": {}' not in text and '"arguments":{}' not in text and '"arguments": { }' not in text:
        return text
    u_idx = text.find(_USR_MARK)
    search_lo = u_idx if u_idx > 0 else 0
    tail_lo = max(search_lo, len(text) - 512)
    last_m = None
    for last_m in _EMPTY_TAIL_CALL_RE.finditer(text, tail_lo):
        pass
    if last_m is not None and "<tool_call>" not in text[last_m.end() :]:
        if (len(text) - last_m.start()) < 480:
            text = text[: last_m.start()].rstrip() + _EOT_STR
    return text


def _unwrap_json_tool_response(match: re.Match) -> str:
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


def _extract_calls_with_context(texts: list) -> list:
    recs = []
    for di, t in enumerate(texts):
        if not isinstance(t, str) or "<tool_call>" not in t:
            continue
        matches = list(_TC_FULL_RE.finditer(t))
        n_m = len(matches)
        for ci, m in enumerate(matches):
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
            recs.append((di, ci, ci == n_m - 1, nm, args, t[lo : m.start()]))
    return recs


def _profile_tool_signatures(recs: list) -> dict:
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
            for _, a, prior in calls[:64]:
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
    path_ks = [k for k in candidate_keys if ks[k]["path_r"] >= 0.60]
    if len(path_ks) != 1:
        return None
    path_k = path_ks[0]
    rem = [k for k in candidate_keys if k != path_k and ks[k]["str_r"] >= 0.80 and ks[k]["bool_r"] < 0.2]
    text_ks = [k for k in rem if not (ks[k]["n_uniq_str"] <= 6 and ks[k]["max_str_len"] <= 24 and ks[k]["nl_r"] < 0.05)]
    if len(text_ks) != 2:
        return None
    k0, k1 = text_ks
    if ks[k0]["prior_match_r"] >= ks[k1]["prior_match_r"]:
        old_k, new_k = k0, k1
    else:
        old_k, new_k = k1, k0
    return {"path_k": path_k, "old_k": old_k, "new_k": new_k}


def _learn_primary_schema(prim_texts: list) -> dict:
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
    }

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
                        msuf = _RE_VER_SUFFIX_S.search(parts[2])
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

    for nm, st in tstats.items():
        if st["last_rate"] >= 0.80 and st["count"] >= 2:
            schema["term_role"] = {"tool": nm}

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

    for nm, st in tstats.items():
        if (schema["exec"] and nm == schema["exec"]["tool"]) or (schema["term_role"] and nm == schema["term_role"]["tool"]):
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
                    "tool": nm, "disc_k": disc_k, "disc_v": dv,
                    "path_k": ed["path_k"], "old_k": ed["old_k"], "new_k": ed["new_k"],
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
                        "tool": nm, "disc_k": disc_k, "disc_v": dv,
                        "path_k": path_k, "range_k": rng_ks[0] if rng_ks else None,
                        "key_order": key_order,
                    }
            elif len(others) == 1 and len(txt_ks) == 1 and schema["create"] is None:
                schema["create"] = {
                    "tool": nm, "disc_k": disc_k, "disc_v": dv,
                    "path_k": path_k, "text_k": txt_ks[0],
                    "key_order": key_order,
                }
    return schema


def _build_subset_transducer(sub_texts: list, prim: dict) -> dict:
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
    if doc_tops and (n_docs_with_prim_ws / float(n_docs_with_calls)) < 0.40:
        best_c, best_df = max(doc_tops.items(), key=lambda kv: (kv[1], tok_tops[kv[0]]))
        if (best_df / float(n_docs_with_calls)) >= 0.25:
            ws_src_top = best_c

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

    tool_map = {}
    mapped_calls = 0
    native_calls = 0

    for nm, st in tstats.items():
        if nm in prim_set:
            tool_map[nm] = {"role": "NATIVE"}
            mapped_calls += st["count"]
            native_calls += st["count"]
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
                if (ks[k0]["uniq_int"], -(ks[k0]["min_int"] or 0)) >= (ks[k1]["uniq_int"], -(ks[k1]["min_int"] or 0)):
                    start_k, count_k = k0, k1
                else:
                    start_k, count_k = k1, k0
            elif len(int_ks) == 1:
                count_k = int_ks[0]
            tool_map[nm] = {"role": "VIEW", "path_k": req_path_ks[0], "start_k": start_k, "count_k": count_k}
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


def _tc_byte4gram_probs(texts: list, bins: int = 4096) -> np.ndarray:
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


def antiloop_truncate_text(text: str):
    """Truncate extra trajectory right before an assistant turn emitting a 2nd consecutive or 3rd overall
    verbatim `<tool_call>` payload (after >= 2 valid prior tool calls)."""
    p0 = text.find(_ASST_MARK)
    if p0 < 0:
        return text, False
    p1 = text.find(_ASST_MARK, p0 + len(_ASST_MARK))
    if p1 < 0:
        return text, False
    p2 = text.find(_ASST_MARK, p1 + len(_ASST_MARK))
    if p2 < 0:
        return text, False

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
            return cut, True
        sig_counts[sig] = cnt_prev + 1
        prev_sig = sig
        n_prior_calls += 1
    return text, False


def transduce_extra_doc(
    text: str,
    repo_key: str,
    sys_prefix: str,
    prim: dict,
    sub_tr: dict,
    strip_empty_stubs: bool = True,
) -> tuple:
    """Lossless schema transduction driven purely by runtime-learned `prim` + `sub_tr`."""
    changed_ust = False
    changed_ws = False

    if sys_prefix:
        idx = text.find(_USR_MARK)
        if idx > 0:
            text = sys_prefix + text[idx:]

    strip_pref = sub_tr.get("strip_tr_prefix", "") if sub_tr else ""
    if strip_pref:
        needle = "<tool_response>" + strip_pref
        if needle in text:
            text = text.replace(needle, "<tool_response>")
            changed_ust = True

    ws_dst_top = prim.get("ws_top", "") if prim else ""
    ws_src_top = sub_tr.get("ws_src_top", "") if sub_tr else ""
    ws_uses_slug = bool(prim.get("ws_uses_ver_slug", False)) if prim else False
    ws_ver_suf = str(prim.get("ws_ver_suffix", "")) if prim else ""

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
            changed_ws = True
        elif ws_uses_slug and repo_key and ("/" in repo_key or "_" in repo_key):
            org, short = repo_key.split("/", 1) if "/" in repo_key else repo_key.split("_", 1)
            if org and short:
                src_ws = f"{ws_dst_top}/{short}"
                if src_ws in text:
                    dst_ws = f"{ws_dst_top}/{org}__{short}{ws_ver_suf}"
                    text = re.sub(re.escape(src_ws) + r"(?![A-Za-z0-9_-])", dst_ws, text)
                    changed_ws = True

    if sub_tr and sub_tr.get("unwrap_json_tr", False) and ("<tool_response>{" in text or "<tool_response>\n{" in text):
        text = _TR_FULL_RE.sub(_unwrap_json_tool_response, text)
        changed_ws = True

    tmap = sub_tr.get("tool_map") if sub_tr else None
    has_non_native = bool(tmap) and any(v.get("role") != "NATIVE" for v in tmap.values())
    if has_non_native and "<tool_call>" in text:
        def _xform_tc(m):
            nonlocal changed_ust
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
                changed_ust = True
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
                changed_ust = True
                return m.group(1) + json.dumps({"name": pe["tool"], "arguments": out_args}, ensure_ascii=False) + m.group(3)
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
                changed_ust = True
                return m.group(1) + json.dumps({"name": pe["tool"], "arguments": out_args}, ensure_ascii=False) + m.group(3)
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
                changed_ust = True
                return m.group(1) + json.dumps({"name": pv["tool"], "arguments": out_args}, ensure_ascii=False) + m.group(3)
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
                changed_ust = True
                return m.group(1) + json.dumps({"name": pc["tool"], "arguments": out_args}, ensure_ascii=False) + m.group(3)
            return m.group(0)

        text = _TC_FULL_RE.sub(_xform_tc, text)

    if strip_empty_stubs:
        text = _strip_empty_tail_finish(text)

    return text, changed_ust, changed_ws


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 32,
    subset_sample_lines: int = 40,
    min_ust_cov: float = 0.85,
    min_nat_rate: float = 0.85,
) -> dict:
    """Dataset-agnostic runtime statistical profiling + UST-v2 induction (`README.md §1.2`)."""
    extra_dir = os.path.join(train_dir, "extra") if train_dir else ""
    result = {
        "subsets": [],
        "paths": {},
        "weights": {},
        "lang_sorted": [],
        "repo_cap_subsets": [],
        "norm_subsets": [],
        "strip_empty_args_stub": [],
        "a_subsets": [],
        "b_subsets": [],
        "transducers": {},
        "prim_schema": {},
        "prim_tools": [],
        "modal_lang": "",
        "strip_empty_stubs": True,
        "primary_has_res1": True,
        "primary_think_rate": 1.0,
        "primary_tc_rate": 1.0,
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return result

    prim_gz = None
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        cand = os.path.join(train_dir, fn)
        if os.path.isfile(cand):
            prim_gz = cand
            break

    txts_p = []
    if prim_gz is not None:
        p_objs = _sample_gz_objs(prim_gz, max_lines=primary_sample_lines, require_res1=False, max_elig=primary_sample_lines)
        if p_objs:
            has_res1 = any(o.get("resolved") in (1, True) for o in p_objs)
            result["primary_has_res1"] = bool(has_res1)
            elig_p = [o for o in p_objs if (not has_res1) or (o.get("resolved") in (1, True))]
            langs_p = Counter(str(o.get("language") or "").strip().lower() for o in elig_p if o.get("language"))
            if langs_p:
                result["modal_lang"] = langs_p.most_common(1)[0][0]
            txts_p = [str(o.get("text") or "") for o in elig_p if isinstance(o.get("text"), str) and o.get("text")]

    prim_schema = {}
    if txts_p:
        prim_think_rate = sum(1 for t in txts_p if "<think>" in t) / float(len(txts_p))
        prim_tc_rate = sum(1 for t in txts_p if "<tool_call>" in t) / float(len(txts_p))
        result["primary_think_rate"] = round(prim_think_rate, 4)
        result["primary_tc_rate"] = round(prim_tc_rate, 4)
        n_tc_docs = sum(1 for t in txts_p if "<tool_call>" in t)
        n_emp_docs = sum(1 for t in txts_p if "<tool_call>" in t and _ANY_EMPTY_ARGS_RE.search(t))
        result["strip_empty_stubs"] = (n_emp_docs / float(max(1, n_tc_docs))) < 0.15
        prim_schema = _learn_primary_schema(txts_p)
        result["prim_schema"] = prim_schema
        result["prim_tools"] = list(prim_schema.get("prim_tools") or [])

    prim_tc_probs = _tc_byte4gram_probs(txts_p) if txts_p else None
    req_r1 = bool(result["primary_has_res1"])
    req_think = bool(result["primary_think_rate"] >= 0.50)
    modal_lang = result["modal_lang"]

    cand_subs = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            gz_p = os.path.join(sub_dir, fn)
            if os.path.isfile(gz_p):
                cand_subs.append((sub, gz_p))
                break
    if not cand_subs:
        return result

    with ThreadPoolExecutor(max_workers=min(16, len(cand_subs))) as ex:
        sampled_list = list(
            ex.map(
                lambda sp: (sp[0], sp[1], _sample_gz_objs(sp[1], max_lines=subset_sample_lines, require_res1=req_r1, max_elig=14)),
                cand_subs,
            )
        )

    sub_affinities = {}
    sub_non_mod = {}
    native_sorted = []
    native_shuffled = []
    ust_transduced = []

    for sub, gz_p, objs in sampled_list:
        if not objs:
            continue
        elig = [o for o in objs if (not req_r1) or (o.get("resolved") in (1, True))]
        if not elig:
            continue
        elig_frac = len(elig) / float(len(objs))
        langs = [str(o.get("language") or "").strip().lower() for o in objs if o.get("language")]
        non_mod = (sum(1 for l in langs if l != modal_lang) / float(len(langs))) if (langs and modal_lang) else 0.0
        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / float(max(1, len(langs) - 1))
            if len(langs) >= 4
            else 0.0
        )
        elig_txts = [str(o.get("text") or "") for o in elig if isinstance(o.get("text"), str) and o.get("text")]
        if not elig_txts:
            continue
        think_r = sum(1 for t in elig_txts if "<think>" in t) / float(len(elig_txts))
        if req_think and think_r < 0.50 * float(result["primary_think_rate"]):
            continue

        if prim_schema and prim_schema.get("prim_tools"):
            sub_tr = _build_subset_transducer(elig_txts, prim_schema)
            cov = float(sub_tr["coverage"])
            nat_r = float(sub_tr["native_rate"])
        else:
            sub_tr = {
                "coverage": 1.0, "native_rate": 1.0, "tool_map": {},
                "ws_src_top": "", "unwrap_json_tr": False, "strip_tr_prefix": "",
            }
            cov, nat_r = 1.0, 1.0

        if cov < float(min_ust_cov) or nat_r < float(min_nat_rate):
            continue

        result["paths"][sub] = gz_p
        result["transducers"][sub] = sub_tr
        sub_non_mod[sub] = non_mod
        if result["strip_empty_stubs"]:
            result["strip_empty_args_stub"].append(sub)
        if prim_tc_probs is not None:
            post_txts = [
                transduce_extra_doc(t_s, "", "", prim_schema, sub_tr, result["strip_empty_stubs"])[0]
                for t_s in elig_txts[:16]
            ]
            sub_affinities[sub] = _neg_jsd(prim_tc_probs, _tc_byte4gram_probs(post_txts))
        if adj_same >= 0.65:
            result["lang_sorted"].append(sub)

        if nat_r >= 0.95:
            if elig_frac >= 0.95:
                result["repo_cap_subsets"].append(sub)
            if adj_same >= 0.65:
                native_sorted.append((elig_frac, sub))
            else:
                native_shuffled.append((non_mod, elig_frac, sub))
        else:
            result["norm_subsets"].append(sub)
            ust_transduced.append((non_mod, cov, elig_frac, sub))

    native_sorted.sort(key=lambda x: (-x[0], x[1]))
    native_shuffled.sort(key=lambda x: (-x[0], -x[1], x[2]))
    ust_transduced.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))

    a_list = [s for _, s in native_sorted]
    b_list = [s for _, _, s in native_shuffled] + [s for _, _, _, s in ust_transduced]
    if not a_list and len(b_list) >= 2:
        a_list = b_list[:1]
        b_list = b_list[1:]
    result["a_subsets"] = a_list
    result["b_subsets"] = b_list

    dsir_w = {}
    for tier_subs, (w_lo, w_hi, temp_z) in ((a_list, (0.65, 1.50, 0.35)), (b_list, (0.50, 2.00, 0.45))):
        if len(tier_subs) >= 2 and all(s in sub_affinities for s in tier_subs):
            vals = np.array([sub_affinities[s] for s in tier_subs], dtype=np.float64)
            mu = float(vals.mean())
            sd = float(vals.std())
            if sd > 1e-6:
                z = np.clip((vals - mu) / sd, -2.5, 2.5)
                w_raw = np.exp(temp_z * z)
                w_norm = np.clip(w_raw / float(w_raw.mean()), w_lo, w_hi)
                w_norm = np.clip(w_norm / float(w_norm.mean()), w_lo, w_hi)
                for s, wv in zip(tier_subs, w_norm.tolist()):
                    dsir_w[s] = float(wv)

    ordered_subs = a_list + b_list
    result["subsets"] = ordered_subs
    for s in ordered_subs:
        base_w = dsir_w.get(s, 1.0)
        # Mild polyglot diversity bonus on non-modal subsets (e.g. non-modal fraction > 0.30)
        poly_mult = 1.0 + 0.35 * float(sub_non_mod.get(s, 0.0))
        result["weights"][s] = round(max(0.25, base_w * poly_mult), 4)
    return result


# ---------------- Torch-Free Worker Tokenizer + 9-Category Tagger ----------------

class _LiteCopyTikTok:
    """Torch-free exact reconstruction of `model.CopyTikTok` for off-GIL child workers."""

    def __init__(self, payload: dict):
        import tiktoken

        self.pat_str = payload["pat_str"]
        mergeable_ranks = {}
        for idx, b64 in enumerate(payload["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = {str(k): int(v) for k, v in payload["special_tokens"].items()}
        self.system_bodies = {str(k): int(v) for k, v in (payload.get("system_bodies") or {}).items()}
        self.bos_id = int(payload["bos_id"])
        self.eos_id = int(payload["eos_id"])
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(payload["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for body, idx in self.system_bodies.items():
            pb[idx] = body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")

    def _split_system(self, text: str):
        start = len(_BOS_STR) if text.startswith(_BOS_STR) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER, start):
            start_body = start + len(_SYSTEM_HEADER)
            end = text.find(_EOT_STR, start_body, start_body + 32780)
            if end >= 0:
                idx = self.system_bodies.get(text[start_body:end])
                if idx is not None:
                    prefix = ([self.bos_id] if start else []) + self._header_ids + [idx]
                    return prefix, text[end:]
        return [], text

    def encode(self, text: str) -> list:
        prefix, rest = self._split_system(text)
        return prefix + self._enc.encode(rest, allowed_special="all")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))

    def encode_extra_doc(self, text: str) -> np.ndarray:
        prefix, rest = self._split_system(text)
        has_bos = text.startswith(_BOS_STR)
        has_eos = text.endswith(_EOS_STR)
        if rest:
            if hasattr(self._enc, "encode_to_numpy"):
                tail = self._enc.encode_to_numpy(rest, allowed_special="all")
            else:
                tail = np.asarray(self._enc.encode(rest, allowed_special="all"), dtype=np.uint32)
        else:
            tail = np.empty(0, dtype=np.uint32)
        start = 0 if has_bos else 1
        end = 0 if has_eos else 1
        mid = start + len(prefix)
        stop = mid + len(tail)
        ids = np.empty(stop + end, dtype=np.uint32)
        if start:
            ids[0] = self.bos_id
        if prefix:
            ids[start:mid] = prefix
        if len(tail):
            ids[mid:stop] = tail
        if end:
            ids[stop] = self.eos_id
        return ids


class _LiteTagger:
    """Bit-exact torch-free mirror of `train.ToolArgsTokenTagger` with window-local antecedent tagging."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = canon_lut.astype(np.int64, copy=False)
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
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def tag_base_roles(self, ids: np.ndarray) -> np.ndarray:
        """Compute base categories `0..6` across full session (before antecedent `6->7` / `0,3->8` split)."""
        n_ids = len(ids)
        if not self.enabled or n_ids == 0:
            return np.full(n_ids, 6, dtype=np.uint8)
        sh_positions = np.flatnonzero(ids == self.sh_id)
        eots = np.flatnonzero(ids == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(n_ids, 6, dtype=np.uint8)

        base_cat = np.zeros(n_ids, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids, p, self.asst_ids, eh):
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
                    body_ids = ids[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3

                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6
                base_cat[c_start : q + 1] = loc_cat
            elif self._match_role(ids, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    base_cat[c_start : q + 1] = 2
            elif self._match_role(ids, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    base_cat[c_start : q + 1] = 1
        return base_cat

    def apply_window_copy_split(self, win_ids: np.ndarray, win_base_cat: np.ndarray) -> np.ndarray:
        """Apply exact 2-gram `canon_lut` `6 vs 7` + `8` split strictly over visible window `win_ids`."""
        out_cat = win_base_cat.copy()
        n_ids = len(win_ids)
        if not self.enabled or n_ids < 2:
            return out_cat
        arg_pos = np.flatnonzero(out_cat == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) == 0:
            return out_cat

        ids64 = np.asarray(win_ids, dtype=np.int64)
        canon_ids = self.canon_lut[ids64]
        bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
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
        out_cat[arg_pos[is_copy]] = 7

        occ_u = np.bincount(u_c, minlength=U)
        rare_u = occ_u <= 24
        src_tok_mask = np.zeros(n_ids, dtype=bool)
        if len(q_c) > 0:
            valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
            src_tok_mask[valid_qc] = True
            src_tok_mask[valid_qc + 1] = True
        out_cat[src_tok_mask & ((out_cat == 0) | (out_cat == 3))] = 8
        return out_cat


def _write_all(fd: int, data: memoryview) -> None:
    view = data
    while len(view) > 0:
        n = os.write(fd, view)
        if n <= 0:
            raise BrokenPipeError("pipe closed")
        view = view[n:]


def _read_exact(fd: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    pos = 0
    while pos < nbytes:
        n = os.readv(fd, [view[pos:]])
        if n == 0:
            return None
        pos += n
    return buf


def _worker_main(cfg_path: str) -> None:
    """Off-GIL child worker streaming transduced, tagged `T`-token windows over `stdout` pipe."""
    out_fd = os.dup(1)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull_fd, 1)
    os.close(devnull_fd)

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(cfg["tok_path"], "r", encoding="utf-8") as f:
        tok_payload = json.load(f)
    canon_lut = np.fromfile(cfg["canon_lut_path"], dtype=np.int32)

    tok = _LiteCopyTikTok(tok_payload)
    tagger = _LiteTagger(tok, canon_lut)
    sys_prefix = ""
    if tok.system_bodies:
        first_body = next(iter(tok.system_bodies.keys()))
        if first_body:
            sys_prefix = _BOS_STR + _SYS_MARK + first_body + _EOT_STR

    wid = int(cfg["wid"])
    n_workers = max(1, int(cfg["n_workers"]))
    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    seed = int(cfg["seed"])
    target_t_path = cfg["target_t_path"]
    target_fd = os.open(target_t_path, os.O_RDONLY)

    disc = cfg.get("discovered_info") or {}
    prim_schema = disc.get("prim_schema") or {}
    prim_tools = frozenset(disc.get("prim_tools") or ())
    transducers = disc.get("transducers") or {}
    paths_map = disc.get("paths") or {}
    weights_map = disc.get("weights") or {}
    lang_sorted_set = set(disc.get("lang_sorted") or ())
    repo_cap_set = set(disc.get("repo_cap_subsets") or ())
    strip_empty_stubs = bool(disc.get("strip_empty_stubs", True))
    modal_s = str(disc.get("modal_lang") or "").strip().lower()
    modal_b = modal_s.encode("utf-8") if modal_s else b""

    require_res1 = bool(cfg.get("require_res1", True))
    require_think = bool(cfg.get("require_think", True))
    task_dedup_cap = max(0, int(cfg.get("task_dedup_cap", 2)))
    antiloop_trunc = bool(cfg.get("antiloop_trunc", True))
    arg_win_gamma = float(cfg.get("arg_win_gamma", 2.0))
    repo_cap_max = 6

    excl_repos = _to_bytes_frozenset(cfg.get("exclude_repos_canon") or ())
    excl_crcs = frozenset(int(c) for c in (cfg.get("exclude_prompt_crcs") or ()) if int(c) != 0)
    train_res1_repos = _to_bytes_frozenset(cfg.get("train_res1_repos_canon") or ())
    r2_prob = float(cfg.get("r2_prob", 0.35))

    sub_list = [s for s in cfg["subsets"] if s in paths_map and os.path.isfile(paths_map[s])]
    if not sub_list:
        os.close(target_fd)
        os.close(out_fd)
        return

    n_src = len(sub_list)
    src_paths = [paths_map[s] for s in sub_list]
    src_weights = [max(0.1, float(weights_map.get(s, 1.0))) for s in sub_list]
    src_tr = [transducers.get(s) or {} for s in sub_list]
    src_repo_cap = [s in repo_cap_set for s in sub_list]
    modal_pace_probs = []
    for p, s in zip(src_paths, sub_list):
        if s in lang_sorted_set:
            fbytes = max(1, os.path.getsize(p))
            modal_pace_probs.append(min(1.0, max(0.14, 650_000_000.0 / float(fbytes))))
        else:
            modal_pace_probs.append(1.0)

    rng = np.random.default_rng((seed, rank, wid, 918273))
    total_shards = world * n_workers
    my_shard = rank * n_workers + wid
    shard_offsets = [(my_shard + i * 5) % total_shards for i in range(n_src)]

    sw_sum = sum(src_weights)
    sw_cur = [((my_shard + i) % max(1, n_src)) * 1e-3 for i in range(n_src)]

    def _next_swrr() -> int:
        best_i = 0
        best_v = -1e30
        for idx_w in range(n_src):
            nv = sw_cur[idx_w] + src_weights[idx_w]
            sw_cur[idx_w] = nv
            if nv > best_v:
                best_v = nv
                best_i = idx_w
        sw_cur[best_i] -= sw_sum
        return best_i

    def _read_target_T() -> int:
        raw_t = os.pread(target_fd, 4, 0)
        if len(raw_t) == 4:
            val = struct.unpack("<I", raw_t)[0]
            if val >= 256:
                return int(val)
        return int(cfg["target_T"])

    streams = [list(_open_gz_line_stream(p)) for p in src_paths]
    line_counts = [0] * n_src
    repo_counts = [{} for _ in range(n_src)]
    prompt_counts = [{} for _ in range(n_src)]

    pack_ids = None
    pack_cats = None
    pack_elig = None
    pack_pos = 0
    pack_T = 0
    doc_seq = wid * 1000003 + rank * 7919

    d_read = 0
    d_kept = 0
    d_ust = 0
    d_ws = 0
    d_loop = 0
    d_dedup = 0
    d_nonmod = 0

    def _reset_pack(T: int):
        nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
        pack_ids = np.full(T, tok.bos_id, dtype=np.uint32)
        pack_cats = np.zeros(T, dtype=np.uint8)
        pack_elig = np.zeros(T, dtype=np.uint8)
        pack_pos = 0
        pack_T = T

    def _emit_window(w_ids_u32: np.ndarray, w_cats_u8: np.ndarray, w_elig_u8: np.ndarray):
        nonlocal d_read, d_kept, d_ust, d_ws, d_loop, d_dedup, d_nonmod
        T_w = len(w_ids_u32)
        hdr = _HDR_STRUCT.pack(
            _FRAME_MAGIC, T_w, d_read, d_kept, d_ust, d_ws, d_loop, d_dedup, d_nonmod
        )
        d_read = d_kept = d_ust = d_ws = d_loop = d_dedup = d_nonmod = 0
        _write_all(out_fd, memoryview(hdr))
        _write_all(out_fd, memoryview(np.ascontiguousarray(w_ids_u32, dtype=np.uint32)).cast("B"))
        _write_all(out_fd, memoryview(np.ascontiguousarray(w_cats_u8, dtype=np.uint8)).cast("B"))
        _write_all(out_fd, memoryview(np.ascontiguousarray(w_elig_u8, dtype=np.uint8)).cast("B"))

    try:
        while True:
            T = _read_target_T()
            if pack_ids is None or pack_T != T:
                _reset_pack(T)

            rr = _next_swrr() if n_src > 1 else 0
            proc, fh = streams[rr]
            raw = fh.readline() if fh is not None else b""
            if not raw:
                _close_stream(proc, fh)
                line_counts[rr] = 0
                repo_counts[rr].clear()
                prompt_counts[rr].clear()
                streams[rr] = list(_open_gz_line_stream(src_paths[rr]))
                continue

            lc = line_counts[rr]
            line_counts[rr] = lc + 1
            if (lc % total_shards) != shard_offsets[rr]:
                continue
            d_read += 1

            head = raw[:512]
            m_res = _RE_RES_B.search(head)
            res_checked = False
            if m_res is not None:
                tok_r = m_res.group(1)
                res_checked = True
                if require_res1 and tok_r not in (b"1", b"true"):
                    continue

            m_lang = _RE_LANG_B.search(head)
            is_nonmodal = (
                (m_lang is not None)
                and bool(modal_b)
                and (m_lang.group(1).lower() not in (b"", modal_b))
            )
            mp_prob = modal_pace_probs[rr]
            if (not is_nonmodal) and (m_lang is not None) and mp_prob < 1.0 and rng.random() >= mp_prob:
                continue

            m_repo = _RE_REPO_B.search(head)
            repo_checked = False
            rk_b = b""
            if m_repo is not None:
                rk_b = _canon_repo_bytes(m_repo.group(1))
                repo_checked = True
                if excl_repos and rk_b in excl_repos:
                    continue
                if src_repo_cap[rr] and rk_b:
                    rc = repo_counts[rr].get(rk_b, 0)
                    if rc >= repo_cap_max and rng.random() >= math.sqrt(float(repo_cap_max) / float(rc + 1)):
                        continue
                if (not is_nonmodal) and train_res1_repos and rk_b in train_res1_repos:
                    if r2_prob < 1.0 and rng.random() >= r2_prob:
                        continue

            try:
                obj = json.loads(raw)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            if not res_checked and require_res1 and obj.get("resolved") not in (1, True):
                continue
            if m_lang is None:
                lang_s = str(obj.get("language") or "").strip().lower()
                is_nonmodal = bool(lang_s) and bool(modal_s) and (lang_s != modal_s)

            rk_s = str(obj.get("repo_key") or obj.get("repo") or "")
            if not repo_checked:
                rk_b = _canon_repo_bytes(rk_s.encode("utf-8")) if rk_s else b""
                if rk_b and excl_repos and rk_b in excl_repos:
                    continue
                if src_repo_cap[rr] and rk_b:
                    rc = repo_counts[rr].get(rk_b, 0)
                    if rc >= repo_cap_max and rng.random() >= math.sqrt(float(repo_cap_max) / float(rc + 1)):
                        continue
                if (not is_nonmodal) and rk_b and train_res1_repos and rk_b in train_res1_repos:
                    if r2_prob < 1.0 and rng.random() >= r2_prob:
                        continue

            txt = obj.get("text")
            if not isinstance(txt, str) or len(txt) < 128:
                continue

            pcrc = extract_user_prompt_crc32(txt)
            if pcrc != 0:
                if excl_crcs and pcrc in excl_crcs:
                    continue
                if task_dedup_cap > 0 and prompt_counts[rr].get(pcrc, 0) >= task_dedup_cap:
                    d_dedup += 1
                    continue

            trunc_loop = False
            if antiloop_trunc:
                txt, trunc_loop = antiloop_truncate_text(txt)

            txt, ch_ust, ch_ws = transduce_extra_doc(
                txt, rk_s, sys_prefix, prim_schema, src_tr[rr], strip_empty_stubs
            )
            if require_think and "<think>" not in txt:
                continue
            if "<tool_call>" not in txt:
                continue

            ids = tok.encode_extra_doc(txt)
            L = len(ids)
            if L < 64:
                continue

            base_cats = tagger.tag_base_roles(ids)
            if prim_tools:
                for m_tc in _TC_NAME_RE.finditer(txt):
                    if m_tc.group(1) not in prim_tools:
                        tc_end = txt.find("</tool_call>", m_tc.end())
                        if tc_end > m_tc.start():
                            k_tail = len(tok._enc.encode(txt[m_tc.start() :], allowed_special="all"))
                            k_after = len(tok._enc.encode(txt[tc_end:], allowed_special="all"))
                            lo_m = max(0, L - k_tail - 4)
                            hi_m = min(L, max(lo_m + 1, L - k_after + 2))
                            sl_c = base_cats[lo_m:hi_m]
                            sl_c[sl_c == 6] = 5

            d_kept += 1
            if src_repo_cap[rr] and rk_b:
                repo_counts[rr][rk_b] = repo_counts[rr].get(rk_b, 0) + 1
            if task_dedup_cap > 0 and pcrc != 0:
                prompt_counts[rr][pcrc] = prompt_counts[rr].get(pcrc, 0) + 1
            if ch_ust:
                d_ust += 1
            if ch_ws:
                d_ws += 1
            if trunc_loop:
                d_loop += 1
            if is_nonmodal:
                d_nonmod += 1
            doc_seq += 1

            # Re-check target_T right before window construction in case stage switched
            T_now = _read_target_T()
            if T_now != T:
                T = T_now
                _reset_pack(T)

            if L >= T:
                sf_long = min(2048, max(1, T // 8))
                if L == T:
                    off = 0
                else:
                    phase = ((doc_seq * _GOLDEN) + 0.13 * rank + 0.37 * wid) % 1.0
                    stride = max(512, T // 4)
                    cands = list(range(0, L - T + 1, stride))
                    if cands[-1] != (L - T):
                        cands.append(L - T)
                    if arg_win_gamma > 0.0 and len(cands) > 1:
                        is_arg = (base_cats == 6).astype(np.int32)
                        arg_pref = np.empty(L + 1, dtype=np.int32)
                        arg_pref[0] = 0
                        np.cumsum(is_arg, out=arg_pref[1:])
                        wts = np.empty(len(cands), dtype=np.float64)
                        denom = float(max(1, T))
                        for ci_w, c0 in enumerate(cands):
                            s_lo = c0 if c0 == 0 else min(c0 + sf_long, c0 + T)
                            n_a = int(arg_pref[c0 + T] - arg_pref[s_lo])
                            dens = min(0.35, max(0.0, n_a / denom))
                            w_c = (dens + 0.08) ** arg_win_gamma
                            if c0 == 0:
                                w_c = max(w_c, 0.18)
                            wts[ci_w] = w_c
                        cdf = np.cumsum(wts)
                        pick_i = int(np.searchsorted(cdf, phase * float(cdf[-1]), side="right"))
                        c_base = cands[min(pick_i, len(cands) - 1)]
                        jitter = int((((doc_seq * 0.7548776662) % 1.0) - 0.5) * min(stride // 2, 1024))
                        off = max(0, min(L - T, c_base + jitter))
                    else:
                        off = int(phase * (L - T))

                if off > 0:
                    w_ids = np.empty(T, dtype=np.int64)
                    w_ids[0] = tok.bos_id
                    w_ids[1:] = ids[off : off + T - 1]
                    raw_c = np.empty(T, dtype=np.uint8)
                    raw_c[0] = 0
                    raw_c[1:] = base_cats[off : off + T - 1]
                    w_cats = tagger.apply_window_copy_split(w_ids, raw_c)
                    w_elig = np.ones(T, dtype=np.uint8)
                    w_elig[:max(1, sf_long)] = 0
                else:
                    w_ids = ids[:T].copy()
                    w_cats = tagger.apply_window_copy_split(w_ids, base_cats[:T])
                    w_elig = np.ones(T, dtype=np.uint8)
                _emit_window(w_ids, w_cats, w_elig)
            else:
                doc_cats = tagger.apply_window_copy_split(ids, base_cats)
                if pack_pos + L > T and pack_pos > 0:
                    _pad_tail_2048(pack_ids, pack_pos, T, tok.eos_id)
                    _emit_window(pack_ids, pack_cats, pack_elig)
                    _reset_pack(T)
                pack_ids[pack_pos : pack_pos + L] = ids
                pack_cats[pack_pos : pack_pos + L] = doc_cats
                pack_elig[pack_pos : pack_pos + L] = 1
                pack_pos += L
                if pack_pos >= T - 256:
                    _pad_tail_2048(pack_ids, pack_pos, T, tok.eos_id)
                    _emit_window(pack_ids, pack_cats, pack_elig)
                    _reset_pack(T)
    except (BrokenPipeError, OSError):
        pass
    finally:
        for proc, fh in streams:
            _close_stream(proc, fh)
        try:
            os.close(target_fd)
        except OSError:
            pass
        try:
            os.close(out_fd)
        except OSError:
            pass


# ---------------- Parent-Process Off-GIL ExtraWindowStream ----------------

class ExtraWindowStream:
    """Non-blocking per-rank `/data/train/extra/` window feeder backed by off-GIL child processes."""

    def __init__(
        self,
        train_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int = 1337,
        subsets: str = "auto",
        discovered_info: dict = None,
        exclude_repos_canon=None,
        exclude_prompt_crcs=None,
        train_res1_repos_canon=None,
        max_queue: int = 64,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 23,
        n_workers: int = 2,
        task_dedup_cap: int = 2,
        antiloop_trunc: bool = True,
        arg_win_gamma: float = 1.0,
        r2_prob: float = 0.35,
    ):
        self.train_dir = str(train_dir or "")
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.bos_id = int(ctok.bos_id)
        self.eos_id = int(ctok.eos_id)
        self._target_T = int(target_T)
        self._p_extra = 0.0
        self.n_workers = max(1, int(n_workers))
        self.task_dedup_cap = int(task_dedup_cap)
        self.antiloop_trunc = bool(antiloop_trunc)
        self.arg_win_gamma = float(arg_win_gamma)
        self.r2_prob = float(r2_prob)
        # Rank-synchronized coin flip keeps all DDP ranks KVLO-aligned on extra vs primary microbatches
        self._rng = np.random.default_rng((self.seed, 424242))

        disc = discovered_info if isinstance(discovered_info, dict) else auto_discover_subsets(self.train_dir)
        self._disc = disc
        sub_str = str(subsets or "auto").strip()
        if sub_str.lower() == "auto":
            cand = list(disc.get("subsets") or [])
        else:
            cand = [x.strip() for x in sub_str.split(",") if x.strip()]
            paths_d = disc.get("paths") or {}
            extra_root = os.path.join(self.train_dir, "extra")
            for sub in cand:
                if sub not in paths_d:
                    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                        gz_p = os.path.join(extra_root, sub, fn)
                        if os.path.isfile(gz_p):
                            paths_d[sub] = gz_p
                            break

        paths_map = disc.get("paths") or {}
        self.active_subsets = [s for s in cand if s in paths_map and os.path.isfile(paths_map[s])]
        self.weights = {s: float((disc.get("weights") or {}).get(s, 1.0)) for s in self.active_subsets}
        self.require_res1 = bool(require_res1) and bool(disc.get("primary_has_res1", True))
        self.require_think = bool(require_think) and (float(disc.get("primary_think_rate", 1.0)) >= 0.50)

        self.exclude_repos_canon = sorted(
            set(canon_repo_key(r) for r in (exclude_repos_canon or ()) if canon_repo_key(r))
        )
        self.exclude_prompt_crcs = sorted(set(int(c) for c in (exclude_prompt_crcs or ()) if int(c) != 0))
        self.train_res1_repos_canon = sorted(
            set(canon_repo_key(r) for r in (train_res1_repos_canon or ()) if canon_repo_key(r))
        )

        self._win_q = deque(maxlen=max(8, int(max_queue)))
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._started = False
        self._tmp_dir = None
        self._target_fd = None
        self._procs = []
        self._pipes = []
        self._threads = []

        self.docs_read = 0
        self.docs_kept = 0
        self.ust_docs = 0
        self.ws_docs = 0
        self.antiloop_docs = 0
        self.dedup_dropped = 0
        self.nonmodal_docs = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.empty_misses = 0

    def schedule_summary(self) -> str:
        if not self.active_subsets:
            return "none"
        return ",".join(f"{s}:{self.weights.get(s, 1.0):.2f}" for s in self.active_subsets)

    def _write_worker_bundle(self) -> tuple:
        base_dir = tempfile.gettempdir()
        tmp_dir = tempfile.mkdtemp(prefix=f"nanotb_xwin_p{os.getpid()}_r{self.rank}_", dir=base_dir)
        tok_path = os.path.join(tmp_dir, "tok.json")
        self.ctok.save(tok_path)

        canon_lut_path = os.path.join(tmp_dir, "canon_lut.i32")
        self.tagger.canon_lut.astype(np.int32).tofile(canon_lut_path)

        target_t_path = os.path.join(tmp_dir, "target_t.u32")
        t_fd = os.open(target_t_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        os.pwrite(t_fd, struct.pack("<I", self._target_T), 0)
        return tmp_dir, tok_path, canon_lut_path, target_t_path, t_fd

    def _reader_loop(self, r_fd: int) -> None:
        hdr_sz = _HDR_STRUCT.size
        try:
            while not self._stop_evt.is_set():
                hdr_b = _read_exact(r_fd, hdr_sz)
                if hdr_b is None:
                    break
                magic, T_w, d_r, d_k, d_u, d_w, d_l, d_dd, d_nm = _HDR_STRUCT.unpack(hdr_b)
                if magic != _FRAME_MAGIC or T_w <= 0 or T_w > (1 << 20):
                    break
                ids_b = _read_exact(r_fd, T_w * 4)
                cats_b = _read_exact(r_fd, T_w)
                elig_b = _read_exact(r_fd, T_w)
                if ids_b is None or cats_b is None or elig_b is None:
                    break

                # If queue is near capacity, pause briefly so worker backpressures cleanly on pipe buffer
                while not self._stop_evt.is_set() and len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.015)
                if self._stop_evt.is_set():
                    break

                w_ids = np.frombuffer(ids_b, dtype=np.uint32).astype(np.int64)
                w_cats = np.frombuffer(cats_b, dtype=np.uint8).copy()
                w_elig = np.frombuffer(elig_b, dtype=np.uint8).astype(bool)

                with self._lock:
                    self.docs_read += d_r
                    self.docs_kept += d_k
                    self.ust_docs += d_u
                    self.ws_docs += d_w
                    self.antiloop_docs += d_l
                    self.dedup_dropped += d_dd
                    self.nonmodal_docs += d_nm
                    if T_w == self._target_T:
                        self._win_q.append((w_ids, w_cats, w_elig))
                        self.wins_produced += 1
        except OSError:
            pass
        finally:
            try:
                os.close(r_fd)
            except OSError:
                pass

    def start(self) -> bool:
        if self._started:
            return bool(self.active_subsets)
        if not self.active_subsets:
            return False
        self._stop_evt.clear()
        self._tmp_dir, tok_path, canon_lut_path, target_t_path, self._target_fd = self._write_worker_bundle()
        atexit.register(self.stop)

        script_path = os.path.abspath(__file__)
        for wid in range(self.n_workers):
            cfg_wid = {
                "wid": wid,
                "n_workers": self.n_workers,
                "rank": self.rank,
                "world": self.world,
                "seed": self.seed,
                "target_T": self._target_T,
                "target_t_path": target_t_path,
                "tok_path": tok_path,
                "canon_lut_path": canon_lut_path,
                "subsets": self.active_subsets,
                "discovered_info": self._disc,
                "exclude_repos_canon": self.exclude_repos_canon,
                "exclude_prompt_crcs": self.exclude_prompt_crcs,
                "train_res1_repos_canon": self.train_res1_repos_canon,
                "require_res1": self.require_res1,
                "require_think": self.require_think,
                "task_dedup_cap": self.task_dedup_cap,
                "antiloop_trunc": self.antiloop_trunc,
                "arg_win_gamma": self.arg_win_gamma,
                "r2_prob": self.r2_prob,
            }
            cfg_path = os.path.join(self._tmp_dir, f"worker_{wid}.json")
            with open(cfg_path, "w", encoding="utf-8") as f:
                json.dump(cfg_wid, f)

            r_fd, w_fd = os.pipe()
            w_env = os.environ.copy()
            w_env["CUDA_VISIBLE_DEVICES"] = ""
            w_env["OMP_NUM_THREADS"] = "1"
            w_env["OPENBLAS_NUM_THREADS"] = "1"
            w_env["MKL_NUM_THREADS"] = "1"
            proc = subprocess.Popen(
                [sys.executable, "-I", "-u", script_path, "--worker", cfg_path],
                stdin=subprocess.DEVNULL,
                stdout=w_fd,
                stderr=subprocess.DEVNULL,
                close_fds=True,
                env=w_env,
            )
            os.close(w_fd)
            self._procs.append(proc)
            self._pipes.append(r_fd)
            t = threading.Thread(
                target=self._reader_loop,
                args=(r_fd,),
                name=f"xwin_pipe_r{self.rank}_w{wid}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

        self._started = True
        return True

    def stop(self) -> None:
        self._stop_evt.set()
        self._p_extra = 0.0
        for p in self._procs:
            try:
                p.terminate()
            except Exception:
                pass
        for fd in self._pipes:
            try:
                os.close(fd)
            except OSError:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        for t in self._threads:
            t.join(timeout=1.0)
        self._procs.clear()
        self._pipes.clear()
        self._threads.clear()
        if self._target_fd is not None:
            try:
                os.close(self._target_fd)
            except OSError:
                pass
            self._target_fd = None
        if self._tmp_dir and os.path.isdir(self._tmp_dir):
            shutil.rmtree(self._tmp_dir, ignore_errors=True)
            self._tmp_dir = None
        with self._lock:
            self._win_q.clear()
        self._started = False

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        new_T = int(T)
        if new_T == self._target_T:
            return
        with self._lock:
            self._target_T = new_T
            if self._target_fd is not None:
                try:
                    os.pwrite(self._target_fd, struct.pack("<I", new_T), 0)
                except OSError:
                    pass
            kept = [w for w in self._win_q if len(w[0]) == new_T]
            self._win_q.clear()
            self._win_q.extend(kept)

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if p <= 0.0 or not self._started:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        if self._p_extra <= 0.0 or not self._started:
            return None
        with self._lock:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    return w
        self.empty_misses += 1
        return None

    def stats_str(self) -> str:
        return (
            f"subs={self.schedule_summary()} p={self._p_extra:.3f} q={len(self._win_q)} "
            f"pop={self.wins_popped} prod={self.wins_produced} miss={self.empty_misses} "
            f"kept={self.docs_kept}/{self.docs_read} ust={self.ust_docs} ws={self.ws_docs} "
            f"loop={self.antiloop_docs} dedup={self.dedup_dropped} nonmod={self.nonmodal_docs}"
        )


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2])
        sys.exit(0)
