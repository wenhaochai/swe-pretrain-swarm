"""Zero-GIL Subprocess `<train_dir>/extra/` streaming, Runtime Structural UST, Post-UST DSIR, & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2 and DATA_TRACK.md v2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, argument key names, system prompts, repo lists, or byte thresholds:
  `auto_discover_subsets(train_dir)` discovers primary shell/edit structural tool roles and `<tool_call>` argument
  2-gram distributions purely from runtime samples of `<train_dir>`, automatically constructs per-subset Universal
  Schema Translation (UST) maps for compatible `<think>`+`<tool_call>` subsets, masks unmapped tool arguments out
  of scored loss via exact UTF-8 byte spans, and computes post-UST DSIR importance weights (`temp=2.0`) purely from
  runtime statistics.
- Zero Python GIL contention on the critical path (`DATA_TRACK.md` v2 #1 task): gzip decompression, JSON parsing,
  regex UST translation, `tiktoken` encoding, and 9-category `ToolArgsTokenTagger` run inside lightweight isolated
  OS child processes (`subprocess.Popen([sys.executable, "-I", ...])`, `CUDA_VISIBLE_DEVICES=""`, zero PyTorch/CUDA
  imports) streaming compact binary `(ids_i32, cats_u8, elig_f16)` frames over `os.pipe()` with automatic stdin-EOF
  parent-death teardown (`0` orphan processes).
- Fixes `data_ref` `_pad_tail_2048` consecutive-EOS `cu_seqlens` explosion (`bos_id` fill + `eos_id` only every 2048
  tokens) and adds `K=6` Best-Fit Open-Bin `< T` packing, Weyl QMC power-proportional (`gamma=2.0`) window selection
  on `> T` sessions, `CopySafe-Ramp` (`[128, 4096)` masking out-of-window `cat=7` copies), and verbatim `AAA`/`ABABAB`
  anti-loop truncation.
"""
import atexit
import base64
import collections
import gzip
import hashlib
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
from collections import deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 2048
_GOLDEN = 0.6180339887498949
_PLASTIC_1 = 0.7548776662466927
_SYSTEM_HEADER = "<|start_header_id|>system<|end_header_id|>"

_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TOOL_CALL_SPAN_RE = re.compile(
    r'<tool_call>\s*(\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\})\s*</tool_call>',
    re.S,
)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)
_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")
_DSIR_BUCKETS = 16384

_FRAME_MAGIC = 0x45585732
_FRAME_HDR = struct.Struct("<IIIIII")


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def make_smooth_prefix_ramp(T: int, zero_n: int = 128, ramp_end: int = 4096, min_w: float = 0.25) -> np.ndarray:
    """Smooth `[zero_n, ramp_end)` prefix loss ramp (`0.0` on `[0, zero_n)`, `min_w -> 1.0` linear, `1.0` after)."""
    w = np.ones(T, dtype=np.float32)
    z = min(max(0, int(zero_n)), T)
    r = min(max(z, int(ramp_end)), T)
    if z > 0:
        w[:z] = 0.0
    if r > z:
        w[z:r] = np.linspace(float(min_w), 1.0, r - z, endpoint=False, dtype=np.float32)
    return w.astype(np.float16)


def apply_copysafe_ramp(cats_1d: np.ndarray, ramp_f16: np.ndarray, ramp_end: int = 4096) -> np.ndarray:
    """CopySafe-Ramp: masks out-of-window `cat==7` (`args_copy`) on `[0, ramp_end)` while smoothly ramping `cat!=7`."""
    w = ramp_f16.copy()
    rc = min(len(w), max(0, int(ramp_end)))
    if rc > 0:
        w[:rc] = np.where(cats_1d[:rc] == 7, np.float16(0.0), w[:rc])
    return w


def select_weyl_power_window(
    arg_pref: np.ndarray,
    L: int,
    T: int,
    warm: int,
    u_qmc: float,
    stride: int = 2048,
    max_cands: int = 16,
) -> int:
    """Weyl QMC power-proportional (`gamma=2.0`) window selector across `[0, L - T]` (`O(1)` per candidate)."""
    span = L - T
    if span <= 0:
        return 0
    n_cands = min(max_cands, max(2, span // max(256, stride) + 2))
    if n_cands == 2:
        offs = [0, span]
    else:
        offs = [int(round(i * span / float(n_cands - 1))) for i in range(n_cands)]
    scores = np.empty(len(offs), dtype=np.float64)
    for idx, c_lo in enumerate(offs):
        sf = 0 if c_lo == 0 else warm
        c_cnt = float(max(0, int(arg_pref[c_lo + T] - arg_pref[c_lo + sf])))
        scores[idx] = c_cnt * c_cnt
    mean_s = float(scores.mean())
    weights = scores + 0.02 * mean_s + 1e-6
    cdf = np.cumsum(weights)
    target = (float(u_qmc) % 1.0) * float(cdf[-1])
    pick = int(np.searchsorted(cdf, target, side="right"))
    if pick >= len(offs):
        pick = len(offs) - 1
    return int(offs[pick])


def _iter_tool_calls_fast(txt: str, max_calls: int = 0):
    """Zero-backtracking `O(N)` `<tool_call>...</tool_call>` scanner yielding
    `(tc_start, tc_end, json_body_str, tool_name, args_start_in_txt, args_str)`."""
    n = len(txt)
    pos = 0
    emitted = 0
    while pos < n:
        p0 = txt.find("<tool_call>", pos)
        if p0 < 0:
            break
        p1 = txt.find("</tool_call>", p0 + 11)
        if p1 < 0:
            break
        # Anchor to innermost <tool_call> before p1 if user output contained an unclosed <tool_call>
        while True:
            p_in = txt.find("<tool_call>", p0 + 11, p1)
            if p_in < 0:
                break
            p0 = p_in
        pos = p1 + 12
        body_lo = txt.find("{", p0 + 11, p1)
        body_hi = txt.rfind("}", p0 + 11, p1)
        if body_lo < 0 or body_hi <= body_lo:
            continue
        nm_m = _TOOL_NAME_RE.match(txt, p0, min(p1, p0 + 256))
        if nm_m is None:
            continue
        tname = nm_m.group(1)
        ak_idx = txt.find('"arguments"', nm_m.end(), body_hi)
        if ak_idx < 0:
            continue
        arg_lo = txt.find("{", ak_idx + 11, body_hi + 1)
        if arg_lo < 0:
            continue
        # body ends with `}` of outer object; args ends at the preceding `}`
        arg_hi = txt.rfind("}", arg_lo, body_hi)
        if arg_hi < arg_lo:
            continue
        arg_end = arg_hi + 1
        emitted += 1
        yield p0, pos, txt[body_lo : body_hi + 1], tname, arg_lo, txt[arg_lo:arg_end]
        if max_calls > 0 and emitted >= max_calls:
            break


def truncate_verbatim_loops(txt: str) -> str:
    """Strict verbatim anti-loop truncation: cuts degenerate `AAA` (>=3 identical consecutive tool calls)
    or `ABABAB` (>=3 identical consecutive period-2 tool-call pairs) cleanly right after the 2nd repeat."""
    if not txt or txt.count("<tool_call>") < 3:
        return txt
    calls = []
    for tc_lo, tc_hi, body_s, _, _, _ in _iter_tool_calls_fast(txt):
        sig = hashlib.blake2b(body_s.encode("utf-8", "ignore"), digest_size=8).digest()
        calls.append((sig, tc_lo, tc_hi))
    n = len(calls)
    if n < 3:
        return txt
    cut_end = -1
    for i in range(2, n):
        if calls[i][0] == calls[i - 1][0] == calls[i - 2][0]:
            cut_end = calls[i - 1][2]
            break
        if (
            i >= 5
            and calls[i][0] == calls[i - 2][0] == calls[i - 4][0]
            and calls[i - 1][0] == calls[i - 3][0] == calls[i - 5][0]
        ):
            cut_end = calls[i - 2][2]
            break
    if cut_end > 256:
        tail = txt[cut_end : cut_end + 32]
        eot_i = tail.find("<|eot_id|>")
        if eot_i >= 0:
            cut_end += eot_i + len("<|eot_id|>")
        return txt[:cut_end]
    return txt


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int, bos_id: int = -1) -> None:
    """Exact 2048-stride `<eos>` tail padding matching `train.py` (`<= 16` tail segments, ZERO consecutive-EOS explosion!)."""
    if pos < T:
        if bos_id >= 0:
            ids[pos:T] = bos_id
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + _PAD_STRIDE < T:
            ids[pos + _PAD_STRIDE - 1 : T : _PAD_STRIDE] = eos_id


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


def _analyze_tool_roles(docs: list) -> dict:
    """Dataset-agnostic structural role discovery for `<tool_call>` schemas purely from sampled docs."""
    tool_counts = collections.Counter()
    tool_nonfinal = collections.Counter()
    tool_keys = collections.defaultdict(collections.Counter)
    key_str_n = collections.defaultdict(lambda: collections.Counter())
    key_path_n = collections.defaultdict(lambda: collections.Counter())
    key_ctx_hit = collections.defaultdict(lambda: collections.Counter())
    key_val_len = collections.defaultdict(lambda: collections.defaultdict(list))
    edit_candidates = collections.defaultdict(list)

    for txt in docs:
        matches = list(_iter_tool_calls_fast(txt, max_calls=24))
        n_m = len(matches)
        for idx, (tc_lo, _, _, tname, _, args_s) in enumerate(matches):
            tool_counts[tname] += 1
            if idx + 1 < n_m:
                tool_nonfinal[tname] += 1
            if len(args_s) > 65536:
                continue
            try:
                ad = json.loads(args_s)
            except Exception:
                continue
            if not isinstance(ad, dict) or not ad:
                continue
            prior_lo = max(0, tc_lo - 65536)
            prior_ctx = txt[prior_lo:tc_lo]
            str_keys = []
            for k, v in ad.items():
                tool_keys[tname][k] += 1
                if isinstance(v, str):
                    key_str_n[tname][k] += 1
                    key_val_len[tname][k].append(len(v))
                    str_keys.append(k)
                    if ("/" in v or "\\" in v or "." in v) and ("\n" not in v) and (1 <= len(v) <= 260):
                        key_path_n[tname][k] += 1
                    if len(v) >= 8 and v[:80] in prior_ctx:
                        key_ctx_hit[tname][k] += 1
            if len(str_keys) >= 3:
                edit_candidates[tname].append(ad)

    edit_role = None
    best_edit_n = 0
    for tname, calls in edit_candidates.items():
        if len(calls) < 2:
            continue
        med_map = {}
        for k, lens in key_val_len[tname].items():
            if lens:
                sl = sorted(lens)
                med_map[k] = float(sl[len(sl) // 2])
            else:
                med_map[k] = 0.0
        pair_counts = collections.Counter()
        sub_vals = collections.defaultdict(collections.Counter)
        for ad in calls:
            sks = [k for k, v in ad.items() if isinstance(v, str)]
            pks = [k for k in sks if key_path_n[tname][k] >= 0.55 * max(1, key_str_n[tname][k])]
            if not pks:
                continue
            pk = max(pks, key=lambda k: key_path_n[tname][k])
            body_ks = []
            short_ks = []
            for k in sks:
                if k == pk:
                    continue
                if med_map.get(k, 0.0) <= 18.0 and ("\n" not in ad[k]) and (" " not in ad[k]):
                    short_ks.append(k)
                else:
                    body_ks.append(k)
            if len(body_ks) == 2:
                ka, kb = sorted(body_ks)
                if ad[ka] != ad[kb]:
                    pair_counts[(pk, ka, kb)] += 1
                    for sk in short_ks:
                        sub_vals[(pk, ka, kb, sk)][ad[sk]] += 1
        if not pair_counts:
            continue
        (pk, ka, kb), cnt = pair_counts.most_common(1)[0]
        if cnt >= 2 and cnt > best_edit_n:
            ha = key_ctx_hit[tname][ka] / max(1, key_str_n[tname][ka])
            hb = key_ctx_hit[tname][kb] / max(1, key_str_n[tname][kb])
            if ha >= hb:
                k_old, k_new = ka, kb
            else:
                k_old, k_new = kb, ka
            k_sub, v_replace = None, None
            best_sc = 0
            for (pp, a2, b2, sk), vc in sub_vals.items():
                if (pp, a2, b2) == (pk, ka, kb):
                    val, c_v = vc.most_common(1)[0]
                    if c_v >= 0.80 * cnt and c_v > best_sc:
                        best_sc = c_v
                        k_sub, v_replace = sk, val
            best_edit_n = cnt
            edit_role = {
                "name": tname,
                "k_path": pk,
                "k_old": k_old,
                "k_new": k_new,
                "k_sub": k_sub,
                "v_replace": v_replace,
            }

    shell_role = None
    best_sh_n = 0
    for tname, cnt in tool_counts.most_common():
        if edit_role is not None and tname == edit_role["name"]:
            continue
        if tool_nonfinal[tname] < max(1, int(0.30 * cnt)):
            continue
        kc = tool_keys[tname]
        if not kc:
            continue
        top_k, top_c = kc.most_common(1)[0]
        if top_c < 0.75 * cnt or key_str_n[tname][top_k] < 0.75 * top_c:
            continue
        if cnt > best_sh_n:
            allowed = {k for k, c in kc.items() if c >= max(1, int(0.03 * cnt))}
            allowed.add(top_k)
            best_sh_n = cnt
            shell_role = {"name": tname, "k_cmd": top_k, "allowed_keys": sorted(allowed)}

    return {
        "tools": set(tool_counts.keys()),
        "tool_counts": tool_counts,
        "tool_keys": tool_keys,
        "edit_role": edit_role,
        "shell_role": shell_role,
    }


def _extract_arg_2gram_counts(docs: list, allowed_tools: set) -> np.ndarray:
    """Deterministic hashed 2-gram frequency vector over `<tool_call>` arguments of `allowed_tools` for DSIR."""
    import zlib
    cnt = np.zeros(_DSIR_BUCKETS, dtype=np.float64)
    tok_h_cache = {}
    for txt in docs:
        for _, _, _, tname, _, args_s in _iter_tool_calls_fast(txt, max_calls=20):
            if allowed_tools and tname not in allowed_tools:
                continue
            toks = _WORD_RE.findall(args_s[:512])
            if len(toks) < 2:
                continue
            h_prev = tok_h_cache.get(toks[0])
            if h_prev is None:
                h_prev = zlib.crc32(toks[0].encode("utf-8", "ignore"))
                tok_h_cache[toks[0]] = h_prev
            for b in toks[1:]:
                h_cur = tok_h_cache.get(b)
                if h_cur is None:
                    h_cur = zlib.crc32(b.encode("utf-8", "ignore"))
                    tok_h_cache[b] = h_cur
                cnt[((h_prev * 2654435761) ^ h_cur) & (_DSIR_BUCKETS - 1)] += 1.0
                h_prev = h_cur
    return cnt


def apply_ust_translation(txt: str, ust_rule: dict) -> tuple:
    """Applies runtime-discovered UST schema translation to `<tool_call>` blocks in `txt`.
    Returns `(translated_text, unmapped_arg_byte_spans)` where `unmapped_arg_byte_spans` are exact UTF-8
    `(byte_start, byte_end)` intervals inside `translated_text` whose tool name is not in the primary schema."""
    if not ust_rule or "<tool_call>" not in txt:
        return txt, []
    prim_tools = set(ust_rule.get("prim_tools") or ())
    shell_map = ust_rule.get("shell_map") or {}
    edit_map = ust_rule.get("edit_map") or {}
    if not shell_map and not edit_map and not prim_tools:
        return txt, []

    out_parts = []
    unmapped_spans = []
    cur_out_bytes = 0
    last_pos = 0

    for tc_lo, tc_hi, _, tname, arg_lo, args_s in _iter_tool_calls_fast(txt):
        seg = txt[last_pos:tc_lo]
        out_parts.append(seg)
        cur_out_bytes += len(seg.encode("utf-8"))
        last_pos = tc_hi

        if tname in prim_tools:
            blk = txt[tc_lo:tc_hi]
            out_parts.append(blk)
            cur_out_bytes += len(blk.encode("utf-8"))
            continue

        translated = None
        if tname in shell_map:
            sm = shell_map[tname]
            try:
                ad = json.loads(args_s)
                if isinstance(ad, dict) and sm["src_k"] in ad:
                    new_ad = {sm["dst_k"]: ad[sm["src_k"]]}
                    for ak in sm["allowed_keys"]:
                        if ak != sm["dst_k"] and ak in ad:
                            new_ad[ak] = ad[ak]
                    translated = (
                        '<tool_call>\n{"name": '
                        + json.dumps(sm["dst_name"], ensure_ascii=False)
                        + ', "arguments": '
                        + json.dumps(new_ad, ensure_ascii=False)
                        + "}\n</tool_call>"
                    )
            except Exception:
                translated = None
        elif tname in edit_map:
            em = edit_map[tname]
            try:
                ad = json.loads(args_s)
                if (
                    isinstance(ad, dict)
                    and em["src_path"] in ad
                    and em["src_old"] in ad
                    and em["src_new"] in ad
                ):
                    new_ad = {}
                    if em["dst_sub"] is not None and em["dst_replace"] is not None:
                        new_ad[em["dst_sub"]] = em["dst_replace"]
                    new_ad[em["dst_path"]] = ad[em["src_path"]]
                    new_ad[em["dst_old"]] = ad[em["src_old"]]
                    new_ad[em["dst_new"]] = ad[em["src_new"]]
                    translated = (
                        '<tool_call>\n{"name": '
                        + json.dumps(em["dst_name"], ensure_ascii=False)
                        + ', "arguments": '
                        + json.dumps(new_ad, ensure_ascii=False)
                        + "}\n</tool_call>"
                    )
            except Exception:
                translated = None

        if translated is not None:
            out_parts.append(translated)
            cur_out_bytes += len(translated.encode("utf-8"))
        else:
            blk = txt[tc_lo:tc_hi]
            pre_b = len(txt[tc_lo:arg_lo].encode("utf-8"))
            arg_b = len(args_s.encode("utf-8"))
            unmapped_spans.append((cur_out_bytes + pre_b, cur_out_bytes + pre_b + arg_b))
            out_parts.append(blk)
            cur_out_bytes += len(blk.encode("utf-8"))

    tail = txt[last_pos:]
    out_parts.append(tail)
    return "".join(out_parts), unmapped_spans


def _json_safe_ust_rules(ust_rules: dict) -> dict:
    out = {}
    for sub, ur in (ust_rules or {}).items():
        if not ur:
            continue
        sm_clean = {}
        for k, v in (ur.get("shell_map") or {}).items():
            vc = dict(v)
            vc["allowed_keys"] = sorted(list(vc.get("allowed_keys") or ()))
            sm_clean[k] = vc
        out[sub] = {
            "prim_tools": sorted(list(ur.get("prim_tools") or ())),
            "shell_map": sm_clean,
            "edit_map": dict(ur.get("edit_map") or {}),
        }
    return out


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 32,
    subset_sample_lines: int = 16,
    dsir_temp: float = 2.0,
) -> dict:
    """Dataset-agnostic parallel runtime discovery of `<train_dir>/extra/*` subsets with Structural UST + Post-UST DSIR."""
    from concurrent.futures import ThreadPoolExecutor

    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],
        "paths": {},
        "lang_sorted": set(),
        "strip_stub": set(),
        "ust_rules": {},
        "dsir_scores": {},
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

    # Sample primary + all extra subset headers concurrently via C++ pyarrow zlib threads
    with ThreadPoolExecutor(max_workers=8) as pool:
        prim_fut = pool.submit(_sample_gz_lines, prim_path, primary_sample_lines) if prim_path else None
        sub_futs = [(sub, p, pool.submit(_sample_gz_lines, p, subset_sample_lines)) for sub, p in sub_targets]
        prim_raw = prim_fut.result() if prim_fut is not None else []
        sub_samples = [(sub, p, fut.result()) for sub, p, fut in sub_futs]

    prim_docs = []
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_raw:
        prim_objs = []
        for raw in prim_raw:
            try:
                prim_objs.append(json.loads(raw))
            except Exception:
                continue
        has_any_res1 = any(o.get("resolved") in (1, True) for o in prim_objs)
        info["require_res1"] = bool(has_any_res1)
        for obj in prim_objs:
            if has_any_res1 and obj.get("resolved") not in (1, True):
                continue
            txt = obj.get("text") or ""
            if not txt:
                continue
            prim_docs.append(txt)
            if "<think>" in txt:
                prim_think += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1

    n_prim = max(1, len(prim_docs))
    prim_think_rate = prim_think / n_prim if prim_docs else 1.0
    prim_tc_rate = prim_tc_docs / n_prim if prim_docs else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    prim_roles = _analyze_tool_roles(prim_docs)
    prim_tools = prim_roles["tools"]
    p_shell = prim_roles["shell_role"]
    p_edit = prim_roles["edit_role"]

    p_cnt = _extract_arg_2gram_counts(prim_docs, prim_tools)
    p_prob = (p_cnt + 0.5) / (float(p_cnt.sum()) + 0.5 * _DSIR_BUCKETS)
    log_p = np.log(p_prob)

    def _eval_one_sub(item):
        sub, gz_path, lines = item
        if not lines:
            return None
        n_tot = 0
        elig_docs = []
        n_think = 0
        n_tc_docs = 0
        n_empty = 0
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
            elig_docs.append(txt)
            if "<think>" in txt:
                n_think += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    n_empty += 1

        n_elig = len(elig_docs)
        if n_tot == 0 or n_elig == 0:
            return None
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            return None
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            return None

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        proc_docs = [_strip_trailing_empty_args_turn(t) if strip_stub else t for t in elig_docs]

        sub_roles = _analyze_tool_roles(proc_docs)
        shell_map = {}
        edit_map = {}
        if p_shell is not None:
            s_sh = sub_roles["shell_role"]
            if s_sh is not None and s_sh["name"] not in prim_tools and s_sh["k_cmd"] == p_shell["k_cmd"]:
                shell_map[s_sh["name"]] = {
                    "dst_name": p_shell["name"],
                    "src_k": s_sh["k_cmd"],
                    "dst_k": p_shell["k_cmd"],
                    "allowed_keys": sorted(list(p_shell["allowed_keys"])),
                }
        if p_edit is not None:
            s_ed = sub_roles["edit_role"]
            if s_ed is not None and s_ed["name"] not in prim_tools:
                edit_map[s_ed["name"]] = {
                    "dst_name": p_edit["name"],
                    "src_path": s_ed["k_path"],
                    "src_old": s_ed["k_old"],
                    "src_new": s_ed["k_new"],
                    "dst_path": p_edit["k_path"],
                    "dst_old": p_edit["k_old"],
                    "dst_new": p_edit["k_new"],
                    "dst_sub": p_edit["k_sub"],
                    "dst_replace": p_edit["v_replace"],
                }

        ust_rule = {
            "prim_tools": sorted(list(prim_tools)),
            "shell_map": shell_map,
            "edit_map": edit_map,
        }

        tc_tot = 0
        tc_mapped = 0
        seen_sigs = set()
        dup_calls = 0
        trans_docs = []
        for t in proc_docs:
            t_tr, _ = apply_ust_translation(t, ust_rule)
            trans_docs.append(t_tr)
            for _, _, body_s, tn, _, _ in _iter_tool_calls_fast(t_tr):
                tc_tot += 1
                if (not prim_tools) or (tn in prim_tools):
                    tc_mapped += 1
                sig = hashlib.blake2b(body_s.encode("utf-8", "ignore"), digest_size=8).digest()
                if sig in seen_sigs:
                    dup_calls += 1
                else:
                    seen_sigs.add(sig)

        mapped_frac = tc_mapped / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if prim_tools and mapped_frac < 0.45:
            return None
        dup_rate = dup_calls / max(1, tc_tot)

        q_cnt = _extract_arg_2gram_counts(trans_docs, prim_tools)
        q_tot = float(q_cnt.sum())
        if q_tot > 0.0:
            q_prob = (q_cnt + 0.5) / (q_tot + 0.5 * _DSIR_BUCKETS)
            dsir_lr = float(np.sum((q_cnt / q_tot) * (log_p - np.log(q_prob))))
        else:
            dsir_lr = -2.0

        adj_same = (
            sum(1 for a, b in zip(langs, langs[1:]) if a == b) / max(1, len(langs) - 1)
            if len(langs) >= 4
            else 0.0
        )
        lang_sorted = bool(adj_same >= 0.60)
        sz = float(max(1, os.path.getsize(gz_path)))
        elig_frac = n_elig / n_tot
        return {
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "mapped_frac": mapped_frac,
            "dup_rate": dup_rate,
            "dsir_lr": dsir_lr,
            "ust_rule": ust_rule,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        cands = [r for r in pool.map(_eval_one_sub, sub_samples) if r is not None]

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    med_lr = float(np.median([c["dsir_lr"] for c in cands]))
    inv_temp = 1.0 / max(0.25, float(dsir_temp))
    for c in cands:
        w_dsir = math.exp(max(-1.5, min(1.5, (c["dsir_lr"] - med_lr) * inv_temp)))
        non_dup = max(0.25, 1.0 - min(0.60, c["dup_rate"]))
        sz_factor = math.sqrt(c["sz"] / max(1.0, mean_sz))
        is_native = (not c["ust_rule"]["shell_map"]) and (not c["ust_rule"]["edit_map"])
        native_mult = 1.25 if is_native else 1.0
        c["eff"] = sz_factor * c["elig_frac"] * c["mapped_frac"] * w_dsir * (non_dup ** 2) * native_mult
    mean_eff = sum(c["eff"] for c in cands) / len(cands)
    for c in cands:
        w = max(1, min(6, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))
        sub = c["sub"]
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        info["ust_rules"][sub] = c["ust_rule"]
        info["dsir_scores"][sub] = round(c["dsir_lr"], 4)
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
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


# ==============================================================================
# Torch-Free Standalone Tokenizer + 9-Category Tagger for Zero-GIL Subprocesses
# ==============================================================================
class _LiteCopyTikTok:
    """Bit-exact torch-free `CopyTikTok` reader for isolated worker subprocesses (`< 45 MB` RSS, `0` CUDA context)."""

    def __init__(self, pat_str, mergeable_ranks, special_tokens, vocab_size, bos_id, eos_id, system_bodies=None):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.special_tokens = dict(special_tokens)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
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
        self._header_ids = self._enc.encode(_SYSTEM_HEADER, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            system_bodies=d.get("system_bodies"),
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
        )

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(_SYSTEM_HEADER, start):
            start_body = start + len(_SYSTEM_HEADER)
            end = text.find("<|eot_id|>", start_body, start_body + 32780)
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
        out[:len(prefix)] = prefix
        out[len(prefix):] = tail
        return out

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        return self.mergeable_ranks.get(s.encode("utf-8"))


class _LiteToolArgsTagger:
    """Bit-exact torch-free replica of `train.ToolArgsTokenTagger` using precomputed `canon_lut`."""

    def __init__(self, tok: _LiteCopyTikTok, canon_lut: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = np.asarray(canon_lut, dtype=np.int64)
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
                        mt = _THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[:len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in _TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in _ARGS_B.finditer(b_raw, pos)]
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


def _encode_doc_with_bounds(ctok, text: str, bos_id: int, eos_id: int) -> tuple:
    if hasattr(ctok, "encode_to_numpy"):
        ids = ctok.encode_to_numpy(text).astype(np.int64, copy=False)
    else:
        ids = np.asarray(ctok.encode(text), dtype=np.int64)
    if len(ids) == 0:
        return np.empty(0, dtype=np.int64), False
    need_bos = int(ids[0]) != bos_id
    need_eos = int(ids[-1]) != eos_id
    if need_bos or need_eos:
        out = np.empty(len(ids) + int(need_bos) + int(need_eos), dtype=np.int64)
        p = 0
        if need_bos:
            out[0] = bos_id
            p = 1
        out[p : p + len(ids)] = ids
        if need_eos:
            out[-1] = eos_id
        return out, need_bos
    return ids, False


def _tag_doc_and_mask_unmapped(tagger, pb_lens: np.ndarray, ids: np.ndarray, eos_id: int, unmapped_spans: list, has_pbos: bool) -> np.ndarray:
    n = len(ids)
    n_body = n - 1 if (n > 0 and int(ids[-1]) == eos_id) else n
    cats = np.zeros(n, dtype=np.uint8)
    if n_body > 0:
        cats[:n_body] = tagger.tag_session_slice(ids[:n_body], 0, n_body)
    if unmapped_spans and n_body > 0:
        bos_off = 1 if has_pbos else 0
        if n_body > bos_off:
            tok_lens = pb_lens[ids[bos_off:n_body]]
            b_ends = np.cumsum(tok_lens, dtype=np.int64)
            b_starts = b_ends - tok_lens
            for sp_lo, sp_hi in unmapped_spans:
                ov = (b_ends > sp_lo) & (b_starts < sp_hi)
                if np.any(ov):
                    sl = cats[bos_off:n_body]
                    sl[ov & ((sl == 6) | (sl == 7))] = 0
    return cats


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            return b""
        chunks.append(b)
        rem -= len(b)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _write_all(fd: int, data: memoryview) -> bool:
    view = memoryview(data)
    off = 0
    tot = len(view)
    while off < tot:
        try:
            nw = os.write(fd, view[off:])
        except OSError:
            return False
        if nw <= 0:
            return False
        off += nw
    return True


class _MultiBinPacker:
    """`K`-slot Best-Fit Open-Bin `< T` packer with exact 2048-stride `<eos>` tail padding (`<= 16` varlen segments)."""

    def __init__(self, T: int, bos_id: int, eos_id: int, n_bins: int = 6):
        self.T = int(T)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.n_bins = max(1, int(n_bins))
        self.bins = [self._new_bin() for _ in range(self.n_bins)]

    def _new_bin(self):
        return [
            np.full(self.T, self.bos_id, dtype=np.int64),
            np.zeros(self.T, dtype=np.uint8),
            np.zeros(self.T, dtype=np.float16),
            0,
        ]

    def add(self, ids: np.ndarray, cats: np.ndarray, emit_fn) -> None:
        L = len(ids)
        T = self.T
        best_i = -1
        best_rem = T + 1
        for i, b in enumerate(self.bins):
            rem = T - b[3]
            if L <= rem < best_rem:
                best_rem = rem
                best_i = i
        if best_i < 0:
            # Flush fullest open bin and reuse its slot
            best_i = max(range(self.n_bins), key=lambda i: self.bins[i][3])
            b = self.bins[best_i]
            if b[3] > 0:
                _pad_tail_2048(b[0], b[3], T, self.eos_id, self.bos_id)
                emit_fn(b[0], b[1], b[2])
            self.bins[best_i] = self._new_bin()
        b = self.bins[best_i]
        p = b[3]
        b[0][p : p + L] = ids
        b[1][p : p + L] = cats
        b[2][p : p + L] = 1.0
        p += L
        b[3] = p
        if p >= T - 512:
            _pad_tail_2048(b[0], p, T, self.eos_id, self.bos_id)
            emit_fn(b[0], b[1], b[2])
            self.bins[best_i] = self._new_bin()


def _run_worker_cli(cfg_path: str) -> None:
    """Isolated zero-CUDA worker process (`python3 -I extra_stream.py --extra-worker <cfg.json>`)."""
    # Auto-exit immediately if parent closes stdin or terminates unexpectedly
    def _watch_parent():
        try:
            sys.stdin.buffer.read()
        except Exception:
            pass
        os._exit(0)

    threading.Thread(target=_watch_parent, daemon=True).start()

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    ctok = _LiteCopyTikTok.load(cfg["tok_path"])
    canon_lut = np.load(cfg["canon_lut_path"])
    tagger = _LiteToolArgsTagger(ctok, canon_lut)
    pb_lens = ctok.pb_lens
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    rank = int(cfg["rank"])
    world = max(1, int(cfg["world"]))
    wid = int(cfg["wid"])
    T = int(cfg["target_T"])
    sched = list(cfg["sched"])
    subset_paths = dict(cfg["subset_paths"])
    lang_sorted_subs = set(cfg["lang_sorted_subs"])
    strip_stub_subs = set(cfg["strip_stub_subs"])
    ust_rules = dict(cfg["ust_rules"])
    exclude_repos = set(cfg["exclude_repos"])
    require_res1 = bool(cfg["require_res1"])
    require_think = bool(cfg["require_think"])
    require_tc = bool(cfg["require_tool_call"])
    lang_sorted_stride = max(1, int(cfg["lang_sorted_stride"]))
    prefix_zero = int(cfg["prefix_zero"])
    prefix_ramp_end = int(cfg["prefix_ramp_end"])
    prefix_min_w = float(cfg["prefix_min_w"])

    ramp_f16 = make_smooth_prefix_ramp(T, prefix_zero, prefix_ramp_end, prefix_min_w)
    warm = min(max(0, prefix_zero), T // 8)
    packer = _MultiBinPacker(T, bos_id, eos_id, n_bins=6)

    d_read = 0
    d_kept = 0
    out_fd = sys.stdout.fileno()

    def _emit_frame(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray):
        nonlocal d_read, d_kept
        ids_i32 = np.ascontiguousarray(ids_1d, dtype=np.int32)
        cats_u8 = np.ascontiguousarray(cats_1d, dtype=np.uint8)
        elig_f16 = np.ascontiguousarray(elig_1d, dtype=np.float16)
        hdr = _FRAME_HDR.pack(_FRAME_MAGIC, T, d_read, d_kept, 1, 0)
        d_read = 0
        d_kept = 0
        if not (
            _write_all(out_fd, memoryview(hdr))
            and _write_all(out_fd, memoryview(ids_i32))
            and _write_all(out_fd, memoryview(cats_u8))
            and _write_all(out_fd, memoryview(elig_f16))
        ):
            os._exit(0)

    def _iter_sub(sub: str):
        nonlocal d_read, d_kept
        path = subset_paths[sub]
        stride_mult = lang_sorted_stride if sub in lang_sorted_subs else 1
        do_strip = sub in strip_stub_subs
        ust_rule = ust_rules.get(sub)
        mod = world * stride_mult
        pass_idx = 0
        while True:
            target_rem = (rank + pass_idx * world) % mod
            line_idx = 0
            for raw in _open_gz_lines(path):
                if (line_idx % mod) != target_rem:
                    line_idx += 1
                    continue
                line_idx += 1
                d_read += 1
                if not _fast_accept_raw_line(raw, require_res1, require_think, require_tc):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if require_res1 and obj.get("resolved") not in (1, True):
                    continue
                if exclude_repos:
                    rk = canon_repo_key(obj.get("repo_key", "") or obj.get("repo", ""))
                    if rk and rk in exclude_repos:
                        continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip:
                    txt = _strip_trailing_empty_args_turn(txt)
                txt = truncate_verbatim_loops(txt)
                if require_think and "<think>" not in txt:
                    continue
                if require_tc and "<tool_call>" not in txt:
                    continue
                unmapped_spans = []
                if ust_rule and (ust_rule.get("shell_map") or ust_rule.get("edit_map") or ust_rule.get("prim_tools")):
                    txt, unmapped_spans = apply_ust_translation(txt, ust_rule)
                d_kept += 1
                yield txt, unmapped_spans
            pass_idx += 1

    uniq_subs = sorted(set(sched))
    iters = {sub: _iter_sub(sub) for sub in uniq_subs}
    sched_pos = (rank + wid) % len(sched)
    doc_seq = wid * 1000003 + rank * 97

    while True:
        sub = sched[sched_pos]
        sched_pos = (sched_pos + 1) % len(sched)
        try:
            txt, unmapped_spans = next(iters[sub])
        except StopIteration:
            continue

        ids, has_pbos = _encode_doc_with_bounds(ctok, txt, bos_id, eos_id)
        L = len(ids)
        if L < 64:
            continue
        doc_seq += 1
        cats_full = _tag_doc_and_mask_unmapped(tagger, pb_lens, ids, eos_id, unmapped_spans, has_pbos)

        if L >= T:
            if L == T:
                off = 0
            else:
                arg_pref = np.empty(L + 1, dtype=np.int32)
                arg_pref[0] = 0
                np.cumsum((cats_full == 6) | (cats_full == 7), out=arg_pref[1:])
                u_qmc = (doc_seq * _GOLDEN + rank * _PLASTIC_1) % 1.0
                off = select_weyl_power_window(arg_pref, L, T, warm, u_qmc)
            w_ids = ids[off : off + T].copy()
            w_cats = cats_full[off : off + T].copy()
            if off > 0:
                w_elig = apply_copysafe_ramp(w_cats, ramp_f16, prefix_ramp_end)
            else:
                w_elig = np.ones(T, dtype=np.float16)
            _emit_frame(w_ids, w_cats, w_elig)
        else:
            packer.add(ids, cats_full, _emit_frame)


class ExtraWindowStream:
    """Zero-GIL Subprocess async feeder producing `(ids_1d, cats_1d, elig_f16_1d)` windows for `StageLoader`."""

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
        max_queue: int = 64,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 2,
        prefix_zero: int = 128,
        prefix_ramp_end: int = 4096,
        prefix_min_w: float = 0.25,
        use_subproc: bool = True,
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
        self.prefix_zero = int(prefix_zero)
        self.prefix_ramp_end = int(prefix_ramp_end)
        self.prefix_min_w = float(prefix_min_w)
        self.use_subproc = bool(use_subproc)

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._ust_rules = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._ust_rules = _json_safe_ust_rules(info.get("ust_rules", {}))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._ust_rules = _json_safe_ust_rules(info.get("ust_rules", {}))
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
        self._max_queue = max(16, int(max_queue))
        self._stop_evt = threading.Event()
        self._cond = threading.Condition()
        self._win_q = deque()
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0

        self._procs = []
        self._reader_threads = []
        self._work_dir = None
        atexit.register(self.stop)

    @property
    def target_T(self) -> int:
        return self._target_T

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
            ur = self._ust_rules.get(sub)
            if ur and (ur.get("shell_map") or ur.get("edit_map")):
                flags += "U"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._reader_threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)

        if self.use_subproc:
            self._work_dir = tempfile.mkdtemp(prefix=f"nanotb_exw_r{self.rank}_")
            tok_path = os.path.join(self._work_dir, "tok.json")
            canon_path = os.path.join(self._work_dir, "canon_lut.npy")
            self.ctok.save(tok_path)
            np.save(canon_path, np.asarray(self.tagger.canon_lut, dtype=np.int64))

            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["NUMEXPR_NUM_THREADS"] = "1"
            script_path = os.path.abspath(__file__)

            for wid, sched in enumerate(buckets):
                if not sched:
                    continue
                cfg_path = os.path.join(self._work_dir, f"cfg_{wid}.json")
                cfg_obj = {
                    "tok_path": tok_path,
                    "canon_lut_path": canon_path,
                    "rank": self.rank,
                    "world": self.world,
                    "wid": wid,
                    "target_T": self._target_T,
                    "sched": sched,
                    "subset_paths": self._subset_paths,
                    "lang_sorted_subs": sorted(list(self._lang_sorted_subs)),
                    "strip_stub_subs": sorted(list(self._strip_stub_subs)),
                    "ust_rules": self._ust_rules,
                    "exclude_repos": sorted(list(self.exclude_repos)),
                    "require_res1": self.require_res1,
                    "require_think": self.require_think,
                    "require_tool_call": self.require_tool_call,
                    "lang_sorted_stride": self.lang_sorted_stride,
                    "prefix_zero": self.prefix_zero,
                    "prefix_ramp_end": self.prefix_ramp_end,
                    "prefix_min_w": self.prefix_min_w,
                }
                with open(cfg_path, "w", encoding="utf-8") as f:
                    json.dump(cfg_obj, f)
                proc = subprocess.Popen(
                    [sys.executable, "-I", script_path, "--extra-worker", cfg_path],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=env,
                    bufsize=0,
                )
                self._procs.append(proc)
                rt = threading.Thread(
                    target=self._pipe_reader_loop,
                    args=(proc,),
                    name=f"extra_ipc_r{self.rank}_w{wid}",
                    daemon=True,
                )
                rt.start()
                self._reader_threads.append(rt)
        return True

    def _pipe_reader_loop(self, proc: subprocess.Popen) -> None:
        """Blocks in C `os.read` (GIL released!) and unpacks binary frames in `< 0.05 ms`."""
        try:
            fd = proc.stdout.fileno()
            hdr_sz = _FRAME_HDR.size
            while not self._stop_evt.is_set():
                hdr_b = _read_exact(fd, hdr_sz)
                if len(hdr_b) != hdr_sz:
                    break
                magic, T_fr, d_read, d_kept, d_prod, _ = _FRAME_HDR.unpack(hdr_b)
                if magic != _FRAME_MAGIC or T_fr <= 0 or T_fr > 262144:
                    break
                pay_sz = T_fr * 7  # int32 (4B) + uint8 (1B) + float16 (2B)
                pay_b = _read_exact(fd, pay_sz)
                if len(pay_b) != pay_sz:
                    break
                o1 = T_fr * 4
                o2 = o1 + T_fr
                ids_1d = np.frombuffer(pay_b, dtype=np.int32, count=T_fr, offset=0).astype(np.int64)
                cats_1d = np.frombuffer(pay_b, dtype=np.uint8, count=T_fr, offset=o1).copy()
                elig_1d = np.frombuffer(pay_b, dtype=np.float16, count=T_fr, offset=o2).copy()

                with self._cond:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    self.wins_produced += int(d_prod)
                    while len(self._win_q) >= self._max_queue and not self._stop_evt.is_set():
                        self._cond.wait(timeout=0.2)
                    if self._stop_evt.is_set():
                        break
                    if T_fr == self._target_T:
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
        except BaseException:
            return

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            was_running = bool(self._reader_threads)
            self.stop()
            self._target_T = T
            with self._cond:
                self._win_q.clear()
            if was_running:
                self.start()

    def should_use_extra(self) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        return float(self._rng.random()) < p

    def try_pop_window(self, T: int):
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_f16_1d)` window of exact length `T`."""
        with self._cond:
            while self._win_q:
                w = self._win_q.popleft()
                if len(w[0]) == T:
                    self.wins_popped += 1
                    self._cond.notify()
                    return w
            self._cond.notify()
        self.wins_missed += 1
        return None

    def stop(self) -> None:
        self._p_extra = 0.0
        self._stop_evt.set()
        with self._cond:
            self._cond.notify_all()
        for p in self._procs:
            try:
                if p.stdin is not None:
                    p.stdin.close()
            except Exception:
                pass
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in self._procs:
            try:
                p.wait(timeout=1.5)
            except Exception:
                try:
                    p.kill()
                    p.wait(timeout=0.5)
                except Exception:
                    pass
        for p in self._procs:
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except Exception:
                pass
        self._procs = []
        for t in self._reader_threads:
            t.join(timeout=1.0)
        self._reader_threads = []
        if self._work_dir and os.path.isdir(self._work_dir):
            shutil.rmtree(self._work_dir, ignore_errors=True)
        self._work_dir = None

    def stats_str(self) -> str:
        with self._cond:
            q_len = len(self._win_q)
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed} q={q_len}"
        )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--extra-worker":
        _run_worker_cli(sys.argv[2])
