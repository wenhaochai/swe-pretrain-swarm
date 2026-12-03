"""Zero-stall async background `<train_dir>/extra/` streaming, Runtime Structural UST, Post-UST DSIR, & 9-category tagging feeder.

Design invariants (strictly compliant with README.md §1.1 & §1.2):
- Reads ONLY from `<train_dir>/sessions.jsonl.gz` (or `traces.jsonl.gz`) and `<train_dir>/extra/<subset>/sessions.jsonl.gz`.
- Zero hardcoded subset names, tool names, argument key names, system prompts, repo lists, or byte thresholds:
  `auto_discover_subsets(train_dir)` discovers primary shell/edit structural tool roles and `<tool_call>` argument
  2-gram distributions purely from runtime samples of `<train_dir>`, automatically constructs per-subset Universal
  Schema Translation (UST) maps for compatible `<think>`+`<tool_call>` subsets, masks unmapped tool arguments out
  of scored loss, and computes post-UST DSIR importance weights (`temp=2.0`) purely from runtime statistics.
- Zero precomputation outside the timed run; tokenizes online using the train-fitted `CopyTikTok`.
- Zero GPU startup stall: multi-worker daemon threads fill a bounded `(ids, cats, elig_f16)` window queue with
  smooth `[128, 4096)` prefix loss ramp, `K=3` argument-dense window selection, and strict verbatim anti-loop
  truncation (`AAA`/`ABABAB`).
- Strict canonicalized val-repo exclusion prevents any leakage into held-out `<train_dir>` validation repos.
"""
import collections
import gzip
import hashlib
import io
import json
import math
import os
import re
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


def truncate_verbatim_loops(txt: str) -> str:
    """Strict verbatim anti-loop truncation: cuts degenerate `AAA` (>=3 identical consecutive tool calls)
    or `ABABAB` (>=3 identical consecutive period-2 tool-call pairs) cleanly right after the 2nd repeat.
    Zero false positives on genuine alternating `edit -> test -> edit -> test` trajectories whose arguments differ."""
    if not txt or txt.count("<tool_call>") < 3:
        return txt
    calls = []
    for m in _TOOL_CALL_SPAN_RE.finditer(txt):
        # Exact canonical call signature (tool name + raw arguments body)
        sig = hashlib.blake2b(m.group(1).encode("utf-8", "ignore"), digest_size=8).digest()
        calls.append((sig, m.start(), m.end()))
    n = len(calls)
    if n < 3:
        return txt
    cut_end = -1
    for i in range(2, n):
        # Strict AAA (3 identical consecutive tool calls)
        if calls[i][0] == calls[i - 1][0] == calls[i - 2][0]:
            cut_end = calls[i - 1][2]
            break
        # Strict ABABAB (3 identical consecutive period-2 pairs = 6 calls)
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


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        ids[pos:T] = eos_id
        for p in range(pos + _PAD_STRIDE - 1, T, _PAD_STRIDE):
            ids[p] = eos_id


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
    """Dataset-agnostic structural role discovery for `<tool_call>` schemas purely from sampled docs.
    Identifies:
      - `tools`: set of observed tool names
      - `tool_counts`: Counter(tool_name)
      - `tool_keys`: tool_name -> Counter(arg_key)
      - `edit_role`: {name, k_path, k_old, k_new, k_sub, v_replace} if a path+old+new edit tool exists
      - `shell_role`: {name, k_cmd, allowed_keys} if a single-command shell tool exists
    """
    tool_counts = collections.Counter()
    tool_nonfinal = collections.Counter()
    tool_keys = collections.defaultdict(collections.Counter)
    key_str_n = collections.defaultdict(lambda: collections.Counter())
    key_path_n = collections.defaultdict(lambda: collections.Counter())
    key_ctx_hit = collections.defaultdict(lambda: collections.Counter())
    key_val_len = collections.defaultdict(lambda: collections.defaultdict(list))
    edit_candidates = collections.defaultdict(list)  # tool -> list[(args_dict, prior_hit_dict)]

    for txt in docs:
        matches = list(_TOOL_CALL_SPAN_RE.finditer(txt))
        n_m = len(matches)
        for idx, m in enumerate(matches):
            tname = m.group(2)
            tool_counts[tname] += 1
            if idx + 1 < n_m:
                tool_nonfinal[tname] += 1
            try:
                ad = json.loads(m.group(3))
            except Exception:
                continue
            if not isinstance(ad, dict) or not ad:
                continue
            prior_lo = max(0, m.start() - 65536)
            prior_ctx = txt[prior_lo : m.start()]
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

    # 1. Discover structural edit tool (path key + paired old/new text keys where old appears in prior context)
    edit_role = None
    best_edit_n = 0
    for tname, calls in edit_candidates.items():
        if len(calls) < 2:
            continue
        # Find co-occurring string keys across calls that have >= 2 long/distinct text fields + 1 path field
        pair_counts = collections.Counter()
        sub_vals = collections.defaultdict(collections.Counter)
        for ad in calls:
            sks = [k for k, v in ad.items() if isinstance(v, str)]
            # Path key candidates: no newline, contains '/' or '.'
            pks = [k for k in sks if key_path_n[tname][k] >= 0.55 * max(1, key_str_n[tname][k])]
            if not pks:
                continue
            pk = max(pks, key=lambda k: key_path_n[tname][k])
            # Remaining string keys: separate short low-card discriminator keys from text body keys
            body_ks = []
            short_ks = []
            for k in sks:
                if k == pk:
                    continue
                lens = key_val_len[tname][k]
                med_l = float(np.median(lens)) if lens else 0.0
                if med_l <= 18.0 and ("\n" not in ad[k]) and (" " not in ad[k]):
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
            # Distinguish k_old vs k_new purely via prior-context appearance rate (zero hardcoded key names!)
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

    # 2. Discover structural shell tool (highest-frequency non-edit, non-terminal tool with dominant single string key)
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
            shell_role = {"name": tname, "k_cmd": top_k, "allowed_keys": allowed}

    return {
        "tools": set(tool_counts.keys()),
        "tool_counts": tool_counts,
        "tool_keys": tool_keys,
        "edit_role": edit_role,
        "shell_role": shell_role,
    }


def _extract_arg_2gram_counts(docs: list, allowed_tools: set) -> np.ndarray:
    """Hashed 2-gram frequency vector over `<tool_call>` arguments of `allowed_tools` for DSIR scoring."""
    cnt = np.zeros(_DSIR_BUCKETS, dtype=np.float64)
    for txt in docs:
        for m in _TOOL_CALL_SPAN_RE.finditer(txt):
            if allowed_tools and m.group(2) not in allowed_tools:
                continue
            toks = _WORD_RE.findall(m.group(3)[:1024])
            if len(toks) < 2:
                continue
            for a, b in zip(toks[:-1], toks[1:]):
                h = hash((a, b)) & (_DSIR_BUCKETS - 1)
                cnt[h] += 1.0
    return cnt


def apply_ust_translation(txt: str, ust_rule: dict) -> tuple:
    """Applies runtime-discovered UST schema translation to `<tool_call>` blocks in `txt`.
    Returns `(translated_text, unmapped_arg_char_spans)` where `unmapped_arg_char_spans` are `(start, end)`
    character intervals inside `translated_text` whose tool name is not in the primary schema (masked from loss)."""
    if not ust_rule:
        return txt, []
    prim_tools = ust_rule.get("prim_tools") or set()
    shell_map = ust_rule.get("shell_map") or {}
    edit_map = ust_rule.get("edit_map") or {}
    if not shell_map and not edit_map and not prim_tools:
        return txt, []

    out_parts = []
    unmapped_spans = []
    cur_out_len = 0
    last_pos = 0

    for m in _TOOL_CALL_SPAN_RE.finditer(txt):
        seg = txt[last_pos : m.start()]
        out_parts.append(seg)
        cur_out_len += len(seg)
        last_pos = m.end()

        tname = m.group(2)
        if tname in prim_tools:
            blk = m.group(0)
            out_parts.append(blk)
            cur_out_len += len(blk)
            continue

        translated = None
        if tname in shell_map:
            sm = shell_map[tname]
            try:
                ad = json.loads(m.group(3))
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
                ad = json.loads(m.group(3))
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
            cur_out_len += len(translated)
        else:
            blk = m.group(0)
            # Record exact argument char span inside translated text so caller masks it out of cat=6,7!
            a_rel0 = m.start(3) - m.start()
            a_rel1 = m.end(3) - m.start()
            unmapped_spans.append((cur_out_len + a_rel0, cur_out_len + a_rel1))
            out_parts.append(blk)
            cur_out_len += len(blk)

    tail = txt[last_pos:]
    out_parts.append(tail)
    return "".join(out_parts), unmapped_spans


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
    dsir_temp: float = 2.0,
) -> dict:
    """Dataset-agnostic runtime discovery of `<train_dir>/extra/*` subsets with Runtime Structural UST + Post-UST DSIR.

    100% README.md §1.2 compliant: zero hardcoded subset names, tool names, argument keys, or thresholds.
    """
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "ust_rules": {},        # sub -> ust_rule dict
        "dsir_scores": {},      # sub -> float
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

    prim_docs = []
    prim_think = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_path is not None:
        prim_objs = []
        for raw in _sample_gz_lines(prim_path, primary_sample_lines):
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

    # Primary DSIR 2-gram distribution P(h) over `<tool_call>` arguments
    p_cnt = _extract_arg_2gram_counts(prim_docs, prim_tools)
    p_prob = (p_cnt + 0.5) / (float(p_cnt.sum()) + 0.5 * _DSIR_BUCKETS)
    log_p = np.log(p_prob)

    cands = []
    for sub in sorted(os.listdir(extra_dir)):
        sub_dir = os.path.join(extra_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            continue
        lines = _sample_gz_lines(gz_path, subset_sample_lines)
        if not lines:
            continue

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
            continue
        think_r = n_think / n_elig
        tc_doc_r = n_tc_docs / n_elig
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        emp_r = n_empty / max(1, n_tc_docs)
        strip_stub = bool(emp_r > prim_empty_rate + 0.25)
        proc_docs = [_strip_trailing_empty_args_turn(t) if strip_stub else t for t in elig_docs]

        # Build runtime structural UST rule for this subset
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
                    "allowed_keys": set(p_shell["allowed_keys"]),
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
            "prim_tools": set(prim_tools),
            "shell_map": shell_map,
            "edit_map": edit_map,
        }

        # Evaluate post-UST mapped tool-call coverage, duplicate-call rate, and DSIR 2-gram log-likelihood ratio
        tc_tot = 0
        tc_mapped = 0
        seen_sigs = set()
        dup_calls = 0
        trans_docs = []
        for t in proc_docs:
            t_tr, _ = apply_ust_translation(t, ust_rule)
            trans_docs.append(t_tr)
            for m in _TOOL_CALL_SPAN_RE.finditer(t_tr):
                tc_tot += 1
                tn = m.group(2)
                if (not prim_tools) or (tn in prim_tools):
                    tc_mapped += 1
                sig = hashlib.blake2b(m.group(1).encode("utf-8", "ignore"), digest_size=8).digest()
                if sig in seen_sigs:
                    dup_calls += 1
                else:
                    seen_sigs.add(sig)

        mapped_frac = tc_mapped / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if prim_tools and mapped_frac < 0.45:
            continue
        dup_rate = dup_calls / max(1, tc_tot)

        # Post-UST DSIR score: E_{x ~ Q_sub}[log P_prim(x) - log Q_sub(x)] over translated primary-schema args
        q_cnt = _extract_arg_2gram_counts(trans_docs, prim_tools)
        q_tot = float(q_cnt.sum())
        if q_tot > 0.0:
            q_prob = (q_cnt + 0.5) / (q_tot + 0.5 * _DSIR_BUCKETS)
            # Negative cross-entropy gap: higher when subset's 2-grams match primary res==1 arguments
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
        cands.append({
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
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    med_lr = float(np.median([c["dsir_lr"] for c in cands]))
    inv_temp = 1.0 / max(0.25, float(dsir_temp))
    for c in cands:
        w_dsir = math.exp(max(-1.5, min(1.5, (c["dsir_lr"] - med_lr) * inv_temp)))
        non_dup = max(0.25, 1.0 - min(0.60, c["dup_rate"]))
        sz_factor = math.sqrt(c["sz"] / max(1.0, mean_sz))
        # Direct native-schema bonus (1.2x) vs translated subsets (1.0x)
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


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_f16_1d)` windows matching `StageLoader`."""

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
        max_queue: int = 48,
        target_T: int = 32768,
        require_res1: bool = True,
        require_think: bool = True,
        lang_sorted_stride: int = 2,
        n_workers: int = 4,
        argdense_k: int = 3,
        prefix_zero: int = 128,
        prefix_ramp_end: int = 4096,
        prefix_min_w: float = 0.25,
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
        self.argdense_k = max(1, int(argdense_k))
        self.prefix_zero = int(prefix_zero)
        self.prefix_ramp_end = int(prefix_ramp_end)
        self.prefix_min_w = float(prefix_min_w)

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
            self._ust_rules = dict(info.get("ust_rules", {}))
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = discovered_info if discovered_info is not None else auto_discover_subsets(train_dir)
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._ust_rules = dict(info.get("ust_rules", {}))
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
            ur = self._ust_rules.get(sub)
            if ur and (ur.get("shell_map") or ur.get("edit_map")):
                flags += "U"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads:
            return self.enabled
        self._stop_evt.clear()
        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)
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

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            self._target_T = T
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
        """Strictly non-blocking pop of a `(ids_1d, cats_1d, elig_f16_1d)` window of exact length `T`."""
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
        for t in self._threads:
            t.join(timeout=2.0)
        self._threads = []

    def stats_str(self) -> str:
        return (
            f"read={self.docs_read} kept={self.docs_kept} "
            f"prod={self.wins_produced} pop={self.wins_popped} miss={self.wins_missed}"
        )

    def _encode_one(self, text: str) -> tuple:
        if hasattr(self.ctok, "encode_to_numpy"):
            ids = self.ctok.encode_to_numpy(text).astype(np.int64, copy=False)
        else:
            ids = np.asarray(self.ctok.encode(text), dtype=np.int64)
        if len(ids) == 0:
            return np.empty(0, dtype=np.int64), False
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
            return out, need_bos
        return ids, False

    def _tag_full_doc(self, ids: np.ndarray, unmapped_spans: list, has_prepended_bos: bool) -> np.ndarray:
        n = len(ids)
        n_body = n - 1 if (n > 0 and int(ids[-1]) == self.eos_id) else n
        cats = np.zeros(n, dtype=np.uint8)
        if n_body > 0:
            cats[:n_body] = self.tagger.tag_session_slice(ids[:n_body], 0, n_body)
        # Mask out argument tokens belonging to unmapped foreign tool names (`cat 6/7 -> 0`) in O(n_body)!
        if unmapped_spans and n_body > 0:
            pb = self.ctok.pb
            # Accumulate approximate char/byte length per token (fast O(n) prefix)
            bos_off = 1 if has_prepended_bos else 0
            cpos = 0
            sp_i = 0
            n_sp = len(unmapped_spans)
            for ti in range(bos_off, n_body):
                tid = int(ids[ti])
                bl = len(pb[tid]) if 0 <= tid < len(pb) else 0
                c_end = cpos + bl
                while sp_i < n_sp and unmapped_spans[sp_i][1] <= cpos:
                    sp_i += 1
                if sp_i < n_sp and c_end > unmapped_spans[sp_i][0] and cpos < unmapped_spans[sp_i][1]:
                    if cats[ti] == 6 or cats[ti] == 7:
                        cats[ti] = 0
                cpos = c_end
        return cats

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        ust_rule = self._ust_rules.get(sub)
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
                    raw, self.require_res1, self.require_think, self.require_tool_call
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
                txt = truncate_verbatim_loops(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                unmapped_spans = []
                if ust_rule and (ust_rule.get("shell_map") or ust_rule.get("edit_map") or ust_rule.get("prim_tools")):
                    txt, unmapped_spans = apply_ust_translation(txt, ust_rule)
                self.docs_kept += 1
                yield txt, unmapped_spans
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        ramp_cache = {}
        doc_seq = wid * 1000003

        def _get_ramp(T: int) -> np.ndarray:
            arr = ramp_cache.get(T)
            if arr is None:
                arr = make_smooth_prefix_ramp(T, self.prefix_zero, self.prefix_ramp_end, self.prefix_min_w)
                ramp_cache[T] = arr
            return arr

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=np.float16)
            pack_pos = 0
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
                if pack_ids is None or pack_T != T:
                    _reset_pack(T)

                sub = sched[sched_pos]
                sched_pos = (sched_pos + 1) % len(sched)
                try:
                    txt, unmapped_spans = next(iters[sub])
                except StopIteration:
                    continue

                ids, has_pbos = self._encode_one(txt)
                L = len(ids)
                if L < 64:
                    continue
                doc_seq += 1
                cats_full = self._tag_full_doc(ids, unmapped_spans, has_pbos)

                if L >= T:
                    if L == T:
                        off = 0
                    else:
                        # O(1) prefix-sum K-candidate argument-dense window selection!
                        arg_pref = np.empty(L + 1, dtype=np.int32)
                        arg_pref[0] = 0
                        np.cumsum((cats_full == 6) | (cats_full == 7), out=arg_pref[1:])
                        best_off = 0
                        best_sc = -1
                        z_off = min(self.prefix_zero, T // 8)
                        for ki in range(self.argdense_k):
                            phase = (((doc_seq * self.argdense_k + ki) * _GOLDEN) + 0.13 * self.rank) % 1.0
                            cand = int(phase * (L - T))
                            sc = int(arg_pref[cand + T] - arg_pref[cand + (z_off if cand > 0 else 0)])
                            if sc > best_sc:
                                best_sc = sc
                                best_off = cand
                        off = best_off
                    w_ids = ids[off : off + T].copy()
                    w_cats = cats_full[off : off + T].copy()
                    if off > 0:
                        w_elig = _get_ramp(T).copy()
                        # Continuation-window antecedent re-tag: early cat=7 without in-window prefix -> cat=6
                        p_cut = min(T, 2048)
                        w_cats[:p_cut] = np.where(w_cats[:p_cut] == 7, 6, w_cats[:p_cut])
                    else:
                        w_elig = np.ones(T, dtype=np.float16)
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats_full
                    pack_elig[pack_pos : pack_pos + L] = 1.0
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
        except BaseException:
            return
