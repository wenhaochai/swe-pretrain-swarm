"""Zero-stall per-rank streaming + Post-UST Hygiene, ThinkWrap/SearchGlob Rescue, Anti-Loop & DSIR for `/data/train/extra/`.

Design invariants:
- Strict `README.md §1.2` compliance: ZERO hardcoded subset, tool, argument-field, path-prefix,
  response-wrapper, repository, or language names. Every target role (`EXEC`/`EDIT`/`VIEW`/`CREATE`/
  `SEARCH_GREP`/`SEARCH_GLOB`/`THINK_TURN`/`DROP_STUB_TURN`), key mapping, enum discriminator,
  workspace root/slug pattern, response unwrapping rule, and DSIR subset weight is inferred purely
  from structural/statistical properties of `/data/train` at runtime.
- Per-rank independent streaming + `CopyTikTok` + `ToolArgsTokenTagger` daemon threads
  (zero cross-rank IPC/collectives, zero `fork()`-after-CUDA hazards, zero `/tmp` disk bloat).
- Turn-level Post-UST Hygiene:
  1. Full-turn `DROP_STUB_TURN` & `THINK_TURN` surgery (eliminates mid-trajectory orphan `<tool_response>`
     turns while preserving reasoning inside `<think>...</think>`).
  2. Bare pre-`<tool_call>` reasoning wrap into `<think>...</think>` when primary split uses `<think>`,
     with post-transduction `<think>` gating (rescues reasoning-rich subsets while still rejecting
     silent `<tool_call>`-only subsets).
  3. Structural `SEARCH_GREP` / `SEARCH_GLOB` lowering to `prim["exec"]`.
  4. Verbatim `<tool_call>` loop truncation (`antiloop_k = 3`).
  5. Post-UST `<tool_args>` hashed byte-4gram DSIR subset weights via smooth weighted round-robin.
  6. Cross-split normalized first-user-prompt CRC32 firewall (`0.0` keep on holdout, downweight duplicates).
"""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
import math
import os
import queue
import re
import shlex
import shutil
import subprocess
import threading
import zlib

import numpy as np

try:
    import pyarrow as _pa
except Exception:
    _pa = None

import data_utils as DU


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SH_STR = "<|start_header_id|>"
_EH_STR = "<|end_header_id|>"
_USR_MARK = "<|start_header_id|>user<|end_header_id|>"
_ASST_MARK = "<|start_header_id|>assistant<|end_header_id|>"
_SYS_MARK = "<|start_header_id|>system<|end_header_id|>"
_EOT_STR = "<|eot_id|>"
_RE_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')
_RE_VER_SUFFIX_B = re.compile(rb'__\d+(?:\.\d+)*$')
_RE_VER_SUFFIX_S = re.compile(r'(__\d+(?:\.\d+)*)$')
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_FULL_RE = re.compile(r'(<tool_call>\s*)(\{.*?\})(\s*</tool_call>)', re.DOTALL)
_TR_FULL_RE = re.compile(r'(<tool_response>)(.*?)(</tool_response>)', re.DOTALL)
_THINK_FULL_RE = re.compile(r'<think>(.*?)</think>', re.DOTALL)
_TURN_SEQ_RE = re.compile(
    r'<\|start_header_id\|>([^<]+)<\|end_header_id\|>(.*?)(<\|eot_id\|>|\Z)',
    re.DOTALL,
)
_TR_PREFIX_RE = re.compile(r'^([A-Z][A-Z0-9_ ]{1,24}:\n)')
_PATH_PREFIX_RE = re.compile(r'(/[A-Za-z0-9_.-]+/)(?:[A-Za-z0-9_.-]+)')
_COLON_LINE_RE = re.compile(r'^\S+:\d+:')
_ANY_EMPTY_ARGS_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_EMPTY_TAIL_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)

_DSIR_BUCKETS = 4096


def _canon_repo_bytes(b: bytes) -> bytes:
    """Canonicalize repo identifiers across slash, double-underscore, and version-suffixed forms."""
    s = _RE_VER_SUFFIX_B.sub(b"", b.strip().lower())
    return s.replace(b"/", b"_").replace(b"__", b"_")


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


def _to_int_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    return frozenset(int(x) for x in items if int(x) != 0)


def hash_first_user_prompt(text: str) -> int:
    """Normalized CRC32 of the first user turn (`0` if absent/short) for cross-split dedup & holdout firewall."""
    if not isinstance(text, str):
        return 0
    u0 = text.find(_USR_MARK)
    if u0 < 0:
        return 0
    s0 = u0 + len(_USR_MARK)
    u1 = text.find(_EOT_STR, s0)
    span = text[s0 : (u1 if u1 > s0 else s0 + 2048)]
    norm = " ".join(span[:2048].lower().split())[:512]
    if len(norm) < 24:
        return 0
    h = zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF
    return h if h != 0 else 1


def extract_user_prompt_hashes_from_tokens(toks, offs: np.ndarray, tagger, indices) -> frozenset:
    """Fast extraction of `hash_first_user_prompt` on tokenized primary split slices (`< 0.15s` for 50k docs)."""
    if tagger is None or not getattr(tagger, "enabled", False) or len(offs) == 0:
        return frozenset()
    pb = tagger.pb
    sh_id = tagger.sh_id
    eh_id = tagger.eh_id
    eot_id = tagger.eot_id
    user_ids = tagger.user_ids
    ul = len(user_ids)
    if ul == 0:
        return frozenset()
    out = set()
    for idx in indices:
        i = int(idx)
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        head = np.asarray(toks[slo : min(shi, slo + 3072)])
        sh_pos = np.flatnonzero(head == sh_id)
        for p in sh_pos:
            p_i = int(p)
            if tagger._match_role(head, p_i, user_ids, eh_id):
                c0 = p_i + 2 + ul
                rem = head[c0 : min(len(head), c0 + 1024)]
                eots = np.flatnonzero(rem == eot_id)
                u_toks = rem[: int(eots[0])] if len(eots) > 0 else rem
                if len(u_toks) >= 4:
                    raw_s = b"".join(pb[int(t)] for t in u_toks).decode("utf-8", errors="ignore")
                    norm = " ".join(raw_s[:2048].lower().split())[:512]
                    if len(norm) >= 24:
                        h = zlib.crc32(norm.encode("utf-8", errors="ignore")) & 0xFFFFFFFF
                        out.add(h if h != 0 else 1)
                break
    return frozenset(out)


def _parse_res_bytes(tok: bytes) -> int:
    if tok in (b"1", b"true"):
        return 1
    if tok in (b"0", b"false"):
        return 0
    return -1


def _extract_sys_prefix(ctok) -> str:
    """Derive exact primary system prompt prefix at runtime from fitted `CopyTikTok`."""
    sb = getattr(ctok, "system_bodies", None)
    if isinstance(sb, dict) and sb:
        body = next(iter(sb.keys()))
        if isinstance(body, str) and body:
            return _BOS_STR + _SYS_MARK + body + _EOT_STR
    return ""


def _strip_empty_tail_finish(text: str) -> str:
    """Strip only a trailing empty-args <tool_call> stub with no subsequent <tool_call>."""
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


def _is_list_of_dicts(v) -> bool:
    return isinstance(v, list) and len(v) >= 1 and all(isinstance(x, dict) for x in v[:4])


def _code_sym_density(s: str) -> float:
    if not s:
        return 0.0
    sym = sum(1 for ch in s if ch in "/|&><=$;'\"`\\-_()[]{}*?:.")
    return sym / float(len(s))


def _extract_calls_with_context(texts: list) -> list:
    """Return list of `(doc_idx, call_idx, is_last, name, args_dict, prior_tail, tr_body)`."""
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
            nxt_tc = matches[ci + 1].start() if (ci + 1) < n_m else len(t)
            mtr = _TR_FULL_RE.search(t, m.end(), min(nxt_tc, m.end() + 16384))
            tr_body = mtr.group(2) if mtr is not None else ""
            recs.append((di, ci, ci == n_m - 1, nm, args, t[lo : m.start()], tr_body))
    return recs


def _profile_tool_signatures(recs: list) -> dict:
    """Group calls by tool name and compute purely structural/value-based statistics per key + response."""
    by_tool = {}
    for item in recs:
        if len(item) == 7:
            _, _, is_last, nm, args, prior, tr_body = item
        else:
            _, _, is_last, nm, args, prior = item
            tr_body = ""
        by_tool.setdefault(nm, []).append((is_last, args, prior, tr_body))

    stats = {}
    for nm, calls in by_tool.items():
        n = len(calls)
        last_rate = sum(1 for il, _, _, _ in calls if il) / float(n)
        sig_cnt = Counter(tuple(sorted(a.keys())) for _, a, _, _ in calls)
        order_cnt = {}
        for _, a, _, _ in calls:
            sk = tuple(sorted(a.keys()))
            order_cnt.setdefault(sk, Counter())[tuple(a.keys())] += 1

        tr_strs = [tr.strip() for _, _, _, tr in calls if isinstance(tr, str) and tr.strip()]
        tr_n = len(tr_strs)
        tr_uniq = len(set(tr_strs))
        tr_mean_len = (sum(len(s) for s in tr_strs) / float(tr_n)) if tr_n else 0.0
        colon_lns = 0
        path_lns = 0
        tot_lns = 0
        for tr_s in tr_strs[:32]:
            for ln in tr_s.splitlines()[:40]:
                ls = ln.strip()
                if not ls:
                    continue
                tot_lns += 1
                if _COLON_LINE_RE.match(ls):
                    colon_lns += 1
                if (ls.startswith("/") or "/" in ls) and " " not in ls and len(ls) <= 320:
                    path_lns += 1
        tr_colon_line_r = colon_lns / float(max(1, tot_lns))
        tr_path_line_r = path_lns / float(max(1, tot_lns))

        key_stats = {}
        all_keys = set(k for _, a, _, _ in calls for k in a.keys())
        for k in all_keys:
            vals = [a[k] for _, a, _, _ in calls if k in a]
            nv = len(vals)
            str_vals = [v for v in vals if isinstance(v, str)]
            int_vals = [v for v in vals if isinstance(v, int) and not isinstance(v, bool)]
            bool_vals = [v for v in vals if isinstance(v, bool)]
            rng_vals = [v for v in vals if _is_range_val(v)]
            ld_vals = [v for v in vals if _is_list_of_dicts(v)]
            path_r = sum(1 for v in str_vals if _is_path_str(v)) / float(max(1, nv))
            nl_r = sum(1 for v in str_vals if "\n" in v) / float(max(1, nv))
            sp_r = sum(1 for v in str_vals if " " in v) / float(max(1, nv))
            glob_star_r = sum(1 for v in str_vals if "*" in v) / float(max(1, nv))
            mean_len = (sum(len(v) for v in str_vals) / float(len(str_vals))) if str_vals else 0.0
            sym_d = (sum(_code_sym_density(v) for v in str_vals) / float(len(str_vals))) if str_vals else 0.0
            uniq_str = set(str_vals)
            prior_hits = 0
            prior_tot = 0
            for _, a, prior, _ in calls:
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
                "list_dict_r": len(ld_vals) / float(nv),
                "path_r": path_r,
                "nl_r": nl_r,
                "sp_r": sp_r,
                "glob_star_r": glob_star_r,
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
            "tr_n": tr_n,
            "tr_uniq": tr_uniq,
            "tr_mean_len": tr_mean_len,
            "tr_colon_line_r": tr_colon_line_r,
            "tr_path_line_r": tr_path_line_r,
        }
    return stats


def _identify_edit_subroles(ks: dict, candidate_keys: list):
    """From calls with a path key + 2 non-path text keys, identify `(path_k, old_k, new_k)` structurally."""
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
    """Learn complete target tool, root-dir, and response schema purely from primary split sample."""
    recs = _extract_calls_with_context(prim_texts)
    tstats = _profile_tool_signatures(recs)
    tot_prim_calls = sum(st["count"] for st in tstats.values())
    min_prim_cnt = max(2, int(0.005 * tot_prim_calls)) if tot_prim_calls >= 20 else 1

    schema = {
        "prim_tools": sorted(nm for nm, st in tstats.items() if st["count"] >= min_prim_cnt),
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
    for _, _, _, _, args, _, _ in recs:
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
        for _, a, prior, tr_b in st["calls"]:
            dv = a.get(disc_k) if disc_k else None
            sk = tuple(sorted(a.keys()))
            groups.setdefault((dv, sk), []).append((False, a, prior, tr_b))

        for (dv, sk), gcalls in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            gstats = _profile_tool_signatures([(0, 0, False, nm, a, pr, tb) for _, a, pr, tb in gcalls])[nm]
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
    """Learn purely structural mapping from a subset's tools/paths/responses to `prim`."""
    recs = _extract_calls_with_context(sub_texts)
    if not recs:
        return {
            "coverage": 0.0,
            "native_rate": 0.0,
            "eff_native_rate": 0.0,
            "tool_map": {},
            "ws_src_top": "",
            "unwrap_json_tr": False,
            "strip_tr_prefix": "",
        }
    tstats = _profile_tool_signatures(recs)
    tot_calls = sum(s["count"] for s in tstats.values())
    prim_set = set(prim.get("prim_tools") or ())
    has_native_exec = bool(prim.get("exec")) and (prim["exec"]["tool"] in tstats)

    # 1. Detect foreign workspace root prefix by doc-frequency, excluding primary system prefixes
    prim_excl = set(prim.get("prim_sys_tops") or ())
    ws_dst_top = prim.get("ws_top", "")
    if ws_dst_top:
        prim_excl.add(ws_dst_top)
    doc_tops = Counter()
    tok_tops = Counter()
    seen_by_doc = {}
    n_docs_with_prim_ws = 0
    for di, _, _, _, args, _, _ in recs:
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
    folded_pseudo_calls = 0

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

        # Reasoning pseudo-tool -> fold into `<think>...</think>` (1 multi-word prose string arg + constant short ack)
        if not path_ks and len(all_ks) == 1:
            tk = all_ks[0]
            if (
                ks[tk]["freq"] >= 0.95
                and ks[tk]["str_r"] >= 0.95
                and ks[tk]["path_r"] < 0.10
                and ks[tk]["sp_r"] >= 0.65
                and ks[tk]["mean_len"] >= 40
                and (has_native_exec or (st["tr_n"] >= 2 and st["tr_uniq"] <= 2 and st["tr_mean_len"] <= 64))
                and st["tr_uniq"] <= 2
                and st["tr_mean_len"] <= 80
            ):
                tool_map[nm] = {"role": "THINK_TURN", "text_k": tk}
                mapped_calls += st["count"]
                folded_pseudo_calls += st["count"]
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

        # Structural SEARCH_GLOB / SEARCH_GREP lowering to `prim["exec"]`
        if prim.get("exec") is not None and len(path_ks) <= 1:
            short_pat_ks = [
                k for k in all_ks
                if k not in path_ks
                and ks[k]["freq"] >= 0.90
                and ks[k]["str_r"] >= 0.90
                and ks[k]["path_r"] < 0.25
                and ks[k]["nl_r"] < 0.05
                and ks[k]["mean_len"] <= 96
            ]
            if len(short_pat_ks) == 1:
                pat_k = short_pat_ks[0]
                pk = path_ks[0] if path_ks else None
                opt_glob_ks = [
                    k for k in all_ks
                    if k not in (pat_k, pk)
                    and ks[k]["str_r"] >= 0.80
                    and ks[k]["freq"] < 0.85
                    and ks[k]["glob_star_r"] >= 0.50
                ]
                if ks[pat_k]["glob_star_r"] >= 0.50:
                    tool_map[nm] = {"role": "SEARCH_GLOB", "pat_k": pat_k, "path_k": pk}
                    mapped_calls += st["count"]
                    continue
                if (pk is not None and ks[pk]["freq"] >= 0.25) or st["tr_colon_line_r"] >= 0.10 or st["tr_path_line_r"] >= 0.10:
                    tool_map[nm] = {
                        "role": "SEARCH_GREP",
                        "pat_k": pat_k,
                        "path_k": pk,
                        "inc_k": opt_glob_ks[0] if opt_glob_ks else None,
                    }
                    mapped_calls += st["count"]
                    continue

        # Empty-arg submission/review stub OR 1-key UI-checklist pseudo-tool -> full-turn `DROP_STUB_TURN`
        if len(all_ks) == 0 and (st["last_rate"] >= 0.35 or (st["tr_uniq"] <= 3 and st["tr_mean_len"] >= 200)):
            tool_map[nm] = {"role": "DROP_STUB_TURN"}
            mapped_calls += st["count"]
            folded_pseudo_calls += st["count"]
            continue

        if len(all_ks) == 1 and ks[all_ks[0]]["list_dict_r"] >= 0.90:
            tool_map[nm] = {"role": "DROP_STUB_TURN"}
            mapped_calls += st["count"]
            folded_pseudo_calls += st["count"]
            continue

    eff_denom = max(1, tot_calls - folded_pseudo_calls)
    return {
        "coverage": mapped_calls / float(max(1, tot_calls)),
        "native_rate": native_calls / float(max(1, tot_calls)),
        "eff_native_rate": min(1.0, native_calls / float(eff_denom)),
        "tool_map": tool_map,
        "ws_src_top": ws_src_top,
        "unwrap_json_tr": unwrap_json_tr,
        "strip_tr_prefix": strip_tr_prefix,
    }


def _default_profile() -> dict:
    return {
        "require_res1": True,
        "require_think": True,
        "modal_lang": "",
        "prim_tools": [],
        "strip_empty_stubs": True,
        "prim_schema": {},
    }


def _args_4gram_counts_and_dup(texts: list) -> tuple:
    """Fast `4096`-bucket hashed byte-4gram histogram + intra-doc duplicate `<tool_call>` rate on `<tool_args>`."""
    counts = np.zeros(_DSIR_BUCKETS, dtype=np.float64)
    tot_tc = 0
    dup_tc = 0
    for t in texts:
        if not isinstance(t, str) or "<tool_call>" not in t:
            continue
        seen_doc = set()
        for m in _TC_FULL_RE.finditer(t):
            try:
                d = json.loads(m.group(2))
            except Exception:
                continue
            if not isinstance(d, dict):
                continue
            nm = d.get("name", "")
            args = d.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    continue
            if not isinstance(args, dict):
                continue
            canon_args = json.dumps(args, ensure_ascii=False, sort_keys=True)
            sig = (nm, canon_args)
            tot_tc += 1
            if sig in seen_doc:
                dup_tc += 1
            else:
                seen_doc.add(sig)
            b = np.frombuffer(canon_args.encode("utf-8", errors="ignore"), dtype=np.uint8)
            if len(b) >= 4:
                u = b.astype(np.uint32)
                h = (
                    u[:-3] * np.uint32(2654435761)
                    ^ u[1:-2] * np.uint32(2246822519)
                    ^ u[2:-1] * np.uint32(3266489917)
                    ^ u[3:]
                ) & np.uint32(_DSIR_BUCKETS - 1)
                counts += np.bincount(h, minlength=_DSIR_BUCKETS)
    return counts, dup_tc / float(max(1, tot_tc))


def _compute_postust_dsir_weights(
    prim_texts: list,
    sub_trans_texts: dict,
    sub_non_mod: dict = None,
    dsir_tau: float = 0.30,
) -> tuple:
    """Compute language-debiased Post-UST `<tool_args>` byte-4gram DSIR scores and bounded sampling weights."""
    if not sub_trans_texts or dsir_tau <= 0.0 or not prim_texts:
        return ({s: 1.0 for s in sub_trans_texts}, {s: 0.0 for s in sub_trans_texts})
    p_cnt, _ = _args_4gram_counts_and_dup(prim_texts)
    if float(p_cnt.sum()) < 64.0:
        return ({s: 1.0 for s in sub_trans_texts}, {s: 0.0 for s in sub_trans_texts})

    sub_cnts = {}
    sub_dups = {}
    q_bg = np.zeros(_DSIR_BUCKETS, dtype=np.float64)
    for s, txts in sub_trans_texts.items():
        c_s, d_s = _args_4gram_counts_and_dup(txts)
        sub_cnts[s] = c_s
        sub_dups[s] = d_s
        q_bg += c_s

    if float(q_bg.sum()) < 64.0:
        return ({s: 1.0 for s in sub_trans_texts}, {s: 0.0 for s in sub_trans_texts})

    alpha = 0.5
    log_p = np.log((p_cnt + alpha) / float(p_cnt.sum() + alpha * _DSIR_BUCKETS))
    log_q = np.log((q_bg + alpha) / float(q_bg.sum() + alpha * _DSIR_BUCKETS))
    llr_vec = log_p - log_q
    nm_map = sub_non_mod or {}

    raw_scores = {}
    for s, c_s in sub_cnts.items():
        tot_s = float(c_s.sum())
        llr_s = float(np.dot(c_s, llr_vec) / tot_s) if tot_s >= 32.0 else 0.0
        raw_scores[s] = llr_s - 0.50 * sub_dups[s]

    mean_sc = sum(raw_scores.values()) / float(max(1, len(raw_scores)))
    tau = max(0.08, float(dsir_tau))
    weights = {}
    for s, sc in raw_scores.items():
        z = max(-3.0, min(3.0, (sc - mean_sc) / tau))
        w = max(0.35, min(2.50, math.exp(z)))
        weights[s] = round(w, 4)
    return weights, {s: round(v, 4) for s, v in raw_scores.items()}


def _sample_gz_objs(path: str, max_lines: int = 32, require_res1: bool = False, max_elig: int = 24) -> list:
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


def discover_extra_subsets(
    primary_dir: str,
    extra_dir: str,
    primary_lines: int = 48,
    subset_lines: int = 40,
    prim_sample_texts: list = None,
    prim_has_res1: bool = None,
    prim_modal_lang: str = "",
    min_ust_cov: float = 0.95,
    dsir_tau: float = 0.30,
    antiloop_k: int = 3,
    allow_think_wrap: bool = False,
) -> dict:
    """Dataset-agnostic runtime statistical profiling + Post-UST Rescue & DSIR (`README.md §1.2`)."""
    prof = _default_profile()
    info = {
        "profile": prof,
        "a_subsets": [],
        "b_subsets": [],
        "repo_cap_subsets": [],
        "norm_subsets": [],
        "lang_sorted": [],
        "transducers": {},
        "dsir_weights": {},
        "dsir_scores": {},
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return info

    prim_think_rate = 1.0
    txts_p = list(prim_sample_texts) if prim_sample_texts else []

    if prim_has_res1 is not None:
        prof["require_res1"] = bool(prim_has_res1)
    if prim_modal_lang:
        prof["modal_lang"] = str(prim_modal_lang).strip().lower()

    if not txts_p:
        prim_gz = None
        if primary_dir and os.path.isdir(primary_dir):
            for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
                cand = os.path.join(primary_dir, fn)
                if os.path.isfile(cand):
                    prim_gz = cand
                    break
        if prim_gz is not None:
            p_objs = _sample_gz_objs(prim_gz, primary_lines)
            if p_objs:
                has_res1 = any(o.get("resolved") in (1, True) for o in p_objs)
                if prim_has_res1 is None:
                    prof["require_res1"] = bool(has_res1)
                elig_p = [o for o in p_objs if (not prof["require_res1"]) or (o.get("resolved") in (1, True))]
                if not prof["modal_lang"]:
                    langs_p = Counter(str(o.get("language") or "").strip().lower() for o in elig_p if o.get("language"))
                    if langs_p:
                        prof["modal_lang"] = langs_p.most_common(1)[0][0]
                txts_p = [str(o.get("text") or "") for o in elig_p if isinstance(o.get("text"), str) and o.get("text")]

    prim_schema = {}
    if txts_p:
        prim_think_rate = sum(1 for t in txts_p if "<think>" in t) / float(len(txts_p))
        prof["require_think"] = bool(prim_think_rate >= 0.50)
        n_tc_docs = 0
        n_emp_docs = 0
        for t in txts_p:
            if "<tool_call>" in t:
                n_tc_docs += 1
                if _ANY_EMPTY_ARGS_RE.search(t):
                    n_emp_docs += 1
        prof["strip_empty_stubs"] = (n_emp_docs / float(max(1, n_tc_docs))) < 0.15
        prim_schema = _learn_primary_schema(txts_p)
        prof["prim_tools"] = list(prim_schema.get("prim_tools") or [])
        prof["prim_schema"] = prim_schema

    modal_lang = prof["modal_lang"]
    native_sorted = []
    native_shuffled = []
    ust_transduced = []
    admitted_trans_texts = {}
    admitted_non_mod = {}

    cand_subs = [
        (sub, os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
        for sub in sorted(os.listdir(extra_dir))
        if os.path.isfile(os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
    ]
    if not cand_subs:
        return info

    req_r1 = bool(prof["require_res1"])

    def _profile_one_sub(sp):
        sub, path = sp
        objs = _sample_gz_objs(path, subset_lines, require_res1=req_r1, max_elig=12)
        if not objs:
            return None
        elig = [o for o in objs if (not req_r1) or (o.get("resolved") in (1, True))]
        if not elig:
            return None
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
            return None

        raw_think_r = sum(1 for t in elig_txts if "<think>" in t) / float(len(elig_txts))
        if prof["require_think"] and (not allow_think_wrap) and raw_think_r < 0.50 * prim_think_rate:
            return None

        if prim_schema and prim_schema.get("prim_tools"):
            sub_tr = _build_subset_transducer(elig_txts, prim_schema)
            cov = float(sub_tr["coverage"])
            nat_r = float(sub_tr.get("eff_native_rate", sub_tr["native_rate"]))
        else:
            sub_tr = {
                "coverage": 1.0, "native_rate": 1.0, "eff_native_rate": 1.0, "tool_map": {},
                "ws_src_top": "", "unwrap_json_tr": False, "strip_tr_prefix": "",
            }
            cov, nat_r = 1.0, 1.0

        if cov < float(min_ust_cov):
            return None

        trans_txts = []
        for o in elig:
            t_raw = o.get("text")
            if isinstance(t_raw, str) and t_raw:
                rk_s = str(o.get("repo_key") or o.get("repo") or "")
                t_tr, _, _ = transduce_extra_doc(
                    t_raw, rk_s, "", prim_schema, sub_tr, prof, antiloop_k=antiloop_k
                )
                trans_txts.append(t_tr)
        if not trans_txts:
            return None

        post_think_r = sum(1 for t in trans_txts if "<think>" in t) / float(len(trans_txts))
        if prof["require_think"] and post_think_r < 0.50 * prim_think_rate:
            return None

        sub_tr["post_think_rate"] = round(post_think_r, 4)
        return (sub, sub_tr, trans_txts, elig_frac, non_mod, adj_same, cov, nat_r)

    with ThreadPoolExecutor(max_workers=min(4, len(cand_subs))) as ex:
        prof_results = list(ex.map(_profile_one_sub, cand_subs))

    for res_item in prof_results:
        if res_item is None:
            continue
        sub, sub_tr, trans_txts, elig_frac, non_mod, adj_same, cov, nat_r = res_item
        info["transducers"][sub] = sub_tr
        admitted_trans_texts[sub] = trans_txts
        admitted_non_mod[sub] = non_mod
        if adj_same >= 0.65:
            info["lang_sorted"].append(sub)

        if nat_r >= 0.95:
            if elig_frac >= 0.95:
                info["repo_cap_subsets"].append(sub)
            if adj_same >= 0.65:
                native_sorted.append((elig_frac, sub))
            else:
                native_shuffled.append((non_mod, elig_frac, sub))
        else:
            info["norm_subsets"].append(sub)
            ust_transduced.append((non_mod, cov, elig_frac, sub))

    dsir_w, dsir_sc = _compute_postust_dsir_weights(
        txts_p, admitted_trans_texts, sub_non_mod=admitted_non_mod, dsir_tau=dsir_tau
    )
    info["dsir_weights"] = dsir_w
    info["dsir_scores"] = dsir_sc

    native_sorted.sort(key=lambda x: (-dsir_w.get(x[1], 1.0), -x[0], x[1]))
    native_shuffled.sort(key=lambda x: (-dsir_w.get(x[2], 1.0), -x[0], -x[1], x[2]))
    ust_transduced.sort(key=lambda x: (-dsir_w.get(x[3], 1.0), -x[0], -x[1], -x[2], x[3]))

    a_list = [s for _, s in native_sorted]
    b_list = [s for _, _, s in native_shuffled] + [s for _, _, _, s in ust_transduced]
    if not a_list and len(b_list) >= 2:
        a_list = b_list[:1]
        b_list = b_list[1:]
    info["a_subsets"] = a_list
    info["b_subsets"] = b_list
    return info


def _extract_prose_or_think(pre_str: str) -> str:
    """Extract clean reasoning text from an assistant prefix (with or without `<think>` tags)."""
    if not pre_str:
        return ""
    thinks = [m.group(1).strip() for m in _THINK_FULL_RE.finditer(pre_str) if m.group(1).strip()]
    rem = _THINK_FULL_RE.sub("", pre_str).strip()
    parts = thinks + ([rem] if rem else [])
    return "\n\n".join(parts).strip()


def _lower_search_to_cmd(role: str, spec: dict, args: dict) -> str:
    """Lower structural `SEARCH_GREP` / `SEARCH_GLOB` calls into idiomatic POSIX commands."""
    pat = str(args.get(spec["pat_k"], "") or "").strip()
    pk = spec.get("path_k")
    raw_p = str(args.get(pk, "") or "").strip() if pk else ""
    tgt_p = raw_p if raw_p else "."
    if role == "SEARCH_GLOB":
        clean_pat = pat[3:] if pat.startswith("**/") else pat
        flag = "-name" if ("/" not in clean_pat) else "-path"
        use_pat = clean_pat if flag == "-name" else (pat if pat.startswith("*") or pat.startswith("/") else f"*{pat}")
        return f"find {shlex.quote(tgt_p)} {flag} {shlex.quote(use_pat)}"
    inc_k = spec.get("inc_k")
    inc_v = str(args.get(inc_k, "") or "").strip() if inc_k else ""
    if inc_v:
        return f"grep -rn --include={shlex.quote(inc_v)} -- {shlex.quote(pat)} {shlex.quote(tgt_p)}"
    return f"grep -rn -- {shlex.quote(pat)} {shlex.quote(tgt_p)}"


def transduce_extra_doc(
    text: str,
    repo_key: str,
    sys_prefix: str,
    prim: dict,
    sub_tr: dict,
    profile: dict,
    antiloop_k: int = 3,
) -> tuple:
    """Lossless turn-aware schema transduction + Post-UST Hygiene + Anti-Loop (`README.md §1.2`)."""
    changed_ust = False
    changed_ws = False

    if sys_prefix:
        idx = text.find(_USR_MARK)
        if idx > 0:
            text = sys_prefix + text[idx:]

    # 1. Strip learned foreign `<tool_response>` header prefix if mismatched
    strip_pref = sub_tr.get("strip_tr_prefix", "") if sub_tr else ""
    if strip_pref:
        needle = "<tool_response>" + strip_pref
        if needle in text:
            text = text.replace(needle, "<tool_response>")
            changed_ust = True

    # 2. Workspace root / slug normalization from learned `ws_src_top` / `ws_top` / `ws_ver_suffix`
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

    # 3. Value-driven JSON `<tool_response>` unwrapping
    if sub_tr and sub_tr.get("unwrap_json_tr", False) and ("<tool_response>{" in text or "<tool_response>\n{" in text):
        text = _TR_FULL_RE.sub(_unwrap_json_tool_response, text)
        changed_ws = True

    # 4. Turn-aware `<tool_call>` transduction, `THINK_TURN`/`DROP_STUB_TURN` full-turn surgery,
    #    bare-prose `<think>` wrapping, and verbatim `<tool_call>` anti-loop truncation.
    tmap = (sub_tr.get("tool_map") if sub_tr else None) or {}
    req_think = bool(profile.get("require_think", True)) if profile else True
    needs_turn_pass = (
        "<tool_call>" in text
        and _SH_STR in text
        and (
            any(v.get("role") != "NATIVE" for v in tmap.values())
            or (req_think and "<think>" not in text)
            or (antiloop_k >= 2)
        )
    )

    if needs_turn_pass:
        first_sh = text.find(_SH_STR)
        doc_prefix = text[:first_sh] if first_sh > 0 else ""
        has_eos_tail = text.endswith(_EOS_STR)
        work_text = text[first_sh : (len(text) - len(_EOS_STR) if has_eos_tail else len(text))]
        turns = []
        eh_len = len(_EH_STR)
        eot_len = len(_EOT_STR)
        for chunk in work_text.split(_SH_STR)[1:]:
            eh_p = chunk.find(_EH_STR)
            if eh_p < 0:
                continue
            r_nm = chunk[:eh_p]
            rem = chunk[eh_p + eh_len :]
            if rem.endswith(_EOT_STR):
                turns.append((r_nm, rem[:-eot_len], _EOT_STR))
            else:
                eot_p = rem.rfind(_EOT_STR)
                if eot_p >= 0 and not rem[eot_p + eot_len :].strip():
                    turns.append((r_nm, rem[:eot_p], rem[eot_p:]))
                else:
                    turns.append((r_nm, rem, ""))

        if turns:
            # Identify last index of an assistant turn with a non-dropped `<tool_call>` so trailing vs mid-doc stubs behave cleanly
            last_real_tc_turn = -1
            for ti, (r_nm, r_body, _) in enumerate(turns):
                if r_nm.strip() != "assistant" or "<tool_call>" not in r_body:
                    continue
                for m_c in _TC_FULL_RE.finditer(r_body):
                    try:
                        d_c = json.loads(m_c.group(2))
                        sp_c = tmap.get(d_c.get("name", "")) if isinstance(d_c, dict) else None
                        if sp_c is None or sp_c.get("role") not in ("DROP_STUB_TURN", "THINK_TURN"):
                            last_real_tc_turn = ti
                            break
                    except Exception:
                        last_real_tc_turn = ti
                        break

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
                if spec is None or spec["role"] == "NATIVE":
                    return m.group(0)
                role = spec["role"]
                if role == "DROP_STUB_TURN":
                    changed_ust = True
                    return ""
                if role == "THINK_TURN":
                    th_s = str(args.get(spec["text_k"], "") or "").strip()
                    changed_ust = True
                    return f"<think>\n{th_s}\n</think>\n" if th_s else ""
                if role in ("EXEC", "SEARCH_GREP", "SEARCH_GLOB"):
                    pe = prim.get("exec") if prim else None
                    if not pe:
                        return m.group(0)
                    if role == "EXEC":
                        cmd = str(args.get(spec["cmd_k"], ""))
                        cwd_k = spec.get("cwd_k")
                        if cwd_k and isinstance(args.get(cwd_k), str) and args[cwd_k]:
                            cmd = f"cd {args[cwd_k]} && {cmd}"
                    else:
                        cmd = _lower_search_to_cmd(role, spec, args)
                    out_args = {pe["cmd_k"]: cmd}
                    if role == "EXEC" and pe["int_k"] and spec.get("int_k") and spec["int_k"] in args:
                        out_args[pe["int_k"]] = args[spec["int_k"]]
                    changed_ust = True
                    return m.group(1) + json.dumps({"name": pe["tool"], "arguments": out_args}, ensure_ascii=False) + m.group(3)
                if role == "EDIT":
                    pe = prim.get("edit") if prim else None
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
                    pv = prim.get("view") if prim else None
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
                    pc = prim.get("create") if prim else None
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

            out_turns = []
            pending_thinks = []
            skip_next_tool_turn = False
            seen_calls = Counter()
            kept_tc_total = 0

            for ti, (r_nm, r_body, r_end) in enumerate(turns):
                role_clean = r_nm.strip()
                if role_clean == "tool":
                    if skip_next_tool_turn:
                        skip_next_tool_turn = False
                        changed_ust = True
                        continue
                    out_turns.append((r_nm, r_body, r_end))
                    continue

                skip_next_tool_turn = False
                if role_clean != "assistant":
                    out_turns.append((r_nm, r_body, r_end))
                    continue

                tc_ms = list(_TC_FULL_RE.finditer(r_body))
                if len(tc_ms) == 1:
                    m0 = tc_ms[0]
                    parsed0 = None
                    try:
                        d0 = json.loads(m0.group(2))
                        if isinstance(d0, dict):
                            a0 = d0.get("arguments")
                            if isinstance(a0, str):
                                a0 = json.loads(a0)
                            if isinstance(d0.get("name"), str) and isinstance(a0, dict):
                                parsed0 = (d0["name"], a0)
                    except Exception:
                        parsed0 = None

                    if parsed0 is not None:
                        sp0 = tmap.get(parsed0[0])
                        r0 = sp0["role"] if sp0 else ""
                        if r0 == "THINK_TURN":
                            pre_th = _extract_prose_or_think(r_body[: m0.start()])
                            arg_th = str(parsed0[1].get(sp0["text_k"], "") or "").strip()
                            for piece in (pre_th, arg_th):
                                if piece:
                                    pending_thinks.append(piece)
                            skip_next_tool_turn = True
                            changed_ust = True
                            continue
                        if r0 == "DROP_STUB_TURN":
                            if ti < last_real_tc_turn:
                                pre_th = _extract_prose_or_think(r_body[: m0.start()])
                                if pre_th:
                                    pending_thinks.append(pre_th)
                                skip_next_tool_turn = True
                                changed_ust = True
                                continue
                            else:
                                # Final stub turn at end of trajectory: strip empty `<tool_call>` and drop any synthetic checklist `<tool_response>`
                                r_body = (r_body[: m0.start()].rstrip() + r_body[m0.end() :]).rstrip()
                                skip_next_tool_turn = True
                                changed_ust = True
                                tc_ms = []

                if tc_ms:
                    r_body = _TC_FULL_RE.sub(_xform_tc, r_body)

                # Verbatim `<tool_call>` anti-loop truncation (`antiloop_k >= 2`)
                if antiloop_k >= 2 and "<tool_call>" in r_body:
                    hit_loop = False
                    turn_sigs = []
                    for m_post in _TC_FULL_RE.finditer(r_body):
                        try:
                            dp = json.loads(m_post.group(2))
                            if isinstance(dp, dict) and isinstance(dp.get("arguments"), dict):
                                sig = (dp.get("name", ""), json.dumps(dp["arguments"], ensure_ascii=False, sort_keys=True))
                                turn_sigs.append(sig)
                                if (seen_calls[sig] + 1) >= antiloop_k and kept_tc_total >= 2:
                                    hit_loop = True
                                    break
                        except Exception:
                            continue
                    if hit_loop:
                        pending_thinks.clear()
                        changed_ust = True
                        break
                    for sig in turn_sigs:
                        seen_calls[sig] += 1
                        kept_tc_total += 1

                # Merge `pending_thinks` and wrap bare pre-`<tool_call>` reasoning into `<think>...</think>`
                if "<tool_call>" in r_body and (req_think or pending_thinks):
                    tc_p = r_body.find("<tool_call>")
                    pre_s = r_body[:tc_p]
                    post_s = r_body[tc_p:]
                    if "<think>" in pre_s:
                        if pending_thinks:
                            th_open = pre_s.find("<think>") + len("<think>")
                            ins = "\n" + "\n\n".join(pending_thinks) + "\n"
                            r_body = pre_s[:th_open] + ins + pre_s[th_open:].lstrip("\n") + post_s
                            pending_thinks.clear()
                            changed_ust = True
                    elif req_think:
                        prose = pre_s.strip()
                        pieces = list(pending_thinks) + ([prose] if prose else [])
                        pending_thinks.clear()
                        if pieces:
                            r_body = "\n<think>\n" + "\n\n".join(pieces) + "\n</think>\n" + post_s.lstrip("\n")
                            changed_ust = True
                elif pending_thinks:
                    if "<think>" in r_body:
                        th_open = r_body.find("<think>") + len("<think>")
                        r_body = r_body[:th_open] + "\n" + "\n\n".join(pending_thinks) + "\n" + r_body[th_open:].lstrip("\n")
                    else:
                        r_body = "\n<think>\n" + "\n\n".join(pending_thinks) + "\n</think>\n" + r_body.lstrip("\n")
                    pending_thinks.clear()
                    changed_ust = True

                if r_body.strip():
                    out_turns.append((r_nm, r_body, r_end if r_end else _EOT_STR))

            if out_turns:
                rebuilt = "".join(f"{_SH_STR}{rn}{_EH_STR}{rb}{re_s}" for rn, rb, re_s in out_turns)
                text = doc_prefix + rebuilt + (_EOS_STR if has_eos_tail else "")

    if profile and profile.get("strip_empty_stubs", True):
        text = _strip_empty_tail_finish(text)

    return text, changed_ust, changed_ws


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Encode raw JSONL `text` into CopyTikTok uint16 ids with exact single-BOS / single-EOS + sys macro."""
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


def parse_resolved(raw_val) -> int:
    """Normalize JSON `resolved` field (`1`, `0`, `-1`, or `None`) to `int`."""
    if raw_val is None:
        return -1
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def _open_gz_line_stream(path: str):
    """Open fast streaming byte reader for a `.jsonl.gz` file (zero-subprocess pyarrow C++ zlib preferred)."""
    if _pa is not None:
        try:
            raw_in = _pa.OSFile(path, "r")
            comp = _pa.CompressedInputStream(raw_in, "gzip")
            return raw_in, io.BufferedReader(comp, buffer_size=1 << 20)
        except Exception:
            pass
    exe = shutil.which("igzip") or shutil.which("pigz") or shutil.which("gzip")
    if exe:
        cmd = [exe, "-dc", path]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 20)
        return proc, proc.stdout
    fh = gzip.open(path, "rb")
    return None, fh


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


class _TierProducer:
    """Background daemon streaming `sessions.jsonl.gz` subsets via Post-UST DSIR smooth weighted round-robin."""

    def __init__(
        self,
        name: str,
        paths: list,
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
        hold_user_hashes=None,
        train_user_hashes=None,
        dup_prompt_prob: float = 0.25,
        antiloop_k: int = 3,
        dsir_weights: dict = None,
        max_queue: int = 192,
        min_tokens: int = 64,
        profile: dict = None,
        repo_cap_subsets=None,
        lang_sorted_subsets=None,
        transducers: dict = None,
        use_modal_pace: bool = True,
        member_idx: int = 0,
        n_members: int = 1,
    ):
        self.name = name
        self.paths = [p for p in paths if os.path.isfile(p)]
        self.profile = dict(profile) if isinstance(profile, dict) else _default_profile()
        self.prim_schema = dict(self.profile.get("prim_schema") or {})
        tr_map = transducers if isinstance(transducers, dict) else {}
        dw_map = dsir_weights if isinstance(dsir_weights, dict) else {}
        cap_set = set(repo_cap_subsets or ())
        ls_set = set(lang_sorted_subsets or ()) if use_modal_pace else set()
        self.sub_names = [os.path.basename(os.path.dirname(p)) for p in self.paths]
        self.repo_cap_flags = [sn in cap_set for sn in self.sub_names]
        self.sub_transducers = [tr_map.get(sn) or {} for sn in self.sub_names]
        raw_w = [max(0.10, float(dw_map.get(sn, 1.0))) for sn in self.sub_names]
        tot_w = sum(raw_w) if raw_w else 1.0
        self.sub_weights = [w / tot_w for w in raw_w]
        self.modal_pace_probs = []
        for p, sn in zip(self.paths, self.sub_names):
            if sn in ls_set:
                fbytes = max(1, os.path.getsize(p))
                self.modal_pace_probs.append(min(1.0, max(0.12, 600_000_000.0 / float(fbytes))))
            else:
                self.modal_pace_probs.append(1.0)
        modal_s = str(self.profile.get("modal_lang") or "").strip().lower()
        self.modal_lang_s = modal_s
        self.modal_lang_b = modal_s.encode("utf-8") if modal_s else b""
        self.prim_tools = frozenset(self.profile.get("prim_tools") or ())
        self.sys_prefix = _extract_sys_prefix(ctok)
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.member_idx = max(0, int(member_idx))
        self.n_members = max(1, int(n_members))
        self.eff_world = self.world * self.n_members
        self.eff_rank = self.rank * self.n_members + (self.member_idx % self.n_members)
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.r2_prob = float(r2_prob)
        self.hold_repos = _to_bytes_frozenset(hold_repos)
        self.train_res1_repos = _to_bytes_frozenset(train_res1_repos)
        self.train_all_repos = _to_bytes_frozenset(train_all_repos)
        self.hold_user_hashes = _to_int_frozenset(hold_user_hashes)
        self.train_user_hashes = _to_int_frozenset(train_user_hashes)
        self.dup_prompt_prob = float(dup_prompt_prob)
        self.antiloop_k = int(antiloop_k)
        self.min_tokens = int(min_tokens)
        self.a_max_per_repo = 6
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0
        self.hold_rejected = 0
        self.prompt_dup_dropped = 0
        self.r0_kept = 0
        self.r1_kept = 0
        self.r2_kept = 0
        self.r2_dropped = 0
        self.oh_norm_docs = 0
        self.a_norm_docs = 0
        self.a_repo_cap_dropped = 0
        self.nonpy_kept = 0

    @property
    def active(self) -> bool:
        return len(self.paths) > 0

    def start(self):
        if not self.paths or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
        """Non-blocking stop signal (safe to call from training main thread without blocking)."""
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.request_stop()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "a" else 8821))
        n_src = len(self.paths)
        streams = []
        line_counts = [0] * n_src
        a_repo_counts = [{} for _ in range(n_src)]
        rank_offsets = [(self.eff_rank + i * 3) % self.eff_world for i in range(n_src)]
        seen_extra_prompts = set()
        # Smooth weighted round-robin accumulators staggered by rank
        swrr_cur = [((self.rank + i) % n_src) * 1e-4 for i in range(n_src)]

        def open_one(idx: int):
            return _open_gz_line_stream(self.paths[idx])

        def next_swrr_idx() -> int:
            best_i = 0
            best_v = -1e30
            for i in range(n_src):
                v = swrr_cur[i] + self.sub_weights[i]
                swrr_cur[i] = v
                if v > best_v:
                    best_v = v
                    best_i = i
            swrr_cur[best_i] -= 1.0
            return best_i

        try:
            for i in range(n_src):
                streams.append(list(open_one(i)))

            while not self._stop_evt.is_set():
                src_idx = next_swrr_idx() if n_src > 1 else 0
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
                if ((lc + self.loops) % self.eff_world) != rank_offsets[src_idx]:
                    continue
                use_repo_cap = self.repo_cap_flags[src_idx]

                head = raw[:512]
                m_res = _RE_RES_B.search(head)
                res_checked = False
                if m_res is not None:
                    res_val = _parse_res_bytes(m_res.group(1))
                    res_checked = True
                    if self.profile.get("require_res1", True):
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

                m_repo = _RE_REPO_B.search(head)
                repo_checked = False
                rk = b""
                tier_tag = 0
                if m_repo is not None:
                    rk = _canon_repo_bytes(m_repo.group(1))
                    repo_checked = True
                    if self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk:
                        _rc = a_repo_counts[src_idx].get(rk, 0)
                        if _rc >= self.a_max_per_repo and rng.random() >= math.sqrt(
                            float(self.a_max_per_repo) / float(_rc + 1)
                        ):
                            self.a_repo_cap_dropped += 1
                            continue
                    if self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                if not res_checked and self.profile.get("require_res1", True):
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

                rk_s = str(obj.get("repo_key") or obj.get("repo") or "")
                if not repo_checked:
                    rk = _canon_repo_bytes(rk_s.encode("utf-8")) if rk_s else b""
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk:
                        _rc = a_repo_counts[src_idx].get(rk, 0)
                        if _rc >= self.a_max_per_repo and rng.random() >= math.sqrt(
                            float(self.a_max_per_repo) / float(_rc + 1)
                        ):
                            self.a_repo_cap_dropped += 1
                            continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonmodal) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32:
                    continue

                # Cross-split normalized user-prompt firewall (`0.0` on holdout) + duplicate-prompt downweight
                uh = hash_first_user_prompt(text)
                if uh != 0:
                    if self.hold_user_hashes and uh in self.hold_user_hashes:
                        self.hold_rejected += 1
                        continue
                    if self.dup_prompt_prob < 1.0 and (uh in self.train_user_hashes or uh in seen_extra_prompts):
                        keep_dup = max(self.dup_prompt_prob, 0.50) if is_nonmodal else self.dup_prompt_prob
                        if keep_dup <= 0.0 or rng.random() >= keep_dup:
                            self.prompt_dup_dropped += 1
                            continue
                    if len(seen_extra_prompts) < 65536:
                        seen_extra_prompts.add(uh)

                text, changed_ust, changed_ws = transduce_extra_doc(
                    text,
                    rk_s,
                    self.sys_prefix,
                    self.prim_schema,
                    self.sub_transducers[src_idx],
                    self.profile,
                    antiloop_k=self.antiloop_k,
                )

                try:
                    ids_u16 = encode_extra_text(text, self.ctok)
                    if len(ids_u16) < self.min_tokens:
                        continue
                    cats_u8 = self.tagger.tag_session_slice(ids_u16.astype(np.int64), 0, len(ids_u16))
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
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        self.toks_produced += int(len(ids_u16))
                        if use_repo_cap and rk:
                            a_repo_counts[src_idx][rk] = a_repo_counts[src_idx].get(rk, 0) + 1
                        if changed_ws:
                            self.a_norm_docs += 1
                        if changed_ust:
                            self.oh_norm_docs += 1
                        if is_nonmodal:
                            self.nonpy_kept += 1
                        if tier_tag == 0:
                            self.r0_kept += 1
                        elif tier_tag == 1:
                            self.r1_kept += 1
                        else:
                            self.r2_kept += 1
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
        pool_cap: int = 32,
        cat_offset: int = 0,
        argdense_power: float = 2.0,
        argdense_alpha: float = 0.02,
    ):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.cat_offset = int(cat_offset)
        self.argdense_power = max(0.0, float(argdense_power))
        self.argdense_alpha = max(0.0, float(argdense_alpha))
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
        stride = max(1, T // 2)
        starts = list(range(0, max(1, L - T + 1), stride))
        tail_pos = L - T
        if not starts or starts[-1] != tail_pos:
            starts.append(tail_pos)
        pos = int(starts[int(self.rng.integers(0, len(starts)))])
        if self.argdense_power > 0.0 and len(starts) > 1 and len(cats_u8) >= L:
            is_arg = (cats_u8[:L] == 6) | (cats_u8[:L] == 7)
            ps = np.empty(L + 1, dtype=np.int32)
            ps[0] = 0
            np.cumsum(is_arg, dtype=np.int32, out=ps[1:])
            if ps[L] > 0:
                warm = max(0, min(max(0, T - 1), self.ctx_warmup))
                c_arr = np.empty(len(starts), dtype=np.float64)
                for ki, st_i in enumerate(starts):
                    lo_sc = st_i if st_i == 0 else (st_i + warm)
                    c_arr[ki] = float(ps[st_i + T] - ps[lo_sc])
                if c_arr.max() > 0.0:
                    cp = np.power(c_arr, self.argdense_power)
                    w_arr = cp + self.argdense_alpha * float(cp.mean())
                    tot_w = float(w_arr.sum())
                    if tot_w > 0.0:
                        cdf = np.cumsum(w_arr) / tot_w
                        u = float(self.rng.random())
                        sel = min(len(starts) - 1, int(np.searchsorted(cdf, u, side="right")))
                        pos = int(starts[sel])
        end = pos + T
        if pos > 0 and self.producer.tagger is not None:
            sub_ids = ids_u16[pos:end]
            sub_cats = self.producer.tagger.tag_session_slice(sub_ids.astype(np.int64), 0, T)
            orig_cats = cats_u8[pos:end]
            sub_cats[orig_cats == 0] = 0
            m_nonprim = (orig_cats == 5) & ((sub_cats == 6) | (sub_cats == 7))
            if m_nonprim.any():
                sub_cats[m_nonprim] = 5
            self._full_segs.append((sub_ids, sub_cats, 0, T, 0))
        else:
            self._full_segs.append((ids_u16, cats_u8, pos, end, 0))

    def _refill(self, T: int):
        self._reset_for_T(T)
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        """Non-blocking assembly of one `T`-token bin matching `assemble_and_tag_bin_fast`, or `None`."""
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
                cats[pos + sf : pos + L] = doc_cats[lo + sf : hi] + co if co else doc_cats[lo + sf : hi]
            pos += L
        DU._pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt, cats_in, abs_blk


def partition_subsets_for_member(disc_info: dict, member_idx: int, n_members: int) -> dict:
    """Create a member-specific view of `disc_info` rotating Tier-B DSIR emphasis across ensemble members."""
    if not isinstance(disc_info, dict) or n_members <= 1:
        return disc_info
    out = dict(disc_info)
    dw = dict(disc_info.get("dsir_weights") or {})
    b_subs = list(disc_info.get("b_subsets") or [])
    a_subs = list(disc_info.get("a_subsets") or [])
    m = int(member_idx) % int(n_members)
    if len(b_subs) > 1:
        for idx, sn in enumerate(b_subs):
            base_w = float(dw.get(sn, 1.0))
            mult = 1.30 if (idx % int(n_members)) == m else 0.85
            dw[sn] = round(base_w * mult, 4)
        b_rot = b_subs[m:] + b_subs[:m]
        out["b_subsets"] = b_rot
    if len(a_subs) > 1:
        a_rot = a_subs[m % len(a_subs):] + a_subs[:m % len(a_subs)]
        out["a_subsets"] = a_rot
    out["dsir_weights"] = dw
    return out


class ExtraCurriculumManager:
    """Two-tier `/data/train/extra/` Post-UST + DSIR curriculum controller (`Tier A` + `Tier B`)."""

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = -1,
        a_subsets: str = "auto",
        b_subsets: str = "auto",
        p_a_plateau: float = 0.30,
        p_b_plateau: float = 0.25,
        mid_start: float = 0.56,
        cool_start: float = 0.78,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        a_r2_prob: float = 0.25,
        b_r2_prob: float = 0.05,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        hold_user_hashes=None,
        train_user_hashes=None,
        dup_prompt_prob: float = 0.25,
        antiloop_k: int = 3,
        extra_role_gate: bool = True,
        disc_info: dict = None,
        use_modal_pace: bool = True,
        pass_start: float = 0.0,
        pass_full: float = 0.0,
        member_idx: int = 0,
        n_members: int = 1,
        argdense_power: float = 2.0,
        argdense_alpha: float = 0.02,
    ):
        self.extra_dir = extra_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.p_a_plateau = float(p_a_plateau)
        self.p_b_plateau = float(p_b_plateau)
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.extra_role_gate = bool(extra_role_gate)
        self.pass_start = float(pass_start)
        self.pass_full = max(float(pass_start), float(pass_full))
        self.t_frac = 0.0
        self.pass_est = 0.0
        d_info = partition_subsets_for_member(disc_info, member_idx, n_members) if isinstance(disc_info, dict) else {}
        prof = d_info.get("profile") or _default_profile()
        cap_subs = d_info.get("repo_cap_subsets") or []
        ls_subs = d_info.get("lang_sorted") or []
        tr_map = d_info.get("transducers") or {}
        dw_map = d_info.get("dsir_weights") or {}

        a_csv = ",".join(d_info.get("a_subsets") or []) if str(a_subsets).strip().lower() == "auto" else str(a_subsets)
        b_csv = ",".join(d_info.get("b_subsets") or []) if str(b_subsets).strip().lower() == "auto" else str(b_subsets)
        self.a_subsets_resolved = a_csv
        self.b_subsets_resolved = b_csv

        def resolve_paths(csv_str: str):
            out = []
            if not extra_dir or not os.path.isdir(extra_dir):
                return out
            for s in csv_str.split(","):
                s = s.strip()
                if not s:
                    continue
                p = os.path.join(extra_dir, s, "sessions.jsonl.gz")
                if os.path.isfile(p):
                    out.append(p)
            return out

        a_paths = resolve_paths(a_csv)
        b_paths = resolve_paths(b_csv)
        hold_b = _to_bytes_frozenset(hold_repos)
        res1_b = _to_bytes_frozenset(train_res1_repos)
        all_b = _to_bytes_frozenset(train_all_repos)
        hold_u = _to_int_frozenset(hold_user_hashes)
        train_u = _to_int_frozenset(train_user_hashes)
        cat_off = 10 if self.extra_role_gate else 0

        q_cap = 64 if use_modal_pace else 12
        self.prod_a = _TierProducer(
            "a", a_paths, ctok, tagger, rank, world, seed + 101,
            res0_prob=0.0, unk_prob=0.0, r2_prob=a_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            hold_user_hashes=hold_u, train_user_hashes=train_u,
            dup_prompt_prob=dup_prompt_prob, antiloop_k=antiloop_k, dsir_weights=dw_map,
            max_queue=q_cap, profile=prof, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, transducers=tr_map, use_modal_pace=use_modal_pace,
            member_idx=member_idx, n_members=n_members,
        )
        self.prod_b = _TierProducer(
            "b", b_paths, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, r2_prob=b_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            hold_user_hashes=hold_u, train_user_hashes=train_u,
            dup_prompt_prob=dup_prompt_prob, antiloop_k=antiloop_k, dsir_weights=dw_map,
            max_queue=q_cap, profile=prof, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, transducers=tr_map, use_modal_pace=use_modal_pace,
            member_idx=member_idx, n_members=n_members,
        )
        eff_warm = ctx_warmup if int(ctx_warmup) >= 0 else 8192
        self.pack_a = _TierPacker(
            self.prod_a, ctx_warmup=eff_warm, seed=seed + 303, pool_cap=16, cat_offset=cat_off,
            argdense_power=argdense_power, argdense_alpha=argdense_alpha,
        )
        self.pack_b = _TierPacker(
            self.prod_b, ctx_warmup=eff_warm, seed=seed + 404, pool_cap=16, cat_offset=cat_off,
            argdense_power=argdense_power, argdense_alpha=argdense_alpha,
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

    def set_pass_est(self, pe: float):
        self.pass_est = max(0.0, float(pe))

    def set_t_frac(self, tf: float, pass_est: float = None):
        self.t_frac = float(tf)
        if pass_est is not None:
            self.pass_est = max(0.0, float(pass_est))
        if (not self._b_stopped) and self.t_frac >= self.cool_start:
            self._b_stopped = True
            self.prod_b.request_stop()
        if (not self._a_stopped) and self.cool_p_a <= 0.0 and self.t_frac >= self.cool_start:
            self._a_stopped = True
            self.prod_a.request_stop()

    def mix_probs(self, tf: float = None):
        t = self.t_frac if tf is None else float(tf)
        if t < self.mid_start:
            pa, pb = self.p_a_plateau, self.p_b_plateau
        elif t < self.cool_start:
            alpha = min(1.0, max(0.0, (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * alpha))
            pa = self.cool_p_a + (self.p_a_plateau - self.cool_p_a) * cos_w
            pb = self.p_b_plateau * cos_w
        else:
            pa, pb = self.cool_p_a, 0.0
        if self.pass_start > 0.0 and t < self.cool_start:
            pe = self.pass_est
            if pe < self.pass_start:
                p_gate = 0.0
            elif self.pass_full > self.pass_start and pe < self.pass_full:
                u_p = (pe - self.pass_start) / max(1e-6, self.pass_full - self.pass_start)
                p_gate = 0.5 * (1.0 - math.cos(math.pi * u_p))
            else:
                p_gate = 1.0
            pa *= p_gate
            pb *= p_gate
        if not self.prod_a.active or self._a_stopped:
            pa = 0.0
        if not self.prod_b.active or self._b_stopped:
            pb = 0.0
        return pa, pb

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        """Return `(tier_tag, (ids, cats, elig, cats_in, abs_blk))` or `('train', None)` to use `/data/train`."""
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
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
            "toks_train_rank": int(self.toks_train),
            "toks_a_rank": int(self.toks_a),
            "toks_b_rank": int(self.toks_b),
            "a_docs": int(self.prod_a.docs_produced),
            "b_docs": int(self.prod_b.docs_produced),
            "a_loops": int(self.prod_a.loops),
            "b_loops": int(self.prod_b.loops),
            "a_hold_rej": int(self.prod_a.hold_rejected),
            "b_hold_rej": int(self.prod_b.hold_rejected),
            "a_pdup_drop": int(self.prod_a.prompt_dup_dropped),
            "b_pdup_drop": int(self.prod_b.prompt_dup_dropped),
            "a_r0": int(self.prod_a.r0_kept),
            "a_r1": int(self.prod_a.r1_kept),
            "a_r2": int(self.prod_a.r2_kept),
            "b_r0": int(self.prod_b.r0_kept),
            "b_r1": int(self.prod_b.r1_kept),
            "b_r2": int(self.prod_b.r2_kept),
            "a_norm_ws": int(self.prod_a.a_norm_docs),
            "b_norm_ws": int(self.prod_b.a_norm_docs),
            "a_norm_ust": int(self.prod_a.oh_norm_docs),
            "b_norm_ust": int(self.prod_b.oh_norm_docs),
            "a_nonpy": int(self.prod_a.nonpy_kept),
            "b_nonpy": int(self.prod_b.nonpy_kept),
            "a_err": int(self.prod_a.errors),
            "b_err": int(self.prod_b.errors),
        }
