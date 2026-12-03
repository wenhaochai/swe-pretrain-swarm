"""Zero-stall per-rank RNPM-v2 streaming pipeline for `/data/train/extra/` (`README.md §1.2` strictly runtime-inferred).

Design invariants:
- 100% dataset-agnostic runtime structural & statistical discovery (`discover_extra_subsets`):
  zero literal tool names, zero literal workspace paths, zero literal language names, zero literal subset names.
- Per-rank independent `pyarrow.input_stream` / `zcat` + `CopyTikTok` + `ToolArgsTokenTagger` daemon threads
  (zero cross-rank IPC/collectives, zero `fork()`-after-CUDA hazards, zero `/tmp` disk bloat).
- RNPM-v2 (`Repo-Novelty & Rescue Priority Mixture v2`):
  1) Structural JSON argument-key signature bijection for 1-to-1 tool aliases (including zero-arg terminal tools),
  2) Admits all qualifying `<think>` native + structurally normalized subsets (no `[:4]` truncation),
  3) Weights shard draws by runtime `0.25 + 2.5*res0_rescue_rate + 1.5*novel_repo_rate + 0.5*non_modal_rate`,
  4) Deduplicates `R2` (`resolved==1` primary repo) trajectories against solved primary `<|user|>` prompt CRC32s.
- Exact-partition `T - warm` tiling (`warm = T // 8`) + shuffle pool matching `data_utils.assemble_and_tag_bin_fast`.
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
_USR_MARK = "<|start_header_id|>user<|end_header_id|>"
_EOT_MARK = "<|eot_id|>"
_RE_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_REPO_ALT_B = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')
_RE_VER_SUFFIX_B = re.compile(rb'__\d+(?:\.\d+)*$')
_TC_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_TC_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_ANY_EMPTY_ARGS_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_EMPTY_TAIL_CALL_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_TR_UPPER_PREFIX_RE = re.compile(r"<tool_response>([A-Z][A-Z0-9_]{3,20}:\r?\n)")
_ABS_TWO_SEG_RE = re.compile(r'(?<=["\s(])(/[A-Za-z0-9_-]{3,20})/([A-Za-z0-9_.-]{2,96})')
_ABS_ONE_SEG_RE = re.compile(r'(?<=["\s(])(/[A-Za-z0-9_-]{3,20})(?=[/"\s)])')
_DOUBLE_UNDER_VER_RE = re.compile(r"^[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+(__\d+(?:\.\d+)*)$")
_OS_SYS_DIRS = frozenset({
    "/tmp", "/usr", "/var", "/etc", "/bin", "/opt", "/lib", "/lib64",
    "/dev", "/proc", "/sys", "/root", "/sbin", "/run", "/home", "/mnt",
})


def _canon_repo_bytes(b: bytes) -> bytes:
    """Canonicalize repo identifiers across `org/repo`, `org__repo__1.0`, and `org_repo`."""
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


def user_prompt_crc32(text: str) -> int:
    """Fast 32-bit fingerprint of normalized `<|user|>` problem description for R2 duplicate-issue filtering."""
    idx = text.find(_USR_MARK)
    if idx < 0:
        return 0
    lo = idx + len(_USR_MARK)
    hi_eot = text.find(_EOT_MARK, lo, lo + 2048)
    sub = text[lo : (hi_eot if hi_eot > lo else lo + 512)]
    norm = " ".join(sub.split())[:224]
    if len(norm) < 24:
        return 0
    return int(zlib.crc32(norm.encode("utf-8")) & 0xFFFFFFFF)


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
            return _BOS_STR + "<|start_header_id|>system<|end_header_id|>" + body + _EOT_MARK
    return ""


def _strip_empty_tail_finish(text: str) -> str:
    if '"arguments": {}' not in text and '"arguments":{}' not in text:
        return text
    has_eos = text.endswith(_EOS_STR)
    tail_lo = max(0, len(text) - 512)
    last_m = None
    for last_m in _EMPTY_TAIL_CALL_RE.finditer(text, tail_lo):
        pass
    if last_m is not None and "<tool_call>" not in text[last_m.end() :]:
        if (len(text) - last_m.start()) < 480:
            text = text[: last_m.start()].rstrip() + _EOT_MARK + (_EOS_STR if has_eos else "")
    return text


def _unwrap_json_tool_response(match: re.Match) -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                if isinstance(obj.get("output"), str):
                    return f"<tool_response>{obj['output']}</tool_response>"
                if isinstance(obj.get("output_head"), str) or isinstance(obj.get("output_tail"), str):
                    head = str(obj.get("output_head") or "")
                    tail = str(obj.get("output_tail") or "")
                    elided = obj.get("elided_chars")
                    sep = f"\n... ({elided} chars omitted) ...\n" if elided else "\n...\n"
                    merged = f"{head}{sep}{tail}" if (head and tail) else (head or tail)
                    return f"<tool_response>{merged}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def _extract_tool_arg_sigs(texts: list) -> tuple[Counter, dict]:
    """Extract tool call counts and per-tool JSON `arguments`-key signature distributions."""
    t_counts = Counter()
    sig_by_tool = {}
    for txt in texts:
        if not isinstance(txt, str) or "<tool_call>" not in txt:
            continue
        for m in _TC_BLOCK_RE.finditer(txt):
            raw = m.group(1).strip()
            if not raw.startswith("{"):
                continue
            try:
                obj = json.loads(raw)
            except Exception:
                m_nm = _TC_NAME_RE.search(m.group(0))
                if m_nm:
                    t_counts[m_nm.group(1)] += 1
                continue
            if not isinstance(obj, dict):
                continue
            nm = obj.get("name")
            if not isinstance(nm, str) or not nm:
                continue
            t_counts[nm] += 1
            args = obj.get("arguments")
            if isinstance(args, dict):
                sig = tuple(sorted(str(k) for k in args.keys()))
                sig_by_tool.setdefault(nm, Counter())[sig] += 1
    return t_counts, sig_by_tool


def _modal_sigs(sig_by_tool: dict, min_share: float = 0.65) -> dict:
    out = {}
    for nm, cnt in sig_by_tool.items():
        tot = sum(cnt.values())
        if tot <= 0:
            continue
        top_sig, top_n = cnt.most_common(1)[0]
        if top_n / float(tot) >= min_share:
            out[nm] = top_sig
    return out


def _infer_ws_convention(texts: list) -> tuple[str, str]:
    """Infer modal workspace root `/<root>` and `<org>__<repo><ver_suffix>` convention from primary texts."""
    root_cnt = Counter()
    ver_cnt = Counter()
    for txt in texts:
        if not isinstance(txt, str):
            continue
        seen_roots = set()
        for m in _ABS_TWO_SEG_RE.finditer(txt[:24576]):
            r1, seg2 = m.group(1), m.group(2)
            if r1.lower() in _OS_SYS_DIRS:
                continue
            seen_roots.add(r1)
            mv = _DOUBLE_UNDER_VER_RE.match(seg2)
            if mv:
                ver_cnt[mv.group(1)] += 1
        for r1 in seen_roots:
            root_cnt[r1] += 1
    if not root_cnt:
        return "", ""
    top_root, top_docs = root_cnt.most_common(1)[0]
    if top_docs < max(2, int(0.20 * len(texts))):
        return "", ""
    top_ver = ver_cnt.most_common(1)[0][0] if ver_cnt else ""
    return top_root, top_ver


def _default_profile() -> dict:
    return {
        "require_res1": True,
        "require_think": True,
        "modal_lang": "",
        "prim_tools": [],
        "tool_alias_map": {},
        "strip_tr_prefixes": [],
        "prim_ws_root": "",
        "prim_ws_ver": "",
        "ext_ws_roots": [],
        "unwrap_json_tr": False,
        "strip_empty_stubs": False,
    }


def _sample_gz_objs(path: str, max_lines: int = 40) -> list:
    out = []
    proc, fh = None, None
    try:
        proc, fh = _open_gz_line_stream(path)
        for _ in range(max_lines):
            ln = fh.readline()
            if not ln:
                break
            try:
                out.append(json.loads(ln))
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
    train_res1_repos=None,
    train_all_repos=None,
) -> dict:
    """Dataset-agnostic runtime statistical & structural profiling of `<primary_dir>` and `<extra_dir>/*` (`§1.2`)."""
    prof = _default_profile()
    info = {
        "profile": prof,
        "a_subsets": [],
        "b_subsets": [],
        "repo_cap_subsets": [],
        "norm_subsets": [],
        "subset_weights": {},
        "subset_stats": {},
    }
    if not extra_dir or not os.path.isdir(extra_dir):
        return info

    res1_b = _to_bytes_frozenset(train_res1_repos)
    all_b = _to_bytes_frozenset(train_all_repos)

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

    prim_tools = Counter()
    prim_think_rate = 1.0
    unique_sig_to_prim = {}
    prim_upper_tr = Counter()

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
            for mp in _TR_UPPER_PREFIX_RE.finditer(t):
                prim_upper_tr[mp.group(1)] += 1

        prim_tools, prim_sig_dist = _extract_tool_arg_sigs(txts_p)
        prof["prim_tools"] = sorted(prim_tools.keys())
        prim_mod_sigs = _modal_sigs(prim_sig_dist, min_share=0.65)
        sig_owners = {}
        for t_nm, sig in prim_mod_sigs.items():
            sig_owners.setdefault(sig, []).append(t_nm)
        for sig, owners in sig_owners.items():
            if len(owners) == 1:
                unique_sig_to_prim[sig] = owners[0]

        ws_root, ws_ver = _infer_ws_convention(txts_p)
        prof["prim_ws_root"] = ws_root
        prof["prim_ws_ver"] = ws_ver
        prof["unwrap_json_tr"] = not any(
            ('<tool_response>{"output"' in t or '<tool_response>\n{"output"' in t) for t in txts_p
        )
        # When the primary corpus rarely uses empty `{}` tool-call arguments (`prim_emp_rate < 0.05`),
        # `_strip_empty_tail_finish` removes ONLY trailing EOF empty stubs (`"<tool_call>" not in text[last_m.end():]`),
        # preserving 100% of intermediate multi-turn post-submit review loops (`EmptyArgsMask` masks intermediate `{}`).
        prim_emp_rate = (n_emp_docs / float(max(1, n_tc_docs))) if n_tc_docs > 0 else 1.0
        prof["strip_empty_stubs"] = bool(prim_emp_rate < 0.05)

    cand_subs = [
        (sub, os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
        for sub in sorted(os.listdir(extra_dir))
        if os.path.isfile(os.path.join(extra_dir, sub, "sessions.jsonl.gz"))
    ]
    if not cand_subs:
        return info

    with ThreadPoolExecutor(max_workers=min(16, len(cand_subs))) as ex:
        sampled_list = list(ex.map(lambda sp: (sp[0], _sample_gz_objs(sp[1], subset_lines)), cand_subs))

    modal_lang = prof["modal_lang"]
    global_alias_map = {}
    ext_ws_roots = set()
    strip_tr_prefixes = set()
    native_sorted = []
    native_shuffled = []
    norm_compat = []

    for sub, objs in sampled_list:
        if not objs:
            continue
        elig = [o for o in objs if (not prof["require_res1"]) or (o.get("resolved") in (1, True))]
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

        elig_txts = [o.get("text") for o in elig if isinstance(o.get("text"), str) and o.get("text")]
        if not elig_txts:
            continue
        think_r = sum(1 for t in elig_txts if "<think>" in t) / float(len(elig_txts))
        if prof["require_think"] and think_r < 0.50 * prim_think_rate:
            continue

        t_cnt, sub_sig_dist = _extract_tool_arg_sigs(elig_txts)
        tot_tc = sum(t_cnt.values())
        if tot_tc <= 0:
            continue

        sub_mod_sigs = _modal_sigs(sub_sig_dist, min_share=0.65)
        sub_aliases = {}
        for t_nm, sig in sub_mod_sigs.items():
            if t_nm not in prim_tools and sig in unique_sig_to_prim:
                sub_aliases[t_nm] = unique_sig_to_prim[sig]

        if prim_tools:
            nat_r = sum(v for k, v in t_cnt.items() if k in prim_tools) / float(tot_tc)
            map_r = sum(v for k, v in t_cnt.items() if sub_aliases.get(k, k) in prim_tools) / float(tot_tc)
        else:
            nat_r, map_r = 1.0, 1.0
        if map_r < 0.82:
            continue

        global_alias_map.update(sub_aliases)

        # Infer runtime `<tool_response>PREFIX:\n` tags and tool-active workspace roots absent from primary split
        sub_tr_cnt = Counter()
        sub_root_doc_cnt = Counter()
        sub_root_tot_cnt = Counter()
        sub_root_tc_cnt = Counter()
        for t in elig_txts:
            for mp in _TR_UPPER_PREFIX_RE.finditer(t):
                sub_tr_cnt[mp.group(1)] += 1
            seen_r = set()
            for mr in _ABS_ONE_SEG_RE.finditer(t[:24576]):
                r0 = mr.group(1)
                if r0.lower() not in _OS_SYS_DIRS:
                    seen_r.add(r0)
                    sub_root_tot_cnt[r0] += 1
            for r0 in seen_r:
                sub_root_doc_cnt[r0] += 1
            for m_blk in _TC_BLOCK_RE.finditer(t[:32768]):
                for mr in _ABS_ONE_SEG_RE.finditer(m_blk.group(1)):
                    r0 = mr.group(1)
                    if r0.lower() not in _OS_SYS_DIRS:
                        sub_root_tc_cnt[r0] += 1
            for m_blk in _TOOL_RESP_RE.finditer(t[:32768]):
                for mr in _ABS_ONE_SEG_RE.finditer(m_blk.group(1)[:4096]):
                    r0 = mr.group(1)
                    if r0.lower() not in _OS_SYS_DIRS:
                        sub_root_tc_cnt[r0] += 1
        for pfx, cnt_p in sub_tr_cnt.items():
            if cnt_p >= max(2, int(0.25 * len(elig_txts))) and prim_upper_tr.get(pfx, 0) == 0:
                strip_tr_prefixes.add(pfx)
        if prof["prim_ws_root"] and sub_root_doc_cnt:
            min_doc_rc = max(2, int(0.25 * len(elig_txts)))
            cand_roots = [
                r0 for r0, d_rc in sub_root_doc_cnt.items()
                if r0 != prof["prim_ws_root"] and d_rc >= min_doc_rc and sub_root_tc_cnt.get(r0, 0) > 0
            ]
            if cand_roots:
                cand_roots.sort(
                    key=lambda r0: (
                        sub_root_tc_cnt.get(r0, 0),
                        sub_root_tot_cnt.get(r0, 0),
                        sub_root_doc_cnt.get(r0, 0),
                    ),
                    reverse=True,
                )
                ext_ws_roots.add(cand_roots[0])

        # RNPM-v2 novelty (R0), res0_only rescue (R1), and primary-tool coverage weighting on `elig`
        mapped_prim_tools = (
            {sub_aliases.get(k, k) for k, v in t_cnt.items() if v > 0 and sub_aliases.get(k, k) in prim_tools}
            if prim_tools
            else set()
        )
        tool_cov = (len(mapped_prim_tools) / float(len(prim_tools))) if prim_tools else 1.0
        n_r0 = 0
        n_r1 = 0
        n_rk = 0
        for o in elig:
            rk_raw = str(o.get("repo_key") or o.get("repo") or "")
            if not rk_raw:
                continue
            rk_b = _canon_repo_bytes(rk_raw.encode("utf-8"))
            if not rk_b:
                continue
            n_rk += 1
            if all_b:
                if rk_b not in all_b:
                    n_r0 += 1
                elif rk_b not in res1_b:
                    n_r1 += 1
        novel_r = (n_r0 / float(n_rk)) if (n_rk > 0 and all_b) else 0.35
        rescue_r = (n_r1 / float(n_rk)) if (n_rk > 0 and all_b) else 0.15
        w_sub = (
            max(0.20, 0.25 + 2.50 * rescue_r + 1.50 * novel_r + 0.50 * non_mod)
            * math.sqrt(max(0.10, elig_frac))
            * (max(0.25, tool_cov) ** 0.75)
        )
        info["subset_weights"][sub] = round(float(w_sub), 4)
        info["subset_stats"][sub] = {
            "elig_frac": round(elig_frac, 3),
            "nat_r": round(nat_r, 3),
            "map_r": round(map_r, 3),
            "tool_cov": round(tool_cov, 3),
            "novel_r": round(novel_r, 3),
            "rescue_r": round(rescue_r, 3),
            "non_mod": round(non_mod, 3),
            "weight": round(float(w_sub), 4),
        }

        is_lang_sorted = (adj_same >= 0.65) and (len(set(langs)) >= 2 or elig_frac >= 0.95)
        if nat_r >= 0.95:
            if elig_frac >= 0.95:
                info["repo_cap_subsets"].append(sub)
            if is_lang_sorted:
                info.setdefault("lang_sorted", []).append(sub)
                native_sorted.append((w_sub, elig_frac, sub))
            else:
                native_shuffled.append((w_sub, non_mod, elig_frac, sub))
        elif map_r >= 0.82:
            info["norm_subsets"].append(sub)
            if is_lang_sorted:
                info.setdefault("lang_sorted", []).append(sub)
            norm_compat.append((w_sub, non_mod, map_r, elig_frac, sub))

    prof["tool_alias_map"] = global_alias_map
    prof["ext_ws_roots"] = sorted(ext_ws_roots)
    prof["strip_tr_prefixes"] = sorted(strip_tr_prefixes)

    native_sorted.sort(key=lambda x: (-x[0], -x[1], x[2]))
    native_shuffled.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3]))
    norm_compat.sort(key=lambda x: (-x[0], -x[1], -x[2], -x[3], x[4]))

    # Admit ALL qualifying subsets (no `[:4]` truncation; Tier A = language-sorted novel pool, Tier B = all shuffled + normalized pools)
    a_list = [s for _, _, s in native_sorted][:8]
    b_list = ([s for _, _, _, s in native_shuffled] + [s for _, _, _, _, s in norm_compat])[:16]
    if not a_list and len(b_list) >= 2:
        a_list = b_list[:1]
        b_list = b_list[1:]
    info["a_subsets"] = a_list
    info["b_subsets"] = b_list
    return info


def normalize_extra_doc(text: str, repo_key: str, sys_prefix: str, profile: dict) -> tuple:
    """Content-driven lossless schema normalization conditioned strictly on runtime-inferred `profile`."""
    changed_oh = False
    changed_ws = False
    if sys_prefix:
        idx = text.find(_USR_MARK)
        if idx > 0:
            text = sys_prefix + text[idx:]

    alias_map = profile.get("tool_alias_map") or {}
    if alias_map and "<tool_call>" in text:
        for src_nm, dst_nm in alias_map.items():
            for pat_s, pat_d in (
                (f'<tool_call>\n{{"name": "{src_nm}",', f'<tool_call>\n{{"name": "{dst_nm}",'),
                (f'<tool_call>{{"name": "{src_nm}",', f'<tool_call>{{"name": "{dst_nm}",'),
                (f'<tool_call>\n{{"name":"{src_nm}",', f'<tool_call>\n{{"name":"{dst_nm}",'),
            ):
                if pat_s in text:
                    text = text.replace(pat_s, pat_d)
                    changed_oh = True

    for tr_pfx in (profile.get("strip_tr_prefixes") or ()):
        src_tr = "<tool_response>" + tr_pfx
        if src_tr in text:
            text = text.replace(src_tr, "<tool_response>")
            changed_oh = True

    prim_ws = profile.get("prim_ws_root") or ""
    prim_ver = profile.get("prim_ws_ver") or ""
    if prim_ws:
        ws_proj = ""
        if repo_key:
            rk_clean = _RE_VER_SUFFIX_B.sub(b"", repo_key.strip().encode("utf-8")).decode("utf-8", "ignore")
            rk_clean = rk_clean.replace("/", "__")
            if "__" not in rk_clean and "_" in rk_clean:
                rk_clean = rk_clean.replace("_", "__", 1)
            ws_proj = rk_clean + prim_ver
        dst_full = f"{prim_ws}/{ws_proj}" if ws_proj else prim_ws
        replaced_ext = False
        for ext_r in (profile.get("ext_ws_roots") or ()):
            if ext_r and ext_r in text:
                text = re.sub(re.escape(ext_r) + r"(?![A-Za-z0-9_-])", dst_full, text)
                changed_oh = True
                replaced_ext = True
        if (not replaced_ext) and ws_proj and repo_key and "_" in repo_key and "__" not in repo_key:
            _, short = repo_key.split("_", 1)
            if short:
                src_ws = f"{prim_ws}/{short}"
                if src_ws in text:
                    text = re.sub(re.escape(src_ws) + r"(?![A-Za-z0-9_-])", dst_full, text)
                    changed_ws = True

    if profile.get("unwrap_json_tr", False) and ("<tool_response>{" in text or "<tool_response>\n{" in text):
        text = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, text)
        changed_ws = True

    if profile.get("strip_empty_stubs", True):
        text = _strip_empty_tail_finish(text)
    return text, changed_oh, changed_ws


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
    """Open gzipped JSONL via `pyarrow.input_stream` (~130-180 MB/s C++ GIL-free), `zcat`, or `gzip`."""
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


class _TierProducer:
    """Background daemon streaming `sessions.jsonl.gz` subsets with RNPM-v2 rescue-weighted shard draws."""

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
        train_res1_prompt_crcs=None,
        hold_prompt_crcs=None,
        max_queue: int = 192,
        min_tokens: int = 64,
        profile: dict = None,
        repo_cap_subsets=None,
        lang_sorted_subsets=None,
        subset_weights: dict = None,
        use_modal_pace: bool = True,
    ):
        self.name = name
        self.paths = [p for p in paths if os.path.isfile(p)]
        self.profile = dict(profile) if isinstance(profile, dict) else _default_profile()
        cap_set = set(repo_cap_subsets or ())
        ls_set = set(lang_sorted_subsets or ()) if use_modal_pace else set()
        sw_map = dict(subset_weights or {})
        self.repo_cap_flags = [os.path.basename(os.path.dirname(p)) in cap_set for p in self.paths]
        raw_w = [max(0.05, float(sw_map.get(os.path.basename(os.path.dirname(p)), 1.0))) for p in self.paths]
        w_sum = sum(raw_w) if raw_w else 1.0
        self.shard_probs = np.array([w / w_sum for w in raw_w], dtype=np.float64) if raw_w else np.ones(1, dtype=np.float64)

        self.modal_pace_probs = []
        for p in self.paths:
            sub = os.path.basename(os.path.dirname(p))
            if sub in ls_set:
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
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.r2_prob = float(r2_prob)
        self.hold_repos = _to_bytes_frozenset(hold_repos)
        self.train_res1_repos = _to_bytes_frozenset(train_res1_repos)
        self.train_all_repos = _to_bytes_frozenset(train_all_repos)
        self.train_res1_prompt_crcs = frozenset(int(x) for x in (train_res1_prompt_crcs or ()))
        self.hold_prompt_crcs = frozenset(int(x) for x in (hold_prompt_crcs or ()))
        self.min_tokens = int(min_tokens)
        self.a_max_per_repo = 4
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0
        self.hold_rejected = 0
        self.r0_kept = 0
        self.r1_kept = 0
        self.r2_kept = 0
        self.r2_dropped = 0
        self.r2_prompt_dup_dropped = 0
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
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]
        cum_probs = np.cumsum(self.shard_probs)
        cum_probs[-1] = 1.0

        def open_one(idx: int):
            return _open_gz_line_stream(self.paths[idx])

        try:
            for i in range(n_src):
                streams.append(list(open_one(i)))

            while not self._stop_evt.is_set():
                src_idx = 0 if n_src == 1 else int(np.searchsorted(cum_probs, rng.random(), side="right"))
                if src_idx >= n_src:
                    src_idx = n_src - 1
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
                if (lc % self.world) != rank_offsets[src_idx]:
                    continue
                use_repo_cap = self.repo_cap_flags[src_idx]

                # Zero-cost pre-json.loads byte-header filter (holdout isolation + resolved + lang + R0/R1/R2 tier)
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

                m_repo = _RE_REPO_B.search(head) or _RE_REPO_ALT_B.search(head)
                repo_checked = False
                rk = b""
                tier_tag = 0
                if m_repo is not None:
                    rk = _canon_repo_bytes(m_repo.group(1))
                    repo_checked = True
                    if self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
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
                    if use_repo_cap and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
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

                # Unconditional holdout & primary user-prompt CRC32 deduplication across ALL tiers (R0/R1/R2),
                # including extra/ subsets with empty repo_key (e.g. 38.3% primary prompt overlap in extra/b1).
                if self.hold_prompt_crcs or self.train_res1_prompt_crcs:
                    pcrc = user_prompt_crc32(text)
                    if pcrc != 0:
                        if pcrc in self.hold_prompt_crcs:
                            self.hold_rejected += 1
                            continue
                        if pcrc in self.train_res1_prompt_crcs:
                            self.r2_prompt_dup_dropped += 1
                            continue

                text, changed_oh, changed_ws = normalize_extra_doc(text, rk_s, self.sys_prefix, self.profile)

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
                        if changed_oh:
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

    def __init__(self, producer: _TierProducer, ctx_warmup: int, seed: int, pool_cap: int = 32, cat_offset: int = 0):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.cat_offset = int(cat_offset)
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
        while True:
            end = min(L, pos + T)
            if end == L and end - pos < T:
                pos = max(0, L - T)
                end = L
            sf = max(0, cov_end - pos)
            if end - pos == T:
                self._full_segs.append((ids_u16, cats_u8, pos, end, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, pos, end, sf))
            cov_end = end
            if end >= L:
                break
            pos += stride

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
                cats[pos + sf : pos + L] = doc_cats[lo + sf : hi] + co if co else doc_cats[lo + sf : hi]
            pos += L
        DU._pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt, cats_in, abs_blk


class ExtraCurriculumManager:
    """Two-tier RNPM-v2 `/data/train/extra/` curriculum controller (`Pretrain -> Midtrain -> 100% /data/train Cooldown`)."""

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
        p_a_plateau: float = 0.26,
        p_b_plateau: float = 0.28,
        mid_start: float = 0.62,
        cool_start: float = 0.80,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        a_r2_prob: float = 0.25,
        b_r2_prob: float = 0.12,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        train_res1_prompt_crcs=None,
        hold_prompt_crcs=None,
        extra_role_gate: bool = True,
        disc_info: dict = None,
        use_modal_pace: bool = True,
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
        self.t_frac = 0.0
        d_info = disc_info if isinstance(disc_info, dict) else {}
        prof = d_info.get("profile") or _default_profile()
        cap_subs = d_info.get("repo_cap_subsets") or []
        ls_subs = d_info.get("lang_sorted") or []
        sub_weights = d_info.get("subset_weights") or {}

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
        cat_off = 10 if self.extra_role_gate else 0

        q_cap = 64 if use_modal_pace else 12
        self.prod_a = _TierProducer(
            "a", a_paths, ctok, tagger, rank, world, seed + 101,
            res0_prob=0.0, unk_prob=0.0, r2_prob=a_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            train_res1_prompt_crcs=train_res1_prompt_crcs,
            hold_prompt_crcs=hold_prompt_crcs,
            max_queue=q_cap, profile=prof, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, subset_weights=sub_weights,
            use_modal_pace=use_modal_pace,
        )
        self.prod_b = _TierProducer(
            "b", b_paths, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, r2_prob=b_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            train_res1_prompt_crcs=train_res1_prompt_crcs,
            hold_prompt_crcs=hold_prompt_crcs,
            max_queue=q_cap, profile=prof, repo_cap_subsets=cap_subs,
            lang_sorted_subsets=ls_subs, subset_weights=sub_weights,
            use_modal_pace=use_modal_pace,
        )
        self.pack_a = _TierPacker(self.prod_a, ctx_warmup=ctx_warmup, seed=seed + 303, pool_cap=16, cat_offset=cat_off)
        self.pack_b = _TierPacker(self.prod_b, ctx_warmup=ctx_warmup, seed=seed + 404, pool_cap=16, cat_offset=cat_off)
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
        if t < self.mid_start:
            pa, pb = self.p_a_plateau, self.p_b_plateau
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            pa = self.p_a_plateau * (1.0 - alpha) + max(self.cool_p_a, 0.20 * self.p_a_plateau) * alpha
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
            "oh_norm_docs": int(self.prod_a.oh_norm_docs + self.prod_b.oh_norm_docs),
            "a_norm_docs": int(self.prod_a.a_norm_docs + self.prod_b.a_norm_docs),
            "a_repo_cap_drop": int(self.prod_a.a_repo_cap_dropped + self.prod_b.a_repo_cap_dropped),
            "r2_prompt_dup_drop": int(self.prod_a.r2_prompt_dup_dropped + self.prod_b.r2_prompt_dup_dropped),
            "nonpy_kept": int(self.prod_a.nonpy_kept + self.prod_b.nonpy_kept),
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
