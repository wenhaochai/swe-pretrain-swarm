#!/usr/bin/env python3
"""Zero-GPU-idle background streamer/tokenizer for /data/train/extra/.

Launched as an independent subprocess on rank 0 (no fork() after CUDA/NCCL init,
no GIL contention with GPU training ranks). Decompresses /data/train/extra/<sub >/sessions.jsonl.gz,
applies curated <think> and resolved filters, encodes with the freshly fitted CopyTikTok,
pre-tags with ToolArgsTokenTagger, and atomically publishes read-only mmap shards:
  t{tier}_{idx:04d}.tok.u16
  t{tier}_{idx:04d}.cat.u8
  t{tier}_{idx:04d}.off.npy
  t{tier}_{idx:04d}.ready.json  (atomic os.replace)
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

# Ensure local submission modules import cleanly
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from model import CopyTikTok  # noqa: E402
from train import ToolArgsTokenTagger  # noqa: E402


_RE_SYS = re.compile(r"<\|start_header_id\|>system<\|end_header_id\|>\n(.*?)<\|eot_id\|>", re.S)
_RE_TC = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_RE_TR = re.compile(r"<tool_response>(\n?)(.*?)</tool_response>", re.S)
_RE_TR_HDR = re.compile(r"^([A-Z][A-Z0-9_ ]{2,24}:\n)")
_RE_EXT = re.compile(r"\.([a-z0-9]{1,5})(?=[\"\'\s,:/\\])")
_CHR4_BINS = 2048


def _iter_jsonl_gz_head(path: str, max_lines: int) -> Iterator[bytes]:
    """Read at most `max_lines` lines from a .jsonl.gz using small chunks (fast profiling)."""
    n = 0
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip") as s:
            rem = b""
            while n < max_lines:
                buf = s.read(256 << 10)
                if not buf:
                    break
                rem += buf
                parts = rem.split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    if ln:
                        yield ln
                        n += 1
                        if n >= max_lines:
                            return
            if rem and n < max_lines:
                yield rem
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                yield ln
                n += 1
                if n >= max_lines:
                    return


def _profile_jsonl_gz(path: str, max_docs: int = 24, res1_prefer: bool = False) -> Dict:
    """Fast runtime empirical profile of a sessions.jsonl.gz (zero hardcoded names/prompts)."""
    n_seen = 0
    n_used = 0
    n_think = 0
    n_res1 = 0
    sys_hashes = set()
    sys_body_counts: Counter = Counter()
    sys_bodies: Dict[str, str] = {}
    tool_counts: Counter = Counter()
    tool_arg_keys: Dict[str, Counter] = {}
    last_tool_counts: Counter = Counter()
    ext_counts: Counter = Counter()
    chr4 = np.zeros(_CHR4_BINS, dtype=np.float64)
    n_tr = 0
    n_tr_nl = 0
    n_tr_json = 0
    tr_json_key_chars: Counter = Counter()
    tr_hdr_counts: Counter = Counter()
    fallback_docs = []

    def _accum_doc(txt: str):
        nonlocal n_think, n_tr, n_tr_nl, n_tr_json
        if "<think>" in txt:
            n_think += 1
        m_sys = _RE_SYS.search(txt[:24000])
        if m_sys:
            sb = m_sys.group(1)
            sh = hashlib.sha1(sb.encode("utf-8", "ignore")).hexdigest()[:16]
            sys_hashes.add(sh)
            sys_body_counts[sh] += 1
            if sh not in sys_bodies:
                sys_bodies[sh] = sb
        doc_tools: List[str] = []
        for m_tc in _RE_TC.finditer(txt):
            body = m_tc.group(1)
            for em in _RE_EXT.finditer(body[:512]):
                ext_counts[em.group(1)] += 1
            try:
                tc = json.loads(body)
                nm = str(tc.get("name", ""))
                args_val = tc.get("arguments", "")
                if isinstance(args_val, str) and args_val.strip().startswith("{"):
                    try:
                        args_val = json.loads(args_val)
                    except Exception:
                        pass
                if nm:
                    tool_counts[nm] += 1
                    doc_tools.append(nm)
                    if isinstance(args_val, dict) and args_val:
                        kc = tool_arg_keys.setdefault(nm, Counter())
                        for ak in args_val.keys():
                            kc[str(ak)] += 1
                ab = (json.dumps(args_val, sort_keys=True) if isinstance(args_val, dict) else str(args_val)).encode("utf-8", "ignore")
            except Exception:
                ab = body.encode("utf-8", "ignore")
            n_ab = min(len(ab), 1024)
            for j in range(0, max(0, n_ab - 3), 4):
                chr4[zlib.crc32(ab[j:j + 4]) & (_CHR4_BINS - 1)] += 1.0
        if len(doc_tools) >= 2:
            last_tool_counts[doc_tools[-1]] += 1
        if n_tr < 64:
            for m_tr in _RE_TR.finditer(txt):
                n_tr += 1
                if m_tr.group(1) == "\n":
                    n_tr_nl += 1
                tr_body = m_tr.group(2)
                tr_strip = tr_body.strip()
                if tr_strip.startswith("{") and tr_strip.endswith("}"):
                    try:
                        d_tr = json.loads(tr_strip)
                        if isinstance(d_tr, dict):
                            str_fields = [(k, len(v)) for k, v in d_tr.items() if isinstance(v, str)]
                            if str_fields:
                                n_tr_json += 1
                                for k_f, l_f in str_fields:
                                    tr_json_key_chars[k_f] += max(1, l_f)
                    except Exception:
                        pass
                else:
                    mh = _RE_TR_HDR.match(tr_body)
                    if mh:
                        tr_hdr_counts[mh.group(1)] += 1
                if n_tr >= 64:
                    break

    max_lines = max_docs * 3
    for raw in _iter_jsonl_gz_head(path, max_lines=max_lines):
        n_seen += 1
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        txt = obj.get("text")
        if not isinstance(txt, str) or len(txt) < 128:
            continue
        res = obj.get("resolved", -1)
        try:
            res_i = int(res) if res is not None else -1
        except Exception:
            res_i = -1
        if res_i == 1:
            n_res1 += 1
        if res1_prefer and res_i != 1:
            if len(fallback_docs) < max_docs:
                fallback_docs.append(txt)
            continue
        n_used += 1
        _accum_doc(txt)
        if n_used >= max_docs:
            break

    if n_used == 0 and fallback_docs:
        for txt in fallback_docs[:max_docs]:
            n_used += 1
            _accum_doc(txt)

    tot_tools = sum(tool_counts.values())
    tool_dist = {k: v / tot_tools for k, v in tool_counts.items()} if tot_tools > 0 else {}
    tot_last = sum(last_tool_counts.values())
    last_tool_dist = {k: v / tot_last for k, v in last_tool_counts.items()} if tot_last >= 4 else {}
    tot_ext = sum(ext_counts.values())
    ext_ent = 0.0
    if tot_ext > 0:
        for v in ext_counts.values():
            p = v / tot_ext
            ext_ent -= p * math.log2(max(p, 1e-12))
    c_sum = float(chr4.sum())
    chr4_dist = (chr4 + 1e-6) / (c_sum + 1e-6 * _CHR4_BINS) if c_sum > 0 else (np.ones(_CHR4_BINS) / _CHR4_BINS)
    json_tr_rate = (n_tr_json / n_tr) if n_tr >= 4 else 0.0
    json_tr_key = tr_json_key_chars.most_common(1)[0][0] if (json_tr_rate >= 0.70 and tr_json_key_chars) else ""
    dom_hdr = ""
    dom_hdr_rate = 0.0
    if n_tr >= 4 and tr_hdr_counts:
        hk, hv = tr_hdr_counts.most_common(1)[0]
        if hv / n_tr >= 0.75:
            dom_hdr = hk
            dom_hdr_rate = hv / n_tr
    dom_sys_body = ""
    if n_used >= 4 and sys_body_counts:
        sk, sv = sys_body_counts.most_common(1)[0]
        if sv / n_used >= 0.50:
            dom_sys_body = sys_bodies.get(sk, "")
    arg_key_sets: Dict[str, set] = {}
    for t_nm, kc in tool_arg_keys.items():
        tot_tc = max(1, tool_counts.get(t_nm, 1))
        ks = {k for k, cnt in kc.items() if cnt / tot_tc >= 0.25}
        if ks:
            arg_key_sets[t_nm] = ks
    return {
        "n_seen": n_seen,
        "n_used": n_used,
        "think_rate": (n_think / n_used) if n_used > 0 else 0.0,
        "res1_rate": (n_res1 / n_seen) if n_seen > 0 else 0.0,
        "sys_hashes": sys_hashes,
        "dom_sys_body": dom_sys_body,
        "tool_dist": tool_dist,
        "arg_key_sets": arg_key_sets,
        "last_tool_dist": last_tool_dist,
        "chr4_dist": chr4_dist,
        "has_tools": tot_tools > 0,
        "ext_entropy": ext_ent,
        "tr_nl_rate": (n_tr_nl / n_tr) if n_tr > 0 else 1.0,
        "json_tr_rate": json_tr_rate,
        "json_tr_key": json_tr_key,
        "dom_tr_hdr": dom_hdr,
        "dom_tr_hdr_rate": dom_hdr_rate,
    }


def _js_div_arrays(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log2(np.maximum(p, 1e-12) / np.maximum(m, 1e-12))))
    kl_qm = float(np.sum(q * np.log2(np.maximum(q, 1e-12) / np.maximum(m, 1e-12))))
    return 0.5 * (kl_pm + kl_qm)


def _js_div_dicts(p: Dict[str, float], q: Dict[str, float]) -> float:
    keys = set(p.keys()) | set(q.keys())
    if not keys:
        return 1.0
    eps = 1e-9
    pa = np.array([p.get(k, 0.0) + eps for k in keys], dtype=np.float64)
    qa = np.array([q.get(k, 0.0) + eps for k in keys], dtype=np.float64)
    pa /= pa.sum()
    qa /= qa.sum()
    return _js_div_arrays(pa, qa)


def _infer_tool_alias(
    src_tools: Dict[str, float],
    tgt_tools: Dict[str, float],
    src_arg_keys: Optional[Dict[str, set]] = None,
    tgt_arg_keys: Optional[Dict[str, set]] = None,
    extra_norm_v3: bool = False,
) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
    """Discover clean 1-to-1 token-boundary or non-empty schema tool aliases dynamically (0 hardcoded names)."""
    min_share = 0.08 if extra_norm_v3 else 0.12
    unmatched_src = [k for k, v in src_tools.items() if v >= min_share and tgt_tools.get(k, 0.0) < 0.02]
    unmatched_tgt = [k for k, v in tgt_tools.items() if v >= min_share and src_tools.get(k, 0.0) < 0.02]
    pairs: List[Tuple[str, str]] = []
    used_src = set()
    used_tgt = set()
    for ks in unmatched_src:
        ps = set(ks.lower().split("_"))
        cands = [
            kt for kt in unmatched_tgt
            if kt not in used_tgt and (ks.lower() in kt.lower().split("_") or kt.lower() in ps)
        ]
        if len(cands) == 1:
            pairs.append((ks, cands[0]))
            used_src.add(ks)
            used_tgt.add(cands[0])
    # Pass 2 (v3): 1-to-1 non-empty argument-key Jaccard match (never merges empty-arg tools like submit -> finish)
    if extra_norm_v3 and src_arg_keys and tgt_arg_keys:
        for ks in unmatched_src:
            if ks in used_src:
                continue
            sk = src_arg_keys.get(ks)
            if not sk:
                continue
            cands = []
            for kt in unmatched_tgt:
                if kt in used_tgt:
                    continue
                tk = tgt_arg_keys.get(kt)
                if not tk:
                    continue
                jacc = len(sk & tk) / max(1, len(sk | tk))
                if jacc >= 0.80:
                    cands.append(kt)
            if len(cands) == 1:
                pairs.append((ks, cands[0]))
                used_src.add(ks)
                used_tgt.add(cands[0])
    if not pairs:
        return src_tools, []
    rmap = dict(pairs)
    aliased: Dict[str, float] = {}
    for k, v in src_tools.items():
        nk = rmap.get(k, k)
        aliased[nk] = aliased.get(nk, 0.0) + v
    rules: List[Tuple[str, str]] = []
    for ks, kt in pairs:
        rules.append((f'"name": "{ks}"', f'"name": "{kt}"'))
        rules.append((f'"name":"{ks}"', f'"name":"{kt}"'))
    return aliased, rules


def _normalize_extra_text(txt: str, spec: Dict) -> str:
    """Apply runtime-discovered schema harmonization rules to an extra session text."""
    swap_sb = spec.get("swap_sys_body", "")
    if swap_sb and "<|start_header_id|>system<|end_header_id|>\n" in txt:
        rep_sys = f"<|start_header_id|>system<|end_header_id|>\n{swap_sb}<|eot_id|>"
        txt = _RE_SYS.sub(lambda _: rep_sys, txt, count=1)
    for _old, _new in spec.get("alias_rules", ()):
        if _old in txt:
            txt = txt.replace(_old, _new)
    jkey = spec.get("json_tr_key", "")
    tr_nl = spec.get("tgt_tr_nl", True)
    if jkey and "<tool_response>" in txt:
        open_tag = "<tool_response>\n" if tr_nl else "<tool_response>"
        close_tag = "\n</tool_response>" if tr_nl else "</tool_response>"

        def _unwrap_m(m: re.Match) -> str:
            raw_b = m.group(2)
            st = raw_b.strip()
            if not (st.startswith("{") and st.endswith("}")):
                return m.group(0)
            try:
                d = json.loads(st)
                if not isinstance(d, dict) or jkey not in d or not isinstance(d[jkey], str):
                    return m.group(0)
                val = d[jkey]
                return f"{open_tag}{val.rstrip()}{close_tag}" if tr_nl else f"{open_tag}{val}{close_tag}"
            except Exception:
                return m.group(0)

        txt = _RE_TR.sub(_unwrap_m, txt)
    hdr_strip = spec.get("strip_tr_hdr", "")
    if hdr_strip and hdr_strip in txt:
        rep_tag = "<tool_response>\n" if tr_nl else "<tool_response>"
        txt = txt.replace(f"<tool_response>\n{hdr_strip}", rep_tag)
        txt = txt.replace(f"<tool_response>{hdr_strip}", rep_tag)
    return txt


def _discover_extra_tiers(
    primary_jsonl: str,
    extra_root: str,
    naive_mode: bool = False,
    extra_norm_v3: bool = False,
) -> Tuple[List[str], List[str], Dict[str, Dict]]:
    """Runtime §1.2-compliant DSIR discovery of compatible extra/ sub-corpora (0 hardcoded names)."""
    t0 = time.perf_counter()
    if not os.path.isdir(extra_root) or not os.path.isfile(primary_jsonl):
        return [], [], {}
    tgt = _profile_jsonl_gz(primary_jsonl, max_docs=64 if extra_norm_v3 else 96, res1_prefer=True)
    if tgt["n_used"] == 0:
        return [], [], {}

    cand_dirs = sorted(
        d for d in os.listdir(extra_root)
        if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
    )
    if not cand_dirs:
        return [], [], {}

    n_doc_sub = 24 if extra_norm_v3 else 40

    def _prof_one(d_name: str) -> Tuple[str, Dict]:
        p = os.path.join(extra_root, d_name, "sessions.jsonl.gz")
        return d_name, _profile_jsonl_gz(p, max_docs=n_doc_sub, res1_prefer=not naive_mode)

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(cand_dirs)))) as ex:
        prof_list = list(ex.map(_prof_one, cand_dirs))

    tgt_tr_nl = tgt.get("tr_nl_rate", 1.0) >= 0.50
    tgt_is_json_tr = tgt.get("json_tr_rate", 0.0) >= 0.30
    tgt_dom_hdr = tgt.get("dom_tr_hdr", "")
    tgt_dom_sys_body = tgt.get("dom_sys_body", "")
    major_tgt_tools = [k for k, p in tgt["tool_dist"].items() if p >= 0.10]

    scored = []
    norm_specs: Dict[str, Dict] = {}
    for d, prof in prof_list:
        if prof["n_used"] == 0 or not prof["has_tools"]:
            continue
        td_raw = prof["tool_dist"]
        td = td_raw
        src_in_tgt = sum(v for k, v in td_raw.items() if tgt["tool_dist"].get(k, 0.0) >= 0.01)
        overlap = sum(min(tgt["tool_dist"].get(k, 0.0), v) for k, v in td.items())
        sub_rules: List[Tuple[str, str]] = []
        min_ov_try = 0.0 if extra_norm_v3 else 0.10
        if (not naive_mode) and min_ov_try <= overlap < 0.70:
            td_al, cand_rules = _infer_tool_alias(
                td,
                tgt["tool_dist"],
                src_arg_keys=prof.get("arg_key_sets"),
                tgt_arg_keys=tgt.get("arg_key_sets"),
                extra_norm_v3=extra_norm_v3,
            )
            if cand_rules:
                ov_al = sum(min(tgt["tool_dist"].get(k, 0.0), v) for k, v in td_al.items())
                if ov_al >= 0.65 and ov_al > overlap + 0.15:
                    td = td_al
                    overlap = ov_al
                    sub_rules = cand_rules
        if overlap < 0.35:
            continue
        if (not naive_mode) and extra_norm_v3 and len(major_tgt_tools) >= 2:
            # Require every major target tool (share >= 0.10) to have >= 0.05 subset support (drops single-tool subsets dynamically)
            if any(td.get(mk, 0.0) < 0.05 for mk in major_tgt_tools):
                continue
        if (not naive_mode) and tgt["think_rate"] >= 0.5 and prof["think_rate"] < 0.25 * tgt["think_rate"]:
            continue
        js_chr4 = _js_div_arrays(prof["chr4_dist"], tgt["chr4_dist"])
        js_tool = _js_div_dicts(td, tgt["tool_dist"])
        js_comb = 0.65 * js_chr4 + 0.35 * js_tool
        if (not naive_mode) and js_comb > (0.125 if extra_norm_v3 else 0.16):
            continue
        sys_exact = bool(prof["sys_hashes"] & tgt["sys_hashes"])
        aliased_in_tgt = sum(v for k, v in td.items() if tgt["tool_dist"].get(k, 0.0) >= 0.01)

        json_tr_key = ""
        strip_tr_hdr = ""
        swap_sys_body = ""
        if extra_norm_v3 and (not naive_mode):
            if (not tgt_is_json_tr) and prof.get("json_tr_key"):
                json_tr_key = str(prof["json_tr_key"])
            if prof.get("dom_tr_hdr") and prof["dom_tr_hdr"] != tgt_dom_hdr:
                strip_tr_hdr = str(prof["dom_tr_hdr"])
            if (not sys_exact) and tgt_dom_sys_body and aliased_in_tgt >= 0.95:
                swap_sys_body = tgt_dom_sys_body

        if sub_rules or json_tr_key or strip_tr_hdr or swap_sys_body:
            norm_specs[d] = {
                "alias_rules": sub_rules,
                "json_tr_key": json_tr_key,
                "strip_tr_hdr": strip_tr_hdr,
                "swap_sys_body": swap_sys_body,
                "tgt_tr_nl": tgt_tr_nl,
            }
        native_compat = (
            sys_exact
            or (
                extra_norm_v3
                and (not sub_rules)
                and (not json_tr_key)
                and (not strip_tr_hdr)
                and src_in_tgt >= 0.95
                and js_comb <= 0.125
            )
        )
        scored.append({
            "name": d,
            "js": js_comb,
            "js_chr4": js_chr4,
            "js_tool": js_tool,
            "overlap": overlap,
            "src_in_tgt": src_in_tgt,
            "think": prof["think_rate"],
            "res1": prof["res1_rate"],
            "sys_exact": sys_exact,
            "sys_swap": bool(swap_sys_body),
            "native_compat": native_compat,
            "aliased": bool(sub_rules),
            "json_tr": bool(json_tr_key),
            "strip_hdr": bool(strip_tr_hdr),
            "ext_entropy": prof["ext_entropy"],
        })

    dt = time.perf_counter() - t0
    if not scored:
        print(f"[extra_discover] 0 compatible subsets found under {extra_root} in {dt:.2f}s", flush=True)
        return [], [], {}

    if naive_mode:
        t0_subs = [s["name"] for s in scored]
        print(f"[extra_discover naive] {len(t0_subs)} subsets in {dt:.2f}s: {t0_subs}", flush=True)
        return t0_subs, [], {}

    scored.sort(key=lambda s: (0 if s["native_compat"] else 1, s["js"]))
    # Tier-0: zero-repair native-tool-schema subsets (exact sys + 100% target-tool subsets like multilingual `a`);
    # Tier-1: schema-harmonized multi-tool subsets (annealed to 0 first before WSD cooldown).
    exact = [s for s in scored if s["native_compat"] and not s["aliased"]]
    non_exact = [s for s in scored if not (s["native_compat"] and not s["aliased"])]
    if exact and non_exact:
        t0_list = exact
        t1_list = non_exact
    else:
        k0 = max(1, (len(scored) + 1) // 2)
        t0_list = scored[:k0]
        t1_list = scored[k0:]
    # Lead each round-robin pool with highest extension-entropy (multilingual) subsets, breaking ties by lowest JS divergence
    t0_list.sort(key=lambda s: (-round(s["ext_entropy"], 1), s["js"]))
    t1_list.sort(key=lambda s: (int(s["aliased"] or s["json_tr"] or s["strip_hdr"]), -round(s["ext_entropy"], 1), s["js"]))

    summary = ", ".join(
        f"{s['name']}(js={s['js']:.3f},ov={s['overlap']:.2f},sit={s['src_in_tgt']:.2f},th={s['think']:.2f},"
        f"sys={int(s['sys_exact'])},swp={int(s['sys_swap'])},al={int(s['aliased'])},jtr={int(s['json_tr'])},"
        f"hdr={int(s['strip_hdr'])},Hext={s['ext_entropy']:.2f})"
        for s in scored
    )
    t0_subs = [s["name"] for s in t0_list]
    t1_subs = [s["name"] for s in t1_list]
    print(
        f"[extra_discover curated v3={int(extra_norm_v3)}] {dt:.2f}s t0={t0_subs} t1={t1_subs} "
        f"norm={list(norm_specs.keys())} | {summary}",
        flush=True,
    )
    return t0_subs, t1_subs, norm_specs


def _iter_jsonl_gz(path: str, stop_file: str) -> Iterator[bytes]:
    """Fast streaming line reader using pyarrow C++ gzip (fallback to stdlib gzip)."""
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip") as s:
            rem = b""
            while not (stop_file and os.path.exists(stop_file)):
                buf = s.read(8 << 20)
                if not buf:
                    break
                rem += buf
                parts = rem.split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    if ln:
                        yield ln
            if rem and not (stop_file and os.path.exists(stop_file)):
                yield rem
        return
    except Exception:
        pass
    with gzip.open(path, "rb") as f:
        for ln in f:
            if stop_file and os.path.exists(stop_file):
                break
            ln = ln.strip()
            if ln:
                yield ln


_HOLD_SKIP = ("__HOLD_SKIP__", -1)
_R2_SKIP = ("__R2_SKIP__", -2)
_RE_REPO_VER = re.compile(r"__\d+(?:\.\d+)*$")


def _canon_repo_key(s: str) -> str:
    """Canonicalize repo keys across `/data/train` (`org/repo`), workspace (`org__repo__1.0`), and `extra/` (`org_repo`)."""
    s = str(s or "").strip().lower()
    if not s:
        return ""
    s = _RE_REPO_VER.sub("", s)
    s = s.replace("/", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


def _canon_repo_bytes(b: bytes) -> bytes:
    """Fast canonicalization of ASCII/UTF-8 repo_key header bytes matching `_canon_repo_key`."""
    b = b.strip().lower()
    if not b:
        return b""
    if b"__" in b or b"/" in b:
        return _canon_repo_key(b.decode("utf-8", errors="ignore")).encode("utf-8")
    return b


def _extract_repo_key_fast(hdr: bytes) -> Optional[bytes]:
    """Fast pre-JSON extraction of canonical `repo_key`/`repo` bytes from the JSON header before `"text":`."""
    pos = hdr.find(b'"repo_key"')
    key_len = 10
    if pos < 0:
        pos = hdr.find(b'"repo"')
        key_len = 6
        if pos < 0:
            return None
    colon = hdr.find(b":", pos + key_len)
    if colon < 0:
        return None
    q1 = hdr.find(b'"', colon + 1)
    if q1 < 0:
        return None
    q2 = hdr.find(b'"', q1 + 1)
    if q2 < 0:
        return None
    return _canon_repo_bytes(hdr[q1 + 1:q2])


def _parse_and_filter_line(
    raw: bytes,
    require_think: bool,
    res1_only: bool,
    hold_repos: Optional[set] = None,
    hold_repo_bytes: Optional[set] = None,
    r2_repos: Optional[set] = None,
    r2_repo_bytes: Optional[set] = None,
    r2_keep_u32: int = 0x1_0000_0000,
    min_chars: int = 256,
) -> Optional[Tuple[str, int]]:
    """Fast pre-filter before full JSON decode; returns (text, resolved), _HOLD_SKIP, _R2_SKIP, or None."""
    hdr_pos = raw.find(b'"text":')
    if (hold_repo_bytes or r2_repo_bytes) and hdr_pos > 0:
        rk_b = _extract_repo_key_fast(raw[:hdr_pos])
        if rk_b:
            if hold_repo_bytes and rk_b in hold_repo_bytes:
                return _HOLD_SKIP
            if r2_repo_bytes and r2_keep_u32 < 0x1_0000_0000 and rk_b in r2_repo_bytes:
                if (zlib.crc32(raw[: min(len(raw), 512)]) & 0xFFFF_FFFF) >= r2_keep_u32:
                    return _R2_SKIP
    if require_think and (b"<think>" not in raw):
        return None
    if res1_only and hdr_pos > 0:
        # Fast reject before json.loads when resolved is clearly 0 or -1
        hdr = raw[:hdr_pos]
        if b'"resolved": 0' in hdr or b'"resolved":0' in hdr or b'"resolved": -1' in hdr or b'"resolved":-1' in hdr:
            return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if hold_repos or (r2_repos and r2_keep_u32 < 0x1_0000_0000):
        rk = _canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
        if rk:
            if hold_repos and rk in hold_repos:
                return _HOLD_SKIP
            if r2_repos and r2_keep_u32 < 0x1_0000_0000 and rk in r2_repos:
                if (zlib.crc32(raw[: min(len(raw), 512)]) & 0xFFFF_FFFF) >= r2_keep_u32:
                    return _R2_SKIP
    res = obj.get("resolved", -1)
    try:
        res_i = int(res) if res is not None else -1
    except Exception:
        res_i = -1
    if res1_only and res_i != 1:
        return None
    txt = obj.get("text")
    if not isinstance(txt, str) or len(txt) < min_chars:
        return None
    if require_think and ("<think>" not in txt):
        return None
    return txt, res_i


class _RoundRobinSubsetReader:
    """Streams subsets sequentially or round-robin in blocks of `rr_docs` docs."""

    def __init__(self, extra_root: str, subsets: List[str], stop_file: str, round_robin: bool, rr_docs: int = 256):
        self.extra_root = extra_root
        self.subsets = [s for s in subsets if s]
        self.stop_file = stop_file
        self.round_robin = bool(round_robin)
        self.rr_docs = max(16, int(rr_docs))

    def __iter__(self) -> Iterator[Tuple[str, bytes]]:
        paths = []
        for s in self.subsets:
            p = os.path.join(self.extra_root, s, "sessions.jsonl.gz")
            if os.path.isfile(p):
                paths.append((s, p))
        if not paths:
            return
        if not self.round_robin or len(paths) == 1:
            for s, p in paths:
                for raw in _iter_jsonl_gz(p, self.stop_file):
                    yield s, raw
            return
        iters = [(s, iter(_iter_jsonl_gz(p, self.stop_file))) for s, p in paths]
        while iters and not os.path.exists(self.stop_file):
            next_iters = []
            for s, it in iters:
                alive = True
                for _ in range(self.rr_docs):
                    if os.path.exists(self.stop_file):
                        alive = False
                        break
                    try:
                        yield s, next(it)
                    except StopIteration:
                        alive = False
                        break
                if alive:
                    next_iters.append((s, it))
            iters = next_iters


def _run_tier_stream(
    tier: int,
    subsets: List[str],
    extra_root: str,
    out_dir: str,
    stop_file: str,
    ctok: CopyTikTok,
    tagger: ToolArgsTokenTagger,
    require_think: bool,
    res1_only: bool,
    round_robin: bool,
    enc_threads: int,
    shard_toks: int,
    max_toks: int,
    max_bytes_shared: List[int],
    bytes_lock: threading.Lock,
    max_total_bytes: int,
    hold_repos: Optional[set] = None,
    hold_repo_bytes: Optional[set] = None,
    norm_specs: Optional[Dict[str, Dict]] = None,
    r2_repos: Optional[set] = None,
    r2_repo_bytes: Optional[set] = None,
    r2_keep_u32: int = 0x1_0000_0000,
    mask_empty_args: bool = False,
    batch_docs: int = 48,
):
    if not subsets or max_toks <= 0:
        return
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    t0 = time.perf_counter()
    shard_idx = 0
    tot_toks = 0
    tot_docs = 0
    tot_seen = 0
    tot_kept = 0
    tot_hold_skipped = 0
    tot_r2_skipped = 0

    tok_chunks: List[np.ndarray] = []
    cat_chunks: List[np.ndarray] = []
    off_rows: List[Tuple[int, int]] = []
    cur_pos = 0
    cur_res1 = 0
    cur_subsets = set()

    def _flush_shard() -> bool:
        nonlocal shard_idx, tok_chunks, cat_chunks, off_rows, cur_pos, cur_res1, cur_subsets
        if cur_pos <= 0 or not off_rows:
            return True
        est_b = cur_pos * 3 + len(off_rows) * 16 + 4096
        with bytes_lock:
            if max_bytes_shared[0] + est_b > max_total_bytes:
                return False
            max_bytes_shared[0] += est_b

        prefix = os.path.join(out_dir, f"t{tier}_{shard_idx:04d}")
        tok_arr = np.concatenate(tok_chunks)
        cat_arr = np.concatenate(cat_chunks)
        off_arr = np.asarray(off_rows, dtype=np.int64)

        tok_path = prefix + ".tok.u16"
        cat_path = prefix + ".cat.u8"
        off_path = prefix + ".off.npy"
        tok_arr.tofile(tok_path)
        cat_arr.tofile(cat_path)
        np.save(off_path, off_arr)

        meta = {
            "tier": int(tier),
            "shard_idx": int(shard_idx),
            "prefix": prefix,
            "tok_path": tok_path,
            "cat_path": cat_path,
            "off_path": off_path,
            "n_docs": int(len(off_rows)),
            "n_toks": int(cur_pos),
            "n_res1": int(cur_res1),
            "subsets": sorted(cur_subsets),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        tmp_meta = prefix + ".ready.json.tmp"
        fin_meta = prefix + ".ready.json"
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_meta, fin_meta)

        shard_idx += 1
        tok_chunks = []
        cat_chunks = []
        off_rows = []
        cur_pos = 0
        cur_res1 = 0
        cur_subsets = set()
        return True

    reader = _RoundRobinSubsetReader(extra_root, subsets, stop_file, round_robin=round_robin, rr_docs=16)
    pending_texts: List[str] = []
    pending_res: List[int] = []
    pending_subs: List[str] = []
    hit_cap = False

    def _process_batch() -> bool:
        nonlocal tot_toks, tot_docs, cur_pos, cur_res1, hit_cap
        if not pending_texts:
            return True
        enc_list = ctok.encode_batch(pending_texts, num_threads=enc_threads)
        for ids_raw, res_i, sub_name in zip(enc_list, pending_res, pending_subs):
            n_body = len(ids_raw)
            if n_body < 64:
                continue
            # Assemble [BOS, body..., EOS] matching primary retok format
            n_full = n_body + 2
            ids_full = np.empty(n_full, dtype=np.uint16)
            ids_full[0] = bos_id
            ids_full[1:1 + n_body] = np.asarray(ids_raw, dtype=np.uint16)
            ids_full[1 + n_body] = eos_id

            # Tag exact same way as pretag_corpus_parallel (ids_no_eos = ids_full[:-1], length n_full)
            ids_no_eos = ids_full[:-1].astype(np.int64, copy=False)
            cats_full = tagger.tag_session_slice(ids_no_eos, 0, n_full, mask_empty_args=mask_empty_args)
            if len(cats_full) != n_full:
                tmp_c = np.zeros(n_full, dtype=np.uint8)
                k = min(n_full, len(cats_full))
                tmp_c[:k] = cats_full[:k]
                cats_full = tmp_c

            tok_chunks.append(ids_full)
            cat_chunks.append(cats_full)
            off_rows.append((cur_pos, cur_pos + n_full))
            cur_pos += n_full
            tot_toks += n_full
            tot_docs += 1
            if res_i == 1:
                cur_res1 += 1
            cur_subsets.add(sub_name)

            if cur_pos >= shard_toks:
                if not _flush_shard():
                    hit_cap = True
                    return False
            if tot_toks >= max_toks:
                _flush_shard()
                hit_cap = True
                return False
        pending_texts.clear()
        pending_res.clear()
        pending_subs.clear()
        return True

    for sub_name, raw in reader:
        if os.path.exists(stop_file) or hit_cap:
            break
        tot_seen += 1
        parsed = _parse_and_filter_line(
            raw,
            require_think=require_think,
            res1_only=res1_only,
            hold_repos=hold_repos,
            hold_repo_bytes=hold_repo_bytes,
            r2_repos=r2_repos,
            r2_repo_bytes=r2_repo_bytes,
            r2_keep_u32=r2_keep_u32,
        )
        if parsed is None:
            continue
        if parsed is _HOLD_SKIP:
            tot_hold_skipped += 1
            continue
        if parsed is _R2_SKIP:
            tot_r2_skipped += 1
            continue
        tot_kept += 1
        txt, res_i = parsed
        if norm_specs and sub_name in norm_specs:
            txt = _normalize_extra_text(txt, norm_specs[sub_name])
        pending_texts.append(txt)
        pending_res.append(res_i)
        pending_subs.append(sub_name)
        if len(pending_texts) >= batch_docs:
            if not _process_batch():
                break

    if not hit_cap and not os.path.exists(stop_file):
        _process_batch()
        _flush_shard()

    dt = max(1e-3, time.perf_counter() - t0)
    print(
        f"[extra_worker t{tier}] done in {dt:.1f}s: shards={shard_idx} docs={tot_docs} "
        f"(kept {tot_kept}/{tot_seen}, hold_skip={tot_hold_skipped}, r2_skip={tot_r2_skipped}) "
        f"toks={tot_toks/1e6:.1f}M ({tot_toks/dt/1e6:.2f}M tok/s) subsets={subsets}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok_json", type=str, required=True)
    ap.add_argument("--primary_jsonl", type=str, default="")
    ap.add_argument("--extra_root", type=str, default="")
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--stop_file", type=str, required=True)
    ap.add_argument("--tier0_subsets", type=str, default="auto")
    ap.add_argument("--tier1_subsets", type=str, default="auto")
    ap.add_argument("--t0_require_think", type=int, default=1)
    ap.add_argument("--t0_res1_only", type=int, default=1)
    ap.add_argument("--t0_round_robin", type=int, default=1)
    ap.add_argument("--t1_require_think", type=int, default=1)
    ap.add_argument("--t1_res1_only", type=int, default=1)
    ap.add_argument("--t1_round_robin", type=int, default=1)
    ap.add_argument("--shard_toks_m", type=float, default=18.0)
    ap.add_argument("--max_toks_t0_b", type=float, default=1.35)
    ap.add_argument("--max_toks_t1_b", type=float, default=3.50)
    ap.add_argument("--max_gb", type=float, default=16.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--hold_repos_file", type=str, default="")
    ap.add_argument("--extra_norm_v3", type=int, default=0)
    ap.add_argument("--mask_empty_args", type=int, default=0)
    ap.add_argument("--r2_repos_file", type=str, default="")
    ap.add_argument("--r2_keep", type=float, default=1.0)
    ap.add_argument("--excl_nonsub10", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    try:
        if not args.extra_root or not os.path.isdir(args.extra_root):
            print(f"[extra_worker] extra_root={args.extra_root!r} not found; exiting cleanly", flush=True)
            return
        hold_repos = set()
        if args.hold_repos_file and os.path.isfile(args.hold_repos_file):
            with open(args.hold_repos_file, "r", encoding="utf-8") as fh:
                for ln in fh:
                    rk = _canon_repo_key(ln)
                    if rk:
                        hold_repos.add(rk)
        hold_repo_bytes = {rk.encode("utf-8") for rk in hold_repos} if hold_repos else None

        r2_repos = set()
        r2_keep = max(0.0, min(1.0, float(args.r2_keep)))
        if r2_keep < 0.999999 and args.r2_repos_file and os.path.isfile(args.r2_repos_file):
            with open(args.r2_repos_file, "r", encoding="utf-8") as fh:
                for ln in fh:
                    rk = _canon_repo_key(ln)
                    if rk:
                        r2_repos.add(rk)
        r2_repo_bytes = {rk.encode("utf-8") for rk in r2_repos} if r2_repos else None
        r2_keep_u32 = 0x1_0000_0000 if not r2_repos else int(round(r2_keep * 0x1_0000_0000))

        raw_t0 = args.tier0_subsets.strip()
        raw_t1 = args.tier1_subsets.strip()
        norm_specs: Dict[str, Dict] = {}
        extra_norm_v3 = bool(args.extra_norm_v3)
        if raw_t0 in ("auto", "auto_naive"):
            t0_subs, t1_subs, norm_specs = _discover_extra_tiers(
                args.primary_jsonl,
                args.extra_root,
                naive_mode=(raw_t0 == "auto_naive"),
                extra_norm_v3=extra_norm_v3,
            )
            if raw_t1 == "none":
                t1_subs = []
            elif bool(args.excl_nonsub10):
                t1_subs = [
                    s for s in t1_subs
                    if not (
                        s in norm_specs
                        and (norm_specs[s].get("alias_rules") or norm_specs[s].get("json_tr_key") or norm_specs[s].get("strip_tr_hdr"))
                    )
                ]
        else:
            t0_subs = [s.strip() for s in raw_t0.split(",") if s.strip()]
            t1_subs = [s.strip() for s in raw_t1.split(",") if s.strip()]
        if not t0_subs and not t1_subs:
            print("[extra_worker] no compatible extra subsets selected; exiting cleanly", flush=True)
            return
        ctok = CopyTikTok.load(args.tok_json)
        use_mask_empty = bool(args.mask_empty_args)
        tagger = ToolArgsTokenTagger(ctok, mask_empty_args=use_mask_empty)
        shard_toks = max(1_000_000, int(round(args.shard_toks_m * 1e6)))
        max_toks_t0 = int(round(max(0.0, args.max_toks_t0_b) * 1e9))
        max_toks_t1 = int(round(max(0.0, args.max_toks_t1_b) * 1e9))
        max_total_bytes = int(round(max(0.5, args.max_gb) * (1 << 30)))
        shared_bytes = [0]
        bytes_lock = threading.Lock()

        n_active = int(bool(t0_subs and max_toks_t0 > 0)) + int(bool(t1_subs and max_toks_t1 > 0))
        thr_each = max(1, int(args.threads) // max(1, n_active))

        threads = []
        if t0_subs and max_toks_t0 > 0:
            th0 = threading.Thread(
                target=_run_tier_stream,
                args=(
                    0, t0_subs, args.extra_root, args.out_dir, args.stop_file,
                    ctok, tagger, bool(args.t0_require_think), bool(args.t0_res1_only),
                    bool(args.t0_round_robin), thr_each, shard_toks, max_toks_t0,
                    shared_bytes, bytes_lock, max_total_bytes, hold_repos, hold_repo_bytes, norm_specs,
                    r2_repos, r2_repo_bytes, r2_keep_u32, use_mask_empty,
                ),
                daemon=False,
            )
            th0.start()
            threads.append(th0)
        if t1_subs and max_toks_t1 > 0:
            th1 = threading.Thread(
                target=_run_tier_stream,
                args=(
                    1, t1_subs, args.extra_root, args.out_dir, args.stop_file,
                    ctok, tagger, bool(args.t1_require_think), bool(args.t1_res1_only),
                    bool(args.t1_round_robin), thr_each, shard_toks, max_toks_t1,
                    shared_bytes, bytes_lock, max_total_bytes, hold_repos, hold_repo_bytes, norm_specs,
                    r2_repos, r2_repo_bytes, r2_keep_u32, use_mask_empty,
                ),
                daemon=False,
            )
            th1.start()
            threads.append(th1)
        for th in threads:
            th.join()
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
