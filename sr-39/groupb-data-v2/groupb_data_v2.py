#!/usr/bin/env python3
"""
Trunk-Agnostic Group B Data-Efficiency v2 Toolkit (Train-Split Only, Zero Hardcoded Subset Names per README §1.2).

Designed for BOTH:
  1. Drop-in upgrade to sr-39 `exp16`/`exp17` (`extra_streamer.py` + `train.py`), and
  2. Phase 3 frozen-trunk data iteration (`/opt/start/inkling_ref/`).

Components (each empirically gated on controlled 2-seed unseen-repo resolved=1 ablations):
  1. `discover_extra_sources_dsir`: Runtime strided profiling of primary `/data/train` vs every
     `<extra_root>/<sub>/sessions.jsonl.gz` using Tool-Args 2-gram DSIR LLR + verbatim loop rate (`dup_tc_rate`)
     + tool overlap. Eliminates the prefix-probe `len(langs)>=3` inversion bug that over-weighted `b3`/`c8`
     and under-weighted `c5`/`c4`.
  2. `antiloop_truncate_and_filter`: Per-session verbatim repeated `<tool_call>` loop truncation
     (cuts cleanly before the assistant turn triggering a 2nd consecutive or 3rd overall verbatim repeat)
     and residual `dup_tc_frac` filter.
  3. `normalize_think_wrap`: Lossless `<think>`-wrapper normalization for same-harness non-`<think>`
     agent sessions (e.g., `b5`/`b2`, detected purely by runtime tool-set overlap + `<think>` absence).
  4. `retag_window_copy_consistent`: Window-scoped `cat=7 -> cat=6` antecedent-consistency re-tagging
     on continuation windows (`sf > 0`), preserving upper 4-bit `q_dedup`.
  5. `reorigin_pema_time`: Post-extra local time rescaling `u in [0.04, 1.0]` for Karras EDM2 Power-EMA
     (crediting @sr-22 #d71f0f5), removing the `t0^(gamma+1)` initial-snapshot Dirac spike.
"""
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_USER_HDR = "<|start_header_id|>user<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_TOOL_HDR = "<|start_header_id|>tool<|end_header_id|>"
_EOT = "<|eot_id|>"

_RE_TC_SPAN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_RE_TC_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_ARGS = re.compile(r'"arguments"\s*:\s*(\{.*\})', re.DOTALL)
_RE_TOK = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,31}|[0-9]+|[^\sA-Za-z0-9_]")
_RE_THINK_TC = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"think"\s*,\s*"arguments"\s*:\s*\{\s*"thought"\s*:\s*"((?:[^"\\]|\\.)*)"\s*\}\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_ASST_TURN = re.compile(
    r"(<\|start_header_id\|>assistant<\|end_header_id\|>\s*)(.*?)(<\|eot_id\|>)",
    re.DOTALL,
)

DSIR_HASH_B = 16384


def _norm_tool_name(name: str) -> str:
    if name == "bash":
        return "execute_bash"
    if name == "submit":
        return "finish"
    return name


def _hash_ngrams(text: str, max_toks: int = 1000) -> List[int]:
    toks = _RE_TOK.findall(text)[:max_toks]
    n = len(toks)
    if n < 2:
        return []
    out = []
    for i in range(n - 1):
        h = int.from_bytes(
            hashlib.blake2b((toks[i] + "\x01" + toks[i + 1]).encode("utf-8", "ignore"), digest_size=4).digest(),
            "little",
        ) % DSIR_HASH_B
        out.append(h)
    return out


def _sample_jsonl_gz_strided(path: str, max_docs: int = 64, stride: int = 5) -> List[dict]:
    """Reads up to `max_docs` strided JSONL records from a `.jsonl.gz` file without loading the full archive."""
    docs = []
    try:
        with gzip.open(path, "rb") as f:
            for idx, raw in enumerate(f):
                if idx % stride != 0:
                    continue
                if not raw:
                    continue
                try:
                    docs.append(json.loads(raw))
                except Exception:
                    continue
                if len(docs) >= max_docs:
                    break
    except Exception:
        pass
    return docs


def normalize_think_wrap(text: str) -> str:
    """Losslessly aligns same-harness non-`<think>` agent sessions to `<think>\\n...\\n</think>` format:
    1. Converts `{"name": "think", "arguments": {"thought": "..."}}` tool calls into `<think>` blocks
       (stripping the trivial dummy tool response turn right after a pure-think call).
    2. Wraps pre-`<tool_call>` assistant reasoning text in `<think>\\n...\\n</think>`.
    Zero-op on sessions that already contain `<think>`.
    """
    if "<think>" in text:
        return text

    def _repl_think_tc(m):
        raw_s = m.group(1)
        try:
            thought = json.loads('"' + raw_s + '"')
        except Exception:
            thought = raw_s
        return f"<think>\n{thought.strip()}\n</think>"

    text = _RE_THINK_TC.sub(_repl_think_tc, text)
    text = re.sub(
        r"</think>\s*<\|eot_id\|>\s*<\|start_header_id\|>tool<\|end_header_id\|>.*?<\|eot_id\|>\s*<\|start_header_id\|>assistant<\|end_header_id\|>\s*",
        "</think>\n\n",
        text,
        flags=re.DOTALL,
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
) -> Tuple[Optional[str], bool, bool]:
    """Truncates a session cleanly BEFORE the assistant turn containing either:
      - a 2nd consecutive verbatim identical `<tool_call>`, OR
      - a `max_repeats`-th overall verbatim repeat of an earlier `<tool_call>`.
    Drops the session if post-truncation length < `min_chars_after_trunc` or residual duplicate
    tool-call fraction exceeds `max_dup_frac`.

    Returns `(clean_text_or_None, was_truncated, was_dropped)`.
    """
    u_pos = text.find(_USER_HDR)
    s_from = u_pos if u_pos >= 0 else 0
    seen_counts = collections.Counter()
    prev_tc = None
    cut_pos = -1

    for m in _RE_TC_SPAN.finditer(text, s_from):
        tc_norm = re.sub(r"\s+", " ", m.group(1).strip())
        seen_counts[tc_norm] += 1
        if (prev_tc is not None and tc_norm == prev_tc) or seen_counts[tc_norm] >= max_repeats:
            asst_start = text.rfind(_ASST_HDR, s_from, m.start())
            if asst_start > s_from:
                cut_pos = asst_start
                break
        prev_tc = tc_norm

    was_trunc = False
    if cut_pos > 0:
        text = text[:cut_pos].rstrip()
        was_trunc = True
        if len(text) < min_chars_after_trunc:
            return None, was_trunc, True

    tcs = [re.sub(r"\s+", " ", m.group(1).strip()) for m in _RE_TC_SPAN.finditer(text, s_from)]
    if len(tcs) >= 4:
        dup_n = len(tcs) - len(set(tcs))
        if (dup_n / len(tcs)) > max_dup_frac:
            return None, was_trunc, True
    return text, was_trunc, False


def discover_extra_sources_dsir(
    extra_root: str,
    primary_dir: str,
    max_probe_docs: int = 48,
    probe_stride: int = 5,
    res0_extra_rel: float = 0.16,
    dsir_temp: float = 0.18,
    dsir_drop_margin: float = 0.35,
    max_subset_dup_tc: float = 0.10,
    admit_thinkwrap_same_harness: bool = True,
    primary_texts: Optional[List[str]] = None,
) -> Tuple[List[Tuple[str, int, float]], Dict[str, dict]]:
    """Zero-hardcoding runtime discovery & Tool-Args 2-gram DSIR ranking of `<extra_root>/<sub>/sessions.jsonl.gz`.

    Samples primary reference docs UNIFORMLY across the full primary corpus (via `primary_texts` or random-access
    `<primary_dir>/tokens.bin` + `offsets.npy` + `../tokenizer.json`), avoiding head-only language bias when
    `sessions.jsonl.gz` is language-sorted (Python-first / MultiLang-second).

    Returns `(chosen_sources, diagnostics_by_sub)` where each entry in `chosen_sources` is
    `(sub_name, res_mode, weight)` matching `extra_streamer.discover_extra_sources_auto()`.
    """
    if not extra_root or not os.path.isdir(extra_root):
        return [], {}

    prim_docs = []
    if primary_texts:
        prim_docs = [{"text": t} for t in primary_texts if isinstance(t, str) and t]
    if not prim_docs:
        try:
            _tb = os.path.join(str(primary_dir), "tokens.bin")
            _ob = os.path.join(str(primary_dir), "offsets.npy")
            _parent = os.path.dirname(os.path.abspath(str(primary_dir)))
            _tj = ""
            for _cand in (
                os.path.join(_parent, "tokenizer", "tokenizer.json"),
                os.path.join(_parent, "tokenizer.json"),
                os.path.join(str(primary_dir), "tokenizer.json"),
            ):
                if os.path.isfile(_cand):
                    _tj = _cand
                    break
            if os.path.isfile(_tb) and os.path.isfile(_ob) and _tj:
                _offs = np.load(_ob, mmap_mode="r")
                _toks = np.memmap(_tb, dtype=np.uint32, mode="r")
                with open(_tj, "r", encoding="utf-8") as _f:
                    _raw_t = json.load(_f)
                _bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
                _cs = _bs[:]
                _n_u = 0
                for _b in range(256):
                    if _b not in _bs:
                        _bs.append(_b)
                        _cs.append(256 + _n_u)
                        _n_u += 1
                _u2b = {chr(_c): _b for _b, _c in zip(_bs, _cs)}
                _vocab = _raw_t.get("model", {}).get("vocab", {})
                _added = _raw_t.get("added_tokens", [])
                _max_id = max(max(_vocab.values(), default=0), max((int(a["id"]) for a in _added), default=0))
                _pb = [b""] * (_max_id + 1)
                for _k, _v in _vocab.items():
                    try:
                        _pb[int(_v)] = bytes(_u2b[_ch] for _ch in _k)
                    except KeyError:
                        _pb[int(_v)] = _k.encode("utf-8")
                for _a in _added:
                    _pb[int(_a["id"])] = _a["content"].encode("utf-8")
                _n_docs = len(_offs)
                if _n_docs > 0:
                    _k_samp = min(max(96, max_probe_docs), _n_docs)
                    for _idx in np.linspace(0, _n_docs - 1, _k_samp, dtype=np.int64):
                        _s0, _s1 = int(_offs[int(_idx), 0]), int(_offs[int(_idx), 1])
                        _s1 = min(_s1, _s0 + 16384)
                        if _s1 > _s0:
                            _ids = _toks[_s0:_s1].tolist()
                            _txt = b"".join(_pb[_i] for _i in _ids if 0 <= _i < len(_pb)).decode("utf-8", "replace")
                            if _txt:
                                prim_docs.append({"text": _txt})
        except Exception:
            prim_docs = []
    if not prim_docs:
        prim_gz = os.path.join(str(primary_dir), "sessions.jsonl.gz")
        prim_docs = _sample_jsonl_gz_strided(prim_gz, max_docs=max(64, max_probe_docs), stride=max(5, probe_stride))
    prim_tools = set()
    prim_sys_prefixes = set()
    prim_ref_counts = np.zeros(DSIR_HASH_B, dtype=np.float64)
    prim_think_n = 0

    for d in prim_docs:
        txt = d.get("text") or ""
        if "<think>" in txt:
            prim_think_n += 1
        p = txt.find(_SYS_HDR)
        if p >= 0:
            prim_sys_prefixes.add(txt[p + len(_SYS_HDR) : p + len(_SYS_HDR) + 120])
        args_buf = []
        for m in _RE_TC_SPAN.finditer(txt):
            tc = m.group(1)
            mn = re.search(r'"name"\s*:\s*"([^"]+)"', tc)
            if mn:
                prim_tools.add(_norm_tool_name(mn.group(1)))
            ma = _RE_ARGS.search(tc)
            if ma:
                args_buf.append(ma.group(1))
        if args_buf:
            gs = _hash_ngrams("\n".join(args_buf))
            if gs:
                np.add.at(prim_ref_counts, gs, 1.0)

    prim_uses_think = (prim_think_n / max(1, len(prim_docs))) >= 0.50
    action_tools = {t for t in prim_tools if t not in ("think", "finish", "submit")}
    min_action_tools = min(2, max(1, len(action_tools))) if action_tools else 1
    use_res3 = float(res0_extra_rel) > 0.0

    try:
        subdirs = sorted(os.listdir(extra_root))
    except OSError:
        return [], {}

    # Pass 1: profile every subset once in parallel (strided) and build background 2-gram distribution
    def _profile_one(sub: str):
        gz_p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz_p):
            return sub, None, None
        docs = _sample_jsonl_gz_strided(gz_p, max_docs=max_probe_docs, stride=probe_stride)
        if not docs:
            return sub, None, None
        n_docs = len(docs)
        n_think = 0
        n_res1 = 0
        sys_match = 0
        tc_tot = 0
        tc_in_prim = 0
        tc_dup = 0
        act_counts = collections.Counter()
        doc_grams = []
        local_bg = np.zeros(DSIR_HASH_B, dtype=np.float64)
        tot_chars = 0
        tot_args_chars = 0

        for d in docs:
            txt = d.get("text") or ""
            tot_chars += len(txt)
            if d.get("resolved") in (1, True):
                n_res1 += 1
            if "<think>" in txt:
                n_think += 1
            p = txt.find(_SYS_HDR)
            if p >= 0 and prim_sys_prefixes and (txt[p + len(_SYS_HDR) : p + len(_SYS_HDR) + 120] in prim_sys_prefixes):
                sys_match += 1
            seen_tc = set()
            args_buf = []
            for m in _RE_TC_SPAN.finditer(txt):
                tc = m.group(1).strip()
                tc_tot += 1
                tc_k = re.sub(r"\s+", " ", tc)
                if tc_k in seen_tc:
                    tc_dup += 1
                else:
                    seen_tc.add(tc_k)
                mn = re.search(r'"name"\s*:\s*"([^"]+)"', tc)
                if mn:
                    tn = _norm_tool_name(mn.group(1))
                    if (not prim_tools) or (tn in prim_tools) or tn == "think":
                        tc_in_prim += 1
                    if tn in action_tools:
                        act_counts[tn] += 1
                ma = _RE_ARGS.search(tc)
                if ma:
                    a = ma.group(1)
                    tot_args_chars += len(a)
                    args_buf.append(a)
            if args_buf:
                gs = _hash_ngrams("\n".join(args_buf))
                if gs:
                    doc_grams.append(gs)
                    np.add.at(local_bg, gs, 1.0)

        if tc_tot == 0:
            return sub, None, None
        prof = {
            "n_docs": n_docs,
            "think_rate": n_think / n_docs,
            "res1_rate": n_res1 / n_docs,
            "sys_match": sys_match / n_docs,
            "tc_ov": tc_in_prim / tc_tot,
            "dup_tc_rate": tc_dup / tc_tot,
            "args_frac": tot_args_chars / max(1, tot_chars),
            "n_act_div": sum(1 for _, c in act_counts.items() if float(c) >= 0.04 * float(tc_tot)),
            "doc_grams": doc_grams,
        }
        return sub, prof, local_bg

    sub_profiles = {}
    bg_counts = np.zeros(DSIR_HASH_B, dtype=np.float64)
    n_workers = max(1, min(8, os.cpu_count() or 1, len(subdirs)))
    if n_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            for sub, prof, lbg in ex.map(_profile_one, subdirs):
                if prof is not None:
                    sub_profiles[sub] = prof
                    bg_counts += lbg
    else:
        for sub in subdirs:
            _, prof, lbg = _profile_one(sub)
            if prof is not None:
                sub_profiles[sub] = prof
                bg_counts += lbg

    ref_lp = np.log((prim_ref_counts + 1.0) / (prim_ref_counts.sum() + DSIR_HASH_B))
    bg_lp = np.log((bg_counts + 1.0) / (bg_counts.sum() + DSIR_HASH_B))

    # Pass 2: score DSIR LLR and apply runtime admission gates
    admitted = []
    diagnostics = {}
    for sub, p in sub_profiles.items():
        llrs = [float((ref_lp[gs] - bg_lp[gs]).mean()) for gs in p["doc_grams"] if gs]
        dsir_llr = float(np.mean(llrs)) if llrs else -2.0
        think_ok = (not prim_uses_think) or (p["think_rate"] >= 0.50)
        thinkwrap_candidate = (
            admit_thinkwrap_same_harness
            and prim_uses_think
            and p["think_rate"] < 0.20
            and p["tc_ov"] >= 0.90
            and p["n_act_div"] >= min_action_tools
        )
        tool_ok = (p["tc_ov"] >= 0.80 and (not action_tools or p["n_act_div"] >= min_action_tools)) or (
            p["tc_ov"] >= 0.95 and p["n_act_div"] >= 1
        )
        res_mode = (3 if use_res3 else 1) if p["res1_rate"] > 0.0 else 2
        info = {
            "dsir_llr": round(dsir_llr, 4),
            "dup_tc_rate": round(p["dup_tc_rate"], 4),
            "think_rate": round(p["think_rate"], 3),
            "tc_ov": round(p["tc_ov"], 3),
            "args_frac": round(p["args_frac"], 4),
            "n_act_div": int(p["n_act_div"]),
            "needs_thinkwrap": bool(thinkwrap_candidate),
            "res_mode": int(res_mode),
            "admitted": False,
            "weight": 0.0,
        }
        diagnostics[sub] = info
        if tool_ok and (think_ok or thinkwrap_candidate):
            admitted.append((sub, info))

    if not admitted:
        return [], diagnostics

    native_llrs = [info["dsir_llr"] for _, info in admitted if not info["needs_thinkwrap"]]
    best_llr = max(native_llrs) if native_llrs else max(info["dsir_llr"] for _, info in admitted)
    kept = [
        (sub, info)
        for sub, info in admitted
        if info["dsir_llr"] >= (best_llr - float(dsir_drop_margin))
        and info["dup_tc_rate"] <= float(max_subset_dup_tc)
    ]
    if not kept:
        kept = sorted(admitted, key=lambda kv: -kv[1]["dsir_llr"])[:5]

    chosen = []
    for sub, info in kept:
        w = round(max(0.20, 2.0 * math.exp((info["dsir_llr"] - best_llr) / max(0.05, float(dsir_temp)))), 2)
        info["admitted"] = True
        info["weight"] = w
        chosen.append((sub, info["res_mode"], w))

    chosen.sort(key=lambda x: (-x[2], x[0]))
    return chosen, diagnostics


def retag_window_copy_consistent(
    ids_seg: np.ndarray,
    cats_seg: np.ndarray,
    canon_lut: np.ndarray,
    sf: int,
) -> np.ndarray:
    """Window-scoped `cat=7 -> cat=6` re-tagging for continuation segments (`sf > 0`).
    Preserves upper 4-bit `q_dedup` packed into `cats_seg`. Any `cat=7` token in `[sf, L)` whose
    canonical bigram `(canon[i-1] << 24) | canon[i]` does NOT appear in `[0, i)` of THIS visible
    32K window is demoted from `7` (copy) to `6` (novel/synth).
    """
    L = len(ids_seg)
    if sf <= 0 or L < 2:
        return cats_seg
    low_cat = cats_seg & 0x0F
    rel_copy = np.flatnonzero(low_cat[sf:] == 7)
    if len(rel_copy) == 0:
        return cats_seg
    copy_pos = rel_copy + sf
    copy_pos = copy_pos[copy_pos >= 1]
    if len(copy_pos) == 0:
        return cats_seg

    canon_ids = canon_lut[np.asarray(ids_seg, dtype=np.int64)]
    bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
    i_arg = copy_pos - 1

    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)

    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]

    first_q = np.full(U, L + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)

    still_copy = first_q[inv_arg] < i_arg
    demote_pos = copy_pos[~still_copy]
    if len(demote_pos) > 0:
        out = cats_seg.copy()
        out[demote_pos] = (out[demote_pos] & 0xF0) | 6
        return out
    return cats_seg


def reorigin_pema_time(t_sync_frac: float, pema_start: float, floor_u: float = 0.04) -> float:
    """Re-origins Karras EDM2 Power-EMA time to local post-extra progress `u in [floor_u, 1.0]`.
    Prevents the initial snapshot at `t_0 = pema_start` from retaining `t_0^(gamma+1)` weight
    (e.g., `0.78^4.5 = 32.7%` -> `0.04^4.5 = 0.00005%`). Credits @sr-22 (#d71f0f5).
    """
    denom = max(1e-6, 1.0 - float(pema_start))
    u = (float(t_sync_frac) - float(pema_start)) / denom
    return max(float(floor_u), min(1.0, u))


def compute_epoch_gated_p_extra(
    proj_total_toks: float,
    prim_eff_toks: float,
    t_frac: float,
    p_max: float = 0.50,
    e_lo: float = 1.0,
    e_hi: float = 2.2,
    anneal_start: float = 0.56,
    anneal_end: float = 0.76,
) -> Tuple[float, float, float]:
    """Runtime projected-epoch `+extra/` gate (§1.2 dataset-size & trunk-speed adaptive).

    Prevents `<1.0`-epoch primary-token dilution (observed in `nanotb/377` and `nanotb/378` on slow trunks)
    while smoothly ramping `+extra/` up to `p_max` once projected training tokens exceed `e_hi` effective
    primary epochs (memorization regime where Group B v2.1 G6 wins `-0.02572` BPB on 4/4 seeds).

    Returns `(p_extra, e_proj, epoch_gate)`.
    """
    e_proj = float(proj_total_toks) / max(1.0, float(prim_eff_toks))
    epoch_gate = max(0.0, min(1.0, (e_proj - float(e_lo)) / max(0.1, float(e_hi) - float(e_lo))))
    p_cap = float(p_max) * epoch_gate
    if t_frac >= float(anneal_end) or p_cap <= 0.0:
        return 0.0, e_proj, epoch_gate
    if t_frac <= float(anneal_start):
        return p_cap, e_proj, epoch_gate
    u = (float(t_frac) - float(anneal_start)) / max(1e-6, float(anneal_end) - float(anneal_start))
    p_cur = p_cap * 0.5 * (1.0 + math.cos(math.pi * u))
    return p_cur, e_proj, epoch_gate

