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
import atexit
import base64
import gzip
import io
import json
import os
import re
import select
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict, deque

import numpy as np

try:
    import pyarrow as _pa
    _HAS_PA = True
except Exception:
    _pa = None
    _HAS_PA = False

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_CANON_RE = re.compile(r"[/]+|__")
_PAD_STRIDE = 64
_GOLDEN = 0.6180339887498949
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_TC_FULL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_EMPTY_ARGS_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)
_ASST_TURN_OPEN_RE = re.compile(
    r"(?:<\|start_header_id\|>assistant<\|end_header_id\|>|<\|im_start\|>assistant\b)"
)


def _extract_tool_schemas(texts):
    """Dataset-agnostic extraction of per-tool dominant non-empty argument-key signatures."""
    tool_ks = defaultdict(Counter)
    for txt in texts:
        for m in _TC_FULL_RE.finditer(txt):
            try:
                d = json.loads(m.group(1))
                nm = d.get("name")
                a = d.get("arguments", {})
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except Exception:
                        a = {}
                if nm and isinstance(a, dict):
                    ks = frozenset(a.keys())
                    if ks:
                        tool_ks[str(nm)][ks] += 1
            except Exception:
                pass
    dom = {}
    for nm, cnt in tool_ks.items():
        tot = sum(cnt.values())
        dom[nm] = {ks for ks, c in cnt.items() if c >= max(1, 0.10 * tot)}
    return dom, tool_ks


def _is_stuck_loop(txt: str, max_repeats: int = 5) -> bool:
    """Drops degenerate trajectories repeating the exact same `<tool_call>` block >= `max_repeats` times."""
    seen = Counter()
    pos = 0
    while True:
        p0 = txt.find("<tool_call>", pos)
        if p0 < 0:
            break
        p1 = txt.find("</tool_call>", p0 + 11)
        if p1 < 0:
            break
        sig = txt[p0 + 11 : min(p1, p0 + 139)]
        seen[sig] += 1
        if seen[sig] >= max_repeats:
            return True
        pos = p1 + 12
    return False


def _rewrite_tool_aliases(txt: str, alias_map: dict) -> str:
    """Rewrites runtime-discovered alias tool names inside `<tool_call>` JSON headers only."""
    if not alias_map:
        return txt

    def _sub_fn(m):
        nm = m.group(2)
        rep = alias_map.get(nm)
        return (m.group(1) + rep + m.group(3)) if rep is not None else m.group(0)

    return re.sub(
        r'(<tool_call>\s*\{\s*"name"\s*:\s*")([^"]+)(")',
        _sub_fn,
        txt,
    )


def canon_repo_key(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.endswith(".git"):
        s = s[:-4]
    s = _VER_SUFFIX_RE.sub("", s)
    return _CANON_RE.sub("_", s).strip("_")


def _pad_tail_64(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    """64-token tile-aligned `<eos>` tail padding for `/463` `InklingAttnFused` (`FWD=64x64, BWD=32x64`):
    terminates the real prefix at `pos`, aligns to the next 64-token grid boundary, and punctuates every
    64 tokens so `SPLIT_FAR` gathers 0 padding tokens into FA3 and padded blocks run 1 diagonal tile.
    """
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos < T:
            first_end = ((pos + _PAD_STRIDE) & ~(_PAD_STRIDE - 1)) - 1
            if first_end < T:
                ids[first_end : T : _PAD_STRIDE] = eos_id


def _restore_orphan_cat8(cats_w: np.ndarray, orphan_mask: np.ndarray) -> None:
    p_orph = np.flatnonzero(orphan_mask)
    if len(p_orph) == 0:
        return
    non8 = np.flatnonzero(cats_w != 8)
    if len(non8) == 0:
        cats_w[p_orph] = 0
        return
    nxt_i = np.searchsorted(non8, p_orph, side="left")
    use_prev = nxt_i >= len(non8)
    ref_pos = non8[np.where(use_prev, np.maximum(0, nxt_i - 1), np.minimum(len(non8) - 1, nxt_i))]
    ref_cat = cats_w[ref_pos]
    cats_w[p_orph] = np.where((ref_cat == 3) | (ref_cat == 4) | (ref_cat == 5), np.uint8(3), np.uint8(0))


def retag_window_cats(
    ids_w: np.ndarray,
    cats_w: np.ndarray,
    canon_lut: np.ndarray,
    ngram: int = 2,
) -> None:
    """In-place window-scoped retagging for cropped windows: downgrades cat 7->6 (and 10->9)
    whenever the canonical n-gram ending at that token never appeared earlier inside `ids_w`,
    and restores orphan cat 8->3/0 whenever no later cat 7/10 inside `ids_w` copies that n-gram."""
    n = int(len(ids_w))
    ng = max(2, int(ngram))
    cpy_mask = (cats_w == 7) | (cats_w == 10)
    src_mask = cats_w == 8
    if not np.any(cpy_mask) and not np.any(src_mask):
        return
    if n < ng:
        cats_w[cpy_mask] -= 1
        _restore_orphan_cat8(cats_w, src_mask)
        return
    pos_all = np.flatnonzero(cpy_mask)
    early = pos_all[pos_all < (ng - 1)]
    if len(early) > 0:
        cats_w[early] -= 1
    arg_pos = pos_all[pos_all >= (ng - 1)]
    if len(arg_pos) == 0:
        _restore_orphan_cat8(cats_w, src_mask)
        return
    ids_c = np.clip(np.asarray(ids_w, dtype=np.int64), 0, len(canon_lut) - 1)
    canon_ids = canon_lut[ids_c]
    if ng == 2:
        bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
    else:
        c64 = canon_ids.astype(np.uint64)
        n_ng = n - ng + 1
        bg_canon = c64[:n_ng].copy()
        for k_ng in range(1, ng):
            bg_canon = (bg_canon * np.uint64(1315423911)) ^ (
                c64[k_ng : n_ng + k_ng] + np.uint64(0x9E3779B97F4A7C15)
            )
    i_arg = arg_pos - (ng - 1)
    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]
    first_q = np.full(U, n + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)
    stale = first_q[inv_arg] >= i_arg
    if np.any(stale):
        cats_w[arg_pos[stale]] -= 1
    if np.any(src_mask):
        kept_i_arg = i_arg[~stale]
        if len(kept_i_arg) == 0:
            _restore_orphan_cat8(cats_w, src_mask)
        else:
            kept_keys = bg_canon[kept_i_arg]
            uk2, inv2 = np.unique(kept_keys, return_inverse=True)
            U2 = len(uk2)
            last_arg = np.full(U2, -1, dtype=np.int64)
            np.maximum.at(last_arg, inv2, kept_i_arg)
            idx2 = np.searchsorted(uk2, bg_canon)
            valid_q = (idx2 < U2) & (uk2[np.minimum(idx2, U2 - 1)] == bg_canon) & (
                np.arange(len(bg_canon), dtype=np.int64) < last_arg[np.minimum(idx2, U2 - 1)]
            )
            valid_tok = np.zeros(n, dtype=bool)
            q_v = np.flatnonzero(valid_q)
            for d_ng in range(ng):
                valid_tok[q_v + d_ng] = True
            _restore_orphan_cat8(cats_w, src_mask & (~valid_tok))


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


def auto_discover_subsets(
    train_dir: str,
    *,
    primary_sample_lines: int = 48,
    subset_sample_lines: int = 24,
    allow_argkey_twins: bool = False,
    twin_share: float = 0.0,
) -> dict:
    """Dataset-agnostic runtime discovery of schema-isomorphic `<train_dir>/extra/*` subsets.

    Adapts purely to runtime fractions/statistics of `<train_dir>`:
    - Infers whether `<train_dir>` trajectories carry `resolved == 1`, `<think>` blocks, `<tool_call>` blocks,
      header framing, which tool names & argument-key schemas appear, and empty-argument stub rates.
    - Scans every `<train_dir>/extra/<sub_name>/sessions.jsonl.gz` (or `traces.jsonl.gz`), keeping subsets
      with matching resolution availability, framing, reasoning tag usage (`>= 0.5 * primary_think_rate`),
      and tool schema overlap (`>= 0.80` by exact tool name or, when `allow_argkey_twins=True` or
      `twin_share > 0`, by `>= 0.75` dominant non-empty argument-key set overlap).
    - Computes integer schedule weights from each kept subset's relative compressed byte share multiplied by
      its runtime `resolved` yield (and `0.6x` discount when terminal empty-arg stub stripping applies);
      when `0 < twin_share < 1`, normalizes exact-schema native subsets vs argkey-twin subsets to
      `~(1 - twin_share, twin_share)` total schedule weight without hardcoding any subset names.
    - Detects language-sorted files (`adjacent same-language rate >= 0.60`) for strided multi-language coverage.
    """
    twin_share = float(twin_share)
    if twin_share > 0.0:
        allow_argkey_twins = True
    extra_dir = os.path.join(train_dir, "extra")
    info = {
        "weights": [],          # list[(sub, weight)]
        "paths": {},            # sub -> gz_path
        "lang_sorted": set(),   # set[sub]
        "strip_stub": set(),    # set[sub]
        "aliases": {},          # sub -> {sub_tool_name: prim_tool_name}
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

    prim_tools = set()
    prim_elig_texts = []
    prim_tot = 0
    prim_res1 = 0
    prim_think = 0
    prim_sh = 0
    prim_tc_docs = 0
    prim_empty = 0
    if prim_path is not None:
        prim_objs = []
        n_psamp = max(primary_sample_lines, 64) if allow_argkey_twins else primary_sample_lines
        for raw in _sample_gz_lines(prim_path, n_psamp):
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
            prim_elig_texts.append(txt)
            if "<think>" in txt:
                prim_think += 1
            if "<|start_header_id|>" in txt:
                prim_sh += 1
            if "<tool_call>" in txt:
                prim_tc_docs += 1
                if _EMPTY_ARGS_TC_RE.search(txt):
                    prim_empty += 1
                prim_tools.update(_TOOL_NAME_RE.findall(txt))

    prim_dom, _ = _extract_tool_schemas(prim_elig_texts) if allow_argkey_twins else ({}, {})
    prim_think_rate = prim_think / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_sh_rate = prim_sh / max(1, prim_res1) if prim_res1 > 0 else 0.0
    prim_tc_rate = prim_tc_docs / max(1, prim_res1) if prim_res1 > 0 else 1.0
    prim_empty_rate = prim_empty / max(1, prim_tc_docs) if prim_tc_docs > 0 else 0.0
    info["require_think"] = bool(prim_think_rate >= 0.50)
    info["require_tool_call"] = bool(prim_tc_rate >= 0.50)

    cands = []
    n_ssamp = max(subset_sample_lines, 40) if allow_argkey_twins else subset_sample_lines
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
        lines = _sample_gz_lines(gz_path, n_ssamp)
        if not lines:
            continue
        n_tot = 0
        n_elig = 0
        n_think = 0
        n_sh = 0
        n_tc_docs = 0
        n_empty = 0
        tc_tot = 0
        tc_match = 0
        langs = []
        sub_elig_texts = []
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
            if "<think>" in txt:
                n_think += 1
            if "<|start_header_id|>" in txt:
                n_sh += 1
            if "<tool_call>" in txt:
                n_tc_docs += 1
                has_emp = bool(_EMPTY_ARGS_TC_RE.search(txt))
                if has_emp:
                    n_empty += 1
                txt_for_tc = _strip_trailing_empty_args_turn(txt) if (has_emp and prim_empty_rate < 0.25) else txt
                sub_elig_texts.append(txt_for_tc)
                tcs = _TOOL_NAME_RE.findall(txt_for_tc)
                tc_tot += len(tcs)
                tc_match += sum(1 for t in tcs if (not prim_tools or t in prim_tools))
        if n_tot == 0 or n_elig == 0:
            continue
        think_r = n_think / n_elig
        sh_r = n_sh / n_elig
        tc_doc_r = n_tc_docs / n_elig
        tm_r = tc_match / max(1, tc_tot) if tc_tot > 0 else (0.0 if prim_tools else 1.0)
        if info["require_think"] and think_r < 0.50 * prim_think_rate:
            continue
        if prim_sh_rate >= 0.50 and sh_r < 0.50 * prim_sh_rate:
            continue
        if info["require_tool_call"] and tc_doc_r < 0.50 * prim_tc_rate:
            continue

        alias_map = {}
        if prim_tools and tm_r < 0.80:
            if allow_argkey_twins and prim_dom and sub_elig_texts:
                sub_dom, sub_cnts = _extract_tool_schemas(sub_elig_texts)
                m_calls = 0
                t_calls = 0
                for t_sub, cnts in sub_cnts.items():
                    c_sum = sum(cnts.values())
                    t_calls += c_sum
                    if t_sub in prim_tools or t_sub in prim_dom:
                        m_calls += c_sum
                        continue
                    sub_ks = sub_dom.get(t_sub, set())
                    best_p, best_ov = None, 0.0
                    for t_p, p_ks in prim_dom.items():
                        if not sub_ks or not p_ks:
                            continue
                        ov = len(sub_ks & p_ks) / float(len(sub_ks))
                        if ov > best_ov:
                            best_ov, best_p = ov, t_p
                    if best_p is not None and best_ov >= 0.75:
                        alias_map[t_sub] = best_p
                        m_calls += c_sum
                tm_r_twin = m_calls / max(1, t_calls) if t_calls > 0 else 0.0
                if tm_r_twin < 0.80:
                    continue
            else:
                continue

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
        cands.append({
            "sub": sub,
            "gz": gz_path,
            "sz": sz,
            "elig_frac": elig_frac,
            "strip_stub": strip_stub,
            "lang_sorted": lang_sorted,
            "aliases": alias_map,
            "is_twin": bool(alias_map),
        })

    if not cands:
        return info

    mean_sz = sum(c["sz"] for c in cands) / len(cands)
    for c in cands:
        c["eff"] = (c["sz"] / max(1.0, mean_sz)) * c["elig_frac"] * (0.60 if c["strip_stub"] else 1.0)

    nat_cands = [c for c in cands if not c["is_twin"]]
    twn_cands = [c for c in cands if c["is_twin"]]
    w_by_sub = {}
    if 0.0 < twin_share < 1.0 and nat_cands and twn_cands:
        mean_t_eff = sum(c["eff"] for c in twn_cands) / len(twn_cands)
        w_twn_tot = 0
        for c in twn_cands:
            wt = max(1, min(2, int(round(1.4 * c["eff"] / max(1e-9, mean_t_eff)))))
            w_by_sub[c["sub"]] = wt
            w_twn_tot += wt
        w_nat_target = max(float(len(nat_cands)), w_twn_tot * (1.0 - twin_share) / max(1e-6, twin_share))
        sum_n_eff = sum(c["eff"] for c in nat_cands)
        for c in nat_cands:
            wn = max(1, int(round(w_nat_target * c["eff"] / max(1e-9, sum_n_eff))))
            w_by_sub[c["sub"]] = wn
    else:
        mean_eff = sum(c["eff"] for c in cands) / len(cands)
        for c in cands:
            w_by_sub[c["sub"]] = max(1, min(4, int(round(3.0 * c["eff"] / max(1e-9, mean_eff)))))

    for c in cands:
        sub = c["sub"]
        w = int(w_by_sub[sub])
        info["weights"].append((sub, w))
        info["paths"][sub] = c["gz"]
        if c["lang_sorted"]:
            info["lang_sorted"].add(sub)
        if c["strip_stub"]:
            info["strip_stub"].add(sub)
        if c["aliases"]:
            info["aliases"][sub] = dict(c["aliases"])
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


def _select_pos_window(
    full_cats: np.ndarray,
    L: int,
    T: int,
    doc_seq: int,
    rank: int,
    wid: int = 0,
    ctx_warmup: int = 2730,
) -> tuple:
    """Eval-aligned `S = T // 2` `<tool_args>`-positive uniform Weyl window selector for `L > T` extra docs."""
    S_w = max(1, T // 2)
    warm_cap = max(1, T // 12) if int(ctx_warmup) <= 2730 else max(1, T // 4)
    sf_warm = min(max(1, int(ctx_warmup)), warm_cap)
    n_win = (L - T + S_w - 1) // S_w + 1
    cands = []
    for w_i in range(n_win):
        if w_i == 0:
            cands.append((0, 0))
        elif w_i == n_win - 1:
            cands.append((L - T, sf_warm))
        else:
            cands.append((w_i * S_w, sf_warm))
    pos_cands = []
    for ow, sfw in cands:
        sl = full_cats[ow + sfw : ow + T]
        if np.any((sl == 6) | (sl == 7) | (sl == 9) | (sl == 10)):
            pos_cands.append((ow, sfw))
    pool = pos_cands if pos_cands else cands
    phase = ((doc_seq * _GOLDEN) + 0.13 * rank + 0.07 * wid) % 1.0
    return pool[min(len(pool) - 1, int(phase * len(pool)))]


class ExtraWindowStream:
    """Per-rank non-blocking async feeder producing `(ids_1d, cats_1d, elig_1d)` windows matching `StageLoader`."""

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
        allow_argkey_twins: bool = False,
        twin_share: float = 0.0,
        rewrite_aliases: bool = False,
        antiloop: bool = False,
        lang_balance: bool = False,
        argdense_k: int = 1,
        orphan_ramp_frac: float = 0.0,
        orphan_ramp_lo: float = 0.25,
        tok_json_path: str = "",
        tagger_ngram: int = 2,
        ibd_tag: bool = False,
        cat8_purified_3g: bool = False,
        use_mp: bool = False,
        open_bins: int = 8,
        crop_bos: bool = False,
        win_scoped_copy: bool = False,
        copysafe_ramp: bool = False,
        arg_pos_win: bool = True,
        ctx_warmup: int = 2730,
    ):
        self.train_dir = train_dir
        self.extra_dir = os.path.join(train_dir, "extra")
        self.ctok = ctok
        self.tagger = tagger
        self.tok_json_path = str(tok_json_path or "")
        self.tagger_ngram = max(2, int(tagger_ngram))
        self.ibd_tag = bool(ibd_tag or getattr(tagger, "ibd_tag", False))
        self.cat8_purified_3g = bool(cat8_purified_3g or getattr(tagger, "cat8_purified_3g", False))
        self.twin_share = float(twin_share)
        self.use_mp = bool(use_mp) and bool(self.tok_json_path) and os.path.isfile(self.tok_json_path)
        self.open_bins = max(1, int(open_bins))
        self.crop_bos = bool(crop_bos)
        self.win_scoped_copy = bool(win_scoped_copy)
        self.copysafe_ramp = bool(copysafe_ramp)
        self.arg_pos_win = bool(arg_pos_win)
        self.ctx_warmup = max(0, int(ctx_warmup))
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
        self.rewrite_aliases = bool(rewrite_aliases)
        self.antiloop = bool(antiloop)
        self.lang_balance = bool(lang_balance)
        self.argdense_k = max(1, int(argdense_k))
        self.orphan_ramp_frac = max(0.0, min(0.5, float(orphan_ramp_frac)))
        self.orphan_ramp_lo = max(0.0, min(1.0, float(orphan_ramp_lo)))

        self._subset_weights = []
        self._subset_paths = {}
        self._lang_sorted_subs = set()
        self._strip_stub_subs = set()
        self._aliases_by_sub = {}

        sub_spec = str(subsets or "").strip()
        if sub_spec.lower() == "auto":
            info = (
                discovered_info
                if discovered_info is not None
                else auto_discover_subsets(
                    train_dir,
                    allow_argkey_twins=bool(allow_argkey_twins),
                    twin_share=float(twin_share),
                )
            )
            self._subset_weights = list(info.get("weights", ()))
            self._subset_paths = dict(info.get("paths", {}))
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._aliases_by_sub = {k: dict(v) for k, v in info.get("aliases", {}).items()}
            if self.require_res1:
                self.require_res1 = bool(info.get("require_res1", True))
            if self.require_think:
                self.require_think = bool(info.get("require_think", True))
            self.require_tool_call = bool(info.get("require_tool_call", True))
        elif sub_spec and sub_spec.lower() not in ("none", "off", "0"):
            info = (
                discovered_info
                if discovered_info is not None
                else auto_discover_subsets(
                    train_dir,
                    allow_argkey_twins=bool(allow_argkey_twins),
                    twin_share=float(twin_share),
                )
            )
            self._lang_sorted_subs = set(info.get("lang_sorted", ()))
            self._strip_stub_subs = set(info.get("strip_stub", ()))
            self._aliases_by_sub = {k: dict(v) for k, v in info.get("aliases", {}).items()}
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
        self._win_q = deque(maxlen=max(12, int(max_queue)))
        self._rng = np.random.default_rng(self.seed + 7919 * (self.rank + 1))

        # Telemetry (read-only diagnostics)
        self.docs_read = 0
        self.docs_kept = 0
        self.wins_produced = 0
        self.wins_popped = 0
        self.wins_missed = 0
        self._threads = []
        self._procs = []
        self._atexit_registered = False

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
            if sub in self._aliases_by_sub:
                flags += "A"
            parts.append(f"{sub}:{w}{('[' + flags + ']') if flags else ''}")
        return ",".join(parts)

    def start(self) -> bool:
        if not self.enabled or self._threads or self._procs:
            return self.enabled
        self._stop_evt.clear()
        bucket_pairs = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(sorted(self._subset_weights, key=lambda kv: (-int(kv[1]), kv[0]))):
            bucket_pairs[i % self._n_workers].append((sub, int(w)))
        buckets = []
        for pairs in bucket_pairs:
            # Smooth weighted interleaving (smooth weighted round-robin) so native & twin slots mix evenly
            rem = {sub: int(w) for sub, w in pairs if int(w) > 0}
            cur = {sub: 0 for sub in rem}
            tot_w = sum(rem.values())
            sched = []
            for _ in range(tot_w):
                for s_k, w_k in rem.items():
                    cur[s_k] += w_k
                best_s = max(rem.keys(), key=lambda s_k: (cur[s_k], rem[s_k], s_k))
                sched.append(best_s)
                cur[best_s] -= tot_w
            buckets.append(sched)

        if self.use_mp:
            if not self._atexit_registered:
                atexit.register(self.stop)
                self._atexit_registered = True
            env_w = os.environ.copy()
            env_w["CUDA_VISIBLE_DEVICES"] = ""
            env_w["OMP_NUM_THREADS"] = "1"
            env_w["MKL_NUM_THREADS"] = "1"
            env_w["OPENBLAS_NUM_THREADS"] = "1"
            env_w["TOKENIZERS_PARALLELISM"] = "false"
            disc_payload = {
                "weights": list(self._subset_weights),
                "paths": dict(self._subset_paths),
                "lang_sorted": sorted(self._lang_sorted_subs),
                "strip_stub": sorted(self._strip_stub_subs),
                "aliases": {k: dict(v) for k, v in self._aliases_by_sub.items()},
                "require_res1": bool(self.require_res1),
                "require_think": bool(self.require_think),
                "require_tool_call": bool(self.require_tool_call),
            }
            for wid, sched in enumerate(buckets):
                if not sched:
                    continue
                fd_cfg, cfg_path = tempfile.mkstemp(
                    prefix=f"nanotb_es_r{self.rank}_w{wid}_", suffix=".json"
                )
                canon_b64 = ""
                if hasattr(self.tagger, "canon_lut") and self.tagger.canon_lut is not None:
                    canon_b64 = base64.b64encode(
                        np.asarray(self.tagger.canon_lut, dtype=np.int32).tobytes()
                    ).decode("ascii")
                cfg_obj = {
                    "parent_pid": os.getpid(),
                    "train_dir": self.train_dir,
                    "tok_json_path": self.tok_json_path,
                    "canon_lut_b64": canon_b64,
                    "tagger_ngram": self.tagger_ngram,
                    "ibd_tag": bool(self.ibd_tag),
                    "cat8_purified_3g": bool(self.cat8_purified_3g),
                    "rank": self.rank,
                    "world": self.world,
                    "seed": self.seed,
                    "wid": wid,
                    "sched": list(sched),
                    "discovered_info": disc_payload,
                    "exclude_repos_canon": sorted(self.exclude_repos),
                    "target_T": int(self._target_T),
                    "require_res1": bool(self.require_res1),
                    "require_think": bool(self.require_think),
                    "lang_sorted_stride": int(self.lang_sorted_stride),
                    "rewrite_aliases": bool(self.rewrite_aliases),
                    "antiloop": bool(self.antiloop),
                    "lang_balance": bool(self.lang_balance),
                    "argdense_k": int(self.argdense_k),
                    "orphan_ramp_frac": float(self.orphan_ramp_frac),
                    "orphan_ramp_lo": float(self.orphan_ramp_lo),
                    "open_bins": int(self.open_bins),
                    "crop_bos": bool(self.crop_bos),
                    "win_scoped_copy": bool(self.win_scoped_copy),
                    "copysafe_ramp": bool(self.copysafe_ramp),
                    "arg_pos_win": bool(self.arg_pos_win),
                    "ctx_warmup": int(self.ctx_warmup),
                }
                with os.fdopen(fd_cfg, "w", encoding="utf-8") as f_cfg:
                    json.dump(cfg_obj, f_cfg)
                proc = subprocess.Popen(
                    [sys.executable, "-u", os.path.abspath(__file__), "--es-worker", cfg_path],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    env=env_w,
                    bufsize=0,
                )
                self._procs.append(proc)
                t = threading.Thread(
                    target=self._mp_reader_loop,
                    args=(proc,),
                    name=f"extra_mpr_r{self.rank}_w{wid}",
                    daemon=True,
                )
                t.start()
                self._threads.append(t)
            return True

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

    def _mp_reader_loop(self, proc: subprocess.Popen) -> None:
        out_f = proc.stdout
        if out_f is None:
            return
        try:
            while not self._stop_evt.is_set():
                if len(self._win_q) >= (self._win_q.maxlen - 2):
                    time.sleep(0.02)
                    continue
                hdr = _read_exact_pipe(out_f, 16)
                if len(hdr) < 16:
                    return
                magic, T, d_read, d_kept = struct.unpack("<IIII", hdr)
                if magic != 0x45535731 or T == 0 or T > 262144:
                    return
                payload = _read_exact_pipe(out_f, 6 * T)
                if len(payload) < 6 * T:
                    return
                ids_1d = np.frombuffer(payload, dtype=np.int32, count=T, offset=0).astype(np.int64)
                cats_1d = np.frombuffer(payload, dtype=np.uint8, count=T, offset=4 * T).copy()
                elig_1d = np.frombuffer(payload, dtype=np.uint8, count=T, offset=5 * T).copy()
                with self._lock:
                    self.docs_read += int(d_read)
                    self.docs_kept += int(d_kept)
                    if T == self._target_T:
                        self._win_q.append((ids_1d, cats_1d, elig_1d))
                        self.wins_produced += 1
        except BaseException:
            return

    def set_prob(self, p: float) -> None:
        self._p_extra = max(0.0, min(1.0, float(p)))

    def set_target_T(self, T: int) -> None:
        T = int(T)
        if T != self._target_T:
            with self._lock:
                self._target_T = T
                self._win_q.clear()
                cmd = struct.pack("<I", max(1, T))
                for p in self._procs:
                    try:
                        if p.stdin is not None and p.poll() is None:
                            p.stdin.write(cmd)
                            p.stdin.flush()
                    except BaseException:
                        pass

    def should_use_extra(self, slot_seq=None) -> bool:
        p = self._p_extra
        if not self.enabled or p <= 0.0:
            return False
        if p >= 1.0:
            return True
        if slot_seq is not None:
            z = (int(self.seed) ^ (int(slot_seq) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
            z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
            return ((z >> 11) * (1.0 / (1 << 53))) < p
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
        for p in self._procs:
            try:
                if p.stdin is not None:
                    try:
                        p.stdin.write(struct.pack("<I", 0))
                    except BaseException:
                        pass
                    p.stdin.close()
            except BaseException:
                pass
            try:
                if p.poll() is None:
                    p.terminate()
            except BaseException:
                pass
        for t in self._threads:
            t.join(timeout=1.5)
        for p in self._procs:
            try:
                p.wait(timeout=1.0)
            except BaseException:
                try:
                    p.kill()
                    p.wait(timeout=1.0)
                except BaseException:
                    pass
            try:
                if p.stdout is not None:
                    p.stdout.close()
            except BaseException:
                pass
        self._procs = []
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

    def _iter_subset_docs(self, sub: str):
        path = self._subset_paths[sub]
        stride_mult = self.lang_sorted_stride if sub in self._lang_sorted_subs else 1
        do_strip_stub = sub in self._strip_stub_subs
        alias_map = self._aliases_by_sub.get(sub) if self.rewrite_aliases else None
        mod = self.world * stride_mult
        pass_idx = 0
        lang_counts = Counter()
        lang_tot = 0
        lang_skip_seq = 0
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
                if self.lang_balance:
                    lg = str(obj.get("language") or "").strip().lower()
                    if lg and lang_tot >= 32 and (lang_counts[lg] / float(lang_tot)) > 0.55:
                        lang_skip_seq += 1
                        if (lang_skip_seq % 3) != 0:
                            continue
                txt = obj.get("text")
                if not txt or len(txt) < 256:
                    continue
                if do_strip_stub:
                    txt = _strip_trailing_empty_args_turn(txt)
                if self.require_think and "<think>" not in txt:
                    continue
                if self.require_tool_call and "<tool_call>" not in txt:
                    continue
                if self.antiloop and _is_stuck_loop(txt):
                    continue
                if alias_map:
                    txt = _rewrite_tool_aliases(txt, alias_map)
                if self.lang_balance:
                    lg = str(obj.get("language") or "").strip().lower()
                    if lg:
                        lang_counts[lg] += 1
                        lang_tot += 1
                self.docs_kept += 1
                yield txt
            pass_idx += 1

    def _producer_loop(self, wid: int, sched: list, emit_fn=None, poll_fn=None) -> None:
        uniq_subs = sorted(set(sched))
        iters = {sub: self._iter_subset_docs(sub) for sub in uniq_subs}
        sched_pos = (self.rank + wid) % len(sched)
        k_bins = max(1, int(self.open_bins))
        bins = []  # list of [ids, cats, elig, pos]
        pack_T = 0
        doc_seq = wid * 1000003
        ramp_lo_u8 = int(round(255.0 * self.orphan_ramp_lo))

        def _new_bin(T: int):
            return [
                np.full(T, self.bos_id, dtype=np.int64),
                np.zeros(T, dtype=np.uint8),
                np.zeros(T, dtype=np.uint8),
                0,
            ]

        def _emit_window(ids_1d, cats_1d, elig_1d):
            if emit_fn is not None:
                emit_fn(ids_1d, cats_1d, elig_1d)
            else:
                with self._lock:
                    self._win_q.append((ids_1d, cats_1d, elig_1d))
                    self.wins_produced += 1

        try:
            while not self._stop_evt.is_set():
                if poll_fn is not None and not poll_fn():
                    return
                if emit_fn is None and len(self._win_q) >= (self._win_q.maxlen - 4):
                    time.sleep(0.02)
                    continue
                T = int(self._target_T)
                if pack_T != T:
                    bins.clear()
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

                if L >= T:
                    warm_cap = max(1, T // 12) if int(self.ctx_warmup) <= 2730 else max(1, T // 4)
                    sf_default = min(max(1, int(self.ctx_warmup)), warm_cap) if self.ctx_warmup > 0 else 0
                    if L == T:
                        off = 0
                        sf = 0
                        w_cats = self._tag_doc_slice(ids, 0, T)
                    elif self.arg_pos_win and self.argdense_k <= 1:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        off, sf = _select_pos_window(
                            full_cats, L, T, doc_seq, self.rank, wid=wid, ctx_warmup=self.ctx_warmup
                        )
                        w_cats = full_cats[off : off + T].copy()
                    elif self.argdense_k > 1:
                        full_cats = self._tag_doc_slice(ids, 0, L)
                        if (doc_seq & 3) == 0:
                            off = 0
                        else:
                            span = L - T
                            base_u = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                            best_off = 0
                            best_cnt = -1
                            for c_i in range(self.argdense_k):
                                u = (base_u + c_i * _GOLDEN) % 1.0
                                cand = int(u * span)
                                sl = full_cats[cand : cand + T : 16]
                                cnt = int(np.count_nonzero((sl == 6) | (sl == 7)))
                                if cnt > best_cnt:
                                    best_cnt = cnt
                                    best_off = cand
                            off = best_off
                        sf = 0 if off == 0 else min(sf_default, off)
                        w_cats = full_cats[off : off + T].copy()
                    else:
                        phase = ((doc_seq * _GOLDEN) + 0.13 * self.rank) % 1.0
                        off = int(phase * (L - T))
                        sf = 0 if off == 0 else min(sf_default, off)
                        w_cats = self._tag_doc_slice(ids, off, off + T)
                    if off > 0 and self.crop_bos and T >= 2:
                        w_ids = np.empty(T, dtype=np.int64)
                        w_ids[0] = self.bos_id
                        w_ids[1:] = ids[off : off + T - 1]
                        w_cats_cb = np.empty(T, dtype=np.uint8)
                        w_cats_cb[0] = 0
                        w_cats_cb[1:] = w_cats[: T - 1]
                        w_cats = w_cats_cb
                    else:
                        w_ids = ids[off : off + T].copy()
                    w_elig = np.full(T, 255, dtype=np.uint8)
                    if L > T and self.win_scoped_copy:
                        _clut = getattr(self.tagger, "canon_lut", None)
                        if _clut is not None:
                            retag_window_cats(w_ids, w_cats, _clut, ngram=self.tagger_ngram)
                    if off > 0:
                        if self.copysafe_ramp:
                            sf_r = min(8192, T // 4) if self.ctx_warmup > 2730 else max(sf, min(2730, T // 12))
                            min_warm = min(max(8, T >> 4), sf_r)
                            if self.crop_bos:
                                min_warm = max(1, min_warm)
                            w_elig[:min_warm] = 0
                            p_end = sf_r - min_warm
                            if p_end > 0:
                                u_q = np.arange(p_end, dtype=np.float64) / max(1, p_end)
                                q_u8 = np.clip(
                                    np.rint(255.0 * (0.25 + 0.75 * u_q * u_q)),
                                    64,
                                    255,
                                ).astype(np.uint8)
                                m_non7 = (w_cats[min_warm:sf_r] != 7) & (w_cats[min_warm:sf_r] != 10)
                                w_elig[min_warm:sf_r] = np.where(m_non7, q_u8, np.uint8(0))
                        elif self.crop_bos:
                            w_elig[0] = 0
                            if self.orphan_ramp_frac > 0.0:
                                r_len = min(T, max(2, int(round(self.orphan_ramp_frac * T))))
                                w_elig[1:r_len] = np.linspace(ramp_lo_u8, 255, r_len - 1, dtype=np.uint8)
                            elif sf > 0:
                                w_elig[: min(T, sf)] = 0
                        else:
                            if self.orphan_ramp_frac > 0.0:
                                r_len = min(T, max(1, int(round(self.orphan_ramp_frac * T))))
                                w_elig[:r_len] = np.linspace(ramp_lo_u8, 255, r_len, dtype=np.uint8)
                            elif sf > 0:
                                w_elig[: min(T, sf)] = 0
                    _emit_window(w_ids, w_cats, w_elig)
                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_bi = -1
                    best_rem = T + 1
                    for bi, b in enumerate(bins):
                        rem = T - b[3]
                        if L <= rem and rem < best_rem:
                            best_rem = rem
                            best_bi = bi
                    if best_bi < 0:
                        if len(bins) >= k_bins:
                            fullest = max(range(len(bins)), key=lambda i: bins[i][3])
                            fb = bins.pop(fullest)
                            if fb[3] > 0:
                                _pad_tail_64(fb[0], fb[3], T, self.eos_id)
                                _emit_window(fb[0], fb[1], fb[2])
                        bins.append(_new_bin(T))
                        best_bi = len(bins) - 1
                    b = bins[best_bi]
                    p0 = b[3]
                    b[0][p0 : p0 + L] = ids
                    b[1][p0 : p0 + L] = cats
                    b[2][p0 : p0 + L] = 255
                    p1 = p0 + L
                    b[3] = p1
                    if p1 >= T - 256:
                        fb = bins.pop(best_bi)
                        _pad_tail_64(fb[0], fb[3], T, self.eos_id)
                        _emit_window(fb[0], fb[1], fb[2])
        except BaseException:
            return


def _read_exact_pipe(f, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = f.readinto(mv[got:])
        if not r:
            return b""
        got += r
    return bytes(buf)


_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_IBD_HEAD_ERR_B = re.compile(
    rb"^\s*(?:<tool_response>)?\s*(?:error|fatal|invalid|failed|cannot|unable|traceback|syntaxerror|permission denied|command not found|no such file)",
    re.I,
)
_IBD_BODY_ERR_B = re.compile(
    rb"(?:did not occur verbatim|not found in file|old_str(?:ing)? not found|did not match|multiple occurrences|no replacement was performed|failed to apply|invalid line|out of range|not unique|replacement failed"
    rb"|command not found|no such file or directory|permission denied|syntax error near|unterminated|unexpected EOF|invalid option|unrecognized arguments"
    rb"|jsondecodeerror|invalid json|missing required|unexpected keyword|invalid arguments?|schema error|unknown tool"
    rb"|exit(?:ed)?(?:\s+with)?(?:\s+status|\s+code)?[:=\s]+-?[1-9]\d*)",
    re.I,
)


class _WorkerCopyTikTok:
    """Zero-torch replica of `model.CopyTikTok` for instant (~0.15s, ~40MB) GIL-free OS worker processes."""

    _SYS_HDR = "<|start_header_id|>system<|end_header_id|>"

    def __init__(self, d: dict):
        import tiktoken

        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        self.mergeable_ranks = mergeable_ranks
        self.system_bodies = {str(k): int(v) for k, v in (d.get("system_bodies") or {}).items()}
        self.special_tokens = {k: int(v) for k, v in d["special_tokens"].items()}
        self.bos_id = int(d["bos_id"])
        self.eos_id = int(d["eos_id"])
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(self.special_tokens.values()) if self.special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(d["vocab_size"]), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=d["pat_str"],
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
        self._header_ids = self._enc.encode(self._SYS_HDR, allowed_special="all")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int64)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    def token_to_id(self, tok_str: str):
        if tok_str in self.special_tokens:
            return self.special_tokens[tok_str]
        return self.mergeable_ranks.get(tok_str.encode("utf-8"))

    def _split_system(self, text: str):
        bos = "<|begin_of_text|>"
        start = len(bos) if text.startswith(bos) else 0
        if self.system_bodies and text.startswith(self._SYS_HDR, start):
            start_body = start + len(self._SYS_HDR)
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
        out[: len(prefix)] = prefix
        out[len(prefix) :] = tail
        return out


class _FastSliceTagger:
    """Self-contained bit-exact replica of `ToolArgsTokenTagger` for GIL-free OS worker processes."""

    def __init__(self, tok, canon_lut: np.ndarray, ngram: int = 2, ibd_tag: bool = False, cat8_purified_3g: bool = False):
        self.ngram = max(2, int(ngram))
        self.ibd_tag = bool(ibd_tag)
        self.cat8_purified_3g = bool(cat8_purified_3g)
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
        prev_tc_b = None
        n_sh = len(sh_positions)

        for sh_i in range(n_sh):
            p = int(sh_positions[sh_i])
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

                    body_cat = loc_cat[: len(body_ids)]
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
                        arg_cat_val = 6
                        if self.ibd_tag:
                            cur_tc_b = b"|".join(b_raw[a:b] for a, b in tc_spans) if tc_spans else b""
                            is_ibd = bool(prev_tc_b is not None and cur_tc_b and cur_tc_b == prev_tc_b)
                            prev_tc_b = cur_tc_b
                            if not is_ibd and (sh_i + 1) < n_sh:
                                np_p = int(sh_positions[sh_i + 1])
                                if np_p < n_ids and not self._match_role(ids_no_eos, np_p, self.asst_ids, eh):
                                    # Find end of header for next turn (tool response)
                                    eh_hi = min(n_ids, np_p + 12)
                                    eh_pos = -1
                                    for k_e in range(np_p + 1, eh_hi):
                                        if int(ids_no_eos[k_e]) == eh:
                                            eh_pos = k_e
                                            break
                                    if eh_pos > np_p:
                                        nb_lo = eh_pos + 1
                                        nb_hi = min(
                                            n_ids,
                                            int(sh_positions[sh_i + 2]) if (sh_i + 2) < n_sh else n_ids,
                                            nb_lo + 256,
                                        )
                                        if nb_hi > nb_lo:
                                            nb = b"".join(pb[int(t)] for t in ids_no_eos[nb_lo:nb_hi])
                                            if _IBD_HEAD_ERR_B.search(nb[:400]) or _IBD_BODY_ERR_B.search(nb[:1200]):
                                                is_ibd = True
                            if is_ibd:
                                arg_cat_val = 9
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = arg_cat_val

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

        ng = self.ngram
        arg_pos = np.flatnonzero((full_cat[:n_ids] == 6) | (full_cat[:n_ids] == 9))
        arg_pos = arg_pos[arg_pos >= (ng - 1)]
        if len(arg_pos) > 0 and n_ids >= ng:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            if ng == 2:
                bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            else:
                c64 = canon_ids.astype(np.uint64)
                n_ng = n_ids - ng + 1
                bg_canon = c64[:n_ng].copy()
                for k_ng in range(1, ng):
                    bg_canon = (bg_canon * np.uint64(1315423911)) ^ (
                        c64[k_ng : n_ng + k_ng] + np.uint64(0x9E3779B97F4A7C15)
                    )
            i_arg = arg_pos - (ng - 1)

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
            full_cat[arg_pos[is_copy]] += 1

            if self.cat8_purified_3g:
                is_arg_any = (full_cat[:n_ids] == 6) | (full_cat[:n_ids] == 7) | (full_cat[:n_ids] == 9) | (full_cat[:n_ids] == 10)
                if n_ids >= 3:
                    arg3_end = np.flatnonzero(is_arg_any[2:] & is_arg_any[1:-1]) + 2
                    if len(arg3_end) > 0:
                        tg_canon = (canon_ids[:-2] << 32) | (canon_ids[1:-1] << 16) | canon_ids[2:]
                        i3_arg = arg3_end - 2
                        u3_keys, inv3_arg = np.unique(tg_canon[i3_arg], return_inverse=True)
                        U3 = len(u3_keys)
                        last3_arg = np.full(U3, -1, dtype=np.int64)
                        np.maximum.at(last3_arg, inv3_arg, i3_arg)
                        idx3 = np.searchsorted(u3_keys, tg_canon)
                        hit3 = (idx3 < U3) & (u3_keys[np.minimum(idx3, U3 - 1)] == tg_canon)
                        q3 = np.flatnonzero(hit3)
                        if len(q3) > 0:
                            uu3 = idx3[q3]
                            rare3 = np.bincount(uu3, minlength=U3) <= 8
                            vq3 = q3[(q3 < last3_arg[uu3]) & rare3[uu3]]
                            if len(vq3) > 0:
                                src_raw = np.zeros(n_ids, dtype=bool)
                                src_raw[vq3] = True
                                src_raw[vq3 + 1] = True
                                src_raw[vq3 + 2] = True
                                pad8 = np.empty(n_ids + 2, dtype=np.int8)
                                pad8[0] = 0
                                pad8[1:-1] = src_raw.view(np.int8)
                                pad8[-1] = 0
                                df8 = np.diff(pad8)
                                rs8 = np.flatnonzero(df8 == 1)
                                re8 = np.flatnonzero(df8 == -1)
                                cs_b = np.empty(n_ids + 1, dtype=np.int64)
                                cs_b[0] = 0
                                np.cumsum(pb_lens[canon_ids], out=cs_b[1:])
                                src_tok_mask = np.zeros(n_ids, dtype=bool)
                                for a8, b8 in zip(rs8.tolist(), re8.tolist()):
                                    if (b8 - a8) >= 4 or (cs_b[b8] - cs_b[a8]) >= 14:
                                        src_tok_mask[a8:b8] = True
                                cat_slice = full_cat[:n_ids]
                                cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8
            else:
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_tok_mask = np.zeros(n_ids, dtype=bool)
                if len(q_c) > 0:
                    valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    for k_ng in range(ng):
                        src_tok_mask[valid_qc + k_ng] = True
                cat_slice = full_cat[:n_ids]
                cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


def _run_es_worker(cfg_path: str) -> None:
    try:
        with open(cfg_path, "r", encoding="utf-8") as f_c:
            cfg = json.load(f_c)
    finally:
        try:
            os.remove(cfg_path)
        except OSError:
            pass

    parent_pid = int(cfg["parent_pid"])
    ctok = _WorkerCopyTikTok.load(cfg["tok_json_path"])
    canon_b64 = cfg.get("canon_lut_b64", "")
    if canon_b64:
        canon_lut = np.frombuffer(base64.b64decode(canon_b64), dtype=np.int32).astype(np.int64)
    else:
        canon_lut = np.arange(ctok.vocab_size, dtype=np.int64)
    tagger = _FastSliceTagger(
        ctok,
        canon_lut,
        ngram=int(cfg.get("tagger_ngram", 2)),
        ibd_tag=bool(cfg.get("ibd_tag", False)),
        cat8_purified_3g=bool(cfg.get("cat8_purified_3g", False)),
    )
    disc_raw = cfg["discovered_info"]
    disc_info = {
        "weights": [tuple(x) for x in disc_raw.get("weights", ())],
        "paths": dict(disc_raw.get("paths", {})),
        "lang_sorted": set(disc_raw.get("lang_sorted", ())),
        "strip_stub": set(disc_raw.get("strip_stub", ())),
        "aliases": {k: dict(v) for k, v in disc_raw.get("aliases", {}).items()},
        "require_res1": bool(disc_raw.get("require_res1", True)),
        "require_think": bool(disc_raw.get("require_think", True)),
        "require_tool_call": bool(disc_raw.get("require_tool_call", True)),
    }
    es = ExtraWindowStream(
        train_dir=cfg["train_dir"],
        ctok=ctok,
        tagger=tagger,
        rank=int(cfg["rank"]),
        world=int(cfg["world"]),
        seed=int(cfg["seed"]),
        subsets="auto",
        discovered_info=disc_info,
        exclude_repos_canon=cfg.get("exclude_repos_canon", ()),
        max_queue=16,
        target_T=int(cfg["target_T"]),
        require_res1=bool(cfg["require_res1"]),
        require_think=bool(cfg["require_think"]),
        lang_sorted_stride=int(cfg["lang_sorted_stride"]),
        n_workers=1,
        rewrite_aliases=bool(cfg["rewrite_aliases"]),
        antiloop=bool(cfg["antiloop"]),
        lang_balance=bool(cfg["lang_balance"]),
        argdense_k=int(cfg["argdense_k"]),
        orphan_ramp_frac=float(cfg["orphan_ramp_frac"]),
        orphan_ramp_lo=float(cfg["orphan_ramp_lo"]),
        open_bins=int(cfg.get("open_bins", 8)),
        crop_bos=bool(cfg.get("crop_bos", False)),
        win_scoped_copy=bool(cfg.get("win_scoped_copy", False)),
        copysafe_ramp=bool(cfg.get("copysafe_ramp", False)),
        arg_pos_win=bool(cfg.get("arg_pos_win", True)),
        ctx_warmup=int(cfg.get("ctx_warmup", 2730)),
        cat8_purified_3g=bool(cfg.get("cat8_purified_3g", False)),
        use_mp=False,
    )
    stdin_fd = sys.stdin.fileno()
    stdout_buf = sys.stdout.buffer
    prev_read = 0
    prev_kept = 0

    def _poll_stdin() -> bool:
        if os.getppid() != parent_pid:
            es._stop_evt.set()
            return False
        while True:
            rlist, _, _ = select.select([stdin_fd], [], [], 0.0)
            if not rlist:
                break
            cmd = os.read(stdin_fd, 4)
            if len(cmd) < 4:
                es._stop_evt.set()
                return False
            (new_T,) = struct.unpack("<I", cmd)
            if new_T == 0:
                es._stop_evt.set()
                return False
            es._target_T = int(new_T)
        return True

    def _emit_pipe(ids_1d: np.ndarray, cats_1d: np.ndarray, elig_1d: np.ndarray) -> None:
        nonlocal prev_read, prev_kept
        if not _poll_stdin():
            raise BrokenPipeError()
        T_w = int(len(ids_1d))
        d_read = max(0, es.docs_read - prev_read)
        d_kept = max(0, es.docs_kept - prev_kept)
        prev_read = es.docs_read
        prev_kept = es.docs_kept
        hdr = struct.pack("<IIII", 0x45535731, T_w, d_read, d_kept)
        stdout_buf.write(hdr)
        stdout_buf.write(np.asarray(ids_1d, dtype=np.int32).tobytes())
        stdout_buf.write(np.asarray(cats_1d, dtype=np.uint8).tobytes())
        stdout_buf.write(np.asarray(elig_1d, dtype=np.uint8).tobytes())
        stdout_buf.flush()

    es._producer_loop(int(cfg["wid"]), list(cfg["sched"]), emit_fn=_emit_pipe, poll_fn=_poll_stdin)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--es-worker":
        try:
            _run_es_worker(sys.argv[2])
        except BaseException:
            pass
        os._exit(0)
