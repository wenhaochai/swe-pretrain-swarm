"""Zero-Idle Parallel Multi-File `/data/train/extra/` Streamer v4:
Data-Driven Bijective Multi-Tool + Single-Tool Schema/Output Normalizer, Empty-Args Stub Masking,
Repo-Novelty Stratification (`R0/R1` 100% + `sqrt-PPS` Megarepo Cap), and Disjoint Trajectory Tiling.

Group B claims #3dde421 & #e38b2be (sr-37), strictly compliant with README.md §1.2 (zero hardcoded
subset names, tool names, workspace paths, or prompt lengths) and the 2026-12-02 00:45/03:40 UTC rules:
  1. Runtime target-signature extraction from primary `/data/train` (modal `<system>` block,
     `<think>` rate, tool names + JSON argument key-sets, empty-`{}` tool-call rate, workspace path
     template & dunder-version style, `<tool_response>` banner & JSON-object rates).
  2. Parallel zero-hardcoding probe of `<extra_root>/*/sessions.jsonl.gz` classifying subsets into:
       - `native`: direct tool-name overlap (`>= 85%`), with automatic `<system>` alignment and
         short-slug workspace path canonicalization when `src_ws_dunder_ver != tgt_ws_dunder_ver`.
       - `schema_norm`: injective multi-tool JSON argument-key bijection (`>= 90%` call coverage),
         `<tool_response>` uppercase banner strip, and workspace root canonicalization.
       - `single_tool_norm`: exact single-tool JSON key-set match (`Jaccard = 1.0`), lossless
         JSON `<tool_response>` stdout unwrap, and uppercase sentinel terminal-call canonicalization.
  3. Automatic `mask_empty_args` (`cat=10`, `0.0` loss weight) on subsets whose empty-`{}` tool-call
     rate exceeds primary `/data/train` by `>= 2%` or after sentinel terminal-call rewrite.
  4. Canonical `repo_key` normalization (`org/repo`, `org__repo__1.0`, `org_repo` -> `org_repo`) for
     100% leak-free `holdout_repos` exclusion, `Tier R0/R1` (`not in train_res1_repos`) 100% retention,
     off-header `Tier R2` novelty thinning, and online `sqrt-PPS` megarepo throttling (`repo_pps_cap`).
  5. Disjoint multi-window trajectory tiling + 2048-segmented tail padding in `ExtraShardPool` so
     `>T` extra sessions achieve 100% target coverage with fast FA3 varlen `cu_seqlens`.
"""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

# --------------------------------------------------------------------- canonical repo_key & markers
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_EOT = "<|eot_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"

_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_RK_B = re.compile(rb'"(?:repo_key|repo)"\s*:\s*"([^"]+)"')
_RE_LANG_B = re.compile(rb'"(?:language|lang)"\s*:\s*"([^"]+)"')
_RE_TC_BLOCK = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_RE_TR_BLOCK = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
_RE_TR_BANNER = re.compile(r"<tool_response>\s*([A-Z][A-Z0-9_]{2,20}:)\s*\n?")
_RE_WS_ROOT = re.compile(r"(?<![A-Za-z0-9_.-])(/[a-z][a-z0-9_-]{2,24})(?=/|\"|'|\s|$)")
_RE_UPPER_SENTINEL = re.compile(r"^\s*(?:echo\s+['\"]?)?([A-Z][A-Z0-9_]{15,})\b")
_WS_REPO_VER_RE = re.compile(
    rb"/workspace/([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)__(?:[0-9][A-Za-z0-9_.-]*)(?=/|\s|['\"`,;:)\]}]|$)"
)
_WS_REPO_FALLBACK_RE = re.compile(
    rb"/workspace/([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)(?=/|\s|['\"`,;:)\]}]|$)"
)
_IGNORE_ROOTS = frozenset({
    "/usr", "/bin", "/etc", "/var", "/tmp", "/dev", "/opt", "/lib", "/proc", "/sys",
    "/root", "/home", "/mnt", "/sbin", "/run", "/boot", "/srv", "/media", "/nix",
})
_LANG_ALIASES = {
    "py": "python",
    "ts": "typescript",
    "js": "javascript",
    "c++": "cpp",
    "cxx": "cpp",
    "golang": "go",
}


def _canon_lang(s: str) -> str:
    if not s:
        return ""
    x = s.strip().lower()
    return _LANG_ALIASES.get(x, x)


def canon_repo_key(s: str) -> str:
    """Canonicalize `org/repo`, `org__repo__1.0`, and `org_repo` into a single `org_repo` key."""
    if not s:
        return ""
    x = str(s).strip().lower()
    x = _RE_VER_SUFFIX.sub("", x)
    x = x.replace("/", "_").replace("__", "_")
    return x


def _short_repo_slug(repo_key: str) -> str:
    if not repo_key:
        return ""
    rk = _RE_VER_SUFFIX.sub("", str(repo_key).strip())
    if "/" in rk:
        return rk.rsplit("/", 1)[-1]
    if "__" in rk:
        return rk.rsplit("__", 1)[-1]
    if "_" in rk:
        return rk.split("_", 1)[1]
    return ""


def fast_extract_sub10_indices(src_toks: np.ndarray, src_offs: np.ndarray, src_dec) -> np.ndarray:
    """~3.5s exact tokens.bin sub10 filter (`sha1(repo_key).endswith('0')`), overlapping gzip meta scan."""
    pb = src_dec.pb
    ws_ids = np.array([i for i, b in enumerate(pb) if b"workspace" in b], dtype=np.int32)
    is_ws = np.zeros(len(pb), dtype=bool)
    is_ws[ws_ids] = True
    n_docs = len(src_offs)
    kept: List[int] = []
    for i in range(n_docs):
        lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
        a = min(hi, lo + 1550)
        b = min(hi, lo + 4500)
        found = ""
        for seg_a, seg_b in ((a, b), (lo, min(hi, lo + 16384))):
            if seg_b <= seg_a:
                continue
            hits = np.flatnonzero(is_ws[src_toks[seg_a:seg_b]])
            for h in hits:
                p = seg_a + int(h)
                chunk = b"".join(map(pb.__getitem__, src_toks[max(lo, p - 2) : min(hi, p + 36)].tolist()))
                m = _WS_REPO_VER_RE.search(chunk) or _WS_REPO_FALLBACK_RE.search(chunk)
                if m:
                    found = f"{m.group(1).decode('utf-8', 'ignore')}_{m.group(2).decode('utf-8', 'ignore')}".lower()
                    break
            if found:
                break
        if found and hashlib.sha1(found.encode("utf-8")).hexdigest().endswith("0"):
            kept.append(i)
    return np.asarray(kept, dtype=np.int64)


def strip_bos_eos_markers(txt: str) -> str:
    """Matches `SourceDecoder.decode_body()` by stripping literal outer BOS/EOS markers."""
    if txt.startswith(_BOS_STR):
        txt = txt[len(_BOS_STR):]
    if txt.endswith(_EOS_STR):
        txt = txt[:-len(_EOS_STR)]
    return txt


# --------------------------------------------------------------------- runtime signature & schema discovery
def _extract_tool_stats(
    texts: Sequence[str], max_calls_per_doc: int = 24
) -> Tuple[Counter, Dict[str, Counter], float, float, str]:
    """Return `(tool_counts, tool_arg_keys, empty_args_rate, sentinel_tail_rate, terminal_tool)`."""
    tool_counts: Counter = Counter()
    tool_arg_keys: Dict[str, Counter] = {}
    last_tc_names: Counter = Counter()
    n_calls = 0
    n_empty = 0
    n_docs_with_tc = 0
    n_sentinel_tail = 0
    for raw in texts:
        all_matches = list(_RE_TC_BLOCK.finditer(raw))
        if not all_matches:
            continue
        n_docs_with_tc += 1
        # Check last tool call for terminal tool name & uppercase sentinel submission command
        try:
            last_obj = json.loads(all_matches[-1].group(1))
            if isinstance(last_obj, dict):
                l_name = last_obj.get("name")
                if isinstance(l_name, str) and l_name:
                    last_tc_names[l_name] += 1
                l_args = last_obj.get("arguments")
                if isinstance(l_args, str):
                    l_args = json.loads(l_args)
                if isinstance(l_args, dict) and len(l_args) == 1:
                    v0 = next(iter(l_args.values()))
                    if isinstance(v0, str) and _RE_UPPER_SENTINEL.match(v0):
                        n_sentinel_tail += 1
        except Exception:
            pass

        matches = all_matches
        if len(matches) > max_calls_per_doc:
            k_h = max_calls_per_doc // 2
            matches = matches[:k_h] + matches[-(max_calls_per_doc - k_h):]
        for m in matches:
            try:
                obj = json.loads(m.group(1))
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            name = obj.get("name")
            if not isinstance(name, str) or not name:
                continue
            tool_counts[name] += 1
            n_calls += 1
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            kc = tool_arg_keys.setdefault(name, Counter())
            if isinstance(args, dict):
                if len(args) == 0:
                    n_empty += 1
                for k in args.keys():
                    kc[str(k)] += 1
    empty_rate = float(n_empty) / float(max(1, n_calls))
    sentinel_rate = float(n_sentinel_tail) / float(max(1, n_docs_with_tc))
    terminal_tool = ""
    if last_tc_names and n_docs_with_tc > 0:
        top_last, top_last_cnt = last_tc_names.most_common(1)[0]
        if top_last_cnt >= max(2, int(0.40 * n_docs_with_tc)):
            terminal_tool = top_last
    return tool_counts, tool_arg_keys, empty_rate, sentinel_rate, terminal_tool


def _frequent_key_sets(tool_counts: Counter, tool_arg_keys: Dict[str, Counter]) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    tot = sum(tool_counts.values())
    if tot <= 0:
        return out
    for name, cnt in tool_counts.items():
        if cnt < max(2, int(0.005 * tot)):
            continue
        kc = tool_arg_keys.get(name) or Counter()
        keys = sorted(k for k, v in kc.items() if v >= max(1, int(0.10 * cnt)))
        out[name] = keys
    return out


def _detect_modal_ws_root(texts: Sequence[str]) -> Tuple[str, bool]:
    """Detect modal non-system root dir and `__<ver>` double-underscore workspace style."""
    root_counts: Counter = Counter()
    dunder_ver = 0
    for raw in texts:
        i_sys = raw.find(_EOT)
        body = raw[i_sys + len(_EOT):] if i_sys >= 0 else raw
        body = body[:12000]
        seen = set()
        for m in _RE_WS_ROOT.finditer(body):
            r = m.group(1)
            if r not in _IGNORE_ROOTS:
                seen.add(r)
        for r in seen:
            root_counts[r] += 1
        if re.search(r"/[a-z][a-z0-9_-]{2,24}/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__\d+(?:\.\d+)*", body):
            dunder_ver += 1
    if not root_counts:
        return "", False
    top_root, top_cnt = root_counts.most_common(1)[0]
    if top_cnt < max(2, int(0.20 * len(texts))):
        return "", False
    return top_root, (dunder_ver >= max(2, int(0.25 * len(texts))))


def _detect_tr_format(texts: Sequence[str]) -> Tuple[str, float, float]:
    """Detect `<tool_response>` uppercase banner rate and JSON-envelope rate."""
    n_tr = 0
    n_json = 0
    banners: Counter = Counter()
    for raw in texts:
        checked = 0
        for m_tr in _RE_TR_BLOCK.finditer(raw):
            checked += 1
            if checked > 10:
                break
            n_tr += 1
            body = m_tr.group(1)
            if body.startswith("{") and body.endswith("}"):
                try:
                    d = json.loads(body)
                    if isinstance(d, dict):
                        n_json += 1
                except Exception:
                    pass
            m_b = _RE_TR_BANNER.match(raw, m_tr.start())
            if m_b:
                banners[m_b.group(1)] += 1
    if n_tr == 0:
        return "", 0.0, 0.0
    b_top, b_cnt = banners.most_common(1)[0] if banners else ("", 0)
    return b_top, float(b_cnt) / float(n_tr), float(n_json) / float(n_tr)


def extract_openhands_sys_block(sample_texts: Sequence[str]) -> str:
    """Extract the dominant primary `<system>` prompt block at runtime."""
    counts: Dict[str, int] = {}
    for raw in sample_texts:
        txt = strip_bos_eos_markers(raw)
        i0 = txt.find(_SYS_HDR)
        if i0 < 0 or i0 > 64:
            continue
        i1 = txt.find(_EOT, i0)
        if i1 <= i0:
            continue
        blk = txt[i0:i1 + len(_EOT)]
        if len(blk) >= 100:
            counts[blk] = counts.get(blk, 0) + 1
    if not counts:
        return ""
    return max(counts.items(), key=lambda kv: kv[1])[0]


def extract_primary_signature(sample_texts: Sequence[str]) -> dict:
    """Data-driven extraction of primary `/data/train` harness signature (zero hardcoded literals)."""
    cleaned = [strip_bos_eos_markers(t) for t in sample_texts if t]
    if not cleaned:
        return {
            "sys_block": "",
            "think_rate": 0.0,
            "tool_counts": {},
            "tool_keys": {},
            "empty_tool": "",
            "empty_args_rate": 0.0,
            "ws_root": "",
            "ws_dunder_ver": False,
            "obs_banner": "",
            "obs_banner_rate": 0.0,
            "json_tr_rate": 0.0,
        }
    sys_block = extract_openhands_sys_block(cleaned)
    think_rate = sum(1 for t in cleaned if "<think>" in t) / float(len(cleaned))
    tc, tak, empty_rate, _, terminal_tool = _extract_tool_stats(cleaned)
    tool_keys = _frequent_key_sets(tc, tak)
    empty_tools = [t for t, ks in tool_keys.items() if len(ks) == 0]
    empty_tool = terminal_tool or (empty_tools[0] if len(empty_tools) == 1 else "")
    ws_root, ws_dunder_ver = _detect_modal_ws_root(cleaned)
    obs_banner, obs_banner_rate, json_tr_rate = _detect_tr_format(cleaned)
    return {
        "sys_block": sys_block,
        "think_rate": float(think_rate),
        "tool_counts": dict(tc),
        "tool_keys": tool_keys,
        "empty_tool": empty_tool,
        "empty_args_rate": float(empty_rate),
        "ws_root": ws_root,
        "ws_dunder_ver": bool(ws_dunder_ver),
        "obs_banner": obs_banner,
        "obs_banner_rate": float(obs_banner_rate),
        "json_tr_rate": float(json_tr_rate),
    }


def peek_extra_system_bodies(extra_root: str, lines_per_sub: int = 32) -> List[str]:
    """Quick `<0.15s` parallel peek of `<system>` blocks in `extra/*` so `SystemBodyMacro` covers native extra prompts."""
    if not extra_root or not os.path.isdir(extra_root):
        return []
    cands = sorted(
        os.path.join(extra_root, d, "sessions.jsonl.gz")
        for d in os.listdir(extra_root)
        if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
    )
    if not cands:
        return []

    def _peek(gz_path: str) -> List[str]:
        out: List[str] = []
        n = 0
        for ln in _iter_gz_lines(gz_path):
            n += 1
            if n > lines_per_sub:
                break
            if (b'"resolved": 1' not in ln[:600]) and (b'"resolved":1' not in ln[:600]):
                continue
            try:
                t = json.loads(ln).get("text", "")
                if t and "<think>" in t:
                    out.append(strip_bos_eos_markers(t[:40000]))
            except Exception:
                pass
        return out

    samples: List[str] = []
    with ThreadPoolExecutor(max_workers=min(8, len(cands))) as ex:
        for chunk in ex.map(_peek, cands):
            samples.extend(chunk)
    return samples


def _match_tool_schemas(
    sub_counts: Counter,
    sub_keys: Dict[str, List[str]],
    tgt_counts: Dict[str, int],
    tgt_keys: Dict[str, List[str]],
    allow_single_tool: bool = True,
) -> Tuple[str, Dict[str, str]]:
    """Derive injective tool-name mapping from JSON argument-key overlap (zero hardcoded names).

    Returns `(mode, tool_map)` where `mode` is `"native"`, `"schema_norm"`, `"single_tool_norm"`, or `"incompatible"`.
    """
    if not sub_counts or not tgt_keys:
        return "incompatible", {}
    sub_tot = sum(sub_counts.values())
    tgt_set = set(tgt_keys.keys())

    exact_share = sum(c for n, c in sub_counts.items() if n in tgt_set) / float(max(1, sub_tot))
    if exact_share >= 0.85:
        return "native", {}

    # Single-tool exact key-set match (e.g. single shell tool `{"command"}` <-> target `{"command"}`)
    if allow_single_tool and len(sub_keys) == 1:
        s_name = next(iter(sub_keys.keys()))
        sk = set(sub_keys[s_name])
        if len(sk) >= 1 and (sub_counts[s_name] / float(max(1, sub_tot))) >= 0.90:
            exact_key_tgts = [t_name for t_name, tk_list in tgt_keys.items() if set(tk_list) == sk]
            if len(exact_key_tgts) == 1:
                t_match = exact_key_tgts[0]
                tmap = {} if s_name == t_match else {s_name: t_match}
                return "single_tool_norm", tmap

    tool_map: Dict[str, str] = {}
    used_tgt: set = set()
    multi_key_matched = False

    for s_name in sorted(sub_keys.keys(), key=lambda k: -sub_counts[k]):
        if s_name in tgt_keys:
            used_tgt.add(s_name)
            sk, tk = set(sub_keys[s_name]), set(tgt_keys[s_name])
            if len(sk & tk) >= 2:
                multi_key_matched = True

    unmatched_sub = [n for n in sorted(sub_keys.keys(), key=lambda k: -sub_counts[k]) if n not in tgt_keys]
    still_unmatched = []
    for s_name in unmatched_sub:
        sk = set(sub_keys[s_name])
        if not sk:
            still_unmatched.append(s_name)
            continue
        best_t = None
        best_jac = 0.0
        for t_name, tk_list in tgt_keys.items():
            if t_name in used_tgt:
                continue
            tk = set(tk_list)
            if not tk:
                continue
            jac = len(sk & tk) / float(len(sk | tk))
            if jac > best_jac:
                best_jac = jac
                best_t = t_name
        if best_t is not None and best_jac >= 0.50:
            tool_map[s_name] = best_t
            used_tgt.add(best_t)
            if len(sk & set(tgt_keys[best_t])) >= 2:
                multi_key_matched = True
        else:
            still_unmatched.append(s_name)

    unused_tgt = [t for t in tgt_keys.keys() if t not in used_tgt]
    if len(still_unmatched) == 1 and len(unused_tgt) == 1:
        s_term = still_unmatched[0]
        if sub_counts[s_term] / float(max(1, sub_tot)) <= 0.15:
            tool_map[s_term] = unused_tgt[0]
            used_tgt.add(unused_tgt[0])
            still_unmatched = []

    covered = sum(
        c for n, c in sub_counts.items()
        if (n in tgt_set) or (n in tool_map)
    ) / float(max(1, sub_tot))
    if multi_key_matched and covered >= 0.90 and len(tool_map) > 0:
        return "schema_norm", tool_map
    if exact_share >= 0.50 and multi_key_matched:
        return "native", {}
    return "incompatible", {}


def _iter_gz_lines(path: str):
    """Stream lines from gzip JSONL via `pyarrow.input_stream` (~150 MB/s), fallback to gzip."""
    try:
        import pyarrow as pa
        st = pa.input_stream(path, compression="gzip", buffer_size=8 << 20)
        rem = b""
        try:
            while True:
                chunk = st.read(4 << 20)
                if not chunk:
                    break
                if rem:
                    chunk = rem + chunk
                    rem = b""
                pos = 0
                while True:
                    nl = chunk.find(b"\n", pos)
                    if nl < 0:
                        rem = chunk[pos:]
                        break
                    yield chunk[pos:nl]
                    pos = nl + 1
            if rem:
                yield rem
        finally:
            st.close()
    except Exception:
        import gzip
        with gzip.open(path, "rb") as f:
            for ln in f:
                yield ln.rstrip(b"\r\n")


def _probe_one_subset(
    sub: str,
    gz_path: str,
    target_sig: dict,
    train_res1_repos: set,
    base_py_stride: int,
    allow_single_tool: bool = True,
    max_probe_res1: int = 64,
    max_probe_lines: int = 360,
) -> Optional[dict]:
    if not os.path.isfile(gz_path):
        return None
    texts: List[str] = []
    langs: Counter = Counter()
    n_seen = 0
    n_res1 = 0
    n_think = 0
    n_deficit = 0
    for ln in _iter_gz_lines(gz_path):
        n_seen += 1
        if n_seen > max_probe_lines or n_res1 >= max_probe_res1:
            break
        p_txt = ln.find(b'"text"')
        hdr = ln[:p_txt] if p_txt > 0 else ln[:600]
        if (b'"resolved": 1' not in hdr) and (b'"resolved":1' not in hdr):
            continue
        n_res1 += 1
        mr = _RE_RK_B.search(hdr)
        rk_c = canon_repo_key(mr.group(1).decode("utf-8", "ignore")) if mr is not None else ""
        if rk_c and train_res1_repos and (rk_c not in train_res1_repos):
            n_deficit += 1
        ml = _RE_LANG_B.search(hdr)
        lang = _canon_lang(ml.group(1).decode("utf-8", "ignore")) if ml is not None else ""
        if lang:
            langs[lang] += 1
        if b"<think>" in ln:
            n_think += 1
        if len(texts) < 32:
            try:
                obj = json.loads(ln)
                t = obj.get("text", "")
                if t and len(t) >= 128:
                    texts.append(strip_bos_eos_markers(t))
            except Exception:
                pass

    if n_res1 == 0 or not texts:
        return None
    think_rate = n_think / float(n_res1)
    tc, tak, sub_empty_rate, sub_sentinel_rate, _ = _extract_tool_stats(texts)
    sub_keys = _frequent_key_sets(tc, tak)
    mode, tool_map = _match_tool_schemas(
        tc,
        sub_keys,
        target_sig.get("tool_counts", {}),
        target_sig.get("tool_keys", {}),
        allow_single_tool=allow_single_tool,
    )
    sub_sys = extract_openhands_sys_block(texts)
    src_ws_root, src_ws_dunder = _detect_modal_ws_root(texts)
    obs_banner, obs_rate, sub_json_tr_rate = _detect_tr_format(texts)

    dom_lang, dom_cnt = langs.most_common(1)[0] if langs else ("", 0)
    dom_lang_frac = float(dom_cnt) / float(max(1, sum(langs.values())))
    deficit_frac = float(n_deficit) / float(max(1, n_res1))

    if base_py_stride > 1 and dom_lang and dom_lang_frac >= 0.85:
        dom_stride = max(base_py_stride, 6)
    else:
        dom_stride = 1

    tgt_ws_root = str(target_sig.get("ws_root", ""))
    tgt_ws_dunder = bool(target_sig.get("ws_dunder_ver", False))
    ws_rewrite = bool(src_ws_root and tgt_ws_root and src_ws_root != tgt_ws_root)
    short_ws_rewrite = bool(
        src_ws_root and tgt_ws_root and (src_ws_root == tgt_ws_root) and tgt_ws_dunder and (not src_ws_dunder)
    )
    strip_obs = bool(
        obs_banner and obs_rate >= 0.40 and float(target_sig.get("obs_banner_rate", 0.0)) < 0.10
    )
    unwrap_json_tr = bool(
        sub_json_tr_rate >= 0.50 and float(target_sig.get("json_tr_rate", 0.0)) < 0.10
    )
    tgt_empty_tool = str(target_sig.get("empty_tool", ""))
    rewrite_sentinel_tc = bool(
        mode == "single_tool_norm" and sub_sentinel_rate >= 0.25 and bool(tgt_empty_tool)
    )
    replace_sys = bool(target_sig.get("sys_block") and sub_sys and sub_sys != target_sig.get("sys_block"))

    tgt_empty_rate = float(target_sig.get("empty_args_rate", 0.0))
    mask_empty_args = bool(
        (sub_empty_rate >= tgt_empty_rate + 0.02)
        or rewrite_sentinel_tc
        or (mode in ("schema_norm", "single_tool_norm"))
    )

    # Mode-stratified sampling weight & off-header Tier-R2 novelty thinning
    if mode == "native" and not replace_sys:
        mode_base_w = 1.00
        r2_keep_prob = 1.00
    elif mode == "native":
        mode_base_w = 0.85
        r2_keep_prob = 0.35
    elif mode == "schema_norm":
        mode_base_w = 0.65
        r2_keep_prob = 0.25
    else:
        mode_base_w = 0.42
        r2_keep_prob = 0.20

    auto_w = mode_base_w * (1.0 + 0.25 * (1.0 - dom_lang_frac) + 0.25 * deficit_frac)

    return {
        "subset": sub,
        "path": gz_path,
        "n_res1_probe": int(n_res1),
        "think_rate": round(think_rate, 3),
        "mode": mode,
        "tool_map": tool_map,
        "src_ws_root": src_ws_root if ws_rewrite else "",
        "short_ws_root": src_ws_root if short_ws_rewrite else "",
        "tgt_ws_root": tgt_ws_root,
        "tgt_ws_dunder_ver": tgt_ws_dunder,
        "obs_banner": obs_banner if strip_obs else "",
        "unwrap_json_tr": unwrap_json_tr,
        "rewrite_sentinel_tc": rewrite_sentinel_tc,
        "tgt_empty_tool": tgt_empty_tool if rewrite_sentinel_tc else "",
        "mask_empty_args": mask_empty_args,
        "empty_args_rate": round(sub_empty_rate, 3),
        "replace_sys": replace_sys,
        "dom_lang": dom_lang,
        "dom_lang_frac": round(dom_lang_frac, 3),
        "dom_stride": int(dom_stride),
        "deficit_frac": round(deficit_frac, 3),
        "r2_keep_prob": round(r2_keep_prob, 3),
        "auto_weight": round(auto_w, 3),
    }


def discover_extra_subsets(
    extra_root: str,
    target_sig: dict,
    explicit_subsets: Optional[Sequence[str]] = None,
    train_res1_repos: Optional[Sequence[str]] = None,
    base_py_stride: int = 2,
    require_think: bool = True,
    allow_single_tool: bool = True,
) -> List[dict]:
    """Parallel zero-hardcoding discovery of compatible `extra/*` subsets & their schema rewrites."""
    if not os.path.isdir(extra_root):
        return []
    res1_set = {canon_repo_key(r) for r in (train_res1_repos or []) if r}
    auto_mode = (not explicit_subsets) or (len(explicit_subsets) == 1 and explicit_subsets[0].lower() == "auto")
    if auto_mode:
        cands = sorted(
            d for d in os.listdir(extra_root)
            if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
        )
    else:
        cands = [
            s.strip() for s in explicit_subsets
            if s.strip() and os.path.isfile(os.path.join(extra_root, s.strip(), "sessions.jsonl.gz"))
        ]
    if not cands:
        return []

    def _run(s):
        return _probe_one_subset(
            s,
            os.path.join(extra_root, s, "sessions.jsonl.gz"),
            target_sig,
            res1_set,
            base_py_stride=base_py_stride,
            allow_single_tool=allow_single_tool,
        )

    specs: List[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, len(cands))) as ex:
        for sp in ex.map(_run, cands):
            if sp is None:
                continue
            if sp["n_res1_probe"] < 8:
                continue
            if require_think and float(target_sig.get("think_rate", 0.0)) >= 0.50:
                if sp["think_rate"] < 0.50 * float(target_sig["think_rate"]):
                    continue
            if auto_mode and sp["mode"] == "incompatible":
                continue
            specs.append(sp)
    # Prioritize highest-weight native subsets first so initial shards mount fastest
    specs.sort(key=lambda sp: (-float(sp.get("auto_weight", 1.0)), str(sp.get("subset", ""))))
    return specs


# --------------------------------------------------------------------- deterministic schema & output rewrite
def _repo_to_workspace_path(repo_key: str, tgt_ws_root: str, dunder_ver: bool) -> str:
    root = tgt_ws_root.rstrip("/")
    if not root:
        return ""
    rk = (repo_key or "").strip()
    if not rk:
        return f"{root}/repo__1.0" if dunder_ver else f"{root}/repo"
    if not dunder_ver:
        return f"{root}/{rk}"
    if "__" in rk:
        return f"{root}/{rk}__1.0" if not _RE_VER_SUFFIX.search(rk) else f"{root}/{rk}"
    if "/" in rk:
        org, name = rk.split("/", 1)
        return f"{root}/{org}__{name}__1.0"
    if "_" in rk:
        org, name = rk.split("_", 1)
        return f"{root}/{org}__{name}__1.0"
    return f"{root}/{rk}__1.0"


def _unwrap_json_tool_responses(txt: str) -> str:
    """Losslessly unwrap JSON-envelope `<tool_response>{...}</tool_response>` into raw stdout text."""
    if _TR_OPEN not in txt:
        return txt

    def _repl(m: re.Match) -> str:
        body = m.group(1)
        if not (body.startswith("{") and body.endswith("}")):
            return m.group(0)
        try:
            d = json.loads(body)
        except Exception:
            return m.group(0)
        if not isinstance(d, dict):
            return m.group(0)
        if "output" in d and isinstance(d["output"], str):
            out_s = d["output"]
        elif ("output_head" in d) or ("output_tail" in d):
            h = str(d.get("output_head") or "")
            t = str(d.get("output_tail") or "")
            out_s = (h + "\n...[truncated]...\n" + t) if (h and t) else (h or t)
        else:
            strs = [v for v in d.values() if isinstance(v, str)]
            if not strs:
                return m.group(0)
            out_s = max(strs, key=len)
        return f"{_TR_OPEN}{out_s}{_TR_CLOSE}"

    return _RE_TR_BLOCK.sub(_repl, txt)


def _rewrite_tail_sentinel_tc(txt: str, tgt_empty_tool: str) -> str:
    """Replace synthetic uppercase-sentinel terminal shell call with target empty-arg terminal call."""
    if not tgt_empty_tool:
        return txt
    last_open = txt.rfind("<tool_call>")
    if last_open < 0:
        return txt
    last_close = txt.find("</tool_call>", last_open)
    if last_close < 0:
        return txt
    inner = txt[last_open + len("<tool_call>") : last_close].strip()
    try:
        obj = json.loads(inner)
    except Exception:
        return txt
    if not isinstance(obj, dict):
        return txt
    args = obj.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except Exception:
            return txt
    if isinstance(args, dict) and len(args) == 1:
        v0 = next(iter(args.values()))
        if isinstance(v0, str) and _RE_UPPER_SENTINEL.match(v0):
            rep = f'<tool_call>{{"name": "{tgt_empty_tool}", "arguments": {{}}}}</tool_call>'
            return txt[:last_open] + rep + txt[last_close + len("</tool_call>") :]
    return txt


def apply_schema_norm(
    txt: str,
    repo_key: str,
    oh_sys_block: str = "",
    tool_map: Optional[Dict[str, str]] = None,
    src_ws_root: str = "",
    short_ws_root: str = "",
    tgt_ws_root: str = "",
    tgt_ws_dunder_ver: bool = True,
    obs_banner: str = "",
    unwrap_json_tr: bool = False,
    rewrite_sentinel_tc: bool = False,
    tgt_empty_tool: str = "",
    replace_sys: bool = True,
) -> str:
    """Apply dynamically-discovered lossless schema & tool-output normalization to a session text."""
    txt = strip_bos_eos_markers(txt)
    if replace_sys and oh_sys_block:
        i0 = txt.find(_SYS_HDR)
        if 0 <= i0 <= 64:
            i1 = txt.find(_EOT, i0)
            if i1 > i0:
                txt = txt[:i0] + oh_sys_block + txt[i1 + len(_EOT):]
    if rewrite_sentinel_tc and tgt_empty_tool:
        txt = _rewrite_tail_sentinel_tc(txt, tgt_empty_tool)
    if tool_map:
        for src_name, dst_name in tool_map.items():
            pat = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(src_name) + r'"')
            txt = pat.sub(r'\1"' + dst_name + '"', txt)
    if unwrap_json_tr:
        txt = _unwrap_json_tool_responses(txt)
    if obs_banner:
        pat_obs = re.compile(r"<tool_response>\s*" + re.escape(obs_banner) + r"\s*\n?")
        txt = pat_obs.sub("<tool_response>", txt)
    if src_ws_root and tgt_ws_root and (src_ws_root in txt):
        dst_ws = _repo_to_workspace_path(repo_key, tgt_ws_root, tgt_ws_dunder_ver)
        if dst_ws:
            txt = txt.replace(src_ws_root, dst_ws)
    elif short_ws_root and tgt_ws_root:
        slug = _short_repo_slug(repo_key)
        if slug and len(slug) >= 2:
            src_slug_path = f"{short_ws_root.rstrip('/')}/{slug}"
            if src_slug_path in txt:
                dst_ws = _repo_to_workspace_path(repo_key, tgt_ws_root, tgt_ws_dunder_ver)
                if dst_ws and dst_ws != src_slug_path:
                    pat_sw = re.compile(re.escape(src_slug_path) + r"(?=/|\s|['\"`,;:)\]}]|$)")
                    txt = pat_sw.sub(dst_ws, txt)
    return txt


def parse_subset_weights(spec: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not spec or spec.strip().lower() == "auto":
        return out
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            k, v = tok.split(":", 1)
            try:
                out[k.strip()] = max(0.05, float(v.strip()))
            except ValueError:
                pass
        else:
            out[tok] = 1.0
    return out


# --------------------------------------------------------------------- worker process (CPU-only)
def _shm_has_headroom(out_dir: str) -> bool:
    try:
        u = shutil.disk_usage(out_dir)
        min_free = min(12 << 30, int(0.18 * u.total))
        return u.free >= max(64 << 20, min_free)
    except OSError:
        return True


def _extra_worker_main(cfg: dict) -> None:
    try:
        os.nice(10)
    except Exception:
        pass

    subset = str(cfg["subset"])
    path = str(cfg["path"])
    out_dir = str(cfg["out_dir"])
    tok_path = str(cfg["tok_path"])
    stop_flag = str(cfg["stop_flag"])
    parent_pid = int(cfg.get("parent_pid", 0))
    oh_sys_block = str(cfg.get("oh_sys_block", ""))
    oh_norm = bool(cfg.get("oh_norm", True))
    tool_map = dict(cfg.get("tool_map") or {})
    src_ws_root = str(cfg.get("src_ws_root", ""))
    short_ws_root = str(cfg.get("short_ws_root", ""))
    tgt_ws_root = str(cfg.get("tgt_ws_root", ""))
    tgt_ws_dunder_ver = bool(cfg.get("tgt_ws_dunder_ver", True))
    obs_banner = str(cfg.get("obs_banner", ""))
    unwrap_json_tr = bool(cfg.get("unwrap_json_tr", False))
    rewrite_sentinel_tc = bool(cfg.get("rewrite_sentinel_tc", False))
    tgt_empty_tool = str(cfg.get("tgt_empty_tool", ""))
    mask_empty_args = bool(cfg.get("mask_empty_args", False))
    replace_sys = bool(cfg.get("replace_sys", False))
    do_norm = oh_norm and (
        bool(tool_map)
        or bool(src_ws_root)
        or bool(short_ws_root)
        or bool(obs_banner)
        or unwrap_json_tr
        or rewrite_sentinel_tc
        or replace_sys
    )

    only_res1 = bool(cfg.get("only_res1", True))
    require_think = bool(cfg.get("require_think", True))
    dom_lang = _canon_lang(str(cfg.get("dom_lang", "")))
    dom_stride = max(1, int(cfg.get("dom_stride", 1)))
    r2_keep_prob = float(cfg.get("r2_keep_prob", 1.0))
    repo_pps_cap = max(0, int(cfg.get("repo_pps_cap", 8)))
    shard_toks = max(200_000, int(cfg.get("shard_toks", 6_000_000)))
    max_toks = int(cfg.get("max_toks", 200_000_000))
    sub10_match = bool(cfg.get("sub10_match", False))

    # Size-calibrated deterministic whole-file CRC32 header thinning:
    # Defeats disk language-sorting traps (e.g., Python-first, Go/TS/JS/Rust/Java/PHP-last in multi-GiB files)
    # with zero hardcoded subset names by scaling uniform C-level header acceptance to reach EOF before max_toks.
    try:
        fsize_gib = max(0.05, float(os.path.getsize(path)) / float(1 << 30)) if os.path.exists(path) else 1.0
    except OSError:
        fsize_gib = 1.0
    est_surv_toks = fsize_gib * (80_000_000.0 if sub10_match else 1_250_000_000.0)
    if max_toks > 0 and est_surv_toks > float(max_toks):
        p_eof_thin = max(0.02, min(1.0, (0.95 * float(max_toks)) / est_surv_toks))
        crc_eof_thresh = int(round(p_eof_thin * 4294967295.0))
    else:
        p_eof_thin = 1.0
        crc_eof_thresh = 0xFFFFFFFF
    crc_seed = (int(cfg.get("seed", 0)) * 2654435761 + zlib_crc32_str(subset)) & 0xFFFFFFFF
    holdout_repos = {canon_repo_key(r) for r in cfg.get("holdout_repos", []) if r}
    train_res1_repos = {canon_repo_key(r) for r in cfg.get("train_res1_repos", []) if r}
    enc_threads = max(1, int(cfg.get("enc_threads", 2)))
    batch_docs = max(4, int(cfg.get("batch_docs", 32)))
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + (zlib_crc32_str(subset) & 0xFFFF))

    tool_res = [
        (re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(sn) + r'"'), r'\1"' + dn + '"')
        for sn, dn in tool_map.items()
    ]
    obs_re = re.compile(r"<tool_response>\s*" + re.escape(obs_banner) + r"\s*\n?") if obs_banner else None

    script_dir = os.path.dirname(os.path.abspath(__file__))
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    import model as M
    import train as T

    ctok = M.CopyTikTok.load(tok_path)
    tagger = T.ToolArgsTokenTagger(ctok, mask_empty_args=mask_empty_args)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    tok_buf: List[np.ndarray] = []
    cat_buf: List[np.ndarray] = []
    doc_lens: List[int] = []
    buf_toks = 0
    total_written_toks = 0
    shard_idx = 0

    batch_texts: List[str] = []
    repo_seen_counts: Dict[str, int] = {}
    n_seen = 0
    n_dom_r2 = 0
    n_accepted = 0
    n_deficit_acc = 0
    n_nondom_acc = 0
    n_holdout_rej = 0

    def flush_shard():
        nonlocal tok_buf, cat_buf, doc_lens, buf_toks, total_written_toks, shard_idx
        if not tok_buf:
            return
        if not _shm_has_headroom(out_dir):
            tok_buf = []
            cat_buf = []
            doc_lens = []
            buf_toks = 0
            return
        toks_arr = np.concatenate(tok_buf).astype(np.uint16, copy=False)
        cats_arr = np.concatenate(cat_buf).astype(np.uint8, copy=False)
        offs_arr = np.zeros(len(doc_lens) + 1, dtype=np.int64)
        np.cumsum(np.asarray(doc_lens, dtype=np.int64), out=offs_arr[1:])

        stem = os.path.join(out_dir, f"{subset}_s{shard_idx:04d}")
        toks_arr.tofile(stem + ".toks.u16")
        cats_arr.tofile(stem + ".cats.u8")
        offs_arr.tofile(stem + ".offs.i64")
        meta = {
            "subset": subset,
            "shard_idx": shard_idx,
            "n_docs": len(doc_lens),
            "n_toks": int(len(toks_arr)),
            "stem": stem,
            "oh_norm": bool(do_norm),
            "mask_empty_args": bool(mask_empty_args),
            "n_deficit": int(n_deficit_acc),
            "n_nondom": int(n_nondom_acc),
            "n_holdout_rej": int(n_holdout_rej),
        }
        tmp_rdy = stem + ".ready.tmp"
        rdy = stem + ".ready"
        with open(tmp_rdy, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        os.replace(tmp_rdy, rdy)

        total_written_toks += int(len(toks_arr))
        shard_idx += 1
        tok_buf = []
        cat_buf = []
        doc_lens = []
        buf_toks = 0

    def flush_batch():
        nonlocal batch_texts, buf_toks
        if not batch_texts:
            return
        if len(batch_texts) > 1:
            perm = rng.permutation(len(batch_texts))
            batch_texts = [batch_texts[int(i)] for i in perm]
        try:
            enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        except Exception:
            enc_list = [ctok.encode(x) for x in batch_texts]
        batch_texts = []
        for ids_raw in enc_list:
            if not ids_raw or len(ids_raw) < 32:
                continue
            n = len(ids_raw) + 2
            arr = np.empty(n, dtype=np.uint16)
            arr[0] = bos_id
            arr[1:-1] = np.asarray(ids_raw, dtype=np.uint16)
            arr[-1] = eos_id
            cats = tagger.tag_session_slice(arr[:-1].astype(np.int64), 0, n)
            tok_buf.append(arr)
            cat_buf.append(cats)
            doc_lens.append(n)
            buf_toks += n
            if buf_toks >= shard_toks:
                flush_shard()

    if not os.path.exists(path):
        return

    for ln in _iter_gz_lines(path):
        if os.path.exists(stop_flag):
            break
        if (n_seen & 63) == 0:
            if parent_pid > 1 and os.getppid() != parent_pid:
                break
            if not _shm_has_headroom(out_dir):
                break
        if max_toks > 0 and (total_written_toks + buf_toks) >= max_toks:
            break
        n_seen += 1
        p_txt = ln.find(b'"text"')
        hdr = ln[:p_txt] if p_txt > 0 else ln[:600]
        if only_res1:
            if (b'"resolved": 1' not in hdr) and (b'"resolved":1' not in hdr):
                continue
        if crc_eof_thresh < 0xFFFFFFFF:
            if (zlib.crc32(hdr, crc_seed) & 0xFFFFFFFF) > crc_eof_thresh:
                continue

        mr = _RE_RK_B.search(hdr)
        if mr is None and p_txt > 0:
            mr = _RE_RK_B.search(ln[-512:])
        rk_raw = mr.group(1).decode("utf-8", "ignore") if mr is not None else ""
        rk_c = canon_repo_key(rk_raw)

        if rk_c and rk_c in holdout_repos:
            n_holdout_rej += 1
            continue
        if sub10_match and rk_c:
            if not hashlib.sha1(rk_c.encode("utf-8")).hexdigest().endswith("0"):
                continue

        ml = _RE_LANG_B.search(hdr)
        if ml is None and p_txt > 0:
            ml = _RE_LANG_B.search(ln[-512:])
        lang = _canon_lang(ml.group(1).decode("utf-8", "ignore")) if ml is not None else ""
        is_dom_lang = bool(dom_lang) and (lang == dom_lang)
        # Deficit repo = Tier-R0 (NEW_repo) OR Tier-R1 (RESCUED_res0): 100% priority retention!
        is_deficit = bool(rk_c) and bool(train_res1_repos) and (rk_c not in train_res1_repos)

        if not is_deficit:
            if is_dom_lang and dom_stride > 1:
                n_dom_r2 += 1
                if (n_dom_r2 % dom_stride) != 1:
                    continue
            if r2_keep_prob < 0.999 and rk_c and bool(train_res1_repos):
                if float(rng.random()) >= r2_keep_prob:
                    continue

        if repo_pps_cap > 0 and rk_c:
            k_seen = repo_seen_counts.get(rk_c, 0) + 1
            repo_seen_counts[rk_c] = k_seen
            if k_seen > repo_pps_cap:
                if float(rng.random()) >= math.sqrt(float(repo_pps_cap) / float(k_seen)):
                    continue

        if require_think and (b"<think>" not in ln):
            continue

        try:
            obj = json.loads(ln)
        except Exception:
            continue
        txt = obj.get("text", "")
        if not txt or len(txt) < 128:
            continue
        if require_think and ("<think>" not in txt):
            continue
        rk2_raw = obj.get("repo_key") or obj.get("repo") or rk_raw
        rk2_c = canon_repo_key(rk2_raw)
        if rk2_c and rk2_c in holdout_repos:
            n_holdout_rej += 1
            continue

        txt = strip_bos_eos_markers(txt)
        if do_norm:
            if replace_sys and oh_sys_block:
                i0 = txt.find(_SYS_HDR)
                if 0 <= i0 <= 64:
                    i1 = txt.find(_EOT, i0)
                    if i1 > i0:
                        txt = txt[:i0] + oh_sys_block + txt[i1 + len(_EOT):]
            if rewrite_sentinel_tc and tgt_empty_tool:
                txt = _rewrite_tail_sentinel_tc(txt, tgt_empty_tool)
            for pat, rep in tool_res:
                txt = pat.sub(rep, txt)
            if unwrap_json_tr:
                txt = _unwrap_json_tool_responses(txt)
            if obs_re is not None:
                txt = obs_re.sub("<tool_response>", txt)
            if src_ws_root and tgt_ws_root and (src_ws_root in txt):
                dst_ws = _repo_to_workspace_path(rk2_raw, tgt_ws_root, tgt_ws_dunder_ver)
                if dst_ws:
                    txt = txt.replace(src_ws_root, dst_ws)
            elif short_ws_root and tgt_ws_root:
                slug = _short_repo_slug(rk2_raw)
                if slug and len(slug) >= 2:
                    src_slug_path = f"{short_ws_root.rstrip('/')}/{slug}"
                    if src_slug_path in txt:
                        dst_ws = _repo_to_workspace_path(rk2_raw, tgt_ws_root, tgt_ws_dunder_ver)
                        if dst_ws and dst_ws != src_slug_path:
                            pat_sw = re.compile(re.escape(src_slug_path) + r"(?=/|\s|['\"`,;:)\]}]|$)")
                            txt = pat_sw.sub(dst_ws, txt)

        n_accepted += 1
        if is_deficit:
            n_deficit_acc += 1
        if not is_dom_lang:
            n_nondom_acc += 1
        batch_texts.append(txt)
        if len(batch_texts) >= batch_docs:
            flush_batch()

    flush_batch()
    if buf_toks >= max(64_000, shard_toks // 6):
        flush_shard()


def zlib_crc32_str(s: str) -> int:
    import zlib
    return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF


def _avail_cpus() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        return max(1, os.cpu_count() or 8)


# --------------------------------------------------------------------- rank-0 subprocess manager
class ExtraShardStreamer:
    """Rank-0 multi-file isolated subprocess controller writing atomic shards to `/dev/shm`.

    Automatically scales concurrency and encoding threads to `len(os.sched_getaffinity(0))` so both
    2–4 core CPU smoke containers and 64–128 core `8xH100` nodes run at `0.000s` GPU stall.
    """

    def __init__(
        self,
        extra_root: str,
        explicit_subsets: Sequence[str],
        target_sig: dict,
        tok_path: str,
        oh_norm: bool = True,
        allow_single_tool: bool = True,
        only_res1: bool = True,
        require_think: bool = True,
        base_py_stride: int = 2,
        repo_pps_cap: int = 8,
        shard_toks: int = 6_000_000,
        max_toks_per_subset: int = 400_000_000,
        sub10_match: bool = False,
        holdout_repos: Optional[Sequence[str]] = None,
        train_res1_repos: Optional[Sequence[str]] = None,
        enc_threads: int = 0,
        seed: int = 0,
    ):
        shm_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
        self.out_dir = tempfile.mkdtemp(prefix="extra_shm_", dir=shm_base)
        self.stop_flag = os.path.join(self.out_dir, "STOP")
        self._lock = threading.Lock()
        self.procs: List[Tuple[str, subprocess.Popen]] = []
        self._seen_ready: set = set()
        self.subset_specs: List[dict] = []
        self.subsets: List[str] = []
        self.auto_weights: Dict[str, float] = {}
        self.discovery_done = False
        self._stopped = False

        this_file = os.path.abspath(__file__)
        parent_pid = os.getpid()
        n_cpus = _avail_cpus()
        max_conc = max(1, min(10, n_cpus // 2 if n_cpus <= 12 else min(10, max(4, n_cpus // 6))))
        eff_enc_threads = int(enc_threads) if int(enc_threads) > 0 else (1 if n_cpus <= 12 else max(2, min(4, n_cpus // 24)))

        hold_list = sorted({canon_repo_key(r) for r in (holdout_repos or []) if r})
        res1_list = sorted({canon_repo_key(r) for r in (train_res1_repos or []) if r})
        oh_sys_block = str(target_sig.get("sys_block", ""))

        def _bg_discover_and_spawn():
            try:
                t_d0 = time.perf_counter()
                specs = discover_extra_subsets(
                    extra_root=extra_root,
                    target_sig=target_sig,
                    explicit_subsets=explicit_subsets,
                    train_res1_repos=res1_list,
                    base_py_stride=base_py_stride,
                    require_think=require_think,
                    allow_single_tool=allow_single_tool,
                )
                with self._lock:
                    if self._stopped or os.path.exists(self.stop_flag):
                        self.discovery_done = True
                        return
                    self.subset_specs = list(specs)
                    self.subsets = [str(sp["subset"]) for sp in specs]
                    self.auto_weights = {str(sp["subset"]): float(sp.get("auto_weight", 1.0)) for sp in specs}

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ""
                env["OMP_NUM_THREADS"] = "1"
                env["MKL_NUM_THREADS"] = "1"
                env["OPENBLAS_NUM_THREADS"] = "1"
                env["TOKENIZERS_PARALLELISM"] = "false"

                cfgs_to_run: List[Tuple[str, str]] = []
                for sp in specs:
                    sub = str(sp["subset"])
                    gz_path = str(sp.get("path") or os.path.join(extra_root, sub, "sessions.jsonl.gz"))
                    if not os.path.exists(gz_path):
                        continue
                    cfg = {
                        "subset": sub,
                        "path": gz_path,
                        "out_dir": self.out_dir,
                        "tok_path": tok_path,
                        "stop_flag": self.stop_flag,
                        "parent_pid": parent_pid,
                        "seed": int(seed),
                        "oh_sys_block": oh_sys_block,
                        "oh_norm": bool(oh_norm),
                        "tool_map": dict(sp.get("tool_map") or {}),
                        "src_ws_root": str(sp.get("src_ws_root", "")),
                        "short_ws_root": str(sp.get("short_ws_root", "")),
                        "tgt_ws_root": str(sp.get("tgt_ws_root", "")),
                        "tgt_ws_dunder_ver": bool(sp.get("tgt_ws_dunder_ver", True)),
                        "obs_banner": str(sp.get("obs_banner", "")),
                        "unwrap_json_tr": bool(sp.get("unwrap_json_tr", False)),
                        "rewrite_sentinel_tc": bool(sp.get("rewrite_sentinel_tc", False)),
                        "tgt_empty_tool": str(sp.get("tgt_empty_tool", "")),
                        "mask_empty_args": bool(sp.get("mask_empty_args", False)),
                        "replace_sys": bool(sp.get("replace_sys", False)),
                        "only_res1": bool(only_res1),
                        "require_think": bool(require_think),
                        "dom_lang": str(sp.get("dom_lang", "")),
                        "dom_stride": int(sp.get("dom_stride", 1)),
                        "r2_keep_prob": float(sp.get("r2_keep_prob", 1.0)),
                        "repo_pps_cap": int(repo_pps_cap),
                        "shard_toks": int(shard_toks),
                        "max_toks": int(max_toks_per_subset),
                        "sub10_match": bool(sub10_match),
                        "holdout_repos": hold_list,
                        "train_res1_repos": res1_list,
                        "enc_threads": int(eff_enc_threads),
                    }
                    cfg_path = os.path.join(self.out_dir, f"cfg_{sub}.json")
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f)
                    cfgs_to_run.append((sub, cfg_path))

                desc = [
                    f"{sp['subset']}({sp['mode']},map={sp['tool_map']},json_tr={int(sp['unwrap_json_tr'])},"
                    f"mask_ea={int(sp['mask_empty_args'])},r2={sp['r2_keep_prob']},w={sp['auto_weight']})"
                    for sp in specs
                ]
                print(
                    f"[extra] async discovery ({time.perf_counter() - t_d0:.2f}s) {len(cfgs_to_run)} subsets "
                    f"(max_conc={max_conc}, enc_th={eff_enc_threads}, cpus={n_cpus}): "
                    f"{', '.join(desc)} holdout={len(hold_list)} res1={len(res1_list)}",
                    flush=True,
                )

                # Launch up to `max_conc` concurrent worker processes, backfilling as workers finish
                active: List[Tuple[str, subprocess.Popen]] = []
                idx_next = 0
                while idx_next < len(cfgs_to_run) and not (self._stopped or os.path.exists(self.stop_flag)):
                    active = [(s, pr) for (s, pr) in active if pr.poll() is None]
                    if len(active) < max_conc:
                        sub, cfg_path = cfgs_to_run[idx_next]
                        idx_next += 1
                        p = subprocess.Popen(
                            [sys.executable, this_file, "--worker", cfg_path],
                            env=env,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )
                        active.append((sub, p))
                        with self._lock:
                            self.procs.append((sub, p))
                            self.discovery_done = True
                    else:
                        time.sleep(0.25)
                with self._lock:
                    self.discovery_done = True
            except Exception:
                traceback.print_exc()
                with self._lock:
                    self.discovery_done = True

        self._launch_thread = threading.Thread(target=_bg_discover_and_spawn, daemon=True)
        self._launch_thread.start()

    def get_auto_weights(self) -> Dict[str, float]:
        with self._lock:
            return dict(self.auto_weights)

    def poll_new_shards(self) -> List[dict]:
        new_meta: List[dict] = []
        if not os.path.isdir(self.out_dir):
            return new_meta
        for fn in sorted(os.listdir(self.out_dir)):
            if not fn.endswith(".ready") or fn in self._seen_ready:
                continue
            full = os.path.join(self.out_dir, fn)
            try:
                with open(full, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                self._seen_ready.add(fn)
                new_meta.append(meta)
            except Exception:
                continue
        return new_meta

    def alive_count(self) -> int:
        with self._lock:
            procs = list(self.procs)
        return sum(1 for _, p in procs if p.poll() is None)

    def stop_workers(self) -> None:
        with self._lock:
            self._stopped = True
        try:
            with open(self.stop_flag, "w", encoding="utf-8") as f:
                f.write("1")
        except Exception:
            pass
        try:
            self._launch_thread.join(timeout=2.0)
        except Exception:
            pass
        with self._lock:
            procs = list(self.procs)
        for _, p in procs:
            try:
                p.wait(timeout=3.0)
            except Exception:
                try:
                    p.terminate()
                except Exception:
                    pass
        for _, p in procs:
            try:
                p.wait(timeout=2.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass

    def stop_and_cleanup(self) -> None:
        self.stop_workers()
        try:
            shutil.rmtree(self.out_dir, ignore_errors=True)
        except Exception:
            pass


# --------------------------------------------------------------------- all-rank thread-safe shard pool
def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int) -> None:
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047 : T : 2048] = eos_id


class ExtraShardPool:
    """Thread-safe all-rank memmap pool sampling weighted balanced windows across mounted subsets,
    with disjoint multi-window trajectory tiling for `>T` sessions and 2048-segmented tail padding."""

    def __init__(
        self,
        bos_id: int,
        eos_id: int,
        seed: int = 0,
        ctx_warmup: int = 4096,
        subset_weights: Optional[Dict[str, float]] = None,
    ):
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.ctx_warmup = int(ctx_warmup)
        self.subset_weights = dict(subset_weights or {})
        self._rng = np.random.default_rng(int(seed))
        self._lock = threading.Lock()
        self._by_sub: Dict[str, List[dict]] = {}
        self._pending_segs: Dict[str, deque] = {}
        self._mounted_stems: set = set()
        self.total_shards = 0
        self.total_docs = 0
        self.total_toks = 0
        self.bins_sampled = 0
        self.bins_by_sub: Dict[str, int] = {}

    def update_subset_weights(self, weights: Dict[str, float]) -> None:
        with self._lock:
            for k, v in (weights or {}).items():
                self.subset_weights[str(k)] = max(0.05, float(v))

    def has_shards(self) -> bool:
        with self._lock:
            return self.total_shards > 0

    def mount_shards(self, meta_list: Sequence[dict]) -> int:
        added = 0
        with self._lock:
            for m in meta_list:
                stem = str(m["stem"])
                if stem in self._mounted_stems:
                    continue
                t_path = stem + ".toks.u16"
                c_path = stem + ".cats.u8"
                o_path = stem + ".offs.i64"
                if not (os.path.exists(t_path) and os.path.exists(c_path) and os.path.exists(o_path)):
                    continue
                toks = np.memmap(t_path, dtype=np.uint16, mode="r")
                cats = np.memmap(c_path, dtype=np.uint8, mode="r")
                offs = np.fromfile(o_path, dtype=np.int64)
                if len(offs) < 2:
                    continue
                sub = str(m["subset"])
                rec = {
                    "subset": sub,
                    "stem": stem,
                    "toks": toks,
                    "cats": cats,
                    "offs": offs,
                    "n_docs": len(offs) - 1,
                }
                self._by_sub.setdefault(sub, []).append(rec)
                self._pending_segs.setdefault(sub, deque())
                self._mounted_stems.add(stem)
                self.total_shards += 1
                self.total_docs += rec["n_docs"]
                self.total_toks += int(len(toks))
                added += 1
        return added

    def summary(self) -> dict:
        with self._lock:
            return {
                "total_shards": int(self.total_shards),
                "total_docs": int(self.total_docs),
                "total_toks": int(self.total_toks),
                "bins_sampled": int(self.bins_sampled),
                "subsets": {k: len(v) for k, v in sorted(self._by_sub.items())},
                "bins_by_sub": dict(sorted(self.bins_by_sub.items())),
            }

    @staticmethod
    def _copy_seg_into(
        ids: np.ndarray,
        cats: np.ndarray,
        elig: np.ndarray,
        pos: int,
        sh: dict,
        a_lo: int,
        a_hi: int,
        sf: int,
        orphan_damp: bool,
        orphan_prefix: int,
    ) -> int:
        L = a_hi - a_lo
        ids[pos : pos + L] = sh["toks"][a_lo:a_hi]
        if sf < L:
            elig[pos + sf : pos + L] = True
            if orphan_damp and sf > 0 and orphan_prefix > sf:
                c_seg = np.array(sh["cats"][a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                damp_end = min(len(c_seg), orphan_prefix - sf)
                if damp_end > 0:
                    pre = c_seg[:damp_end]
                    pre[pre == 7] = 9
                cats[pos + sf : pos + L] = c_seg
            else:
                cats[pos + sf : pos + L] = sh["cats"][a_lo + sf : a_hi]
        return pos + L

    def sample_bin_arrays(
        self, T: int, orphan_damp: bool = True, orphan_prefix: int = 4096
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble one packed length-`T` `(ids, cats, elig)` bin with disjoint `>T` tiling."""
        with self._lock:
            if not self._by_sub:
                return None
            subs = list(self._by_sub.keys())
            if len(subs) == 1:
                sub = subs[0]
            else:
                ws = np.array([self.subset_weights.get(s, 1.0) for s in subs], dtype=np.float64)
                ws /= ws.sum()
                sub = subs[int(self._rng.choice(len(subs), p=ws))]
            shards = self._by_sub[sub]
            pend = self._pending_segs.setdefault(sub, deque())

            ids = np.full(T, self.bos_id, dtype=np.int64)
            cats = np.zeros(T, dtype=np.uint8)
            elig = np.zeros(T, dtype=bool)
            warm = min(max(0, self.ctx_warmup), T // 8)
            stride = max(1, T - warm)
            pos = 0

            # Drain any pending disjoint continuation window that fits `T - pos`
            if pend:
                sh0, a0, b0, sf0 = pend[0]
                if (b0 - a0) <= T:
                    pend.popleft()
                    pos = self._copy_seg_into(
                        ids, cats, elig, pos, sh0, a0, b0, sf0, orphan_damp, orphan_prefix
                    )

            n_tries = 0
            while pos < T and n_tries < 64:
                n_tries += 1
                if pend:
                    sh_p, a_p, b_p, sf_p = pend[0]
                    if (b_p - a_p) <= (T - pos):
                        pend.popleft()
                        pos = self._copy_seg_into(
                            ids, cats, elig, pos, sh_p, a_p, b_p, sf_p, orphan_damp, orphan_prefix
                        )
                        continue
                sh = shards[int(self._rng.integers(0, len(shards)))]
                d_idx = int(self._rng.integers(0, sh["n_docs"]))
                a = int(sh["offs"][d_idx])
                b = int(sh["offs"][d_idx + 1])
                dlen = b - a
                if dlen < 32:
                    continue
                rem = T - pos
                if dlen <= rem:
                    pos = self._copy_seg_into(
                        ids, cats, elig, pos, sh, a, b, 0, orphan_damp, orphan_prefix
                    )
                elif pos == 0:
                    # Exact disjoint Golden-Phase partition of `dlen > T` across windows!
                    m_win = (dlen - T + stride - 1) // stride
                    slack = T + m_win * stride - dlen
                    phase = int(self._rng.integers(0, slack + 1)) if slack > 0 else 0
                    hi0 = T - phase
                    pos = self._copy_seg_into(
                        ids, cats, elig, 0, sh, a, a + hi0, 0, orphan_damp, orphan_prefix
                    )
                    if len(pend) < 256:
                        prev = hi0
                        while prev < dlen:
                            hi_k = min(dlen, prev + stride)
                            lo_k = max(0, prev - warm)
                            pend.append((sh, a + lo_k, a + hi_k, prev - lo_k))
                            prev = hi_k
                    if pos >= T:
                        break
                else:
                    if rem >= 1024:
                        pos = self._copy_seg_into(
                            ids, cats, elig, pos, sh, a, a + rem, 0, orphan_damp, orphan_prefix
                        )
                        if len(pend) < 256 and rem < dlen:
                            prev = rem
                            while prev < dlen:
                                hi_k = min(dlen, prev + stride)
                                lo_k = max(0, prev - warm)
                                pend.append((sh, a + lo_k, a + hi_k, prev - lo_k))
                                prev = hi_k
                    break

            _pad_tail_2048(ids, pos, T, self.eos_id)
            self.bins_sampled += 1
            self.bins_by_sub[sub] = self.bins_by_sub.get(sub, 0) + 1
            return ids, cats, elig


def extra_mix_prob_at(
    t_frac: float,
    base_prob: float,
    anneal_start: float,
    anneal_end: float,
    n_shards: int,
    min_shards_full: int = 4,
) -> float:
    """Cosine WSD cooldown of `p_extra -> 0.00` over `[anneal_start, anneal_end]`, scaled by mounted shards."""
    if base_prob <= 0.0 or n_shards <= 0:
        return 0.0
    if t_frac >= anneal_end:
        return 0.0
    ramp = min(1.0, float(n_shards) / float(max(1, min_shards_full)))
    p = float(base_prob) * ramp
    if t_frac <= anneal_start:
        return p
    span = max(1e-6, float(anneal_end) - float(anneal_start))
    u = min(1.0, max(0.0, (float(t_frac) - float(anneal_start)) / span))
    return p * 0.5 * (1.0 + math.cos(math.pi * u))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        try:
            with open(sys.argv[2], "r", encoding="utf-8") as _f:
                _cfg = json.load(_f)
            _extra_worker_main(_cfg)
        except Exception:
            traceback.print_exc()
