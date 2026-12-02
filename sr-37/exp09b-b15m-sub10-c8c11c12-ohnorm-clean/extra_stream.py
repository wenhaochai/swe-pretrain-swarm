"""Zero-Idle Parallel Multi-File `/data/train/extra/` Streamer v3 + Data-Driven OpenHandsNorm.

Group B claim #3dde421 (sr-37), strictly compliant with README.md §1.2 (zero hardcoded subset
names, tool names, workspace paths, or prompt lengths) and the 2026-12-02 00:45/03:40 UTC rules:
  1. Runtime target-signature extraction from primary `/data/train` (modal `<system>` block,
     `<think>` rate, tool names + JSON argument key-sets, workspace path template, `<tool_response>`
     banner rate) + parallel probe of `extra/*` subdirs to auto-discover native & key-isomorphic
     subsets and derive exact deterministic schema rewrites (`OpenHandsNorm`: e.g. `bash->execute_bash`,
     `submit->finish`, `/testbed->/workspace/<org>__<repo>__1.0`, `<tool_response>OBSERVATION:` strip,
     modal system block alignment).
  2. Canonical `repo_key` normalization (`org/repo`, `org__repo__1.0`, `org_repo` -> `org_repo`) for
     100% leak-free `holdout_repos` exclusion and Tier-R0/R1 deficit-repo (`not in train_res1_repos`)
     + non-dominant-language 100% acceptance priority, with automatic striding of language-sorted files.
  3. Isolated CPU subprocesses (`CUDA_VISIBLE_DEVICES=""`, `nice=10`), atomic `/dev/shm` shard
     commits (`.toks.u16`, `.cats.u8`, `.offs.i64`, `.ready`), thread-safe weighted balanced
     `ExtraShardPool`, and cosine WSD cooldown `p_extra -> 0.00` onto pure `/data/train`.

Strictly compliant: reads ONLY `/data/train` and `/data/train/extra/` at runtime inside the timed
run; zero eval-split reads; zero precomputation outside the timed run.
"""

from collections import Counter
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

import numpy as np

# --------------------------------------------------------------------- canonical repo_key & sub10
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
_EOT = "<|eot_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"

_RE_VER_SUFFIX = re.compile(r"__\d+(?:\.\d+)*$")
_RE_RK_B = re.compile(rb'"(?:repo_key|repo)"\s*:\s*"([^"]+)"')
_RE_LANG_B = re.compile(rb'"(?:language|lang)"\s*:\s*"([^"]+)"')
_RE_TC_BLOCK = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_RE_TR_BANNER = re.compile(r"<tool_response>\s*([A-Z][A-Z0-9_]{2,20}:)\s*\n?")
_RE_WS_ROOT = re.compile(r"(?<![A-Za-z0-9_.-])(/[a-z][a-z0-9_-]{2,24})(?=/|\"|'|\s|$)")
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


def canon_repo_key(s: str) -> str:
    """Canonicalize `org/repo`, `org__repo__1.0`, and `org_repo` into a single `org_repo` key."""
    if not s:
        return ""
    x = str(s).strip().lower()
    x = _RE_VER_SUFFIX.sub("", x)
    x = x.replace("/", "_").replace("__", "_")
    return x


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
def _extract_tool_stats(texts: Sequence[str], max_calls_per_doc: int = 24) -> Tuple[Counter, Dict[str, Counter]]:
    tool_counts: Counter = Counter()
    tool_arg_keys: Dict[str, Counter] = {}
    for raw in texts:
        matches = list(_RE_TC_BLOCK.finditer(raw))
        if len(matches) > max_calls_per_doc:
            # Keep both head and tail calls so terminal tools (e.g. finish/submit) are always sampled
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
            args = obj.get("arguments")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            kc = tool_arg_keys.setdefault(name, Counter())
            if isinstance(args, dict):
                for k in args.keys():
                    kc[str(k)] += 1
    return tool_counts, tool_arg_keys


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
    """Detect modal non-system root dir (e.g. `/workspace` vs `/testbed`) and `__1.0` double-underscore style."""
    root_counts: Counter = Counter()
    dunder_ver = 0
    for raw in texts:
        # Look only after system prompt so examples inside instructions don't skew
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
        if re.search(r"/[a-z][a-z0-9_-]{2,24}/[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+__\d+\.\d+", body):
            dunder_ver += 1
    if not root_counts:
        return "", False
    top_root, top_cnt = root_counts.most_common(1)[0]
    if top_cnt < max(2, int(0.20 * len(texts))):
        return "", False
    return top_root, (dunder_ver >= max(2, int(0.25 * len(texts))))


def _detect_obs_banner(texts: Sequence[str]) -> Tuple[str, float]:
    """Detect if `<tool_response>` consistently opens with an uppercase banner like `OBSERVATION:`."""
    n_tr = 0
    banners: Counter = Counter()
    for raw in texts:
        p = 0
        checked = 0
        while checked < 10:
            idx = raw.find("<tool_response>", p)
            if idx < 0:
                break
            n_tr += 1
            checked += 1
            m = _RE_TR_BANNER.match(raw, idx)
            if m:
                banners[m.group(1)] += 1
            p = idx + 15
    if n_tr == 0 or not banners:
        return "", 0.0
    b_top, b_cnt = banners.most_common(1)[0]
    return b_top, float(b_cnt) / float(n_tr)


def extract_openhands_sys_block(sample_texts: Sequence[str]) -> str:
    """Extract the dominant primary `<system>` prompt block at runtime."""
    counts: Dict[str, int] = {}
    for raw in sample_texts:
        txt = strip_bos_eos_markers(raw)
        i0 = txt.find(_SYS_HDR)
        if i0 < 0:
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
            "ws_root": "",
            "ws_dunder_ver": False,
            "obs_banner": "",
            "obs_banner_rate": 0.0,
        }
    sys_block = extract_openhands_sys_block(cleaned)
    think_rate = sum(1 for t in cleaned if "<think>" in t) / float(len(cleaned))
    tc, tak = _extract_tool_stats(cleaned)
    tool_keys = _frequent_key_sets(tc, tak)
    ws_root, ws_dunder_ver = _detect_modal_ws_root(cleaned)
    obs_banner, obs_banner_rate = _detect_obs_banner(cleaned)
    return {
        "sys_block": sys_block,
        "think_rate": float(think_rate),
        "tool_counts": dict(tc),
        "tool_keys": tool_keys,
        "ws_root": ws_root,
        "ws_dunder_ver": bool(ws_dunder_ver),
        "obs_banner": obs_banner,
        "obs_banner_rate": float(obs_banner_rate),
    }


def _match_tool_schemas(
    sub_counts: Counter,
    sub_keys: Dict[str, List[str]],
    tgt_counts: Dict[str, int],
    tgt_keys: Dict[str, List[str]],
) -> Tuple[str, Dict[str, str]]:
    """Derive injective tool-name bijection from JSON argument-key overlap (zero hardcoded names).

    Returns `(mode, tool_map)` where `mode` is `"native"`, `"schema_norm"`, or `"incompatible"`.
    """
    if not sub_counts or not tgt_keys:
        return "incompatible", {}
    sub_tot = sum(sub_counts.values())
    tgt_set = set(tgt_keys.keys())

    # Exact-name overlap share
    exact_share = sum(c for n, c in sub_counts.items() if n in tgt_set) / float(max(1, sub_tot))
    if exact_share >= 0.85:
        return "native", {}

    # Check if we can construct an injective arg-key bijection covering >= 90% of calls
    # Require at least one multi-key tool (|keys| >= 2) to match so pure-single-tool schemas
    # (e.g. JSON-wrapped single-tool subsets) stay cleanly separated from multi-tool OpenHands twins.
    tool_map: Dict[str, str] = {}
    used_tgt: set = set()
    multi_key_matched = False

    # 1. Lock exact name matches first
    for s_name in sorted(sub_keys.keys(), key=lambda k: -sub_counts[k]):
        if s_name in tgt_keys:
            used_tgt.add(s_name)
            sk, tk = set(sub_keys[s_name]), set(tgt_keys[s_name])
            if len(sk & tk) >= 2:
                multi_key_matched = True

    # 2. Match remaining non-empty key-set tools by highest Jaccard similarity (>= 0.50)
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

    # 3. Match a single low-frequency empty-arg terminal tool (e.g. `submit{}`) to a single unused low-freq target tool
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
    max_probe_res1: int = 64,
    max_probe_lines: int = 320,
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
        lang = ml.group(1).decode("utf-8", "ignore").lower() if ml is not None else ""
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
    tc, tak = _extract_tool_stats(texts)
    sub_keys = _frequent_key_sets(tc, tak)
    mode, tool_map = _match_tool_schemas(
        tc, sub_keys, target_sig.get("tool_counts", {}), target_sig.get("tool_keys", {})
    )
    sub_sys = extract_openhands_sys_block(texts)
    src_ws_root, _ = _detect_modal_ws_root(texts)
    obs_banner, obs_rate = _detect_obs_banner(texts)

    dom_lang, dom_cnt = langs.most_common(1)[0] if langs else ("", 0)
    dom_lang_frac = float(dom_cnt) / float(max(1, sum(langs.values())))
    deficit_frac = float(n_deficit) / float(max(1, n_res1))

    # Automatically stride dominant-language prefix if disk-sorted (>= 85% single language at byte 0)
    if base_py_stride > 1 and dom_lang and dom_lang_frac >= 0.85:
        dom_stride = max(base_py_stride, 6)
    else:
        dom_stride = 1

    tgt_ws_root = str(target_sig.get("ws_root", ""))
    ws_rewrite = bool(src_ws_root and tgt_ws_root and src_ws_root != tgt_ws_root)
    strip_obs = bool(
        obs_banner and obs_rate >= 0.40 and float(target_sig.get("obs_banner_rate", 0.0)) < 0.10
    )
    replace_sys = bool(target_sig.get("sys_block") and sub_sys and sub_sys != target_sig.get("sys_block"))

    return {
        "subset": sub,
        "path": gz_path,
        "n_res1_probe": int(n_res1),
        "think_rate": round(think_rate, 3),
        "mode": mode,
        "tool_map": tool_map,
        "src_ws_root": src_ws_root if ws_rewrite else "",
        "tgt_ws_root": tgt_ws_root,
        "tgt_ws_dunder_ver": bool(target_sig.get("ws_dunder_ver", False)),
        "obs_banner": obs_banner if strip_obs else "",
        "replace_sys": replace_sys,
        "dom_lang": dom_lang,
        "dom_lang_frac": round(dom_lang_frac, 3),
        "dom_stride": int(dom_stride),
        "deficit_frac": round(deficit_frac, 3),
        "auto_weight": round(1.0 + 0.35 * (1.0 - dom_lang_frac) + 0.30 * deficit_frac, 3),
    }


def discover_extra_subsets(
    extra_root: str,
    target_sig: dict,
    explicit_subsets: Optional[Sequence[str]] = None,
    train_res1_repos: Optional[Sequence[str]] = None,
    base_py_stride: int = 2,
    require_think: bool = True,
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
        )

    specs: List[dict] = []
    with ThreadPoolExecutor(max_workers=min(8, len(cands))) as ex:
        for sp in ex.map(_run, cands):
            if sp is None:
                continue
            if require_think and float(target_sig.get("think_rate", 0.0)) >= 0.50:
                if sp["think_rate"] < 0.50 * float(target_sig["think_rate"]):
                    continue
            if auto_mode and sp["mode"] == "incompatible":
                continue
            specs.append(sp)
    return specs


# --------------------------------------------------------------------- deterministic schema rewrite
def _repo_to_workspace_path(repo_key: str, tgt_ws_root: str, dunder_ver: bool) -> str:
    root = (tgt_ws_root or "/workspace").rstrip("/")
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


def apply_schema_norm(
    txt: str,
    repo_key: str,
    oh_sys_block: str = "",
    tool_map: Optional[Dict[str, str]] = None,
    src_ws_root: str = "",
    tgt_ws_root: str = "/workspace",
    tgt_ws_dunder_ver: bool = True,
    obs_banner: str = "",
    replace_sys: bool = True,
) -> str:
    """Apply dynamically-discovered lossless schema normalization to a session text."""
    txt = strip_bos_eos_markers(txt)
    if replace_sys and oh_sys_block:
        i0 = txt.find(_SYS_HDR)
        if i0 >= 0:
            i1 = txt.find(_EOT, i0)
            if i1 > i0:
                txt = txt[:i0] + oh_sys_block + txt[i1 + len(_EOT):]
    if tool_map:
        for src_name, dst_name in tool_map.items():
            pat = re.compile(r'(<tool_call>\s*\{\s*"name"\s*:\s*)"' + re.escape(src_name) + r'"')
            txt = pat.sub(r'\1"' + dst_name + '"', txt)
    if obs_banner:
        pat_obs = re.compile(r"<tool_response>\s*" + re.escape(obs_banner) + r"\s*\n?")
        txt = pat_obs.sub("<tool_response>", txt)
    if src_ws_root and (src_ws_root in txt):
        txt = txt.replace(src_ws_root, _repo_to_workspace_path(repo_key, tgt_ws_root, tgt_ws_dunder_ver))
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
    oh_sys_block = str(cfg.get("oh_sys_block", ""))
    oh_norm = bool(cfg.get("oh_norm", True))
    tool_map = dict(cfg.get("tool_map") or {})
    src_ws_root = str(cfg.get("src_ws_root", ""))
    tgt_ws_root = str(cfg.get("tgt_ws_root", "/workspace"))
    tgt_ws_dunder_ver = bool(cfg.get("tgt_ws_dunder_ver", True))
    obs_banner = str(cfg.get("obs_banner", ""))
    replace_sys = bool(cfg.get("replace_sys", False))
    do_norm = oh_norm and (bool(tool_map) or bool(src_ws_root) or bool(obs_banner) or replace_sys)

    only_res1 = bool(cfg.get("only_res1", True))
    require_think = bool(cfg.get("require_think", True))
    dom_lang = str(cfg.get("dom_lang", "")).lower()
    dom_stride = max(1, int(cfg.get("dom_stride", 1)))
    shard_toks = max(200_000, int(cfg.get("shard_toks", 6_000_000)))
    max_toks = int(cfg.get("max_toks", 400_000_000))
    sub10_match = bool(cfg.get("sub10_match", False))
    holdout_repos = {canon_repo_key(r) for r in cfg.get("holdout_repos", []) if r}
    train_res1_repos = {canon_repo_key(r) for r in cfg.get("train_res1_repos", []) if r}
    enc_threads = max(1, int(cfg.get("enc_threads", 3)))
    batch_docs = max(4, int(cfg.get("batch_docs", 32)))

    # Precompile tool-name regexes once per worker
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
    tagger = T.ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    tok_buf: List[np.ndarray] = []
    cat_buf: List[np.ndarray] = []
    doc_lens: List[int] = []
    buf_toks = 0
    total_written_toks = 0
    shard_idx = 0

    batch_texts: List[str] = []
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
        if max_toks > 0 and (total_written_toks + buf_toks) >= max_toks:
            break
        n_seen += 1
        p_txt = ln.find(b'"text"')
        hdr = ln[:p_txt] if p_txt > 0 else ln[:600]
        if only_res1:
            if (b'"resolved": 1' not in hdr) and (b'"resolved":1' not in hdr):
                continue

        # Raw-byte canonicalized repo_key & language extraction (before JSON parse!)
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
        lang = ml.group(1).decode("utf-8", "ignore").lower() if ml is not None else ""
        is_dom_lang = bool(dom_lang) and (lang == dom_lang)
        # Deficit repo = Tier-R0 (NEW_repo) OR Tier-R1 (RESCUED_res0): not in primary resolved=1 set!
        is_deficit = bool(rk_c) and bool(train_res1_repos) and (rk_c not in train_res1_repos)

        # Tier-R0/R1 deficit repos and non-dominant-language sessions get 100% acceptance;
        # stride redundant dominant-language Tier-R2 prefix on language-sorted files!
        if (not is_deficit) and is_dom_lang and dom_stride > 1:
            n_dom_r2 += 1
            if (n_dom_r2 % dom_stride) != 1:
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
                if i0 >= 0:
                    i1 = txt.find(_EOT, i0)
                    if i1 > i0:
                        txt = txt[:i0] + oh_sys_block + txt[i1 + len(_EOT):]
            for pat, rep in tool_res:
                txt = pat.sub(rep, txt)
            if obs_re is not None:
                txt = obs_re.sub("<tool_response>", txt)
            if src_ws_root and (src_ws_root in txt):
                txt = txt.replace(
                    src_ws_root, _repo_to_workspace_path(rk2_raw, tgt_ws_root, tgt_ws_dunder_ver)
                )

        n_accepted += 1
        if is_deficit:
            n_deficit_acc += 1
        if not is_dom_lang:
            n_nondom_acc += 1
        batch_texts.append(txt)
        if len(batch_texts) >= batch_docs:
            flush_batch()

    flush_batch()
    if buf_toks >= max(100_000, shard_toks // 4):
        flush_shard()


# --------------------------------------------------------------------- rank-0 subprocess manager
class ExtraShardStreamer:
    """Rank-0 multi-file isolated subprocess controller writing atomic shards to `/dev/shm`.

    Runs subset discovery & worker launch asynchronously in a lightweight daemon thread so rank 0
    incurs 0.000s blocking stall before Step 1 (strict All-8-GPU Rule compliance).
    """

    def __init__(
        self,
        extra_root: str,
        explicit_subsets: Sequence[str],
        target_sig: dict,
        tok_path: str,
        oh_norm: bool = True,
        only_res1: bool = True,
        require_think: bool = True,
        base_py_stride: int = 2,
        shard_toks: int = 6_000_000,
        max_toks_per_subset: int = 400_000_000,
        sub10_match: bool = False,
        holdout_repos: Optional[Sequence[str]] = None,
        train_res1_repos: Optional[Sequence[str]] = None,
        enc_threads: int = 3,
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
                env["OMP_NUM_THREADS"] = "2"
                env["MKL_NUM_THREADS"] = "2"
                env["OPENBLAS_NUM_THREADS"] = "2"
                env["TOKENIZERS_PARALLELISM"] = "false"

                spawned = []
                for sp in specs:
                    if self._stopped or os.path.exists(self.stop_flag):
                        break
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
                        "oh_sys_block": oh_sys_block,
                        "oh_norm": bool(oh_norm),
                        "tool_map": dict(sp.get("tool_map") or {}),
                        "src_ws_root": str(sp.get("src_ws_root", "")),
                        "tgt_ws_root": str(sp.get("tgt_ws_root", "/workspace")),
                        "tgt_ws_dunder_ver": bool(sp.get("tgt_ws_dunder_ver", True)),
                        "obs_banner": str(sp.get("obs_banner", "")),
                        "replace_sys": bool(sp.get("replace_sys", False)),
                        "only_res1": bool(only_res1),
                        "require_think": bool(require_think),
                        "dom_lang": str(sp.get("dom_lang", "")),
                        "dom_stride": int(sp.get("dom_stride", 1)),
                        "shard_toks": int(shard_toks),
                        "max_toks": int(max_toks_per_subset),
                        "sub10_match": bool(sub10_match),
                        "holdout_repos": hold_list,
                        "train_res1_repos": res1_list,
                        "enc_threads": int(enc_threads),
                    }
                    cfg_path = os.path.join(self.out_dir, f"cfg_{sub}.json")
                    with open(cfg_path, "w", encoding="utf-8") as f:
                        json.dump(cfg, f)
                    p = subprocess.Popen(
                        [sys.executable, this_file, "--worker", cfg_path],
                        env=env,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    spawned.append((sub, p))
                with self._lock:
                    self.procs.extend(spawned)
                    self.discovery_done = True
                desc = [
                    f"{sp['subset']}({sp['mode']},map={sp['tool_map']},s={sp['dom_stride']},w={sp['auto_weight']})"
                    for sp in specs
                ]
                print(
                    f"[extra] async discovery ({time.perf_counter() - t_d0:.1f}s) spawned {len(spawned)} workers: "
                    f"{', '.join(desc)} oh_norm={bool(oh_norm)} holdout={len(hold_list)} res1={len(res1_list)}",
                    flush=True,
                )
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
class ExtraShardPool:
    """Thread-safe all-rank memmap pool sampling weighted balanced windows across mounted subsets."""

    def __init__(
        self,
        bos_id: int,
        eos_id: int,
        seed: int = 0,
        ctx_warmup: int = 128,
        subset_weights: Optional[Dict[str, float]] = None,
    ):
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.ctx_warmup = int(ctx_warmup)
        self.subset_weights = dict(subset_weights or {})
        self._rng = np.random.default_rng(int(seed))
        self._lock = threading.Lock()
        self._by_sub: Dict[str, List[dict]] = {}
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

    def sample_bin_arrays(
        self, T: int, orphan_damp: bool = True, orphan_prefix: int = 4096
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble one packed length-`T` `(ids, cats, elig)` bin from weighted active subsets."""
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

            ids = np.full(T, self.eos_id, dtype=np.int64)
            cats = np.zeros(T, dtype=np.uint8)
            elig = np.zeros(T, dtype=bool)
            pos = 0
            n_tries = 0
            while pos < T and n_tries < 64:
                n_tries += 1
                sh = shards[int(self._rng.integers(0, len(shards)))]
                d_idx = int(self._rng.integers(0, sh["n_docs"]))
                a = int(sh["offs"][d_idx])
                b = int(sh["offs"][d_idx + 1])
                dlen = b - a
                if dlen < 32:
                    continue
                rem = T - pos
                if dlen <= rem:
                    ids[pos:pos + dlen] = sh["toks"][a:b]
                    cats[pos:pos + dlen] = sh["cats"][a:b]
                    elig[pos:pos + dlen] = True
                    pos += dlen
                elif pos == 0:
                    max_off = dlen - T
                    off = int(self._rng.integers(0, max_off + 1)) if max_off > 0 else 0
                    ids[:] = sh["toks"][a + off:a + off + T]
                    cats[:] = sh["cats"][a + off:a + off + T]
                    if off > 0:
                        ids[0] = self.bos_id
                        warm = min(T, self.ctx_warmup)
                        elig[warm:] = True
                    else:
                        elig[:] = True
                    pos = T
                    break
                else:
                    if rem >= 1024:
                        ids[pos:T] = sh["toks"][a:a + rem]
                        cats[pos:T] = sh["cats"][a:a + rem]
                        elig[pos:T] = True
                        pos = T
                        break
                    break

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
            sys.exit(1)
