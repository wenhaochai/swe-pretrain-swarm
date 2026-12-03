"""Trunk-agnostic, zero-hardcoding Group B Data Engine for Inkling 2 Mini.

Complies strictly with README.md §1.2 and Owner Step-3 Data Directives (2026-12-02 14:30/15:10/15:40 UTC):
  - Strictly train-split-only data access.
  - Zero hardcoded subset names, repository names, language names, tool names, workspace paths,
    observation headers, EOF sentinels, or split-specific byte/token offsets. Every rule is a pure
    runtime function of `--data`.
  - Strictly linear-time `O(N)` `str.find` block parsing (zero `.*?` `re.DOTALL` backtracking on multi-MB trajectories).
  - Compatible with both `V = 32,768` (`CopyTikTok` + `SystemBodyMacro`) and `V = 128,256`
    (`MarinTok` / `/opt/start/arch/inkling_2_mini` / `/opt/start/inkling_ref/`).
"""
from __future__ import annotations

import collections
import concurrent.futures
import json
import os
import re
import subprocess
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np


_SYS_HDR = "<|start_header_id|>system<|end_header_id|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EOT = "<|eot_id|>"
_TC_OPEN = "<tool_call>"
_TC_CLOSE = "</tool_call>"
_TR_OPEN = "<tool_response>"
_TR_CLOSE = "</tool_response>"
_TH_OPEN = "<think>"
_TH_CLOSE = "</think>"

_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")
# Generic top-level POSIX mount inside system prompt / tool calls (excludes /usr, /bin, /etc, /lib, /tmp, /var, /opt, /dev, /proc, /sys)
_RE_GENERIC_MOUNT = re.compile(
    r"(/(?!(?:usr|bin|sbin|etc|lib|lib64|tmp|var|opt|dev|proc|sys|root|home|run)\b)[a-z][a-z0-9_-]{2,20})(?:/([A-Za-z0-9._-]+))?"
)
_RE_EXT_HINT = re.compile(r"\.([a-zA-Z0-9]{1,6})(?=[\s\"'`:),]|$)")
_RE_OBS_HDR = re.compile(r"^([A-Z][A-Z0-9_]{3,24}:\n)")
_RE_EOF_SENTINEL = re.compile(r"\b([A-Z][A-Z0-9_]{20,})\b")


def _extract_system_span(txt: str, max_end: int = 131072) -> Optional[Tuple[int, int]]:
    """Linear-time `O(1)` extraction of `(start, end)` of `<|start_header_id|>system...<|eot_id|>`."""
    i = txt.find(_SYS_HDR, 0, max_end)
    if i < 0:
        return None
    j = txt.find(_EOT, i + len(_SYS_HDR), max_end)
    if j < 0:
        return None
    return (i, j + len(_EOT))


def _iter_tag_bodies(txt: str, open_tag: str, close_tag: str, start: int = 0, end: Optional[int] = None) -> Iterator[Tuple[int, int]]:
    """Strictly `O(N)` non-backtracking iterator yielding `(body_start, body_end)` inside `open_tag ... close_tag`."""
    lim = len(txt) if end is None else min(len(txt), end)
    pos = start
    olen = len(open_tag)
    clen = len(close_tag)
    while pos < lim:
        i = txt.find(open_tag, pos, lim)
        if i < 0:
            break
        b0 = i + olen
        j = txt.find(close_tag, b0, lim)
        if j < 0:
            break
        yield (b0, j)
        pos = j + clen


def _strip_think_fast(sub: str) -> str:
    """Linear-time `O(N)` removal of `<think>...</think>` blocks."""
    if _TH_OPEN not in sub:
        return sub
    out: List[str] = []
    pos = 0
    n = len(sub)
    while pos < n:
        i = sub.find(_TH_OPEN, pos)
        if i < 0:
            out.append(sub[pos:])
            break
        out.append(sub[pos:i])
        j = sub.find(_TH_CLOSE, i + len(_TH_OPEN))
        if j < 0:
            break
        pos = j + len(_TH_CLOSE)
    return "".join(out)


def canon_repo_key(raw: Optional[str]) -> str:
    """Canonicalize repository identifiers across `org/repo`, `path:org__repo__x.y`, and `org_repo`."""
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("/", "_").replace("__", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def format_workspace_dir(doc: dict, ws_root: str, ver_suffix: str = "") -> str:
    """Construct target workspace directory matching primary `/data/train` convention discovered at runtime."""
    if not ws_root:
        return ""
    repo = doc.get("repo") or doc.get("repo_key") or ""
    s = str(repo).strip()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    if "/" in s:
        org, name = s.split("/", 1)
        slug = f"{org}__{name}"
    elif "__" in s:
        slug = s
    elif "_" in s:
        org, name = s.split("_", 1)
        slug = f"{org}__{name}"
    else:
        slug = s or "repo"
    return f"{ws_root}/{slug}{ver_suffix}"


def _canon_stratum_token(raw: str) -> str:
    """Pure structural canonicalization of metadata stratum keys (zero hardcoded language names)."""
    s = raw.strip().lower()
    # Fold standard `script` suffix (`typescript`->`ts`, `javascript`->`js`) and `+` symbols (`c++`->`cpp`) structurally
    if s.endswith("script") and len(s) > 6:
        s = s[0] + "s"
    s = s.replace("+", "p")
    while len(s) > 1 and s[-1].isdigit():
        s = s[:-1]
    return s or "other"


def infer_stratum_from_doc(doc: dict, ext_to_stratum: Optional[Dict[str, str]] = None) -> str:
    """Runtime stratum key from metadata `language` or learned `(file_extension -> stratum)` map."""
    lang = doc.get("language")
    if lang and str(lang).strip().lower() not in ("none", "null", "unknown", ""):
        return _canon_stratum_token(str(lang))
    txt = doc.get("text", "")
    if txt:
        exts = collections.Counter(
            m.group(1).lower()
            for m in _RE_EXT_HINT.finditer(txt[:16384])
            if not m.group(1).isdigit()
        )
        if exts:
            if ext_to_stratum:
                for ext, _ in exts.most_common(6):
                    if ext in ext_to_stratum:
                        return ext_to_stratum[ext]
            top = exts.most_common(1)[0][0]
            return f"ext_{top}"
    return "other"


@dataclass
class PrimaryProfile:
    modal_system_block: str
    system_blocks: List[str]
    primary_tools: Dict[str, Set[str]]       # tool_name -> union of observed argument keys
    bash_tool_name: str                      # discovered single-key shell tool on primary
    editor_tool_name: str                    # discovered multi-key file editor tool on primary
    finish_tool_name: str                    # discovered terminal turn tool on primary
    ws_root: str                             # discovered workspace mount root on primary
    ws_ver_suffix: str                       # discovered version suffix on primary
    ext_to_stratum: Dict[str, str]           # runtime learned file-extension -> metadata stratum map
    primary_obs_prefixes: Set[str]           # <tool_response> uppercase prefixes native to primary
    primary_eof_markers: Set[str]            # ALL-CAPS sentinels native to primary
    r2_repos: Set[str]                       # primary repos with >= 1 resolved==1 trajectory
    r1_deficit_repos: Set[str]               # primary repos with 0 resolved==1 trajectories (res0_only)
    all_primary_repos: Set[str]
    stratum_token_share: Dict[str, float]    # P_train(g)
    stratum_res1_share: Dict[str, float]     # fraction of tokens in stratum g with resolved==1
    median_res1_len: float                   # median token/char length of resolved==1 primary trajectories


@dataclass
class ExtraSubsetSignature:
    name: str
    path: str
    admitted: bool
    reject_reason: str
    family: str                              # "native", "twin_multi", "twin_bash", or "rejected"
    think_rate: float
    single_call_rate: float
    has_resolved_labels: bool
    bash_alias: Optional[str]
    obs_prefix: Optional[str]                # dynamically discovered <tool_response> prefix to strip (or None)
    unwrap_json_response: bool
    foreign_eof_marker: Optional[str]        # dynamically discovered foreign EOF sentinel line/arg (or None)
    rewrite_mount_root: Optional[str]
    swap_system_prompt: bool
    rescued_r1_probe: int
    new_r0_probe: int
    non_dominant_stratum_rate: float
    mixture_weight: float


def _iter_jsonl_gz_fast(path: str, max_lines: int = 0) -> Iterable[bytes]:
    """Stream lines from `.jsonl.gz` via C `gzip -dc` subprocess outside the Python GIL."""
    proc = None
    try:
        proc = subprocess.Popen(
            ["gzip", "-dc", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        assert proc.stdout is not None
        for i, line in enumerate(proc.stdout):
            if max_lines > 0 and i >= max_lines:
                break
            yield line
    finally:
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass


def _fast_header_meta(raw_line: bytes) -> dict:
    """Parse session metadata without decoding the multi-100KB `text` field (~25x faster metadata scan)."""
    idx = raw_line.find(b', "text":')
    if idx < 0:
        idx = raw_line.find(b',"text":')
    if idx > 0:
        try:
            return json.loads(raw_line[:idx] + b"}")
        except Exception:
            pass
    try:
        d = json.loads(raw_line)
        return {k: v for k, v in d.items() if k != "text"}
    except Exception:
        return {}


def discover_primary_profile(
    train_dir: str,
    probe_full_docs: int = 128,
    meta_max_docs: int = 0,
    holdout_repos: Optional[Set[str]] = None,
    precomputed_meta: Optional[Tuple[Sequence[str], np.ndarray, Sequence[str], np.ndarray]] = None,
    precomputed_sys_blocks: Optional[List[str]] = None,
) -> PrimaryProfile:
    """Discover all primary `/data/train` structural invariants & stratum outcome statistics at runtime."""
    hold = holdout_repos or set()
    gz_path = os.path.join(train_dir, "sessions.jsonl.gz")
    off_path = os.path.join(train_dir, "offsets.npy")
    lens: Optional[np.ndarray] = None
    if os.path.isfile(off_path):
        offs = np.load(off_path)
        lens = (offs[:, 1] - offs[:, 0]).astype(np.float64)

    sys_counter: collections.Counter = collections.Counter()
    tool_arg_keys: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    tool_arities: Dict[str, List[int]] = collections.defaultdict(list)
    tool_counts: collections.Counter = collections.Counter()
    last_tool_counts: collections.Counter = collections.Counter()
    ws_roots: collections.Counter = collections.Counter()
    ver_suffixes: collections.Counter = collections.Counter()
    ext_stratum_cooc: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    obs_hdr_cnt: collections.Counter = collections.Counter()
    eof_cnt: collections.Counter = collections.Counter()
    n_probed = 0
    tot_prim_resps = 0

    for raw in _iter_jsonl_gz_fast(gz_path, max_lines=probe_full_docs):
        d = json.loads(raw)
        if canon_repo_key(d.get("repo") or d.get("repo_key")) in hold:
            continue
        n_probed += 1
        txt = d.get("text", "")
        sp_sys = _extract_system_span(txt)
        if sp_sys is not None:
            sys_counter[txt[sp_sys[0]:sp_sys[1]]] += 1

        lang_raw = d.get("language")
        g_doc = _canon_stratum_token(str(lang_raw)) if (lang_raw and str(lang_raw).strip()) else ""
        if g_doc:
            for me in _RE_EXT_HINT.finditer(txt[:16384]):
                ext = me.group(1).lower()
                if not ext.isdigit() and ext not in ("json", "md", "txt", "yml", "yaml", "toml", "xml", "lock"):
                    ext_stratum_cooc[ext][g_doc] += 1

        calls_in_doc: List[str] = []
        for b0, b1 in _iter_tag_bodies(txt, _TC_OPEN, _TC_CLOSE):
            c_raw = txt[b0:b1].strip()
            try:
                obj = json.loads(c_raw)
                nm = str(obj.get("name", ""))
                args = obj.get("arguments", {})
                if nm and isinstance(args, dict):
                    tool_counts[nm] += 1
                    tool_arities[nm].append(len(args))
                    for k in args.keys():
                        tool_arg_keys[nm][k] += 1
                    calls_in_doc.append(nm)
            except Exception:
                pass
        if calls_in_doc:
            last_tool_counts[calls_in_doc[-1]] += 1

        for r0, r1 in _iter_tag_bodies(txt, _TR_OPEN, _TR_CLOSE):
            tot_prim_resps += 1
            body = txt[r0:min(r1, r0 + 256)]
            if body.startswith("\n"):
                body = body[1:]
            mo = _RE_OBS_HDR.match(body)
            if mo:
                obs_hdr_cnt[mo.group(1)] += 1
        for ms in _RE_EOF_SENTINEL.finditer(txt[-4096:]):
            eof_cnt[ms.group(1)] += 1

        for mw in _RE_GENERIC_MOUNT.finditer(txt[:24576]):
            root = mw.group(1)
            sub = mw.group(2) or ""
            ws_roots[root] += 1
            if sub:
                mv = _RE_VER_TAIL.search(sub)
                if mv:
                    ver_suffixes[mv.group(0)] += 1

    modal_sys = sys_counter.most_common(1)[0][0] if sys_counter else ""
    top_sys = list(precomputed_sys_blocks) if precomputed_sys_blocks else [s for s, c in sys_counter.most_common(4) if c >= 2]
    if modal_sys and modal_sys not in top_sys:
        top_sys.insert(0, modal_sys)
    ws_root = ws_roots.most_common(1)[0][0] if ws_roots else ""
    ws_ver = ver_suffixes.most_common(1)[0][0] if ver_suffixes else ""

    ext_to_stratum: Dict[str, str] = {}
    for ext, cnts in ext_stratum_cooc.items():
        top_g, top_c = cnts.most_common(1)[0]
        if top_c >= 3 and top_c / max(sum(cnts.values()), 1) >= 0.60:
            ext_to_stratum[ext] = top_g

    prim_obs = {k for k, c in obs_hdr_cnt.items() if c / max(tot_prim_resps, 1) >= 0.10}
    prim_eof = {k for k, c in eof_cnt.items() if c / max(n_probed, 1) >= 0.10}

    finish_tool = last_tool_counts.most_common(1)[0][0] if last_tool_counts else ""
    bash_tool = ""
    editor_tool = ""
    core_tool_keys: Dict[str, Set[str]] = {}
    for nm, tot_c in tool_counts.most_common():
        core_tool_keys[nm] = {k for k, kc in tool_arg_keys[nm].items() if kc / max(tot_c, 1) >= 0.10}
        if nm == finish_tool or tot_c < 5:
            continue
        ars = sorted(tool_arities[nm])
        med_ar = ars[len(ars) // 2] if ars else 0
        if med_ar == 1 and not bash_tool:
            bash_tool = nm
        elif med_ar >= 2 and not editor_tool:
            editor_tool = nm

    all_repos: Set[str] = set()
    r2_repos: Set[str] = set()
    stratum_tok = collections.defaultdict(lambda: [0.0, 0.0])
    res1_lens: List[float] = []

    if precomputed_meta is not None:
        p_repos, p_res, p_strata, p_lens = precomputed_meta
        for rk_raw, r_val, g, w_len in zip(p_repos, p_res, p_strata, p_lens):
            rk = canon_repo_key(rk_raw)
            if rk in hold:
                continue
            if rk:
                all_repos.add(rk)
            r = 1 if int(r_val) == 1 else 0
            if r == 1 and rk:
                r2_repos.add(rk)
            wl = float(w_len)
            stratum_tok[g][r] += wl
            if r == 1:
                res1_lens.append(wl)
    else:
        for i, raw in enumerate(_iter_jsonl_gz_fast(gz_path, max_lines=meta_max_docs)):
            meta = _fast_header_meta(raw)
            rk = canon_repo_key(meta.get("repo") or meta.get("repo_key"))
            if rk in hold:
                continue
            if rk:
                all_repos.add(rk)
            r = 1 if meta.get("resolved") == 1 else 0
            if r == 1 and rk:
                r2_repos.add(rk)
            g = infer_stratum_from_doc(meta, ext_to_stratum)
            w_len = float(lens[i]) if (lens is not None and i < len(lens)) else float(len(raw))
            stratum_tok[g][r] += w_len
            if r == 1:
                res1_lens.append(w_len)

    r1_deficit_repos = all_repos - r2_repos
    tot_tok = max(sum(v[0] + v[1] for v in stratum_tok.values()), 1.0)
    stratum_share = {g: (v[0] + v[1]) / tot_tok for g, v in stratum_tok.items()}
    stratum_r1 = {g: v[1] / max(v[0] + v[1], 1.0) for g, v in stratum_tok.items()}
    med_r1 = float(np.median(res1_lens)) if res1_lens else 32768.0

    return PrimaryProfile(
        modal_system_block=modal_sys,
        system_blocks=top_sys,
        primary_tools=core_tool_keys,
        bash_tool_name=bash_tool,
        editor_tool_name=editor_tool,
        finish_tool_name=finish_tool,
        ws_root=ws_root,
        ws_ver_suffix=ws_ver,
        ext_to_stratum=ext_to_stratum,
        primary_obs_prefixes=prim_obs,
        primary_eof_markers=prim_eof,
        r2_repos=r2_repos,
        r1_deficit_repos=r1_deficit_repos,
        all_primary_repos=all_repos,
        stratum_token_share=stratum_share,
        stratum_res1_share=stratum_r1,
        median_res1_len=med_r1,
    )


def compute_mposc_doc_weights(
    strata: Sequence[str],
    resolved: np.ndarray,
    doc_lens: np.ndarray,
    primary: PrimaryProfile,
    t_frac: float,
    cd_start: float = 0.75,
    beta_trunk: float = 1.8,
    beta_cooldown: float = 4.2,
    max_within_mult: float = 5.0,
    len_damp_power: float = 0.5,
    keep_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute per-document sampling probabilities under Margin-Preserving Outcome-Stratified Curriculum (`MP-OSC`)."""
    n = len(resolved)
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    if keep_mask is None:
        keep_mask = np.ones(n, dtype=bool)

    if t_frac <= cd_start:
        beta = float(beta_trunk)
    else:
        alpha = min(1.0, max(0.0, (t_frac - cd_start) / max(1.0 - cd_start, 1e-6)))
        beta = float(beta_trunk + alpha * (beta_cooldown - beta_trunk))

    med_len = max(float(primary.median_res1_len), 1.0)
    raw = np.zeros(n, dtype=np.float64)
    by_g: Dict[str, List[int]] = collections.defaultdict(list)
    base_mass_by_g: Dict[str, float] = collections.defaultdict(float)

    for i in range(n):
        if not keep_mask[i]:
            continue
        g = strata[i]
        by_g[g].append(i)
        li = max(float(doc_lens[i]), 1.0)
        base_mass_by_g[g] += li
        if int(resolved[i]) == 1:
            raw[i] = beta * li
        else:
            damp = (med_len / max(li, med_len)) ** len_damp_power
            raw[i] = damp * li

    tot_base = max(sum(base_mass_by_g.values()), 1.0)
    probs = np.zeros(n, dtype=np.float64)

    for g, idxs in by_g.items():
        target_g = base_mass_by_g[g] / tot_base
        arr_idx = np.asarray(idxs, dtype=np.int64)
        w_g = raw[arr_idx].copy()
        s_g = w_g.sum()
        if s_g <= 0:
            w_g[:] = 1.0 / len(arr_idx)
        else:
            w_g /= s_g
        base_g = np.maximum(doc_lens[arr_idx].astype(np.float64), 1.0)
        base_g /= base_g.sum()
        cap = max_within_mult * base_g
        excess_mask = w_g > cap
        if np.any(excess_mask) and not np.all(excess_mask):
            capped_sum = cap[excess_mask].sum()
            rem_budget = max(0.0, 1.0 - capped_sum)
            free_sum = w_g[~excess_mask].sum()
            w_g[excess_mask] = cap[excess_mask]
            if free_sum > 0:
                w_g[~excess_mask] *= rem_budget / free_sum
        probs[arr_idx] = target_g * w_g

    tot_p = probs.sum()
    if tot_p > 0:
        probs /= tot_p
    return probs


def discover_extra_subsets(
    extra_root: str,
    primary: PrimaryProfile,
    probe_docs: int = 32,
    meta_scan_docs: int = 600,
    holdout_repos: Optional[Set[str]] = None,
) -> List[ExtraSubsetSignature]:
    """Single-pass parallel C `gzip -dc` structural discovery across `extra_root/*` (`0` hardcoded names)."""
    hold = holdout_repos or set()
    if not os.path.isdir(extra_root):
        return []

    dominant_stratum = max(primary.stratum_token_share.items(), key=lambda kv: kv[1])[0] if primary.stratum_token_share else ""
    prim_bash_keys = primary.primary_tools.get(primary.bash_tool_name, set())
    prim_ed_keys = primary.primary_tools.get(primary.editor_tool_name, set())
    prim_fin_keys = primary.primary_tools.get(primary.finish_tool_name, set())
    prim_sys_set = set(primary.system_blocks) if primary.system_blocks else ({primary.modal_system_block} if primary.modal_system_block else set())

    subdirs = [
        (sub, os.path.join(extra_root, sub, "sessions.jsonl.gz"))
        for sub in sorted(os.listdir(extra_root))
        if os.path.isfile(os.path.join(extra_root, sub, "sessions.jsonl.gz"))
    ]
    if not subdirs:
        return []

    total_read = max(probe_docs, meta_scan_docs)

    def _probe_one(item: Tuple[str, str]) -> Optional[ExtraSubsetSignature]:
        sub, gz_path = item
        n_docs = 0
        n_think = 0
        n_has_res = 0
        tot_turns_with_calls = 0
        single_call_turns = 0
        tot_calls = 0
        iso_calls = 0
        ed_calls = 0
        bash_names: collections.Counter = collections.Counter()
        obs_hdrs: collections.Counter = collections.Counter()
        eof_markers: collections.Counter = collections.Counter()
        json_resp_hits = 0
        tot_resps = 0
        mount_roots: collections.Counter = collections.Counter()
        sys_matches_primary = 0

        rescued_r1: Set[str] = set()
        new_r0: Set[str] = set()
        non_dom = 0
        scanned = 0

        for line_idx, raw in enumerate(_iter_jsonl_gz_fast(gz_path, max_lines=total_read)):
            if line_idx < probe_docs:
                try:
                    d = json.loads(raw)
                except Exception:
                    continue
                rk = canon_repo_key(d.get("repo") or d.get("repo_key"))
                if rk in hold:
                    continue
                n_docs += 1
                if d.get("resolved") in (0, 1, True, False):
                    n_has_res += 1
                txt = d.get("text", "")
                if _TH_OPEN in txt and _TH_CLOSE in txt:
                    n_think += 1
                sp_sys = _extract_system_span(txt)
                if sp_sys is not None and txt[sp_sys[0]:sp_sys[1]] in prim_sys_set:
                    sys_matches_primary += 1

                # Scan up to first 196 KB + last 32 KB in O(N) C str.find (bounds giant multi-MB docs)
                scan_txt = txt if len(txt) <= 229376 else (txt[:196608] + "\n" + txt[-32768:])
                for t0, t1 in _iter_tag_bodies(scan_txt, _ASST_HDR, _EOT):
                    turn_clean = _strip_think_fast(scan_txt[t0:t1])
                    turn_calls = 0
                    for c0, c1 in _iter_tag_bodies(turn_clean, _TC_OPEN, _TC_CLOSE):
                        try:
                            o = json.loads(turn_clean[c0:c1].strip())
                            nm = str(o.get("name", ""))
                            args = o.get("arguments", {})
                            if not nm or not isinstance(args, dict):
                                continue
                            turn_calls += 1
                            tot_calls += 1
                            keys = set(args.keys())
                            if nm == primary.bash_tool_name or (prim_bash_keys and keys == prim_bash_keys) or (len(keys) == 1 and prim_bash_keys and keys <= prim_bash_keys):
                                iso_calls += 1
                                bash_names[nm] += 1
                            elif nm == primary.editor_tool_name or (prim_ed_keys and len(keys & prim_ed_keys) >= 2):
                                iso_calls += 1
                                ed_calls += 1
                            elif nm == primary.finish_tool_name or len(keys) == 0 or (prim_fin_keys and len(keys) <= 2 and len(keys & prim_fin_keys) >= 1):
                                iso_calls += 1
                        except Exception:
                            pass
                    if turn_calls > 0:
                        tot_turns_with_calls += 1
                        if turn_calls == 1:
                            single_call_turns += 1

                for r0, r1 in _iter_tag_bodies(scan_txt, _TR_OPEN, _TR_CLOSE):
                    tot_resps += 1
                    body = scan_txt[r0:min(r1, r0 + 512)]
                    if body.startswith("\n"):
                        body = body[1:]
                    mo = _RE_OBS_HDR.match(body)
                    if mo and mo.group(1) not in primary.primary_obs_prefixes:
                        obs_hdrs[mo.group(1)] += 1
                    bs = body.lstrip()
                    if bs.startswith("{"):
                        # Pure structural JSON wrapper check: tool_response body is a JSON object with string stdout fields
                        full_b = scan_txt[r0:r1].strip()
                        if full_b.startswith("{") and full_b.endswith("}"):
                            try:
                                robj = json.loads(full_b)
                                if isinstance(robj, dict) and any(isinstance(v, str) for v in robj.values()) and len(robj) <= 6:
                                    json_resp_hits += 1
                            except Exception:
                                pass

                last_tc_i = scan_txt.rfind(_TC_OPEN)
                if last_tc_i >= 0:
                    doc_eofs = {
                        ms.group(1)
                        for ms in _RE_EOF_SENTINEL.finditer(scan_txt[last_tc_i:])
                        if ms.group(1) not in primary.primary_eof_markers
                    }
                    for tok_s in doc_eofs:
                        eof_markers[tok_s] += 1

                for mw in _RE_GENERIC_MOUNT.finditer(txt[:24576]):
                    mount_roots[mw.group(1)] += 1

                meta = d
            else:
                meta = _fast_header_meta(raw)
                rk = canon_repo_key(meta.get("repo") or meta.get("repo_key"))
                if rk in hold:
                    continue

            scanned += 1
            if meta.get("resolved") == 1 and rk:
                if rk in primary.r1_deficit_repos:
                    rescued_r1.add(rk)
                elif rk not in primary.all_primary_repos:
                    new_r0.add(rk)
            g = infer_stratum_from_doc(meta, primary.ext_to_stratum)
            if g != dominant_stratum and g != "other":
                non_dom += 1

        if n_docs == 0:
            return None

        think_rate = n_think / n_docs
        iso_rate = iso_calls / max(tot_calls, 1)
        single_rate = single_call_turns / max(tot_turns_with_calls, 1)
        has_res = (n_has_res / n_docs) >= 0.5

        if not has_res:
            return ExtraSubsetSignature(sub, gz_path, False, "no_resolved_supervision", "rejected",
                                        think_rate, iso_rate, has_res, None, None, False, None, None, False, 0, 0, 0.0, 0.0)
        if think_rate < 0.95:
            return ExtraSubsetSignature(sub, gz_path, False, f"low_think_rate={think_rate:.2f}", "rejected",
                                        think_rate, iso_rate, has_res, None, None, False, None, None, False, 0, 0, 0.0, 0.0)
        if iso_rate < 0.85 or single_rate < 0.65 or not bash_names:
            return ExtraSubsetSignature(sub, gz_path, False, f"non_isomorphic_schema={iso_rate:.2f},single={single_rate:.2f}", "rejected",
                                        think_rate, iso_rate, has_res, None, None, False, None, None, False, 0, 0, 0.0, 0.0)

        bash_alias = bash_names.most_common(1)[0][0]
        has_isomorphic_editor = (ed_calls / max(tot_calls, 1)) >= 0.05

        obs_prefix: Optional[str] = None
        if obs_hdrs:
            top_obs, top_obs_c = obs_hdrs.most_common(1)[0]
            if top_obs_c / max(tot_resps, 1) >= 0.20:
                obs_prefix = top_obs

        foreign_eof: Optional[str] = None
        if eof_markers:
            top_eof, top_eof_c = eof_markers.most_common(1)[0]
            if top_eof_c / max(n_docs, 1) >= 0.50:
                foreign_eof = top_eof

        unwrap_json = (json_resp_hits / max(tot_resps, 1)) >= 0.20
        top_mount = mount_roots.most_common(1)[0][0] if mount_roots else primary.ws_root
        rewrite_mount = top_mount if (top_mount and primary.ws_root and top_mount != primary.ws_root) else None
        swap_sys = (sys_matches_primary / n_docs) < 0.80

        if not has_isomorphic_editor:
            family = "twin_bash"
        elif bash_alias != primary.bash_tool_name or obs_prefix is not None or rewrite_mount is not None:
            family = "twin_multi"
        else:
            family = "native"

        non_dom_rate = non_dom / max(scanned, 1)
        fam_prior = {"native": 1.35, "twin_multi": 1.00, "twin_bash": 0.72}[family]
        rescue_boost = 1.0 + 0.8 * min(1.0, len(rescued_r1) / 150.0) + 0.5 * min(1.0, len(new_r0) / 300.0) + 0.6 * non_dom_rate
        mix_w = fam_prior * rescue_boost

        return ExtraSubsetSignature(
            name=sub,
            path=gz_path,
            admitted=True,
            reject_reason="",
            family=family,
            think_rate=think_rate,
            single_call_rate=iso_rate,
            has_resolved_labels=has_res,
            bash_alias=bash_alias,
            obs_prefix=obs_prefix,
            unwrap_json_response=unwrap_json,
            foreign_eof_marker=foreign_eof,
            rewrite_mount_root=rewrite_mount,
            swap_system_prompt=swap_sys,
            rescued_r1_probe=len(rescued_r1),
            new_r0_probe=len(new_r0),
            non_dominant_stratum_rate=non_dom_rate,
            mixture_weight=mix_w,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(subdirs))) as ex:
        sigs = [r for r in ex.map(_probe_one, subdirs) if r is not None]

    tot_w = sum(s.mixture_weight for s in sigs if s.admitted)
    if tot_w > 0:
        for s in sigs:
            if s.admitted:
                s.mixture_weight /= tot_w
    return sigs


def _unwrap_single_tool_response(
    body: str,
    obs_prefix: Optional[str],
    unwrap_json: bool,
    foreign_eof_marker: Optional[str],
) -> str:
    lead_nl = "\n" if body.startswith("\n") else ""
    out = body[1:] if lead_nl else body
    if obs_prefix and out.startswith(obs_prefix):
        out = out[len(obs_prefix):]
    if unwrap_json:
        s = out.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    if "output" in obj and isinstance(obj["output"], str):
                        out = obj["output"]
                    else:
                        # Structural head/tail or multi-part string unwrapping (handles output_head + output_tail)
                        str_items = [(k, v) for k, v in obj.items() if isinstance(v, str) and v]
                        if len(str_items) == 1:
                            out = str_items[0][1]
                        elif len(str_items) >= 2:
                            out = "\n...\n".join(v for _, v in str_items[:2])
            except Exception:
                pass
    if foreign_eof_marker and foreign_eof_marker in out:
        out = "\n".join(ln for ln in out.splitlines() if foreign_eof_marker not in ln)
    return lead_nl + out


def normalize_extra_text(doc: dict, sig: ExtraSubsetSignature, primary: PrimaryProfile) -> str:
    """Deterministically normalize an admitted `extra/` trajectory into primary `/data/train` surface conventions in O(N)."""
    txt = doc.get("text", "")
    if not txt:
        return ""

    # 1. Canonicalize `<system>` header to primary modal system block when not already a primary system block
    if sig.swap_system_prompt and primary.modal_system_block:
        prim_sys_set = set(primary.system_blocks) if primary.system_blocks else {primary.modal_system_block}
        sp_sys = _extract_system_span(txt)
        if sp_sys is not None and txt[sp_sys[0]:sp_sys[1]] not in prim_sys_set:
            txt = txt[:sp_sys[0]] + primary.modal_system_block + txt[sp_sys[1]:]

    # 2. O(N) non-regex `<tool_response>` unwrapping (`obs_prefix`, JSON stdout wrappers, foreign EOF marker)
    if sig.obs_prefix or sig.unwrap_json_response or sig.foreign_eof_marker:
        if _TR_OPEN in txt:
            parts = txt.split(_TR_OPEN)
            rebuilt = [parts[0]]
            for p in parts[1:]:
                j = p.find(_TR_CLOSE)
                if j >= 0:
                    unwrapped = _unwrap_single_tool_response(
                        p[:j], sig.obs_prefix, sig.unwrap_json_response, sig.foreign_eof_marker
                    )
                    rebuilt.append(_TR_OPEN + unwrapped + p[j:])
                else:
                    rebuilt.append(_TR_OPEN + p)
            txt = "".join(rebuilt)

    # 3. Canonicalize bash tool alias (`sig.bash_alias` -> `primary.bash_tool_name`)
    if sig.bash_alias and primary.bash_tool_name and sig.bash_alias != primary.bash_tool_name:
        txt = txt.replace(f'"name": "{sig.bash_alias}"', f'"name": "{primary.bash_tool_name}"')
        txt = txt.replace(f'"name":"{sig.bash_alias}"', f'"name":"{primary.bash_tool_name}"')

    # 4. Canonicalize workspace mount path
    target_ws = format_workspace_dir(doc, primary.ws_root, primary.ws_ver_suffix)
    if target_ws:
        if sig.rewrite_mount_root:
            root_esc = re.escape(sig.rewrite_mount_root)
            txt = re.sub(rf"{root_esc}(?=[^A-Za-z0-9_-]|$)", target_ws, txt)
        elif primary.ws_ver_suffix and primary.ws_ver_suffix not in txt[:8192]:
            repo_raw = str(doc.get("repo") or doc.get("repo_key") or "").strip()
            if repo_raw:
                short = repo_raw.split("/")[-1]
                if short and primary.ws_root:
                    flat = f"{primary.ws_root}/{short}"
                    if flat in txt:
                        txt = txt.replace(flat, target_ws)

    return txt


# Role categories for tokenizer-agnostic span tagging:
#   0: context / system / user / tool_response
#   1: <think> reasoning trace
#   2: assistant natural-language reply
#   3: <tool_call> outer envelope / tool name
#   4: non-empty <tool_args> JSON value payload (target metric)
#  10: empty `{}` stub <tool_args> or foreign EOF sentinel call (`w = 0.0` when `mask_empty_args=True`)
CAT_CONTEXT = 0
CAT_THINK = 1
CAT_REPLY = 2
CAT_TOOL_ENV = 3
CAT_TOOL_ARGS = 4
CAT_EMPTY_ARGS = 10


def extract_char_role_spans(
    text: str,
    mask_empty_args: bool = True,
    foreign_eof_marker: Optional[str] = None,
) -> List[Tuple[int, int, int]]:
    """Strictly `O(N)` `str.find` span tagger returning sorted `(char_start, char_end, cat)` for assistant turns."""
    spans: List[Tuple[int, int, int]] = []
    for t_start, t_end in _iter_tag_bodies(text, _ASST_HDR, _EOT):
        cursor = t_start
        while cursor < t_end:
            i_th = text.find(_TH_OPEN, cursor, t_end)
            i_tc = text.find(_TC_OPEN, cursor, t_end)
            if i_th < 0 and i_tc < 0:
                spans.append((cursor, t_end, CAT_REPLY))
                break
            if i_th >= 0 and (i_tc < 0 or i_th < i_tc):
                if i_th > cursor:
                    spans.append((cursor, i_th, CAT_REPLY))
                j_th = text.find(_TH_CLOSE, i_th + len(_TH_OPEN), t_end)
                if j_th < 0:
                    spans.append((i_th, t_end, CAT_THINK))
                    break
                end_th = j_th + len(_TH_CLOSE)
                spans.append((i_th, end_th, CAT_THINK))
                cursor = end_th
            else:
                if i_tc > cursor:
                    spans.append((cursor, i_tc, CAT_REPLY))
                j_tc = text.find(_TC_CLOSE, i_tc + len(_TC_OPEN), t_end)
                if j_tc < 0:
                    spans.append((i_tc, t_end, CAT_REPLY))
                    break
                end_tc = j_tc + len(_TC_CLOSE)
                k_arg = text.find('"arguments"', i_tc + len(_TC_OPEN), j_tc)
                colon = text.find(":", k_arg + 11, j_tc) if k_arg >= 0 else -1
                outer_brace = text.rfind("}", colon + 1, j_tc) if colon >= 0 else -1
                if colon >= 0 and outer_brace > colon:
                    arg_s = colon + 1
                    while arg_s < outer_brace and text[arg_s].isspace():
                        arg_s += 1
                    arg_e = outer_brace
                    arg_str = text[arg_s:arg_e].strip()
                    is_empty_or_foreign = (
                        arg_str in ("{}", "{ }", "")
                        or (foreign_eof_marker is not None and foreign_eof_marker in arg_str)
                    )
                    spans.append((i_tc, arg_s, CAT_TOOL_ENV))
                    spans.append((
                        arg_s,
                        arg_e,
                        CAT_EMPTY_ARGS if (is_empty_or_foreign and mask_empty_args) else CAT_TOOL_ARGS,
                    ))
                    spans.append((arg_e, end_tc, CAT_TOOL_ENV))
                else:
                    spans.append((i_tc, end_tc, CAT_TOOL_ENV))
                cursor = end_tc
    return spans


def map_char_spans_to_token_weights(
    tok_char_ends: np.ndarray,
    tok_byte_lens: np.ndarray,
    spans: List[Tuple[int, int, int]],
    w_context: float = 0.04,
    w_think: float = 0.18,
    w_reply: float = 0.20,
    w_tool_env: float = 0.55,
    w_tool_args: float = 1.00,
) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized `O(N_tok + N_spans)` mapping from character role spans to `(token_cats, token_loss_weights)`."""
    n = len(tok_char_ends)
    cats = np.zeros(n, dtype=np.uint8)
    if spans and n > 0:
        starts = np.array([s[0] for s in spans], dtype=np.int64)
        ends = np.array([s[1] for s in spans], dtype=np.int64)
        scats = np.array([s[2] for s in spans], dtype=np.uint8)
        i_s = np.searchsorted(tok_char_ends, starts, side="right")
        i_e = np.searchsorted(tok_char_ends, ends, side="right")
        for a, b, c in zip(i_s, i_e, scats):
            if b > a:
                cats[a:b] = c

    lut = np.zeros(16, dtype=np.float32)
    lut[CAT_CONTEXT] = w_context
    lut[CAT_THINK] = w_think
    lut[CAT_REPLY] = w_reply
    lut[CAT_TOOL_ENV] = w_tool_env
    lut[CAT_TOOL_ARGS] = w_tool_args
    lut[CAT_EMPTY_ARGS] = 0.0

    role_w = lut[cats]
    byte_scale = np.where((cats == CAT_TOOL_ARGS) | (cats == CAT_TOOL_ENV), np.maximum(tok_byte_lens, 1.0), 1.0)
    weights = (role_w * byte_scale).astype(np.float32)
    return cats, weights
