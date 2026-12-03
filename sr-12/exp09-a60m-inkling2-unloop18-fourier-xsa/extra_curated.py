"""Zero-idle runtime-discovered `<data>/train/extra/` async builder + zero-copy dual-slab corpus view (`sr-12/exp06`).

Discovers `<data>/train/extra/*` subdirectories dynamically at runtime (`README.md §1.2` dataset-agnostic compliance)
and probes sample trajectories against the primary `<data>/train` system prompt, core tool schema, `<tool_args>`
byte-distribution JS divergence, novel-repository coverage, and language diversity inside a clean background
subprocess overlapped with `SystemBodyMacro` BPE fit + parallel retokenization + Stage 1 training (`0.0 s` GPU wait,
zero CUDA/NCCL fork, strict `dev_access == 0` path construction).
"""
import collections
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

_VERSION_SUF_RE = re.compile(r"__\d+(?:\.\d+)*$")
_TC_PROBE_RE = re.compile(
    r'<tool_call>\s*\{"name":\s*"([^"]+)",\s*"arguments":\s*(\{.*?\})\s*\}\s*</tool_call>',
    flags=re.DOTALL,
)
_TOOL_RESP_RE = re.compile(r"<tool_response>(.*?)</tool_response>", flags=re.DOTALL)
_SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
_ASST_HDR_CANDS = (
    "<|start_header_id|>assistant<|end_header_id|>\n",
    "<|im_start|>assistant\n",
    "<|start_header_id|>assistant<|end_header_id|>",
    "<|im_start|>assistant",
)
_STREAM_WORKER_CTX = None


def canon_repo_key(rk: str) -> str:
    s = str(rk or "").strip().lower()
    if not s:
        return ""
    s = _VERSION_SUF_RE.sub("", s)
    return s.replace("/", "_").replace("__", "_")


def hash_repo_key(rk: str) -> int:
    c = canon_repo_key(rk)
    rh_b = c.encode("utf-8", "ignore")
    rh = int.from_bytes(hashlib.blake2b(rh_b, digest_size=8, person=b"e_repo").digest(), "little") & 0x7FFFFFFFFFFFFFFF
    return 1 if rh == 0 else rh


class DualCorpusView:
    """Zero-copy two-slab memmap view (`base` in `[0, n0)` and `extra` in `[n0, n0 + n1)`)."""

    def __init__(self, base: np.ndarray, extra: np.ndarray):
        self.base = base
        self.extra = extra
        self.n0 = int(len(base))
        self.n1 = int(len(extra))
        self.dtype = base.dtype

    def __len__(self) -> int:
        return self.n0 + self.n1

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            lo = 0 if idx.start is None else int(idx.start)
            hi = (self.n0 + self.n1) if idx.stop is None else int(idx.stop)
            if hi <= self.n0:
                return self.base[lo:hi]
            if lo >= self.n0:
                return self.extra[lo - self.n0:hi - self.n0]
            return np.concatenate([self.base[lo:self.n0], self.extra[0:hi - self.n0]])
        i = int(idx)
        return self.base[i] if i < self.n0 else self.extra[i - self.n0]


def _find_subset_gz(sub_dir: str) -> str:
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(sub_dir, fn)
        if os.path.isfile(p):
            return p
    return ""


def resolve_extra_root(data_dir: str) -> str:
    """Resolves `<data>/train/extra` directly without touching parent `<data>` entries (`dev_access == 0`)."""
    d_str = str(data_dir)
    cands = [os.path.join(d_str, "train", "extra")]
    if os.path.basename(os.path.normpath(d_str)) == "train":
        cands.append(os.path.join(d_str, "extra"))
    for cand in cands:
        if not os.path.isdir(cand):
            continue
        try:
            with os.scandir(cand) as it:
                for ent in it:
                    if ent.is_dir() and _find_subset_gz(ent.path):
                        return cand
        except OSError:
            continue
    return ""


def _resolve_primary_sessions_gz(data_dir: str) -> str:
    """Resolves `<data>/train/sessions.jsonl.gz` directly without touching parent `<data>` (`dev_access == 0`)."""
    d_str = str(data_dir)
    cands = [
        os.path.join(d_str, "train", "sessions.jsonl.gz"),
        os.path.join(d_str, "train", "traces.jsonl.gz"),
    ]
    if os.path.basename(os.path.normpath(d_str)) == "train":
        cands.append(os.path.join(d_str, "sessions.jsonl.gz"))
        cands.append(os.path.join(d_str, "traces.jsonl.gz"))
    for cand in cands:
        if os.path.isfile(cand):
            return cand
    return ""


def _pick_extra_dir(prefer_dir: str, fallback_dir: str, min_free_gb: float = 10.0) -> str:
    need = int(min_free_gb * (1 << 30))
    for base in (prefer_dir, "/dev/shm", tempfile.gettempdir(), fallback_dir):
        if not base:
            continue
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free >= need:
                    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_extra_", dir=fallback_dir)


def compute_tiered_extra_plan(
    offs_all: np.ndarray,
    N_base: int,
    p_base: np.ndarray,
    repo_ids_base: np.ndarray,
    extra_tiers: np.ndarray,
    extra_repo_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    f_base: float,
    f_t0: float,
    f_t1: float,
    repo_alpha: float = 0.25,
    holdout_repo_hashes: set | None = None,
):
    """Builds combined `(p_inc_all, repo_ids_all, stats)` over `[0 .. N_base + N_extra)` matching target token shares."""
    N_tot = len(offs_all)
    N_ext = N_tot - int(N_base)
    if N_ext <= 0:
        return p_base.copy(), repo_ids_base.copy(), {"n_extra": 0}

    lens = (offs_all[:, 1] - offs_all[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, int(T)).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)

    base_max_rid = int(repo_ids_base.max()) + 1 if len(repo_ids_base) > 0 else 1
    repo_ids_all = np.empty(N_tot, dtype=np.int32)
    repo_ids_all[:N_base] = repo_ids_base

    ext_rmap = {}
    ext_rids = np.empty(N_ext, dtype=np.int32)
    for i in range(N_ext):
        rh = int(extra_repo_hashes[i])
        rid = ext_rmap.get(rh)
        if rid is None:
            rid = base_max_rid + len(ext_rmap)
            ext_rmap[rh] = rid
        ext_rids[i] = rid
    repo_ids_all[N_base:] = ext_rids

    n_ext_repos = max(1, len(ext_rmap))
    ext_eff = eff_L[N_base:]
    rel_rids = ext_rids - base_max_rid
    repo_toks = np.bincount(rel_rids, weights=ext_eff, minlength=n_ext_repos)
    pos_rt = repo_toks[repo_toks > 0]
    med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
    repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-float(repo_alpha)), 0.12, 3.0)
    ext_score = repo_w[rel_rids]

    if holdout_repo_hashes:
        ban_mask = np.array([int(rh) in holdout_repo_hashes for rh in extra_repo_hashes], dtype=bool)
        ext_score = np.where(ban_mask, 0.0, ext_score)

    is_hold_base = np.array([i in holdout_set for i in range(N_base)], dtype=bool)
    base_eff = np.where(is_hold_base, 0.0, eff_L[:N_base])
    base_kept_toks = float(np.sum(p_base.astype(np.float64) * base_eff))
    if base_kept_toks <= 0.0 or f_base <= 0.0:
        return p_base.copy(), repo_ids_base.copy(), {"n_extra": 0}

    def _solve_tier_probs(mask_t: np.ndarray, f_share: float) -> np.ndarray:
        out = np.zeros(N_ext, dtype=np.float32)
        if f_share <= 0.0 or not np.any(mask_t):
            return out
        target_toks = base_kept_toks * (float(f_share) / float(f_base))
        sc_t = ext_score[mask_t]
        ef_t = ext_eff[mask_t]
        avail_toks = float(np.sum(ef_t[sc_t > 0.0]))
        if avail_toks <= 0.0:
            return out
        if target_toks >= 0.995 * avail_toks:
            out[mask_t] = np.where(sc_t > 0.0, 1.0, 0.0).astype(np.float32)
            return out
        lo, hi = 0.0, 500.0
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.minimum(1.0, mid * sc_t) * ef_t)) < target_toks:
                lo = mid
            else:
                hi = mid
        out[mask_t] = np.minimum(1.0, 0.5 * (lo + hi) * sc_t).astype(np.float32)
        return out

    m_t0 = (extra_tiers == 0)
    m_t1 = (extra_tiers == 1)
    f_t0_eff = float(f_t0)
    f_t1_eff = float(f_t1)
    if not np.any(m_t0) and np.any(m_t1):
        f_t1_eff += f_t0_eff
        f_t0_eff = 0.0
    elif not np.any(m_t1) and np.any(m_t0):
        f_t0_eff += f_t1_eff
        f_t1_eff = 0.0
    p_t0 = _solve_tier_probs(m_t0, f_t0_eff)
    p_t1 = _solve_tier_probs(m_t1, f_t1_eff)
    p_ext = p_t0 + p_t1

    p_all = np.empty(N_tot, dtype=np.float32)
    p_all[:N_base] = p_base
    p_all[N_base:] = p_ext
    for h_i in holdout_set:
        if 0 <= int(h_i) < N_base:
            p_all[int(h_i)] = 0.0

    t0_kept = float(np.sum(p_t0.astype(np.float64) * ext_eff))
    t1_kept = float(np.sum(p_t1.astype(np.float64) * ext_eff))
    tot_kept = base_kept_toks + t0_kept + t1_kept
    stats = {
        "n_extra": int(N_ext),
        "n_extra_t0": int(m_t0.sum()),
        "n_extra_t1": int(m_t1.sum()),
        "n_extra_repos": int(len(ext_rmap)),
        "base_kept_B": round(base_kept_toks / 1e9, 4),
        "t0_kept_B": round(t0_kept / 1e9, 4),
        "t1_kept_B": round(t1_kept / 1e9, 4),
        "realized_shares": (
            round(base_kept_toks / max(1.0, tot_kept), 4),
            round(t0_kept / max(1.0, tot_kept), 4),
            round(t1_kept / max(1.0, tot_kept), 4),
        ),
    }
    return p_all, repo_ids_all, stats


def _unwrap_json_tool_response(match: re.Match) -> str:
    body = match.group(1)
    s = body.lstrip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                out = obj.get("output")
                if not isinstance(out, str):
                    out = obj.get("stdout")
                if isinstance(out, str):
                    return f"<tool_response>{out}</tool_response>"
        except Exception:
            pass
    return match.group(0)


def _strip_terminal_submit_turn(txt: str) -> str:
    asst_hdr = ""
    first_asst = -1
    for cand in _ASST_HDR_CANDS:
        p = txt.find(cand)
        if p >= 0 and (first_asst < 0 or p < first_asst):
            first_asst = p
            asst_hdr = cand
    if first_asst < 0:
        return txt
    idx = txt.rfind(_SUBMIT_SENTINEL)
    if idx < first_asst:
        return txt
    asst_start = txt.rfind(asst_hdr, first_asst, idx)
    if asst_start < first_asst:
        return txt
    return txt[:asst_start]


def demote_empty_tool_args_inplace(cats_u8: np.ndarray, ids_no_eos: np.ndarray, ctok) -> int:
    """`ExtraANorm`: demotes short empty `{}` `<tool_args>` spans (`cat 6/7` -> `cat 5` `tc_shell`)."""
    n_tok = len(ids_no_eos)
    if n_tok <= 0:
        return 0
    m = (cats_u8[:n_tok] == 6) | (cats_u8[:n_tok] == 7)
    if not np.any(m):
        return 0
    padded = np.empty(n_tok + 2, dtype=bool)
    padded[0] = False
    padded[1 : n_tok + 1] = m
    padded[n_tok + 1] = False
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    demoted = 0
    for k in range(0, len(edges), 2):
        s = int(edges[k])
        e = int(edges[k + 1])
        if e - s > 4:
            continue
        try:
            span_txt = ctok.decode(ids_no_eos[s:e].tolist()).strip()
        except Exception:
            continue
        if span_txt in ("{}", "{ }", ""):
            cats_u8[s:e] = 5
            demoted += 1
    return demoted


def _normalize_twin_trajectory(
    txt: str,
    rk_canon: str,
    train_sys_body: str,
    alias_map: dict,
    unwrap_json_resp: bool = False,
) -> str:
    """Losslessly normalizes compatible Tier-1 twin trajectories into the primary `<data>/train` convention."""
    if train_sys_body:
        eot0 = txt.find("<|eot_id|>")
        if 0 < eot0 < 12288:
            txt = train_sys_body + txt[eot0 + 10:]
    for src_t, dst_t in alias_map.items():
        if src_t in ("submit", "finish"):
            continue
        for sp in (" ", ""):
            needle = f'{{"name":{sp}"{src_t}",'
            if needle in txt:
                txt = txt.replace(needle, f'{{"name":{sp}"{dst_t}",')
    if unwrap_json_resp and "<tool_response>" in txt:
        txt = _TOOL_RESP_RE.sub(_unwrap_json_tool_response, txt)
    if "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if "<tool_response>\nOBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>\nOBSERVATION:\n", "<tool_response>")
    if rk_canon:
        ws_slug = rk_canon.replace("_", "__", 1) if "_" in rk_canon else rk_canon
        if "/testbed" in txt:
            txt = txt.replace("/testbed", f"/workspace/{ws_slug}__1.0")
        elif "_" in rk_canon and "/workspace/" in txt:
            repo_short = rk_canon.split("_", 1)[1]
            if repo_short and f"/workspace/{repo_short}" in txt and f"/workspace/{ws_slug}" not in txt:
                txt = re.sub(
                    rf"/workspace/{re.escape(repo_short)}(?![A-Za-z0-9_\-])",
                    f"/workspace/{ws_slug}__1.0",
                    txt,
                )
    if _SUBMIT_SENTINEL in txt:
        txt = _strip_terminal_submit_turn(txt)
    for _ef_tag in (
        '<tool_call>\n{"name": "finish", "arguments": {}}\n</tool_call>',
        '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>',
    ):
        if _ef_tag in txt:
            _ef_idx = txt.rfind(_ef_tag)
            if _ef_idx > 0 and (len(txt) - _ef_idx) < 400:
                txt = txt[:_ef_idx].rstrip() + "<|eot_id|>"
    return txt


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def _scan_primary_schema_and_repos(
    primary_gz: str,
    doc_indices_path: str,
    known_res1_hashes: list | set | None = None,
    smoke_small: bool = False,
):
    """Scans primary `<data>/train` sample + headers to extract runtime schema & `resolved == 1` repo hashes."""
    train_sys_body = ""
    res1_hashes = set(int(x) for x in known_res1_hashes) if known_res1_hashes else set()
    prim_tools = set()
    core_tools = set()
    alias_map = {}
    prim_arg_dist = np.full(256, 1.0 / 256.0, dtype=np.float64)
    prim_uses_think = True
    prim_resp_is_json = False

    if not primary_gz or not os.path.isfile(primary_gz):
        return train_sys_body, res1_hashes, prim_tools, core_tools, alias_map, prim_arg_dist, prim_uses_think, prim_resp_is_json

    active_idx_set = None
    if not res1_hashes and doc_indices_path and os.path.isfile(doc_indices_path):
        try:
            di = np.load(doc_indices_path)
            active_idx_set = set(int(x) for x in di.tolist())
        except Exception:
            active_idx_set = None

    try:
        tool_counts = collections.Counter()
        arg_bytes = np.zeros(256, dtype=np.float64)
        n_sample = 0
        think_hits = 0
        n_resp = 0
        n_resp_json = 0
        with gzip.open(primary_gz, "rt", encoding="utf-8") as fg0:
            for line in fg0:
                obj = json.loads(line)
                txt = str(obj.get("text") or "")
                if txt.startswith("<|begin_of_text|>"):
                    txt = txt[17:]
                if not train_sys_body:
                    eot0 = txt.find("<|eot_id|>")
                    if eot0 > 0:
                        train_sys_body = txt[:eot0 + 10]
                if "<think>" in txt and "</think>" in txt:
                    think_hits += 1
                for m in _TC_PROBE_RE.finditer(txt):
                    tool_counts[m.group(1)] += 1
                    ab = m.group(2).encode("utf-8", "ignore")
                    if len(ab) > 0:
                        arg_bytes += np.bincount(np.frombuffer(ab[:4096], dtype=np.uint8), minlength=256)
                for m_r in _TOOL_RESP_RE.finditer(txt):
                    rb = m_r.group(1).lstrip()
                    if rb:
                        n_resp += 1
                        if rb.startswith("{") and '"output"' in rb[:200]:
                            n_resp_json += 1
                n_sample += 1
                if n_sample >= 32:
                    break

        if n_sample > 0:
            prim_uses_think = (think_hits >= max(1, n_sample // 2))
            prim_resp_is_json = (n_resp_json / float(max(1, n_resp)) >= 0.50)
            tot_tc = max(1, sum(tool_counts.values()))
            prim_tools = {k for k, v in tool_counts.items() if v >= 2}
            core_tools = {
                k for k, v in tool_counts.items()
                if v >= max(6, tot_tc // 12) and k not in ("finish", "submit", "think")
            }
            if "execute_bash" in prim_tools and "bash" not in prim_tools:
                alias_map["bash"] = "execute_bash"
            if "finish" in prim_tools and "submit" not in prim_tools:
                alias_map["submit"] = "finish"
            prim_arg_dist = (arg_bytes + 1.0) / (arg_bytes.sum() + 256.0)

        if not res1_hashes:
            gz_bin = shutil.which("pigz") or shutil.which("gzip")
            max_rows = 512 if smoke_small else 0
            if gz_bin:
                proc = subprocess.Popen(
                    [gz_bin, "-dc", primary_gz],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                try:
                    row_idx = 0
                    assert proc.stdout is not None
                    for raw_ln in proc.stdout:
                        raw_ln = raw_ln.rstrip(b"\r\n")
                        if not raw_ln:
                            continue
                        cur_i = row_idx
                        row_idx += 1
                        if max_rows > 0 and cur_i >= max_rows:
                            break
                        if active_idx_set is not None and cur_i not in active_idx_set:
                            continue
                        p_t = raw_ln.find(b'"text"', 0, 512)
                        hdr_b = raw_ln[:p_t] if p_t > 0 else raw_ln[:400]
                        tail_b = raw_ln[-256:] if len(raw_ln) > 400 else b""
                        if (
                            b'"resolved": 1' not in hdr_b
                            and b'"resolved": true' not in hdr_b
                            and b'"resolved": 1' not in tail_b
                            and b'"resolved": true' not in tail_b
                        ):
                            continue
                        if p_t > 2:
                            try:
                                h_obj = json.loads(raw_ln[:p_t - 2] + b"}")
                                rk = h_obj.get("repo_key") or h_obj.get("repo") or ""
                                if rk:
                                    res1_hashes.add(hash_repo_key(rk))
                            except Exception:
                                pass
                finally:
                    proc.kill()
                    proc.wait()
            else:
                import pyarrow as pa
                stream = pa.input_stream(primary_gz, compression="gzip", buffer_size=4 << 20)
                buf = bytearray()
                row_idx = 0
                while True:
                    if max_rows > 0 and row_idx >= max_rows:
                        break
                    chunk = stream.read(2 << 20)
                    if not chunk:
                        break
                    pos = 0
                    while True:
                        nl = chunk.find(b"\n", pos)
                        if nl < 0:
                            buf.extend(chunk[pos:])
                            break
                        if buf:
                            buf.extend(chunk[pos:nl])
                            raw_ln = bytes(buf)
                            buf.clear()
                        else:
                            raw_ln = chunk[pos:nl]
                        pos = nl + 1
                        if not raw_ln:
                            continue
                        cur_i = row_idx
                        row_idx += 1
                        if max_rows > 0 and cur_i >= max_rows:
                            break
                        if active_idx_set is not None and cur_i not in active_idx_set:
                            continue
                        p_t = raw_ln.find(b'"text"', 0, 512)
                        hdr_b = raw_ln[:p_t] if p_t > 0 else raw_ln[:400]
                        tail_b = raw_ln[-256:] if len(raw_ln) > 400 else b""
                        if (
                            b'"resolved": 1' not in hdr_b
                            and b'"resolved": true' not in hdr_b
                            and b'"resolved": 1' not in tail_b
                            and b'"resolved": true' not in tail_b
                        ):
                            continue
                        if p_t > 2:
                            try:
                                h_obj = json.loads(raw_ln[:p_t - 2] + b"}")
                                rk = h_obj.get("repo_key") or h_obj.get("repo") or ""
                                if rk:
                                    res1_hashes.add(hash_repo_key(rk))
                            except Exception:
                                pass
    except Exception:
        pass
    return train_sys_body, res1_hashes, prim_tools, core_tools, alias_map, prim_arg_dist, prim_uses_think, prim_resp_is_json


def _discover_compatible_extra_specs(
    extra_root: str,
    train_sys_body: str,
    res1_hashes: set,
    prim_tools: set,
    core_tools: set,
    alias_map: dict,
    prim_arg_dist: np.ndarray,
    prim_uses_think: bool,
    prim_resp_is_json: bool,
    max_toks_eff: int,
    max_docs_per: int,
    budget_s: float,
    enc_t: int,
    r2_stride_sorted: int,
    min_free_bytes: int,
) -> list:
    """Dynamically discovers & ranks compatible `<data>/train/extra/*` subsets (`0` hardcoded subset names)."""
    tier0_cands = []
    tier1_cands = []
    if not extra_root or not os.path.isdir(extra_root):
        return []

    try:
        entries = sorted(os.scandir(extra_root), key=lambda e: e.name)
    except OSError:
        return []

    for ent in entries:
        if not ent.is_dir():
            continue
        gz_path = _find_subset_gz(ent.path)
        if not gz_path:
            continue
        n_scan = 0
        n_res1 = 0
        n_compat_docs = 0
        n_exact_sys = 0
        n_non_py = 0
        n_novel_repo = 0
        n_resp = 0
        n_resp_json = 0
        raw_tools = collections.Counter()
        mapped_tools = collections.Counter()
        arg_bytes = np.zeros(256, dtype=np.float64)
        try:
            with gzip.open(gz_path, "rt", encoding="utf-8") as fg:
                for line in fg:
                    n_scan += 1
                    obj = json.loads(line)
                    rv = obj.get("resolved")
                    if not (rv is True or rv == 1 or str(rv) == "1"):
                        if n_scan >= 48:
                            break
                        continue
                    n_res1 += 1
                    if str(obj.get("language") or "python").strip().lower() != "python":
                        n_non_py += 1
                    rk = canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
                    if rk and (hash_repo_key(rk) not in res1_hashes):
                        n_novel_repo += 1
                    txt = str(obj.get("text") or "")
                    if txt.startswith("<|begin_of_text|>"):
                        txt = txt[17:]
                    if prim_uses_think and not ("<think>" in txt and "</think>" in txt):
                        if n_scan >= 48:
                            break
                        continue
                    e0 = txt.find("<|eot_id|>")
                    sb = txt[:e0 + 10] if e0 > 0 else ""
                    if train_sys_body and abs(len(sb) - len(train_sys_body)) <= 64 and sb[:120] == train_sys_body[:120]:
                        n_exact_sys += 1
                    found_tc = False
                    for m in _TC_PROBE_RE.finditer(txt):
                        rt = m.group(1)
                        if rt == "think":
                            found_tc = False
                            break
                        raw_tools[rt] += 1
                        mapped_tools[alias_map.get(rt, rt)] += 1
                        found_tc = True
                        ab = m.group(2).encode("utf-8", "ignore")
                        if len(ab) > 0:
                            arg_bytes += np.bincount(np.frombuffer(ab[:4096], dtype=np.uint8), minlength=256)
                    if found_tc:
                        n_compat_docs += 1
                        for m_r in _TOOL_RESP_RE.finditer(txt):
                            rb = m_r.group(1).lstrip()
                            if rb:
                                n_resp += 1
                                if rb.startswith("{") and '"output"' in rb[:200]:
                                    n_resp_json += 1
                    if n_scan >= 48:
                        break
        except Exception:
            continue

        if n_res1 < 3 or n_compat_docs < max(2, n_res1 // 2):
            continue
        q_dist = (arg_bytes + 1.0) / (arg_bytes.sum() + 256.0)
        jsd = _js_divergence(prim_arg_dist, q_dist)
        json_resp_rate = float(n_resp_json) / float(max(1, n_resp))
        unwrap_json_resp = (json_resp_rate >= 0.50) and (not prim_resp_is_json)
        is_bash_twin = False
        if prim_tools:
            used_mapped = {k for k, v in mapped_tools.items() if v >= 2}
            if not used_mapped.issubset(prim_tools | {"finish", "submit"}):
                continue
            if core_tools and not core_tools.issubset(used_mapped):
                tot_mapped = max(1, sum(mapped_tools.values()))
                bash_calls = mapped_tools.get("execute_bash", 0) + mapped_tools.get("bash", 0)
                bash_share = float(bash_calls) / float(tot_mapped)
                if ("execute_bash" in used_mapped or "bash" in used_mapped) and bash_share >= 0.80 and jsd <= 0.14:
                    is_bash_twin = True
                else:
                    continue

        non_py_frac = float(n_non_py) / float(max(1, n_res1))
        novel_frac = float(n_novel_repo) / float(max(1, n_res1))
        is_tier0 = (
            bool(train_sys_body)
            and (n_exact_sys >= max(2, n_compat_docs // 2))
            and (not unwrap_json_resp)
            and (not is_bash_twin)
            and (not prim_tools or all(k in prim_tools for k in raw_tools))
        )
        info = {
            "subset": ent.name,
            "gz_path": gz_path,
            "tier": 0 if is_tier0 else 1,
            "cnorm": not is_tier0,
            "unwrap_json_resp": bool(unwrap_json_resp),
            "is_bash_twin": bool(is_bash_twin),
            "jsd": round(jsd, 6),
            "non_py_frac": round(non_py_frac, 4),
            "novel_frac": round(novel_frac, 4),
            "r2_py_stride": 1 if non_py_frac >= 0.25 else int(r2_stride_sorted),
        }
        if is_tier0:
            tier0_cands.append(info)
        else:
            tier1_cands.append(info)

    chosen = []
    if tier0_cands:
        tier0_cands.sort(key=lambda d: d["jsd"])
        chosen.append(tier0_cands[0])
        rem_t0 = [d for d in tier0_cands[1:] if d["non_py_frac"] >= 0.25]
        if rem_t0:
            rem_t0.sort(key=lambda d: (-d["non_py_frac"], d["jsd"]))
            chosen.append(rem_t0[0])
        elif len(tier0_cands) > 1:
            chosen.append(tier0_cands[1])

    if tier1_cands:
        picked_t1 = []
        ed_t1 = [d for d in tier1_cands if not d.get("is_bash_twin")]
        bash_t1 = [d for d in tier1_cands if d.get("is_bash_twin")]
        pool_t1 = ed_t1 if ed_t1 else tier1_cands
        by_novel = sorted(pool_t1, key=lambda d: (-d["novel_frac"], d["jsd"]))
        picked_t1.append(by_novel[0])
        rem_t1 = [d for d in pool_t1 if d["subset"] != picked_t1[0]["subset"]]
        multiling_t1 = [d for d in rem_t1 if d["non_py_frac"] >= 0.25]
        if multiling_t1:
            multiling_t1.sort(key=lambda d: (-d["non_py_frac"], d["jsd"]))
            picked_t1.append(multiling_t1[0])
            rem_t1 = [d for d in rem_t1 if d["subset"] != multiling_t1[0]["subset"]]
        if rem_t1:
            rem_t1.sort(key=lambda d: d["jsd"])
            picked_t1.append(rem_t1[0])
        if bash_t1 and ed_t1:
            bash_t1.sort(key=lambda d: d["jsd"])
            if bash_t1[0]["subset"] not in {d["subset"] for d in picked_t1}:
                picked_t1.append(bash_t1[0])
        chosen.extend(picked_t1)

    if not chosen:
        return []

    raw_weights = []
    for d in chosen:
        w = 0.27 if d["tier"] == 0 else (0.12 if d.get("is_bash_twin") else 0.16)
        if d["novel_frac"] >= 0.65:
            w += 0.04
        raw_weights.append(w)
    w_sum = max(1e-6, sum(raw_weights))

    specs = []
    for d, w in zip(chosen, raw_weights):
        frac_tok = w / w_sum
        specs.append({
            "subset": d["subset"],
            "tier": int(d["tier"]),
            "cnorm": bool(d["cnorm"]),
            "unwrap_json_resp": bool(d.get("unwrap_json_resp", False)),
            "is_bash_twin": bool(d.get("is_bash_twin", False)),
            "r2_py_stride": int(d["r2_py_stride"]),
            "gz_path": d["gz_path"],
            "jsd": d["jsd"],
            "non_py_frac": d["non_py_frac"],
            "novel_frac": d["novel_frac"],
            "max_toks": max(500_000, int(round(max_toks_eff * frac_tok))),
            "max_docs": int(max_docs_per),
            "budget_s": float(budget_s),
            "enc_threads": int(enc_t),
            "min_free_bytes": int(min_free_bytes),
        })
    return specs


def _stream_subset_worker(spec: dict) -> dict:
    """Streams, byte-header filters (`R0/R1`/non-Py priority), normalizes, encodes, and tags one discovered subset."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pyarrow as pa

    code_dir, tok_json_path, out_dir, train_sys_body, res1_hashes, holdout_hashes, alias_map, M, ToolArgsTokenTagger, _find_first_asst_pos = _STREAM_WORKER_CTX

    sub_name = str(spec["subset"])
    tier = int(spec["tier"])
    is_cnorm = bool(spec.get("cnorm", False))
    unwrap_json_resp = bool(spec.get("unwrap_json_resp", False))
    r2_py_stride = max(1, int(spec.get("r2_py_stride", 2)))
    gz_path = str(spec["gz_path"])
    max_toks = int(spec["max_toks"])
    max_docs = int(spec["max_docs"])
    budget_s = float(spec["budget_s"])
    enc_threads = max(1, int(spec["enc_threads"]))
    min_free_bytes = int(spec.get("min_free_bytes", 5 << 30))

    t0 = time.perf_counter()
    ctok = M.MacroTikTok.load(tok_json_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id = getattr(tagger, "eot_id", None)

    safe_tag = re.sub(r"[^A-Za-z0-9_.\-]", "_", sub_name)
    u16_path = os.path.join(out_dir, f"part_{safe_tag}.u16")
    u8_path = os.path.join(out_dir, f"part_{safe_tag}.u8")
    meta_path = os.path.join(out_dir, f"part_{safe_tag}.npz")

    lens_list, ph_list, sh_list, rh_list = [], [], [], []
    written_toks = 0
    kept_docs = 0
    scanned_docs = 0
    kept_non_py = 0
    kept_comp = 0
    r2_py_seen = 0

    batch_texts, batch_rhashes = [], []
    BATCH_SZ = 32

    def _flush_batch(f_u16, f_u8):
        nonlocal written_toks, kept_docs
        if not batch_texts:
            return True
        try:
            if shutil.disk_usage(out_dir).free < min_free_bytes:
                batch_texts.clear()
                batch_rhashes.clear()
                return False
        except OSError:
            pass
        enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        u16_parts, u8_parts = [], []
        for ids, rh in zip(enc_list, batch_rhashes):
            n_i = len(ids) + 2
            if n_i < 64:
                continue
            arr = np.empty(n_i, dtype=np.uint16)
            arr[0] = bos_id
            if ids:
                arr[1:1 + len(ids)] = ids
            arr[-1] = eos_id

            ids_no_eos = arr[:-1].astype(np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            demote_empty_tool_args_inplace(c_arr, ids_no_eos, ctok)

            head = arr[:min(n_i, 4096)]
            end_u = _find_first_asst_pos(head, tagger)
            if end_u <= 0:
                if eot_id is not None:
                    eots = np.flatnonzero(head == eot_id)
                    end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
                else:
                    end_u = min(len(head), 512)
            ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
            sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
            sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")

            u16_parts.append(arr)
            u8_parts.append(c_arr)
            lens_list.append(n_i)
            ph_list.append(np.uint64(ph))
            sh_list.append(np.uint64(sh))
            rh_list.append(np.int64(rh))
            written_toks += n_i
            kept_docs += 1
            if written_toks >= max_toks or (max_docs > 0 and kept_docs >= max_docs):
                break

        if u16_parts:
            f_u16.write(np.concatenate(u16_parts).tobytes())
            f_u8.write(np.concatenate(u8_parts).tobytes())
        batch_texts.clear()
        batch_rhashes.clear()
        return (written_toks < max_toks) and (max_docs <= 0 or kept_docs < max_docs)

    with open(u16_path, "wb") as f_u16, open(u8_path, "wb") as f_u8:
        stream = pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20)
        buf = bytearray()
        stop_now = False
        while not stop_now:
            if time.perf_counter() - t0 >= budget_s:
                break
            chunk = stream.read(2 << 20)
            if not chunk:
                break
            pos = 0
            while True:
                nl = chunk.find(b"\n", pos)
                if nl < 0:
                    buf.extend(chunk[pos:])
                    break
                if buf:
                    buf.extend(chunk[pos:nl])
                    raw_line = bytes(buf)
                    buf.clear()
                else:
                    raw_line = chunk[pos:nl]
                pos = nl + 1
                if not raw_line:
                    continue
                scanned_docs += 1

                p_txt = raw_line.find(b'"text"', 0, 220)
                hdr_slice = raw_line[:p_txt] if p_txt > 0 else raw_line[:180]
                tail_slice = raw_line[-256:] if len(raw_line) > 180 else b""
                if (
                    b'"resolved": 1' not in hdr_slice
                    and b'"resolved": true' not in hdr_slice
                    and b'"resolved": 1' not in tail_slice
                    and b'"resolved": true' not in tail_slice
                ):
                    continue

                rk_canon = ""
                lang = "python"
                rh = 0
                is_comp = True
                if p_txt > 2:
                    try:
                        h_obj = json.loads(raw_line[:p_txt - 2] + b"}")
                        rk_canon = canon_repo_key(h_obj.get("repo_key") or h_obj.get("repo") or "")
                        lang = str(h_obj.get("language") or "python").strip().lower()
                    except Exception:
                        rk_canon = ""
                if rk_canon:
                    rh = hash_repo_key(rk_canon)
                    if rh in holdout_hashes:
                        continue
                    is_comp = (rh not in res1_hashes)
                else:
                    rh = hash_repo_key(f"__ext_{sub_name}_{scanned_docs}__")

                is_non_py = (lang != "python")
                if not is_comp and not is_non_py and r2_py_stride > 1:
                    r2_py_seen += 1
                    if (r2_py_seen % r2_py_stride) != 1:
                        continue

                if b"<think>" not in raw_line or b"<tool_call>" not in raw_line:
                    continue
                if b'"name": "think"' in raw_line:
                    continue
                try:
                    obj = json.loads(raw_line)
                except Exception:
                    continue
                rv = obj.get("resolved")
                if rv is not True and rv != 1 and str(rv) != "1":
                    continue
                txt = obj.get("text")
                if not txt or "<think>" not in txt:
                    continue
                if txt.startswith("<|begin_of_text|>"):
                    txt = txt[17:]
                if txt.endswith("<|end_of_text|>"):
                    txt = txt[:-15]
                if is_cnorm:
                    txt = _normalize_twin_trajectory(
                        txt, rk_canon, train_sys_body, alias_map, unwrap_json_resp=unwrap_json_resp
                    )

                if is_non_py:
                    kept_non_py += 1
                if is_comp:
                    kept_comp += 1
                batch_texts.append(txt)
                batch_rhashes.append(rh)
                if len(batch_texts) >= BATCH_SZ:
                    if not _flush_batch(f_u16, f_u8):
                        stop_now = True
                        break
                    if time.perf_counter() - t0 >= budget_s:
                        stop_now = True
                        break
        if not stop_now and batch_texts and (time.perf_counter() - t0 < budget_s + 2.0):
            _flush_batch(f_u16, f_u8)

    np.savez(
        meta_path,
        lens=np.asarray(lens_list, dtype=np.int64),
        prompt_hashes=np.asarray(ph_list, dtype=np.uint64),
        sess_hashes=np.asarray(sh_list, dtype=np.uint64),
        repo_hashes=np.asarray(rh_list, dtype=np.int64),
        tier=np.full(len(lens_list), tier, dtype=np.int8),
    )
    return {
        "subset": sub_name,
        "tier": tier,
        "cnorm": is_cnorm,
        "jsd": spec.get("jsd", 0.0),
        "scanned": scanned_docs,
        "kept": kept_docs,
        "non_py": kept_non_py,
        "comp_r01": kept_comp,
        "toks": written_toks,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "u16_path": u16_path,
        "u8_path": u8_path,
        "meta_path": meta_path,
    }


def _run_builder_main(cfg_path: str):
    global _STREAM_WORKER_CTX
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    t0 = time.perf_counter()
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    code_dir = str(cfg["code_dir"])
    tok_json_path = str(cfg["tok_json_path"])
    out_dir = str(cfg["out_dir"])
    done_json = str(cfg["done_json"])
    extra_root = str(cfg["extra_root"])
    primary_gz = str(cfg.get("primary_gz") or "")
    doc_indices_path = str(cfg.get("doc_indices_path") or "")
    holdout_hashes = set(int(x) for x in cfg.get("holdout_hashes", []))
    known_res1_hashes = cfg.get("known_res1_hashes") or []
    smoke_small = bool(cfg.get("smoke_small", False))

    (
        train_sys_body,
        res1_hashes,
        prim_tools,
        core_tools,
        alias_map,
        prim_arg_dist,
        prim_uses_think,
        prim_resp_is_json,
    ) = _scan_primary_schema_and_repos(
        primary_gz, doc_indices_path, known_res1_hashes=known_res1_hashes, smoke_small=smoke_small
    )

    specs = _discover_compatible_extra_specs(
        extra_root=extra_root,
        train_sys_body=train_sys_body,
        res1_hashes=res1_hashes,
        prim_tools=prim_tools,
        core_tools=core_tools,
        alias_map=alias_map,
        prim_arg_dist=prim_arg_dist,
        prim_uses_think=prim_uses_think,
        prim_resp_is_json=prim_resp_is_json,
        max_toks_eff=int(cfg["max_toks_eff"]),
        max_docs_per=int(cfg["max_docs_per"]),
        budget_s=float(cfg["budget_s"]),
        enc_t=int(cfg["enc_t"]),
        r2_stride_sorted=int(cfg["r2_stride_sorted"]),
        min_free_bytes=int(cfg["min_free_bytes"]),
    )

    if not specs:
        part_infos = []
    else:
        if code_dir not in sys.path:
            sys.path.insert(0, code_dir)
        import model as M
        from train import ToolArgsTokenTagger, _find_first_asst_pos

        _STREAM_WORKER_CTX = (
            code_dir,
            tok_json_path,
            out_dir,
            train_sys_body,
            res1_hashes,
            holdout_hashes,
            alias_map,
            M,
            ToolArgsTokenTagger,
            _find_first_asst_pos,
        )
        n_workers = min(len(specs), max(1, int(cfg.get("n_workers", len(specs)))))
        if n_workers <= 1:
            part_infos = [_stream_subset_worker(sp) for sp in specs]
        else:
            mp_ctx = multiprocessing.get_context("fork")
            pool = mp_ctx.Pool(processes=n_workers)
            try:
                part_infos = pool.map(_stream_subset_worker, specs)
            finally:
                pool.close()
                pool.join()

    merged_u16 = os.path.join(out_dir, "extra_toks.u16")
    merged_u8 = os.path.join(out_dir, "extra_cats.u8")
    merged_meta = os.path.join(out_dir, "extra_meta.npz")

    lens_all, ph_all, sh_all, rh_all, tier_all = [], [], [], [], []
    total_toks = 0
    with open(merged_u16, "wb") as fo16, open(merged_u8, "wb") as fo8:
        for pi in part_infos:
            if int(pi["kept"]) <= 0 or int(pi["toks"]) <= 0:
                for k_rm in ("u16_path", "u8_path", "meta_path"):
                    if os.path.exists(pi[k_rm]):
                        os.unlink(pi[k_rm])
                continue
            with open(pi["u16_path"], "rb") as fi16:
                shutil.copyfileobj(fi16, fo16, length=16 << 20)
            with open(pi["u8_path"], "rb") as fi8:
                shutil.copyfileobj(fi8, fo8, length=16 << 20)
            m = np.load(pi["meta_path"])
            lens_all.append(m["lens"])
            ph_all.append(m["prompt_hashes"])
            sh_all.append(m["sess_hashes"])
            rh_all.append(m["repo_hashes"])
            tier_all.append(m["tier"])
            total_toks += int(pi["toks"])
            for k_rm in ("u16_path", "u8_path", "meta_path"):
                try:
                    os.unlink(pi[k_rm])
                except OSError:
                    pass

    if lens_all:
        lens_cat = np.concatenate(lens_all)
        ends = np.cumsum(lens_cat, dtype=np.int64)
        starts = np.empty_like(ends)
        starts[0] = 0
        starts[1:] = ends[:-1]
        rel_offs = np.stack([starts, ends], axis=1)
        ph_cat = np.concatenate(ph_all)
        sh_cat = np.concatenate(sh_all)
        rh_cat = np.concatenate(rh_all)
        tier_cat = np.concatenate(tier_all)
    else:
        rel_offs = np.zeros((0, 2), dtype=np.int64)
        ph_cat = np.zeros(0, dtype=np.uint64)
        sh_cat = np.zeros(0, dtype=np.uint64)
        rh_cat = np.zeros(0, dtype=np.int64)
        tier_cat = np.zeros(0, dtype=np.int8)

    np.savez(
        merged_meta,
        rel_offs=rel_offs,
        prompt_hashes=ph_cat,
        sess_hashes=sh_cat,
        repo_hashes=rh_cat,
        tiers=tier_cat,
    )
    summary = {
        "ok": True,
        "out_dir": out_dir,
        "u16_path": merged_u16,
        "u8_path": merged_u8,
        "meta_path": merged_meta,
        "total_docs": int(len(rel_offs)),
        "total_toks": int(total_toks),
        "n_primary_res1_repos": int(len(res1_hashes)),
        "discovered_subsets": [sp["subset"] for sp in specs],
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parts": [{k: v for k, v in p.items() if k not in ("u16_path", "u8_path", "meta_path")} for p in part_infos],
    }
    tmp_done = done_json + ".tmp"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json)


class AsyncExtraCuratedBuilder:
    """Rank-0 background subprocess builder for `<data>/train/extra/` (`0.0s` GPU wait, zero CUDA/NCCL fork)."""

    def __init__(
        self,
        data_dir: str,
        tok_json_path: str,
        prefer_tmp_dir: str,
        fallback_dir: str,
        target_train_wall: float,
        max_toks: int,
        smoke_small: bool = False,
        holdout_repo_hashes: list | None = None,
        known_res1_hashes: list | None = None,
    ):
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self.extra_dir = None
        self.done_json = None

        extra_root = resolve_extra_root(data_dir)
        if not extra_root:
            self.error = "no_extra_dir"
            return

        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        if smoke_small:
            budget_s = 8.0
            max_toks_eff = min(int(max_toks), 4_000_000)
            max_docs_per = 8
            n_workers = min(6, max(2, n_cpu // 4))
            enc_t = 1
            min_free_gb = 2.0
            r2_stride_sorted = 1
        else:
            wall_ref = float(target_train_wall) if float(target_train_wall) > 60.0 else 900.0
            budget_s = min(280.0, max(25.0, 0.125 * wall_ref))
            max_toks_eff = max(64_000_000, int(max_toks))
            max_docs_per = 0
            n_workers = min(6, max(1, n_cpu // 4))
            enc_t = max(1, min(3, n_cpu // 20))
            min_free_gb = max(8.0, (max_toks_eff * 3.2) / float(1 << 30) + 4.0)
            r2_stride_sorted = 3 if wall_ref <= 1200.0 else 2

        self.timeout_s = budget_s + (45.0 if smoke_small else 95.0)
        self.extra_dir = _pick_extra_dir(
            os.path.dirname(prefer_tmp_dir) if prefer_tmp_dir else "/dev/shm",
            fallback_dir,
            min_free_gb,
        )
        self.done_json = os.path.join(self.extra_dir, "done.json")
        cfg_path = os.path.join(self.extra_dir, "builder_cfg.json")

        code_dir = os.path.dirname(os.path.abspath(__file__))
        doc_indices_p = os.path.join(prefer_tmp_dir, "doc_indices.npy") if prefer_tmp_dir else ""
        with open(cfg_path, "w", encoding="utf-8") as fc:
            json.dump({
                "code_dir": code_dir,
                "tok_json_path": os.path.abspath(tok_json_path),
                "out_dir": self.extra_dir,
                "done_json": self.done_json,
                "extra_root": extra_root,
                "primary_gz": _resolve_primary_sessions_gz(data_dir),
                "doc_indices_path": doc_indices_p if os.path.isfile(doc_indices_p) else "",
                "holdout_hashes": [int(x) for x in (holdout_repo_hashes or [])],
                "known_res1_hashes": [int(x) for x in (known_res1_hashes or [])],
                "smoke_small": bool(smoke_small),
                "n_workers": int(n_workers),
                "max_toks_eff": int(max_toks_eff),
                "max_docs_per": int(max_docs_per),
                "budget_s": float(budget_s),
                "enc_t": int(enc_t),
                "r2_stride_sorted": int(r2_stride_sorted),
                "min_free_bytes": int((5 << 30) if not smoke_small else (512 << 20)),
            }, fc)

        self._proc = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__), cfg_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if self.result is not None or (self._proc is None and self.error is not None):
            return self.result, self.elapsed_s, self.error
        if self._proc is None:
            return None, 0.0, "not_started"
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill and (time.perf_counter() - t0_safe(self._t0)) < self.timeout_s:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            self.elapsed_s = time.perf_counter() - self._t0
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:200]}"
                return None, self.elapsed_s, self.error
            if not self.done_json or not os.path.isfile(self.done_json):
                self.error = "missing_done_json"
                return None, self.elapsed_s, self.error
            with open(self.done_json, "r", encoding="utf-8") as fd:
                self.result = json.load(fd)
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = f"join_exc:{type(exc).__name__}:{exc}"
            return None, time.perf_counter() - self._t0, self.error

    def close(self, rank: int = 0):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        if rank == 0 and self.extra_dir and os.path.isdir(self.extra_dir):
            try:
                shutil.rmtree(self.extra_dir, ignore_errors=True)
            except Exception:
                pass
            self.extra_dir = None


def t0_safe(t0: float) -> float:
    return float(t0)


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _run_builder_main(sys.argv[1])
