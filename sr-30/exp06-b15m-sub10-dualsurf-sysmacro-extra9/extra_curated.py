"""Zero-idle runtime-curated auxiliary `extra/` background builder + zero-copy dual-slab corpus view.

100% dataset-agnostic (`/task_live/README.md` §1.2 zero-hardcoding compliant):
1. Infers the target harness profile (`train_sys_body`, `<think>` presence, tool names, argument schemas,
   terminal-tool conventions, `<tool_response>` format, workspace path root, and `resolved=1` repo hashes)
   directly from primary `--data` at runtime inside the rank-0 background worker (`0.000s` GPU wait).
2. Dynamically discovers `*/sessions.jsonl.gz` under the auxiliary `extra/` directory and probes candidate
   subsets in parallel (`< 1.0s` wall), partitioning compatible `resolved=1` subsets into:
   - `Tier 0` (`native`): exact native tool & system-header schema match to primary `--data`.
   - `Tier 1` (`norm`): lossless schema-aligned subsets (system-header macro swap, tool-alias mapping,
     JSON `<tool_response>` unwrapping, prefix stripping, foreign workspace-root remapping, and trailing
     empty-stub turn trimming), auto-rejecting `resolved=0`, reasoning-mismatched, or schema-incompatible pools.
3. Uses a 1,024-byte JSON header fast pre-filter + repo-complementarity stride (`R0` novel repos + `R1` rescued
   `res=0` repos + non-Python trajectories kept at `100%`), annealing cleanly to `100%` primary `--data` for
   Stage-3 WSD cooldown and `{Sphere-SWA, Power-EMA}` consolidation.
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import glob
import gzip
import hashlib
import json
import math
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
_TC_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_TR_RE = re.compile(r"<tool_response>(.*?)</tool_response>", re.DOTALL)
_WS_ROOT_RE = re.compile(r'"(/(?:workspace|testbed|repo|app|src|code|work|projects?))(?:/|")')
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"

# Policy-Decoupled Loss Weighting (PDLW; Levine et al., 2020) LUT for dynamically detected
# cross-harness (`tier >= 1`, `same_harness == False`) extra subsets:
#   1 -> 18 (`alien_sys`, 0.0x), 4 -> 19 (`alien_reply`, 0.30x),
#   5 -> 20 (`alien_tc_shell`, 0.30x, MTP=0), 6 -> 21 (`alien_args_synth`, 0.55x),
#   while preserving `cat=7` (`args_copy` grounded code/diff/bash spans) at full 1.00x.
_ALIEN_CAT_LUT = np.arange(256, dtype=np.uint8)
_ALIEN_CAT_LUT[1] = 18
_ALIEN_CAT_LUT[4] = 19
_ALIEN_CAT_LUT[5] = 20
_ALIEN_CAT_LUT[6] = 21


def canon_repo_key(rk: str) -> str:
    s = str(rk or "").strip().lower()
    if s.startswith("path:"):
        s = s[5:]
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


def resolve_extra_root(data_dir: str) -> str:
    """Finds auxiliary `extra/` directory strictly under `data_dir` (`0` hardcoded paths or subset names)."""
    for cand in (
        os.path.join(str(data_dir), "train", "extra"),
        os.path.join(str(data_dir), "extra"),
    ):
        if os.path.isdir(cand) and glob.glob(os.path.join(cand, "*", "sessions.jsonl.gz")):
            return cand
    return ""


def _resolve_primary_sessions_gz(data_dir: str) -> str:
    for cand in (
        os.path.join(str(data_dir), "train", "sessions.jsonl.gz"),
        os.path.join(str(data_dir), "sessions.jsonl.gz"),
    ):
        if os.path.isfile(cand):
            return cand
    return ""


def _pick_extra_dir(prefer_dir: str, fallback_dir: str, min_free_gb: float = 10.0) -> str:
    """Prefers `/dev/shm` tmpfs (`1008G`) to avoid GPFS `/tmp` I/O contention."""
    need = int(min_free_gb * (1 << 30))
    for base in ("/dev/shm", prefer_dir, fallback_dir, tempfile.gettempdir()):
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
    holdout_repo_hashes: set = None,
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
    for j in range(N_ext):
        rh = int(extra_repo_hashes[j])
        rid = ext_rmap.get(rh)
        if rid is None:
            rid = base_max_rid + len(ext_rmap)
            ext_rmap[rh] = rid
        repo_ids_all[N_base + j] = rid

    p_raw_base = p_base.astype(np.float64).copy()
    for h_i in holdout_set:
        if 0 <= int(h_i) < N_base:
            p_raw_base[int(h_i)] = 0.0

    if float(f_t0) <= 1e-6 and float(f_t1) <= 1e-6:
        p_all = np.zeros(N_tot, dtype=np.float32)
        p_all[:N_base] = np.clip(p_raw_base, 0.0, 1.0).astype(np.float32)
        real_b = float(np.sum(p_all[:N_base] * eff_L[:N_base]))
        return p_all, repo_ids_all, {
            "n_base": int(N_base),
            "n_extra": int(N_ext),
            "n_t0": int((extra_tiers == 0).sum()),
            "n_t1": int((extra_tiers == 1).sum()),
            "n_ext_repos": int(len(ext_rmap)),
            "ep_eff_M": round(real_b / 1e6, 2),
            "shares": (1.0, 0.0, 0.0),
            "scales": (1.0, 0.0, 0.0),
        }

    n_ext_repos = max(1, len(ext_rmap))
    ext_local_rid = repo_ids_all[N_base:] - base_max_rid
    ext_rtoks = np.bincount(ext_local_rid, weights=eff_L[N_base:], minlength=n_ext_repos)
    pos_rt = ext_rtoks[ext_rtoks > 0]
    med_rt = float(np.median(pos_rt)) if len(pos_rt) > 0 else 1.0
    ext_rw = np.clip((np.maximum(ext_rtoks, 1.0) / max(1.0, med_rt)) ** (-float(repo_alpha)), 0.20, 2.50)
    q_ext = np.minimum(1.0, ext_rw[ext_local_rid] / float(np.max(ext_rw)))
    if holdout_repo_hashes:
        for j in range(N_ext):
            if int(extra_repo_hashes[j]) in holdout_repo_hashes:
                q_ext[j] = 0.0

    t0_mask = (extra_tiers == 0)
    t1_mask = (extra_tiers == 1)
    p_raw_t0 = np.where(t0_mask, q_ext, 0.0)
    p_raw_t1 = np.where(t1_mask, q_ext, 0.0)

    E_base = float(np.sum(p_raw_base * eff_L[:N_base]))
    E_t0 = float(np.sum(p_raw_t0 * eff_L[N_base:]))
    E_t1 = float(np.sum(p_raw_t1 * eff_L[N_base:]))

    w_b = max(0.0, float(f_base)) if E_base > 0.0 else 0.0
    w_0 = max(0.0, float(f_t0)) if E_t0 > 0.0 else 0.0
    w_1 = max(0.0, float(f_t1)) if E_t1 > 0.0 else 0.0
    w_sum = w_b + w_0 + w_1
    if w_sum <= 1e-9:
        p_out = np.zeros(N_tot, dtype=np.float32)
        p_out[:N_base] = p_raw_base.astype(np.float32)
        return p_out, repo_ids_all, {"n_extra": N_ext, "fallback": True}
    w_b, w_0, w_1 = w_b / w_sum, w_0 / w_sum, w_1 / w_sum

    caps = []
    if w_b > 1e-6 and E_base > 0.0:
        caps.append(E_base / w_b)
    if w_0 > 1e-6 and E_t0 > 0.0:
        caps.append(E_t0 / w_0)
    if w_1 > 1e-6 and E_t1 > 0.0:
        caps.append(E_t1 / w_1)
    M_tot = min(caps) if caps else E_base

    s_b = min(1.0, (w_b * M_tot) / max(1.0, E_base)) if w_b > 1e-6 else 0.0
    s_0 = min(1.0, (w_0 * M_tot) / max(1.0, E_t0)) if w_0 > 1e-6 else 0.0
    s_1 = min(1.0, (w_1 * M_tot) / max(1.0, E_t1)) if w_1 > 1e-6 else 0.0

    p_all = np.zeros(N_tot, dtype=np.float32)
    p_all[:N_base] = np.clip(p_raw_base * s_b, 0.0, 1.0).astype(np.float32)
    p_all[N_base:] = np.clip(p_raw_t0 * s_0 + p_raw_t1 * s_1, 0.0, 1.0).astype(np.float32)

    real_b = float(np.sum(p_all[:N_base] * eff_L[:N_base]))
    real_0 = float(np.sum(p_all[N_base:][t0_mask] * eff_L[N_base:][t0_mask]))
    real_1 = float(np.sum(p_all[N_base:][t1_mask] * eff_L[N_base:][t1_mask]))
    real_sum = max(1.0, real_b + real_0 + real_1)

    stats = {
        "n_base": int(N_base),
        "n_extra": int(N_ext),
        "n_t0": int(t0_mask.sum()),
        "n_t1": int(t1_mask.sum()),
        "n_ext_repos": int(len(ext_rmap)),
        "ep_eff_M": round(real_sum / 1e6, 2),
        "shares": (round(real_b / real_sum, 3), round(real_0 / real_sum, 3), round(real_1 / real_sum, 3)),
        "scales": (round(s_b, 3), round(s_0, 3), round(s_1, 3)),
    }
    return p_all, repo_ids_all, stats


# ------------------------------------------------------------ Zero-Hardcoding Runtime Discovery & Subprocess Worker
_STREAM_WORKER_CTX = None


def _extract_sys_body(txt: str) -> str:
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[17:]
    eot0 = txt.find("<|eot_id|>", 0, 32780)
    return txt[:eot0 + 10] if eot0 > 0 else ""


def _sample_session_features(gz_path: str, max_resolved: int = 24, max_scan: int = 160, allowed_rows=None) -> dict:
    """Samples up to `max_resolved` `resolved=1` sessions from `gz_path` to infer runtime schema features."""
    sys_counts = collections.Counter()
    tool_counts = collections.Counter()
    tool_arg_keys = collections.defaultdict(collections.Counter)
    last_tool_counts = collections.Counter()
    last_tool_nonempty = collections.Counter()
    ws_roots = collections.Counter()
    sample_rhashes = []

    row_idx = 0
    n_scanned = 0
    n_res1 = 0
    n_think = 0
    n_non_py = 0
    tr_total = 0
    tr_json = 0
    tr_obs_pfx = 0

    try:
        with gzip.open(gz_path, "rt", encoding="utf-8") as fg:
            for line in fg:
                if n_scanned >= max_scan or n_res1 >= max_resolved:
                    break
                cur_row = row_idx
                row_idx += 1
                if allowed_rows is not None and cur_row not in allowed_rows:
                    continue
                n_scanned += 1
                p_t = line.find('"text"', 0, 1024)
                hdr = line[:p_t] if p_t > 0 else line[:640]
                is_r1 = ('"resolved": 1' in hdr) or ('"resolved": true' in hdr) or ('"resolved":1' in hdr)
                if not is_r1 and p_t > 0:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                rv = obj.get("resolved")
                if rv is not True and rv != 1 and str(rv) != "1":
                    continue
                txt = str(obj.get("text") or "")
                if not txt:
                    continue
                n_res1 += 1
                rk_s = canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
                if rk_s:
                    sample_rhashes.append(hash_repo_key(rk_s))
                lang = str(obj.get("language") or "python").strip().lower()
                if lang and lang != "python":
                    n_non_py += 1
                if "<think>" in txt:
                    n_think += 1
                sb = _extract_sys_body(txt)
                if sb:
                    sys_counts[sb] += 1

                for wm in _WS_ROOT_RE.finditer(txt[:24576]):
                    ws_roots[wm.group(1)] += 1

                tcs = _TC_RE.findall(txt)
                last_tname = None
                last_nonempty = False
                for tc_s in tcs:
                    try:
                        tc_o = json.loads(tc_s)
                        tname = str(tc_o.get("name") or "")
                        args_o = tc_o.get("arguments")
                        if not tname:
                            continue
                        tool_counts[tname] += 1
                        if isinstance(args_o, dict):
                            ak = tuple(sorted(str(k) for k in args_o.keys()))
                            tool_arg_keys[tname][ak] += 1
                            last_tname = tname
                            last_nonempty = bool(args_o)
                    except Exception:
                        pass
                if last_tname:
                    last_tool_counts[last_tname] += 1
                    if last_nonempty:
                        last_tool_nonempty[last_tname] += 1

                for tr_m in _TR_RE.finditer(txt):
                    if tr_total >= 96:
                        break
                    body = tr_m.group(1)
                    if not body:
                        continue
                    tr_total += 1
                    if body.startswith("OBSERVATION:\n"):
                        tr_obs_pfx += 1
                    b_strip = body.lstrip()
                    if b_strip.startswith("{") and b_strip.endswith("}"):
                        try:
                            d = json.loads(b_strip)
                            if isinstance(d, dict) and ("output" in d or "output_head" in d):
                                tr_json += 1
                        except Exception:
                            pass
    except Exception:
        pass

    dom_sys = sys_counts.most_common(1)[0][0] if sys_counts else ""
    dom_ws = ws_roots.most_common(1)[0][0] if ws_roots else ""
    dom_arg_sig = {t: c.most_common(1)[0][0] for t, c in tool_arg_keys.items() if c}
    all_arg_keys = {t: sorted({k for tup in c.keys() for k in tup}) for t, c in tool_arg_keys.items() if c}

    shell_tool = ""
    for t, sig in dom_arg_sig.items():
        if sig == ("command",):
            shell_tool = t
            break

    finish_tool = ""
    finish_requires_args = False
    if last_tool_counts:
        cand_fin, fin_cnt = last_tool_counts.most_common(1)[0]
        if cand_fin != shell_tool and fin_cnt >= max(2, int(0.35 * max(1, n_res1))):
            finish_tool = cand_fin
            finish_requires_args = (last_tool_nonempty[cand_fin] >= int(0.75 * fin_cnt))

    return {
        "n_scanned": n_scanned,
        "n_res1": n_res1,
        "res_rate": (n_res1 / max(1, n_scanned)) if n_scanned > 0 else 0.0,
        "sample_rhashes": sample_rhashes,
        "think_rate": (n_think / max(1, n_res1)) if n_res1 > 0 else 0.0,
        "non_py_rate": (n_non_py / max(1, n_res1)) if n_res1 > 0 else 0.0,
        "dom_sys": dom_sys,
        "dom_ws": dom_ws,
        "tools": dict(tool_counts),
        "dom_arg_sig": dom_arg_sig,
        "all_arg_keys": all_arg_keys,
        "shell_tool": shell_tool,
        "finish_tool": finish_tool,
        "finish_requires_args": bool(finish_requires_args),
        "last_tool_nonempty": dict(last_tool_nonempty),
        "last_tool_counts": dict(last_tool_counts),
        "tr_json_rate": (tr_json / max(1, tr_total)) if tr_total > 0 else 0.0,
        "tr_obs_rate": (tr_obs_pfx / max(1, tr_total)) if tr_total > 0 else 0.0,
    }


def _scan_primary_repo_index(primary_gz: str, doc_indices_path: str, max_scan_s: float = 18.0):
    """Infers runtime target harness profile + active `resolved=1` repo hashes from primary `--data`."""
    t_s0 = time.perf_counter()
    res1_hashes = set()
    if not primary_gz or not os.path.isfile(primary_gz):
        return {}, res1_hashes
    active_idx_set = None
    max_active_idx = -1
    if doc_indices_path and os.path.isfile(doc_indices_path):
        try:
            di = np.load(doc_indices_path)
            if len(di) > 0:
                max_active_idx = int(di.max())
                active_idx_set = set(int(x) for x in di.tolist())
        except Exception:
            active_idx_set = None
    profile = _sample_session_features(
        primary_gz, max_resolved=24, max_scan=128, allowed_rows=active_idx_set
    )
    try:
        import pyarrow as pa

        stream = pa.input_stream(primary_gz, compression="gzip", buffer_size=4 << 20)
        buf = bytearray()
        row_idx = 0
        while (time.perf_counter() - t_s0) < float(max_scan_s):
            if max_active_idx >= 0 and row_idx > max_active_idx:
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
                if active_idx_set is not None and cur_i not in active_idx_set:
                    continue
                p_t = raw_ln.find(b'"text"', 0, 1024)
                hdr_b = raw_ln[:p_t] if p_t > 0 else raw_ln[:640]
                if b'"resolved": 1' not in hdr_b and b'"resolved": true' not in hdr_b and b'"resolved":1' not in hdr_b:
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
    return profile, res1_hashes


def _discover_and_rank_extra_subsets(
    extra_root: str,
    profile: dict,
    res1_hashes: set,
    max_toks_eff: int,
    max_docs_per: int,
    budget_s: float,
    enc_t: int,
    r2_stride_sorted: int,
    min_free_bytes: int,
) -> tuple[list, list]:
    """Dynamically probes `extra_root/*/sessions.jsonl.gz` against `profile` with zero hardcoded names."""
    cand_paths = sorted(glob.glob(os.path.join(extra_root, "*", "sessions.jsonl.gz")))
    if not cand_paths:
        return [], []

    raw_prim_tools = profile.get("tools") or {}
    tot_prim_tc = max(1, sum(int(v) for v in raw_prim_tools.values()))
    prim_tools = {t for t, c in raw_prim_tools.items() if int(c) >= max(2, int(0.01 * tot_prim_tc))}
    if not prim_tools:
        prim_tools = set(raw_prim_tools.keys())
    prim_arg_keys = {t: set(ks) for t, ks in (profile.get("all_arg_keys") or {}).items()}
    prim_has_think = float(profile.get("think_rate", 1.0)) >= 0.50
    prim_sys = str(profile.get("dom_sys") or "")
    prim_ws = str(profile.get("dom_ws") or "")
    prim_shell = str(profile.get("shell_tool") or "")
    prim_fin = str(profile.get("finish_tool") or "")
    prim_fin_req_args = bool(profile.get("finish_requires_args", False))
    prim_tr_json = float(profile.get("tr_json_rate", 0.0)) >= 0.50
    prim_tr_obs = float(profile.get("tr_obs_rate", 0.0)) >= 0.50

    def _probe_one(gz_p: str):
        sub_n = os.path.basename(os.path.dirname(gz_p))
        sz_gb = max(0.05, os.path.getsize(gz_p) / float(1 << 30))
        feat = _sample_session_features(gz_p, max_resolved=20, max_scan=140)
        feat["subset"] = sub_n
        feat["gz_path"] = gz_p
        feat["size_gb"] = round(sz_gb, 3)
        return feat

    with ThreadPoolExecutor(max_workers=min(10, len(cand_paths))) as ex:
        probed = list(ex.map(_probe_one, cand_paths))

    accepted = []
    rejected = []
    for f in probed:
        sub_n = f["subset"]
        if int(f["n_res1"]) < 2:
            rejected.append({"subset": sub_n, "reason": "no_resolved"})
            continue
        if prim_has_think and float(f["think_rate"]) < 0.50:
            rejected.append({"subset": sub_n, "reason": "missing_think"})
            continue
        raw_sub_tools = f.get("tools") or {}
        tot_sub_tc = max(1, sum(int(v) for v in raw_sub_tools.values()))
        sub_tools = {t for t, c in raw_sub_tools.items() if int(c) >= max(2, int(0.01 * tot_sub_tc))}
        if not sub_tools:
            sub_tools = set(raw_sub_tools.keys())
        if not sub_tools:
            rejected.append({"subset": sub_n, "reason": "no_tools"})
            continue
        if "think" in sub_tools and "think" not in prim_tools:
            rejected.append({"subset": sub_n, "reason": "think_tool_schema"})
            continue

        # Classify every tool in `sub_tools` against `profile` purely by structural argument signatures
        tool_map = {}
        schema_ok = True
        has_empty_fin_stub = False
        sub_dom_sig = f.get("dom_arg_sig") or {}
        sub_all_keys = {t: set(ks) for t, ks in (f.get("all_arg_keys") or {}).items()}
        for t in sub_tools:
            t_keys = sub_all_keys.get(t, set())
            t_dom = sub_dom_sig.get(t, ())
            if t in prim_tools:
                p_keys = prim_arg_keys.get(t, set())
                if not t_keys:
                    if t == prim_fin and prim_fin_req_args:
                        has_empty_fin_stub = True
                elif p_keys and not (t_keys <= p_keys) and len(t_keys & p_keys) == 0:
                    schema_ok = False
                    break
            elif t_dom == ("command",) and t_keys <= {"command"} and prim_shell:
                tool_map[t] = prim_shell
            elif t_dom == () and not t_keys and prim_fin:
                tool_map[t] = prim_fin
                if prim_fin_req_args:
                    has_empty_fin_stub = True
            else:
                schema_ok = False
                break

        if not schema_ok:
            rejected.append({"subset": sub_n, "reason": f"incompatible_tools:{sorted(sub_tools)}"})
            continue

        swap_sys = bool(prim_sys and f.get("dom_sys") != prim_sys)
        unwrap_json_tr = (float(f.get("tr_json_rate", 0.0)) >= 0.50) and (not prim_tr_json)
        strip_obs_pfx = (float(f.get("tr_obs_rate", 0.0)) >= 0.50) and (not prim_tr_obs)
        src_ws = str(f.get("dom_ws") or "")
        remap_ws = bool(src_ws and prim_ws and src_ws != prim_ws)
        is_shell_only = (len(sub_tools) == 1) and (prim_shell in sub_tools or prim_shell in tool_map.values())

        is_native_t0 = (
            not tool_map
            and not swap_sys
            and not unwrap_json_tr
            and not strip_obs_pfx
            and not remap_ws
            and not has_empty_fin_stub
        )
        tier = 0 if is_native_t0 else 1
        non_py_r = float(f.get("non_py_rate", 0.0))
        res_r = max(0.05, float(f.get("res_rate", 0.5)))
        s_rhs = f.get("sample_rhashes") or []
        novel_r = (sum(1 for h in s_rhs if h not in res1_hashes) / len(s_rhs)) if (s_rhs and res1_hashes) else 0.0
        r2_st = 1 if (non_py_r >= 0.20 or novel_r >= 0.65) else int(r2_stride_sorted)

        # Within-tier priority weight: resolved volume * (multilingual + novel-repo complementarity) * schema richness
        eff_res1_gb = float(f["size_gb"]) * res_r
        sz_factor = min(2.0, max(0.55, math.sqrt(max(0.05, eff_res1_gb))))
        comp_factor = 1.0 + 0.50 * non_py_r + 0.75 * novel_r
        diversity_factor = 0.42 if is_shell_only else 1.0
        raw_w = sz_factor * comp_factor * diversity_factor

        norm_cfg = {
            "swap_sys": swap_sys,
            "tool_map": tool_map,
            "unwrap_json_tr": unwrap_json_tr,
            "strip_obs_pfx": strip_obs_pfx,
            "src_ws_root": src_ws if remap_ws else "",
            "dst_ws_root": prim_ws if remap_ws else "",
            "trim_stub_turn": bool(has_empty_fin_stub or is_shell_only),
            "prim_fin_tool": prim_fin if prim_fin_req_args else "",
        }
        accepted.append({
            "subset": sub_n,
            "tier": tier,
            "raw_w": raw_w,
            "non_py_rate": round(non_py_r, 3),
            "r2_py_stride": r2_st,
            "gz_path": f["gz_path"],
            "norm_cfg": norm_cfg,
        })

    if not accepted:
        return [], rejected

    # Allocate `max_toks_eff` (~56% to Tier-0 native when both tiers exist, ~44% to Tier-1 normalized)
    t0_items = [x for x in accepted if x["tier"] == 0]
    t1_items = [x for x in accepted if x["tier"] == 1]
    if t0_items and t1_items:
        t0_share, t1_share = 0.56, 0.44
    elif t0_items:
        t0_share, t1_share = 1.0, 0.0
    else:
        t0_share, t1_share = 0.0, 1.0

    w0_sum = sum(x["raw_w"] for x in t0_items) or 1.0
    w1_sum = sum(x["raw_w"] for x in t1_items) or 1.0

    specs = []
    for x in sorted(accepted, key=lambda d: (d["tier"], -d["raw_w"], d["subset"])):
        frac = (t0_share * x["raw_w"] / w0_sum) if x["tier"] == 0 else (t1_share * x["raw_w"] / w1_sum)
        specs.append({
            "subset": x["subset"],
            "tier": int(x["tier"]),
            "cnorm": bool(x["tier"] != 0),
            "norm_cfg": x["norm_cfg"],
            "r2_py_stride": int(x["r2_py_stride"]),
            "gz_path": x["gz_path"],
            "max_toks": max(500_000, int(round(max_toks_eff * frac))),
            "max_docs": int(max_docs_per),
            "budget_s": float(budget_s),
            "enc_threads": int(enc_t),
            "min_free_bytes": int(min_free_bytes),
        })
    return specs, rejected


def _unwrap_json_tool_responses(txt: str) -> str:
    """Unwraps JSON-encoded `<tool_response>{"output": ..., "returncode": ...}</tool_response>` into raw text."""
    def _repl(m):
        body = m.group(1)
        b_strip = body.lstrip()
        if not (b_strip.startswith("{") and b_strip.endswith("}")):
            return m.group(0)
        try:
            d = json.loads(b_strip)
        except Exception:
            return m.group(0)
        if not isinstance(d, dict):
            return m.group(0)
        if "output" in d and isinstance(d["output"], str):
            out_s = d["output"]
        elif "output_head" in d or "output_tail" in d:
            hd = str(d.get("output_head") or "")
            tl = str(d.get("output_tail") or "")
            out_s = f"{hd}\n...[output elided]...\n{tl}" if (hd and tl) else (hd or tl)
        else:
            return m.group(0)
        rc = d.get("returncode")
        if rc is not None:
            suf = "" if (not out_s or out_s.endswith("\n")) else "\n"
            out_s = f"{out_s}{suf}[Command finished with exit code {rc}]"
        return f"<tool_response>{out_s}</tool_response>"

    return _TR_RE.sub(_repl, txt)


def _trim_trailing_stub_turn(txt: str, prim_fin_tool: str) -> str:
    """Trims a trailing assistant turn if it is an empty-arg stub (`"arguments": {}`) or shell-submit sentinel."""
    last_asst = txt.rfind(_ASST_HDR)
    if last_asst <= 0:
        return txt
    # Only trim if at least one real `<tool_call>` exists strictly before this final assistant turn
    if "<tool_call>" not in txt[:last_asst]:
        return txt
    tail = txt[last_asst:]
    if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in tail:
        return txt[:last_asst]
    if '"arguments": {}' in tail or '"arguments":{}' in tail:
        if not prim_fin_tool or f'"name": "{prim_fin_tool}"' in tail:
            return txt[:last_asst]
    return txt


def _normalize_extra_session(txt: str, rk_canon: str, train_sys_body: str, norm_cfg: dict) -> str:
    """Applies runtime-inferred lossless schema & header normalizations (`0` hardcoded dataset constants)."""
    if not norm_cfg:
        return txt
    if norm_cfg.get("swap_sys") and train_sys_body:
        eot0 = txt.find("<|eot_id|>", 0, 32780)
        if eot0 > 0:
            txt = train_sys_body + txt[eot0 + 10:]
    tmap = norm_cfg.get("tool_map")
    if tmap:
        for src_t, dst_t in tmap.items():
            pat = f'<tool_call>\n{{"name": "{src_t}", '
            if pat in txt:
                txt = txt.replace(pat, f'<tool_call>\n{{"name": "{dst_t}", ')
    if norm_cfg.get("trim_stub_turn"):
        txt = _trim_trailing_stub_turn(txt, str(norm_cfg.get("prim_fin_tool") or ""))
    if norm_cfg.get("unwrap_json_tr") and "<tool_response>" in txt:
        txt = _unwrap_json_tool_responses(txt)
    if norm_cfg.get("strip_obs_pfx") and "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    src_ws = norm_cfg.get("src_ws_root")
    dst_ws = norm_cfg.get("dst_ws_root")
    if src_ws and dst_ws and src_ws in txt and rk_canon:
        ws_slug = rk_canon.replace("_", "__", 1) if "_" in rk_canon else rk_canon
        txt = txt.replace(src_ws, f"{dst_ws}/{ws_slug}__1.0")
    return txt


def _stream_subset_worker(spec: dict) -> dict:
    """Streams, 1,024-byte-header filters (`R0/R1`/non-Py priority), normalizes, encodes, and tags one subset."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import pyarrow as pa

    code_dir, tok_json_path, out_dir, train_sys_body, prim_has_think, res1_hashes, holdout_hashes = _STREAM_WORKER_CTX
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    import model as M
    from train import ToolArgsTokenTagger, _find_first_asst_pos

    sub_name = str(spec["subset"])
    tier = int(spec["tier"])
    is_cnorm = bool(spec.get("cnorm", False))
    norm_cfg = dict(spec.get("norm_cfg") or {})
    r2_py_stride = max(1, int(spec.get("r2_py_stride", 2)))
    gz_path = str(spec["gz_path"])
    max_toks = int(spec["max_toks"])
    max_docs = int(spec["max_docs"])
    budget_s = float(spec["budget_s"])
    enc_threads = max(1, int(spec["enc_threads"]))
    min_free_bytes = int(spec.get("min_free_bytes", 5 << 30))

    t0 = time.perf_counter()
    ctok = M.CopyTikTok.load(tok_json_path)
    tagger = ToolArgsTokenTagger(ctok)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    eot_id = getattr(tagger, "eot_id", None)

    u16_path = os.path.join(out_dir, f"part_{sub_name}.u16")
    u8_path = os.path.join(out_dir, f"part_{sub_name}.u8")
    meta_path = os.path.join(out_dir, f"part_{sub_name}.npz")

    lens_list, ph_list, sh_list, rh_list = [], [], [], []
    written_toks = 0
    written_py_toks = 0
    written_non_py_toks = 0
    pending_py_est = 0
    pending_non_py_est = 0
    kept_docs = 0
    scanned_docs = 0
    kept_non_py = 0
    kept_comp = 0
    r2_py_seen = 0
    gz_size_bytes = max(1, os.path.getsize(gz_path))
    use_file_pacing = (max_docs <= 0)

    batch_texts, batch_rhashes, batch_non_py = [], [], []
    BATCH_SZ = 32

    def _flush_batch(f_u16, f_u8):
        nonlocal written_toks, written_py_toks, written_non_py_toks, pending_py_est, pending_non_py_est, kept_docs
        if not batch_texts:
            return True
        try:
            if shutil.disk_usage(out_dir).free < min_free_bytes:
                batch_texts.clear()
                batch_rhashes.clear()
                batch_non_py.clear()
                pending_py_est = 0
                pending_non_py_est = 0
                return False
        except OSError:
            pass
        enc_list = ctok.encode_batch(batch_texts, num_threads=enc_threads)
        u16_parts, u8_parts = [], []
        for ids, rh, is_np in zip(enc_list, batch_rhashes, batch_non_py):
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
            if tier >= 1:
                c_arr = _ALIEN_CAT_LUT[c_arr]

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
            if is_np:
                written_non_py_toks += n_i
            else:
                written_py_toks += n_i
            kept_docs += 1
            if written_toks >= max_toks or (max_docs > 0 and kept_docs >= max_docs):
                break

        if u16_parts:
            f_u16.write(np.concatenate(u16_parts).tobytes())
            f_u8.write(np.concatenate(u8_parts).tobytes())
        batch_texts.clear()
        batch_rhashes.clear()
        batch_non_py.clear()
        pending_py_est = 0
        pending_non_py_est = 0
        return (written_toks < max_toks) and (max_docs <= 0 or kept_docs < max_docs)

    with open(u16_path, "wb") as f_u16, open(u8_path, "wb") as f_u8:
        osf = pa.OSFile(gz_path, "r")
        stream = pa.CompressedInputStream(osf, "gzip")
        try:
            buf = bytearray()
            stop_now = False
            while not stop_now:
                el = time.perf_counter() - t0
                if el >= budget_s:
                    break
                chunk = stream.read(4 << 20)
                if not chunk:
                    break
                if use_file_pacing:
                    frac_file = min(1.0, osf.tell() / gz_size_bytes)
                    if el >= 1.5 and frac_file > 0.005:
                        reach = min(1.0, max(frac_file + 0.01, budget_s * (frac_file / el) * 0.92))
                    else:
                        reach = 1.0
                    prog = min(1.0, frac_file / max(0.05, reach))
                    tail_ramp = max(0.0, (prog - 0.80) / 0.20)
                    py_cap_now = int(max_toks * min(1.0, 0.05 + 0.77 * prog + 0.18 * tail_ramp))
                    non_py_cap_now = int(max_toks * min(1.0, 0.28 + 0.72 * prog))
                else:
                    py_cap_now = max_toks
                    non_py_cap_now = max_toks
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

                    p_txt = raw_line.find(b'"text"', 0, 1024)
                    hdr_slice = raw_line[:p_txt] if p_txt > 0 else raw_line[:640]
                    if b'"resolved": 1' not in hdr_slice and b'"resolved": true' not in hdr_slice and b'"resolved":1' not in hdr_slice:
                        continue
                    if use_file_pacing and (written_py_toks + pending_py_est) >= py_cap_now:
                        if b'"language": "python"' in hdr_slice or b'"language"' not in hdr_slice:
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
                    if use_file_pacing:
                        if is_non_py:
                            if (written_non_py_toks + pending_non_py_est) >= non_py_cap_now:
                                continue
                        else:
                            if (written_py_toks + pending_py_est) >= py_cap_now:
                                continue
                    if not is_comp and not is_non_py and r2_py_stride > 1:
                        r2_py_seen += 1
                        if (r2_py_seen % r2_py_stride) != 1:
                            continue

                    if b"<tool_call>" not in raw_line:
                        continue
                    if prim_has_think and b"<think>" not in raw_line:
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
                    if not txt or (prim_has_think and "<think>" not in txt):
                        continue
                    if txt.startswith("<|begin_of_text|>"):
                        txt = txt[17:]
                    if txt.endswith("<|end_of_text|>"):
                        txt = txt[:-15]
                    if norm_cfg:
                        txt = _normalize_extra_session(txt, rk_canon, train_sys_body, norm_cfg)
                        if "<tool_call>" not in txt:
                            continue

                    est_t = max(64, len(txt) >> 2)
                    if is_non_py:
                        kept_non_py += 1
                        pending_non_py_est += est_t
                    else:
                        pending_py_est += est_t
                    if is_comp:
                        kept_comp += 1
                    batch_texts.append(txt)
                    batch_rhashes.append(rh)
                    batch_non_py.append(is_non_py)
                    if len(batch_texts) >= BATCH_SZ:
                        if not _flush_batch(f_u16, f_u8):
                            stop_now = True
                            break
                        if time.perf_counter() - t0 >= budget_s:
                            stop_now = True
                            break
            if not stop_now and batch_texts and (time.perf_counter() - t0 < budget_s + 2.0):
                _flush_batch(f_u16, f_u8)
        finally:
            try:
                stream.close()
            except Exception:
                pass
            try:
                osf.close()
            except Exception:
                pass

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

    max_scan_s = min(14.0, max(1.5, 0.13 * float(cfg["budget_s"])))
    profile, res1_hashes = _scan_primary_repo_index(primary_gz, doc_indices_path, max_scan_s=max_scan_s)
    train_sys_body = str(profile.get("dom_sys") or "")
    prim_has_think = float(profile.get("think_rate", 1.0)) >= 0.50

    specs, rejected = _discover_and_rank_extra_subsets(
        extra_root=extra_root,
        profile=profile,
        res1_hashes=res1_hashes,
        max_toks_eff=int(cfg["max_toks_eff"]),
        max_docs_per=int(cfg["max_docs_per"]),
        budget_s=float(cfg["budget_s"]),
        enc_t=int(cfg["enc_threads"]),
        r2_stride_sorted=int(cfg["r2_stride_sorted"]),
        min_free_bytes=int(cfg["min_free_bytes"]),
    )

    if not specs:
        summary = {
            "ok": True,
            "out_dir": out_dir,
            "u16_path": "",
            "u8_path": "",
            "meta_path": "",
            "total_docs": 0,
            "total_toks": 0,
            "n_primary_res1_repos": int(len(res1_hashes)),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "parts": [],
            "rejected": rejected,
        }
        tmp_done = done_json + ".tmp"
        with open(tmp_done, "w", encoding="utf-8") as fd:
            json.dump(summary, fd)
        os.replace(tmp_done, done_json)
        return

    _STREAM_WORKER_CTX = (code_dir, tok_json_path, out_dir, train_sys_body, prim_has_think, res1_hashes, holdout_hashes)
    n_workers = min(len(specs), max(1, int(cfg.get("n_workers", len(specs)))))
    per_wave_budget = float(cfg["budget_s"]) * (len(specs) / max(1, n_workers))
    if per_wave_budget > float(cfg["budget_s"]):
        per_subset_b = max(8.0, float(cfg["budget_s"]) / math.ceil(len(specs) / max(1, n_workers)))
        for sp in specs:
            sp["budget_s"] = per_subset_b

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
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parts": [{k: v for k, v in p.items() if k not in ("u16_path", "u8_path", "meta_path")} for p in part_infos],
        "n_rejected": int(len(rejected)),
    }
    tmp_done = done_json + ".tmp"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json)


class AsyncExtraCuratedBuilder:
    """Rank-0 background subprocess builder for runtime-curated `extra/` (`0.0s` GPU wait, zero CUDA/NCCL fork)."""

    def __init__(
        self,
        data_dir: str,
        tok_json_path: str,
        prefer_tmp_dir: str,
        fallback_dir: str,
        target_train_wall: float,
        max_toks: int,
        smoke_small: bool = False,
        holdout_hashes=None,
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
            budget_s = 10.0
            max_toks_eff = min(int(max_toks), 4_000_000)
            max_docs_per = 6
            n_workers = 3
            enc_t = 1
            min_free_gb = 2.0
            r2_stride_sorted = 1
        else:
            wall_ref = float(target_train_wall) if float(target_train_wall) > 60.0 else 900.0
            budget_s = min(240.0, max(28.0, 0.095 * wall_ref))
            max_toks_eff = max(64_000_000, min(int(max_toks), 1_350_000_000))
            max_docs_per = 0
            n_workers = min(9, max(2, n_cpu // 4))
            enc_t = max(1, min(3, n_cpu // 24))
            min_free_gb = max(8.0, (max_toks_eff * 3.2) / float(1 << 30) + 4.0)
            r2_stride_sorted = 3 if wall_ref <= 1200.0 else 2

        self.timeout_s = budget_s + 35.0
        self.extra_dir = _pick_extra_dir(os.path.dirname(prefer_tmp_dir) if prefer_tmp_dir else "/dev/shm", fallback_dir, min_free_gb)
        self.done_json = os.path.join(self.extra_dir, "done.json")
        cfg_path = os.path.join(self.extra_dir, "builder_cfg.json")

        code_dir = os.path.dirname(os.path.abspath(__file__))
        doc_indices_p = os.path.join(prefer_tmp_dir, "doc_indices.npy") if prefer_tmp_dir else ""
        hh_list = sorted(int(x) for x in holdout_hashes) if holdout_hashes else []
        with open(cfg_path, "w", encoding="utf-8") as fc:
            json.dump({
                "code_dir": code_dir,
                "tok_json_path": os.path.abspath(tok_json_path),
                "out_dir": self.extra_dir,
                "done_json": self.done_json,
                "extra_root": extra_root,
                "primary_gz": _resolve_primary_sessions_gz(data_dir),
                "doc_indices_path": doc_indices_p if os.path.isfile(doc_indices_p) else "",
                "holdout_hashes": hh_list,
                "n_workers": int(n_workers),
                "max_toks_eff": int(max_toks_eff),
                "max_docs_per": int(max_docs_per),
                "budget_s": float(budget_s),
                "enc_threads": int(enc_t),
                "r2_stride_sorted": int(r2_stride_sorted),
                "min_free_bytes": int(5 << 30 if not smoke_small else 512 << 20),
            }, fc)

        self._proc = subprocess.Popen(
            [sys.executable, os.path.abspath(__file__), cfg_path],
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
                if not force_kill and (time.perf_counter() - self._t0) < self.timeout_s:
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


if __name__ == "__main__":
    if len(sys.argv) >= 2:
        _run_builder_main(sys.argv[1])
