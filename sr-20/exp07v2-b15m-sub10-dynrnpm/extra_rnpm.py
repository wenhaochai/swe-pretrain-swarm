"""Dataset-Agnostic Schema-Isomorphic Repo-Novelty & Role-Gated Extra Mixer (`DynRNPM`, `sr-20/exp07v2`):
- `discover_compatible_extra_subsets`: bounded (`<= 24` raw lines/subset, `< 0.5 s` parallel) runtime schema prober
  under `README.md` §1.2 (zero hardcoded subset names or literal tool names) — selects `resolved==1` sub-corpora matching
  primary `<think>`, `<tool_response>`, and `<tool_call>` tool-name schema, discovers recurring `system_bodies` across
  compatible subsets, and detects schema-truncated empty-`{}` tool stubs relative to `--data/train`.
- `canon_repo_key`: canonicalizes `path:org__repo__1.0`, `org/repo`, and `org_repo` uniformly across primary, holdout,
  `sub10` non-leakage, and `extra/` headers (with workspace-path fallback if header `repo_key` is absent).
- `VirtualShardMap` + `RNPMStreamController`: zero-copy `O(log S)` virtual `memmap` concatenator (`0.000s` hot-mount,
  `val_eval_docs` untouched), 100% `00:45 UTC` collective-safe Rank-0 `try/except + traceback + ("failed", ...)` DDP mount,
  novelty/multilingual/size-balanced worker striping with per-task doc quotas, token-exact empty-`{}` stub loss masking,
  and 20-category `ExtraRoleGate` (`cat + 10`) tagging.
"""
import argparse
import bisect
import collections
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import zlib

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("RAYON_RS_NUM_THREADS", "1")
    _w_id_env = "w"
    for _i, _a in enumerate(sys.argv):
        if _a == "--worker-id" and _i + 1 < len(sys.argv):
            _w_id_env = sys.argv[_i + 1]
    _jit_w = f"/tmp/nanotb_jit_{os.getuid()}_rnpm_{_w_id_env}"
    os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_w}/triton")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_w}/inductor")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


_RE_VER_SUFFIX = re.compile(r"__v?[0-9][A-Za-z0-9._\-]*$")
_RE_REPO_PATH_TXT = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_SYS_DIRS = frozenset(("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"))
_RE_TC_STR = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_SYSTEM_HEADER_STR = "<|start_header_id|>system<|end_header_id|>"
_BOS_STR = "<|begin_of_text|>"
_EOT_STR = "<|eot_id|>"


def canon_repo_key(raw: str) -> str:
    """Normalizes `path:org__repo__1.0`, `org/repo`, and `org_repo` to a single canonical repo identifier."""
    if not raw:
        return ""
    s = raw.strip()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_SUFFIX.sub("", s)
    s = s.replace("__", "_").replace("/", "_").strip("_").lower()
    return s


def extract_repo_key_from_text(txt: str) -> str:
    """Intrinsic post-system workspace path fallback when JSON metadata omits `repo_key` / `repo`."""
    eot_pos = txt.find(_EOT_STR)
    u0 = (eot_pos + len(_EOT_STR)) if (0 <= eot_pos < 24576) else 0
    scan = txt[u0 : u0 + 32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_TXT.finditer(scan):
        nm = m.group(1).lower()
        if nm not in _SYS_DIRS:
            c[nm] += 1
    if not c:
        return ""
    return canon_repo_key(c.most_common(1)[0][0])


def _extract_sys_body(txt: str):
    st = len(_BOS_STR) if txt.startswith(_BOS_STR) else 0
    if txt.startswith(_SYSTEM_HEADER_STR, st):
        b0 = st + len(_SYSTEM_HEADER_STR)
        end = txt.find(_EOT_STR, b0, b0 + 32780)
        if end >= 0:
            body = txt[b0:end]
            if 128 <= len(body) <= 32768:
                return body
    return None


def _scan_text_tool_schema(txt: str, tool_counts: collections.Counter, empty_counts: collections.Counter):
    for m in _RE_TC_STR.finditer(txt):
        raw_j = m.group(1)
        try:
            obj = json.loads(raw_j)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        nm = obj.get("name")
        if not isinstance(nm, str) or not nm:
            continue
        args_v = obj.get("arguments")
        tool_counts[nm] += 1
        if isinstance(args_v, dict) and len(args_v) == 0:
            empty_counts[nm] += 1


def probe_primary_corpus_schema(texts: list) -> dict:
    """Extracts dataset-agnostic primary `--data/train` schema invariants (`<think>`, `<tool_response>`, tool names,
    per-tool empty-`{}` stub rates, and recurring `<system>` prompt bodies) from decoded training texts ONLY.
    """
    n = len(texts)
    if n == 0:
        return {
            "n_docs": 0,
            "think_rate": 0.0,
            "tool_resp_rate": 0.0,
            "tool_counts": {},
            "tool_empty_counts": {},
            "system_bodies": {},
        }
    n_think = 0
    n_tr = 0
    tc_counts = collections.Counter()
    emp_counts = collections.Counter()
    sys_bodies = collections.Counter()
    for txt in texts:
        if not txt:
            continue
        if "<think>" in txt and "</think>" in txt:
            n_think += 1
        if "<tool_response>" in txt:
            n_tr += 1
        sb = _extract_sys_body(txt)
        if sb is not None:
            sys_bodies[sb] += 1
        _scan_text_tool_schema(txt, tc_counts, emp_counts)
    return {
        "n_docs": n,
        "think_rate": n_think / max(1, n),
        "tool_resp_rate": n_tr / max(1, n),
        "tool_counts": dict(tc_counts),
        "tool_empty_counts": dict(emp_counts),
        "system_bodies": dict(sys_bodies),
    }


def _iter_gz_head_lines(gz_path: str, max_lines: int = 24, chunk_bytes: int = 262144):
    """Low-latency bounded gzip header reader (`256 KiB` chunks) guaranteed never to read entire multi-GB files."""
    if max_lines <= 0:
        return
    emitted = 0
    with open(gz_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        rem = b""
        while emitted < max_lines:
            chunk = fp.read(chunk_bytes)
            if not chunk:
                tail = dec.flush()
                for ln in (rem + tail).split(b"\n"):
                    if ln:
                        yield ln
                        emitted += 1
                        if emitted >= max_lines:
                            return
                break
            while chunk and emitted < max_lines:
                out = dec.decompress(chunk, 524288)
                if out:
                    parts = (rem + out).split(b"\n")
                    rem = parts.pop()
                    for ln in parts:
                        if ln:
                            yield ln
                            emitted += 1
                            if emitted >= max_lines:
                                return
                if dec.eof:
                    chunk = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                elif dec.unconsumed_tail:
                    chunk = dec.unconsumed_tail
                else:
                    chunk = b""


def _probe_single_extra_subset(
    sub_name: str, gz_path: str, max_raw_lines: int = 16, max_res1_docs: int = 8, req_think: bool = False
) -> dict:
    gz_bytes = 0
    try:
        gz_bytes = int(os.path.getsize(gz_path))
    except OSError:
        pass
    n_raw = 0
    n_res1 = 0
    n_think = 0
    n_tr = 0
    tc_counts = collections.Counter()
    emp_counts = collections.Counter()
    sys_bodies = collections.Counter()
    langs = set()
    sample_repos = []

    try:
        for raw_ln in _iter_gz_head_lines(gz_path, max_lines=max_raw_lines):
            n_raw += 1
            p_txt = raw_ln.find(b'"text":')
            hdr = raw_ln[:p_txt] if (0 < p_txt <= 2048) else raw_ln[:2048]
            mr = _RE_RES_B.search(hdr)
            if not mr or mr.group(1) not in (b"1", b"true"):
                continue
            try:
                obj = json.loads(raw_ln)
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue
            txt = obj.get("text")
            if not isinstance(txt, str) or len(txt) < 128:
                continue
            n_res1 += 1
            if "<think>" in txt and "</think>" in txt:
                n_think += 1
            if "<tool_response>" in txt:
                n_tr += 1
            if req_think and n_res1 >= 4 and n_think == 0:
                break
            lang = obj.get("language")
            if isinstance(lang, str) and lang:
                langs.add(lang.lower())
            rk_raw = obj.get("repo_key") or obj.get("repo") or ""
            rk = canon_repo_key(rk_raw) if isinstance(rk_raw, str) and rk_raw else extract_repo_key_from_text(txt)
            if rk:
                sample_repos.append(rk)
            sb = _extract_sys_body(txt)
            if sb is not None:
                sys_bodies[sb] += 1
            _scan_text_tool_schema(txt, tc_counts, emp_counts)
            if n_res1 >= max_res1_docs:
                break
    except Exception:
        pass

    return {
        "sub": sub_name,
        "gz_bytes": gz_bytes,
        "n_raw": n_raw,
        "n_res1": n_res1,
        "think_rate": (n_think / n_res1) if n_res1 > 0 else 0.0,
        "tool_resp_rate": (n_tr / n_res1) if n_res1 > 0 else 0.0,
        "tool_counts": dict(tc_counts),
        "tool_empty_counts": dict(emp_counts),
        "system_bodies": dict(sys_bodies),
        "langs": sorted(langs),
        "sample_repos": sample_repos,
    }


def discover_compatible_extra_subsets(
    extra_root: str,
    prim_schema: dict,
    subsets_spec: str = "auto",
    max_raw_lines: int = 16,
    max_res1_docs: int = 8,
) -> dict:
    """100% `README.md` §1.2 compliant runtime discovery of compatible `--data/train/extra/*` sub-corpora,
    recurring `<system>` macro bodies, and per-subset schema-truncated empty-`{}` tool stubs.
    """
    t0 = time.perf_counter()
    prim_sys = collections.Counter(prim_schema.get("system_bodies", {}))
    if not extra_root or not os.path.isdir(extra_root):
        return {
            "compatible": [],
            "stub_tools": {},
            "system_bodies": [b for b, c in prim_sys.most_common(8) if c >= 2],
            "subset_meta": {},
            "probe_s": round(time.perf_counter() - t0, 3),
        }

    spec = (subsets_spec or "auto").strip()
    is_auto = spec.lower() in ("", "auto", "*")
    if is_auto:
        cands = [
            d for d in sorted(os.listdir(extra_root))
            if os.path.isfile(os.path.join(extra_root, d, "sessions.jsonl.gz"))
        ]
    else:
        cands = [
            s.strip() for s in spec.split(",")
            if s.strip() and os.path.isfile(os.path.join(extra_root, s.strip(), "sessions.jsonl.gz"))
        ]

    if not cands:
        return {
            "compatible": [],
            "stub_tools": {},
            "system_bodies": [b for b, c in prim_sys.most_common(8) if c >= 2],
            "subset_meta": {},
            "probe_s": round(time.perf_counter() - t0, 3),
        }

    req_think_probe = is_auto and (float(prim_schema.get("think_rate", 0.0)) >= 0.50)
    subset_meta = {}
    max_w = min(8, max(1, len(cands)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_w) as ex:
        futs = {
            ex.submit(
                _probe_single_extra_subset,
                sub,
                os.path.join(extra_root, sub, "sessions.jsonl.gz"),
                max_raw_lines,
                max_res1_docs,
                req_think_probe,
            ): sub
            for sub in cands
        }
        for fut in concurrent.futures.as_completed(futs):
            sub = futs[fut]
            try:
                subset_meta[sub] = fut.result()
            except Exception:
                continue

    prim_tc = prim_schema.get("tool_counts", {})
    prim_emp = prim_schema.get("tool_empty_counts", {})
    prim_tools = {t for t, c in prim_tc.items() if int(c) >= 2}
    req_think = float(prim_schema.get("think_rate", 0.0)) >= 0.50
    req_tr = float(prim_schema.get("tool_resp_rate", 0.0)) >= 0.50
    prim_nonempty_tools = {
        t for t, c in prim_tc.items()
        if int(c) >= 3 and (float(prim_emp.get(t, 0)) / max(1, int(c))) <= 0.10
    }

    compatible = []
    stub_tools = {}
    for sub in cands:
        m = subset_meta.get(sub)
        if not m:
            continue
        if is_auto:
            if int(m["n_res1"]) < 2:
                continue
            if req_think and float(m["think_rate"]) < 0.50:
                continue
            if req_tr and float(m["tool_resp_rate"]) < 0.50:
                continue
            if prim_tools:
                sub_tc = m["tool_counts"]
                tot_calls = sum(int(v) for v in sub_tc.values())
                if tot_calls < 4:
                    continue
                matched_calls = sum(int(v) for t, v in sub_tc.items() if t in prim_tools)
                if (matched_calls / max(1, tot_calls)) < 0.85:
                    continue
                matched_distinct = len(set(sub_tc.keys()) & prim_tools)
                if matched_distinct < min(2, len(prim_tools)):
                    continue
        compatible.append(sub)
        sub_tc = m["tool_counts"]
        sub_emp = m["tool_empty_counts"]
        stubs = sorted([
            t for t, c in sub_tc.items()
            if t in prim_nonempty_tools and int(c) >= 2 and (float(sub_emp.get(t, 0)) / max(1, int(c))) >= 0.50
        ])
        if stubs:
            stub_tools[sub] = stubs
        for sb, cnt in m["system_bodies"].items():
            if int(cnt) >= 2:
                prim_sys[sb] += int(cnt)

    return {
        "compatible": compatible,
        "stub_tools": stub_tools,
        "system_bodies": [b for b, c in prim_sys.most_common(8) if c >= 2],
        "subset_meta": subset_meta,
        "probe_s": round(time.perf_counter() - t0, 3),
    }


def build_dynamic_worker_tasks(
    valid_subs: list,
    subset_meta: dict,
    all_train_repos: set,
    res1_train_repos: set,
    eff_w: int,
) -> list:
    """Allocates CPU worker lanes across compatible `extra/` sub-corpora dynamically by novelty (`R0/R1`),
    multilingual breadth, and compressed byte size — guaranteeing zero head-of-line starvation (`>= 1` lane per sub
    whenever `eff_w >= len(valid_subs)`).
    """
    worker_tasks = [[] for _ in range(eff_w)]
    if not valid_subs or eff_w <= 0:
        return worker_tasks
    if eff_w == 1:
        for s in valid_subs:
            worker_tasks[0].append({"sub": s, "mod": 1, "rem": 0})
        return worker_tasks

    res0_only = all_train_repos - res1_train_repos
    scores = {}
    for s in valid_subs:
        m = (subset_meta or {}).get(s) or {}
        s_repos = m.get("sample_repos") or []
        if s_repos:
            n_r01 = sum(1 for rk in s_repos if (rk not in all_train_repos) or (rk in res0_only))
            r01_frac = n_r01 / len(s_repos)
        else:
            r01_frac = 0.50
        n_langs = len(m.get("langs") or [])
        lang_bonus = 1.35 if n_langs >= 2 else 1.0
        gz_gb = max(0.05, float(m.get("gz_bytes", 500_000_000)) / 1e9)
        scores[s] = max(0.20, r01_frac + 0.15) * lang_bonus * (gz_gb ** 0.35)

    ordered = sorted(valid_subs, key=lambda x: (-scores[x], x))
    if eff_w >= len(ordered):
        stripes = {s: 1 for s in ordered}
        rem_slots = eff_w - len(ordered)
        for _ in range(rem_slots):
            best_s = max(ordered, key=lambda x: scores[x] / stripes[x])
            stripes[best_s] += 1
        w_cur = 0
        for s in ordered:
            k = stripes[s]
            for r in range(k):
                worker_tasks[w_cur].append({"sub": s, "mod": k, "rem": r})
                w_cur += 1
    else:
        for idx_s, s in enumerate(ordered):
            worker_tasks[idx_s % eff_w].append({"sub": s, "mod": 1, "rem": 0})
    return worker_tasks


class VirtualShardMap:
    """Zero-copy virtual 1D `memmap` view over primary corpus + dynamically appended `RNPM` shards."""

    def __init__(self, base_mmap: np.ndarray):
        self.arrays = [base_mmap]
        self.bases = [0, int(len(base_mmap))]
        self.dtype = base_mmap.dtype

    def append_shard(self, shard_mmap: np.ndarray):
        n = int(len(shard_mmap))
        if n <= 0:
            return
        self.arrays.append(shard_mmap)
        self.bases.append(self.bases[-1] + n)

    def __len__(self) -> int:
        return self.bases[-1]

    @property
    def shape(self):
        return (self.bases[-1],)

    def __getitem__(self, key):
        tot = self.bases[-1]
        if isinstance(key, slice):
            step = key.step
            if step not in (None, 1):
                raise ValueError("VirtualShardMap only supports contiguous unit-stride slices")
            lo = 0 if key.start is None else int(key.start)
            hi = tot if key.stop is None else int(key.stop)
            if lo < 0:
                lo += tot
            if hi < 0:
                hi += tot
            lo = max(0, min(lo, tot))
            hi = max(lo, min(hi, tot))
            if hi <= lo:
                return np.empty(0, dtype=self.dtype)
            idx = bisect.bisect_right(self.bases, lo) - 1
            b0 = self.bases[idx]
            b1 = self.bases[idx + 1]
            if hi <= b1:
                return self.arrays[idx][lo - b0 : hi - b0]
            parts = []
            cur = lo
            while cur < hi and idx < len(self.arrays):
                s_lo = self.bases[idx]
                s_hi = self.bases[idx + 1]
                take_hi = min(hi, s_hi)
                parts.append(np.asarray(self.arrays[idx][cur - s_lo : take_hi - s_lo], dtype=self.dtype))
                cur = take_hi
                idx += 1
            return np.concatenate(parts) if parts else np.empty(0, dtype=self.dtype)
        k = int(key)
        if k < 0:
            k += tot
        if k < 0 or k >= tot:
            raise IndexError(f"VirtualShardMap index {k} out of bounds for length {tot}")
        idx = bisect.bisect_right(self.bases, k) - 1
        return self.arrays[idx][k - self.bases[idx]]


class RNPMStreamController:
    """Rank-synchronized zero-copy `RNPM` shard mounter and pass-gated Golden-Ratio PPS mixer."""

    PHI = 0.6180339887498949

    def __init__(
        self,
        primary_toks: np.ndarray,
        primary_cats: np.ndarray,
        primary_offs: np.ndarray,
        primary_sess_hashes: np.ndarray,
        primary_shard_of: np.ndarray,
        eff_shards: int,
        seed: int,
    ):
        self.toks_vmap = VirtualShardMap(primary_toks)
        self.cats_vmap = VirtualShardMap(primary_cats)
        self.n_primary_docs = int(len(primary_offs))
        self.all_offs = np.array(primary_offs, dtype=np.int64, copy=True)
        self.all_sess_hashes = np.array(primary_sess_hashes, dtype=np.uint64, copy=True)
        self.all_shard_of = np.array(primary_shard_of, dtype=np.int32, copy=True)
        self.eff_shards = max(1, int(eff_shards))
        self.seed = int(seed)

        self._mounted_stems = set()
        self._ex_doc_ids = np.zeros(0, dtype=np.int64)
        self._ex_lens = np.zeros(0, dtype=np.int64)
        self._ex_tiers = np.zeros(0, dtype=np.uint8)
        self._ex_repo_h = np.zeros(0, dtype=np.uint64)
        self._ex_is_train_ph = np.zeros(0, dtype=bool)
        self._train_ph_set = set()

        self._procs = []
        self._tmp_dir = None
        self.workers_done = True
        self.mount_events = []

    @property
    def n_extra_docs(self) -> int:
        return int(len(self._ex_doc_ids))

    @property
    def n_extra_toks(self) -> int:
        return int(self._ex_lens.sum()) if len(self._ex_lens) else 0

    def tier_counts(self) -> dict:
        if len(self._ex_tiers) == 0:
            return {"R0": 0, "R1": 0, "R2": 0, "toks_M": 0.0}
        return {
            "R0": int(np.sum(self._ex_tiers == 0)),
            "R1": int(np.sum(self._ex_tiers == 1)),
            "R2": int(np.sum(self._ex_tiers == 2)),
            "toks_M": round(float(self._ex_lens.sum()) / 1e6, 2),
        }

    def start_workers_rank0(
        self,
        rank: int,
        extra_root: str,
        subsets_csv: str,
        tmp_dir: str,
        tok_path: str,
        all_train_repos: set,
        res1_train_repos: set,
        hold_repos: set,
        excl_repos: set,
        hold_phs: set,
        train_phs,
        is_sub10: bool,
        smoke_small: bool = False,
        n_workers: int = 6,
        discovery_info: dict = None,
        extra_role_gate: bool = True,
    ):
        self._tmp_dir = tmp_dir
        self._train_ph_set = {int(x) for x in train_phs}
        if rank != 0:
            self.workers_done = False
            return False
        if not extra_root or not os.path.isdir(extra_root):
            self.workers_done = True
            return False

        canon_all_tr = {canon_repo_key(r) for r in all_train_repos if canon_repo_key(r)}
        canon_res1_tr = {canon_repo_key(r) for r in res1_train_repos if canon_repo_key(r)}
        canon_hold = {canon_repo_key(r) for r in hold_repos if canon_repo_key(r)}
        canon_excl = {canon_repo_key(r) for r in excl_repos if canon_repo_key(r)}

        if discovery_info is not None and "compatible" in discovery_info:
            valid_subs = [
                s for s in discovery_info["compatible"]
                if os.path.isfile(os.path.join(extra_root, s, "sessions.jsonl.gz"))
            ]
            stub_tools_map = dict(discovery_info.get("stub_tools") or {})
            subset_meta = dict(discovery_info.get("subset_meta") or {})
        else:
            disc = discover_compatible_extra_subsets(extra_root, {}, subsets_spec=subsets_csv)
            valid_subs = disc["compatible"]
            stub_tools_map = disc["stub_tools"]
            subset_meta = disc["subset_meta"]

        if not valid_subs:
            self.workers_done = True
            return False

        eff_w = 1 if smoke_small else max(1, min(int(n_workers), 8))
        worker_tasks = build_dynamic_worker_tasks(
            valid_subs=valid_subs,
            subset_meta=subset_meta,
            all_train_repos=canon_all_tr,
            res1_train_repos=canon_res1_tr,
            eff_w=eff_w,
        )

        res0_only = sorted(canon_all_tr - canon_res1_tr)
        manifest = {
            "extra_root": extra_root,
            "tmp_dir": tmp_dir,
            "tok_path": tok_path,
            "res1_repos": sorted(canon_res1_tr),
            "res0_only_repos": res0_only,
            "hold_repos": sorted(canon_hold),
            "excl_repos": sorted(canon_excl),
            "hold_phs": [int(x) for x in sorted(hold_phs)],
            "stub_tools": stub_tools_map,
            "extra_role_gate": bool(extra_role_gate),
            "r2_keep_prob": 0.65 if is_sub10 else 0.20,
            "flush_docs": 32 if smoke_small else 384,
            "max_docs_per_worker": 96 if smoke_small else (7500 if is_sub10 else 15000),
            "dom_lang_cap_frac": 1.0 if smoke_small else 0.72,
            "worker_tasks": worker_tasks,
            "seed": int(self.seed),
        }
        manifest_path = os.path.join(tmp_dir, "rnpm_manifest.json")
        tmp_mf = manifest_path + f".tmp.{os.getpid()}"
        with open(tmp_mf, "w", encoding="utf-8") as f:
            json.dump(manifest, f)
        os.replace(tmp_mf, manifest_path)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["RAYON_RS_NUM_THREADS"] = "1"

        self._procs = []
        for w_id in range(eff_w):
            if not worker_tasks[w_id]:
                continue
            log_p = os.path.join(tmp_dir, f"rnpm_w{w_id}.log")
            f_log = open(log_p, "wb")
            try:
                p = subprocess.Popen(
                    [
                        sys.executable, "-I", os.path.abspath(__file__),
                        "--manifest", manifest_path,
                        "--worker-id", str(w_id),
                    ],
                    stdout=f_log,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
                self._procs.append((w_id, p, f_log))
            except Exception:
                f_log.close()
        self.workers_done = len(self._procs) == 0
        return not self.workers_done

    def poll_and_broadcast(self, use_ddp: bool, rank: int, dist_mod=None, tag: str = "sync") -> int:
        """100% `00:45 UTC` Collective-Safe Rank-0 shard poll + deterministic 8-rank mount.
        Rank 0 ALWAYS catches every exception, prints traceback, and reaches `broadcast_object_list` with `("failed", ...)`.
        """
        if rank == 0:
            try:
                new_items = []
                if self._tmp_dir and os.path.isdir(self._tmp_dir):
                    done_files = sorted(glob.glob(os.path.join(self._tmp_dir, "rnpm_w*_s*.done")))
                    for df in done_files:
                        stem = df[:-5]
                        base_name = os.path.basename(stem)
                        if base_name in self._mounted_stems:
                            continue
                        u16_p = stem + ".u16"
                        u8_p = stem + ".u8"
                        npz_p = stem + ".npz"
                        if not (os.path.isfile(u16_p) and os.path.isfile(u8_p) and os.path.isfile(npz_p)):
                            continue
                        sz16 = os.path.getsize(u16_p)
                        sz8 = os.path.getsize(u8_p)
                        if sz16 <= 0 or sz16 != sz8 * 2:
                            continue
                        new_items.append((stem, int(sz8)))
                alive = False
                for _, p, f_log in self._procs:
                    if p.poll() is None:
                        alive = True
                    else:
                        try:
                            if not f_log.closed:
                                f_log.close()
                        except Exception:
                            pass
                pkg = ("ok", new_items, not alive, None)
            except BaseException as exc:
                traceback.print_exc(file=sys.stderr)
                pkg = ("failed", [], True, repr(exc))
        else:
            pkg = None

        if use_ddp and dist_mod is not None:
            obj_list = [pkg]
            dist_mod.broadcast_object_list(obj_list, src=0)
            pkg = obj_list[0]

        status, new_items, all_done, err_msg = pkg
        if status != "ok":
            self.workers_done = True
            if rank == 0:
                print(f"[rnpm_mount:{tag}] fallback status={status} err={err_msg}", flush=True)
            return 0

        self.workers_done = bool(all_done)
        if not new_items:
            return 0

        offs_parts = [self.all_offs]
        sh_parts = [self.all_sess_hashes]
        shard_parts = [self.all_shard_of]
        ex_id_parts = [self._ex_doc_ids]
        ex_len_parts = [self._ex_lens]
        ex_tier_parts = [self._ex_tiers]
        ex_rh_parts = [self._ex_repo_h]
        ex_tph_parts = [self._ex_is_train_ph]

        added_docs = 0
        for stem, n_toks in new_items:
            base_name = os.path.basename(stem)
            if base_name in self._mounted_stems:
                continue
            u16_mm = np.memmap(stem + ".u16", dtype=np.uint16, mode="r", shape=(int(n_toks),))
            u8_mm = np.memmap(stem + ".u8", dtype=np.uint8, mode="r", shape=(int(n_toks),))
            with np.load(stem + ".npz") as meta_z:
                lens = np.asarray(meta_z["lens"], dtype=np.int64)
                phs = np.asarray(meta_z["phs"], dtype=np.uint64)
                shs = np.asarray(meta_z["shs"], dtype=np.uint64)
                tiers = np.asarray(meta_z["tiers"], dtype=np.uint8)
                repo_h = np.asarray(meta_z["repo_h"], dtype=np.uint64)

            if len(lens) == 0 or int(lens.sum()) != int(n_toks):
                continue

            base_tok = len(self.toks_vmap)
            base_doc = int(sum(len(x) for x in offs_parts))
            self.toks_vmap.append_shard(u16_mm)
            self.cats_vmap.append_shard(u8_mm)
            self._mounted_stems.add(base_name)

            ends = base_tok + np.cumsum(lens)
            starts = np.empty_like(ends)
            starts[0] = base_tok
            if len(ends) > 1:
                starts[1:] = ends[:-1]
            offs_parts.append(np.stack([starts, ends], axis=1))
            sh_parts.append(shs)
            shard_parts.append((phs % np.uint64(self.eff_shards)).astype(np.int32))

            doc_ids = np.arange(base_doc, base_doc + len(lens), dtype=np.int64)
            is_tph = (
                np.array([int(x) in self._train_ph_set for x in phs], dtype=bool)
                if self._train_ph_set
                else np.zeros(len(phs), dtype=bool)
            )
            ex_id_parts.append(doc_ids)
            ex_len_parts.append(lens)
            ex_tier_parts.append(tiers)
            ex_rh_parts.append(repo_h)
            ex_tph_parts.append(is_tph)
            added_docs += len(lens)

        if added_docs > 0:
            self.all_offs = np.concatenate(offs_parts, axis=0)
            self.all_sess_hashes = np.concatenate(sh_parts, axis=0)
            self.all_shard_of = np.concatenate(shard_parts, axis=0)
            self._ex_doc_ids = np.concatenate(ex_id_parts, axis=0)
            self._ex_lens = np.concatenate(ex_len_parts, axis=0)
            self._ex_tiers = np.concatenate(ex_tier_parts, axis=0)
            self._ex_repo_h = np.concatenate(ex_rh_parts, axis=0)
            self._ex_is_train_ph = np.concatenate(ex_tph_parts, axis=0)
            ev = {"tag": tag, "added_docs": int(added_docs), "totals": self.tier_counts(), "done": self.workers_done}
            self.mount_events.append(ev)
            if rank == 0:
                print(f"[rnpm_mount] {ev}", flush=True)
        return added_docs

    def _pps_subset(
        self,
        pool_mask: np.ndarray,
        budget_toks: float,
        eff_lens: np.ndarray,
        epoch: int,
        salt: int,
        dup_penalty: bool = False,
        repo_alpha: float = 0.50,
    ) -> np.ndarray:
        idx_pool = np.flatnonzero(pool_mask)
        if len(idx_pool) == 0 or budget_toks <= 0.0:
            return np.zeros(0, dtype=np.int64)
        lens_p = eff_lens[idx_pool]
        tot_avail = float(lens_p.sum())
        if budget_toks >= 0.995 * tot_avail:
            return self._ex_doc_ids[idx_pool]

        rh_p = self._ex_repo_h[idx_pool]
        uniq_r, inv_r = np.unique(rh_p, return_inverse=True)
        repo_toks = np.bincount(inv_r, weights=lens_p, minlength=len(uniq_r))
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)

        q = repo_w[inv_r].copy()
        if dup_penalty:
            q[self._ex_is_train_ph[idx_pool]] *= 0.22

        lo, hi = 0.0, 250.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if float(np.sum(np.minimum(1.0, mid * q) * lens_p)) < budget_toks:
                lo = mid
            else:
                hi = mid
        p_inc = np.minimum(1.0, 0.5 * (lo + hi) * q)

        # Stratified Golden-Ratio Antithetic PPS ordered by repo hash so every epoch visits disjoint sessions
        order = np.argsort(inv_r, kind="mergesort")
        ord_idx = idx_pool[order]
        ord_p = p_inc[order]
        ord_r = inv_r[order]

        rng = np.random.default_rng((self.seed, salt))
        r_u0 = rng.random(len(uniq_r))
        u_vec = (r_u0[ord_r] + float(epoch) * self.PHI) % 1.0

        # Per-repo cumulative probability sum via segmented cumsum
        cc = np.cumsum(ord_p)
        grp_starts = np.flatnonzero(np.r_[True, ord_r[1:] != ord_r[:-1]])
        base_before = np.zeros_like(cc)
        if len(grp_starts) > 1:
            prev_ends = cc[grp_starts[1:] - 1]
            repeats = np.diff(np.r_[grp_starts[1:], len(ord_p)])
            base_before[grp_starts[1]:] = np.repeat(prev_ends, repeats)
        c_curr = cc - base_before
        c_prev = c_curr - ord_p
        hit = (ord_p >= 0.999) | (np.floor(u_vec + c_curr) > np.floor(u_vec + c_prev))
        return self._ex_doc_ids[ord_idx[hit]]

    def sample_extra_doc_indices(
        self,
        epoch: int,
        primary_kept_toks: float,
        T: int,
        one_win_per_sess: bool,
        is_sub10: bool,
        extra_active,
    ) -> np.ndarray:
        """Pass-Gated Repo-Novelty & Multilingual-Rescue PPS allocator (100% deterministic across DDP ranks).
        `extra_active`: `0`/`False` = off; `1`/`True` = full RNPM pass-capped mix; `2` = low-LR tail R0+R1 mix.
        """
        mode = int(extra_active)
        if mode <= 0 or len(self._ex_doc_ids) == 0 or primary_kept_toks <= 0.0:
            return np.zeros(0, dtype=np.int64)

        eff_lens = (
            np.minimum(self._ex_lens, int(T)).astype(np.float64)
            if one_win_per_sess
            else self._ex_lens.astype(np.float64)
        )
        eff_lens = np.maximum(eff_lens, 1.0)
        mask_r01 = (self._ex_tiers == 0) | (self._ex_tiers == 1)
        mask_r2 = self._ex_tiers == 2

        if mode == 2:
            avail_r01 = float(eff_lens[mask_r01].sum())
            bud_r01 = min(0.50 * float(primary_kept_toks), avail_r01)
            bud_r2 = 0.0
        elif is_sub10:
            avail_r01 = float(eff_lens[mask_r01].sum())
            avail_r2 = float(eff_lens[mask_r2].sum())
            tot_target = min(1.35 * float(primary_kept_toks), avail_r01 + avail_r2)
            bud_r01 = min(tot_target, avail_r01)
            bud_r2 = max(0.0, tot_target - bud_r01)
        else:
            avail_r01 = float(eff_lens[mask_r01].sum())
            avail_r2 = float(eff_lens[mask_r2].sum())
            if int(epoch) <= 0:
                bud_r01 = min(0.35 * float(primary_kept_toks), avail_r01)
                bud_r2 = 0.0
            else:
                bud_r01 = min(0.50 * float(primary_kept_toks), avail_r01)
                bud_r2 = min(0.15 * float(primary_kept_toks), avail_r2)

        sel_r01 = self._pps_subset(mask_r01, bud_r01, eff_lens, epoch=epoch, salt=515101, dup_penalty=False)
        sel_r2 = self._pps_subset(mask_r2, bud_r2, eff_lens, epoch=epoch, salt=515102, dup_penalty=True)
        if len(sel_r01) and len(sel_r2):
            out = np.concatenate([sel_r01, sel_r2])
            out.sort()
            return out
        return np.sort(sel_r01) if len(sel_r01) else np.sort(sel_r2)

    def close(self):
        for _, p, f_log in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
                    try:
                        p.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        p.kill()
                        p.wait(timeout=1.0)
            except Exception:
                pass
            try:
                if not f_log.closed:
                    f_log.close()
            except Exception:
                pass
        self._procs.clear()


# ==============================================================================
# Standalone Background Worker Entrypoint (`CUDA_VISIBLE_DEVICES=""`, `python3 -I`)
# ==============================================================================
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
_RE_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_REPO2_B = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]+)"')
_RE_STUB_FWD_B = re.compile(
    rb'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:(\s*\{\s*\}\s*\}\s*</tool_call>)',
    re.DOTALL,
)
_RE_STUB_REV_B = re.compile(
    rb'<tool_call>(\s*\{\s*"arguments"\s*:\s*\{\s*\}\s*,\s*"name"\s*:\s*"([^"]+)"\s*\}\s*</tool_call>)',
    re.DOTALL,
)


def _iter_gz_lines(gz_path: str):
    try:
        import pyarrow as pa
        with pa.input_stream(gz_path, compression="gzip", buffer_size=16777216) as stream:
            rem = b""
            while True:
                buf = stream.read(8388608)
                if not buf:
                    if rem:
                        yield rem
                    break
                parts = (rem + buf).split(b"\n")
                rem = parts.pop()
                for ln in parts:
                    if ln:
                        yield ln
        return
    except Exception:
        pass

    with open(gz_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        rem = b""
        while True:
            chunk = fp.read(4194304)
            if not chunk:
                tail = dec.flush()
                data = rem + tail
                for ln in data.split(b"\n"):
                    if ln:
                        yield ln
                break
            while chunk:
                out = dec.decompress(chunk)
                if out:
                    parts = (rem + out).split(b"\n")
                    rem = parts.pop()
                    for ln in parts:
                        if ln:
                            yield ln
                if dec.eof:
                    chunk = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    chunk = b""


def _build_worker_tagger(ctok):
    from atomic_tagger import AtomicThinkMixin
    import model as M

    class _WorkerBaseTagger:
        def __init__(self, tok):
            self.pb = tok.pb
            self.pb_lens = tok.pb_lens
            self.sh_id = tok.token_to_id("<|start_header_id|>")
            self.eh_id = tok.token_to_id("<|end_header_id|>")
            self.eot_id = tok.token_to_id("<|eot_id|>")
            self.asst_ids = tok.encode("assistant")
            self.user_ids = tok.encode("user")
            self.sys_ids = tok.encode("system")
            _, _, canon_lut, _ = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
            self.canon_lut = canon_lut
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
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
            return True

    class _WorkerAtomicTagger(AtomicThinkMixin, _WorkerBaseTagger):
        pass

    return _WorkerAtomicTagger(ctok)


def _mask_stub_tool_calls_inplace(
    ids_no_eos: np.ndarray,
    c_arr: np.ndarray,
    pb: list,
    pb_lens: np.ndarray,
    stub_tools_bytes: set,
):
    """Token-exact loss mask (`cat = 1` -> `0.0x` under `ExtraRoleGate`) on schema-truncated empty-`{}` tool stubs.
    Scans ONLY contiguous `<tool_call>` token runs (`cat in {5, 6, 7}`), preserving `<tool_call>{"name": "<tool>", "arguments":`
    while masking the merged `' {}}'` + `'</tool_call>'` stub tokens so `P(' {"' | '"arguments":')` is never corrupted.
    """
    n = len(ids_no_eos)
    if n == 0 or not stub_tools_bytes:
        return
    tc_mask = (c_arr[:n] == 5) | (c_arr[:n] == 6) | (c_arr[:n] == 7)
    if not tc_mask.any():
        return
    padded = np.empty(n + 2, dtype=bool)
    padded[0] = False
    padded[1:-1] = tc_mask
    padded[-1] = False
    diffs = np.flatnonzero(padded[1:] != padded[:-1])
    for idx_d in range(0, len(diffs), 2):
        r_lo = int(diffs[idx_d])
        r_hi = int(diffs[idx_d + 1])
        run_ids = ids_no_eos[r_lo:r_hi]
        b_run = b"".join(map(pb.__getitem__, run_ids.tolist()))
        if b"{}" not in b_run and b"{" not in b_run:
            continue
        spans = []
        for m in _RE_STUB_FWD_B.finditer(b_run):
            if m.group(1) in stub_tools_bytes:
                spans.append(m.span(2))
        for m in _RE_STUB_REV_B.finditer(b_run):
            if m.group(2) in stub_tools_bytes:
                spans.append(m.span(1))
        if not spans:
            continue
        lens = pb_lens[run_ids]
        ends = np.cumsum(lens, dtype=np.int64)
        starts = ends - lens
        for s_b, e_b in spans:
            hit = (lens > 0) & (ends > s_b) & (starts < e_b)
            c_arr[r_lo:r_hi][hit] = 1


def _find_first_asst_worker(arr: np.ndarray, tagger) -> int:
    sh_id, eh_id, asst_ids = tagger.sh_id, tagger.eh_id, tagger.asst_ids
    rl = len(asst_ids)
    if sh_id is None or eh_id is None or rl == 0:
        return -1
    for p in np.flatnonzero(arr == sh_id):
        p = int(p)
        if p + 1 + rl < len(arr) and arr[p + 1] == asst_ids[0] and arr[p + 1 + rl] == eh_id:
            ok = True
            for k in range(1, rl):
                if arr[p + 1 + k] != asst_ids[k]:
                    ok = False
                    break
            if ok:
                return p
    return -1


def _compute_hashes_worker(arr_u16: np.ndarray, tagger):
    n_t = len(arr_u16)
    if n_t == 0:
        return np.uint64(0), np.uint64(0)
    head = arr_u16[: min(n_t, 4096)]
    end_u = _find_first_asst_worker(head, tagger)
    if end_u < 0 and n_t > 4096:
        head = arr_u16[: min(n_t, 32768)]
        end_u = _find_first_asst_worker(head, tagger)
    if end_u <= 0:
        eot_id = tagger.eot_id
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = (
                int(eots[1]) + 1
                if len(eots) >= 2
                else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            )
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u : min(len(head), end_u + 1024)] if end_u < len(head) else head[: min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def _run_worker_cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--worker-id", type=int, required=True)
    args = ap.parse_args()

    try:
        os.nice(10)
    except OSError:
        pass

    with open(args.manifest, "r", encoding="utf-8") as f:
        mf = json.load(f)

    w_id = int(args.worker_id)
    tasks = mf["worker_tasks"][w_id]
    if not tasks:
        return

    import model as M
    from bpe_buffer import worker_encoder

    ctok = M.CopyTikTok.load(mf["tok_path"])
    enc = worker_encoder(ctok)
    tagger = _build_worker_tagger(ctok)
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    res1_repos = set(mf["res1_repos"])
    res0_only_repos = set(mf["res0_only_repos"])
    all_train_repos = res1_repos | res0_only_repos
    hold_repos = set(mf["hold_repos"])
    excl_repos = set(mf["excl_repos"])
    hold_phs = {int(x) for x in mf["hold_phs"]}
    stub_tools_cfg = mf.get("stub_tools") or {}
    cat_shift = 10 if bool(mf.get("extra_role_gate", True)) else 0
    r2_keep_prob = float(mf["r2_keep_prob"])
    r2_thresh = int(round(max(0.0, min(1.0, r2_keep_prob)) * 0xFFFFFFFF))
    flush_docs = max(8, int(mf["flush_docs"]))
    max_docs = int(mf["max_docs_per_worker"])
    dom_cap_frac = float(mf.get("dom_lang_cap_frac", 0.72))
    per_task_cap = max(16, int(math.ceil(max_docs / max(1, len(tasks)))))
    tmp_dir = mf["tmp_dir"]
    extra_root = mf["extra_root"]

    shard_idx = 0
    tot_written = 0
    tok_buf, cat_buf = [], []
    lens_l, phs_l, shs_l, tiers_l, rh_l = [], [], [], [], []

    def _flush():
        nonlocal shard_idx
        if not lens_l or not os.path.isdir(tmp_dir):
            return
        stem = os.path.join(tmp_dir, f"rnpm_w{w_id}_s{shard_idx:04d}")
        with open(stem + ".u16", "wb") as f16:
            for a in tok_buf:
                f16.write(a.tobytes())
        with open(stem + ".u8", "wb") as f8:
            for c in cat_buf:
                f8.write(c.tobytes())
        np.savez(
            stem + ".npz",
            lens=np.asarray(lens_l, dtype=np.int64),
            phs=np.asarray(phs_l, dtype=np.uint64),
            shs=np.asarray(shs_l, dtype=np.uint64),
            tiers=np.asarray(tiers_l, dtype=np.uint8),
            repo_h=np.asarray(rh_l, dtype=np.uint64),
        )
        done_tmp = stem + f".done.tmp.{os.getpid()}"
        with open(done_tmp, "w", encoding="utf-8") as fd:
            fd.write("ok\n")
        os.replace(done_tmp, stem + ".done")
        tok_buf.clear()
        cat_buf.clear()
        lens_l.clear()
        phs_l.clear()
        shs_l.clear()
        tiers_l.clear()
        rh_l.clear()
        shard_idx += 1

    for task in tasks:
        if tot_written >= max_docs or not os.path.isdir(tmp_dir):
            break
        sub = task["sub"]
        mod = int(task.get("mod", 1))
        rem = int(task.get("rem", 0))
        gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz_path):
            continue

        stub_list = stub_tools_cfg.get(sub) or []
        stub_tools_str = [str(t) for t in stub_list]
        stub_tools_bytes = {s.encode("utf-8") for s in stub_tools_str}

        res1_seen = 0
        task_written = 0
        dom_written = 0
        dom_cap = max(1, int(round(per_task_cap * dom_cap_frac))) if (dom_cap_frac < 0.999 and per_task_cap >= 64) else per_task_cap
        lang_probe_n = 0
        lang_probe_counts = {}
        dom_lang_b = None
        for ln in _iter_gz_lines(gz_path):
            if tot_written >= max_docs or task_written >= per_task_cap or not os.path.isdir(tmp_dir):
                break
            p_txt = ln.find(b'"text":')
            hdr = ln[:p_txt] if (0 < p_txt <= 2048) else ln[:2048]
            mr = _RE_RES_B.search(hdr)
            if not mr or mr.group(1) not in (b"1", b"true"):
                continue
            cur_res1_idx = res1_seen
            res1_seen += 1
            if mod > 1 and (cur_res1_idx % mod) != rem:
                continue

            # Runtime prefix-dominant language detection (`README.md` §1.2: zero hardcoded language names).
            # Prevents front-sorted dominant-language prefixes from exhausting `per_task_cap` before minority tails.
            ml = _RE_LANG_B.search(hdr)
            lang_b = ml.group(1).strip().lower() if ml else b""
            if lang_probe_n < 64:
                lang_probe_n += 1
                if lang_b:
                    lang_probe_counts[lang_b] = lang_probe_counts.get(lang_b, 0) + 1
                if lang_probe_n == 64 and dom_cap < per_task_cap and lang_probe_counts:
                    top_lb, top_cnt = max(lang_probe_counts.items(), key=lambda kv: kv[1])
                    if top_cnt >= 54:
                        dom_lang_b = top_lb
            if dom_lang_b is not None and lang_b == dom_lang_b and dom_written >= dom_cap:
                continue
            is_minority_tail = (dom_lang_b is not None) and bool(lang_b) and (lang_b != dom_lang_b)

            mk = _RE_REPO_B.search(hdr)
            if mk:
                rk = canon_repo_key(mk.group(1).decode("utf-8", "ignore"))
            else:
                mk2 = _RE_REPO2_B.search(hdr)
                rk = canon_repo_key(mk2.group(1).decode("utf-8", "ignore")) if mk2 else ""
            if rk and (rk in hold_repos or rk in excl_repos):
                continue

            # Fast pre-JSON tier rejection for R2 when header already carries `rk` (minority-tail languages bypass R2 thinning)
            if rk:
                if rk not in all_train_repos:
                    tier = 0
                elif rk in res0_only_repos:
                    tier = 1
                else:
                    tier = 2
                    if r2_thresh < 0xFFFFFFFF and not is_minority_tail:
                        hv = int.from_bytes(hashlib.blake2b(hdr[: min(len(hdr), 256)], digest_size=4).digest(), "little")
                        if hv > r2_thresh:
                            continue
            else:
                tier = -1

            try:
                obj = json.loads(ln)
            except Exception:
                continue
            txt = obj.get("text")
            if not isinstance(txt, str) or len(txt) < 128:
                continue
            if "<think>" not in txt or "<tool_call>" not in txt:
                continue

            if not rk:
                rk = extract_repo_key_from_text(txt)
                if not rk or rk in hold_repos or rk in excl_repos:
                    continue
                if rk not in all_train_repos:
                    tier = 0
                elif rk in res0_only_repos:
                    tier = 1
                else:
                    tier = 2
                    if r2_thresh < 0xFFFFFFFF and not is_minority_tail:
                        hv = int.from_bytes(hashlib.blake2b(rk.encode("utf-8") + hdr[:128], digest_size=4).digest(), "little")
                        if hv > r2_thresh:
                            continue

            ids_raw = enc(txt)
            n_raw = len(ids_raw)
            if n_raw < 16:
                continue
            need_bos = int(ids_raw[0]) != bos_id
            need_eos = int(ids_raw[-1]) != eos_id
            n_tot = n_raw + int(need_bos) + int(need_eos)
            arr = np.empty(n_tot, dtype=np.uint16)
            pos = 0
            if need_bos:
                arr[0] = bos_id
                pos = 1
            arr[pos : pos + n_raw] = ids_raw
            pos += n_raw
            if need_eos:
                arr[pos] = eos_id

            ph, sh = _compute_hashes_worker(arr, tagger)
            if int(ph) in hold_phs:
                continue

            ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_tot)
            if stub_tools_bytes and any(f'"{t}"' in txt for t in stub_tools_str):
                _mask_stub_tool_calls_inplace(ids_no_eos, c_arr, tagger.pb, tagger.pb_lens, stub_tools_bytes)
            if cat_shift > 0:
                c_arr = c_arr + np.uint8(cat_shift)

            rh64 = int.from_bytes(hashlib.blake2b(rk.encode("utf-8"), digest_size=8).digest(), "little") or 1

            tok_buf.append(arr)
            cat_buf.append(c_arr)
            lens_l.append(n_tot)
            phs_l.append(ph)
            shs_l.append(sh)
            tiers_l.append(tier)
            rh_l.append(np.uint64(rh64))
            tot_written += 1
            task_written += 1
            if dom_lang_b is None or not lang_b or lang_b == dom_lang_b:
                dom_written += 1

            if len(lens_l) >= flush_docs:
                _flush()

    _flush()
    print(f"[rnpm_worker:{w_id}] done docs={tot_written} shards={shard_idx}", flush=True)


if __name__ == "__main__":
    _run_worker_cli()
