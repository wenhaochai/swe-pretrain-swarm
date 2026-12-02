"""Zero-GPU-idle parallel /data/train/extra/ streaming tokenizer & two-stage in-distribution annealing pool.

Tailored for MHGAU 9-category ToolArgsTokenTagger (`cat=9` orphan damping, `_pad_tail_2048` FA3 tail pad).
Disk-tmp backed (`tempfile.gettempdir()`, NEVER `/dev/shm`) to prevent Slurm N8 cgroup tmpfs RAM OOM.

Modes:
  - "a_only" (60m runs): 8-way parallel sharding of `extra/a` (<private> 100%-Python resolved OpenHands tokens).
    Finishes in ~15s in background while GPUs train Step 1; only ~3.8 GB on disk tmp; zero multi-lang shift.
  - "ab_anneal" (6h runs): Curated 100%-<think> resolved=1 OpenHands shards ONLY (`a` Tier-R0 <private> new repos +
    `b3` Tier-R1 412 multilingual res0-rescued repos + `b4`/`b1` lowest-KL OpenHands twins; `b2`/`b5` EXCLUDED),
    with canonicalized `holdout_repos` leak guard and smooth linear WSD cooldown to 100% `/data/train` (`p_extra -> 0.0`).
"""
import atexit
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist


_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `/data/train` paths (`path:org__repo__1.0`), meta (`org/repo`), and extra (`org_repo`)."""
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("/", "_").replace("__", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


# Format: (tag, subset_name, group, resolved_only, line_mod, line_rem, weight_mult[, spec_max_toks])
SPECS_A_ONLY = [
    (f"a_{i}", "a", "a", True, 8, i, 1.0, 0) for i in range(8)
]

# 16 rank-balanced (2/rank across world=8) curated 100%-<think> resolved=1 shards (`b2`/`b5`/`c10` excluded: 0% <think>):
#   - Spec 1 per rank (0..7, fast mount in ~20-32s): `a` (<private> novel SWE repos) + `b3` (412 multilingual res0-rescued repos, 2.2x)
#     + `b4` (#1 chr4KL=0.96, 1.6x).
#   - Spec 2 per rank (8..15, mounts in ~45-75s): `OpenHandsNorm(c8, c12, c11)` (`c8` 75% multilingual from byte 0, 1.8x;
#     `c12`/`c11` lmod=4 full-file stride across Python + multilingual tail) + `b1` (lmod=4 full-file stride, 0.7x).
SPECS_AB_ANNEAL = [
    ("a_0",   "a",   "a", True, 4, 0, 1.0, 0),
    ("a_1",   "a",   "a", True, 4, 1, 1.0, 0),
    ("a_2",   "a",   "a", True, 4, 2, 1.0, 0),
    ("a_3",   "a",   "a", True, 4, 3, 1.0, 0),
    ("b3_0",  "b3",  "b", True, 2, 0, 2.2, 0),
    ("b3_1",  "b3",  "b", True, 2, 1, 2.2, 0),
    ("b4_0",  "b4",  "b", True, 2, 0, 1.6, 0),
    ("b4_1",  "b4",  "b", True, 2, 1, 1.6, 0),
    ("c8_0",  "c8",  "b", True, 2, 0, 1.8, 500_000_000),
    ("c8_1",  "c8",  "b", True, 2, 1, 1.8, 500_000_000),
    ("c12_0", "c12", "b", True, 4, 0, 1.3, 450_000_000),
    ("c12_2", "c12", "b", True, 4, 2, 1.3, 450_000_000),
    ("c11_1", "c11", "b", True, 4, 1, 1.1, 400_000_000),
    ("c11_3", "c11", "b", True, 4, 3, 1.1, 400_000_000),
    ("b1_0",  "b1",  "b", True, 4, 0, 0.7, 450_000_000),
    ("b1_2",  "b1",  "b", True, 4, 2, 0.7, 450_000_000),
]


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        ids[pos] = eos_id
        for p in range(pos + 2048, T, 2048):
            ids[p] = eos_id


_WORKER_SCRIPT = r"""
import gzip, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

code_dir = sys.argv[1]
extra_root = sys.argv[2]
out_dir = sys.argv[3]
ctok_json = sys.argv[4]
specs_json = sys.argv[5]
enc_threads = int(sys.argv[6])
max_docs = int(sys.argv[7])
max_toks_per_shard = int(sys.argv[8])
hold_repos_json = sys.argv[9] if len(sys.argv) > 9 else ""

sys.path.insert(0, code_dir)
try:
    os.nice(10)
except Exception:
    pass

import mhgau_model as M
import train_mhgau as TR

ctok = M.CopyTikTok.load(ctok_json)
tagger = TR.ToolArgsTokenTagger(ctok)
bos_id = int(ctok.bos_id)
eos_id = int(ctok.eos_id)
pb = ctok.pb
sys_hdr = getattr(M, "SYSTEM_HEADER", "<|start_header_id|>system<|end_header_id|>")
train_sys_block = ""
if getattr(ctok, "system_bodies", None):
    primary_body = max(ctok.system_bodies.keys(), key=len)
    train_sys_block = sys_hdr + primary_body + "<|eot_id|>"
specs = json.loads(specs_json)

holdout_repos = set()
if hold_repos_json and os.path.isfile(hold_repos_json):
    try:
        with open(hold_repos_json, "r", encoding="utf-8") as fh:
            holdout_repos = set(json.load(fh))
    except Exception:
        holdout_repos = set()

_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")


def _canon_repo(s: str) -> str:
    if not s:
        return ""
    s = str(s).strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("/", "_").replace("__", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s.strip("_")


def _is_resolved_fast(line: bytes) -> bool:
    hdr = line[:420]
    return (
        b'"resolved": 1' in hdr
        or b'"resolved":1' in hdr
        or b'"resolved": true' in hdr
        or b'"resolved":true' in hdr
    )


def _iter_lines(gz_path: str):
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen(
            [gz_bin, "-dc", gz_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        try:
            for line in p.stdout:
                yield line
            p.wait()
            return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    with gzip.open(gz_path, "rb") as f:
        for line in f:
            yield line


def _mask_empty_arg_spans(ids_arr: np.ndarray, cats_u8: np.ndarray) -> int:
    is_arg = (cats_u8 == 6) | (cats_u8 == 7)
    if not np.any(is_arg):
        return 0
    idx = np.flatnonzero(is_arg)
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    masked = 0
    s_i = 0
    n_ix = len(idx)
    for sp in list(splits) + [n_ix]:
        r_lo = int(idx[s_i])
        r_hi = int(idx[sp - 1]) + 1
        s_i = sp
        if (r_hi - r_lo) <= 4:
            raw = b"".join(pb[int(t)] for t in ids_arr[r_lo:r_hi]).strip()
            if raw in (b"{}", b"{", b"}"):
                cats_u8[r_lo:r_hi] = 5
                masked += (r_hi - r_lo)
    return masked


def _normalize_extra_text(tx: str, sub: str, rk: str) -> str:
    if tx.startswith("<|begin_of_text|>"):
        tx = tx[17:]
    if tx.endswith("<|end_of_text|>"):
        tx = tx[:-15]
    if train_sys_block and sub in ("a", "c8", "c11", "c12") and tx.startswith(sys_hdr):
        end_sys = tx.find("<|eot_id|>", len(sys_hdr), len(sys_hdr) + 32780)
        if end_sys >= 0:
            tx = train_sys_block + tx[end_sys + 10:]
    if sub in ("c8", "c11", "c12"):
        if '"name": "bash"' in tx:
            tx = tx.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
            tx = tx.replace('<tool_call>{"name": "bash", ', '<tool_call>{"name": "execute_bash", ')
        if '"name": "submit"' in tx:
            tx = tx.replace('<tool_call>\n{"name": "submit", ', '<tool_call>\n{"name": "finish", ')
            tx = tx.replace('<tool_call>{"name": "submit", ', '<tool_call>{"name": "finish", ')
        if "<tool_response>OBSERVATION:\n" in tx:
            tx = tx.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
        if rk and "/testbed" in tx:
            ws_slug = rk.replace("_", "__", 1)
            tx = tx.replace("/testbed", f"/workspace/{ws_slug}__1.0")
    return tx


def _encode_and_tag(item):
    tx, sub, rk = item
    tx = _normalize_extra_text(tx, sub, rk)
    ids_list = ctok.encode(tx)
    if len(ids_list) < 64:
        return None
    n = len(ids_list) + 2
    ids_i32 = np.empty(n, dtype=np.int32)
    ids_i32[0] = bos_id
    ids_i32[1:-1] = ids_list
    ids_i32[-1] = eos_id
    cats_u8 = tagger.tag_session_slice(ids_i32, 0, n)
    masked_empty = _mask_empty_arg_spans(ids_i32, cats_u8)
    return ids_i32.astype(np.uint16), cats_u8, masked_empty


def _run_spec(spec):
    spec_cap = 0
    if len(spec) >= 8:
        tag, sub, grp, res_only, lmod, lrem, wmult, spec_cap = spec[:8]
    elif len(spec) >= 7:
        tag, sub, grp, res_only, lmod, lrem, wmult = spec[:7]
    else:
        tag, sub, grp, res_only, lmod, lrem = spec[:6]
        wmult = 1.0
    eff_max_toks = int(max_toks_per_shard) if int(max_toks_per_shard) > 0 else int(spec_cap)
    gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
    if not os.path.isfile(gz_path):
        return
    t0 = time.perf_counter()
    toks_tmp = os.path.join(out_dir, f"{tag}.toks.u16.tmp")
    cats_tmp = os.path.join(out_dir, f"{tag}.cats.u8.tmp")
    offs_tmp = os.path.join(out_dir, f"{tag}.offs.i64.tmp")
    toks_fin = os.path.join(out_dir, f"{tag}.toks.u16")
    cats_fin = os.path.join(out_dir, f"{tag}.cats.u8")
    offs_fin = os.path.join(out_dir, f"{tag}.offs.i64")
    ready_tmp = os.path.join(out_dir, f"{tag}.ready.tmp")
    ready_fin = os.path.join(out_dir, f"{tag}.ready")

    n_docs = 0
    n_toks = 0
    n_skip_hold = 0
    n_skip_nothink = 0
    n_empty_masked = 0
    offs = []
    batch_items = []
    bs = max(8, enc_threads * 4)

    try:
        pool = ThreadPoolExecutor(max_workers=max(1, enc_threads))
        try:
            with open(toks_tmp, "wb") as ft, open(cats_tmp, "wb") as fc:
                def _flush(items):
                    nonlocal n_docs, n_toks, n_empty_masked
                    if not items:
                        return
                    for res in pool.map(_encode_and_tag, items):
                        if res is None:
                            continue
                        ids_u16, cats_u8, m_emp = res
                        L = int(len(ids_u16))
                        if eff_max_toks > 0 and (n_toks + L) > eff_max_toks and n_docs > 0:
                            break
                        ft.write(ids_u16.tobytes())
                        fc.write(cats_u8.tobytes())
                        offs.append((n_toks, n_toks + L))
                        n_toks += L
                        n_docs += 1
                        n_empty_masked += int(m_emp)

                for lidx, line in enumerate(_iter_lines(gz_path)):
                    if lmod > 1 and (lidx % lmod) != lrem:
                        continue
                    if res_only and not _is_resolved_fast(line):
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    if res_only and obj.get("resolved") not in (1, True):
                        continue
                    rk = _canon_repo(obj.get("repo_key") or obj.get("repo") or "")
                    if holdout_repos and rk and rk in holdout_repos:
                        n_skip_hold += 1
                        continue
                    tx = obj.get("text")
                    if not tx or len(tx) < 256:
                        continue
                    if "<think>" not in tx:
                        n_skip_nothink += 1
                        continue
                    batch_items.append((tx, sub, rk))
                    if len(batch_items) >= bs:
                        _flush(batch_items)
                        batch_items.clear()
                        if max_docs > 0 and n_docs >= max_docs:
                            break
                        if eff_max_toks > 0 and n_toks >= eff_max_toks:
                            break
                if batch_items and (max_docs <= 0 or n_docs < max_docs) and (eff_max_toks <= 0 or n_toks < eff_max_toks):
                    _flush(batch_items)
                    batch_items.clear()
        finally:
            pool.shutdown(wait=True)

        if n_docs > 0 and n_toks > 0:
            offs_arr = np.asarray(offs, dtype=np.int64)
            with open(offs_tmp, "wb") as fo:
                fo.write(offs_arr.tobytes())
            os.replace(toks_tmp, toks_fin)
            os.replace(cats_tmp, cats_fin)
            os.replace(offs_tmp, offs_fin)
            meta = {
                "tag": tag,
                "subset": sub,
                "group": grp,
                "weight_mult": float(wmult),
                "n_docs": int(n_docs),
                "n_toks": int(n_toks),
                "n_skip_hold": int(n_skip_hold),
                "n_skip_nothink": int(n_skip_nothink),
                "n_empty_masked": int(n_empty_masked),
                "wall_s": round(time.perf_counter() - t0, 2),
            }
            with open(ready_tmp, "w", encoding="utf-8") as fr:
                json.dump(meta, fr)
            os.replace(ready_tmp, ready_fin)
    except Exception as e:
        sys.stderr.write(f"[extra_worker:{tag}] error: {e}\n")
        sys.stderr.flush()
        for p in (toks_tmp, cats_tmp, offs_tmp, ready_tmp):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except Exception:
                pass


for _sp in specs:
    _run_spec(_sp)
"""


class ExtraCorpusPool:
    """Thread-safe, DDP-synchronized pool of asynchronously tokenized /data/train/extra/ shards."""

    def __init__(
        self,
        extra_root: str,
        ctok,
        rank: int,
        world: int,
        use_ddp: bool,
        device: torch.device,
        bos_id: int,
        eos_id: int,
        enabled: bool = True,
        mode: str = "a_only",
        s1_probs: Tuple[float, float, float] = (0.40, 0.22, 0.38),
        s2_probs: Tuple[float, float, float] = (1.00, 0.00, 0.00),
        anneal_start: float = 0.60,
        anneal_end: float = 0.80,
        holdout_repos: Optional[Iterable[str]] = None,
        enc_threads: int = 4,
        max_docs_per_shard: int = 0,
        max_toks_per_shard: int = 0,
        log_fn=None,
    ):
        self.extra_root = str(extra_root)
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.device = device
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.mode = str(mode)
        self.s1_probs = tuple(float(x) for x in s1_probs)
        self.s2_probs = tuple(float(x) for x in s2_probs)
        self.anneal_start = float(anneal_start)
        self.anneal_end = float(anneal_end)
        self.holdout_repos = sorted({canon_repo_key(r) for r in (holdout_repos or ()) if canon_repo_key(r)})
        self.log_fn = log_fn

        self._lock = threading.Lock()
        self._mounted: Dict[str, dict] = {}
        self._groups: Dict[str, List[dict]] = {"a": [], "b": []}
        self._group_weights: Dict[str, np.ndarray] = {}
        self._cached_probs: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._cur_frac: float = 0.0
        self._procs: List[subprocess.Popen] = []
        self.out_dir: Optional[str] = None
        self.specs = []
        self.enabled = False
        self._bins_served = {"a": 0, "b": 0}

        if not enabled or not os.path.isdir(self.extra_root):
            return

        base_specs = SPECS_AB_ANNEAL if self.mode == "ab_anneal" else SPECS_A_ONLY
        avail_specs = [
            sp for sp in base_specs
            if os.path.isfile(os.path.join(self.extra_root, sp[1], "sessions.jsonl.gz"))
        ]
        if not avail_specs:
            return
        self.specs = avail_specs
        self.enabled = True

        # Shared directory strictly on disk (/tmp, NOT /dev/shm -> avoids Slurm N8 cgroup RAM OOM)
        base_root = tempfile.gettempdir()
        dir_pkg = [None]
        if self.rank == 0:
            try:
                d = tempfile.mkdtemp(prefix="nanotb_extra_", dir=base_root)
                ctok_path = os.path.join(d, "ctok.json")
                ctok.save(ctok_path)
                hold_path = os.path.join(d, "holdout_repos.json")
                with open(hold_path, "w", encoding="utf-8") as fh:
                    json.dump(self.holdout_repos, fh)
                dir_pkg[0] = d
            except Exception:
                traceback.print_exc()
                dir_pkg[0] = None
        if self.use_ddp:
            dist.broadcast_object_list(dir_pkg, src=0)
        self.out_dir = dir_pkg[0]
        if not self.out_dir:
            self.enabled = False
            return

        my_specs = [sp for idx, sp in enumerate(self.specs) if (idx % self.world) == self.rank]
        if my_specs:
            code_dir = os.path.dirname(os.path.abspath(__file__))
            ctok_path = os.path.join(self.out_dir, "ctok.json")
            hold_path = os.path.join(self.out_dir, "holdout_repos.json")
            env = dict(os.environ)
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["TOKENIZERS_PARALLELISM"] = "false"
            proc = subprocess.Popen(
                [
                    sys.executable, "-u", "-c", _WORKER_SCRIPT,
                    code_dir,
                    self.extra_root,
                    self.out_dir,
                    ctok_path,
                    json.dumps(my_specs),
                    str(max(1, int(enc_threads))),
                    str(max(0, int(max_docs_per_shard))),
                    str(max(0, int(max_toks_per_shard))),
                    hold_path,
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=sys.stderr,
            )
            self._procs.append(proc)

        if self.rank == 0 and self.log_fn:
            self.log_fn(
                f"[extra] async workers launched mode={self.mode} ({len(self.specs)} shards across world={self.world}) "
                f"dir={self.out_dir} s1={self.s1_probs} s2={self.s2_probs} "
                f"anneal=[{self.anneal_start:.2f},{self.anneal_end:.2f}] holdout_repos={len(self.holdout_repos)}"
            )
        atexit.register(self.stop_and_cleanup)

    def _recompute_probs_locked(self):
        has_a = len(self._groups["a"]) > 0
        has_b = len(self._groups["b"]) > 0
        if not has_a and not has_b:
            self._cached_probs = (1.0, 0.0, 0.0)
            return
        if self._cur_frac <= self.anneal_start:
            pt, pa, pb = self.s1_probs
        elif self.anneal_end <= self.anneal_start or self._cur_frac >= self.anneal_end:
            pt, pa, pb = self.s2_probs
        else:
            alpha = (self._cur_frac - self.anneal_start) / max(1e-6, self.anneal_end - self.anneal_start)
            pt = self.s1_probs[0] + alpha * (self.s2_probs[0] - self.s1_probs[0])
            pa = self.s1_probs[1] + alpha * (self.s2_probs[1] - self.s1_probs[1])
            pb = self.s1_probs[2] + alpha * (self.s2_probs[2] - self.s1_probs[2])
        if not has_a:
            pa = 0.0
        if not has_b:
            pb = 0.0
        s = pt + pa + pb
        self._cached_probs = (pt / s, pa / s, pb / s) if s > 0.0 else (1.0, 0.0, 0.0)

    def set_frac(self, frac: float):
        with self._lock:
            self._cur_frac = float(frac)
            self._recompute_probs_locked()

    def mix_probs(self) -> Tuple[float, float, float]:
        if not self.enabled:
            return (1.0, 0.0, 0.0)
        return self._cached_probs

    def poll_ready(self) -> Tuple[int, int]:
        """Synchronize ready shards across all ranks via MIN all_reduce; returns (n_a_shards, n_b_shards)."""
        if not self.enabled or not self.out_dir:
            return 0, 0
        local_ready = [
            1 if os.path.isfile(os.path.join(self.out_dir, f"{sp[0]}.ready")) else 0
            for sp in self.specs
        ]
        if self.use_ddp:
            t = torch.tensor(local_ready, dtype=torch.int32, device=self.device)
            dist.all_reduce(t, op=dist.ReduceOp.MIN)
            global_ready = t.tolist()
        else:
            global_ready = local_ready

        newly = []
        for idx, is_r in enumerate(global_ready):
            if not is_r:
                continue
            tag = self.specs[idx][0]
            if tag in self._mounted:
                continue
            try:
                ready_p = os.path.join(self.out_dir, f"{tag}.ready")
                with open(ready_p, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                n_docs = int(meta["n_docs"])
                n_toks = int(meta["n_toks"])
                if n_docs <= 0 or n_toks <= 0:
                    continue
                toks_mm = np.memmap(os.path.join(self.out_dir, f"{tag}.toks.u16"), dtype=np.uint16, mode="r", shape=(n_toks,))
                cats_mm = np.memmap(os.path.join(self.out_dir, f"{tag}.cats.u8"), dtype=np.uint8, mode="r", shape=(n_toks,))
                offs_mm = np.memmap(os.path.join(self.out_dir, f"{tag}.offs.i64"), dtype=np.int64, mode="r", shape=(n_docs, 2))
                newly.append({
                    "tag": tag,
                    "group": str(meta["group"]),
                    "weight_mult": float(meta.get("weight_mult", 1.0)),
                    "n_docs": n_docs,
                    "n_toks": n_toks,
                    "n_skip_hold": int(meta.get("n_skip_hold", 0)),
                    "n_skip_nothink": int(meta.get("n_skip_nothink", 0)),
                    "n_empty_masked": int(meta.get("n_empty_masked", 0)),
                    "wall_s": float(meta.get("wall_s", 0.0)),
                    "toks": toks_mm,
                    "cats": cats_mm,
                    "offs": offs_mm,
                })
            except Exception as e:
                if self.rank == 0 and self.log_fn:
                    self.log_fn(f"[extra] mount failed for {tag}: {e}")

        if newly:
            with self._lock:
                for entry in newly:
                    self._mounted[entry["tag"]] = entry
                    self._groups[entry["group"]].append(entry)
                for g in ("a", "b"):
                    if self._groups[g]:
                        w = np.asarray(
                            [float(e["n_toks"]) * max(0.01, float(e.get("weight_mult", 1.0))) for e in self._groups[g]],
                            dtype=np.float64,
                        )
                        w /= max(1.0, w.sum())
                        self._group_weights[g] = w
                self._recompute_probs_locked()
            if self.rank == 0 and self.log_fn:
                tot_a = sum(e["n_toks"] for e in self._groups["a"]) / 1e9
                tot_b = sum(e["n_toks"] for e in self._groups["b"]) / 1e9
                tot_sh = sum(e.get("n_skip_hold", 0) for e in self._mounted.values())
                tags_s = ", ".join(f"{e['tag']}({e['n_docs']}d/{e['n_toks']/1e6:.1f}M/{e['wall_s']:.0f}s)" for e in newly)
                self.log_fn(
                    f"[extra] mounted {tags_s} | pool totals: A={tot_a:.2f}B B={tot_b:.2f}B "
                    f"skip_hold={tot_sh} probs={tuple(round(x, 3) for x in self._cached_probs)}"
                )

        return len(self._groups["a"]), len(self._groups["b"])

    def sample_bin(
        self,
        group: str,
        T: int,
        rng: np.random.Generator,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble a packed T-token bin `(ids_1d, cats_1d, elig_1d)` matching MHGAU `assemble_and_tag_bin_fast`."""
        with self._lock:
            shards = list(self._groups.get(group, ()))
            weights = self._group_weights.get(group, None)
        if not shards:
            return None

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0
        tries = 0
        while pos < T and tries < 24:
            tries += 1
            si = int(rng.choice(len(shards), p=weights)) if (weights is not None and len(shards) > 1) else 0
            sh = shards[si]
            di = int(rng.integers(0, sh["n_docs"]))
            lo, hi = int(sh["offs"][di, 0]), int(sh["offs"][di, 1])
            dlen = hi - lo
            if dlen < 32:
                continue
            rem = T - pos
            if dlen <= rem:
                ids[pos:pos + dlen] = sh["toks"][lo:hi]
                cats[pos:pos + dlen] = sh["cats"][lo:hi]
                elig[pos:pos + dlen] = True
                pos += dlen
            else:
                if pos == 0 and rng.random() < 0.30:
                    off = 0
                else:
                    off = int(rng.integers(0, dlen - rem + 1))
                slo = lo + off
                shi = slo + rem
                ids[pos:T] = sh["toks"][slo:shi]
                wf = min(128, rem) if off > 0 else 0
                if wf < rem:
                    elig[pos + wf:T] = True
                    if orphan_damp and off > 0 and orphan_prefix > wf:
                        c_seg = np.array(sh["cats"][slo + wf:shi], dtype=np.uint8, copy=True)
                        damp_end = min(len(c_seg), int(orphan_prefix) - wf)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 7] = 9  # EXACT MHGAU orphan_copy category=9
                        cats[pos + wf:T] = c_seg
                    else:
                        cats[pos + wf:T] = sh["cats"][slo + wf:shi]
                pos = T
        if pos == 0:
            return None
        _pad_tail_2048(ids, pos, T, self.eos_id)
        self._bins_served[group] = self._bins_served.get(group, 0) + 1
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "a_shards": len(self._groups["a"]),
                "b_shards": len(self._groups["b"]),
                "a_toks_B": round(sum(e["n_toks"] for e in self._groups["a"]) / 1e9, 3),
                "b_toks_B": round(sum(e["n_toks"] for e in self._groups["b"]) / 1e9, 3),
                "s1_probs": list(self.s1_probs),
                "s2_probs": list(self.s2_probs),
                "anneal_start": self.anneal_start,
                "anneal_end": self.anneal_end,
                "holdout_repos_guarded": len(self.holdout_repos),
                "skip_hold_total": int(sum(e.get("n_skip_hold", 0) for e in self._mounted.values())),
                "skip_nothink_total": int(sum(e.get("n_skip_nothink", 0) for e in self._mounted.values())),
                "empty_masked_total": int(sum(e.get("n_empty_masked", 0) for e in self._mounted.values())),
                "bins_served_local": dict(self._bins_served),
            }

    def stop_and_cleanup(self):
        for p in self._procs:
            try:
                if p.poll() is None:
                    p.terminate()
                    p.wait(timeout=3.0)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self._procs.clear()
        with self._lock:
            self._mounted.clear()
            self._groups = {"a": [], "b": []}
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None
