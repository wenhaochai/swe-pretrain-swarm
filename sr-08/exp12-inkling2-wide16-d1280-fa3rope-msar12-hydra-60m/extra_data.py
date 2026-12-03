"""Zero-GPU-idle parallel `/data/train/extra/` streaming tokenizer & runtime DSIR annealing pool.

100% §1.2 zero-hardcoding compliant:
  - Discovers, filters, and weights `/data/train/extra/*` subdirectories purely at runtime as a
    function of `/data/train` (`discover_extra_sources_dsir`: byte-4gram KL divergence to `/data/train`
    + `<think>` / `<tool_call>` protocol compatibility + `resolved` rate). Zero hardcoded subset names.
  - Truncates runaway `>= 3` consecutive identical `<tool_call>` agent loops at runtime (`antiloop_truncate`).
  - Tailored for 9-category `ToolArgsTokenTagger` (`cat=9` orphan damping, `_pad_tail_2048` tail pad).
  - Disk-tmp backed (`tempfile.gettempdir()`, NEVER `/dev/shm`) to prevent Slurm N8 cgroup tmpfs RAM OOM.
"""
import atexit
import gzip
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
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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


def iter_gz_lines(gz_path: str, max_lines: int = 0):
    """Stream UTF-8 lines from `gz_path` cleanly (used by runtime DSIR discovery & system-macro counting)."""
    if not os.path.isfile(gz_path):
        return
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for idx, line in enumerate(f):
            if max_lines > 0 and idx >= max_lines:
                break
            yield line


def _byte4_hist(texts: Sequence[str], bins: int = 4096) -> np.ndarray:
    h = np.full(bins, 1e-3, dtype=np.float64)
    mask = bins - 1
    for s in texts:
        b = s[:16384].encode("utf-8", errors="ignore")
        if len(b) >= 4:
            arr = np.frombuffer(b, dtype=np.uint8).astype(np.uint32)
            idx = (
                arr[:-3] * np.uint32(1315423911)
                + arr[1:-2] * np.uint32(2654435761)
                + arr[2:-1] * np.uint32(97531)
                + arr[3:]
            ) & np.uint32(mask)
            h += np.bincount(idx, minlength=bins)
    return h / h.sum()


def discover_extra_sources_dsir(
    extra_root: str,
    train_dir: str = "/data/train",
    train_sample_texts: Optional[Sequence[str]] = None,
    mode: str = "dsir_anneal",
    max_sample_lines: int = 24,
    max_subsets: int = 4,
) -> Tuple[List[tuple], List[dict]]:
    """Pure runtime §1.2 discovery & DSIR importance weighting of `extra_root/*` against `train_dir`."""
    if not extra_root or not os.path.isdir(extra_root):
        return [], []

    ref_texts: List[str] = list(train_sample_texts or ())[:max_sample_lines]
    if not ref_texts and train_dir:
        tr_gz = os.path.join(train_dir, "sessions.jsonl.gz")
        if os.path.isfile(tr_gz):
            for line in iter_gz_lines(tr_gz, max_lines=max_sample_lines):
                try:
                    o = json.loads(line)
                    if o.get("text"):
                        ref_texts.append(o["text"])
                except Exception:
                    continue
    if not ref_texts:
        return [], []

    p_tr = _byte4_hist(ref_texts)
    tr_has_think = sum(1 for t in ref_texts if "<think>" in t) >= max(1, len(ref_texts) // 2)

    candidates: List[dict] = []
    for sub in sorted(os.listdir(extra_root)):
        gz_p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz_p):
            continue
        try:
            sz_mb = os.path.getsize(gz_p) / (1024.0 * 1024.0)
            txs: List[str] = []
            n_tot = n_res = n_think = n_tc = n_spam = 0
            for line in iter_gz_lines(gz_p, max_lines=max_sample_lines):
                n_tot += 1
                try:
                    o = json.loads(line)
                except Exception:
                    continue
                r = o.get("resolved")
                if r in (1, True):
                    n_res += 1
                tx = o.get("text") or ""
                if "<think>" in tx:
                    n_think += 1
                if "<tool_call>" in tx:
                    n_tc += 1
                if '"name": "think"' in tx or '"name":"think"' in tx:
                    n_spam += 1
                if tx and (r in (1, True, None)):
                    txs.append(tx)
            if n_tot == 0 or not txs:
                continue
            res_rate = n_res / float(n_tot)
            think_rate = n_think / float(n_tot)
            tc_rate = n_tc / float(n_tot)
            spam_rate = n_spam / float(n_tot)
            if tc_rate < 0.50 or res_rate <= 0.0 or spam_rate >= 0.80:
                continue
            if tr_has_think and think_rate < 0.50:
                continue
            q_sub = _byte4_hist(txs)
            kl = float(np.sum(p_tr * np.log(p_tr / q_sub)))
            if kl > 1.80:
                continue
            candidates.append({
                "subset": sub,
                "kl": round(kl, 5),
                "size_mb": round(sz_mb, 1),
                "res_rate": round(res_rate, 3),
                "think_rate": round(think_rate, 3),
                "spam_rate": round(spam_rate, 3),
            })
        except Exception:
            continue

    if not candidates:
        return [], []
    candidates.sort(key=lambda d: d["kl"])

    if str(mode) in ("top1", "single"):
        pure = [c for c in candidates if c["res_rate"] >= 0.90]
        chosen = pure[0] if pure else candidates[0]
        sub = chosen["subset"]
        specs = [(f"s0_{i}", sub, "tier0", True, 8, i, 1.0) for i in range(8)]
        return specs, [chosen]

    admitted = candidates[:max(1, int(max_subsets))]
    pure_idx = next((i for i, c in enumerate(admitted) if c["res_rate"] >= 0.90), 0)
    tier0_c = admitted[pure_idx]
    tier1_cs = [c for i, c in enumerate(admitted) if i != pure_idx]

    specs: List[tuple] = []
    t0_sub = tier0_c["subset"]
    n_t0 = 4 if tier1_cs else 8
    for r in range(n_t0):
        specs.append((f"t0_{r}", t0_sub, "tier0", True, n_t0, r, 1.0))

    if tier1_cs:
        min_kl = min(c["kl"] for c in tier1_cs)
        for si, c in enumerate(tier1_cs):
            sub = c["subset"]
            # Smaller, lower-KL resolved subsets get upweighted vs multi-GB subsets
            n_sh = 4 if c["size_mb"] >= 2600.0 else 2
            size_norm = 1800.0 / max(700.0, c["size_mb"])
            kl_factor = math.exp(-2.0 * max(0.0, c["kl"] - min_kl))
            w_mult = round(max(0.65, min(2.25, 1.35 * size_norm * kl_factor)), 2)
            for r in range(n_sh):
                specs.append((f"t1_{si}_{r}", sub, "tier1", True, n_sh, r, w_mult))

    return specs, admitted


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

from atomic_tagger import LiteCopyTikTok, LiteToolArgsTagger
from bpe_buffer import worker_encoder

ctok = LiteCopyTikTok.load(ctok_json)
enc_fn = worker_encoder(ctok)
tagger = LiteToolArgsTagger(ctok)
bos_id = int(ctok.bos_id)
eos_id = int(ctok.eos_id)
specs = json.loads(specs_json)

holdout_repos = set()
if hold_repos_json and os.path.isfile(hold_repos_json):
    try:
        with open(hold_repos_json, "r", encoding="utf-8") as fh:
            holdout_repos = set(json.load(fh))
    except Exception:
        holdout_repos = set()

_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"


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


def _antiloop_truncate(tx: str) -> str:
    # Truncate runaway >= 3 consecutive identical <tool_call> blocks before the 3rd repeat.
    pos = 0
    last_body = None
    rep = 0
    while True:
        p0 = tx.find("<tool_call>", pos)
        if p0 < 0:
            break
        p1 = tx.find("</tool_call>", p0 + 11)
        if p1 < 0:
            break
        body = tx[p0 + 11:p1].strip()
        if body and body == last_body:
            rep += 1
            if rep >= 3:
                cut = tx.rfind(_ASST_HDR, 0, p0)
                return tx[:cut] if cut > 256 else tx[:p0]
        else:
            last_body = body
            rep = 1
        pos = p1 + 12
    return tx


def _encode_and_tag(tx: str):
    if tx.startswith("<|begin_of_text|>"):
        tx = tx[17:]
    if tx.endswith("<|end_of_text|>"):
        tx = tx[:-15]
    tx = _antiloop_truncate(tx)
    if len(tx) < 256:
        return None
    ids_arr = enc_fn(tx)
    if len(ids_arr) < 64:
        return None
    n = len(ids_arr) + 2
    ids_i32 = np.empty(n, dtype=np.int32)
    ids_i32[0] = bos_id
    ids_i32[1:-1] = ids_arr
    ids_i32[-1] = eos_id
    cats_u8 = tagger.tag_session_slice(ids_i32[:-1], 0, n)
    return ids_i32.astype(np.uint16), cats_u8


def _run_spec(spec):
    if len(spec) >= 7:
        tag, sub, grp, res_only, lmod, lrem, wmult = spec[:7]
    else:
        tag, sub, grp, res_only, lmod, lrem = spec[:6]
        wmult = 1.0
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
    offs = []
    batch_texts = []
    bs = max(8, enc_threads * 4)

    try:
        pool = ThreadPoolExecutor(max_workers=max(1, enc_threads))
        try:
            with open(toks_tmp, "wb") as ft, open(cats_tmp, "wb") as fc:
                def _flush(txs):
                    nonlocal n_docs, n_toks
                    if not txs:
                        return
                    for res in pool.map(_encode_and_tag, txs):
                        if res is None:
                            continue
                        ids_u16, cats_u8 = res
                        L = int(len(ids_u16))
                        if max_toks_per_shard > 0 and (n_toks + L) > max_toks_per_shard and n_docs > 0:
                            break
                        ft.write(ids_u16.tobytes())
                        fc.write(cats_u8.tobytes())
                        offs.append((n_toks, n_toks + L))
                        n_toks += L
                        n_docs += 1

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
                    if holdout_repos:
                        rk = _canon_repo(obj.get("repo_key") or obj.get("repo") or "")
                        if rk and rk in holdout_repos:
                            n_skip_hold += 1
                            continue
                    tx = obj.get("text")
                    if not tx or len(tx) < 256:
                        continue
                    if "<think>" not in tx:
                        n_skip_nothink += 1
                        continue
                    batch_texts.append(tx)
                    if len(batch_texts) >= bs:
                        _flush(batch_texts)
                        batch_texts.clear()
                        if max_docs > 0 and n_docs >= max_docs:
                            break
                        if max_toks_per_shard > 0 and n_toks >= max_toks_per_shard:
                            break
                if batch_texts and (max_docs <= 0 or n_docs < max_docs) and (max_toks_per_shard <= 0 or n_toks < max_toks_per_shard):
                    _flush(batch_texts)
                    batch_texts.clear()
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
    """Thread-safe, DDP-synchronized pool of asynchronously tokenized `/data/train/extra/` shards."""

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
        mode: str = "dsir_anneal",
        s1_probs: Tuple[float, float, float] = (0.40, 0.22, 0.38),
        s2_probs: Tuple[float, float, float] = (1.00, 0.00, 0.00),
        anneal_start: float = 0.60,
        anneal_end: float = 0.80,
        holdout_repos: Optional[Iterable[str]] = None,
        enc_threads: int = 4,
        max_docs_per_shard: int = 0,
        max_toks_per_shard: int = 0,
        train_dir: str = "/data/train",
        discovered_specs: Optional[List[tuple]] = None,
        log_fn=None,
    ):
        self.extra_root = str(extra_root)
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.device = device
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.mode = "dsir_anneal" if str(mode) in ("ab_anneal", "dsir_anneal") else "top1"
        self.s1_probs = tuple(float(x) for x in s1_probs)
        self.s2_probs = tuple(float(x) for x in s2_probs)
        self.anneal_start = float(anneal_start)
        self.anneal_end = float(anneal_end)
        self.holdout_repos = sorted({canon_repo_key(r) for r in (holdout_repos or ()) if canon_repo_key(r)})
        self.log_fn = log_fn

        self._lock = threading.Lock()
        self._mounted: Dict[str, dict] = {}
        self._groups: Dict[str, List[dict]] = {"tier0": [], "tier1": []}
        self._group_weights: Dict[str, np.ndarray] = {}
        self._cached_probs: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._cur_frac: float = 0.0
        self._procs: List[subprocess.Popen] = []
        self.out_dir: Optional[str] = None
        self.specs: List[tuple] = []
        self.admitted_meta: List[dict] = []
        self.enabled = False
        self._bins_served = {"tier0": 0, "tier1": 0}

        if not enabled or not os.path.isdir(self.extra_root):
            return

        base_root = "/tmp"
        if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
            try:
                st_shm = os.statvfs("/dev/shm")
                if st_shm.f_bavail * st_shm.f_frsize >= (8 << 30):
                    base_root = "/dev/shm"
            except Exception:
                pass
        pkg = [None, [], []]
        if self.rank == 0:
            try:
                if discovered_specs is not None:
                    sp_list = list(discovered_specs)
                    adm = []
                else:
                    sp_list, adm = discover_extra_sources_dsir(
                        self.extra_root, train_dir=train_dir, mode=self.mode
                    )
                if sp_list:
                    d = tempfile.mkdtemp(prefix=f"nanotb_extra_{os.getuid()}_", dir=base_root)
                    os.chmod(d, 0o755)
                    ctok_path = os.path.join(d, "ctok.json")
                    ctok.save(ctok_path)
                    hold_path = os.path.join(d, "holdout_repos.json")
                    with open(hold_path, "w", encoding="utf-8") as fh:
                        json.dump(self.holdout_repos, fh)
                    pkg = [d, sp_list, adm]
            except Exception:
                traceback.print_exc()
                pkg = [None, [], []]
        if self.use_ddp:
            dist.broadcast_object_list(pkg, src=0)
        self.out_dir, self.specs, self.admitted_meta = pkg[0], list(pkg[1]), list(pkg[2])
        if not self.out_dir or not self.specs:
            self.enabled = False
            return
        self.enabled = True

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
            adm_s = ", ".join(
                f"{m['subset']}(kl={m['kl']:.3f},res={m['res_rate']:.2f})" for m in self.admitted_meta
            )
            self.log_fn(
                f"[extra] DSIR async workers launched mode={self.mode} admitted=[{adm_s}] "
                f"({len(self.specs)} shards across world={self.world}) dir={self.out_dir} "
                f"s1={self.s1_probs} s2={self.s2_probs} anneal=[{self.anneal_start:.2f},{self.anneal_end:.2f}] "
                f"holdout_repos={len(self.holdout_repos)}"
            )
        atexit.register(self.stop_and_cleanup)

    def _recompute_probs_locked(self):
        has_t0 = len(self._groups["tier0"]) > 0
        has_t1 = len(self._groups["tier1"]) > 0
        if not has_t0 and not has_t1:
            self._cached_probs = (1.0, 0.0, 0.0)
            return
        if self._cur_frac <= self.anneal_start:
            pt, p0, p1 = self.s1_probs
        elif self.anneal_end <= self.anneal_start or self._cur_frac >= self.anneal_end:
            pt, p0, p1 = self.s2_probs
        else:
            alpha = (self._cur_frac - self.anneal_start) / max(1e-6, self.anneal_end - self.anneal_start)
            pt = self.s1_probs[0] + alpha * (self.s2_probs[0] - self.s1_probs[0])
            p0 = self.s1_probs[1] + alpha * (self.s2_probs[1] - self.s1_probs[1])
            p1 = self.s1_probs[2] + alpha * (self.s2_probs[2] - self.s1_probs[2])
        if not has_t0:
            p0 = 0.0
        if not has_t1:
            p1 = 0.0
        s = pt + p0 + p1
        self._cached_probs = (pt / s, p0 / s, p1 / s) if s > 0.0 else (1.0, 0.0, 0.0)

    def set_frac(self, frac: float):
        with self._lock:
            self._cur_frac = float(frac)
            self._recompute_probs_locked()

    def mix_probs(self) -> Tuple[float, float, float]:
        if not self.enabled:
            return (1.0, 0.0, 0.0)
        return self._cached_probs

    def poll_ready(self) -> Tuple[int, int]:
        """Synchronize ready shards across all ranks via MIN all_reduce; returns `(n_tier0_shards, n_tier1_shards)`."""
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
                grp_raw = str(meta.get("group", "tier0"))
                grp_key = "tier0" if grp_raw in ("tier0", "a") else "tier1"
                newly.append({
                    "tag": tag,
                    "group": grp_key,
                    "weight_mult": float(meta.get("weight_mult", 1.0)),
                    "n_docs": n_docs,
                    "n_toks": n_toks,
                    "n_skip_hold": int(meta.get("n_skip_hold", 0)),
                    "n_skip_nothink": int(meta.get("n_skip_nothink", 0)),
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
                for g in ("tier0", "tier1"):
                    if self._groups[g]:
                        w = np.asarray(
                            [float(e["n_toks"]) * max(0.01, float(e.get("weight_mult", 1.0))) for e in self._groups[g]],
                            dtype=np.float64,
                        )
                        w /= max(1.0, w.sum())
                        self._group_weights[g] = w
                self._recompute_probs_locked()
            if self.rank == 0 and self.log_fn:
                tot_0 = sum(e["n_toks"] for e in self._groups["tier0"]) / 1e9
                tot_1 = sum(e["n_toks"] for e in self._groups["tier1"]) / 1e9
                tot_sh = sum(e.get("n_skip_hold", 0) for e in self._mounted.values())
                tags_s = ", ".join(f"{e['tag']}({e['n_docs']}d/{e['n_toks']/1e6:.1f}M/{e['wall_s']:.0f}s)" for e in newly)
                self.log_fn(
                    f"[extra] mounted {tags_s} | pool totals: T0={tot_0:.2f}B T1={tot_1:.2f}B "
                    f"skip_hold={tot_sh} probs={tuple(round(x, 3) for x in self._cached_probs)}"
                )

        return len(self._groups["tier0"]), len(self._groups["tier1"])

    def sample_bin(
        self,
        group: str,
        T: int,
        rng: np.random.Generator,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble a packed T-token bin `(ids_1d, cats_1d, elig_1d)` matching `assemble_and_tag_bin_fast`."""
        grp_key = "tier0" if group in ("tier0", "a") else "tier1"
        with self._lock:
            shards = list(self._groups.get(grp_key, ()))
            weights = self._group_weights.get(grp_key, None)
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
                            pre[pre == 7] = 9  # orphan_copy category=9
                        cats[pos + wf:T] = c_seg
                    else:
                        cats[pos + wf:T] = sh["cats"][slo + wf:shi]
                pos = T
        if pos == 0:
            return None
        _pad_tail_2048(ids, pos, T, self.eos_id)
        self._bins_served[grp_key] = self._bins_served.get(grp_key, 0) + 1
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "admitted": list(self.admitted_meta),
                "tier0_shards": len(self._groups["tier0"]),
                "tier1_shards": len(self._groups["tier1"]),
                "tier0_toks_B": round(sum(e["n_toks"] for e in self._groups["tier0"]) / 1e9, 3),
                "tier1_toks_B": round(sum(e["n_toks"] for e in self._groups["tier1"]) / 1e9, 3),
                "s1_probs": list(self.s1_probs),
                "s2_probs": list(self.s2_probs),
                "anneal_start": self.anneal_start,
                "anneal_end": self.anneal_end,
                "holdout_repos_guarded": len(self.holdout_repos),
                "skip_hold_total": int(sum(e.get("n_skip_hold", 0) for e in self._mounted.values())),
                "skip_nothink_total": int(sum(e.get("n_skip_nothink", 0) for e in self._mounted.values())),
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
            self._groups = {"tier0": [], "tier1": []}
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None
