"""Zero-GPU-idle parallel `--data/extra/` streaming tokenizer & runtime-discovered schema-matched annealing pool.

Tailored for 9-category ToolArgsTokenTagger (`cat=9` orphan damping, `_pad_tail_2048` FA3 tail pad).
Disk-tmp backed (`tempfile.gettempdir()`, NEVER `/dev/shm`) to prevent Slurm N8 cgroup tmpfs RAM OOM.
All extra subsets and mixture weights are discovered dynamically at runtime from `--data` and
`os.listdir(extra_root)` with zero hardcoded directory or repository names.
"""
import atexit
import gzip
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
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.distributed as dist


_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")
_RE_TOOL_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_NON_PY_EXT = re.compile(r"\.(?:ts|tsx|js|jsx|go|rs|java|cpp|cc|c|h|hpp|rb|php|cs|kt|swift)\b")


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `--data` paths (`path:org__repo__1.0`), meta (`org/repo`), and extra (`org_repo`)."""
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


def _probe_train_core_tools(train_dir: str, max_docs: int = 48) -> Set[str]:
    """Extract the native tool-call schema names dynamically at runtime from `train_dir`."""
    tools: Set[str] = set()
    if not train_dir or not os.path.isdir(train_dir):
        return tools
    cand_files: List[str] = []
    for fn in sorted(os.listdir(train_dir)):
        p = os.path.join(train_dir, fn)
        if os.path.isfile(p) and (fn.endswith(".jsonl.gz") or fn.endswith(".jsonl")):
            cand_files.append(p)
    seen = 0
    for p in cand_files:
        if seen >= max_docs:
            break
        opener = gzip.open if p.endswith(".gz") else open
        try:
            with opener(p, "rb") as f:
                for raw in f:
                    if seen >= max_docs:
                        break
                    seen += 1
                    try:
                        tx = json.loads(raw).get("text") or ""
                    except Exception:
                        continue
                    for m in _RE_TOOL_NAME.finditer(tx):
                        tools.add(m.group(1))
        except Exception:
            continue
    return {t for t in tools if t != "think"}


def discover_extra_specs(extra_root: str, mode: str, world: int = 8, probe_lines: int = 32) -> List[tuple]:
    """Runtime discovery of `<think>` + resolved + tool-schema-compatible `extra_root` shards."""
    if not extra_root or not os.path.isdir(extra_root):
        return []
    train_dir = os.path.dirname(os.path.abspath(extra_root.rstrip("/")))
    core_tools = _probe_train_core_tools(train_dir)

    tier0: List[dict] = []
    tier1: List[dict] = []
    for sub in sorted(os.listdir(extra_root)):
        gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz_path):
            continue
        gz_gb = max(0.05, os.path.getsize(gz_path) / float(1024 ** 3))
        n_probe = n_res = n_think = n_div = 0
        tools: Set[str] = set()
        try:
            with gzip.open(gz_path, "rb") as f:
                for raw in f:
                    if n_probe >= probe_lines:
                        break
                    n_probe += 1
                    obj = json.loads(raw)
                    if obj.get("resolved") in (1, True):
                        n_res += 1
                    tx = obj.get("text") or ""
                    if "<think>" in tx:
                        n_think += 1
                    if _RE_NON_PY_EXT.search(tx) is not None or not tx.isascii():
                        n_div += 1
                    for m in _RE_TOOL_NAME.finditer(tx):
                        tools.add(m.group(1))
        except Exception:
            continue
        if n_probe == 0:
            continue
        think_rate = n_think / float(n_probe)
        res_rate = n_res / float(n_probe)
        div_rate = n_div / float(n_probe)
        if think_rate < 0.80 or res_rate <= 0.0:
            continue
        if core_tools:
            if not (core_tools.issubset(tools) and tools.issubset(core_tools | {"think"})):
                continue
        info = {
            "sub": sub,
            "gz_gb": gz_gb,
            "res_rate": res_rate,
            "div_rate": div_rate,
        }
        if core_tools and tools == core_tools:
            tier0.append(info)
        else:
            tier1.append(info)

    use_extended = str(mode) in ("ab_anneal", "schema_anneal")
    specs: List[tuple] = []
    if not use_extended:
        chosen = tier0 if tier0 else tier1[:1]
        n_sh = max(1, min(8, int(world)))
        for info in chosen:
            sub = info["sub"]
            for rem in range(n_sh):
                specs.append((f"{sub}_{rem}", sub, "a", True, n_sh, rem, 1.0))
        return specs

    for info in tier0:
        sub = info["sub"]
        for rem in range(4):
            specs.append((f"{sub}_{rem}", sub, "a", True, 4, rem, 1.0))

    if tier1:
        med_gb = float(np.median([x["gz_gb"] for x in tier1]))
        for info in tier1:
            sub = info["sub"]
            n_sh = 4 if info["gz_gb"] >= 2.5 else 2
            size_bal = med_gb / max(0.25, info["gz_gb"])
            div_boost = 1.0 + 0.8 * info["div_rate"] + 0.3 * info["res_rate"]
            wmult = round(float(np.clip(size_bal * div_boost, 0.65, 2.30)), 2)
            for rem in range(n_sh):
                specs.append((f"{sub}_{rem}", sub, "b", True, n_sh, rem, wmult))
    return specs


def active_extra_subdirs(mode: str, extra_root: str = "") -> List[str]:
    if not extra_root:
        return []
    specs = discover_extra_specs(extra_root, mode=mode, world=8)
    seen: List[str] = []
    for sp in specs:
        if sp[1] not in seen:
            seen.append(sp[1])
    return seen


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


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

from bpe_buffer import worker_encoder
import model as M
import train as TR

ctok = M.CopyTikTok.load(ctok_json)
enc_fn = worker_encoder(ctok)
tagger = TR.ToolArgsTokenTagger(ctok)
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


def _encode_and_tag(tx: str):
    if tx.startswith("<|begin_of_text|>"):
        tx = tx[17:]
    if tx.endswith("<|end_of_text|>"):
        tx = tx[:-15]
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
    """Thread-safe, DDP-synchronized pool of asynchronously tokenized `extra_root` shards."""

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

        # Shared directory + runtime-discovered subset specs strictly on disk (/tmp, NOT /dev/shm -> avoids Slurm N8 cgroup RAM OOM)
        base_root = "/tmp" if (os.path.isdir("/tmp") and os.access("/tmp", os.W_OK)) else tempfile.gettempdir()
        dir_pkg = [None, []]
        if self.rank == 0:
            try:
                avail_specs = discover_extra_specs(self.extra_root, mode=self.mode, world=self.world)
                if avail_specs:
                    d = tempfile.mkdtemp(prefix="nanotb_extra_", dir=base_root)
                    ctok_path = os.path.join(d, "ctok.json")
                    ctok.save(ctok_path)
                    hold_path = os.path.join(d, "holdout_repos.json")
                    with open(hold_path, "w", encoding="utf-8") as fh:
                        json.dump(self.holdout_repos, fh)
                    dir_pkg = [d, avail_specs]
            except Exception:
                traceback.print_exc()
                dir_pkg = [None, []]
        if self.use_ddp:
            dist.broadcast_object_list(dir_pkg, src=0)
        self.out_dir, self.specs = dir_pkg[0], list(dir_pkg[1] or [])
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
        if len(self._mounted) >= len(self.specs):
            return len(self._groups["a"]), len(self._groups["b"])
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
        ctx_warmup: int = 8192,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Assemble a packed T-token bin `(ids_1d, cats_1d, elig_1d)` matching `assemble_and_tag_bin_fast`."""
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
                wf = min(max(0, int(ctx_warmup)), rem // 4) if off > 0 else 0
                if wf < rem:
                    elig[pos + wf:T] = True
                    if orphan_damp and off > 0 and orphan_prefix > wf:
                        c_seg = np.array(sh["cats"][slo + wf:shi], dtype=np.uint8, copy=True)
                        damp_end = min(len(c_seg), int(orphan_prefix) - wf)
                        if damp_end > 0:
                            pre = c_seg[:damp_end]
                            pre[pre == 7] = 9  # orphan_copy category=9 in rotated window prefix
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
                "bins_served_local": dict(self._bins_served),
            }

    def stop_workers(self):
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

    def stop_and_cleanup(self):
        self.stop_workers()
        with self._lock:
            self._mounted.clear()
            self._groups = {"a": [], "b": []}
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None
