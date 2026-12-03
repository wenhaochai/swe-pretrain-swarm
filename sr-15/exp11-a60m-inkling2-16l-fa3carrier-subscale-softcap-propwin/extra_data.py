"""Zero-GPU-idle parallel /data/train/extra/ streaming tokenizer & two-stage in-distribution annealing pool.

100% dataset-agnostic per `/task/README.md §1.2`:
  - Discovers subdirectories of `<train_dir>/extra/` dynamically at runtime (`os.listdir`).
  - Samples `<train_dir>` trajectories at runtime to infer primary `<think>` rate, `<tool_call>` rate,
    active tool-name set, system-header fingerprints, and canonicalized repository set — with zero
    hard-coded subset names, tool names, system prompts, file sizes, or corpus-specific thresholds.
  - Selects only schema-compatible subsets (`tool_precision >= 0.80`, matching `<think>` structure,
    resolved/unlabeled filter adapted from runtime labels) and assigns shard counts & inverse-size
    novelty weights purely from runtime statistics.
  - Disk-tmp backed (`/tmp`, NEVER `/dev/shm`) to prevent Slurm N8 cgroup tmpfs RAM OOM, with
    canonicalized `holdout_repos` leak guard and smooth linear WSD cooldown to 100% `<train_dir>`.
"""
import atexit
from concurrent.futures import ThreadPoolExecutor
import glob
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
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist


_RE_VER_TAIL = re.compile(r"__[0-9][0-9a-z._-]*$")
_RE_TOOL_NAME = re.compile(
    r"<tool_call>\s*(?:<function=([A-Za-z0-9_.-]+)>|\{\s*\"name\"\s*:\s*\"([A-Za-z0-9_.-]+)\")"
)


def canon_repo_key(s: str) -> str:
    """Canonicalize repo identifiers across `path:org__repo__1.0`, `org/repo`, and `org_repo`."""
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


def iter_head_lines(path: str, max_lines: int = 64):
    """Fast small-buffer reader for sampling only the first `max_lines` of a `.gz` or plain JSONL file."""
    if max_lines <= 0:
        return
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rb") as f:
        for idx, line in enumerate(f):
            if idx >= max_lines:
                break
            yield line


def iter_gz_lines(path: str):
    """Stream lines from a `.gz` or plain JSONL file cleanly without leaving zombie decompressor children."""
    if not path.endswith(".gz"):
        with open(path, "rb") as f:
            for line in f:
                yield line
        return
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen(
            [gz_bin, "-dc", path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=4 * 1024 * 1024,
        )
        try:
            assert p.stdout is not None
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
    with gzip.open(path, "rb") as f:
        for line in f:
            yield line


def _sample_primary_profile(train_dir: str, extra_root: str, max_sessions: int = 48) -> dict:
    """Measure runtime schema statistics (`<think>` rate, `<tool_call>` rate, tool names, system headers, repos) on `<train_dir>`."""
    profile = {
        "n": 0,
        "think_rate": 0.0,
        "tc_rate": 0.0,
        "tools": set(),
        "sys_prefixes": set(),
        "repos": set(),
    }
    if not train_dir or not os.path.isdir(train_dir):
        return profile

    cand_files: List[str] = []
    for preferred in ("sessions.jsonl.gz", "sessions.jsonl"):
        p = os.path.join(train_dir, preferred)
        if os.path.isfile(p):
            cand_files.append(p)
    if not cand_files:
        abs_extra = os.path.abspath(extra_root) if extra_root else ""
        for p in sorted(glob.glob(os.path.join(train_dir, "*.jsonl*"))):
            if os.path.isfile(p) and (not abs_extra or not os.path.abspath(p).startswith(abs_extra)):
                cand_files.append(p)

    n = 0
    n_th = 0
    n_tc = 0
    for pf in cand_files:
        if n >= max_sessions:
            break
        try:
            for raw in iter_head_lines(pf, max_lines=max_sessions * 2):
                if n >= max_sessions:
                    break
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                tx = obj.get("text")
                if not isinstance(tx, str) or len(tx) < 128:
                    continue
                n += 1
                if "<think>" in tx:
                    n_th += 1
                if "<tool_call>" in tx:
                    n_tc += 1
                for m in _RE_TOOL_NAME.finditer(tx):
                    fn = m.group(1) or m.group(2)
                    if fn:
                        profile["tools"].add(fn)
                p_eot = tx.find("<|eot_id|>")
                if p_eot > 0:
                    profile["sys_prefixes"].add(tx[:p_eot])
                rk = canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
                if rk:
                    profile["repos"].add(rk)
        except Exception:
            continue

    profile["n"] = n
    if n > 0:
        profile["think_rate"] = n_th / float(n)
        profile["tc_rate"] = n_tc / float(n)
    return profile


def discover_extra_specs(
    train_dir: str,
    extra_root: str,
    mode: str = "ab_anneal",
    sample_lines: int = 24,
) -> List[tuple]:
    """Runtime discovery of schema-compatible `<extra_root>/<sub_dir>/sessions.jsonl.gz` shards.

    Returns list of 8-tuples:
      `(tag, subset_name, group, resolved_only, line_mod, line_rem, weight_mult, require_think)`
    """
    if not extra_root or not os.path.isdir(extra_root):
        return []
    if not train_dir:
        train_dir = os.path.dirname(os.path.abspath(extra_root.rstrip("/")))

    prim = _sample_primary_profile(train_dir, extra_root, max_sessions=24)
    prim_tools = prim["tools"]
    prim_th = float(prim["think_rate"])
    prim_tc = float(prim["tc_rate"])
    prim_sys = prim["sys_prefixes"]
    prim_repos = prim["repos"]
    require_think = bool(prim["n"] > 0 and prim_th >= 0.50)

    try:
        sub_names = sorted(os.listdir(extra_root))
    except Exception:
        return []

    def _inspect_sub(sub: str) -> Optional[dict]:
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            return None
        gz_path = os.path.join(sub_dir, "sessions.jsonl.gz")
        if not os.path.isfile(gz_path):
            return None
        try:
            file_bytes = max(1, int(os.path.getsize(gz_path)))
        except Exception:
            return None

        n_seen = 0
        n_res_pos = 0
        n_res_null = 0
        res_recs = []
        all_recs = []
        try:
            for raw in iter_head_lines(gz_path, max_lines=sample_lines * 2):
                if n_seen >= sample_lines:
                    break
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                tx = obj.get("text")
                if not isinstance(tx, str) or len(tx) < 128:
                    continue
                n_seen += 1
                rv = obj.get("resolved")
                all_recs.append((obj, tx))
                if rv in (1, True):
                    n_res_pos += 1
                    res_recs.append((obj, tx))
                elif rv is None:
                    n_res_null += 1
        except Exception:
            return None

        if n_seen == 0:
            return None

        # Adapt resolved filtering to the subset's runtime label distribution (`README.md §1.2`)
        if n_res_pos >= max(2, int(0.08 * n_seen)):
            res_only = True
            eval_recs = res_recs
        elif n_res_null >= int(0.80 * n_seen):
            res_only = False
            eval_recs = all_recs
        else:
            return None

        n_eval = len(eval_recs)
        if n_eval < 2:
            return None

        n_th = 0
        n_tc = 0
        n_sys_m = 0
        n_repo = 0
        n_new_repo = 0
        sub_tools = set()
        for obj, tx in eval_recs:
            if "<think>" in tx:
                n_th += 1
            if "<tool_call>" in tx:
                n_tc += 1
            for m in _RE_TOOL_NAME.finditer(tx):
                fn = m.group(1) or m.group(2)
                if fn:
                    sub_tools.add(fn)
            p_eot = tx.find("<|eot_id|>")
            if p_eot > 0 and prim_sys and tx[:p_eot] in prim_sys:
                n_sys_m += 1
            rk = canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
            if rk:
                n_repo += 1
                if rk not in prim_repos:
                    n_new_repo += 1

        sub_th_rate = n_th / float(n_eval)
        sub_tc_rate = n_tc / float(n_eval)
        if prim["n"] > 0:
            if prim_tc >= 0.25 and sub_tc_rate < 0.50 * prim_tc:
                return None
            if prim_tools:
                if not sub_tools:
                    return None
                tool_prec = len(sub_tools & prim_tools) / float(len(sub_tools))
                if tool_prec < 0.80:
                    return None
            if prim_th >= 0.50 and sub_th_rate < 0.75 * prim_th:
                return None
            if prim_th < 0.20 and sub_th_rate > 0.30:
                return None

        return {
            "sub": sub,
            "bytes": file_bytes,
            "res_only": res_only,
            "res_density": n_eval / float(max(1, n_seen)),
            "sys_match": n_sys_m / float(n_eval),
            "new_repo_frac": (n_new_repo / float(n_repo)) if n_repo > 0 else 0.5,
        }

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(sub_names)))) as pool:
        candidates = [r for r in pool.map(_inspect_sub, sub_names) if r is not None]

    if not candidates:
        return []

    specs: List[tuple] = []
    if str(mode) == "a_only" or len(candidates) == 1:
        best = max(candidates, key=lambda c: c["res_density"] / max(0.1, c["bytes"] / 1e9))
        sub = best["sub"]
        for i in range(8):
            specs.append((f"{sub}_{i}", sub, "a", bool(best["res_only"]), 8, i, 1.0, require_think))
        return specs

    # Partition into group "a" (novel system header / highest resolved density) vs group "b" (system-matched pool)
    grp_a = [c for c in candidates if c["sys_match"] < 0.50]
    grp_b = [c for c in candidates if c["sys_match"] >= 0.50]
    if not grp_a and len(grp_b) > 1:
        best_a = max(grp_b, key=lambda c: (c["res_density"], -c["bytes"]))
        grp_a = [best_a]
        grp_b = [c for c in grp_b if c["sub"] != best_a["sub"]]

    if grp_a:
        med_a = float(np.median([c["bytes"] for c in grp_a]))
        n_sh_a = max(2, min(4, 8 // max(1, len(grp_a))))
        for c in grp_a:
            sub = c["sub"]
            wm = float(np.clip(((med_a / max(1.0, float(c["bytes"]))) ** 0.85) * (1.0 + 0.35 * c["new_repo_frac"]), 0.50, 2.50))
            for i in range(n_sh_a):
                specs.append((f"{sub}_{i}", sub, "a", bool(c["res_only"]), n_sh_a, i, round(wm, 4), require_think))

    if grp_b:
        med_b = float(np.median([c["bytes"] for c in grp_b]))
        for c in grp_b:
            sub = c["sub"]
            n_sh_b = 4 if float(c["bytes"]) > 1.25 * med_b else 2
            wm = float(np.clip(((med_b / max(1.0, float(c["bytes"]))) ** 0.85) * (1.0 + 0.50 * c["new_repo_frac"]), 0.50, 2.50))
            for i in range(n_sh_b):
                specs.append((f"{sub}_{i}", sub, "b", bool(c["res_only"]), n_sh_b, i, round(wm, 4), require_think))

    return specs


def active_extra_subdirs(train_dir: str, extra_root: str, mode: str = "ab_anneal") -> List[str]:
    specs = discover_extra_specs(train_dir, extra_root, mode=mode)
    seen: List[str] = []
    for sp in specs:
        if sp[1] not in seen:
            seen.append(sp[1])
    return seen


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

from bpe_buffer import worker_encoder
import extra_data as ED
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


def _is_resolved_fast(line: bytes) -> bool:
    hdr = line[:420]
    return (
        b'"resolved": 1' in hdr
        or b'"resolved":1' in hdr
        or b'"resolved": true' in hdr
        or b'"resolved":true' in hdr
    )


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
    req_think = True
    if len(spec) >= 8:
        tag, sub, grp, res_only, lmod, lrem, wmult, req_think = spec[:8]
    elif len(spec) >= 7:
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

                for lidx, line in enumerate(ED.iter_gz_lines(gz_path)):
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
                        rk = ED.canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
                        if rk and rk in holdout_repos:
                            n_skip_hold += 1
                            continue
                    tx = obj.get("text")
                    if not tx or len(tx) < 256:
                        continue
                    if req_think and "<think>" not in tx:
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
    """Thread-safe, DDP-synchronized pool of asynchronously tokenized `<train_dir>/extra/` shards."""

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
        min_prim_epochs: float = 0.85,
        holdout_repos: Optional[Iterable[str]] = None,
        enc_threads: int = 4,
        max_docs_per_shard: int = 0,
        max_toks_per_shard: int = 0,
        train_dir: str = "",
        log_fn=None,
    ):
        self.extra_root = str(extra_root)
        self.train_dir = str(train_dir) if train_dir else os.path.dirname(os.path.abspath(self.extra_root.rstrip("/")))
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
        self.min_prim_epochs = max(0.0, float(min_prim_epochs))
        self.holdout_repos = sorted({canon_repo_key(r) for r in (holdout_repos or ()) if canon_repo_key(r)})
        self.log_fn = log_fn

        self._lock = threading.Lock()
        self._mounted: Dict[str, dict] = {}
        self._groups: Dict[str, List[dict]] = {"a": [], "b": []}
        self._group_weights: Dict[str, np.ndarray] = {}
        self._cached_probs: Tuple[float, float, float] = (1.0, 0.0, 0.0)
        self._cur_frac: float = 0.0
        self._cur_prim_epochs: float = 0.0
        self._procs: List[subprocess.Popen] = []
        self.out_dir: Optional[str] = None
        self.specs = []
        self.enabled = False
        self._bins_served = {"a": 0, "b": 0}
        self._has_spec_a = False
        self._has_spec_b = False

        if not enabled or not os.path.isdir(self.extra_root):
            return

        # Rank 0 runs runtime subset discovery once and broadcasts exact spec list to all DDP ranks
        spec_pkg = [None]
        if self.rank == 0:
            try:
                spec_pkg[0] = discover_extra_specs(self.train_dir, self.extra_root, mode=self.mode)
            except Exception:
                traceback.print_exc()
                spec_pkg[0] = []
        if self.use_ddp:
            dist.broadcast_object_list(spec_pkg, src=0)
        avail_specs = spec_pkg[0] or []
        if not avail_specs:
            return
        self.specs = avail_specs
        self._has_spec_a = any(sp[2] == "a" for sp in self.specs)
        self._has_spec_b = any(sp[2] == "b" for sp in self.specs)
        self.enabled = True

        # Shared directory strictly on node-local /tmp (NOT /dev/shm -> avoids Slurm N8 cgroup RAM OOM,
        # and NOT per-rank TMPDIR -> guarantees cross-rank path visibility)
        base_root = "/tmp"
        os.makedirs(base_root, mode=0o755, exist_ok=True)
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
            subs_desc = []
            seen_s = set()
            for sp in self.specs:
                if sp[1] not in seen_s:
                    seen_s.add(sp[1])
                    subs_desc.append(f"{sp[1]}({sp[2]}:{sp[6]:.2f}x)")
            self.log_fn(
                f"[extra] discovered subsets=[{', '.join(subs_desc)}] ({len(self.specs)} shards across world={self.world}) "
                f"dir={self.out_dir} s1={self.s1_probs} s2={self.s2_probs} min_prim_ep={self.min_prim_epochs:.2f} "
                f"anneal=[{self.anneal_start:.2f},{self.anneal_end:.2f}] holdout_repos={len(self.holdout_repos)}"
            )
        atexit.register(self.stop_and_cleanup)

    def _recompute_probs_locked(self):
        has_a = len(self._groups["a"]) > 0
        has_b = len(self._groups["b"]) > 0
        if (not has_a and not has_b) or (self._cur_prim_epochs < self.min_prim_epochs):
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
        # If runtime discovery produced only one active group (no specs in the other), fold extra share into it
        if not self._has_spec_b and self._has_spec_a:
            pa, pb = pa + pb, 0.0
        elif not self._has_spec_a and self._has_spec_b:
            pa, pb = 0.0, pa + pb
        if not has_a:
            pa = 0.0
        if not has_b:
            pb = 0.0
        s = pt + pa + pb
        self._cached_probs = (pt / s, pa / s, pb / s) if s > 0.0 else (1.0, 0.0, 0.0)

    def set_frac(self, frac: float, prim_epochs: Optional[float] = None):
        with self._lock:
            self._cur_frac = float(frac)
            if prim_epochs is not None:
                self._cur_prim_epochs = float(prim_epochs)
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
                    max_off = dlen - rem
                    n_cand = min(8, max(2, max_off // max(1, rem // 2) + 2))
                    if n_cand >= 2 and rem >= 256:
                        c_offs = np.linspace(0, max_off, n_cand, dtype=np.int64)
                        cnts = np.empty(n_cand, dtype=np.float64)
                        sh_cats = sh["cats"]
                        wf_c = min(128, rem)
                        for k_c, oc in enumerate(c_offs):
                            c_sl = sh_cats[lo + int(oc) + (wf_c if oc > 0 else 0):lo + int(oc) + rem]
                            # Sample 8x strided slice in O(rem/8) to avoid large array copies
                            c_sub = c_sl[::8] if len(c_sl) >= 1024 else c_sl
                            cnts[k_c] = float(np.count_nonzero((c_sub == 6) | (c_sub == 7)))
                        wts = cnts + 0.15 * max(1.0, float(cnts.mean()))
                        wts /= wts.sum()
                        pick_k = int(rng.choice(n_cand, p=wts))
                        jitter = max(1, max_off // max(2, n_cand * 2))
                        lo_j = max(0, int(c_offs[pick_k]) - jitter)
                        hi_j = min(max_off, int(c_offs[pick_k]) + jitter)
                        off = int(rng.integers(lo_j, hi_j + 1))
                    else:
                        off = int(rng.integers(0, max_off + 1))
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
        self._bins_served[group] = self._bins_served.get(group, 0) + 1
        return ids, cats, elig

    def summary(self) -> dict:
        with self._lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "discovered_subsets": sorted({sp[1] for sp in self.specs}),
                "a_shards": len(self._groups["a"]),
                "b_shards": len(self._groups["b"]),
                "a_toks_B": round(sum(e["n_toks"] for e in self._groups["a"]) / 1e9, 3),
                "b_toks_B": round(sum(e["n_toks"] for e in self._groups["b"]) / 1e9, 3),
                "s1_probs": list(self.s1_probs),
                "s2_probs": list(self.s2_probs),
                "anneal_start": self.anneal_start,
                "anneal_end": self.anneal_end,
                "min_prim_epochs": self.min_prim_epochs,
                "final_prim_epochs": round(self._cur_prim_epochs, 4),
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
            self._groups = {"a": [], "b": []}
        if self.rank == 0 and self.out_dir and os.path.isdir(self.out_dir):
            try:
                shutil.rmtree(self.out_dir, ignore_errors=True)
            except Exception:
                pass
        self.out_dir = None
