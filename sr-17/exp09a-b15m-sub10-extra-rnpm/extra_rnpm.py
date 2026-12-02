"""Zero-hardcode runtime-discovered `/data/train/extra/` streaming RNPM engine (`extra_rnpm.py`).

Design invariants:
  1. Zero hardcoded subset directory names (Rule 2): discovers schema-compatible subsets under
     `<train_dir>/extra` at runtime by comparing `<tool_call>` tool-name vocabulary, `<think>` rate,
     and `resolved=1` yield against primary `<train_dir>`.
  2. Zero `/dev/shm` usage (Cause N6): streams compact `.u16`/`.u8` shards to disk (`tempfile.gettempdir()`).
  3. Collective-safe Rank-0 manifest discovery + broadcast (Cause N7): Rank 0 wraps filesystem polling
     in `try/except BaseException` and always reaches `dist.broadcast_object_list`.
  4. `VirtualShardMap` (`1 << 32` virtual address stride): mounts extra shards above primary `toks` and
     `cats_mmap` with zero changes to `StageLoader` or `assemble_and_tag_bin_fast`.
  5. Runtime stub-empty-arguments loss mask (`cat = 10`, weight `0.0`): when primary `/data/train`
     rarely emits `"arguments": {}` (`empty_args_rate < 0.05`), masks stubbed `"arguments": {}` spans
     in extra trajectories so `finish{}` stubs never distort `<tool_args>` synthesis predictions.
"""

import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch.distributed as dist

SHARD_VSTRIDE = 1 << 32
PHI = 0.6180339887498949

_RE_TC_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_TC_SPAN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_RE_EMPTY_ARGS_BYTES = re.compile(
    rb'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*(\{\s*\})\s*\}\s*</tool_call>'
)
_RE_WS_REPO = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_SYS_DIRS = frozenset(("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"))


def canon_repo_key(raw: str) -> str:
    """Canonicalizes repository identifiers across primary `/data/train` and `/data/train/extra/*` to `<owner>_<repo>`."""
    if not raw:
        return ""
    s = str(raw).strip().lower()
    if s.startswith("path:"):
        s = s[5:].strip()
    for pfx in ("https://github.com/", "http://github.com/", "git@github.com:"):
        if s.startswith(pfx):
            s = s[len(pfx):]
    if s.endswith(".git"):
        s = s[:-4]
    s = s.strip("/")
    if not s:
        return ""
    if "__" in s:
        parts = [p for p in s.split("__") if p]
        if len(parts) >= 2:
            return f"{parts[0]}_{parts[1]}"
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        if len(parts) >= 2:
            return f"{parts[-2]}_{parts[-1]}"
    return s


def is_sub10_repo_key(rk: str) -> bool:
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def extract_ws_repo_from_text(tx: str) -> str:
    eot_pos = tx.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = tx[u0:u0 + 24576]
    counts = collections.Counter()
    for m in _RE_WS_REPO.finditer(scan):
        cand = canon_repo_key(m.group(1))
        if cand and cand not in _SYS_DIRS:
            counts[cand] += 1
    if not counts:
        return ""
    return counts.most_common(1)[0][0]


def _find_jsonl_gz(dpath: str):
    for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
        p = os.path.join(dpath, fn)
        if os.path.isfile(p):
            return p
    return None


def _extract_primary_schema(train_dir: str, sample_texts=None, max_docs: int = 24):
    """Extracts `<tool_call>` tool-name set and empty-arguments rate directly from primary `/data/train`."""
    texts = []
    if sample_texts:
        texts.extend(str(x) for x in sample_texts[:max_docs] if x)
    if len(texts) < 4:
        p_gz = _find_jsonl_gz(train_dir)
        if p_gz is not None:
            try:
                with gzip.open(p_gz, "rb") as f:
                    for _ in range(max_docs):
                        ln = f.readline()
                        if not ln:
                            break
                        d = json.loads(ln)
                        tx = d.get("text") or ""
                        if tx:
                            texts.append(tx)
            except Exception:
                pass

    tool_names = set()
    total_tc = 0
    empty_tc = 0
    for tx in texts:
        for m in _RE_TC_NAME.finditer(tx):
            tool_names.add(m.group(1))
        for m in _RE_TC_SPAN.finditer(tx):
            total_tc += 1
            body = m.group(1)
            if '"arguments": {}' in body or '"arguments":{}' in body:
                empty_tc += 1

    empty_args_rate = (empty_tc / max(1, total_tc)) if total_tc > 0 else 0.0
    return tool_names, empty_args_rate


def _probe_one_subset(args_tuple):
    sub_name, gz_path, train_tools, max_lines = args_tuple
    n = 0
    res1 = 0
    has_think = 0
    tc_tot = 0
    tc_match = 0
    has_res_key = False
    try:
        size_mb = os.path.getsize(gz_path) / (1024.0 * 1024.0)
        with gzip.open(gz_path, "rb") as f:
            for _ in range(max_lines):
                ln = f.readline()
                if not ln:
                    break
                d = json.loads(ln)
                n += 1
                if "resolved" in d and d.get("resolved") is not None:
                    has_res_key = True
                    if bool(d.get("resolved")):
                        res1 += 1
                tx = d.get("text")
                if not isinstance(tx, str):
                    continue
                if "<think>" in tx:
                    has_think += 1
                for m in _RE_TC_NAME.finditer(tx):
                    tc_tot += 1
                    if (not train_tools) or (m.group(1) in train_tools):
                        tc_match += 1
    except Exception:
        return None
    if n <= 0:
        return None
    return {
        "subset": sub_name,
        "gz_path": gz_path,
        "size_mb": round(size_mb, 2),
        "n_probe": n,
        "has_res_key": has_res_key,
        "res1_rate": res1 / n,
        "think_rate": has_think / n,
        "tc_in_train": (tc_match / tc_tot) if tc_tot > 0 else 0.0,
        "tc_tot": tc_tot,
    }


def discover_extra_subsets(
    train_dir: str,
    extra_root: str,
    total_workers: int = 8,
    sample_texts=None,
    max_probe_lines: int = 12,
):
    """Discovers schema-isomorphic subsets under `extra_root` at runtime with zero hardcoded subset names."""
    t0 = time.perf_counter()
    if not extra_root or not os.path.isdir(extra_root):
        return [], False, {"probe_s": 0.0, "n_cands": 0, "n_matched": 0}

    train_tools, primary_empty_args_rate = _extract_primary_schema(
        train_dir, sample_texts=sample_texts, max_docs=24
    )
    mask_stub_empty_args = bool(primary_empty_args_rate < 0.05)

    cands = []
    for entry in sorted(os.listdir(extra_root)):
        sub_dir = os.path.join(extra_root, entry)
        if not os.path.isdir(sub_dir):
            continue
        gz_p = _find_jsonl_gz(sub_dir)
        if gz_p is not None:
            cands.append((entry, gz_p, train_tools, int(max_probe_lines)))

    if not cands:
        return [], mask_stub_empty_args, {"probe_s": round(time.perf_counter() - t0, 3), "n_cands": 0, "n_matched": 0}

    probe_workers = min(len(cands), 10)
    with concurrent.futures.ThreadPoolExecutor(max_workers=probe_workers) as ex:
        probed = list(ex.map(_probe_one_subset, cands))

    matched = []
    for info in probed:
        if info is None:
            continue
        if (
            info["tc_tot"] > 0
            and info["tc_in_train"] >= 0.80
            and info["think_rate"] >= 0.50
            and info["has_res_key"]
            and info["res1_rate"] > 0.0
        ):
            matched.append(info)

    # Sort deterministically by expected resolved-token yield descending, then path
    matched.sort(key=lambda d: (-float(d["size_mb"]) * max(0.15, float(d["res1_rate"])), d["subset"]))

    n_m = len(matched)
    if n_m == 0:
        return [], mask_stub_empty_args, {
            "probe_s": round(time.perf_counter() - t0, 3),
            "n_cands": len(cands),
            "n_matched": 0,
            "train_tools": sorted(train_tools),
        }

    eff_total_w = max(n_m, int(total_workers))
    stripes = [1] * n_m
    rem = eff_total_w - n_m
    weights = [math.sqrt(max(1.0, d["size_mb"]) * max(0.10, d["res1_rate"])) for d in matched]
    while rem > 0:
        best_i = max(range(n_m), key=lambda i: weights[i] / (stripes[i] + 0.5))
        stripes[best_i] += 1
        rem -= 1

    specs = []
    for info, n_st in zip(matched, stripes):
        specs.append({
            "subset": info["subset"],
            "gz_path": info["gz_path"],
            "n_stripes": int(n_st),
            "size_mb": info["size_mb"],
            "res1_rate": round(info["res1_rate"], 3),
            "think_rate": round(info["think_rate"], 3),
            "tc_in_train": round(info["tc_in_train"], 3),
        })

    meta = {
        "probe_s": round(time.perf_counter() - t0, 3),
        "n_cands": len(cands),
        "n_matched": n_m,
        "matched": [f"{s['subset']}({s['n_stripes']}w,r1={s['res1_rate']:.2f})" for s in specs],
        "mask_stub_empty_args": mask_stub_empty_args,
    }
    return specs, mask_stub_empty_args, meta


class VirtualShardMap:
    """Zero-copy virtual address space (`1 << 32` stride) unifying primary memmap + streamed extra shards."""

    def __init__(self, primary_arr: np.ndarray):
        self.primary = primary_arr
        self.primary_len = int(len(primary_arr))
        self.dtype = primary_arr.dtype
        self.shards = []

    def add_shard(self, mmap_arr: np.ndarray) -> int:
        idx = len(self.shards)
        self.shards.append(mmap_arr)
        return (idx + 1) * SHARD_VSTRIDE

    def clear_shards(self):
        self.shards.clear()

    def __len__(self) -> int:
        if not self.shards:
            return self.primary_len
        return len(self.shards) * SHARD_VSTRIDE + int(len(self.shards[-1]))

    def __getitem__(self, key):
        if isinstance(key, slice):
            a = 0 if key.start is None else int(key.start)
            b = self.primary_len if key.stop is None else int(key.stop)
            if b <= a:
                return self.primary[0:0]
            if a < SHARD_VSTRIDE:
                return self.primary[a:b:key.step]
            s_idx = (a // SHARD_VSTRIDE) - 1
            base = (s_idx + 1) * SHARD_VSTRIDE
            return self.shards[s_idx][(a - base):(b - base):key.step]
        idx = int(key)
        if idx < SHARD_VSTRIDE:
            return self.primary[idx]
        s_idx = (idx // SHARD_VSTRIDE) - 1
        base = (s_idx + 1) * SHARD_VSTRIDE
        return self.shards[s_idx][idx - base]


def _mask_stub_empty_args_cats(ids_no_eos: np.ndarray, c_arr: np.ndarray, ctok) -> int:
    """Sets `c_arr` to `cat = 10` (`weight = 0.0`) on stubbed `"arguments": {}` spans in `<tool_call>`."""
    n_no_eos = int(len(ids_no_eos))
    if n_no_eos < 4:
        return 0
    if not np.any((c_arr[:n_no_eos] == 6) | (c_arr[:n_no_eos] == 7)):
        return 0
    pb_lens = ctok.pb_lens
    pb = ctok.pb
    # Inspect only tail 2048 tokens first (99.9% of `finish{}` stubs occur on the final turn); fallback full if small
    tail_lo = max(0, n_no_eos - 2048) if n_no_eos > 2048 else 0
    sl = ids_no_eos[tail_lo:n_no_eos]
    b_tail = b"".join(pb[int(t)] for t in sl)
    if b'"arguments"' not in b_tail or b"{}" not in b_tail.replace(b" ", b"").replace(b"\n", b""):
        return 0
    blens = pb_lens[sl].astype(np.int64)
    ends = np.cumsum(blens)
    masked = 0
    for m in _RE_EMPTY_ARGS_BYTES.finditer(b_tail):
        a_b, b_b = m.start(1), m.end()
        t0, t1 = ends.searchsorted((a_b, b_b), side="right")
        g0 = tail_lo + max(0, int(t0) - 1)
        g1 = min(len(c_arr), tail_lo + int(t1) + 1)
        if g1 > g0:
            c_arr[g0:g1] = 10
            masked += (g1 - g0)
    return masked


_WORKER_ENTRY = r"""
import gzip
import json
import os
import sys
import time
import numpy as np

cfg_path = sys.argv[1]
sub_idx = int(sys.argv[2])
stripe_id = int(sys.argv[3])

with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = json.load(f)

code_dir = cfg["code_dir"]
if code_dir not in sys.path:
    sys.path.insert(0, code_dir)

try:
    os.nice(10)
except Exception:
    pass

import model as M
import train as TR
import extra_rnpm as ER

spec = cfg["specs"][sub_idx]
sub_name = str(spec["subset"])
gz_path = str(spec["gz_path"])
n_stripes = max(1, int(spec["n_stripes"]))
shard_dir = str(cfg["shard_dir"])
tok_path = str(cfg["tok_path"])
max_toks = int(cfg["worker_max_toks"])
first_flush_toks = int(cfg["first_flush_toks"])
flush_toks = int(cfg["flush_toks"])
excl_nonsub10 = bool(cfg["excl_nonsub10"])
r2_keep_prob = float(cfg["r2_keep_prob"])
mask_stub = bool(cfg["mask_stub_empty_args"])
deadline = float(cfg["deadline_epoch"])

hold_repos = set(cfg["hold_repos"])
hold_phs = set(int(x) for x in cfg["hold_phs"])
train_res1 = set(cfg["train_res1_repos"])
train_res0_only = set(cfg["train_res0_only_repos"])
train_all = train_res1 | train_res0_only

ctok = M.IsoTikTok.load(tok_path)
tagger = TR.ToolArgsTokenTagger(ctok)
bos_id = int(ctok.bos_id)
eos_id = int(ctok.eos_id)
BOS_STR = "<|begin_of_text|>"
EOS_STR = "<|end_of_text|>"

shard_seq = 0
tot_written = 0
tok_parts = []
cat_parts = []
lens_list = []
phs_list = []
shs_list = []
tiers_list = []
repos_list = []
buf_toks = 0

def flush_now():
    global shard_seq, buf_toks
    if not lens_list:
        return
    base = f"ex_{sub_name}_s{stripe_id}_{shard_seq:04d}"
    u16_p = os.path.join(shard_dir, base + ".u16")
    u8_p = os.path.join(shard_dir, base + ".u8")
    js_tmp = os.path.join(shard_dir, base + ".json.tmp")
    js_p = os.path.join(shard_dir, base + ".json")

    arr_u16 = np.concatenate(tok_parts)
    arr_u8 = np.concatenate(cat_parts)
    with open(u16_p, "wb") as f16:
        f16.write(arr_u16.tobytes())
    with open(u8_p, "wb") as f8:
        f8.write(arr_u8.tobytes())

    meta = {
        "base": base,
        "subset": sub_name,
        "stripe": stripe_id,
        "seq": shard_seq,
        "n_docs": len(lens_list),
        "n_toks": int(len(arr_u16)),
        "lens": lens_list,
        "phs": [int(x) for x in phs_list],
        "shs": [int(x) for x in shs_list],
        "tiers": tiers_list,
        "repos": repos_list,
    }
    with open(js_tmp, "w", encoding="utf-8") as fj:
        json.dump(meta, fj, separators=(",", ":"))
    os.replace(js_tmp, js_p)

    tok_parts.clear()
    cat_parts.clear()
    lens_list.clear()
    phs_list.clear()
    shs_list.clear()
    tiers_list.clear()
    repos_list.clear()
    buf_toks = 0
    shard_seq += 1

if os.path.isfile(gz_path):
    with gzip.open(gz_path, "rb") as gz:
        line_no = -1
        for raw_ln in gz:
            line_no += 1
            if (line_no % n_stripes) != stripe_id:
                continue
            if (line_no & 31) == 0 and time.time() >= deadline:
                break
            if tot_written >= max_toks:
                break
            # Fast byte pre-check before JSON parse
            if b"<think>" not in raw_ln or b"<tool_call>" not in raw_ln:
                continue
            try:
                obj = json.loads(raw_ln)
            except Exception:
                continue
            if not bool(obj.get("resolved")):
                continue
            tx = obj.get("text")
            if not isinstance(tx, str) or "<think>" not in tx or "<tool_call>" not in tx:
                continue

            rk = ER.canon_repo_key(obj.get("repo_key") or obj.get("repo") or "")
            if not rk:
                rk = ER.extract_ws_repo_from_text(tx)
            if rk and rk in hold_repos:
                continue
            if excl_nonsub10:
                # Strict [B][15m-sub10] rule: keep ONLY non-sub10 unseen repositories
                if (not rk) or ER.is_sub10_repo_key(rk):
                    continue

            if (not rk) or (rk not in train_all):
                tier = 0  # R0: novel unseen repository
            elif rk in train_res0_only:
                tier = 1  # R1: rescues resolved=0-only repository
            else:
                tier = 2  # R2: existing resolved=1 repository (deterministic hash cap)
                if r2_keep_prob < 0.999:
                    hv = int.from_bytes( ER.hashlib.blake2b(f"{rk}:{line_no}".encode("utf-8"), digest_size=4).digest(), "little" )
                    if (hv / 4294967296.0) >= r2_keep_prob:
                        continue

            body = tx
            if body.startswith(BOS_STR):
                body = body[len(BOS_STR):]
            if body.endswith(EOS_STR):
                body = body[:-len(EOS_STR)]
            if not body:
                continue

            ids_body = ctok.encode(body)
            n_i = len(ids_body) + 2
            if n_i < 64 or n_i > 262144:
                continue

            arr = np.empty(n_i, dtype=np.uint16)
            arr[0] = bos_id
            arr[1:n_i - 1] = ids_body
            arr[n_i - 1] = eos_id

            ids_no_eos = np.asarray(arr[:n_i - 1], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            if mask_stub:
                ER._mask_stub_empty_args_cats(ids_no_eos, c_arr, ctok)

            ph, sh = TR._compute_doc_hashes_arr(arr, tagger)
            if int(ph) in hold_phs:
                continue

            tok_parts.append(arr)
            cat_parts.append(c_arr)
            lens_list.append(int(n_i))
            phs_list.append(np.uint64(ph))
            shs_list.append(np.uint64(sh))
            tiers_list.append(int(tier))
            repos_list.append(rk if rk else f"__anon_{sub_name}_{line_no}")
            buf_toks += n_i
            tot_written += n_i

            thresh = first_flush_toks if shard_seq == 0 else flush_toks
            if buf_toks >= thresh:
                flush_now()

flush_now()
"""


def _pps_tier_indices(
    doc_indices: np.ndarray,
    repo_ids: np.ndarray,
    eff_lens: np.ndarray,
    target_toks: float,
    epoch: int,
    seed: int,
    repo_alpha: float = 0.5,
) -> np.ndarray:
    """Within-tier repo-mass `m_r^(-alpha)` PPS with Golden-Ratio cross-epoch rotation."""
    n = len(doc_indices)
    if n == 0 or target_toks <= 0.0:
        return np.zeros(0, dtype=np.int64)
    lens = eff_lens[doc_indices].astype(np.float64)
    tot = float(lens.sum())
    if tot <= target_toks * 1.002:
        return doc_indices.copy()

    rids = repo_ids[doc_indices]
    uniq_r, inv_r = np.unique(rids, return_inverse=True)
    r_mass = np.bincount(inv_r, weights=lens, minlength=len(uniq_r))
    med_m = float(np.median(r_mass[r_mass > 0])) if np.any(r_mass > 0) else 1.0
    r_w = np.power(np.maximum(r_mass, 1.0) / max(med_m, 1.0), -float(repo_alpha))
    score = r_w[inv_r]

    lo, hi = 0.0, max(64.0, (target_toks / max(1.0, float(np.min(lens)))) * 8.0)
    for _ in range(44):
        mid = 0.5 * (lo + hi)
        if float(np.sum(np.minimum(1.0, mid * score) * lens)) < target_toks:
            lo = mid
        else:
            hi = mid
    p = np.minimum(1.0, 0.5 * (lo + hi) * score)

    # Sort by repo_id then doc_index for low-variance systematic PPS with Golden-Ratio shift
    order = np.lexsort((doc_indices, inv_r))
    ord_docs = doc_indices[order]
    ord_p = p[order]
    rng = np.random.default_rng((int(seed), 918273))
    u0 = float(rng.random())
    u = (u0 + float(epoch) * PHI) % 1.0
    cc = np.cumsum(ord_p)
    cp = np.empty_like(cc)
    cp[0] = 0.0
    cp[1:] = cc[:-1]
    hit = np.floor(u + cc) > np.floor(u + cp)
    return np.sort(ord_docs[hit])


class RNPMStreamController:
    """Manages runtime-discovered `/data/train/extra` background workers, `VirtualShardMap` mounting, and RNPM sampling."""

    def __init__(
        self,
        *,
        rank: int,
        world: int,
        use_ddp: bool,
        train_dir: str,
        out_dir: str,
        tok_path: str,
        v_toks: VirtualShardMap,
        v_cats: VirtualShardMap,
        prim_offs: np.ndarray,
        prim_sess_hashes: np.ndarray,
        prim_shard_of: np.ndarray,
        eff_shards: int,
        seed: int,
        sub10_proxy: bool,
        target_train_wall: float,
        hold_repos: set,
        hold_phs: set,
        train_res1_repos: set,
        train_res0_only_repos: set,
        extra_max_toks_m: float = 0.0,
        r2_keep_prob: float = 0.50,
    ):
        self.rank = int(rank)
        self.world = int(world)
        self.use_ddp = bool(use_ddp)
        self.v_toks = v_toks
        self.v_cats = v_cats
        self.n_primary = int(len(prim_offs))
        self.eff_shards = max(1, int(eff_shards))
        self.seed = int(seed)
        self.sub10_proxy = bool(sub10_proxy)

        self.all_offs = np.array(prim_offs, dtype=np.int64, copy=True)
        self.all_sess_hashes = np.array(prim_sess_hashes, dtype=np.uint64, copy=True)
        self.all_shard_of = np.array(prim_shard_of, dtype=np.int32, copy=True)

        self._ex_tiers = []
        self._ex_repo_ids = []
        self._ex_lens = []
        self._repo_map = {}
        self._mounted_bases = set()
        self._procs = []
        self._shard_dir = None
        self.workers_done = True
        self.enabled = False
        self.discovery_meta = {}
        self.total_extra_docs = 0
        self.total_extra_toks = 0
        self.tier_doc_counts = [0, 0, 0]

        extra_root = os.path.join(train_dir, "extra")
        init_pkg = None
        if self.rank == 0:
            try:
                n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
                tot_workers = max(2, min(8, n_cpu // 6))
                specs, mask_stub, disc_meta = discover_extra_subsets(
                    train_dir, extra_root, total_workers=tot_workers
                )
                if specs:
                    # Cause N6: NEVER use `/dev/shm`; use disk temp dir (fallback `out_dir`)
                    base_tmp = tempfile.gettempdir()
                    if not os.path.isdir(base_tmp) or os.path.realpath(base_tmp).startswith("/dev/shm"):
                        base_tmp = out_dir
                    shard_dir = tempfile.mkdtemp(prefix="nanotb_rnpm_", dir=base_tmp)
                    os.chmod(shard_dir, 0o755)

                    # Total cap across workers: ~420M tok for 15m-sub10, ~1,100M tok for 60m
                    if float(extra_max_toks_m) > 0.0:
                        cap_toks = int(float(extra_max_toks_m) * 1e6)
                    else:
                        cap_toks = int(420_000_000 if self.sub10_proxy else 1_100_000_000)
                    tot_stripes = max(1, sum(int(s["n_stripes"]) for s in specs))
                    worker_max_toks = max(4_000_000, cap_toks // tot_stripes)
                    first_flush = min(worker_max_toks, 5_000_000 if self.sub10_proxy else 8_000_000)
                    std_flush = min(worker_max_toks, 14_000_000 if self.sub10_proxy else 20_000_000)

                    cfg = {
                        "code_dir": os.path.dirname(os.path.abspath(__file__)),
                        "specs": specs,
                        "shard_dir": shard_dir,
                        "tok_path": os.path.abspath(tok_path),
                        "worker_max_toks": int(worker_max_toks),
                        "first_flush_toks": int(first_flush),
                        "flush_toks": int(std_flush),
                        "excl_nonsub10": bool(self.sub10_proxy),
                        "r2_keep_prob": float(r2_keep_prob),
                        "mask_stub_empty_args": bool(mask_stub),
                        "deadline_epoch": time.time() + max(60.0, float(target_train_wall) * 0.70),
                        "hold_repos": sorted(str(x) for x in hold_repos if x),
                        "hold_phs": [int(x) for x in sorted(hold_phs)],
                        "train_res1_repos": sorted(str(x) for x in train_res1_repos if x),
                        "train_res0_only_repos": sorted(str(x) for x in train_res0_only_repos if x),
                    }
                    cfg_path = os.path.join(shard_dir, "_worker_cfg.json")
                    with open(cfg_path, "w", encoding="utf-8") as fc:
                        json.dump(cfg, fc)

                    env = dict(os.environ)
                    env["CUDA_VISIBLE_DEVICES"] = ""
                    env["OMP_NUM_THREADS"] = "1"
                    env["MKL_NUM_THREADS"] = "1"
                    env["RAYON_NUM_THREADS"] = "1"
                    env["TOKENIZERS_PARALLELISM"] = "false"

                    for s_i, sp in enumerate(specs):
                        for st_i in range(int(sp["n_stripes"])):
                            p = subprocess.Popen(
                                [sys.executable, "-I", "-c", _WORKER_ENTRY, cfg_path, str(s_i), str(st_i)],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                                env=env,
                            )
                            self._procs.append(p)
                    init_pkg = ("ok", True, shard_dir, disc_meta)
                else:
                    init_pkg = ("ok", False, None, disc_meta)
            except BaseException as exc:
                init_pkg = ("err", False, None, {"error": repr(exc)})

        if self.use_ddp:
            box = [init_pkg]
            dist.broadcast_object_list(box, src=0)
            init_pkg = box[0]

        if init_pkg is not None and init_pkg[0] == "ok":
            self.enabled = bool(init_pkg[1])
            self._shard_dir = init_pkg[2]
            self.discovery_meta = dict(init_pkg[3] or {})
            self.workers_done = not self.enabled
        else:
            self.enabled = False
            self.workers_done = True
            self.discovery_meta = dict(init_pkg[3] or {}) if init_pkg else {}

    def poll_and_broadcast(self) -> int:
        """Collective-safe non-blocking shard mount across all DDP ranks (0.0 s GPU wait)."""
        if not self.enabled or self.workers_done:
            return 0

        pkg = None
        if self.rank == 0:
            new_metas = []
            all_done = True
            try:
                for p in self._procs:
                    if p.poll() is None:
                        all_done = False
                if self._shard_dir and os.path.isdir(self._shard_dir):
                    for fn in sorted(os.listdir(self._shard_dir)):
                        if not fn.endswith(".json") or fn.startswith("_"):
                            continue
                        base = fn[:-5]
                        if base in self._mounted_bases:
                            continue
                        u16_p = os.path.join(self._shard_dir, base + ".u16")
                        u8_p = os.path.join(self._shard_dir, base + ".u8")
                        js_p = os.path.join(self._shard_dir, fn)
                        if not (os.path.isfile(u16_p) and os.path.isfile(u8_p)):
                            continue
                        with open(js_p, "r", encoding="utf-8") as fj:
                            meta = json.load(fj)
                        if int(meta.get("n_docs", 0)) > 0 and int(meta.get("n_toks", 0)) > 0:
                            new_metas.append(meta)
            except BaseException:
                new_metas = []
            pkg = (new_metas, bool(all_done))

        if self.use_ddp:
            box = [pkg]
            dist.broadcast_object_list(box, src=0)
            pkg = box[0]

        if pkg is None:
            return 0
        new_metas, all_done = pkg
        mounted_docs = 0
        new_offs_parts = []
        new_sh_parts = []
        new_shard_parts = []

        for meta in new_metas:
            base = str(meta["base"])
            if base in self._mounted_bases:
                continue
            n_toks = int(meta["n_toks"])
            lens = np.asarray(meta["lens"], dtype=np.int64)
            if len(lens) == 0 or int(lens.sum()) != n_toks:
                continue
            u16_p = os.path.join(self._shard_dir, base + ".u16")
            u8_p = os.path.join(self._shard_dir, base + ".u8")
            mm_tok = np.memmap(u16_p, dtype=np.uint16, mode="r", shape=(n_toks,))
            mm_cat = np.memmap(u8_p, dtype=np.uint8, mode="r", shape=(n_toks,))
            vbase_t = self.v_toks.add_shard(mm_tok)
            vbase_c = self.v_cats.add_shard(mm_cat)
            assert vbase_t == vbase_c, "VirtualShardMap desync between toks and cats"

            ends = np.cumsum(lens) + vbase_t
            starts = np.empty_like(ends)
            starts[0] = vbase_t
            if len(ends) > 1:
                starts[1:] = ends[:-1]
            offs_sh = np.stack([starts, ends], axis=1)
            shs = np.asarray([np.uint64(int(x) & 0xFFFFFFFFFFFFFFFF) for x in meta["shs"]], dtype=np.uint64)
            phs = [int(x) & 0xFFFFFFFFFFFFFFFF for x in meta["phs"]]
            sh_of = np.asarray([(ph % self.eff_shards) for ph in phs], dtype=np.int32)

            tiers = [int(t) for t in meta["tiers"]]
            for t_v, rk, ln_v in zip(tiers, meta["repos"], lens):
                rid = self._repo_map.get(rk)
                if rid is None:
                    rid = len(self._repo_map)
                    self._repo_map[rk] = rid
                self._ex_tiers.append(t_v)
                self._ex_repo_ids.append(rid)
                self._ex_lens.append(int(ln_v))
                if 0 <= t_v < 3:
                    self.tier_doc_counts[t_v] += 1

            new_offs_parts.append(offs_sh)
            new_sh_parts.append(shs)
            new_shard_parts.append(sh_of)
            self._mounted_bases.add(base)
            mounted_docs += len(lens)
            self.total_extra_docs += len(lens)
            self.total_extra_toks += n_toks

        if new_offs_parts:
            self.all_offs = np.concatenate([self.all_offs] + new_offs_parts, axis=0)
            self.all_sess_hashes = np.concatenate([self.all_sess_hashes] + new_sh_parts, axis=0)
            self.all_shard_of = np.concatenate([self.all_shard_of] + new_shard_parts, axis=0)

        if all_done:
            self.workers_done = True
        return mounted_docs

    def sample_extra_doc_indices(
        self,
        *,
        prim_eff_toks: float,
        T_stage: int,
        ep: int,
        t_frac: float,
        extra_p_max: float,
        extra_cool_start: float,
        extra_off_frac: float,
        golden_part_tile: bool = True,
    ) -> np.ndarray:
        """Samples global document indices (`>= n_primary`) for epoch `ep` under RNPM tier budgets."""
        if (not self.enabled) or self.total_extra_docs <= 0 or t_frac >= extra_off_frac or extra_p_max <= 0.0:
            return np.zeros(0, dtype=np.int64)

        if t_frac <= extra_cool_start:
            ramp = 1.0
        else:
            span = max(1e-4, float(extra_off_frac) - float(extra_cool_start))
            u = min(1.0, max(0.0, (float(t_frac) - float(extra_cool_start)) / span))
            ramp = 0.5 * (1.0 + math.cos(math.pi * u))

        f_ex = min(0.85, max(0.0, float(extra_p_max) * ramp))
        if f_ex < 0.015:
            return np.zeros(0, dtype=np.int64)

        target_ex_toks = float(prim_eff_toks) * (f_ex / max(0.10, 1.0 - f_ex))
        ex_lens = np.asarray(self._ex_lens, dtype=np.float64)
        if not golden_part_tile:
            ex_lens = np.minimum(ex_lens, float(T_stage))
        ex_tiers = np.asarray(self._ex_tiers, dtype=np.int32)
        ex_rids = np.asarray(self._ex_repo_ids, dtype=np.int32)
        loc_idx = np.arange(len(ex_lens), dtype=np.int64)

        # Tier target shares: 60% R0 (novel repos), 25% R1 (rescued res0-only repos), 15% R2 (capped res1 repos)
        tier_shares = [0.60, 0.25, 0.15]
        tier_pools = [loc_idx[ex_tiers == t] for t in (0, 1, 2)]
        tier_avail = [float(ex_lens[p].sum()) if len(p) else 0.0 for p in tier_pools]
        tot_avail = sum(tier_avail)
        if tot_avail <= 0.0:
            return np.zeros(0, dtype=np.int64)
        target_ex_toks = min(target_ex_toks, tot_avail)

        # Allocate with waterfall redistribution across non-empty tiers
        tier_targets = [target_ex_toks * s for s in tier_shares]
        shortfall = 0.0
        for t in (0, 1, 2):
            if tier_targets[t] > tier_avail[t]:
                shortfall += tier_targets[t] - tier_avail[t]
                tier_targets[t] = tier_avail[t]
        if shortfall > 1.0:
            for t in (0, 1, 2):
                slack = max(0.0, tier_avail[t] - tier_targets[t])
                if slack > 0.0:
                    add = min(slack, shortfall)
                    tier_targets[t] += add
                    shortfall -= add

        picked_parts = []
        for t in (0, 1, 2):
            if len(tier_pools[t]) > 0 and tier_targets[t] >= 256.0:
                sel_loc = _pps_tier_indices(
                    tier_pools[t], ex_rids, ex_lens, tier_targets[t],
                    epoch=int(ep), seed=self.seed + 1009 * (t + 1),
                )
                if len(sel_loc) > 0:
                    picked_parts.append(sel_loc + self.n_primary)

        if not picked_parts:
            return np.zeros(0, dtype=np.int64)
        return np.sort(np.concatenate(picked_parts))

    def stop_workers(self):
        if self.rank == 0:
            for p in self._procs:
                try:
                    if p.poll() is None:
                        p.terminate()
                except Exception:
                    pass
            for p in self._procs:
                try:
                    p.wait(timeout=1.5)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            self._procs.clear()
        self.workers_done = True

    def close(self, cleanup_files: bool = True):
        self.stop_workers()
        self.v_toks.clear_shards()
        self.v_cats.clear_shards()
        if cleanup_files and self.rank == 0 and self._shard_dir and os.path.isdir(self._shard_dir):
            try:
                shutil.rmtree(self._shard_dir, ignore_errors=True)
            except Exception:
                pass
            self._shard_dir = None
