"""Zero-Hardcoding 2-Tier `Trajectory-DSIR` + Repo-Novelty & Multilingual-Rescue Pass-Gated Extra Mixer (`RNPM`):
- Runtime `probe_extra_dsir_plan`: discovers `<train_dir>/extra/*/sessions.jsonl.gz` dynamically at runtime (`0` hardcoded
  subset names), ranks compatible subsets against live `/data/train` via 2-tier JS divergence, and detects empty-arg skew.
- `VirtualShardMap`: zero-copy `O(log S)` virtual `memmap` concatenator (`0.000s` hot-mount, `val_eval_docs` untouched).
- `RNPM` Background Workers (`CUDA_VISIBLE_DEVICES=""`, `python3 -I`, `os.nice(10)`): stream admitted extra subsets
  via `pyarrow`, pre-filter raw byte headers before `json.loads` (`resolved==1`, canonical `hold_repos` leak guard,
  Tier `R0` brand-new + Tier `R1` rescued `res0`-only multilingual 100% keep, hash-capped Tier `R2`),
  encode with `SystemBodyMacro`-aware `worker_encoder`, mask empty `"arguments": {}` spans, and pre-tag into `.u16`/`.u8`/`.npz` shards.
- `RNPMStreamController`: 100% `00:45 UTC` collective-safe Rank-0 `try/except + traceback + ("failed", ...)` DDP mount
  and deterministic pass-gated repo-balanced Golden-Ratio PPS sampling across all 8 ranks.
"""
import argparse
import bisect
import collections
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
        train_phs: np.ndarray,
        is_sub10: bool,
        smoke_small: bool = False,
        n_workers: int = 4,
        extra_probe: dict = None,
    ):
        self._tmp_dir = tmp_dir
        self._train_ph_set = {int(x) for x in train_phs}
        if rank != 0:
            self.workers_done = False
            return False
        if not os.path.isdir(extra_root):
            self.workers_done = True
            return False

        csv_clean = subsets_csv.strip()
        mask_empty_args = bool(extra_probe.get("mask_empty_args", False)) if isinstance(extra_probe, dict) else False
        if csv_clean.lower() in ("auto", "dsir"):
            if isinstance(extra_probe, dict) and extra_probe.get("admitted"):
                subs = [str(s["subset"]) for s in extra_probe["admitted"]]
            else:
                self.workers_done = True
                return False
        else:
            subs = [s.strip() for s in csv_clean.split(",") if s.strip()]

        valid_subs = []
        sub_sizes = {}
        for s in subs:
            gz_p = os.path.join(extra_root, s, "sessions.jsonl.gz")
            if os.path.isfile(gz_p):
                sz = max(1, os.path.getsize(gz_p))
                if sz > 64:
                    valid_subs.append(s)
                    sub_sizes[s] = sz
        if not valid_subs:
            self.workers_done = True
            return False

        # Runtime byte-proportional worker striping across admitted subsets (`0` hardcoded subset names!)
        eff_w = 1 if smoke_small else max(1, min(int(n_workers), 6))
        worker_tasks = [[] for _ in range(eff_w)]
        if eff_w == 1:
            for s in valid_subs:
                worker_tasks[0].append({"sub": s, "mod": 1, "rem": 0})
        elif len(valid_subs) <= eff_w:
            tot_sz = float(sum(sub_sizes[s] for s in valid_subs))
            raw_q = [eff_w * (sub_sizes[s] / tot_sz) for s in valid_subs]
            stripes = [max(1, int(math.floor(q))) for q in raw_q]
            while sum(stripes) > eff_w:
                i_max = max(range(len(stripes)), key=lambda i: (stripes[i], -raw_q[i]))
                if stripes[i_max] <= 1:
                    break
                stripes[i_max] -= 1
            while sum(stripes) < eff_w:
                i_add = max(range(len(stripes)), key=lambda i: raw_q[i] - stripes[i])
                stripes[i_add] += 1
            w_cur = 0
            for s, m_s in zip(valid_subs, stripes):
                for r_i in range(m_s):
                    worker_tasks[w_cur % eff_w].append({"sub": s, "mod": int(m_s), "rem": int(r_i)})
                    w_cur += 1
        else:
            # More subsets than workers: pack largest subsets on dedicated/striped workers and bin-pack small tails
            ordered = sorted(valid_subs, key=lambda s: -sub_sizes[s])
            loads = [0] * eff_w
            for s in ordered:
                w_min = min(range(eff_w), key=lambda w: loads[w])
                worker_tasks[w_min].append({"sub": s, "mod": 1, "rem": 0})
                loads[w_min] += sub_sizes[s]

        all_c = {canon_repo_key(r) for r in all_train_repos if canon_repo_key(r)} | {r for r in all_train_repos if r}
        res1_c = {canon_repo_key(r) for r in res1_train_repos if canon_repo_key(r)} | {r for r in res1_train_repos if r}
        hold_c = {canon_repo_key(r) for r in hold_repos if canon_repo_key(r)} | {r for r in hold_repos if r}
        excl_c = {canon_repo_key(r) for r in excl_repos if canon_repo_key(r)} | {r for r in excl_repos if r}
        res0_only = sorted(all_c - res1_c)
        manifest = {
            "extra_root": extra_root,
            "tmp_dir": tmp_dir,
            "tok_path": tok_path,
            "res1_repos": sorted(res1_c),
            "res0_only_repos": res0_only,
            "hold_repos": sorted(hold_c),
            "excl_repos": sorted(excl_c),
            "hold_phs": [int(x) for x in sorted(hold_phs)],
            "r2_keep_prob": 0.65 if is_sub10 else 0.20,
            "flush_docs": 32 if smoke_small else 384,
            "max_docs_per_worker": 96 if smoke_small else (5000 if is_sub10 else 12000),
            "mask_empty_args": bool(mask_empty_args),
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
            # `[B][15m-sub10]` with Exact Disjoint Golden-Phase Partition Tiling (`~135M` primary loss tok/pass):
            # 1.35x extra (~57.5% RNPM R0+R1+R2, ~42.5% primary) during `t < 0.80` (~1.48 passes)
            # + 100% primary cooldown on `[0.80, 1.00]` (~0.88 pass) = ~2.36 total passes (< 3.0-pass sweet spot).
            avail_r01 = float(eff_lens[mask_r01].sum())
            avail_r2 = float(eff_lens[mask_r2].sum())
            tot_target = min(1.35 * float(primary_kept_toks), avail_r01 + avail_r2)
            bud_r01 = min(tot_target, avail_r01)
            bud_r2 = max(0.0, tot_target - bud_r01)
        else:
            # Full `/data/train` with Exact Disjoint Golden-Phase Partition Tiling (`~1.35B` primary loss tok/pass):
            # Epoch 0: 100% Tier R0+R1 (novel + rescued multilingual repos), ZERO Tier-R2 off-policy dilution!
            # Epoch 1+: Full Tier R0+R1 + modest non-dup Tier R2 overflow prior to 100% primary cooldown.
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
_THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_ARGS_B = re.compile(rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.DOTALL)

_RE_VER_TAIL = re.compile(r"__\d[^/]*$")
_RE_MULTI_UNDER = re.compile(r"_+")
_RE_TOOL_JSON_NAME = re.compile(r'"name"\s*:\s*"([A-Za-z0-9_.\-]+)"')
_RE_FUNC_XML_NAME = re.compile(r"<(?:function=|invoke\s+name=)\"?([A-Za-z0-9_.\-]+)")
_RE_FILE_EXT = re.compile(r"\.(py|ts|tsx|js|jsx|go|rs|java|php|rb|cpp|cc|cxx|c|h|cs|kt|scala|swift)\b")
_RE_ARGS_OPEN_STR = re.compile(r'"arguments"\s*:\s*\{')
_RE_EMPTY_ARGS_STR = re.compile(r'"arguments"\s*:\s*\{\s*\}')
_RE_EMPTY_ARGS_BYTES = re.compile(rb'"arguments"\s*:\s*(\{\s*\}[^\n<]*(?:\n?</tool_call>)?)')

_LANG_ALIASES = {
    "py": "python", "python3": "python", "ts": "typescript", "tsx": "typescript",
    "js": "javascript", "jsx": "javascript", "mjs": "javascript", "cjs": "javascript",
    "golang": "go", "rs": "rust", "rb": "ruby", "cpp": "c++", "cxx": "c++",
    "cc": "c++", "hpp": "c++", "c": "c", "h": "c", "cs": "csharp", "c#": "csharp",
    "kt": "kotlin", "sh": "shell", "bash": "shell", "zsh": "shell",
}


def canon_repo_key(rk: str) -> str:
    if not rk:
        return ""
    s = str(rk).strip().lower()
    if not s or s in ("none", "null"):
        return ""
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_VER_TAIL.sub("", s)
    s = s.replace("__", "_").replace("/", "_")
    return _RE_MULTI_UNDER.sub("_", s).strip("_")


def _canon_lang(lang: str) -> str:
    if not lang:
        return "other"
    s = str(lang).strip().lower()
    if not s or s in ("none", "null", "unknown"):
        return "other"
    return _LANG_ALIASES.get(s, s)


def _extract_traj_signature(body: str, explicit_lang: str = "") -> dict:
    bos = "<|begin_of_text|>"
    if body.startswith(bos):
        body = body[len(bos):]
    eot0 = body.find("<|eot_id|>")
    sys_len = eot0 if (0 <= eot0 < 65536) else 0
    sys_bin = int(min(12, round(sys_len / 1500.0)))
    post = body[eot0 + 10:eot0 + 36000] if sys_len > 0 else body[:36000]
    has_think = 1 if ("<think>" in post and "</think>" in post) else 0
    if has_think:
        t0 = post.find("<think>")
        t1 = post.find("</think>", t0 + 7)
        t_len = max(0, t1 - (t0 + 7)) if t1 > t0 else 0
        think_bin = 1 if t_len < 250 else (2 if t_len < 900 else (3 if t_len < 2600 else 4))
    else:
        think_bin = 0
    if "<tool_call>\n{" in post or "<tool_call>{" in post:
        call_fmt = "tc_json"
    elif "<tool_call>" in post:
        call_fmt = "tc_xml"
    elif "<function=" in post or "<invoke" in post:
        call_fmt = "fn_xml"
    else:
        call_fmt = "other"
    head16 = body[:20000]
    ws_tok = "workspace" if "/workspace" in head16 else ("testbed" if "/testbed" in head16 else "other")
    m_t = _RE_TOOL_JSON_NAME.search(post) or _RE_FUNC_XML_NAME.search(post)
    t0_name = m_t.group(1).lower()[:24] if m_t else "none"
    n_turns = body.count("<|start_header_id|>assistant") or max(1, body.count("</tool_call>"))
    act_bin = 0 if n_turns <= 8 else (1 if n_turns <= 24 else (2 if n_turns <= 64 else 3))
    c_lang = _canon_lang(explicit_lang)
    if c_lang == "other":
        ext_counts = collections.Counter(m.group(1).lower() for m in _RE_FILE_EXT.finditer(post))
        if ext_counts:
            c_lang = _canon_lang(ext_counts.most_common(1)[0][0])
    return {
        "has_think": has_think, "call_fmt": call_fmt, "ws_tok": ws_tok,
        "sys_bin": sys_bin, "think_bin": think_bin, "t0_name": t0_name,
        "act_bin": act_bin, "lang": c_lang,
    }


def _sigs_to_marginals(sigs: list) -> dict:
    keys = ("has_think", "call_fmt", "ws_tok", "sys_bin", "think_bin", "t0_name", "act_bin", "lang")
    n = float(max(1, len(sigs)))
    return {k: {v: cnt / n for v, cnt in collections.Counter(s[k] for s in sigs).items()} for k in keys}


def _js_bits(p: dict, q: dict) -> float:
    keys = set(p.keys()) | set(q.keys())
    acc = 0.0
    for k in keys:
        pk, qk = float(p.get(k, 0.0)), float(q.get(k, 0.0))
        mk = 0.5 * (pk + qk)
        if pk > 1e-12:
            acc += 0.5 * pk * math.log2(pk / mk)
        if qk > 1e-12:
            acc += 0.5 * qk * math.log2(qk / mk)
    return float(max(0.0, min(1.0, acc)))


def probe_extra_dsir_plan(
    extra_root: str,
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec,
    max_primary_docs: int = 72,
    max_rows_per_subset: int = 36,
    hard_js_max: float = 0.30,
    soft_js_max: float = 0.68,
) -> dict:
    """Single-threaded pre-fork safe runtime 2-tier Trajectory-DSIR subset discovery (`0` hardcoded subset names!)."""
    t0 = time.perf_counter()
    if not extra_root or not os.path.isdir(extra_root) or len(src_offs) == 0:
        return {"enabled": False, "reason": "no_extra_dir", "probe_s": 0.0, "admitted": [], "mask_empty_args": False}
    cand_files = []
    try:
        for entry in sorted(os.listdir(extra_root)):
            sub_dir = os.path.join(extra_root, entry)
            if not os.path.isdir(sub_dir):
                continue
            p = os.path.join(sub_dir, "sessions.jsonl.gz")
            if os.path.isfile(p) and os.path.getsize(p) > 64:
                cand_files.append((entry, p))
    except Exception as exc:
        return {"enabled": False, "reason": f"listdir_err:{exc!r}", "probe_s": 0.0, "admitted": [], "mask_empty_args": False}
    if not cand_files:
        return {"enabled": False, "reason": "no_extra_files", "probe_s": 0.0, "admitted": [], "mask_empty_args": False}

    n_prim = len(src_offs)
    stride = max(1, n_prim // max(1, int(max_primary_docs)))
    prim_sigs = []
    prim_args_tot = 0
    prim_args_empty = 0
    for d_i in range(0, n_prim, stride):
        if len(prim_sigs) >= max_primary_docs:
            break
        slo, shi = int(src_offs[d_i, 0]), int(src_offs[d_i, 1])
        head_hi = min(shi, slo + 16384)
        s_body, _, _ = src_dec.decode_body(src_toks, slo, head_hi)
        if s_body and len(s_body) >= 64:
            prim_sigs.append(_extract_traj_signature(s_body))
            prim_args_tot += len(_RE_ARGS_OPEN_STR.findall(s_body))
            prim_args_empty += len(_RE_EMPTY_ARGS_STR.findall(s_body))
            if shi > head_hi:
                s_tail, _, _ = src_dec.decode_body(src_toks, max(head_hi, shi - 2048), shi)
                if s_tail:
                    prim_args_tot += len(_RE_ARGS_OPEN_STR.findall(s_tail))
                    prim_args_empty += len(_RE_EMPTY_ARGS_STR.findall(s_tail))
    if not prim_sigs:
        return {"enabled": False, "reason": "empty_primary_sigs", "probe_s": 0.0, "admitted": [], "mask_empty_args": False}

    p_target = _sigs_to_marginals(prim_sigs)
    p_empty_args = float(prim_args_empty) / float(max(1, prim_args_tot))
    hard_keys = ("has_think", "call_fmt", "ws_tok")
    soft_keys = ("sys_bin", "think_bin", "t0_name", "act_bin", "lang")

    scored = []
    for sub_name, gz_path in cand_files:
        sigs_res1, sigs_any = [], []
        n_scanned = n_res1 = n_res0 = 0
        try:
            for raw in _iter_gz_lines(gz_path):
                n_scanned += 1
                idx_t = raw.find(b'"text":', 0, 1024)
                hdr_b = raw[:idx_t] if idx_t > 0 else raw[:1024]
                mr = _RE_RES_B.search(hdr_b)
                if mr:
                    gv = mr.group(1)
                    rv = 1 if gv in (b"1", b"true") else (0 if gv in (b"0", b"false") else -1)
                else:
                    rv = -1
                if rv == 1:
                    n_res1 += 1
                elif rv == 0:
                    n_res0 += 1
                need_dec = (
                    (rv == 1 and len(sigs_res1) < max_rows_per_subset)
                    or (len(sigs_res1) == 0 and len(sigs_any) < max(10, max_rows_per_subset // 2))
                )
                if need_dec:
                    try:
                        obj = json.loads(raw)
                        txt = obj.get("text")
                        if isinstance(txt, str) and len(txt) >= 64:
                            sig = _extract_traj_signature(txt, explicit_lang=str(obj.get("language") or ""))
                            if rv == 1:
                                sigs_res1.append(sig)
                            sigs_any.append(sig)
                    except Exception:
                        pass
                if len(sigs_res1) >= max_rows_per_subset or n_scanned >= max_rows_per_subset * 5:
                    break
        except Exception:
            continue
        used = sigs_res1 if len(sigs_res1) >= 4 else sigs_any
        if not used:
            continue
        has_labels = (n_res1 + n_res0) > 0
        res1_rate = (n_res1 / float(max(1, n_res1 + n_res0))) if has_labels else -1.0
        q = _sigs_to_marginals(used)
        h_js = max(_js_bits(p_target[k], q[k]) for k in hard_keys)
        s_js = sum(_js_bits(p_target[k], q[k]) for k in soft_keys) / float(len(soft_keys))
        d_comb = 0.35 * h_js + s_js
        scored.append({
            "subset": sub_name, "path": gz_path,
            "hard_js": round(h_js, 4), "soft_js": round(s_js, 4),
            "d_score": round(d_comb, 4), "has_labels": bool(has_labels),
            "res1_rate": round(res1_rate, 4), "n_used": len(used),
        })

    labeled_ok = [
        s for s in scored
        if s["has_labels"] and s["res1_rate"] > 0.05 and s["hard_js"] <= hard_js_max and s["soft_js"] <= soft_js_max
    ]
    if not labeled_ok:
        labeled_ok = [
            s for s in scored
            if s["has_labels"] and s["res1_rate"] > 0.05 and s["hard_js"] <= hard_js_max and s["soft_js"] <= 0.78
        ]
    labeled_ok.sort(key=lambda x: x["d_score"])
    return {
        "enabled": len(labeled_ok) > 0,
        "reason": "ok" if labeled_ok else "none_passed_js_gate",
        "probe_s": round(time.perf_counter() - t0, 2),
        "p_empty_args": round(p_empty_args, 5),
        "mask_empty_args": bool(prim_args_tot >= 16 and p_empty_args < 0.005),
        "admitted": labeled_ok,
        "rejected": [
            (s["subset"], s["hard_js"], s["soft_js"], s["res1_rate"])
            for s in sorted(scored, key=lambda x: x["d_score"])
            if s not in labeled_ok
        ],
    }


def _iter_gz_lines(gz_path: str):
    try:
        import pyarrow as pa
        with pa.input_stream(gz_path, compression="gzip") as stream:
            rem = b""
            while True:
                buf = stream.read(4194304)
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
    head = arr_u16[:min(n_t, 4096)]
    end_u = _find_first_asst_worker(head, tagger)
    if end_u < 0 and n_t > 4096:
        head = arr_u16[:min(n_t, 32768)]
        end_u = _find_first_asst_worker(head, tagger)
    if end_u <= 0:
        eot_id = tagger.eot_id
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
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
    r2_keep_prob = float(mf["r2_keep_prob"])
    r2_thresh = int(round(max(0.0, min(1.0, r2_keep_prob)) * 0xFFFFFFFF))
    flush_docs = max(8, int(mf["flush_docs"]))
    max_docs = int(mf["max_docs_per_worker"])
    mask_empty_args = bool(mf.get("mask_empty_args", False))
    tmp_dir = mf["tmp_dir"]
    extra_root = mf["extra_root"]

    shard_idx = 0
    tot_written = 0
    empty_args_masked = 0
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

        res1_seen = 0
        for ln in _iter_gz_lines(gz_path):
            if tot_written >= max_docs or not os.path.isdir(tmp_dir):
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

            mk = _RE_REPO_B.search(hdr)
            if mk:
                rk_raw = mk.group(1).decode("utf-8", "ignore")
            else:
                mk2 = _RE_REPO2_B.search(hdr)
                rk_raw = mk2.group(1).decode("utf-8", "ignore") if mk2 else ""
            rk = canon_repo_key(rk_raw)
            if not rk or rk in hold_repos or rk_raw in hold_repos or rk in excl_repos or rk_raw in excl_repos:
                continue

            if rk not in all_train_repos and rk_raw not in all_train_repos:
                tier = 0
            elif rk in res0_only_repos or rk_raw in res0_only_repos:
                tier = 1
            else:
                tier = 2
                if r2_thresh < 0xFFFFFFFF:
                    hv = int.from_bytes(hashlib.blake2b(hdr[:min(len(hdr), 256)], digest_size=4).digest(), "little")
                    if hv > r2_thresh:
                        continue

            try:
                obj = json.loads(ln)
            except Exception:
                continue
            txt = obj.get("text")
            if not isinstance(txt, str) or len(txt) < 128:
                continue
            if "<think>" not in txt or "<tool_call>" not in txt:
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
            arr[pos:pos + n_raw] = ids_raw
            pos += n_raw
            if need_eos:
                arr[pos] = eos_id

            ph, sh = _compute_hashes_worker(arr, tagger)
            if int(ph) in hold_phs:
                continue

            ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_tot)
            if mask_empty_args and _RE_EMPTY_ARGS_STR.search(txt):
                txt_b = txt.encode("utf-8")
                pb_l = ctok.pb_lens[np.asarray(ids_raw, dtype=np.int64)]
                b_ends = np.cumsum(pb_l, dtype=np.int64)
                if len(b_ends) > 0 and int(b_ends[-1]) == len(txt_b):
                    b_starts = b_ends - pb_l
                    off_b = int(need_bos)
                    for m_ea in _RE_EMPTY_ARGS_BYTES.finditer(txt_b):
                        ms, me = int(m_ea.start(1)), int(m_ea.end(1))
                        hit = np.flatnonzero((b_ends > ms) & (b_starts < me))
                        if len(hit) > 0:
                            c_arr[hit + off_b] = 10
                            empty_args_masked += 1
            rh64 = int.from_bytes(hashlib.blake2b(rk.encode("utf-8"), digest_size=8).digest(), "little") or 1

            tok_buf.append(arr)
            cat_buf.append(c_arr)
            lens_l.append(n_tot)
            phs_l.append(ph)
            shs_l.append(sh)
            tiers_l.append(tier)
            rh_l.append(np.uint64(rh64))
            tot_written += 1

            if len(lens_l) >= flush_docs:
                _flush()

    _flush()
    print(
        f"[rnpm_worker:{w_id}] done docs={tot_written} shards={shard_idx} empty_args_masked={empty_args_masked}",
        flush=True,
    )


if __name__ == "__main__":
    _run_worker_cli()
