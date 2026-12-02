"""Background CPU-only `/data/train/extra/` OpenHands `resolved=1` `<think>` Multi-Repo Pool Builder.

Streams `extra/{b4, b1, b3, a}` END-TO-END during Stage 1 (`os.nice(10)`, `CUDA_VISIBLE_DEVICES=""`) with:
  1. 4 independent forked OS scanner processes (one per `.jsonl.gz` subset — ZERO shared GIL across gzip streams)
     using C `zlib.decompressobj` + C `bytes.split(b"\\n")`.
  2. Zero-parse C-substring byte-header prefilter (`resolved == 1`, `<think>` + `<tool_call>`, uniform whole-file
     `zlib.crc32` subsampling to defeat the `b4`/`b1` disk language-sorting trap, `per_repo_cap`, and holdout repo
     shield) BEFORE `json.loads` or IPC queueing — reducing IPC volume by >12x.
  3. Forked `CopyTikTok` (`SystemBodyMacro`) + 9-category `ToolArgsTokenTagger` + `blake2b` encoder worker processes.
  4. Deterministic `(sub_idx, seq_id)` sorting so output shards are reproducible across process schedules.
"""
import collections
import json
import multiprocessing
import os
import queue
import re
import shutil
import subprocess
import sys
import time
import zlib

import numpy as np

_RE_HDR_RES = re.compile(rb'"resolved"\s*:\s*(true|false|-?\d+|null)')
_RE_HDR_REPO = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_HDR_REPO2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')

# Curated OpenHands `<think>` + `resolved=1` subsets scanned END-TO-END via uniform CRC32 header thinning
# (eliminating the `b4`/`b1` disk language-sorting trap so Go/TS/JS/Rust/PHP/Java at file tails are sampled equally):
#   tuple: (subset_name, per_repo_cap, max_kept_safety_cap, rel_weight, accept_prob)
#   - `b4` (Tier-0 mirror twin, JS=0.0326, `2f9706e8` sys, multi-lang): 80% uniform end-to-end scan (`rel_w=1.00`)
#   - `b1` (Tier-1 exact lang match, JS=0.0810, `2f9706e8` sys): 22% uniform end-to-end scan (`rel_w=0.96`)
#   - `b3` (Tier-2 multi-lang 65% non-Py, JS=0.0631, `2f9706e8` sys): 45% uniform end-to-end scan (`rel_w=0.90`)
#   - `a`  (Tier-2 +1,420 new Py repos, `dc67b3a6` sys): 25% uniform end-to-end scan (`rel_w=0.68`)
DEFAULT_EXTRA_SUBSETS = (
    ("b4", 3, 7500, 1.00, 0.80),
    ("b1", 3, 6500, 0.96, 0.22),
    ("b3", 3, 4500, 0.90, 0.45),
    ("a", 2, 3500, 0.68, 0.25),
)

_SHARD_CTX = None


def _iter_zlib_gz_chunks(path: str, read_bytes: int = 8 << 20):
    """Pure C `zlib` streaming gzip reader (supports single-member & concatenated multi-member `.gz` files)."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    with open(path, "rb") as f:
        while True:
            buf = f.read(read_bytes)
            if not buf:
                tail = d.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = d.decompress(buf)
                if out:
                    yield out
                if d.eof:
                    rem = d.unused_data
                    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    break


def _normalize_shield_sets(shield_repos):
    exact = set()
    short = set()
    for r in (shield_repos or ()):
        if not r:
            continue
        rl = str(r).strip().lower()
        if not rl:
            continue
        exact.add(rl)
        if rl.startswith("path:"):
            s = rl[5:].strip()
            if len(s) >= 2:
                short.add(s)
        elif "_" in rl:
            s = rl.split("_", 1)[1].strip()
            if len(s) >= 3:
                short.add(s)
        elif len(rl) >= 3:
            short.add(rl)
    return exact, short


def _is_repo_shielded(rk: str, shield_exact: set, shield_short: set) -> bool:
    if not rk:
        return False
    rl = rk.lower()
    if rl in shield_exact:
        return True
    s = rl[5:] if rl.startswith("path:") else (rl.split("_", 1)[1] if "_" in rl else rl)
    return bool(s and s in shield_short)


def _hdr_is_resolved_true(hdr: bytes) -> bool:
    if (
        b'"resolved": true' in hdr
        or b'"resolved":true' in hdr
        or b'"resolved": 1' in hdr
        or b'"resolved":1' in hdr
    ):
        return True
    if b'"resolved": false' in hdr or b'"resolved":false' in hdr or b'"resolved": 0' in hdr or b'"resolved":0' in hdr:
        return False
    mr = _RE_HDR_RES.search(hdr)
    return (mr is not None) and (mr.group(1) in (b"1", b"true"))


def _scanner_proc_main(spec, work_q, scan_deadline: float, shield_exact: set, shield_short: set, tmp_dir: str):
    """Dedicated OS process for streaming & header-filtering one `.jsonl.gz` subset with zero GIL contention."""
    s_idx, s_name, gz_p, r_cap, mx_kept, r_w, acc_p = spec
    crc_thresh = 0xFFFFFFFF if acc_p >= 0.9999 else int(round(float(acc_p) * 4294967295.0))
    repo_cnt = collections.Counter()
    scanned = 0
    cand_kept = 0
    seq_id = 0
    timed_out = False
    rem = b""
    cur_batch = []
    batch_sz = 8 if (0 < mx_kept <= 32) else 24

    def _flush_batch():
        nonlocal seq_id
        if not cur_batch:
            return
        payload = (s_idx, seq_id, r_w, list(cur_batch))
        cur_batch.clear()
        seq_id += 1
        while True:
            try:
                work_q.put(payload, timeout=0.5)
                return
            except queue.Full:
                if time.perf_counter() >= scan_deadline + 15.0:
                    return

    def _consider_line(raw_ln: bytes):
        nonlocal cand_kept
        if len(raw_ln) < 512:
            return
        hdr = raw_ln[:1280]
        t_pos = hdr.find(b'"text":')
        if t_pos > 0:
            hdr = hdr[:t_pos]
        if not _hdr_is_resolved_true(hdr):
            return
        if crc_thresh < 0xFFFFFFFF and (zlib.crc32(raw_ln[:384]) & 0xFFFFFFFF) > crc_thresh:
            return
        if (b"<think>" not in raw_ln) or (b"<tool_call>" not in raw_ln):
            return
        mk = _RE_HDR_REPO.search(hdr) or _RE_HDR_REPO2.search(hdr)
        rk = mk.group(1).decode("utf-8", "ignore").strip().lower() if mk else ""
        if rk:
            if _is_repo_shielded(rk, shield_exact, shield_short):
                return
            if r_cap > 0 and repo_cnt[rk] >= r_cap:
                return
            repo_cnt[rk] += 1
        cur_batch.append((raw_ln, rk))
        cand_kept += 1
        if len(cur_batch) >= batch_sz:
            _flush_batch()

    try:
        for chunk in _iter_zlib_gz_chunks(gz_p):
            if time.perf_counter() >= scan_deadline:
                timed_out = True
                break
            parts = chunk.split(b"\n")
            if rem:
                parts[0] = rem + parts[0]
            rem = parts.pop()
            for raw_l in parts:
                if not raw_l:
                    continue
                scanned += 1
                _consider_line(raw_l)
                if mx_kept > 0 and cand_kept >= mx_kept:
                    break
                if (scanned & 255) == 0 and time.perf_counter() >= scan_deadline:
                    timed_out = True
                    break
            if (mx_kept > 0 and cand_kept >= mx_kept) or timed_out:
                break
        if (not timed_out) and (mx_kept <= 0 or cand_kept < mx_kept) and rem:
            scanned += 1
            _consider_line(rem)
            rem = b""
        if cur_batch:
            _flush_batch()
    finally:
        stat_p = os.path.join(tmp_dir, f"_exscan_{s_idx}.json")
        tmp_sp = stat_p + f".tmp.{os.getpid()}"
        try:
            with open(tmp_sp, "w", encoding="utf-8") as fs:
                json.dump(
                    {"subset": s_name, "scanned": int(scanned), "timed_out": bool(timed_out)},
                    fs,
                )
            os.replace(tmp_sp, stat_p)
        except Exception:
            pass


def _encode_batch_task(task):
    sub_idx, seq_id, rel_w, raw_items = task
    ctok, tagger, compute_hashes_fn, extract_repo_fn, shield_exact, shield_short, tmp_dir = _SHARD_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)

    texts = []
    repos = []
    for raw_ln, rk_hint in raw_items:
        try:
            obj = json.loads(raw_ln)
        except Exception:
            continue
        rv = obj.get("resolved")
        if rv is not True and rv != 1:
            continue
        txt = obj.get("text") or ""
        if len(txt) < 512 or ("<think>" not in txt) or ("<tool_call>" not in txt):
            continue
        rk = rk_hint
        if not rk:
            rk = str(obj.get("repo_key") or obj.get("repo") or "").strip().lower()
            if not rk:
                rk = extract_repo_fn(txt)
        if _is_repo_shielded(rk, shield_exact, shield_short):
            continue
        texts.append(txt)
        repos.append(rk)

    if not texts:
        return None

    enc_list = ctok.encode_batch(texts, num_threads=1)
    tok_parts = []
    cat_parts = []
    lens_list = []
    repos_kept = []
    rels_list = []
    phs_list = []
    shs_list = []

    for ids, rk_b in zip(enc_list, repos):
        need_bos = (len(ids) == 0) or (int(ids[0]) != bos_id)
        need_eos = (len(ids) == 0) or (int(ids[-1]) != eos_id)
        n_i = len(ids) + int(need_bos) + int(need_eos)
        if n_i < 256 or n_i > 196608:
            continue
        arr = np.empty(n_i, dtype=np.uint16)
        p_w = 0
        if need_bos:
            arr[0] = bos_id
            p_w = 1
        if ids:
            arr[p_w:p_w + len(ids)] = ids
            p_w += len(ids)
        if need_eos:
            arr[p_w] = eos_id
        ids_no_eos = np.asarray(arr[:-1], dtype=np.int64)
        c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
        ph, sh = compute_hashes_fn(arr, tagger)
        tok_parts.append(arr)
        cat_parts.append(c_arr)
        lens_list.append(n_i)
        repos_kept.append(rk_b)
        rels_list.append(float(rel_w))
        phs_list.append(np.uint64(ph))
        shs_list.append(np.uint64(sh))

    if not tok_parts:
        return None

    u16_p = os.path.join(tmp_dir, f"_exb_{sub_idx}_{seq_id}.u16")
    u8_p = os.path.join(tmp_dir, f"_exb_{sub_idx}_{seq_id}.u8")
    with open(u16_p, "wb") as f16:
        f16.write(np.concatenate(tok_parts).tobytes())
    with open(u8_p, "wb") as f8:
        f8.write(np.concatenate(cat_parts).tobytes())

    return (
        sub_idx,
        seq_id,
        np.asarray(lens_list, dtype=np.int64),
        repos_kept,
        np.asarray(rels_list, dtype=np.float32),
        np.asarray(phs_list, dtype=np.uint64),
        np.asarray(shs_list, dtype=np.uint64),
        u16_p,
        u8_p,
    )


def _encoder_worker_main(wid: int, work_q, res_q, hard_deadline: float):
    try:
        os.nice(6)
    except OSError:
        pass
    try:
        while time.perf_counter() < hard_deadline:
            try:
                item = work_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            out = _encode_batch_task(item)
            if out is not None:
                res_q.put(("batch", out))
    finally:
        res_q.put(("done", wid))


def _run_coordinator(cfg_path: str):
    global _SHARD_CTX
    t0 = time.perf_counter()
    try:
        os.nice(6)
    except OSError:
        pass

    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    timeout_s = float(cfg["timeout_s"])
    if timeout_s <= 0.0:
        sys.stderr.write("forced_fail_timeout_le_zero\n")
        sys.exit(4)

    extra_root = str(cfg["extra_root"])
    tok_json_path = str(cfg["tok_json_path"])
    tmp_dir = str(cfg["tmp_dir"])
    done_json_path = str(cfg["done_json_path"])
    max_docs_per_shard = int(cfg.get("max_docs_per_shard", 0))
    subsets = cfg.get("subsets") or list(DEFAULT_EXTRA_SUBSETS)
    shield_exact, shield_short = _normalize_shield_sets(cfg.get("shield_repos", []))

    import model as M
    import train as T_mod

    ctok = M.CopyTikTok.load(tok_json_path)
    tagger = T_mod.ToolArgsTokenTagger(ctok)

    scan_deadline = t0 + max(5.0, timeout_s - 25.0)
    hard_deadline = t0 + max(8.0, timeout_s - 6.0)
    sub_specs = []
    for sub_spec in subsets:
        if len(sub_spec) >= 5:
            sub_name, per_repo_cap, def_max_kept, rel_w, accept_prob = sub_spec[:5]
        else:
            sub_name, per_repo_cap, def_max_kept, rel_w = sub_spec[:4]
            accept_prob = 1.0
        gz_path = os.path.join(extra_root, str(sub_name), "sessions.jsonl.gz")
        if not os.path.isfile(gz_path):
            continue
        if max_docs_per_shard > 0:
            eff_max_kept = min(int(def_max_kept), max_docs_per_shard)
            eff_accept = 1.0
        else:
            eff_max_kept = int(def_max_kept)
            eff_accept = float(accept_prob)
        sub_idx = len(sub_specs)
        sub_specs.append((sub_idx, str(sub_name), gz_path, int(per_repo_cap), eff_max_kept, float(rel_w), eff_accept))

    if not sub_specs:
        sys.stderr.write(f"no_extra_shards_in:{extra_root}\n")
        sys.exit(2)

    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = min(28, max(4, (n_cpu // 2) - len(sub_specs)))
    if max_docs_per_shard > 0 and max_docs_per_shard <= 32:
        n_workers = min(n_workers, 6)

    _SHARD_CTX = (
        ctok, tagger, T_mod._compute_doc_hashes_arr, T_mod._extract_repo_name_str,
        shield_exact, shield_short, tmp_dir,
    )
    batch_results = []
    scan_procs = []
    worker_procs = []

    try:
        # Pure single-threaded `fork` launch of both encoder workers and 4 independent subset scanners!
        mp_ctx = multiprocessing.get_context("fork")
        work_q = mp_ctx.Queue(maxsize=max(48, n_workers * 3))
        res_q = mp_ctx.Queue()

        for wid in range(n_workers):
            wp = mp_ctx.Process(
                target=_encoder_worker_main,
                args=(wid, work_q, res_q, hard_deadline),
            )
            wp.start()
            worker_procs.append(wp)

        for sp in sub_specs:
            scp = mp_ctx.Process(
                target=_scanner_proc_main,
                args=(sp, work_q, scan_deadline, shield_exact, shield_short, tmp_dir),
            )
            scp.start()
            scan_procs.append(scp)

        workers_done = 0

        def _drain_res_q(block_timeout: float = 0.0):
            nonlocal workers_done
            while True:
                try:
                    msg = res_q.get(timeout=block_timeout) if block_timeout > 0.0 else res_q.get_nowait()
                except queue.Empty:
                    break
                if msg[0] == "batch":
                    batch_results.append(msg[1])
                elif msg[0] == "done":
                    workers_done += 1
                block_timeout = 0.0

        while any(scp.is_alive() for scp in scan_procs):
            _drain_res_q(block_timeout=0.05)
            if time.perf_counter() >= hard_deadline:
                break

        for scp in scan_procs:
            scp.join(timeout=2.0)
            if scp.is_alive():
                scp.kill()
                scp.join(timeout=1.0)

        sentinels_sent = 0
        while sentinels_sent < n_workers and time.perf_counter() < hard_deadline:
            _drain_res_q(block_timeout=0.0)
            try:
                work_q.put(None, timeout=0.05)
                sentinels_sent += 1
            except queue.Full:
                _drain_res_q(block_timeout=0.05)

        while workers_done < n_workers and time.perf_counter() < hard_deadline + 2.0:
            _drain_res_q(block_timeout=0.05)
            if not any(wp.is_alive() for wp in worker_procs):
                _drain_res_q(block_timeout=0.0)
                break

        for wp in worker_procs:
            wp.join(timeout=1.5)
            if wp.is_alive():
                wp.kill()
                wp.join(timeout=1.0)
    finally:
        for p in scan_procs + worker_procs:
            try:
                if p.is_alive():
                    p.kill()
                    p.join(timeout=0.5)
            except Exception:
                pass
        _SHARD_CTX = None

    reader_scan_stats = []
    for s_i, sp in enumerate(sub_specs):
        stat_p = os.path.join(tmp_dir, f"_exscan_{s_i}.json")
        st = {"subset": sp[1], "scanned": 0, "timed_out": False}
        if os.path.isfile(stat_p):
            try:
                with open(stat_p, "r", encoding="utf-8") as fs:
                    st = json.load(fs)
            except Exception:
                pass
            try:
                os.unlink(stat_p)
            except OSError:
                pass
        reader_scan_stats.append(st)

    # Sort deterministically by `(sub_idx, seq_id)`
    batch_results.sort(key=lambda r: (r[0], r[1]))
    extra_u16_path = os.path.join(tmp_dir, "extra_toks.u16")
    extra_u8_path = os.path.join(tmp_dir, "extra_cats.u8")
    extra_meta_path = os.path.join(tmp_dir, "extra_meta.npz")

    sub_doc_counts = collections.Counter()
    sub_tok_counts = collections.Counter()
    sub_repo_sets = collections.defaultdict(set)

    with open(extra_u16_path, "wb") as fo16, open(extra_u8_path, "wb") as fo8:
        for r in batch_results:
            s_i, _, lens_b, repos_b, _, _, _, p16, p8 = r
            sub_doc_counts[s_i] += int(len(lens_b))
            sub_tok_counts[s_i] += int(lens_b.sum())
            sub_repo_sets[s_i].update(rk for rk in repos_b if rk)
            if p16 and os.path.isfile(p16):
                with open(p16, "rb") as fi:
                    shutil.copyfileobj(fi, fo16, length=16 << 20)
                try:
                    os.unlink(p16)
                except OSError:
                    pass
            if p8 and os.path.isfile(p8):
                with open(p8, "rb") as fi:
                    shutil.copyfileobj(fi, fo8, length=16 << 20)
                try:
                    os.unlink(p8)
                except OSError:
                    pass

    lens_all = np.concatenate([r[2] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.int64)
    rels_all = np.concatenate([r[4] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.float32)
    phs_all = np.concatenate([r[5] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.uint64)
    shs_all = np.concatenate([r[6] for r in batch_results]) if batch_results else np.zeros(0, dtype=np.uint64)
    repos_all = []
    for r in batch_results:
        repos_all.extend(r[3])

    sub_stats = []
    for s_i, sp in enumerate(sub_specs):
        st = dict(reader_scan_stats[s_i] or {"subset": sp[1], "scanned": 0, "timed_out": False})
        st["docs"] = int(sub_doc_counts[s_i])
        st["toks"] = int(sub_tok_counts[s_i])
        st["repos"] = int(len(sub_repo_sets[s_i]))
        sub_stats.append(st)

    total_extra_toks = int(lens_all.sum())
    repos_json_path = os.path.join(tmp_dir, "extra_repos.json")
    with open(repos_json_path, "w", encoding="utf-8") as fr:
        json.dump(repos_all, fr)

    np.savez(
        extra_meta_path,
        lengths=lens_all,
        rel_weights=rels_all,
        prompt_hashes=phs_all,
        sess_hashes=shs_all,
    )
    summary = {
        "n_docs": int(len(lens_all)),
        "total_toks": int(total_extra_toks),
        "n_unique_repos": int(len(set(r for r in repos_all if r))),
        "workers": int(n_workers),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "subsets": sub_stats,
        "extra_u16_path": extra_u16_path,
        "extra_u8_path": extra_u8_path,
        "extra_meta_path": extra_meta_path,
        "repos_json_path": repos_json_path,
    }
    tmp_done = done_json_path + f".tmp.{os.getpid()}"
    with open(tmp_done, "w", encoding="utf-8") as fd:
        json.dump(summary, fd)
    os.replace(tmp_done, done_json_path)


class AsyncExtraPoolBuilder:
    """Rank-0 background subprocess handle for building the Stage-2 `/data/train/extra/` pool during Stage 1."""

    def __init__(
        self,
        extra_root: str,
        tok_json_path: str,
        tmp_dir: str,
        shield_repos,
        timeout_s: float = 580.0,
        max_docs_per_shard: int = 0,
        subsets=None,
    ):
        self.extra_root = str(extra_root)
        self.tmp_dir = str(tmp_dir)
        self.timeout_s = float(timeout_s)
        self._t0 = time.perf_counter()
        self._proc = None
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._cfg_path = os.path.join(self.tmp_dir, "_extra_cfg.json")
        self._done_path = os.path.join(self.tmp_dir, "_extra_done.json")

        if not os.path.isdir(self.extra_root):
            self.error = f"missing_extra_root:{self.extra_root}"
            return

        cfg = {
            "extra_root": self.extra_root,
            "tok_json_path": str(tok_json_path),
            "tmp_dir": self.tmp_dir,
            "done_json_path": self._done_path,
            "shield_repos": sorted({str(r) for r in (shield_repos or ()) if r}),
            "timeout_s": self.timeout_s,
            "max_docs_per_shard": int(max_docs_per_shard),
            "subsets": list(subsets) if subsets is not None else list(DEFAULT_EXTRA_SUBSETS),
        }
        with open(self._cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f)

        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["TOKENIZERS_PARALLELISM"] = "false"
        script_path = os.path.abspath(__file__)
        self._proc = subprocess.Popen(
            [sys.executable, script_path, self._cfg_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            env=env,
        )

    @property
    def active(self) -> bool:
        return self._proc is not None or self.result is not None

    def try_join(self, max_wait_s: float = 0.5, force_kill: bool = False):
        if self.result is not None:
            return self.result, self.elapsed_s, None
        if self._proc is None:
            return None, time.perf_counter() - self._t0, (self.error or "not_started")
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{wait_t:.1f}s"
                return None, time.perf_counter() - self._t0, self.error

            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                self.error = f"rc={rc}:{(err_b or b'').decode('utf-8', 'ignore').strip()[:180]}"
                return None, time.perf_counter() - self._t0, self.error
            if not os.path.isfile(self._done_path):
                self.error = "missing_done_json"
                return None, time.perf_counter() - self._t0, self.error

            with open(self._done_path, "r", encoding="utf-8") as fd:
                summary = json.load(fd)
            meta_npz = np.load(summary["extra_meta_path"])
            with open(summary["repos_json_path"], "r", encoding="utf-8") as fr:
                repos_list = json.load(fr)
            self.elapsed_s = time.perf_counter() - self._t0
            self.result = {
                "summary": summary,
                "lengths": np.asarray(meta_npz["lengths"], dtype=np.int64),
                "rel_weights": np.asarray(meta_npz["rel_weights"], dtype=np.float32),
                "prompt_hashes": np.asarray(meta_npz["prompt_hashes"], dtype=np.uint64),
                "sess_hashes": np.asarray(meta_npz["sess_hashes"], dtype=np.uint64),
                "repos": repos_list,
            }
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = repr(exc)
            return None, time.perf_counter() - self._t0, self.error

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        for fn in ("_extra_cfg.json", "_extra_done.json", "extra_toks.u16", "extra_cats.u8", "extra_meta.npz", "extra_repos.json"):
            p = os.path.join(self.tmp_dir, fn)
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.stderr.write("usage: python extra_pool.py <cfg.json>\n")
        sys.exit(1)
    _run_coordinator(sys.argv[1])
