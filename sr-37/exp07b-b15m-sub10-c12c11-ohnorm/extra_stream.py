#!/usr/bin/env python3
"""
Zero-Idle Parallel Multi-File ExtraShardStreamer + Deterministic OpenHandsNorm (sr-37).

Streams /data/train/extra/<subset>/sessions.jsonl.gz across independent spawned CPU
worker processes (1 process per subset) while all 8 H100 GPUs train immediately from
t=0 on pretokenized /data/train/tokens.bin.

Design guarantees:
  1. Zero /data/dev reads (strictly /data/train/extra/*).
  2. Repo-disjoint holdout exclusion (skips any repo_key in holdout_repos).
  3. Language-sort trap protection via deterministic Python stride (--extra_py_stride)
     so Go/TS/JS/Rust/Java/PHP at the end of sorted .jsonl.gz files are reached early.
  4. Deterministic OpenHandsNorm for c11/c12/c8: rewrites bash->execute_bash,
     submit->finish, <tool_response>OBSERVATION:\n-><tool_response>,
     /testbed->/workspace/<org>__<repo>__1.0, and swaps system prompt to /data/train's
     exact runtime-extracted OpenHands system block.
  5. Atomic /dev/shm shard commits (.ready via os.replace) + rank-0 try/except safety
     before every collective (2026-12-02 00:45 UTC rule).
"""

import hashlib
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
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


_OH_REWRITE_SUBSETS = {"c8", "c9", "c10", "c11", "c12"}
_HDR_REPO_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
_HDR_LANG_RE = re.compile(rb'"language"\s*:\s*"([^"]+)"')
_HDR_RES_RE = re.compile(rb'"resolved"\s*:\s*(-?\d+)')
_WS_REPO_VER_RE = re.compile(
    rb"/workspace/([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)__(?:[0-9][A-Za-z0-9_.-]*)(?=/|\s|['\"`,;:)\]}]|$)"
)
_WS_REPO_FALLBACK_RE = re.compile(
    rb"/workspace/([A-Za-z0-9_.-]+?)__([A-Za-z0-9_.-]+?)(?=/|\s|['\"`,;:)\]}]|$)"
)


def fast_extract_sub10_indices(src_toks: np.ndarray, src_offs: np.ndarray, src_dec) -> np.ndarray:
    """~3.5s exact tokens.bin sub10 filter (sha1(repo_key).endswith('0')), overlapping gzip meta scan."""
    pb = src_dec.pb
    ws_ids = np.array([i for i, b in enumerate(pb) if b"workspace" in b], dtype=np.int32)
    is_ws = np.zeros(len(pb), dtype=bool)
    is_ws[ws_ids] = True
    n_docs = len(src_offs)
    kept: List[int] = []
    for i in range(n_docs):
        lo, hi = int(src_offs[i, 0]), int(src_offs[i, 1])
        a = min(hi, lo + 1550)
        b = min(hi, lo + 4500)
        found = ""
        for seg_a, seg_b in ((a, b), (lo, min(hi, lo + 16384))):
            if seg_b <= seg_a:
                continue
            hits = np.flatnonzero(is_ws[src_toks[seg_a:seg_b]])
            for h in hits:
                p = seg_a + int(h)
                chunk = b"".join(map(pb.__getitem__, src_toks[max(lo, p - 2) : min(hi, p + 36)].tolist()))
                m = _WS_REPO_VER_RE.search(chunk) or _WS_REPO_FALLBACK_RE.search(chunk)
                if m:
                    found = f"{m.group(1).decode('utf-8', 'ignore')}_{m.group(2).decode('utf-8', 'ignore')}".lower()
                    break
            if found:
                break
        if found and hashlib.sha1(found.encode("utf-8")).hexdigest().endswith("0"):
            kept.append(i)
    return np.asarray(kept, dtype=np.int64)


def strip_bos_eos_markers(txt: str) -> str:
    """Match train.py SourceDecoder.decode_body() exact body boundary (no literal BOS/EOS text)."""
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[len("<|begin_of_text|>") :]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[: -len("<|end_of_text|>")]
    return txt


def normalize_c_to_openhands(txt: str, repo_key: str, oh_sys_block: str = "") -> str:
    """Deterministic OpenHands schema normalizer for str_replace_editor+bash c-subsets."""
    txt = strip_bos_eos_markers(txt)
    if oh_sys_block:
        oh_sys = strip_bos_eos_markers(oh_sys_block)
        eot = txt.find("<|eot_id|>")
        if 0 < eot < 14000 and txt.startswith("<|start_header_id|>system<|end_header_id|>\n"):
            txt = oh_sys + txt[eot + len("<|eot_id|>") :]
    txt = txt.replace('{"name": "bash", ', '{"name": "execute_bash", ')
    txt = txt.replace('{"name": "submit", ', '{"name": "finish", ')
    txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if repo_key and "_" in repo_key:
        org, repo = repo_key.split("_", 1)
        ws = f"/workspace/{org}__{repo}__1.0"
    else:
        ws = f"/workspace/{repo_key or 'repo'}__1.0"
    txt = txt.replace("/testbed", ws)
    return txt


def _flush_shard(
    out_dir: str,
    subset: str,
    shard_idx: int,
    tok_chunks: List[np.ndarray],
    cat_chunks: List[np.ndarray],
    doc_lens: List[int],
    lang_counts: Dict[str, int],
) -> Optional[str]:
    if not doc_lens:
        return None
    toks = np.concatenate(tok_chunks).astype(np.uint16, copy=False)
    cats = np.concatenate(cat_chunks).astype(np.uint8, copy=False)
    offs = np.empty((len(doc_lens), 2), dtype=np.int64)
    cur = 0
    for i, L in enumerate(doc_lens):
        offs[i, 0] = cur
        cur += L
        offs[i, 1] = cur

    base = os.path.join(out_dir, f"sh_{subset}_{shard_idx:04d}")
    toks_p = base + ".toks.u16"
    cats_p = base + ".cats.u8"
    offs_p = base + ".offs.i64"
    toks.tofile(toks_p)
    cats.tofile(cats_p)
    offs.tofile(offs_p)

    meta = {
        "subset": subset,
        "shard_idx": int(shard_idx),
        "toks_path": toks_p,
        "cats_path": cats_p,
        "offs_path": offs_p,
        "n_docs": int(len(doc_lens)),
        "n_toks": int(len(toks)),
        "langs": dict(lang_counts),
    }
    tmp_ready = base + ".ready.tmp"
    ready = base + ".ready"
    with open(tmp_ready, "w", encoding="utf-8") as f:
        json.dump(meta, f)
    os.replace(tmp_ready, ready)
    return ready


def _extra_worker_main(cfg: dict):
    """Spawned CPU worker: streams one /data/train/extra/<sub>/sessions.jsonl.gz."""
    try:
        import gzip
        import sys
        script_dir = str(cfg.get("script_dir", ""))
        if script_dir and script_dir not in sys.path:
            sys.path.insert(0, script_dir)
        import model as M
        import train as T_mod

        subset = str(cfg["subset"])
        gz_path = str(cfg["gz_path"])
        out_dir = str(cfg["out_dir"])
        tok_path = str(cfg["tok_path"])
        stop_file = str(cfg["stop_file"])
        holdout_repos: Set[str] = set(cfg["holdout_repos"])
        oh_sys_block = str(cfg.get("oh_sys_block", ""))
        oh_norm = bool(cfg.get("oh_norm", False)) and (subset in _OH_REWRITE_SUBSETS)
        only_res1 = bool(cfg.get("only_res1", True))
        require_think = bool(cfg.get("require_think", True))
        py_stride = max(1, int(cfg.get("py_stride", 1)))
        shard_toks_target = max(500_000, int(cfg.get("shard_toks", 12_000_000)))
        max_toks = int(cfg.get("max_toks", 0))
        min_doc_toks = max(32, int(cfg.get("min_doc_toks", 64)))

        if not os.path.exists(gz_path):
            return

        ctok = M.CopyTikTok.load(tok_path)
        tagger = T_mod.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)

        try:
            import pyarrow as pa
            use_pa = True
        except Exception:
            use_pa = False

        tok_chunks: List[np.ndarray] = []
        cat_chunks: List[np.ndarray] = []
        doc_lens: List[int] = []
        lang_counts: Dict[str, int] = {}
        cur_shard_toks = 0
        total_emitted_toks = 0
        shard_idx = 0
        py_seen = 0

        batch_texts: List[str] = []
        batch_langs: List[str] = []

        def process_batch():
            nonlocal cur_shard_toks, total_emitted_toks, shard_idx
            nonlocal tok_chunks, cat_chunks, doc_lens, lang_counts
            if not batch_texts:
                return
            enc_list = ctok.encode_batch(batch_texts, num_threads=4)
            for ids, lg in zip(enc_list, batch_langs):
                if len(ids) < min_doc_toks:
                    continue
                n_body = len(ids)
                if ids[0] == bos_id:
                    arr_no_eos = np.asarray(ids, dtype=np.int64)
                else:
                    arr_no_eos = np.empty(n_body + 1, dtype=np.int64)
                    arr_no_eos[0] = bos_id
                    arr_no_eos[1:] = ids
                cats_no_eos = tagger.tag_session_slice(arr_no_eos, 0, len(arr_no_eos))
                L = len(arr_no_eos) + 1
                doc_u16 = np.empty(L, dtype=np.uint16)
                doc_u16[:-1] = arr_no_eos
                doc_u16[-1] = eos_id
                cat_u8 = np.empty(L, dtype=np.uint8)
                cat_u8[:-1] = cats_no_eos
                cat_u8[-1] = 0
                tok_chunks.append(doc_u16)
                cat_chunks.append(cat_u8)
                doc_lens.append(L)
                lang_counts[lg] = lang_counts.get(lg, 0) + 1
                cur_shard_toks += L
                total_emitted_toks += L
                if cur_shard_toks >= shard_toks_target:
                    _flush_shard(
                        out_dir, subset, shard_idx, tok_chunks, cat_chunks, doc_lens, lang_counts
                    )
                    shard_idx += 1
                    tok_chunks = []
                    cat_chunks = []
                    doc_lens = []
                    lang_counts = {}
                    cur_shard_toks = 0
                    if max_toks > 0 and total_emitted_toks >= max_toks:
                        break
            batch_texts.clear()
            batch_langs.clear()

        def handle_line(raw_line: bytes) -> bool:
            nonlocal py_seen
            if not raw_line:
                return True
            hdr = raw_line[:512]
            if only_res1:
                m_res = _HDR_RES_RE.search(hdr)
                if m_res is None or int(m_res.group(1)) != 1:
                    return True
            m_rk = _HDR_REPO_RE.search(hdr)
            rk_fast = m_rk.group(1).decode("utf-8", errors="ignore") if m_rk else ""
            if rk_fast and rk_fast in holdout_repos:
                return True
            m_lg = _HDR_LANG_RE.search(hdr)
            lg_fast = m_lg.group(1).decode("utf-8", errors="ignore") if m_lg else "unknown"
            if py_stride > 1 and lg_fast == "python":
                py_seen += 1
                if (py_seen - 1) % py_stride != 0:
                    return True
            try:
                obj = json.loads(raw_line)
            except Exception:
                return True
            if only_res1 and obj.get("resolved") != 1:
                return True
            rk = str(obj.get("repo_key") or "")
            if rk and rk in holdout_repos:
                return True
            txt = obj.get("text")
            if not txt or len(txt) < 256:
                return True
            if require_think and "<think>" not in txt:
                return True
            txt = strip_bos_eos_markers(txt)
            if oh_norm:
                txt = normalize_c_to_openhands(txt, rk, oh_sys_block=oh_sys_block)
            batch_texts.append(txt)
            batch_langs.append(str(obj.get("language") or lg_fast))
            if len(batch_texts) >= 48:
                process_batch()
                if os.path.exists(stop_file) or (max_toks > 0 and total_emitted_toks >= max_toks):
                    return False
            return True

        if use_pa:
            with pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20) as stream:
                buf = b""
                keep_going = True
                while keep_going:
                    if os.path.exists(stop_file):
                        break
                    chunk = stream.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines.pop()
                    for ln in lines:
                        if not handle_line(ln):
                            keep_going = False
                            break
                if keep_going and buf.strip():
                    handle_line(buf)
        else:
            with gzip.open(gz_path, "rb") as f:
                for ln in f:
                    if os.path.exists(stop_file):
                        break
                    if not handle_line(ln.rstrip(b"\r\n")):
                        break

        if batch_texts and not os.path.exists(stop_file):
            process_batch()
        if doc_lens and not os.path.exists(stop_file):
            _flush_shard(out_dir, subset, shard_idx, tok_chunks, cat_chunks, doc_lens, lang_counts)
    except Exception:
        traceback.print_exc()


class ExtraShardStreamer:
    """Rank-0 controller managing parallel spawned per-subset Extra workers."""

    def __init__(
        self,
        extra_root: str,
        subsets: Sequence[str],
        tok_path: str,
        holdout_repos: Set[str],
        oh_sys_block: str = "",
        oh_norm: bool = True,
        only_res1: bool = True,
        require_think: bool = True,
        py_stride: int = 1,
        shard_toks: int = 12_000_000,
        max_toks_per_subset: int = 0,
    ):
        base_shm = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
        self.out_dir = tempfile.mkdtemp(prefix="sr37_extra_", dir=base_shm)
        self.stop_file = os.path.join(self.out_dir, "_STOP")
        self.seen_ready: Set[str] = set()
        self.procs: List[subprocess.Popen] = []
        self.subsets = [s.strip() for s in subsets if s.strip()]

        this_file = os.path.abspath(__file__)
        script_dir = os.path.dirname(this_file)
        for sub in self.subsets:
            gz_path = os.path.join(extra_root, sub, "sessions.jsonl.gz")
            if not os.path.exists(gz_path):
                print(f"[extra] WARNING: missing {gz_path}, skipping subset {sub}", flush=True)
                continue
            cfg = {
                "script_dir": script_dir,
                "subset": sub,
                "gz_path": gz_path,
                "out_dir": self.out_dir,
                "tok_path": tok_path,
                "stop_file": self.stop_file,
                "holdout_repos": sorted(holdout_repos),
                "oh_sys_block": oh_sys_block,
                "oh_norm": bool(oh_norm),
                "only_res1": bool(only_res1),
                "require_think": bool(require_think),
                "py_stride": int(py_stride) if sub in ("b1", "c11", "c12") else 1,
                "shard_toks": int(shard_toks),
                "max_toks": int(max_toks_per_subset),
            }
            cfg_path = os.path.join(self.out_dir, f"cfg_{sub}.json")
            with open(cfg_path, "w", encoding="utf-8") as cf:
                json.dump(cfg, cf)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["OMP_NUM_THREADS"] = "2"
            p = subprocess.Popen(
                [sys.executable, this_file, "--worker", cfg_path],
                env=env,
            )
            self.procs.append(p)
        print(
            f"[extra] started {len(self.procs)} parallel workers subsets={self.subsets} "
            f"oh_norm={int(oh_norm)} res1={int(only_res1)} py_stride={py_stride} "
            f"shard_toks={shard_toks/1e6:.1f}M max_toks={max_toks_per_subset/1e6:.1f}M dir={self.out_dir}",
            flush=True,
        )

    def poll_new_shards(self) -> List[dict]:
        """Rank-0 non-blocking scan for newly committed .ready shards."""
        new_items: List[dict] = []
        if not os.path.isdir(self.out_dir):
            return new_items
        for fn in sorted(os.listdir(self.out_dir)):
            if not fn.endswith(".ready"):
                continue
            full = os.path.join(self.out_dir, fn)
            if full in self.seen_ready:
                continue
            with open(full, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.seen_ready.add(full)
            new_items.append(meta)
        return new_items

    def stop_and_cleanup(self):
        try:
            if os.path.isdir(self.out_dir):
                with open(self.stop_file, "w", encoding="utf-8") as f:
                    f.write("1")
        except Exception:
            pass
        for p in self.procs:
            try:
                p.wait(timeout=2.0)
            except Exception:
                try:
                    p.terminate()
                    p.wait(timeout=1.0)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
        self.procs = []
        try:
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir, ignore_errors=True)
        except Exception:
            pass


class ExtraShardPool:
    """All-rank read-only memmap pool of mounted Extra shards with balanced subset sampling."""

    def __init__(self, rank: int, seed: int, bos_id: int, eos_id: int, ctx_warmup: int = 128):
        self.rank = int(rank)
        self.seed = int(seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.ctx_warmup = int(ctx_warmup)
        self.shards: List[dict] = []
        self.by_subset: Dict[str, List[int]] = {}
        self.subset_keys: List[str] = []
        self.total_docs = 0
        self.total_toks = 0
        self._rng = np.random.default_rng((self.seed, 88123, self.rank))
        self._lock = threading.Lock()
        self.n_shards = 0
        self.extra_bins_sampled = 0

    def has_shards(self) -> bool:
        return self.n_shards > 0

    def mount_shards(self, shard_metas: List[dict]) -> int:
        added = 0
        for m in shard_metas:
            toks_p = m["toks_path"]
            cats_p = m["cats_path"]
            offs_p = m["offs_path"]
            n_docs = int(m["n_docs"])
            n_toks = int(m["n_toks"])
            if n_docs <= 0 or n_toks <= 0:
                continue
            toks = np.memmap(toks_p, dtype=np.uint16, mode="r", shape=(n_toks,))
            cats = np.memmap(cats_p, dtype=np.uint8, mode="r", shape=(n_toks,))
            offs = np.memmap(offs_p, dtype=np.int64, mode="r", shape=(n_docs, 2))
            with self._lock:
                sh_id = len(self.shards)
                perm = np.random.default_rng((self.seed, 9137, self.rank, sh_id)).permutation(n_docs).astype(np.int64)
                entry = {
                    "subset": str(m["subset"]),
                    "toks": toks,
                    "cats": cats,
                    "offs": offs,
                    "n_docs": n_docs,
                    "n_toks": n_toks,
                    "perm": perm,
                    "cursor": 0,
                    "epoch": 0,
                }
                self.shards.append(entry)
                sub = entry["subset"]
                if sub not in self.by_subset:
                    self.by_subset[sub] = []
                    self.subset_keys.append(sub)
                self.by_subset[sub].append(sh_id)
                self.total_docs += n_docs
                self.total_toks += n_toks
                self.n_shards = len(self.shards)
            added += 1
        return added

    def sample_bin_arrays(self, T: int):
        """Packs one length-T zero-pad window from mounted Extra shards (balanced across subsets)."""
        with self._lock:
            sub = self.subset_keys[int(self._rng.integers(0, len(self.subset_keys)))]
            sh_ids = self.by_subset[sub]
            sh = self.shards[sh_ids[int(self._rng.integers(0, len(sh_ids)))]]
        toks = sh["toks"]
        cats = sh["cats"]
        offs = sh["offs"]
        n_docs = sh["n_docs"]

        ids = np.full(T, self.bos_id, dtype=np.int64)
        cat_out = np.zeros(T, dtype=np.uint8)
        elig = np.zeros(T, dtype=bool)
        pos = 0

        while pos < T:
            cur = sh["cursor"]
            if cur >= n_docs:
                sh["epoch"] += 1
                sh["perm"] = np.random.default_rng(
                    (self.seed, 9137, self.rank, sh["epoch"], n_docs)
                ).permutation(n_docs).astype(np.int64)
                cur = 0
            d_idx = int(sh["perm"][cur])
            sh["cursor"] = cur + 1

            lo = int(offs[d_idx, 0])
            hi = int(offs[d_idx, 1])
            dlen = hi - lo
            if dlen <= 2:
                continue
            rem = T - pos
            if dlen <= rem:
                ids[pos : pos + dlen] = toks[lo:hi]
                cat_out[pos : pos + dlen] = cats[lo:hi]
                elig[pos : pos + dlen] = True
                pos += dlen
            else:
                if pos == 0:
                    # Full-window random offset crop for long sessions (>T), matching eval stride coverage
                    max_start = dlen - T
                    st = int(self._rng.integers(0, max_start + 1)) if max_start > 0 else 0
                    a_lo = lo + st
                    a_hi = a_lo + T
                    sf = min(self.ctx_warmup, T - 1) if st > 0 else 0
                    ids[:] = toks[a_lo:a_hi]
                    cat_out[:] = cats[a_lo:a_hi]
                    elig[sf:T] = True
                    pos = T
                else:
                    # Avoid splitting a fresh doc across a tiny tail; pad tail with 2048-spaced EOS
                    if pos > 0 and ids[pos - 1] != self.eos_id:
                        ids[pos] = self.eos_id
                        pos += 1
                    if pos + 2048 < T:
                        ids[pos + 2047 : T : 2048] = self.eos_id
                    break

        self.extra_bins_sampled += 1
        return ids, cat_out, elig


def extra_mix_prob_at(
    t_frac: float,
    base_prob: float,
    anneal_start: float,
    anneal_end: float,
    n_shards: int,
) -> float:
    """Cosine WSD cooldown annealing of p_extra -> 0.00 onto pure in-domain /data/train."""
    if n_shards <= 0 or base_prob <= 0.0:
        return 0.0
    if t_frac <= anneal_start:
        return float(base_prob)
    if t_frac >= anneal_end or anneal_end <= anneal_start:
        return 0.0
    u = (t_frac - anneal_start) / (anneal_end - anneal_start)
    return float(base_prob) * 0.5 * (1.0 + math.cos(math.pi * u))


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        with open(sys.argv[2], "r", encoding="utf-8") as _f:
            _cfg = json.load(_f)
        _extra_worker_main(_cfg)

