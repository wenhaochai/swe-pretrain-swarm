"""Zero-stall per-rank streaming pipeline for `/data/train/extra/` (`a`, `b1..b5`).

Design invariants:
- Per-rank independent `zcat` + `CopyTikTok` + `ToolArgsTokenTagger` daemon threads
  (zero cross-rank IPC/collectives, zero `fork()`-after-CUDA hazards, zero `/tmp` disk bloat).
- Bit-exact `BOS + text + EOS` + lossless `compress_system_body` parity with `/data/train`.
- Safe `resolved` handling (`None` / `-1` / `0` / `1` all handled cleanly).
- Non-blocking `try_assemble_bin(...)`: never stalls GPU training or deadlocks if `/data/train/extra`
  is absent or warming up; seamlessly falls back to `/data/train`.
- Exact-partition `T - warm` tiling (`warm = T // 8`) + shuffle pool so every packed bin matches
  `data_utils.assemble_and_tag_bin_fast` bit-for-bit across dynamic stage lengths (`8K -> 16K -> 32K`).
"""

from collections import deque
import gzip
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time

import numpy as np

import data_utils as DU


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_USR_MARK = "<|start_header_id|>user<|end_header_id|>"
_RE_REPO_B = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_RE_RES_B = re.compile(rb'"resolved"\s*:\s*(-?\d+|null|true|false)')
_RE_LANG_B = re.compile(rb'"language"\s*:\s*"([^"]*)"')
_RE_VER_SUFFIX_B = re.compile(rb'__\d+(?:\.\d+)*$')


def _canon_repo_bytes(b: bytes) -> bytes:
    """Canonicalize repo identifiers across `org/repo`, `org__repo__1.0`, and `org_repo`."""
    s = _RE_VER_SUFFIX_B.sub(b"", b.strip().lower())
    return s.replace(b"/", b"_").replace(b"__", b"_")


def _to_bytes_frozenset(items) -> frozenset:
    if not items:
        return frozenset()
    out = []
    for x in items:
        if not x:
            continue
        raw_b = x if isinstance(x, bytes) else str(x).encode("utf-8")
        cb = _canon_repo_bytes(raw_b)
        if cb:
            out.append(cb)
    return frozenset(out)


def _parse_res_bytes(tok: bytes) -> int:
    if tok in (b"1", b"true"):
        return 1
    if tok in (b"0", b"false"):
        return 0
    return -1


def _extract_sys_prefix(ctok) -> str:
    """Derive exact `/data/train` OpenHands system prompt prefix at runtime from fitted `CopyTikTok`."""
    sb = getattr(ctok, "system_bodies", None)
    if isinstance(sb, dict) and sb:
        body = next(iter(sb.keys()))
        if isinstance(body, str) and body:
            return _BOS_STR + "<|start_header_id|>system<|end_header_id|>" + body + "<|eot_id|>"
    return ""


def normalize_openhands_c(text: str, repo_key: str, sys_prefix: str) -> str:
    """Deterministic lossless 5-rule OpenHands schema normalization for `extra/c8,c11,c12`."""
    if sys_prefix:
        idx = text.find(_USR_MARK)
        if idx > 0:
            text = sys_prefix + text[idx:]
    text = text.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
    text = text.replace('<tool_call>\n{"name": "submit", ', '<tool_call>\n{"name": "finish", ')
    text = text.replace('<tool_response>OBSERVATION:\n', '<tool_response>')
    if "/testbed" in text:
        ws = (repo_key.replace("_", "__", 1) + "__1.0") if repo_key else "repo__1.0"
        text = text.replace("/testbed", "/workspace/" + ws)
    return text


_EMPTY_FINISH_MARKER = '{"name": "finish", "arguments": {}}'


def normalize_openhands_a(text: str, repo_key: str, sys_prefix: str) -> str:
    """Deterministic OpenHands schema normalization for `extra/a` (canonical sys prompt + `/workspace/<org>__<repo>__1.0`)."""
    if sys_prefix:
        idx = text.find(_USR_MARK)
        if idx > 0:
            text = sys_prefix + text[idx:]
    if repo_key and "_" in repo_key:
        org, short = repo_key.split("_", 1)
        if org and short:
            src_ws = "/workspace/" + short
            if src_ws in text:
                dst_ws = f"/workspace/{org}__{short}__1.0"
                text = re.sub(re.escape(src_ws) + r"(?![A-Za-z0-9_-])", dst_ws, text)
    return text


def encode_extra_text(text: str, ctok) -> np.ndarray:
    """Encode raw JSONL `text` into CopyTikTok uint16 ids with exact single-BOS / single-EOS + sys macro."""
    prefix, rest = ctok._split_system(text)
    has_bos = text.startswith(_BOS_STR)
    has_eos = text.endswith(_EOS_STR)
    tail = ctok._enc.encode_to_numpy(rest, allowed_special="all") if rest else np.empty(0, dtype=np.int64)
    start = 0 if has_bos else 1
    end = 0 if has_eos else 1
    mid = start + len(prefix)
    stop = mid + len(tail)
    ids = np.empty(stop + end, dtype=np.uint16)
    if start:
        ids[0] = ctok.bos_id
    if len(prefix):
        ids[start:mid] = prefix
    if len(tail):
        ids[mid:stop] = tail
    if end:
        ids[stop] = ctok.eos_id
    return ids


def parse_resolved(raw_val) -> int:
    """Normalize JSON `resolved` field (`1`, `0`, `-1`, or `None`) to `int`."""
    if raw_val is None:
        return -1
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def _open_gz_line_stream(path: str):
    """Open gzipped JSONL via `zcat` subprocess (~41 MB/s) with pure-Python `gzip` fallback."""
    zcat_bin = shutil.which("zcat")
    if zcat_bin:
        proc = subprocess.Popen(
            [zcat_bin, path],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=1 << 20,
        )
        return proc, proc.stdout
    return None, gzip.open(path, "rb")


def _close_stream(proc, fh):
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass
    if proc is not None:
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=1.0)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:
                pass


class _TierProducer:
    """Background daemon streaming one or more `sessions.jsonl.gz` subsets round-robin for one rank."""

    def __init__(
        self,
        name: str,
        paths: list,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        res0_prob: float = 0.0,
        unk_prob: float = 0.5,
        r2_prob: float = 1.0,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        max_queue: int = 192,
        min_tokens: int = 64,
    ):
        self.name = name
        self.paths = [p for p in paths if os.path.isfile(p)]
        self.is_c_flags = [os.path.basename(os.path.dirname(p)).startswith("c") for p in self.paths]
        self.is_a_flags = [os.path.basename(os.path.dirname(p)) == "a" for p in self.paths]
        self.sys_prefix = _extract_sys_prefix(ctok)
        self.ctok = ctok
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.r2_prob = float(r2_prob)
        self.hold_repos = _to_bytes_frozenset(hold_repos)
        self.train_res1_repos = _to_bytes_frozenset(train_res1_repos)
        self.train_all_repos = _to_bytes_frozenset(train_all_repos)
        self.min_tokens = int(min_tokens)
        self.a_max_per_repo = 4
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.loops = 0
        self.errors = 0
        self.hold_rejected = 0
        self.r0_kept = 0
        self.r1_kept = 0
        self.r2_kept = 0
        self.r2_dropped = 0
        self.oh_norm_docs = 0
        self.a_norm_docs = 0
        self.a_repo_cap_dropped = 0
        self.nonpy_kept = 0

    @property
    def active(self) -> bool:
        return len(self.paths) > 0

    def start(self):
        if not self.paths or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra_{self.name}_r{self.rank}", daemon=True)
        self._thr.start()

    def request_stop(self):
        """Non-blocking stop signal (safe to call from training main thread without blocking)."""
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def stop(self):
        self.request_stop()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 7717 if self.name == "a" else 8821))
        n_src = len(self.paths)
        streams = []
        line_counts = [0] * n_src
        a_repo_counts = [{} for _ in range(n_src)]
        # Stagger starting rank offset per subset so all subsets balance evenly across ranks
        rank_offsets = [(self.rank + i * 3) % self.world for i in range(n_src)]

        def open_one(idx: int):
            return _open_gz_line_stream(self.paths[idx])

        try:
            for i in range(n_src):
                streams.append(list(open_one(i)))

            rr = self.rank % n_src
            while not self._stop_evt.is_set():
                proc, fh = streams[rr]
                raw = fh.readline() if fh is not None else b""
                if not raw:
                    _close_stream(proc, fh)
                    if self._stop_evt.is_set():
                        break
                    self.loops += 1
                    line_counts[rr] = 0
                    a_repo_counts[rr].clear()
                    streams[rr] = list(open_one(rr))
                    rr = (rr + 1) % n_src
                    continue

                src_idx = rr
                lc = line_counts[src_idx]
                line_counts[src_idx] = lc + 1
                keep_rank = (lc % self.world) == rank_offsets[src_idx]
                rr = (rr + 1) % n_src
                if not keep_rank:
                    continue
                is_c = self.is_c_flags[src_idx]
                is_a = self.is_a_flags[src_idx]

                # Zero-cost pre-json.loads byte-header filter (holdout isolation + resolved + lang + R0/R1/R2 tier)
                head = raw[:512]
                m_res = _RE_RES_B.search(head)
                res_checked = False
                if m_res is not None:
                    res_val = _parse_res_bytes(m_res.group(1))
                    res_checked = True
                    if res_val == 0:
                        if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                            continue
                    elif res_val < 0:
                        if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                            continue

                m_lang = _RE_LANG_B.search(head)
                is_nonpy = (m_lang is not None) and (m_lang.group(1).lower() not in (b"", b"python"))

                m_repo = _RE_REPO_B.search(head)
                repo_checked = False
                rk = b""
                tier_tag = 0
                if m_repo is not None:
                    rk = _canon_repo_bytes(m_repo.group(1))
                    repo_checked = True
                    if self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if is_a and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonpy) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                try:
                    obj = json.loads(raw)
                except Exception:
                    self.errors += 1
                    continue

                if not res_checked:
                    res_val = parse_resolved(obj.get("resolved", -1))
                    if res_val == 0:
                        if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                            continue
                    elif res_val < 0:
                        if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                            continue

                if m_lang is None:
                    lang_s = str(obj.get("language") or "").strip().lower()
                    is_nonpy = bool(lang_s) and (lang_s != "python")

                rk_s = str(obj.get("repo_key") or obj.get("repo") or "")
                if not repo_checked:
                    rk = _canon_repo_bytes(rk_s.encode("utf-8")) if rk_s else b""
                    if rk and self.hold_repos and rk in self.hold_repos:
                        self.hold_rejected += 1
                        continue
                    if is_a and rk and a_repo_counts[src_idx].get(rk, 0) >= self.a_max_per_repo:
                        self.a_repo_cap_dropped += 1
                        continue
                    if rk and self.train_res1_repos and rk in self.train_res1_repos:
                        if (not is_nonpy) and (self.r2_prob <= 0.0 or (self.r2_prob < 1.0 and rng.random() >= self.r2_prob)):
                            self.r2_dropped += 1
                            continue
                        tier_tag = 2
                    elif rk and self.train_all_repos and rk in self.train_all_repos:
                        tier_tag = 1
                    else:
                        tier_tag = 0

                text = obj.get("text")
                if not isinstance(text, str) or len(text) < 32:
                    continue
                if is_c:
                    text = normalize_openhands_c(text, rk_s, self.sys_prefix)
                elif is_a:
                    text = normalize_openhands_a(text, rk_s, self.sys_prefix)

                try:
                    ids_u16 = encode_extra_text(text, self.ctok)
                    if len(ids_u16) < self.min_tokens:
                        continue
                    cats_u8 = self.tagger.tag_session_slice(ids_u16.astype(np.int64), 0, len(ids_u16))
                    if is_a and _EMPTY_FINISH_MARKER in text:
                        f_pos = text.rfind(_EMPTY_FINISH_MARKER)
                        if f_pos > 0:
                            k_tail = len(self.ctok._enc.encode_to_numpy(text[f_pos:], allowed_special="all"))
                            lo_m = max(0, len(cats_u8) - k_tail - 4)
                            tail_c = cats_u8[lo_m:]
                            empty_m = (tail_c == 6) | (tail_c == 7)
                            if empty_m.any():
                                tail_c[empty_m] = 5
                except Exception:
                    self.errors += 1
                    continue

                item = (ids_u16, cats_u8)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        self.docs_produced += 1
                        self.toks_produced += int(len(ids_u16))
                        if is_a and rk:
                            a_repo_counts[src_idx][rk] = a_repo_counts[src_idx].get(rk, 0) + 1
                            self.a_norm_docs += 1
                        if is_c:
                            self.oh_norm_docs += 1
                        if is_nonpy:
                            self.nonpy_kept += 1
                        if tier_tag == 0:
                            self.r0_kept += 1
                        elif tier_tag == 1:
                            self.r1_kept += 1
                        else:
                            self.r2_kept += 1
                        break
                    except queue.Full:
                        continue
        finally:
            for proc, fh in streams:
                _close_stream(proc, fh)


class _TierPacker:
    """Packs variable-length `(ids_u16, cats_u8)` sessions into exact-partition `T`-token bins."""

    def __init__(self, producer: _TierProducer, ctx_warmup: int, seed: int, pool_cap: int = 32, cat_offset: int = 0):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng((seed, 55001))
        self.pool_cap = max(8, int(pool_cap))
        self.cat_offset = int(cat_offset)
        self._cur_T = -1
        # Pools store `(ids_u16, cats_u8, lo, hi, sf)` segments
        self._full_segs = []   # segments with L == T (from long sessions tiled with exact-partition)
        self._short_segs = []  # segments with L < T (greedily packed into T-token bins)

    def _reset_for_T(self, T: int):
        if self._cur_T != T:
            self._full_segs.clear()
            self._short_segs.clear()
            self._cur_T = int(T)

    def _enqueue_session(self, ids_u16: np.ndarray, cats_u8: np.ndarray, T: int):
        L = int(len(ids_u16))
        if L <= 1:
            return
        if L <= T:
            self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        # Exact-partition `T - warm` tiling matching `data_utils.build_eval_aligned_bins`
        warm = (T // 8) if self.ctx_warmup < 0 else min(max(0, self.ctx_warmup), T - 1)
        stride = max(1, T - warm)
        pos = 0
        cov_end = 0
        while True:
            end = min(L, pos + T)
            if end == L and end - pos < T:
                pos = max(0, L - T)
                end = L
            sf = max(0, cov_end - pos)
            if end - pos == T:
                self._full_segs.append((ids_u16, cats_u8, pos, end, sf))
            else:
                self._short_segs.append((ids_u16, cats_u8, pos, end, sf))
            cov_end = end
            if end >= L:
                break
            pos += stride

    def _refill(self, T: int):
        self._reset_for_T(T)
        # Non-blocking refill up to `pool_cap`
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int):
        """Non-blocking assembly of one `T`-token bin matching `assemble_and_tag_bin_fast`, or `None`."""
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        # Choose full vs short proportionally to pool count (preserves natural length mix)
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            idx = int(self.rng.integers(0, n_full))
            segs.append(self._full_segs.pop(idx))
        else:
            rem = T
            # Greedily pack short segments to fill `T`
            while rem > 0 and self._short_segs:
                # Pick first fitting segment from a small random probe to keep diversity high
                best_i = -1
                n_s = len(self._short_segs)
                start_i = int(self.rng.integers(0, n_s))
                for k in range(min(n_s, 12)):
                    cand = (start_i + k) % n_s
                    _, _, lo, hi, _ = self._short_segs[cand]
                    if (hi - lo) <= rem:
                        best_i = cand
                        break
                if best_i < 0:
                    break
                seg = self._short_segs.pop(best_i)
                segs.append(seg)
                rem -= (seg[3] - seg[2])
            if not segs:
                if self._full_segs:
                    segs.append(self._full_segs.pop(int(self.rng.integers(0, len(self._full_segs)))))
                else:
                    return None

        co = self.cat_offset
        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.full(T, co, dtype=np.uint8)
        cats_in = np.full(T, 1, dtype=np.uint8)
        abs_blk = np.full(T, -1, dtype=np.int32)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = hi - lo
            ids[pos : pos + L] = doc_ids[lo:hi]
            cats_in[pos : pos + L] = doc_cats[lo:hi]
            if sf < L:
                elig_tgt[pos + sf : pos + L] = True
                cats[pos + sf : pos + L] = doc_cats[lo + sf : hi] + co if co else doc_cats[lo + sf : hi]
            pos += L
        DU._pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt, cats_in, abs_blk


class ExtraCurriculumManager:
    """Two-tier `/data/train/extra/` curriculum controller (`Tier 0B: a` + `Tier 1A: b1,b3,b4`).

    Curriculum schedule by clock fraction `t_frac in [0, 1]`:
    - Plateau `[0, mid_start)`: `(p_a, p_b)` (default `(0.35, 0.40)` -> `25% train / 35% a / 40% b`)
    - Midtrain `[mid_start, cool_start)`: linear ramp to `(mid_end_a, 0.0)`
    - Cooldown `[cool_start, 1.0]`: `(cool_p_a, 0.0)` (default `(0.0, 0.0)` -> `100% /data/train` exact target!)
    """

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = -1,
        a_subsets: str = "a",
        b_subsets: str = "b3,b4",
        p_a_plateau: float = 0.26,
        p_b_plateau: float = 0.14,
        mid_start: float = 0.72,
        cool_start: float = 0.82,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        a_r2_prob: float = 0.25,
        b_r2_prob: float = 0.05,
        hold_repos=None,
        train_res1_repos=None,
        train_all_repos=None,
        extra_role_gate: bool = True,
    ):
        self.extra_dir = extra_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.p_a_plateau = float(p_a_plateau)
        self.p_b_plateau = float(p_b_plateau)
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.extra_role_gate = bool(extra_role_gate)
        self.t_frac = 0.0

        def resolve_paths(csv_str: str):
            out = []
            if not extra_dir or not os.path.isdir(extra_dir):
                return out
            for s in csv_str.split(","):
                s = s.strip()
                if not s:
                    continue
                p = os.path.join(extra_dir, s, "sessions.jsonl.gz")
                if os.path.isfile(p):
                    out.append(p)
            return out

        a_paths = resolve_paths(a_subsets)
        b_paths = resolve_paths(b_subsets)
        hold_b = _to_bytes_frozenset(hold_repos)
        res1_b = _to_bytes_frozenset(train_res1_repos)
        all_b = _to_bytes_frozenset(train_all_repos)
        cat_off = 10 if self.extra_role_gate else 0

        self.prod_a = _TierProducer(
            "a", a_paths, ctok, tagger, rank, world, seed + 101,
            res0_prob=0.0, unk_prob=0.0, r2_prob=a_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            max_queue=160,
        )
        self.prod_b = _TierProducer(
            "b", b_paths, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, r2_prob=b_r2_prob,
            hold_repos=hold_b, train_res1_repos=res1_b, train_all_repos=all_b,
            max_queue=192,
        )
        self.pack_a = _TierPacker(self.prod_a, ctx_warmup=ctx_warmup, seed=seed + 303, pool_cap=16, cat_offset=cat_off)
        self.pack_b = _TierPacker(self.prod_b, ctx_warmup=ctx_warmup, seed=seed + 404, pool_cap=16, cat_offset=cat_off)
        self._mix_rng = np.random.default_rng((seed, rank, 61613))
        self._b_stopped = False
        self._a_stopped = False

        # Bin & token accounting (rank-local)
        self.bins_train = 0
        self.bins_a = 0
        self.bins_b = 0
        self.toks_train = 0
        self.toks_a = 0
        self.toks_b = 0

    @property
    def enabled(self) -> bool:
        return self.prod_a.active or self.prod_b.active

    def start(self):
        if self.prod_a.active and (self.p_a_plateau > 0.0 or self.cool_p_a > 0.0):
            self.prod_a.start()
        if self.prod_b.active and self.p_b_plateau > 0.0:
            self.prod_b.start()

    def set_t_frac(self, tf: float):
        self.t_frac = float(tf)
        # Non-blocking background stop once Tier B (or Tier A) is annealed to 0 (joined at train end)
        if (not self._b_stopped) and self.t_frac >= self.cool_start:
            self._b_stopped = True
            self.prod_b.request_stop()
        if (not self._a_stopped) and self.cool_p_a <= 0.0 and self.t_frac >= self.cool_start:
            self._a_stopped = True
            self.prod_a.request_stop()

    def mix_probs(self, tf: float = None):
        t = self.t_frac if tf is None else float(tf)
        if t < self.mid_start:
            pa, pb = self.p_a_plateau, self.p_b_plateau
        elif t < self.cool_start:
            alpha = (t - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            pa = self.p_a_plateau * (1.0 - alpha) + max(self.cool_p_a, 0.20 * self.p_a_plateau) * alpha
            pb = self.p_b_plateau * (1.0 - alpha)
        else:
            pa, pb = self.cool_p_a, 0.0
        if not self.prod_a.active or self._a_stopped:
            pa = 0.0
        if not self.prod_b.active or self._b_stopped:
            pb = 0.0
        return pa, pb

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int):
        """Return `(tier_tag, (ids, cats, elig, cats_in, abs_blk))` or `('train', None)` to use `/data/train`."""
        pa, pb = self.mix_probs()
        if pa <= 0.0 and pb <= 0.0:
            self.bins_train += 1
            self.toks_train += T
            return "train", None

        u = float(self._mix_rng.random())
        if u < pa:
            out = self.pack_a.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_a += 1
                self.toks_a += T
                return "a", out
        elif u < pa + pb:
            out = self.pack_b.try_assemble_bin(T, bos_id, eos_id)
            if out is not None:
                self.bins_b += 1
                self.toks_b += T
                return "b", out

        self.bins_train += 1
        self.toks_train += T
        return "train", None

    def stop(self):
        self._b_stopped = True
        self._a_stopped = True
        self.prod_a.stop()
        self.prod_b.stop()

    def stats(self) -> dict:
        tot_b = max(1, self.bins_train + self.bins_a + self.bins_b)
        return {
            "bins_train": int(self.bins_train),
            "bins_a": int(self.bins_a),
            "bins_b": int(self.bins_b),
            "share_train": round(self.bins_train / float(tot_b), 4),
            "share_a": round(self.bins_a / float(tot_b), 4),
            "share_b": round(self.bins_b / float(tot_b), 4),
            "toks_train_rank": int(self.toks_train),
            "toks_a_rank": int(self.toks_a),
            "toks_b_rank": int(self.toks_b),
            "prod_a_docs": int(self.prod_a.docs_produced),
            "prod_b_docs": int(self.prod_b.docs_produced),
            "prod_a_err": int(self.prod_a.errors),
            "prod_b_err": int(self.prod_b.errors),
            "hold_rej": int(self.prod_a.hold_rejected + self.prod_b.hold_rejected),
            "oh_norm_docs": int(self.prod_a.oh_norm_docs + self.prod_b.oh_norm_docs),
            "a_norm_docs": int(self.prod_a.a_norm_docs + self.prod_b.a_norm_docs),
            "a_repo_cap_drop": int(self.prod_a.a_repo_cap_dropped + self.prod_b.a_repo_cap_dropped),
            "nonpy_kept": int(self.prod_a.nonpy_kept + self.prod_b.nonpy_kept),
            "a_r0_r1_r2_drop": (
                int(self.prod_a.r0_kept),
                int(self.prod_a.r1_kept),
                int(self.prod_a.r2_kept),
                int(self.prod_a.r2_dropped),
            ),
            "b_r0_r1_r2_drop": (
                int(self.prod_b.r0_kept),
                int(self.prod_b.r1_kept),
                int(self.prod_b.r2_kept),
                int(self.prod_b.r2_dropped),
            ),
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
        }
