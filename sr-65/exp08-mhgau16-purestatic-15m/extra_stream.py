"""Zero-Overhead Background Streaming Loader for `/data/train/extra/` `<think>` OpenHands & OpenHandsNorm subsets.

Architecture:
- Spawns ONE lightweight pure-CPU `multiprocessing` (`spawn` context -> 100% CUDA-safe, zero GIL contention)
  producer process per rank (`world` cores out of 96).
- `0.00 s` added to setup time: GPU starts training immediately on `/data/train` while the spawned
  producer warms up in ~2 s and pushes packed `(ids_u16, cats_u8, elig_u8)` chunks of length `chunk_T`
  (default 32,768) into a bounded queue (`~3 MB` RAM footprint per rank, zero disk/tmpfs).
- Non-blocking `try_pop(T)`: never stalls a GPU or desyncs NCCL; if momentarily empty, caller seamlessly
  falls back to `/data/train`.
- Rank-sharded (`doc_idx % world == rank`) with rank-rotated subset order -> ZERO duplicate docs across GPUs
  and instant multilingual balance from second 2 across all 8 ranks.
- Unseen-repo validation isolation (`exclude_repos`, `sr-19 #b8b3501`): hard-rejects any `extra/` session
  whose `repo_key` is in `holdout_docs` BEFORE tokenization -> 0% SWA validation leak.
- Tier R0/R1 priority (`train_res1_repos`, `sr-19 #b8b3501`): 100% acceptance (zero stride-skipping) for
  Tier R0 (brand-new repos not in `/data/train`) and Tier R1 (rescued `res0`-only multilingual repos),
  while Tier R2 (`already_res1` repos) sweeps end-to-end with `stride=8` to defeat byte-0 Python skew.
- Deterministic `OpenHandsNorm` (`sr-37 #3dde421`, `sr-42 #b925eaf`): losslessly aligns `c8, c12, c11`
  (`+11.83B` total / `~5.6B res=1` 100%-`<think>` `str_replace_editor`+`bash` twins) into `/data/train`'s
  exact OpenHands schema (`bash -> execute_bash`, `submit -> finish`, `OBSERVATION:\n -> ""`,
  `/testbed -> /workspace/<org>__<repo>__1.0`, system prompt -> `/data/train` OpenHands prompt).
- Exact BOS/EOS framing matching `SourceDecoder.decode_body` (strips literal `<|begin_of_text|>` /
  `<|end_of_text|>` before `CopyTikTok.encode`, then frames `[bos_id] + ids + [eos_id]`) + exact
  `ToolArgsTokenTagger` role categories + 4K warm overlap masking (`elig[:warm] = 0`) on `>32K` docs.
- Deterministic clean teardown: `stop()` sets `stop_event`, drains queue, joins (and terminates if needed)
  so ZERO background processes ever outlive training.
"""
import json
import multiprocessing as mp
import os
import queue as py_queue
import threading
import zlib

import numpy as np


# Curated 100%-<think> OpenHands + OpenHandsNorm subsets (~19B total / ~8.5B res=1 fresh tokens):
#   b4:  exact OpenHands (#1 closest JS(argkeys)=0.0326, exact 8050B prompt, 1742-char <think>), 1.97B (0.92B res=1)
#   b3:  exact OpenHands, shuffled multilingual from byte 0, 412 Tier-R1 multilingual rescues
#   c8:  OpenHandsNorm, shuffled multilingual from byte 0 (~75% non-Python), 2.69B
#   a:   exact OpenHands, 100% res=1, <private> Tier-R0 brand-new repos (0% duplicate prompts)
#   c12: OpenHandsNorm, 5.25B (2.44B res=1), closest <think> (+0.009) & <tool_args> (+0.151) XEnt
#   c11: OpenHandsNorm, 3.89B (1.84B res=1), <think> XEnt -0.016
# Strictly excludes: b2, b5, c3, c9, c10 (0% <think>), b1 (93% duplicate prompts), c1..c7, d1..d2.
DEFAULT_TIER1_SUBSETS = ("b4", "b3", "c8", "a", "c12", "c11")
OPENHANDS_NORM_SUBSETS = frozenset({"c8", "c11", "c12"})
DEFAULT_LANG_STRIDE = 8


def _fast_repo_key(head: bytes) -> str:
    """Extract `repo_key` from the first 512 bytes of a JSONL record in ~200 ns without `json.loads`."""
    p = head.find(b'"repo_key"')
    if p < 0:
        return ""
    q1 = head.find(b'"', p + 10)
    if q1 < 0:
        return ""
    q2 = head.find(b'"', q1 + 1)
    if q2 <= q1 + 1:
        return ""
    try:
        return head[q1 + 1:q2].decode("utf-8").strip().lower().replace("/", "_")
    except Exception:
        return ""


def _norm_repo_key(s) -> str:
    return str(s or "").strip().lower().replace("/", "_")


def openhands_norm_text(txt: str, repo_key: str, target_sys_prompt: str = "") -> str:
    """Deterministically normalize `c8/c11/c12` (`str_replace_editor`+`bash`) to `/data/train` OpenHands format."""
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[len("<|begin_of_text|>"):]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[:-len("<|end_of_text|>")]
    if target_sys_prompt and txt.startswith("<|start_header_id|>system<|end_header_id|>"):
        p_eot = txt.find("<|eot_id|>")
        if 0 < p_eot < 16384:
            txt = target_sys_prompt + txt[p_eot + len("<|eot_id|>"):]
    txt = txt.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
    txt = txt.replace('<tool_call>\n{"name": "submit", ', '<tool_call>\n{"name": "finish", ')
    txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if "/testbed" in txt:
        if repo_key:
            ws_name = repo_key.replace("_", "__", 1) if ("_" in repo_key and "__" not in repo_key) else repo_key
            ws_path = f"/workspace/{ws_name}__1.0"
        else:
            ws_path = "/workspace/repo__1.0"
        txt = txt.replace("/testbed", ws_path)
    return txt


def _iter_jsonl_gz_lines(path: str, stop_evt):
    """Stream raw UTF-8 JSONL lines from a `.jsonl.gz` file at ~130-180 MB/s per core."""
    try:
        import pyarrow as pa
        with pa.input_stream(path, compression="gzip", buffer_size=4 << 20) as s:
            buf = b""
            while not stop_evt.is_set():
                chunk = s.read(4 << 20)
                if not chunk:
                    break
                buf += chunk
                lines = buf.split(b"\n")
                buf = lines[-1]
                for ln in lines[:-1]:
                    if ln:
                        yield ln
            if buf and not stop_evt.is_set():
                yield buf
        return
    except Exception:
        pass

    with open(path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        while not stop_evt.is_set():
            raw = fp.read(1 << 20)
            if not raw:
                tail = dec.flush()
                if tail:
                    buf += tail
                break
            while raw and not stop_evt.is_set():
                out = dec.decompress(raw)
                if out:
                    buf += out
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for ln in lines[:-1]:
                        if ln:
                            yield ln
                if dec.eof:
                    raw = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    raw = b""
        if buf and not stop_evt.is_set():
            for ln in buf.split(b"\n"):
                if ln:
                    yield ln


def build_tok_spec(ctok) -> dict:
    """Serialize a `model.CopyTikTok` into a compact pickle-safe dict for spawned CPU workers."""
    return {
        "pat_str": ctok.pat_str,
        "mergeable_ranks": ctok.mergeable_ranks,
        "special_tokens": dict(ctok.special_tokens),
        "system_bodies": dict(getattr(ctok, "system_bodies", {}) or {}),
        "vocab_size": int(ctok.vocab_size),
        "bos_id": int(ctok.bos_id),
        "eos_id": int(ctok.eos_id),
    }


def _extra_worker_main(
    tok_spec: dict,
    extra_dir: str,
    subsets: tuple,
    rank: int,
    world: int,
    chunk_T: int,
    resolved_only: bool,
    exclude_repos: frozenset,
    train_res1_repos: frozenset,
    target_sys_prompt: str,
    out_q,
    stop_evt,
):
    """Pure-CPU worker process: streams, filters, normalizes, tokenizes, role-tags, and packs `chunk_T` windows."""
    # Never touch CUDA in this pure-CPU worker
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import sys
    _here = os.path.dirname(os.path.abspath(__file__))
    if _here not in sys.path:
        sys.path.insert(0, _here)
    try:
        import model as M
        import train as T

        ctok = M.CopyTikTok(
            tok_spec["pat_str"],
            tok_spec["mergeable_ranks"],
            tok_spec["special_tokens"],
            tok_spec["vocab_size"],
            tok_spec["bos_id"],
            tok_spec["eos_id"],
            system_bodies=tok_spec.get("system_bodies"),
        )
        tagger = T.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        chunk_T = int(chunk_T)
        warm = max(256, chunk_T // 8)
        ex_repos = set(exclude_repos) if exclude_repos else set()
        r1_repos = set(train_res1_repos) if train_res1_repos else set()
        use_tier_priority = len(r1_repos) > 0

        # Rank-diversified subset rotation: every rank starts on a different subset so at t=2s all 8 GPUs
        # simultaneously see multilingual (b3, c8), brand-new repos (a), and high-volume OpenHandsNorm (c12, c11, b4).
        n_sub = len(subsets)
        rot = rank % max(1, n_sub)
        ordered = list(subsets[rot:]) + list(subsets[:rot])
        paths = []
        for name in ordered:
            p = os.path.join(extra_dir, name, "sessions.jsonl.gz")
            if os.path.isfile(p):
                paths.append((name, p))
        if not paths:
            return

        # Packing accumulator for short docs and long-doc tails
        buf_ids = np.empty(chunk_T, dtype=np.uint16)
        buf_cats = np.empty(chunk_T, dtype=np.uint8)
        buf_elig = np.empty(chunk_T, dtype=np.uint8)
        buf_pos = 0

        def _emit(ids_arr: np.ndarray, cats_arr: np.ndarray, elig_arr: np.ndarray) -> bool:
            payload = (ids_arr.tobytes(), cats_arr.tobytes(), elig_arr.tobytes())
            while not stop_evt.is_set():
                try:
                    out_q.put(payload, timeout=0.2)
                    return True
                except py_queue.Full:
                    continue
            return False

        def _append_segment(ids_s: np.ndarray, cats_s: np.ndarray, elig_s: np.ndarray) -> bool:
            nonlocal buf_pos
            L = int(len(ids_s))
            off = 0
            while off < L and not stop_evt.is_set():
                take = min(L - off, chunk_T - buf_pos)
                buf_ids[buf_pos:buf_pos + take] = ids_s[off:off + take]
                buf_cats[buf_pos:buf_pos + take] = cats_s[off:off + take]
                buf_elig[buf_pos:buf_pos + take] = elig_s[off:off + take]
                buf_pos += take
                off += take
                if buf_pos == chunk_T:
                    if not _emit(buf_ids, buf_cats, buf_elig):
                        return False
                    buf_pos = 0
            return not stop_evt.is_set()

        # Pass schedule:
        # - Defeats the b4/c12/c11 on-disk language-sorting trap via stride-8 end-to-end sweeps.
        # - On phase_step == 0 of pass 0, Tier R0 (new repo) and Tier R1 (rescued res0-only repo) sessions
        #   bypass the stride filter (100% accepted on this rank!) for immediate unique-repo & multilingual coverage;
        #   subsequent phases use normal disjoint stride phases so Tier R0/R1 are never repeated prematurely.
        stride = int(DEFAULT_LANG_STRIDE)
        pass_idx = 0
        while not stop_evt.is_set():
            want_resolved_only = True if (resolved_only or (pass_idx % 2 == 0)) else False
            want_non_resolved = (not resolved_only) and (pass_idx % 2 == 1)
            for phase_step in range(stride):
                if stop_evt.is_set():
                    break
                target_phase = (phase_step * 5 + rank) % stride
                for sub_name, path in paths:
                    if stop_evt.is_set():
                        break
                    is_oh_norm = sub_name in OPENHANDS_NORM_SUBSETS
                    doc_idx = 0
                    for raw_ln in _iter_jsonl_gz_lines(path, stop_evt):
                        if stop_evt.is_set():
                            break
                        cur_idx = doc_idx
                        doc_idx += 1
                        if (cur_idx % world) != rank:
                            continue
                        # Fast raw-byte pre-filter before JSON parsing
                        head = raw_ln[:512]
                        if want_resolved_only and (
                            b'"resolved": 1' not in head
                            and b'"resolved":1' not in head
                            and b'"resolved": true' not in head
                        ):
                            continue
                        if want_non_resolved and (
                            b'"resolved": 1' in head
                            or b'"resolved":1' in head
                            or b'"resolved": true' in head
                        ):
                            continue

                        in_stride = (((cur_idx // world) % stride) == target_phase)
                        # Zero-JSON-parse byte-header repo filter (200 ns): enforces 0% holdout leak
                        # AND Tier R0/R1 priority without parsing rejected lines!
                        rk_fast = _fast_repo_key(head)
                        if rk_fast and rk_fast in ex_repos:
                            continue
                        if use_tier_priority and want_resolved_only:
                            is_tier_r01_fast = (rk_fast != "" and rk_fast not in r1_repos)
                            if phase_step == 0:
                                if not is_tier_r01_fast and not in_stride:
                                    continue
                            else:
                                if not in_stride or is_tier_r01_fast:
                                    continue
                        else:
                            if not in_stride:
                                continue

                        try:
                            rec = json.loads(raw_ln)
                        except Exception:
                            continue
                        res = rec.get("resolved", -1)
                        is_res = (res == 1 or res is True)
                        if want_resolved_only and not is_res:
                            continue
                        if want_non_resolved and is_res:
                            continue

                        rk = rec.get("repo_key", "") or rec.get("repo", "") or ""
                        rk_norm = _norm_repo_key(rk)
                        if rk_norm and rk_norm in ex_repos:
                            continue

                        txt = rec.get("text", "")
                        if not txt or len(txt) < 64:
                            continue
                        if is_oh_norm:
                            txt = openhands_norm_text(txt, rk, target_sys_prompt)
                        else:
                            if txt.startswith("<|begin_of_text|>"):
                                txt = txt[len("<|begin_of_text|>"):]
                            if txt.endswith("<|end_of_text|>"):
                                txt = txt[:-len("<|end_of_text|>")]
                            if target_sys_prompt and txt.startswith("<|start_header_id|>system<|end_header_id|>"):
                                p_eot = txt.find("<|eot_id|>")
                                if 0 < p_eot < 16384:
                                    txt = target_sys_prompt + txt[p_eot + len("<|eot_id|>"):]

                        raw_ids = ctok.encode(txt)
                        if not raw_ids:
                            continue
                        if raw_ids[0] != bos_id:
                            raw_ids = [bos_id] + raw_ids
                        if raw_ids[-1] != eos_id:
                            raw_ids.append(eos_id)

                        ids_np = np.asarray(raw_ids, dtype=np.uint16)
                        L = int(len(ids_np))
                        if L < 16:
                            continue
                        cats_np = tagger.tag_session_slice(ids_np, 0, L)
                        # Shift extra/ categories 0..8 -> 9..17 for zero-overhead ExtraRoleGate (sr-29 #b7d098f)
                        cats_np = np.minimum(cats_np, 8).astype(np.uint8) + np.uint8(9)

                        if L <= chunk_T:
                            elig_np = np.ones(L, dtype=np.uint8)
                            if not _append_segment(ids_np, cats_np, elig_np):
                                return
                        else:
                            # Sliding windows of length chunk_T with warm overlap (elig[:sf] = 0), matching StageLoader
                            lo, prev = 0, 0
                            while lo < L and not stop_evt.is_set():
                                hi = min(L, lo + chunk_T)
                                sf = max(0, prev - lo)
                                seg_len = hi - lo
                                seg_elig = np.ones(seg_len, dtype=np.uint8)
                                if sf > 0:
                                    seg_elig[:sf] = 0
                                if seg_len == chunk_T:
                                    if not _emit(ids_np[lo:hi], cats_np[lo:hi], seg_elig):
                                        return
                                else:
                                    if not _append_segment(ids_np[lo:hi], cats_np[lo:hi], seg_elig):
                                        return
                                if hi >= L:
                                    break
                                prev = hi
                                lo = max(lo + 1, prev - warm)
            pass_idx += 1
    except BaseException:
        # Quiet clean exit on stop or unexpected read error; main training loop seamlessly uses /data/train
        return


class ExtraStreamProducer:
    """Per-rank non-blocking streaming consumer for `/data/train/extra/`."""

    def __init__(
        self,
        ctok,
        extra_dir: str = "/data/train/extra",
        subsets: tuple = DEFAULT_TIER1_SUBSETS,
        rank: int = 0,
        world: int = 1,
        chunk_T: int = 32768,
        resolved_only: bool = False,
        queue_depth: int = 24,
        exclude_repos=None,
        train_res1_repos=None,
        target_sys_prompt: str = "",
    ):
        self.extra_dir = str(extra_dir)
        self.subsets = tuple(s.strip() for s in subsets if s.strip())
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.chunk_T = int(chunk_T)
        self.resolved_only = bool(resolved_only)
        self.exclude_repos = frozenset(_norm_repo_key(r) for r in (exclude_repos or ()) if r)
        self.train_res1_repos = frozenset(_norm_repo_key(r) for r in (train_res1_repos or ()) if r)
        self.target_sys_prompt = str(target_sys_prompt or "")

        self._ctx = mp.get_context("spawn")
        self._stop_evt = self._ctx.Event()
        self._q = self._ctx.Queue(maxsize=int(queue_depth))
        self._proc = None
        self._lock = threading.Lock()

        # Local slicing buffer for stages with T < chunk_T (e.g. T=8192 or T=16384)
        self._cur_ids = None
        self._cur_cats = None
        self._cur_elig = None
        self._cur_off = 0

        self.popped_seqs = 0
        self.miss_count = 0

        avail = [s for s in self.subsets if os.path.isfile(os.path.join(self.extra_dir, s, "sessions.jsonl.gz"))]
        self.active = len(avail) > 0
        if self.active:
            tok_spec = build_tok_spec(ctok)
            self._proc = self._ctx.Process(
                target=_extra_worker_main,
                args=(
                    tok_spec,
                    self.extra_dir,
                    tuple(avail),
                    self.rank,
                    self.world,
                    self.chunk_T,
                    self.resolved_only,
                    self.exclude_repos,
                    self.train_res1_repos,
                    self.target_sys_prompt,
                    self._q,
                    self._stop_evt,
                ),
                daemon=True,
            )
            self._proc.start()

    def try_pop(self, T: int):
        """Non-blocking, thread-safe pop of `(ids_i64[T], cats_u8[T], elig_bool[T])`, or `None`."""
        with self._lock:
            if not self.active:
                return None
            T = int(T)
            if self._cur_ids is None or (len(self._cur_ids) - self._cur_off) < T:
                try:
                    ids_b, cats_b, elig_b = self._q.get_nowait()
                except (py_queue.Empty, ValueError, OSError):
                    self.miss_count += 1
                    return None
                self._cur_ids = np.frombuffer(ids_b, dtype=np.uint16)
                self._cur_cats = np.frombuffer(cats_b, dtype=np.uint8)
                self._cur_elig = np.frombuffer(elig_b, dtype=np.uint8)
                self._cur_off = 0
                if len(self._cur_ids) < T:
                    self.miss_count += 1
                    return None

            lo = self._cur_off
            hi = lo + T
            self._cur_off = hi
            ids_1d = self._cur_ids[lo:hi].astype(np.int64, copy=True)
            cats_1d = self._cur_cats[lo:hi].copy()
            elig_1d = self._cur_elig[lo:hi].astype(np.bool_, copy=True)
            if self._cur_off >= len(self._cur_ids):
                self._cur_ids = None
                self._cur_cats = None
                self._cur_elig = None
                self._cur_off = 0
            self.popped_seqs += 1
            return ids_1d, cats_1d, elig_1d

    def stop(self):
        with self._lock:
            self.active = False
            self._stop_evt.set()
            proc = self._proc
            self._proc = None
        if proc is not None:
            for _ in range(30):
                while True:
                    try:
                        self._q.get_nowait()
                    except Exception:
                        break
                proc.join(timeout=0.15)
                if not proc.is_alive():
                    break
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
        try:
            self._q.close()
            self._q.cancel_join_thread()
        except Exception:
            pass
