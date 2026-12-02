"""Zero-Idle Async Tiered Curated `/data/train/extra/` Streamer (`extra_streamer.py`).

Streams & tokenizes curated OpenHands `<think>` trajectories from `/data/train/extra/`
in background `spawn` CPU workers (100% safe after CUDA/NCCL init; zero `fork()`),
writing atomic immutable shards (`uint16` tokens, `uint8` 9-cat tags, `int64` offsets)
into `extra_dir` for zero-idle hot-mounting across all DDP ranks.

Curation (empirically verified on `/data/train/extra/`, incorporating sr-42 #b925eaf audit):
  - Tier `"a"` (`extra/a`): 100% resolved, 100% `<think>`, exact same agent & harness as `/data/train`.
  - Tier `"b"` (`extra/b3`, `extra/b4`, `extra/b1`, plus OpenHands schema twins `extra/c8`, `extra/c12`, `extra/c11`
    with 1-line lossless normalizer `<tool_call>\n{"name": "bash",` -> `<tool_call>\n{"name": "execute_bash",`):
    100% `<think>`, strictly filtered to `resolved == 1` and `"<think>" in text` (hard-excludes non-thinking
    `b2/b5/c3/c9/c10` traps). `b3` and `c8` are shuffled multilingual (~75% non-Python) from byte 0, eliminating
    byte-0 Python skew in sequential streaming.
  - Strict `val_res1` repo-disjoint hygiene: skips any session whose `repo_key` is in `exclude_repos`.
  - Exact `SourceDecoder.decode_body` parity: strips `<|begin_of_text|>` / `<|end_of_text|>`,
    wraps with `[bos_id] + encode_native(txt) + [eos_id]`, and runs `ToolArgsTokenTagger`.
"""
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import numpy as np


_BOS_MARK = "<|begin_of_text|>"
_EOS_MARK = "<|end_of_text|>"
_BASH_OLD = '<tool_call>\n{"name": "bash",'
_BASH_NEW = '<tool_call>\n{"name": "execute_bash",'


def _open_gz_stream(path: str):
    """Fast streaming gzip reader (prefers `pyarrow.input_stream`, falls back to `gzip.open`)."""
    try:
        import pyarrow as pa
        return pa.input_stream(path), True
    except Exception:
        import gzip
        return gzip.open(path, "rb"), False


def _flush_shard(
    extra_dir: str,
    tier: str,
    worker_id: int,
    shard_idx: int,
    tok_parts: list,
    cat_parts: list,
    doc_lens: list,
) -> tuple[str, int, int]:
    """Atomically writes `.u16`, `.u8`, and `.offs.npy` (commit marker written LAST)."""
    stem = f"{tier}_{worker_id:02d}_{shard_idx:04d}"
    u16_tmp = os.path.join(extra_dir, f".{stem}.u16.tmp")
    u8_tmp = os.path.join(extra_dir, f".{stem}.u8.tmp")
    off_tmp = os.path.join(extra_dir, f".{stem}.offs.npy.tmp")
    u16_dst = os.path.join(extra_dir, f"{stem}.u16")
    u8_dst = os.path.join(extra_dir, f"{stem}.u8")
    off_dst = os.path.join(extra_dir, f"{stem}.offs.npy")

    toks_cat = np.concatenate(tok_parts)
    cats_cat = np.concatenate(cat_parts)
    lens_arr = np.asarray(doc_lens, dtype=np.int64)
    ends = np.cumsum(lens_arr, dtype=np.int64)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)

    with open(u16_tmp, "wb") as ft:
        ft.write(toks_cat.tobytes())
    with open(u8_tmp, "wb") as fc:
        fc.write(cats_cat.tobytes())
    with open(off_tmp, "wb") as fo:
        np.save(fo, offs)

    os.replace(u16_tmp, u16_dst)
    os.replace(u8_tmp, u8_dst)
    os.replace(off_tmp, off_dst)
    return stem, int(len(doc_lens)), int(len(toks_cat))


def _extra_worker_main(
    worker_id: int,
    tier: str,
    gz_specs: list[tuple[str, bool]],
    tok_path: str,
    extra_dir: str,
    exclude_repos: list[str],
    require_resolved: bool,
    require_think: bool,
    shard_toks: int,
    max_toks: int,
    stop_event,
    here_dir: str,
):
    """Background `spawn` worker: stream-decompress, filter, normalize, tokenize, tag, and atomically flush shards."""
    try:
        if here_dir and here_dir not in sys.path:
            sys.path.insert(0, here_dir)
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import tok_utils as TU

        ctok = TU.CopyTikTok.load(tok_path)
        tagger = TU.ToolArgsTokenTagger(ctok)
        bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
        excl = set(exclude_repos)

        tok_parts = []
        cat_parts = []
        doc_lens = []
        buf_toks = 0
        total_toks = 0
        shard_idx = 0

        for gz_path, norm_bash in gz_specs:
            if stop_event.is_set() or (max_toks > 0 and total_toks >= max_toks):
                break
            if not os.path.isfile(gz_path):
                continue
            raw, _is_pa = _open_gz_stream(gz_path)
            try:
                buf = b""
                while not stop_event.is_set() and (max_toks <= 0 or total_toks < max_toks):
                    chunk = raw.read(1 << 20)
                    if not chunk:
                        break
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines[-1]
                    for ln in lines[:-1]:
                        if stop_event.is_set() or (max_toks > 0 and total_toks >= max_toks):
                            break
                        if not ln:
                            continue
                        try:
                            obj = json.loads(ln)
                        except Exception:
                            continue
                        if require_resolved and obj.get("resolved") not in (1, True):
                            continue
                        rk = obj.get("repo_key")
                        if rk and rk in excl:
                            continue
                        txt = obj.get("text")
                        if not txt or len(txt) < 64:
                            continue
                        if require_think and "<think>" not in txt:
                            continue
                        if txt.startswith(_BOS_MARK):
                            txt = txt[len(_BOS_MARK):]
                        if txt.endswith(_EOS_MARK):
                            txt = txt[:-len(_EOS_MARK)]
                        if norm_bash:
                            txt = txt.replace(_BASH_OLD, _BASH_NEW)
                        ids = ctok.encode_native(txt)
                        n_ids = len(ids)
                        if n_ids < 16:
                            continue
                        n_i = n_ids + 2
                        arr = np.empty(n_i, dtype=np.uint16)
                        arr[0] = bos_id
                        arr[1:-1] = ids
                        arr[-1] = eos_id
                        c_arr = tagger.tag_session_slice(np.asarray(arr[:-1], dtype=np.int64), 0, n_i)
                        tok_parts.append(arr)
                        cat_parts.append(c_arr)
                        doc_lens.append(n_i)
                        buf_toks += n_i
                        total_toks += n_i
                        if buf_toks >= shard_toks:
                            _flush_shard(extra_dir, tier, worker_id, shard_idx, tok_parts, cat_parts, doc_lens)
                            shard_idx += 1
                            tok_parts.clear()
                            cat_parts.clear()
                            doc_lens.clear()
                            buf_toks = 0
                # Trailing line if file lacked final newline
                if buf and not stop_event.is_set() and (max_toks <= 0 or total_toks < max_toks):
                    try:
                        obj = json.loads(buf)
                        ok = (not require_resolved or obj.get("resolved") in (1, True))
                        rk = obj.get("repo_key")
                        txt = obj.get("text") if (ok and (not rk or rk not in excl)) else None
                        if txt and len(txt) >= 64 and (not require_think or "<think>" in txt):
                            if txt.startswith(_BOS_MARK):
                                txt = txt[len(_BOS_MARK):]
                            if txt.endswith(_EOS_MARK):
                                txt = txt[:-len(_EOS_MARK)]
                            if norm_bash:
                                txt = txt.replace(_BASH_OLD, _BASH_NEW)
                            ids = ctok.encode_native(txt)
                            if len(ids) >= 16:
                                n_i = len(ids) + 2
                                arr = np.empty(n_i, dtype=np.uint16)
                                arr[0] = bos_id
                                arr[1:-1] = ids
                                arr[-1] = eos_id
                                c_arr = tagger.tag_session_slice(np.asarray(arr[:-1], dtype=np.int64), 0, n_i)
                                tok_parts.append(arr)
                                cat_parts.append(c_arr)
                                doc_lens.append(n_i)
                                buf_toks += n_i
                                total_toks += n_i
                    except Exception:
                        pass
            finally:
                try:
                    raw.close()
                except Exception:
                    pass

        if tok_parts and not stop_event.is_set():
            _flush_shard(extra_dir, tier, worker_id, shard_idx, tok_parts, cat_parts, doc_lens)
    except Exception:
        traceback.print_exc()


class AsyncExtraStreamer:
    """Rank-0 manager for background `spawn` `/data/train/extra/` shard workers."""

    def __init__(
        self,
        data_dir: str,
        tok_path: str,
        extra_dir: str,
        exclude_repos: set[str],
        shard_toks: int = 16_000_000,
        max_toks_a: int = 1_200_000_000,
        max_toks_b_each: int = 950_000_000,
        enable_b: bool = True,
        enable_c: bool = True,
        max_workers: int = 4,
    ):
        self.extra_dir = extra_dir
        self.ctx = mp.get_context("spawn")
        self.stop_event = self.ctx.Event()
        self.procs: list = []
        self.seen_stems: set[str] = set()
        self.t_start = time.perf_counter()

        extra_root = os.path.join(data_dir, "extra")
        if not os.path.isdir(extra_root):
            return
        os.makedirs(extra_dir, exist_ok=True)
        excl_list = sorted(str(r) for r in exclude_repos if r)
        here_dir = os.path.dirname(os.path.abspath(__file__))

        def _p(sub: str):
            p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
            return p if os.path.isfile(p) else None

        # Build worker assignments:
        #   w0 (tier="a"): extra/a (exact same agent, 100% res=1, 100% <think>)
        #   w1 (tier="b"): extra/b3 (shuffled multilingual ~75% non-Python from byte 0, exact /data/train system prompt)
        #   w2 (tier="b"): extra/b4 -> extra/b1 (OpenHands 100% <think>, res=1)
        #   w3 (tier="b"): extra/c8 (shuffled multilingual ~76% non-Python from byte 0) -> c12 -> c11 (OpenHands schema twins, bash->execute_bash)
        specs = []
        pa = _p("a")
        if pa:
            specs.append(("a", [(pa, False)], True, True, int(max_toks_a)))
        if enable_b:
            b_groups = []
            p_b3 = _p("b3")
            if p_b3:
                b_groups.append([(p_b3, False)])
            b41 = [(p, False) for s in ("b4", "b1") if (p := _p(s))]
            if b41:
                b_groups.append(b41)
            if enable_c:
                c_twins = [(p, True) for s in ("c8", "c12", "c11") if (p := _p(s))]
                if c_twins:
                    b_groups.append(c_twins)

            max_b_workers = max(1, int(max_workers) - len(specs))
            if len(b_groups) <= max_b_workers:
                for grp in b_groups:
                    specs.append(("b", grp, True, True, int(max_toks_b_each * len(grp))))
            elif b_groups:
                buckets = [[] for _ in range(max_b_workers)]
                for i, grp in enumerate(b_groups):
                    buckets[i % max_b_workers].extend(grp)
                for bkt in buckets:
                    specs.append(("b", bkt, True, True, int(max_toks_b_each * len(bkt))))

        for wid, (tier, gz_specs, req_res, req_thk, mtoks) in enumerate(specs):
            p = self.ctx.Process(
                target=_extra_worker_main,
                args=(
                    wid, tier, gz_specs, tok_path, extra_dir, excl_list,
                    req_res, req_thk, int(shard_toks), int(mtoks),
                    self.stop_event, here_dir,
                ),
                daemon=True,
            )
            p.start()
            self.procs.append(p)

    def poll_new_shards(self) -> list[tuple[str, str]]:
        """Non-blocking scan for newly committed immutable shards (`*.offs.npy`)."""
        if not self.procs or not os.path.isdir(self.extra_dir):
            return []
        found = []
        try:
            for fn in sorted(os.listdir(self.extra_dir)):
                if not fn.endswith(".offs.npy") or fn.startswith("."):
                    continue
                stem = fn[:-len(".offs.npy")]
                if stem in self.seen_stems:
                    continue
                u16_p = os.path.join(self.extra_dir, f"{stem}.u16")
                u8_p = os.path.join(self.extra_dir, f"{stem}.u8")
                if os.path.isfile(u16_p) and os.path.isfile(u8_p):
                    tier = stem.split("_", 1)[0]
                    self.seen_stems.add(stem)
                    found.append((tier, stem))
        except Exception:
            traceback.print_exc()
        return found

    def stop(self):
        self.stop_event.set()
        for p in self.procs:
            try:
                p.join(timeout=2.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=1.0)
            except Exception:
                pass
        self.procs.clear()


class MountedExtraShard:
    """Read-only memory-mapped immutable extra shard opened identically by every DDP rank."""

    def __init__(self, extra_dir: str, tier: str, stem: str):
        self.tier = tier
        self.stem = stem
        self.offs = np.load(os.path.join(extra_dir, f"{stem}.offs.npy"))
        self.n_docs = int(len(self.offs))
        self.n_toks = int(self.offs[-1, 1]) if self.n_docs > 0 else 0
        self.toks = np.memmap(os.path.join(extra_dir, f"{stem}.u16"), dtype=np.uint16, mode="r", shape=(self.n_toks,))
        self.cats = np.memmap(os.path.join(extra_dir, f"{stem}.u8"), dtype=np.uint8, mode="r", shape=(self.n_toks,))
        self.sess_hashes = (np.arange(self.n_docs, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        self.cursor = 0
        self.perm: np.ndarray | None = None
        self.epoch = 0

    def next_doc(self, rng: np.random.Generator) -> int:
        if self.perm is None or self.cursor >= self.n_docs:
            self.perm = rng.permutation(self.n_docs)
            self.cursor = 0
            self.epoch += 1
        d = int(self.perm[self.cursor])
        self.cursor += 1
        return d
