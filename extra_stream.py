"""Zero-stall per-rank streaming loader for `/data/train/extra/*` (`sessions.jsonl.gz`).

Reads gzipped JSONL subsets directly via `pyarrow.input_stream` (`~90 MB/s` per core),
shards deterministically across DDP ranks (`line_idx % world == rank`, zero IPC),
filters `resolved` BEFORE full JSON parse/tokenization, encodes with the run's
`CopyTikTok`, pre-tags categories with `ToolArgsTokenTagger` (including `orphan_damp`),
packs into full `T`-token windows, and fills an event-synchronized pre-pinned CPU
ring buffer (`RING_DEPTH = 8`) completely overlapped with 8xH100 training (`0.0s` stall).
"""
import hashlib
import json
import os
import queue
import re
import threading
import time

import numpy as np
import pyarrow as pa
import torch

import data_utils as DU
import model as M

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EXTRA_A_FIN_TOOL = "<|start_header_id|>tool<|end_header_id|>\n<tool_response>The task is complete.</tool_response><|eot_id|>"


def canon_repo_key(s: str) -> str:
    """Canonicalizes repo identifiers across `/data/train` and `/data/train/extra/*` (`owner/repo`, `owner__repo__1.2`, `owner_repo`)."""
    if not s:
        return ""
    out = _VER_SUFFIX_RE.sub("", str(s).strip().lower())
    out = out.replace("/", "_").replace("__", "_")
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def normalize_extra_text(txt: str, sub_name: str) -> str:
    """Schema-aligns `/data/train/extra/*` trajectories to `/data/train` conventions:
    - `ExtraANorm` (`a`): strips terminal empty-dict `finish{}` + `'The task is complete.'` stub so `<tool_args>` never trains `p('}' | 'finish', '{') -> 1`.
    - `OpenHandsNorm` (`c*`, e.g. `c8, c11, c12`): maps `\"name\": \"bash\"` -> `\"execute_bash\"`, strips `<tool_response>OBSERVATION:\\n` prefix,
      keeps `\"submit\"` distinct from `\"finish\"`, and strips terminal empty-dict `submit{}` turn if no assistant reply follows.
    """
    if not txt:
        return txt
    sub = (sub_name or "").strip().lower()
    if sub == "a":
        if txt.endswith(_EXTRA_A_FIN_TOOL):
            txt = txt[: -len(_EXTRA_A_FIN_TOOL)]
        last_asst = txt.rfind(_ASST_HDR)
        if last_asst > 0 and (len(txt) - last_asst) <= 2800:
            tail = txt[last_asst:]
            if '"name": "finish"' in tail and ('"arguments": {}' in tail or '"arguments":{}' in tail):
                after_tc = tail.rfind("</tool_call>")
                rem = tail[after_tc + len("</tool_call>") :] if after_tc >= 0 else ""
                rem_clean = rem.replace("<|eot_id|>", "").strip()
                if not rem_clean:
                    txt = txt[:last_asst]
        return txt

    if sub.startswith("c"):
        if "<tool_response>OBSERVATION:\n" in txt:
            txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
        if '"name": "bash", "arguments":' in txt:
            txt = txt.replace('"name": "bash", "arguments":', '"name": "execute_bash", "arguments":')
        if '"name":"bash","arguments":' in txt:
            txt = txt.replace('"name":"bash","arguments":', '"name":"execute_bash","arguments":')
        last_asst = txt.rfind(_ASST_HDR)
        if last_asst > 0 and (len(txt) - last_asst) <= 2800:
            tail = txt[last_asst:]
            if '"name": "submit"' in tail and ('"arguments": {}' in tail or '"arguments":{}' in tail):
                after_tc = tail.rfind("</tool_call>")
                rem = tail[after_tc + len("</tool_call>") :] if after_tc >= 0 else ""
                rem_clean = rem.replace("<|eot_id|>", "").strip()
                if not rem_clean:
                    txt = txt[:last_asst]
        return txt

    return txt


def _demote_empty_args_cats_(arr: np.ndarray, cats: np.ndarray, ctok) -> int:
    """Demotes any `<= 2`-token empty-dict `\"{}\"` `<tool_args>` span (`cat 6/7`) to `cat 5` (`tc_shell`)."""
    is_arg = (cats == 6) | (cats == 7)
    if not np.any(is_arg):
        return 0
    padded = np.empty(len(is_arg) + 2, dtype=np.bool_)
    padded[0] = False
    padded[-1] = False
    padded[1:-1] = is_arg
    diff = np.flatnonzero(padded[1:] != padded[:-1])
    demoted = 0
    for k in range(0, len(diff), 2):
        r0, r1 = int(diff[k]), int(diff[k + 1])
        if (r1 - r0) <= 2:
            s = ctok.decode(arr[r0:r1].tolist()).strip()
            if s == "{}":
                cats[r0:r1] = 5
                demoted += 1
    return demoted


def parse_extra_subsets(spec: str):
    """Parses `'b4,b1,a,b3'` or `'b4:2,b1:2,a:1'` into a list of `(subset_name, weight_int)`."""
    out = []
    for tok in (spec or "").split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            name, w = tok.split(":", 1)
            out.append((name.strip(), max(1, int(w.strip()))))
        else:
            out.append((tok, 1))
    return out


def extra_frac_at(t_frac: float, frac_start: float, frac_end: float, anneal_start: float, anneal_end: float) -> float:
    """Two-phase WSD curriculum fraction: high `extra` in stable phase -> anneal to core in cooldown."""
    t = float(t_frac)
    if t <= float(anneal_start):
        return float(frac_start)
    if t >= float(anneal_end):
        return float(frac_end)
    alpha = (t - float(anneal_start)) / max(1e-6, float(anneal_end) - float(anneal_start))
    return float(frac_start) + alpha * (float(frac_end) - float(frac_start))


def deterministic_step_use_extra(step: int, seed: int, p_extra: float) -> bool:
    """Rank-identical deterministic Bernoulli draw for step-level core/extra mixing."""
    if p_extra <= 0.0:
        return False
    if p_extra >= 1.0:
        return True
    h = ((int(step) * 2654435761) ^ (int(seed) * 40503) ^ 0x9E3779B9) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return (float(h) / 4294967296.0) < float(p_extra)


class _SubsetLineIter:
    """Lazy looping `pyarrow.input_stream` JSONL byte-line reader for one `extra/<sub >/sessions.jsonl.gz`."""

    def __init__(self, path: str, rank: int, world: int, chunk_bytes: int = 1 << 20):
        self.path = path
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.chunk_bytes = int(chunk_bytes)
        self.line_idx = 0
        self.passes = 0
        self._fh = None
        self._buf = b""
        self._pending = []
        self._pidx = 0

    def _open(self):
        self.close()
        self._fh = pa.input_stream(self.path)
        self._buf = b""
        self._pending = []
        self._pidx = 0

    def close(self):
        if self._fh is not None:
            try:
                self._fh.close()
            except Exception:
                pass
            self._fh = None

    def next_rank_line(self) -> bytes:
        """Returns the next raw JSONL line assigned to `self.rank`, looping cleanly at EOF."""
        while True:
            if self._fh is None:
                self._open()
            while self._pidx < len(self._pending):
                raw = self._pending[self._pidx]
                self._pidx += 1
                if not raw:
                    continue
                idx = self.line_idx
                self.line_idx += 1
                if (idx % self.world) == self.rank:
                    return raw
            chunk = self._fh.read(self.chunk_bytes)
            if not chunk:
                tail = self._buf
                self._buf = b""
                self.passes += 1
                self._open()
                if tail:
                    idx = self.line_idx
                    self.line_idx += 1
                    if (idx % self.world) == self.rank:
                        return tail
                continue
            self._buf += chunk
            lines = self._buf.split(b"\n")
            self._buf = lines.pop()
            self._pending = lines
            self._pidx = 0


class ExtraStreamLoader:
    """Event-synchronized pre-pinned ring-buffer streaming loader for `/data/train/extra/*`."""

    RING_DEPTH = 8

    def __init__(
        self,
        extra_root: str,
        subset_spec: str,
        ctok,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        res_mode: str = "res1_only",
        res0_keep_prob: float = 0.16,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        exclude_repos=None,
        max_docs_per_repo: int = 4,
        autostart: bool = True,
    ):
        self.extra_root = extra_root
        self.subset_weights = parse_extra_subsets(subset_spec)
        self.subset_paths = []
        for sub, w in self.subset_weights:
            p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
            if os.path.isfile(p):
                self.subset_paths.append((sub, p, w))
        if not self.subset_paths:
            raise FileNotFoundError(f"No valid extra subsets found under {extra_root} for spec={subset_spec!r}")

        self.ctok = ctok
        self.tagger = DU.ToolArgsTokenTagger(ctok)
        self.T, self.B = int(T), int(B)
        self.rank, self.world = int(rank), max(1, int(world))
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.res_mode = str(res_mode)
        self.res0_keep_prob = float(res0_keep_prob)
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.exclude_repos = {canon_repo_key(r) for r in (exclude_repos or ()) if canon_repo_key(r)}
        self.max_docs_per_repo = int(max_docs_per_repo)

        self.docs_scanned = 0
        self.docs_kept = 0
        self.docs_excluded_holdout = 0
        self.empty_args_demoted = 0
        self.toks_produced = 0
        self.batches_served = 0

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "evt": torch.cuda.Event() if self._pin else None,
            })

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        self._long_doc_toggle = 0
        if autostart:
            self.start()

    def summary(self) -> str:
        s = ",".join(f"{sub}x{w}" for sub, _, w in self.subset_paths)
        return f"ExtraStreamLoader(subsets=[{s}], res_mode={self.res_mode}, T={self.T}, bl={self.bl})"

    def start(self):
        if not self._started:
            self._started = True
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=5.0)
            self._thr = None
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

    def _keep_raw_header(self, raw: bytes, doc_counter: int) -> bool:
        """Fast byte-level prefilter before full JSON decode and BPE encoding."""
        if self.res_mode == "all":
            return True
        hdr = raw[:512]
        is_res1 = (b'"resolved": 1' in hdr) or (b'"resolved":1' in hdr) or (b'"resolved": true' in hdr)
        if is_res1:
            return True
        if self.res_mode == "res1_only":
            # Only parse if resolved isn't visibly 0 / false / null in the prefix
            if (b'"resolved": 0' in hdr) or (b'"resolved":0' in hdr) or (b'"resolved": -1' in hdr) or (b'"resolved": null' in hdr):
                return False
            return True
        # curated: keep 100% res1, deterministic res0_keep_prob of non-res1
        h = ((doc_counter * 2654435761) ^ (self.data_seed * 131) ^ (self.rank * 997)) & 0xFFFFFFFF
        return (float(h) / 4294967296.0) < self.res0_keep_prob

    def _emit_doc_windows(self, arr: np.ndarray, cats: np.ndarray, win_buf: list, open_bins: list, max_open_bins: int = 8):
        """Best-fit `max_open_bins` packing for `<=T` docs (<3% pad) + exact `T`-token tiling for `>T` docs."""
        T = self.T
        n = len(arr)
        if n <= 1:
            return
        if n == T:
            win_buf.append((arr.astype(np.int64, copy=False), cats, np.ones(T, dtype=bool)))
            return
        if n < T:
            best_i = -1
            best_pos = -1
            for i, b in enumerate(open_bins):
                if b[3] + n <= T and b[3] > best_pos:
                    best_i = i
                    best_pos = b[3]
            if best_i >= 0:
                b = open_bins[best_i]
                pos = b[3]
                b[0][pos:pos + n] = arr
                b[1][pos:pos + n] = cats
                b[2][pos:pos + n] = True
                b[3] = pos + n
                if b[3] == T:
                    win_buf.append((b[0], b[1], b[2]))
                    open_bins.pop(best_i)
                return
            if len(open_bins) >= max_open_bins:
                full_i = max(range(len(open_bins)), key=lambda i: open_bins[i][3])
                b = open_bins.pop(full_i)
                DU._pad_tail_2048(b[0], b[3], T, self.eos_id)
                win_buf.append((b[0], b[1], b[2]))
            ids_1d = np.full(T, self.bos_id, dtype=np.int64)
            cats_1d = np.zeros(T, dtype=np.uint8)
            elig_1d = np.zeros(T, dtype=bool)
            ids_1d[:n] = arr
            cats_1d[:n] = cats
            elig_1d[:n] = True
            open_bins.append([ids_1d, cats_1d, elig_1d, n])
            return

        # Long document (`n > T`): disjoint warm-prefix tiling (`warm_p = T // 4` causal context, `0` loss overlap).
        warm_p = max(16, T // 4)
        ids0 = arr[:T].astype(np.int64, copy=True)
        cats0 = cats[:T].copy()
        win_buf.append((ids0, cats0, np.ones(T, dtype=bool)))
        cur = T
        step_new = max(1, T - warm_p)
        while cur < n:
            rem = n - cur
            if rem >= step_new:
                lo = cur - warm_p
                hi = lo + T
                sf = warm_p
                ids_1d = arr[lo:hi].astype(np.int64, copy=True)
                cats_1d = np.zeros(T, dtype=np.uint8)
                elig_1d = np.zeros(T, dtype=bool)
                elig_1d[sf:T] = True
                c_seg = cats[cur:hi].copy()
                if self.orphan_damp and self.orphan_prefix > sf:
                    d_end = min(len(c_seg), self.orphan_prefix - sf)
                    if d_end > 0:
                        pre = c_seg[:d_end]
                        pre[pre == 7] = 9
                cats_1d[sf:T] = c_seg
                win_buf.append((ids_1d, cats_1d, elig_1d))
                cur = hi
            else:
                # Final remainder `< T - warm_p`: always keep if `>= T // 2` new tokens, else 50% toggle to avoid low-density waste
                take_tail = rem >= (T // 2)
                if not take_tail:
                    take_tail = (self._long_doc_toggle & 1) == 1
                    self._long_doc_toggle += 1
                if take_tail:
                    a_lo = n - T
                    sf = cur - a_lo
                    ids_1d = arr[a_lo:n].astype(np.int64, copy=True)
                    cats_1d = np.zeros(T, dtype=np.uint8)
                    elig_1d = np.zeros(T, dtype=bool)
                    elig_1d[sf:T] = True
                    c_seg = cats[cur:n].copy()
                    if self.orphan_damp and sf > 0 and self.orphan_prefix > sf:
                        d_end = min(len(c_seg), self.orphan_prefix - sf)
                        if d_end > 0:
                            pre = c_seg[:d_end]
                            pre[pre == 7] = 9
                    cats_1d[sf:T] = c_seg
                    win_buf.append((ids_1d, cats_1d, elig_1d))
                break

    def _run(self):
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)

        # Build weighted round-robin reader schedule across subsets
        readers = [_SubsetLineIter(p, self.rank, self.world) for _, p, _ in self.subset_paths]
        repo_hits = [{} for _ in readers]
        last_passes = [0 for _ in readers]
        sched = []
        for idx, (_, _, w) in enumerate(self.subset_paths):
            sched.extend([idx] * w)
        sched_pos = (self.rank + self.data_seed) % len(sched)

        win_buf = []
        open_bins = []

        try:
            while not self._stop_evt.is_set():
                # Fill `win_buf` until we have at least `self.bl` full windows
                while len(win_buf) < self.bl and not self._stop_evt.is_set():
                    s_idx = sched[sched_pos]
                    rdr = readers[s_idx]
                    sched_pos = (sched_pos + 1) % len(sched)
                    raw = rdr.next_rank_line()
                    if rdr.passes != last_passes[s_idx]:
                        last_passes[s_idx] = rdr.passes
                        repo_hits[s_idx].clear()
                    self.docs_scanned += 1
                    if not self._keep_raw_header(raw, self.docs_scanned):
                        continue
                    try:
                        d = json.loads(raw)
                    except Exception:
                        continue
                    if self.res_mode == "res1_only" and d.get("resolved") != 1:
                        continue
                    rk = canon_repo_key(d.get("repo_key") or d.get("repo") or "")
                    if rk:
                        if self.exclude_repos and rk in self.exclude_repos:
                            self.docs_excluded_holdout += 1
                            continue
                        if self.max_docs_per_repo > 0:
                            cnt = repo_hits[s_idx].get(rk, 0)
                            if cnt >= self.max_docs_per_repo:
                                continue
                            repo_hits[s_idx][rk] = cnt + 1
                    sub_name = self.subset_paths[s_idx][0]
                    txt = normalize_extra_text(d.get("text"), sub_name)
                    if not txt:
                        continue
                    ids = self.ctok.encode(txt)
                    if not ids:
                        continue
                    if ids[0] != self.bos_id:
                        ids = [self.bos_id] + ids
                    if ids[-1] != self.eos_id:
                        ids.append(self.eos_id)
                    arr = np.asarray(ids, dtype=np.uint16)
                    cats = self.tagger.tag_session_slice(arr, 0, len(arr))
                    self.empty_args_demoted += _demote_empty_args_cats_(arr, cats, self.ctok)
                    self.docs_kept += 1
                    self.toks_produced += len(arr)
                    self._emit_doc_windows(arr, cats, win_buf, open_bins)

                if self._stop_evt.is_set():
                    break

                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.2)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                for j in range(self.bl):
                    ids_1d, cats_1d, elig_1d = win_buf.pop(0)
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d

                tgt_flat, cat_tgt_flat, valid_flat = DU.build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat

                item = (slot_idx, cu_len, mx)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)
        finally:
            for rdr in readers:
                rdr.close()

    def next(self, device):
        if self._in_flight_slot is not None:
            prev_idx = self._in_flight_slot
            self._in_flight_slot = None
            prev_sl = self._slots[prev_idx]
            if device.type == "cuda" and prev_sl["evt"] is not None:
                prev_sl["evt"].synchronize()
            self.free_q.put(prev_idx)

        item = self.q.get()
        if isinstance(item, BaseException):
            raise item
        slot_idx, cu_len, mx = item
        sl = self._slots[slot_idx]
        self.batches_served += 1
        if device.type == "cuda":
            ids = sl["ids"].to(device, non_blocking=True)
            cu = sl["cu"][:cu_len].to(device, non_blocking=True)
            pos = sl["pos"].to(device, non_blocking=True)
            dk = sl["dk"].to(device, non_blocking=True)
            tgt = sl["tgt"].to(device, non_blocking=True)
            cat = sl["cat"].to(device, non_blocking=True)
            val = sl["val"].to(device, non_blocking=True)
            sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return ids, cu, mx, pos, dk, tgt, cat, val
        self.free_q.put(slot_idx)
        return (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
