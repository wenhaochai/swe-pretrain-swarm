"""Zero-stall per-rank streaming loader for `/data/train/extra/*` (`sessions.jsonl.gz`).

Reads gzipped JSONL subsets directly via `pyarrow.input_stream` (`4 MiB` C++ buffer),
assigns weighted subset files across DDP ranks (`1-2` `.gz` files/rank, zero IPC),
sweeps `0 -> EOF` uniformly across all languages via pass-rotated `crc32` thinning,
boosts `Tier-R0/R1` deficit repos (`2x`) with `sqrt(cap / k)` megarepo throttling,
pre-tags categories with `ToolArgsTokenTagger` (including `orphan_damp` + `{}` demotion),
packs into full `T`-token windows, and fills an event-synchronized pre-pinned CPU
ring buffer (`RING_DEPTH = 8`) completely overlapped with 8xH100 training (`0.0s` stall).
"""
import collections
import hashlib
import json
import math
import os
import queue
import re
import threading
import time
import zlib

import numpy as np
import pyarrow as pa
import torch

import data_utils as DU
import model as M

_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")
_TOOL_NAME_RE = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_REPO_HDR_RE = re.compile(rb'"repo(?:_key)?"\s*:\s*"([^"]+)"')
_BOS_TAG = "<|begin_of_text|>"
_ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>"
_EXTRA_FIN_TOOL = "<|start_header_id|>tool<|end_header_id|>\n<tool_response>The task is complete.</tool_response><|eot_id|>"
_EMPTY_TERM_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"(?:submit|finish)"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>'
)


def canon_repo_key(s: str) -> str:
    """Canonicalizes repo identifiers across `/data/train` and `/data/train/extra/*` (`owner/repo`, `owner__repo__1.2`, `owner_repo`)."""
    if not s:
        return ""
    out = _VER_SUFFIX_RE.sub("", str(s).strip().lower())
    out = out.replace("/", "_").replace("__", "_")
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def normalize_extra_text(txt: str, sub_name: str = "", rk_canon: str = "", train_sys_prefix: str = "") -> str:
    """Zero-hardcoded-subset-name structural schema alignment to primary `--data` conventions (§1.2 compliant):
    1. Swaps off-target system turns (`<|start_header_id|>system...<|eot_id|>`) to `train_sys_prefix` so `CopyTikTok`
       collapses every system prompt to 1 macro token and zero off-policy system tokens enter context/loss.
    2. Maps `\"name\": \"bash\"` -> `\"execute_bash\"` and strips `<tool_response>OBSERVATION:\\n` prefix.
    3. Normalizes `/testbed` and `/workspace/<short_repo>` paths to `/workspace/<org>__<repo>__1.0`.
    4. Strips terminal empty-dict `finish{}` / `submit{}` turns so `<tool_args>` never trains `p('}' | '{') -> 1`.
    """
    if not txt:
        return txt
    _ = sub_name  # retained for call-site compatibility; zero subset-name branching

    if train_sys_prefix:
        has_bos = txt.startswith(_BOS_TAG)
        st = len(_BOS_TAG) if has_bos else 0
        if txt.startswith(M.SYSTEM_HEADER, st):
            eot0 = txt.find("<|eot_id|>", st, st + 24576)
            if eot0 > st:
                cur_sys = txt[st : eot0 + 10]
                if cur_sys != train_sys_prefix:
                    txt = (_BOS_TAG if has_bos else "") + train_sys_prefix + txt[eot0 + 10 :]

    if "<tool_response>OBSERVATION:\n" in txt:
        txt = txt.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if '"name": "bash", "arguments":' in txt:
        txt = txt.replace('"name": "bash", "arguments":', '"name": "execute_bash", "arguments":')
    if '"name":"bash","arguments":' in txt:
        txt = txt.replace('"name":"bash","arguments":', '"name":"execute_bash","arguments":')

    if rk_canon:
        ws_slug = rk_canon.replace("_", "__", 1) if "_" in rk_canon else rk_canon
        if "/testbed" in txt:
            txt = txt.replace("/testbed", f"/workspace/{ws_slug}__1.0")
        elif "_" in rk_canon and "/workspace/" in txt:
            repo_short = rk_canon.split("_", 1)[1]
            if repo_short and f"/workspace/{repo_short}" in txt and f"/workspace/{ws_slug}" not in txt:
                txt = re.sub(
                    rf"/workspace/{re.escape(repo_short)}(?![A-Za-z0-9_\-])",
                    f"/workspace/{ws_slug}__1.0",
                    txt,
                )

    if txt.endswith(_EXTRA_FIN_TOOL):
        txt = txt[: -len(_EXTRA_FIN_TOOL)]
    sys_end = txt.find("<|eot_id|>", 0, 24576)
    search_lo = (sys_end + 10) if sys_end > 0 else 0
    if ('"submit"' in txt or '"finish"' in txt) and "{}" in txt:
        m_term = _EMPTY_TERM_TC_RE.search(txt, search_lo)
        if m_term is not None:
            first_asst = txt.rfind(_ASST_HDR, search_lo, m_term.start())
            if first_asst >= search_lo:
                txt = txt[:first_asst]
    return txt


def _sample_subset_gz(gz_path: str, max_keep: int = 40, max_scan: int = 200):
    docs = []
    scanned = 0
    r1_cnt = 0
    fh = None
    try:
        fh = pa.input_stream(gz_path, compression="gzip")
        buf = b""
        while len(docs) < max_keep and scanned < max_scan:
            ch = fh.read(1 << 19)
            if not ch:
                break
            buf += ch
            lines = buf.split(b"\n")
            buf = lines.pop()
            for raw in lines:
                if not raw:
                    continue
                scanned += 1
                hdr = raw[:512]
                is_r1 = (b'"resolved": 1' in hdr) or (b'"resolved":1' in hdr) or (b'"resolved": true' in hdr)
                if is_r1:
                    r1_cnt += 1
                if (not is_r1) and scanned < (max_scan // 2):
                    continue
                try:
                    obj = json.loads(raw)
                except Exception:
                    continue
                if obj.get("resolved") == 1 or scanned >= (max_scan // 2):
                    t = obj.get("text") or ""
                    if t:
                        docs.append(t)
                        if len(docs) >= max_keep:
                            break
    except Exception:
        pass
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
    return docs, scanned, r1_cnt


def resolve_extra_subsets_spec(extra_root: str, spec: str, src_toks, src_offs: np.ndarray, src_dec) -> tuple:
    """§1.2-compliant runtime target profiling + dynamic `extra/*` tier discovery (`spec == 'auto'`).
    Returns `(resolved_spec_str, train_sys_prefix, summary_str)` with zero hardcoded subset names.
    """
    sys_cnt = collections.Counter()
    tool_cnt = collections.Counter()
    think_hits = 0
    n_probe = min(64, len(src_offs))
    for i in range(n_probe):
        slo, shi = int(src_offs[i, 0]), int(src_offs[i, 1])
        if shi <= slo:
            continue
        txt, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 8192))
        s = txt[len(_BOS_TAG) :] if txt.startswith(_BOS_TAG) else txt
        if s.startswith(M.SYSTEM_HEADER):
            e = s.find("<|eot_id|>", 0, 24576)
            if e > 0:
                sys_cnt[s[: e + 10]] += 1
        if "<think>" in txt:
            think_hits += 1
        for nm in _TOOL_NAME_RE.findall(txt):
            tool_cnt[nm] += 1

    train_sys_prefix = sys_cnt.most_common(1)[0][0] if (sys_cnt and sys_cnt.most_common(1)[0][1] >= 2) else ""
    target_think_rate = (float(think_hits) / float(max(1, n_probe))) if n_probe > 0 else 0.0
    target_tools = {k for k, v in tool_cnt.items() if v >= 2} or set(tool_cnt.keys())

    clean_spec = (spec or "").strip()
    if not clean_spec or clean_spec.lower() != "auto":
        return clean_spec, train_sys_prefix, f"explicit({clean_spec})"
    if not extra_root or not os.path.isdir(extra_root):
        return "", train_sys_prefix, "no_extra_root"

    req_think = target_think_rate >= 0.50
    req_tools = len(target_tools) > 0
    norm_allowed_tools = target_tools | {"submit"}

    t0_subs, t1a_subs, t1b_subs, fallback_subs = [], [], [], []
    for sub in sorted(os.listdir(extra_root)):
        gz_p = os.path.join(extra_root, sub, "sessions.jsonl.gz")
        if not os.path.isfile(gz_p):
            continue
        docs, _, r1_cnt = _sample_subset_gz(gz_p, max_keep=40, max_scan=200)
        if not docs:
            continue
        fallback_subs.append(sub)
        if r1_cnt <= 0:
            continue
        sys_m = 0
        th_m = 0
        sys_len_sum = 0
        raw_tc_tot, raw_tc_hit, norm_tc_hit = 0, 0, 0
        for txt in docs:
            s = txt[len(_BOS_TAG) :] if txt.startswith(_BOS_TAG) else txt
            if train_sys_prefix and s.startswith(train_sys_prefix):
                sys_m += 1
            eot0 = s.find("<|eot_id|>", 0, 24576)
            if eot0 > 0:
                sys_len_sum += eot0
            if "<think>" in txt:
                th_m += 1
            for nm in _TOOL_NAME_RE.findall(txt):
                raw_tc_tot += 1
                if nm in target_tools:
                    raw_tc_hit += 1
                nm_norm = "execute_bash" if nm == "bash" else nm
                if nm_norm in norm_allowed_tools:
                    norm_tc_hit += 1
        n_d = float(len(docs))
        sys_r = sys_m / n_d
        th_r = th_m / n_d
        avg_sys_len = sys_len_sum / n_d
        raw_tc_r = (raw_tc_hit / float(raw_tc_tot)) if raw_tc_tot > 0 else (0.0 if req_tools else 1.0)
        norm_tc_r = (norm_tc_hit / float(raw_tc_tot)) if raw_tc_tot > 0 else (0.0 if req_tools else 1.0)

        if req_think and th_r < 0.80:
            continue
        if sys_r >= 0.80 and ((not req_tools) or raw_tc_r >= 0.90):
            t0_subs.append(sub)
        elif sys_r < 0.80 and ((not req_tools) or raw_tc_r >= 0.90):
            t1a_subs.append(sub)
        elif sys_r < 0.80 and ((not req_tools) or norm_tc_r >= 0.90) and avg_sys_len >= 1500.0:
            t1b_subs.append(sub)

    weighted = [(s, 3) for s in t0_subs] + [(s, 3) for s in t1a_subs] + [(s, 1) for s in t1b_subs]
    if not weighted and fallback_subs:
        weighted = [(s, 1) for s in fallback_subs]
    resolved = ",".join(f"{s}:{w}" for s, w in weighted)
    info = f"auto(T0={t0_subs},T1a={t1a_subs},T1b={t1b_subs},sys_len={len(train_sys_prefix)})"
    return resolved, train_sys_prefix, info


def _demote_empty_args_cats_(arr: np.ndarray, cats: np.ndarray, ctok) -> int:
    """Demotes any `<= 2`-token empty-dict `"{}"` `<tool_args>` span (`cat 6/7`) to `cat 1` (`sys`, w=0.04)."""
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
                cats[r0:r1] = 1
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
    """Two-phase smooth cosine WSD curriculum fraction: high `extra` in stable phase -> smooth cosine to `0.0` in cooldown."""
    t = float(t_frac)
    if t <= float(anneal_start):
        return float(frac_start)
    if t >= float(anneal_end):
        return float(frac_end)
    alpha = (t - float(anneal_start)) / max(1e-6, float(anneal_end) - float(anneal_start))
    c = 0.5 * (1.0 + math.cos(math.pi * alpha))
    return float(frac_end) + c * (float(frac_start) - float(frac_end))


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
    """Lazy looping `pyarrow.input_stream` JSONL byte-line reader for one `extra/<sub>/sessions.jsonl.gz`."""

    def __init__(self, path: str, rank: int, world: int, chunk_bytes: int = 4 << 20):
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
        res1_train_repos=None,
        max_docs_per_repo: int = 6,
        target_eof_toks: int = 48_000_000,
        train_sys_prefix: str = "",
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
        self.res1_train_repos = {canon_repo_key(r) for r in (res1_train_repos or ()) if canon_repo_key(r)}
        self.max_docs_per_repo = int(max_docs_per_repo)
        self.target_eof_toks = max(1_000_000, int(target_eof_toks))
        self.train_sys_prefix = str(train_sys_prefix or "")

        # Weighted interleaved per-rank subset partitioning: each DDP rank opens only its assigned 1-2 `.gz` files
        # (eliminating duplicate 8x node-wide gunzip while preserving exact global mixture weights across ranks).
        max_w = max(w for _, _, w in self.subset_paths)
        base_slots = []
        for r_w in range(max_w):
            for s_idx, (_, _, w) in enumerate(self.subset_paths):
                if w > r_w:
                    base_slots.append(s_idx)
        fsize_by_idx = []
        for s_idx, (_, p, _) in enumerate(self.subset_paths):
            try:
                fsize_by_idx.append((os.path.getsize(p), s_idx))
            except OSError:
                fsize_by_idx.append((0, s_idx))
        largest_order = [s_idx for _, s_idx in sorted(fsize_by_idx, reverse=True)]
        pad_len = ((len(base_slots) + self.world - 1) // self.world) * self.world
        padded_slots = list(base_slots)
        k_pad = 0
        while len(padded_slots) < pad_len:
            padded_slots.append(largest_order[k_pad % len(largest_order)])
            k_pad += 1
        slots_by_rank = [
            [padded_slots[i] for i in range(r, pad_len, self.world)]
            for r in range(self.world)
        ]
        self._rank_sched_global = slots_by_rank[self.rank]
        self._rank_subsets = []  # list of (global_s_idx, sub_name, path, sub_rank, sub_world, p_eof)
        self._global_to_local = {}
        fsize_map = {s_idx: sz for sz, s_idx in fsize_by_idx}
        for s_idx in sorted(set(self._rank_sched_global)):
            sub_name, p, _ = self.subset_paths[s_idx]
            reader_ranks = [r for r in range(self.world) if s_idx in slots_by_rank[r]]
            sub_world = max(1, len(reader_ranks))
            sub_rank = reader_ranks.index(self.rank)
            fsize_gib = float(fsize_map.get(s_idx, 0)) / float(1 << 30)
            if fsize_gib >= 0.12:
                est_toks_per_rank = (fsize_gib * 520_000_000.0) / float(sub_world)
                p_eof = min(1.0, max(0.035, float(self.target_eof_toks) / max(1.0, est_toks_per_rank)))
            else:
                p_eof = 1.0
            loc_i = len(self._rank_subsets)
            self._global_to_local[s_idx] = loc_i
            self._rank_subsets.append((s_idx, sub_name, p, sub_rank, sub_world, p_eof))
        self._local_sched = [self._global_to_local[s_idx] for s_idx in self._rank_sched_global]

        self.docs_scanned = 0
        self.docs_kept = 0
        self.docs_deficit_kept = 0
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
        r_s = ",".join(f"{sub}({sr}/{sw},p={pe:.2f})" for _, sub, _, sr, sw, pe in self._rank_subsets)
        return (
            f"ExtraStreamLoader(subsets=[{s}], rank_files=[{r_s}], "
            f"res_mode={self.res_mode}, T={self.T}, bl={self.bl}, cap={self.max_docs_per_repo})"
        )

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

    def _emit_short_or_exact(self, arr: np.ndarray, cats: np.ndarray, win_buf: list, open_bins: list, max_open_bins: int = 8):
        """Best-fit `max_open_bins` packing for `<=T` docs (<3% pad) with 100% in-doc antecedent consistency."""
        T = self.T
        n = len(arr)
        if n <= 1:
            return
        if n == T:
            win_buf.append((arr.astype(np.int64, copy=False), cats, np.ones(T, dtype=bool)))
            return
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

    def _emit_long_doc_single_window(self, arr: np.ndarray, sel_seed: int, win_buf: list) -> int:
        """Selects 1 Judge-aligned (`T`-window, `T // 2`-stride) window for `len(arr) > T` and tags `sub_arr`
        directly on `[0, T)` so `cat == 7` (`copy`) and `cat == 8` (`copy_src`) have 100% in-window antecedents.
        """
        T = self.T
        n = len(arr)
        stride = max(1, T // 2)
        cont_cands = []
        for lo in range(stride, n - T + 1, stride):
            cont_cands.append((lo, stride))
        if (n - T) % stride != 0:
            a_lo = n - T
            prev_hi = ((n - T) // stride) * stride + T
            sf_tail = prev_hi - a_lo
            if (T - sf_tail) >= max(1, T // 4):
                cont_cands.append((a_lo, sf_tail))

        self._long_doc_toggle += 1
        h = (int(sel_seed) ^ (self._long_doc_toggle * 0x9E3779B9)) & 0xFFFFFFFF
        sh_id = self.tagger.sh_id
        prefer_cont = bool(cont_cands) and ((h & 1) == 1)

        if prefer_cont:
            k0 = (h >> 1) % len(cont_cands)
            ordered = [cont_cands[(k0 + j) % len(cont_cands)] for j in range(len(cont_cands))] + [(0, 0)]
        else:
            ordered = [(0, 0)] + cont_cands

        for w_lo, sf in ordered:
            sub_arr = arr[w_lo:w_lo + T]
            if w_lo > 0 and sh_id is not None and not np.any(sub_arr == sh_id):
                continue
            cats_sub = self.tagger.tag_session_slice(sub_arr, 0, T)
            if w_lo > 0 and not np.any((cats_sub[sf:] == 6) | (cats_sub[sf:] == 7)):
                continue
            self.empty_args_demoted += _demote_empty_args_cats_(sub_arr, cats_sub, self.ctok)
            elig_1d = np.ones(T, dtype=bool) if sf <= 0 else np.zeros(T, dtype=bool)
            if sf > 0:
                elig_1d[sf:T] = True
            win_buf.append((sub_arr.astype(np.int64, copy=True), cats_sub, elig_1d))
            return T
        return 0

    def _run(self):
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)

        # Per-rank subset readers: each DDP rank opens only its assigned 1-2 `.gz` files
        readers = [
            _SubsetLineIter(p, sub_rank, sub_world)
            for _, _, p, sub_rank, sub_world, _ in self._rank_subsets
        ]
        repo_hits = [{} for _ in readers]
        last_passes = [0 for _ in readers]
        sched = list(self._local_sched)
        sched_pos = (self.rank + self.data_seed) % len(sched)
        base_crc_seed = ((self.data_seed * 2654435761) ^ (self.rank * 40503)) & 0xFFFFFFFF

        win_buf = []
        open_bins = []

        try:
            while not self._stop_evt.is_set():
                # Fill `win_buf` until we have at least `self.bl` full windows
                while len(win_buf) < self.bl and not self._stop_evt.is_set():
                    loc_idx = sched[sched_pos]
                    rdr = readers[loc_idx]
                    sched_pos = (sched_pos + 1) % len(sched)
                    raw = rdr.next_rank_line()
                    if rdr.passes != last_passes[loc_idx]:
                        last_passes[loc_idx] = rdr.passes
                        repo_hits[loc_idx].clear()
                    self.docs_scanned += 1
                    if not self._keep_raw_header(raw, self.docs_scanned):
                        continue

                    _, sub_name, _, _, _, p_eof = self._rank_subsets[loc_idx]
                    p_txt = raw.find(b'"text"', 0, 1024)
                    hdr = raw[:p_txt] if 0 < p_txt < 1024 else raw[:600]
                    rk_hdr = ""
                    m_rk = _REPO_HDR_RE.search(hdr)
                    if m_rk is not None:
                        try:
                            rk_hdr = canon_repo_key(m_rk.group(1).decode("utf-8", errors="ignore"))
                        except Exception:
                            rk_hdr = ""
                        if rk_hdr and self.exclude_repos and (rk_hdr in self.exclude_repos):
                            self.docs_excluded_holdout += 1
                            continue

                    is_deficit = bool(self.res1_train_repos) and bool(rk_hdr) and (rk_hdr not in self.res1_train_repos)
                    eff_p = min(1.0, p_eof * (2.0 if is_deficit else 1.0))
                    if eff_p < 0.999999:
                        crc_seed = (base_crc_seed + rdr.passes * 0x9E3779B9 + rdr.line_idx * 0x85EBCA77) & 0xFFFFFFFF
                        if (zlib.crc32(hdr, crc_seed) & 0xFFFFFFFF) > int(eff_p * 4294967295.0):
                            continue

                    try:
                        d = json.loads(raw)
                    except Exception:
                        continue
                    if self.res_mode == "res1_only" and d.get("resolved") != 1:
                        continue
                    rk = rk_hdr or canon_repo_key(d.get("repo_key") or d.get("repo") or "")
                    if rk:
                        if self.exclude_repos and rk in self.exclude_repos:
                            self.docs_excluded_holdout += 1
                            continue
                        if self.max_docs_per_repo > 0:
                            cnt = repo_hits[loc_idx].get(rk, 0) + 1
                            repo_hits[loc_idx][rk] = cnt
                            if cnt > self.max_docs_per_repo:
                                keep_cap = math.sqrt(float(self.max_docs_per_repo) / float(cnt))
                                h_cap = zlib.crc32(hdr, (base_crc_seed ^ (cnt * 2246822519)) & 0xFFFFFFFF) & 0xFFFFFFFF
                                if h_cap > int(keep_cap * 4294967295.0):
                                    continue
                    txt = normalize_extra_text(
                        d.get("text"), sub_name, rk_canon=rk, train_sys_prefix=self.train_sys_prefix
                    )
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
                    if len(arr) <= T:
                        cats = self.tagger.tag_session_slice(arr, 0, len(arr))
                        self.empty_args_demoted += _demote_empty_args_cats_(arr, cats, self.ctok)
                        self.docs_kept += 1
                        if is_deficit:
                            self.docs_deficit_kept += 1
                        self.toks_produced += len(arr)
                        self._emit_short_or_exact(arr, cats, win_buf, open_bins)
                    else:
                        sel_seed = (base_crc_seed + rdr.passes * 0x85EBCA77 + rdr.line_idx * 0xC2B2AE3D) & 0xFFFFFFFF
                        emitted_t = self._emit_long_doc_single_window(arr, sel_seed, win_buf)
                        if emitted_t > 0:
                            self.docs_kept += 1
                            if is_deficit:
                                self.docs_deficit_kept += 1
                            self.toks_produced += emitted_t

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
