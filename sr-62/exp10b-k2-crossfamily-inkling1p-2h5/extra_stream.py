"""Zero-stall per-rank runtime-discovered `/data/train/extra/` streaming curriculum (`README.md §1.2` compliant).

Discovers compatible auxiliary trajectories purely from runtime statistics of `--data` (`/data/train`):
  - `build_target_profile(...)`: extracts live `<think>` rate, system-turn hashes, tool-name distribution,
    trailing empty-argument `<tool_call>` rate, 4096-bin deterministic `crc32` 4-gram profile, and repo sets
    from `/data/train` (zero hardcoded subset names, tool names, observation prefixes, or workspace paths).
  - `discover_extra_tiers(...)`: probes `<extra_dir>/*/sessions.jsonl.gz` in parallel (`pyarrow` / `gzip`),
    filters out incompatible harnesses (e.g., low `<think>` rate relative to `/data/train`), and partitions
    compatible subsets by live target similarity into Tier A (near-target twins) and Tier B (broad `<think>`).
  - `_TierProducer`: streams ALL subsets in a tier **simultaneously round-robin** (`pyarrow.input_stream` C++
    gzip reader with `gzip.open` fallback), applying deterministic 4-stratum disjoint `zlib.crc32` byte-header
    stride thinning on large archives so every rank reaches 100% EOF (including physically sorted multilingual
    tails) within minutes while covering exact disjoint complements across passes 0..3, plus online per-repo
    `sqrt-PPS` megarepo throttling (`0` bytes `/dev/shm` disk usage, `0` cross-rank collectives, strictly `--data` only).

3-Phase WSD Curriculum driven by clock fraction `t_frac in [0, 1]`:
  - Plateau `[0.00, mid_start)`: `(p_a, p_b)`
  - Midtrain `[mid_start, cool_start)`: linear anneal `p_b -> 0.0`, `p_a -> cool_p_a`
  - WSD Cooldown `[cool_start, 1.00]`: `100% /data/train` when `cool_p_a == 0.0`.
"""
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
import math
import os
import queue
import re
import threading
import zlib

import numpy as np

import bpe_buffer as BB

try:
    import pyarrow as _pa
except Exception:
    _pa = None


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
_EOT_STR = "<|eot_id|>"
_RE_TOOL_NAME = re.compile(r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]+)"')
_RE_EMPTY_ARGS_TAIL = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]+"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>\s*(?:<\|eot_id\|>)?\s*$'
)
_NGRAM_BINS = 4096


def canonical_sys_section_from_tok(ctok) -> str:
    """Extract canonical `/data/train` system turn (`<|start_header_id|>system...<|eot_id|>`) from `CopyTikTok`."""
    sbs = getattr(ctok, "system_bodies", None)
    if sbs:
        first_body = next(iter(sbs.keys()))
        if first_body:
            return _SYS_HDR + first_body + _EOT_STR
    return ""


def _extract_sys_hash(text: str) -> str:
    body = text[len(_BOS_STR):] if text.startswith(_BOS_STR) else text
    if not body.startswith(_SYS_HDR):
        return ""
    eot0 = body.find(_EOT_STR, len(_SYS_HDR), 32780)
    if eot0 <= len(_SYS_HDR):
        return ""
    return hashlib.sha1(body[len(_SYS_HDR):eot0].encode("utf-8", "ignore")).hexdigest()[:16]


def _accum_char4_hist(texts, bins: int = _NGRAM_BINS) -> np.ndarray:
    """Fast deterministic byte-4gram histogram over assistant/tool regions for JS similarity."""
    hist = np.full(bins, 1e-3, dtype=np.float64)
    mask = bins - 1
    for t in texts:
        if not t:
            continue
        # Sample body slice after system prompt up to 6 KB to capture harness + tool syntax
        start = min(len(t), 1024)
        b = t[start : start + 6144].encode("utf-8", "ignore")
        n = len(b)
        if n < 8:
            continue
        arr = np.frombuffer(b, dtype=np.uint8).astype(np.uint32)
        h = (
            arr[:-3] * 2654435761
            ^ (arr[1:-2] * 2246822519)
            ^ (arr[2:-1] * 3266489917)
            ^ (arr[3:] * 668265263)
        ) & mask
        hist += np.bincount(h, minlength=bins)
    hist /= max(1e-12, float(hist.sum()))
    return hist


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(p * np.log(np.maximum(p, 1e-15) / np.maximum(m, 1e-15))))
    kl_qm = float(np.sum(q * np.log(np.maximum(q, 1e-15) / np.maximum(m, 1e-15))))
    return max(0.0, 0.5 * (kl_pm + kl_qm) / math.log(2.0))


def parse_resolved(raw_val) -> int:
    """Normalize JSON `resolved` field (`1`, `0`, `-1`, or `None`) to `int`."""
    if raw_val is None:
        return -1
    if isinstance(raw_val, bool):
        return 1 if raw_val else 0
    try:
        return int(raw_val)
    except (TypeError, ValueError):
        return -1


def norm_repo_key(raw: str) -> str:
    """Canonicalize repo identifiers (`org/repo`, `org__repo__1.0`, `org_repo`) -> `org_repo`."""
    if not isinstance(raw, str):
        return ""
    s = raw.strip().lower()
    if not s:
        return ""
    if s.startswith("/workspace/"):
        s = s[len("/workspace/"):]
    s = s.strip("/")
    parts = s.split("__")
    if len(parts) >= 3 and parts[-1] and all(ch.isdigit() or ch == "." for ch in parts[-1]):
        s = "__".join(parts[:-1])
    return s.replace("__", "_").replace("/", "_")


def extract_repo_key(rec: dict) -> str:
    """Extract canonicalized lowercase `org_repo` identifier from a JSONL record."""
    r = rec.get("repo_key") or rec.get("repo") or ""
    if isinstance(r, str) and r.strip():
        return norm_repo_key(r)
    inst = rec.get("instance_id") or ""
    if isinstance(inst, str) and "__" in inst:
        head = inst.rsplit("-", 1)[0]
        return norm_repo_key(head)
    return ""


def build_target_profile(
    sample_texts: list,
    all_train_repos=(),
    res1_train_repos=(),
    excl_repos=(),
) -> dict:
    """Compute live target distribution statistics strictly from `--data` (`/data/train`)."""
    n = max(1, len(sample_texts))
    think_cnt = 0
    empty_tail_cnt = 0
    sys_hashes = set()
    tool_counts = {}

    for t in sample_texts:
        if not isinstance(t, str) or not t:
            continue
        if "<think>" in t:
            think_cnt += 1
        sh = _extract_sys_hash(t)
        if sh:
            sys_hashes.add(sh)
        for m in _RE_TOOL_NAME.finditer(t[:32768]):
            nm = m.group(1)
            tool_counts[nm] = tool_counts.get(nm, 0) + 1
        tail = t[-480:] if len(t) > 480 else t
        if tail.endswith(_EOS_STR):
            tail = tail[:-len(_EOS_STR)]
        if _RE_EMPTY_ARGS_TAIL.search(tail):
            empty_tail_cnt += 1

    tot_tools = max(1, sum(tool_counts.values()))
    top_tools = sorted(
        [nm for nm, c in tool_counts.items() if (c / float(tot_tools)) >= 0.01 or len(tool_counts) <= 8],
        key=lambda k: -tool_counts[k],
    )[:12]
    excl_set = frozenset(k for k in (norm_repo_key(r) for r in (excl_repos or ())) if k)
    train_repo_set = frozenset(
        k for k in (norm_repo_key(r) for r in (all_train_repos or ())) if k and k not in excl_set
    )
    res1_repo_set = frozenset(
        k for k in (norm_repo_key(r) for r in (res1_train_repos or ())) if k and k not in excl_set
    )
    empty_args_rate = float(empty_tail_cnt) / float(n)
    think_rate = float(think_cnt) / float(n)
    char4_dist = _accum_char4_hist(sample_texts)

    return {
        "n_sampled": int(len(sample_texts)),
        "think_rate": round(think_rate, 4),
        "empty_args_rate": round(empty_args_rate, 4),
        "strip_empty_terminal_tc": bool(empty_args_rate < 0.02),
        "sys_hashes": sorted(sys_hashes),
        "top_tools": top_tools,
        "char4_dist": char4_dist.tolist(),
        "train_repos": sorted(train_repo_set),
        "res1_repos": sorted(res1_repo_set),
    }


def _open_fast_gz_reader(path: str):
    """Open gzip stream in-process via C++ `pyarrow.input_stream` + `BufferedReader` (no fork!)."""
    if _pa is not None:
        try:
            return io.BufferedReader(_pa.input_stream(path, compression="gzip"), buffer_size=1 << 20)
        except Exception:
            pass
    return gzip.open(path, "rb")


def _probe_one_candidate(path: str, profile: dict, sample_n: int = 32) -> dict:
    name = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
    file_mb = round(os.path.getsize(path) / 1e6, 2) if os.path.isfile(path) else 0.0
    texts = []
    repos = set()
    res1_cnt = 0
    res0_cnt = 0
    unk_cnt = 0
    fh = None
    try:
        fh = _open_fast_gz_reader(path)
        for raw in fh:
            if len(texts) >= sample_n:
                break
            try:
                rec = json.loads(raw)
            except Exception:
                continue
            t = rec.get("text")
            if not isinstance(t, str) or len(t) < 256:
                continue
            texts.append(t)
            rk = extract_repo_key(rec)
            if rk:
                repos.add(rk)
            rv = parse_resolved(rec.get("resolved"))
            if rv == 1:
                res1_cnt += 1
            elif rv == 0:
                res0_cnt += 1
            else:
                unk_cnt += 1
    except Exception as exc:
        return {"path": path, "name": name, "ok": False, "reason": f"read_err:{type(exc).__name__}", "file_mb": file_mb}
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass

    n = len(texts)
    if n == 0:
        return {"path": path, "name": name, "ok": False, "reason": "empty", "file_mb": file_mb}

    tgt_think = float(profile.get("think_rate", 1.0))
    tgt_sys = set(profile.get("sys_hashes", ()))
    tgt_tools = set(profile.get("top_tools", ()))
    tgt_repos = set(profile.get("train_repos", ()))
    tgt_c4 = np.asarray(profile.get("char4_dist", []), dtype=np.float64)

    think_rate = sum(1 for t in texts if "<think>" in t) / float(n)
    if tgt_think >= 0.50 and think_rate < 0.50 * tgt_think:
        return {
            "path": path,
            "name": name,
            "ok": False,
            "reason": "low_think",
            "think_rate": round(think_rate, 3),
            "file_mb": file_mb,
        }

    sys_match = (sum(1 for t in texts if _extract_sys_hash(t) in tgt_sys) / float(n)) if tgt_sys else 0.0
    tool_tot = 0
    tool_hit = 0
    for t in texts:
        for m in _RE_TOOL_NAME.finditer(t[:32768]):
            tool_tot += 1
            if m.group(1) in tgt_tools:
                tool_hit += 1
    tool_overlap = (tool_hit / float(tool_tot)) if (tgt_tools and tool_tot > 0) else (1.0 if not tgt_tools else 0.0)
    repo_ov = (len(repos & tgt_repos) / float(max(1, len(repos)))) if (repos and tgt_repos) else 0.0
    c4 = _accum_char4_hist(texts)
    js4 = _js_divergence(tgt_c4, c4) if len(tgt_c4) == len(c4) else 0.10

    if tgt_tools and tool_overlap < 0.60:
        return {
            "path": path,
            "name": name,
            "ok": False,
            "reason": "tool_mismatch",
            "tool_overlap": round(tool_overlap, 3),
            "js4": round(js4, 4),
            "file_mb": file_mb,
        }
    if js4 > 0.20 and sys_match < 0.25:
        return {
            "path": path,
            "name": name,
            "ok": False,
            "reason": "schema_divergent",
            "js4": round(js4, 4),
            "file_mb": file_mb,
        }

    # Composite target-distance score (lower = closer twin to `/data/train`)
    dist_score = js4 - 0.08 * sys_match - 0.06 * tool_overlap - 0.04 * repo_ov
    return {
        "path": path,
        "name": name,
        "ok": True,
        "file_mb": file_mb,
        "n_probed": n,
        "think_rate": round(think_rate, 3),
        "sys_match": round(sys_match, 3),
        "tool_overlap": round(tool_overlap, 3),
        "repo_ov": round(repo_ov, 3),
        "res1_rate": round(res1_cnt / float(n), 3),
        "unk_rate": round(unk_cnt / float(n), 3),
        "js4": round(js4, 4),
        "dist_score": round(dist_score, 4),
    }


def discover_extra_tiers(extra_dir: str, profile: dict, sample_n: int = 32, max_workers: int = 10):
    """Auto-discover compatible `<extra_dir>/*/sessions.jsonl.gz` files and partition into `(t0_paths, t1_paths, summary)`."""
    if not extra_dir or not os.path.isdir(extra_dir):
        return [], [], {"candidates": 0, "accepted": [], "rejected": []}

    cand_paths = []
    for entry in sorted(os.listdir(extra_dir)):
        sub = os.path.join(extra_dir, entry)
        if os.path.isdir(sub):
            gz_p = os.path.join(sub, "sessions.jsonl.gz")
            if os.path.isfile(gz_p):
                cand_paths.append(gz_p)
        elif entry.endswith(".jsonl.gz") and os.path.isfile(sub):
            cand_paths.append(sub)

    if not cand_paths:
        return [], [], {"candidates": 0, "accepted": [], "rejected": []}

    nw = max(1, min(int(max_workers), len(cand_paths)))
    with ThreadPoolExecutor(max_workers=nw) as pool:
        probes = list(pool.map(lambda p: _probe_one_candidate(p, profile, sample_n=sample_n), cand_paths))

    accepted = [pr for pr in probes if pr.get("ok")]
    rejected = [pr for pr in probes if not pr.get("ok")]
    accepted.sort(key=lambda r: (r["dist_score"], r["js4"], r["name"]))

    # Tier 0: exact system-header twins (`sys_match >= 0.50`); Tier 1: compatible tool-schema `<think>` siblings
    t0_recs = [r for r in accepted if r["sys_match"] >= 0.50]
    t1_recs = [r for r in accepted if r["sys_match"] < 0.50]
    if not t0_recs and len(t1_recs) >= 2:
        mid = max(1, len(t1_recs) // 2)
        t0_recs, t1_recs = t1_recs[:mid], t1_recs[mid:]
    t0_paths = [r["path"] for r in t0_recs]
    t1_paths = [r["path"] for r in t1_recs]

    summary = {
        "candidates": len(cand_paths),
        "t0": [os.path.basename(os.path.dirname(p)) or os.path.basename(p) for p in t0_paths],
        "t1": [os.path.basename(os.path.dirname(p)) or os.path.basename(p) for p in t1_paths],
        "accepted": [
            {
                "name": r["name"],
                "mb": r["file_mb"],
                "think": r["think_rate"],
                "sys": r["sys_match"],
                "tools": r["tool_overlap"],
                "repo_ov": r["repo_ov"],
                "js4": r["js4"],
                "dist": r["dist_score"],
            }
            for r in accepted
        ],
        "rejected": [{"name": r["name"], "reason": r.get("reason", ""), "mb": r.get("file_mb", 0.0)} for r in rejected],
    }
    return t0_paths, t1_paths, summary


def normalize_extra_body(
    body: str,
    canonical_sys_section: str,
    strip_empty_terminal_tc: bool = True,
) -> str:
    """`§1.2`-compliant generic structural alignment using only live `/data/train` profile statistics."""
    if canonical_sys_section and body.startswith(_SYS_HDR):
        eot0 = body.find(_EOT_STR, len(_SYS_HDR), 32780)
        if eot0 > 0 and body[: eot0 + len(_EOT_STR)] != canonical_sys_section:
            body = canonical_sys_section + body[eot0 + len(_EOT_STR) :]
    if strip_empty_terminal_tc:
        tail_start = max(0, len(body) - 480)
        m = _RE_EMPTY_ARGS_TAIL.search(body, tail_start)
        if m is not None and m.start() > 0:
            body = body[: m.start()].rstrip() + _EOT_STR
    return body


def encode_extra_text(
    text: str,
    ctok,
    enc_fn,
    canonical_sys_section: str = "",
    strip_empty_terminal_tc: bool = True,
) -> np.ndarray:
    """Encode raw JSONL `text` into CopyTikTok uint16 ids with `SystemBodyMacro` parity."""
    body = text
    if body.startswith(_BOS_STR):
        body = body[len(_BOS_STR) :]
    if body.endswith(_EOS_STR):
        body = body[: -len(_EOS_STR)]
    body = normalize_extra_body(
        body,
        canonical_sys_section=canonical_sys_section,
        strip_empty_terminal_tc=strip_empty_terminal_tc,
    )
    ids_body = enc_fn(body)
    n_b = len(ids_body)
    out = np.empty(n_b + 2, dtype=np.uint16)
    out[0] = ctok.bos_id
    if n_b > 0:
        out[1 : 1 + n_b] = ids_body
    out[1 + n_b] = ctok.eos_id
    return out


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    """Exact match to `train._pad_tail_2048`: break padding tail into <=2048 dummy docs."""
    while pos < T:
        end = min(T, pos + 2048)
        ids[end - 1] = eos_id
        pos = end


class _StreamSlot:
    """Per-file streaming cursor inside `_TierProducer` for simultaneous round-robin full-EOF coverage."""

    __slots__ = ("path", "thin_mod", "pass_idx", "line_idx", "fh")

    def __init__(self, path: str, thin_threshold_bytes: int):
        self.path = path
        sz = os.path.getsize(path) if os.path.isfile(path) else 0
        # Multi-GB files use 4-stratum disjoint crc32 byte-header thinning -> 4x faster full-EOF multilingual sweep
        self.thin_mod = 4 if sz >= thin_threshold_bytes else 1
        self.pass_idx = 0
        self.line_idx = 0
        self.fh = None

    def ensure_open(self):
        if self.fh is None:
            self.fh = _open_fast_gz_reader(self.path)
            self.line_idx = 0

    def advance_pass(self):
        self.close()
        self.pass_idx += 1
        self.line_idx = 0

    def close(self):
        if self.fh is not None:
            try:
                self.fh.close()
            except Exception:
                pass
            self.fh = None


class _TierProducer:
    """Background daemon streaming all subsets in a tier **simultaneously round-robin** for one rank."""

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
        require_think: bool = True,
        strip_empty_terminal_tc: bool = True,
        max_queue: int = 160,
        min_tokens: int = 64,
        thin_threshold_mb: float = 1500.0,
        repo_pps_cap: int = 8,
        excl_repos_ref=None,
        train_repos=frozenset(),
        res1_repos=frozenset(),
    ):
        self.name = name
        self.paths = [p for p in paths if os.path.isfile(p)]
        self.ctok = ctok
        self.enc_fn = BB.worker_encoder(ctok)
        self.canonical_sys_section = canonical_sys_section_from_tok(ctok)
        self.tagger = tagger
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.seed = int(seed)
        self.res0_prob = float(res0_prob)
        self.unk_prob = float(unk_prob)
        self.require_think = bool(require_think)
        self.strip_empty_terminal_tc = bool(strip_empty_terminal_tc)
        self.min_tokens = int(min_tokens)
        self.thin_threshold_bytes = int(max(32.0, float(thin_threshold_mb)) * (1024 * 1024))
        self.repo_pps_cap = max(1, int(repo_pps_cap))
        self._excl_repos_ref = excl_repos_ref if excl_repos_ref is not None else [frozenset()]
        self._train_repos = frozenset(train_repos or ())
        self._res1_repos = frozenset(res1_repos or ())
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.docs_filtered_think = 0
        self.docs_filtered_repo = 0
        self.docs_throttled_pps = 0
        self.loops = 0
        self.errors = 0

    @property
    def active(self) -> bool:
        return len(self.paths) > 0

    def start(self):
        if not self.paths or self._thr is not None:
            return
        self._thr = threading.Thread(target=self._run, name=f"extra-{self.name}-r{self.rank}", daemon=True)
        self._thr.start()

    def stop(self):
        self._stop_evt.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr is not None:
            self._thr.join(timeout=2.0)
            self._thr = None

    def _step_slot(self, slot: _StreamSlot, rng, eos_id: int, repo_counts: dict) -> bool:
        """Advance `slot` until one valid document is produced or EOF / scan budget is reached."""
        slot.ensure_open()
        fh = slot.fh
        if fh is None:
            return False
        thin_mod = slot.thin_mod
        thin_mask = thin_mod - 1
        target_stratum = (slot.pass_idx + self.rank + (self.seed & 7)) & thin_mask
        scanned_rank_lines = 0
        # Bound per-slot scan burst so round-robin stays strictly fair across all open files
        max_scan = 96 if thin_mod > 1 else 32

        while scanned_rank_lines < max_scan and not self._stop_evt.is_set():
            raw = fh.readline()
            if not raw:
                slot.advance_pass()
                self.loops += 1
                return False
            cur_idx = slot.line_idx
            slot.line_idx = cur_idx + 1
            if (cur_idx % self.world) != self.rank:
                continue
            scanned_rank_lines += 1

            # Fast 4-stratum disjoint byte-header stride thinning BEFORE json.loads on multi-GB files
            if thin_mod > 1:
                if (zlib.crc32(raw[:160]) & thin_mask) != target_stratum:
                    continue

            hdr_b = raw[:400]
            if self.res0_prob <= 0.0 and (b'"resolved": 0' in hdr_b or b'"resolved": false' in hdr_b):
                continue

            try:
                rec = json.loads(raw)
            except Exception:
                self.errors += 1
                continue

            text = rec.get("text")
            if not isinstance(text, str) or len(text) < 256:
                continue
            if self.require_think and ("<think>" not in text):
                self.docs_filtered_think += 1
                continue

            rk = extract_repo_key(rec)
            excl = self._excl_repos_ref[0]
            if excl and rk and rk in excl:
                self.docs_filtered_repo += 1
                continue

            res = parse_resolved(rec.get("resolved"))
            if res == 0:
                if self.res0_prob <= 0.0 or (self.res0_prob < 1.0 and rng.random() >= self.res0_prob):
                    continue
            elif res < 0:
                # Boost unknown-status sessions slightly when repo matches `/data/train` target repos
                eff_unk = min(1.0, self.unk_prob * 1.4) if (rk and rk in self._train_repos) else self.unk_prob
                if eff_unk <= 0.0 or (eff_unk < 1.0 and rng.random() >= eff_unk):
                    continue

            # Online per-repo sqrt-PPS throttling so megarepos cannot drown out multilingual / long-tail repos
            if rk:
                cnt = repo_counts.get(rk, 0) + 1
                repo_counts[rk] = cnt
                eff_cap = self.repo_pps_cap * (1.5 if rk in self._res1_repos else 1.0)
                if cnt > eff_cap:
                    p_keep = math.sqrt(eff_cap / float(cnt))
                    if rng.random() >= p_keep:
                        self.docs_throttled_pps += 1
                        continue

            try:
                ids_u16 = encode_extra_text(
                    text,
                    self.ctok,
                    self.enc_fn,
                    canonical_sys_section=self.canonical_sys_section,
                    strip_empty_terminal_tc=self.strip_empty_terminal_tc,
                )
            except Exception:
                self.errors += 1
                continue

            L = int(len(ids_u16))
            if L < self.min_tokens:
                continue
            L_no_eos = L - 1 if (L > 0 and int(ids_u16[L - 1]) == eos_id) else L
            cats_u8 = np.zeros(L, dtype=np.uint8)
            if L_no_eos > 0:
                cats_u8[:L_no_eos] = self.tagger.tag_session_slice(
                    ids_u16[:L_no_eos], 0, L_no_eos,
                    mask_empty_args=self.strip_empty_terminal_tc,
                )
            item = (ids_u16, cats_u8)
            while not self._stop_evt.is_set():
                try:
                    self.q.put(item, timeout=0.2)
                    break
                except queue.Full:
                    continue
            self.docs_produced += 1
            self.toks_produced += L
            return True
        return False

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 6205))
        n_paths = len(self.paths)
        start_p = self.rank % n_paths
        ordered_paths = [self.paths[(start_p + k) % n_paths] for k in range(n_paths)]
        slots = [_StreamSlot(p, self.thin_threshold_bytes) for p in ordered_paths]
        repo_counts = {}
        eos_id = int(self.ctok.eos_id)
        rr_idx = 0
        try:
            while not self._stop_evt.is_set():
                slot = slots[rr_idx]
                rr_idx = (rr_idx + 1) % n_paths
                try:
                    self._step_slot(slot, rng, eos_id, repo_counts)
                except Exception:
                    self.errors += 1
                    slot.advance_pass()
                if len(repo_counts) > 32768:
                    # Gentle periodic decay bounds dict memory while preserving megarepo ordering
                    for k in list(repo_counts.keys()):
                        v = repo_counts[k] >> 1
                        if v <= 0:
                            del repo_counts[k]
                        else:
                            repo_counts[k] = v
        except BaseException:
            self.errors += 1
        finally:
            for s in slots:
                s.close()


class _TierPacker:
    """Packs variable-length tokenized sessions from a `_TierProducer` into exact `(ids_1d, cats_1d, elig_1d)` bins."""

    def __init__(self, producer: _TierProducer, ctx_warmup: int, seed: int, pool_cap: int = 96):
        self.producer = producer
        self.ctx_warmup = int(ctx_warmup)
        self.rng = np.random.default_rng(seed)
        self.pool_cap = int(pool_cap)
        self._cur_T = -1
        self._full_segs = []   # (ids_u16, cats_u8, lo, hi, sf)
        self._short_segs = []

    def _reset_for_T(self, T: int):
        if T != self._cur_T:
            self._full_segs.clear()
            self._short_segs.clear()
            self._cur_T = int(T)

    def _enqueue_session(self, ids_u16: np.ndarray, cats_u8: np.ndarray, T: int):
        L = int(len(ids_u16))
        if L <= 1:
            return
        if L <= T:
            if L == T:
                self._full_segs.append((ids_u16, cats_u8, 0, L, 0))
            else:
                self._short_segs.append((ids_u16, cats_u8, 0, L, 0))
            return
        warm = min(max(0, self.ctx_warmup), T // 4)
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
        while (len(self._full_segs) + len(self._short_segs)) < self.pool_cap:
            try:
                ids_u16, cats_u8 = self.producer.q.get_nowait()
            except queue.Empty:
                break
            self._enqueue_session(ids_u16, cats_u8, T)

    def try_assemble_bin(self, T: int, bos_id: int, eos_id: int, orphan_damp: bool = True, orphan_prefix: int = 4096):
        """Non-blocking assembly of `(ids_1d, cats_1d, elig_1d)` matching `train.assemble_and_tag_bin_fast`."""
        self._refill(T)
        n_full = len(self._full_segs)
        n_short = len(self._short_segs)
        if n_full == 0 and n_short == 0:
            return None

        segs = []
        if n_full > 0 and (n_short == 0 or self.rng.random() < (n_full / float(n_full + max(1, n_short // 2)))):
            segs.append(self._full_segs.pop(int(self.rng.integers(0, n_full))))
        else:
            rem = T
            while rem > 0 and self._short_segs:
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

        ids = np.full(T, bos_id, dtype=np.int64)
        cats = np.zeros(T, dtype=np.uint8)
        elig_tgt = np.zeros(T, dtype=bool)
        pos = 0
        for doc_ids, doc_cats, lo, hi, sf in segs:
            L = min(hi - lo, T - pos)
            if L <= 1:
                continue
            ids[pos : pos + L] = doc_ids[lo : lo + L]
            if sf < L:
                elig_tgt[pos + sf : pos + L] = True
                if orphan_damp and sf > 0 and orphan_prefix > sf:
                    c_seg = np.array(doc_cats[lo + sf : lo + L], dtype=np.uint8, copy=True)
                    damp_end = min(len(c_seg), orphan_prefix - sf)
                    if damp_end > 0:
                        pre = c_seg[:damp_end]
                        pre[pre == 7] = 9
                    cats[pos + sf : pos + L] = c_seg
                else:
                    cats[pos + sf : pos + L] = doc_cats[lo + sf : lo + L]
            pos += L
            if pos >= T:
                break
        _pad_tail_2048(ids, pos, T, eos_id)
        return ids, cats, elig_tgt


class ExtraCurriculumManager:
    """Two-tier runtime-discovered `/data/train/extra/` curriculum controller (`§1.2`-compliant)."""

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = 256,
        a_subsets: str = "",
        b_subsets: str = "",
        a_paths: list = None,
        b_paths: list = None,
        target_profile: dict = None,
        p_a_plateau: float = 0.25,
        p_b_plateau: float = 0.35,
        start_frac: float = 0.0,
        mid_start: float = 0.62,
        cool_start: float = 0.78,
        cool_p_a: float = 0.0,
        b_res0_prob: float = 0.0,
        b_unk_prob: float = 0.5,
        excl_repo_keys=None,
    ):
        self.extra_dir = extra_dir
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.p_a_plateau = float(p_a_plateau)
        self.p_b_plateau = float(p_b_plateau)
        self.start_frac = max(0.0, float(start_frac))
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.t_frac = 0.0
        init_excl = frozenset(k for k in (norm_repo_key(r) for r in (excl_repo_keys or ())) if k)
        self._excl_repos_ref = [init_excl]

        def resolve_paths(csv_str: str):
            out = []
            if not extra_dir or not os.path.isdir(extra_dir) or not csv_str:
                return out
            for s in csv_str.split(","):
                s = s.strip()
                if not s:
                    continue
                p = os.path.join(extra_dir, s, "sessions.jsonl.gz")
                if os.path.isfile(p):
                    out.append(p)
            return out

        eff_a_paths = list(a_paths) if a_paths is not None else resolve_paths(a_subsets)
        eff_b_paths = list(b_paths) if b_paths is not None else resolve_paths(b_subsets)
        prof = target_profile or {}
        require_think = float(prof.get("think_rate", 1.0)) >= 0.50
        strip_empty_tc = bool(prof.get("strip_empty_terminal_tc", True))
        train_repos = frozenset(prof.get("train_repos", ()))
        res1_repos = frozenset(prof.get("res1_repos", ()))

        self.a_names = [os.path.basename(os.path.dirname(p)) or os.path.basename(p) for p in eff_a_paths]
        self.b_names = [os.path.basename(os.path.dirname(p)) or os.path.basename(p) for p in eff_b_paths]

        self.prod_a = _TierProducer(
            "a", eff_a_paths, ctok, tagger, rank, world, seed + 101,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob,
            require_think=require_think, strip_empty_terminal_tc=strip_empty_tc,
            max_queue=160, repo_pps_cap=10,
            excl_repos_ref=self._excl_repos_ref,
            train_repos=train_repos, res1_repos=res1_repos,
        )
        self.prod_b = _TierProducer(
            "b", eff_b_paths, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob,
            require_think=require_think, strip_empty_terminal_tc=strip_empty_tc,
            max_queue=160, repo_pps_cap=8,
            excl_repos_ref=self._excl_repos_ref,
            train_repos=train_repos, res1_repos=res1_repos,
        )
        self.pack_a = _TierPacker(self.prod_a, ctx_warmup=ctx_warmup, seed=seed + 303 + rank)
        self.pack_b = _TierPacker(self.prod_b, ctx_warmup=ctx_warmup, seed=seed + 404 + rank)
        self._mix_rng = np.random.default_rng((seed, rank, 6209))

        self.bins_train = 0
        self.bins_a = 0
        self.bins_b = 0
        self.toks_train = 0
        self.toks_a = 0
        self.toks_b = 0
        self._stopped_b = False
        self._stopped_a = False

    def set_excl_repo_keys(self, repo_keys):
        """Thread-safely update the excluded holdout repo set (e.g. after AsyncMetadataScanner hotswap)."""
        cleaned = frozenset(k for k in (norm_repo_key(r) for r in (repo_keys or ())) if k)
        self._excl_repos_ref[0] = self._excl_repos_ref[0] | cleaned

    @property
    def enabled(self) -> bool:
        return self.prod_a.active or self.prod_b.active

    def start(self):
        if self.prod_a.active:
            self.prod_a.start()
        if self.prod_b.active:
            self.prod_b.start()

    def stop(self):
        self.prod_a.stop()
        self.prod_b.stop()

    def set_t_frac(self, t_frac: float):
        tf = float(t_frac)
        self.t_frac = tf
        if tf >= self.cool_start:
            if not self._stopped_b and self.prod_b.active:
                self._stopped_b = True
                self.prod_b.stop()
            if self.cool_p_a <= 0.0 and not self._stopped_a and self.prod_a.active:
                self._stopped_a = True
                self.prod_a.stop()

    def current_probs(self):
        tf = self.t_frac
        act_a = self.prod_a.active
        act_b = self.prod_b.active
        if act_a and act_b:
            pa0, pb0 = self.p_a_plateau, self.p_b_plateau
        elif act_a:
            pa0, pb0 = min(0.65, self.p_a_plateau + self.p_b_plateau), 0.0
        elif act_b:
            pa0, pb0 = 0.0, min(0.65, self.p_a_plateau + self.p_b_plateau)
        else:
            return 0.0, 0.0
        if tf < self.start_frac:
            return 0.0, 0.0
        if tf < self.mid_start:
            pa, pb = pa0, pb0
        elif tf < self.cool_start:
            u = (tf - self.mid_start) / max(1e-6, self.cool_start - self.mid_start)
            pb = pb0 * (1.0 - u)
            pa = pa0 * (1.0 - u) + min(pa0, self.cool_p_a) * u
        else:
            pb = 0.0
            pa = min(pa0, self.cool_p_a)
        tot = pa + pb
        if tot > 0.90:
            s = 0.90 / tot
            pa *= s
            pb *= s
        return pa, pb

    def try_sample_bin(self, T: int, bos_id: int, eos_id: int, orphan_damp: bool = True, orphan_prefix: int = 4096):
        """Return `(ids_1d, cats_1d, elig_1d)` from extra tiers, or `None` to draw from `/data/train`."""
        pa, pb = self.current_probs()
        if pa <= 0.0 and pb <= 0.0:
            self.bins_train += 1
            self.toks_train += T
            return None
        r = float(self._mix_rng.random())
        if r < pa:
            res = self.pack_a.try_assemble_bin(T, bos_id, eos_id, orphan_damp=orphan_damp, orphan_prefix=orphan_prefix)
            if res is not None:
                self.bins_a += 1
                self.toks_a += T
                return res
        elif r < pa + pb:
            res = self.pack_b.try_assemble_bin(T, bos_id, eos_id, orphan_damp=orphan_damp, orphan_prefix=orphan_prefix)
            if res is not None:
                self.bins_b += 1
                self.toks_b += T
                return res
        self.bins_train += 1
        self.toks_train += T
        return None

    def stats(self) -> dict:
        tot_b = max(1, self.bins_train + self.bins_a + self.bins_b)
        return {
            "t_frac": round(self.t_frac, 4),
            "tier_a": self.a_names,
            "tier_b": self.b_names,
            "bins_train": int(self.bins_train),
            "bins_a": int(self.bins_a),
            "bins_b": int(self.bins_b),
            "share_train": round(self.bins_train / tot_b, 4),
            "share_a": round(self.bins_a / tot_b, 4),
            "share_b": round(self.bins_b / tot_b, 4),
            "toks_train": int(self.toks_train),
            "toks_a": int(self.toks_a),
            "toks_b": int(self.toks_b),
            "prod_a_docs": int(self.prod_a.docs_produced),
            "prod_b_docs": int(self.prod_b.docs_produced),
            "prod_a_loops": int(self.prod_a.loops),
            "prod_b_loops": int(self.prod_b.loops),
            "filt_think_b": int(self.prod_b.docs_filtered_think),
            "filt_repo_a": int(self.prod_a.docs_filtered_repo),
            "filt_repo_b": int(self.prod_b.docs_filtered_repo),
            "throttled_pps_a": int(self.prod_a.docs_throttled_pps),
            "throttled_pps_b": int(self.prod_b.docs_throttled_pps),
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
            "err_a": int(self.prod_a.errors),
            "err_b": int(self.prod_b.errors),
        }
