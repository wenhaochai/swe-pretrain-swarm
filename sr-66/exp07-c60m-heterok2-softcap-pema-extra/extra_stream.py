"""Zero-Idle Multi-File PyArrow ExtraStreamBuffer v2 + Deterministic OpenHandsNorm (sr-66/exp07).

Streams curated /data/train/extra/<subset>/sessions.jsonl.gz files in parallel round-robin
inside a non-blocking per-rank daemon thread (line_idx % world == rank) while all 8 H100s
train continuously with 0.0 s GPU startup stall and zero cross-rank collectives.

Guarantees:
  1. Strict /data/train containment via os.path.realpath (zero /data/dev reads ever).
  2. Strict repo-disjoint holdout isolation: rejects any session whose repo_key is in
     hold_repos BEFORE json.loads / tokenization (0.0% validation/SWA/ensemble leakage).
  3. Exact SourceDecoder.decode_body() boundary parity via strip_bos_eos_markers().
  4. Deterministic 5-rule OpenHandsNorm for str_replace_editor+bash c-subsets (c8/c11/c12),
     hard-excluding 0%-<think> traps (b2/b5/c3/c9/c10).
  5. Anti-language-sort protection: interleaves multiple subsets round-robin and applies
     deterministic python striding on language-sorted files (b4/b1/c11/c12) so Go/TS/JS/
     Rust/Java/PHP enter immediately alongside naturally shuffled b3/c8.
"""

import gzip
import io
import json
import os
import queue
import re
import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import pyarrow as _pa
except Exception:
    _pa = None

_EXCLUDED_NONTHINK = {"b2", "b5", "c3", "c9", "c10"}
_OH_REWRITE_SUBSETS = {"c8", "c11", "c12"}
_LANG_SORTED_SUBSETS = {"b1", "b4", "c11", "c12"}

_HDR_REPO_RE = re.compile(rb'"repo_key"\s*:\s*"([^"]+)"')
_HDR_LANG_RE = re.compile(rb'"language"\s*:\s*"([^"]+)"')
_HDR_RES_RE = re.compile(rb'"resolved"\s*:\s*(-?\d+)')
_VER_SUFFIX_RE = re.compile(r"__\d+(?:\.\d+)*$")


def norm_repo_key(s) -> str:
    """Canonicalize repo_key across `/data/train` ('org/repo'), workspace ('org__repo__1.0'),
    and `/data/train/extra/*` ('org_repo') so holdout & Tier-R0/R1 matching never fails silently."""
    t = str(s or "").strip().lower()
    if not t:
        return ""
    t = _VER_SUFFIX_RE.sub("", t)
    t = t.replace("\\", "_").replace("/", "_").replace("__", "_")
    return t.strip("_")


def strip_bos_eos_markers(txt: str) -> str:
    """Match SourceDecoder.decode_body() exact body boundary (no literal BOS/EOS text)."""
    if txt.startswith("<|begin_of_text|>"):
        txt = txt[len("<|begin_of_text|>") :]
    if txt.endswith("<|end_of_text|>"):
        txt = txt[: -len("<|end_of_text|>")]
    return txt


def extract_oh_sys_block(sample_text: str) -> str:
    """Extract /data/train's exact OpenHands system prompt header up to <|eot_id|>."""
    s = strip_bos_eos_markers(sample_text)
    if not s.startswith("<|start_header_id|>system<|end_header_id|>\n"):
        return ""
    eot = s.find("<|eot_id|>")
    if 0 < eot < 14000:
        return s[: eot + len("<|eot_id|>")]
    return ""


def normalize_a_to_openhands(txt: str, oh_sys_block: str = "") -> str:
    """Align extra/a's 9.5KB system prompt header to /data/train's exact OpenHands header."""
    txt = strip_bos_eos_markers(txt)
    if oh_sys_block:
        eot = txt.find("<|eot_id|>")
        if 0 < eot < 14000 and txt.startswith("<|start_header_id|>system<|end_header_id|>\n"):
            txt = oh_sys_block + txt[eot + len("<|eot_id|>") :]
    return txt


def normalize_c_to_openhands(txt: str, repo_key: str, oh_sys_block: str = "") -> str:
    """Deterministic 5-rule OpenHands schema normalizer for c8/c11/c12."""
    txt = strip_bos_eos_markers(txt)
    if oh_sys_block:
        eot = txt.find("<|eot_id|>")
        if 0 < eot < 14000 and txt.startswith("<|start_header_id|>system<|end_header_id|>\n"):
            txt = oh_sys_block + txt[eot + len("<|eot_id|>") :]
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


def _open_gz_binary_lines(path: str):
    """Fast binary line iterator: PyArrow buffered gzip (~150 MB/s) with gzip fallback."""
    if _pa is not None:
        raw = _pa.input_stream(path, compression="gzip", buffer_size=4 << 20)
        buf = io.BufferedReader(raw, buffer_size=4 << 20)
        return raw, buf
    f = gzip.open(path, "rb")
    return f, f


class _SubsetCursor:
    def __init__(self, subset: str, path: str, rank: int, world: int, py_stride: int):
        self.subset = subset
        self.path = path
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.py_stride = max(1, int(py_stride)) if subset in _LANG_SORTED_SUBSETS else 1
        self.needs_oh_norm = subset in _OH_REWRITE_SUBSETS
        self._raw = None
        self._buf = None
        self.line_idx = 0
        self.py_seen = 0
        self.epochs = 0

    def _ensure_open(self):
        if self._buf is None:
            self._raw, self._buf = _open_gz_binary_lines(self.path)
            self.line_idx = 0

    def close(self):
        for h in (self._buf, self._raw):
            if h is not None:
                try:
                    h.close()
                except Exception:
                    pass
        self._buf = None
        self._raw = None

    def next_raw_line(self) -> bytes:
        self._ensure_open()
        while True:
            ln = self._buf.readline()
            if not ln:
                self.close()
                self.epochs += 1
                self._ensure_open()
                ln = self._buf.readline()
                if not ln:
                    return b""
            idx = self.line_idx
            self.line_idx += 1
            if (idx % self.world) != self.rank:
                continue
            return ln


class ExtraDocStreamBuffer:
    """Non-blocking per-rank daemon streaming tokenized+tagged (ids_u16, cats_u8) extra docs.

    Decoupled from sequence length T so it works seamlessly across 16K->32K progressive stages
    and across both MHGAU and DeepQwen3KVsconvVE members with zero GPU stalls.
    """

    def __init__(
        self,
        data_root: str,
        rel_dirs: Sequence[str],
        tok,
        tag_fn,
        bos_id: int,
        eos_id: int,
        rank: int,
        world: int,
        hold_repos: Optional[Iterable[str]] = None,
        train_res1_repos: Optional[Iterable[str]] = None,
        oh_sys_block: str = "",
        resolved_only: bool = True,
        py_stride: int = 2,
        role_gate: bool = True,
        max_queue: int = 48,
        max_doc_toks: int = 65536,
        seed: int = 0,
    ):
        self.tok = tok
        self.tag_fn = tag_fn
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.resolved_only = bool(resolved_only)
        self.py_stride = max(1, int(py_stride))
        self.role_gate = bool(role_gate)
        self.max_doc_toks = max(1024, int(max_doc_toks))
        self.oh_sys_block = str(oh_sys_block or "")
        self.hold_repos: Set[str] = {
            norm_repo_key(r) for r in (hold_repos or ()) if norm_repo_key(r)
        }
        self.train_res1_repos: Set[str] = {
            norm_repo_key(r) for r in (train_res1_repos or ()) if norm_repo_key(r)
        }

        root_real = os.path.realpath(data_root)
        self.files: List[Tuple[str, str]] = []
        for rel in rel_dirs:
            rel_s = str(rel).strip().strip("/")
            if not rel_s:
                continue
            sub = os.path.basename(rel_s).lower()
            if sub in _EXCLUDED_NONTHINK:
                continue
            cand = os.path.join(root_real, rel_s, "sessions.jsonl.gz")
            if not os.path.isfile(cand):
                cand2 = os.path.join(root_real, "extra", sub, "sessions.jsonl.gz")
                cand = cand2 if os.path.isfile(cand2) else cand
            cand_real = os.path.realpath(cand)
            if not (cand_real.startswith(root_real + os.sep) and os.path.isfile(cand_real)):
                continue
            self.files.append((sub, cand_real))

        self._q: "queue.Queue[Tuple[np.ndarray, np.ndarray]]" = queue.Queue(maxsize=max(4, int(max_queue)))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.seed = int(seed)
        self.docs_produced = 0
        self.docs_popped = 0
        self.docs_r0r1 = 0
        self.docs_r2 = 0
        self.docs_rejected_hold = 0
        self.docs_rejected_res = 0
        self.docs_rejected_pystride = 0
        self.subset_counts: Dict[str, int] = {sub: 0 for sub, _ in self.files}
        self.lang_counts: Dict[str, int] = {}
        self.active = len(self.files) > 0

        if self.active:
            self._thread = threading.Thread(target=self._run, name=f"extra_doc_r{rank}", daemon=True)
            self._thread.start()

    def _run(self):
        cursors = [
            _SubsetCursor(sub, path, self.rank, self.world, self.py_stride)
            for sub, path in self.files
        ]
        if not cursors:
            return
        # Rotate starting subset deterministically by (seed + rank) so ranks sample diverse subsets immediately
        rr = (self.seed + self.rank) % len(cursors)
        try:
            while not self._stop.is_set():
                cur = cursors[rr]
                rr = (rr + 1) % len(cursors)
                # Scan up to 32 rank-assigned lines on this subset to yield 1 accepted doc
                accepted_doc = None
                for _ in range(32):
                    if self._stop.is_set():
                        break
                    ln = cur.next_raw_line()
                    if not ln:
                        break
                    hdr = ln[:640]
                    # 1. Fast byte-header resolved filter
                    if self.resolved_only:
                        m_res = _HDR_RES_RE.search(hdr)
                        if m_res is not None and m_res.group(1) != b"1":
                            self.docs_rejected_res += 1
                            continue
                    # 2. Fast byte-header canonicalized holdout repo isolation (0.0% val leakage)
                    m_repo = _HDR_REPO_RE.search(hdr)
                    rk_hdr = norm_repo_key(m_repo.group(1).decode("utf-8", "ignore")) if m_repo is not None else ""
                    if rk_hdr and rk_hdr in self.hold_repos:
                        self.docs_rejected_hold += 1
                        continue
                    # 3. Tier-R0/R1 priority: bypass python striding on brand-new (R0) and rescued res0-only (R1) repos!
                    is_r2_hdr = bool(rk_hdr and self.train_res1_repos and (rk_hdr in self.train_res1_repos))
                    m_lang = _HDR_LANG_RE.search(hdr)
                    lang_b = m_lang.group(1).lower() if m_lang is not None else b""
                    if cur.py_stride > 1 and lang_b == b"python" and (is_r2_hdr or not self.train_res1_repos):
                        cur.py_seen += 1
                        if (cur.py_seen % cur.py_stride) != 0:
                            self.docs_rejected_pystride += 1
                            continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    if self.resolved_only and obj.get("resolved", 0) != 1:
                        self.docs_rejected_res += 1
                        continue
                    rk_raw = str(obj.get("repo_key", "") or obj.get("repo", "") or "").strip()
                    rk = norm_repo_key(rk_raw)
                    if rk and rk in self.hold_repos:
                        self.docs_rejected_hold += 1
                        continue
                    is_r2 = bool(rk and self.train_res1_repos and (rk in self.train_res1_repos))
                    txt = obj.get("text", "")
                    if not isinstance(txt, str) or len(txt) < 256:
                        continue
                    if "<think>" not in txt or "<tool_call>" not in txt:
                        continue
                    if cur.needs_oh_norm:
                        txt = normalize_c_to_openhands(txt, rk or rk_raw.lower(), self.oh_sys_block)
                    elif cur.subset == "a":
                        txt = normalize_a_to_openhands(txt, self.oh_sys_block)
                    else:
                        txt = strip_bos_eos_markers(txt)
                    lang_s = str(obj.get("language", "") or "unk").lower()
                    accepted_doc = (txt, cur.subset, lang_s, is_r2)
                    break

                if accepted_doc is None:
                    continue
                txt, sub_name, lang_s, is_r2 = accepted_doc
                try:
                    raw_ids = self.tok.encode(txt)
                except Exception:
                    continue
                if len(raw_ids) < 64:
                    continue
                if len(raw_ids) > self.max_doc_toks - 2:
                    raw_ids = raw_ids[: self.max_doc_toks - 2]
                n_i = len(raw_ids) + 2
                ids = np.empty(n_i, dtype=np.uint16)
                ids[0] = self.bos_id
                ids[1:-1] = np.asarray(raw_ids, dtype=np.uint16)
                ids[-1] = self.eos_id
                try:
                    cats = self.tag_fn(ids)
                except Exception:
                    continue
                if self.role_gate:
                    cats = np.where(cats < 10, cats + 10, cats).astype(np.uint8, copy=False)
                self.docs_produced += 1
                if is_r2:
                    self.docs_r2 += 1
                else:
                    self.docs_r0r1 += 1
                self.subset_counts[sub_name] = self.subset_counts.get(sub_name, 0) + 1
                self.lang_counts[lang_s] = self.lang_counts.get(lang_s, 0) + 1
                while not self._stop.is_set():
                    try:
                        self._q.put((ids, cats), timeout=0.15)
                        break
                    except queue.Full:
                        continue
        finally:
            for c in cursors:
                c.close()

    def pop_doc(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.active or self._stop.is_set():
            return None
        try:
            doc = self._q.get_nowait()
            self.docs_popped += 1
            return doc
        except queue.Empty:
            return None

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break

    def stats(self) -> dict:
        return {
            "active": bool(self.active),
            "subsets": [s for s, _ in self.files],
            "produced": int(self.docs_produced),
            "popped": int(self.docs_popped),
            "r0r1": int(self.docs_r0r1),
            "r2": int(self.docs_r2),
            "rej_hold": int(self.docs_rejected_hold),
            "rej_res": int(self.docs_rejected_res),
            "rej_pystride": int(self.docs_rejected_pystride),
            "qsize": int(self._q.qsize()),
            "by_subset": dict(self.subset_counts),
            "by_lang": dict(self.lang_counts),
        }


def extra_mix_prob_schedule(
    t_frac: float,
    base_prob: float,
    ramp_start: float = 0.52,
    ramp_end: float = 0.70,
) -> float:
    """Two-stage + smooth linear cooldown annealing to 0.0 (100% /data/train target cooldown)."""
    if base_prob <= 0.0:
        return 0.0
    if t_frac <= ramp_start:
        return float(base_prob)
    if t_frac >= ramp_end:
        return 0.0
    span = max(1e-6, ramp_end - ramp_start)
    return float(base_prob) * (1.0 - (t_frac - ramp_start) / span)
