"""Zero-stall per-rank curated `/data/train/extra/` streaming curriculum for exp05 (24L DualSurface + SystemBodyMacro + Softcap).

Curates strictly `<think>`-matching OpenHands subsets:
  - Tier A (`a`): 100% resolved, 100% `<think>`, same OpenHands harness (~<private> tokens)
  - Tier B (`b1,b4,b3`): 100% `<think>` OpenHands (`resolved=1` + optional `unknown` @ 0.5x;
    strictly excludes `b2`/`b5` which are 0% `<think>` non-thinking agent traps).

3-Phase WSD Curriculum driven by clock fraction `t_frac in [0, 1]`:
  - Plateau `[0.00, mid_start)`: `(p_a, p_b)` (default `0.35` Tier A + `0.40` Tier B + `0.25` `/data/train`)
  - Midtrain `[mid_start, cool_start)`: linear anneal `p_b -> 0.0`, `p_a -> cool_p_a`
  - WSD Cooldown `[cool_start, 1.00]`: `100% /data/train` (exact target distribution) when `cool_p_a == 0.0`.

Design invariants (0 GPU stall, 0 cross-rank collectives, 0 `fork()`-after-CUDA, 0 `/data/dev` reads):
  - Independent per-rank `zcat` + `bpe_buffer.worker_encoder(ctok)` (preserving `SystemBodyMacro`!)
    + `ToolArgsTokenTagger` daemon threads.
  - Thread-safe `excl_repo_keys` filtering (`val_eval_docs` unseen-repo holdout stays 100% leak-free).
  - Non-blocking `try_sample_bin(...)` returns `None` if `/data/train/extra` is absent or warming up,
    seamlessly falling back to `/data/train` with zero stall.
  - Output `(ids_1d, cats_1d, elig_1d)` matches `train.assemble_and_tag_bin_fast` bit-for-bit.
"""
import gzip
import json
import os
import queue
import re
import shutil
import subprocess
import threading

import numpy as np

import bpe_buffer as BB


_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_SYS_HDR = "<|start_header_id|>system<|end_header_id|>\n"
_EOT_STR = "<|eot_id|>"
_EMPTY_FINISH_TAGS = (
    '<tool_call>\n{"name": "finish", "arguments": {}}\n</tool_call>',
    '<tool_call>\n{"name": "submit", "arguments": {}}\n</tool_call>',
)


def canonical_sys_section_from_tok(ctok) -> str:
    """Extract canonical `/data/train` system turn (`<|start_header_id|>system...<|eot_id|>`) from `CopyTikTok`."""
    sbs = getattr(ctok, "system_bodies", None)
    if sbs:
        first_body = next(iter(sbs.keys()))
        if first_body:
            return _SYS_HDR + first_body + _EOT_STR
    return ""


def normalize_extra_body(body: str, rk_canon: str, canonical_sys_section: str) -> str:
    """Losslessly align OpenHands twin subsets (`a`, `c8`, `c12`, `b4`) with `/data/train` schema & SystemBodyMacro."""
    if canonical_sys_section and body.startswith(_SYS_HDR):
        eot0 = body.find(_EOT_STR, len(_SYS_HDR), 32780)
        if eot0 > 0 and body[:eot0 + 10] != canonical_sys_section:
            body = canonical_sys_section + body[eot0 + 10:]
    if '"name": "bash"' in body:
        body = body.replace('<tool_call>\n{"name": "bash", ', '<tool_call>\n{"name": "execute_bash", ')
    if "<tool_response>OBSERVATION:\n" in body:
        body = body.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if rk_canon:
        ws_slug = rk_canon.replace("_", "__", 1) if "_" in rk_canon else rk_canon
        if "/testbed" in body:
            body = body.replace("/testbed", f"/workspace/{ws_slug}__1.0")
        elif "_" in rk_canon and "/workspace/" in body:
            repo_short = rk_canon.split("_", 1)[1]
            if repo_short and f"/workspace/{repo_short}" in body and f"/workspace/{ws_slug}" not in body:
                body = re.sub(
                    rf"/workspace/{re.escape(repo_short)}(?![A-Za-z0-9_\-])",
                    f"/workspace/{ws_slug}__1.0",
                    body,
                )
    for ef_tag in _EMPTY_FINISH_TAGS:
        if ef_tag in body:
            ef_idx = body.rfind(ef_tag)
            if ef_idx > 0 and (len(body) - ef_idx) < 400:
                body = body[:ef_idx].rstrip() + _EOT_STR
    return body


def parse_resolved(raw_val) -> int:
    """Normalize JSON `resolved` field (`1`, `0`, `-1`, or `None`) to `int`."""
    if raw_val is None:
        return -1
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
    """Extract canonicalized lowercase `org_repo` identifier from an extra JSONL record."""
    r = rec.get("repo_key") or rec.get("repo") or ""
    if isinstance(r, str) and r.strip():
        return norm_repo_key(r)
    inst = rec.get("instance_id") or ""
    if isinstance(inst, str) and "__" in inst:
        head = inst.rsplit("-", 1)[0]
        return norm_repo_key(head)
    return ""


def encode_extra_text(text: str, ctok, enc_fn, rk_canon: str = "", canonical_sys_section: str = "") -> np.ndarray:
    """Encode raw JSONL `text` into CopyTikTok uint16 ids with exact `SystemBodyMacro` & `OpenHandsNorm` parity."""
    body = text
    if body.startswith(_BOS_STR):
        body = body[len(_BOS_STR):]
    if body.endswith(_EOS_STR):
        body = body[:-len(_EOS_STR)]
    body = normalize_extra_body(body, rk_canon, canonical_sys_section)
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
        require_think: bool = True,
        max_queue: int = 160,
        min_tokens: int = 64,
        excl_repos_ref=None,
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
        self.min_tokens = int(min_tokens)
        self._excl_repos_ref = excl_repos_ref if excl_repos_ref is not None else [frozenset()]
        self.q = queue.Queue(maxsize=max(8, int(max_queue)))
        self._stop_evt = threading.Event()
        self._thr = None
        self.docs_produced = 0
        self.toks_produced = 0
        self.docs_filtered_think = 0
        self.docs_filtered_repo = 0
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

    def _run(self):
        rng = np.random.default_rng((self.seed, self.rank, 6205))
        n_paths = len(self.paths)
        start_p = self.rank % n_paths
        eos_id = int(self.ctok.eos_id)
        try:
            while not self._stop_evt.is_set():
                order = [self.paths[(start_p + k) % n_paths] for k in range(n_paths)]
                if self.loops > 0 and n_paths > 1:
                    perm = rng.permutation(n_paths)
                    order = [self.paths[int(i)] for i in perm]
                for path in order:
                    if self._stop_evt.is_set():
                        break
                    proc, fh = None, None
                    try:
                        proc, fh = _open_gz_line_stream(path)
                        line_idx = 0
                        for raw in fh:
                            if self._stop_evt.is_set():
                                break
                            cur_idx = line_idx
                            line_idx += 1
                            if (cur_idx % self.world) != self.rank:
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
                                if self.unk_prob <= 0.0 or (self.unk_prob < 1.0 and rng.random() >= self.unk_prob):
                                    continue
                            try:
                                ids_u16 = encode_extra_text(
                                    text, self.ctok, self.enc_fn, rk_canon=rk,
                                    canonical_sys_section=self.canonical_sys_section,
                                )
                            except Exception:
                                self.errors += 1
                                continue
                            L = int(len(ids_u16))
                            if L < self.min_tokens:
                                continue
                            # Tag excluding trailing EOS (matches pretag_corpus_parallel)
                            L_no_eos = L - 1 if (L > 0 and int(ids_u16[L - 1]) == eos_id) else L
                            cats_u8 = np.zeros(L, dtype=np.uint8)
                            if L_no_eos > 0:
                                cats_u8[:L_no_eos] = self.tagger.tag_session_slice(ids_u16[:L_no_eos], 0, L_no_eos)
                            item = (ids_u16, cats_u8)
                            while not self._stop_evt.is_set():
                                try:
                                    self.q.put(item, timeout=0.2)
                                    break
                                except queue.Full:
                                    continue
                            self.docs_produced += 1
                            self.toks_produced += L
                    except Exception:
                        self.errors += 1
                    finally:
                        _close_stream(proc, fh)
                self.loops += 1
        except BaseException:
            self.errors += 1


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
    """Two-tier `/data/train/extra/` curriculum controller (`Tier A: a` + `Tier B: b1,b4,b3`)."""

    def __init__(
        self,
        extra_dir: str,
        ctok,
        tagger,
        rank: int,
        world: int,
        seed: int,
        ctx_warmup: int = 256,
        a_subsets: str = "a",
        b_subsets: str = "b1,b4,b3",
        p_a_plateau: float = 0.35,
        p_b_plateau: float = 0.40,
        mid_start: float = 0.70,
        cool_start: float = 0.82,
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
        self.mid_start = float(mid_start)
        self.cool_start = float(cool_start)
        self.cool_p_a = float(cool_p_a)
        self.t_frac = 0.0
        init_excl = frozenset(k for k in (norm_repo_key(r) for r in (excl_repo_keys or ())) if k)
        self._excl_repos_ref = [init_excl]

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

        self.prod_a = _TierProducer(
            "a", a_paths, ctok, tagger, rank, world, seed + 101,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, require_think=True, max_queue=160,
            excl_repos_ref=self._excl_repos_ref,
        )
        self.prod_b = _TierProducer(
            "b", b_paths, ctok, tagger, rank, world, seed + 202,
            res0_prob=b_res0_prob, unk_prob=b_unk_prob, require_think=True, max_queue=160,
            excl_repos_ref=self._excl_repos_ref,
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
        pa0 = self.p_a_plateau if self.prod_a.active else 0.0
        pb0 = self.p_b_plateau if self.prod_b.active else 0.0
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
            "bins_train": int(self.bins_train),
            "bins_a": int(self.bins_a),
            "bins_b": int(self.bins_b),
            "share_train": round(self.bins_train / float(tot_b), 4),
            "share_a": round(self.bins_a / float(tot_b), 4),
            "share_b": round(self.bins_b / float(tot_b), 4),
            "prod_a_docs": int(self.prod_a.docs_produced),
            "prod_b_docs": int(self.prod_b.docs_produced),
            "prod_a_toks": int(self.prod_a.toks_produced),
            "prod_b_toks": int(self.prod_b.toks_produced),
            "filt_repo_a": int(self.prod_a.docs_filtered_repo),
            "filt_repo_b": int(self.prod_b.docs_filtered_repo),
            "filt_think_b": int(self.prod_b.docs_filtered_think),
            "q_a": int(self.prod_a.q.qsize()),
            "q_b": int(self.prod_b.q.qsize()),
            "excl_repos": int(len(self._excl_repos_ref[0])),
            "errors": int(self.prod_a.errors + self.prod_b.errors),
        }
