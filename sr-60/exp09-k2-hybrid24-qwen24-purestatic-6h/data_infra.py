"""Pre-CUDA 64-Worker Fused Setup + Bug-Fixed Group-B Anti-Memorization Data Pipeline for Inkling-2.

Includes:
  - `AsyncMetadataScanner` (gzip streaming metadata overlapped with BPE fit & retokenization)
  - `SourceDecoder` & `fit_copy_tokenizer` (`CopyTikTok` V=32,768, `ISO_HOMO_COPY_BPE_PAT`, fit on train-only non-holdout)
  - `ToolArgsTokenTagger` (9-cat exact byte-level + escape-aware 2-gram tagger)
  - `run_pre_cuda_fused_setup` (`sr-30` pattern: rank-0 64-worker forked BEFORE CUDA/NCCL init; ranks 1..7 sleep at 0% CPU)
  - `compute_selection_plan` (**fixed `sr-43 #0c937d7` within-repo normalization inversion bug**: preserves global `res0_rel`
    on `res0`-only repos instead of cancelling it to 1.0; 100% dataset-agnostic, zero hardcoded language/repo names)
  - `GoldenEpochResampler` + `build_eval_aligned_bins` (Two-Phase Diversity-to-Resolved WSD + per-epoch random window-offset jitter)
  - `pick_matched_probe_docs` (disjoint-repo unseen `val_res1` + matched seen `train_res1` memorization-gap probe)
  - `StageLoader` (event-synchronized pre-pinned 4-slot ring buffer, zero per-step CUDA allocs, zero bg-thread CUDA calls)
"""
import collections
import gc
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np
import torch

import qwen_model as M

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)
_REPO_STOP = frozenset(("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"))

CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|eom_id|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]

# --------------------------------------------------------------------------------------------- Streaming Metadata
_META_WORKER_CODE = r"""
import json, re, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16 * 1024 * 1024) as f:
            while True:
                buf = f.read(16 * 1024 * 1024)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    try:
        p = subprocess.Popen(["gzip", "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=4194304)
        try:
            while True:
                buf = p.stdout.read(4194304)
                if not buf:
                    break
                yield buf
        finally:
            try:
                p.stdout.close()
            except Exception:
                pass
            p.wait()
        if p.returncode == 0:
            return
    except Exception:
        pass
    with open(file_path, "rb") as fp:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            buf = fp.read(4194304)
            if not buf:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while buf:
                out = dec.decompress(buf)
                if out:
                    yield out
                if dec.eof:
                    rem = dec.unused_data
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
                    buf = rem
                else:
                    buf = b""

first_line = bytearray()
for u in iter_chunks(path):
    nl = u.find(b"\n")
    if nl >= 0:
        first_line.extend(u[:nl])
        break
    first_line.extend(u)
    if len(first_line) > 262144:
        break
if not first_line:
    sys.exit(2)

t_idx = first_line.find(b'"text":')
if t_idx < 0:
    t_idx = first_line.find(b'"messages":')
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 1024) else first_line[:1024])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 1024)
)

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    rows.append(f"{rv}\t{rk}\t{ik}\n")

if fast_ok:
    need_hdr = True
    hdr_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        clen = len(chunk)
        while pos < clen:
            if need_hdr:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    if len(hdr_buf) >= 1024:
                        need_hdr = False
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    if hdr_buf:
        emit_hdr(bytes(hdr_buf))
else:
    line_buf = bytearray()
    for chunk in iter_chunks(path):
        if time.perf_counter() - t0 > timeout_s:
            sys.exit(3)
        pos = 0
        while True:
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                line_buf.extend(chunk[pos:])
                break
            line_buf.extend(chunk[pos:nl])
            if line_buf:
                d = json.loads(line_buf)
                rv = d.get("resolved")
                rvi = -1 if rv is None else int(bool(rv))
                rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
                ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
                rows.append(f"{rvi}\t{rk}\t{ik}\n")
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        d = json.loads(line_buf)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\n")

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 child-process streaming metadata scanner overlapped with BPE fit & parallel retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 260.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = self._find_source()
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def join(self):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, err_b = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                self.error = f"timeout>{self.timeout_s:.0f}s"
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            n_read = 0
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    if n_read >= self.expected_n:
                        n_read += 1
                        break
                    parts = line.rstrip("\n").split("\t")
                    if len(parts) >= 3:
                        try:
                            res_arr[n_read] = int(parts[0])
                        except ValueError:
                            res_arr[n_read] = -1
                        repos[n_read] = parts[1]
                        insts[n_read] = parts[2]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts)
            return self.result, time.perf_counter() - self._t0, None
        except Exception as exc:
            self.error = str(exc)
            return None, time.perf_counter() - self._t0, self.error
        finally:
            self.elapsed_s = time.perf_counter() - self._t0
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass


# --------------------------------------------------------------------------------------------- Source Decoder & BPE Fit
def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class _PackedBytes:
    """Group D (sr-54/decoder-corpus@f4d73f6b) PyArrow native gather for SourceDecoder (3.72x faster, bit-exact)."""

    def __init__(self, pieces):
        import itertools
        import pyarrow as pa
        import pyarrow.compute as pc

        self._pa = pa
        self._pc = pc
        offsets = np.fromiter(itertools.accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self._offsets_arr = offsets
        self._blob = b"".join(pieces)
        self.table = pa.Array.from_buffers(
            pa.large_binary(),
            len(pieces),
            [None, pa.py_buffer(self._offsets_arr), pa.py_buffer(self._blob)],
        )

    def text(self, ids) -> str:
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = self._pa.Array.from_buffers(self._pa.uint32(), len(idx), [None, self._pa.py_buffer(idx)])
        values = self._pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        return str(memoryview(data)[:end], "utf-8", "replace")


class SourceDecoder:
    """Fast byte-exact decoder for source tokens.bin + tokenizer.json (100% dataset-agnostic)."""

    def __init__(self, tok_path: str):
        u2b = _bytes_to_unicode()
        with open(tok_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        vocab = raw.get("model", {}).get("vocab", {})
        added = raw.get("added_tokens", [])
        spec_b = {int(t["id"]): t["content"].encode("utf-8") for t in added}
        spec_s = {t["content"]: int(t["id"]) for t in added}
        max_id = max(max(vocab.values()) if vocab else 0, max(spec_b.keys()) if spec_b else 0)
        pb = [b""] * (max_id + 1)
        for k, i in vocab.items():
            try:
                pb[int(i)] = bytes(u2b[c] for c in k)
            except KeyError:
                pb[int(i)] = k.encode("utf-8")
        for i, b in spec_b.items():
            pb[i] = b
        self.pb = pb
        self._packed = None
        self._packed_pid = -1
        self._packed_failed = False
        self.bos_id = spec_s.get("<|begin_of_text|>", 128000)
        self.eos_id = spec_s.get("<|end_of_text|>", 128001)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def _get_packed(self):
        # Per-PID lazy init so forked workers never reuse parent PyArrow buffers/threadpool state across fork
        pid = os.getpid()
        if (self._packed is None or self._packed_pid != pid) and not self._packed_failed:
            try:
                self._packed = _PackedBytes(self.pb)
                self._packed_pid = pid
            except Exception:
                self._packed = None
                self._packed_failed = True
        return self._packed

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        packed = self._get_packed()
        if packed is not None:
            return packed.text(toks[lo:hi]), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


def _extract_repo_name_str(s: str) -> str:
    scan = s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in _REPO_STOP:
            c[name] += 1
    return c.most_common(1)[0][0] if c else ""


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    offs = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, offs


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 72.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    """Fits a lossless CopyTikTok byte-level BPE tokenizer on `--data/train` non-holdout docs ONLY."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(int(seed) + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        if L <= sl_toks:
            a, b = slo, shi
        elif k_i % 20 == 0:
            a, b = slo, slo + sl_toks
        else:
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rn = _extract_repo_name_str(s)
        rh = _hash64_nonzero(rn.encode("utf-8")) if rn else 0
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)

    if raw_bytes < raw_budget and len(texts) < n_fit and overflow:
        for s in overflow:
            texts.append(s)
            raw_bytes += len(s)
            if len(texts) >= n_fit or raw_bytes >= raw_budget:
                break

    tc_spans = []
    tc_bytes = 0
    if tc_budget > 0:
        for s in texts:
            pos_tc = 0
            while tc_bytes < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                span = s[p0:p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[:min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    chunks = []
    for s in texts:
        sc = s
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    for span in tc_spans:
        chunks.append(span)

    # Compress up to 4 recurring exact system bodies as single lossless vocab symbols (sr-53/system-body-token@d0609844)
    sys_counts = collections.Counter()
    if src_dec.eot_id is not None:
        for idx in cand_idxs[:128]:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[slo:min(shi, slo + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, slo, slo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
    bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    for m in rt["model"]["merges"]:
        if nxt >= n_bpe:
            break
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    special_map = {}
    for s in specials:
        special_map[s] = nxt
        nxt += 1

    system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
    nxt += len(bodies)

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        system_bodies=system_bodies,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    verify_texts = list(texts[:min(8, len(texts))])
    if bodies and cand_idxs:
        slo0, shi0 = int(src_offs[cand_idxs[0], 0]), int(src_offs[cand_idxs[0], 1])
        s0, _, _ = src_dec.decode_body(src_toks, slo0, min(shi0, slo0 + 4096))
        if s0:
            verify_texts.append(s0)
    for s in verify_texts:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


# --------------------------------------------------------------------------------------------- 9-Category Tagger
def _rfc8259_escape_bytes(b: bytes) -> bytes:
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def _build_canon_lut(tok: M.CopyTikTok) -> np.ndarray:
    V = int(tok.vocab_size)
    canon = np.arange(V, dtype=np.int64)
    specials = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks
    fwd = {}
    esc_set = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= V or tid in specials or not b_seq:
            continue
        be = _rfc8259_escape_bytes(b_seq)
        if be != b_seq:
            dst = mr.get(be, -1)
            if 0 <= dst < V and dst != tid and dst not in specials:
                fwd[int(tid)] = int(dst)
                esc_set.add(int(dst))
    for src, dst in sorted(fwd.items()):
        if src not in esc_set:
            canon[dst] = src
    for src, dst in sorted(fwd.items()):
        if src in esc_set:
            canon[dst] = int(canon[src])
    nl_id = mr.get(b"\n", -1)
    if 0 <= nl_id < V and nl_id not in specials:
        for b_seq, tid in mr.items():
            ti = int(tid)
            if 0 <= ti < V and ti not in specials and b_seq and _RE_GUTTER_BYTES.match(b_seq) is not None:
                canon[ti] = int(nl_id)
    return canon


class ToolArgsTokenTagger:
    """Exact byte-level + escape/gutter-canonicalized 9-category classifier on CopyTikTok uint16 slices.

    Categories (`0..8`, plus `9` = orphan mid-session damped copy):
      0: tool_dead   1: sys   2: user   3: think_dead   4: reply
      5: tc_shell    6: args_synth      7: args_copy    8: copy_src
    """

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        self.canon_lut = _build_canon_lut(tok)
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        for k in range(1, rl):
            if ids[p + 1 + k] != role_ids[k]:
                return False
        return True

    def tag_session_slice(self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int) -> np.ndarray:
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[:len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])] = 6
                full_cat[c_start:q + 1] = loc_cat
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1
            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)
            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)
            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]
            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)
            full_cat[arg_pos[first_q[inv_arg] < i_arg]] = 7
            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8
        return full_cat[c_lo:c_hi].copy()


# --------------------------------------------------------------------------------------------- Pre-CUDA 64-Worker Setup
_FUSED_CTX = None


def _find_first_asst_pos(head: np.ndarray, tagger: ToolArgsTokenTagger) -> int:
    if tagger is None or not tagger.enabled:
        return -1
    sh_pos = np.flatnonzero(head == tagger.sh_id)
    for p in sh_pos:
        pi = int(p)
        if tagger._match_role(head, pi, tagger.asst_ids, tagger.eh_id):
            return pi
    return -1


def _compute_doc_hashes(arr_u16: np.ndarray, tagger: ToolArgsTokenTagger):
    n_t = len(arr_u16)
    if n_t == 0:
        return np.uint64(0), np.uint64(0)
    head = arr_u16[:min(n_t, 4096)]
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and n_t > 4096:
        head = arr_u16[:min(n_t, 32768)]
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        if tagger is not None and tagger.eot_id is not None:
            eots = np.flatnonzero(head == tagger.eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def _fused_worker_pass1(task):
    w_id, d0, d1 = task
    src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir = _FUSED_CTX
    bos_id, eos_id = int(ctok.bos_id), int(ctok.eos_id)
    tok_sh = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    n_slice = max(0, d1 - d0)
    lens = np.empty(n_slice, dtype=np.int64)
    phs = np.empty(n_slice, dtype=np.uint64)
    shs = np.empty(n_slice, dtype=np.uint64)
    repo_fbs = [""] * n_slice
    tok_buf, cat_buf = [], []
    buf_toks = 0
    with open(tok_sh, "wb") as ft, open(cat_sh, "wb") as fc:
        for k_loc, g_idx in enumerate(range(d0, d1)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_name_str(s) if s else ""
            ids_body = ctok.encode_np(s) if s else np.empty(0, dtype=np.uint32)
            n_body = len(ids_body)
            n_i = n_body + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if n_body:
                arr[p_w:p_w + n_body] = ids_body
                p_w += n_body
            if he:
                arr[p_w] = eos_id
            ids_no_eos = np.asarray(arr[:n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh = _compute_doc_hashes(arr, tagger)
            lens[k_loc] = n_i
            phs[k_loc] = ph
            shs[k_loc] = sh
            tok_buf.append(arr)
            cat_buf.append(c_arr)
            buf_toks += n_i
            if buf_toks >= (4 << 20):
                ft.write(np.concatenate(tok_buf).tobytes())
                fc.write(np.concatenate(cat_buf).tobytes())
                tok_buf.clear()
                cat_buf.clear()
                buf_toks = 0
        if tok_buf:
            ft.write(np.concatenate(tok_buf).tobytes())
            fc.write(np.concatenate(cat_buf).tobytes())
    return w_id, lens, phs, shs, repo_fbs


def _fused_worker_merge(task):
    w_id, tok_off, tok_len, tmp_dir = task
    tok_sh = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    m_u16 = os.path.join(tmp_dir, "merged.u16")
    m_u8 = os.path.join(tmp_dir, "merged_cats.u8")
    if tok_len > 0:
        fd_t = os.open(m_u16, os.O_WRONLY)
        try:
            with open(tok_sh, "rb") as fi:
                cur = int(tok_off) * 2
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_t, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_t)
        fd_c = os.open(m_u8, os.O_WRONLY)
        try:
            with open(cat_sh, "rb") as fi:
                cur = int(tok_off)
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_c)
    for p in (tok_sh, cat_sh):
        try:
            os.unlink(p)
        except OSError:
            pass
    return w_id


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.8) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        if base and os.path.isdir(base):
            try:
                if shutil.disk_usage(base).free >= need:
                    return tempfile.mkdtemp(prefix="ink2_retok_", dir=base)
            except OSError:
                continue
    return tempfile.mkdtemp(prefix="ink2_retok_", dir=fallback_parent)


def run_pre_cuda_fused_setup(
    data_dir: str,
    out_dir: str,
    vocab: int,
    fit_docs: int,
    seed: int,
    rank: int,
    world: int,
    max_docs: int = 0,
    workers: int = 0,
):
    """Pre-CUDA 64-worker forked setup on rank 0 while ranks 1..world-1 sleep at 0% CPU on `_setup_ready.json`."""
    global _FUSED_CTX
    os.makedirs(out_dir, exist_ok=True)
    ready_path = os.path.join(out_dir, "_setup_ready.json")
    t0 = time.perf_counter()

    if rank == 0:
        try:
            if os.path.exists(ready_path):
                os.unlink(ready_path)
        except OSError:
            pass
        split_dir = data_dir if os.path.isfile(os.path.join(data_dir, "tokens.bin")) else os.path.join(data_dir, "train")
        data_root = os.path.dirname(os.path.abspath(split_dir)) if os.path.abspath(split_dir) == os.path.abspath(data_dir) else data_dir
        src_toks, src_offs = load_source_tokens(split_dir)
        n_total = len(src_offs)
        n_use = min(n_total, int(max_docs)) if int(max_docs) > 0 else n_total
        doc_indices = np.arange(n_use, dtype=np.int64)

        # Start async gzip metadata scanner immediately in background (260s accommodates cold GPFS)
        meta_scanner = AsyncMetadataScanner(split_dir, n_total, timeout_s=260.0) if n_use == n_total else None

        src_tok_path = M.resolve_tokenizer_path(os.path.join(data_root, "tokenizer", "tokenizer.json"))
        src_dec = SourceDecoder(src_tok_path)

        # Quick deterministic rough holdout exclusion before BPE fitting so tokenizer never peeks at holdout docs
        rng_pre = np.random.default_rng(int(seed) + 777)
        pre_excl = set(int(x) for x in rng_pre.choice(n_use, size=min(64, max(0, n_use // 20)), replace=False)) if n_use >= 200 else set()

        t_bpe0 = time.perf_counter()
        ctok = fit_copy_tokenizer(
            src_toks, src_offs[:n_use], src_dec,
            target_vocab=int(vocab), fit_docs=int(fit_docs), seed=int(seed),
            exclude_src_set=pre_excl,
        )
        t_bpe = time.perf_counter() - t_bpe0
        tok_out = os.path.join(out_dir, "copy_tokenizer.json")
        ctok.save(tok_out)
        tagger = ToolArgsTokenTagger(ctok)

        est_bytes = int(src_offs[n_use - 1, 1]) * 3 if n_use > 0 else (64 << 20)
        tmp_dir = _pick_retok_dir(est_bytes, out_dir)
        n_cpu = os.cpu_count() or 8
        n_w = int(workers) if int(workers) > 0 else min(64, max(1, n_cpu))
        n_w = min(n_w, max(1, n_use))

        t_retok0 = time.perf_counter()
        _FUSED_CTX = (src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir)
        tasks = []
        for w_i in range(n_w):
            d0 = (w_i * n_use) // n_w
            d1 = ((w_i + 1) * n_use) // n_w
            if d1 > d0:
                tasks.append((w_i, d0, d1))

        if len(tasks) == 1:
            p1_res = [_fused_worker_pass1(tasks[0])]
        else:
            ctx_mp = mp.get_context("fork")
            with ctx_mp.Pool(processes=len(tasks)) as pool:
                p1_res = pool.map(_fused_worker_pass1, tasks)

        p1_res.sort(key=lambda x: x[0])
        lens_all = np.concatenate([r[1] for r in p1_res])
        phs_all = np.concatenate([r[2] for r in p1_res])
        shs_all = np.concatenate([r[3] for r in p1_res])
        repo_fbs = []
        for r in p1_res:
            repo_fbs.extend(r[4])

        cum = np.zeros(len(lens_all) + 1, dtype=np.int64)
        np.cumsum(lens_all, out=cum[1:])
        total_toks = int(cum[-1])
        offs_new = np.stack([cum[:-1], cum[1:]], axis=1)

        m_u16 = os.path.join(tmp_dir, "merged.u16")
        m_u8 = os.path.join(tmp_dir, "merged_cats.u8")
        with open(m_u16, "wb") as f:
            f.truncate(total_toks * 2)
        with open(m_u8, "wb") as f:
            f.truncate(total_toks)

        merge_tasks = []
        cur_d = 0
        for r in p1_res:
            w_i = r[0]
            k_d = len(r[1])
            off_e = int(cum[cur_d])
            len_e = int(cum[cur_d + k_d] - cum[cur_d])
            merge_tasks.append((w_i, off_e, len_e, tmp_dir))
            cur_d += k_d

        if len(merge_tasks) == 1:
            _fused_worker_merge(merge_tasks[0])
        else:
            ctx_mp = mp.get_context("fork")
            with ctx_mp.Pool(processes=min(32, len(merge_tasks))) as pool:
                pool.map(_fused_worker_merge, merge_tasks)
        _FUSED_CTX = None
        t_retok = time.perf_counter() - t_retok0

        np.save(os.path.join(tmp_dir, "offsets.npy"), offs_new)
        np.save(os.path.join(tmp_dir, "prompt_hashes.npy"), phs_all)
        np.save(os.path.join(tmp_dir, "sess_hashes.npy"), shs_all)

        meta_res, meta_s, meta_err = (meta_scanner.join() if meta_scanner is not None else (None, 0.0, "subset_mode"))
        if meta_res is not None:
            res_arr, repos_m, insts_m = meta_res
            repos_final = [repos_m[i] if repos_m[i] else repo_fbs[i] for i in range(n_use)]
            insts_final = insts_m[:n_use]
            res_final = res_arr[:n_use]
        else:
            res_final = np.full(n_use, -1, dtype=np.int8)
            repos_final = repo_fbs
            insts_final = [""] * n_use

        np.save(os.path.join(tmp_dir, "resolved.npy"), res_final)
        with open(os.path.join(tmp_dir, "meta_strings.json"), "w", encoding="utf-8") as f:
            json.dump({"repos": repos_final, "insts": insts_final}, f)

        setup_info = {
            "tmp_dir": tmp_dir,
            "tok_path": tok_out,
            "n_docs": int(n_use),
            "total_toks": int(total_toks),
            "vocab_size": int(ctok.vocab_size),
            "bos_id": int(ctok.bos_id),
            "eos_id": int(ctok.eos_id),
            "bpe_s": round(t_bpe, 2),
            "retok_s": round(t_retok, 2),
            "meta_s": round(meta_s, 2),
            "meta_ok": meta_res is not None,
            "meta_err": meta_err,
            "setup_s": round(time.perf_counter() - t0, 2),
            "pre_excl": sorted(pre_excl),
        }
        tmp_r = ready_path + ".tmp"
        with open(tmp_r, "w", encoding="utf-8") as f:
            json.dump(setup_info, f)
        os.replace(tmp_r, ready_path)
    else:
        while not os.path.isfile(ready_path):
            time.sleep(0.25)
        with open(ready_path, "r", encoding="utf-8") as f:
            setup_info = json.load(f)

    tmp_dir = setup_info["tmp_dir"]
    ctok = M.CopyTikTok.load(setup_info["tok_path"])
    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r")
    cats = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r")
    offs = np.load(os.path.join(tmp_dir, "offsets.npy"))
    phs = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
    shs = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))
    res_arr = np.load(os.path.join(tmp_dir, "resolved.npy"))
    with open(os.path.join(tmp_dir, "meta_strings.json"), "r", encoding="utf-8") as f:
        ms = json.load(f)
    meta = (res_arr, ms["repos"], ms["insts"])
    return ctok, toks, cats, offs, phs, shs, meta, setup_info


def cleanup_retok_dir(tmp_dir: str, rank: int):
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir) and "ink2_retok_" in os.path.basename(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


# --------------------------------------------------------------------------------------------- Holdout & Probe Split
def assign_shards_from_prompt_hashes(prompt_hashes: np.ndarray, n_shards: int, seed: int):
    n = len(prompt_hashes)
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0, 1
    by_prompt = collections.defaultdict(list)
    for s_i, ph in enumerate(prompt_hashes):
        by_prompt[int(ph)].append(s_i)
    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return np.zeros(n, dtype=np.int32), len(by_prompt), 1
    rng = np.random.default_rng((int(seed), 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = by_prompt[ph]
        k = len(grp)
        if k > 1:
            grp = list(grp)
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return shard_of, len(by_prompt), eff_shards


def pick_matched_probe_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_val: int,
    k_train: int,
    seed: int,
    pre_excl=None,
):
    """Selects strictly disjoint-repo unseen `val_res1` (`resolved=1` preferred) + matched seen `train_res1` probe.

    Returns `(val_docs, train_probe_docs, train_excl_set)`.
    """
    n = len(offs)
    if n < 20 or k_val <= 0:
        return [], [], set()
    res_arr, repos, _ = meta
    lens = offs[:, 1] - offs[:, 0]
    has_res = bool(np.any(res_arr == 1))
    rc = collections.Counter(r for r in repos if r)
    rng = np.random.default_rng((int(seed), 424242))

    # Prefer pre_excl candidates (never seen during BPE fit) that are resolved=1 and small-repo
    pre_set = set(pre_excl or ())
    cands = []
    for i in range(n):
        if lens[i] < 1024:
            continue
        if has_res and res_arr[i] != 1:
            continue
        r = repos[i]
        prio = 0 if (i in pre_set) else 1
        r_cnt = rc[r] if r else 1
        if r_cnt <= 8:
            cands.append((prio, r_cnt, float(rng.random()), i))
    if len(cands) < k_val:
        for i in range(n):
            if lens[i] >= 512 and (not has_res or res_arr[i] == 1):
                cands.append((2, rc[repos[i]] if repos[i] else 1, float(rng.random()), i))
    cands.sort()

    val_docs = []
    used_repos = set()
    used_phs = set()
    for _, _, _, i in cands:
        r = repos[i]
        ph = int(prompt_hashes[i])
        if (r and r in used_repos) or (ph in used_phs):
            continue
        val_docs.append(int(i))
        if r:
            used_repos.add(r)
        used_phs.add(ph)
        if len(val_docs) >= k_val:
            break
    val_docs.sort()

    # Exclude ALL sessions from val_docs' repos (where repo_count <= 8) or matching prompt_hashes
    train_excl = set(val_docs)
    max_extra = max(32, n // 40)
    extra = 0
    for i in range(n):
        if i in train_excl:
            continue
        r = repos[i]
        if (r and r in used_repos and rc[r] <= 8) or (int(prompt_hashes[i]) in used_phs):
            train_excl.add(i)
            extra += 1
            if extra >= max_extra:
                break

    # Pick matched seen `train_res1` probe (same resolved=1 filter, similar length distribution, inside training set)
    tr_cands = [
        i for i in range(n)
        if i not in train_excl and lens[i] >= 1024 and (not has_res or res_arr[i] == 1)
    ]
    if len(tr_cands) < k_train:
        tr_cands = [i for i in range(n) if i not in train_excl and lens[i] >= 512]
    rng.shuffle(tr_cands)
    train_probe = sorted(int(x) for x in tr_cands[:min(len(tr_cands), k_train)])
    return val_docs, train_probe, train_excl


# --------------------------------------------------------------------------------------------- Bug-Fixed Group-B Sampler
def compute_selection_plan(
    offs: np.ndarray,
    meta,
    tier_a_frac: float,
    res0_rel: float,
    dup_rel: float,
    repo_alpha: float,
    exclude_docs=None,
):
    """Bug-fixed Group-B selection plan (`sr-43 #0c937d7` fix: ZERO within-repo inversion!).

    Unlike the buggy `q_raw / mean_q[repo]` (which cancelled `res0_rel` on `res0`-only repos and starved
    the dominant resolved domain by -23 pp), this multiplies `q_raw * repo_w` directly:
      - `q_raw` preserves the true global `res1=1.0` vs `res0=res0_rel` and `dup_rel` ratios.
      - `repo_w = clip((repo_toks / med_rt) ** (-repo_alpha), 0.25, 2.0)` gently balances repo sizes
        without ever inflating `res0`-only repos above `res0_rel`.
      - 100% dataset-agnostic (derived dynamically from `resolved`/`repo`/`instance_id` metadata only).
    """
    n = len(offs)
    excl = set(exclude_docs or ())
    lens = np.maximum(1, (offs[:, 1] - offs[:, 0]).astype(np.float64))
    res_arr, repos, insts = meta

    has_res = bool(np.any(res_arr == 1)) and bool(np.any(res_arr == 0))
    has_inst = any(bool(x) for x in insts)

    # Instance deduplication: keep longest resolved=1 (or longest) session per instance_id at weight 1.0, rest at dup_rel
    q_raw = np.ones(n, dtype=np.float64)
    if has_res:
        q_raw[res_arr == 0] = float(res0_rel)
    if has_inst:
        by_inst = collections.defaultdict(list)
        for i in range(n):
            if i in excl:
                continue
            ik = insts[i]
            if ik:
                by_inst[ik].append(i)
        for idxs in by_inst.values():
            if len(idxs) > 1:
                idxs.sort(key=lambda i: (int(res_arr[i] == 1), float(lens[i])), reverse=True)
                for j in idxs[1:]:
                    q_raw[j] *= float(dup_rel)

    # Repo size balancing (WITHOUT dividing q_raw by mean_q[repo]!)
    repo_toks = collections.defaultdict(float)
    for i in range(n):
        if i in excl:
            continue
        r = repos[i]
        if r:
            repo_toks[r] += float(lens[i])
    if repo_toks and float(repo_alpha) > 0.0:
        med_rt = float(np.median(list(repo_toks.values())))
        repo_w = np.ones(n, dtype=np.float64)
        for i in range(n):
            r = repos[i]
            if r and repo_toks[r] > 0.0:
                repo_w[i] = float(np.clip((repo_toks[r] / max(1.0, med_rt)) ** (-float(repo_alpha)), 0.25, 2.0))
    else:
        repo_w = np.ones(n, dtype=np.float64)

    score = q_raw * repo_w
    for i in excl:
        if 0 <= i < n:
            score[i] = 0.0

    avail = np.array([i for i in range(n) if i not in excl], dtype=np.int64)
    if len(avail) == 0:
        return np.zeros(n, dtype=np.float64), {"n_avail": 0}

    # Solve scalar `c` so sum_i min(1, c * score_i) * lens_i == tier_a_frac * sum_avail lens_i
    target_toks = float(np.clip(tier_a_frac, 0.15, 1.0)) * float(lens[avail].sum())
    s_av = score[avail]
    l_av = lens[avail]
    if float(tier_a_frac) >= 0.999 or float(s_av.max()) <= 0.0:
        p_inc = np.zeros(n, dtype=np.float64)
        p_inc[avail] = 1.0
    else:
        lo_c, hi_c = 0.0, 1.0 / max(1e-9, float(s_av[s_av > 0].min()))
        for _ in range(40):
            mid = 0.5 * (lo_c + hi_c)
            got = float((np.minimum(1.0, mid * s_av) * l_av).sum())
            if got < target_toks:
                lo_c = mid
            else:
                hi_c = mid
        p_inc = np.zeros(n, dtype=np.float64)
        p_inc[avail] = np.minimum(1.0, hi_c * s_av)

    res1_m = (res_arr == 1) & (p_inc > 0)
    res0_m = (res_arr == 0) & (p_inc > 0)
    tot_exp = max(1.0, float((p_inc * lens).sum()))
    stats = {
        "n_avail": int(len(avail)),
        "exp_tok_frac": round(tot_exp / max(1.0, float(lens[avail].sum())), 4),
        "res1_tok_share": round(float((p_inc[res1_m] * lens[res1_m]).sum()) / tot_exp, 4) if np.any(res1_m) else -1.0,
        "res0_tok_share": round(float((p_inc[res0_m] * lens[res0_m]).sum()) / tot_exp, 4) if np.any(res0_m) else -1.0,
        "res1_mean_p": round(float(p_inc[res1_m].mean()), 4) if np.any(res1_m) else -1.0,
        "res0_mean_p": round(float(p_inc[res0_m].mean()), 4) if np.any(res0_m) else -1.0,
    }
    return p_inc, stats


class GoldenEpochResampler:
    """Low-discrepancy Golden-Ratio Quasi-Monte Carlo per-epoch session sampler (zero-starvation multi-epoch)."""

    PHI_CONJ = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, seed: int):
        self.p_inc = np.asarray(p_inc, dtype=np.float64)
        rng = np.random.default_rng((int(seed), 161803))
        self.u0 = rng.random(len(self.p_inc))

    def sample_mask(self, epoch: int) -> np.ndarray:
        u = (self.u0 + float(epoch) * self.PHI_CONJ) % 1.0
        return u < self.p_inc


# --------------------------------------------------------------------------------------------- Window Packing & Jitter
def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    max_wins_per_sess: int = 1,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    offset_jitter: bool = True,
    seed: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions with up to `max_wins_per_sess` windows + per-epoch offset jitter."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    warm = min(max(0, int(ctx_warmup)), T // 4)
    S = max(1, T - warm)
    mw = max(1, int(max_wins_per_sess))
    full_bins = []
    short_segs = []
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo = int(offs[s_idx, 0])
        shi = int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0))
        else:
            # Exact-partition T-warm strided windows (87.5% supervised efficiency, zero gap/duplicate) + optional jitter
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            jitter = 0
            if offset_jitter and n > T + 256:
                rng_j = np.random.default_rng((int(seed), 55555, int(epoch), s_idx))
                jitter = int(rng_j.integers(0, min(max(1, warm // 2), n - T)))
            n_win = max(1, (n - T + S - 1) // S + 1)
            k_take = min(mw, n_win)
            start_w = (int(epoch) * k_take + hv) % n_win
            picked_w = [(start_w + j) % n_win for j in range(k_take)]
            for w in picked_w:
                if w == 0:
                    lo = min(jitter, max(0, n - T)) if (offset_jitter and epoch > 0) else 0
                    sf = min(warm, lo) if lo > 0 else 0
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, sf)])
                elif w == n_win - 1:
                    lo = n - T
                    prev_hi = (n_win - 2) * S + T
                    sf = min(T - 1, max(warm, prev_hi - lo)) if not offset_jitter else warm
                    full_bins.append([(s_idx, slo + lo, shi, sf)])
                else:
                    lo = min(n - T, w * S + jitter)
                    full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])

    short_segs.sort()
    packed_bins = []
    heap = []
    for neg_len, s_idx, a_lo, a_hi, sf in short_segs:
        seg_len = -neg_len
        if heap and heap[0][0] + seg_len <= T:
            used, b_idx = heapq.heappop(heap)
            packed_bins[b_idx].append((s_idx, a_lo, a_hi, sf))
            if used + seg_len < T:
                heapq.heappush(heap, (used + seg_len, b_idx))
        else:
            b_idx = len(packed_bins)
            packed_bins.append([(s_idx, a_lo, a_hi, sf)])
            if seg_len < T:
                heapq.heappush(heap, (seg_len, b_idx))
    return full_bins + packed_bins


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    if not layer_windows:
        layer_windows = [1024] * 10 + [-1] * 2
    n_layers = float(len(layer_windows))
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * n_layers)

    def _seg_area(L: int) -> float:
        lf = float(L)
        a = 0.0
        for w in layer_windows:
            if w < 0 or L <= w:
                a += 0.5 * lf * lf
            else:
                wf = float(w)
                a += wf * lf - 0.5 * wf * wf
        return a

    pad_area = _seg_area(2048)
    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        used = 0
        area = 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            costs[i] = (area + (rem // 2048) * pad_area + (_seg_area(rem % 2048) if (rem % 2048) > 0 else 0.0)) * inv_norm
        else:
            costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    max_wins_per_sess: int,
    ctx_warmup: int,
    epoch: int,
    offset_jitter: bool,
    seed: int,
    layer_windows=None,
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, max_wins_per_sess=max_wins_per_sess, sess_hashes=sess_hashes,
                ctx_warmup=ctx_warmup, epoch=epoch, offset_jitter=offset_jitter, seed=seed,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, max_wins_per_sess=max_wins_per_sess, sess_hashes=sess_hashes,
                        ctx_warmup=ctx_warmup, epoch=epoch, offset_jitter=offset_jitter, seed=seed,
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B = max(1, int(B))
    bl = max(1, int(bl))
    rng = np.random.default_rng((int(seed), 99991, int(epoch)))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])
    parts = [lo_s + rng.permutation(hi_s - lo_s).astype(np.int64) for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]) if hi_s > lo_s]
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])
    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b:off_b + blk_sz]
            sc = chunk[np.argsort(bin_costs[chunk] + rng.uniform(0.0, 0.008, size=len(chunk)), kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = [sc[c_i * n_bun:(c_i + 1) * n_bun][::(1 if c_i % 2 == 0 else -1)] for c_i in range(bl)]
                bundles = np.stack(cols, axis=1)
                bundles = bundles[np.argsort(bin_costs[bundles].sum(axis=1), kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b:off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047:T:2048] = eos_id


def assemble_and_tag_bin_fast(toks: np.ndarray, cats_mmap: np.ndarray, segs, T: int, bos_id: int, eos_id: int):
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        ids[pos:pos + L] = toks[a_lo:a_hi]
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = cats_mmap[a_lo + sf:a_hi]
            if sf > 0:
                damp_hi = min(L, 8192)
                if damp_hi > sf:
                    sub = cats[pos + sf:pos + damp_hi]
                    sub[sub == 7] = 9
        elif sf < L:
            elig_tgt[pos + sf:pos + L] = True
            cats[pos + sf:pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1)


def doc_boundaries_np(ids_2d: np.ndarray, eos_id: int) -> np.ndarray:
    B, T = ids_2d.shape
    starts = np.zeros((B, T), dtype=bool)
    starts[:, 0] = True
    if T > 1:
        starts[:, 1:] = ids_2d[:, :-1] == int(eos_id)
    pos = np.flatnonzero(starts.reshape(-1)).astype(np.int32)
    return np.concatenate([pos, np.array([B * T], dtype=np.int32)])


class StageLoader:
    """Event-synchronized pre-pinned 4-slot ring-buffer loader (`0` bg-thread CUDA calls, constant `N_loc`)."""

    RING_DEPTH = 4

    def __init__(
        self,
        toks: np.ndarray,
        cats_mmap: np.ndarray,
        T: int,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        bos_id: int,
        eos_id: int,
        work_match_block: int,
        epoch_cache: dict,
        pack_fn,
        start_ep: int = 0,
        start_frac: float = 0.0,
        extra_mgr=None,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.T, self.B = int(T), int(B)
        self.world = int(world)
        self.bl = max(1, self.B // self.world)
        self.N_loc = self.bl * self.T
        self.lo = rank * self.bl
        self.data_seed = int(data_seed)
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.work_match_block = int(work_match_block)
        self.epoch_cache = epoch_cache
        self.pack_fn = pack_fn
        self.extra_mgr = extra_mgr

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            self._slots.append({
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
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
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key in self.epoch_cache:
            bins, shard_bounds, bin_costs = self.epoch_cache[key]
        else:
            bins, shard_bounds, bin_costs = self.pack_fn(self.T, ep)
            self.epoch_cache[key] = (bins, shard_bounds, bin_costs)
        self.bins = bins
        self.shard_bounds = shard_bounds
        self.bin_costs = bin_costs
        self._perm = build_serpentine_workmatched_perm(
            shard_bounds, bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)

    def cursor_state(self, steps_consumed: int):
        ep = self._init_ep
        pos = self._init_ep_step
        rem = int(steps_consumed)
        while rem > 0:
            key = (self.T, ep)
            if key not in self.epoch_cache:
                self.epoch_cache[key] = self.pack_fn(self.T, ep)
            n_b = len(self.epoch_cache[key][0])
            n_st = max(1, (((max(self.B, n_b) + self.B - 1) // self.B) * self.B) // self.B)
            avail = n_st - pos
            if rem < avail:
                return ep, (pos + rem) / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_st = max(1, (((max(self.B, n_b) + self.B - 1) // self.B) * self.B) // self.B)
        return ep, pos / float(n_st)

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
        ep = self._cur_ep
        pos = self.ep_step
        sub_j = 0
        T = self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        try:
            while not self._stop_evt.is_set():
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
                    extra_out = (
                        self.extra_mgr.try_sample_bin(T, self.bos_id, self.eos_id)
                        if self.extra_mgr is not None
                        else None
                    )
                    if extra_out is not None:
                        ids_1d, cats_1d, elig_1d = extra_out
                    else:
                        self._load_epoch(ep)
                        if pos >= self.n_ep_steps:
                            ep += 1
                            pos = 0
                            sub_j = 0
                            self._load_epoch(ep)
                        b_idx = int(self._perm[pos * self.B + self.lo + sub_j])
                        sub_j += 1
                        if sub_j >= self.bl:
                            sub_j = 0
                            pos += 1
                        ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                        )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np = doc_boundaries_np(ids_2d, self.eos_id)
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat
                item = (slot_idx, cu_len)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device: torch.device):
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
        slot_idx, cu_len = item
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
        )
        self.free_q.put(slot_idx)
        return out
