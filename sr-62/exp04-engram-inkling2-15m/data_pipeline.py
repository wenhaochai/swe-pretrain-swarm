"""Data pipeline for Pure-Trunk Engram-Inkling-2:
  - 5-field AsyncMetadataScanner (resolved, repo_key, instance_id, language, task_source)
  - CopyTikTok repo-stratified BPE fit + parallel DDP retokenization (`os.copy_file_range` merge)
  - Fast token-ID AtomicThink/ToolCall 9-category tagger (`sr-56/span-role-tagger@7614aa5`) + parallel pretagging
  - TM-SARS stratified PPS (`sr-43`) + `(epoch % 2)` twin-pair rotation (`sr-42`) + unseen-repo `val_res1`/`train_res1`
  - Jittered multi-window FFD packing (`ctx_warmup=256`, `sr-44`) + exact 5:1 attention-area work-matching StageLoader
"""
import collections
import hashlib
import heapq
import json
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
import torch.distributed as dist

import model as M


THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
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

_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)"
    r"([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


# ------------------------------------------------------------------ 5-field async streaming metadata scanner
_META_WORKER_CODE = r"""
import json, re, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')
re_lang = re.compile(rb'"language"\s*:\s*"([^"]*)"')
re_src = re.compile(rb'"task_source"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip") as s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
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
def _clean(m):
    return m.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if m else ""

def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    if mr:
        v = mr.group(1)
        rv = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
    else:
        rv = -1
    rk = _clean(re_repo.search(hdr) or re_repo2.search(hdr))
    ik = _clean(re_inst.search(hdr))
    lk = _clean(re_lang.search(hdr))
    sk = _clean(re_src.search(hdr))
    rows.append(f"{rv}\t{rk}\t{ik}\t{lk}\t{sk}\n")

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
    def _emit_json(raw_b):
        d = json.loads(raw_b)
        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        lk = str(d.get("language") or "").replace("\t", " ").replace("\n", " ")
        sk = str(d.get("task_source") or "").replace("\t", " ").replace("\n", " ")
        rows.append(f"{rvi}\t{rk}\t{ik}\t{lk}\t{sk}\n")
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
                _emit_json(line_buf)
                line_buf.clear()
            pos = nl + 1
    if line_buf:
        _emit_json(line_buf)

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 child-process 5-field streaming metadata scanner overlapped with BPE fit & retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 95.0):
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
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta5_", suffix=".tsv")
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
            if self._proc.returncode != 0:
                self.error = f"worker_rc={self._proc.returncode}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            insts = [""] * self.expected_n
            langs = [""] * self.expected_n
            srcs = [""] * self.expected_n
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
                        if len(parts) >= 5:
                            langs[n_read] = parts[3]
                            srcs[n_read] = parts[4]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, langs, srcs)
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


# ------------------------------------------------------------------ SourceDecoder + CopyTikTok fit + parallel retok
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


class SourceDecoder:
    """Fast byte-exact decoder for source tokens.bin + tokenizer.json."""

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
        self.bos_id = spec_s.get("<|begin_of_text|>", 128000)
        self.eos_id = spec_s.get("<|end_of_text|>", 128001)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]
        # Group D (`sr-54/decoder-corpus@f4d73f6b`): 3.62x exact PyArrow PackedBytes gather
        self._packed_table = None
        try:
            import itertools
            import pyarrow as pa
            import pyarrow.compute as pc

            offs_b = np.fromiter(itertools.accumulate(map(len, pb), initial=0), dtype=np.int64)
            self._packed_pa = pa
            self._packed_pc = pc
            self._packed_table = pa.Array.from_buffers(
                pa.large_binary(), len(pb), [None, pa.py_buffer(offs_b), pa.py_buffer(b"".join(pb))]
            )
        except Exception:
            self._packed_table = None

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self._packed_table is not None:
            idx = np.ascontiguousarray(toks[lo:hi], dtype=np.uint32)
            pa = self._packed_pa
            keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
            values = self._packed_pc.take(self._packed_table, keys, boundscheck=True)
            _, offsets, data = values.buffers()
            end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
            return str(memoryview(data)[:end], "utf-8", "replace"), has_bos, has_eos
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


def load_source_tokens(split_dir: str):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    offs = np.load(os.path.join(split_dir, "offsets.npy"))
    return toks, offs


def _extract_repo_hash_str(s: str) -> int:
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(s[:32768]):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    h = int.from_bytes(hashlib.blake2b(c.most_common(1)[0][0].encode("utf-8"), digest_size=8).digest(), "little")
    return (h & 0x7FFFFFFFFFFFFFFF) or 1


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int = 32768,
    fit_docs: int = 2400,
    seed: int = 0,
    pat_str: str = M.PAT_TRUE_SYM,
    slice_toks: int = 4096,
    max_mb: float = 44.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    """Repo-stratified byte-level CopyTikTok BPE fit strictly on `--data/train`."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_avail = len(src_offs)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(int(seed) + 1337)
    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [int(ci) for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(range(n_avail))
        rng.shuffle(cand_idxs)

    texts, overflow, seen_repos, raw_bytes = [], [], set(), 0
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
            sys_end = 0
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                if len(eots_h) > 0:
                    sys_end = int(eots_h[0]) + 1
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = _extract_repo_hash_str(s)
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

    tc_spans, tc_bytes = [], 0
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
    chunks.extend(tc_spans)

    # Compress up to 4 exact recurring system prompt bodies from `/data/train` (`sr-53/system-body-token`,
    # `auto/171`: -0.00261 BPB & -39.8s faster on 8xH100). Never compresses scored fields; preserves header/EOT.
    sys_counts = collections.Counter()
    if src_dec.eot_id is not None:
        for idx in cand_idxs[:128]:
            slo_s, shi_s = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[slo_s:min(shi_s, slo_s + 16384)] == src_dec.eot_id)
            if len(ends):
                pref, _, _ = src_dec.decode_body(src_toks, slo_s, slo_s + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
    sys_bodies_list = [body for body, n in sys_counts.most_common(4) if n >= 4]

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_bodies_list))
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

    system_bodies = {body: nxt + j for j, body in enumerate(sys_bodies_list)}
    nxt += len(sys_bodies_list)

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
    for s in texts[:min(6, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip failed"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids) and (not offs or (offs[0][0] == 0 and offs[-1][1] == len(s)))
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def _copy_shard_into_merged(shard_path: str, merged_path: str, byte_off: int, n_bytes: int):
    """Uses kernel `os.copy_file_range` (sr-54) with `os.pwrite` fallback."""
    fd_in = os.open(shard_path, os.O_RDONLY)
    fd_out = os.open(merged_path, os.O_WRONLY)
    try:
        copied = 0
        use_cfr = hasattr(os, "copy_file_range")
        while copied < n_bytes:
            if use_cfr:
                try:
                    n = os.copy_file_range(fd_in, fd_out, min(64 << 20, n_bytes - copied), copied, byte_off + copied)
                    if n <= 0:
                        use_cfr = False
                        continue
                    copied += n
                    continue
                except OSError:
                    use_cfr = False
            buf = os.pread(fd_in, min(16 << 20, n_bytes - copied), copied)
            if not buf:
                break
            os.pwrite(fd_out, buf, byte_off + copied)
            copied += len(buf)
    finally:
        os.close(fd_in)
        os.close(fd_out)


def retokenize_corpus_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Token-balanced parallel DDP retokenization (`sr-54/82666e1` + `os.copy_file_range` merge)."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            cal_n = min(n_total, 24)
            cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
            n_use = n_total if est_wall_s <= args.retok_max_s else min(
                n_total, max(1, int(round(n_total * max(0.55, min(1.0, args.retok_max_s / est_wall_s)))))
            )
        est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
        meta = [tmp_dir, int(n_use), float(cal_mb_s)]
    else:
        meta = [None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use, cal_mb_s = meta[0], int(meta[1]), float(meta[2])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )

    # Balance contiguous rank partitions by source token count (`82666e1`) rather than raw doc count.
    src_lens = (src_offs[doc_indices, 1] - src_offs[doc_indices, 0]).astype(np.int64)
    cum = np.cumsum(src_lens)
    tot_src = int(cum[-1]) if len(cum) else 0
    bounds = [0]
    for r in range(1, world):
        target = (tot_src * r) // world
        b = int(np.searchsorted(cum, target, side="left"))
        bounds.append(max(bounds[-1], min(len(doc_indices), b)))
    bounds.append(len(doc_indices))

    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    from concurrent.futures import ThreadPoolExecutor

    use_native_np = getattr(ctok._enc, "encode_to_numpy", None) is not None
    with open(shard_path, "wb") as f_sh, (
        ThreadPoolExecutor(max_workers=max(1, int(threads_per_rank))) if (use_native_np and threads_per_rank > 1) else open(os.devnull, "rb")
    ) as enc_pool:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            if use_native_np and threads_per_rank > 1:
                enc_list = list(enc_pool.map(ctok.encode_native, texts))
            elif use_native_np:
                enc_list = [ctok.encode_native(t) for t in texts]
            else:
                enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            tot_b = sum(len(ids) + int(hb) + int(he) for ids, (hb, he) in zip(enc_list, flags))
            if tot_b > 0:
                buf = np.empty(tot_b, dtype=np.uint16)
                pos = 0
                for ids, (hb, he) in zip(enc_list, flags):
                    n_ids = len(ids)
                    n_i = n_ids + int(hb) + int(he)
                    if hb:
                        buf[pos] = bos_id
                        pos += 1
                    if n_ids:
                        buf[pos:pos + n_ids] = ids
                        pos += n_ids
                    if he:
                        buf[pos] = eos_id
                        pos += 1
                    my_lens.append(n_i)
                f_sh.write(memoryview(buf))

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_path = os.path.join(tmp_dir, "merged.u16")

    if rank == 0:
        with open(merged_path, "wb") as f_m:
            f_m.truncate(total_toks * 2)
    if use_ddp:
        dist.barrier()

    byte_off = sum(shard_toks[:rank]) * 2
    if shard_toks[rank] > 0:
        _copy_shard_into_merged(shard_path, merged_path, byte_off, shard_toks[rank] * 2)
    try:
        os.unlink(shard_path)
    except OSError:
        pass
    if use_ddp:
        dist.barrier()

    flat_lens = np.concatenate([np.asarray(ls, dtype=np.int64) for ls in all_lens if ls])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    new_toks = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    return new_toks, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(time.perf_counter() - t0, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


# ------------------------------------------------ Fast AtomicThink/ToolCall 9-category tagger (`sr-56@7614aa5`)
class ToolArgsTokenTagger:
    """Exact 9-category classifier with token-ID fast path for `<think>`/`<tool_call>` spans (`sr-56@7614aa5`).

    Categories (`0..8`):
      0: tool_dead  (<tool_response> never reused in later tool_args)
      1: sys        (system prompt — boilerplate damped)
      2: user       (user prompt)
      3: think_dead (<think> never reused in later tool_args)
      4: reply      (assistant natural-language reply outside <think>/<tool_call>)
      5: tc_shell   (<tool_call> JSON envelope outside arguments payload)
      6: args_synth (novel tool_args token)
      7: args_copy  (copied tool_args token matching an earlier canonical 2-gram)
      8: copy_src   (<tool_response>/<think> antecedent matched by a strictly later tool_args 2-gram)
    """

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.tc_open = tok.token_to_id("<tool_call>")
        self.tc_close = tok.token_to_id("</tool_call>")
        self.nl_only_ids = {i for i, b in enumerate(tok.pb) if b == b"\n"}
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        _, _, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.atomic_tags = (
            self.think_open is not None and self.think_close is not None
            and self.tc_open is not None and self.tc_close is not None
        )
        self.enabled = (
            self.sh_id is not None and self.eh_id is not None
            and self.eot_id is not None and len(self.asst_ids) >= 1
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

    def _tag_asst_body_atomic(self, body_ids: np.ndarray, body_cat: np.ndarray):
        """Token-ID fast path: skips decoding `<think>` and plain reply bytes completely."""
        n = len(body_ids)
        if n == 0:
            return
        idx = 0
        pb = self.pb
        pb_lens = self.pb_lens
        # Leading single newline check (matches byte path `pos = 1` -> `last_b < pos` tagged 3)
        if int(body_ids[0]) in self.nl_only_ids:
            body_cat[0] = 3
            idx = 1
        elif pb[int(body_ids[0])].startswith(b"\n") and len(pb[int(body_ids[0])]) > 1:
            # Multi-byte leading token starting with '\n' — fall back to exact byte path
            self._tag_asst_body_bytes(body_ids, body_cat)
            return

        # Atomic `<think>...</think>` prefix
        if idx < n and int(body_ids[idx]) == self.think_open:
            closes = np.flatnonzero(body_ids[idx + 1:] == self.think_close)
            if len(closes) > 0:
                end_t = idx + 1 + int(closes[0]) + 1
                body_cat[:end_t] = 3
                idx = end_t
            else:
                body_cat[:] = 3
                return
        elif idx < n and pb[int(body_ids[idx])].startswith(b"<think>"):
            self._tag_asst_body_bytes(body_ids, body_cat)
            return

        if idx >= n:
            return
        tail = body_ids[idx:]
        tc_opens = np.flatnonzero(tail == self.tc_open)
        if len(tc_opens) == 0:
            return
        tc_closes = np.flatnonzero(tail == self.tc_close)
        c_ptr = 0
        cur_min = 0
        for op_rel in tc_opens:
            op = int(op_rel)
            if op < cur_min:
                continue
            while c_ptr < len(tc_closes) and int(tc_closes[c_ptr]) <= op:
                c_ptr += 1
            if c_ptr >= len(tc_closes):
                break
            cl = int(tc_closes[c_ptr]) + 1
            cur_min = cl
            span_ids = tail[op:cl]
            body_cat[idx + op:idx + cl] = 5
            b_span = b"".join(pb[int(t)] for t in span_ids)
            m = ARGS_B.match(b_span)
            if m is not None:
                a0, a1 = m.start(1), m.end(1)
                lens = pb_lens[span_ids]
                last_b = np.cumsum(lens, dtype=np.int64) - 1
                is_arg = (lens > 0) & (last_b >= a0) & (last_b < a1)
                body_cat[idx + op:idx + cl][is_arg] = 6

    def _tag_asst_body_bytes(self, body_ids: np.ndarray, body_cat: np.ndarray):
        pb = self.pb
        pb_lens = self.pb_lens
        b_raw = b"".join(pb[int(t)] for t in body_ids)
        lens = pb_lens[body_ids]
        last_b = np.cumsum(lens, dtype=np.int64) - 1
        valid_tok = lens > 0
        pos = 1 if b_raw.startswith(b"\n") else 0
        if b_raw.startswith(b"<think>", pos):
            mt = THINK_B.match(b_raw, pos)
            pos = mt.end() if mt else len(b_raw)
        body_cat[valid_tok & (last_b < pos)] = 3
        is_sc = valid_tok & (last_b >= pos)
        tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
        arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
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

        full_cat = np.zeros(max(n_ids, c_hi), dtype=np.uint8)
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
                    q, has_eot = int(eots[eot_ptr]), True
                else:
                    q, has_eot = n_ids - 1, False
                if c_start > q:
                    continue
                body_end = q if has_eot else (q + 1)
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    if self.atomic_tags:
                        self._tag_asst_body_atomic(body_ids, loc_cat[:len(body_ids)])
                    else:
                        self._tag_asst_body_bytes(body_ids, loc_cat[:len(body_ids)])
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

        # Transducer-canonicalized prequential 2-gram split (6 vs 7) + hindsight copy-source (8)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1
            uniq_keys, inv_arg = np.unique(bg_canon[i_arg], return_inverse=True)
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


def pretag_corpus_parallel(
    toks: np.ndarray,
    offs: np.ndarray,
    tagger: ToolArgsTokenTagger,
    eos_id: int,
    tmp_dir: str,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Tags all retokenized sessions in parallel across ranks into `merged_cats.u8`."""
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        with open(cats_path, "wb") as f_c:
            f_c.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    cum = np.cumsum(lens)
    bounds = [0]
    for r in range(1, world):
        b = int(np.searchsorted(cum, (total_toks * r) // world, side="left"))
        bounds.append(max(bounds[-1], min(n_docs, b)))
    bounds.append(n_docs)
    d0, d1 = bounds[rank], bounds[rank + 1]

    if d1 > d0 and total_toks > 0:
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            buf_parts, buf_start, buf_bytes = [], int(offs[d0, 0]), 0
            for s_idx in range(d0, d1):
                slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                L = shi - slo
                if L <= 0:
                    continue
                has_eos = int(toks[shi - 1]) == eos_id
                ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, L)
                buf_parts.append(c_arr)
                buf_bytes += L
                if buf_bytes >= (8 << 20):
                    raw_b = np.concatenate(buf_parts).tobytes()
                    os.pwrite(fd_out, raw_b, buf_start)
                    buf_start += len(raw_b)
                    buf_parts.clear()
                    buf_bytes = 0
            if buf_parts:
                raw_b = np.concatenate(buf_parts).tobytes()
                os.pwrite(fd_out, raw_b, buf_start)
        finally:
            os.close(fd_out)
    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mmap, round(time.perf_counter() - t0, 2)


# -------------------------------------------- Unseen-repo val_res1 + TM-SARS + (epoch % 2) Twin Rotation
def compute_prompt_hashes(toks, offs: np.ndarray, tagger):
    n = len(offs)
    prompt_hashes = np.empty(n, dtype=np.uint64)
    sess_hashes = np.empty(n, dtype=np.uint64)
    eot_id = getattr(tagger, "eot_id", None)
    for s in range(n):
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        head = np.asarray(toks[slo:min(shi, slo + 4096)])
        end_u = -1
        if tagger is not None and tagger.enabled:
            for p in np.flatnonzero(head == tagger.sh_id):
                if tagger._match_role(head, int(p), tagger.asst_ids, tagger.eh_id):
                    end_u = int(p)
                    break
        if end_u <= 0:
            if eot_id is not None:
                eots = np.flatnonzero(head == eot_id)
                end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            else:
                end_u = min(len(head), 512)
        ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
        sess_span = head[end_u:min(len(head), end_u + 1024)] if end_u < len(head) else head[:min(len(head), 1024)]
        sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
        prompt_hashes[s] = np.uint64(ph)
        sess_hashes[s] = np.uint64(sh)
    return prompt_hashes, sess_hashes


def pick_unseen_val_and_train_probe(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    k_val: int,
    seed: int,
    seq_len: int,
):
    """Selects strictly unseen-repo `resolved=1` `val_res1` holdout docs AND matched seen `train_res1` probe docs."""
    n = len(offs)
    if k_val <= 0 or n < max(64, k_val * 6):
        return [], [], set()
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    rng = np.random.default_rng((int(seed), 271828))

    val_docs = []
    held_repos = set()
    if meta is not None:
        res_arr, repos, _, _, _ = meta
        rc = collections.Counter(r for r in repos if r)
        # Prefer small-repo (1..3 sessions) resolved=1 sessions and hold out ENTIRE repo so val is 100% unseen-repo!
        small_repos = [r for r, c in rc.items() if 1 <= c <= 3]
        rng.shuffle(small_repos)
        for r in small_repos:
            r_idxs = [i for i in range(n) if repos[i] == r]
            res1_ok = [i for i in r_idxs if res_arr[i] == 1 and min_l <= lens[i] <= max_l]
            if res1_ok:
                val_docs.append(int(res1_ok[0]))
                held_repos.add(r)
                if len(val_docs) >= k_val:
                    break
        if len(val_docs) < k_val:
            for r in small_repos:
                if r in held_repos:
                    continue
                r_idxs = [i for i in range(n) if repos[i] == r and min_l <= lens[i] <= max_l]
                if r_idxs:
                    val_docs.append(int(r_idxs[0]))
                    held_repos.add(r)
                    if len(val_docs) >= k_val:
                        break
    if len(val_docs) < k_val:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        vset = set(val_docs)
        cands = [i for i in range(n) if i not in vset and pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l]
        rng.shuffle(cands)
        val_docs.extend(int(i) for i in cands[:k_val - len(val_docs)])

    # Exclude ALL sessions belonging to `held_repos` from training so there is zero repo leakage into `val_res1`!
    exclude_set = set(val_docs)
    if meta is not None and held_repos:
        _, repos, _, _, _ = meta
        for i, r in enumerate(repos):
            if r in held_repos:
                exclude_set.add(i)

    # Pick matched seen-train `resolved=1` probe docs for memorization-gap monitoring
    if meta is not None:
        res_arr, _, _, _, _ = meta
        train_cands = [i for i in range(n) if i not in exclude_set and res_arr[i] == 1 and min_l <= lens[i] <= max_l]
    else:
        train_cands = [i for i in range(n) if i not in exclude_set and min_l <= lens[i] <= max_l]
    if len(train_cands) < k_val:
        train_cands = [i for i in range(n) if i not in exclude_set and lens[i] >= min_l]
    rng.shuffle(train_cands)
    train_probe = sorted(int(i) for i in train_cands[:len(val_docs)])
    return sorted(val_docs), train_probe, exclude_set


class TMSARSTwinPlan:
    """Task-Matched Stratified Adaptive Repo-Balanced PPS (`TM-SARS`, sr-43) + `(epoch % 2)` Twin Rotation (sr-42).

    Preserves exact `(language, task_source)` `resolved=1` token shares of `/data/train` while balancing
    within-stratum repository concentration (`repo_alpha`), down-weighting `resolved=0` (`res0_rel`), and
    rotating which twin trajectory is primary on each epoch so twin sessions share exposure evenly.
    """

    PHI = 0.6180339887498949

    def __init__(
        self,
        offs: np.ndarray,
        meta,
        prompt_hashes: np.ndarray,
        exclude_set: set,
        T: int,
        tier_a_frac: float = 0.85,
        repo_alpha: float = 0.50,
        res0_rel: float = 0.30,
        dup_rel: float = 0.25,
        seed: int = 0,
    ):
        self.N = len(offs)
        self.exclude_set = set(exclude_set)
        self.T = int(T)
        self.tier_a_frac = float(tier_a_frac)
        self.repo_alpha = float(repo_alpha)
        self.res0_rel = float(res0_rel)
        self.dup_rel = float(dup_rel)
        self.seed = int(seed)

        lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
        self.eff_L = np.maximum(np.minimum(lens, T).astype(np.float64), 1.0)
        self.is_excl = np.array([i in self.exclude_set for i in range(self.N)], dtype=bool)
        self.eff_L_tr = np.where(self.is_excl, 0.0, self.eff_L)

        if meta is not None:
            res_arr, repos, insts, langs, srcs = meta
        else:
            res_arr = np.full(self.N, -1, dtype=np.int8)
            repos = [""] * self.N
            insts = [""] * self.N
            langs = [""] * self.N
            srcs = [""] * self.N

        n_tr = max(1, int((~self.is_excl).sum()))
        self.res_arr = res_arr
        non_empty_r = [r for i, r in enumerate(repos) if r and not self.is_excl[i]]
        self.use_repo = (len(non_empty_r) >= int(0.5 * n_tr)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~self.is_excl)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        self.use_res = (int(valid_r.sum()) >= int(0.5 * n_tr)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not self.is_excl[i]]
        self.use_inst = (len(non_empty_i) >= int(0.5 * n_tr)) and (len(set(non_empty_i)) < len(non_empty_i))

        # Assign repo IDs
        repo_map = {}
        self.repo_ids = np.zeros(self.N, dtype=np.int32)
        if self.use_repo:
            for i, r in enumerate(repos):
                rk = r if r else "__unknown__"
                rid = repo_map.get(rk)
                if rid is None:
                    rid = len(repo_map)
                    repo_map[rk] = rid
                self.repo_ids[i] = rid
        self.n_repos = max(1, len(repo_map)) if self.use_repo else 1

        # Assign (language, task_source) strata for TM-SARS
        strata_map = {}
        self.strata_ids = np.zeros(self.N, dtype=np.int32)
        for i in range(self.N):
            key = (langs[i] or "unk", srcs[i] or "unk")
            sid = strata_map.get(key)
            if sid is None:
                sid = len(strata_map)
                strata_map[key] = sid
            self.strata_ids[i] = sid
        self.n_strata = max(1, len(strata_map))
        self.strata_names = {v: f"{k[0]}:{k[1]}" for k, v in strata_map.items()}

        # Group instances/twins for `(epoch % k)` rotation
        by_inst = collections.defaultdict(list)
        for i in range(self.N):
            if self.is_excl[i]:
                continue
            key = insts[i] if (self.use_inst and insts[i]) else f"__h_{int(prompt_hashes[i])}"
            by_inst[key].append(i)
        self.inst_groups = []
        n_twin_grps = 0
        for grp in by_inst.values():
            if len(grp) > 1:
                # Partition resolved=1 twins first so rotation cycles among resolved=1 twins when present
                r1 = [idx for idx in grp if self.use_res and res_arr[idx] == 1]
                r0 = [idx for idx in grp if not (self.use_res and res_arr[idx] == 1)]
                if len(r1) >= 2:
                    n_twin_grps += 1
                self.inst_groups.append((r1, r0))
            else:
                self.inst_groups.append((grp, []))

        # Precompute repo weights within each stratum (so Python share is preserved exactly!)
        repo_toks = np.bincount(self.repo_ids, weights=self.eff_L_tr, minlength=self.n_repos)
        if self.use_repo:
            pos_rt = repo_toks[repo_toks > 0]
            med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
            self.repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-self.repo_alpha), 0.15, 3.0)
            unk = repo_map.get("__unknown__")
            if unk is not None:
                self.repo_w[unk] = 1.0
        else:
            self.repo_w = np.ones(self.n_repos, dtype=np.float64)
        self.repo_toks = repo_toks

        # Target stratum token shares = exact `resolved=1` token shares in training split (`TM-SARS`)
        if self.use_res:
            w_ref = np.where((~self.is_excl) & (res_arr == 1), self.eff_L, 0.0)
        else:
            w_ref = self.eff_L_tr
        stratum_ref = np.bincount(self.strata_ids, weights=w_ref, minlength=self.n_strata)
        ref_tot = float(stratum_ref.sum())
        if ref_tot > 0:
            self.stratum_target_share = stratum_ref / ref_tot
        else:
            s_all = np.bincount(self.strata_ids, weights=self.eff_L_tr, minlength=self.n_strata)
            self.stratum_target_share = s_all / max(1.0, float(s_all.sum()))

        # Deterministic per-repo Golden-Ratio phase offsets
        rng = np.random.default_rng((self.seed, 424242))
        self.repo_u0 = rng.random(self.n_repos)
        self.n_twin_grps = n_twin_grps
        self.stats = self._compute_summary_stats()

    def _p_inc_for_epoch(self, epoch: int) -> np.ndarray:
        is_prim = np.zeros(self.N, dtype=bool)
        for g_idx, (r1, r0) in enumerate(self.inst_groups):
            if len(r1) >= 1:
                pick = r1[(int(epoch) + g_idx) % len(r1)]
                is_prim[pick] = True
            elif len(r0) >= 1:
                pick = r0[(int(epoch) + g_idx) % len(r0)]
                is_prim[pick] = True

        q_raw = np.ones(self.N, dtype=np.float64)
        if self.use_res:
            q_raw[self.res_arr == 0] *= self.res0_rel
        q_raw[~is_prim] *= self.dup_rel
        q_raw[self.is_excl] = 0.0

        # Fixed within-repo mean_q inversion bug (`sr-25`/`sr-57`): preserve res0_rel on singleton/all-res0 repos
        score = self.repo_w[self.repo_ids] * q_raw
        score[self.is_excl] = 0.0

        tot_eff = float(self.eff_L_tr.sum())
        if (not self.use_repo) and (not self.use_res) and (not self.use_inst):
            return np.where(self.is_excl, 0.0, 1.0).astype(np.float32)

        # Solve per-stratum inclusion probability to match exact TM-SARS target share!
        p_inc = np.zeros(self.N, dtype=np.float32)
        total_budget = self.tier_a_frac * tot_eff
        for sid in range(self.n_strata):
            mask = (self.strata_ids == sid) & (~self.is_excl)
            if not np.any(mask):
                continue
            s_eff = self.eff_L_tr[mask]
            s_tot = float(s_eff.sum())
            s_target = min(s_tot, total_budget * float(self.stratum_target_share[sid]))
            if s_target >= 0.995 * s_tot:
                p_inc[mask] = 1.0
                continue
            s_sc = score[mask]
            lo, hi = 0.0, 1e4
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * s_sc) * s_eff)) < s_target:
                    lo = mid
                else:
                    hi = mid
            p_inc[mask] = np.minimum(1.0, 0.5 * (lo + hi) * s_sc).astype(np.float32)
        p_inc[self.is_excl] = 0.0
        return p_inc

    def _compute_summary_stats(self) -> dict:
        p0 = self._p_inc_for_epoch(0)
        tot_eff = float(self.eff_L_tr.sum())
        exp_kept = float(np.sum(p0.astype(np.float64) * self.eff_L_tr))
        top_strata = {}
        for sid in range(self.n_strata):
            mask = (self.strata_ids == sid) & (~self.is_excl)
            if np.any(mask):
                kept_s = float(np.sum(p0[mask].astype(np.float64) * self.eff_L_tr[mask]))
                if kept_s / max(1.0, exp_kept) >= 0.02:
                    top_strata[self.strata_names[sid]] = round(kept_s / max(1.0, exp_kept), 4)
        return {
            "n_tot": int(self.N),
            "n_excl": int(self.is_excl.sum()),
            "n_repos": int(self.n_repos),
            "n_strata": int(self.n_strata),
            "n_twin_grps": int(self.n_twin_grps),
            "tot_eff_B": round(tot_eff / 1e9, 4),
            "exp_kept_B": round(exp_kept / 1e9, 4),
            "top_strata_share": top_strata,
        }

    def sample_epoch_indices(self, epoch: int) -> np.ndarray:
        """Golden-Ratio Antithetic Systematic PPS sampling for `epoch` with twin rotation."""
        p_inc = self._p_inc_for_epoch(epoch)
        keep = np.zeros(self.N, dtype=bool)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if p_inc[i] > 0.0:
                by_repo[int(self.repo_ids[i])].append(i)
        for rid, grp in by_repo.items():
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            if float(p_inc[grp[0]]) >= 0.999:
                keep[grp[0]] = True
                rem = grp[1:]
            else:
                rem = grp
            if rem:
                r_idxs = np.asarray(rem, dtype=np.int64)
                cc = np.cumsum(p_inc[r_idxs].astype(np.float64))
                cp = np.empty_like(cc)
                cp[0] = 0.0
                cp[1:] = cc[:-1]
                u = (self.repo_u0[rid] + float(epoch) * self.PHI) % 1.0
                hit = np.floor(u + cc) > np.floor(u + cp)
                keep[r_idxs[hit]] = True
        return np.flatnonzero(keep)


# --------------------------------------------------------- Jittered Multi-Window FFD + 5:1 Attention-Area StageLoader
def build_jittered_bins(
    offs: np.ndarray,
    T: int,
    sess_indices,
    sess_hashes: np.ndarray,
    ctx_warmup: int = 256,
    epoch: int = 0,
    seed: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions with epoch-jittered multi-window slicing (`ctx_warmup=256`)."""
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    rng = np.random.default_rng((int(seed), int(epoch), 7919))
    full_bins = []
    short_segs = []
    for s_idx in sess_indices:
        s_idx = int(s_idx)
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        n = shi - slo
        if n <= 0:
            continue
        if n <= T:
            if n == T:
                full_bins.append([(s_idx, slo, shi, 0)])
            else:
                short_segs.append((-n, s_idx, slo, shi, 0))
        else:
            # 1 rotating window per session per epoch, with random offset jitter up to +/- S//4 (sr-44)
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            w = (int(epoch) + hv) % n_win
            if w == 0:
                jit = int(rng.integers(0, min(S // 4, max(1, n - T)))) if epoch > 0 and n > T + 16 else 0
                full_bins.append([(s_idx, slo + jit, slo + jit + T, warm if jit > 0 else 0)])
            elif w == n_win - 1:
                jit = int(rng.integers(0, min(S // 4, max(1, n - T)))) if epoch > 0 and n > T + 16 else 0
                full_bins.append([(s_idx, shi - T - jit, shi - jit, warm)])
            else:
                base_lo = min(n - T, w * S)
                max_jit = min(S // 4, base_lo, max(0, (n - T) - base_lo))
                jit = int(rng.integers(-max_jit, max_jit + 1)) if max_jit > 0 else 0
                lo = base_lo + jit
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm if lo > 0 else 0)])

    short_segs.sort()
    packed_bins, heap = [], []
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


def compute_bin_costs(bins, T: int, sliding_window: int = 1024, full_ratio: int = 6) -> np.ndarray:
    """Exact 5:1 sliding:full causal attention-area cost per bin (`sr-56/3437c29` cached length lookup)."""
    cache = {}
    w_s = float(sliding_window)
    n_slide = float(full_ratio - 1)

    def _seg_area(L: int) -> float:
        v = cache.get(L)
        if v is not None:
            return v
        lf = float(L)
        full_a = 0.5 * lf * lf
        slide_a = full_a if L <= sliding_window else (w_s * lf - 0.5 * w_s * w_s)
        v = full_a + n_slide * slide_a
        cache[L] = v
        return v

    costs = np.empty(len(bins), dtype=np.float64)
    for i, segs in enumerate(bins):
        area = 0.0
        for _, a_lo, a_hi, _ in segs:
            area += _seg_area(a_hi - a_lo)
        costs[i] = area
    return costs


class StageLoader:
    """Background prefetching DDP loader with TM-SARS + Twin Rotation + Jittered FFD + Attention-Area Work Matching."""

    def __init__(
        self,
        toks: np.ndarray,
        cats: np.ndarray,
        offs: np.ndarray,
        plan: TMSARSTwinPlan,
        sess_hashes: np.ndarray,
        T: int,
        global_batch: int,
        rank: int,
        world: int,
        eos_id: int,
        ctx_warmup: int = 256,
        work_match_block: int = 64,
        sliding_window: int = 1024,
        seed: int = 0,
    ):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.plan = plan
        self.sess_hashes = sess_hashes
        self.T = int(T)
        self.B = int(global_batch)
        self.bl = max(1, self.B // max(1, world))
        self.rank = int(rank)
        self.world = int(world)
        self.eos_id = int(eos_id)
        self.ctx_warmup = int(ctx_warmup)
        self.wm_block = max(self.B, int(work_match_block))
        self.sliding_window = int(sliding_window)
        self.seed = int(seed)
        self.q = queue.Queue(maxsize=4)
        self._stop = threading.Event()
        self.epoch_ref = [0]
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        for _ in range(20):
            try:
                while True:
                    self.q.get_nowait()
            except queue.Empty:
                pass
            if not self._thread.is_alive():
                break
            self._thread.join(timeout=0.5)
        try:
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass

    def _build_epoch_order(self, epoch: int):
        idxs = self.plan.sample_epoch_indices(epoch)
        if len(idxs) == 0:
            idxs = np.arange(len(self.offs), dtype=np.int64)
        bins = build_jittered_bins(
            self.offs, self.T, idxs, self.sess_hashes,
            ctx_warmup=self.ctx_warmup, epoch=epoch, seed=self.seed,
        )
        costs = compute_bin_costs(bins, self.T, sliding_window=self.sliding_window)
        rng = np.random.default_rng((self.seed, epoch, 104729))
        perm = rng.permutation(len(bins))
        # Within each `wm_block` chunk, sort by exact attention cost so all 8 ranks execute matched work!
        ordered = []
        for i0 in range(0, len(perm), self.wm_block):
            blk = perm[i0:i0 + self.wm_block]
            blk_sorted = blk[np.argsort(costs[blk])]
            ordered.append(blk_sorted)
        if not ordered:
            return bins, np.zeros(0, dtype=np.int64)
        flat = np.concatenate(ordered)
        # Shuffle whole steps of size `B` so easy/hard steps interleave without skewing rank sync
        n_steps = len(flat) // self.B
        if n_steps == 0:
            rep = np.resize(flat, self.B)
            return bins, rep
        steps = flat[:n_steps * self.B].reshape(n_steps, self.B)
        steps = steps[rng.permutation(n_steps)]
        return bins, steps.reshape(-1)

    def _pack_window(self, segs):
        T = self.T
        ids = np.full(T, self.eos_id, dtype=np.int64)
        tgt = np.full(T, self.eos_id, dtype=np.int64)
        cat = np.zeros(T, dtype=np.uint8)
        valid = np.zeros(T, dtype=np.bool_)
        pos = 0
        for _, a_lo, a_hi, sf in segs:
            L = min(a_hi - a_lo, T - pos)
            if L <= 1:
                continue
            sl = self.toks[a_lo:a_lo + L]
            cl = self.cats[a_lo:a_lo + L]
            ids[pos:pos + L] = sl
            tgt[pos:pos + L - 1] = sl[1:]
            cat[pos:pos + L - 1] = cl[1:]
            # Valid prediction positions: skip `sf` warmup prefix and final EOS/boundary token
            v_lo = min(L - 1, max(0, int(sf) - 1))
            if L - 1 > v_lo:
                valid[pos + v_lo:pos + L - 1] = True
            pos += L
            if pos >= T:
                break
        return ids, tgt, cat, valid

    def _run(self):
        epoch = 0
        use_pin = torch.cuda.is_available()
        while not self._stop.is_set():
            self.epoch_ref[0] = epoch
            bins, order = self._build_epoch_order(epoch)
            n_steps = len(order) // self.B
            for s in range(n_steps):
                if self._stop.is_set():
                    return
                base = s * self.B + self.rank * self.bl
                id_rows, tgt_rows, cat_rows, val_rows = [], [], [], []
                for j in range(self.bl):
                    b_idx = int(order[base + j])
                    i_a, t_a, c_a, v_a = self._pack_window(bins[b_idx])
                    id_rows.append(i_a)
                    tgt_rows.append(t_a)
                    cat_rows.append(c_a)
                    val_rows.append(v_a)
                ids_t = torch.from_numpy(np.stack(id_rows))
                tgt_t = torch.from_numpy(np.concatenate(tgt_rows))
                cat_t = torch.from_numpy(np.concatenate(cat_rows))
                val_t = torch.from_numpy(np.concatenate(val_rows))
                cu, mx = M.doc_boundaries(ids_t, self.eos_id)
                ids_flat = ids_t.flatten()
                if use_pin:
                    item = (
                        ids_flat.pin_memory(), cu.pin_memory(), int(mx),
                        tgt_t.pin_memory(), cat_t.pin_memory(), val_t.pin_memory(), epoch,
                    )
                else:
                    item = (ids_flat, cu, int(mx), tgt_t, cat_t, val_t, epoch)
                while not self._stop.is_set():
                    try:
                        self.q.put(item, timeout=0.25)
                        break
                    except queue.Full:
                        continue
            epoch += 1

    def next(self, device):
        ids, cu, mx, tgt, cat, val, ep = self.q.get()
        nb = (torch.device(device).type == "cuda")
        return (
            ids.to(device, non_blocking=nb),
            cu.to(device, non_blocking=nb),
            mx,
            tgt.to(device, non_blocking=nb),
            cat.to(device, non_blocking=nb),
            val.to(device, non_blocking=nb),
            ep,
        )
