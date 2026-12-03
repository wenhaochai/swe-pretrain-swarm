"""Fast 8-rank setup: PyArrow `PackedDecodeMixin` + `AtomicThinkMixin` + `-I` `AsyncMetadataScanner`
+ repo-balanced `CopyTikTok` fitting + parallel retokenization & 9-category pre-tagging (`sr-25`).
"""
import codecs
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
import torch.distributed as dist

import model as M

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    _HAS_PA = True
except Exception:
    pa = None
    pc = None
    _HAS_PA = False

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

_META_WORKER_CODE = r"""
import json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s, max_lines = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    # 1. C++ Arrow gzip stream (~73 MB/s, ~2.9x faster than single-threaded /usr/bin/gzip)
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(4194304)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    # 2. Native pigz / gzip fallback
    gz_bin = shutil.which("pigz") or shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(4194304)
                if not buf:
                    break
                yield buf
            return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    # 3. Pure stdlib zlib fallback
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

def emit_json_line(line_bytes):
    d = json.loads(line_bytes)
    rv = d.get("resolved")
    rvi = -1 if rv is None else int(bool(rv))
    rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
    ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
    rows.append(f"{rvi}\t{rk}\t{ik}\n")

mode = None  # None -> detect on first line, "fast" -> 1024B header scan, "json" -> full line parse
need_hdr = True
hdr_buf = bytearray()
line_buf = bytearray()

for chunk in iter_chunks(path):
    if time.perf_counter() - t0 > timeout_s:
        sys.exit(3)
    pos = 0
    clen = len(chunk)
    if mode is None:
        nl = chunk.find(b"\n", pos)
        if nl < 0:
            line_buf.extend(chunk[pos:])
            if len(line_buf) > 262144:
                t_idx = line_buf.find(b'"text":')
                if t_idx < 0:
                    t_idx = line_buf.find(b'"messages":')
                hdr1 = bytes(line_buf[:t_idx] if (0 < t_idx <= 1024) else line_buf[:1024])
                fast_ok = (
                    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
                    and (t_idx < 0 or t_idx <= 1024)
                )
                if fast_ok:
                    mode = "fast"
                    hdr_buf.extend(line_buf[:1024])
                    line_buf.clear()
                    need_hdr = (len(hdr_buf) < 1024)
                else:
                    mode = "json"
            continue
        line_buf.extend(chunk[pos:nl])
        t_idx = line_buf.find(b'"text":')
        if t_idx < 0:
            t_idx = line_buf.find(b'"messages":')
        hdr1 = bytes(line_buf[:t_idx] if (0 < t_idx <= 1024) else line_buf[:1024])
        fast_ok = (
            (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
            and (t_idx < 0 or t_idx <= 1024)
        )
        if fast_ok:
            mode = "fast"
            if line_buf:
                emit_hdr(bytes(line_buf[:1024]))
            line_buf.clear()
            need_hdr = True
        else:
            mode = "json"
            if line_buf:
                emit_json_line(line_buf)
            line_buf.clear()
        pos = nl + 1
        if 0 < max_lines <= len(rows):
            break

    if mode == "fast":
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
                    if 0 < max_lines <= len(rows):
                        break
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 1024 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    # Keep need_hdr=True whenever <1024B accumulated across chunk boundary!
                    need_hdr = (len(hdr_buf) < 1024)
                    break
            else:
                nl = chunk.find(b"\n", pos)
                if nl >= 0:
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    if 0 < max_lines <= len(rows):
                        break
                    pos = nl + 1
                    need_hdr = True
                else:
                    break
    elif mode == "json":
        while pos < clen:
            nl = chunk.find(b"\n", pos)
            if nl < 0:
                line_buf.extend(chunk[pos:])
                break
            line_buf.extend(chunk[pos:nl])
            if line_buf:
                emit_json_line(line_buf)
                line_buf.clear()
                if 0 < max_lines <= len(rows):
                    break
            pos = nl + 1
    if 0 < max_lines <= len(rows):
        break

if mode == "fast" and hdr_buf and (max_lines <= 0 or len(rows) < max_lines):
    emit_hdr(bytes(hdr_buf))
elif mode in ("json", None) and line_buf and (max_lines <= 0 or len(rows) < max_lines):
    emit_json_line(line_buf)

if not rows:
    sys.exit(2)

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    """Rank-0 isolated (`python3 -I`) streaming metadata scanner overlapped with BPE fit & retokenization."""

    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 90.0, max_lines: int = 0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.max_lines = int(max_lines) if int(max_lines) > 0 else int(expected_n)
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
                [
                    sys.executable, "-I", "-c", _META_WORKER_CODE,
                    path, self._tmp_path, str(self.timeout_s), str(self.max_lines),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def _find_source(self):
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                return p
        return None

    def try_join(self, max_wait_s: float = 12.0, force_kill: bool = True):
        if self._proc is None:
            self.elapsed_s = time.perf_counter() - self._t0
            return self.result, self.elapsed_s, self.error
        try:
            wait_t = max(0.05, float(max_wait_s))
            try:
                _, err_b = self._proc.communicate(timeout=wait_t)
            except subprocess.TimeoutExpired:
                if not force_kill:
                    return None, time.perf_counter() - self._t0, "running"
                self._proc.kill()
                self._proc.wait()
                self._proc = None
                self.error = f"timeout>{wait_t:.1f}s"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error

            target_n = min(self.expected_n, self.max_lines)
            res_arr = np.full(target_n, -1, dtype=np.int8)
            repos = [""] * target_n
            insts = [""] * target_n
            n_read = 0
            with open(self._tmp_path, "r", encoding="utf-8") as f:
                for line in f:
                    if n_read >= target_n:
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
            if n_read < target_n:
                self.error = f"count_mismatch:{n_read}<{target_n}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts)
            self.elapsed_s = time.perf_counter() - self._t0
            self.cleanup_tmp()
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = str(exc)
            self.cleanup_tmp()
            return None, time.perf_counter() - self._t0, self.error

    def join(self, max_wait_s: float = 15.0):
        return self.try_join(max_wait_s=max_wait_s, force_kill=True)

    def cleanup_tmp(self):
        if self._tmp_path and os.path.exists(self._tmp_path):
            try:
                os.unlink(self._tmp_path)
            except OSError:
                pass
            self._tmp_path = None

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        self.cleanup_tmp()


def extract_repo_fallbacks(src_toks, src_offs: np.ndarray, src_dec, doc_indices: np.ndarray) -> list:
    """Fast (~0.4s) zero-gzip fallback repository extractor from post-system prompt slices in `tokens.bin`."""
    out = [""] * len(doc_indices)
    for k, raw_i in enumerate(doc_indices):
        idx = int(raw_i)
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        if shi - slo <= 4:
            continue
        hi = min(shi, slo + 1024)
        txt, _, _ = src_dec.decode_body(src_toks, slo, hi)
        if not txt:
            continue
        eot_pos = txt.find("<|eot_id|>")
        scan = txt[eot_pos + 10 : eot_pos + 16384] if 0 <= eot_pos < 8192 else txt[:16384]
        c = collections.Counter()
        for m in _RE_REPO_PATH_STR.finditer(scan):
            nm = m.group(1).lower()
            if nm not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
                c[nm] += 1
        if c:
            out[k] = f"path:{c.most_common(1)[0][0]}"
    return out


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
    """Zero-loop PyArrow `pc.take` packed byte decoder (`PackedDecodeMixin`) with pure-Python fallback."""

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
        self.pa_pb = pa.array(pb, type=pa.binary()) if _HAS_PA else None
        self.bos_id = spec_s.get("<|begin_of_text|>", M.BOS_ID)
        self.eos_id = spec_s.get("<|end_of_text|>", M.EOS_ID)
        self.eot_id = spec_s.get("<|eot_id|>", None)
        self.added_contents = [t["content"] for t in added]

    def decode_body(self, toks, slo: int, shi: int):
        has_bos = (shi > slo) and (int(toks[slo]) == self.bos_id)
        has_eos = (shi > slo + int(has_bos)) and (int(toks[shi - 1]) == self.eos_id)
        lo = slo + int(has_bos)
        hi = shi - int(has_eos)
        if hi <= lo:
            return "", has_bos, has_eos
        if self.pa_pb is not None:
            sl = np.asarray(toks[lo:hi])
            packed = pc.take(self.pa_pb, pa.array(sl, from_pandas=False))
            if isinstance(packed, pa.ChunkedArray):
                packed = packed.combine_chunks()
            buf = packed.buffers()[2]
            if buf is None or len(packed) == 0:
                return "", has_bos, has_eos
            offs_buf = np.frombuffer(
                packed.buffers()[1], dtype=np.int32, count=len(packed) + 1, offset=packed.offset * 4
            )
            b0, b1 = int(offs_buf[0]), int(offs_buf[-1])
            text = codecs.decode(memoryview(buf)[b0:b1], "utf-8", "replace") if b1 > b0 else ""
            return text, has_bos, has_eos
        raw_b = b"".join(map(self.pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?!(?:tmp|var|usr|bin|etc|opt|lib|lib64|dev|proc|sys|run|sbin|root|venv|conda)(?=/))(?:home/[^/\s\"']+|[a-z][a-z0-9_-]{1,23})/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _extract_repo_hash_str(s: str) -> int:
    scan = s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    h = int.from_bytes(hashlib.blake2b(c.most_common(1)[0][0].encode("utf-8"), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
    sys_body_macros: int = 4,
    extra_dir: str = "",
) -> M.CopyTikTok:
    """Fits a lossless `IsoHomoCopy` BPE tokenizer strictly on `--data/train` (+ dynamic `extra/` system macros)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_avail = len(src_offs)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = rng.choice(n_avail, size=cand_n, replace=False).tolist()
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

    sys_bodies = []
    if int(sys_body_macros) > 0 and n_avail > 0:
        sys_open = M._SYS_OPEN
        eot_str = M._EOT_STR
        bos_str = M._BOS_STR
        sys_counts = collections.Counter()
        scan_idxs = np.linspace(0, n_avail - 1, min(n_avail, 1024), dtype=np.int64)
        for idx in scan_idxs:
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            if shi - slo <= 4:
                continue
            head_s, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 4096))
            if not head_s:
                continue
            pos0 = len(bos_str) if head_s.startswith(bos_str) else 0
            if not head_s.startswith(sys_open, pos0):
                continue
            b0 = pos0 + len(sys_open)
            b1 = head_s.find(eot_str, b0)
            if b1 > b0:
                body = head_s[b0:b1]
                if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                    sys_counts[body] += 1
        sys_bodies = [b for b, cnt in sys_counts.most_common(int(sys_body_macros)) if cnt >= 4]
        if extra_dir and os.path.isdir(extra_dir) and len(sys_bodies) < int(sys_body_macros):
            seen_sb = set(sys_bodies)
            extra_sys_counts = collections.Counter()
            try:
                sub_names = sorted(os.listdir(extra_dir))
            except OSError:
                sub_names = []
            for sub_name in sub_names:
                gz_p = os.path.join(extra_dir, sub_name, "sessions.jsonl.gz")
                if not os.path.isfile(gz_p):
                    continue
                try:
                    with gzip.open(gz_p, "rb") as gf:
                        for _ in range(16):
                            ln = gf.readline()
                            if not ln:
                                break
                            try:
                                obj = json.loads(ln)
                            except Exception:
                                continue
                            txt = obj.get("text")
                            if not isinstance(txt, str) or len(txt) < 256:
                                continue
                            p0 = len(bos_str) if txt.startswith(bos_str) else 0
                            if not txt.startswith(sys_open, p0):
                                continue
                            eb0 = p0 + len(sys_open)
                            eb1 = txt.find(eot_str, eb0, eb0 + 36864)
                            if eb1 > eb0:
                                ebody = txt[eb0:eb1]
                                if (
                                    ebody not in seen_sb
                                    and 128 <= len(ebody) <= 32768
                                    and all(st not in ebody for st in specials)
                                ):
                                    extra_sys_counts[ebody] += 1
                except Exception:
                    continue
            rem_slots = max(0, int(sys_body_macros) - len(sys_bodies))
            for ebody, ecnt in extra_sys_counts.most_common(rem_slots):
                if ecnt >= 4 and ebody not in seen_sb:
                    sys_bodies.append(ebody)
                    seen_sb.add(ebody)

    chunks = []
    for s in texts:
        sc = s
        for sb in sys_bodies:
            if sb in sc:
                sc = sc.replace(sb, "\n")
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j:j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(sys_bodies))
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

    system_map = {}
    for sb in sys_bodies:
        system_map[sb] = nxt
        nxt += 1

    vocab_size = min(max(int(target_vocab), nxt), 65535)
    if nxt < int(target_vocab):
        vocab_size = min(int(target_vocab), ((nxt + 127) // 128) * 128)

    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
        system_bodies=system_map,
    )
    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.8) + (4 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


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
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap
    using zero-boxing `encode_to_u16` (`tiktoken._enc.encode_to_numpy`).
    """
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        try:
            if 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
                cal_mb_s = 0.0
            else:
                cal_n = min(n_total, 24)
                cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                cal_items = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1])) for i in cal_idx]
                cal_bytes = sum(len(s.encode("utf-8")) for s, _, _ in cal_items)
                tc0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=threads_per_rank) as ex_cal:
                    list(ex_cal.map(lambda it: ctok.encode_to_u16(it[0], prepend_bos=it[1], append_eos=it[2]), cal_items))
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))
            est_u16_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.3) if n_total else (1 << 20)
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)
            meta = [True, tmp_dir, int(n_use), float(cal_mb_s)]
        except BaseException as exc:
            traceback.print_exc()
            meta = [False, repr(exc), 0, 0.0]
    else:
        meta = [True, None, 0, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    if not meta[0]:
        raise RuntimeError(f"Rank-0 retok cal failed: {meta[1]}")
    tmp_dir, n_use, cal_mb_s = meta[1], int(meta[2]), float(meta[3])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64)
        if n_use < n_total
        else np.arange(n_total, dtype=np.int64)
    )
    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bs_enc = 96

    def _enc_item(it):
        return ctok.encode_to_u16(it[0], prepend_bos=it[1], append_eos=it[2])

    with open(shard_path, "wb") as f_sh, concurrent.futures.ThreadPoolExecutor(max_workers=threads_per_rank) as ex:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            items = [
                src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                for idx in batch_idx
            ]
            parts = list(ex.map(_enc_item, items))
            for arr in parts:
                my_lens.append(int(len(arr)))
            if parts:
                f_sh.write(np.concatenate(parts).tobytes())

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_path = os.path.join(tmp_dir, "merged.u16")

    if rank == 0:
        try:
            with open(merged_path, "wb") as f_m:
                f_m.truncate(total_toks * 2)
            trunc_ok = [True, ""]
        except BaseException as exc:
            traceback.print_exc()
            trunc_ok = [False, repr(exc)]
    else:
        trunc_ok = [True, ""]
    if use_ddp:
        dist.broadcast_object_list(trunc_ok, src=0)
    if not trunc_ok[0]:
        raise RuntimeError(f"Rank-0 merged.u16 truncate failed: {trunc_ok[1]}")

    byte_off = sum(shard_toks[:rank]) * 2
    if shard_toks[rank] > 0:
        fd_out = os.open(merged_path, os.O_WRONLY)
        try:
            with open(shard_path, "rb") as f_in:
                cur_off = byte_off
                while True:
                    buf = f_in.read(16 << 20)
                    if not buf:
                        break
                    os.pwrite(fd_out, buf, cur_off)
                    cur_off += len(buf)
        finally:
            os.close(fd_out)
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
    elapsed = time.perf_counter() - t0
    return new_toks, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


class ToolArgsTokenTagger:
    """Exact 9-category escape-aware prequential + hindsight copy-source tagger with `AtomicThinkMixin`."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.think_open_id = tok.token_to_id("<think>")
        self.think_close_id = tok.token_to_id("</think>")
        nl_enc = tok.encode("\n")
        self.nl_id = int(nl_enc[0]) if len(nl_enc) == 1 else -1
        self.slow_think = np.array([not p or (b"<" in p) for p in tok.pb], dtype=bool)
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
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
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    body_cat = loc_cat[:len(body_ids)]
                    fast_off = 0
                    if self.think_open_id is not None and self.think_close_id is not None and len(body_ids) >= 2:
                        t0_i = -1
                        if int(body_ids[0]) == self.think_open_id:
                            t0_i = 0
                        elif self.nl_id >= 0 and int(body_ids[0]) == self.nl_id and int(body_ids[1]) == self.think_open_id:
                            t0_i = 1
                        if t0_i >= 0:
                            cl_hits = np.flatnonzero(body_ids[t0_i + 1:] == self.think_close_id)
                            if len(cl_hits) > 0:
                                end_tok = t0_i + 1 + int(cl_hits[0])
                                if not self.slow_think[body_ids[t0_i + 1:end_tok]].any():
                                    v_th = pb_lens[body_ids[:end_tok + 1]] > 0
                                    body_cat[:end_tok + 1][v_th] = 3
                                    fast_off = end_tok + 1

                    tail_ids = body_ids[fast_off:]
                    if len(tail_ids) > 0:
                        b_raw = b"".join(map(pb.__getitem__, tail_ids.tolist()))
                        lens = pb_lens[tail_ids]
                        ends = np.cumsum(lens, dtype=np.int64)
                        last_b = ends - 1
                        valid_tok = lens > 0
                        pos = 0
                        if fast_off == 0:
                            if b_raw.startswith(b"\n"):
                                pos = 1
                            if b_raw.startswith(b"<think>", pos):
                                mt = THINK_B.match(b_raw, pos)
                                pos = mt.end() if mt else len(b_raw)
                            is_think = valid_tok & (last_b < pos)
                            body_cat[is_think] = 3

                        tail_cat = body_cat[fast_off:]
                        if b"<tool_call>" in b_raw[pos:]:
                            tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                            arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                            is_sc = valid_tok & (last_b >= pos)
                            if tc_spans:
                                ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                                te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                                jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                                is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                                tail_cat[is_tc] = 5
                            if arg_spans:
                                s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                                e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                                j = np.searchsorted(s_arr, last_b, side="right") - 1
                                is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                                tail_cat[is_arg] = 6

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

        w_lo = max(0, min(int(c_lo), n_ids))
        w_hi = max(w_lo, min(int(c_hi), n_ids))
        w_len = w_hi - w_lo
        arg_pos = np.flatnonzero(full_cat[w_lo:w_hi] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and w_len >= 2:
            ids64 = np.asarray(ids_no_eos[w_lo:w_hi], dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 24) | canon_ids[1:]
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

            first_q = np.full(U, w_len + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[w_lo + arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(w_len, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[w_lo:w_hi]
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
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        try:
            with open(cats_path, "wb") as f_c:
                f_c.truncate(total_toks)
            cats_ok = [True, ""]
        except BaseException as exc:
            traceback.print_exc()
            cats_ok = [False, repr(exc)]
    else:
        cats_ok = [True, ""]
    if use_ddp:
        dist.broadcast_object_list(cats_ok, src=0)
    if not cats_ok[0]:
        raise RuntimeError(f"Rank-0 merged_cats.u8 truncate failed: {cats_ok[1]}")

    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    if d1 > d0 and total_toks > 0:
        n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
        n_workers = max(1, min(6, n_cpu // max(1, world * 2)))
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            def _tag_doc_chunk(chunk_lo_hi):
                c_lo, c_hi = chunk_lo_hi
                parts = []
                byte_off = int(offs[c_lo, 0])
                for s_idx in range(c_lo, c_hi):
                    slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                    L = shi - slo
                    if L <= 0:
                        continue
                    has_eos = int(toks[shi - 1]) == eos_id
                    ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                    parts.append(tagger.tag_session_slice(ids_no_eos, 0, L))
                if parts:
                    os.pwrite(fd_out, np.concatenate(parts).tobytes(), byte_off)

            step_docs = 64
            chunks = [(k, min(d1, k + step_docs)) for k in range(d0, d1, step_docs)]
            if n_workers > 1 and len(chunks) > 1:
                with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex_t:
                    list(ex_t.map(_tag_doc_chunk, chunks))
            else:
                for ch in chunks:
                    _tag_doc_chunk(ch)
        finally:
            os.close(fd_out)

    if use_ddp:
        dist.barrier()
    cats_mmap = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mmap, round(time.perf_counter() - t0, 2)


def build_raw_jsonl_token_cache(split_dir: str, src_tok_path: str, out_cache_dir: str = None) -> str:
    """Fallback builder when `<split_dir>/tokens.bin` is absent: streams JSONL(.gz) text and writes `(tokens.bin, offsets.npy)`."""
    from tokenizers import Tokenizer

    if out_cache_dir is None:
        out_cache_dir = tempfile.mkdtemp(prefix="nanotb_src_tok_")
    os.makedirs(out_cache_dir, exist_ok=True)
    tok = Tokenizer.from_file(src_tok_path)
    bos_id = tok.token_to_id("<|begin_of_text|>")
    eos_id = tok.token_to_id("<|end_of_text|>")
    if bos_id is None:
        bos_id = M.BOS_ID
    if eos_id is None:
        eos_id = M.EOS_ID

    cand_files = []
    for fn in ("sessions.jsonl.gz", "sessions.jsonl", "traces.jsonl.gz", "traces.jsonl"):
        p = os.path.join(split_dir, fn)
        if os.path.isfile(p):
            cand_files = [p]
            break
    if not cand_files:
        cand_files = sorted(
            os.path.join(split_dir, fn)
            for fn in os.listdir(split_dir)
            if fn.endswith(".jsonl.gz") or fn.endswith(".jsonl")
        )
    if not cand_files:
        raise FileNotFoundError(f"Neither tokens.bin nor *.jsonl(.gz) found in {split_dir}")

    bin_path = os.path.join(out_cache_dir, "tokens.bin")
    offs_list = []
    cur = 0
    batch_texts = []

    def flush_batch(fp_out):
        nonlocal cur
        if not batch_texts:
            return
        encs = tok.encode_batch(batch_texts, add_special_tokens=False)
        chunks = []
        for enc in encs:
            ids = enc.ids
            if not ids or ids[0] != bos_id:
                ids = [bos_id] + list(ids)
            if ids[-1] != eos_id:
                ids = list(ids) + [eos_id]
            arr = np.asarray(ids, dtype=np.uint32)
            offs_list.append((cur, cur + len(arr)))
            cur += len(arr)
            chunks.append(arr)
        np.concatenate(chunks).tofile(fp_out)
        batch_texts.clear()

    with open(bin_path, "wb") as fp_out:
        for p in cand_files:
            op = gzip.open if p.endswith(".gz") else open
            with op(p, "rt", encoding="utf-8", errors="replace") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    txt = row.get("text")
                    if isinstance(txt, str) and txt:
                        batch_texts.append(txt)
                        if len(batch_texts) >= 256:
                            flush_batch(fp_out)
        flush_batch(fp_out)

    offs_arr = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2)
    np.save(os.path.join(out_cache_dir, "offsets.npy"), offs_arr)
    return out_cache_dir


def load_source_tokens(split_dir: str, src_tok_path: str = None):
    bin_p = os.path.join(split_dir, "tokens.bin")
    off_p = os.path.join(split_dir, "offsets.npy")
    if os.path.isfile(bin_p) and os.path.isfile(off_p):
        toks = np.memmap(bin_p, dtype=np.uint32, mode="r")
        off = np.load(off_p)
        return toks, off
    if src_tok_path is None:
        parent = os.path.dirname(os.path.abspath(split_dir))
        src_tok_path = M.resolve_tokenizer_path(
            os.path.join(parent, "tokenizer", "tokenizer.json"),
            os.path.join(parent, "tokenizer.json"),
            os.path.join(split_dir, "tokenizer.json"),
        )
    cache_dir = build_raw_jsonl_token_cache(split_dir, src_tok_path)
    toks = np.memmap(os.path.join(cache_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(cache_dir, "offsets.npy"))
    return toks, off


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    n_probe = min(len(offs), 64)
    counts = np.zeros(9, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=9)
    tot = max(1, int(counts.sum()))
    args_cnt = int(counts[6] + counts[7])
    w_tc_shell, w_reply, anneal_min = args.w_tc_shell, args.w_reply, args.anneal_min
    if args_cnt / tot < 0.002:
        if counts[5] > 0:
            w_tc_shell = args.w_args
        if counts[4] > 0:
            w_reply = args.w_args
        if args_cnt == 0:
            anneal_min = 1.0
    return counts, w_tc_shell, w_reply, anneal_min

