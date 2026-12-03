"""Group B (`sr-31`): Data Efficiency & Anti-Memorization Pure-Static Speedrun Trainer (`Rule 1` compliant).

Supports two execution modes (`--run_mode`):
  1. `8arm` (default for `[B][15m]`): 8-GPU parallel single-GPU (`world=1` per GPU) controlled Group B
     multi-epoch benchmark on `/data/train` with equal-token milestones (`1x`, `2x`, `4x` passes) AND
     equal-wall-time SWA comparison (`raw`, `chord_swa`, `sphere_swa`) + paired bootstrap 95% CIs across:
       - Arm0 (`ctrl_12L`): 12L x 768D pure-static baseline (`sr-35/exp04` + `sr-30/noptr` backbone)
       - Arm1 (`+B31-1a_RepoHill`): Smooth repo-dispersion uncopied token loss curve `w_univ(v)`
       - Arm2 (`+B31-1ab_Hill_LogitDebias`): `RepoHill` + static folded `RepoPrior-LogitDebias` (`0.0s` inf)
       - Arm3 (`+B31-2_Parcae_12p20v`): `12` physical layers looped `"2+2x8+2"` -> `20` logical visits
       - Arm4 (`ctrl_20L_unshared`): `20` physical unshared layers (fewer passes w/ larger model vs Arm0/Arm3)
       - Arm5 (`+B31-4a_BoundedRHO`): Strictly bounded (`<= 1.0`) online memorization-drop RHO (`0.02 ms/step`)
       - Arm6 (`+B31-4b_PairSymWD_SphereSWA`): Centered `emb_wd` + `PairSym-ScaleWD` + Frobenius-Sphere SWA
       - Arm7 (`+B31-Combo`): `Parcae "2+2x8+2"` + `RepoHill` + `RepoPrior-LogitDebias` + `PairSymWD` + `SphereSWA`
     Exports the winning pure-static checkpoint (`model.pt`, `config.json`, `custom_tok.json`) to `--out`.
  2. `ddp_full`: 8-GPU `world=8` ZeRO-1 DDP full-corpus `/data/train` pure-static trainer with any combination
     of winning Group B levers (`[B][15m]` confirmation, `[B][60m]`, and `[B][6h]`).

Strictly compliant with Rule 1 (`budget.json = {"test_time_adaptation": false}`, zero external retrieval/TTA modules,
100% stateless 32K causal LM) and zero eval-split access.
"""
import argparse
import atexit
import collections
import datetime
import gzip
import hashlib
import heapq
import json
import math
import gc
import multiprocessing
import os

# Cause N4 (`RECENT_FAILURES.md`, `nanotb/394`): Force per-rank JIT/Triton/Inductor tmpdir (`=`, NOT `setdefault`)
# BEFORE `import tempfile, torch` so Python/Triton/Inductor never cache a shared `/tmp` across 8 ranks.
_RANK_ENV = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
_RANK_JIT_TMPDIR = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_RANK_ENV}"
os.makedirs(_RANK_JIT_TMPDIR, exist_ok=True)
os.environ["TMPDIR"] = _RANK_JIT_TMPDIR
os.environ["TRITON_CACHE_DIR"] = os.path.join(_RANK_JIT_TMPDIR, "triton")
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(_RANK_JIT_TMPDIR, "inductor")
os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(_RANK_JIT_TMPDIR, "torch_ext")
for _sub_d in ("triton", "inductor", "torch_ext"):
    os.makedirs(os.path.join(_RANK_JIT_TMPDIR, _sub_d), exist_ok=True)

import queue
import re
import shutil
import subprocess
import sys
import tempfile

tempfile.tempdir = _RANK_JIT_TMPDIR
atexit.register(lambda _d=_RANK_JIT_TMPDIR: shutil.rmtree(_d, ignore_errors=True))

import threading
import time
import traceback
import zlib

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np
import torch
import torch._dynamo
import torch.distributed as dist
import torch.nn.functional as F

torch._dynamo.config.recompile_limit = 64

from nanotb import clock
from nanotb.bpb import LN2, plan as bpb_plan
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuda_kernels as CK
import lexical as LEX
import model as M
import optim_zero1 as OZ

_EMPTY_U32 = np.empty(0, dtype=np.uint32)

CANONICAL_SPECIALS = [
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|finetune_right_pad_id|>",
    "<|pad_id|>",
]

THINK_B = re.compile(rb"<think>.*?(?:</think>|\Z)", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb"<tool_call>\s*\{\s*\"name\"\s*:\s*\"[^\"]*\"\s*,\s*\"arguments\"\s*:\s*(.*?)\s*\}\s*</tool_call>",
    re.DOTALL,
)
_RE_REPO_LOC_STR = re.compile(
    r"(?:repository is located at|working directory[:\s]+|cd\s+)[`\"']?/(?:workspace|testbed|repo|app)/([A-Za-z0-9][A-Za-z0-9_.\-]{1,95})(?:[`\"'/\s,]|$)",
    re.IGNORECASE,
)
_RE_REPO_WS_VER_STR = re.compile(
    r"/(?:workspace|testbed)/([A-Za-z0-9][A-Za-z0-9_.\-]*__[A-Za-z0-9_.\-]+)(?:[`\"'/\s,]|$)"
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,95})(?:/|\b)"
)
_RE_STRIP_VER = re.compile(r"__[0-9][a-z0-9_.\-]*$")
_SKIP_DIR_NAMES = frozenset(
    ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda")
)
_FUSED_SETUP_CTX = None


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _canon_repo_key(raw: str) -> str:
    """Maps metadata `owner_repo` / `owner/repo` and path `owner__repo__1.0` to identical `owner_repo`."""
    if not raw:
        return ""
    s = raw.strip().lower()
    if s.startswith("path:"):
        s = s[5:]
    s = _RE_STRIP_VER.sub("", s)
    s = s.replace("/", "_")
    if "__" in s:
        s = re.sub(r"__+", "_", s)
    return s


def _is_holdout_repo(canon_rk: str, seed: int, mod: int = 16) -> bool:
    """Deterministic hash partition reserving ~1/16 (~215 repos) strictly unseen before BPE fit & training."""
    if not canon_rk:
        return False
    h = _hash64_nonzero(f"hold_v1:{int(seed)}:{canon_rk}".encode("utf-8"))
    return (h % max(4, int(mod))) == 0


def _extract_repo_canon_str(s: str) -> str:
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0 : u0 + 32768]
    m_loc = _RE_REPO_LOC_STR.search(scan) or _RE_REPO_WS_VER_STR.search(scan)
    if m_loc:
        return _canon_repo_key(m_loc.group(1))
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in _SKIP_DIR_NAMES:
            c[name] += 1
    if not c:
        return ""
    return _canon_repo_key(c.most_common(1)[0][0])


def _has_source_tokens(split_dir: str) -> bool:
    p_tok = os.path.join(split_dir, "tokens.bin")
    p_npy = os.path.join(split_dir, "offsets.npy")
    p_bin = os.path.join(split_dir, "offsets.bin")
    return os.path.isfile(p_tok) and (os.path.isfile(p_npy) or os.path.isfile(p_bin))


def _format_messages_fallback(msgs) -> str:
    parts = ["<|begin_of_text|>"]
    for m in msgs:
        role = str(m.get("role", "user"))
        content = str(m.get("content", ""))
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n{content}<|eot_id|>")
    return "".join(parts)


def _build_source_tokens_from_jsonl(split_dir: str, tok_src_path: str, out_cache_dir: str, max_docs: int = 0) -> str:
    """Dataset-agnostic raw JSONL/JSONL.gz tokenizer when `<split_dir>/tokens.bin` is absent (`--mode final`)."""
    from tokenizers import Tokenizer

    os.makedirs(out_cache_dir, exist_ok=True)
    tk = Tokenizer.from_file(tok_src_path)
    eos_id = tk.token_to_id("<|end_of_text|>")
    cand_files = []
    for preferred in ("sessions.jsonl.gz", "sessions.jsonl", "traces.jsonl.gz", "traces.jsonl"):
        pp = os.path.join(split_dir, preferred)
        if os.path.isfile(pp):
            cand_files = [pp]
            break
    if not cand_files:
        for fn in sorted(os.listdir(split_dir)):
            fp = os.path.join(split_dir, fn)
            if os.path.isfile(fp) and (fn.endswith(".jsonl") or fn.endswith(".jsonl.gz")):
                cand_files.append(fp)
    if not cand_files:
        raise FileNotFoundError(f"No tokens.bin or .jsonl/.jsonl.gz files found in {split_dir}")

    p_tok = os.path.join(out_cache_dir, "tokens.bin")
    p_npy = os.path.join(out_cache_dir, "offsets.npy")
    offs_list = []
    cur_off = 0
    n_seen = 0
    batch_texts = []

    def _flush_batch(f_bin):
        nonlocal cur_off
        if not batch_texts:
            return
        encs = tk.encode_batch_fast(batch_texts, add_special_tokens=False)
        chunks = []
        for enc in encs:
            ids = enc.ids
            if eos_id is not None and (not ids or ids[-1] != eos_id):
                arr = np.empty(len(ids) + 1, dtype=np.uint32)
                if ids:
                    arr[:-1] = np.asarray(ids, dtype=np.uint32)
                arr[-1] = int(eos_id)
            else:
                arr = np.asarray(ids, dtype=np.uint32)
            nxt = cur_off + int(len(arr))
            offs_list.append((cur_off, nxt))
            cur_off = nxt
            chunks.append(arr)
        if chunks:
            np.concatenate(chunks).tofile(f_bin)
        batch_texts.clear()

    with open(p_tok, "wb") as f_bin:
        for fp in cand_files:
            op_fn = gzip.open if fp.endswith(".gz") else open
            with op_fn(fp, "rt", encoding="utf-8", errors="replace") as f_in:
                for line in f_in:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    txt = obj.get("text")
                    if not isinstance(txt, str):
                        msgs = obj.get("messages")
                        if isinstance(msgs, list):
                            txt = _format_messages_fallback(msgs)
                    if not txt:
                        continue
                    batch_texts.append(txt)
                    n_seen += 1
                    if len(batch_texts) >= 256:
                        _flush_batch(f_bin)
                    if max_docs > 0 and n_seen >= max_docs:
                        break
            if max_docs > 0 and n_seen >= max_docs:
                break
        _flush_batch(f_bin)

    offs_arr = np.asarray(offs_list, dtype=np.int64).reshape(-1, 2) if offs_list else np.zeros((0, 2), dtype=np.int64)
    np.save(p_npy, offs_arr)
    return out_cache_dir


def load_source_tokens(split_dir: str):
    p_tok = os.path.join(split_dir, "tokens.bin")
    p_npy = os.path.join(split_dir, "offsets.npy")
    if os.path.isfile(p_npy):
        offs = np.load(p_npy)
    else:
        offs = np.fromfile(os.path.join(split_dir, "offsets.bin"), dtype=np.int64).reshape(-1, 2)
    n_tok = int(offs[-1, 1]) if len(offs) > 0 else 0
    itemsize = os.path.getsize(p_tok) // max(1, n_tok) if n_tok > 0 else 4
    dt = np.uint32 if itemsize >= 4 else np.uint16
    toks = np.memmap(p_tok, dtype=dt, mode="r", shape=(n_tok,)) if n_tok > 0 else np.zeros((0,), dtype=np.uint32)
    return toks, offs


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


class PackedBytes:
    """Group D @sr-54 (`sr-54/decoder-corpus@f4d73f6b`): zero-Python-loop Arrow C++ byte gather."""

    def __init__(self, pieces):
        lens = np.fromiter((len(b) for b in pieces), dtype=np.int64, count=len(pieces))
        offs = np.empty(len(pieces) + 1, dtype=np.int64)
        offs[0] = 0
        np.cumsum(lens, out=offs[1:])
        raw = np.frombuffer(b"".join(pieces), dtype=np.uint8)
        self._pa_arr = None
        self._pa = None
        self._pc = None
        self._off_dtype = np.int32
        try:
            import pyarrow as pa
            import pyarrow.compute as pc

            if int(offs[-1]) < (1 << 31):
                self._off_dtype = np.int32
                self._pa_arr = pa.Array.from_buffers(
                    pa.binary(), len(pieces), [None, pa.py_buffer(offs.astype(np.int32)), pa.py_buffer(raw)]
                )
            else:
                self._off_dtype = np.int64
                self._pa_arr = pa.Array.from_buffers(
                    pa.large_binary(), len(pieces), [None, pa.py_buffer(offs), pa.py_buffer(raw)]
                )
            self._pa = pa
            self._pc = pc
        except Exception:
            self._pieces = list(pieces)

    def join(self, ids) -> bytes:
        arr = np.asarray(ids)
        n = int(arr.size)
        if n == 0:
            return b""
        if self._pa_arr is not None:
            taken = self._pc.take(self._pa_arr, self._pa.array(arr, from_pandas=False), boundscheck=False)
            b_offs = np.frombuffer(taken.buffers()[1], dtype=self._off_dtype)
            lo_b = int(b_offs[taken.offset])
            hi_b = int(b_offs[taken.offset + len(taken)])
            return memoryview(taken.buffers()[2])[lo_b:hi_b].tobytes()
        pieces = self._pieces
        return b"".join(pieces[int(i)] for i in arr.tolist())


def _first_end(toks, slo: int, hi: int, eot: int) -> int:
    """Group D @sr-54 (`sr-54/first-eot@d1270ef2`): 256-token chunked first-EOT scan."""
    for a in range(int(slo), int(hi), 256):
        b = min(int(hi), a + 256)
        m = np.flatnonzero(toks[a:b] == eot)
        if m.size:
            return a + int(m[0])
    return -1


class SourceDecoder:
    """Fast byte-exact decoder for source `tokens.bin` + `tokenizer.json` (100% dataset-agnostic)."""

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
        self.packed_pb = PackedBytes(pb)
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
        raw_b = self.packed_pb.join(toks[lo:hi])
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos

    def decode_session_text(self, toks, slo: int, shi: int) -> str:
        s_body, hb, _ = self.decode_body(toks, slo, shi)
        return ("<|begin_of_text|>" + s_body) if hb else s_body


# --------------- fast pyarrow-first streaming metadata scanner (1536B header + canonical repo keys)
_META_WORKER_CODE = r"""
import json, re, shutil, subprocess, sys, time, zlib

path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(file_path):
    try:
        import pyarrow as pa
        with pa.input_stream(file_path, compression="gzip", buffer_size=16777216) as s:
            while True:
                buf = s.read(16777216)
                if not buf:
                    break
                yield buf
        return
    except Exception:
        pass
    pigz_bin = shutil.which("pigz")
    if pigz_bin:
        p = subprocess.Popen([pigz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(8388608)
                if not buf:
                    break
                yield buf
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
    gz_bin = shutil.which("gzip")
    if gz_bin:
        p = subprocess.Popen([gz_bin, "-dc", file_path], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                buf = p.stdout.read(8388608)
                if not buf:
                    break
                yield buf
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout is not None:
                p.stdout.close()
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
hdr1 = bytes(first_line[:t_idx] if (0 < t_idx <= 2048) else first_line[:2048])
fast_ok = (
    (re_res.search(hdr1) is not None or re_repo.search(hdr1) is not None or re_repo2.search(hdr1) is not None)
    and (t_idx < 0 or t_idx <= 2048)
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
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(nl, pos + rem)])
                    if hdr_buf:
                        emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    pos = nl + 1
                    need_hdr = True
                else:
                    rem = 2048 - len(hdr_buf)
                    if rem > 0:
                        hdr_buf.extend(chunk[pos:min(clen, pos + rem)])
                    need_hdr = len(hdr_buf) < 2048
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

    def try_join(self, max_wait_s: float = 0.0, force_kill: bool = False):
        if self._proc is None:
            return self.result, self.elapsed_s, self.error
        if max_wait_s <= 0.0 and not force_kill and self._proc.poll() is None:
            return None, time.perf_counter() - self._t0, "running"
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
                self.error = f"timeout>{self.timeout_s:.0f}s"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            rc = self._proc.returncode
            self._proc = None
            if rc != 0:
                self.error = f"worker_rc={rc}:{(err_b or b'').decode('utf-8', 'ignore')[:160]}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error

            res_arr = np.full(self.expected_n, -1, dtype=np.int8)
            repos = [""] * self.expected_n
            raw_repos = [""] * self.expected_n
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
                        raw_repos[n_read] = parts[1].strip()
                        repos[n_read] = _canon_repo_key(parts[1])
                        insts[n_read] = parts[2]
                    n_read += 1
            if n_read != self.expected_n:
                self.error = f"count_mismatch:{n_read}!={self.expected_n}"
                self.cleanup_tmp()
                return None, time.perf_counter() - self._t0, self.error
            self.result = (res_arr, repos, insts, raw_repos)
            self.elapsed_s = time.perf_counter() - self._t0
            self.cleanup_tmp()
            return self.result, self.elapsed_s, None
        except Exception as exc:
            self._proc = None
            self.error = str(exc)
            self.cleanup_tmp()
            return None, time.perf_counter() - self._t0, self.error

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
    holdout_mod: int = 16,
    elig_indices: np.ndarray = None,
    macro_sys_bodies: int = 8,
    extra_dir: str = "",
    sys_macro_strip_bpe: bool = False,
) -> M.CopyTikTok:
    """Fits lossless IsoHomoCopyTikTok BPE + `@sr-53` cross-pool frequent system-body macro tokens (`0` subset hardcoding)."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    pool_arr = (
        np.asarray(elig_indices, dtype=np.int64)
        if (elig_indices is not None and len(elig_indices) > 0)
        else np.arange(len(src_offs), dtype=np.int64)
    )
    n_avail = len(pool_arr)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2.3)))
    if cand_n < n_avail:
        cand_idxs = [int(ci) for ci in rng.choice(pool_arr, size=cand_n, replace=False)]
    else:
        cand_idxs = [int(ci) for ci in pool_arr]
        rng.shuffle(cand_idxs)

    texts = []
    head_samples = []
    sys_body_counts = collections.Counter()
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        s_head, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 6144))
        rk_head = _extract_repo_canon_str(s_head)
        if rk_head and _is_holdout_repo(rk_head, seed, holdout_mod):
            continue
        if int(macro_sys_bodies) > 0 and s_head.startswith(M.SYSTEM_HEADER):
            end_sys = s_head.find("<|eot_id|>", len(M.SYSTEM_HEADER))
            if end_sys >= 0:
                body_sys = s_head[len(M.SYSTEM_HEADER) : end_sys]
                if 128 <= len(body_sys) <= 32768:
                    sys_body_counts[body_sys] += 1
                    if len(head_samples) < 8:
                        head_samples.append(s_head)
        if L <= sl_toks:
            s = s_head if shi <= slo + 6144 else src_dec.decode_body(src_toks, slo, shi)[0]
        elif k_i % 20 == 0:
            s = src_dec.decode_body(src_toks, slo, slo + sl_toks)[0]
        else:
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                fe_h = _first_end(src_toks, slo, h_end, src_dec.eot_id)
                sys_end = (fe_h - slo + 1) if fe_h >= 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            s, _, _ = src_dec.decode_body(src_toks, slo + off_s, slo + off_s + sl_toks)
        if not s:
            continue
        if not rk_head or rk_head not in seen_repos:
            if rk_head:
                seen_repos.add(rk_head)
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
    if not texts:
        for idx in range(min(32, n_avail)):
            s, _, _ = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
            if s:
                texts.append(s)

    if int(macro_sys_bodies) > 0 and extra_dir and os.path.isdir(extra_dir):
        seen_ex_sys = set()
        for sub_d in sorted(os.listdir(extra_dir)):
            gz_ex = os.path.join(extra_dir, sub_d, "sessions.jsonl.gz")
            if not os.path.isfile(gz_ex):
                continue
            try:
                n_read_ex = 0
                with gzip.open(gz_ex, "rb") as f_ex:
                    for raw_ex in f_ex:
                        n_read_ex += 1
                        if n_read_ex > 24:
                            break
                        try:
                            d_ex = json.loads(raw_ex)
                        except Exception:
                            continue
                        txt_ex = d_ex.get("text", "")
                        if not isinstance(txt_ex, str) or "<think>" not in txt_ex:
                            continue
                        if txt_ex.startswith("<|begin_of_text|>"):
                            txt_ex = txt_ex[17:]
                        if not txt_ex.startswith(M.SYSTEM_HEADER):
                            continue
                        t_names_ex = _TC_NAME_RE.findall(txt_ex[:32768])
                        if t_names_ex and any(tn not in _ALLOWED_EXTRA_TOOLS for tn in t_names_ex):
                            break
                        end_ex = txt_ex.find("<|eot_id|>", len(M.SYSTEM_HEADER))
                        if end_ex >= 0:
                            b_ex = txt_ex[len(M.SYSTEM_HEADER) : end_ex]
                            if 128 <= len(b_ex) <= 32768:
                                sys_body_counts[b_ex] += 1
                                if b_ex not in seen_ex_sys and len(head_samples) < 16:
                                    seen_ex_sys.add(b_ex)
                                    head_samples.append(txt_ex[: min(len(txt_ex), end_ex + 512)])
            except Exception:
                continue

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
                span = s[p0 : p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    if int(macro_sys_bodies) > 0 and M.SYSTEM_HEADER not in specials:
        specials.append(M.SYSTEM_HEADER)
    special_set = set(specials)
    sample_join = "\n".join(texts[: min(48, len(texts))])
    for content in src_dec.added_contents:
        if content not in special_set and len(content) >= 3 and content in sample_join:
            specials.append(content)
            special_set.add(content)
            if len(specials) >= 64:
                break

    picked_sys_bodies = []
    if int(macro_sys_bodies) > 0 and sys_body_counts:
        for body_s, cnt_s in sys_body_counts.most_common():
            if cnt_s < 4:
                break
            if all(st not in body_s for st in specials):
                picked_sys_bodies.append(body_s)
                if len(picked_sys_bodies) >= int(macro_sys_bodies):
                    break

    chunks = []
    for s in texts:
        sc = s
        if sys_macro_strip_bpe and picked_sys_bodies and sc.startswith(M.SYSTEM_HEADER):
            e_sys = sc.find("<|eot_id|>", len(M.SYSTEM_HEADER))
            if e_sys >= 0 and sc[len(M.SYSTEM_HEADER) : e_sys] in picked_sys_bodies:
                sc = sc[e_sys:]
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\n")
        for j in range(0, len(sc), 4096):
            chunks.append(sc[j : j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(picked_sys_bodies))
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

    system_bodies_map = {}
    for body_s in picked_sys_bodies:
        system_bodies_map[body_s] = nxt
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
        system_bodies=system_bodies_map,
    )
    check_samples = (
        list(texts[: min(8, len(texts))])
        + list(head_samples[:4])
        + [f"<|begin_of_text|>{M.SYSTEM_HEADER}{b}<|eot_id|>ok" for b in picked_sys_bodies]
    )
    for s in check_samples:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if len(offs) > 0:
            assert int(offs[0][0]) == 0 and int(offs[-1][1]) == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


class ToolArgsTokenTagger:
    """Exact 9-category escape-aware prequential (`6:synth` vs `7:copy`) + hindsight `8:copy_src` tagger."""

    def __init__(self, tok: M.CopyTikTok, mask_empty_args: bool = False):
        self.pb = tok.pb
        self.mask_empty_args = bool(mask_empty_args)
        self.packed_pb = PackedBytes(tok.pb)
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.sys_hdr_id = tok.token_to_id(M.SYSTEM_HEADER)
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

        if self.sys_hdr_id is not None:
            sh_positions = np.flatnonzero((ids_no_eos == self.sh_id) | (ids_no_eos == self.sys_hdr_id))
        else:
            sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        packed_pb = self.packed_pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        sys_hdr_id = self.sys_hdr_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            is_macro_sys = sys_hdr_id is not None and ids_no_eos[p] == sys_hdr_id
            if not is_macro_sys and self._match_role(ids_no_eos, p, self.asst_ids, eh):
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
                    b_raw = packed_pb.join(body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        idx_close = b_raw.find(b"</think>", pos + 7)
                        pos = (idx_close + 8) if idx_close >= 0 else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
                    body_cat[valid_tok & (last_b < pos)] = 3
                    if b_raw.find(b"<tool_call>", pos) >= 0:
                        tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                        if self.mask_empty_args:
                            arg_spans = [
                                (m.start(1), m.end(1))
                                for m in ARGS_B.finditer(b_raw, pos)
                                if b_raw[m.start(1) : m.end(1)].strip() != b"{}"
                            ]
                        else:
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
                full_cat[c_start : q + 1] = loc_cat
            elif not is_macro_sys and self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2
            elif is_macro_sys or self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = (p + 1) if is_macro_sys else (p + 2 + len(self.sys_ids))
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 1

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


def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    sh_positions = np.flatnonzero(head == tagger.sh_id)
    for p in sh_positions:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def _compute_doc_hashes_arr(arr: np.ndarray, tagger):
    n = len(arr)
    if n == 0:
        return np.uint64(1), np.uint64(1)
    head = arr[: min(n, 4096)]
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and n > 4096:
        head = arr[: min(n, 32768)]
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eot_id = getattr(tagger, "eot_id", None)
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = (
                int(eots[1]) + 1
                if len(eots) >= 2
                else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
            )
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u : min(len(head), end_u + 1024)] if end_u < len(head) else head[: min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return np.uint64(ph), np.uint64(sh)


def _fused_worker_pass1(task):
    w_id, lo_i, hi_i = task
    src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir = _FUSED_SETUP_CTX
    n_docs = max(0, hi_i - lo_i)
    lens = np.empty(n_docs, dtype=np.int64)
    phs = np.empty(n_docs, dtype=np.uint64)
    shs = np.empty(n_docs, dtype=np.uint64)
    repo_fbs = [""] * n_docs
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    bos_id, eos_id = ctok.bos_id, ctok.eos_id

    tok_buf, cat_buf = [], []
    buf_toks = 0
    with open(tok_sh_path, "wb") as f_tok, open(cat_sh_path, "wb") as f_cat:
        for k_loc, g_idx in enumerate(range(lo_i, hi_i)):
            src_idx = int(doc_indices[g_idx])
            slo, shi = int(src_offs[src_idx, 0]), int(src_offs[src_idx, 1])
            s, hb, he = src_dec.decode_body(src_toks, slo, shi)
            repo_fbs[k_loc] = _extract_repo_canon_str(s) if s else ""
            ids_body = ctok.encode_array(s) if s else _EMPTY_U32
            n_body = int(ids_body.size)
            n_i = n_body + int(hb) + int(he)
            arr = np.empty(n_i, dtype=np.uint16)
            p_w = 0
            if hb:
                arr[0] = bos_id
                p_w = 1
            if n_body:
                arr[p_w : p_w + n_body] = ids_body
                p_w += n_body
            if he:
                arr[p_w] = eos_id

            ids_no_eos = np.asarray(arr[: n_i - int(he)], dtype=np.int64)
            c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
            ph, sh = _compute_doc_hashes_arr(arr, tagger)

            lens[k_loc] = n_i
            phs[k_loc] = ph
            shs[k_loc] = sh
            tok_buf.append(arr)
            cat_buf.append(c_arr)
            buf_toks += n_i
            if buf_toks >= (4 << 20):
                f_tok.write(np.concatenate(tok_buf).tobytes())
                f_cat.write(np.concatenate(cat_buf).tobytes())
                tok_buf.clear()
                cat_buf.clear()
                buf_toks = 0
        if tok_buf:
            f_tok.write(np.concatenate(tok_buf).tobytes())
            f_cat.write(np.concatenate(cat_buf).tobytes())
    return w_id, lens, phs, shs, repo_fbs


def _fused_worker_merge(task):
    w_id, tok_off_elems, tok_len_elems, tmp_dir = task
    tok_sh_path = os.path.join(tmp_dir, f"tok_{w_id}.u16")
    cat_sh_path = os.path.join(tmp_dir, f"cat_{w_id}.u8")
    merged_u16 = os.path.join(tmp_dir, "merged.u16")
    merged_u8 = os.path.join(tmp_dir, "merged_cats.u8")
    if tok_len_elems > 0:
        fd_t = os.open(merged_u16, os.O_WRONLY)
        try:
            with open(tok_sh_path, "rb") as fi:
                cur = int(tok_off_elems) * 2
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_t, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_t)
        fd_c = os.open(merged_u8, os.O_WRONLY)
        try:
            with open(cat_sh_path, "rb") as fi:
                cur = int(tok_off_elems)
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_c)
    for p in (tok_sh_path, cat_sh_path):
        try:
            os.unlink(p)
        except OSError:
            pass
    return w_id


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


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


_RE_EXACT_WS_SLUG = re.compile(r"/(?:workspace|testbed|repo|app)/([A-Za-z0-9_.\-]+)")
_SUB10_SCAN_CTX = None


def _is_sub10_repo_key(rk: str) -> bool:
    return bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0")


def _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, doc_idx: int) -> str:
    """Extracts exact canonical OpenHands `repo_key` (`<owner>_<repo>`.lower()) from `tokens.bin` (@sr-17 #ae0513e)."""
    slo, shi = int(src_offs[doc_idx, 0]), int(src_offs[doc_idx, 1])
    if shi <= slo:
        return ""
    eot = src_dec.eot_id
    u_lo = slo
    if eot is not None:
        fe = _first_end(src_toks, slo, min(shi, slo + 8192), eot)
        if fe >= 0:
            u_lo = fe
    spans = [(u_lo, min(shi, u_lo + 640))]
    if shi > u_lo + 640:
        spans.append((u_lo + 640, min(shi, u_lo + 1800)))
    if shi > u_lo + 1800:
        spans.append((u_lo + 1800, min(shi, u_lo + 8192)))
    if u_lo > slo:
        spans.append((slo, u_lo))
    for a, b in spans:
        if b <= a:
            continue
        txt = src_dec.decode_body(src_toks, a, b)[0]
        for m in _RE_EXACT_WS_SLUG.finditer(txt):
            slug = m.group(1)
            if "__" in slug:
                parts = slug.split("__")
                if len(parts) >= 2 and parts[0] and parts[1]:
                    return f"{parts[0]}_{parts[1]}".lower()
    return ""


def _sub10_scan_worker(bounds):
    lo, hi = bounds
    src_toks, src_offs, src_dec = _SUB10_SCAN_CTX
    out = []
    for i in range(int(lo), int(hi)):
        rk = _extract_exact_repo_key_marin(src_toks, src_offs, src_dec, i)
        if _is_sub10_repo_key(rk):
            out.append(i)
    return out


def run_pre_cuda_fused_setup(args, rank: int, t_start_epoch: float):
    """Pre-CUDA 64-worker forked fused setup on rank 0 while ranks 1..7 sleep at 0% CPU."""
    global _FUSED_SETUP_CTX, _SUB10_SCAN_CTX
    cand_tr = os.path.join(args.data, "train")
    train_dir = cand_tr if os.path.isdir(cand_tr) else args.data
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), train_dir, args.data)
    src_dec = SourceDecoder(tok_src_path)
    ready_flag = os.path.join(args.out, "_setup_ready.json")
    has_pretok = _has_source_tokens(train_dir)
    if has_pretok:
        src_toks, src_offs = load_source_tokens(train_dir)
    else:
        src_toks, src_offs = None, None

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        if os.path.exists(ready_flag):
            try:
                os.unlink(ready_flag)
            except OSError:
                pass
        meta_scanner = None
        raw_src_tmp_dir = ""
        try:
            if not has_pretok:
                raw_src_tmp_dir = _pick_retok_dir(64 << 20, args.out)
                src_tok_dir = _build_source_tokens_from_jsonl(
                    train_dir, tok_src_path, raw_src_tmp_dir, max_docs=int(args.max_docs)
                )
                src_toks, src_offs = load_source_tokens(src_tok_dir)
            else:
                src_tok_dir = train_dir

            meta_scanner = (
                AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
                if int(args.max_docs) <= 0
                else None
            )

            n_raw_total = len(src_offs)
            n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
            n_workers = min(64, max(1, n_cpu - 2))

            # Rule 4 (`[B][15m-sub10]`): zero-blocking exact `sha1(repo_key).hexdigest().endswith('0')` filter from `tokens.bin`
            # Auto-disabled on `--mode final` or tiny/synthetic splits without matching OpenHands repo keys.
            sub10_scan_s = 0.0
            elig_arr = np.arange(n_raw_total, dtype=np.int64)
            sub10_active = False
            if bool(args.sub10_proxy) and args.mode != "final" and n_raw_total >= 64:
                t_s10 = time.perf_counter()
                s_workers = min(n_workers, max(1, n_raw_total // 32))
                s_bounds = np.linspace(0, n_raw_total, s_workers + 1, dtype=np.int64)
                s_tasks = [(int(s_bounds[k]), int(s_bounds[k + 1])) for k in range(s_workers)]
                _SUB10_SCAN_CTX = (src_toks, src_offs, src_dec)
                try:
                    if s_workers > 1:
                        mp_ctx_s = multiprocessing.get_context("fork")
                        with mp_ctx_s.Pool(processes=s_workers) as s_pool:
                            s_parts = s_pool.map(_sub10_scan_worker, s_tasks)
                    else:
                        s_parts = [_sub10_scan_worker(s_tasks[0])]
                finally:
                    _SUB10_SCAN_CTX = None
                matched_idx = np.array([idx for part in s_parts for idx in part], dtype=np.int64)
                sub10_scan_s = round(time.perf_counter() - t_s10, 2)
                if len(matched_idx) >= 8:
                    elig_arr = matched_idx
                    sub10_active = True
                    print(
                        f"[sub10_proxy] matched={len(elig_arr)}/{n_raw_total} "
                        f"({100.0 * len(elig_arr) / max(1, n_raw_total):.2f}%) in {sub10_scan_s:.2f}s",
                        flush=True,
                    )

            eff_holdout_mod = (
                min(int(args.holdout_mod), 10)
                if (sub10_active and int(args.holdout_mod) >= 10)
                else int(args.holdout_mod)
            )

            extra_tok_dir = (
                os.path.join(train_dir, "extra")
                if (str(getattr(args, "extra_specs", "")).strip() and float(getattr(args, "extra_max_frac", 0.0)) > 0.0)
                else ""
            )
            t_tok0 = time.perf_counter()
            ctok = fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=min(int(args.tok_fit_docs), max(32, len(elig_arr))),
                seed=args.seed,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
                holdout_mod=eff_holdout_mod,
                elig_indices=elig_arr,
                macro_sys_bodies=int(args.macro_sys_bodies),
                extra_dir=extra_tok_dir,
                sys_macro_strip_bpe=bool(getattr(args, "sys_macro_strip_bpe", 0)),
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0

            t_retok0 = time.perf_counter()
            tagger = ToolArgsTokenTagger(ctok)
            n_total = len(elig_arr)

            if int(args.max_docs) > 0:
                n_use = min(n_total, int(args.max_docs))
                cal_mb_s = 0.0
            elif 0 < args.max_steps <= 16 and args.seq_len < 8192:
                n_use = min(n_total, max(128, args.max_steps * max(8, args.batch) * 12))
                cal_mb_s = 0.0
            else:
                cal_n = min(n_total, 24)
                cal_pos = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
                cal_idx = elig_arr[cal_pos]
                cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
                cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
                tc0 = time.perf_counter()
                for s_cal in cal_texts:
                    ctok.encode(s_cal)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * n_workers * 0.72)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))

            doc_indices = (
                elig_arr[np.linspace(0, n_total - 1, n_use, dtype=np.int64)]
                if n_use < n_total
                else elig_arr.copy()
            )
            eff_workers = min(n_workers, max(1, len(doc_indices)))
            sel_src_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) > 0 else 0
            est_u16_bytes = max(1 << 20, int(sel_src_toks * 2.3))
            tmp_dir = _pick_retok_dir(est_u16_bytes, args.out)

            bounds = np.linspace(0, len(doc_indices), eff_workers + 1, dtype=np.int64)
            tasks_p1 = [(w_i, int(bounds[w_i]), int(bounds[w_i + 1])) for w_i in range(eff_workers)]
            _FUSED_SETUP_CTX = (src_toks, src_offs, src_dec, ctok, tagger, doc_indices, tmp_dir)
            try:
                if eff_workers > 1:
                    mp_ctx = multiprocessing.get_context("fork")
                    pool = mp_ctx.Pool(processes=eff_workers)
                    try:
                        res_p1 = pool.map(_fused_worker_pass1, tasks_p1)
                        res_p1.sort(key=lambda x: x[0])
                        sh_lens = [int(r[1].sum()) for r in res_p1]
                        total_toks = int(sum(sh_lens))
                        with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                            f_m16.truncate(total_toks * 2)
                        with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                            f_m8.truncate(total_toks)
                        sh_offs = np.cumsum([0] + sh_lens[:-1])
                        tasks_p2 = [(w_i, int(sh_offs[w_i]), sh_lens[w_i], tmp_dir) for w_i in range(eff_workers)]
                        pool.map(_fused_worker_merge, tasks_p2)
                    finally:
                        pool.close()
                        pool.join()
                else:
                    res_p1 = [_fused_worker_pass1(tasks_p1[0])]
                    total_toks = int(res_p1[0][1].sum())
                    with open(os.path.join(tmp_dir, "merged.u16"), "wb") as f_m16:
                        f_m16.truncate(total_toks * 2)
                    with open(os.path.join(tmp_dir, "merged_cats.u8"), "wb") as f_m8:
                        f_m8.truncate(total_toks)
                    _fused_worker_merge((0, 0, total_toks, tmp_dir))
            finally:
                _FUSED_SETUP_CTX = None

            flat_lens = np.concatenate([r[1] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.int64)
            prompt_hashes = np.concatenate([r[2] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint64)
            sess_hashes = np.concatenate([r[3] for r in res_p1]) if res_p1 else np.zeros(0, dtype=np.uint64)
            repo_fb_list = []
            for r in res_p1:
                repo_fb_list.extend(r[4])

            ends = np.cumsum(flat_lens)
            starts = np.empty_like(ends)
            if len(ends) > 0:
                starts[0] = 0
                if len(ends) > 1:
                    starts[1:] = ends[:-1]
            offs = np.stack([starts, ends], axis=1) if len(ends) > 0 else np.zeros((0, 2), dtype=np.int64)
            np.save(os.path.join(tmp_dir, "offs.npy"), offs)
            np.save(os.path.join(tmp_dir, "doc_indices.npy"), doc_indices)
            np.save(os.path.join(tmp_dir, "prompt_hashes.npy"), prompt_hashes)
            np.save(os.path.join(tmp_dir, "sess_hashes.npy"), sess_hashes)

            ready_info = {
                "ts": time.time(),
                "status": "ok",
                "train_dir": train_dir,
                "src_tok_dir": src_tok_dir,
                "raw_src_tmp_dir": raw_src_tmp_dir,
                "tmp_dir": tmp_dir,
                "total_toks": int(total_toks),
                "n_docs": int(len(offs)),
                "n_total_docs": int(n_total),
                "n_raw_total_docs": int(n_raw_total),
                "sub10_active": bool(sub10_active),
                "sub10_scan_s": sub10_scan_s,
                "eff_holdout_mod": int(eff_holdout_mod),
                "n_sys_bodies": len(ctok.system_bodies),
                "tok_fit_s": round(t_tok_fit, 2),
                "retok_s": round(time.perf_counter() - t_retok0, 2),
                "workers": int(eff_workers),
                "cal_mb_s_1c": round(cal_mb_s, 2),
            }
            tmp_flag = ready_flag + f".tmp.{os.getpid()}"
            with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                json.dump(ready_info, f_rf)
            os.replace(tmp_flag, ready_flag)
        except BaseException as exc:
            traceback.print_exc()
            if meta_scanner is not None:
                meta_scanner.close()
            if raw_src_tmp_dir and os.path.isdir(raw_src_tmp_dir):
                shutil.rmtree(raw_src_tmp_dir, ignore_errors=True)
            try:
                fail_info = {"ts": time.time(), "status": "failed", "error": repr(exc)}
                tmp_flag = ready_flag + f".tmp.{os.getpid()}"
                with open(tmp_flag, "w", encoding="utf-8") as f_rf:
                    json.dump(fail_info, f_rf)
                os.replace(tmp_flag, ready_flag)
            except Exception:
                pass
            raise
    else:
        meta_scanner = None
        repo_fb_list = None
        t_wait0 = time.perf_counter()
        ready_info = None
        while time.perf_counter() - t_wait0 < 420.0:
            if os.path.isfile(ready_flag):
                try:
                    with open(ready_flag, "r", encoding="utf-8") as f_rf:
                        cand_info = json.load(f_rf)
                    if float(cand_info.get("ts", 0.0)) >= t_start_epoch - 5.0:
                        ready_info = cand_info
                        break
                except Exception:
                    pass
            time.sleep(0.04)
        if ready_info is None:
            raise RuntimeError("Timed out waiting for rank-0 pre-CUDA setup (_setup_ready.json)")
        if ready_info.get("status") == "failed":
            raise RuntimeError(f"Rank-0 pre-CUDA setup failed: {ready_info.get('error')}")
        if not has_pretok:
            src_toks, src_offs = load_source_tokens(str(ready_info.get("src_tok_dir", train_dir)))
        tmp_dir = str(ready_info["tmp_dir"])
        total_toks = int(ready_info["total_toks"])
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        offs = np.load(os.path.join(tmp_dir, "offs.npy"))
        doc_indices = np.load(os.path.join(tmp_dir, "doc_indices.npy"))
        prompt_hashes = np.load(os.path.join(tmp_dir, "prompt_hashes.npy"))
        sess_hashes = np.load(os.path.join(tmp_dir, "sess_hashes.npy"))

    toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
    return (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    )


_EXTRA_WORKER_CTX = None


def _flush_extra_shard(
    out_dir: str,
    sub_name: str,
    sub_w: float,
    tier: int,
    seq_id: int,
    tok_chunks: list,
    cat_chunks: list,
    doc_lens: list,
):
    if not doc_lens:
        return 0
    flat_toks = np.concatenate(tok_chunks)
    flat_cats = np.concatenate(cat_chunks)
    lens_arr = np.asarray(doc_lens, dtype=np.int64)
    ends = np.cumsum(lens_arr)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs_arr = np.stack([starts, ends], axis=1)
    n_toks = int(len(flat_toks))
    base = os.path.join(out_dir, f"ex_{sub_name}_{seq_id:04d}")
    u16_p = base + ".u16"
    u8_p = base + ".u8"
    offs_p = base + ".offs.npy"
    meta_p = base + ".meta.json"
    with open(u16_p + ".tmp", "wb") as f16:
        f16.write(flat_toks.tobytes())
    os.replace(u16_p + ".tmp", u16_p)
    with open(u8_p + ".tmp", "wb") as f8:
        f8.write(flat_cats.tobytes())
    os.replace(u8_p + ".tmp", u8_p)
    with open(offs_p + ".tmp", "wb") as fo:
        np.save(fo, offs_arr)
    os.replace(offs_p + ".tmp", offs_p)
    meta_obj = {
        "key": f"{sub_name}:{seq_id:04d}",
        "sub": sub_name,
        "sub_w": float(sub_w),
        "tier": int(tier),
        "seq": int(seq_id),
        "u16": u16_p,
        "u8": u8_p,
        "offs": offs_p,
        "n_toks": n_toks,
        "n_docs": int(len(doc_lens)),
    }
    with open(meta_p + ".tmp", "w", encoding="utf-8") as fm:
        json.dump(meta_obj, fm)
    os.replace(meta_p + ".tmp", meta_p)
    tok_chunks.clear()
    cat_chunks.clear()
    doc_lens.clear()
    return n_toks


_JSON_TR_RE = re.compile(r"<tool_response>(\s*\{.*?\}\s*)</tool_response>", flags=re.S)
_TC_NAME_RE = re.compile(r"<tool_call>\s*\{\s*\"name\"\s*:\s*\"([^\"]+)\"", flags=re.S)
_TC_FULL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", flags=re.S)
_SYS_HDR_TAG = "<|start_header_id|>system<|end_header_id|>\n"
_EOT_TAG = "<|eot_id|>"
_TRANSDUCE_EXTRA_TOOLS = frozenset({"Bash", "Read", "Edit", "Write", "TodoWrite"})
_ALLOWED_EXTRA_TOOLS = (
    frozenset({"execute_bash", "bash", "str_replace_editor", "finish", "submit", "think"})
    | _TRANSDUCE_EXTRA_TOOLS
)
_TRUNC_OBS_MARKER = "\n[... Observation truncated due to length ...]\n"
_EMPTY_OH_RESP = "<tool_response>Your command ran successfully and did not produce any output.</tool_response>"
_LANG_ALIAS_MAP = {
    "py": "python",
    "python3": "python",
    "ts": "typescript",
    "tsx": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "node": "javascript",
    "golang": "go",
    "rs": "rust",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "rb": "ruby",
    "cs": "csharp",
    "c#": "csharp",
}


def _canon_lang(lang_raw: str) -> str:
    s = str(lang_raw or "").strip().lower()
    return _LANG_ALIAS_MAP.get(s, s)


def _unwrap_json_tool_resp(m) -> str:
    inner = m.group(1).strip()
    if inner.startswith("{") and ('"output"' in inner or '"output_head"' in inner):
        try:
            obj = json.loads(inner)
            out_s = obj.get("output")
            if isinstance(out_s, str):
                return "<tool_response>" + out_s + "</tool_response>"
            oh = obj.get("output_head")
            ot = obj.get("output_tail")
            if isinstance(oh, str) or isinstance(ot, str):
                body = (oh if isinstance(oh, str) else "") + _TRUNC_OBS_MARKER + (ot if isinstance(ot, str) else "")
                return "<tool_response>" + body + "</tool_response>"
        except Exception:
            pass
    return m.group(0)


def _normalize_extra_session(s: str, rk: str, canon_sys_body: str, known_sys_bodies: set) -> str:
    """100% content-detected schema & surface normalization to primary `/data/train` OpenHands format (`0` subset names)."""
    if canon_sys_body and s.startswith(_SYS_HDR_TAG):
        eot_i = s.find(_EOT_TAG, len(_SYS_HDR_TAG))
        if 0 < eot_i < 24000:
            cur_body = s[len(_SYS_HDR_TAG) : eot_i]
            if cur_body not in known_sys_bodies:
                s = _SYS_HDR_TAG + canon_sys_body + s[eot_i:]

    # Strip mini-SWE `<instructions># ... </instructions>` user boilerplate (preserving `<test_and_patch_integrity>`)
    if "\n<instructions>\n" in s:
        u_pos = s.find("<|start_header_id|>user<|end_header_id|>")
        u_eot = s.find(_EOT_TAG, u_pos) if u_pos >= 0 else -1
        lim = u_eot if u_eot > 0 else len(s)
        ins_i = s.find("\n<instructions>\n", 0, lim)
        if ins_i > 0:
            end_ins = s.find("</instructions>", ins_i, lim)
            if end_ins > ins_i:
                tpi_i = s.find("<test_and_patch_integrity>", ins_i, end_ins)
                if tpi_i > ins_i:
                    s = s[:ins_i] + "\n" + s[tpi_i:end_ins] + s[end_ins + len("</instructions>") :]
                else:
                    s = s[:ins_i] + s[end_ins + len("</instructions>") :]

    # Truncate synthetic empty terminal turns at FIRST occurrence (strips 2-step `submit{}` review checklist too!)
    for term_pat in (
        '<tool_call>\n{"name": "submit", "arguments": {}}',
        '<tool_call>{"name": "submit", "arguments": {}}',
        '<tool_call>\n{"name": "finish", "arguments": {}}',
        '<tool_call>{"name": "finish", "arguments": {}}',
        "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
    ):
        t_idx = s.find(term_pat)
        if t_idx > 128:
            turn_idx = s.rfind("<|start_header_id|>assistant<|end_header_id|>", 0, t_idx)
            if turn_idx > 128:
                s = s[:turn_idx]
            else:
                tc_idx = s.rfind("<tool_call>", 0, t_idx)
                s = s[:tc_idx] if tc_idx > 128 else s[:t_idx]

    ws_slug = (rk.replace("/", "__") if "/" in rk else rk.replace("_", "__", 1)) if rk else "repo"
    ws_dir = f"/workspace/{ws_slug}__1.0"
    if "<tool_response>OBSERVATION:\n" in s:
        s = s.replace("<tool_response>OBSERVATION:\n", "<tool_response>")
    if _EMPTY_OH_RESP in s:
        s = s.replace(
            _EMPTY_OH_RESP,
            f"<tool_response>[The command completed with exit code 0.]\n[Current working directory: {ws_dir}]</tool_response>",
        )
    if '"name": "bash", "arguments":' in s:
        s = s.replace('"name": "bash", "arguments":', '"name": "execute_bash", "arguments":')
    if (
        '"name": "Bash"' in s
        or '"name": "Read"' in s
        or '"name": "Edit"' in s
        or '"name": "Write"' in s
        or '"name": "TodoWrite"' in s
    ):
        def _transduce_tc(m_tc) -> str:
            try:
                obj = json.loads(m_tc.group(1))
                nm = obj.get("name")
                ag = obj.get("arguments")
                if not isinstance(ag, dict):
                    return m_tc.group(0)
                if nm == "Bash" and isinstance(ag.get("command"), str):
                    out = {"name": "execute_bash", "arguments": {"command": ag["command"]}}
                    return "<tool_call>\n" + json.dumps(out, ensure_ascii=False) + "\n</tool_call>"
                if nm == "Read" and isinstance(ag.get("file_path"), str):
                    a_out = {"command": "view", "path": ag["file_path"]}
                    off = ag.get("offset")
                    lim = ag.get("limit")
                    if isinstance(off, int) or isinstance(lim, int):
                        lo = max(1, int(off)) if isinstance(off, int) else 1
                        hi = (lo + max(1, int(lim)) - 1) if isinstance(lim, int) else -1
                        a_out["view_range"] = [lo, hi]
                    out = {"name": "str_replace_editor", "arguments": a_out}
                    return "<tool_call>\n" + json.dumps(out, ensure_ascii=False) + "\n</tool_call>"
                if (
                    nm == "Edit"
                    and isinstance(ag.get("file_path"), str)
                    and isinstance(ag.get("old_string"), str)
                    and isinstance(ag.get("new_string"), str)
                ):
                    a_out = {
                        "command": "str_replace",
                        "path": ag["file_path"],
                        "old_str": ag["old_string"],
                        "new_str": ag["new_string"],
                    }
                    out = {"name": "str_replace_editor", "arguments": a_out}
                    return "<tool_call>\n" + json.dumps(out, ensure_ascii=False) + "\n</tool_call>"
                if (
                    nm == "Write"
                    and isinstance(ag.get("file_path"), str)
                    and isinstance(ag.get("content"), str)
                ):
                    a_out = {
                        "command": "create",
                        "path": ag["file_path"],
                        "file_text": ag["content"],
                    }
                    out = {"name": "str_replace_editor", "arguments": a_out}
                    return "<tool_call>\n" + json.dumps(out, ensure_ascii=False) + "\n</tool_call>"
                if nm == "TodoWrite":
                    out = {"name": "think", "arguments": {"thought": json.dumps(ag.get("todos", []), ensure_ascii=False)}}
                    return "<tool_call>\n" + json.dumps(out, ensure_ascii=False) + "\n</tool_call>"
            except Exception:
                pass
            return m_tc.group(0)

        s = _TC_FULL_RE.sub(_transduce_tc, s)
    if "/testbed" in s:
        s = s.replace("/testbed", ws_dir)
    if "__" in ws_slug and f"/workspace/{ws_slug}" not in s:
        short_repo = ws_slug.split("__", 1)[1]
        if len(short_repo) >= 3 and f"/workspace/{short_repo}" in s:
            sys_eot = s.find(_EOT_TAG)
            cut_p = (sys_eot + len(_EOT_TAG)) if sys_eot >= 0 else 0
            tail_s = s[cut_p:]
            for sep_c in ("/", "`", '"', "'", "\n", " ", "]"):
                old_ws = f"/workspace/{short_repo}{sep_c}"
                if old_ws in tail_s:
                    tail_s = tail_s.replace(old_ws, f"{ws_dir}{sep_c}")
            s = s[:cut_p] + tail_s
    if "<tool_response>" in s and ('"output"' in s or '"output_head"' in s):
        s = _JSON_TR_RE.sub(_unwrap_json_tool_resp, s)
    return s


def _discover_extra_subsets(extra_dir: str, specs_str: str, only_resolved: bool, max_total_toks: int) -> list:
    """Zero-hardcoding runtime header probe (`~0.35s`) discovering `<think>` + OpenHands/bash-compatible `extra/` pools."""
    if not extra_dir or not os.path.isdir(extra_dir):
        return []
    spec_clean = str(specs_str).strip()
    if not spec_clean or spec_clean.lower() in ("none", "0", "off", "false"):
        return []
    if spec_clean.lower() == "auto":
        cand_names = sorted(
            d for d in os.listdir(extra_dir) if os.path.isfile(os.path.join(extra_dir, d, "sessions.jsonl.gz"))
        )
    else:
        cand_names = []
        for x in spec_clean.split(","):
            nm = x.strip()
            if nm and nm not in cand_names and os.path.isfile(os.path.join(extra_dir, nm, "sessions.jsonl.gz")):
                cand_names.append(nm)
    if not cand_names:
        return []

    probed = []
    for sub in cand_names:
        gz_p = os.path.join(extra_dir, sub, "sessions.jsonl.gz")
        try:
            gz_bytes = os.path.getsize(gz_p)
        except OSError:
            continue
        if gz_bytes <= 0:
            continue
        n_tot = res1 = think_n = tc_sess = nonpy_n = fin_emp = 0
        tool_set = set()
        bad_tools = 0
        try:
            with gzip.open(gz_p, "rb") as f_p:
                for raw in f_p:
                    n_tot += 1
                    try:
                        d = json.loads(raw)
                    except Exception:
                        continue
                    r_ok = (int(d.get("resolved", 0) or 0) == 1) if only_resolved else True
                    if r_ok:
                        res1 += 1
                        txt = str(d.get("text", "") or "")
                        if "<think>" in txt:
                            think_n += 1
                        t_names = _TC_NAME_RE.findall(txt)
                        if t_names:
                            tc_sess += 1
                            for tn in t_names:
                                tool_set.add(tn)
                                if tn not in _ALLOWED_EXTRA_TOOLS:
                                    bad_tools += 1
                        lang = _canon_lang(d.get("language", ""))
                        if lang and lang != "python":
                            nonpy_n += 1
                        if (
                            '<tool_call>\n{"name": "finish", "arguments": {}}' in txt
                            or '<tool_call>{"name": "finish", "arguments": {}}' in txt
                        ):
                            fin_emp += 1
                    if n_tot >= 64 and res1 >= 12:
                        break
                    if only_resolved and n_tot >= 32 and res1 == 0:
                        break
                    if n_tot >= 128:
                        break
        except Exception:
            continue

        min_res = 4 if n_tot >= 32 else 1
        if res1 < min_res:
            continue
        think_frac = float(think_n) / float(max(1, res1))
        if think_frac < 0.80 or tc_sess < max(1, res1 // 2) or bad_tools > 0:
            continue
        res1_frac = float(res1) / float(max(1, n_tot))
        nonpy_frac = float(nonpy_n) / float(max(1, res1))
        py_frac = 1.0 - nonpy_frac
        tot_toks_est = float(gz_bytes) * 0.88

        # Optional generic `stats.json` enrichment (falls back cleanly to header probe if absent; `0` subset hardcoding)
        stats_p = os.path.join(extra_dir, sub, "stats.json")
        if os.path.isfile(stats_p):
            try:
                with open(stats_p, "r", encoding="utf-8") as fst:
                    st_obj = json.load(fst)
                st_sess = int(st_obj.get("sessions", 0) or 0)
                st_toks = float(st_obj.get("tokens", 0) or 0.0)
                if st_toks > 0.0:
                    tot_toks_est = st_toks
                st_res = st_obj.get("resolved")
                if st_sess > 0 and isinstance(st_res, dict):
                    r1_c = int(st_res.get("1", 0) or st_res.get(1, 0) or 0)
                    res1_frac = max(0.01, min(1.0, float(r1_c) / float(st_sess)))
                elif st_sess > 0 and isinstance(st_res, (int, float)):
                    res1_frac = max(0.01, min(1.0, float(st_res) / float(st_sess)))
                st_langs = st_obj.get("languages")
                if isinstance(st_langs, dict) and st_langs:
                    py_c = 0
                    nonpy_c = 0
                    for lk, lv in st_langs.items():
                        cnt_l = max(0, int(lv or 0))
                        if _canon_lang(lk) == "python":
                            py_c += cnt_l
                        else:
                            nonpy_c += cnt_l
                    if (py_c + nonpy_c) > 0:
                        nonpy_frac = float(nonpy_c) / float(py_c + nonpy_c)
                        py_frac = 1.0 - nonpy_frac
            except Exception:
                pass

        fin_emp_frac = float(fin_emp) / float(max(1, res1))
        has_editor = "str_replace_editor" in tool_set
        has_submit = "submit" in tool_set
        has_transduced = bool(tool_set & _TRANSDUCE_EXTRA_TOOLS)
        if has_editor and (not has_submit) and fin_emp_frac < 0.50:
            tier = 0  # Exact canonical OpenHands (`execute_bash` + `str_replace_editor` + non-empty `finish`)
            sub_w = 1.25
        elif has_editor:
            tier = 1  # OpenHands requiring lightweight terminal/OBSERVATION normalization
            sub_w = 1.05
        elif has_transduced:
            tier = 1  # Structural `Read/Edit/Write/Bash` -> canonical OpenHands `str_replace_editor` + `execute_bash`
            sub_w = 0.90
        else:
            tier = 2  # Bash-only JSON `<tool_response>` trajectories
            sub_w = 0.72
        probed.append({
            "sub": sub,
            "gz_p": gz_p,
            "gz_bytes": gz_bytes,
            "tot_toks_est": tot_toks_est,
            "tier": tier,
            "sub_w": sub_w,
            "res1_frac": res1_frac,
            "nonpy_frac": nonpy_frac,
            "py_frac": py_frac,
            "fin_emp_frac": fin_emp_frac,
        })

    if not probed:
        return []

    # Order within each tier so multilingual & high-resolution repos mount FIRST (`<12s` to first shard!)
    probed.sort(key=lambda x: (x["tier"], -round(x["nonpy_frac"], 2), -round(x["res1_frac"], 2), x["sub"]))

    # Allocate `max_total_toks` by tier (`54%` Tier 0, `34%` Tier 1, `12%` Tier 2, renormalized over present tiers)
    tier_shares = {0: 0.54, 1: 0.34, 2: 0.12}
    present_tiers = {x["tier"] for x in probed}
    tot_share = sum(tier_shares[t] for t in present_tiers) or 1.0
    tasks = []
    for x in probed:
        if int(max_total_toks) > 0:
            n_in_tier = sum(1 for y in probed if y["tier"] == x["tier"])
            t_budget = float(max_total_toks) * (tier_shares[x["tier"]] / tot_share)
            sub_max = max(4_000_000, int(round(t_budget / max(1, n_in_tier))))
        else:
            sub_max = 0
        # Dual-bucket `0 -> EOF` uniform pre-thinning (`py_keep_u16` + `nonpy_keep_u16`) unlocking language-sorted subsets!
        py_keep_u16 = 65536
        nonpy_keep_u16 = 65536
        eff_res_f = float(x["res1_frac"]) if only_resolved else 1.0
        est_pool_toks = float(x["tot_toks_est"]) * eff_res_f * 0.88
        est_py_toks = est_pool_toks * float(x["py_frac"])
        est_nonpy_toks = est_pool_toks * float(x["nonpy_frac"])
        if sub_max > 0 and x["gz_bytes"] >= (48 << 20):
            target_eof_toks = 1.15 * float(sub_max)
            if x["nonpy_frac"] > 0.01 and est_nonpy_toks > 0.0:
                nonpy_target = min(est_nonpy_toks, 0.52 * target_eof_toks)
                py_target = max(0.0, target_eof_toks - nonpy_target)
                if est_nonpy_toks > 1.05 * nonpy_target:
                    nonpy_keep_u16 = max(256, min(65536, int(round(65536.0 * nonpy_target / est_nonpy_toks))))
                if est_py_toks > 1.05 * py_target:
                    py_keep_u16 = max(96, min(65536, int(round(65536.0 * py_target / max(1.0, est_py_toks)))))
            elif est_py_toks > 1.08 * target_eof_toks:
                py_keep_u16 = max(96, min(65536, int(round(65536.0 * target_eof_toks / max(1.0, est_py_toks)))))
        tasks.append((
            x["sub"],
            x["gz_p"],
            int(sub_max),
            int(py_keep_u16),
            int(nonpy_keep_u16),
            float(x["sub_w"]),
            int(x["tier"]),
        ))
    return tasks


def _extra_subset_one(
    sub_name: str,
    gz_path: str,
    max_toks: int,
    py_keep_u16: int,
    nonpy_keep_u16: int,
    sub_w: float,
    tier: int,
    stop_flag_path: str,
):
    (
        ctok,
        tagger,
        holdout_repos_canon,
        active_py_repos_canon,
        seed,
        eff_holdout_mod,
        out_dir,
        only_resolved,
    ) = _EXTRA_WORKER_CTX
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)
    sys_bodies_dict = getattr(ctok, "system_bodies", None) or {}
    canon_sys_body = next(iter(sys_bodies_dict.keys()), "")
    known_sys_bodies = set(sys_bodies_dict.keys())
    crc_seed = int(seed + 104729) & 0xFFFFFFFF

    tok_chunks = []
    cat_chunks = []
    doc_lens = []
    buf_toks = 0
    tot_toks = 0
    seq_id = 0
    first_target = 3_200_000
    steady_target = 9_600_000

    try:
        try:
            import pyarrow as pa
            stream_ctx = pa.input_stream(gz_path, compression="gzip", buffer_size=8 << 20)
        except Exception:
            stream_ctx = gzip.open(gz_path, "rb")
        with stream_ctx as f_in:
            line_idx = 0
            carry = b""
            stopped = False
            while not stopped:
                if os.path.exists(stop_flag_path):
                    break
                try:
                    if shutil.disk_usage(out_dir).free < (6 << 30):
                        break
                except Exception:
                    pass
                chunk = f_in.read(8 << 20)
                if not chunk:
                    lines_batch = [carry] if carry else []
                    carry = b""
                    stopped = True
                else:
                    parts = (carry + chunk).split(b"\n")
                    carry = parts.pop()
                    lines_batch = parts
                for raw_line in lines_batch:
                    line_idx += 1
                    if (line_idx & 63) == 0 and os.path.exists(stop_flag_path):
                        stopped = True
                        break
                    if not raw_line:
                        continue
                    hdr = raw_line[:420]
                    if only_resolved:
                        if (b'"resolved": 1' not in hdr) and (b'"resolved":1' not in hdr):
                            continue
                    if py_keep_u16 < 65536 or nonpy_keep_u16 < 65536:
                        has_lang_hdr = b'"language"' in hdr
                        is_py_hdr = (
                            (not has_lang_hdr)
                            or (b'"language": "python"' in hdr)
                            or (b'"language":"python"' in hdr)
                            or (b'"language": "py"' in hdr)
                            or (b'"language":"py"' in hdr)
                        )
                        keep_thr = py_keep_u16 if is_py_hdr else nonpy_keep_u16
                        if keep_thr < 65536:
                            h_u16 = zlib.crc32(hdr[:180], crc_seed) & 0xFFFF
                            if h_u16 >= keep_thr:
                                continue
                    try:
                        d = json.loads(raw_line)
                    except Exception:
                        continue
                    if only_resolved and int(d.get("resolved", 0) or 0) != 1:
                        continue
                    rk = _canon_repo_key(str(d.get("repo_key", "") or d.get("repo", "")))
                    if rk and (rk in holdout_repos_canon or _is_holdout_repo(rk, seed, eff_holdout_mod)):
                        continue
                    lang_canon = _canon_lang(d.get("language", ""))
                    # Tier R0 (unseen repos), Tier R1 (multilingual + unsolved-primary rescue) keep 100%; Python Tier R2 keeps 30%
                    if rk and rk in active_py_repos_canon and (not lang_canon or lang_canon == "python"):
                        if py_keep_u16 >= 32768:
                            sid_s = str(d.get("id", "") or line_idx)
                            if (_hash64_nonzero(sid_s.encode("utf-8")) % 100) >= 30:
                                continue
                    s = d.get("text", "")
                    if not isinstance(s, str) or len(s) < 128:
                        continue
                    if "<think>" not in s:
                        continue
                    if s.startswith("<|begin_of_text|>"):
                        s = s[17:]
                    if s.endswith("<|end_of_text|>"):
                        s = s[:-15]
                    s = _normalize_extra_session(s, rk, canon_sys_body, known_sys_bodies)
                    ids_body = ctok.encode_array(s)
                    if len(ids_body) < 16:
                        continue
                    L = len(ids_body) + 2
                    arr = np.empty(L, dtype=np.uint16)
                    arr[0] = bos_id
                    arr[1:-1] = ids_body
                    arr[-1] = eos_id
                    ids_no_eos = np.asarray(arr[: L - 1], dtype=np.int64)
                    cats = tagger.tag_session_slice(ids_no_eos, 0, L)
                    tok_chunks.append(arr)
                    cat_chunks.append(cats)
                    doc_lens.append(L)
                    buf_toks += L
                    tot_toks += L
                    target_chunk = first_target if seq_id == 0 else steady_target
                    if buf_toks >= target_chunk:
                        _flush_extra_shard(out_dir, sub_name, sub_w, tier, seq_id, tok_chunks, cat_chunks, doc_lens)
                        seq_id += 1
                        buf_toks = 0
                    if max_toks > 0 and tot_toks >= max_toks:
                        stopped = True
                        break
        if doc_lens and not os.path.exists(stop_flag_path):
            _flush_extra_shard(out_dir, sub_name, sub_w, tier, seq_id, tok_chunks, cat_chunks, doc_lens)
    except BaseException:
        traceback.print_exc()


def _extra_pool_worker(tasks: list, next_idx_val, stop_flag_path: str):
    """Pre-CUDA forked 4-worker queue consumer over discovered `extra/` subsets (`os.nice(10)`, bounded CPU)."""
    try:
        os.nice(10)
    except Exception:
        pass
    n_tasks = len(tasks)
    while not os.path.exists(stop_flag_path):
        with next_idx_val.get_lock():
            idx = int(next_idx_val.value)
            next_idx_val.value = idx + 1
        if idx >= n_tasks:
            break
        sub_name, gz_p, sub_max, py_keep_u16, nonpy_keep_u16, sub_w, tier = tasks[idx]
        _extra_subset_one(sub_name, gz_p, sub_max, py_keep_u16, nonpy_keep_u16, sub_w, tier, stop_flag_path)


class AsyncExtraBuilder:
    """Rank-0 pre-CUDA forked manager for `/data/train/extra/` shards with runtime discovery & guaranteed cleanup."""

    MAX_CONCURRENT_WORKERS = 4

    def __init__(
        self,
        extra_dir: str,
        specs_str: str,
        ctok: M.CopyTikTok,
        tagger: ToolArgsTokenTagger,
        holdout_repos_canon: set,
        active_py_repos_canon: set,
        seed: int,
        eff_holdout_mod: int,
        out_dir: str,
        only_resolved: bool = True,
        max_total_toks: int = 900_000_000,
    ):
        global _EXTRA_WORKER_CTX
        self.out_dir = out_dir
        self.stop_flag_path = os.path.join(out_dir, "_stop")
        self.procs = []
        self._seen_keys = set()
        self.total_ready_toks = 0
        self.total_ready_docs = 0
        self.resolved_specs = ""

        t_disc0 = time.perf_counter()
        tasks = _discover_extra_subsets(extra_dir, specs_str, bool(only_resolved), int(max_total_toks))
        self.discover_s = round(time.perf_counter() - t_disc0, 3)
        if not tasks:
            return
        self.resolved_specs = ",".join(
            f"{t[0]}(T{t[6]}:{t[2] // 1_000_000}M,py={t[3] / 655.36:.0f}%,np={t[4] / 655.36:.0f}%)" for t in tasks
        )

        os.makedirs(out_dir, exist_ok=True)
        mp_ctx = multiprocessing.get_context("fork")
        next_idx_val = mp_ctx.Value("i", 0)
        n_workers = min(self.MAX_CONCURRENT_WORKERS, len(tasks))
        _EXTRA_WORKER_CTX = (
            ctok,
            tagger,
            set(holdout_repos_canon),
            set(active_py_repos_canon),
            int(seed),
            int(eff_holdout_mod),
            out_dir,
            bool(only_resolved),
        )
        try:
            for _ in range(n_workers):
                p = mp_ctx.Process(
                    target=_extra_pool_worker,
                    args=(tasks, next_idx_val, self.stop_flag_path),
                    daemon=True,
                )
                p.start()
                self.procs.append(p)
        finally:
            _EXTRA_WORKER_CTX = None

    def poll_new_shards(self) -> list:
        if not self.out_dir or not os.path.isdir(self.out_dir):
            return []
        found = []
        for fn in sorted(os.listdir(self.out_dir)):
            if not fn.endswith(".meta.json"):
                continue
            if fn in self._seen_keys:
                continue
            mp = os.path.join(self.out_dir, fn)
            try:
                with open(mp, "r", encoding="utf-8") as fm:
                    meta = json.load(fm)
                if (
                    os.path.isfile(meta["u16"])
                    and os.path.isfile(meta["u8"])
                    and os.path.isfile(meta["offs"])
                ):
                    self._seen_keys.add(fn)
                    self.total_ready_toks += int(meta.get("n_toks", 0))
                    self.total_ready_docs += int(meta.get("n_docs", 0))
                    found.append(meta)
            except Exception:
                continue
        found.sort(key=lambda m: (int(m.get("seq", 0)), str(m.get("sub", ""))))
        return found

    def is_done(self) -> bool:
        return all((not p.is_alive()) for p in self.procs)

    def close(self):
        if not self.procs:
            return
        try:
            os.makedirs(self.out_dir, exist_ok=True)
            with open(self.stop_flag_path, "w", encoding="utf-8") as fs:
                fs.write("1")
        except Exception:
            pass
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            if all((not p.is_alive()) for p in self.procs):
                break
            time.sleep(0.05)
        for p in self.procs:
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in self.procs:
            try:
                p.join(timeout=2.0)
            except Exception:
                pass
            if p.is_alive():
                try:
                    p.kill()
                    p.join(timeout=1.0)
                except Exception:
                    pass
        self.procs.clear()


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


def build_groupb_holdout_and_subset(
    offs: np.ndarray,
    cats_mmap: np.ndarray,
    res_arr: np.ndarray,
    repos: list,
    prompt_hashes: np.ndarray,
    seed: int,
    seq_len: int,
    holdout_mod: int = 16,
    n_cal: int = 48,
    n_unseen_test: int = 64,
    n_seen_probe: int = 48,
    arm8_sub_toks: int = 0,
):
    """Builds strictly repo-disjoint (`0%` BPE & `0%` repo/prompt overlap) `cal_docs`, `unseen_test_docs`,
    `train_excl_set`, optional `arm8_sub_docs` (for `[B][15m]` multi-epoch benchmark), and `seen_probe_docs`.
    """
    n = len(offs)
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    min_eval_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.12)) if n > 0 else 512)))
    max_eval_l = int(max(seq_len, float(np.quantile(lens, 0.94)) if n > 0 else seq_len))

    # 1. Strictly unseen repositories (matched to `fit_copy_tokenizer`'s `_is_holdout_repo`)
    hold_repos = {r for r in repos if r and _is_holdout_repo(r, seed, holdout_mod)}
    if len(hold_repos) < 8 and n >= 64:
        rc = collections.Counter(r for r in repos if r)
        sing_r = [r for r, cnt in rc.items() if cnt <= 2]
        rng_fb = np.random.default_rng((seed, 5151))
        rng_fb.shuffle(sing_r)
        hold_repos.update(sing_r[: max(8, len(sing_r) // 8)])

    train_excl = {i for i in range(n) if repos[i] and repos[i] in hold_repos}
    if len(train_excl) < min(n // 8, n_cal + n_unseen_test) and n >= 32:
        rng_ex = np.random.default_rng((seed, 5252))
        cands = [i for i in range(n) if i not in train_excl and min_eval_l <= lens[i] <= max_eval_l]
        rng_ex.shuffle(cands)
        need_ex = min(len(cands), max(4, min(n // 8, n_cal + n_unseen_test) - len(train_excl)))
        for idx in cands[:need_ex]:
            train_excl.add(int(idx))
            if repos[idx]:
                hold_repos.add(repos[idx])

    hold_phs = {int(prompt_hashes[i]) for i in train_excl}
    for i in range(n):
        if (repos[i] and repos[i] in hold_repos) or (int(prompt_hashes[i]) in hold_phs):
            train_excl.add(i)

    # Filter holdout docs with non-empty `<tool_args>` (`cat 6/7`) and `<=1` doc per unseen repo
    by_hold_repo = collections.defaultdict(list)
    for i in sorted(train_excl):
        if lens[i] < 256:
            continue
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        c_sl = cats_mmap[slo:shi]
        n_ta = int(np.sum((c_sl == 6) | (c_sl == 7)))
        if n_ta < 8 and n >= 128:
            continue
        rk = repos[i] if repos[i] else f"__hold_doc_{i}"
        by_hold_repo[rk].append((1 if res_arr[i] == 1 else 0, int(min_eval_l <= lens[i] <= max_eval_l), n_ta, -i, i))

    rep_docs = []
    for rk in sorted(by_hold_repo.keys()):
        best_i = max(by_hold_repo[rk])[4]
        rep_docs.append(best_i)
    rng_h = np.random.default_rng((seed, 71717))
    rng_h.shuffle(rep_docs)

    k_test = min(int(n_unseen_test), max(1, (len(rep_docs) * 4) // 7)) if rep_docs else 0
    unseen_test_docs = sorted(int(x) for x in rep_docs[:k_test])
    rem_rep = rep_docs[k_test:]
    k_cal = min(int(n_cal), len(rem_rep))
    cal_docs = sorted(int(x) for x in rem_rep[:k_cal])

    # 2. Optional `[B][15m]` multi-epoch training subset (`arm8_sub_toks > 0`):
    #    Samples entire multi-session repositories from `~train_excl` up to `arm8_sub_toks` so
    #    multi-epoch memorization reflects real multi-session repository concentration on `/data/train`.
    avail_train = [i for i in range(n) if i not in train_excl and lens[i] > 16]
    if arm8_sub_toks > 0 and avail_train:
        tot_avail_toks = int(sum(int(lens[i]) for i in avail_train))
        if tot_avail_toks > int(arm8_sub_toks * 1.15):
            by_tr_repo = collections.defaultdict(list)
            for i in avail_train:
                rk = repos[i] if repos[i] else f"__unk_{i % 256}"
                by_tr_repo[rk].append(i)
            tr_rks = sorted(by_tr_repo.keys())
            rng_sub = np.random.default_rng((seed, 90909))
            rng_sub.shuffle(tr_rks)
            active_train_docs = []
            acc_toks = 0
            for rk in tr_rks:
                grp = by_tr_repo[rk]
                grp_toks = int(sum(int(lens[x]) for x in grp))
                active_train_docs.extend(grp)
                acc_toks += grp_toks
                if acc_toks >= int(arm8_sub_toks) and len(active_train_docs) >= 64:
                    break
            active_train_docs.sort()
        else:
            active_train_docs = sorted(avail_train)
    else:
        active_train_docs = sorted(avail_train)

    active_set = set(active_train_docs)
    eff_excl_for_train = {i for i in range(n) if i not in active_set}

    # 3. Seen-train probe docs (`<=1` per seen training repo, non-empty `<tool_args>`)
    by_seen_repo = collections.defaultdict(list)
    for i in active_train_docs:
        if lens[i] < 256:
            continue
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        c_sl = cats_mmap[slo:shi]
        n_ta = int(np.sum((c_sl == 6) | (c_sl == 7)))
        if n_ta < 8 and n >= 128:
            continue
        rk = repos[i] if repos[i] else f"__seen_doc_{i}"
        by_seen_repo[rk].append((1 if res_arr[i] == 1 else 0, int(min_eval_l <= lens[i] <= max_eval_l), n_ta, -i, i))
    seen_cands = [max(v)[4] for _, v in sorted(by_seen_repo.items())]
    rng_s = np.random.default_rng((seed, 81818))
    rng_s.shuffle(seen_cands)
    seen_probe_docs = sorted(int(x) for x in seen_cands[: min(int(n_seen_probe), len(seen_cands))])

    split_stats = {
        "n_hold_repos": int(len(hold_repos)),
        "n_train_excl": int(len(train_excl)),
        "n_active_train_docs": int(len(active_train_docs)),
        "active_train_toks_M": round(float(sum(int(lens[i]) for i in active_train_docs)) / 1e6, 2),
        "n_active_repos": int(len({repos[i] for i in active_train_docs if repos[i]})),
        "n_cal_docs": int(len(cal_docs)),
        "n_unseen_test_docs": int(len(unseen_test_docs)),
        "n_seen_probe_docs": int(len(seen_probe_docs)),
    }
    return cal_docs, unseen_test_docs, seen_probe_docs, active_train_docs, eff_excl_for_train, split_stats


def compute_selection_plan(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    holdout_set: set,
    T: int,
    one_win_per_sess: bool,
    tier_a_frac: float,
    repo_alpha: float,
    res0_rel: float,
    dup_rel: float,
    use_sampler_fix: bool = True,
):
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)
    n_act = max(1, int((~is_hold).sum()))

    if meta is not None:
        res_arr, repos, insts = meta
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.4 * n_act)) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.4 * n_act)) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.4 * n_act)) and (len(set(non_empty_i)) < len(non_empty_i))
    else:
        res_arr = np.full(N, -1, dtype=np.int8)
        repos = [""] * N
        insts = [""] * N
        use_repo = use_res = use_inst = False

    if use_repo:
        repo_map = {}
        repo_ids = np.empty(N, dtype=np.int32)
        for i, r in enumerate(repos):
            rk = r if r else "__unknown__"
            rid = repo_map.get(rk)
            if rid is None:
                rid = len(repo_map)
                repo_map[rk] = rid
            repo_ids[i] = rid
        n_repos = len(repo_map)
    else:
        repo_ids = np.zeros(N, dtype=np.int32)
        n_repos = 1

    repo_toks = np.bincount(repo_ids, weights=eff_L_train, minlength=n_repos)
    if use_repo:
        pos_rt = repo_toks[repo_toks > 0]
        med_rt = float(np.median(pos_rt)) if len(pos_rt) else 1.0
        repo_w = np.clip((np.maximum(repo_toks, 1.0) / max(1.0, med_rt)) ** (-repo_alpha), 0.12, 3.0)
        unk_rid = repo_map.get("__unknown__")
        if unk_rid is not None:
            repo_w[unk_rid] = 1.0
    else:
        repo_w = np.ones(n_repos, dtype=np.float64)

    by_inst = collections.defaultdict(list)
    if use_inst:
        for i in range(N):
            if not is_hold[i]:
                by_inst[insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"].append(i)
    else:
        for i in range(N):
            if not is_hold[i]:
                by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < n_act

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(grp, key=lambda idx: ((1 if (use_res and res_arr[idx] == 1) else 0), -abs(int(lens[idx]) - med_len), -idx))
            is_prim[best] = True

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

    if use_sampler_fix:
        # Preserve `res0_rel` / `dup_rel` suppression on `res=0`-only or duplicate-only repos
        # (prevents `/mean_q` division from canceling quality weights within homogeneous repos!)
        score = repo_w[repo_ids] * q_raw
    else:
        repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
        mean_q = repo_num / np.maximum(repo_toks, 1.0)
        score = repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6))
    score[is_hold] = 0.0

    tot_eff = float(eff_L_train.sum())
    if (not use_repo) and (not use_res) and (not use_inst):
        p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
    else:
        target_t = float(tier_a_frac) * tot_eff
        if target_t >= 0.995 * tot_eff:
            p_inc = np.where(is_hold, 0.0, 1.0).astype(np.float32)
        else:
            lo, hi = 0.0, 200.0
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if float(np.sum(np.minimum(1.0, mid * score) * eff_L_train)) < target_t:
                    lo = mid
                else:
                    hi = mid
            p_inc = np.minimum(1.0, 0.5 * (lo + hi) * score).astype(np.float32)
            p_inc[is_hold] = 0.0

    stats = {
        "n_tot": int(N),
        "n_active": int(n_act),
        "tot_eff_M": round(tot_eff / 1e6, 2),
        "exp_kept_M": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e6, 2),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
        self.p_inc = np.asarray(p_inc, dtype=np.float64)
        self.repo_ids = np.asarray(repo_ids, dtype=np.int64)
        self.holdout_set = set(holdout_set)
        self.N = len(p_inc)
        by_repo = collections.defaultdict(list)
        for i in range(self.N):
            if i not in holdout_set and p_inc[i] > 0.0:
                by_repo[int(repo_ids[i])].append(i)
        rng = np.random.default_rng((int(seed), 424242))
        always_list = []
        rest_idx_parts, rest_cp_parts, rest_cc_parts, rest_u0_parts = [], [], [], []
        for rid in sorted(by_repo.keys()):
            grp = by_repo[rid]
            grp.sort(key=lambda idx: (-float(p_inc[idx]), idx))
            if float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                rest_grp = grp[1:]
            else:
                rest_grp = grp
            if rest_grp:
                u0 = float(rng.random())
                r_idxs = np.asarray(rest_grp, dtype=np.int64)
                ps = p_inc[r_idxs].astype(np.float64)
                cc = np.cumsum(ps)
                cp = np.empty_like(cc)
                cp[0] = 0.0
                cp[1:] = cc[:-1]
                rest_idx_parts.append(r_idxs)
                rest_cp_parts.append(cp)
                rest_cc_parts.append(cc)
                rest_u0_parts.append(np.full(len(r_idxs), u0, dtype=np.float64))
        self.always_idx = np.asarray(always_list, dtype=np.int64) if always_list else np.zeros(0, dtype=np.int64)
        if rest_idx_parts:
            self.rest_idx = np.concatenate(rest_idx_parts)
            self.rest_c_prev = np.concatenate(rest_cp_parts)
            self.rest_c_curr = np.concatenate(rest_cc_parts)
            self.rest_u0 = np.concatenate(rest_u0_parts)
        else:
            self.rest_idx = np.zeros(0, dtype=np.int64)
            self.rest_c_prev = np.zeros(0, dtype=np.float64)
            self.rest_c_curr = np.zeros(0, dtype=np.float64)
            self.rest_u0 = np.zeros(0, dtype=np.float64)

    def sample_mask(self, epoch: int) -> np.ndarray:
        keep = np.zeros(self.N, dtype=bool)
        if self.N == 0:
            return keep
        if len(self.always_idx) > 0:
            keep[self.always_idx] = True
        if len(self.rest_idx) > 0:
            u = (self.rest_u0 + float(epoch) * self.PHI) % 1.0
            hit = np.floor(u + self.rest_c_curr) > np.floor(u + self.rest_c_prev)
            keep[self.rest_idx[hit]] = True
        return keep


ARG_DENSE_BLK = 256


def build_arg_block_cumsum(cats_u8: np.ndarray, blk: int = ARG_DENSE_BLK) -> np.ndarray:
    """16 MB chunked prefix sum of `<tool_args>` (`cat in {6, 7, 9}`) token counts per `blk`-token block (`< 8 MB` RAM)."""
    n = int(len(cats_u8))
    n_blk = (n + blk - 1) // blk
    cs = np.zeros(n_blk + 1, dtype=np.int32)
    if n <= 0:
        return cs
    chunk_blks = 65536
    running = 0
    for b0 in range(0, n_blk, chunk_blks):
        b1 = min(n_blk, b0 + chunk_blks)
        i0 = b0 * blk
        i1 = min(n, b1 * blk)
        raw = np.asarray(cats_u8[i0:i1], dtype=np.uint8) & 15
        is_arg = (raw == 6) | (raw == 7) | (raw == 9)
        rem = len(is_arg) % blk
        if rem != 0:
            is_arg = np.concatenate([is_arg, np.zeros(blk - rem, dtype=bool)])
        cnts = is_arg.reshape(-1, blk).sum(axis=1, dtype=np.int32)
        c_part = np.cumsum(cnts, dtype=np.int32) + np.int32(running)
        cs[b0 + 1 : b1 + 1] = c_part
        running = int(c_part[-1])
    return cs


def _argdense_cand_idx(hv: int, ep: int, j: int, n_cand: int) -> int:
    if j <= 0:
        return (int(ep) + int(hv)) % n_cand
    z = (int(hv) ^ (int(ep) * 0x9E3779B9) ^ (int(j) * 0x85EBCA6B)) & 0xFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    z = ((z ^ (z >> 15)) * 0x846CA68B) & 0x7FFFFFFF
    return z % n_cand


def _qmc_pow2_pick_cand(cands: list, hv: int, epoch: int) -> int:
    """Power-2 `<tool_args>`-proportional Weyl QMC window selector (`w_i = cnt_i^2 + 0.02*mean_sq + 1.0`)."""
    n_c = len(cands)
    if n_c <= 1:
        return int(cands[0][0]) if n_c == 1 else 0
    sum_sq = 0.0
    for _, cnt_c in cands:
        fc = float(max(0, cnt_c))
        sum_sq += fc * fc
    floor_w = 0.02 * (sum_sq / float(n_c)) + 1.0
    ws = []
    tot_w = 0.0
    for _, cnt_c in cands:
        fc = float(max(0, cnt_c))
        wi = fc * fc + floor_w
        ws.append(wi)
        tot_w += wi
    u0 = (((int(hv) * 0x9E3779B9) & 0x7FFFFFFF) + 0.5) / 2147483648.0
    u = (u0 + int(epoch) * 0.6180339887498949) % 1.0
    target = u * tot_w
    acc = 0.0
    for idx_i, wi in enumerate(ws):
        acc += wi
        if acc >= target:
            return int(cands[idx_i][0])
    return int(cands[-1][0])


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
    golden_part_tile: bool = False,
    arg_blk_cs: np.ndarray = None,
    argdense_k: int = 1,
    argdense_mode: str = "qmc_pow2",
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    warm_gp = min(T // 4, max(warm, T // 8))
    sup_gp = max(1, T - warm_gp)
    k_ad = max(1, int(argdense_k)) if arg_blk_cs is not None else 1
    use_qmc_pow2 = (arg_blk_cs is not None) and (k_ad > 1) and (str(argdense_mode) == "qmc_pow2")
    cs_max = (len(arg_blk_cs) - 1) if arg_blk_cs is not None else 0
    jit_half = min(128, max(0, S // 16))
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
        elif one_win_per_sess and not golden_part_tile:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            if k_ad <= 1 or n_win <= 1:
                w = (int(epoch) + hv) % n_win
            elif use_qmc_pow2:
                stride_c = max(1, n_win // 16)
                cands = []
                for w_c in range(0, n_win, stride_c):
                    if w_c == 0:
                        a_lo, a_hi, sf_c = slo, slo + T, 0
                    elif w_c == n_win - 1:
                        a_lo, a_hi, sf_c = shi - T, shi, warm
                    else:
                        lo_c = w_c * S
                        a_lo, a_hi, sf_c = slo + lo_c, slo + lo_c + T, warm
                    b_lo = min(cs_max, max(0, (a_lo + sf_c) >> 8))
                    b_hi = min(cs_max, max(b_lo, a_hi >> 8))
                    cands.append((w_c, int(arg_blk_cs[b_hi]) - int(arg_blk_cs[b_lo])))
                if cands[-1][0] != n_win - 1:
                    a_lo, a_hi, sf_c = shi - T, shi, warm
                    b_lo = min(cs_max, max(0, (a_lo + sf_c) >> 8))
                    b_hi = min(cs_max, max(b_lo, a_hi >> 8))
                    cands.append((n_win - 1, int(arg_blk_cs[b_hi]) - int(arg_blk_cs[b_lo])))
                w = _qmc_pow2_pick_cand(cands, hv, epoch)
            else:
                best_w = (int(epoch) + hv) % n_win
                best_cnt = -1
                for j_c in range(min(k_ad, 8)):
                    w_c = _argdense_cand_idx(hv, epoch, j_c, n_win)
                    if w_c == 0:
                        a_lo, a_hi, sf_c = slo, slo + T, 0
                    elif w_c == n_win - 1:
                        a_lo, a_hi, sf_c = shi - T, shi, warm
                    else:
                        lo_c = w_c * S
                        a_lo, a_hi, sf_c = slo + lo_c, slo + lo_c + T, warm
                    b_lo = min(cs_max, max(0, (a_lo + sf_c) >> 8))
                    b_hi = min(cs_max, max(b_lo, a_hi >> 8))
                    cnt_c = int(arg_blk_cs[b_hi]) - int(arg_blk_cs[b_lo])
                    if cnt_c > best_cnt:
                        best_cnt = cnt_c
                        best_w = w_c
                w = best_w
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                if use_qmc_pow2 and jit_half > 0 and n > T + 2:
                    u_j = (((((hv * 0x85EBCA6B) & 0x7FFFFFFF) + 0.5) / 2147483648.0) + int(epoch) * 0.7548776662466927) % 1.0
                    jit = int(u_j * (2 * jit_half + 1)) - jit_half
                    lo = min(max(1, lo + jit), n - T - 1)
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
        elif golden_part_tile:
            # Exact disjoint `[0, n)` partition with `warm >= T // 8` & golden-ratio epoch boundary shift (@sr-19 #30a4279)
            if int(epoch) <= 0:
                c1 = T
                full_bins.append([(s_idx, slo, slo + T, 0)])
            else:
                hv = (int(sess_hashes[s_idx]) & 0xFFFF) if sess_hashes is not None else (s_idx & 0xFFFF)
                phi = (int(epoch) * 0.6180339887498949 + (hv % 997) / 997.0) % 1.0
                c1 = min(T, warm_gp + int(phi * sup_gp))
                if c1 == T:
                    full_bins.append([(s_idx, slo, slo + T, 0)])
                else:
                    short_segs.append((-c1, s_idx, slo, slo + c1, 0))
            c_cur = c1
            while c_cur < n:
                rem = n - c_cur
                if rem >= sup_gp:
                    full_bins.append([(s_idx, slo + c_cur - warm_gp, slo + c_cur + sup_gp, warm_gp)])
                    c_cur += sup_gp
                else:
                    full_bins.append([(s_idx, shi - T, shi, T - rem)])
                    c_cur = n
        else:
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T)
                seg_len = hi - lo
                sf = prev - lo
                if seg_len == T:
                    full_bins.append([(s_idx, slo + lo, slo + hi, sf)])
                else:
                    short_segs.append((-seg_len, s_idx, slo + lo, slo + hi, sf))
                if hi >= n:
                    break
                prev = hi
                lo += S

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
        layer_windows = [-1]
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

    pad_2048_area = _seg_area(2048)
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
            n_full = rem // 2048
            r_last = rem % 2048
            area += n_full * pad_2048_area + (_seg_area(r_last) if r_last > 0 else 0.0)
        costs[i] = area * inv_norm
    return costs


def pack_epoch_sharded_bins(
    offs: np.ndarray,
    T: int,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    sess_hashes: np.ndarray,
    one_win_per_sess: bool,
    ctx_warmup: int,
    epoch: int,
    layer_windows=None,
    golden_part_tile: bool = False,
    arg_blk_cs: np.ndarray = None,
    argdense_k: int = 1,
    argdense_mode: str = "qmc_pow2",
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins = []
    shard_bounds = [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                golden_part_tile=golden_part_tile,
                arg_blk_cs=arg_blk_cs, argdense_k=argdense_k, argdense_mode=argdense_mode,
            )
        shard_bounds = [0, len(all_bins)]
    else:
        for sh in range(eff_shards):
            s_idx = np.flatnonzero((shard_of == sh) & keep_mask)
            if len(s_idx) > 0:
                all_bins.extend(
                    build_eval_aligned_bins(
                        offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                        sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
                        golden_part_tile=golden_part_tile,
                        arg_blk_cs=arg_blk_cs, argdense_k=argdense_k, argdense_mode=argdense_mode,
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
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])

    parts = []
    for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]):
        if hi_s > lo_s:
            parts.append(lo_s + rng.permutation(hi_s - lo_s).astype(np.int64))
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])

    blk_target = max(2 * B, int(work_match_block) * bl)
    blk_sz = (blk_target // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b : off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun : (c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b : off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def _pad_tail_2048(ids: np.ndarray, pos: int, T: int, eos_id: int):
    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047 : T : 2048] = eos_id


def _retag_window_antecedents_inplace(
    seg_ids: np.ndarray,
    c_seg: np.ndarray,
    sf: int,
    canon_lut: np.ndarray,
) -> None:
    """Exact O(L) window-local antecedent check: keeps `cat=7` iff canonical bigram appeared earlier in THIS window; else `7 -> 9`."""
    L = int(len(seg_ids))
    if L < 2 or sf <= 0:
        return
    rel_7 = np.flatnonzero(c_seg == 7)
    if len(rel_7) == 0:
        return
    canon_ids = canon_lut[np.asarray(seg_ids, dtype=np.int64)]
    bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
    i_arg = rel_7 + (int(sf) - 1)
    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    first_q = np.full(U, L + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, idx_c[q_c], q_c)
    c_seg[rel_7[first_q[inv_arg] >= i_arg]] = 9


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    orphan_damp: bool = True,
    orphan_prefix: int = 4096,
    g_off_map: np.ndarray = None,
    extra_shards: list = None,
    window_antecedent_retag: bool = True,
    canon_lut: np.ndarray = None,
):
    """Zero-regex O(memcpy) bin assembly + exact O(L) window-local antecedent copy retag + negative-`s_idx` extra shards."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    g_off = np.full(T, -1, dtype=np.int64) if g_off_map is not None else None
    pos = 0
    for s_idx, a_lo, a_hi, sf in segs:
        L = a_hi - a_lo
        if s_idx <= -2 and extra_shards is not None:
            t_src, c_src = extra_shards[-s_idx - 2]
            ids[pos : pos + L] = t_src[a_lo:a_hi]
            if sf < L:
                elig_tgt[pos + sf : pos + L] = True
                if sf > 0 and window_antecedent_retag and canon_lut is not None:
                    c_seg = np.array(c_src[a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                    _retag_window_antecedents_inplace(ids[pos : pos + L], c_seg, sf, canon_lut)
                    cats[pos + sf : pos + L] = c_seg
                elif orphan_damp and sf > 0 and orphan_prefix > sf:
                    c_seg = np.array(c_src[a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                    damp_end = min(len(c_seg), orphan_prefix - sf)
                    if damp_end > 0:
                        pre = c_seg[:damp_end]
                        pre[pre == 7] = 9
                    cats[pos + sf : pos + L] = c_seg
                else:
                    cats[pos + sf : pos + L] = c_src[a_lo + sf : a_hi]
            pos += L
            continue
        ids[pos : pos + L] = toks[a_lo:a_hi]
        if g_off is not None and s_idx >= 0:
            base_c = int(g_off_map[s_idx])
            if base_c >= 0:
                doc_lo = int(a_lo)
                g_off[pos : pos + L] = base_c + np.arange(L, dtype=np.int64) + (doc_lo - int(g_off_map[s_idx + len(g_off_map) // 2]))
        if sf < L and s_idx >= 0:
            elig_tgt[pos + sf : pos + L] = True
            if sf > 0 and window_antecedent_retag and canon_lut is not None:
                c_seg = np.array(cats_mmap[a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                _retag_window_antecedents_inplace(ids[pos : pos + L], c_seg, sf, canon_lut)
                cats[pos + sf : pos + L] = c_seg
            elif orphan_damp and sf > 0 and orphan_prefix > sf:
                c_seg = np.array(cats_mmap[a_lo + sf : a_hi], dtype=np.uint8, copy=True)
                damp_end = min(len(c_seg), orphan_prefix - sf)
                if damp_end > 0:
                    pre = c_seg[:damp_end]
                    pre[pre == 7] = 9
                cats[pos + sf : pos + L] = c_seg
            else:
                cats[pos + sf : pos + L] = cats_mmap[a_lo + sf : a_hi]
        elif sf < L:
            elig_tgt[pos + sf : pos + L] = True
            cats[pos + sf : pos + L] = 6
        pos += L
    _pad_tail_2048(ids, pos, T, eos_id)
    return ids, cats, elig_tgt, g_off


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int, g_off_2d=None):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    g_tgt = np.roll(g_off_2d, -1, axis=1).reshape(-1) if g_off_2d is not None else None
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1), g_tgt


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` with clean stop/drain/join (`KNOWN_FAILURES #5`)."""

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
        autostart: bool = True,
        orphan_damp: bool = True,
        orphan_prefix: int = 4096,
        g_off_map: np.ndarray = None,
        allowed_extra_tiers: set = None,
        window_antecedent_retag: bool = True,
        canon_lut: np.ndarray = None,
        argdense_k: int = 1,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.orphan_damp = bool(orphan_damp)
        self.orphan_prefix = int(orphan_prefix)
        self.g_off_map = g_off_map
        self.window_antecedent_retag = bool(window_antecedent_retag)
        self.canon_lut = canon_lut
        self.argdense_k = max(1, int(argdense_k))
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
        self.layer_windows = None

        # Append-only thread-safe `/data/train/extra/` shard pool (`s_idx = -(sh_id + 2)`)
        self._extra_lock = threading.Lock()
        self._extra_shards = []
        self._extra_pool_entries = []
        self._extra_mounted_keys = set()
        self._allowed_extra_tiers = set(allowed_extra_tiers) if allowed_extra_tiers is not None else None
        self._p_extra = 0.0

        self._cur_ep = -1
        self._load_epoch(int(start_ep))
        n_ep_steps = max(1, len(self._perm) // self.B)
        self.ep_step = min(n_ep_steps - 1, max(0, int(round(float(start_frac) * n_ep_steps))))
        self._init_ep = self._cur_ep
        self._init_ep_step = self.ep_step

        self._pin = torch.cuda.is_available()
        self._slots = []
        for _ in range(self.RING_DEPTH):
            sl = {
                "ids": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cu": torch.empty(self.N_loc + 1, dtype=torch.int32, pin_memory=self._pin),
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "tgt": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "cat": torch.empty(self.N_loc, dtype=torch.uint8, pin_memory=self._pin),
                "val": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
                "goff": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin) if g_off_map is not None else None,
                "evt": torch.cuda.Event() if self._pin else None,
            }
            self._slots.append(sl)

        self.free_q = queue.Queue(maxsize=self.RING_DEPTH)
        for s_i in range(self.RING_DEPTH):
            self.free_q.put(s_i)
        self.q = queue.Queue(maxsize=self.RING_DEPTH)
        self._in_flight_slot = None
        self._stop_evt = threading.Event()
        self._started = False
        self._thr = None
        if autostart:
            self.start()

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
            n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
            n_st = max(1, n_pad // self.B)
            avail = n_st - pos
            if rem < avail:
                pos += rem
                return ep, pos / float(n_st)
            rem -= avail
            ep += 1
            pos = 0
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        n_b = len(self.epoch_cache[key][0])
        n_pad = ((max(self.B, n_b) + self.B - 1) // self.B) * self.B
        n_st = max(1, n_pad // self.B)
        return ep, pos / float(n_st)

    def set_extra_prob(self, p: float):
        self._p_extra = max(0.0, min(0.95, float(p)))

    def mount_extra_shards(self, manifest_items: list) -> int:
        if not manifest_items:
            return 0
        added = 0
        with self._extra_lock:
            for m in manifest_items:
                if self._allowed_extra_tiers is not None and int(m.get("tier", 0)) not in self._allowed_extra_tiers:
                    continue
                k = str(m.get("key", ""))
                if not k or k in self._extra_mounted_keys:
                    continue
                n_t = int(m["n_toks"])
                if n_t <= 0:
                    continue
                t_mm = np.memmap(m["u16"], dtype=np.uint16, mode="r", shape=(n_t,))
                c_mm = np.memmap(m["u8"], dtype=np.uint8, mode="r", shape=(n_t,))
                o_np = np.load(m["offs"])
                c_cs = build_arg_block_cumsum(c_mm, blk=256) if self.argdense_k > 1 else None
                sh_id = len(self._extra_shards)
                self._extra_shards.append((t_mm, c_mm))
                self._extra_pool_entries.append((sh_id, o_np, float(m.get("sub_w", 1.0)), c_cs))
                self._extra_mounted_keys.add(k)
                added += 1
        return added

    def extra_pool_stats(self):
        with self._extra_lock:
            n_sh = len(self._extra_pool_entries)
            n_docs = sum(int(len(e[1])) for e in self._extra_pool_entries)
            n_toks = sum(int(e[1][-1, 1]) if len(e[1]) > 0 else 0 for e in self._extra_pool_entries)
        return n_sh, n_docs, n_toks

    def _build_extra_mini_epoch(self, T: int, ex_ep: int):
        with self._extra_lock:
            entries = list(self._extra_pool_entries)
        if not entries:
            return None, None
        rng = np.random.default_rng(self.data_seed + 700_001 * (ex_ep + 1))
        # Build cross-subset mixed candidate segments with ArgDense window selection on long >T docs
        warm = min(max(int(self.orphan_prefix), 1024), T // 8)
        stride_gp = max(1024, T - warm)
        k_ad = max(1, int(self.argdense_k))
        segs = []
        # Sample up to ~2,600 docs across all mounted shards weighted by schema-tier `sub_w` (`0` subset hardcoding)
        max_docs_sample = 2600
        tot_avail = sum(len(e[1]) for e in entries)
        for sh_id, o_np, sub_mult, c_cs in entries:
            n_d = len(o_np)
            if n_d <= 0:
                continue
            cs_max = (len(c_cs) - 1) if c_cs is not None else 0
            take_n = min(n_d, max(16, int(round(max_docs_sample * float(sub_mult) * (n_d / max(1, tot_avail))))))
            if take_n < n_d:
                start_idx = int((ex_ep * take_n * 0.61803398875) % n_d)
                perm_sh = np.random.default_rng(self.data_seed + 31_337 * sh_id + (ex_ep // max(1, n_d // take_n))).permutation(n_d)
                idxs = np.take(perm_sh, np.arange(start_idx, start_idx + take_n), mode="wrap")
            else:
                idxs = rng.permutation(n_d)
            neg_s_idx = -(int(sh_id) + 2)
            for d_i in idxs:
                d_lo, d_hi = int(o_np[d_i, 0]), int(o_np[d_i, 1])
                L = d_hi - d_lo
                if L < 32:
                    continue
                if L <= T:
                    segs.append((neg_s_idx, d_lo, d_hi, 0))
                else:
                    rem_after_first = max(1, L - T)
                    n_tail = int((rem_after_first + stride_gp - 1) // stride_gp)
                    n_parts = 1 + n_tail
                    hv_d = int((int(d_i) * 0x9E3779B9) & 0x7FFFFFFF)
                    if k_ad <= 1 or c_cs is None or n_parts <= 1:
                        part_k = int((hv_d + ex_ep) % n_parts)
                    else:
                        stride_c = max(1, n_parts // 16)
                        cands_ex = []
                        for pk_c in range(0, n_parts, stride_c):
                            if pk_c == 0:
                                a_lo_c, a_hi_c, sf_c = d_lo, d_lo + T, 0
                            else:
                                sc_c = min(pk_c * stride_gp, max(warm, L - stride_gp))
                                w_lo_c = max(0, sc_c - warm)
                                w_hi_c = min(L, w_lo_c + T)
                                sf_c = max(0, sc_c - w_lo_c)
                                a_lo_c, a_hi_c = d_lo + w_lo_c, d_lo + w_hi_c
                            b_lo = min(cs_max, max(0, (a_lo_c + sf_c) >> 8))
                            b_hi = min(cs_max, max(b_lo, a_hi_c >> 8))
                            cands_ex.append((pk_c, int(c_cs[b_hi]) - int(c_cs[b_lo])))
                        if cands_ex[-1][0] != n_parts - 1:
                            pk_c = n_parts - 1
                            sc_c = min(pk_c * stride_gp, max(warm, L - stride_gp))
                            w_lo_c = max(0, sc_c - warm)
                            w_hi_c = min(L, w_lo_c + T)
                            sf_c = max(0, sc_c - w_lo_c)
                            a_lo_c, a_hi_c = d_lo + w_lo_c, d_lo + w_hi_c
                            b_lo = min(cs_max, max(0, (a_lo_c + sf_c) >> 8))
                            b_hi = min(cs_max, max(b_lo, a_hi_c >> 8))
                            cands_ex.append((pk_c, int(c_cs[b_hi]) - int(c_cs[b_lo])))
                        part_k = _qmc_pow2_pick_cand(cands_ex, hv_d, ex_ep)
                    if part_k == 0:
                        segs.append((neg_s_idx, d_lo, d_lo + T, 0))
                    else:
                        sc_s = min(part_k * stride_gp, max(warm, L - stride_gp))
                        w_lo = max(0, sc_s - warm)
                        w_hi = min(L, w_lo + T)
                        sf = max(0, sc_s - w_lo)
                        if w_hi - w_lo >= 64 and sf < (w_hi - w_lo):
                            segs.append((neg_s_idx, d_lo + w_lo, d_lo + w_hi, sf))
        if not segs:
            return None, None
        rng.shuffle(segs)
        segs_use = segs[:2048]
        full_bins = []
        short_segs = []
        for s_idx, a_lo, a_hi, sf in segs_use:
            seg_len = a_hi - a_lo
            if seg_len >= T:
                full_bins.append([(s_idx, a_lo, a_lo + T, min(sf, T - 1))])
            elif seg_len >= 64:
                short_segs.append((-seg_len, s_idx, a_lo, a_hi, sf))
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
        bins = full_bins + packed_bins
        if not bins:
            return None, None
        rng.shuffle(bins)
        max_bins = min(len(bins), max(self.B * 8, 512))
        bins = bins[:max_bins]
        costs = compute_bin_costs(bins, T, self.layer_windows)
        perm = build_serpentine_workmatched_perm(
            [0, len(bins)], costs, self.B, self.bl, self.work_match_block, self.data_seed + 55_111, ex_ep
        )
        return bins, perm

    def start(self):
        if not self._started:
            self._init_ep = self._cur_ep
            self._init_ep_step = self.ep_step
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
            self._thr.join(timeout=3.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
        T = self.T
        ex_ep = 0
        ex_pos = 0
        ex_bins = None
        ex_perm = None
        ex_n_steps = 0
        pf_step = 0
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        goff_2d = np.empty((self.bl, T), dtype=np.int64) if self.g_off_map is not None else None
        try:
            while not self._stop_evt.is_set():
                slot_idx = None
                while not self._stop_evt.is_set():
                    try:
                        slot_idx = self.free_q.get(timeout=0.15)
                        break
                    except queue.Empty:
                        continue
                if slot_idx is None:
                    break

                p_ex = self._p_extra
                use_extra = False
                if p_ex > 1e-6 and len(self._extra_pool_entries) > 0:
                    # Low-discrepancy golden-ratio Weyl sequence so all 8 DDP ranks co-draw exact target `p_ex`
                    u_coin = ((pf_step + 1) * 0.6180339887498949 + (self.data_seed % 997) / 997.0) % 1.0
                    if u_coin < p_ex:
                        if ex_bins is None or ex_pos >= ex_n_steps:
                            ex_bins, ex_perm = self._build_extra_mini_epoch(T, ex_ep)
                            ex_ep += 1
                            ex_pos = 0
                            ex_n_steps = (max(1, len(ex_perm) // self.B) if ex_perm is not None else 0)
                        if ex_bins is not None and ex_n_steps > 0:
                            use_extra = True

                if use_extra:
                    base_ex = ex_pos * self.B + self.lo
                    for j in range(self.bl):
                        b_idx = int(ex_perm[base_ex + j])
                        ids_1d, cats_1d, elig_1d, goff_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, ex_bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                            g_off_map=self.g_off_map, extra_shards=self._extra_shards,
                            window_antecedent_retag=self.window_antecedent_retag, canon_lut=self.canon_lut,
                        )
                        ids_2d[j] = ids_1d
                        cats_2d[j] = cats_1d
                        elig_2d[j] = elig_1d
                        if goff_2d is not None:
                            goff_2d[j] = goff_1d
                    ex_pos += 1
                else:
                    self._load_epoch(ep)
                    if pos >= self.n_ep_steps:
                        ep += 1
                        pos = 0
                        self._load_epoch(ep)
                    base = pos * self.B + self.lo
                    for j in range(self.bl):
                        b_idx = int(self._perm[base + j])
                        ids_1d, cats_1d, elig_1d, goff_1d = assemble_and_tag_bin_fast(
                            self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id,
                            orphan_damp=self.orphan_damp, orphan_prefix=self.orphan_prefix,
                            g_off_map=self.g_off_map, extra_shards=self._extra_shards,
                            window_antecedent_retag=self.window_antecedent_retag, canon_lut=self.canon_lut,
                        )
                        ids_2d[j] = ids_1d
                        cats_2d[j] = cats_1d
                        elig_2d[j] = elig_1d
                        if goff_2d is not None:
                            goff_2d[j] = goff_1d
                    pos += 1

                pf_step += 1
                tgt_flat, cat_tgt_flat, valid_flat, goff_flat = build_dense_targets(
                    ids_2d, cats_2d, elig_2d, self.eos_id, g_off_2d=goff_2d
                )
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
                if sl["goff"] is not None and goff_flat is not None:
                    sl["goff"].numpy()[:] = goff_flat

                ep_frac = float(pos) / float(max(1, self.n_ep_steps))
                item = (slot_idx, cu_len, mx, ep, ep_frac, bool(use_extra))
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.15)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self.q.put(exc)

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
        slot_idx, cu_len, mx, ep_cur, ep_frac, is_extra = item
        sl = self._slots[slot_idx]
        if device.type == "cuda":
            out = (
                sl["ids"].to(device, non_blocking=True),
                sl["cu"][:cu_len].to(device, non_blocking=True),
                mx,
                sl["pos"].to(device, non_blocking=True),
                sl["dk"].to(device, non_blocking=True),
                sl["tgt"].to(device, non_blocking=True),
                sl["cat"].to(device, non_blocking=True),
                sl["val"].to(device, non_blocking=True),
                sl["goff"].to(device, non_blocking=True) if sl["goff"] is not None else None,
                ep_cur,
                ep_frac,
                is_extra,
            )
            if sl["evt"] is not None:
                sl["evt"].record(torch.cuda.current_stream(device))
            self._in_flight_slot = slot_idx
            return out
        out = (
            sl["ids"].clone(),
            sl["cu"][:cu_len].clone(),
            mx,
            sl["pos"].clone(),
            sl["dk"].clone(),
            sl["tgt"].clone(),
            sl["cat"].clone(),
            sl["val"].clone(),
            sl["goff"].clone() if sl["goff"] is not None else None,
            ep_cur,
            ep_frac,
            is_extra,
        )
        self.free_q.put(slot_idx)
        return out


# ---------------- Group B Anti-Memorization Modules (`B31-1a`, `B31-1b`, `B31-4a` + Judge-Exact Fast Eval)
def compute_streaming_repo_entropy(
    toks: np.ndarray, offs: np.ndarray, active_docs: list, repos: list, vocab_size: int
):
    """Exact O(V) (`256 KiB` RAM) streaming cross-repo Shannon entropy `H_repo(v)` & `N_eff(v) = exp(H_repo(v))`."""
    V = int(vocab_size)
    C_v = np.zeros(V, dtype=np.float64)
    S_v = np.zeros(V, dtype=np.float64)
    by_repo = collections.defaultdict(list)
    for d_i in active_docs:
        rk = repos[d_i] if repos[d_i] else f"__unk_repo_{d_i % 512}"
        by_repo[rk].append(int(d_i))

    for rk in sorted(by_repo.keys()):
        grp = by_repo[rk]
        if len(grp) == 1:
            slo, shi = int(offs[grp[0], 0]), int(offs[grp[0], 1])
            cnt = np.bincount(toks[slo:shi], minlength=V)
        else:
            cnt = np.zeros(V, dtype=np.int64)
            for d_i in grp:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                cnt += np.bincount(toks[slo:shi], minlength=V)
        nz = np.flatnonzero(cnt)
        if len(nz) > 0:
            c = cnt[nz].astype(np.float64)
            C_v[nz] += c
            S_v[nz] += c * np.log(c)

    h_repo = np.zeros(V, dtype=np.float64)
    pos = C_v > 0.0
    h_repo[pos] = np.maximum(0.0, np.log(C_v[pos]) - S_v[pos] / C_v[pos])
    n_eff = np.exp(h_repo).astype(np.float32)
    tf_arr = C_v.astype(np.int64)
    return n_eff, tf_arr


def build_repohill_weights(
    n_eff: np.ndarray,
    tf_arr: np.ndarray,
    n0: float = 3.0,
    gamma: float = 0.50,
    w_floor: float = 0.45,
    min_tf: int = 8,
) -> np.ndarray:
    """(B31-1a) Smooth Hill cross-repo universality curve `w_univ(v) in [w_floor, 1.0]` for uncopied tokens."""
    w = np.ones(len(n_eff), dtype=np.float32)
    act = tf_arr >= int(min_tf)
    if np.any(act):
        ratio = np.maximum(n_eff[act], 1e-6) / max(0.5, float(n0))
        w_act = np.clip(ratio ** float(gamma), float(w_floor), 1.0).astype(np.float32)
        w[act] = w_act
    return w


def build_compact_rho_map(offs: np.ndarray, active_docs: list):
    """Builds compact `[0 .. N_sub_toks)` index mapping for `Arm5` (`Bounded-MemDrop-RHO`, `64 MiB` FP16)."""
    n_docs = len(offs)
    # Pack `[compact_base_0..n_docs-1, doc_slo_0..n_docs-1]` in a single `2 * n_docs` int64 array
    g_map = np.full(2 * n_docs, -1, dtype=np.int64)
    cur = 0
    for d_i in active_docs:
        slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
        L = max(0, shi - slo)
        g_map[d_i] = cur
        g_map[n_docs + d_i] = slo
        cur += L
    return g_map, int(cur)


class FastArgsBPBEvaluator:
    """Bit-exact `nanotb.score` + `nanotb.bpb` `<tool_args>` BPB evaluator projecting `lm_head` ONLY at `ma` positions."""

    def __init__(
        self,
        ctok: M.CopyTikTok,
        tagger: ToolArgsTokenTagger,
        src_toks,
        src_offs: np.ndarray,
        src_dec: SourceDecoder,
        doc_indices: np.ndarray,
        seq_len: int,
    ):
        self.ctok = ctok
        self.tagger = tagger
        self.src_toks = src_toks
        self.src_offs = src_offs
        self.src_dec = src_dec
        self.doc_indices = doc_indices
        self.seq_len = int(seq_len)
        self._doc_cache = {}

    def prepare_docs(self, doc_list: list):
        prepared = []
        for d_i in doc_list:
            d_i = int(d_i)
            if d_i in self._doc_cache:
                prepared.append(self._doc_cache[d_i])
                continue
            src_i = int(self.doc_indices[d_i])
            slo, shi = int(self.src_offs[src_i, 0]), int(self.src_offs[src_i, 1])
            text = self.src_dec.decode_session_text(self.src_toks, slo, shi)
            ids = self.ctok.encode(text)
            n = len(ids)
            if n < 2:
                continue
            offs_c = np.asarray(self.ctok.token_offsets(text), dtype=np.int64).reshape(-1, 2)
            asst = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst)
            targs = tool_args_spans(text, tc_sp)
            b_args = int(span_bytes(text, targs))
            if b_args <= 0:
                continue
            ma = np.asarray(model_output_mask(text, offs_c, targs), dtype=bool)
            cats = self.tagger.tag_session_slice(np.asarray(ids, dtype=np.int64), 0, n)
            is_synth = ma & (cats == 6)
            is_copy = ma & (cats != 6)

            ids_np = np.asarray(ids, dtype=np.int64)
            wins = []
            for lo, hi, s, _ in bpb_plan(n, self.seq_len, None, int(ids_np[0])):
                s_eff = max(s, lo + 1)
                if s_eff >= hi:
                    continue
                ma_sl = ma[s_eff:hi]
                if not np.any(ma_sl):
                    continue
                rel = np.flatnonzero(ma_sl)
                pos_in_win = (s_eff - lo - 1) + rel
                tgt_ids = ids_np[s_eff + rel]
                syn_f = is_synth[s_eff + rel]
                cpy_f = is_copy[s_eff + rel]
                wins.append((
                    ids_np[lo:hi].copy(),
                    pos_in_win.astype(np.int64),
                    tgt_ids.astype(np.int64),
                    syn_f.copy(),
                    cpy_f.copy(),
                ))
            if not wins:
                continue
            rec = {"doc_id": d_i, "bytes_args": b_args, "n_ma": int(ma.sum()), "wins": wins}
            self._doc_cache[d_i] = rec
            prepared.append(rec)
        return prepared

    @torch.inference_mode()
    def eval_docs(
        self,
        model: M.MHGAU,
        docs: list,
        device: torch.device,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        rank: int = 0,
        world: int = 1,
        cache_hidden: bool = False,
    ):
        prepared = self.prepare_docs(docs)
        if not prepared:
            return {
                "args_bpb": 0.0, "synth_bpb": 0.0, "copy_bpb": 0.0,
                "bytes_args": 0, "n_docs": 0, "doc_bits": np.zeros(0), "doc_bytes": np.zeros(0),
            }, None

        was_training = model.training
        model.eval()
        eos_id = int(model.c.get("eos_id", M.EOS_ID))
        eot_id = int(model.c.get("eot_id", -1))
        W_d = model.effective_head_weight()
        bias = model.effective_bias() if hasattr(model, "effective_bias") else model.logit_bias
        has_bias = bool((bias.abs().max().item() > 0.0)) if bias is not None else False
        bias_f = bias.float().view(1, -1) if has_bias else None
        id_tau_buf = getattr(model, "id_inv_tau", None)
        has_id_tau = (
            id_tau_buf is not None
            and id_tau_buf.numel() > 0
            and bool((id_tau_buf - 1.0).abs().max().item() > 1e-6)
        )

        # Flatten windows with doc_idx for balanced multi-GPU sharding (`KNOWN_FAILURES #2`)
        all_w = []
        for d_pos, rec in enumerate(prepared):
            for w_pos, win_t in enumerate(rec["wins"]):
                all_w.append((len(win_t[0]), d_pos, w_pos, win_t))
        if world > 1:
            all_w.sort(key=lambda x: (-x[0], x[1], x[2]))
            my_w = all_w[rank::world]
        else:
            my_w = all_w

        doc_bits = np.zeros(len(prepared), dtype=np.float64)
        tot_syn_bits = 0.0
        tot_cpy_bits = 0.0
        tot_syn_toks = 0
        tot_cpy_toks = 0
        cached_chunks = [] if cache_hidden else None

        for _, d_pos, _, (x_np, pos_np, tgt_np, syn_f, cpy_f) in my_w:
            T_w = len(x_np)
            ids_2d = torch.from_numpy(x_np).to(device=device, dtype=torch.long).unsqueeze(0)
            ids_1d = ids_2d.reshape(-1)
            cu_r, max_r, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id)
            if getattr(model, "is_inkling", False):
                h = model.hidden(ids_1d, cu_r, max(1, int(max_r)))
            else:
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r | (ids_1d == eot_id)) if eot_id >= 0 else (~dk_r)
                h = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, max_r), log_pos=lp_r, sink_local=sl_r)
            pos_t = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(tgt_np).to(device=device, dtype=torch.long)
            prev_t = ids_1d.index_select(0, pos_t)
            h_sel = h.index_select(0, pos_t)
            if cache_hidden:
                cached_chunks.append((h_sel.detach().clone(), tgt_t, prev_t.detach().clone(), int(d_pos)))

            pt_sel = id_tau_buf.index_select(0, prev_t).float().unsqueeze(-1) if has_id_tau else None
            W_cast = W_d.to(h_sel.dtype)
            bits_list = []
            for a0 in range(0, h_sel.shape[0], 2048):
                hs = h_sel[a0 : a0 + 2048]
                ts = tgt_t[a0 : a0 + 2048]
                lg = (hs @ W_cast.t()).float()
                if bias_f is not None:
                    lg = lg + bias_f
                if pt_sel is not None:
                    lg = lg * pt_sel[a0 : a0 + 2048]
                lse = torch.logsumexp(lg, dim=-1)
                tl = lg.gather(1, ts[:, None])[:, 0]
                bits_list.append(((lse - tl) / LN2).double().cpu().numpy())
            b_arr = np.concatenate(bits_list) if bits_list else np.zeros(0, dtype=np.float64)
            doc_bits[d_pos] += float(b_arr.sum())
            if np.any(syn_f):
                tot_syn_bits += float(b_arr[syn_f].sum())
                tot_syn_toks += int(syn_f.sum())
            if np.any(cpy_f):
                tot_cpy_bits += float(b_arr[cpy_f].sum())
                tot_cpy_toks += int(cpy_f.sum())

        if world > 1 and dist.is_initialized():
            pack_t = torch.tensor(
                list(doc_bits) + [tot_syn_bits, tot_cpy_bits, float(tot_syn_toks), float(tot_cpy_toks)],
                dtype=torch.float64, device=device,
            )
            dist.all_reduce(pack_t, op=dist.ReduceOp.SUM)
            arr_g = pack_t.cpu().numpy()
            doc_bits = arr_g[: len(prepared)]
            tot_syn_bits, tot_cpy_bits = float(arr_g[-4]), float(arr_g[-3])
            tot_syn_toks, tot_cpy_toks = int(round(arr_g[-2])), int(round(arr_g[-1]))

        if was_training:
            model.train()

        doc_bytes = np.array([float(r["bytes_args"]) for r in prepared], dtype=np.float64)
        tot_bytes = float(doc_bytes.sum())
        tot_bits = float(doc_bits.sum())
        # Express synth/copy sub-metrics in bits-per-arg-byte share AND bits-per-token/4.0 so sum check holds cleanly
        avg_bpt = tot_bytes / max(1, sum(r["n_ma"] for r in prepared))
        syn_bpb = tot_syn_bits / max(1.0, tot_syn_toks * avg_bpt)
        cpy_bpb = tot_cpy_bits / max(1.0, tot_cpy_toks * avg_bpt)
        res = {
            "args_bpb": round(tot_bits / max(1.0, tot_bytes), 6),
            "synth_bpb": round(syn_bpb, 6),
            "copy_bpb": round(cpy_bpb, 6),
            "synth_share": round(tot_syn_bits / max(1e-9, tot_bits), 4),
            "bytes_args": int(tot_bytes),
            "n_docs": int(len(prepared)),
            "doc_bits": doc_bits,
            "doc_bytes": doc_bytes,
        }
        return res, (cached_chunks, tot_bytes) if cache_hidden else None

    @torch.inference_mode()
    def collect_eval_logprobs(
        self,
        model: M.MHGAU,
        docs: list,
        device: torch.device,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        rank: int = 0,
        world: int = 1,
    ) -> dict:
        """Collects deterministic rank-sharded `[N_args, V]` FP32 `log_softmax` chunks on CPU for zero-VRAM `K=2` OOS calibration."""
        prepared = self.prepare_docs(docs)
        if not prepared:
            return {"n_docs": 0, "doc_ids": [], "doc_bytes": np.zeros(0, dtype=np.float64), "chunks": []}

        was_training = model.training
        model.eval()
        eos_id = int(model.c.get("eos_id", M.EOS_ID))
        eot_id = int(model.c.get("eot_id", -1))
        W_d = model.effective_head_weight()
        bias = model.effective_bias() if hasattr(model, "effective_bias") else model.logit_bias
        has_bias = bool((bias.abs().max().item() > 0.0)) if bias is not None else False
        bias_f = bias.float().view(1, -1) if has_bias else None
        id_tau_buf = getattr(model, "id_inv_tau", None)
        has_id_tau = (
            id_tau_buf is not None
            and id_tau_buf.numel() > 0
            and bool((id_tau_buf - 1.0).abs().max().item() > 1e-6)
        )

        all_w = []
        for d_pos, rec in enumerate(prepared):
            for w_pos, win_t in enumerate(rec["wins"]):
                all_w.append((len(win_t[0]), d_pos, w_pos, win_t))
        if world > 1:
            all_w.sort(key=lambda x: (-x[0], d_p := x[1], x[2]))
            my_w = all_w[rank::world]
        else:
            my_w = all_w

        chunks = []
        for _, d_pos, _, (x_np, pos_np, tgt_np, syn_f, cpy_f) in my_w:
            ids_2d = torch.from_numpy(x_np).to(device=device, dtype=torch.long).unsqueeze(0)
            ids_1d = ids_2d.reshape(-1)
            cu_r, max_r, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id)
            if getattr(model, "is_inkling", False):
                h = model.hidden(ids_1d, cu_r, max(1, int(max_r)))
            else:
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r | (ids_1d == eot_id)) if eot_id >= 0 else (~dk_r)
                h = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, max_r), log_pos=lp_r, sink_local=sl_r)
            pos_t = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            prev_t = ids_1d.index_select(0, pos_t)
            pt_sel = id_tau_buf.index_select(0, prev_t).float().unsqueeze(-1) if has_id_tau else None
            h_sel = h.index_select(0, pos_t)
            W_cast = W_d.to(h_sel.dtype)
            lp_parts = []
            for a0 in range(0, h_sel.shape[0], 2048):
                hs = h_sel[a0 : a0 + 2048]
                lg = (hs @ W_cast.t()).float()
                if bias_f is not None:
                    lg = lg + bias_f
                if pt_sel is not None:
                    lg = lg * pt_sel[a0 : a0 + 2048]
                lp_parts.append(F.log_softmax(lg, dim=-1).cpu())
            lp_cpu = torch.cat(lp_parts, dim=0) if lp_parts else torch.zeros((0, W_d.shape[0]), dtype=torch.float32)
            prev_np = prev_t.detach().cpu().to(torch.int32).numpy().copy()
            chunks.append((int(d_pos), lp_cpu, tgt_np.copy(), syn_f.copy(), cpy_f.copy(), prev_np))

        if was_training:
            model.train()
        doc_bytes = np.array([float(r["bytes_args"]) for r in prepared], dtype=np.float64)
        doc_ids = [int(r["doc_id"]) for r in prepared]
        return {
            "n_docs": int(len(prepared)),
            "vocab_size": int(W_d.shape[0]),
            "doc_ids": doc_ids,
            "doc_bytes": doc_bytes,
            "n_ma_sum": int(sum(r["n_ma"] for r in prepared)),
            "chunks": chunks,
        }


def compute_head_marginal_bias(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    active_train_docs: list,
    vocab_size: int,
    args,
    w_tc_shell: float,
    w_reply: float,
    bos_id: int,
    mode: str = "loss_weighted",
    smoothing_m_over_v: float = 8.0,
    repo_ids: np.ndarray = None,
) -> np.ndarray:
    """Computes static log-marginal `logit_bias` (`Chizat et al., 2026`, `M/V=8`) strictly on `active_train_docs`."""
    V = int(vocab_size)
    m_s = str(mode or "none").strip().lower()
    if m_s in ("", "none", "0", "false", "off") or not active_train_docs:
        return np.zeros(V, dtype=np.float32)

    cat_w = np.zeros(16, dtype=np.float64)
    cat_w[0] = float(args.w_tool)
    cat_w[1] = float(args.w_sys)
    cat_w[2] = float(args.w_user)
    cat_w[3] = float(args.w_think)
    cat_w[4] = float(w_reply)
    cat_w[5] = float(w_tc_shell)
    cat_w[6] = float(args.w_args_synth)
    cat_w[7] = float(args.w_args_copy)
    cat_w[8] = float(args.w_copy_src)
    cat_w[9] = float(args.w_args_copy) * float(args.orphan_scale)

    n_act = len(active_train_docs)
    stride = max(1, n_act // 12000)
    acc = np.zeros(V, dtype=np.float64)
    is_args_only = m_s in ("args_only", "args_only_lse0", "repo_sqrt_args_only_lse0")
    use_lse0 = m_s.endswith("_lse0")
    use_repo_sqrt = m_s.startswith("repo_sqrt_") and (repo_ids is not None)
    repo_cnt = None
    if use_repo_sqrt:
        repo_cnt = {}
        n_rp = len(repo_ids)
        for idx_i in range(0, n_act, stride):
            d_i = int(active_train_docs[idx_i])
            r_id = int(repo_ids[d_i]) if 0 <= d_i < n_rp else -1
            if r_id >= 0:
                repo_cnt[r_id] = repo_cnt.get(r_id, 0) + 1
    for idx_i in range(0, n_act, stride):
        d_i = int(active_train_docs[idx_i])
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi - lo <= 2:
            continue
        w_doc = 1.0
        if repo_cnt is not None and 0 <= d_i < len(repo_ids):
            r_id = int(repo_ids[d_i])
            if r_id >= 0:
                w_doc = 1.0 / math.sqrt(float(max(1, repo_cnt.get(r_id, 1))))
        t_sl = np.asarray(toks[lo + 1 : hi - 1], dtype=np.int64)
        c_sl = np.asarray(cats_mmap[lo + 1 : hi - 1], dtype=np.int64) & 15
        if is_args_only:
            m_arg = (c_sl == 6) | (c_sl == 7) | (c_sl == 9)
            if np.any(m_arg):
                acc += w_doc * np.bincount(t_sl[m_arg], minlength=V)[:V]
        else:
            acc += w_doc * np.bincount(t_sl, weights=cat_w[c_sl], minlength=V)[:V]

    tot_w = float(acc.sum())
    if tot_w <= 0.0:
        return np.zeros(V, dtype=np.float32)
    eff_n = min(tot_w, 50_000_000.0)
    scaled_c = acc * (eff_n / tot_w)
    alpha = max(1.0, float(smoothing_m_over_v))
    p = (scaled_c + alpha) / (eff_n + alpha * float(V))
    log_p = np.log(np.maximum(p, 1e-12))
    if use_lse0:
        m0_lp = float(np.max(log_p))
        lse0 = m0_lp + float(np.log(np.sum(np.exp(log_p - m0_lp))))
        b64 = np.clip(log_p - lse0, -16.0, 4.0)
        if 0 <= int(bos_id) < V:
            b64[int(bos_id)] = min(float(b64[int(bos_id)]), -6.0)
        m1_lp = float(np.max(b64))
        lse1 = m1_lp + float(np.log(np.sum(np.exp(b64 - m1_lp))))
        b = (b64 - lse1).astype(np.float32)
        return b
    b = (log_p - float(np.mean(log_p))).astype(np.float32)
    np.clip(b, -8.0, 8.0, out=b)
    if 0 <= int(bos_id) < V:
        b[int(bos_id)] = min(float(b[int(bos_id)]), -2.0)
    return b


@torch.inference_mode()
def calibrate_repoprior_logit_debias(
    ev: FastArgsBPBEvaluator,
    model: M.MHGAU,
    cal_docs: list,
    n_eff: np.ndarray,
    tf_arr: np.ndarray,
    device: torch.device,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    rank: int = 0,
    world: int = 1,
    cal_head_temp: bool = False,
    use_debias: bool = False,
    base_logit_bias: torch.Tensor = None,
    cal_doc_repos: list = None,
    canon_arr: np.ndarray = None,
    fit_hier_post_id_tau: bool = False,
    min_temp_gain_bpb: float = 0.00015,
    min_id_tau_gain_bpb: float = 0.00015,
    min_gain_bpb: float = 0.0002,
):
    """Joint BF16-exact static `lm_head` temperature + `RepoPrior-LogitDebias` + 2-fold OOS `hier_post_id_tau` on `cal_docs`."""
    V = len(n_eff)
    if getattr(model, "id_inv_tau", None) is not None:
        model.id_inv_tau.fill_(1.0)
    cur_eff = model.effective_bias() if hasattr(model, "effective_bias") else model.logit_bias
    if cur_eff is not None and bool(cur_eff.abs().max().item() > 0.0):
        b_base = cur_eff.detach().to(device=device, dtype=torch.float32).clone()
    elif base_logit_bias is not None:
        b_base = base_logit_bias.detach().to(device=device, dtype=torch.float32).clone()
    else:
        b_base = torch.zeros(V, dtype=torch.float32, device=device)
    if getattr(model.lm_head, "bias", None) is not None:
        model.lm_head.bias.zero_()
        if hasattr(model, "disp_gate"):
            model.disp_gate.fill_(1.0)
    has_b_base = bool(b_base.abs().max().item() > 0.0)
    model.logit_bias.copy_(b_base)
    base_res, cached_pkg = ev.eval_docs(
        model, cal_docs, device, rope_cos, rope_sin, rank=rank, world=world, cache_hidden=True
    )
    if cached_pkg is None or base_res["bytes_args"] <= 0:
        return {
            "inv_temp": 1.0,
            "temp_applied": False,
            "temp_cal_bpb": base_res["args_bpb"],
            "id_tau_applied": False,
            "id_tau_oos_gain_bpb": 0.0,
            "tau": 0.0,
            "n0": 3.0,
            "cal_base_bpb": base_res["args_bpb"],
            "cal_best_bpb": base_res["args_bpb"],
            "cal_gain_bpb": 0.0,
        }

    chunks, tot_bytes = cached_pkg
    raw_base_bpb = float(base_res["args_bpb"])
    cur_base_bpb = raw_base_bpb
    best_inv_temp = 1.0
    temp_applied = False

    # Phase A: BF16-exact static `lm_head` + `b_base` inverse-temperature folding (`0.0 s` inference cost!)
    if cal_head_temp:
        W_orig = model.effective_head_weight().detach().clone()
        b_orig = b_base.clone()
        best_t_bpb = raw_base_bpb
        for inv_t in (0.78, 0.80, 0.82, 0.833, 0.85, 0.87, 0.89, 0.91, 0.93, 0.95, 0.97, 0.99, 1.00, 1.01, 1.02, 1.04, 1.06):
            W_cand = W_orig.float() * float(inv_t)
            b_cand_row = (b_orig * float(inv_t)).view(1, V) if has_b_base else None
            loc_bits = 0.0
            for h_sel, tgt_t, _prev_t, _d_pos in chunks:
                W_d = W_cand.to(h_sel.dtype)
                for a0 in range(0, h_sel.shape[0], 2048):
                    hs = h_sel[a0 : a0 + 2048]
                    ts = tgt_t[a0 : a0 + 2048]
                    lg = (hs @ W_d.t()).float()
                    if b_cand_row is not None:
                        lg = lg + b_cand_row
                    lse = torch.logsumexp(lg, dim=-1)
                    tl = lg.gather(1, ts[:, None])[:, 0]
                    loc_bits += float(((lse - tl) / LN2).double().sum().item())
            if world > 1 and dist.is_initialized():
                t_b = torch.tensor([loc_bits], dtype=torch.float64, device=device)
                dist.all_reduce(t_b, op=dist.ReduceOp.SUM)
                loc_bits = float(t_b.item())
            cand_bpb = loc_bits / max(1.0, float(tot_bytes))
            if abs(float(inv_t) - 1.0) > 1e-6 and cand_bpb < best_t_bpb - float(min_temp_gain_bpb):
                best_t_bpb = cand_bpb
                best_inv_temp = float(inv_t)
        if abs(best_inv_temp - 1.0) > 1e-6:
            model.lm_head.weight.copy_((W_orig.float() * best_inv_temp).to(model.lm_head.weight.dtype))
            model.mark_weights_dirty()
            b_base = b_orig * best_inv_temp
            cur_base_bpb = best_t_bpb
            temp_applied = True

    W_cast = model.effective_head_weight()
    act_mask = (tf_arr >= 6) & (n_eff > 0.0)
    best_bpb = cur_base_bpb
    best_tau, best_n0 = 0.0, 3.0
    best_vec = None

    if use_debias:
        for n0 in (2.0, 3.0, 4.5, 6.0):
            raw_pen = np.zeros(V, dtype=np.float32)
            raw_pen[act_mask] = np.maximum(0.0, np.log(float(n0) / np.maximum(n_eff[act_mask], 1.0)))
            if float(raw_pen.max()) <= 1e-6:
                continue
            pen_gpu = torch.from_numpy(raw_pen).to(device=device, dtype=torch.float32).view(1, V)
            for tau in (0.03, 0.06, 0.10, 0.14, 0.20, 0.28):
                b_row = b_base.view(1, V) + (-float(tau)) * pen_gpu
                loc_bits = 0.0
                for h_sel, tgt_t, _prev_t, _d_pos in chunks:
                    W_d = W_cast.to(h_sel.dtype)
                    for a0 in range(0, h_sel.shape[0], 2048):
                        hs = h_sel[a0 : a0 + 2048]
                        ts = tgt_t[a0 : a0 + 2048]
                        lg = (hs @ W_d.t()).float() + b_row
                        lse = torch.logsumexp(lg, dim=-1)
                        tl = lg.gather(1, ts[:, None])[:, 0]
                        loc_bits += float(((lse - tl) / LN2).double().sum().item())
                if world > 1 and dist.is_initialized():
                    t_b = torch.tensor([loc_bits], dtype=torch.float64, device=device)
                    dist.all_reduce(t_b, op=dist.ReduceOp.SUM)
                    loc_bits = float(t_b.item())
                cand_bpb = loc_bits / max(1.0, float(tot_bytes))
                if cand_bpb < best_bpb - float(min_gain_bpb):
                    best_bpb = cand_bpb
                    best_tau = float(tau)
                    best_n0 = float(n0)
                    best_vec = b_row.view(V).detach().clone()

    if world > 1 and dist.is_initialized():
        cal_ctrl = torch.tensor(
            [
                1.0 if temp_applied else 0.0,
                float(best_inv_temp),
                float(best_tau),
                float(best_n0),
                float(cur_base_bpb),
                float(best_bpb),
            ],
            dtype=torch.float64,
            device=device,
        )
        dist.broadcast(cal_ctrl, src=0)
        temp_applied = bool(cal_ctrl[0].item() > 0.5)
        best_inv_temp = float(cal_ctrl[1].item())
        best_tau = float(cal_ctrl[2].item())
        best_n0 = float(cal_ctrl[3].item())
        cur_base_bpb = float(cal_ctrl[4].item())
        best_bpb = float(cal_ctrl[5].item())
        if cal_head_temp:
            if temp_applied:
                model.lm_head.weight.copy_((W_orig.float() * best_inv_temp).to(model.lm_head.weight.dtype))
                b_base = b_orig * best_inv_temp
            else:
                model.lm_head.weight.copy_(W_orig.to(model.lm_head.weight.dtype))
                b_base = b_orig
            model.mark_weights_dirty()
        if use_debias and best_tau > 0.0:
            raw_pen_sync = np.zeros(V, dtype=np.float32)
            raw_pen_sync[act_mask] = np.maximum(0.0, np.log(float(best_n0) / np.maximum(n_eff[act_mask], 1.0)))
            best_vec = b_base + ((-float(best_tau)) * torch.from_numpy(raw_pen_sync).to(device=device, dtype=torch.float32))
        else:
            best_vec = None

    b_final = best_vec if best_vec is not None else b_base
    model.logit_bias.copy_(b_final)

    # Phase C: 2-Fold Repo-Disjoint Empirical-Bayes `hier_post_id_tau` pooled by canonical surface row (`~0.1s` fit, `0.05s` score)
    id_tau_applied = False
    id_tau_oos_gain = 0.0
    prepared_cal = ev.prepare_docs(cal_docs)
    do_id_tau = bool(
        fit_hier_post_id_tau
        and getattr(model, "id_inv_tau", None) is not None
        and len(prepared_cal) >= 4
    )
    if do_id_tau:
        s_grid = (0.80, 0.85, 0.89, 0.93, 0.96, 0.98, 1.00, 1.02, 1.04, 1.08, 1.13, 1.19, 1.26)
        idx_one = 6
        k_s = len(s_grid)
        doc_repo_map = (
            {int(d_i): str(rk) for d_i, rk in zip(cal_docs, cal_doc_repos)}
            if cal_doc_repos
            else {}
        )
        repo_bytes = {}
        for d_pos_i, rec_i in enumerate(prepared_cal):
            rk_i = doc_repo_map.get(int(rec_i["doc_id"]), "") or f"__doc_{d_pos_i}"
            repo_bytes[rk_i] = repo_bytes.get(rk_i, 0.0) + float(rec_i["bytes_args"])
        fold_by_repo = {}
        f_acc = [0.0, 0.0]
        for rk_i, b_i in sorted(repo_bytes.items(), key=lambda kv: (-kv[1], kv[0])):
            f_pick = 0 if f_acc[0] <= f_acc[1] else 1
            fold_by_repo[rk_i] = f_pick
            f_acc[f_pick] += b_i
        doc_fold = [
            fold_by_repo[doc_repo_map.get(int(rec_i["doc_id"]), "") or f"__doc_{d_pos_i}"]
            for d_pos_i, rec_i in enumerate(prepared_cal)
        ]
        if len(set(doc_fold)) < 2:
            doc_fold = [i & 1 for i in range(len(prepared_cal))]

        repo_keys_sorted = sorted(repo_bytes.keys())
        repo_to_rid = {rk_i: r_idx for r_idx, rk_i in enumerate(repo_keys_sorted)}
        doc_rid = [
            repo_to_rid[doc_repo_map.get(int(rec_i["doc_id"]), "") or f"__doc_{d_pos_i}"]
            for d_pos_i, rec_i in enumerate(prepared_cal)
        ]
        n_cal_repos = max(1, len(repo_keys_sorted))
        rcap_val = 8.0
        repo_tok_cnt = torch.zeros((n_cal_repos, V), dtype=torch.float32, device=device)
        ones_buf = None
        for _h_s, _t_s, prev_t, d_pos_c in chunks:
            if prev_t.numel() == 0:
                continue
            r_id_c = int(doc_rid[int(d_pos_c)]) if 0 <= int(d_pos_c) < len(doc_rid) else 0
            if ones_buf is None or ones_buf.numel() < prev_t.numel():
                ones_buf = torch.ones((max(2048, int(prev_t.numel())),), dtype=torch.float32, device=device)
            repo_tok_cnt[r_id_c].index_add_(0, prev_t, ones_buf[: prev_t.numel()])
        if world > 1 and dist.is_initialized():
            dist.all_reduce(repo_tok_cnt, op=dist.ReduceOp.SUM)
        repo_tok_w = (rcap_val / repo_tok_cnt.clamp(min=rcap_val)).to(torch.float64)

        fold_bits_t = torch.zeros((2, V, k_s), dtype=torch.float64, device=device)
        fold_bits_rcap_t = torch.zeros((2, V, k_s), dtype=torch.float64, device=device)
        W_eff_now = model.effective_head_weight()
        has_bf = bool(b_final.abs().max().item() > 0.0)
        b_row_now = b_final.view(1, V) if has_bf else None
        for h_sel, tgt_t, prev_t, d_pos_c in chunks:
            f_id = int(doc_fold[int(d_pos_c)]) if 0 <= int(d_pos_c) < len(doc_fold) else 0
            r_id_c = int(doc_rid[int(d_pos_c)]) if 0 <= int(d_pos_c) < len(doc_rid) else 0
            w_row_r = repo_tok_w[r_id_c]
            W_d = W_eff_now.to(h_sel.dtype)
            for a0 in range(0, h_sel.shape[0], 1024):
                hs = h_sel[a0 : a0 + 1024]
                ts = tgt_t[a0 : a0 + 1024]
                ps = prev_t[a0 : a0 + 1024]
                lg = (hs @ W_d.t()).float()
                if b_row_now is not None:
                    lg = lg + b_row_now
                tl0 = lg.gather(1, ts[:, None])[:, 0]
                cols = []
                for s_val in s_grid:
                    cols.append(((torch.logsumexp(lg * float(s_val), dim=-1) - float(s_val) * tl0) / LN2).to(torch.float64))
                mat = torch.stack(cols, dim=-1)
                fold_bits_t[f_id].index_add_(0, ps, mat)
                w_ps = w_row_r.index_select(0, ps).unsqueeze(-1)
                fold_bits_rcap_t[f_id].index_add_(0, ps, mat * w_ps)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(fold_bits_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(fold_bits_rcap_t, op=dist.ReduceOp.SUM)

        tau_sync = torch.ones(V + 3, dtype=torch.float32, device=device)
        tau_sync[0] = 0.0
        tau_sync[1] = float(best_bpb)
        tau_sync[2] = 0.0
        if rank == 0:
            try:
                fb_np = fold_bits_t.cpu().numpy()
                fb_rcap_np = fold_bits_rcap_t.cpu().numpy()
                s_np = np.asarray(s_grid, dtype=np.float64)
                c_map = (
                    np.clip(np.asarray(canon_arr, dtype=np.int64)[:V], 0, V - 1)
                    if (canon_arr is not None and len(canon_arr) >= V)
                    else np.arange(V, dtype=np.int64)
                )
                grp_bits = np.zeros((2, V, k_s), dtype=np.float64)
                for f_i in (0, 1):
                    np.add.at(grp_bits[f_i], c_map, fb_rcap_np[f_i])
                base_f0 = float(fb_np[0, :, idx_one].sum())
                base_f1 = float(fb_np[1, :, idx_one].sum())
                base_oos_bits = base_f0 + base_f1
                best_oos_bits = base_oos_bits
                best_pair = None
                v_arange = np.arange(V, dtype=np.int64)
                for lam_c, lam_v in ((4.0, 12.0), (8.0, 24.0), (16.0, 48.0), (32.0, 96.0), (64.0, 192.0)):
                    f_oos = [0.0, 0.0]
                    for val_f in (0, 1):
                        tr_f = 1 - val_f
                        pen_c = 0.5 * float(lam_c) * ((s_np[None, :] - 1.0) ** 2)
                        g_can = np.argmin(grp_bits[tr_f] + pen_c, axis=1)
                        s_prior_v = s_np[g_can[c_map]]
                        pen_v = 0.5 * float(lam_v) * ((s_np[None, :] - s_prior_v[:, None]) ** 2)
                        g_tok = np.argmin(fb_rcap_np[tr_f] + pen_v, axis=1)
                        f_oos[val_f] = float(fb_np[val_f, v_arange, g_tok].sum())
                    cand_oos = f_oos[0] + f_oos[1]
                    if f_oos[0] < base_f0 and f_oos[1] < base_f1 and cand_oos < best_oos_bits:
                        best_oos_bits = cand_oos
                        best_pair = (lam_c, lam_v)
                oos_gain_bpb = (base_oos_bits - best_oos_bits) / max(1.0, float(tot_bytes))
                if best_pair is not None and oos_gain_bpb >= float(min_id_tau_gain_bpb):
                    lc_f, lv_f = best_pair[0] * 1.4, best_pair[1] * 1.4
                    fb_all = fb_rcap_np[0] + fb_rcap_np[1]
                    gb_all = grp_bits[0] + grp_bits[1]
                    g_can_all = np.argmin(gb_all + 0.5 * lc_f * ((s_np[None, :] - 1.0) ** 2), axis=1)
                    s_pr_all = s_np[g_can_all[c_map]]
                    g_tok_all = np.argmin(fb_all + 0.5 * lv_f * ((s_np[None, :] - s_pr_all[:, None]) ** 2), axis=1)
                    tau_vec = s_np[g_tok_all].astype(np.float32)
                    in_sample_bpb = float((fb_np[0] + fb_np[1])[v_arange, g_tok_all].sum()) / max(1.0, float(tot_bytes))
                    tau_sync[0] = 1.0
                    tau_sync[1] = float(best_bpb - oos_gain_bpb)
                    tau_sync[2] = float(oos_gain_bpb)
                    tau_sync[3:] = torch.from_numpy(tau_vec).to(device=device, dtype=torch.float32)
                    _ = in_sample_bpb
            except BaseException:
                traceback.print_exc()
        if world > 1 and dist.is_initialized():
            dist.broadcast(tau_sync, src=0)
        if bool(tau_sync[0].item() > 0.5):
            id_tau_applied = True
            best_bpb = float(tau_sync[1].item())
            id_tau_oos_gain = float(tau_sync[2].item())
            model.id_inv_tau.copy_(tau_sync[3:])

    return {
        "inv_temp": best_inv_temp,
        "temp_applied": temp_applied,
        "temp_cal_bpb": round(cur_base_bpb, 6),
        "id_tau_applied": id_tau_applied,
        "id_tau_oos_gain_bpb": round(id_tau_oos_gain, 6),
        "tau": best_tau,
        "n0": best_n0,
        "cal_base_bpb": round(raw_base_bpb, 6),
        "cal_best_bpb": round(best_bpb, 6),
        "cal_gain_bpb": round(raw_base_bpb - best_bpb, 6),
    }


def paired_bootstrap_ci(
    bits_ctrl: np.ndarray, bytes_ctrl: np.ndarray, bits_arm: np.ndarray, bytes_arm: np.ndarray, n_boot: int = 2000, seed: int = 42
):
    """Paired session-level bootstrap 95% CI for `delta_bpb = arm_bpb - ctrl_bpb` (negative = arm wins)."""
    n = min(len(bits_ctrl), len(bits_arm))
    if n < 2:
        return 0.0, 0.0, 0.0
    b0, y0 = bits_ctrl[:n], bytes_ctrl[:n]
    b1, y1 = bits_arm[:n], bytes_arm[:n]
    point = float(b1.sum() / max(1.0, y1.sum()) - b0.sum() / max(1.0, y0.sum()))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    s_b0 = b0[idx].sum(axis=1)
    s_y0 = np.maximum(1.0, y0[idx].sum(axis=1))
    s_b1 = b1[idx].sum(axis=1)
    s_y1 = np.maximum(1.0, y1[idx].sum(axis=1))
    diffs = (s_b1 / s_y1) - (s_b0 / s_y0)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return round(point, 6), round(float(lo), 6), round(float(hi), 6)


def build_homo_conj_lut(ctok: M.CopyTikTok) -> np.ndarray:
    """Builds exact case-conjugate token lookup `conj_lut[v] -> v_conj` (`-1` if none) for `HomoConj-Smooth`."""
    V = int(ctok.vocab_size)
    lut = np.full(V, -1, dtype=np.int64)
    by_low = collections.defaultdict(list)
    for tid in range(V):
        b = ctok.piece_bytes[tid]
        if not b or len(b) < 2:
            continue
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if any(c.isalpha() for c in s):
            by_low[s.lower()].append((tid, s))
    for grp in by_low.values():
        if len(grp) < 2:
            continue
        low_id = next((tid for tid, s in grp if s.islower()), None)
        cap_id = next((tid for tid, s in grp if s[0].isupper() and (len(s) == 1 or s[1:].islower())), None)
        if low_id is not None and cap_id is not None and low_id != cap_id:
            lut[low_id] = cap_id
            lut[cap_id] = low_id
    return lut


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.norm_h = torch.nn.Parameter(torch.ones(hidden))
        self.norm_e = torch.nn.Parameter(torch.ones(hidden))
        self.proj = torch.nn.Linear(2 * hidden, hidden, bias=False)
        self.out_norm = torch.nn.Parameter(torch.ones(hidden))
        with torch.no_grad():
            torch.nn.init.trunc_normal_(self.proj.weight, std=1.0 / math.sqrt(2 * hidden), a=-0.06, b=0.06)

    def forward(self, h_sel: torch.Tensor, e_sel: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        hn = M.rms_norm(h_sel, self.norm_h, self.eps)
        en = M.rms_norm(e_sel.to(dt), self.norm_e, self.eps)
        cat_he = torch.cat([hn, en], dim=-1)
        y = F.linear(cat_he, self.proj.weight.to(dt))
        return M.rms_norm(h_sel + y, self.out_norm, self.eps)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only `k={2,3}` Tool-Call Multi-Token Prediction adapter (`0.00s` inference overhead)."""

    def __init__(self, hidden: int, vocab: int, chunk: int, device: torch.device, max_rows: int = 8192):
        super().__init__()
        self.max_rows = int(max_rows)
        self.h2 = _MTPHorizonHead(hidden).to(device)
        self.h3 = _MTPHorizonHead(hidden).to(device)
        self.ws = CK.DenseBF16CEWorkspace(
            min(int(chunk), self.max_rows), int(vocab), int(hidden), device, world=1, alloc_wgrad=False
        )
        self.zero_a = torch.zeros(self.max_rows, dtype=torch.float32, device=device)
        self.base_wd = 0.01
        self.peak_lr = 0.0
        self.opt = torch.optim.AdamW(
            self.parameters(), lr=1e-3, betas=(0.9, 0.95), weight_decay=self.base_wd, fused=(device.type == "cuda")
        )

    def zero_grads(self):
        self.opt.zero_grad(set_to_none=True)

    def compute_loss(
        self,
        h: torch.Tensor,
        ids_1d: torch.Tensor,
        tgt_1d: torch.Tensor,
        cat_1d: torch.Tensor,
        val_1d: torch.Tensor,
        dk_1d: torch.Tensor,
        embed_fn,
        head_act: torch.Tensor,
        T: int,
        opt_world: int = 1,
        logit_bias: torch.Tensor = None,
    ) -> torch.Tensor:
        N = h.shape[0]
        if N < 4 or T < 4:
            return h.sum() * 0.0
        B_loc = N // T
        W_det = head_act.detach()
        cat_2d = cat_1d.view(B_loc, T)
        val_2d = val_1d.view(B_loc, T)
        dk_2d = dk_1d.view(B_loc, T)

        # Horizon +2: predict `tgt[b, t+1]` from `(h[b, t], emb(tgt[b, t]))` on assistant/tool tokens (`cat >= 4`)
        m2 = val_2d[:, :-1] & val_2d[:, 1:] & dk_2d[:, 1:] & (cat_2d[:, 1:] >= 4)
        c2 = cat_2d[:, 1:]
        w2_cand = torch.where((c2 == 6) | (c2 == 7), 1.5, 1.0).to(torch.float32) * m2.to(torch.float32)
        k2 = min(self.max_rows, B_loc * (T - 1))
        w_s2, flat_m2 = torch.topk(w2_cand.reshape(-1), k=k2, largest=True, sorted=False)
        idx2 = (flat_m2 // (T - 1)) * T + (flat_m2 % (T - 1))

        # Horizon +3: predict `tgt[b, t+2]` from `(h[b, t], 0.5*(emb(tgt[b, t]) + emb(tgt[b, t+1])))`
        m3 = m2[:, :-1] & val_2d[:, 2:] & dk_2d[:, 2:] & (cat_2d[:, 2:] >= 4)
        c3 = cat_2d[:, 2:]
        w3_cand = torch.where((c3 == 6) | (c3 == 7), 1.5, 1.0).to(torch.float32) * m3.to(torch.float32)
        k3 = min(self.max_rows, B_loc * (T - 2))
        w_s3, flat_m3 = torch.topk(w3_cand.reshape(-1), k=k3, largest=True, sorted=False)
        idx3 = (flat_m3 // (T - 2)) * T + (flat_m3 % (T - 2))

        wm_mtp = torch.stack([w_s2.sum(), w_s3.sum()])
        if int(opt_world) > 1 and dist.is_initialized():
            dist.all_reduce(wm_mtp, op=dist.ReduceOp.AVG)

        with torch.no_grad():
            e_s2 = embed_fn(tgt_1d.index_select(0, idx2)).detach()
            e_s3 = 0.5 * (
                embed_fn(tgt_1d.index_select(0, idx3)).detach()
                + embed_fn(tgt_1d.index_select(0, idx3 + 1)).detach()
            )

        h_s2 = h.index_select(0, idx2)
        t_s2 = tgt_1d.index_select(0, idx2 + 1)
        z2 = self.h2(h_s2, e_s2)
        l2 = CK.FusedDenseBF16CE.apply(
            z2, W_det, t_s2, w_s2, self.zero_a[: z2.shape[0]], wm_mtp[0], None, 8.0,
            self.ws, None, None, None, None, 0.0, False, None, logit_bias, 0.0,
        )

        h_s3 = h.index_select(0, idx3)
        t_s3 = tgt_1d.index_select(0, idx3 + 2)
        z3 = self.h3(h_s3, e_s3)
        l3 = CK.FusedDenseBF16CE.apply(
            z3, W_det, t_s3, w_s3, self.zero_a[: z3.shape[0]], wm_mtp[1], None, 8.0,
            self.ws, None, None, None, None, 0.0, False, None, logit_bias, 0.0,
        )
        return 0.65 * l2 + 0.35 * l3

    @torch.no_grad()
    def step(self, lr: float, world: int = 1):
        use_dist = (int(world) > 1) and dist.is_initialized()
        has_any = False
        for p in self.parameters():
            if p.grad is not None:
                has_any = True
                if use_dist:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            elif use_dist:
                p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        if not has_any:
            return
        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        lr_f = float(lr)
        if lr_f > self.peak_lr:
            self.peak_lr = lr_f
        wd_scale = (lr_f / self.peak_lr) if self.peak_lr > 1e-12 else 1.0
        for g in self.opt.param_groups:
            g["lr"] = lr_f
            g["weight_decay"] = self.base_wd * wd_scale
        self.opt.step()


def clock_wsd_schedule(
    prog: float, warmup_frac: float, wsd_decay: float, peak_lr: float, min_lr_mult: float = 0.08,
    schedule_type: str = "wsd",
):
    """Warmup-Stable-Decay (`1-sqrt` cooldown) or AIR (`arXiv 2610.40362`) schedule returning `(lr, mom_cd_frac)`."""
    p = max(0.0, min(1.0, float(prog)))
    wf = max(1e-4, min(0.25, float(warmup_frac)))
    if p < wf:
        return float(peak_lr) * (p / wf), 0.0
    if str(schedule_type) == "air":
        u = min(1.0, (p - wf) / max(1e-6, 1.0 - wf))
        f_u = max(0.0, 1.5 * ((1.0 + 8.0 * u) ** -0.5) - 0.5)
        mult = float(min_lr_mult) + (1.0 - float(min_lr_mult)) * f_u
        cd = max(0.0, min(1.0, (p - 0.65) / 0.35))
        return float(peak_lr) * mult, cd
    df = max(0.02, min(0.90, float(wsd_decay)))
    stable_end = max(wf + 1e-4, 1.0 - df)
    if p <= stable_end:
        return float(peak_lr), 0.0
    cd = min(1.0, (p - stable_end) / max(1e-6, 1.0 - stable_end))
    # Linear WSD cooldown (`wsd_decay=0.78`, `min_lr_mult=0.015`: preserves full exploration area through Stage 2)
    mult = float(min_lr_mult) + (1.0 - float(min_lr_mult)) * (1.0 - cd)
    return float(peak_lr) * mult, cd


def fball_lr_integral_scale(
    prog: float, warmup_frac: float, wsd_decay: float, min_lr_mult: float, final_scale: float = 1.0,
    schedule_type: str = "wsd",
) -> float:
    """Closed-form WSD / AIR LR-integral contracting Frobenius ball (`@sr-33` `fball-late07` & `@sr-57` `norm-ball-decay`)."""
    r_f = float(final_scale)
    if abs(r_f - 1.0) <= 1e-6:
        return 1.0
    p = max(0.0, min(1.0, float(prog)))
    wf = max(1e-4, min(0.25, float(warmup_frac)))
    m = float(min_lr_mult)
    a_w = 0.5 * wf
    if str(schedule_type) == "air":
        ld = max(1e-6, 1.0 - wf)
        a_tot = max(1e-8, a_w + ld * (m + 0.25 * (1.0 - m)))
        if p <= wf:
            cum = 0.5 * (p * p) / wf
        else:
            u = min(1.0, (p - wf) / ld)
            int_f = 0.375 * (math.sqrt(1.0 + 8.0 * u) - 1.0) - 0.5 * u
            cum = a_w + ld * (m * u + (1.0 - m) * int_f)
        frac = max(0.0, min(1.0, cum / a_tot))
        return 1.0 - (1.0 - r_f) * frac
    df = max(0.02, min(0.90, float(wsd_decay)))
    s = max(wf + 1e-4, 1.0 - df)
    ld = max(1e-6, 1.0 - s)
    a_s = max(0.0, s - wf)
    a_d = 0.5 * ld * (1.0 + m)
    a_tot = max(1e-8, a_w + a_s + a_d)
    if p <= wf:
        cum = 0.5 * (p * p) / wf
    elif p <= s:
        cum = a_w + (p - wf)
    else:
        c = min(1.0, (p - s) / ld)
        cum = a_w + a_s + ld * (c - 0.5 * (1.0 - m) * c * c)
    frac = max(0.0, min(1.0, cum / a_tot))
    return 1.0 - (1.0 - r_f) * frac


def _attach_surface_rows_if_enabled(
    model: M.MHGAU, ctok: M.CopyTikTok, tagger: ToolArgsTokenTagger, use_emb: bool, use_head: bool = False
):
    if not use_emb and not use_head:
        model.set_surface_rows(None)
        model.set_head_surface_rows(None)
        return
    spec_ids = list(ctok.special_tokens.values()) + list(getattr(ctok, "system_bodies", {}).values())
    s_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=spec_ids)
    if use_emb:
        model.set_surface_rows(s_rows)
        LEX.zero_non_owner_(model.embed.weight, model.surface_rows)
    else:
        model.set_surface_rows(None)
    if use_head:
        model.set_head_surface_rows(s_rows)
        LEX.zero_non_owner_(model.lm_head.weight, model.head_surface_rows)
    else:
        model.set_head_surface_rows(None)


def make_model_config(args, ctok: M.CopyTikTok, eot_id: int, overrides: dict = None) -> dict:
    arch_raw = str((overrides or {}).get("arch", getattr(args, "arch", "mhgau"))).strip().lower()
    if arch_raw in ("inkling", "inkling2", "inkling_2_mini"):
        hidden = int((overrides or {}).get("hidden", args.hidden))
        heads = int((overrides or {}).get("heads", args.heads))
        head_dim = int((overrides or {}).get("head_dim", args.head_dim))
        ink_inter_def = int(getattr(args, "ink_inter", 3072)) if hidden >= 512 else 3 * hidden
        inter = int((overrides or {}).get("inter", (overrides or {}).get("mlp_dim", ink_inter_def)))
        ink_kv_req = int((overrides or {}).get("kv_heads", getattr(args, "ink_kv_heads", 4)))
        ink_kv = max(1, min(heads, ink_kv_req))
        while ink_kv > 1 and (heads % ink_kv) != 0:
            ink_kv -= 1
        layers_def = int(getattr(args, "ink_layers", 18)) if hidden >= 512 else int(args.layers)
        layers = int((overrides or {}).get("layers", layers_def))
        seq_l = int(args.seq_len)
        d_rel_req = int((overrides or {}).get("d_rel", getattr(args, "ink_d_rel", 16)))
        d_rel_eff = d_rel_req if hidden >= 512 else min(d_rel_req, max(8, head_dim // 2))
        re_req = int((overrides or {}).get("rel_extent", getattr(args, "ink_rel_extent", 512)))
        sw_req = int((overrides or {}).get("sliding_window_size", getattr(args, "ink_sliding_window", 512)))
        rel_ext_eff = re_req if seq_l >= re_req else max(128, seq_l)
        sw_eff = sw_req if seq_l >= sw_req else max(64, seq_l // 2)
        near_eff = min(int(getattr(args, "ink_fourier_near", 64)), max(32, rel_ext_eff // 2))
        freqs_eff = min(int(getattr(args, "ink_fourier_freqs", 32)), max(4, (rel_ext_eff - near_eff) // 2))
        fe_req = int((overrides or {}).get("full_every", getattr(args, "ink_full_every", 6)))
        fo_req = int((overrides or {}).get("full_attn_offset", getattr(args, "ink_full_offset", 5)))
        ab_req = int((overrides or {}).get("n_layers_per_attn_res_block", getattr(args, "ink_ar_block", 6)))
        if layers >= 6:
            full_every_eff = max(1, fe_req)
            full_off_eff = fo_req % max(1, full_every_eff)
            ar_blk_eff = max(1, ab_req)
            ve_ev_eff = max(1, int(getattr(args, "ink_ve_every", 3)))
        else:
            full_every_eff = max(2, layers // 2)
            full_off_eff = min(fo_req, max(0, layers - 1)) % full_every_eff
            ar_blk_eff = max(1, min(ab_req, max(1, layers // 2)))
            ve_ev_eff = max(1, min(int(getattr(args, "ink_ve_every", 3)), ar_blk_eff))
        cfg = dict(
            M.IT.INKLING_CONFIG,
            arch="inkling2",
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            eot_id=int(eot_id),
            hidden=hidden,
            inter=inter,
            mlp_dim=inter,
            layers=layers,
            heads=heads,
            kv_heads=ink_kv,
            head_dim=head_dim,
            sliding_window_size=sw_eff,
            d_rel=d_rel_eff,
            rel_extent=rel_ext_eff,
            fourier_rel_near=near_eff,
            fourier_rel_freqs=freqs_eff,
            full_every=full_every_eff,
            full_attn_offset=full_off_eff,
            n_layers_per_attn_res_block=ar_blk_eff,
            ar_reset_boundary=bool((overrides or {}).get("ar_reset_boundary", getattr(args, "ink_ar_reset_boundary", 1))),
            log_scaling_n_floor=int(getattr(args, "ink_log_n_floor", 8192)),
            log_scaling_alpha=float(getattr(args, "ink_log_alpha", 0.10)),
            rope_dim=int(args.rope_dim),
            rope_theta=float(args.rope_theta),
            seq_len=seq_l,
            loop_num_passes=int(getattr(args, "ink_loop_passes", 1)),
            use_dense_ve=bool(getattr(args, "ink_use_dense_ve", 0)),
            ve_mode=str(getattr(args, "ink_ve_mode", "lexmix")),
            ve_every=ve_ev_eff,
            ve_bias_init=float(getattr(args, "ink_ve_bias_init", -1.5)),
            use_sublayer_scale=bool(getattr(args, "ink_use_sublayer_scale", 1)),
            use_smear=bool(getattr(args, "ink_use_smear", 1)),
            smear_mode=str(getattr(args, "ink_smear_mode", "convex")),
            use_hydra_mem=bool(getattr(args, "ink_use_hydra_mem", 1)),
            hydra_rows=int(getattr(args, "ink_hydra_rows", 8192)),
            hydra_source0=bool((overrides or {}).get("hydra_source0", getattr(args, "ink_hydra_source0", 1))),
            hydra_l0_attn=bool(getattr(args, "ink_hydra_l0_attn", 0)),
            hydra_prime_offset=int((overrides or {}).get("hydra_prime_offset", getattr(args, "ink_hydra_prime_offset", 0))),
            use_holo_dual=bool((overrides or {}).get("use_holo_dual", getattr(args, "ink_use_holo_dual", 0))),
            use_xsa_full=bool((overrides or {}).get("use_xsa_full", getattr(args, "ink_use_xsa_full", 0))),
            use_canon_d=bool(getattr(args, "ink_use_canon_d", 1)),
            use_canon_ac=bool(getattr(args, "ink_use_canon_ac", 1)),
            use_mlp_x0=bool(getattr(args, "ink_use_mlp_x0", 1)),
            mlp_x0_init=float(getattr(args, "mlp_x0_init", 0.08)),
            head_bias=bool(getattr(args, "ink_head_bias", 1)),
            checkpoint_loop=bool(getattr(args, "ink_checkpoint_loop", 0)),
        )
        if overrides:
            clamped_keys = ("arch", "kv_heads", "sliding_window_size", "rel_extent", "full_every", "full_attn_offset", "n_layers_per_attn_res_block")
            for k, v in overrides.items():
                if v is not None and k not in clamped_keys:
                    cfg[k] = v
            if "mlp_dim" in (overrides or {}) and "inter" not in (overrides or {}):
                cfg["inter"] = int(cfg["mlp_dim"])
            else:
                cfg["mlp_dim"] = int(cfg["inter"])
            cfg["arch"] = "inkling2"
            cfg["kv_heads"] = ink_kv
        return cfg

    hidden = int(args.hidden)
    mlp_dim = int(args.mlp_dim) if int(args.mlp_dim) > 0 else 2 * hidden
    cfg = dict(
        M.CONFIG,
        arch="mhgau",
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=int(eot_id),
        hidden=hidden,
        mlp_dim=mlp_dim,
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        gate_groups=int(args.gate_groups),
        rope_dim=int(args.rope_dim),
        rope_theta=float(args.rope_theta),
        seq_len=int(args.seq_len),
        parcae_spec=str(args.parcae_spec),
        completep_base=int(args.completep_base),
        attn_out_init_scale=float(args.attn_out_init_scale),
        use_mlp_x0=bool(getattr(args, "use_mlp_x0", 0)),
        mlp_x0_init=float(getattr(args, "mlp_x0_init", 0.1)),
    )
    if overrides:
        for k, v in overrides.items():
            if v is not None:
                cfg[k] = v
                if k == "hidden" and int(args.mlp_dim) <= 0 and "mlp_dim" not in overrides:
                    cfg["mlp_dim"] = 2 * int(v)
        cfg["arch"] = "mhgau"
    return cfg


def _resolve_arm_model_ov(args, spec: dict) -> dict:
    ov = dict(spec.get("model_ov") or {})
    L_base = int(args.layers)
    if L_base == 12:
        return ov
    L_safe = max(4, L_base)
    if ov.get("parcae_spec"):
        ov["layers"] = L_safe
        ov["parcae_spec"] = f"1+2x{L_safe - 2}+1"
        ov["completep_base"] = L_safe
    elif int(ov.get("layers", 12)) > 12:
        ov["layers"] = max(L_safe + 2, int(round(L_safe * 20.0 / 12.0)))
        ov["parcae_spec"] = ""
        ov["completep_base"] = L_safe
    else:
        ov["layers"] = L_safe
        ov["parcae_spec"] = ""
        ov["completep_base"] = L_safe
    return ov


ARM_SPECS = [
    {
        "arm_id": 0,
        "name": "Arm0_ctrl_12L",
        "desc": "12L x 768D pure-static baseline (sr-35/exp04 + sr-30/noptr)",
        "model_ov": {"layers": 12, "parcae_spec": "", "completep_base": 12},
        "repohill": False,
        "logit_debias": False,
        "bounded_rho": False,
        "emb_wd": 0.0,
        "norm_wd": 0.0,
    },
    {
        "arm_id": 1,
        "name": "Arm1_B31_1a_RepoHill",
        "desc": "(B31-1a) Smooth cross-repo dispersion loss curve (n0=3.0, gamma=0.50, floor=0.45)",
        "model_ov": {"layers": 12, "parcae_spec": "", "completep_base": 12},
        "repohill": True,
        "hill_n0": 3.0,
        "hill_gamma": 0.50,
        "hill_floor": 0.45,
        "logit_debias": False,
        "bounded_rho": False,
        "emb_wd": 0.0,
        "norm_wd": 0.0,
    },
    {
        "arm_id": 2,
        "name": "Arm2_B31_1ab_StrongHill_Debias",
        "desc": "(B31-1a+1b) Strong RepoHill (n0=4.5, gamma=0.65, floor=0.32) + static RepoPrior-LogitDebias",
        "model_ov": {"layers": 12, "parcae_spec": "", "completep_base": 12},
        "repohill": True,
        "hill_n0": 4.5,
        "hill_gamma": 0.65,
        "hill_floor": 0.32,
        "logit_debias": True,
        "bounded_rho": False,
        "emb_wd": 0.0,
        "norm_wd": 0.0,
    },
    {
        "arm_id": 3,
        "name": "Arm3_B31_2_Parcae_12p20v",
        "desc": "(B31-2) Parcae looped core '2+2x8+2' (12 phys -> 20 logical visits, per-visit VE/Norm/Skip)",
        "model_ov": {"layers": 12, "parcae_spec": "2+2x8+2", "completep_base": 12},
        "repohill": False,
        "logit_debias": False,
        "bounded_rho": False,
        "emb_wd": 0.0,
        "norm_wd": 0.0,
    },
    {
        "arm_id": 4,
        "name": "Arm4_ctrl_20L_unshared",
        "desc": "20L x 768D unshared larger model control (fewer passes at equal wall time vs Arm0/Arm3)",
        "model_ov": {"layers": 20, "parcae_spec": "", "completep_base": 12},
        "repohill": False,
        "logit_debias": False,
        "bounded_rho": False,
        "emb_wd": 0.0,
        "norm_wd": 0.0,
    },
    {
        "arm_id": 5,
        "name": "Arm5_B31_4a_BoundedRHO",
        "desc": "(B31-4a) Strictly bounded (<=1.0, floor=0.35) online memorization-drop RHO",
        "model_ov": {"layers": 12, "parcae_spec": "", "completep_base": 12},
        "repohill": False,
        "logit_debias": False,
        "bounded_rho": True,
        "rho_floor": 0.35,
        "emb_wd": 0.0,
        "norm_wd": 0.0,
    },
    {
        "arm_id": 6,
        "name": "Arm6_B31_4b_PairSymWD_SphSWA",
        "desc": "(B31-4b) Centered emb_wd=0.02 + PairSym-ScaleWD=0.05 + Frobenius-Sphere SWA",
        "model_ov": {"layers": 12, "parcae_spec": "", "completep_base": 12},
        "repohill": False,
        "logit_debias": False,
        "bounded_rho": False,
        "emb_wd": 0.02,
        "norm_wd": 0.05,
    },
    {
        "arm_id": 7,
        "name": "Arm7_B31_Combo_Parcae_Hill_WD_Debias",
        "desc": "(B31-Combo) Parcae '2+2x8+2' + RepoHill + PairSymWD + SphereSWA + RepoPrior-LogitDebias",
        "model_ov": {"layers": 12, "parcae_spec": "2+2x8+2", "completep_base": 12},
        "repohill": True,
        "hill_n0": 3.5,
        "hill_gamma": 0.55,
        "hill_floor": 0.40,
        "logit_debias": True,
        "bounded_rho": False,
        "emb_wd": 0.02,
        "norm_wd": 0.05,
    },
]


def _compute_bounded_rho_mult(
    goff: torch.Tensor,
    val_1d: torch.Tensor,
    rho_first_q: torch.Tensor,
    rho_last_q: torch.Tensor,
    rho_floor: float = 0.35,
) -> torch.Tensor:
    """Computes strictly bounded `[rho_floor, 1.0]` online memorization-drop RHO weight in ~0.02 ms."""
    has_g = val_1d & (goff >= 0) & (goff < rho_first_q.shape[0])
    g_safe = goff.clamp(min=0, max=max(0, rho_first_q.shape[0] - 1))
    q0 = rho_first_q.index_select(0, g_safe)
    seen_prev = has_g & (q0 > 0)
    if not bool(seen_prev.any().item()):
        return None
    ql = rho_last_q.index_select(0, g_safe)
    nll0 = (q0.to(torch.float32) - 1.0) * 0.025
    nlll = (ql.to(torch.float32) - 1.0) * 0.025
    drop = (nll0 - nlll).clamp(min=0.0)
    # 1) Already memorized or trivially predictable tokens (`nlll < 0.45`): smooth sqrt ramp down to `rho_floor`
    w_mem = (nlll / 0.45).clamp(min=0.0, max=1.0).sqrt().clamp(min=float(rho_floor), max=1.0)
    # 2) Persistent high-loss unlearnable repo-UUID / hash noise (`nlll > 4.2` & `drop < 0.15`): cap at `0.55`
    is_noise = (nlll > 4.2) & (drop < 0.15)
    w_cand = torch.where(is_noise, torch.full_like(w_mem, max(float(rho_floor), 0.55)), w_mem)
    return torch.where(seen_prev, w_cand, torch.ones_like(w_mem))


@torch.no_grad()
def _update_bounded_rho_tables(
    goff: torch.Tensor,
    val_1d: torch.Tensor,
    tok_nll: torch.Tensor,
    rho_first_q: torch.Tensor,
    rho_last_q: torch.Tensor,
):
    has_g = val_1d & (goff >= 0) & (goff < rho_first_q.shape[0])
    idx = torch.nonzero(has_g, as_tuple=False).reshape(-1)
    if idx.numel() == 0:
        return
    g_idx = goff.index_select(0, idx)
    q_val = (tok_nll.index_select(0, idx).clamp(min=0.0, max=6.35) * 40.0).round().to(torch.uint8) + 1
    prev0 = rho_first_q.index_select(0, g_idx)
    unseen_m = prev0 == 0
    if bool(unseen_m.any().item()):
        rho_first_q.index_copy_(0, g_idx[unseen_m], q_val[unseen_m])
    rho_last_q.index_copy_(0, g_idx, q_val)


def _run_training_core(
    *,
    arm_tag: str,
    model: M.MHGAU,
    opt: OZ.ShardedSplitMuonH,
    ctok: M.CopyTikTok,
    conj_lut_gpu: torch.Tensor,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    pack_fn,
    epoch_cache: dict,
    ev: FastArgsBPBEvaluator,
    cal_docs: list,
    unseen_test_docs: list,
    seen_probe_docs: list,
    n_eff: np.ndarray,
    tf_arr: np.ndarray,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    args,
    device: torch.device,
    opt_rank: int,
    opt_world: int,
    use_step_clock: bool,
    wall_budget_s: float,
    milestone_steps: tuple = (),
    repohill_cfg: dict = None,
    use_logit_debias: bool = False,
    use_bounded_rho: bool = False,
    rho_floor: float = 0.35,
    g_off_map: np.ndarray = None,
    n_rho_toks: int = 0,
    log_prefix: str = "",
    verbose: bool = True,
    hot_swap_meta_fn=None,
    base_logit_bias: torch.Tensor = None,
    cal_doc_repos: list = None,
    extra_allowed_tiers: set = None,
    extra_manifests_io: list = None,
    extra_max_frac_ov: float = None,
    extra_cd_zero_at_ov: float = None,
    wsd_decay_ov: float = None,
    pema_start_ov: float = None,
    swa_start_ov: float = None,
    data_seed_ov: int = None,
    lr_mult_ov: float = None,
):
    """Unified zero-drift training + milestone eval + SWA + LogitDebias engine for both `8arm` and `ddp_full`."""
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    eot_id = int(model.c.get("eot_id", -1))
    eos_id = int(model.c.get("eos_id", M.EOS_ID))
    bos_id = int(ctok.bos_id)
    eff_data_seed = int(args.seed if data_seed_ov is None else data_seed_ov)
    eff_wsd_decay = float(args.wsd_decay if wsd_decay_ov is None else wsd_decay_ov)
    eff_swa_start = float(args.swa_start if swa_start_ov is None else swa_start_ov)
    eff_pema_start = float(getattr(args, "pema_start", 0.78) if pema_start_ov is None else pema_start_ov)
    eff_lr_mult = float(args.lr_mult if lr_mult_ov is None else lr_mult_ov)
    use_burst_clamp = bool(getattr(args, "burst_clamp", 1)) and (getattr(model.lm_head, "bias", None) is not None)
    bc_start = float(getattr(args, "burst_clamp_start", 0.56))
    bc_end = max(bc_start + 0.02, float(getattr(args, "burst_clamp_end", 0.78)))
    bc_final = float(getattr(args, "burst_clamp_final", 0.20))

    b_base_t = (
        base_logit_bias.detach().to(device=device, dtype=torch.float32).contiguous()
        if (base_logit_bias is not None and bool(base_logit_bias.abs().max().item() > 0.0))
        else None
    )

    def _burst_gate_at(p_val: float) -> float:
        if not use_burst_clamp:
            return 1.0
        if p_val <= bc_start:
            return 1.0
        if p_val >= bc_end:
            return bc_final
        u_bc = (p_val - bc_start) / max(1e-6, bc_end - bc_start)
        return bc_final + 0.5 * (1.0 - bc_final) * (1.0 + math.cos(math.pi * u_bc))

    def _restore_base_bias(disp_val: float = None):
        if b_base_t is not None:
            model.logit_bias.copy_(b_base_t)
        else:
            model.logit_bias.zero_()
        if getattr(model, "id_inv_tau", None) is not None:
            model.id_inv_tau.fill_(1.0)
        if hasattr(model, "disp_gate") and disp_val is not None:
            model.disp_gate.fill_(float(disp_val))

    _restore_base_bias(1.0)

    T_s2 = int(args.seq_len)
    T_s1 = max(256, min(T_s2, int(args.stage1_seq_len)))
    B_s2 = max(opt_world, int(args.batch_s2) * opt_world)
    B_s1 = max(opt_world, B_s2 * max(1, T_s2 // max(1, T_s1)))
    N_loc_max = max((B_s1 // opt_world) * T_s1, (B_s2 // opt_world) * T_s2)
    ce_chunk = min(N_loc_max, int(args.ce_chunk))

    ce_ws = CK.DenseBF16CEWorkspace(ce_chunk, V, D, device, world=opt_world, alloc_wgrad=True)
    if model.head_surface_rows is not None:
        ce_ws.surf_rows = model.head_surface_rows
    head_works_list = [] if opt_world > 1 else None
    args_stats_buf = torch.zeros(2, dtype=torch.float32, device=device)

    mtp = (
        ToolCallMTPAdapter(D, V, min(4096, ce_chunk), device, max_rows=min(8192, N_loc_max))
        if float(args.lambda_mtp) > 0.0
        else None
    )

    rope_cos, rope_sin = M.rope_tables(
        max(T_s1, T_s2),
        int(model.c.get("rope_dim", 32)),
        float(model.c.get("rope_theta", 1_000_000.0)),
        device,
    )

    # KNOWN_FAILURES #7: Stage-2 (`32,768` single-doc `max_seqlen=T_s2`) peak-VRAM preflight + kernel warmup at t=0s
    # Zero parameter mutation (`zero_grads()` without `step()`), with synchronized 66 GiB / OOM `checkpoint_loop` guard!
    run_pf = (
        (device.type == "cuda" and T_s2 >= 4096)
        or (os.environ.get("NANOTB_TEST_PREFLIGHT") == "1" and T_s2 >= 256)
    )
    if run_pf and bool(args.preflight_peak_step):
        def _exec_preflight_once():
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            bl_s2 = max(1, B_s2 // opt_world)
            N_pf = bl_s2 * T_s2
            ids_pf = torch.zeros((bl_s2, T_s2), dtype=torch.long, device=device)
            cu_pf, mx_pf, pos_pf, dk_pf = M.doc_boundaries_and_pos(ids_pf, eos_id)
            ids_pf_1d = ids_pf.reshape(-1)
            tgt_pf = torch.ones(N_pf, dtype=torch.long, device=device)
            cat_pf = torch.full((N_pf,), 6, dtype=torch.uint8, device=device)
            val_pf = dk_pf.clone()
            w_pf = val_pf.to(torch.float32)
            wm_pf = w_pf.sum()
            ww_pf = (
                dist.all_reduce(wm_pf, op=dist.ReduceOp.AVG, async_op=True)
                if (opt_world > 1 and dist.is_initialized())
                else None
            )
            opt.zero_grads()
            if mtp is not None:
                mtp.zero_grads()
            if getattr(model, "is_inkling", False):
                h_pf = model.hidden(ids_pf_1d, cu_pf, max(1, int(mx_pf)))
            else:
                cos_pf = rope_cos.index_select(0, pos_pf)
                sin_pf = rope_sin.index_select(0, pos_pf)
                lp_pf = torch.log1p(pos_pf.to(torch.float32) * (1.0 / 16.0))
                sl_pf = ~dk_pf
                h_pf = model.hidden(
                    ids_pf_1d, cos_pf, sin_pf, dk_pf, cu_pf, max(1, int(mx_pf)),
                    log_pos=lp_pf, sink_local=sl_pf,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            b_pf = model.effective_bias() if hasattr(model, "effective_bias") else b_base_t
            loss_pf = CK.FusedDenseBF16CE.apply(
                h_pf, opt.head_act, tgt_pf, w_pf, w_pf, wm_pf, ww_pf, 1.0,
                ce_ws, opt.g_head_sh, head_works_list, args_stats_buf,
                None, 0.0, True, None, b_pf, float(getattr(args, "z_loss", 0.0)),
            )
            if mtp is not None:
                loss_pf = loss_pf + float(args.lambda_mtp) * mtp.compute_loss(
                    h_pf, ids_pf_1d, tgt_pf, cat_pf, val_pf, dk_pf, model.embed_tokens, opt.head_act, T_s2,
                    opt_world=opt_world, logit_bias=(b_pf.detach() if b_pf is not None else None),
                )
            loss_pf.backward()
            if head_works_list:
                for wk in head_works_list:
                    wk.wait()
                head_works_list.clear()
            opt.zero_grads()
            if mtp is not None:
                mtp.zero_grads()
            args_stats_buf.zero_()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        pf_oom = False
        try:
            _exec_preflight_once()
        except RuntimeError as exc_pf:
            if (
                "out of memory" in str(exc_pf).lower()
                and getattr(model, "is_inkling", False)
                and not bool(model.c.get("checkpoint_loop", False))
            ):
                pf_oom = True
                if head_works_list:
                    for wk in head_works_list:
                        try:
                            wk.wait()
                        except Exception:
                            pass
                    head_works_list.clear()
                opt.zero_grads()
                if mtp is not None:
                    mtp.zero_grads()
                args_stats_buf.zero_()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            else:
                raise

        peak_gib = (torch.cuda.max_memory_allocated(device) / float(1024 ** 3)) if device.type == "cuda" else 0.0
        need_ckpt = bool(
            getattr(model, "is_inkling", False)
            and not bool(model.c.get("checkpoint_loop", False))
            and (pf_oom or peak_gib > 66.0)
        )
        if opt_world > 1 and dist.is_initialized():
            nc_t = torch.tensor([1 if need_ckpt else 0], dtype=torch.int32, device=device)
            dist.all_reduce(nc_t, op=dist.ReduceOp.MAX)
            need_ckpt = bool(int(nc_t.item()) > 0)
        if need_ckpt:
            model.c["checkpoint_loop"] = True
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if verbose and opt_rank == 0:
                print(
                    f"{log_prefix}[preflight] [{arm_tag}] peak_gib={peak_gib:.2f} oom={int(pf_oom)} -> "
                    f"enabling checkpoint_loop=True and re-verifying",
                    flush=True,
                )
            _exec_preflight_once()
            peak_gib = (torch.cuda.max_memory_allocated(device) / float(1024 ** 3)) if device.type == "cuda" else 0.0
        if verbose and opt_rank == 0 and device.type == "cuda":
            print(
                f"{log_prefix}[preflight] [{arm_tag}] arch={model.c.get('arch', 'mhgau')} "
                f"peak_gib={peak_gib:.2f} ckpt={int(bool(model.c.get('checkpoint_loop', False)))}",
                flush=True,
            )

    # Optional (B31-1a) RepoHill smooth cross-repo universality curve
    w_univ_gpu = None
    if repohill_cfg is not None:
        w_np = build_repohill_weights(
            n_eff,
            tf_arr,
            n0=float(repohill_cfg.get("n0", 3.0)),
            gamma=float(repohill_cfg.get("gamma", 0.50)),
            w_floor=float(repohill_cfg.get("w_floor", 0.45)),
        )
        w_univ_gpu = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

    # Optional (B31-4a) Bounded-MemDrop-RHO online tables (`2 bytes/token`, zero extra forward pass)
    rho_first_q = None
    rho_last_q = None
    tok_nll_buf = None
    eff_goff_map = g_off_map if (use_bounded_rho and g_off_map is not None and n_rho_toks > 0) else None
    if eff_goff_map is not None:
        rho_first_q = torch.zeros(int(n_rho_toks), dtype=torch.uint8, device=device)
        rho_last_q = torch.zeros(int(n_rho_toks), dtype=torch.uint8, device=device)
        tok_nll_buf = torch.zeros(N_loc_max, dtype=torch.float32, device=device)

    cat_lut_cpu = torch.zeros(16, dtype=torch.float32)
    cat_lut_gpu = torch.zeros(16, dtype=torch.float32, device=device)
    # Zero conjugate smoothing on `<tool_args>` (`6,7,9`): apply HomoConj-CE only to context (`0:tool, 2:user, 3:think, 8:copy_src`)
    conj_cat_gpu = torch.tensor(
        [True, False, True, True, False, False, False, False, True, False] + [False] * 6,
        dtype=torch.bool, device=device,
    )
    has_conj = bool((conj_lut_gpu >= 0).any().item()) and (float(args.beta_conj) > 0.0)
    base_scale = ((512.0 / float(D)) ** 0.5) * eff_lr_mult
    peak_muon_lr = float(args.base_muon_lr) * base_scale
    peak_adam_lr = float(args.base_adam_lr) * base_scale
    anneal_min_dead = 1.0 if float(anneal_min) >= 0.999 else 0.25
    anneal_min_src = 1.0 if float(anneal_min) >= 0.999 else 0.50
    stable_end = max(float(args.warmup_frac) + 1e-4, 1.0 - eff_wsd_decay)

    max_steps = int(args.max_steps)
    s1_frac = float(getattr(args, "stage1_frac", 0.18))
    use_s1 = (T_s1 < T_s2) and ((int(args.stage1_steps) > 0) if max_steps > 0 else (s1_frac > 0.0 and int(args.stage1_steps) > 0))
    cur_stage = 1 if use_s1 else 2
    cur_T = T_s1 if cur_stage == 1 else T_s2
    cur_B = B_s1 if cur_stage == 1 else B_s2
    win_list_loader = [model.get_visit_provider(v).window for v in range(model.n_visits)]
    mounted_extra_manifests = list(extra_manifests_io) if extra_manifests_io else []
    use_win_retag = bool(getattr(args, "window_antecedent_retag", 0))

    eff_argdense_k = max(1, int(getattr(args, "argdense_k", 1)))
    loader = StageLoader(
        toks, cats_mmap, cur_T, cur_B, opt_rank, opt_world, eff_data_seed, bos_id, eos_id,
        args.work_match_block, epoch_cache, pack_fn, start_ep=0, start_frac=0.0,
        autostart=False, orphan_damp=True, orphan_prefix=args.orphan_prefix, g_off_map=eff_goff_map,
        allowed_extra_tiers=extra_allowed_tiers,
        window_antecedent_retag=use_win_retag, canon_lut=ev.tagger.canon_lut,
        argdense_k=eff_argdense_k,
    )
    loader.layer_windows = win_list_loader
    if mounted_extra_manifests:
        loader.mount_extra_shards(mounted_extra_manifests)
    if hot_swap_meta_fn is not None:
        new_m0 = hot_swap_meta_fn(epoch_cache)
        if new_m0:
            mounted_extra_manifests.extend(new_m0)
            loader.mount_extra_shards(new_m0)
    loader.start()

    milestone_set = set(int(m) for m in milestone_steps if int(m) > 0)
    milestones_out = {}
    swa_every = max(1, int(args.swa_every))

    eff_extra_max_frac = float(getattr(args, "extra_max_frac", 0.42) if extra_max_frac_ov is None else extra_max_frac_ov)
    eff_extra_cd_zero_at = float(getattr(args, "extra_cd_zero_at", 0.80) if extra_cd_zero_at_ov is None else extra_cd_zero_at_ov)
    extra_enabled = bool(str(getattr(args, "extra_specs", "")).strip()) and eff_extra_max_frac > 0.0
    extra_min_passes = float(getattr(args, "extra_min_passes", 0.0))
    extra_ramp_passes = max(0.01, float(getattr(args, "extra_ramp_passes", 0.02)))
    extra_max_frac = eff_extra_max_frac
    extra_anneal_start = float(getattr(args, "extra_anneal_start", 0.60))
    extra_anneal_end = max(extra_anneal_start + 0.02, eff_extra_cd_zero_at)
    extra_cd_end_frac = float(getattr(args, "extra_cd_end_frac", 0.0))
    z_loss_cur = float(getattr(args, "z_loss", 0.0))

    step = 0
    s1_steps_done = 0
    prim_s1_steps_done = 0
    tot_tokens_global = 0
    prim_tokens_global = 0
    extra_tokens_global = 0
    extra_steps_done = 0
    p_extra_cur = 0.0
    prim_passes_cur = 0.0
    paused_eval_s = 0.0
    if opt_world > 1 and dist.is_initialized():
        wb_sync = torch.tensor([float(wall_budget_s)], dtype=torch.float64, device=device)
        dist.broadcast(wb_sync, src=0)
        wall_budget_s = float(wb_sync.item())

    t_loop0 = time.perf_counter()
    last_log_t = t_loop0
    ema_loss = None
    ema_args_bpb = None
    cur_epoch_seen = 0

    try:
        while True:
            if max_steps > 0 and step >= max_steps:
                break
            raw_wall = time.perf_counter() - t_loop0
            elapsed_train = raw_wall - paused_eval_s
            stop_now = (max_steps <= 0) and (
                elapsed_train >= wall_budget_s or raw_wall >= wall_budget_s + 28.0
            )
            if opt_world > 1 and dist.is_initialized():
                # Rank 0 is the single source of truth for wall-clock stop, `prog`, `prim_passes_cur`, & `extra_steps_done`
                loop_ctrl = torch.tensor(
                    [
                        float(elapsed_train),
                        float(raw_wall),
                        1.0 if stop_now else 0.0,
                        float(prim_passes_cur),
                        float(extra_steps_done),
                    ],
                    dtype=torch.float64,
                    device=device,
                )
                dist.broadcast(loop_ctrl, src=0)
                elapsed_train = float(loop_ctrl[0].item())
                raw_wall = float(loop_ctrl[1].item())
                stop_now = bool(loop_ctrl[2].item() > 0.5)
                prim_passes_sync = float(loop_ctrl[3].item())
                extra_steps_sync = float(loop_ctrl[4].item())
            else:
                prim_passes_sync = float(prim_passes_cur)
                extra_steps_sync = float(extra_steps_done)
            if stop_now:
                break

            # Deterministic rank-synchronized Stage 1 (`16K`) -> Stage 2 (`32K`) transition at `prog = stage1_frac` (wall mode) or `stage1_steps` (step mode)
            prog_pre = (
                (float(step) / float(max(1, max_steps)))
                if max_steps > 0
                else (elapsed_train / max(1.0, float(wall_budget_s)))
            )
            s1_done = (step >= int(args.stage1_steps)) if max_steps > 0 else (prog_pre >= s1_frac)
            if cur_stage == 1 and s1_done:
                ep_s1, frac_s1 = loader.cursor_state(prim_s1_steps_done)
                if opt_world > 1 and dist.is_initialized():
                    s1_cur_t = torch.tensor([float(ep_s1), float(frac_s1)], dtype=torch.float64, device=device)
                    dist.broadcast(s1_cur_t, src=0)
                    ep_s1 = int(round(float(s1_cur_t[0].item())))
                    frac_s1 = float(s1_cur_t[1].item())
                loader.stop()
                if hot_swap_meta_fn is not None:
                    new_m = hot_swap_meta_fn(epoch_cache)
                    if new_m:
                        mounted_extra_manifests.extend(new_m)
                cur_stage = 2
                cur_T, cur_B = T_s2, B_s2
                loader = StageLoader(
                    toks, cats_mmap, cur_T, cur_B, opt_rank, opt_world, eff_data_seed, bos_id, eos_id,
                    args.work_match_block, epoch_cache, pack_fn, start_ep=ep_s1, start_frac=frac_s1,
                    autostart=False, orphan_damp=True, orphan_prefix=args.orphan_prefix, g_off_map=eff_goff_map,
                    allowed_extra_tiers=extra_allowed_tiers,
                    window_antecedent_retag=use_win_retag, canon_lut=ev.tagger.canon_lut,
                    argdense_k=eff_argdense_k,
                )
                loader.layer_windows = win_list_loader
                if mounted_extra_manifests:
                    loader.mount_extra_shards(mounted_extra_manifests)
                loader.set_extra_prob(p_extra_cur)
                loader.start()

            if hot_swap_meta_fn is not None and step > 0 and (step & 31) == 0:
                new_m = hot_swap_meta_fn(None)
                if new_m:
                    mounted_extra_manifests.extend(new_m)
                    loader.mount_extra_shards(new_m)

            if use_step_clock:
                clock.start()

            ids_1d, cu_1d, mx_len, pos_1d, dk_1d, tgt_1d, cat_1d, val_1d, goff_1d, ep_cur, ep_frac, is_extra = loader.next(device)
            cur_epoch_seen = max(cur_epoch_seen, int(ep_cur))
            prim_passes_cur = max(prim_passes_cur, float(ep_cur) + float(ep_frac))
            if opt_world <= 1 or not dist.is_initialized():
                prim_passes_sync = float(prim_passes_cur)
            N_loc = int(ids_1d.shape[0])

            prog = (
                (float(step) / float(max(1, max_steps)))
                if max_steps > 0
                else (elapsed_train / max(1.0, float(wall_budget_s)))
            )
            lr, mom_cd_frac = clock_wsd_schedule(
                prog, args.warmup_frac, eff_wsd_decay, peak_muon_lr, args.min_lr_mult,
                schedule_type=args.lr_schedule,
            )
            adam_lr = peak_adam_lr * (lr / max(1e-12, peak_muon_lr))

            # Decoupled `prog`-anchored + primary-epoch-gated `/data/train/extra/` mixing:
            # invariant `r_prim_cap = (prim_passes_sync / prog) / prim_frac_sync` guarantees `>=1` primary pass on fast runs!
            if extra_enabled and prim_passes_sync >= extra_min_passes and prog < extra_anneal_end:
                r_up = min(1.0, (prim_passes_sync - extra_min_passes) / extra_ramp_passes) if extra_min_passes > 0.0 else 1.0
                ep_gate = 1.0
                if bool(getattr(args, "extra_epoch_gate", 1)) and step >= 8 and prog >= 0.03:
                    prim_frac_sync = max(0.20, 1.0 - (extra_steps_sync / float(max(1, step))))
                    r_prim_cap = (prim_passes_sync / max(prog, 0.03)) / prim_frac_sync
                    e_lo = float(getattr(args, "extra_ep_lo", 0.85))
                    e_hi = max(e_lo + 0.10, float(getattr(args, "extra_ep_hi", 1.95)))
                    ep_gate = max(0.0, min(1.0, (r_prim_cap - e_lo) / (e_hi - e_lo)))
                p_peak = extra_max_frac * r_up * ep_gate
                if prog <= extra_anneal_start:
                    p_extra_cur = p_peak
                else:
                    ex_u = min(1.0, (prog - extra_anneal_start) / max(1e-6, extra_anneal_end - extra_anneal_start))
                    p_extra_cur = extra_cd_end_frac + (p_peak - extra_cd_end_frac) * (1.0 - ex_u)
            else:
                p_extra_cur = extra_cd_end_frac if extra_enabled else 0.0
            loader.set_extra_prob(p_extra_cur)

            # Decoupled late target-focus annealing (`prog >= 0.68` for context/dead/src, `prog in [0.70, 0.90]` for synth/copy -> 1.0)
            a_prog = max(0.0, min(1.0, (prog - 0.68) / 0.32))
            p_cal = max(0.0, min(1.0, (prog - 0.70) / 0.20))
            af_ctx = 1.0 - (1.0 - float(anneal_min)) * a_prog
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
            w6_cur = (1.0 - p_cal) * float(args.w_args_synth) + p_cal * float(args.w_args)
            w7_cur = (1.0 - p_cal) * float(args.w_args_copy) + p_cal * float(args.w_args)
            cat_lut_cpu[0] = float(args.w_tool) * af_dead
            cat_lut_cpu[1] = float(args.w_sys) * af_ctx
            cat_lut_cpu[2] = float(args.w_user) * af_ctx
            cat_lut_cpu[3] = float(args.w_think) * af_dead
            cat_lut_cpu[4] = float(w_reply) * af_ctx
            cat_lut_cpu[5] = float(w_tc_shell)
            cat_lut_cpu[6] = w6_cur
            cat_lut_cpu[7] = w7_cur
            cat_lut_cpu[8] = float(args.w_copy_src) * af_src
            cat_lut_cpu[9] = w7_cur * float(args.orphan_scale)
            if is_extra:
                cat_lut_cpu[1] = 0.0
            if is_extra and bool(getattr(args, "extra_uniform_nonsys", 0)):
                # Ablatable uniform non-system loss on foreign `extra/` shards
                w_ex = float(getattr(args, "w_extra_nonsys", 1.0))
                cat_lut_cpu[0] = w_ex
                cat_lut_cpu[1] = 0.0
                for _ci in range(2, 10):
                    cat_lut_cpu[_ci] = w_ex
            elif is_extra and bool(args.extra_role_gate):
                # ExtraRoleGate (`sr-29` `#b7d098f`, `sr-35` `#04556b5`): focus extra-pool gradient on `<tool_args>` + `copy_src`
                cat_lut_cpu[0] *= 0.40
                cat_lut_cpu[1] = 0.0
                cat_lut_cpu[2] *= 0.45
                cat_lut_cpu[3] *= 0.20
                cat_lut_cpu[4] *= 0.20
                cat_lut_cpu[5] *= 0.25
                cat_lut_cpu[6] *= 1.08
            cat_lut_gpu.copy_(cat_lut_cpu, non_blocking=True)

            cat_idx = cat_1d.to(torch.long)
            w_tok = cat_lut_gpu.index_select(0, cat_idx)
            if w_univ_gpu is not None:
                # (B31-1a) RepoHill: downweight low-repo-entropy tokens on uncopied targets (`cat != 7` & `cat != 8`)
                un_m = (cat_1d != 7) & (cat_1d != 8)
                w_tok = torch.where(un_m, w_tok * w_univ_gpu.index_select(0, tgt_1d), w_tok)
            if eff_goff_map is not None and goff_1d is not None and ep_cur >= 1:
                rho_m = _compute_bounded_rho_mult(goff_1d, val_1d, rho_first_q, rho_last_q, rho_floor=rho_floor)
                if rho_m is not None:
                    w_tok = w_tok * rho_m
            w_tok = torch.where(val_1d, w_tok, torch.zeros_like(w_tok))
            a_mask = (val_1d & ((cat_1d == 6) | (cat_1d == 7) | (cat_1d == 9))).to(torch.float32)

            w_mean = w_tok.sum()
            w_work = (
                dist.all_reduce(w_mean, op=dist.ReduceOp.AVG, async_op=True)
                if (opt_world > 1 and dist.is_initialized())
                else None
            )

            conj_scale = 0.0 if prog >= 0.92 else (1.0 if prog <= 0.20 else (1.0 - (prog - 0.20) / 0.72))
            beta_c = (float(args.beta_conj) * conj_scale) if has_conj else 0.0
            if beta_c > 0.0:
                raw_conj = conj_lut_gpu.index_select(0, tgt_1d)
                conj_tgt = torch.where(val_1d & conj_cat_gpu.index_select(0, cat_idx), raw_conj, -1)
            else:
                conj_tgt = None

            opt.zero_grads()
            if mtp is not None:
                mtp.zero_grads()

            if getattr(model, "is_inkling", False):
                h = model.hidden(ids_1d, cu_1d, max(1, int(mx_len)))
            else:
                cos_s = rope_cos.index_select(0, pos_1d)
                sin_s = rope_sin.index_select(0, pos_1d)
                lp_s = torch.log1p(pos_1d.to(torch.float32) * (1.0 / 16.0))
                sl_s = (~dk_1d | (ids_1d == eot_id)) if eot_id >= 0 else (~dk_1d)
                h = model.hidden(
                    ids_1d, cos_s, sin_s, dk_1d, cu_1d, max(1, int(mx_len)),
                    log_pos=lp_s, sink_local=sl_s,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )

            if hasattr(model, "disp_gate"):
                model.disp_gate.fill_(_burst_gate_at(prog))
            b_step = model.effective_bias() if hasattr(model, "effective_bias") else b_base_t
            h_ce = (
                F.dropout(h, p=float(args.head_dropout), training=True)
                if (float(args.head_dropout) > 0.0 and prog < 0.90)
                else h
            )
            nll_out_slice = tok_nll_buf[:N_loc] if tok_nll_buf is not None else None
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt_1d, w_tok, a_mask, w_mean, w_work, 1.0,
                ce_ws, opt.g_head_sh, head_works_list, args_stats_buf,
                conj_tgt, beta_c, True, nll_out_slice, b_step, z_loss_cur,
            )

            if eff_goff_map is not None and goff_1d is not None and nll_out_slice is not None:
                _update_bounded_rho_tables(goff_1d, val_1d, nll_out_slice, rho_first_q, rho_last_q)

            mtp_scale = 0.0 if prog >= 0.70 else (1.0 if prog <= 0.20 else (1.0 - (prog - 0.20) / 0.50))
            lam_mtp = float(args.lambda_mtp) * mtp_scale
            if mtp is not None and lam_mtp > 1e-5:
                loss_mtp = mtp.compute_loss(
                    h, ids_1d, tgt_1d, cat_1d, val_1d, dk_1d, model.embed_tokens, opt.head_act, cur_T,
                    opt_world=opt_world, logit_bias=(b_step.detach() if b_step is not None else None),
                )
                loss_tot = loss_main + lam_mtp * loss_mtp
            else:
                loss_tot = loss_main

            loss_tot.backward()

            b_mult = float(N_loc * opt_world) / 262144.0
            fball_prog = (
                min(prog, min(eff_wsd_decay, eff_swa_start))
                if bool(getattr(args, "clamp_fball_at_swa", 1))
                else prog
            )
            fball_cur = fball_lr_integral_scale(
                fball_prog, args.warmup_frac, eff_wsd_decay, args.min_lr_mult,
                final_scale=float(args.fball_final_scale), schedule_type=args.lr_schedule,
            )
            # AdamC (`arXiv 2506.02285`): `lambda_t = lambda * eta_t / eta_max` keeps normalized layers in steady state
            emb_wd_m = (
                max(0.0, min(1.0, lr / max(1e-12, peak_muon_lr)))
                if bool(args.emb_wd_cooldown_anneal)
                else 1.0
            )
            opt.step(
                lr, adam_lr, ce_ws.gW_fp32_pad, head_works_list,
                mom_cd_frac=mom_cd_frac, batch_mult=b_mult,
                fball_scale=fball_cur, emb_wd_mult=emb_wd_m,
            )
            if mtp is not None and lam_mtp > 1e-5:
                mtp.step(adam_lr * 0.5, world=opt_world)

            step += 1
            if cur_stage == 1:
                s1_steps_done += 1
                if not is_extra:
                    prim_s1_steps_done += 1
            step_toks_g = N_loc * opt_world
            tot_tokens_global += step_toks_g
            if is_extra:
                extra_tokens_global += step_toks_g
                extra_steps_done += 1
            else:
                prim_tokens_global += step_toks_g

            # Post-extra target-domain EDM2 Power-EMA (`u_pema in (0, 1]`, `Karras et al. 2024`) + constant-sphere SWA
            is_snap_step = (step % swa_every == 0) or (max_steps > 0 and step == max_steps)
            if is_snap_step:
                if prog >= eff_pema_start and p_extra_cur <= 1e-9:
                    u_pema = max(1e-4, min(1.0, (prog - eff_pema_start) / max(1e-4, 1.0 - eff_pema_start)))
                    opt.update_pema(u_pema, gamma=float(getattr(args, "pema_gamma", 3.0)))
                if prog >= eff_swa_start:
                    opt.update_swa()

            if use_step_clock:
                clock_keep_going = clock.stop()
            else:
                clock_keep_going = True

            l_val = float(loss_main.detach().item())
            ema_loss = l_val if ema_loss is None else (0.95 * ema_loss + 0.05 * l_val)
            a_cnt = float(args_stats_buf[1].item())
            if a_cnt > 0.0:
                a_bpb_step = (float(args_stats_buf[0].item()) / a_cnt) / (LN2 * 4.0)
                ema_args_bpb = a_bpb_step if ema_args_bpb is None else (0.95 * ema_args_bpb + 0.05 * a_bpb_step)

            now_t = time.perf_counter()
            if verbose and opt_rank == 0 and (step == 1 or step % 100 == 0 or now_t - last_log_t >= 25.0):
                el_s = (now_t - t_loop0) - paused_eval_s
                tps = tot_tokens_global / max(1e-3, el_s)
                ex_sh_n, _, ex_pool_t = loader.extra_pool_stats()
                ex_str = (
                    f" p_ex={p_extra_cur:.2f} exM={extra_tokens_global / 1e6:.1f}/{ex_pool_t / 1e6:.0f}M({ex_sh_n}sh)"
                    if (extra_enabled or ex_sh_n > 0)
                    else ""
                )
                print(
                    f"{log_prefix}[{arm_tag}] step={step} stg={cur_stage} pass={prim_passes_cur:.2f} "
                    f"toks={tot_tokens_global / 1e6:.1f}M{ex_str} lr={lr:.5f} loss={ema_loss:.4f} "
                    f"tr_abpb={ema_args_bpb or 0.0:.4f} swa={opt.swa_n} t={el_s:.1f}s ({tps / 1e3:.1f}k tok/s)",
                    flush=True,
                )
                last_log_t = now_t

            # Equal-token milestone evaluation (timer paused so training wall budget is unconfounded!)
            if step in milestone_set and (unseen_test_docs or seen_probe_docs):
                t_ev0 = time.perf_counter()
                opt.sync_fp32_to_model()
                _restore_base_bias(_burst_gate_at(prog))
                u_m, _ = ev.eval_docs(
                    model, unseen_test_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world
                )
                s_m, _ = ev.eval_docs(
                    model, seen_probe_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world
                )
                gap_m = round(float(u_m["args_bpb"]) - float(s_m["args_bpb"]), 6)
                milestones_out[f"step_{step}"] = {
                    "step": int(step),
                    "tokens_M": round(tot_tokens_global / 1e6, 2),
                    "epoch": int(ep_cur),
                    "train_s": round((t_ev0 - t_loop0) - paused_eval_s, 2),
                    "unseen_bpb": u_m["args_bpb"],
                    "unseen_synth_bpb": u_m["synth_bpb"],
                    "unseen_copy_bpb": u_m["copy_bpb"],
                    "seen_bpb": s_m["args_bpb"],
                    "mem_gap_bpb": gap_m,
                }
                paused_eval_s += time.perf_counter() - t_ev0
                if verbose and opt_rank == 0:
                    print(
                        f"{log_prefix}[{arm_tag}][M@{step} ({tot_tokens_global / 1e6:.1f}M)] "
                        f"unseen={u_m['args_bpb']:.5f} (syn={u_m['synth_bpb']:.5f}, cpy={u_m['copy_bpb']:.5f}) "
                        f"seen={s_m['args_bpb']:.5f} gap={gap_m:+.5f}",
                        flush=True,
                    )
            if not clock_keep_going:
                break
    finally:
        loader.stop()

    if extra_manifests_io is not None:
        extra_manifests_io.clear()
        extra_manifests_io.extend(mounted_extra_manifests)

    train_wall_s = round((time.perf_counter() - t_loop0) - paused_eval_s, 2)

    # ---- Post-Training Pure-Static Model Selection on Held-Out `cal_docs` (`raw` vs `chord_swa` vs `sphere_swa`) ----
    t_post0 = time.perf_counter()
    variants = {}
    fast_post = str(arm_tag).startswith("ddp_full")

    eval_disp_gate = _burst_gate_at(1.0)

    def _eval_cand(cand_name: str):
        _restore_base_bias(eval_disp_gate)
        c_cal, _ = ev.eval_docs(model, cal_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
        if fast_post:
            variants[cand_name] = {"cal_bpb": c_cal["args_bpb"]}
        else:
            c_uns, _ = ev.eval_docs(model, unseen_test_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
            c_seen, _ = ev.eval_docs(model, seen_probe_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
            variants[cand_name] = {
                "cal_bpb": c_cal["args_bpb"],
                "unseen_bpb": c_uns["args_bpb"],
                "unseen_synth_bpb": c_uns["synth_bpb"],
                "unseen_copy_bpb": c_uns["copy_bpb"],
                "seen_bpb": c_seen["args_bpb"],
                "mem_gap_bpb": round(c_uns["args_bpb"] - c_seen["args_bpb"], 6),
                "doc_bits": c_uns["doc_bits"],
                "doc_bytes": c_uns["doc_bytes"],
            }
        return c_cal

    # 1. Raw final iterate
    opt.restore_final_to_model()
    raw_cal = _eval_cand("raw")

    has_swa_eval = bool(opt.swa_n >= 2)
    has_pema_eval = bool(opt.pema_n >= 2)
    if opt_world > 1 and dist.is_initialized():
        snap_flags = torch.tensor(
            [1 if has_swa_eval else 0, 1 if has_pema_eval else 0], dtype=torch.int32, device=device
        )
        dist.all_reduce(snap_flags, op=dist.ReduceOp.MIN)
        has_swa_eval = bool(snap_flags[0].item() > 0)
        has_pema_eval = bool(snap_flags[1].item() > 0)

    if has_swa_eval:
        # 2. Euclidean Chord SWA (`reproject_sphere=False`)
        opt.sync_swa_to_model(reproject_sphere=False)
        _eval_cand("chord_swa")

        # 3. Partial Frobenius Sphere-Retracted SWA (`sphere_alpha=0.7`, `@sr-28 #6a5640c`)
        opt.sync_swa_to_model(reproject_sphere=True, sphere_alpha=0.7)
        _eval_cand("sphere_swa_07")

        # 4. Full Frobenius Sphere-Reprojected SWA (`sphere_alpha=1.0`, `DIGEST_02 §6.3`)
        opt.sync_swa_to_model(reproject_sphere=True, sphere_alpha=1.0)
        _eval_cand("sphere_swa")

    if has_pema_eval:
        # 5. Continuous EDM2 Power-EMA Chord (`Karras et al. 2024`, `@sr-39 #6d2cd84`)
        opt.sync_pema_to_model(reproject_sphere=False, sphere_alpha=0.0)
        _eval_cand("pema_chord")

        # 6. Continuous EDM2 Power-EMA Partial Frobenius Sphere (`sphere_alpha=0.7`)
        opt.sync_pema_to_model(reproject_sphere=True, sphere_alpha=0.7)
        _eval_cand("pema_sphere_07")

    # Pick best weight variant strictly on unseen `cal_docs` (zero unseen_test leakage!)
    cand_order = list(variants.keys())
    if raw_cal["bytes_args"] > 0:
        best_var_name = min(cand_order, key=lambda k: variants[k]["cal_bpb"])
    else:
        best_var_name = "sphere_swa_07" if "sphere_swa_07" in variants else ("pema_sphere_07" if "pema_sphere_07" in variants else ("sphere_swa" if "sphere_swa" in variants else "raw"))
    if opt_world > 1 and dist.is_initialized() and cand_order:
        win_idx_t = torch.tensor([cand_order.index(best_var_name)], dtype=torch.int64, device=device)
        dist.broadcast(win_idx_t, src=0)
        best_var_name = cand_order[int(win_idx_t.item())]
    if best_var_name == "raw":
        opt.restore_final_to_model()
    elif best_var_name == "chord_swa":
        opt.sync_swa_to_model(reproject_sphere=False)
    elif best_var_name == "sphere_swa_07":
        opt.sync_swa_to_model(reproject_sphere=True, sphere_alpha=0.7)
    elif best_var_name == "pema_chord":
        opt.sync_pema_to_model(reproject_sphere=False, sphere_alpha=0.0)
    elif best_var_name == "pema_sphere_07":
        opt.sync_pema_to_model(reproject_sphere=True, sphere_alpha=0.7)
    else:
        opt.sync_swa_to_model(reproject_sphere=True, sphere_alpha=1.0)
    _restore_base_bias(eval_disp_gate)
    surf_canon_np = None
    if getattr(model, "surface_rows", None) is not None:
        surf_canon_np = model.surface_rows[:, 0].detach().cpu().numpy().copy()
    elif getattr(model, "head_surface_rows", None) is not None:
        surf_canon_np = model.head_surface_rows[:, 0].detach().cpu().numpy().copy()
    elif getattr(ev.tagger, "canon_lut", None) is not None:
        surf_canon_np = np.asarray(ev.tagger.canon_lut[:V], dtype=np.int64).copy()
    # Fold compile-away `SurfaceEmbedding` + `effective_bias` into `model.embed.weight` / `model.logit_bias` (`0.0 s` inference cost!)
    surface_folded = bool(model.fold_surface_rows())

    # Joint BF16-exact static `lm_head` temperature + optional `RepoPrior-LogitDebias` + 2-fold OOS `hier_post_id_tau`
    debias_info = calibrate_repoprior_logit_debias(
        ev, model, cal_docs, n_eff, tf_arr, device, rope_cos, rope_sin,
        rank=opt_rank, world=opt_world, cal_head_temp=bool(args.cal_head_temp),
        use_debias=bool(use_logit_debias), base_logit_bias=b_base_t,
        cal_doc_repos=cal_doc_repos, canon_arr=surf_canon_np,
        fit_hier_post_id_tau=bool(getattr(args, "fit_hier_post_id_tau", 1)),
    )
    has_post_cal_change = bool(
        debias_info.get("temp_applied", False)
        or (use_logit_debias and debias_info["tau"] > 0.0)
        or debias_info.get("id_tau_applied", False)
    )
    if has_post_cal_change:
        tp_uns, _ = ev.eval_docs(model, unseen_test_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
        tp_seen, _ = ev.eval_docs(model, seen_probe_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
        tag_tp = (
            best_var_name
            + ("+temp" if debias_info.get("temp_applied", False) else "")
            + ("+debias" if (use_logit_debias and debias_info["tau"] > 0.0) else "")
            + ("+idtau" if debias_info.get("id_tau_applied", False) else "")
        )
        variants[tag_tp] = {
            "cal_bpb": debias_info["cal_best_bpb"],
            "unseen_bpb": tp_uns["args_bpb"],
            "unseen_synth_bpb": tp_uns["synth_bpb"],
            "unseen_copy_bpb": tp_uns["copy_bpb"],
            "seen_bpb": tp_seen["args_bpb"],
            "mem_gap_bpb": round(tp_uns["args_bpb"] - tp_seen["args_bpb"], 6),
            "doc_bits": tp_uns["doc_bits"],
            "doc_bytes": tp_uns["doc_bytes"],
        }
        best_var_name = tag_tp
        debias_uns_bpb = tp_uns["args_bpb"]
    else:
        debias_uns_bpb = None

    if "unseen_bpb" not in variants[best_var_name]:
        ch_uns, _ = ev.eval_docs(model, unseen_test_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
        ch_seen, _ = ev.eval_docs(model, seen_probe_docs, device, rope_cos, rope_sin, rank=opt_rank, world=opt_world)
        variants[best_var_name].update({
            "unseen_bpb": ch_uns["args_bpb"],
            "unseen_synth_bpb": ch_uns["synth_bpb"],
            "unseen_copy_bpb": ch_uns["copy_bpb"],
            "seen_bpb": ch_seen["args_bpb"],
            "mem_gap_bpb": round(ch_uns["args_bpb"] - ch_seen["args_bpb"], 6),
            "doc_bits": ch_uns["doc_bits"],
            "doc_bytes": ch_uns["doc_bytes"],
        })
    if debias_uns_bpb is None:
        debias_uns_bpb = variants[best_var_name]["unseen_bpb"]

    chosen = variants[best_var_name]
    post_eval_s = round(time.perf_counter() - t_post0, 2)

    # Strip numpy arrays from JSON-serializable variant dict while returning `chosen_bits`/`chosen_bytes` for CI
    clean_variants = {}
    for k, vd in variants.items():
        clean_variants[k] = {vk: vv for vk, vv in vd.items() if vk not in ("doc_bits", "doc_bytes")}

    summary = {
        "arm_tag": arm_tag,
        "steps": int(step),
        "tokens_M": round(tot_tokens_global / 1e6, 2),
        "prim_tokens_M": round(prim_tokens_global / 1e6, 2),
        "extra_tokens_M": round(extra_tokens_global / 1e6, 2),
        "extra_steps": int(extra_steps_done),
        "prim_passes": round(prim_passes_cur, 3),
        "max_epoch": int(cur_epoch_seen),
        "swa_n": int(opt.swa_n),
        "pema_n": int(opt.pema_n),
        "train_wall_s": train_wall_s,
        "post_eval_s": post_eval_s,
        "best_variant": best_var_name,
        "best_cal_bpb": chosen["cal_bpb"],
        "unseen_bpb": chosen["unseen_bpb"],
        "unseen_synth_bpb": chosen["unseen_synth_bpb"],
        "unseen_copy_bpb": chosen["unseen_copy_bpb"],
        "seen_bpb": chosen["seen_bpb"],
        "mem_gap_bpb": chosen["mem_gap_bpb"],
        "surface_folded": surface_folded,
        "head_inv_temp": debias_info.get("inv_temp", 1.0),
        "id_tau_applied": bool(debias_info.get("id_tau_applied", False)),
        "id_tau_oos_gain_bpb": float(debias_info.get("id_tau_oos_gain_bpb", 0.0)),
        "debias_probe_tau": debias_info["tau"],
        "debias_probe_unseen_bpb": debias_uns_bpb,
        "milestones": milestones_out,
        "variants": clean_variants,
    }
    return summary, chosen["doc_bits"], chosen["doc_bytes"]


def _atomic_save_export(out_dir: str, state_dict_cpu: dict, config_obj: dict):
    os.makedirs(out_dir, exist_ok=True)
    for stale_fn in ("model_m0.pt", "model_m1.pt"):
        stale_p = os.path.join(out_dir, stale_fn)
        if os.path.exists(stale_p):
            try:
                os.remove(stale_p)
            except OSError:
                pass
    tmp_pt = os.path.join(out_dir, f"model.pt.tmp.{os.getpid()}")
    torch.save(state_dict_cpu, tmp_pt)
    os.replace(tmp_pt, os.path.join(out_dir, "model.pt"))
    tmp_cfg = os.path.join(out_dir, f"config.json.tmp.{os.getpid()}")
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(config_obj, f, indent=2)
    os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))


def _atomic_save_ckpt_file(out_dir: str, filename: str, state_dict_cpu: dict):
    os.makedirs(out_dir, exist_ok=True)
    tmp_pt = os.path.join(out_dir, f"{filename}.tmp.{os.getpid()}")
    torch.save(state_dict_cpu, tmp_pt)
    os.replace(tmp_pt, os.path.join(out_dir, filename))


def _atomic_save_k2_config(out_dir: str, config_obj: dict):
    os.makedirs(out_dir, exist_ok=True)
    stale_single = os.path.join(out_dir, "model.pt")
    if os.path.exists(stale_single):
        try:
            os.remove(stale_single)
        except OSError:
            pass
    tmp_cfg = os.path.join(out_dir, f"config.json.tmp.{os.getpid()}")
    with open(tmp_cfg, "w", encoding="utf-8") as f:
        json.dump(config_obj, f, indent=2)
    os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))


def _combine_k2_base_logprobs(lp0: torch.Tensor, lp1: torch.Tensor, w0: float, bg: float) -> torch.Tensor:
    """Exact match to `_StaticM.logits` (`model.py:1742-1769`) prior to `inv_tau`. Returns normalized `log_softmax` `[N, V]`."""
    w0_c = max(1e-6, min(1.0 - 1e-6, float(w0)))
    w1_c = 1.0 - w0_c
    lw0 = math.log(w0_c)
    lw1 = math.log(w1_c)
    if bg <= 1e-7:
        return torch.logaddexp(lp0 + lw0, lp1 + lw1)
    if bg >= 1.0 - 1e-7:
        return F.log_softmax(w0_c * lp0 + w1_c * lp1, dim=-1)
    lp_lin = torch.logaddexp(lp0 + lw0, lp1 + lw1)
    lp_geo = F.log_softmax(w0_c * lp0 + w1_c * lp1, dim=-1)
    return torch.logaddexp(lp_lin + math.log(1.0 - bg), lp_geo + math.log(bg))


@torch.inference_mode()
def eval_k2_logprobs(
    pkg0: dict,
    pkg1: dict,
    w0: float,
    beta_geo: float,
    inv_tau: float,
    device: torch.device,
    world: int = 1,
    ens_id_inv_tau: np.ndarray = None,
) -> dict:
    """Evaluates `K=2` ensemble BPB (`args_bpb`, `synth_bpb`, `copy_bpb`, per-doc bits/bytes) from cached CPU `log_softmax` chunks."""
    n_docs = int(pkg0.get("n_docs", 0))
    doc_bytes = np.asarray(pkg0.get("doc_bytes", np.zeros(0, dtype=np.float64)), dtype=np.float64)
    tot_bytes = float(doc_bytes.sum())
    if n_docs == 0 or tot_bytes <= 0.0:
        return {
            "args_bpb": 0.0,
            "synth_bpb": 0.0,
            "copy_bpb": 0.0,
            "bytes_args": 0,
            "n_docs": 0,
            "doc_bits": np.zeros(0, dtype=np.float64),
            "doc_bytes": doc_bytes,
        }

    loc_doc_bits = np.zeros(n_docs, dtype=np.float64)
    loc_syn_bits = 0.0
    loc_cpy_bits = 0.0
    chunks0 = pkg0["chunks"]
    chunks1 = pkg1["chunks"]
    assert len(chunks0) == len(chunks1), f"K=2 chunk count mismatch: {len(chunks0)} vs {len(chunks1)}"
    it_val = float(inv_tau)
    ens_tau_gpu = (
        torch.from_numpy(np.asarray(ens_id_inv_tau, dtype=np.float32)).to(device=device, dtype=torch.float32)
        if (ens_id_inv_tau is not None and len(ens_id_inv_tau) > 0 and float(np.max(np.abs(np.asarray(ens_id_inv_tau, dtype=np.float64) - 1.0))) > 1e-6)
        else None
    )

    for c0, c1 in zip(chunks0, chunks1):
        d0, lp0_cpu, tgt_np, syn_f, cpy_f = c0[:5]
        prev_np = c0[5] if len(c0) > 5 else None
        d1, lp1_cpu = c1[:2]
        assert d0 == d1 and lp0_cpu.shape == lp1_cpu.shape
        n_rows = int(lp0_cpu.shape[0])
        if n_rows == 0:
            continue
        bits_tok = np.empty(n_rows, dtype=np.float64)
        for a0 in range(0, n_rows, 2048):
            a1 = min(n_rows, a0 + 2048)
            p0 = lp0_cpu[a0:a1].to(device=device, dtype=torch.float32)
            p1 = lp1_cpu[a0:a1].to(device=device, dtype=torch.float32)
            ts = torch.from_numpy(tgt_np[a0:a1]).to(device=device, dtype=torch.long)
            if w0 >= 1.0 - 1e-6 and beta_geo <= 1e-7:
                acc = p0
            elif w0 <= 1e-6 and beta_geo <= 1e-7:
                acc = p1
            else:
                acc = _combine_k2_base_logprobs(p0, p1, w0, beta_geo)
            tl = acc.gather(1, ts[:, None])[:, 0]
            if ens_tau_gpu is not None and prev_np is not None:
                ps = torch.from_numpy(prev_np[a0:a1]).to(device=device, dtype=torch.long)
                row_scale = ens_tau_gpu.index_select(0, ps) * it_val
                lse = torch.logsumexp(acc * row_scale[:, None], dim=-1)
                nll_b = ((lse - tl * row_scale) / LN2).double().cpu().numpy()
            elif abs(it_val - 1.0) > 1e-6:
                lse = torch.logsumexp(acc * it_val, dim=-1)
                nll_b = ((lse - tl * it_val) / LN2).double().cpu().numpy()
            else:
                nll_b = ((-tl) / LN2).double().cpu().numpy()
            bits_tok[a0:a1] = nll_b
        loc_doc_bits[int(d0)] += float(bits_tok.sum())
        loc_syn_bits += float(np.dot(bits_tok, syn_f.astype(np.float64)))
        loc_cpy_bits += float(np.dot(bits_tok, cpy_f.astype(np.float64)))

    if world > 1 and dist.is_initialized():
        vec = np.concatenate([loc_doc_bits, np.array([loc_syn_bits, loc_cpy_bits], dtype=np.float64)])
        t_red = torch.from_numpy(vec).to(device=device)
        dist.all_reduce(t_red, op=dist.ReduceOp.SUM)
        vec_out = t_red.cpu().numpy()
        doc_bits = vec_out[:n_docs]
        tot_syn_bits = float(vec_out[n_docs])
        tot_cpy_bits = float(vec_out[n_docs + 1])
    else:
        doc_bits = loc_doc_bits
        tot_syn_bits = loc_syn_bits
        tot_cpy_bits = loc_cpy_bits

    tot_bits = float(doc_bits.sum())
    n_ma_sum = max(1, int(pkg0.get("n_ma_sum", 1)))
    avg_bpt = tot_bytes / float(n_ma_sum)
    syn_cnt_approx = max(1.0, tot_bytes * 0.5)
    # Exact synth/copy byte denominators match `FastArgsBPBEvaluator`: sum token counts across chunks
    loc_sc = np.array(
        [
            sum(float(c[3].sum()) for c in chunks0),
            sum(float(c[4].sum()) for c in chunks0),
        ],
        dtype=np.float64,
    )
    if world > 1 and dist.is_initialized():
        t_sc = torch.from_numpy(loc_sc).to(device=device)
        dist.all_reduce(t_sc, op=dist.ReduceOp.SUM)
        loc_sc = t_sc.cpu().numpy()
    syn_bpb = tot_syn_bits / max(1.0, float(loc_sc[0]) * avg_bpt) if loc_sc[0] > 0 else 0.0
    cpy_bpb = tot_cpy_bits / max(1.0, float(loc_sc[1]) * avg_bpt) if loc_sc[1] > 0 else 0.0
    return {
        "args_bpb": round(tot_bits / max(1.0, tot_bytes), 6),
        "synth_bpb": round(syn_bpb, 6),
        "copy_bpb": round(cpy_bpb, 6),
        "bytes_args": int(tot_bytes),
        "n_docs": n_docs,
        "doc_bits": doc_bits,
        "doc_bytes": doc_bytes,
    }


@torch.inference_mode()
def calibrate_k2_ensemble_oos(
    pkg0: dict,
    pkg1: dict,
    cal_doc_repos: list,
    seed: int,
    device: torch.device,
    rank: int = 0,
    world: int = 1,
    is_final: bool = False,
) -> dict:
    """2-fold repo-grouped cross-fitted `(w0, beta_geo, inv_tau)` calibration matching `_StaticM.logits` bit-for-bit."""
    n_docs = int(pkg0.get("n_docs", 0))
    doc_bytes = np.asarray(pkg0.get("doc_bytes", np.zeros(0, dtype=np.float64)), dtype=np.float64)
    tot_bytes = float(doc_bytes.sum())
    if n_docs == 0 or tot_bytes <= 0.0:
        w0_def = 0.52 if is_final else 0.50
        bg_def = 0.25 if is_final else 0.0
        return {
            "w0": w0_def,
            "w1": round(1.0 - w0_def, 6),
            "beta_geo": bg_def,
            "inv_tau": 1.0,
            "ens_id_tau_applied": False,
            "ens_id_tau_oos_gain_bpb": 0.0,
            "mode": "prior_final" if is_final else "default_empty",
            "m0_cal_bpb": 0.0,
            "m1_cal_bpb": 0.0,
            "eq_cal_bpb": 0.0,
            "oos_cal_bpb": 0.0,
            "full_cal_bpb": 0.0,
            "gain_vs_best_single_bpb": 0.0,
        }

    # Assign repo-disjoint folds `0/1` (`crc32(repo)`), falling back to alternating doc index if 1 repo
    fold_of = np.zeros(n_docs, dtype=np.int64)
    crc_s = (int(seed) * 0x9E3779B1 + 0x517CC1B7) & 0xFFFFFFFF
    doc_rks = []
    for d_i in range(n_docs):
        rk = str(cal_doc_repos[d_i]) if d_i < len(cal_doc_repos) else ""
        doc_rks.append(rk or f"__doc_{d_i}")
        if rk:
            fold_of[d_i] = int(zlib.crc32(rk.encode("utf-8", errors="ignore"), crc_s) & 1)
        else:
            fold_of[d_i] = int(d_i & 1)
    if float(doc_bytes[fold_of == 0].sum()) <= 0.0 or float(doc_bytes[fold_of == 1].sum()) <= 0.0:
        for d_i in range(n_docs):
            fold_of[d_i] = int(d_i & 1)
    has_two_folds = bool(float(doc_bytes[fold_of == 0].sum()) > 0.0 and float(doc_bytes[fold_of == 1].sum()) > 0.0)
    f0_bytes = float(doc_bytes[fold_of == 0].sum()) if has_two_folds else tot_bytes
    f1_bytes = float(doc_bytes[fold_of == 1].sum()) if has_two_folds else tot_bytes

    w0_grid = (0.30, 0.36, 0.42, 0.46, 0.50, 0.54, 0.58, 0.64, 0.70)
    bg_grid = (0.0, 0.15, 0.30, 0.50, 0.65, 0.80)
    it_grid = (0.94, 0.97, 1.00, 1.03, 1.06, 1.10)

    # Candidate 0: pure m0 `(1.0, 0.0, 1.0)`; Candidate 1: pure m1 `(0.0, 0.0, 1.0)`; Candidates 2..G-1: `(w0, bg, it)`
    cand_params = [(1.0, 0.0, 1.0), (0.0, 0.0, 1.0)]
    idx_eq = 2
    for w0_v in w0_grid:
        for bg_v in bg_grid:
            for it_v in it_grid:
                if abs(w0_v - 0.50) < 1e-6 and abs(bg_v - 0.0) < 1e-6 and abs(it_v - 1.00) < 1e-6:
                    idx_eq = len(cand_params)
                cand_params.append((float(w0_v), float(bg_v), float(it_v)))
    G = len(cand_params)
    loc_bits = np.zeros((G, 2), dtype=np.float64)

    for c0, c1 in zip(pkg0["chunks"], pkg1["chunks"]):
        d0, lp0_cpu, tgt_np = c0[:3]
        d1, lp1_cpu = c1[:2]
        assert d0 == d1
        n_rows = int(lp0_cpu.shape[0])
        if n_rows == 0:
            continue
        f_idx = int(fold_of[int(d0)]) if has_two_folds else 0
        for a0 in range(0, n_rows, 2048):
            a1 = min(n_rows, a0 + 2048)
            p0 = lp0_cpu[a0:a1].to(device=device, dtype=torch.float32)
            p1 = lp1_cpu[a0:a1].to(device=device, dtype=torch.float32)
            ts = torch.from_numpy(tgt_np[a0:a1]).to(device=device, dtype=torch.long)

            tl0 = p0.gather(1, ts[:, None])[:, 0]
            tl1 = p1.gather(1, ts[:, None])[:, 0]
            loc_bits[0, f_idx] += float(((-tl0) / LN2).double().sum().item())
            loc_bits[1, f_idx] += float(((-tl1) / LN2).double().sum().item())

            g_ptr = 2
            for w0_v in w0_grid:
                for bg_v in bg_grid:
                    acc_base = _combine_k2_base_logprobs(p0, p1, w0_v, bg_v)
                    tl_base = acc_base.gather(1, ts[:, None])[:, 0]
                    for it_v in it_grid:
                        if abs(it_v - 1.0) <= 1e-6:
                            b_sum = float(((-tl_base) / LN2).double().sum().item())
                        else:
                            lse = torch.logsumexp(acc_base * it_v, dim=-1)
                            b_sum = float(((lse - tl_base * it_v) / LN2).double().sum().item())
                        loc_bits[g_ptr, f_idx] += b_sum
                        g_ptr += 1

    if world > 1 and dist.is_initialized():
        t_mat = torch.from_numpy(loc_bits).to(device=device)
        dist.all_reduce(t_mat, op=dist.ReduceOp.SUM)
        bits_mat = t_mat.cpu().numpy()
    else:
        bits_mat = loc_bits

    # Guarded rank-0 selection + broadcast (`01:20 UTC` collective hang immunity!)
    ctrl = [0.50, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    mode_str = "eq_prior"
    if rank == 0:
        try:
            tot_cand_bits = bits_mat[:, 0] + bits_mat[:, 1]
            m0_bpb = float(tot_cand_bits[0] / tot_bytes)
            m1_bpb = float(tot_cand_bits[1] / tot_bytes)
            eq_bpb = float(tot_cand_bits[idx_eq] / tot_bytes)
            best_single_bpb = min(m0_bpb, m1_bpb)

            if has_two_folds:
                g0 = int(2 + np.argmin(bits_mat[2:, 0]))
                if (bits_mat[g0, 0] / f0_bytes) > (bits_mat[idx_eq, 0] / f0_bytes) - 0.00012:
                    g0 = idx_eq
                g1 = int(2 + np.argmin(bits_mat[2:, 1]))
                if (bits_mat[g1, 1] / f1_bytes) > (bits_mat[idx_eq, 1] / f1_bytes) - 0.00012:
                    g1 = idx_eq
                tuned_oos_bpb = float((bits_mat[g0, 1] + bits_mat[g1, 0]) / tot_bytes)
            else:
                g_full_tmp = int(2 + np.argmin(tot_cand_bits[2:]))
                tuned_oos_bpb = float(tot_cand_bits[g_full_tmp] / tot_bytes)

            g_full = int(2 + np.argmin(tot_cand_bits[2:]))
            full_best_bpb = float(tot_cand_bits[g_full] / tot_bytes)

            if tuned_oos_bpb < eq_bpb - 0.00010 and full_best_bpb <= best_single_bpb:
                w0_s, bg_s, it_s = cand_params[g_full]
                oos_bpb = tuned_oos_bpb
                chosen_full_bpb = full_best_bpb
                mode_str = "oos_tuned"
            elif eq_bpb <= best_single_bpb + 1e-6:
                w0_s, bg_s, it_s = (0.50, 0.0, 1.0)
                oos_bpb = eq_bpb
                chosen_full_bpb = eq_bpb
                mode_str = "eq_prior"
            elif m0_bpb <= m1_bpb:
                w0_s, bg_s, it_s = (1.0, 0.0, 1.0)
                oos_bpb = m0_bpb
                chosen_full_bpb = m0_bpb
                mode_str = "fallback_m0"
            else:
                w0_s, bg_s, it_s = (0.0, 0.0, 1.0)
                oos_bpb = m1_bpb
                chosen_full_bpb = m1_bpb
                mode_str = "fallback_m1"

            ctrl = [
                float(w0_s),
                float(bg_s),
                float(it_s),
                float(m0_bpb),
                float(m1_bpb),
                float(eq_bpb),
                float(oos_bpb),
                float(chosen_full_bpb),
                1.0 if mode_str == "oos_tuned" else (0.0 if mode_str == "eq_prior" else -1.0),
            ]
        except BaseException:
            traceback.print_exc()

    if world > 1 and dist.is_initialized():
        t_ctrl = torch.tensor(ctrl, dtype=torch.float64, device=device)
        dist.broadcast(t_ctrl, src=0)
        ctrl = [float(x) for x in t_ctrl.cpu().tolist()]

    w0_star, bg_star, it_star, m0_bpb, m1_bpb, eq_bpb, oos_bpb, chosen_full_bpb, m_code = ctrl
    if m_code > 0.5:
        mode_str = "oos_tuned"
    elif m_code > -0.5:
        mode_str = "eq_prior"
    else:
        mode_str = "fallback_m0" if w0_star >= 0.5 else "fallback_m1"

    # Phase B (`A3_rcap8_refit`): 2-Fold Repo-Disjoint `rcap=8.0` Flat-EB `ens_id_inv_tau` around `(w0_star, bg_star, it_star)`
    ens_id_tau_applied = False
    ens_id_tau_gain = 0.0
    ens_id_tau_np = None
    V_ens = int(pkg0.get("vocab_size", 0))
    if V_ens <= 0 and pkg0.get("chunks"):
        V_ens = int(pkg0["chunks"][0][1].shape[1])
    has_prev = bool(pkg0.get("chunks") and len(pkg0["chunks"][0]) > 5)
    if has_two_folds and V_ens > 0 and has_prev and (1e-5 < w0_star < 1.0 - 1e-5) and n_docs >= 4:
        mul_grid = (0.86, 0.91, 0.95, 0.98, 1.00, 1.02, 1.05, 1.09, 1.15)
        idx_mul_one = 4
        k_m = len(mul_grid)
        uniq_rks = sorted(set(doc_rks))
        rk_to_id = {rk_u: ri for ri, rk_u in enumerate(uniq_rks)}
        doc_rid = [rk_to_id[rk_u] for rk_u in doc_rks]
        n_rp_ens = max(1, len(uniq_rks))
        rcap_ens = 8.0

        repo_cnt_e = torch.zeros((n_rp_ens, V_ens), dtype=torch.float32, device=device)
        ones_e = None
        for c0 in pkg0["chunks"]:
            d0 = int(c0[0])
            prev_np = c0[5]
            if len(prev_np) == 0:
                continue
            r_id_e = int(doc_rid[d0]) if 0 <= d0 < len(doc_rid) else 0
            ps_all = torch.from_numpy(prev_np).to(device=device, dtype=torch.long)
            if ones_e is None or ones_e.numel() < ps_all.numel():
                ones_e = torch.ones((max(2048, int(ps_all.numel())),), dtype=torch.float32, device=device)
            repo_cnt_e[r_id_e].index_add_(0, ps_all, ones_e[: ps_all.numel()])
        if world > 1 and dist.is_initialized():
            dist.all_reduce(repo_cnt_e, op=dist.ReduceOp.SUM)
        repo_w_e = (rcap_ens / repo_cnt_e.clamp(min=rcap_ens)).to(torch.float64)

        fb_raw_e = torch.zeros((2, V_ens, k_m), dtype=torch.float64, device=device)
        fb_rcap_e = torch.zeros((2, V_ens, k_m), dtype=torch.float64, device=device)
        for c0, c1 in zip(pkg0["chunks"], pkg1["chunks"]):
            d0, lp0_cpu, tgt_np = c0[:3]
            prev_np = c0[5]
            _, lp1_cpu = c1[:2]
            n_rows = int(lp0_cpu.shape[0])
            if n_rows == 0:
                continue
            f_idx = int(fold_of[int(d0)])
            r_id_e = int(doc_rid[int(d0)]) if 0 <= int(d0) < len(doc_rid) else 0
            w_row_e = repo_w_e[r_id_e]
            for a0 in range(0, n_rows, 1024):
                a1 = min(n_rows, a0 + 1024)
                p0 = lp0_cpu[a0:a1].to(device=device, dtype=torch.float32)
                p1 = lp1_cpu[a0:a1].to(device=device, dtype=torch.float32)
                ts = torch.from_numpy(tgt_np[a0:a1]).to(device=device, dtype=torch.long)
                ps = torch.from_numpy(prev_np[a0:a1]).to(device=device, dtype=torch.long)
                acc_b = _combine_k2_base_logprobs(p0, p1, w0_star, bg_star)
                tl_b = acc_b.gather(1, ts[:, None])[:, 0]
                cols_m = []
                for mv in mul_grid:
                    sv = float(it_star) * float(mv)
                    if abs(sv - 1.0) <= 1e-6:
                        cols_m.append(((-tl_b) / LN2).to(torch.float64))
                    else:
                        cols_m.append(((torch.logsumexp(acc_b * sv, dim=-1) - sv * tl_b) / LN2).to(torch.float64))
                mat_m = torch.stack(cols_m, dim=-1)
                fb_raw_e[f_idx].index_add_(0, ps, mat_m)
                w_ps_e = w_row_e.index_select(0, ps).unsqueeze(-1)
                fb_rcap_e[f_idx].index_add_(0, ps, mat_m * w_ps_e)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(fb_raw_e, op=dist.ReduceOp.SUM)
            dist.all_reduce(fb_rcap_e, op=dist.ReduceOp.SUM)

        ens_sync = torch.ones(V_ens + 2, dtype=torch.float32, device=device)
        ens_sync[0] = 0.0
        ens_sync[1] = 0.0
        if rank == 0:
            try:
                raw_np = fb_raw_e.cpu().numpy()
                rcap_np = fb_rcap_e.cpu().numpy()
                m_np = np.asarray(mul_grid, dtype=np.float64)
                base_e0 = float(raw_np[0, :, idx_mul_one].sum())
                base_e1 = float(raw_np[1, :, idx_mul_one].sum())
                base_e_tot = base_e0 + base_e1
                best_e_tot = base_e_tot
                best_lam_e = None
                v_idx_e = np.arange(V_ens, dtype=np.int64)
                for lam_e in (12.0, 24.0, 48.0, 96.0, 192.0):
                    pen_e = 0.5 * float(lam_e) * ((m_np[None, :] - 1.0) ** 2)
                    g0_e = np.argmin(rcap_np[0] + pen_e, axis=1)
                    g1_e = np.argmin(rcap_np[1] + pen_e, axis=1)
                    oos1 = float(raw_np[1, v_idx_e, g0_e].sum())
                    oos0 = float(raw_np[0, v_idx_e, g1_e].sum())
                    cand_tot = oos0 + oos1
                    if oos0 < base_e0 and oos1 < base_e1 and cand_tot < best_e_tot:
                        best_e_tot = cand_tot
                        best_lam_e = float(lam_e)
                e_gain_bpb = (base_e_tot - best_e_tot) / max(1.0, tot_bytes)
                if best_lam_e is not None and e_gain_bpb >= 0.00015:
                    lam_full = best_lam_e * 1.4
                    pen_full = 0.5 * lam_full * ((m_np[None, :] - 1.0) ** 2)
                    g_all_e = np.argmin((rcap_np[0] + rcap_np[1]) + pen_full, axis=1)
                    vec_e = m_np[g_all_e].astype(np.float32)
                    ens_sync[0] = 1.0
                    ens_sync[1] = float(e_gain_bpb)
                    ens_sync[2:] = torch.from_numpy(vec_e).to(device=device, dtype=torch.float32)
            except BaseException:
                traceback.print_exc()
        if world > 1 and dist.is_initialized():
            dist.broadcast(ens_sync, src=0)
        if bool(ens_sync[0].item() > 0.5):
            ens_id_tau_applied = True
            ens_id_tau_gain = float(ens_sync[1].item())
            ens_id_tau_np = ens_sync[2:].detach().cpu().numpy().copy()
            oos_bpb = max(0.0, oos_bpb - ens_id_tau_gain)
            chosen_full_bpb = max(0.0, chosen_full_bpb - ens_id_tau_gain)
            mode_str = mode_str + "+ens_idtau"

    best_single = min(m0_bpb, m1_bpb)
    return {
        "w0": round(w0_star, 6),
        "w1": round(1.0 - w0_star, 6),
        "beta_geo": round(bg_star, 6),
        "inv_tau": round(it_star, 6),
        "ens_id_tau_applied": ens_id_tau_applied,
        "ens_id_tau_oos_gain_bpb": round(ens_id_tau_gain, 6),
        "mode": mode_str,
        "m0_cal_bpb": round(m0_bpb, 6),
        "m1_cal_bpb": round(m1_bpb, 6),
        "eq_cal_bpb": round(eq_bpb, 6),
        "oos_cal_bpb": round(oos_bpb, 6),
        "full_cal_bpb": round(chosen_full_bpb, 6),
        "gain_vs_best_single_bpb": round(best_single - oos_bpb, 6),
        "_ens_id_inv_tau_np": ens_id_tau_np,
    }


def _run_8arm_mode(
    *,
    args,
    rank: int,
    world: int,
    device: torch.device,
    tok_src_path: str,
    ctok: M.CopyTikTok,
    conj_lut_gpu: torch.Tensor,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    sess_hashes: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    ev: FastArgsBPBEvaluator,
    cal_docs: list,
    cal_doc_repos: list,
    unseen_test_docs: list,
    seen_probe_docs: list,
    active_train_docs: list,
    split_stats: dict,
    n_eff: np.ndarray,
    tf_arr: np.ndarray,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    ready_info: dict,
    t_script_start: float,
    arg_blk_cs: np.ndarray = None,
):
    arm_ids = [int(x.strip()) for x in str(args.arm_ids).split(",") if x.strip()]
    arm_ids = [a for a in arm_ids if 0 <= a < len(ARM_SPECS)]
    if not arm_ids:
        arm_ids = [0]
    my_arms = [arm_ids[i] for i in range(rank, len(arm_ids), world)]

    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    g_off_map, n_rho_toks = build_compact_rho_map(offs, active_train_docs)

    # Compute exact 1.0x, 2.0x, and 3.0x equal-token milestones from actual active training subset size
    act_toks = max(1, int(round(float(split_stats["active_train_toks_M"]) * 1e6)))
    toks_per_step_1gpu = max(1, int(args.seq_len) * int(args.batch_s2))
    if args.milestone_steps:
        m_steps = tuple(int(x) for x in str(args.milestone_steps).split(",") if x.strip())
    elif int(args.max_steps) > 0:
        m_steps = (max(1, int(args.max_steps) // 2), int(args.max_steps))
    else:
        s_1x = max(50, int(round(1.0 * act_toks / toks_per_step_1gpu)))
        s_2x = max(s_1x + 50, int(round(2.0 * act_toks / toks_per_step_1gpu)))
        s_3x = max(s_2x + 50, int(round(3.0 * act_toks / toks_per_step_1gpu)))
        s_4x = max(s_3x + 50, int(round(4.0 * act_toks / toks_per_step_1gpu)))
        m_steps = (s_1x, s_2x, s_3x, s_4x)

    # Pre-build evaluation doc cache once before starting training clock
    ev.prepare_docs(cal_docs)
    ev.prepare_docs(unseen_test_docs)
    ev.prepare_docs(seen_probe_docs)

    elapsed_pre = time.perf_counter() - t_script_start
    n_seq_per_rank = max(1, len(my_arms))
    avail_total = max(15.0, float(args.target_train_wall) - elapsed_pre - 24.0)
    per_arm_budget = min(float(args.arm_wall_cap_s), avail_total / float(n_seq_per_rank))

    if rank == 0:
        print(
            f"[8arm] Starting {len(arm_ids)} Group B arms across world={world} "
            f"(per_arm_budget={per_arm_budget:.1f}s, milestones={m_steps}, active_toks={act_toks / 1e6:.2f}M)",
            flush=True,
        )

    if world > 1 and dist.is_initialized():
        dist.barrier()
    clock.start()

    my_records = []
    my_best_cal = float("inf")
    my_best_sd = None
    my_best_cfg = None
    my_best_arm_id = -1

    for a_id in my_arms:
        spec = ARM_SPECS[a_id]
        m_cfg = make_model_config(args, ctok, eot_id, overrides=_resolve_arm_model_ov(args, spec))
        torch.manual_seed(int(args.seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.seed))
        with torch.device("meta"):
            model = M.make_model(m_cfg, init_weights=False)
        model = model.to_empty(device=device)
        model.reset_parameters(seed=int(args.seed))
        _attach_surface_rows_if_enabled(
            model, ctok, ev.tagger, bool(args.use_surface_emb), bool(args.use_surface_head)
        )

        opt = OZ.make_sharded_optimizer(
            model,
            rank=0,
            world=1,
            momentum=args.momentum,
            beta1=args.beta1,
            beta2=args.beta2,
            muon_beta2=args.muon_beta2,
            horizon_b2=True,
            max_grad_norm=args.max_grad_norm,
            emb_wd=float(spec.get("emb_wd", 0.0)),
            norm_wd=float(spec.get("norm_wd", 0.0)),
            head_row_eq=float(args.head_row_eq),
            head_surface_rows=model.head_surface_rows,
            head_bias_lr_scale=float(getattr(args, "head_bias_lr_scale", 0.25)),
            head_bias_wd=float(getattr(args, "head_bias_wd", 0.02)),
            canon_d_lr_scale=float(getattr(args, "canon_d_lr_scale", 3.0)),
        )
        if device.type == "cuda" and getattr(model, "is_inkling", False) and not args.no_compile_optim:
            M.IT.compile_inkling_blocks()
        if (device.type == "cuda" or os.environ.get("NANOTB_TEST_COMPILE_OPTIM") == "1") and not args.no_compile_optim:
            try:
                opt.warmup_compiled_helpers()
            except Exception as exc_comp:
                print(f"[warn] compile_optim warmup fallback to eager: {exc_comp}", flush=True)
                OZ.reset_compiled_helpers()

        win_list = [model.get_visit_provider(v).window for v in range(model.n_visits)]
        ep_cache = {}

        def _pack_fn(T_val: int, ep_val: int, _wl=win_list):
            return pack_epoch_sharded_bins(
                offs, T_val, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=int(args.ctx_warmup),
                epoch=ep_val,
                layer_windows=_wl,
                golden_part_tile=bool(args.golden_part_tile),
                arg_blk_cs=arg_blk_cs,
                argdense_k=int(getattr(args, "argdense_k", 1)),
                argdense_mode=str(getattr(args, "argdense_mode", "qmc_pow2")),
            )

        rh_cfg = (
            {
                "n0": spec.get("hill_n0", 3.0),
                "gamma": spec.get("hill_gamma", 0.50),
                "w_floor": spec.get("hill_floor", 0.45),
            }
            if spec.get("repohill", False)
            else None
        )

        summ, d_bits, d_bytes = _run_training_core(
            arm_tag=spec["name"],
            model=model,
            opt=opt,
            ctok=ctok,
            conj_lut_gpu=conj_lut_gpu,
            toks=toks,
            cats_mmap=cats_mmap,
            pack_fn=_pack_fn,
            epoch_cache=ep_cache,
            ev=ev,
            cal_docs=cal_docs,
            unseen_test_docs=unseen_test_docs,
            seen_probe_docs=seen_probe_docs,
            n_eff=n_eff,
            tf_arr=tf_arr,
            w_tc_shell=w_tc_shell,
            w_reply=w_reply,
            anneal_min=anneal_min,
            args=args,
            device=device,
            opt_rank=0,
            opt_world=1,
            use_step_clock=False,
            wall_budget_s=per_arm_budget,
            milestone_steps=m_steps,
            repohill_cfg=rh_cfg,
            use_logit_debias=bool(spec.get("logit_debias", False)),
            use_bounded_rho=bool(spec.get("bounded_rho", False)),
            rho_floor=float(spec.get("rho_floor", 0.35)),
            g_off_map=g_off_map if spec.get("bounded_rho", False) else None,
            n_rho_toks=n_rho_toks if spec.get("bounded_rho", False) else 0,
            log_prefix=f"[r{rank}]",
            verbose=(a_id in (0, 3, 7) or world <= 2),
            cal_doc_repos=cal_doc_repos,
        )
        summ["arm_id"] = int(a_id)
        summ["owner_rank"] = int(rank)
        summ["n_params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        my_records.append((summ, d_bits.tolist(), d_bytes.tolist()))

        if float(summ["best_cal_bpb"]) < my_best_cal:
            my_best_cal = float(summ["best_cal_bpb"])
            my_best_arm_id = int(a_id)
            my_best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            my_best_cfg = dict(m_cfg)

        del opt, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if world > 1 and dist.is_initialized():
        dist.barrier()
    clock.stop()

    if world > 1 and dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, my_records)
        flat_records = [rec for sub in gathered for rec in sub]
    else:
        flat_records = list(my_records)

    flat_records.sort(key=lambda x: x[0]["arm_id"])

    # Compute paired session-level bootstrap 95% CIs vs Arm0 control (or first arm if Arm0 absent)
    ctrl_rec = next((r for r in flat_records if r[0]["arm_id"] == 0), flat_records[0])
    ctrl_bits = np.asarray(ctrl_rec[1], dtype=np.float64)
    ctrl_bytes = np.asarray(ctrl_rec[2], dtype=np.float64)
    all_summaries = []
    for summ, b_list, y_list in flat_records:
        pt, ci_lo, ci_hi = paired_bootstrap_ci(
            ctrl_bits, ctrl_bytes, np.asarray(b_list, dtype=np.float64), np.asarray(y_list, dtype=np.float64)
        )
        summ["delta_vs_ctrl_bpb"] = pt
        summ["ci95_lo"] = ci_lo
        summ["ci95_hi"] = ci_hi
        all_summaries.append(summ)

    # Select winning arm strictly by unseen `cal_docs` BPB (`0%` unseen_test & `0%` dev leakage!)
    winner = min(all_summaries, key=lambda s: (float(s["best_cal_bpb"]), int(s["arm_id"])))
    win_arm_id = int(winner["arm_id"])
    win_owner = int(winner["owner_rank"])

    save_err = None
    if rank == win_owner:
        try:
            assert my_best_arm_id == win_arm_id and my_best_sd is not None
            cfg_export = {
                "model": my_best_cfg,
                "tokenizer_path": tok_src_path,
                "run_mode": "8arm",
                "winner_arm": winner["arm_tag"],
                "winner_arm_id": win_arm_id,
                "winner_variant": winner["best_variant"],
            }
            _atomic_save_export(args.out, my_best_sd, cfg_export)
        except BaseException as exc:
            traceback.print_exc()
            save_err = repr(exc)

    if world > 1 and dist.is_initialized():
        err_box = [save_err]
        dist.broadcast_object_list(err_box, src=win_owner)
        save_err = err_box[0]
    if save_err is not None:
        raise RuntimeError(f"Winner export failed on rank {win_owner}: {save_err}")

    if rank == 0:
        try:
            report_obj = {
                "mode": "8arm",
                "total_train_py_s": round(time.perf_counter() - t_script_start, 2),
                "setup_info": ready_info,
                "split_stats": split_stats,
                "milestone_steps": list(m_steps),
                "winner_arm_id": win_arm_id,
                "winner_arm_tag": winner["arm_tag"],
                "winner_cal_bpb": winner["best_cal_bpb"],
                "winner_unseen_bpb": winner["unseen_bpb"],
                "arms": all_summaries,
            }
            with open(os.path.join(args.out, "groupb_8arm_report.json"), "w", encoding="utf-8") as f_rep:
                json.dump(report_obj, f_rep, indent=2)

            # Keep final stdout tail <= 40 lines so `sandboxctl status` `train_log_tail` captures 100% of results!
            print("\n=== GROUP B [15m] 8-ARM CONTROLLED ANTI-MEMORIZATION READOUT ===", flush=True)
            m_keys = [f"step_{s}" for s in m_steps]
            hdr_m = " | ".join(f"M{i+1}@{s}" for i, s in enumerate(m_steps))
            print(
                f"{'Arm':<34} | {'Steps':>5} | {'TokM':>5} | {hdr_m} | {'Seen':>7} | {'Unseen':>7} | {'Gap':>7} | {'dCtrl [95% CI]':<24} | {'BestVar'}",
                flush=True,
            )
            for s in all_summaries:
                m_str = " | ".join(
                    f"{s['milestones'][mk]['unseen_bpb']:.4f}" if mk in s["milestones"] else "  n/a "
                    for mk in m_keys
                )
                ci_s = f"{s['delta_vs_ctrl_bpb']:+.4f} [{s['ci95_lo']:+.4f},{s['ci95_hi']:+.4f}]"
                mark = "*" if int(s["arm_id"]) == win_arm_id else " "
                print(
                    f"{mark}{s['arm_tag']:<33} | {s['steps']:>5} | {s['tokens_M']:>5.1f} | {m_str} | "
                    f"{s['seen_bpb']:>7.4f} | {s['unseen_bpb']:>7.4f} | {s['mem_gap_bpb']:>+7.4f} | {ci_s:<24} | {s['best_variant']}",
                    flush=True,
                )
            compact_json = {
                "win": winner["arm_tag"],
                "win_uns": winner["unseen_bpb"],
                "win_cal": winner["best_cal_bpb"],
                "t_s": report_obj["total_train_py_s"],
                "arms": [
                    {
                        "id": s["arm_id"],
                        "tag": s["arm_tag"],
                        "st": s["steps"],
                        "tkM": s["tokens_M"],
                        "m": {k: v["unseen_bpb"] for k, v in s["milestones"].items()},
                        "mg": {k: v["mem_gap_bpb"] for k, v in s["milestones"].items()},
                        "raw": s["variants"]["raw"]["unseen_bpb"],
                        "c_swa": s["variants"].get("chord_swa", {}).get("unseen_bpb"),
                        "s07_swa": s["variants"].get("sphere_swa_07", {}).get("unseen_bpb"),
                        "s_swa": s["variants"].get("sphere_swa", {}).get("unseen_bpb"),
                        "db": s["debias_probe_unseen_bpb"],
                        "uns": s["unseen_bpb"],
                        "syn": s["unseen_synth_bpb"],
                        "cpy": s["unseen_copy_bpb"],
                        "seen": s["seen_bpb"],
                        "gap": s["mem_gap_bpb"],
                        "d": s["delta_vs_ctrl_bpb"],
                        "ci": [s["ci95_lo"], s["ci95_hi"]],
                        "var": s["best_variant"],
                    }
                    for s in all_summaries
                ],
            }
            print("GROUPB_SUMMARY_JSON:" + json.dumps(compact_json, separators=(",", ":")), flush=True)
        except BaseException:
            traceback.print_exc()


def _run_ddp_full_mode(
    *,
    args,
    rank: int,
    world: int,
    device: torch.device,
    tok_src_path: str,
    ctok: M.CopyTikTok,
    conj_lut_gpu: torch.Tensor,
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    prompt_hashes: np.ndarray,
    sess_hashes: np.ndarray,
    shard_of: np.ndarray,
    eff_shards: int,
    resampler: GoldenEpochResampler,
    ev: FastArgsBPBEvaluator,
    cal_docs: list,
    cal_doc_repos: list,
    unseen_test_docs: list,
    seen_probe_docs: list,
    active_train_docs: list,
    split_stats: dict,
    n_eff: np.ndarray,
    tf_arr: np.ndarray,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    ready_info: dict,
    t_script_start: float,
    hot_swap_meta_fn=None,
    arg_blk_cs: np.ndarray = None,
):
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)

    def _build_member(m_cfg_cur: dict, init_seed: int):
        torch.manual_seed(int(init_seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(init_seed))
        with torch.device("meta"):
            mdl = M.make_model(m_cfg_cur, init_weights=False)
        mdl = mdl.to_empty(device=device)
        mdl.reset_parameters(seed=int(init_seed))
        if world > 1 and dist.is_initialized():
            for _p_init in mdl.parameters():
                dist.broadcast(_p_init.data, src=0)
        _attach_surface_rows_if_enabled(
            mdl, ctok, ev.tagger, bool(args.use_surface_emb), bool(args.use_surface_head)
        )
        op = OZ.make_sharded_optimizer(
            mdl,
            rank=rank,
            world=world,
            momentum=args.momentum,
            beta1=args.beta1,
            beta2=args.beta2,
            muon_beta2=args.muon_beta2,
            horizon_b2=True,
            max_grad_norm=args.max_grad_norm,
            emb_wd=float(args.emb_wd),
            norm_wd=float(args.norm_wd),
            head_row_eq=float(args.head_row_eq),
            head_surface_rows=mdl.head_surface_rows,
            head_bias_lr_scale=float(getattr(args, "head_bias_lr_scale", 0.25)),
            head_bias_wd=float(getattr(args, "head_bias_wd", 0.02)),
            canon_d_lr_scale=float(getattr(args, "canon_d_lr_scale", 3.0)),
        )
        if device.type == "cuda" and getattr(mdl, "is_inkling", False):
            M.IT.canond_swiglu_self_check(device)
            if not args.no_compile_optim:
                M.IT.compile_inkling_blocks()
        if (device.type == "cuda" or os.environ.get("NANOTB_TEST_COMPILE_OPTIM") == "1") and not args.no_compile_optim:
            try:
                op.warmup_compiled_helpers()
            except Exception as exc_comp:
                if rank == 0:
                    print(f"[warn] compile_optim warmup fallback to eager: {exc_comp}", flush=True)
                OZ.reset_compiled_helpers()
        return mdl, op

    g_off_map, n_rho_toks = (
        build_compact_rho_map(offs, active_train_docs) if args.use_bounded_rho else (None, 0)
    )
    rh_cfg = (
        {"n0": args.hill_n0, "gamma": args.hill_gamma, "w_floor": args.hill_floor}
        if args.use_repohill
        else None
    )

    ev.prepare_docs(cal_docs)
    ev.prepare_docs(unseen_test_docs)
    ev.prepare_docs(seen_probe_docs)

    b_marg_m0_np = compute_head_marginal_bias(
        toks, cats_mmap, offs, active_train_docs, ctok.vocab_size, args,
        w_tc_shell, w_reply, int(ctok.bos_id),
        mode=str(getattr(args, "head_marginal", "repo_sqrt_args_only_lse0")),
        smoothing_m_over_v=float(getattr(args, "head_marginal_m_over_v", 8.0)),
        repo_ids=getattr(resampler, "repo_ids", None),
    )
    b_marg_m0 = torch.from_numpy(b_marg_m0_np).to(device=device, dtype=torch.float32)

    m_steps = (
        tuple(int(x) for x in str(args.milestone_steps).split(",") if x.strip())
        if args.milestone_steps
        else ()
    )

    if not bool(getattr(args, "ensemble_k2", 0)):
        m_cfg = make_model_config(args, ctok, eot_id)
        model, opt = _build_member(m_cfg, int(args.seed))
        win_list = [model.get_visit_provider(v).window for v in range(model.n_visits)]
        ep_cache = {}

        def _pack_fn(T_val: int, ep_val: int, _wl=win_list):
            return pack_epoch_sharded_bins(
                offs, T_val, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=int(args.ctx_warmup),
                epoch=ep_val,
                layer_windows=_wl,
                golden_part_tile=bool(args.golden_part_tile),
                arg_blk_cs=arg_blk_cs,
                argdense_k=int(getattr(args, "argdense_k", 1)),
                argdense_mode=str(getattr(args, "argdense_mode", "qmc_pow2")),
            )

        if world > 1 and dist.is_initialized():
            dist.barrier()
        elapsed_pre = time.perf_counter() - t_script_start
        wall_budget_s = max(15.0, float(args.target_train_wall) - elapsed_pre - 14.0)
        if world > 1 and dist.is_initialized():
            wb_t = torch.tensor([float(wall_budget_s)], dtype=torch.float64, device=device)
            dist.broadcast(wb_t, src=0)
            wall_budget_s = float(wb_t.item())

        summ, _, _ = _run_training_core(
            arm_tag="ddp_full",
            model=model,
            opt=opt,
            ctok=ctok,
            conj_lut_gpu=conj_lut_gpu,
            toks=toks,
            cats_mmap=cats_mmap,
            pack_fn=_pack_fn,
            epoch_cache=ep_cache,
            ev=ev,
            cal_docs=cal_docs,
            unseen_test_docs=unseen_test_docs,
            seen_probe_docs=seen_probe_docs,
            n_eff=n_eff,
            tf_arr=tf_arr,
            w_tc_shell=w_tc_shell,
            w_reply=w_reply,
            anneal_min=anneal_min,
            args=args,
            device=device,
            opt_rank=rank,
            opt_world=world,
            use_step_clock=True,
            wall_budget_s=wall_budget_s,
            milestone_steps=m_steps,
            repohill_cfg=rh_cfg,
            use_logit_debias=bool(args.use_logit_debias),
            use_bounded_rho=bool(args.use_bounded_rho),
            rho_floor=float(args.rho_floor),
            g_off_map=g_off_map,
            n_rho_toks=n_rho_toks,
            log_prefix="",
            verbose=True,
            hot_swap_meta_fn=hot_swap_meta_fn,
            base_logit_bias=b_marg_m0,
            cal_doc_repos=cal_doc_repos,
            extra_allowed_tiers={0, 1, 2},
        )

        save_err = None
        if rank == 0:
            try:
                sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                cfg_export = {
                    "model": m_cfg,
                    "tokenizer_path": tok_src_path,
                    "run_mode": "ddp_full",
                    "best_variant": summ["best_variant"],
                }
                _atomic_save_export(args.out, sd_cpu, cfg_export)
                summ["total_train_py_s"] = round(time.perf_counter() - t_script_start, 2)
                summ["split_stats"] = split_stats
                with open(os.path.join(args.out, "ddp_full_report.json"), "w", encoding="utf-8") as f_rep:
                    json.dump(summ, f_rep, indent=2)
                print("DDP_FULL_SUMMARY_JSON:" + json.dumps(summ, separators=(",", ":")), flush=True)
            except BaseException as exc:
                traceback.print_exc()
                save_err = repr(exc)

        if world > 1 and dist.is_initialized():
            err_box = [save_err]
            dist.broadcast_object_list(err_box, src=0)
            save_err = err_box[0]
        if save_err is not None:
            raise RuntimeError(f"DDP export failed on rank 0: {save_err}")
        return

    # ---- Sequential Cross-Architecture `K=2` Pure-Static Ensemble (`m0` Inkling2Mini + `m1` Deep-MHGAU) ----
    m0_arch = str(getattr(args, "k2_m0_arch", "inkling2")).strip().lower()
    if m0_arch in ("inkling", "inkling2", "inkling_2_mini"):
        if int(args.hidden) >= 512:
            m0_ov = {
                "arch": "inkling2",
                "layers": int(getattr(args, "ink_layers", 16)),
                "hidden": int(args.hidden),
                "inter": int(getattr(args, "ink_inter", 3072)),
                "mlp_dim": int(getattr(args, "ink_inter", 3072)),
                "heads": int(args.heads),
                "kv_heads": int(getattr(args, "ink_kv_heads", 4)),
            }
        else:
            m0_ov = {
                "arch": "inkling2",
                "layers": max(4, int(args.layers)),
                "hidden": int(args.hidden),
                "inter": 3 * int(args.hidden),
                "mlp_dim": 3 * int(args.hidden),
                "heads": int(args.heads),
                "kv_heads": min(int(args.heads), int(getattr(args, "ink_kv_heads", 4))),
            }
    else:
        m0_ov = {
            "arch": "mhgau",
            "window_schedule": (1024, 2048, 4096, 8192, 2048, -1),
            "rope_theta": float(args.rope_theta),
            "holo_gammas": (0.35, 0.65, 0.82),
        }
    m0_cfg = make_model_config(args, ctok, eot_id, overrides=m0_ov)
    model_m0, opt_m0 = _build_member(m0_cfg, int(args.seed))
    win_list_m0 = [model_m0.get_visit_provider(v).window for v in range(model_m0.n_visits)]
    ep_cache_m0 = {}

    def _pack_fn_m0(T_val: int, ep_val: int, _wl=win_list_m0):
        return pack_epoch_sharded_bins(
            offs, T_val, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=int(args.ctx_warmup),
            epoch=ep_val,
            layer_windows=_wl,
            golden_part_tile=bool(args.golden_part_tile),
            arg_blk_cs=arg_blk_cs,
            argdense_k=int(getattr(args, "argdense_k", 1)),
            argdense_mode=str(getattr(args, "argdense_mode", "qmc_pow2")),
        )

    if world > 1 and dist.is_initialized():
        dist.barrier()
    elapsed_pre_m0 = time.perf_counter() - t_script_start
    avail_total_s = max(20.0, float(args.target_train_wall) - elapsed_pre_m0 - 30.0)
    m0_wall_s = max(8.0, avail_total_s * float(getattr(args, "k2_m0_wall_frac", 0.54)))
    if world > 1 and dist.is_initialized():
        wb0_t = torch.tensor([float(m0_wall_s)], dtype=torch.float64, device=device)
        dist.broadcast(wb0_t, src=0)
        m0_wall_s = float(wb0_t.item())

    if rank == 0:
        n_p0 = sum(p.numel() for p in model_m0.parameters()) / 1e6
        print(
            f"[k2:m0] Starting {m0_cfg.get('arch', 'mhgau')}-{m0_cfg['layers']}Lx{m0_cfg['hidden']}Dx{m0_cfg['mlp_dim']}M ({n_p0:.1f}M params) "
            f"wall_budget={m0_wall_s:.1f}s lr_mult={args.lr_mult} marginal={args.head_marginal} tiers={{0,1,2}}",
            flush=True,
        )

    shared_extra_manifests = []
    summ_m0, m0_uns_bits, m0_uns_bytes = _run_training_core(
        arm_tag="ddp_full_m0",
        model=model_m0,
        opt=opt_m0,
        ctok=ctok,
        conj_lut_gpu=conj_lut_gpu,
        toks=toks,
        cats_mmap=cats_mmap,
        pack_fn=_pack_fn_m0,
        epoch_cache=ep_cache_m0,
        ev=ev,
        cal_docs=cal_docs,
        unseen_test_docs=unseen_test_docs,
        seen_probe_docs=seen_probe_docs,
        n_eff=n_eff,
        tf_arr=tf_arr,
        w_tc_shell=w_tc_shell,
        w_reply=w_reply,
        anneal_min=anneal_min,
        args=args,
        device=device,
        opt_rank=rank,
        opt_world=world,
        use_step_clock=True,
        wall_budget_s=m0_wall_s,
        milestone_steps=m_steps,
        repohill_cfg=rh_cfg,
        use_logit_debias=bool(args.use_logit_debias),
        use_bounded_rho=bool(args.use_bounded_rho),
        rho_floor=float(args.rho_floor),
        g_off_map=g_off_map,
        n_rho_toks=n_rho_toks,
        log_prefix="[m0]",
        verbose=True,
        hot_swap_meta_fn=hot_swap_meta_fn,
        base_logit_bias=b_marg_m0,
        cal_doc_repos=cal_doc_repos,
        extra_allowed_tiers={0, 1, 2},
        extra_manifests_io=shared_extra_manifests,
        data_seed_ov=int(args.seed),
        lr_mult_ov=float(args.lr_mult),
    )

    # Cache `m0` CPU `log_softmax` on `cal_docs` & `unseen_test_docs`, write `model_m0.pt`, and free 100% of `m0` VRAM!
    rope_cos_m0, rope_sin_m0 = M.rope_tables(
        int(args.seq_len),
        int(m0_cfg.get("rope_dim", 32)),
        float(m0_cfg.get("rope_theta", 1_000_000.0)),
        device,
    )
    lp_m0_cal = ev.collect_eval_logprobs(
        model_m0, cal_docs, device, rope_cos_m0, rope_sin_m0, rank=rank, world=world
    )
    lp_m0_uns = ev.collect_eval_logprobs(
        model_m0, unseen_test_docs, device, rope_cos_m0, rope_sin_m0, rank=rank, world=world
    )

    m0_save_err = None
    if rank == 0:
        try:
            sd_m0_cpu = {k: v.detach().cpu().clone() for k, v in model_m0.state_dict().items()}
            _atomic_save_ckpt_file(args.out, "model_m0.pt", sd_m0_cpu)
            del sd_m0_cpu
        except BaseException as exc_m0:
            traceback.print_exc()
            m0_save_err = repr(exc_m0)
    if world > 1 and dist.is_initialized():
        err_box0 = [m0_save_err]
        dist.broadcast_object_list(err_box0, src=0)
        m0_save_err = err_box0[0]
    if m0_save_err is not None:
        raise RuntimeError(f"m0 checkpoint save failed on rank 0: {m0_save_err}")

    del opt_m0, model_m0, rope_cos_m0, rope_sin_m0, ep_cache_m0
    gc.collect()
    if device.type == "cuda":
        try:
            if hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
        except Exception:
            pass
        torch.cuda.empty_cache()

    # Build `m1` (`Wide-12L x 1280D x 3840I, H=20, KV=5, SW=1024, BoundFull[3,9], HoloDual, Hydra(prime_off=4)` Inkling2Mini)
    m1_arch = str(getattr(args, "k2_m1_arch", "inkling2")).strip().lower()
    req_m1_hidden = int(getattr(args, "k2_m1_hidden", 1280))
    if int(args.hidden) >= 512 or req_m1_hidden < 512:
        m1_layers = int(getattr(args, "k2_m1_layers", 12))
        m1_heads = int(getattr(args, "k2_m1_heads", 20))
        m1_kv_heads = int(getattr(args, "k2_m1_kv_heads", 5))
        m1_hidden = req_m1_hidden
        m1_mlp_dim = int(getattr(args, "k2_m1_mlp_dim", 3840))
        m1_sw = int(getattr(args, "k2_m1_sliding_window", 1024))
        m1_rext = int(getattr(args, "k2_m1_rel_extent", 1024))
        m1_fe = int(getattr(args, "k2_m1_full_every", 6))
        m1_fo = int(getattr(args, "k2_m1_full_offset", 3))
        m1_arb = int(getattr(args, "k2_m1_ar_block", 3))
    else:
        m1_layers = max(4, int(args.layers))
        m1_heads = max(4, ((int(args.heads) + 4) // 4) * 4) if int(args.head_dim) == 64 else max(2, int(args.heads))
        m1_kv_heads = max(1, m1_heads // 2)
        m1_hidden = m1_heads * int(args.head_dim)
        m1_mlp_dim = 3 * m1_hidden
        m1_sw = int(getattr(args, "k2_m1_sliding_window", 1024))
        m1_rext = int(getattr(args, "k2_m1_rel_extent", 1024))
        m1_fe = max(2, m1_layers // 2)
        m1_fo = 1
        m1_arb = max(2, m1_layers // 2)

    if m1_arch in ("inkling", "inkling2", "inkling_2_mini"):
        m1_ov = {
            "arch": "inkling2",
            "layers": m1_layers,
            "hidden": m1_hidden,
            "inter": m1_mlp_dim,
            "mlp_dim": m1_mlp_dim,
            "heads": m1_heads,
            "kv_heads": min(m1_heads, max(1, m1_kv_heads)),
            "sliding_window_size": m1_sw,
            "rel_extent": m1_rext,
            "full_every": m1_fe,
            "full_attn_offset": m1_fo,
            "n_layers_per_attn_res_block": m1_arb,
            "ar_reset_boundary": bool(getattr(args, "k2_m1_ar_reset_boundary", 0)),
            "use_holo_dual": bool(getattr(args, "k2_m1_use_holo_dual", 1)),
            "hydra_source0": bool(getattr(args, "k2_m1_hydra_source0", 0)),
            "hydra_prime_offset": int(getattr(args, "k2_m1_hydra_prime_offset", 4)),
            "use_xsa_full": bool(getattr(args, "k2_m1_use_xsa_full", 0)),
        }
    else:
        m1_ov = {
            "arch": "mhgau",
            "layers": m1_layers,
            "hidden": m1_hidden,
            "mlp_dim": m1_mlp_dim,
            "heads": m1_heads,
            "kv_heads": m1_kv_heads,
            "window_schedule": (1024, 2048, 4096, 8192, 2048, -1) if m1_layers >= 20 else (1024, 2048, 8192, -1),
            "rope_theta": float(getattr(args, "k2_m1_rope_theta", 1_000_000.0)),
            "holo_gammas": (0.35, 0.65, 0.82) if m1_layers >= 20 else (0.30, 0.60, 0.80),
            "parcae_spec": "",
        }
    m1_cfg = make_model_config(args, ctok, eot_id, overrides=m1_ov)
    if device.type == "cuda" and m1_hidden != int(args.hidden):
        CK.verify_dense_bf16_ce(ctok.vocab_size, m1_hidden, device)

    seed_m1 = int(args.seed) + 98803
    shard_of_m1, _, eff_shards_m1 = assign_shards_from_prompt_hashes(prompt_hashes, args.n_shards, seed_m1)
    resampler_m1 = GoldenEpochResampler(resampler.p_inc, resampler.repo_ids, resampler.holdout_set, seed_m1)
    b_marg_m1_np = compute_head_marginal_bias(
        toks, cats_mmap, offs, active_train_docs, ctok.vocab_size, args,
        w_tc_shell, w_reply, int(ctok.bos_id),
        mode=str(getattr(args, "k2_m1_head_marginal", "args_only_lse0")),
        smoothing_m_over_v=float(getattr(args, "head_marginal_m_over_v", 8.0)),
        repo_ids=getattr(resampler, "repo_ids", None),
    )
    b_marg_m1 = torch.from_numpy(b_marg_m1_np).to(device=device, dtype=torch.float32)

    model_m1, opt_m1 = _build_member(m1_cfg, seed_m1)
    win_list_m1 = [model_m1.get_visit_provider(v).window for v in range(model_m1.n_visits)]
    ep_cache_m1 = {}

    def _pack_fn_m1(T_val: int, ep_val: int, _wl=win_list_m1):
        return pack_epoch_sharded_bins(
            offs, T_val, shard_of_m1, eff_shards_m1, resampler_m1, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=int(args.ctx_warmup),
            epoch=ep_val,
            layer_windows=_wl,
            golden_part_tile=bool(args.golden_part_tile),
            arg_blk_cs=arg_blk_cs,
            argdense_k=int(getattr(args, "argdense_k", 1)),
            argdense_mode=str(getattr(args, "argdense_mode", "qmc_pow2")),
        )

    if world > 1 and dist.is_initialized():
        dist.barrier()
    elapsed_before_m1 = time.perf_counter() - t_script_start
    m1_wall_s = max(8.0, float(args.target_train_wall) - elapsed_before_m1 - 16.0)
    if world > 1 and dist.is_initialized():
        wb1_t = torch.tensor([float(m1_wall_s)], dtype=torch.float64, device=device)
        dist.broadcast(wb1_t, src=0)
        m1_wall_s = float(wb1_t.item())

    m1_lr_mult = float(getattr(args, "k2_m1_lr_mult", 0.85))
    if rank == 0:
        n_p1 = sum(p.numel() for p in model_m1.parameters()) / 1e6
        print(
            f"[k2:m1] Starting {m1_cfg.get('arch', 'mhgau')}-{m1_cfg['layers']}Lx{m1_cfg['hidden']}Dx{m1_cfg['mlp_dim']}M ({n_p1:.1f}M params) "
            f"wall_budget={m1_wall_s:.1f}s lr_mult={m1_lr_mult} marginal={args.k2_m1_head_marginal} tiers={{0,1}} "
            f"reused_extra_shards={len(shared_extra_manifests)}",
            flush=True,
        )

    summ_m1, m1_uns_bits, m1_uns_bytes = _run_training_core(
        arm_tag="ddp_full_m1",
        model=model_m1,
        opt=opt_m1,
        ctok=ctok,
        conj_lut_gpu=conj_lut_gpu,
        toks=toks,
        cats_mmap=cats_mmap,
        pack_fn=_pack_fn_m1,
        epoch_cache=ep_cache_m1,
        ev=ev,
        cal_docs=cal_docs,
        unseen_test_docs=unseen_test_docs,
        seen_probe_docs=seen_probe_docs,
        n_eff=n_eff,
        tf_arr=tf_arr,
        w_tc_shell=w_tc_shell,
        w_reply=w_reply,
        anneal_min=anneal_min,
        args=args,
        device=device,
        opt_rank=rank,
        opt_world=world,
        use_step_clock=True,
        wall_budget_s=m1_wall_s,
        milestone_steps=m_steps,
        repohill_cfg=rh_cfg,
        use_logit_debias=bool(args.use_logit_debias),
        use_bounded_rho=bool(args.use_bounded_rho),
        rho_floor=float(args.rho_floor),
        g_off_map=g_off_map,
        n_rho_toks=n_rho_toks,
        log_prefix="[m1]",
        verbose=True,
        hot_swap_meta_fn=hot_swap_meta_fn,
        base_logit_bias=b_marg_m1,
        cal_doc_repos=cal_doc_repos,
        extra_allowed_tiers={0, 1},
        extra_manifests_io=shared_extra_manifests,
        extra_max_frac_ov=float(getattr(args, "k2_m1_extra_max_frac", 0.36)),
        extra_cd_zero_at_ov=float(getattr(args, "k2_m1_extra_cd_zero_at", 0.76)),
        data_seed_ov=seed_m1,
        lr_mult_ov=m1_lr_mult,
    )

    rope_cos_m1, rope_sin_m1 = M.rope_tables(
        int(args.seq_len),
        int(m1_cfg.get("rope_dim", 32)),
        float(m1_cfg.get("rope_theta", 1_000_000.0)),
        device,
    )
    lp_m1_cal = ev.collect_eval_logprobs(
        model_m1, cal_docs, device, rope_cos_m1, rope_sin_m1, rank=rank, world=world
    )
    lp_m1_uns = ev.collect_eval_logprobs(
        model_m1, unseen_test_docs, device, rope_cos_m1, rope_sin_m1, rank=rank, world=world
    )

    t_k2_cal0 = time.perf_counter()
    ens_cal = calibrate_k2_ensemble_oos(
        lp_m0_cal, lp_m1_cal, cal_doc_repos, seed=int(args.seed), device=device, rank=rank, world=world,
        is_final=(str(args.mode) == "final"),
    )
    ens_id_tau_np = ens_cal.pop("_ens_id_inv_tau_np", None)
    ens_uns = eval_k2_logprobs(
        lp_m0_uns, lp_m1_uns,
        w0=ens_cal["w0"], beta_geo=ens_cal["beta_geo"], inv_tau=ens_cal["inv_tau"],
        ens_id_inv_tau=ens_id_tau_np,
        device=device, world=world,
    )
    k2_cal_s = round(time.perf_counter() - t_k2_cal0, 2)

    if len(ens_uns["doc_bits"]) > 0 and len(m0_uns_bits) == len(ens_uns["doc_bits"]):
        d_vs_m0, ci0_lo, ci0_hi = paired_bootstrap_ci(
            m0_uns_bits, m0_uns_bytes, ens_uns["doc_bits"], ens_uns["doc_bytes"]
        )
        d_vs_m1, ci1_lo, ci1_hi = paired_bootstrap_ci(
            m1_uns_bits, m1_uns_bytes, ens_uns["doc_bits"], ens_uns["doc_bytes"]
        )
    else:
        d_vs_m0, ci0_lo, ci0_hi = 0.0, 0.0, 0.0
        d_vs_m1, ci1_lo, ci1_hi = 0.0, 0.0, 0.0

    save_err = None
    if rank == 0:
        try:
            sd_m1_cpu = {k: v.detach().cpu().clone() for k, v in model_m1.state_dict().items()}
            w0_f = float(ens_cal["w0"])
            if w0_f >= 1.0 - 1e-5:
                # Degenerate single-m0 fallback: promote already-saved `model_m0.pt` to `model.pt`
                os.replace(os.path.join(args.out, "model_m0.pt"), os.path.join(args.out, "model.pt"))
                cfg_export = {
                    "model": m0_cfg,
                    "tokenizer_path": tok_src_path,
                    "run_mode": "ddp_full_k2_fallback_m0",
                    "best_variant": summ_m0["best_variant"],
                }
                tmp_cfg = os.path.join(args.out, f"config.json.tmp.{os.getpid()}")
                with open(tmp_cfg, "w", encoding="utf-8") as f_c:
                    json.dump(cfg_export, f_c, indent=2)
                os.replace(tmp_cfg, os.path.join(args.out, "config.json"))
            elif w0_f <= 1e-5:
                _atomic_save_export(
                    args.out,
                    sd_m1_cpu,
                    {
                        "model": m1_cfg,
                        "tokenizer_path": tok_src_path,
                        "run_mode": "ddp_full_k2_fallback_m1",
                        "best_variant": summ_m1["best_variant"],
                    },
                )
            else:
                _atomic_save_ckpt_file(args.out, "model_m1.pt", sd_m1_cpu)
                cfg_export = {
                    "model": m0_cfg,
                    "ensemble_ckpts": ["model_m0.pt", "model_m1.pt"],
                    "ensemble_model_cfgs": [m0_cfg, m1_cfg],
                    "ensemble_weights": [round(w0_f, 6), round(1.0 - w0_f, 6)],
                    "ensemble_beta_geo": ens_cal["beta_geo"],
                    "ensemble_inv_tau": ens_cal["inv_tau"],
                    "tokenizer_path": tok_src_path,
                    "run_mode": "ddp_full_k2",
                    "m0_best_variant": summ_m0["best_variant"],
                    "m1_best_variant": summ_m1["best_variant"],
                }
                if ens_cal.get("ens_id_tau_applied") and ens_id_tau_np is not None:
                    _atomic_save_ckpt_file(
                        args.out,
                        "ensemble_id_inv_tau.pt",
                        torch.from_numpy(np.asarray(ens_id_tau_np, dtype=np.float32)).contiguous(),
                    )
                    cfg_export["ensemble_id_inv_tau_file"] = "ensemble_id_inv_tau.pt"
                _atomic_save_k2_config(args.out, cfg_export)

            k2_report = {
                "run_mode": "ddp_full_k2",
                "total_train_py_s": round(time.perf_counter() - t_script_start, 2),
                "k2_cal_s": k2_cal_s,
                "ensemble_cal": ens_cal,
                "unseen_bpb": ens_uns["args_bpb"],
                "unseen_synth_bpb": ens_uns["synth_bpb"],
                "unseen_copy_bpb": ens_uns["copy_bpb"],
                "delta_vs_m0_bpb": d_vs_m0,
                "ci95_vs_m0": [ci0_lo, ci0_hi],
                "delta_vs_m1_bpb": d_vs_m1,
                "ci95_vs_m1": [ci1_lo, ci1_hi],
                "m0": summ_m0,
                "m1": summ_m1,
                "split_stats": split_stats,
            }
            with open(os.path.join(args.out, "ddp_full_report.json"), "w", encoding="utf-8") as f_rep:
                json.dump(k2_report, f_rep, indent=2)
            print(
                f"[k2:done] cal_mode={ens_cal['mode']} w=({ens_cal['w0']:.3f},{ens_cal['w1']:.3f}) "
                f"bg={ens_cal['beta_geo']:.2f} inv_tau={ens_cal['inv_tau']:.3f} | "
                f"m0_uns={summ_m0['unseen_bpb']:.6f} m1_uns={summ_m1['unseen_bpb']:.6f} -> "
                f"k2_uns={ens_uns['args_bpb']:.6f} (d_m0={d_vs_m0:+.6f} [{ci0_lo:+.6f},{ci0_hi:+.6f}], "
                f"d_m1={d_vs_m1:+.6f} [{ci1_lo:+.6f},{ci1_hi:+.6f}])",
                flush=True,
            )
            compact_k2 = {
                "mode": "k2",
                "t_s": k2_report["total_train_py_s"],
                "cal": ens_cal,
                "m0_st": summ_m0["steps"],
                "m1_st": summ_m1["steps"],
                "m0_uns": summ_m0["unseen_bpb"],
                "m1_uns": summ_m1["unseen_bpb"],
                "k2_uns": ens_uns["args_bpb"],
                "k2_syn": ens_uns["synth_bpb"],
                "k2_cpy": ens_uns["copy_bpb"],
                "d_m0": d_vs_m0,
                "ci_m0": [ci0_lo, ci0_hi],
                "d_m1": d_vs_m1,
                "ci_m1": [ci1_lo, ci1_hi],
            }
            print("DDP_FULL_SUMMARY_JSON:" + json.dumps(compact_k2, separators=(",", ":")), flush=True)
        except BaseException as exc:
            traceback.print_exc()
            save_err = repr(exc)

    if world > 1 and dist.is_initialized():
        err_box = [save_err]
        dist.broadcast_object_list(err_box, src=0)
        save_err = err_box[0]
    if save_err is not None:
        raise RuntimeError(f"DDP K=2 export failed on rank 0: {save_err}")


def parse():
    p = argparse.ArgumentParser(description="sr-31 Group B Pure-Static Anti-Memorization Speedrun Trainer")
    p.add_argument("--data", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--mode", type=str, default="dev", choices=["dev", "final", "smoke"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sub10_proxy", type=int, default=0)
    p.add_argument("--run_mode", type=str, default="ddp_full", choices=["8arm", "ddp_full"])
    p.add_argument("--arm_ids", type=str, default="0,1,2,3,4,5,6,7")
    p.add_argument("--arm8_sub_toks", type=int, default=18_000_000)
    p.add_argument("--arm_wall_cap_s", type=float, default=585.0)
    p.add_argument("--target_train_wall", type=float, default=8560.0)
    p.add_argument("--milestone_steps", type=str, default="")
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument("--max_docs", type=int, default=0)
    p.add_argument("--retok_workers", type=int, default=32)
    p.add_argument("--retok_max_s", type=float, default=135.0)
    p.add_argument("--meta_timeout_s", type=float, default=300.0)

    # Tokenizer (`sr-53` cross-pool `SystemBodyMacro=8` + `DualSurface` + `Chizat 2026` SqrtRepo-ArgsLSE0 static head marginal)
    p.add_argument("--target_vocab", type=int, default=32768)
    p.add_argument("--tok_fit_docs", type=int, default=3600)
    p.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    p.add_argument("--tok_fit_max_mb", type=float, default=64.0)
    p.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    p.add_argument("--holdout_mod", type=int, default=16)
    p.add_argument("--macro_sys_bodies", type=int, default=8)
    p.add_argument("--sys_macro_strip_bpe", type=int, default=0)
    p.add_argument("--use_surface_emb", type=int, default=1)
    p.add_argument("--use_surface_head", type=int, default=1)
    p.add_argument(
        "--head_marginal",
        type=str,
        default="repo_sqrt_args_only_lse0",
        choices=[
            "none",
            "loss_weighted",
            "args_only",
            "loss_weighted_lse0",
            "args_only_lse0",
            "repo_sqrt_args_only_lse0",
        ],
    )
    p.add_argument("--head_marginal_m_over_v", type=float, default=8.0)

    # Backbone (`m0`: `12L x 1024D x 3072I, H=16, KV=4, SW=512, BoundFull[5,11]` + `m1`: `12L x 1280D x 3840I, H=20, KV=5, SW=1024, BoundFull[3,9], HoloDual, Hydra(prime_off=4)`)
    p.add_argument("--arch", type=str, default="inkling2", choices=["mhgau", "inkling2"])
    p.add_argument("--ink_layers", type=int, default=12)
    p.add_argument("--ink_inter", type=int, default=3072)
    p.add_argument("--ink_kv_heads", type=int, default=4)
    p.add_argument("--ink_d_rel", type=int, default=16)
    p.add_argument("--ink_sliding_window", type=int, default=512)
    p.add_argument("--ink_rel_extent", type=int, default=512)
    p.add_argument("--ink_fourier_near", type=int, default=64)
    p.add_argument("--ink_fourier_freqs", type=int, default=32)
    p.add_argument("--ink_full_every", type=int, default=6)
    p.add_argument("--ink_full_offset", type=int, default=5)
    p.add_argument("--ink_ar_block", type=int, default=6)
    p.add_argument("--ink_ar_reset_boundary", type=int, default=1)
    p.add_argument("--ink_log_n_floor", type=int, default=8192)
    p.add_argument("--ink_log_alpha", type=float, default=0.10)
    p.add_argument("--ink_loop_passes", type=int, default=1)
    p.add_argument("--ink_use_dense_ve", type=int, default=0)
    p.add_argument("--ink_ve_mode", type=str, default="lexmix", choices=["lexmix", "tanh", "add"])
    p.add_argument("--ink_ve_every", type=int, default=3)
    p.add_argument("--ink_ve_bias_init", type=float, default=-1.5)
    p.add_argument("--ink_use_sublayer_scale", type=int, default=1)
    p.add_argument("--ink_use_smear", type=int, default=1)
    p.add_argument("--ink_smear_mode", type=str, default="convex", choices=["convex", "additive"])
    p.add_argument("--ink_use_hydra_mem", type=int, default=1)
    p.add_argument("--ink_hydra_rows", type=int, default=8192)
    p.add_argument("--ink_hydra_source0", type=int, default=1)
    p.add_argument("--ink_hydra_prime_offset", type=int, default=0)
    p.add_argument("--ink_hydra_l0_attn", type=int, default=0)
    p.add_argument("--ink_use_holo_dual", type=int, default=0)
    p.add_argument("--ink_use_xsa_full", type=int, default=0)
    p.add_argument("--ink_use_canon_d", type=int, default=1)
    p.add_argument("--ink_use_canon_ac", type=int, default=1)
    p.add_argument("--ink_use_mlp_x0", type=int, default=1)
    p.add_argument("--ink_head_bias", type=int, default=1)
    p.add_argument("--ink_checkpoint_loop", type=int, default=0)

    p.add_argument("--ensemble_k2", type=int, default=1)
    p.add_argument("--k2_m0_arch", type=str, default="inkling2", choices=["mhgau", "inkling2"])
    p.add_argument("--k2_m1_arch", type=str, default="inkling2", choices=["mhgau", "inkling2"])
    p.add_argument("--k2_m0_wall_frac", type=float, default=0.45)
    p.add_argument("--k2_m1_layers", type=int, default=12)
    p.add_argument("--k2_m1_hidden", type=int, default=1280)
    p.add_argument("--k2_m1_mlp_dim", type=int, default=3840)
    p.add_argument("--k2_m1_heads", type=int, default=20)
    p.add_argument("--k2_m1_kv_heads", type=int, default=5)
    p.add_argument("--k2_m1_sliding_window", type=int, default=1024)
    p.add_argument("--k2_m1_rel_extent", type=int, default=1024)
    p.add_argument("--k2_m1_full_every", type=int, default=6)
    p.add_argument("--k2_m1_full_offset", type=int, default=3)
    p.add_argument("--k2_m1_ar_block", type=int, default=3)
    p.add_argument("--k2_m1_ar_reset_boundary", type=int, default=0)
    p.add_argument("--k2_m1_use_holo_dual", type=int, default=1)
    p.add_argument("--k2_m1_hydra_source0", type=int, default=0)
    p.add_argument("--k2_m1_hydra_prime_offset", type=int, default=4)
    p.add_argument("--k2_m1_use_xsa_full", type=int, default=0)
    p.add_argument("--k2_m1_rope_theta", type=float, default=500_000.0)
    p.add_argument("--k2_m1_lr_mult", type=float, default=0.88)
    p.add_argument(
        "--k2_m1_head_marginal",
        type=str,
        default="args_only_lse0",
        choices=[
            "none",
            "loss_weighted",
            "args_only",
            "loss_weighted_lse0",
            "args_only_lse0",
            "repo_sqrt_args_only_lse0",
        ],
    )
    p.add_argument("--k2_m1_extra_max_frac", type=float, default=0.38)
    p.add_argument("--k2_m1_extra_cd_zero_at", type=float, default=0.76)

    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=16)
    p.add_argument("--kv_heads", type=int, default=16)
    p.add_argument("--head_dim", type=int, default=64)
    p.add_argument("--gate_groups", type=int, default=2)
    p.add_argument("--mlp_dim", type=int, default=3072)
    p.add_argument("--rope_dim", type=int, default=32)
    p.add_argument("--rope_theta", type=float, default=1_000_000.0)
    p.add_argument("--parcae_spec", type=str, default="")
    p.add_argument("--completep_base", type=int, default=0)
    p.add_argument("--attn_out_init_scale", type=float, default=1.0)
    p.add_argument("--use_mlp_x0", type=int, default=0)
    p.add_argument("--mlp_x0_init", type=float, default=0.08)
    p.add_argument("--head_dropout", type=float, default=0.0)
    p.add_argument("--preflight_peak_step", type=int, default=1)

    # Sequence / Curriculum / Packing (`Golden-Phase Exact Partition Tiling` + `stage1_frac=0.18` wall-clock Stage 1)
    p.add_argument("--seq_len", type=int, default=32768)
    p.add_argument("--stage1_seq_len", type=int, default=16384)
    p.add_argument("--stage1_steps", type=int, default=1400)
    p.add_argument("--stage1_frac", type=float, default=0.14)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--batch_s2", type=int, default=1)
    p.add_argument("--ce_chunk", type=int, default=12288)
    p.add_argument("--ctx_warmup", type=int, default=4096)
    p.add_argument("--orphan_prefix", type=int, default=4096)
    p.add_argument("--orphan_scale", type=float, default=0.42)
    p.add_argument("--window_antecedent_retag", type=int, default=0)
    p.add_argument("--work_match_block", type=int, default=64)
    p.add_argument("--n_shards", type=int, default=16)
    p.add_argument("--one_win_per_sess", type=int, default=1)
    p.add_argument("--golden_part_tile", type=int, default=0)
    p.add_argument("--argdense_k", type=int, default=3)
    p.add_argument("--argdense_mode", type=str, default="qmc_pow2", choices=["qmc_pow2", "argmax"])
    p.add_argument("--tier_a_frac", type=float, default=0.75)
    p.add_argument("--repo_alpha", type=float, default=0.50)
    p.add_argument("--res0_rel", type=float, default=0.16)
    p.add_argument("--dup_rel", type=float, default=0.22)

    # `/data/train/extra/` Zero-Hardcoding `--extra_specs auto` + Structural `Read/Edit/Write/Bash` Transduction + Epoch Gate
    p.add_argument("--extra_specs", type=str, default="auto")
    p.add_argument("--extra_only_resolved", type=int, default=1)
    p.add_argument("--extra_max_toks", type=int, default=1_200_000_000)
    p.add_argument("--extra_min_passes", type=float, default=0.0)
    p.add_argument("--extra_ramp_passes", type=float, default=0.02)
    p.add_argument("--extra_max_frac", type=float, default=0.38)
    p.add_argument("--extra_epoch_gate", type=int, default=0)
    p.add_argument("--extra_ep_lo", type=float, default=0.85)
    p.add_argument("--extra_ep_hi", type=float, default=1.65)
    p.add_argument("--extra_anneal_start", type=float, default=0.56)
    p.add_argument("--extra_cd_end_frac", type=float, default=0.00)
    p.add_argument("--extra_cd_zero_at", type=float, default=0.76)
    p.add_argument("--extra_uniform_nonsys", type=int, default=0)
    p.add_argument("--w_extra_nonsys", type=float, default=1.00)
    p.add_argument("--extra_role_gate", type=int, default=0)
    p.add_argument("--extra_mask_empty_args", type=int, default=1)

    # Optimizer & WSD Schedule (`Linear WSD` `0.78` + `AdamH RowEq` + Post-Extra Re-Origined `Power-EMA`/`SWA` + `1/tau*`)
    p.add_argument("--lr_mult", type=float, default=1.00)
    p.add_argument("--base_muon_lr", type=float, default=0.020)
    p.add_argument("--base_adam_lr", type=float, default=0.008)
    p.add_argument("--min_lr_mult", type=float, default=0.015)
    p.add_argument("--warmup_frac", type=float, default=0.02)
    p.add_argument("--wsd_decay", type=float, default=0.78)
    p.add_argument("--pema_start", type=float, default=0.86)
    p.add_argument("--pema_gamma", type=float, default=3.0)
    p.add_argument("--swa_start", type=float, default=0.91)
    p.add_argument("--clamp_fball_at_swa", type=int, default=1)
    p.add_argument("--swa_every", type=int, default=8)
    p.add_argument("--momentum", type=float, default=0.95)
    p.add_argument("--beta1", type=float, default=0.90)
    p.add_argument("--beta2", type=float, default=0.98)
    p.add_argument("--muon_beta2", type=float, default=0.95)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--emb_wd", type=float, default=0.01)
    p.add_argument("--norm_wd", type=float, default=0.0)
    p.add_argument("--head_row_eq", type=float, default=0.15)
    p.add_argument("--head_bias_lr_scale", type=float, default=0.25)
    p.add_argument("--head_bias_wd", type=float, default=0.02)
    p.add_argument("--canon_d_lr_scale", type=float, default=3.0)
    p.add_argument("--burst_clamp", type=int, default=1)
    p.add_argument("--burst_clamp_start", type=float, default=0.56)
    p.add_argument("--burst_clamp_end", type=float, default=0.78)
    p.add_argument("--burst_clamp_final", type=float, default=0.20)
    p.add_argument("--emb_wd_cooldown_anneal", type=int, default=1)
    p.add_argument("--lr_schedule", type=str, default="wsd", choices=["wsd", "air"])
    p.add_argument("--fball_final_scale", type=float, default=1.0)
    p.add_argument("--cal_head_temp", type=int, default=1)
    p.add_argument("--fit_hier_post_id_tau", type=int, default=1)
    p.add_argument("--no_compile_optim", action="store_true")

    # Loss weights & Auxiliary objectives (`sr-30` 10-category weights + `z_loss = 2e-4`)
    p.add_argument("--w_args", type=float, default=1.00)
    p.add_argument("--w_args_synth", type=float, default=1.24)
    p.add_argument("--w_args_copy", type=float, default=0.96)
    p.add_argument("--w_copy_src", type=float, default=0.42)
    p.add_argument("--w_tc_shell", type=float, default=0.36)
    p.add_argument("--w_reply", type=float, default=0.28)
    p.add_argument("--w_user", type=float, default=0.28)
    p.add_argument("--w_tool", type=float, default=0.11)
    p.add_argument("--w_think", type=float, default=0.20)
    p.add_argument("--w_sys", type=float, default=0.04)
    p.add_argument("--anneal_min", type=float, default=0.15)
    p.add_argument("--beta_conj", type=float, default=0.10)
    p.add_argument("--lambda_mtp", type=float, default=0.15)
    p.add_argument("--z_loss", type=float, default=2e-4)

    # Group B flags for `ddp_full`
    p.add_argument("--use_repohill", action="store_true")
    p.add_argument("--hill_n0", type=float, default=3.0)
    p.add_argument("--hill_gamma", type=float, default=0.50)
    p.add_argument("--hill_floor", type=float, default=0.45)
    p.add_argument("--use_logit_debias", action="store_true")
    p.add_argument("--use_bounded_rho", action="store_true")
    p.add_argument("--rho_floor", type=float, default=0.35)
    p.add_argument("--n_cal_docs", type=int, default=64)
    p.add_argument("--n_unseen_test_docs", type=int, default=104)
    p.add_argument("--n_seen_probe_docs", type=int, default=64)

    args, _ = p.parse_known_args()
    return args


def main():
    t_script_start = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # Phase 1: Pre-CUDA parallel CPU setup (zero fork-after-CUDA deadlock risk!)
    (
        tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
        toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
        repo_fb_list, meta_scanner, tmp_dir, ready_info,
    ) = run_pre_cuda_fused_setup(args, rank, t_start_epoch)

    meta_tuple = None
    meta_initial_done = False
    extra_builder = None
    plan_done_path = os.path.join(tmp_dir, "groupb_plan_done.json")
    if rank == 0:
        try:
            n_docs = len(offs)
            res_arr = np.full(n_docs, -1, dtype=np.int8)
            repos = list(repo_fb_list) if repo_fb_list is not None else ([""] * n_docs)
            insts = [""] * n_docs
            if meta_scanner is not None:
                # Give `meta_scanner` up to `6.0s` when `extra` is active so `res_arr` (`resolved == 1`) is ready for Tier 0!
                want_extra_init = bool(str(getattr(args, "extra_specs", "")).strip()) and float(getattr(args, "extra_max_frac", 0.0)) > 0.0
                m_res, m_dt, m_err = meta_scanner.try_join(max_wait_s=(6.0 if want_extra_init else 0.05), force_kill=False)
                if m_res is not None:
                    full_res, full_repos, full_insts, _full_raw_repos = m_res
                    res_arr = full_res[doc_indices]
                    for i, d_i in enumerate(doc_indices):
                        rk_m = full_repos[int(d_i)]
                        if rk_m:
                            repos[i] = rk_m
                        insts[i] = full_insts[int(d_i)]
                    meta_initial_done = True
                    meta_scanner.close()
                elif m_err == "running":
                    print(f"[setup] non-blocking start with exact regex repo keys (meta_scanner running async at {m_dt:.1f}s)", flush=True)
                else:
                    print(f"[setup] metadata fallback to regex repo keys ({m_err}, {m_dt:.1f}s)", flush=True)
                    meta_initial_done = True
                    meta_scanner.close()
            else:
                meta_initial_done = True
            meta_tuple = (res_arr, repos, insts)

            sub_toks = int(args.arm8_sub_toks) if args.run_mode == "8arm" else 0
            eff_hm = int(ready_info.get("eff_holdout_mod", args.holdout_mod))
            eff_n_cal = min(int(args.n_cal_docs), 28) if args.run_mode == "8arm" else int(args.n_cal_docs)
            eff_n_uns = min(int(args.n_unseen_test_docs), 52) if args.run_mode == "8arm" else int(args.n_unseen_test_docs)
            eff_n_seen = min(int(args.n_seen_probe_docs), 24) if args.run_mode == "8arm" else int(args.n_seen_probe_docs)
            # On final blind split (`--mode final`), use a tiny ~3% repo calibration slice (`holdout_mod=32`, `n_cal=32`)
            # when post-training calibration (`cal_head_temp` / `use_logit_debias`) is enabled, or 0% if disabled
            eff_extra_hm = eff_hm
            if args.mode == "final" and args.run_mode == "ddp_full":
                if (
                    args.use_logit_debias
                    or bool(args.cal_head_temp)
                    or bool(getattr(args, "fit_hier_post_id_tau", 1))
                    or bool(getattr(args, "ensemble_k2", 0))
                ):
                    eff_extra_hm = max(int(eff_hm), 32)
                    n_cal_final = min(max(int(args.n_cal_docs), 48), 56) if bool(getattr(args, "ensemble_k2", 0)) else min(int(args.n_cal_docs), 32)
                    cal_docs, unseen_test_docs, seen_probe_docs, active_train_docs, holdout_set, split_stats = (
                        build_groupb_holdout_and_subset(
                            offs, cats_mmap, res_arr, repos, prompt_hashes,
                            seed=args.seed,
                            seq_len=args.seq_len,
                            holdout_mod=eff_extra_hm,
                            n_cal=n_cal_final,
                            n_unseen_test=0,
                            n_seen_probe=0,
                            arm8_sub_toks=0,
                        )
                    )
                else:
                    eff_extra_hm = 0
                    cal_docs, unseen_test_docs, seen_probe_docs = [], [], []
                    active_train_docs = list(range(n_docs))
                    holdout_set = set()
                    split_stats = {
                        "n_holdout_repos": 0,
                        "n_excl_docs": 0,
                        "n_cal_docs": 0,
                        "n_unseen_test_docs": 0,
                        "n_seen_probe_docs": 0,
                        "n_active_train_docs": n_docs,
                        "active_train_toks_M": round(float(np.sum(offs[:, 1] - offs[:, 0])) / 1e6, 2),
                    }
            else:
                cal_docs, unseen_test_docs, seen_probe_docs, active_train_docs, holdout_set, split_stats = (
                    build_groupb_holdout_and_subset(
                        offs, cats_mmap, res_arr, repos, prompt_hashes,
                        seed=args.seed,
                        seq_len=args.seq_len,
                        holdout_mod=eff_hm,
                        n_cal=eff_n_cal,
                        n_unseen_test=eff_n_uns,
                        n_seen_probe=eff_n_seen,
                        arm8_sub_toks=sub_toks,
                    )
                )
            n_eff, tf_arr = compute_streaming_repo_entropy(
                toks, offs, active_train_docs, repos, ctok.vocab_size
            )
            eff_owps = bool(args.one_win_per_sess) and not bool(args.golden_part_tile)
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta_tuple, prompt_hashes, holdout_set, args.seq_len,
                eff_owps, args.tier_a_frac, args.repo_alpha, args.res0_rel, args.dup_rel,
            )

            # Spawn pre-CUDA forked `AsyncExtraBuilder` on rank 0 BEFORE Phase 2 CUDA init (`0.0s` GPU wait!)
            train_dir_actual = str(ready_info.get("train_dir", os.path.join(args.data, "train") if os.path.isdir(os.path.join(args.data, "train")) else args.data))
            extra_dir_actual = os.path.join(train_dir_actual, "extra")
            extra_specs_str = str(getattr(args, "extra_specs", "")).strip()
            if extra_specs_str and float(getattr(args, "extra_max_frac", 0.0)) > 0.0 and os.path.isdir(extra_dir_actual):
                holdout_repos_canon = {_canon_repo_key(repos[i]) for i in holdout_set if i < len(repos) and repos[i]}
                has_res1 = bool(np.any(res_arr == 1))
                active_py_repos_canon = {
                    _canon_repo_key(repos[i])
                    for i in active_train_docs
                    if i < len(repos) and repos[i] and ((not has_res1) or int(res_arr[i]) == 1)
                }
                extra_tagger = (
                    ToolArgsTokenTagger(ctok, mask_empty_args=True)
                    if bool(getattr(args, "extra_mask_empty_args", 1))
                    else tagger
                )
                extra_out_dir = os.path.join(tmp_dir, "extra_shards")
                extra_builder = AsyncExtraBuilder(
                    extra_dir=extra_dir_actual,
                    specs_str=extra_specs_str,
                    ctok=ctok,
                    tagger=extra_tagger,
                    holdout_repos_canon=holdout_repos_canon,
                    active_py_repos_canon=active_py_repos_canon,
                    seed=int(args.seed),
                    eff_holdout_mod=int(eff_extra_hm),
                    out_dir=extra_out_dir,
                    only_resolved=bool(args.extra_only_resolved),
                    max_total_toks=int(args.extra_max_toks),
                )
                print(
                    f"[extra] spawned {len(extra_builder.procs)} pre-CUDA workers in {extra_builder.discover_s:.2f}s "
                    f"for specs='{extra_builder.resolved_specs}' "
                    f"(max_toks={int(args.extra_max_toks) / 1e6:.0f}M, holdout_repos={len(holdout_repos_canon)})",
                    flush=True,
                )

            arg_blk_cs_path = os.path.join(tmp_dir, "arg_blk_cs.npy")
            if int(getattr(args, "argdense_k", 1)) > 1:
                arg_blk_cs_r0 = build_arg_block_cumsum(cats_mmap, blk=ARG_DENSE_BLK)
                tmp_ab = arg_blk_cs_path + f".tmp.{os.getpid()}.npy"
                np.save(tmp_ab, arg_blk_cs_r0)
                os.replace(tmp_ab, arg_blk_cs_path)
                del arg_blk_cs_r0

            plan_path = os.path.join(tmp_dir, "groupb_plan.npz")
            np.savez(
                plan_path,
                cal_docs=np.asarray(cal_docs, dtype=np.int64),
                unseen_test_docs=np.asarray(unseen_test_docs, dtype=np.int64),
                seen_probe_docs=np.asarray(seen_probe_docs, dtype=np.int64),
                active_train_docs=np.asarray(active_train_docs, dtype=np.int64),
                n_eff=n_eff,
                tf_arr=tf_arr,
                p_inc=p_inc,
                repo_ids=repo_ids,
            )
            cal_doc_repos = [
                _canon_repo_key(repos[int(d_i)]) if int(d_i) < len(repos) and repos[int(d_i)] else ""
                for d_i in cal_docs
            ]
            tmp_pd = plan_done_path + f".tmp.{os.getpid()}"
            with open(tmp_pd, "w", encoding="utf-8") as f_pd:
                json.dump(
                    {
                        "status": "ok",
                        "split_stats": split_stats,
                        "sel_stats": sel_stats,
                        "cal_doc_repos": cal_doc_repos,
                        "meta_done": meta_initial_done,
                        "extra_active": bool(extra_builder is not None and len(extra_builder.procs) > 0),
                        "ts": time.time(),
                    },
                    f_pd,
                )
            os.replace(tmp_pd, plan_done_path)
            print(f"[setup] ready={ready_info} split={split_stats} sel={sel_stats}", flush=True)
        except BaseException as exc:
            traceback.print_exc()
            if meta_scanner is not None:
                meta_scanner.close()
            if extra_builder is not None:
                extra_builder.close()
            try:
                tmp_pd = plan_done_path + f".tmp.{os.getpid()}"
                with open(tmp_pd, "w", encoding="utf-8") as f_pd:
                    json.dump({"status": "failed", "error": repr(exc), "ts": time.time()}, f_pd)
                os.replace(tmp_pd, plan_done_path)
            except Exception:
                pass
            raise
    else:
        # Ranks 1..7 poll `groupb_plan_done.json` BEFORE `dist.init_process_group` so a rank-0 setup crash fails fast!
        t_pw0 = time.perf_counter()
        plan_check = None
        while time.perf_counter() - t_pw0 < 180.0:
            if os.path.isfile(plan_done_path):
                try:
                    with open(plan_done_path, "r", encoding="utf-8") as f_pd:
                        cand_pd = json.load(f_pd)
                    if float(cand_pd.get("ts", 0.0)) >= t_start_epoch - 5.0:
                        plan_check = cand_pd
                        break
                except Exception:
                    pass
            time.sleep(0.04)
        if plan_check is None:
            raise RuntimeError("Timed out waiting for rank-0 Group B plan (groupb_plan_done.json)")
        if plan_check.get("status") == "failed":
            raise RuntimeError(f"Rank-0 Group B plan failed: {plan_check.get('error')}")

    # Phase 2: Initialize CUDA & Distributed (`180s` fail-fast timeout per `KNOWN_FAILURES #2`)
    use_cuda = torch.cuda.is_available() and os.environ.get("NANOTB_FORCE_CPU", "0") != "1"
    if use_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if world > 1 and not dist.is_initialized():
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(
            backend=backend,
            timeout=datetime.timedelta(seconds=180 if backend == "nccl" else 300),
        )
    if world > 1 and dist.is_initialized():
        dist.barrier()

    # Load rank-0 Group B plan on all ranks
    plan_npz = np.load(os.path.join(tmp_dir, "groupb_plan.npz"))
    cal_docs = plan_npz["cal_docs"].tolist()
    unseen_test_docs = plan_npz["unseen_test_docs"].tolist()
    seen_probe_docs = plan_npz["seen_probe_docs"].tolist()
    active_train_docs = plan_npz["active_train_docs"].tolist()
    n_eff = plan_npz["n_eff"]
    tf_arr = plan_npz["tf_arr"]
    p_inc = plan_npz["p_inc"]
    repo_ids = plan_npz["repo_ids"]
    with open(plan_done_path, "r", encoding="utf-8") as f_pd:
        plan_meta = json.load(f_pd)
    split_stats = plan_meta["split_stats"]
    cal_doc_repos = list(plan_meta.get("cal_doc_repos", []))
    arg_blk_cs_p = os.path.join(tmp_dir, "arg_blk_cs.npy")
    arg_blk_cs = np.load(arg_blk_cs_p, mmap_mode="r") if os.path.isfile(arg_blk_cs_p) else None

    act_set = set(active_train_docs)
    holdout_set = {i for i in range(len(offs)) if i not in act_set}
    shard_of, _, eff_shards = assign_shards_from_prompt_hashes(prompt_hashes, args.n_shards, args.seed)
    resampler = GoldenEpochResampler(p_inc, repo_ids, holdout_set, args.seed)

    _, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

    if use_cuda:
        CK.verify_dense_bf16_ce(ctok.vocab_size, int(args.hidden), device)
    if (use_cuda or os.environ.get("NANOTB_TEST_COMPILE_OPTIM") == "1") and not args.no_compile_optim:
        OZ.compile_optim_helpers()

    sync_state = {
        "meta_done": bool(plan_meta.get("meta_done", True)),
        "extra_done": not bool(plan_meta.get("extra_active", False)),
        "injected_err_once": False,
    }
    hotswap_npz_path = os.path.join(tmp_dir, "groupb_meta_hotswap.npz")

    def _try_meta_hotswap(epoch_cache_opt=None):
        """N3-immune (`00:45` & `01:20 UTC`) rank-0 try/except + guaranteed `broadcast_object_list` sync."""
        if sync_state["meta_done"] and sync_state["extra_done"]:
            return []
        msg = ("noop", False, False, [])
        if rank == 0:
            try:
                if (
                    os.environ.get("SR31_TEST_INJECT_RANK0_HOTSWAP_ERR", "0") == "1"
                    and not sync_state["injected_err_once"]
                ):
                    sync_state["injected_err_once"] = True
                    raise RuntimeError("Injected rank-0 hot-swap test error (01:20 UTC N3 guard verification)")

                meta_swapped = False
                meta_finished = bool(sync_state["meta_done"])
                if (not meta_finished) and (meta_scanner is not None):
                    m_res, m_dt, m_err = meta_scanner.try_join(max_wait_s=0.0, force_kill=False)
                    if m_res is not None:
                        full_res, full_repos, full_insts, _full_raw_repos = m_res
                        n_d = len(offs)
                        hs_res = full_res[doc_indices]
                        hs_repos = list(repo_fb_list) if repo_fb_list is not None else ([""] * n_d)
                        hs_insts = [""] * n_d
                        for i, d_i in enumerate(doc_indices):
                            rk_m = full_repos[int(d_i)]
                            if rk_m:
                                hs_repos[i] = rk_m
                            hs_insts[i] = full_insts[int(d_i)]
                        eff_owps_hs = bool(args.one_win_per_sess) and not bool(args.golden_part_tile)
                        hs_p_inc, hs_repo_ids, hs_sel_stats = compute_selection_plan(
                            offs, (hs_res, hs_repos, hs_insts), prompt_hashes, holdout_set, args.seq_len,
                            eff_owps_hs, args.tier_a_frac, args.repo_alpha, args.res0_rel, args.dup_rel,
                        )
                        tmp_hs = hotswap_npz_path + ".tmp.npz"
                        np.savez(tmp_hs, p_inc=hs_p_inc, repo_ids=hs_repo_ids)
                        os.replace(tmp_hs, hotswap_npz_path)
                        meta_scanner.close()
                        meta_swapped = True
                        meta_finished = True
                        print(f"[setup] hot-swapped async metadata at {m_dt:.1f}s: sel={hs_sel_stats}", flush=True)
                    elif m_err is not None and m_err != "running":
                        meta_scanner.close()
                        meta_finished = True
                        print(f"[setup] async metadata ended ({m_err}, {m_dt:.1f}s); keeping exact regex repo plan", flush=True)
                else:
                    meta_finished = True

                new_extra = []
                extra_finished = bool(sync_state["extra_done"])
                if (not extra_finished) and (extra_builder is not None):
                    new_extra = extra_builder.poll_new_shards()
                    if extra_builder.is_done():
                        tail_extra = extra_builder.poll_new_shards()
                        if tail_extra:
                            new_extra.extend(tail_extra)
                        extra_builder.close()
                        extra_finished = True
                        print(
                            f"[extra] all background workers finished: ready_toks={extra_builder.total_ready_toks / 1e6:.1f}M "
                            f"docs={extra_builder.total_ready_docs}",
                            flush=True,
                        )
                else:
                    extra_finished = True

                msg = ("ok", bool(meta_swapped), bool(meta_finished), bool(extra_finished), new_extra)
            except BaseException as exc:
                traceback.print_exc()
                if meta_scanner is not None:
                    meta_scanner.close()
                if extra_builder is not None:
                    extra_builder.close()
                # Mandatory fallback (`01:20 UTC`): ALWAYS reach `broadcast_object_list` with `("failed", ...)`!
                msg = ("failed", repr(exc))

        if world > 1 and dist.is_initialized():
            box = [msg]
            dist.broadcast_object_list(box, src=0)
            msg = box[0]

        if not isinstance(msg, tuple) or len(msg) == 0:
            sync_state["meta_done"] = True
            sync_state["extra_done"] = True
            return []
        if msg[0] == "failed":
            if rank == 0:
                print(f"[setup] hot-swap fallback activated after error: {msg[1]}", flush=True)
            sync_state["meta_done"] = True
            sync_state["extra_done"] = True
            return []
        if msg[0] == "ok":
            _, meta_swapped, meta_finished, extra_finished, new_extra = msg
            if meta_swapped:
                try:
                    hs_npz = np.load(hotswap_npz_path)
                    resampler.__init__(hs_npz["p_inc"], hs_npz["repo_ids"], holdout_set, args.seed)
                    if epoch_cache_opt is not None:
                        epoch_cache_opt.clear()
                except BaseException:
                    traceback.print_exc()
            sync_state["meta_done"] = bool(meta_finished)
            sync_state["extra_done"] = bool(extra_finished)
            return list(new_extra) if new_extra else []
        return []

    if args.run_mode == "8arm":
        _try_meta_hotswap(None)

    conj_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)

    ev = FastArgsBPBEvaluator(
        ctok, tagger, src_toks, src_offs, src_dec, doc_indices, seq_len=int(args.seq_len)
    )

    try:
        if args.run_mode == "8arm":
            _run_8arm_mode(
                args=args,
                rank=rank,
                world=world,
                device=device,
                tok_src_path=tok_src_path,
                ctok=ctok,
                conj_lut_gpu=conj_lut_gpu,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                sess_hashes=sess_hashes,
                shard_of=shard_of,
                eff_shards=eff_shards,
                resampler=resampler,
                ev=ev,
                cal_docs=cal_docs,
                cal_doc_repos=cal_doc_repos,
                unseen_test_docs=unseen_test_docs,
                seen_probe_docs=seen_probe_docs,
                active_train_docs=active_train_docs,
                split_stats=split_stats,
                n_eff=n_eff,
                tf_arr=tf_arr,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                ready_info=ready_info,
                t_script_start=t_script_start,
                arg_blk_cs=arg_blk_cs,
            )
        else:
            _run_ddp_full_mode(
                args=args,
                rank=rank,
                world=world,
                device=device,
                tok_src_path=tok_src_path,
                ctok=ctok,
                conj_lut_gpu=conj_lut_gpu,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                prompt_hashes=prompt_hashes,
                sess_hashes=sess_hashes,
                shard_of=shard_of,
                eff_shards=eff_shards,
                resampler=resampler,
                ev=ev,
                cal_docs=cal_docs,
                cal_doc_repos=cal_doc_repos,
                unseen_test_docs=unseen_test_docs,
                seen_probe_docs=seen_probe_docs,
                active_train_docs=active_train_docs,
                split_stats=split_stats,
                n_eff=n_eff,
                tf_arr=tf_arr,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                ready_info=ready_info,
                t_script_start=t_script_start,
                hot_swap_meta_fn=_try_meta_hotswap,
                arg_blk_cs=arg_blk_cs,
            )
    finally:
        if meta_scanner is not None:
            meta_scanner.close()
        if extra_builder is not None:
            extra_builder.close()
        if world > 1 and dist.is_initialized():
            if sys.exc_info()[0] is None:
                try:
                    dist.barrier()
                except Exception:
                    pass
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raw_src_cleanup = str(ready_info.get("raw_src_tmp_dir", "")) if isinstance(ready_info, dict) else ""
        if rank == 0 and raw_src_cleanup and os.path.isdir(raw_src_cleanup):
            shutil.rmtree(raw_src_cleanup, ignore_errors=True)


if __name__ == "__main__":
    main()
