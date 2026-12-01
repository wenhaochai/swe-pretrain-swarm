"""Fused Pre-CUDA Rank-0 Corpus Setup, 10-Category Pretagger, `b15m` 8-Arm Auxiliary Table Builder,
`GoldenEpochResampler` (`force_primary`), and Ring-Buffer `StageLoader` (`sr-23/exp04`).
"""
import collections
from concurrent.futures import ThreadPoolExecutor
import hashlib
import heapq
import json
import multiprocessing as mp
import os
import pickle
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

import b15m_arms as BA
import model as M

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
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
import json, re, sys, time, zlib
path, out_path, timeout_s = sys.argv[1], sys.argv[2], float(sys.argv[3])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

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
        pos, clen = 0, len(chunk)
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
    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 110.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self.result = None
        self.elapsed_s = 0.0
        self.error = None
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(self.split_dir, fn)
            if os.path.isfile(p):
                path = p
                break
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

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
        pb = self.pb
        raw_b = b"".join(map(pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    scan = s[user_start : user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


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
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl] or list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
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
                span = s[p0 : p1 + 12]
                tc_spans.append(span)
                tc_bytes += len(span)
                pos_tc = p1 + 12
            if tc_bytes >= tc_budget:
                break

    specials = list(CANONICAL_SPECIALS)
    special_set = set(specials)
    sample_join = "\n".join(texts[: min(48, len(texts))])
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
            chunks.append(sc[j : j + 4096])
    chunks.extend(tc_spans)

    n_bpe = max(256, int(target_vocab) - len(specials))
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
    )
    for s in texts[: min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier on CopyTikTok slices (`0..8`; `9` added at window assembly)."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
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
        pb, pb_lens, eh = self.pb, self.pb_lens, self.eh_id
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
                    b_raw = b"".join(pb[t] for t in body_ids.tolist())
                    lens = pb_lens[body_ids]
                    last_b = np.cumsum(lens, dtype=np.int64) - 1
                    valid_tok = lens > 0
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    body_cat = loc_cat[: len(body_ids)]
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
                full_cat[c_start : q + 1] = loc_cat
            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start : q + 1] = 2
            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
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
    for p in np.flatnonzero(head == tagger.sh_id):
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def _hash_prompt_and_sess(ids_u16: np.ndarray, tagger) -> tuple:
    head = np.asarray(ids_u16[: min(len(ids_u16), 4096)])
    end_u = _find_first_asst_pos(head, tagger)
    if end_u < 0 and len(ids_u16) > 4096:
        head = np.asarray(ids_u16[: min(len(ids_u16), 32768)])
        end_u = _find_first_asst_pos(head, tagger)
    if end_u <= 0:
        eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
        if eot_id is not None:
            eots = np.flatnonzero(head == eot_id)
            end_u = int(eots[1]) + 1 if len(eots) >= 2 else (int(eots[0]) + 1 if len(eots) == 1 else min(len(head), 512))
        else:
            end_u = min(len(head), 512)
    ph = int.from_bytes(hashlib.blake2b(head[:end_u].tobytes(), digest_size=8).digest(), "little")
    sess_span = head[end_u : min(len(head), end_u + 1024)] if end_u < len(head) else head[: min(len(head), 1024)]
    sh = int.from_bytes(hashlib.blake2b(sess_span.tobytes(), digest_size=8, person=b"s_rot").digest(), "little")
    return ph, sh


_FORK_CTX = {}


def _fork_worker_shard(task):
    w_idx, doc_sub, tmp_dir = task
    src_toks = _FORK_CTX["src_toks"]
    src_offs = _FORK_CTX["src_offs"]
    src_dec = _FORK_CTX["src_dec"]
    ctok = _FORK_CTX["ctok"]
    tagger = _FORK_CTX["tagger"]
    bos_id, eos_id = ctok.bos_id, ctok.eos_id

    tok_path = os.path.join(tmp_dir, f"w_tok_{w_idx}.u16")
    cat_path = os.path.join(tmp_dir, f"w_cat_{w_idx}.u8")
    lens, phs, shs = [], [], []
    with open(tok_path, "wb") as ft, open(cat_path, "wb") as fc:
        for i0 in range(0, len(doc_sub), 32):
            batch_idx = doc_sub[i0 : i0 + 32]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=1)
            t_parts, c_parts = [], []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos : pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                ids_no_eos = np.asarray(arr[: n_i - int(he)], dtype=np.int64)
                c_arr = tagger.tag_session_slice(ids_no_eos, 0, n_i)
                ph, sh = _hash_prompt_and_sess(arr, tagger)
                t_parts.append(arr)
                c_parts.append(c_arr)
                lens.append(n_i)
                phs.append(ph)
                shs.append(sh)
            if t_parts:
                ft.write(np.concatenate(t_parts).tobytes())
                fc.write(np.concatenate(c_parts).tobytes())
    return w_idx, lens, phs, shs


def _merge_worker_shard(args_t):
    w_idx, tmp_dir, merged_tok_path, merged_cat_path, tok_off = args_t
    tok_sh = os.path.join(tmp_dir, f"w_tok_{w_idx}.u16")
    cat_sh = os.path.join(tmp_dir, f"w_cat_{w_idx}.u8")
    if os.path.isfile(tok_sh):
        fd_t = os.open(merged_tok_path, os.O_WRONLY)
        try:
            with open(tok_sh, "rb") as fi:
                cur = tok_off * 2
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_t, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_t)
        try:
            os.unlink(tok_sh)
        except OSError:
            pass
    if os.path.isfile(cat_sh):
        fd_c = os.open(merged_cat_path, os.O_WRONLY)
        try:
            with open(cat_sh, "rb") as fi:
                cur = tok_off
                while True:
                    b = fi.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_c)
        try:
            os.unlink(cat_sh)
        except OSError:
            pass


def build_shards_from_hashes(prompt_hashes: np.ndarray, n_shards: int, seed: int):
    n = len(prompt_hashes)
    if n == 0:
        return np.zeros(0, dtype=np.int32), 0, 1
    by_prompt = collections.defaultdict(list)
    for s, ph in enumerate(prompt_hashes.tolist()):
        by_prompt[int(ph)].append(s)
    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return np.zeros(n, dtype=np.int32), len(by_prompt), 1
    rng = np.random.default_rng((seed, 314159))
    shard_of = np.zeros(n, dtype=np.int32)
    for ph in sorted(by_prompt.keys()):
        grp = list(by_prompt[ph])
        k = len(grp)
        if k > 1:
            rng.shuffle(grp)
        u = float(rng.random())
        for m, s_idx in enumerate(grp):
            shard_of[s_idx] = int(eff_shards * ((u + m / k) % 1.0)) % eff_shards
    return shard_of, len(by_prompt), eff_shards


def fork_fused_retok_and_pretag_rank0(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    tagger: ToolArgsTokenTagger,
    args,
    explicit_doc_indices: np.ndarray = None,
):
    """Pre-CUDA rank-0 `os.fork` across up to 64 CPU workers: fused decode + BPE + 9-cat pretag + prompt/sess hash."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    n_workers = max(2, min(int(getattr(args, "setup_workers", 64)), n_cpu))

    if explicit_doc_indices is not None:
        doc_indices = np.asarray(explicit_doc_indices, dtype=np.int64)
    elif 0 < args.max_steps <= 16 and args.seq_len < 8192:
        n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
        doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64)
    else:
        cal_n = min(n_total, 24)
        cal_idx = np.linspace(0, n_total - 1, cal_n, dtype=np.int64)
        cal_texts = [src_dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in cal_idx]
        cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
        tc0 = time.perf_counter()
        ctok.encode_batch(cal_texts, num_threads=min(16, n_workers))
        tc = max(1e-3, time.perf_counter() - tc0)
        cal_mb_s = (cal_bytes / 1e6) / tc
        est_total_mb = (cal_bytes / max(1, cal_n)) * n_total / 1e6
        est_wall_s = est_total_mb / max(1.0, cal_mb_s * (n_workers / min(16, n_workers)) * 0.75)
        if est_wall_s <= args.retok_max_s:
            n_use = n_total
        else:
            frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
            n_use = min(n_total, max(1, int(round(n_total * frac))))
        doc_indices = np.linspace(0, n_total - 1, n_use, dtype=np.int64) if n_use < n_total else np.arange(n_total, dtype=np.int64)

    sub_src_toks = int(np.sum(src_offs[doc_indices, 1] - src_offs[doc_indices, 0])) if len(doc_indices) else 0
    est_u16_bytes = max(1 << 20, int(sub_src_toks * 3.5))
    tmp_dir = pick_retok_dir(est_u16_bytes, args.out)

    eff_w = max(1, min(n_workers, len(doc_indices)))
    bounds = np.linspace(0, len(doc_indices), eff_w + 1, dtype=np.int64)
    tasks = [(w, doc_indices[bounds[w] : bounds[w + 1]], tmp_dir) for w in range(eff_w)]

    _FORK_CTX.clear()
    _FORK_CTX.update({
        "src_toks": src_toks,
        "src_offs": src_offs,
        "src_dec": src_dec,
        "ctok": ctok,
        "tagger": tagger,
    })
    try:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=eff_w) as pool:
            res = pool.map(_fork_worker_shard, tasks)
    finally:
        _FORK_CTX.clear()

    res.sort(key=lambda x: x[0])
    shard_toks = [int(sum(r[1])) for r in res]
    total_toks = sum(shard_toks)
    merged_tok_path = os.path.join(tmp_dir, "merged.u16")
    merged_cat_path = os.path.join(tmp_dir, "merged_cats.u8")
    with open(merged_tok_path, "wb") as ft:
        ft.truncate(total_toks * 2)
    with open(merged_cat_path, "wb") as fc:
        fc.truncate(total_toks)

    merge_tasks = []
    cur_off = 0
    for w_idx, st_len in enumerate(shard_toks):
        merge_tasks.append((w_idx, tmp_dir, merged_tok_path, merged_cat_path, cur_off))
        cur_off += st_len
    with ThreadPoolExecutor(max_workers=min(16, eff_w)) as ex:
        list(ex.map(_merge_worker_shard, merge_tasks))

    flat_lens = np.concatenate([np.asarray(r[1], dtype=np.int64) for r in res if r[1]])
    prompt_hashes = np.concatenate([np.asarray(r[2], dtype=np.uint64) for r in res if r[2]])
    sess_hashes = np.concatenate([np.asarray(r[3], dtype=np.uint64) for r in res if r[3]])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)
    toks = np.memmap(merged_tok_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    cats = np.memmap(merged_cat_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    elapsed = round(time.perf_counter() - t0, 2)
    stats = {
        "n_docs": int(len(offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(total_toks),
        "retok_s": elapsed,
        "workers": int(eff_w),
        "tmp_dir": tmp_dir,
    }
    return toks, cats, offs, doc_indices, prompt_hashes, sess_hashes, tmp_dir, stats


def pick_disjoint_3way_holdouts(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_wolpert: int, k_val: int, k_swa: int, seed: int, seq_len: int):
    n = len(offs)
    k_tot = int(k_wolpert) + int(k_val) + int(k_swa)
    if k_tot <= 0 or n < max(24, k_tot * 3):
        return [], [], []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))
    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
    else:
        singletons = []
    if len(singletons) < k_tot:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        seen_s = set(singletons)
        singletons.extend([i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in seen_s])
    if len(singletons) < k_tot:
        seen_s = set(singletons)
        singletons.extend([i for i in range(n) if lens[i] >= min_l and i not in seen_s])
    if not singletons:
        return [], [], []
    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    chosen = [int(x) for x in singletons[:k_tot]]
    chosen_by_len = sorted(chosen, key=lambda d: int(lens[d]), reverse=True)
    swa_docs, val_docs, wolpert_docs = [], [], []
    for idx_c, d in enumerate(chosen_by_len):
        if len(swa_docs) < k_swa and (idx_c % max(2, k_tot // max(1, k_swa)) == 0):
            swa_docs.append(d)
        elif len(val_docs) < k_val and (idx_c % max(2, k_tot // max(1, k_val)) == 1):
            val_docs.append(d)
        elif len(wolpert_docs) < k_wolpert:
            wolpert_docs.append(d)
        elif len(val_docs) < k_val:
            val_docs.append(d)
        elif len(swa_docs) < k_swa:
            swa_docs.append(d)
    return sorted(wolpert_docs), sorted(val_docs), sorted(swa_docs)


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
):
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.maximum(np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64), 1.0)
    is_hold = np.array([i in holdout_set for i in range(N)], dtype=bool)
    eff_L_train = np.where(is_hold, 0.0, eff_L)

    if meta is not None:
        res_arr, repos, insts = meta
        non_empty_r = [r for i, r in enumerate(repos) if r and not is_hold[i]]
        use_repo = (len(non_empty_r) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_r)) >= 4)
        valid_r = (res_arr >= 0) & (~is_hold)
        p_res1 = float(np.mean(res_arr[valid_r] == 1)) if np.any(valid_r) else 0.5
        use_res = (int(valid_r.sum()) >= int(0.5 * max(1, N - len(holdout_set)))) and (0.05 < p_res1 < 0.95)
        non_empty_i = [x for i, x in enumerate(insts) if x and not is_hold[i]]
        use_inst = (len(non_empty_i) >= int(0.5 * max(1, N - len(holdout_set)))) and (len(set(non_empty_i)) < len(non_empty_i))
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
            rid = repo_map.setdefault(rk, len(repo_map))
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
        if "__unknown__" in repo_map:
            repo_w[repo_map["__unknown__"]] = 1.0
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
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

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

    repo_num = np.bincount(repo_ids, weights=eff_L_train * q_raw, minlength=n_repos)
    mean_q = repo_num / np.maximum(repo_toks, 1.0)
    score = np.where(is_hold, 0.0, repo_w[repo_ids] * (q_raw / np.maximum(mean_q[repo_ids], 1e-6)))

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
            p_inc = np.where(is_hold, 0.0, np.minimum(1.0, 0.5 * (lo + hi) * score)).astype(np.float32)

    exp_kept_toks = float(np.sum(p_inc.astype(np.float64) * eff_L_train))
    stats = {
        "n_tot": int(N),
        "n_holdout": int(is_hold.sum()),
        "tot_eff_M": round(tot_eff / 1e6, 2),
        "exp_kept_M": round(exp_kept_toks / 1e6, 2),
        "exp_kept_toks": exp_kept_toks,
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    n_probe = min(len(offs), 64)
    counts = np.zeros(9, dtype=np.int64)
    for i in range(n_probe):
        slo, shi = int(offs[i, 0]), int(offs[i, 1])
        if shi - slo > 2:
            counts += np.bincount(cats_mmap[slo:shi], minlength=9)[:9]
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


def run_pre_cuda_corpus_setup(args, local_rank_env: int, global_rank_env: int):
    """Runs fused CPU setup on rank 0 BEFORE CUDA init; non-0 ranks poll `_setup_ready.json` cleanly."""
    train_dir = os.path.join(args.data, "train")
    tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
    ready_file = os.path.join(args.out, "_setup_ready.json")
    err_file = os.path.join(args.out, "_setup_error.txt")

    if global_rank_env == 0:
        os.makedirs(args.out, exist_ok=True)
        for fp in (ready_file, err_file):
            if os.path.exists(fp):
                try:
                    os.unlink(fp)
                except OSError:
                    pass
        try:
            src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
            src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
            src_dec = SourceDecoder(tok_src_path)
            meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
            smoke_mode = (0 < args.max_steps <= 16 and args.seq_len < 8192) or bool(getattr(args, "preflight_all_arms", 0))

            explicit_doc_indices = None
            b15m_split_info = None
            exclude_src_set = set()

            if bool(args.b15m_screen):
                raw_meta, meta_s, meta_err = meta_scanner.join()
                explicit_doc_indices, b15m_split_info = BA.select_b15m_corpus_split(
                    src_offs,
                    raw_meta,
                    seed=args.seed,
                    seq_len=args.seq_len,
                    target_eff_toks=args.b15m_subset_eff_toks,
                    tier_a_frac=args.tier_a_frac,
                    n_unseen_val=args.b15m_unseen_docs,
                    n_sel=args.b15m_sel_docs,
                    n_seen_eval=args.b15m_seen_docs,
                    smoke_mode=smoke_mode,
                )
                exclude_src_set = set(b15m_split_info.get("unseen_holdout_src_set", set()))
            else:
                raw_meta, meta_s, meta_err = None, 0.0, None
                if len(src_offs) >= 128:
                    rng_h = np.random.default_rng((args.seed, 9911))
                    cand_pool = rng_h.choice(len(src_offs), size=min(384, len(src_offs) // 6), replace=False)
                    exclude_src_set = set(int(x) for x in cand_pool)

            t_tok0 = time.perf_counter()
            ctok = fit_copy_tokenizer(
                src_toks,
                src_offs,
                src_dec,
                target_vocab=args.target_vocab,
                fit_docs=64 if smoke_mode else args.tok_fit_docs,
                seed=args.seed,
                exclude_src_set=exclude_src_set,
                slice_toks=1024 if smoke_mode else args.tok_fit_slice_toks,
                max_mb=4.0 if smoke_mode else args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = round(time.perf_counter() - t_tok0, 2)

            tagger = ToolArgsTokenTagger(ctok)
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes, tmp_dir, retok_stats = (
                fork_fused_retok_and_pretag_rank0(
                    src_toks, src_offs, src_dec, ctok, tagger, args, explicit_doc_indices=explicit_doc_indices
                )
            )
            if not bool(args.b15m_screen):
                raw_meta, meta_s, meta_err = meta_scanner.join()

            if raw_meta is not None and len(doc_indices) != len(src_offs):
                res_f, rep_f, ins_f = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_f[idx_np], [rep_f[int(i)] for i in idx_np], [ins_f[int(i)] for i in idx_np])
            else:
                meta = raw_meta

            shard_of, n_prompts, eff_shards = build_shards_from_hashes(prompt_hashes, args.stratify_shards, args.seed + 1000)

            if bool(args.b15m_screen) and b15m_split_info is not None:
                unseen_val_docs = b15m_split_info["unseen_val_docs"]
                sel_docs = b15m_split_info["sel_docs"]
                holdout_docs = b15m_split_info["holdout_docs"]
            else:
                _, unseen_val_docs, sel_docs = pick_disjoint_3way_holdouts(
                    offs, meta, prompt_hashes, 0, min(64, max(0, len(offs) // 8)), min(32, max(0, len(offs) // 12)), args.seed, args.seq_len
                )
                holdout_docs = sorted(set(unseen_val_docs) | set(sel_docs))
            holdout_set = set(holdout_docs)

            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs,
                meta,
                prompt_hashes,
                holdout_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )

            train_doc_mask = (p_inc > 0.0) & (~np.isin(np.arange(len(offs)), list(holdout_set)))
            seen_eval_docs = BA.finalize_seen_eval_docs(
                b15m_split_info["seen_eval_docs"] if b15m_split_info is not None else [],
                p_inc,
                offs,
                args.seq_len,
                n_seen_eval=min(args.b15m_seen_docs, max(4, int(train_doc_mask.sum()))),
            )

            # Build Arm 3 / 4 / 5 / 6 auxiliary tables & exact 32K AgenticBPB eval windows strictly from seen_train
            left_lut, right_lut, bpe_stats = BA.build_bpe_split_luts(ctok)
            rare_lut, rare_stats = BA.build_rare_token_lut(toks, offs, train_doc_mask, ctok)
            ref_path = os.path.join(tmp_dir, "merged_ref_nll.f16")
            ref_mmap, ref_stats = BA.build_witten_bell_3gram_ref_nll(
                toks, offs, train_doc_mask, ctok.vocab_size, ctok.eos_id, ref_path
            )
            dedup_path = os.path.join(tmp_dir, "merged_dedup.f16")
            dedup_mmap, dedup_stats = BA.build_cross_session_block_dedup(
                toks, cats_mmap, offs, train_doc_mask, dedup_path
            )
            eval_groups, eval_build_s = BA.build_eval_window_pack(
                src_toks,
                src_offs,
                src_dec,
                doc_indices,
                ctok,
                {
                    "seen": seen_eval_docs,
                    "unseen": unseen_val_docs,
                    "sel": sel_docs,
                },
                max_window=max(256, int(args.seq_len)),
            )

            plan_path = os.path.join(tmp_dir, "setup_plan.pkl")
            plan_obj = {
                "offs": offs,
                "doc_indices": doc_indices,
                "sess_hashes": sess_hashes,
                "shard_of": shard_of,
                "n_prompts": int(n_prompts),
                "eff_shards": int(eff_shards),
                "seen_eval_docs": seen_eval_docs,
                "unseen_val_docs": unseen_val_docs,
                "sel_docs": sel_docs,
                "holdout_docs": holdout_docs,
                "p_inc": p_inc,
                "repo_ids": repo_ids,
                "sel_stats": sel_stats,
                "retok_stats": retok_stats,
                "b15m_split_info": {k: v for k, v in (b15m_split_info or {}).items() if k != "unseen_holdout_src_set"},
                "left_lut": left_lut,
                "right_lut": right_lut,
                "bpe_stats": bpe_stats,
                "rare_lut": rare_lut,
                "rare_stats": rare_stats,
                "ref_stats": ref_stats,
                "dedup_stats": dedup_stats,
                "eval_groups": eval_groups,
                "eval_build_s": eval_build_s,
                "t_tok_fit": t_tok_fit,
                "meta_s": round(meta_s, 2),
                "meta_err": meta_err,
                "tok_src_path": tok_src_path,
            }
            with open(plan_path, "wb") as fp:
                pickle.dump(plan_obj, fp, protocol=pickle.HIGHEST_PROTOCOL)
            tmp_ready = ready_file + ".tmp"
            with open(tmp_ready, "w", encoding="utf-8") as fr:
                json.dump({"tmp_dir": tmp_dir, "total_toks": int(retok_stats["total_toks"])}, fr)
            os.replace(tmp_ready, ready_file)
            return ctok, tagger, toks, cats_mmap, ref_mmap, dedup_mmap, tmp_dir, plan_obj
        except BaseException as exc:
            try:
                with open(err_file, "w", encoding="utf-8") as fe:
                    fe.write(repr(exc))
            except OSError:
                pass
            raise
    else:
        t_wait0 = time.perf_counter()
        while True:
            if os.path.isfile(err_file):
                msg = open(err_file, "r", encoding="utf-8").read()
                raise RuntimeError(f"Rank 0 setup failed: {msg}")
            if os.path.isfile(ready_file):
                break
            if time.perf_counter() - t_wait0 > 300.0:
                raise TimeoutError("Timed out waiting for rank 0 pre-CUDA corpus setup")
            time.sleep(0.03)
        info = json.load(open(ready_file, "r", encoding="utf-8"))
        tmp_dir = info["tmp_dir"]
        total_toks = int(info["total_toks"])
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        tagger = ToolArgsTokenTagger(ctok)
        with open(os.path.join(tmp_dir, "setup_plan.pkl"), "rb") as fp:
            plan_obj = pickle.load(fp)
        toks = np.memmap(os.path.join(tmp_dir, "merged.u16"), dtype=np.uint16, mode="r", shape=(total_toks,))
        cats_mmap = np.memmap(os.path.join(tmp_dir, "merged_cats.u8"), dtype=np.uint8, mode="r", shape=(total_toks,))
        ref_mmap = np.memmap(os.path.join(tmp_dir, "merged_ref_nll.f16"), dtype=np.float16, mode="r", shape=(total_toks,))
        dedup_mmap = np.memmap(os.path.join(tmp_dir, "merged_dedup.f16"), dtype=np.float16, mode="r", shape=(total_toks,))
        return ctok, tagger, toks, cats_mmap, ref_mmap, dedup_mmap, tmp_dir, plan_obj


def cleanup_setup_markers(out_dir: str, tmp_dir: str, rank: int):
    if rank == 0:
        for fn in ("_setup_ready.json", "_setup_error.txt"):
            p = os.path.join(out_dir, fn)
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except OSError:
                    pass


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (`force_primary=True` matches `sr-37/exp03`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int, force_primary: bool = True):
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
            if force_primary or float(p_inc[grp[0]]) >= 0.999:
                always_list.append(grp[0])
                r_slice = grp[1:]
            else:
                r_slice = grp
            u0 = float(rng.random())
            if len(r_slice) > 0:
                r_idxs = np.asarray(r_slice, dtype=np.int64)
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
            self.rest_c_prev = self.rest_c_curr = self.rest_u0 = np.zeros(0, dtype=np.float64)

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


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
    full_bins, short_segs = [], []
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
        elif one_win_per_sess:
            n_win = (n - T + S - 1) // S + 1
            hv = (int(sess_hashes[s_idx]) & 0x7FFFFFFF) if sess_hashes is not None else s_idx
            w = (int(epoch) + hv) % n_win
            if w == 0:
                full_bins.append([(s_idx, slo, slo + T, 0)])
            elif w == n_win - 1:
                full_bins.append([(s_idx, shi - T, shi, warm)])
            else:
                lo = w * S
                full_bins.append([(s_idx, slo + lo, slo + lo + T, warm)])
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


def compute_bin_costs(bins, T: int, layer_windows=None) -> np.ndarray:
    if not layer_windows:
        layer_windows = [-1]
    inv_norm = 1.0 / max(1.0, 0.5 * float(T) * float(T) * float(len(layer_windows)))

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
        used, area = 0, 0.0
        for _, a_lo, a_hi, _ in segs:
            L = a_hi - a_lo
            used += L
            area += _seg_area(L)
        rem = max(0, T - used)
        if rem > 0:
            n_full, r_last = rem // 2048, rem % 2048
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
):
    keep_mask = resampler.sample_mask(epoch) if resampler is not None else np.ones(len(offs), dtype=bool)
    all_bins, shard_bounds = [], [0]
    if eff_shards <= 1:
        s_idx = np.flatnonzero(keep_mask)
        if len(s_idx) > 0:
            all_bins = build_eval_aligned_bins(
                offs, T, s_idx, one_win_per_sess=one_win_per_sess,
                sess_hashes=sess_hashes, ctx_warmup=ctx_warmup, epoch=epoch,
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
                    )
                )
            shard_bounds.append(len(all_bins))
    if not all_bins:
        all_bins = [[(-1, 0, min(T, int(offs[-1, 1]) if len(offs) else T), 0)]]
        shard_bounds = [0, 1]
    return all_bins, shard_bounds, compute_bin_costs(all_bins, T, layer_windows=layer_windows)


def build_serpentine_workmatched_perm(shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int) -> np.ndarray:
    n_bins = int(shard_bounds[-1]) if shard_bounds else 0
    if n_bins == 0:
        return np.zeros(0, dtype=np.int64)
    B, bl = max(1, int(B)), max(1, int(bl))
    rng = np.random.default_rng((seed, 99991, epoch))
    if n_bins < B:
        reps = (B + n_bins - 1) // n_bins
        return rng.permutation(np.tile(np.arange(n_bins, dtype=np.int64), reps)[:B])
    parts = [lo_s + rng.permutation(hi_s - lo_s).astype(np.int64) for lo_s, hi_s in zip(shard_bounds[:-1], shard_bounds[1:]) if hi_s > lo_s]
    perm = np.concatenate(parts) if parts else rng.permutation(n_bins).astype(np.int64)
    pad_need = (B - (len(perm) % B)) % B
    if pad_need > 0:
        perm = np.concatenate([perm, rng.integers(0, n_bins, size=pad_need, dtype=np.int64)])
    blk_sz = (max(2 * B, int(work_match_block) * bl) // B) * B
    if B > 1 and len(perm) >= 2 * B and blk_sz >= 2 * B:
        n_full = (len(perm) // blk_sz) * blk_sz
        for off_b in range(0, n_full, blk_sz):
            chunk = perm[off_b : off_b + blk_sz]
            sc = chunk[np.argsort(bin_costs[chunk] + rng.uniform(0.0, 0.008, size=len(chunk)), kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = [sc[c_i * n_bun : (c_i + 1) * n_bun] if (c_i % 2 == 0) else sc[c_i * n_bun : (c_i + 1) * n_bun][::-1] for c_i in range(bl)]
                bundles = np.stack(cols, axis=1)
                bundles = bundles[np.argsort(bin_costs[bundles].sum(axis=1), kind="mergesort")]
                steps_arr = bundles.reshape(-1, B)
            else:
                steps_arr = sc.reshape(-1, B)
                for r in range(len(steps_arr)):
                    rng.shuffle(steps_arr[r])
            perm[off_b : off_b + blk_sz] = steps_arr[rng.permutation(len(steps_arr))].reshape(-1)
    return perm


def assemble_and_tag_bin_fast(
    toks: np.ndarray,
    cats_mmap: np.ndarray,
    segs,
    T: int,
    bos_id: int,
    eos_id: int,
    bos_align: bool = True,
    ref_mmap: np.ndarray = None,
    dedup_mmap: np.ndarray = None,
    left_lut: np.ndarray = None,
    right_lut: np.ndarray = None,
    p_split: float = 0.0,
    split_rng: np.random.Generator = None,
):
    """Assembles 1D packed window (+ optional Arm 3 copy-preserving BPE split & Arm 5/6 per-token aux maps)."""
    ids = np.full(T, bos_id, dtype=np.int64)
    cats = np.zeros(T, dtype=np.uint8)
    elig_tgt = np.zeros(T, dtype=bool)
    ref_1d = np.full(T, 5.0, dtype=np.float16) if ref_mmap is not None else None
    dedup_1d = np.ones(T, dtype=np.float16) if dedup_mmap is not None else None
    pos = 0

    for s_idx, a_lo, a_hi, sf in segs:
        if pos >= T:
            break
        rem_cap = T - pos
        raw_ids = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
        raw_cats = np.array(cats_mmap[a_lo:a_hi], dtype=np.uint8, copy=True)
        if sf > 0 and s_idx >= 0 and sf < len(raw_cats):
            orph_n = min(len(raw_cats) - sf, 4096)
            c_head = raw_cats[sf : sf + orph_n]
            c_head[c_head == 7] = 9

        if p_split > 0.0 and left_lut is not None and split_rng is not None and s_idx >= 0:
            seg_ids, seg_cats, sf_eff = BA.split_segment_copy_preserving(
                raw_ids, raw_cats, sf, left_lut, right_lut, p_split, split_rng, max_len=rem_cap
            )
        else:
            seg_ids = raw_ids[:rem_cap]
            seg_cats = raw_cats[:rem_cap]
            sf_eff = min(sf, len(seg_ids))

        L = len(seg_ids)
        if L <= 0:
            continue
        ids[pos : pos + L] = seg_ids
        if bos_align and sf_eff >= 1 and L >= 2:
            ids[pos] = bos_id
        if sf_eff < L and s_idx >= 0:
            elig_tgt[pos + sf_eff : pos + L] = True
            cats[pos + sf_eff : pos + L] = seg_cats[sf_eff:L]
        elif sf_eff < L:
            elig_tgt[pos + sf_eff : pos + L] = True
            cats[pos + sf_eff : pos + L] = 6

        if ref_1d is not None and s_idx >= 0 and L == (a_hi - a_lo):
            ref_1d[pos : pos + L] = ref_mmap[a_lo:a_hi]
        if dedup_1d is not None and s_idx >= 0 and L == (a_hi - a_lo):
            dedup_1d[pos : pos + L] = dedup_mmap[a_lo:a_hi]
        pos += L

    if pos < T:
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < T:
            ids[pos + 2047 : T : 2048] = eos_id
    return ids, cats, elig_tgt, ref_1d, dedup_1d


def build_dense_targets(ids_2d: np.ndarray, cats_2d: np.ndarray, elig_tgt_2d: np.ndarray, eos_id: int, ref_2d=None, dedup_2d=None):
    tgt0_2d = np.roll(ids_2d, -1, axis=1)
    cat_tgt = np.roll(cats_2d, -1, axis=1)
    elig_pred = np.roll(elig_tgt_2d, -1, axis=1)
    boundary = (ids_2d == eos_id) | (tgt0_2d == eos_id) | (~elig_pred)
    boundary[:, -1] = True
    valid = ~boundary
    ref_flat = np.roll(ref_2d, -1, axis=1).reshape(-1) if ref_2d is not None else None
    dedup_flat = np.roll(dedup_2d, -1, axis=1).reshape(-1) if dedup_2d is not None else None
    return tgt0_2d.reshape(-1), cat_tgt.reshape(-1), valid.reshape(-1), ref_flat, dedup_flat


class StageLoader:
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
        bos_align: bool = True,
        ref_mmap: np.ndarray = None,
        dedup_mmap: np.ndarray = None,
        left_lut: np.ndarray = None,
        right_lut: np.ndarray = None,
        p_split: float = 0.0,
    ):
        self.toks, self.cats_mmap = toks, cats_mmap
        self.ref_mmap = ref_mmap
        self.dedup_mmap = dedup_mmap
        self.left_lut = left_lut
        self.right_lut = right_lut
        self.p_split = float(p_split)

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
        self.bos_align = bool(bos_align)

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
                "ref": torch.empty(self.N_loc, dtype=torch.float16, pin_memory=self._pin) if ref_mmap is not None else None,
                "dedup": torch.empty(self.N_loc, dtype=torch.float16, pin_memory=self._pin) if dedup_mmap is not None else None,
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

    def set_p_split(self, p: float):
        self.p_split = float(max(0.0, p))

    def _load_epoch(self, ep: int):
        if ep == self._cur_ep:
            return
        key = (self.T, ep)
        if key not in self.epoch_cache:
            self.epoch_cache[key] = self.pack_fn(self.T, ep)
        self.bins, self.shard_bounds, self.bin_costs = self.epoch_cache[key]
        self._perm = build_serpentine_workmatched_perm(
            self.shard_bounds, self.bin_costs, self.B, self.bl, self.work_match_block, self.data_seed, ep
        )
        self._cur_ep = ep
        self.n_ep_steps = max(1, len(self._perm) // self.B)

    def cursor_state(self, steps_consumed: int):
        ep, pos, rem = self._init_ep, self._init_ep_step, int(steps_consumed)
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
        ep, pos, T = self._cur_ep, self.ep_step, self.T
        ids_2d = np.empty((self.bl, T), dtype=np.int64)
        cats_2d = np.empty((self.bl, T), dtype=np.uint8)
        elig_2d = np.empty((self.bl, T), dtype=bool)
        ref_2d = np.empty((self.bl, T), dtype=np.float16) if self.ref_mmap is not None else None
        dedup_2d = np.empty((self.bl, T), dtype=np.float16) if self.dedup_mmap is not None else None
        split_rng = np.random.default_rng((self.data_seed, 77773, T))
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
                self._load_epoch(ep)
                if pos >= self.n_ep_steps:
                    ep += 1
                    pos = 0
                    self._load_epoch(ep)
                base = pos * self.B + self.lo
                cur_p_split = self.p_split
                for j in range(self.bl):
                    b_idx = int(self._perm[base + j])
                    ids_1d, cats_1d, elig_1d, r_1d, d_1d = assemble_and_tag_bin_fast(
                        self.toks,
                        self.cats_mmap,
                        self.bins[b_idx],
                        T,
                        self.bos_id,
                        self.eos_id,
                        bos_align=self.bos_align,
                        ref_mmap=self.ref_mmap,
                        dedup_mmap=self.dedup_mmap,
                        left_lut=self.left_lut,
                        right_lut=self.right_lut,
                        p_split=cur_p_split,
                        split_rng=split_rng,
                    )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                    if ref_2d is not None:
                        ref_2d[j] = r_1d
                    if dedup_2d is not None:
                        dedup_2d[j] = d_1d
                tgt_flat, cat_tgt_flat, valid_flat, ref_flat, dedup_flat = build_dense_targets(
                    ids_2d, cats_2d, elig_2d, self.eos_id, ref_2d=ref_2d, dedup_2d=dedup_2d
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
                if sl["ref"] is not None:
                    sl["ref"].numpy()[:] = ref_flat
                if sl["dedup"] is not None:
                    sl["dedup"].numpy()[:] = dedup_flat
                while not self._stop_evt.is_set():
                    try:
                        self.q.put((slot_idx, cu_len, mx), timeout=0.15)
                        break
                    except queue.Full:
                        continue
                pos += 1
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
        slot_idx, cu_len, mx = item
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
                sl["ref"].to(device, non_blocking=True) if sl["ref"] is not None else None,
                sl["dedup"].to(device, non_blocking=True) if sl["dedup"] is not None else None,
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
            sl["ref"].clone() if sl["ref"] is not None else None,
            sl["dedup"].clone() if sl["dedup"] is not None else None,
        )
        self.free_q.put(slot_idx)
        return out
