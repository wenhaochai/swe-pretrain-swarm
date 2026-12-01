"""Speedrun Trainer for `sr-05/exp01`:
  - Runtime-fitted `CopyTikTok` (`V = 32,768`) with 4-way isomorphic newline/gutter & separate indentation (`PAT_TRUE_ISO`).
  - Overlapped streaming metadata scan + single-pass parallel retokenization, 9-category copy/hindsight tagging,
    and vectorized non-holdout corpus `tool_args` 3/2-gram backoff table (`corpus_ngram.pt`).
  - `RCMHybrid` (`D = 1024`, `H = 16, KV = 8`, `inter = 2816`, `12` physical blocks -> `18` effective layers via
    late-transition `rec_alpha: 0 -> 1`) + 6-Slot `CopyMixHead` + `DistMuonAdamW` + FP32 EMA.
  - 3-Stage progressive context (`8192 -> 16384 -> 32768` with `bos_align` on continuation slices) + in-budget
    unseen-repo holdout calibration of EMA weights and Top-Decoder Nonlinear Causal TTA (`dyn_eval`).
"""

import argparse
import collections
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist

import model as M
from copy_engine import (
    CausalCopyEngine,
    build_empty_corpus_table,
    build_transducer_tables,
    hash_ngram_key2,
    hash_ngram_key3,
    pack_corpus_ngram_table,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_wall_s", type=float, default=805.0,
                    help="Target total wall-clock seconds inside train.py (leaves ~85s for dev score <= 900s bucket)")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8, help="Global batch rows at full 32K stage (1 per GPU)")
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2816)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=1800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=3072)
    ap.add_argument("--tok_fit_max_mb", type=float, default=24.0)
    ap.add_argument("--retok_max_s", type=float, default=26.0)
    ap.add_argument("--res0_keep_frac", type=float, default=0.22)
    ap.add_argument("--holdout_docs", type=int, default=16)

    # Optimizer & schedule
    ap.add_argument("--matrix_lr", type=float, default=0.028)
    ap.add_argument("--embed_lr", type=float, default=0.090)
    ap.add_argument("--head_lr", type=float, default=0.0045)
    ap.add_argument("--gate_lr", type=float, default=0.0080)
    ap.add_argument("--scalar_lr", type=float, default=0.030)
    ap.add_argument("--weight_decay", type=float, default=0.10)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--stage1_end", type=float, default=0.18)
    ap.add_argument("--stage2_end", type=float, default=0.62)
    ap.add_argument("--rec_ramp_start", type=float, default=0.62)
    ap.add_argument("--rec_ramp_end", type=float, default=0.76)
    ap.add_argument("--wsd_start", type=float, default=0.74)
    ap.add_argument("--min_lr_frac", type=float, default=0.02)
    ap.add_argument("--ema_start", type=float, default=0.68)
    ap.add_argument("--ema_every", type=int, default=4)
    ap.add_argument("--ema_decay", type=float, default=0.992)

    # Category loss weights (0..8)
    ap.add_argument("--w_args_synth", type=float, default=1.25)
    ap.add_argument("--w_args_copy", type=float, default=0.95)
    ap.add_argument("--w_copy_src", type=float, default=0.38)
    ap.add_argument("--w_tc_shell", type=float, default=0.32)
    ap.add_argument("--w_reply", type=float, default=0.24)
    ap.add_argument("--w_think", type=float, default=0.18)
    ap.add_argument("--w_user", type=float, default=0.22)
    ap.add_argument("--w_sys", type=float, default=0.03)
    ap.add_argument("--w_tool", type=float, default=0.09)
    ap.add_argument("--conj_weight", type=float, default=0.03)

    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


# =============================================================================
# Async Streaming Metadata Scanner (overlapped with BPE fit)
# =============================================================================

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

need_hdr = True
hdr_buf = bytearray()
for chunk in iter_chunks(path):
    if time.perf_counter() - t0 > timeout_s:
        sys.exit(3)
    pos = 0
    clen = len(chunk)
    while pos < clen:
        nl = chunk.find(b"\n", pos)
        if need_hdr:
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

with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows)
"""


class AsyncMetadataScanner:
    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 25.0):
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self._t0 = time.perf_counter()
        self._proc = None
        self._tmp_path = None
        path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(split_dir, fn)
            if os.path.isfile(p):
                path = p
                break
        if path is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="sr05_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, path, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def join(self):
        if self._proc is None:
            return None, time.perf_counter() - self._t0
        try:
            rem = max(0.5, self.timeout_s - (time.perf_counter() - self._t0) + 1.0)
            try:
                self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                return None, time.perf_counter() - self._t0
            if self._proc.returncode != 0:
                return None, time.perf_counter() - self._t0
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
                return None, time.perf_counter() - self._t0
            return (res_arr, repos, insts), time.perf_counter() - self._t0
        except Exception:
            return None, time.perf_counter() - self._t0
        finally:
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass


# =============================================================================
# Source Decoder + Runtime `CopyTikTok` Fitting (`PAT_TRUE_ISO`)
# =============================================================================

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
        max_id = max(
            max(vocab.values()) if vocab else 0,
            max(spec_b.keys()) if spec_b else 0,
        )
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


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _extract_repo_hash_str(s: str) -> int:
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(s[:24576]):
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
    target_vocab: int,
    fit_docs: int,
    slice_toks: int,
    max_mb: float,
    seed: int,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_total = len(src_offs)
    n_fit = min(n_total, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(2.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * 0.12)
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_total, max(n_fit, n_fit * 2))
    cand_idxs = rng.choice(n_total, size=cand_n, replace=False) if cand_n < n_total else rng.permutation(n_total)

    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for k_i, idx in enumerate(cand_idxs):
        slo, shi = int(src_offs[int(idx), 0]), int(src_offs[int(idx), 1])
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
                eots = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots[0]) + 1) if len(eots) > 0 else 0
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
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(48, n_total):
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

    specials = list(M.SPECIAL_TOKENS_LIST)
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

    n_bpe = max(256, int(target_vocab) - len(specials))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(M.PAT_TRUE_ISO), behavior="isolated", invert=False),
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
        pat_str=M.PAT_TRUE_ISO,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[:min(6, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip failed"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets mismatch"
    return ctok


# =============================================================================
# Fast Single-Pass 9-Category Tagger + Parallel Retokenization + Corpus N-Gram
# =============================================================================

class FastSessionTagger:
    """Tags a CopyTikTok uint16 session array into 9 categories using O(#special_tokens) jumps:
      0: tool_dead, 1: sys, 2: user, 3: think_dead, 4: reply, 5: tc_shell,
      6: args_synth, 7: args_copy, 8: copy_src.
    """

    def __init__(self, tok: M.CopyTikTok, canon_np: np.ndarray):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.canon = canon_np
        self.min_spec = min(tok.special_tokens.values())
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.th_open = tok.token_to_id("<think>")
        self.th_close = tok.token_to_id("</think>")
        self.tc_open = tok.token_to_id("<tool_call>")
        self.tc_close = tok.token_to_id("</tool_call>")
        self.asst_0 = tok.encode("assistant")[0]
        self.user_0 = tok.encode("user")[0]
        self.sys_0 = tok.encode("system")[0]

    @staticmethod
    def _find_arguments_byte_span(tc_bytes: bytes):
        k_idx = tc_bytes.find(b'"arguments"')
        if k_idx < 0:
            return None
        n = len(tc_bytes)
        p = k_idx + 11
        while p < n and tc_bytes[p] in (32, 9, 10, 13):
            p += 1
        if p >= n or tc_bytes[p] != 58:  # ':'
            return None
        p += 1
        while p < n and tc_bytes[p] in (32, 9, 10, 13):
            p += 1
        if p >= n:
            return None
        arg_b0 = p
        # Find closing '}' of outer {"name": ..., "arguments": <payload>}
        end = n - 1
        while end > arg_b0 and tc_bytes[end] in (32, 9, 10, 13):
            end -= 1
        if end > arg_b0 and tc_bytes[end] == 125:  # outer '}'
            arg_b1 = end
            while arg_b1 > arg_b0 and tc_bytes[arg_b1 - 1] in (32, 9, 10, 13):
                arg_b1 -= 1
            return (arg_b0, arg_b1) if arg_b1 > arg_b0 else None
        return None

    def tag_session(self, arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        cats = np.zeros(n, dtype=np.uint8)
        if n <= 2:
            return cats

        spec_idx = np.flatnonzero(arr >= self.min_spec)
        # First pass over structural markers (~40-80 per session)
        role = 1  # 1: sys, 2: user, 4: asst, 0: tool
        cur = 0
        ns = len(spec_idx)
        si = 0
        pb = self.pb
        pb_lens = self.pb_lens

        while si < ns:
            p = int(spec_idx[si])
            tid = int(arr[p])
            if tid == self.sh_id:
                if p > cur:
                    cats[cur:p] = role
                # Find matching eh_id
                r_tok = int(arr[p + 1]) if (p + 1 < n) else -1
                new_role = 4 if r_tok == self.asst_0 else (2 if r_tok == self.user_0 else (1 if r_tok == self.sys_0 else 0))
                eh_p = p + 2
                while si + 1 < ns and int(spec_idx[si + 1]) <= p + 5:
                    si += 1
                    if int(arr[int(spec_idx[si])]) == self.eh_id:
                        eh_p = int(spec_idx[si]) + 1
                        break
                cats[p:min(n, eh_p)] = new_role if new_role != 4 else 1
                role = new_role
                cur = min(n, eh_p)
            elif role == 4 and tid == self.th_open:
                if p > cur:
                    cats[cur:p] = 4
                close_p = p + 1
                while si + 1 < ns:
                    si += 1
                    q = int(spec_idx[si])
                    q_tid = int(arr[q])
                    if q_tid == self.th_close:
                        close_p = q + 1
                        break
                    if q_tid in (self.eot_id, self.sh_id, self.tc_open):
                        si -= 1
                        close_p = q
                        break
                cats[p:min(n, close_p)] = 3
                cur = min(n, close_p)
            elif role == 4 and tid == self.tc_open:
                if p > cur:
                    cats[cur:p] = 4
                close_p = p + 1
                end_tok_excl = p + 1
                while si + 1 < ns:
                    si += 1
                    q = int(spec_idx[si])
                    q_tid = int(arr[q])
                    if q_tid == self.tc_close:
                        end_tok_excl = q
                        close_p = q + 1
                        break
                    if q_tid in (self.eot_id, self.sh_id):
                        si -= 1
                        end_tok_excl = q
                        close_p = q
                        break
                cats[p:min(n, close_p)] = 5
                if end_tok_excl > p + 1:
                    sub = arr[p + 1:end_tok_excl]
                    tc_b = b"".join(pb[int(x)] for x in sub.tolist())
                    span = self._find_arguments_byte_span(tc_b)
                    if span is not None:
                        ab0, ab1 = span
                        cum_b = np.cumsum(pb_lens[sub])
                        st_b = cum_b - pb_lens[sub]
                        a_mask = (cum_b > ab0) & (st_b < ab1)
                        cats[p + 1:end_tok_excl][a_mask] = 6
                cur = min(n, close_p)
            elif tid == self.eot_id:
                cats[cur:p + 1] = role
                cur = p + 1
            si += 1

        if cur < n:
            cats[cur:n] = role

        # Vectorized canonical 2-gram prequential copy (`6 -> 7`) + hindsight `copy_src` (`0/3 -> 8`)
        if n >= 3 and np.any(cats == 6):
            c_arr = self.canon[arr]
            bg = (c_arr[:-1].astype(np.uint64) << 16) | c_arr[1:].astype(np.uint64)
            args_idx = np.flatnonzero(cats[1:] == 6)  # indices in bg (corresponding to token index idx + 1)
            if len(args_idx) > 0:
                last_arg_i = int(args_idx[-1])
                # Unique first occurrence across the entire trajectory
                _, first_pos = np.unique(bg, return_index=True)
                # Map each bg[args_idx] to whether an identical canonical 2-gram occurred strictly earlier
                order = np.argsort(bg, kind="mergesort")
                sorted_bg = bg[order]
                # First index in original bg for each value:
                uniq_vals, uniq_start = np.unique(sorted_bg, return_index=True)
                min_pos_per_uniq = np.minimum.reduceat(order, uniq_start)

                arg_bgs = bg[args_idx]
                loc = np.searchsorted(uniq_vals, arg_bgs)
                first_occ_for_arg = min_pos_per_uniq[loc]
                is_copied = first_occ_for_arg < args_idx
                cats[args_idx[is_copied] + 1] = 7

                # Hindsight: mark earlier tool_dead (0) / think_dead (3) occurrences of any tool_args 2-gram as copy_src (8)
                src_cand = np.flatnonzero((cats[1:last_arg_i + 1] == 0) | (cats[1:last_arg_i + 1] == 3))
                if len(src_cand) > 0:
                    uniq_arg_bgs = np.unique(arg_bgs)
                    s_loc = np.searchsorted(uniq_arg_bgs, bg[src_cand])
                    s_loc_clip = np.minimum(s_loc, len(uniq_arg_bgs) - 1)
                    hit_src = uniq_arg_bgs[s_loc_clip] == bg[src_cand]
                    hit_pos = src_cand[hit_src]
                    cats[hit_pos + 1] = 8
                    cats[hit_pos] = np.where((cats[hit_pos] == 0) | (cats[hit_pos] == 3), 8, cats[hit_pos])

        return cats


def _pick_shm_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 1.8) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="sr05_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="sr05_retok_")


def select_docs_and_holdout(n_total: int, meta_res, args, seed: int):
    """Dataset-adaptive session selection (`README §1.2` compliant: zero fixed counts or split constants)."""
    rng = np.random.default_rng(seed + 2026)
    if meta_res is None:
        perm = rng.permutation(n_total)
        n_hold = min(max(2, int(args.holdout_docs)), max(2, n_total // 20))
        holdout = sorted(int(x) for x in perm[:n_hold])
        train_docs = np.sort(perm[n_hold:])
        return train_docs, holdout, [1.0] * len(train_docs)

    res_arr, repos, insts = meta_res
    n_res1 = int((res_arr == 1).sum())
    n_res0 = int((res_arr == 0).sum())
    has_both = (n_res1 >= int(0.08 * n_total)) and (n_res0 >= int(0.08 * n_total))

    # Group resolved==1 (or all if uniform) by repo to hold out unseen-repo sessions strictly inside /data/train
    cand_hold_pool = np.flatnonzero(res_arr == 1) if n_res1 >= 64 else np.arange(n_total)
    by_repo = collections.defaultdict(list)
    for i in cand_hold_pool.tolist():
        rk = repos[i] or f"_anon_{i}"
        by_repo[rk].append(i)

    small_repos = [rk for rk, idxs in by_repo.items() if 1 <= len(idxs) <= 4]
    rng.shuffle(small_repos)
    n_hold = min(max(2, int(args.holdout_docs)), max(2, len(cand_hold_pool) // 20))
    holdout_set = set()
    holdout_repos = set()
    for rk in small_repos:
        if len(holdout_set) >= n_hold:
            break
        holdout_set.update(by_repo[rk][:1])
        holdout_repos.add(rk)
    if len(holdout_set) < n_hold:
        for idx in rng.permutation(cand_hold_pool).tolist():
            if idx not in holdout_set:
                holdout_set.add(int(idx))
                if len(holdout_set) >= n_hold:
                    break

    # Select training documents: 100% non-holdout resolved!=0 + deduplicated repo-stratified resolved==0
    keep = []
    seen_res0_inst = set()
    for i in range(n_total):
        if i in holdout_set:
            continue
        if repos[i] and repos[i] in holdout_repos:
            continue
        if has_both and res_arr[i] == 0:
            ik = insts[i]
            if ik and ik in seen_res0_inst:
                continue
            if rng.random() > float(args.res0_keep_frac):
                continue
            if ik:
                seen_res0_inst.add(ik)
        keep.append(i)

    if len(keep) < 32:
        keep = [i for i in range(n_total) if i not in holdout_set]

    train_docs = np.asarray(keep, dtype=np.int64)
    # Inverse square-root repo-frequency sampling weights so mega-repos don't dominate unseen-repo transfer
    repo_cnt = collections.Counter(repos[int(i)] for i in train_docs if repos[int(i)])
    doc_sampling_w = []
    for i in train_docs.tolist():
        rk = repos[i]
        rw = 1.0 / math.sqrt(max(1, repo_cnt.get(rk, 1))) if rk else 1.0
        if has_both and res_arr[i] == 0:
            rw *= 0.65
        doc_sampling_w.append(rw)

    return train_docs, sorted(holdout_set), doc_sampling_w


def retokenize_and_tag_parallel(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    ctok: M.CopyTikTok,
    canon_np: np.ndarray,
    train_docs: np.ndarray,
    doc_weights: list,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Single-pass parallel retokenization + 9-category tagging + corpus `tool_args` 3/2-gram counting."""
    t0 = time.perf_counter()
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(len(train_docs), max(64, args.max_steps * args.batch * 8))
            cal_mb_s = 0.0
        else:
            cal_n = min(len(train_docs), 24)
            cal_idx = train_docs[np.linspace(0, len(train_docs) - 1, cal_n, dtype=np.int64)]
            cal_texts = [src_dec.decode_body(src_toks, int(src_offs[int(i), 0]), int(src_offs[int(i), 1]))[0] for i in cal_idx]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            tc0 = time.perf_counter()
            ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
            tc = max(1e-3, time.perf_counter() - tc0)
            cal_mb_s = (cal_bytes / 1e6) / tc
            est_total_mb = (cal_bytes / max(1, cal_n)) * len(train_docs) / 1e6
            est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.80)
            if est_wall_s <= args.retok_max_s:
                n_use = len(train_docs)
            else:
                frac = max(0.45, min(1.0, args.retok_max_s / est_wall_s))
                n_use = min(len(train_docs), max(32, int(round(len(train_docs) * frac))))

        if n_use < len(train_docs):
            # Prefer resolved==1 / higher sampling-weight docs deterministically when time-capped
            rng_sub = np.random.default_rng(args.seed + 77)
            p_arr = np.asarray(doc_weights, dtype=np.float64)
            p_arr = p_arr / p_arr.sum()
            sel = np.sort(rng_sub.choice(len(train_docs), size=n_use, replace=False, p=p_arr))
            chosen_docs = train_docs[sel]
            chosen_w = [doc_weights[int(j)] for j in sel]
        else:
            chosen_docs = train_docs
            chosen_w = doc_weights

        est_bytes = int(int(src_offs[-1, 1]) * (len(chosen_docs) / max(1, len(src_offs))) * 3.2)
        tmp_dir = _pick_shm_dir(est_bytes, args.out)
        meta = [tmp_dir, chosen_docs.tolist(), chosen_w, float(cal_mb_s)]
    else:
        meta = [None, None, None, 0.0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir = meta[0]
    chosen_docs = np.asarray(meta[1], dtype=np.int64)
    chosen_w = meta[2]
    cal_mb_s = float(meta[3])

    bounds = np.linspace(0, len(chosen_docs), world + 1, dtype=np.int64)
    my_docs = chosen_docs[bounds[rank]:bounds[rank + 1]]

    tok_shard = os.path.join(tmp_dir, f"tok_{rank}.u16")
    cat_shard = os.path.join(tmp_dir, f"cat_{rank}.u8")
    my_lens = []
    my_arg_toks = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    tagger = FastSessionTagger(ctok, canon_np)

    # Collect local (ngram_key, target_tok) buffers in vectorized NumPy chunks
    k3_chunks, t3_chunks = [], []
    k2_chunks, t2_chunks = [], []

    bs_enc = 64
    with open(tok_shard, "wb") as ft, open(cat_shard, "wb") as fc:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[int(idx), 0]), int(src_offs[int(idx), 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            t_parts, c_parts = [], []
            for ids, (hb, he) in zip(enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint16)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos:pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                cats = tagger.tag_session(arr)
                t_parts.append(arr)
                c_parts.append(cats)
                my_lens.append(n_i)

                arg_pos = np.flatnonzero((cats == 6) | (cats == 7))
                my_arg_toks.append(int(len(arg_pos)))
                if len(arg_pos) > 0:
                    ap3 = arg_pos[arg_pos >= 3]
                    if len(ap3) > 0:
                        k3_chunks.append(hash_ngram_key3(arr[ap3 - 3], arr[ap3 - 2], arr[ap3 - 1]))
                        t3_chunks.append(arr[ap3])
                    ap2 = arg_pos[arg_pos >= 2]
                    if len(ap2) > 0:
                        k2_chunks.append(hash_ngram_key2(arr[ap2 - 2], arr[ap2 - 1]))
                        t2_chunks.append(arr[ap2])

            if t_parts:
                ft.write(np.concatenate(t_parts).tobytes())
                fc.write(np.concatenate(c_parts).tobytes())

    # Compress local corpus n-gram observations via lexsort before gathering
    def _compress_local(k_list, t_list, min_local=2):
        if not k_list:
            return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint32)
        keys = np.concatenate(k_list)
        toks = np.concatenate(t_list)
        if len(keys) == 0:
            return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.uint32)
        order = np.lexsort((toks, keys))
        ks = keys[order]
        ts = toks[order]
        diff = np.empty(len(ks), dtype=np.bool_)
        diff[0] = True
        diff[1:] = (ks[1:] != ks[:-1]) | (ts[1:] != ts[:-1])
        idx = np.flatnonzero(diff)
        cnts = np.diff(np.append(idx, len(ks))).astype(np.uint32)
        keep = cnts >= min_local
        return ks[idx[keep]], ts[idx[keep]], cnts[keep]

    loc_k3, loc_t3, loc_c3 = _compress_local(k3_chunks, t3_chunks, min_local=2)
    loc_k2, loc_t2, loc_c2 = _compress_local(k2_chunks, t2_chunks, min_local=3)
    del k3_chunks, t3_chunks, k2_chunks, t2_chunks

    if use_ddp:
        all_lens = [None] * world
        all_args = [None] * world
        all_ng = [None] * world
        dist.all_gather_object(all_lens, my_lens)
        dist.all_gather_object(all_args, my_arg_toks)
        dist.all_gather_object(all_ng, (loc_k3, loc_t3, loc_c3, loc_k2, loc_t2, loc_c2))
    else:
        all_lens = [my_lens]
        all_args = [my_arg_toks]
        all_ng = [(loc_k3, loc_t3, loc_c3, loc_k2, loc_t2, loc_c2)]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    merged_tok_path = os.path.join(tmp_dir, "merged.u16")
    merged_cat_path = os.path.join(tmp_dir, "merged_cats.u8")

    if rank == 0:
        with open(merged_tok_path, "wb") as f1:
            f1.truncate(total_toks * 2)
        with open(merged_cat_path, "wb") as f2:
            f2.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    tok_off = sum(shard_toks[:rank])
    if shard_toks[rank] > 0:
        for spath, mpath, b_mul in ((tok_shard, merged_tok_path, 2), (cat_shard, merged_cat_path, 1)):
            fd_out = os.open(mpath, os.O_WRONLY)
            try:
                with open(spath, "rb") as f_in:
                    cur_off = tok_off * b_mul
                    while True:
                        buf = f_in.read(16 << 20)
                        if not buf:
                            break
                        os.pwrite(fd_out, buf, cur_off)
                        cur_off += len(buf)
            finally:
                os.close(fd_out)
    for spath in (tok_shard, cat_shard):
        try:
            os.unlink(spath)
        except OSError:
            pass

    # Rank 0 merges the compressed 3-gram & 2-gram counts and saves `corpus_ngram.pt`
    corp_path = os.path.join(args.out, "corpus_ngram.pt")
    if rank == 0:
        def _merge_and_top2(k_parts, t_parts, c_parts, min_total: int, max_entries: int) -> dict:
            ks_all = [x for x in k_parts if len(x) > 0]
            if not ks_all:
                return {}
            ks = np.concatenate(ks_all)
            ts = np.concatenate([x for x in t_parts if len(x) > 0])
            cs = np.concatenate([x for x in c_parts if len(x) > 0]).astype(np.uint64)
            order = np.lexsort((ts, ks))
            ks, ts, cs = ks[order], ts[order], cs[order]
            same_pair = np.empty(len(ks), dtype=np.bool_)
            same_pair[0] = True
            same_pair[1:] = (ks[1:] != ks[:-1]) | (ts[1:] != ts[:-1])
            p_idx = np.flatnonzero(same_pair)
            u_k = ks[p_idx]
            u_t = ts[p_idx]
            u_c = np.add.reduceat(cs, p_idx)

            # Sort within key by count ascending so the last 1-2 elements of each key group are top-1 & top-2!
            ord2 = np.lexsort((u_c, u_k))
            sk, st, sc = u_k[ord2], u_t[ord2], u_c[ord2]

            new_k = np.empty(len(sk), dtype=np.bool_)
            new_k[0] = True
            new_k[1:] = sk[1:] != sk[:-1]
            k_start = np.flatnonzero(new_k)
            tot_c = np.add.reduceat(sc, k_start)
            k_end = np.empty_like(k_start)
            k_end[:-1] = k_start[1:] - 1
            k_end[-1] = len(sk) - 1

            best_k = sk[k_end]
            best_t0 = st[k_end]
            best_c0 = sc[k_end]
            has_second = k_end > k_start
            sec_idx = np.where(has_second, k_end - 1, k_end)
            best_t1 = st[sec_idx]
            best_c1 = np.where(has_second, sc[sec_idx], 0)

            keep = (tot_c >= min_total) & ((best_c0.astype(np.float32) / np.maximum(tot_c, 1)) >= 0.20)
            sel = np.flatnonzero(keep)
            if len(sel) > max_entries:
                top_sub = np.argpartition(-tot_c[sel], max_entries)[:max_entries]
                sel = sel[top_sub]

            out_dict = {}
            for i in sel.tolist():
                t0_i = int(best_t0[i])
                c0_i = float(best_c0[i])
                t1_i = int(best_t1[i]) if (best_c1[i] > 0 and int(best_t1[i]) != t0_i) else -1
                c1_i = float(best_c1[i]) if t1_i >= 0 else 0.0
                out_dict[int(best_k[i])] = (float(tot_c[i]), t0_i, c0_i, t1_i, c1_i)
            return out_dict

        d3 = _merge_and_top2(
            [x[0] for x in all_ng], [x[1] for x in all_ng], [x[2] for x in all_ng],
            min_total=4, max_entries=240000,
        )
        d2 = _merge_and_top2(
            [x[3] for x in all_ng], [x[4] for x in all_ng], [x[5] for x in all_ng],
            min_total=8, max_entries=110000,
        )
        d2.update(d3)
        corp_tbl = pack_corpus_ngram_table(d2, n_slots=524288, min_count=3.0) if d2 else build_empty_corpus_table(524288)
        torch.save(corp_tbl, corp_path)

    if use_ddp:
        dist.barrier()
    corp_tbl = torch.load(corp_path, map_location="cpu", weights_only=True)

    flat_lens = np.concatenate([np.asarray(ls, dtype=np.int64) for ls in all_lens if ls])
    flat_args = np.concatenate([np.asarray(a, dtype=np.int64) for a in all_args if a])
    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    tok_mm = np.memmap(merged_tok_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    cat_mm = np.memmap(merged_cat_path, dtype=np.uint8, mode="r", shape=(total_toks,))

    # Boost sampling weight modestly for argument-rich sessions while keeping full context grounding
    arg_density = flat_args / np.maximum(flat_lens, 1)
    final_doc_w = np.asarray(chosen_w, dtype=np.float64) * np.clip(0.55 + 3.5 * arg_density, 0.45, 1.85)
    final_doc_w = final_doc_w / final_doc_w.sum()

    return tok_mm, cat_mm, new_offs, final_doc_w, corp_tbl, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "total_toks": int(total_toks),
        "retok_tag_s": round(time.perf_counter() - t0, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 1),
    }


# =============================================================================
# `bos_align` Packed Trajectory Batch Sampler
# =============================================================================

class BosAlignBatchSampler:
    """Packs variable-length trajectories into `[B_local, T + 1]` rows with `bos_align` on continuation slices."""

    def __init__(self, tok_mm, cat_mm, offs: np.ndarray, doc_probs: np.ndarray, bos_id: int, seed: int, rank: int):
        self.tok_mm = tok_mm
        self.cat_mm = cat_mm
        self.offs = offs
        self.doc_probs = doc_probs
        self.bos_id = int(bos_id)
        self.rng = np.random.default_rng(int(seed) * 1009 + int(rank) * 97 + 17)
        self._deck = np.zeros(0, dtype=np.int64)
        self._ptr = 0

    def _next_doc(self) -> int:
        if self._ptr >= len(self._deck):
            n = len(self.offs)
            self._deck = self.rng.choice(n, size=n, replace=True, p=self.doc_probs)
            self._ptr = 0
        idx = int(self._deck[self._ptr])
        self._ptr += 1
        return idx

    def sample_batch(self, B: int, T: int):
        need = T + 1
        ids_out = np.empty((B, need), dtype=np.int64)
        cats_out = np.empty((B, need), dtype=np.uint8)

        for b in range(B):
            filled = 0
            while filled < need:
                di = self._next_doc()
                slo, shi = int(self.offs[di, 0]), int(self.offs[di, 1])
                L = shi - slo
                if L < 4:
                    continue
                rem = need - filled
                if L <= rem:
                    ids_out[b, filled:filled + L] = self.tok_mm[slo:shi]
                    cats_out[b, filled:filled + L] = self.cat_mm[slo:shi]
                    filled += L
                else:
                    # Sample either window-0 prefix (30%) or a sliding continuation window with `bos_align` (70%)
                    if self.rng.random() < 0.30:
                        ids_out[b, filled:filled + rem] = self.tok_mm[slo:slo + rem]
                        cats_out[b, filled:filled + rem] = self.cat_mm[slo:slo + rem]
                    else:
                        if rem >= 2:
                            max_off = L - (rem - 1)
                            off = int(self.rng.integers(1, max(2, max_off + 1)))
                            off = min(off, L - (rem - 1))
                            ids_out[b, filled] = self.bos_id
                            cats_out[b, filled] = 1
                            ids_out[b, filled + 1:filled + rem] = self.tok_mm[slo + off:slo + off + rem - 1]
                            cats_out[b, filled + 1:filled + rem] = self.cat_mm[slo + off:slo + off + rem - 1]
                        else:
                            ids_out[b, filled] = self.bos_id
                            cats_out[b, filled] = 1
                    filled += rem
        return ids_out, cats_out


# =============================================================================
# Optimizer: ZeRO-Sharded `DistMuonAdamW` (`PolarExpress` Newton-Schulz + AdamW)
# =============================================================================

_POLAR_COEFFS = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def _adamw_step_eager(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    g_f32 = grad.float()
    p_f32 = p.float() * (1.0 - lr_t * wd_t)
    exp_avg.mul_(beta1_t).add_(g_f32, alpha=1.0 - beta1_t)
    exp_avg_sq.mul_(beta2_t).addcmul_(g_f32, g_f32, value=1.0 - beta2_t)
    bias1 = 1.0 - beta1_t ** step_t
    bias2 = 1.0 - beta2_t ** step_t
    upd = exp_avg / ((exp_avg_sq / bias2).sqrt() + eps_t)
    p.copy_((p_f32 - (lr_t / bias1) * upd).to(p.dtype))


def _muon_step_eager(
    stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
    momentum_t, lr_t, wd_t, beta2_t, active_mask, ns_steps: int, red_dim: int,
):
    momentum = momentum_t.to(stacked_grads.dtype)
    active = active_mask.to(stacked_grads.dtype)
    m_upd = (1.0 - momentum) * active
    momentum_buffer.mul_(1.0 - m_upd).add_(stacked_grads * m_upd)
    g = stacked_grads.lerp(momentum_buffer, momentum) * active
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in _POLAR_COEFFS[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in _POLAR_COEFFS[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    gf = X.float()
    beta2 = beta2_t.float()
    v_mean = gf.square().mean(dim=red_dim, keepdim=True)
    red_sz = gf.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_sz).sqrt()
    s_upd = (1.0 - beta2) * active.float()
    second_momentum_buffer.mul_(1.0 - s_upd).add_(v_mean * s_upd)
    step_sz = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    v_norm_new = ((v_mean * red_sz) * step_sz.square()).sum(dim=(-2, -1), keepdim=True).sqrt()
    g_final = (gf * (step_sz * (v_norm / v_norm_new.clamp_min(1e-10)))).to(stacked_params.dtype)
    lr = lr_t.to(stacked_params.dtype)
    wd = wd_t.to(stacked_params.dtype)
    act_p = active_mask.to(stacked_params.dtype)
    mask = (g_final * stacked_params) >= 0
    stacked_params.sub_((lr * g_final + lr * wd * stacked_params * mask) * act_p)


_ADAMW_FN = _adamw_step_eager
_MUON_FN = _muon_step_eager


def compile_optimizer():
    global _ADAMW_FN, _MUON_FN
    _ADAMW_FN = torch.compile(_adamw_step_eager, dynamic=False, fullgraph=True)
    _MUON_FN = torch.compile(_muon_step_eager, dynamic=False, fullgraph=True)


class DistMuonAdamW(torch.optim.Optimizer):
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._step_t = torch.tensor(0.0)
        self._lr_t = torch.tensor(0.0)
        self._b1_t = torch.tensor(0.0)
        self._b2_t = torch.tensor(0.0)
        self._eps_t = torch.tensor(0.0)
        self._wd_t = torch.tensor(0.0)
        self._mom_t = torch.tensor(0.0)
        self._mlr_t = torch.tensor(0.0)
        self._mwd_t = torch.tensor(0.0)
        self._mb2_t = torch.tensor(0.0)

    def _reduce_adamw(self, group, world_size):
        infos = {}
        for p in group["params"]:
            grad = p.grad
            if grad is None:
                continue
            if world_size == 1:
                infos[p] = dict(future=None, grad_slice=grad, is_small=True)
            elif p.numel() < 1024 or grad.shape[0] % world_size != 0:
                fut = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=fut, grad_slice=grad, is_small=True)
            else:
                rs = grad.shape[0] // world_size
                gs = torch.empty_like(grad[:rs])
                fut = dist.reduce_scatter_tensor(gs, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=fut, grad_slice=gs, is_small=False)
        return dict(param_infos=infos)

    def _reduce_muon(self, group, world_size):
        params = group["params"]
        chunk_size = (len(params) + world_size - 1) // world_size
        padded = chunk_size * world_size
        p0 = params[0]
        shape, dev, dt = p0.shape, p0.device, p0.dtype
        stacked_grads = torch.empty(padded, *shape, dtype=dt, device=dev)
        active_mask = torch.zeros((padded,) + (1,) * len(shape), dtype=torch.bool, device=dev)
        for i, p in enumerate(params):
            if p.grad is None:
                stacked_grads[i].zero_()
            else:
                stacked_grads[i].copy_(p.grad)
                active_mask[i].fill_(True)
        if len(params) < padded:
            stacked_grads[len(params):].zero_()
        if world_size == 1:
            return dict(future=None, grad_chunk=stacked_grads.clone(), stacked_grads=stacked_grads,
                        active_mask=active_mask, chunk_size=chunk_size)
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dt, device=dev)
        fut = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()
        return dict(future=fut, grad_chunk=grad_chunk, stacked_grads=stacked_grads,
                    active_mask=active_mask, chunk_size=chunk_size)

    def _compute_adamw(self, group, info, gather_list, rank, world_size):
        for p, pinfo in info["param_infos"].items():
            if pinfo["future"] is not None:
                pinfo["future"].wait()
            state = self.state[p]
            if pinfo["is_small"]:
                p_slice = p
            else:
                rs = p.shape[0] // world_size
                p_slice = p[rank * rs:(rank + 1) * rs]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p_slice, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p_slice, dtype=torch.float32)
            state["step"] += 1
            self._step_t.fill_(state["step"])
            self._lr_t.fill_(group["lr"])
            self._b1_t.fill_(group["betas"][0])
            self._b2_t.fill_(group["betas"][1])
            self._eps_t.fill_(group["eps"])
            self._wd_t.fill_(group["weight_decay"])
            _ADAMW_FN(
                p_slice, pinfo["grad_slice"], state["exp_avg"], state["exp_avg_sq"],
                self._step_t, self._lr_t, self._b1_t, self._b2_t, self._eps_t, self._wd_t,
            )
            if not pinfo["is_small"] and world_size > 1:
                fut = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=fut, params=None))

    def _compute_muon(self, group, info, gather_list, rank, world_size):
        if info["future"] is not None:
            info["future"].wait()
        params = group["params"]
        chunk_size = info["chunk_size"]
        p0 = params[0]
        shape, dev, dt = p0.shape, p0.device, p0.dtype
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        state = self.state[p0]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dt, device=dev)
        if "second_momentum_buffer" not in state:
            s = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(s, dtype=torch.float32, device=dev)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        updated = torch.empty(chunk_size, *shape, dtype=dt, device=dev)
        if num_owned > 0:
            owned = torch.stack([params[start_idx + i] for i in range(num_owned)])
            self._mom_t.fill_(group["momentum"])
            self._mb2_t.fill_(group["beta2"])
            self._mlr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5)
            self._mwd_t.fill_(group["weight_decay"])
            _MUON_FN(
                info["grad_chunk"][:num_owned], owned,
                state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                self._mom_t, self._mlr_t, self._mwd_t, self._mb2_t,
                info["active_mask"][start_idx:start_idx + num_owned],
                group["ns_steps"], red_dim,
            )
            updated[:num_owned].copy_(owned)
        if num_owned < chunk_size:
            updated[num_owned:].zero_()
        stacked_params = info["stacked_grads"]
        if world_size == 1:
            stacked_params.copy_(updated)
            gather_list.append(dict(future=None, stacked_params=stacked_params, params=params))
        else:
            fut = dist.all_gather_into_tensor(stacked_params, updated, async_op=True).get_future()
            gather_list.append(dict(future=fut, stacked_params=stacked_params, params=params))

    @torch.no_grad()
    def step(self):
        rank, world_size = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        reduce_infos = [
            self._reduce_adamw(g, world_size) if g["kind"] == "adamw" else self._reduce_muon(g, world_size)
            for g in self.param_groups
        ]
        gather_list = []
        for g, info in zip(self.param_groups, reduce_infos):
            if g["kind"] == "adamw":
                self._compute_adamw(g, info, gather_list, rank, world_size)
            else:
                self._compute_muon(g, info, gather_list, rank, world_size)
        for info in gather_list:
            if info["future"] is not None:
                info["future"].wait()
            if info.get("params") is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))


def build_optimizer(model: M.RCMHybrid, args) -> DistMuonAdamW:
    muon_mats = [model.copy_in_proj.weight]
    gate_params = [
        model.copy_feat_fc1.weight, model.copy_feat_fc1.bias, model.copy_feat_fc2.weight,
        *model.copy_head.parameters(),
    ]
    scalar_params = [
        model.copy_in_ln, model.copy_in_scale, model.rec_ln, model.rec_gate,
        model.skip_weights, model.final_norm,
    ]
    for blk in list(model.enc) + list(model.core) + list(model.dec):
        muon_mats.extend([
            blk.qkv_proj.weight, blk.o_proj.weight, blk.ve_proj.weight,
            blk.gate_up_proj.weight, blk.down_proj.weight,
        ])
        gate_params.extend([blk.ve_gate.weight, blk.attn_gate.weight])
        scalar_params.extend([
            blk.xsa_alpha, blk.input_ln, blk.post_attn_ln, blk.pre_mlp_ln,
            blk.post_mlp_ln, blk.q_norm, blk.k_norm,
        ])

    groups = [
        dict(kind="adamw", name="head", params=[model.lm_head.weight], base_lr=args.head_lr, lr=args.head_lr,
             betas=(0.85, 0.95), eps=1e-8, weight_decay=args.weight_decay, wd_scale=1.0),
        dict(kind="adamw", name="embed", params=[model.embed.weight], base_lr=args.embed_lr, lr=args.embed_lr,
             betas=(0.85, 0.95), eps=1e-8, weight_decay=args.weight_decay * 0.25, wd_scale=0.25),
        dict(kind="adamw", name="gate", params=gate_params, base_lr=args.gate_lr, lr=args.gate_lr,
             betas=(0.90, 0.96), eps=1e-8, weight_decay=0.01, wd_scale=0.1),
        dict(kind="adamw", name="scalar", params=scalar_params, base_lr=args.scalar_lr, lr=args.scalar_lr,
             betas=(0.90, 0.96), eps=1e-8, weight_decay=0.0, wd_scale=0.0),
    ]
    by_shape = collections.defaultdict(list)
    for p in muon_mats:
        by_shape[tuple(p.shape)].append(p)
    for shape in sorted(by_shape.keys()):
        groups.append(dict(
            kind="muon", name=f"muon_{shape[0]}x{shape[1]}", params=by_shape[shape],
            base_lr=args.matrix_lr, lr=args.matrix_lr, momentum=0.95, beta2=0.95,
            ns_steps=5, weight_decay=args.weight_decay, wd_scale=1.0,
        ))
    return DistMuonAdamW(groups)


# =============================================================================
# In-Budget Unseen-Repo Holdout Calibration (`EMA vs Raw` + `Top-Decoder TTA`)
# =============================================================================

@torch.no_grad()
def score_holdout_tool_args_nll(
    model: M.RCMHybrid,
    copy_eng: CausalCopyEngine,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    holdout_Arrays: list,
    eos_id: int,
    bos_id: int,
    seq_len: int,
    device: torch.device,
    dyn_cfg: dict,
) -> tuple[float, float]:
    """Evaluates exact `tool_args` NLL per token on unseen-repo `/data/train` holdout windows."""
    t0 = time.perf_counter()
    total_nll = 0.0
    total_cnt = 0
    L = seq_len - 1
    S = max(1, L // 2)
    n_win_done = 0

    for arr_u16, cats_u8 in holdout_Arrays:
        if n_win_done >= 8:
            break
        n = len(arr_u16)
        if n < 16:
            continue
        lo = 0
        prev = 0
        while n_win_done < 8:
            n_win_done += 1
            hi = min(n, lo + L)
            prepend = not (lo == 0 and int(arr_u16[0]) == bos_id)
            seg_t = torch.as_tensor(arr_u16[lo:hi].astype(np.int64), dtype=torch.long)
            x = torch.cat([torch.tensor([bos_id], dtype=torch.long), seg_t]) if prepend else seg_t
            x_2d = x.unsqueeze(0).to(device)
            B_, T_ = x_2d.shape
            cu, max_l, doc_pos, doc_keep, cids, cval, cfeats = copy_eng.compute(x_2d, eos_id)
            cos = rope_cos.index_select(0, doc_pos)
            sin = rope_sin.index_select(0, doc_pos)

            if dyn_cfg.get("enabled", False) and T_ > int(dyn_cfg.get("chunk", 256)):
                xm = model.forward_pre_top_mlp(
                    x_2d.reshape(-1), cos, sin, doc_keep, cu, max_l, cids, cval, cfeats, rec_alpha=1.0
                )
                lp = M._causal_top_decoder_dyn_eval_1d(
                    xm, x_2d[0], cids, cval, cfeats, model, eos_id, dyn_cfg
                )
            else:
                h = model.hidden(
                    x_2d.reshape(-1), cos, sin, doc_keep, cu, max_l, cids, cval, cfeats, rec_alpha=1.0
                )
                lp = M.eval_copymix_logprobs_chunked(
                    h, model.lm_head.weight, model.copy_head, cids, cval, cfeats, chunk=4096
                )

            off = 1 if prepend else 0
            s_eff = max(prev, lo + 1 - off)
            if s_eff < hi:
                pos_idx = np.arange(s_eff - lo + off - 1, hi - lo + off - 1, dtype=np.int64)
                tgt_np = arr_u16[s_eff:hi]
                cat_np = cats_u8[s_eff:hi]
                am = (cat_np == 6) | (cat_np == 7)
                if np.any(am):
                    p_sel = torch.as_tensor(pos_idx[am], dtype=torch.long, device=device)
                    t_sel = torch.as_tensor(tgt_np[am].astype(np.int64), dtype=torch.long, device=device)
                    lp_sel = lp.index_select(0, p_sel)
                    lse = torch.logsumexp(lp_sel, dim=-1)
                    tl = lp_sel.gather(1, t_sel.unsqueeze(1)).squeeze(1)
                    total_nll += float((lse - tl).sum().item())
                    total_cnt += int(t_sel.numel())
            if hi >= n:
                break
            prev = hi
            lo += S

    return total_nll / max(1, total_cnt), time.perf_counter() - t0


# =============================================================================
# Main Training Entrypoint
# =============================================================================

def main():
    t_proc_start = time.perf_counter()
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)

    is_speedrun = os.environ.get("NANOTB_MODE", "") == "speedrun"
    env_budget = float(os.environ.get("NANOTB_BUDGET_SECONDS", os.environ.get("NANOTB_TRAIN_SECONDS", "900.0")))
    target_wall_s = min(float(args.train_wall_s), max(60.0, env_budget - 25.0))

    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        device = torch.device(f"cuda:{local_rank}") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        if device.type == "cuda":
            torch.cuda.set_device(device)

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    def log0(msg: str):
        if rank == 0:
            el = time.perf_counter() - t_proc_start
            print(f"[{el:6.1f}s] {msg}", flush=True)

    train_dir = os.path.join(args.data, "train")
    tok_json_src = os.path.join(args.data, "tokenizer", "tokenizer.json")
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"), mmap_mode="r")
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_dec = SourceDecoder(tok_json_src)

    # 1. Overlap metadata scanning with runtime CopyTikTok fitting on Rank 0
    meta_scanner = AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=22.0) if (rank == 0 and args.max_steps == 0) else None
    tok_out_path = os.path.join(args.out, "custom_tok.json")

    if rank == 0:
        t_bpe0 = time.perf_counter()
        fit_docs = 64 if (0 < args.max_steps <= 16) else args.tok_fit_docs
        fit_mb = 2.0 if (0 < args.max_steps <= 16) else args.tok_fit_max_mb
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec, args.target_vocab, fit_docs, args.tok_fit_slice_toks, fit_mb, args.seed
        )
        ctok.save(tok_out_path)
        log0(f"Fitted CopyTikTok V={ctok.vocab_size} (bos={ctok.bos_id}, eos={ctok.eos_id}) in {time.perf_counter()-t_bpe0:.2f}s")

    if use_ddp:
        dist.barrier()
    if rank != 0:
        ctok = M.CopyTikTok.load(tok_out_path)

    canon_np, _, _, phi_conj_np = build_transducer_tables(ctok, ctok.vocab_size)

    # 2. Join metadata scanner & select non-holdout training docs + unseen-repo holdout docs
    if rank == 0:
        meta_res, meta_s = meta_scanner.join() if meta_scanner is not None else (None, 0.0)
        train_docs, holdout_idxs, doc_w = select_docs_and_holdout(len(src_offs), meta_res, args, args.seed)
        log0(f"Metadata ready ({meta_s:.2f}s): {len(train_docs)} train docs, {len(holdout_idxs)} unseen-repo holdout docs")
        sel_payload = [train_docs.tolist(), holdout_idxs, doc_w]
    else:
        sel_payload = [None, None, None]

    if use_ddp:
        dist.broadcast_object_list(sel_payload, src=0)
    train_docs = np.asarray(sel_payload[0], dtype=np.int64)
    holdout_idxs = sel_payload[1]
    doc_w = sel_payload[2]

    # Encode holdout docs on Rank 0 (excluded from corpus_ngram.pt!)
    holdout_arrays = []
    if rank == 0:
        htagger = FastSessionTagger(ctok, canon_np)
        for hi in holdout_idxs[:min(8, len(holdout_idxs))]:
            s, hb, he = src_dec.decode_body(src_toks, int(src_offs[int(hi), 0]), int(src_offs[int(hi), 1]))
            ids = ctok.encode(s)
            arr = np.asarray(
                ([ctok.bos_id] if hb else []) + ids + ([ctok.eos_id] if he else []), dtype=np.uint16
            )
            holdout_arrays.append((arr, htagger.tag_session(arr)))

    # 3. Single-pass parallel retokenize + 9-category tag + vectorized corpus n-gram table
    tok_mm, cat_mm, offs, doc_probs, corp_tbl, shm_dir, rstats = retokenize_and_tag_parallel(
        src_toks, src_offs, src_dec, ctok, canon_np, train_docs, doc_w, args, rank, world, use_ddp
    )
    log0(f"Retok+Tag+CorpusNGram done in {rstats['retok_tag_s']:.2f}s: {rstats['n_docs']} docs, {rstats['total_toks']/1e6:.1f}M toks")

    try:
        # 4. Build RCMHybrid model, CopyEngine, Optimizer, and Warmup Compile BEFORE real weight init
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=ctok.token_to_id("<|eot_id|>") or M.CONFIG["eot_id"],
            hidden=int(args.hidden),
            inter=int(args.inter),
            seq_len=int(args.seq_len),
            rec_alpha_eval=1.0,
        )
        model = M.RCMHybrid(mcfg).to(device=device, dtype=torch.bfloat16)
        model.init_weights(args.seed + 999)  # dummy weights for compile warmup (overwritten below!)
        opt = build_optimizer(model, args)

        copy_eng = CausalCopyEngine(ctok, ctok.vocab_size, device, corp_tbl=corp_tbl)
        phi_conj_dev = torch.as_tensor(phi_conj_np, dtype=torch.long, device=device)
        rope_cos, rope_sin = M.rope_tables(int(args.seq_len), int(mcfg["rope_dim"]), float(mcfg["rope_theta"]), device)

        cat_w_lut = torch.tensor([
            args.w_tool,        # 0: tool_dead
            args.w_sys,         # 1: sys
            args.w_user,        # 2: user
            args.w_think,       # 3: think_dead
            args.w_reply,       # 4: reply
            args.w_tc_shell,    # 5: tc_shell
            args.w_args_synth,  # 6: args_synth
            args.w_args_copy,   # 7: args_copy
            args.w_copy_src,    # 8: copy_src
        ], dtype=torch.float32, device=device)

        B_global_32k = max(world, (int(args.batch) // world) * world)
        b_base = max(1, B_global_32k // world)

        if args.compile and device.type == "cuda":
            t_c0 = time.perf_counter()
            M.compile_blocks(dynamic=True)
            compile_optimizer()
            # Warmup shapes used across the 3 progressive stages (`N_local` stays constant = `b_base * seq_len`!)
            T_s3 = int(args.seq_len)
            T_s1 = max(512, T_s3 // 4)
            for w_b, w_t, w_ra in ((b_base * 4, T_s1, 0.0), (b_base, T_s3, 1.0)):
                d_ids = torch.randint(0, 1024, (w_b, w_t), device=device, dtype=torch.long)
                cu, ml, dp, dk, ci, cv, cf = copy_eng.compute(d_ids, ctok.eos_id)
                h_w = model.hidden(
                    d_ids.reshape(-1), rope_cos.index_select(0, dp), rope_sin.index_select(0, dp),
                    dk, cu, ml, ci, cv, cf, rec_alpha=w_ra,
                )
                d_tgt = torch.randint(0, 1024, (w_b * w_t,), device=device, dtype=torch.long)
                d_wt = torch.ones((w_b * w_t,), device=device, dtype=torch.float32)
                d_am = torch.zeros((w_b * w_t,), device=device, dtype=torch.bool)
                loss_w, _ = M.copymix_weighted_ce_loss(
                    h_w, model.lm_head.weight, model.copy_head, d_tgt, d_wt, d_am, ci, cv, cf,
                    phi_conj=phi_conj_dev, conj_weight=args.conj_weight,
                )
                loss_w.backward()
                opt.step()
                model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            log0(f"Compiled block + optimizer + Triton copy engine in {time.perf_counter()-t_c0:.2f}s")

        # Re-initialize exact fresh weights & fresh optimizer state AFTER compile warmup (`README §3` rule!)
        model.init_weights(args.seed)
        opt = build_optimizer(model, args)
        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        # Optional nanotb.clock for non-speedrun modes
        use_clock = not is_speedrun
        if use_clock:
            from nanotb import clock
            clock.init(args.out)

        sampler = BosAlignBatchSampler(tok_mm, cat_mm, offs, doc_probs, ctok.bos_id, args.seed, rank)
        ema_state = None
        ema_updates = 0

        # Reserve ~22s at the end of train_wall_s for holdout EMA/TTA calibration + checkpoint write
        calib_reserve_s = 22.0 if (args.dyn_eval and args.max_steps == 0 and device.type == "cuda") else 4.0
        loop_start = time.perf_counter()
        loop_budget_s = max(10.0, target_wall_s - (loop_start - t_proc_start) - calib_reserve_s)
        log0(f"Starting training loop: loop_budget_s={loop_budget_s:.1f}s (target_wall_s={target_wall_s:.1f}s, world={world})")

        step = 0
        T_full = int(args.seq_len)
        T_s1 = max(256, T_full // 4)
        T_s2 = max(512, T_full // 2)
        b_s1 = b_base * (T_full // T_s1)
        b_s2 = b_base * (T_full // T_s2)
        b_s3 = b_base

        stop_flag = torch.zeros(1, dtype=torch.int32, device=device)
        t_last_log = time.perf_counter()
        toks_since_log = 0
        running_args_nll = 0.0
        running_args_cnt = 0

        while True:
            if args.max_steps > 0 and step >= args.max_steps:
                break

            if rank == 0:
                elapsed_loop = time.perf_counter() - loop_start
                frac = min(1.0, elapsed_loop / loop_budget_s) if args.max_steps == 0 else min(1.0, step / max(1, args.max_steps))
                should_stop = 1 if (args.max_steps == 0 and elapsed_loop >= loop_budget_s and step >= 4) else 0
                stop_flag.fill_(should_stop)
            if use_ddp and (step % 4 == 0 or step < 8):
                # Sync progress/stop cleanly every 4 steps (zero per-step sync stall on 3/4 steps!)
                sync_vec = torch.tensor(
                    [float(stop_flag.item()), frac if rank == 0 else 0.0], dtype=torch.float32, device=device
                )
                dist.broadcast(sync_vec, src=0)
                if int(sync_vec[0].item()) != 0:
                    break
                frac = float(sync_vec[1].item())
            else:
                if int(stop_flag.item()) != 0:
                    break
                if rank != 0 and step == 0:
                    frac = 0.0

            # Progressive 3-stage context (`N_local` constant = `b_base * T_full`!)
            if args.max_steps > 0 and args.seq_len < 8192:
                B_loc, T_cur = b_base, T_full
                rec_alpha = 1.0 if step >= max(1, args.max_steps // 2) else 0.0
            elif frac < args.stage1_end:
                B_loc, T_cur = b_s1, T_s1
                rec_alpha = 0.0
            elif frac < args.stage2_end:
                B_loc, T_cur = b_s2, T_s2
                rec_alpha = 0.0
            else:
                B_loc, T_cur = b_s3, T_full
                if frac < args.rec_ramp_end:
                    rec_alpha = (frac - args.rec_ramp_start) / max(1e-4, args.rec_ramp_end - args.rec_ramp_start)
                    rec_alpha = float(min(1.0, max(0.0, rec_alpha)))
                else:
                    rec_alpha = 1.0

            # Warmup-Stable-Decay LR + momentum cooldown
            if step < args.warmup_steps:
                lr_mult = (step + 1) / max(1, args.warmup_steps)
            elif frac < args.wsd_start:
                lr_mult = 1.0
            else:
                p_cd = min(1.0, (frac - args.wsd_start) / max(1e-4, 1.0 - args.wsd_start))
                lr_mult = args.min_lr_frac + 0.5 * (1.0 - args.min_lr_frac) * (1.0 + math.cos(math.pi * p_cd))

            mom_cur = 0.95 if frac < args.wsd_start else max(0.86, 0.95 - 0.09 * ((frac - args.wsd_start) / max(1e-4, 1.0 - args.wsd_start)))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * lr_mult
                if g["kind"] == "muon":
                    g["momentum"] = mom_cur

            ids_np, cats_np = sampler.sample_batch(B_loc, T_cur)

            if use_clock:
                clock.start()

            seq_ids = torch.as_tensor(ids_np, dtype=torch.long, device=device)
            seq_cats = torch.as_tensor(cats_np, dtype=torch.long, device=device)

            inp = seq_ids[:, :-1].contiguous()
            tgt = seq_ids[:, 1:].reshape(-1).clone()
            tcat = seq_cats[:, 1:].reshape(-1)

            # Never predict across `eos_id` document boundaries
            eos_mask = inp.reshape(-1) == ctok.eos_id
            tgt.masked_fill_(eos_mask, -1)

            # Anneal non-scored context loss weights gently during Stage-3 cooldown
            ctx_anneal = 1.0 if frac < 0.68 else max(0.35, 1.0 - 0.65 * ((frac - 0.68) / 0.32))
            wt = cat_w_lut.index_select(0, tcat)
            is_args = (tcat == 6) | (tcat == 7)
            wt = torch.where(is_args, wt, wt * ctx_anneal)
            wt.masked_fill_(eos_mask, 0.0)

            cu, max_l, doc_pos, doc_keep, cids, cval, cfeats = copy_eng.compute(inp, ctok.eos_id)
            cos = rope_cos.index_select(0, doc_pos)
            sin = rope_sin.index_select(0, doc_pos)

            h = model.hidden(
                inp.reshape(-1), cos, sin, doc_keep, cu, max_l, cids, cval, cfeats, rec_alpha=rec_alpha
            )
            conj_w = args.conj_weight * (1.0 if frac < 0.75 else max(0.25, (1.0 - frac) / 0.25))
            loss, args_nll_sum = M.copymix_weighted_ce_loss(
                h, model.lm_head.weight, model.copy_head, tgt, wt, is_args, cids, cval, cfeats,
                phi_conj=phi_conj_dev, conj_weight=conj_w,
            )

            model.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            step += 1
            toks_since_log += B_loc * T_cur * world

            # Tail FP32 EMA accumulation
            if frac >= args.ema_start and (step % args.ema_every == 0):
                with torch.no_grad():
                    if ema_state is None:
                        ema_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                    else:
                        d_ema = float(args.ema_decay)
                        for k, v in model.state_dict().items():
                            ema_state[k].lerp_(v.detach().float(), 1.0 - d_ema)
                    ema_updates += 1

            if rank == 0 and (step % args.log_every == 0 or step == 1):
                now = time.perf_counter()
                dt_log = max(1e-4, now - t_last_log)
                tps = toks_since_log / dt_log
                n_a = int((is_args & (~eos_mask)).sum().item())
                a_nll = float(args_nll_sum.item()) / max(1, n_a)
                log0(
                    f"step={step:5d} frac={frac:.3f} T={T_cur:5d} rec={rec_alpha:.2f} lr_m={lr_mult:.3f} "
                    f"loss={float(loss.item()):.4f} args_bpt={a_nll/math.log(2):.3f} tok/s={tps/1e6:.2f}M"
                )
                t_last_log = now
                toks_since_log = 0

            if use_clock:
                if not clock.stop():
                    break

        if device.type == "cuda":
            torch.cuda.synchronize()
        model.eval()

        # 5. Strictly In-Budget Unseen-Repo Holdout Calibration (`EMA vs Raw` + `Top-Decoder TTA`)
        dyn_cfg = {"enabled": False, "chunk": 256, "lr_mlp": 0.012, "lr_gate": 0.018, "lr_lora": 0.035, "rank_lora": 64}
        if rank == 0:
            if ema_state is not None and ema_updates >= 4:
                if holdout_arrays:
                    raw_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    nll_raw, _ = score_holdout_tool_args_nll(
                        model, copy_eng, rope_cos, rope_sin, holdout_arrays[:4],
                        ctok.eos_id, ctok.bos_id, T_full, device, {"enabled": False},
                    )
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            v.copy_(ema_state[k].to(v.dtype))
                    nll_ema, _ = score_holdout_tool_args_nll(
                        model, copy_eng, rope_cos, rope_sin, holdout_arrays[:4],
                        ctok.eos_id, ctok.bos_id, T_full, device, {"enabled": False},
                    )
                    log0(f"Holdout check: raw_args_nll={nll_raw:.5f} vs ema_args_nll={nll_ema:.5f} ({ema_updates} updates)")
                    if nll_raw < nll_ema:
                        model.load_state_dict(raw_sd, strict=True)
                    else:
                        nll_raw = nll_ema
                    del raw_sd
                else:
                    with torch.no_grad():
                        for k, v in model.state_dict().items():
                            v.copy_(ema_state[k].to(v.dtype))
                    nll_raw = None
            elif holdout_arrays and args.dyn_eval and device.type == "cuda":
                nll_raw, _ = score_holdout_tool_args_nll(
                    model, copy_eng, rope_cos, rope_sin, holdout_arrays[:4],
                    ctok.eos_id, ctok.bos_id, T_full, device, {"enabled": False},
                )
            else:
                nll_raw = None

            rem_s = target_wall_s - (time.perf_counter() - t_proc_start)
            if args.dyn_eval and holdout_arrays and nll_raw is not None and rem_s > 6.0:
                cand_dyn = {"enabled": True, "chunk": 256, "lr_mlp": 0.012, "lr_gate": 0.018, "lr_lora": 0.035, "rank_lora": 64}
                nll_dyn, dt_dyn = score_holdout_tool_args_nll(
                    model, copy_eng, rope_cos, rope_sin, holdout_arrays[:4],
                    ctok.eos_id, ctok.bos_id, T_full, device, cand_dyn,
                )
                log0(f"Holdout TTA check ({dt_dyn:.2f}s): static={nll_raw:.5f} -> top_decoder_tta={nll_dyn:.5f}")
                if nll_dyn + 1e-4 < nll_raw and dt_dyn < 8.0:
                    dyn_cfg = cand_dyn

            # Save final artifacts atomically on Rank 0
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": mcfg, "dyn_eval": dyn_cfg, "steps": step}, f, indent=2)
            log0(f"Saved model.pt + config.json (steps={step}, dyn_eval={dyn_cfg['enabled']}). Total wall={time.perf_counter()-t_proc_start:.2f}s")

        if use_ddp:
            dist.barrier()
    finally:
        if rank == 0 and shm_dir and os.path.isdir(shm_dir):
            shutil.rmtree(shm_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
