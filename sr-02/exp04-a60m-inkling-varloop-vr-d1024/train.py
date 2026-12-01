"""train.py — sr-02 Group A [60m] D=1024 Inkling-VarLoop-VR + ShardedInklingMuonH trainer.

Pure-trunk Group A architecture experiment (zero copy / pointer / TTA modules,
test_time_adaptation = False):
  1. Scaled Inkling-VarLoop + Layer-0 Value Residual trunk at D=1024, I=3072,
     12 physical layers (3 Prelude + 6x{1..5} Core + 3 Coda; 231.37M total,
     164.26M active non-embed, 328.52M logical 3-pass / 412.23M 4-pass / 495.94M 5-pass)
     with Group-D fused `InklingAttnFused` (`sr-72@46e506c8`), `_BlockAttnRes`
     (`sr-71@9ec3e13f`), ordered FP32 `message_attn_res_all` (`sr-55@b4c241f`),
     and 1-GEMM dual-depth Coda readout.
  2. Fold-away multi-scale `SurfaceEmbedding` (`sr-51@67f5c8c`) during training,
     folded into `embed.weight` AFTER `ShardedSphereTracker` weight selection
     (zero inference overhead, zero unfolded-tracker clobber).
  3. CopyTikTok 32K lossless runtime BPE (`ISO_HOMO_COPY_BPE_PAT`) + exact
     9-category prequential/hindsight tagger + transducer HomoConj-CE +
     zero-CPU-sync `topk` `ToolCallMTPAdapter` (`k=2, 3`) via `FusedDenseBF16CE`.
  4. Constant-`N_loc` (`32,768` tok/GPU, `262,144` tok/step) 3-stage context
     curriculum (`8K -> 16K -> 32K`) + ZeRO-1 norm-preserving PolarExpress-5
     `ShardedInklingMuonH` + `ShardedSphereTracker` (`live`, `swa_tail`, `ema_fast`,
     `swa50_ema50`) + unseen-repo holdout multi-depth readout calibration.
"""
from __future__ import annotations

import os
import sys

_RANK_ENV = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
_JOB_TAG = f"{os.getuid()}_{os.environ.get('SLURM_JOB_ID', 'local')}_r{_RANK_ENV}"
os.environ.setdefault("TRITON_CACHE_DIR", f"/tmp/triton_nanotb_{_JOB_TAG}")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/inductor_nanotb_{_JOB_TAG}")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"/tmp/torch_ext_nanotb_{_JOB_TAG}")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
for _d in (
    os.environ["TRITON_CACHE_DIR"],
    os.environ["TORCHINDUCTOR_CACHE_DIR"],
    os.environ["TORCH_EXTENSIONS_DIR"],
):
    os.makedirs(_d, exist_ok=True)

import argparse
import collections
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from nanotb import clock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuda_kernels as CK
import lexical
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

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


def resolve_train_dir(data_arg: str) -> str:
    p = os.path.abspath(data_arg)
    if os.path.isfile(os.path.join(p, "tokens.bin")):
        return p
    cand = os.path.join(p, "train")
    if os.path.isfile(os.path.join(cand, "tokens.bin")):
        return cand
    raise FileNotFoundError(f"tokens.bin not found in {p} or {cand}")


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.4) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK) and shutil.disk_usage(base).free > need:
                return tempfile.mkdtemp(prefix="nanotb_sr02_e04_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_sr02_e04_")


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
    """Fast byte-exact decoder for tokens.bin + tokenizer.json."""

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
        raw_b = b"".join(map(self.pb.__getitem__, toks[lo:hi].tolist()))
        return raw_b.decode("utf-8", errors="replace"), has_bos, has_eos


_META_WORKER_CODE = r"""
import re, shutil, subprocess, sys, time, zlib
path, out_path, n_max, timeout_s = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
t0 = time.perf_counter()
re_res = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
re_repo = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
re_repo2 = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
re_inst = re.compile(rb'"instance_id"\s*:\s*"([^"]*)"')

def iter_chunks(fp):
    gz = shutil.which("pigz") or shutil.which("gzip")
    if gz:
        p = subprocess.Popen([gz, "-dc", fp], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        try:
            while True:
                b = p.stdout.read(4194304)
                if not b:
                    break
                yield b
            if p.wait() == 0:
                return
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if p.stdout:
                p.stdout.close()
    with open(fp, "rb") as f:
        dec = zlib.decompressobj(16 + zlib.MAX_WBITS)
        while True:
            b = f.read(4194304)
            if not b:
                tail = dec.flush()
                if tail:
                    yield tail
                break
            while b:
                o = dec.decompress(b)
                if o:
                    yield o
                b = dec.unused_data if dec.eof else b""
                if dec.eof:
                    dec = zlib.decompressobj(16 + zlib.MAX_WBITS)

rows = []
def emit_hdr(hdr):
    idx = hdr.find(b'"text":')
    if idx > 0:
        hdr = hdr[:idx]
    mr = re_res.search(hdr)
    mk = re_repo.search(hdr) or re_repo2.search(hdr)
    mi = re_inst.search(hdr)
    rv = (1 if mr.group(1) in (b"1", b"true") else (0 if mr.group(1) in (b"0", b"false") else -1)) if mr else -1
    rk = mk.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mk else ""
    ik = mi.group(1).decode("utf-8", "ignore").replace("\t", " ").replace("\n", " ") if mi else ""
    rows.append(f"{rv}\t{rk}\t{ik}\n")

need_hdr = True
hdr_buf = bytearray()
done = False
for chunk in iter_chunks(path):
    if time.perf_counter() - t0 > timeout_s or done:
        break
    pos, clen = 0, len(chunk)
    while pos < clen:
        nl = chunk.find(b"\n", pos)
        if need_hdr:
            end_h = nl if nl >= 0 else clen
            rem = 1024 - len(hdr_buf)
            if rem > 0:
                hdr_buf.extend(chunk[pos:min(end_h, pos + rem)])
            if nl >= 0:
                if hdr_buf:
                    emit_hdr(bytes(hdr_buf))
                hdr_buf.clear()
                pos = nl + 1
                if len(rows) >= n_max:
                    done = True
                    break
            else:
                need_hdr = (len(hdr_buf) < 1024)
                break
        else:
            if nl >= 0:
                if hdr_buf:
                    emit_hdr(bytes(hdr_buf))
                hdr_buf.clear()
                pos = nl + 1
                need_hdr = True
                if len(rows) >= n_max:
                    done = True
                    break
            else:
                break
if hdr_buf and len(rows) < n_max:
    emit_hdr(bytes(hdr_buf))
with open(out_path, "w", encoding="utf-8") as out:
    out.writelines(rows[:n_max])
"""


class AsyncMetadataScanner:
    """Isolated -I child-process pigz header scanner overlapped with BPE fitting + retokenization."""

    def __init__(self, train_dir: str, n_docs: int, timeout_s: float = 180.0):
        self.n_docs = int(n_docs)
        self.timeout_s = float(timeout_s)
        self._proc = None
        self._tmp = None
        gz = os.path.join(train_dir, "sessions.jsonl.gz")
        if os.path.isfile(gz) and self.n_docs > 0:
            fd, self._tmp = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _META_WORKER_CODE, gz, self._tmp, str(self.n_docs), str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    def get(self, timeout: float = 75.0):
        if self._proc is None:
            return None
        try:
            self._proc.wait(timeout=max(0.1, timeout))
        except subprocess.TimeoutExpired:
            self.close()
            return None
        rc = self._proc.returncode
        self._proc = None
        if rc != 0 or not self._tmp or not os.path.isfile(self._tmp):
            self.close()
            return None
        repo_to_id: dict[str, int] = {}
        doc_repo = np.full(self.n_docs, -1, dtype=np.int32)
        resolved = np.full(self.n_docs, -1, dtype=np.int8)
        is_dup = np.zeros(self.n_docs, dtype=np.bool_)
        seen_inst: set[str] = set()
        i = 0
        with open(self._tmp, "r", encoding="utf-8") as f:
            for line in f:
                if i >= self.n_docs:
                    break
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    try:
                        resolved[i] = int(parts[0])
                    except ValueError:
                        pass
                    rk = parts[1] or f"__unk_{i}__"
                    rid = repo_to_id.get(rk)
                    if rid is None:
                        rid = len(repo_to_id)
                        repo_to_id[rk] = rid
                    doc_repo[i] = rid
                    ik = parts[2]
                    if ik:
                        if ik in seen_inst:
                            is_dup[i] = True
                        else:
                            seen_inst.add(ik)
                i += 1
        self.close()
        return (doc_repo, len(repo_to_id), is_dup, resolved) if i == self.n_docs else None

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
            except Exception:
                pass
            self._proc = None
        if self._tmp and os.path.exists(self._tmp):
            try:
                os.unlink(self._tmp)
            except OSError:
                pass
            self._tmp = None


def _extract_repo_hash_str(s: str) -> int:
    eot_pos = s.find("<|eot_id|>")
    u0 = (eot_pos + 10) if (0 <= eot_pos < 16384) else 0
    scan = s[u0 : u0 + 32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        nm = m.group(1).lower()
        if nm not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "proc", "root", "venv", "conda"):
            c[nm] += 1
    if not c:
        return 0
    h = int.from_bytes(hashlib.blake2b(c.most_common(1)[0][0].encode("utf-8"), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def fit_copy_tokenizer(
    src_toks: np.ndarray,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int = 32768,
    fit_docs: int = 4200,
    seed: int = 1337,
    max_mb: float = 72.0,
    slice_toks: int = 4096,
    tc_frac: float = 0.10,
) -> tuple[M.CopyTikTok, dict]:
    t0 = time.perf_counter()
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    n_avail = len(src_offs)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)
    raw_budget = int(max(1.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_toks = max(512, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, n_fit * 2))
    cand_idxs = rng.choice(n_avail, size=cand_n, replace=False).tolist() if cand_n < n_avail else rng.permutation(n_avail).tolist()

    texts, overflow, seen_repos = [], [], set()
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
        rh = _extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            raw_bytes += len(s)
            if (len(texts) >= n_fit or raw_bytes >= raw_budget) and len(texts) >= min(32, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)

    for s in overflow:
        if len(texts) >= n_fit or raw_bytes >= raw_budget:
            break
        texts.append(s)
        raw_bytes += len(s)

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
                sp = s[p0 : p1 + 12]
                tc_spans.append(sp)
                tc_bytes += len(sp)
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
        pre_tokenizers.Split(Regex(M.ISO_HOMO_COPY_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        show_progress=False,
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
    while nxt < int(target_vocab):
        special_map[f"<|pad_tok_{nxt}|>"] = nxt
        nxt += 1

    ctok = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=int(target_vocab),
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[: min(6, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip failed"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets mismatch"
    return ctok, {
        "vocab_size": ctok.vocab_size,
        "bos_id": ctok.bos_id,
        "eos_id": ctok.eos_id,
        "eot_id": ctok.token_to_id("<|eot_id|>") or -1,
        "fit_docs": len(texts),
        "fit_mb": round(raw_bytes / 1e6, 2),
        "fit_seconds": round(time.perf_counter() - t0, 2),
    }


class ToolArgsTokenTagger:
    """Exact 9-category escape-aware prequential + hindsight copy-source classifier.

    Categories:
      0: tool_dead, 1: sys, 2: user, 3: think_dead, 4: reply, 5: tc_shell,
      6: args_synth (novel tool_args), 7: args_copy (copied tool_args), 8: copy_src.
    Scored <tool_args> mask is strictly (cat == 6) | (cat == 7).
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
        phi_train, bij_lut, canon_lut, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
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

    def tag_doc(self, arr_u16: np.ndarray, has_eos: bool) -> np.ndarray:
        n_tot = len(arr_u16)
        if n_tot == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = n_tot - 1 if has_eos and n_tot >= 1 else n_tot
        ids_no_eos = arr_u16[:n_ids]
        full_cat = np.zeros(n_tot, dtype=np.uint8)
        if not self.enabled or n_ids == 0:
            return full_cat

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return full_cat

        pb, pb_lens, eh = self.pb, self.pb_lens, self.eh_id
        eot_ptr = 0
        for p in sh_positions:
            p = int(p)
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q, has_eot_t = int(eots[eot_ptr]), True
                else:
                    q, has_eot_t = n_ids - 1, False
                if c_start > q:
                    continue
                body_end = q if has_eot_t else (q + 1)
                loc_cat = np.full(q - c_start + 1, 4, dtype=np.uint8)
                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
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
                        ts_a = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_a = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_a, last_b, side="right") - 1
                        body_cat[is_sc & (jt >= 0) & (last_b < te_a[np.clip(jt, 0, None)])] = 5
                    if arg_spans:
                        s_a = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_a = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        ja = np.searchsorted(s_a, last_b, side="right") - 1
                        body_cat[is_sc & (ja >= 0) & (last_b < e_a[np.clip(ja, 0, None)])] = 6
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
            src_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                v_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_mask[v_qc] = True
                src_mask[v_qc + 1] = True
            cs = full_cat[:n_ids]
            cs[src_mask & ((cs == 0) | (cs == 3))] = 8
        return full_cat


_FW: dict = {}


def _init_fw(src_dec, ctok, tagger, bin_path, offs_path, m_u16, m_cat):
    _FW["dec"] = src_dec
    _FW["ctok"] = ctok
    _FW["tagger"] = tagger
    _FW["raw"] = np.memmap(bin_path, dtype=np.uint32, mode="r")
    _FW["offs"] = np.load(offs_path, mmap_mode="r")
    _FW["m_u16"] = m_u16
    _FW["m_cat"] = m_cat


def _fw_pass1(task):
    wid, d0, d1, out_dir = task
    dec, ctok, tagger, raw, offs = _FW["dec"], _FW["ctok"], _FW["tagger"], _FW["raw"], _FW["offs"]
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    u16_p = os.path.join(out_dir, f"p_{wid:03d}.u16")
    cat_p = os.path.join(out_dir, f"p_{wid:03d}.cat")
    n_d = d1 - d0
    lens = np.empty(n_d, dtype=np.int32)
    doc_ta = np.empty(n_d, dtype=np.int32)
    hist = np.zeros(9, dtype=np.int64)

    with open(u16_p, "wb", buffering=4 << 20) as fu, open(cat_p, "wb", buffering=4 << 20) as fc:
        for i, d in enumerate(range(d0, d1)):
            slo, shi = int(offs[d, 0]), int(offs[d, 1])
            s, hb, he = dec.decode_body(raw, slo, shi)
            ids = ctok.encode(s) if s else []
            n = len(ids) + int(hb) + int(he)
            arr = np.empty(n, dtype=np.uint16)
            pos = 0
            if hb:
                arr[0] = bos_id
                pos = 1
            if ids:
                arr[pos : pos + len(ids)] = ids
                pos += len(ids)
            if he:
                arr[pos] = eos_id
            cats = tagger.tag_doc(arr, has_eos=he)
            fu.write(arr.tobytes())
            fc.write(cats.tobytes())
            lens[i] = n
            cnt = np.bincount(cats, minlength=9)
            hist += cnt[:9]
            doc_ta[i] = int(cnt[6] + cnt[7])
    return wid, d0, d1, u16_p, cat_p, lens, doc_ta, hist


def _fw_merge(task):
    u16_p, cat_p, off_tok, n_tok = task
    if n_tok > 0:
        fd_u = os.open(_FW["m_u16"], os.O_WRONLY)
        fd_c = os.open(_FW["m_cat"], os.O_WRONLY)
        try:
            with open(u16_p, "rb") as f:
                cur = off_tok * 2
                while True:
                    b = f.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_u, b, cur)
                    cur += len(b)
            with open(cat_p, "rb") as f:
                cur = off_tok
                while True:
                    b = f.read(16 << 20)
                    if not b:
                        break
                    os.pwrite(fd_c, b, cur)
                    cur += len(b)
        finally:
            os.close(fd_u)
            os.close(fd_c)
    for p in (u16_p, cat_p):
        try:
            os.unlink(p)
        except OSError:
            pass
    return n_tok


def pre_cuda_fused_setup(
    train_dir: str,
    src_tok_path: str,
    out_fallback: str,
    vocab_size: int = 32768,
    sample_docs: int = 4200,
    fit_max_mb: float = 72.0,
    seed: int = 1337,
    smoke_docs: int = 0,
) -> dict:
    t0 = time.perf_counter()
    bin_path = os.path.join(train_dir, "tokens.bin")
    off_path = os.path.join(train_dir, "offsets.npy")
    src_offs_all = np.load(off_path, mmap_mode="r")
    n_full = len(src_offs_all)
    n_docs = min(int(smoke_docs), n_full) if smoke_docs > 0 else n_full
    src_offs = src_offs_all[:n_docs]

    meta_scanner = AsyncMetadataScanner(train_dir, n_docs)
    src_dec = SourceDecoder(src_tok_path)
    src_toks = np.memmap(bin_path, dtype=np.uint32, mode="r")

    ctok, fit_info = fit_copy_tokenizer(
        src_toks=src_toks,
        src_offs=src_offs,
        src_dec=src_dec,
        target_vocab=vocab_size,
        fit_docs=min(sample_docs, n_docs),
        seed=seed,
        max_mb=fit_max_mb,
    )
    tagger = ToolArgsTokenTagger(ctok)

    est_u16 = int(int(src_offs[-1, 1]) * 2.2) if n_docs > 0 else (1 << 20)
    tmp_dir = _pick_retok_dir(est_u16, out_fallback)
    m_u16 = os.path.join(tmp_dir, "merged.u16")
    m_cat = os.path.join(tmp_dir, "merged_cats.u8")
    tok_save = os.path.join(tmp_dir, "custom_tok.json")
    ctok.save(tok_save)

    del src_toks
    t_rt = time.perf_counter()
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 32)
    n_workers = max(1, min(64, n_cpu - 2, n_docs))
    n_chunks = min(n_docs, n_workers * 4)
    bounds = np.linspace(0, n_docs, n_chunks + 1, dtype=np.int64)
    tasks = [(w, int(bounds[w]), int(bounds[w + 1]), tmp_dir) for w in range(n_chunks) if bounds[w + 1] > bounds[w]]

    ctx = mp.get_context("fork")
    with ctx.Pool(
        processes=n_workers,
        initializer=_init_fw,
        initargs=(src_dec, ctok, tagger, bin_path, off_path, m_u16, m_cat),
    ) as pool:
        parts = pool.map(_fw_pass1, tasks)
        parts.sort(key=lambda x: x[0])

        new_offsets = np.zeros(n_docs + 1, dtype=np.int64)
        doc_ta = np.zeros(n_docs, dtype=np.int32)
        cat_hist = np.zeros(9, dtype=np.int64)
        part_offs = []
        cur = 0
        for wid, d0, d1, u16_p, cat_p, lens, d_ta, c_h in parts:
            part_offs.append(cur)
            if len(lens) > 0:
                new_offsets[d0 + 1 : d1 + 1] = cur + np.cumsum(lens, dtype=np.int64)
                cur = int(new_offsets[d1])
                doc_ta[d0:d1] = d_ta
                cat_hist += c_h

        with open(m_u16, "wb") as f:
            f.truncate(cur * 2)
        with open(m_cat, "wb") as f:
            f.truncate(cur)

        m_tasks = [
            (u16_p, cat_p, part_offs[i], int(new_offsets[d1] - new_offsets[d0]))
            for i, (wid, d0, d1, u16_p, cat_p, _, _, _) in enumerate(parts)
        ]
        pool.map(_fw_merge, m_tasks)

    off_out = os.path.join(tmp_dir, "offsets_1d.npy")
    ta_out = os.path.join(tmp_dir, "doc_ta.npy")
    hist_out = os.path.join(tmp_dir, "cat_hist.npy")
    np.save(off_out, new_offsets)
    np.save(ta_out, doc_ta)
    np.save(hist_out, cat_hist)
    return {
        "tmp_dir": tmp_dir,
        "u16_path": m_u16,
        "cats_path": m_cat,
        "offsets_path": off_out,
        "doc_ta_path": ta_out,
        "cat_hist_path": hist_out,
        "tok_path": tok_save,
        "ctok": ctok,
        "tagger": tagger,
        "fit_info": fit_info,
        "meta_scanner": meta_scanner,
        "n_docs": n_docs,
        "total_tokens": cur,
        "retok_seconds": round(time.perf_counter() - t_rt, 2),
        "setup_seconds": round(time.perf_counter() - t0, 2),
    }


def build_repo_holdout(
    n_docs: int,
    doc_repo: np.ndarray | None,
    is_dup: np.ndarray | None,
    resolved: np.ndarray | None,
    doc_lens: np.ndarray,
    doc_ta: np.ndarray,
    seed: int = 1337,
    val_docs_target: int = 112,
    seen_eval_target: int = 32,
) -> dict:
    rng = np.random.default_rng(seed + 17)
    valid = (doc_lens >= 64) & (doc_ta >= 4)
    if is_dup is not None:
        valid = valid & (~is_dup)

    if doc_repo is None or n_docs < 256 or not np.any(valid):
        pool = np.flatnonzero(valid) if np.any(valid) else np.arange(n_docs, dtype=np.int32)
        perm = rng.permutation(pool)
        n_val = max(2, min(val_docs_target, max(2, len(perm) // 10)))
        val_docs = np.sort(perm[:n_val]).astype(np.int32)
        is_val = np.zeros(n_docs, dtype=np.bool_)
        is_val[val_docs] = True
        keep = ~is_val
        s_pool = np.flatnonzero(keep & valid) if np.any(keep & valid) else np.flatnonzero(keep)
        if len(s_pool) == 0:
            s_pool = val_docs
        seen_eval = np.sort(rng.choice(s_pool, size=min(seen_eval_target, len(s_pool)), replace=False)).astype(np.int32)
        return {
            "keep_train": keep,
            "val_eval_docs": val_docs,
            "val_res1_docs": val_docs[: min(24, len(val_docs))],
            "seen_eval_docs": seen_eval,
            "n_val_repos": 0,
        }

    repo_counts = np.bincount(np.maximum(doc_repo, 0))
    cand_repos = np.flatnonzero((repo_counts >= 1) & (repo_counts <= 8))
    rng.shuffle(cand_repos)
    picked_repos, picked_docs, res1_docs = [], [], []
    for r in cand_repos:
        ds = np.flatnonzero((doc_repo == r) & valid)
        if len(ds) == 0:
            continue
        picked_repos.append(int(r))
        picked_docs.extend(ds.tolist())
        for d in ds:
            if resolved is None or int(resolved[d]) == 1:
                res1_docs.append(int(d))
        if len(picked_docs) >= val_docs_target and len(res1_docs) >= min(28, val_docs_target // 3):
            break

    val_all = np.array(sorted(picked_docs), dtype=np.int32)
    keep_train = ~np.isin(doc_repo, np.array(picked_repos, dtype=np.int32))
    if is_dup is not None:
        keep_train = keep_train & (~is_dup)

    val_eval = val_all[np.linspace(0, len(val_all) - 1, val_docs_target, dtype=np.int32)] if len(val_all) > val_docs_target else val_all
    val_res1 = np.array(sorted(res1_docs)[:40], dtype=np.int32) if res1_docs else val_eval[: min(24, len(val_eval))]
    s_pool = np.flatnonzero(keep_train & valid)
    seen_eval = np.sort(rng.choice(s_pool, size=min(seen_eval_target, len(s_pool)), replace=False)).astype(np.int32)
    return {
        "keep_train": keep_train,
        "val_eval_docs": val_eval,
        "val_res1_docs": val_res1,
        "seen_eval_docs": seen_eval,
        "n_val_repos": len(picked_repos),
    }


def compute_selection_plan(
    offsets_1d: np.ndarray,
    doc_ta: np.ndarray,
    doc_repo: np.ndarray | None,
    resolved: np.ndarray | None,
    keep_mask: np.ndarray,
    repo_power: float = 0.50,
) -> dict:
    lens = (offsets_1d[1:] - offsets_1d[:-1]).astype(np.float64)
    n_docs = len(lens)
    valid = (lens >= 32) & keep_mask
    if not np.any(valid):
        valid = lens >= 2
    safe_l = np.maximum(lens, 1.0)
    ta_frac = doc_ta.astype(np.float64) / safe_l
    has_ta = doc_ta >= 4
    pos_ta = ta_frac[valid & has_ta]
    med_ta = float(np.median(pos_ta)) if len(pos_ta) > 0 else 0.05
    util = np.where(has_ta, np.clip(0.55 + 0.55 * np.sqrt(ta_frac / max(med_ta, 1e-4)), 0.45, 2.5), 0.22)
    if resolved is not None and len(resolved) == n_docs:
        util = np.where(resolved == 0, util * 0.45, util)

    if doc_repo is not None and len(doc_repo) == n_docs and np.all(doc_repo >= 0):
        rtok = np.bincount(doc_repo, weights=np.where(valid, safe_l, 0.0))
        med_r = float(np.median(rtok[rtok > 0])) if np.any(rtok > 0) else 1.0
        r_mult = np.clip(np.power(med_r / np.maximum(rtok[doc_repo], 1.0), repo_power), 0.35, 3.0)
    else:
        r_mult = np.ones(n_docs, dtype=np.float64)

    raw_p = np.where(valid, util * r_mult, 0.0)
    vp = raw_p[valid]
    p90 = float(np.percentile(vp, 90)) if len(vp) > 0 else 1.0
    keep_prob = np.where(valid, np.clip(raw_p / max(p90, 1e-6), 0.12, 1.0), 0.0).astype(np.float32)
    return {"keep_prob": keep_prob, "valid": valid}


class GoldenEpochResampler:
    PHI = 0.6180339887498949

    def __init__(self, offsets_1d: np.ndarray, plan: dict, seed: int = 1337):
        self.offsets = offsets_1d
        self.keep_prob = plan["keep_prob"]
        self.valid_idx = np.flatnonzero(plan["valid"]).astype(np.int32)
        self.seed = int(seed)

    def sample_epoch(self, epoch: int, seq_len: int) -> list[tuple[int, int]]:
        rng = np.random.default_rng(self.seed + 10007 * int(epoch))
        u = (rng.random(len(self.valid_idx), dtype=np.float64) + epoch * self.PHI) % 1.0
        sel = self.valid_idx[u < self.keep_prob[self.valid_idx]]
        if len(sel) == 0:
            sel = self.valid_idx.copy()
        rng.shuffle(sel)
        phi_e = ((epoch + 1) * self.PHI) % 1.0
        jcap = max(1, seq_len // 3)
        spans = []
        offs = self.offsets
        for d in sel:
            s, e = int(offs[d]), int(offs[d + 1])
            L = e - s
            if L <= seq_len + 16 or epoch == 0:
                spans.append((s, e))
            else:
                jit = int(((int(d) * self.PHI + phi_e) % 1.0) * min(jcap, L - 32))
                if jit >= 32:
                    spans.append((s + jit, e))
                    spans.append((s, s + jit))
                else:
                    spans.append((s, e))
        return spans


class StageLoader:
    """Async pinned-memory batch prefetcher with clean drain+join shutdown."""

    def __init__(self, tokens_mmap, cats_mmap, resampler, seq_len, global_batch, rank, world, is_cuda, start_epoch=0, prefetch=4):
        self.tokens = tokens_mmap
        self.cats = cats_mmap
        self.resampler = resampler
        self.T = int(seq_len)
        self.B_glob = int(global_batch)
        self.B_loc = self.B_glob // world
        self.rank = int(rank)
        self.world = int(world)
        self.is_cuda = bool(is_cuda)
        self.epoch = int(start_epoch)

        self.free_q: queue.Queue = queue.Queue()
        self.ready_q: queue.Queue = queue.Queue(maxsize=prefetch)
        for _ in range(prefetch + 2):
            bx = torch.empty((self.B_loc, self.T), dtype=torch.int64)
            by = torch.empty((self.B_loc, self.T), dtype=torch.int64)
            bc = torch.empty((self.B_loc, self.T), dtype=torch.uint8)
            if self.is_cuda:
                bx, by, bc = bx.pin_memory(), by.pin_memory(), bc.pin_memory()
            self.free_q.put((bx, by, bc))

        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._worker, daemon=True)
        self._thr.start()

    def _gen(self):
        while not self._stop.is_set():
            for sp in self.resampler.sample_epoch(self.epoch, self.T):
                if self._stop.is_set():
                    return
                yield sp
            self.epoch += 1

    def _worker(self):
        need = self.B_glob * self.T + 1
        bt = np.empty(need * 2, dtype=np.uint16)
        bc_arr = np.empty(need * 2, dtype=np.uint8)
        fill = 0
        gen = self._gen()
        while not self._stop.is_set():
            try:
                bx, by, bc = self.free_q.get(timeout=0.05)
            except queue.Empty:
                continue
            while fill < need and not self._stop.is_set():
                try:
                    s, e = next(gen)
                except StopIteration:
                    return
                L = e - s
                if L <= 0:
                    continue
                if fill + L > len(bt):
                    nc = max((fill + L) * 2, need * 2)
                    nt, nca = np.empty(nc, dtype=np.uint16), np.empty(nc, dtype=np.uint8)
                    if fill > 0:
                        nt[:fill], nca[:fill] = bt[:fill], bc_arr[:fill]
                    bt, bc_arr = nt, nca
                bt[fill : fill + L] = self.tokens[s:e]
                bc_arr[fill : fill + L] = self.cats[s:e]
                fill += L
            if self._stop.is_set():
                self.free_q.put((bx, by, bc))
                return
            r0, r1 = self.rank * self.B_loc, (self.rank + 1) * self.B_loc
            bx.numpy()[:] = bt[: need - 1].reshape(self.B_glob, self.T)[r0:r1]
            by.numpy()[:] = bt[1:need].reshape(self.B_glob, self.T)[r0:r1]
            bc.numpy()[:] = bc_arr[1:need].reshape(self.B_glob, self.T)[r0:r1]
            cons = self.B_glob * self.T
            rem = fill - cons
            if rem > 0:
                bt[:rem] = bt[cons:fill]
                bc_arr[:rem] = bc_arr[cons:fill]
            fill = rem
            while not self._stop.is_set():
                try:
                    self.ready_q.put((bx, by, bc, self.epoch), timeout=0.05)
                    break
                except queue.Full:
                    continue

    def next_batch(self, device: torch.device):
        bx, by, bc, ep = self.ready_q.get()
        x = bx.to(device, non_blocking=self.is_cuda)
        y = by.to(device, non_blocking=self.is_cuda)
        c = bc.to(device, non_blocking=self.is_cuda)
        if self.is_cuda:
            torch.cuda.current_stream(device).synchronize()
        self.free_q.put((bx, by, bc))
        return x, y, c, ep

    def stop(self):
        self._stop.set()
        while True:
            try:
                it = self.ready_q.get_nowait()
                self.free_q.put_nowait(it[:3])
            except (queue.Empty, queue.Full):
                break
        if self._thr.is_alive():
            self._thr.join(timeout=5.0)


class ToolCallMTPAdapter(nn.Module):
    """Zero-CPU-sync `topk` training-only k=2,3 MTP adapter on tool-call tokens (cats 5,6,7)."""

    def __init__(self, hidden: int, eps: float = 1e-6, cap: int = 2048):
        super().__init__()
        self.eps = float(eps)
        self.cap = int(cap)
        self.w2 = nn.Parameter(torch.ones(hidden))
        self.proj2 = nn.Linear(2 * hidden, hidden, bias=False)
        self.w3 = nn.Parameter(torch.ones(hidden))
        self.proj3 = nn.Linear(2 * hidden, hidden, bias=False)
        self._zero_amask: torch.Tensor | None = None

    def init_weights(self, seed: int = 2027):
        g = torch.Generator(device=self.proj2.weight.device).manual_seed(seed)
        nn.init.normal_(self.proj2.weight, mean=0.0, std=0.02 / math.sqrt(2.0), generator=g)
        nn.init.normal_(self.proj3.weight, mean=0.0, std=0.02 / math.sqrt(2.0), generator=g)
        nn.init.ones_(self.w2)
        nn.init.ones_(self.w3)

    def _get_zero_amask(self, n: int, device: torch.device) -> torch.Tensor:
        if self._zero_amask is None or self._zero_amask.shape[0] < n or self._zero_amask.device != device:
            self._zero_amask = torch.zeros(max(n, self.cap), dtype=torch.float32, device=device)
        return self._zero_amask[:n]

    def loss(
        self,
        h_2d: torch.Tensor,      # [B, T, D]
        x_2d: torch.Tensor,      # [B, T]
        y_2d: torch.Tensor,      # [B, T]
        c_2d: torch.Tensor,      # [B, T]
        eos_id: int,
        embed_fn,                # callable(ids_1d) -> [K, D] detached
        head_w_det: torch.Tensor,  # [V, D] detached (`opt.head_act`)
        mtp_ws: CK.DenseBF16CEWorkspace,
    ) -> torch.Tensor:
        B, T, _ = h_2d.shape
        if T < 4:
            return h_2d.new_zeros((), dtype=torch.float32)

        dt = head_w_det.dtype
        proj_dt = self.proj2.weight.dtype
        not_eos0 = (x_2d[:, :-2] != eos_id) & (y_2d[:, :-2] != eos_id)

        # k=2 (`h[t] + emb(y[t]) -> y[t+1]` on tool-call positions)
        tc2_f = (((c_2d[:, 1:-1] >= 5) & (c_2d[:, 1:-1] <= 7)) & not_eos0).reshape(-1).to(torch.float32)
        k2 = min(self.cap, int(tc2_f.numel()))
        vals2, idx2 = torch.topk(tc2_f, k=k2, sorted=False)
        Tm2 = T - 2
        b2 = torch.div(idx2, Tm2, rounding_mode="floor")
        t2 = idx2.remainder(Tm2)
        e2 = embed_fn(y_2d[b2, t2]).to(proj_dt)
        inp2 = torch.cat([h_2d[b2, t2].to(proj_dt), e2], dim=-1)
        z2 = M.rms_norm(self.proj2(inp2), self.w2, self.eps).to(dt)
        wm2 = vals2.sum()
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(wm2, op=dist.ReduceOp.AVG)
        loss2 = CK.FusedDenseBF16CE.apply(
            z2, head_w_det, y_2d[b2, t2 + 1], vals2, self._get_zero_amask(k2, h_2d.device),
            wm2, None, 1.0, mtp_ws, None, None, None, None, 0.0, False,
        )

        # k=3 (`h[t] + emb(y[t+1]) -> y[t+2]` on tool-call positions)
        not_eos1 = not_eos0[:, :-1] & (y_2d[:, 1:-2] != eos_id)
        tc3_f = (((c_2d[:, 2:-1] >= 5) & (c_2d[:, 2:-1] <= 7)) & not_eos1).reshape(-1).to(torch.float32)
        k3 = min(self.cap, int(tc3_f.numel()))
        vals3, idx3 = torch.topk(tc3_f, k=k3, sorted=False)
        Tm3 = T - 3
        b3 = torch.div(idx3, Tm3, rounding_mode="floor")
        t3 = idx3.remainder(Tm3)
        e3 = embed_fn(y_2d[b3, t3 + 1]).to(proj_dt)
        inp3 = torch.cat([h_2d[b3, t3].to(proj_dt), e3], dim=-1)
        z3 = M.rms_norm(self.proj3(inp3), self.w3, self.eps).to(dt)
        wm3 = vals3.sum()
        if dist.is_initialized() and dist.get_world_size() > 1:
            dist.all_reduce(wm3, op=dist.ReduceOp.AVG)
        loss3 = CK.FusedDenseBF16CE.apply(
            z3, head_w_det, y_2d[b3, t3 + 2], vals3, self._get_zero_amask(k3, h_2d.device),
            wm3, None, 1.0, mtp_ws, None, None, None, None, 0.0, False,
        )

        return (loss2 + 0.5 * loss3) / 1.5


def wsd_schedule(t_frac: float, step: int, warmup_steps: int = 36, warmup_end: float = 0.035, cd_start: float = 0.72, min_mult: float = 0.025):
    """Returns `(lr_mult, mom_cd_frac)` for `ShardedInklingMuonH`."""
    if step < warmup_steps and t_frac < warmup_end:
        return max(0.05, (step + 1) / float(max(1, warmup_steps))), 0.0
    if t_frac < cd_start:
        return 1.0, 0.0
    u = min(1.0, max(0.0, (t_frac - cd_start) / max(1.0 - cd_start, 1e-6)))
    return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * u)), u


LN2 = math.log(2.0)


def build_eval_windows(doc_ids: np.ndarray, offsets_1d: np.ndarray, seq_len: int = 32768, stride: int = 16384):
    wins = []
    L, S = int(seq_len), int(stride)
    for d in doc_ids:
        s, e = int(offsets_1d[int(d)]), int(offsets_1d[int(d) + 1])
        n = max(0, (e - s) - 1)
        if n < 2:
            continue
        lo, prev_hi = 0, 1
        while lo < n:
            hi = min(lo + L, n)
            sf = prev_hi - lo
            if hi > lo + sf:
                wins.append((s + lo, s + hi, sf))
            if hi == n:
                break
            prev_hi = hi
            lo += S
    wins.sort(key=lambda w: -(w[1] - w[0]))
    return wins


@torch.no_grad()
def eval_windows_bpb(
    model: M.InklingVarLoop,
    windows: list[tuple[int, int, int]],
    tokens_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    pb_lens_gpu: torch.Tensor,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    W_override: torch.Tensor | None = None,
    passes: int = 3,
    blend_pair: tuple[int, int, float] | None = None,
    temps: tuple[float, ...] = (1.0,),
    deadline: float | None = None,
) -> dict[float, tuple[float, float]]:
    W_raw = (W_override if W_override is not None else model.lm_head.weight).detach()
    eos_id = int(model.c["eos_id"])
    n_t = len(temps)
    nll_sums = torch.zeros(n_t, dtype=torch.float64, device=device)
    byte_sum = torch.zeros(1, dtype=torch.float64, device=device)
    chunk_q = 2048

    was_training = model.training
    model.eval()
    M.set_compiled_blocks(False)
    try:
        for s_abs, e_abs, sf in windows[rank::world]:
            n = e_abs - s_abs
            if n <= sf or n < 2:
                continue
            arr_tok = torch.from_numpy(np.array(tokens_mmap[s_abs:e_abs], dtype=np.int64)).to(device)
            arr_cat = torch.from_numpy(np.array(cats_mmap[s_abs:e_abs], dtype=np.uint8)).to(device)
            x, y, c = arr_tok[:-1], arr_tok[1:], arr_cat[1:]
            pos = torch.arange(1, n, device=device)
            ta_mask = (pos >= sf) & ((c == 6) | (c == 7))
            if not bool(ta_mask.any()):
                continue

            cu, max_s = M.doc_boundaries(x.unsqueeze(0), eos_id=eos_id)
            sel_idx = ta_mask.nonzero(as_tuple=False).squeeze(-1)
            tgt_sel = y[sel_idx]
            byte_sum += pb_lens_gpu[tgt_sel].sum(dtype=torch.float64)

            if blend_pair is not None:
                p_e, p_l, w_late = blend_pair
                h_e, h_l = model.hidden_pair(x, cu, max_seqlen=max_s, p_early=p_e, p_late=p_l)
                W_act = W_raw.to(h_e.dtype)
                # Exact 1-GEMM linear hidden combination matching `_M.logits`
                h_s = ((1.0 - w_late) * h_e[sel_idx].float() + w_late * h_l[sel_idx].float()).to(W_act.dtype)
            else:
                h = model.hidden(x, cu, max_seqlen=max_s, num_passes=passes)
                W_act = W_raw.to(h.dtype)
                h_s = h[sel_idx]

            for q0 in range(0, sel_idx.numel(), chunk_q):
                q1 = min(q0 + chunk_q, sel_idx.numel())
                logits = F.linear(h_s[q0:q1], W_act).float()
                tg = tgt_sel[q0:q1]
                for ti, temp in enumerate(temps):
                    nll_sums[ti] += F.cross_entropy(logits if temp == 1.0 else (logits / temp), tg, reduction="sum").double()
    finally:
        M.set_compiled_blocks(True)
        if was_training:
            model.train()

    if use_ddp and world > 1:
        pack = torch.cat([nll_sums, byte_sum], dim=0)
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)
        nll_sums, byte_sum = pack[:n_t], pack[n_t:]

    tot_b = max(float(byte_sum.item()), 1.0)
    return {temp: (float(nll_sums[ti].item()) / (tot_b * LN2), tot_b) for ti, temp in enumerate(temps)}


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="/data")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--target_train_wall", type=float, default=3340.0,
                    help="[A][60m] wall target leaving ~260s inside 3600s for 8xH100 dev scoring")
    ap.add_argument("--final_reserve_s", type=float, default=36.0)
    ap.add_argument("--tok_fit_docs", type=int, default=4200)
    ap.add_argument("--tok_fit_max_mb", type=float, default=72.0)
    ap.add_argument("--smoke_docs", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=int(M.CONFIG["hidden"]))
    ap.add_argument("--inter", type=int, default=int(M.CONFIG["inter"]))
    ap.add_argument("--layers", type=int, default=int(M.CONFIG["layers"]))
    ap.add_argument("--heads", type=int, default=int(M.CONFIG["heads"]))
    ap.add_argument("--kv_heads", type=int, default=int(M.CONFIG["kv_heads"]))
    ap.add_argument("--loop_passes", type=int, default=3)
    ap.add_argument("--varloop_mode", type=str, default="asymmetric", choices=["asymmetric", "official", "fixed"])
    ap.add_argument("--varloop_cd_start", type=float, default=0.72)
    ap.add_argument("--use_v0_residual", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_mtp", type=int, default=1)
    ap.add_argument("--mtp_weight", type=float, default=0.10)
    ap.add_argument("--mtp_cap", type=int, default=2048)
    ap.add_argument("--beta_conj", type=float, default=0.08)
    ap.add_argument("--lr_mult", type=float, default=0.92,
                    help="Calibrated scale on norm_preserving PolarExpress-5 peak LR (0.02 * sqrt(512/D))")
    ap.add_argument("--emb_wd", type=float, default=0.0)
    ap.add_argument("--cd_start", type=float, default=0.72)
    ap.add_argument("--ema_start", type=float, default=0.52)
    ap.add_argument("--swa_start", type=float, default=0.72)
    ap.add_argument("--tracker_every", type=int, default=4)
    ap.add_argument("--no_compile", action="store_true")
    return ap


def main():
    t_wall0 = time.perf_counter()
    args = build_argparser().parse_args()
    os.makedirs(args.out, exist_ok=True)
    clock.init(args.out)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world > 1
    is_smoke = args.smoke_docs > 0

    train_dir = resolve_train_dir(args.data)
    src_tok_path = M.resolve_tokenizer_path()

    sync_dir = os.path.join(args.out, "_setup_sync")
    if rank == 0:
        shutil.rmtree(sync_dir, ignore_errors=True)
        os.makedirs(sync_dir, exist_ok=True)

    setup, meta_scanner = None, None
    fin_m = os.path.join(sync_dir, "manifest.json")
    if rank == 0:
        setup = pre_cuda_fused_setup(
            train_dir=train_dir,
            src_tok_path=src_tok_path,
            out_fallback=args.out,
            vocab_size=int(M.CONFIG["vocab"]),
            sample_docs=args.tok_fit_docs,
            fit_max_mb=args.tok_fit_max_mb,
            seed=args.seed,
            smoke_docs=args.smoke_docs,
        )
        meta_scanner = setup["meta_scanner"]
        manifest = {
            k: setup[k]
            for k in (
                "tmp_dir", "u16_path", "cats_path", "offsets_path", "doc_ta_path",
                "cat_hist_path", "tok_path", "fit_info", "n_docs", "total_tokens",
                "retok_seconds", "setup_seconds",
            )
        }
        tmp_m = fin_m + ".tmp"
        with open(tmp_m, "w") as f:
            json.dump(manifest, f)
        os.replace(tmp_m, fin_m)
    else:
        tw = time.perf_counter()
        while not os.path.isfile(fin_m):
            if time.perf_counter() - tw > 360.0:
                raise TimeoutError("Timed out waiting for rank-0 retokenization manifest")
            time.sleep(0.05)
        with open(fin_m) as f:
            manifest = json.load(f)

    # Initialize CUDA + NCCL strictly AFTER forked workers exit
    is_cuda = torch.cuda.is_available()
    if is_cuda:
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if use_ddp:
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=180))
    else:
        device = torch.device("cpu")
        if use_ddp:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))

    act_dt = torch.bfloat16 if is_cuda else torch.float32
    ctok = setup["ctok"] if setup is not None else M.CopyTikTok.load(manifest["tok_path"])
    tagger = setup["tagger"] if setup is not None else ToolArgsTokenTagger(ctok)

    retok_tmp_dir = manifest["tmp_dir"]
    tokens_mmap = np.memmap(manifest["u16_path"], dtype=np.uint16, mode="r")
    cats_mmap = np.memmap(manifest["cats_path"], dtype=np.uint8, mode="r")
    offsets_1d = np.load(manifest["offsets_path"], mmap_mode="r")
    doc_ta = np.load(manifest["doc_ta_path"], mmap_mode="r")
    n_docs = int(manifest["n_docs"])
    doc_lens = (offsets_1d[1:] - offsets_1d[:-1]).astype(np.int64)

    split_path = os.path.join(sync_dir, "split.npz")
    if rank == 0:
        m_res = meta_scanner.get(timeout=55.0) if meta_scanner is not None else None
        doc_repo, n_repos, is_dup, resolved = m_res if m_res is not None else (None, 0, None, None)
        holdout = build_repo_holdout(n_docs, doc_repo, is_dup, resolved, doc_lens, doc_ta, seed=args.seed)
        sel_plan = compute_selection_plan(offsets_1d, doc_ta, doc_repo, resolved, holdout["keep_train"])
        np.savez(
            split_path,
            keep_prob=sel_plan["keep_prob"],
            valid=sel_plan["valid"],
            val_eval_docs=holdout["val_eval_docs"],
            val_res1_docs=holdout["val_res1_docs"],
            seen_eval_docs=holdout["seen_eval_docs"],
        )
        cat_h = np.load(manifest["cat_hist_path"])
        print(
            f"[setup] docs={n_docs} repos={n_repos} val_repos={holdout['n_val_repos']} "
            f"val_docs={len(holdout['val_eval_docs'])} seen_eval={len(holdout['seen_eval_docs'])} "
            f"tokens={manifest['total_tokens']/1e9:.3f}B ta_synth={int(cat_h[6])/1e6:.1f}M "
            f"ta_copy={int(cat_h[7])/1e6:.1f}M fit={manifest['fit_info']['fit_seconds']}s "
            f"retok={manifest['retok_seconds']}s setup={manifest['setup_seconds']}s "
            f"conj_bij={tagger.conj_stats['n_bij_pairs']}",
            flush=True,
        )
    if use_ddp:
        dist.barrier()
    sp = np.load(split_path)
    plan = {"keep_prob": sp["keep_prob"], "valid": sp["valid"]}
    val_eval_docs = sp["val_eval_docs"]
    val_res1_docs = sp["val_res1_docs"]
    seen_eval_docs = sp["seen_eval_docs"]
    total_train_toks = float(np.sum(doc_lens[plan["valid"]]))

    mcfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=int(manifest["fit_info"]["eot_id"]),
        hidden=int(args.hidden),
        inter=int(args.inter),
        layers=int(args.layers),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        loop_gate_rank=max(8, int(args.hidden) // 32),
        loop_num_passes=int(args.loop_passes),
        is_varloop=(args.varloop_mode != "fixed"),
        use_v0_residual=bool(args.use_v0_residual),
        checkpoint_loop=False,
        checkpoint_loop_p4=False,
        seq_len=int(args.seq_len),
    )
    model = M.InklingVarLoop(mcfg).to(device)
    model.init_weights(args.seed)

    if args.use_surface_emb:
        surf_rows = lexical.surface_rows(ctok.pb, tagger.canon_lut, tuple(ctok.special_tokens.values())).to(device)
        model.set_surface_rows(surf_rows)

    D = int(mcfg["hidden"])
    V = int(mcfg["vocab"])

    # Calibrated norm_preserving PolarExpress-5 peak learning rates (`0.02 * sqrt(512/D) * lr_mult`)
    base_scale = math.sqrt(512.0 / float(D)) * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale

    mtp_cap = min(256, int(args.mtp_cap)) if is_smoke else int(args.mtp_cap)
    mtp_mod: ToolCallMTPAdapter | None = None
    if args.use_mtp and args.mtp_weight > 0.0:
        mtp_mod = ToolCallMTPAdapter(D, eps=float(mcfg["eps"]), cap=mtp_cap).to(device=device, dtype=act_dt)
        mtp_mod.init_weights(args.seed + 99)

    T_final = int(args.seq_len)
    B_final = max(world, (int(args.batch) // world) * world)
    N_glob = T_final * B_final
    N_loc = N_glob // world

    if T_final >= 4096 and (args.max_steps == 0 or args.max_steps >= 6):
        stages = [
            (0.00, 0.16, T_final // 4, B_final * 4),
            (0.16, 0.58, T_final // 2, B_final * 2),
            (0.58, 1.01, T_final, B_final),
        ]
    else:
        stages = [(0.00, 1.01, T_final, B_final)]

    # Exact 9-category base weights:
    # 0=tool_dead, 1=sys, 2=user, 3=think_dead, 4=reply, 5=tc_shell, 6=args_synth, 7=args_copy, 8=copy_src
    base_cat_w = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42], dtype=torch.float32, device=device)
    is_arg_cat = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0], dtype=torch.float32, device=device)

    phi_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    pb_lens_gpu = torch.from_numpy(ctok.pb_lens.astype(np.float64)).to(device=device)

    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=min(N_loc, 8192 if is_cuda else N_loc),
        vocab=V,
        hidden=D,
        device=device,
        world=world,
        alloc_wgrad=True,
    )
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap,
        vocab=V,
        hidden=D,
        device=device,
        world=1,
        alloc_wgrad=False,
    )

    if is_cuda and rank == 0:
        assert CK.verify_dense_bf16_ce(V, D, device), "DenseBF16CE self-test failed"

    def _build_optimizers():
        o = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            momentum=0.95,
            beta1=0.9,
            beta2=0.98,
            muon_beta2=0.95,
            horizon_b2=True,
            eps=1e-20,
            max_grad_norm=1.0,
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
        )
        mo = (
            torch.optim.AdamW(
                mtp_mod.parameters(),
                lr=peak_mtp_lr,
                betas=(0.9, 0.96),
                eps=1e-8,
                weight_decay=0.01,
                fused=is_cuda,
            )
            if mtp_mod is not None
            else None
        )
        return o, mo

    opt, mtp_opt = _build_optimizers()

    def _embed_detached(ids_1d: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model._embed_normed(ids_1d).detach()

    if is_cuda and not args.no_compile:
        M.compile_blocks()
        OZ.compile_optim_helpers()

    pcounts = model.param_counts()
    if rank == 0:
        print(
            f"[model] param_counts={json.dumps(pcounts)} peak_lr={peak_lr:.5f} "
            f"peak_adam_lr={peak_adam_lr:.5f} peak_mtp_lr={peak_mtp_lr:.5f}",
            flush=True,
        )

    # Pre-clock synthetic warmup at peak (T_max, B_max) + 2-tier HBM safety guard
    init_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if mtp_mod is not None else None

    B_max_loc = B_final // world
    T_max = T_final
    warm_passes = (5, 1) if (is_cuda and args.varloop_mode != "fixed") else (int(args.loop_passes), int(args.loop_passes))

    def _run_warmup():
        opt.warmup_compiled_helpers()
        gw = torch.Generator(device=device).manual_seed(args.seed + 777)
        wx = torch.randint(0, V - 16, (B_max_loc, T_max), generator=gw, device=device, dtype=torch.int64)
        wy = torch.randint(0, V - 16, (B_max_loc, T_max), generator=gw, device=device, dtype=torch.int64)
        wc = torch.randint(0, 9, (B_max_loc, T_max), generator=gw, device=device, dtype=torch.uint8)
        for wi, wp in enumerate(warm_passes):
            # Warm both discrete dropout states (0.0 and 0.03) pre-clock so epoch-2 switch has zero Inductor recompile
            if wi == 0:
                model.set_dropout(0.0, 0.0)
            else:
                model.set_dropout(0.015, 0.03)
            opt.zero_grads()
            if mtp_opt is not None:
                mtp_opt.zero_grad(set_to_none=True)
            cu, max_s = M.doc_boundaries(wx, eos_id=int(mcfg["eos_id"]))
            h = model.hidden(wx.reshape(-1), cu, max_seqlen=max_s, num_passes=wp)
            tgt = wy.reshape(-1)
            cf = wc.reshape(-1).long()
            wt = base_cat_w[cf]
            am = is_arg_cat[cf]
            w_mean = wt.sum()
            w_work = dist.all_reduce(w_mean, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None
            stats_w = [torch.zeros((), device=device), torch.zeros((), device=device)]
            hw_list: list = []
            loss = CK.FusedDenseBF16CE.apply(
                h.to(act_dt), opt.head_act, tgt, wt, am, w_mean, w_work, 1.0, ce_ws,
                opt.g_head_sh, hw_list, stats_w, phi_gpu[tgt], float(args.beta_conj), True,
            )
            if mtp_mod is not None:
                loss = loss + float(args.mtp_weight) * mtp_mod.loss(
                    h.view(B_max_loc, T_max, -1), wx, wy, wc, int(mcfg["eos_id"]),
                    _embed_detached, opt.head_act.detach(), mtp_ws,
                )
            loss.backward()
            opt.step(peak_lr * 0.05, peak_adam_lr * 0.05, ce_ws.gW_fp32_pad, hw_list, mom_cd_frac=0.0, num_passes=wp)
            if mtp_mod is not None and mtp_opt is not None:
                if use_ddp and world > 1:
                    for mp_p in mtp_mod.parameters():
                        if mp_p.grad is not None:
                            dist.all_reduce(mp_p.grad, op=dist.ReduceOp.AVG)
                mtp_opt.step()

    tw0 = time.perf_counter()
    peak_gb = 0.0
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        try:
            _run_warmup()
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            if peak_gb > 68.0 and not model.c.get("checkpoint_loop_p4", False):
                if rank == 0:
                    print(f"[warmup] peak_hbm={peak_gb:.2f}GiB > 68GiB -> checkpoint_loop_p4=True", flush=True)
                model.c["checkpoint_loop_p4"] = True
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                _run_warmup()
                peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        except torch.cuda.OutOfMemoryError:
            opt.zero_grads()
            torch.cuda.empty_cache()
            if not model.c.get("checkpoint_loop_p4", False):
                if rank == 0:
                    print("[warmup] OOM at p=5 -> checkpoint_loop_p4=True", flush=True)
                model.c["checkpoint_loop_p4"] = True
                try:
                    torch.cuda.reset_peak_memory_stats(device)
                    _run_warmup()
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                except torch.cuda.OutOfMemoryError:
                    opt.zero_grads()
                    torch.cuda.empty_cache()
                    if rank == 0:
                        print("[warmup] OOM even with checkpoint_loop_p4 -> checkpoint_loop=True", flush=True)
                    model.c["checkpoint_loop"] = True
                    torch.cuda.reset_peak_memory_stats(device)
                    _run_warmup()
                    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

        model.set_dropout(0.0, 0.0)
        model.load_state_dict(init_model_sd)
        opt.reset_from_model()
        if mtp_mod is not None and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            mtp_opt = torch.optim.AdamW(
                mtp_mod.parameters(), lr=peak_mtp_lr, betas=(0.9, 0.96), eps=1e-8, weight_decay=0.01, fused=is_cuda
            )
        torch.cuda.synchronize(device)
    del init_model_sd, init_mtp_sd
    if use_ddp:
        dist.barrier()

    ema_fast = OZ.ShardedSphereTracker(opt, ema_decay=0.985)
    swa_tail = OZ.ShardedSphereTracker(opt, ema_decay=None)

    if rank == 0:
        print(
            f"[warmup] done in {time.perf_counter()-tw0:.2f}s peak_hbm={peak_gb:.2f}GiB "
            f"ckpt_p4={model.c['checkpoint_loop_p4']} ckpt_all={model.c['checkpoint_loop']} "
            f"wall={time.perf_counter()-t_wall0:.2f}s",
            flush=True,
        )

    eval_L = min(32768, max(256 if args.max_steps > 0 else 1024, T_final))
    eval_S = max(128 if args.max_steps > 0 else 512, eval_L // 2)
    val_all_wins = build_eval_windows(val_eval_docs, offsets_1d, seq_len=eval_L, stride=eval_S)
    val_res1_wins = build_eval_windows(val_res1_docs, offsets_1d, seq_len=eval_L, stride=eval_S)
    seen_wins = build_eval_windows(seen_eval_docs, offsets_1d, seq_len=eval_L, stride=eval_S)

    curve_val_wins = val_all_wins[: min(32, len(val_all_wins))]
    curve_res1_wins = val_res1_wins[: min(16, len(val_res1_wins))]
    curve_seen_wins = seen_wins[: min(24, len(seen_wins))]

    resampler = GoldenEpochResampler(offsets_1d=offsets_1d, plan=plan, seed=args.seed)
    cur_stage_idx = 0
    _, _, cur_T, cur_B = stages[0]
    loader = StageLoader(tokens_mmap, cats_mmap, resampler, cur_T, cur_B, rank, world, is_cuda, start_epoch=0)

    train_loop_budget = max(15.0, float(args.target_train_wall) - (time.perf_counter() - t_wall0) - float(args.final_reserve_s))
    t_loop0 = time.perf_counter()

    curve_points = [0.25, 0.50, 0.75]
    next_curve_idx = 0
    curve_records: list[dict] = []

    step, tokens_seen = 0, 0
    pass_hist = collections.Counter()
    stop_flag = torch.zeros(1, dtype=torch.int32, device=device)

    while True:
        elapsed_loop = time.perf_counter() - t_loop0
        if args.max_steps > 0:
            t_frac = min(1.0, step / max(args.max_steps, 1))
            should_stop = int(step >= args.max_steps)
        else:
            t_frac = min(1.0, elapsed_loop / max(train_loop_budget, 1.0))
            should_stop = int(elapsed_loop >= train_loop_budget or (time.perf_counter() - t_wall0) >= (args.target_train_wall - args.final_reserve_s))

        if use_ddp and world > 1:
            stop_flag.fill_(should_stop)
            dist.all_reduce(stop_flag, op=dist.ReduceOp.MAX)
            should_stop = int(stop_flag.item())
        if should_stop:
            break

        if use_ddp and world > 1:
            tf_t = torch.tensor([t_frac], dtype=torch.float32, device=device)
            dist.broadcast(tf_t, src=0)
            t_frac = float(tf_t.item())

        want_stage = cur_stage_idx
        for si, (s0, s1, _, _) in enumerate(stages):
            if s0 <= t_frac < s1:
                want_stage = si
                break
        if want_stage != cur_stage_idx:
            ep_prev = loader.epoch
            loader.stop()
            cur_stage_idx = want_stage
            _, _, cur_T, cur_B = stages[cur_stage_idx]
            loader = StageLoader(tokens_mmap, cats_mmap, resampler, cur_T, cur_B, rank, world, is_cuda, start_epoch=ep_prev)
            if rank == 0:
                print(f"[stage] step={step} t={t_frac:.3f} -> Stage {cur_stage_idx+1} (T={cur_T}, B={cur_B})", flush=True)

        x, y, c, _ = loader.next_batch(device)
        B_loc = x.size(0)

        clock.start()

        approx_ep = tokens_seen / max(total_train_toks, 1.0)
        if approx_ep > 1.35 and t_frac < 0.88:
            model.set_dropout(emb_drop=0.015, mlp_drop=0.03)
        else:
            model.set_dropout(0.0, 0.0)

        if is_smoke and args.max_steps >= 2:
            num_passes = 1 if (step % 2 == 0) else 3
        else:
            num_passes = M.sample_num_passes(
                args.seed, step, t_frac=t_frac, cooldown_start=args.varloop_cd_start,
                mode=args.varloop_mode, fixed_passes=args.loop_passes,
            )
        pass_hist[num_passes] += 1

        lr_mult_cur, mom_cd_cur = wsd_schedule(t_frac, step, cd_start=float(args.cd_start))
        lr_cur = peak_lr * lr_mult_cur
        adam_lr_cur = peak_adam_lr * lr_mult_cur
        if mtp_opt is not None:
            for pg in mtp_opt.param_groups:
                pg["lr"] = peak_mtp_lr * lr_mult_cur

        opt.zero_grads()
        if mtp_opt is not None:
            mtp_opt.zero_grad(set_to_none=True)

        cu, max_s = M.doc_boundaries(x, eos_id=int(mcfg["eos_id"]))
        h = model.hidden(x.reshape(-1), cu, max_seqlen=max_s, num_passes=num_passes)

        tgt = y.reshape(-1)
        cf = c.reshape(-1).long()
        ctx_scale = 1.0 if t_frac < 0.68 else (1.0 - 0.65 * min(1.0, (t_frac - 0.68) / 0.32))
        cur_cat_w = torch.where(is_arg_cat > 0.5, base_cat_w, base_cat_w * ctx_scale)
        wt = cur_cat_w[cf]
        am = is_arg_cat[cf]
        w_mean = wt.sum()
        w_work = dist.all_reduce(w_mean, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

        beta_cur = float(args.beta_conj) * (1.0 - 0.6 * max(0.0, (t_frac - 0.72) / 0.28))
        args_stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
        head_works: list = []

        ce_loss = CK.FusedDenseBF16CE.apply(
            h.to(act_dt),
            opt.head_act,
            tgt,
            wt,
            am,
            w_mean,
            w_work,
            1.0,
            ce_ws,
            opt.g_head_sh,
            head_works,
            args_stats,
            phi_gpu[tgt],
            beta_cur,
            True,
        )

        total_loss = ce_loss
        mtp_t = ce_loss.new_zeros(())
        if mtp_mod is not None and t_frac < 0.86:
            mtp_w = float(args.mtp_weight) * (1.0 if t_frac < 0.50 else max(0.0, 1.0 - (t_frac - 0.50) / 0.36))
            if mtp_w > 1e-5:
                mtp_l = mtp_mod.loss(
                    h.view(B_loc, cur_T, -1), x, y, c, int(mcfg["eos_id"]),
                    _embed_detached, opt.head_act.detach(), mtp_ws,
                )
                total_loss = total_loss + mtp_w * mtp_l
                mtp_t = mtp_l.detach()

        total_loss.backward()

        opt_stats = opt.step(
            lr_cur,
            adam_lr_cur,
            ce_ws.gW_fp32_pad,
            head_works,
            mom_cd_frac=mom_cd_cur,
            batch_mult=1.0,
            num_passes=num_passes,
        )
        gnorm = float(opt_stats["gnorm_muon"].item())
        if mtp_mod is not None and mtp_opt is not None and t_frac < 0.86:
            if use_ddp and world > 1:
                for mp_p in mtp_mod.parameters():
                    if mp_p.grad is not None:
                        dist.all_reduce(mp_p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(mtp_mod.parameters(), 1.0)
            mtp_opt.step()

        every_t = max(1, int(args.tracker_every))
        if (t_frac >= float(args.ema_start) or is_smoke) and ((step + 1) % every_t == 0 or is_smoke):
            ema_fast.update(opt)
        if (t_frac >= float(args.swa_start) or is_smoke) and ((step + 1) % every_t == 0 or is_smoke):
            swa_tail.update(opt)

        go = clock.stop()
        step += 1
        tokens_seen += N_glob

        if step == 1 or step % 25 == 0:
            s_vec = torch.stack([args_stats[0].float(), args_stats[1].float(), ce_loss.detach().float(), mtp_t.float()])
            if use_ddp and world > 1:
                dist.all_reduce(s_vec, op=dist.ReduceOp.SUM)
            if rank == 0:
                ta_nll = float(s_vec[0].item() / max(s_vec[1].item(), 1.0))
                ce_avg = float(s_vec[2].item()) / world
                mtp_avg = float(s_vec[3].item()) / world
                tok_s = tokens_seen / max(clock.total(), 1e-3)
                print(
                    f"[step {step:5d}] t={t_frac:.3f} wall={time.perf_counter()-t_wall0:6.1f}s "
                    f"clk={clock.total():6.1f}s T={cur_T} p={num_passes} lr={lr_cur:.5f} "
                    f"loss={ce_avg:.4f} ta_ce={ta_nll:.4f} mtp={mtp_avg:.3f} gnorm={gnorm:.3f} "
                    f"tok={tokens_seen/1e6:.1f}M ({tok_s/1e3:.1f}k/s) ema={ema_fast.n_samples} swa={swa_tail.n_samples}",
                    flush=True,
                )

        if args.max_steps == 0 and next_curve_idx < len(curve_points) and t_frac >= curve_points[next_curve_idx]:
            cp = curve_points[next_curve_idx]
            next_curve_idx += 1
            model.set_dropout(0.0, 0.0)
            tev = time.perf_counter()
            u_all = eval_windows_bpb(model, curve_val_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, W_override=opt.head_act, passes=int(args.loop_passes))
            u_r1 = eval_windows_bpb(model, curve_res1_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, W_override=opt.head_act, passes=int(args.loop_passes))
            s_tr = eval_windows_bpb(model, curve_seen_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, W_override=opt.head_act, passes=int(args.loop_passes))
            rec = {
                "frac": cp,
                "step": step,
                "tokens_seen": tokens_seen,
                "approx_epochs": round(tokens_seen / max(total_train_toks, 1.0), 3),
                "train_clock_s": round(clock.total(), 2),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
                "seen_train_bpb": round(s_tr[1.0][0], 5),
                "unseen_all_bpb": round(u_all[1.0][0], 5),
                "unseen_res1_bpb": round(u_r1[1.0][0], 5),
                "mem_gap_bpb": round(u_all[1.0][0] - s_tr[1.0][0], 5),
                "eval_s": round(time.perf_counter() - tev, 2),
            }
            curve_records.append(rec)
            if rank == 0:
                print(f"[curve] {json.dumps(rec)}", flush=True)

        if not go:
            break

    loader.stop()
    if meta_scanner is not None:
        meta_scanner.close()
    model.set_dropout(0.0, 0.0)

    # ------------------------------------------------------------------
    # Weight-Candidate Selection (Unfolded) -> Fold SurfaceEmbedding -> Readout Calibration
    # ------------------------------------------------------------------
    opt.sync_fp32_to_model()
    ref_live = OZ.ShardedSphereTracker(opt, ema_decay=None)
    ref_live.update(opt)

    cal_deadline = t_wall0 + float(args.target_train_wall) if args.max_steps == 0 else (time.perf_counter() + 120.0)
    cal_wins = val_all_wins[: min(72, len(val_all_wins))] if args.max_steps == 0 else val_all_wins[-min(2, len(val_all_wins)):]

    def _has_cal_time(margin_s: float) -> bool:
        ok = 1 if (time.perf_counter() + margin_s < cal_deadline) else 0
        if use_ddp and world > 1:
            flag = torch.tensor([ok], dtype=torch.int32, device=device)
            dist.broadcast(flag, src=0)
            ok = int(flag.item())
        return bool(ok)

    weight_cands: list[tuple[str, OZ.ShardedSphereTracker, OZ.ShardedSphereTracker | None, float]] = [
        ("live", ref_live, None, 0.0),
    ]
    if swa_tail.n_samples >= 2 or (is_smoke and swa_tail.n_samples >= 1):
        weight_cands.append(("swa_tail", swa_tail, None, 0.0))
    if ema_fast.n_samples >= 2 or (is_smoke and ema_fast.n_samples >= 1):
        weight_cands.append(("ema_fast", ema_fast, None, 0.0))
    if (swa_tail.n_samples >= 2 and ema_fast.n_samples >= 2) or (is_smoke and swa_tail.n_samples >= 1 and ema_fast.n_samples >= 1):
        weight_cands.append(("swa50_ema50", swa_tail, ema_fast, 0.50))

    weight_scores: dict[str, float] = {}
    best_w_spec = weight_cands[0]
    best_w_bpb = 1e9

    # Keep `model.surface_rows` active while comparing candidates because `apply_to_model`
    # restores unfolded `embed.weight` from `adam_params`!
    for w_name, trk_a, trk_b, bw in weight_cands:
        if w_name != "live" and not _has_cal_time(2.5):
            break
        trk_a.apply_to_model(opt, ref_live, other=trk_b, other_weight=bw)
        res_w = eval_windows_bpb(
            model, cal_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp,
            W_override=opt.head_act, passes=int(args.loop_passes),
        )
        bv = res_w[1.0][0]
        weight_scores[w_name] = round(bv, 5)
        if bv < best_w_bpb - 1e-6:
            best_w_bpb = bv
            best_w_spec = (w_name, trk_a, trk_b, bw)

    best_w_name, win_a, win_b, win_bw = best_w_spec
    win_a.apply_to_model(opt, ref_live, other=win_b, other_weight=win_bw)

    if rank == 0:
        print(f"[weight_select] winner={best_w_name} scores={json.dumps(weight_scores)} ema_n={ema_fast.n_samples} swa_n={swa_tail.n_samples}", flush=True)

    # NOW fold SurfaceEmbedding cleanly into the winning `model.embed.weight`!
    model.fold_surface_rows()

    temps_grid = (0.96, 1.00, 1.04)
    cal_table: list[dict] = []
    for p_cand in (3, 4, 5):
        if not _has_cal_time(2.0):
            break
        rp = eval_windows_bpb(model, cal_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, passes=p_cand, temps=temps_grid)
        for tm, (bv, nb) in rp.items():
            cal_table.append({"mode": "single", "passes": p_cand, "temp": tm, "bpb": bv, "bytes": nb})

    if _has_cal_time(2.5):
        for wl in (0.50, 0.65):
            if not _has_cal_time(2.0):
                break
            rb = eval_windows_bpb(model, cal_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, blend_pair=(3, 5, wl), temps=temps_grid)
            for tm, (bv, nb) in rb.items():
                cal_table.append({"mode": "blend", "p_early": 3, "p_late": 5, "w_late": wl, "temp": tm, "bpb": bv, "bytes": nb})

    allow_heavy_eval = float(args.target_train_wall) > 1200.0
    eligible = [r for r in cal_table if (allow_heavy_eval or (r["mode"] == "single" and int(r["passes"]) <= 4))]
    if not eligible:
        eligible = [{"mode": "single", "passes": int(args.loop_passes), "temp": 1.0, "bpb": best_w_bpb, "bytes": 0.0}]

    best_row = min(eligible, key=lambda r: r["bpb"])
    if best_row["mode"] == "blend":
        eval_cfg = {
            "mode": "blend",
            "p_early": int(best_row["p_early"]),
            "p_late": int(best_row["p_late"]),
            "w_late": float(best_row["w_late"]),
            "temp": float(best_row["temp"]),
        }
    else:
        eval_cfg = {"mode": "single", "passes": int(best_row["passes"]), "temp": float(best_row["temp"])}
    final_unseen_bpb = float(best_row["bpb"])

    if _has_cal_time(1.5):
        bp_arg = (eval_cfg["p_early"], eval_cfg["p_late"], eval_cfg["w_late"]) if eval_cfg["mode"] == "blend" else None
        p_arg = int(eval_cfg.get("passes", args.loop_passes))
        s_fin = eval_windows_bpb(model, curve_seen_wins[: min(8, len(curve_seen_wins))] if args.max_steps > 0 else curve_seen_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, passes=p_arg, blend_pair=bp_arg, temps=(eval_cfg["temp"],))
        r1_fin = eval_windows_bpb(model, curve_res1_wins[: min(8, len(curve_res1_wins))] if args.max_steps > 0 else curve_res1_wins, tokens_mmap, cats_mmap, pb_lens_gpu, device, rank, world, use_ddp, passes=p_arg, blend_pair=bp_arg, temps=(eval_cfg["temp"],))
        seen_fin_bpb = s_fin[eval_cfg["temp"]][0]
        res1_fin_bpb = r1_fin[eval_cfg["temp"]][0]
    else:
        seen_fin_bpb = curve_records[-1]["seen_train_bpb"] if curve_records else final_unseen_bpb
        res1_fin_bpb = curve_records[-1]["unseen_res1_bpb"] if curve_records else final_unseen_bpb

    final_curve = {
        "frac": 1.0,
        "step": step,
        "tokens_seen": tokens_seen,
        "approx_epochs": round(tokens_seen / max(total_train_toks, 1.0), 3),
        "train_clock_s": round(clock.total(), 2),
        "wall_s": round(time.perf_counter() - t_wall0, 2),
        "best_weight": best_w_name,
        "weight_scores": weight_scores,
        "seen_train_bpb": round(seen_fin_bpb, 5),
        "unseen_all_bpb": round(final_unseen_bpb, 5),
        "unseen_res1_bpb": round(res1_fin_bpb, 5),
        "mem_gap_bpb": round(final_unseen_bpb - seen_fin_bpb, 5),
        "eval_cfg": eval_cfg,
    }
    curve_records.append(final_curve)

    if rank == 0:
        print(f"[readout_cal] table={json.dumps(cal_table)}", flush=True)
        print(f"[readout_cal] selected={json.dumps(eval_cfg)} final_curve={json.dumps(final_curve)}", flush=True)

    if is_cuda:
        torch.cuda.synchronize(device)
    if use_ddp:
        dist.barrier()
        dist.destroy_process_group()

    del tokens_mmap, cats_mmap, offsets_1d, doc_ta

    if rank == 0:
        save_cfg = dict(mcfg)
        if eval_cfg["mode"] == "single":
            save_cfg["loop_num_passes"] = int(eval_cfg["passes"])

        sd_out = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
        torch.save(sd_out, os.path.join(args.out, "model.pt"))
        ctok.save(os.path.join(args.out, "custom_tok.json"))

        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump({"model": save_cfg, "eval_cfg": eval_cfg, "param_counts": pcounts}, f, indent=2)
        with open(os.path.join(args.out, "curve_eval.jsonl"), "w") as f:
            for rec in curve_records:
                f.write(json.dumps(rec) + "\n")

        summary = {
            "step": step,
            "tokens_seen": tokens_seen,
            "approx_epochs": round(tokens_seen / max(total_train_toks, 1.0), 3),
            "train_clock_seconds": round(clock.total(), 2),
            "wall_seconds": round(time.perf_counter() - t_wall0, 2),
            "pass_hist": {str(k): int(v) for k, v in sorted(pass_hist.items())},
            "best_weight": best_w_name,
            "weight_scores": weight_scores,
            "ema_snapshots": ema_fast.n_samples,
            "swa_snapshots": swa_tail.n_samples,
            "eval_cfg": eval_cfg,
            "cal_table": cal_table,
            "curve_records": curve_records,
            "param_counts": pcounts,
            "fit_info": manifest["fit_info"],
        }
        with open(os.path.join(args.out, "train_summary.json"), "w") as f:
            json.dump(summary, f, indent=2)

        shutil.rmtree(sync_dir, ignore_errors=True)
        shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        print(
            f"[done] saved {args.out}/model.pt + custom_tok.json step={step} "
            f"tokens={tokens_seen/1e6:.1f}M wall={time.perf_counter()-t_wall0:.2f}s unseen_bpb={final_unseen_bpb:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
