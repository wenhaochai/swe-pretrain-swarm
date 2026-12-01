"""CopyFormer-MoE-428M + End-to-End `SuffixCopyGate` + `TF-MTP-2` 32K-Native Trainer (`sr-42/exp02`):
  - Fast Repo-Stratified `IsoHomoCopyTikTok` (V=32,768) + Fused Parallel Retok & 9-Category Pretag
  - Sparse Fine-Grained SwiGLU MoE (1 Shared + 8 Routed, Top-2) with DeepSeek-V3 Aux-Loss-Free Load Balancing
  - End-to-End Strictly Causal Transducer-Suffix Copy Head (`SuffixCopyGate`) fused into 396-CTA `FusedDenseBF16CE`
  - Auxiliary `TF-MTP-2` 2-step lookahead supervision on `tool_args` tokens (zero inference latency)
  - Per-Row Global Squared-Gradient EMA (`tta_rms.pt`) for Full-Model Causal KV-Cached Dynamic Evaluation
  - 8-GPU Parallel Holdout Calibration on 16 Unseen-Repo `/data/train` Sessions (Static vs Cache vs Full-Model TTA)
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import hashlib
import json
import math
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import model as M
import optim as OPT

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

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


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # Architecture (`CopyFormer-MoE-428M`)
    ap.add_argument("--hidden", type=int, default=768)
    ap.add_argument("--inter_shared", type=int, default=768)
    ap.add_argument("--inter_exp", type=int, default=1024)
    ap.add_argument("--num_experts", type=int, default=8)
    ap.add_argument("--top_k", type=int, default=2)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--kv_heads", type=int, default=12)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--stage1_seq", type=int, default=16384)
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=500000.0)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--atom_init", type=float, default=0.25)
    ap.add_argument("--use_suffix_copy", type=int, default=1)
    ap.add_argument("--copy_bias_cap", type=float, default=24.0)
    ap.add_argument("--copy_drop_prob", type=float, default=0.05)
    ap.add_argument("--mtp2_weight", type=float, default=0.15)
    ap.add_argument("--moe_bias_gamma", type=float, default=0.002)
    # Training budget & schedule
    ap.add_argument("--train_seconds", type=float, default=480.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--stage1_frac", type=float, default=0.20)
    ap.add_argument("--stage2_frac", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--lr_muon", type=float, default=0.020)
    ap.add_argument("--lr_head", type=float, default=0.014)
    ap.add_argument("--lr_adam", type=float, default=0.010)
    ap.add_argument("--min_lr_frac", type=float, default=0.02)
    ap.add_argument("--sde_exp", type=float, default=0.35)
    # Tokenizer & preprocessing
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=32.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    # Data weighting
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    # 9-Category loss weights + HomoConj-CE
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.30)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    # Holdout TTA + Cache calibration
    ap.add_argument("--holdout_docs", type=int, default=16)
    ap.add_argument("--calibrate_tta", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--prefetch_workers", type=int, default=2)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


# --------------------------------------------------------------------------- Async Metadata Scanner
_META_WORKER_CODE = r"""
import re, sys, time, zlib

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
    n = len(chunk)
    while pos < n:
        if need_hdr:
            nl = chunk.find(b"\n", pos)
            if nl >= 0:
                seg = chunk[pos:nl]
                if len(hdr_buf) < 1024:
                    hdr_buf.extend(seg[:1024 - len(hdr_buf)])
                if hdr_buf:
                    emit_hdr(bytes(hdr_buf))
                hdr_buf.clear()
                pos = nl + 1
                need_hdr = True
            else:
                take = min(1024 - len(hdr_buf), n - pos)
                if take > 0:
                    hdr_buf.extend(chunk[pos:pos + take])
                pos = n
                if len(hdr_buf) >= 1024:
                    emit_hdr(bytes(hdr_buf))
                    hdr_buf.clear()
                    need_hdr = False
        else:
            nl = chunk.find(b"\n", pos)
            if nl >= 0:
                pos = nl + 1
                need_hdr = True
            else:
                pos = n
if need_hdr and hdr_buf:
    emit_hdr(bytes(hdr_buf))

with open(out_path, "w", encoding="utf-8") as f:
    f.writelines(rows)
"""


class AsyncMetadataLoader:
    def __init__(self, split_dir: str, expected_n: int, timeout_s: float = 90.0):
        self.split_dir = split_dir
        self.expected_n = int(expected_n)
        self.timeout_s = float(timeout_s)
        self._proc = None
        self._tmp_path = None
        self._t0 = time.perf_counter()
        src = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(split_dir, fn)
            if os.path.isfile(p):
                src = p
                break
        if src is not None and self.expected_n > 0:
            fd, self._tmp_path = tempfile.mkstemp(prefix="nanotb_meta_", suffix=".tsv")
            os.close(fd)
            self._proc = subprocess.Popen(
                [sys.executable, "-c", _META_WORKER_CODE, src, self._tmp_path, str(self.timeout_s)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

    def join(self):
        if self._proc is None:
            return None, time.perf_counter() - self._t0, "no_source"
        try:
            rem = max(1.0, self.timeout_s - (time.perf_counter() - self._t0) + 2.0)
            try:
                _, _ = self._proc.communicate(timeout=rem)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
                return None, time.perf_counter() - self._t0, "timeout"
            if self._proc.returncode != 0:
                return None, time.perf_counter() - self._t0, f"rc={self._proc.returncode}"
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
                return None, time.perf_counter() - self._t0, f"mismatch:{n_read}!={self.expected_n}"
            return (res_arr, repos, insts), time.perf_counter() - self._t0, None
        finally:
            if self._tmp_path and os.path.exists(self._tmp_path):
                try:
                    os.unlink(self._tmp_path)
                except OSError:
                    pass


# --------------------------------------------------------------------------- Source Decoder & BPE Fit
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


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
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
    return int.from_bytes(hashlib.blake2b(c.most_common(1)[0][0].encode("utf-8"), digest_size=8).digest(), "little") & 0x7FFFFFFFFFFFFFFF


def fit_copy_tokenizer(src_toks, src_offs, src_dec: SourceDecoder, args, exclude_set=None) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(args.tok_fit_docs)))
    rng = np.random.default_rng(args.seed + 1337)
    raw_budget = int(max(4.0, float(args.tok_fit_max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(args.tok_fit_tc_frac))))
    sl_toks = max(512, int(args.tok_fit_slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts, overflow = [], []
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
    chunks.extend(tc_spans)

    n_bpe = max(256, int(args.target_vocab) - len(specials))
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

    vocab_size = min(max(int(args.target_vocab), nxt), 65535)
    if nxt < int(args.target_vocab):
        vocab_size = min(int(args.target_vocab), ((nxt + 127) // 128) * 128)

    ctok = M.CopyTikTok(
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
    return ctok


# --------------------------------------------------------------------------- 9-Category Tagger & Fused Parallel Retok+Pretag
class ToolArgsTokenTagger:
    """9-category escape-aware prequential + hindsight copy-source classifier (categories 0..8)."""

    def __init__(self, tok: M.CopyTikTok):
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, raw_to_esc, conj_stats = M.build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.raw_to_esc = raw_to_esc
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

    def tag_session(self, ids_arr: np.ndarray, has_eos: bool) -> np.ndarray:
        L = len(ids_arr)
        if L == 0:
            return np.zeros(0, dtype=np.uint8)
        ids_no_eos = ids_arr[:-1] if has_eos else ids_arr
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(L, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(L, 6, dtype=np.uint8)

        full_cat = np.zeros(L, dtype=np.uint8)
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

        # Escape-aware transducer-canonicalized prequential split (6=synth vs 7=copy) + hindsight copy_src (8)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64].astype(np.int64)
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
                vqc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_mask[vqc] = True
                src_mask[vqc + 1] = True
            cs = full_cat[:n_ids]
            cs[src_mask & ((cs == 0) | (cs == 3))] = 8
        return full_cat


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_cfmoe_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_cfmoe_")


def retok_and_pretag_fused(src_toks, src_offs, src_dec: SourceDecoder, ctok: M.CopyTikTok,
                           tagger: ToolArgsTokenTagger, args, rank: int, world: int, use_ddp: bool):
    """Fused single-pass parallel retokenization + 9-category tagging across all ranks."""
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(64, args.max_steps * 8))
        else:
            n_use = n_total
        est_bytes = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 3.0) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_bytes, args.out)
        meta = [tmp_dir, int(n_use)]
    else:
        meta = [None, 0]
    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use = meta[0], int(meta[1])

    doc_indices = np.arange(n_use, dtype=np.int64)
    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]

    tok_shard = os.path.join(tmp_dir, f"tok_{rank}.u16")
    cat_shard = os.path.join(tmp_dir, f"cat_{rank}.u8")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    with open(tok_shard, "wb") as f_t, open(cat_shard, "wb") as f_c:
        for i0 in range(0, len(my_docs), bs_enc):
            batch_idx = my_docs[i0:i0 + bs_enc]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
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
                t_parts.append(arr)
                c_parts.append(tagger.tag_session(arr, has_eos=he))
                my_lens.append(n_i)
            if t_parts:
                f_t.write(np.concatenate(t_parts).tobytes())
                f_c.write(np.concatenate(c_parts).tobytes())

    if use_ddp:
        all_lens = [None] * world
        dist.all_gather_object(all_lens, my_lens)
    else:
        all_lens = [my_lens]

    shard_toks = [int(sum(ls)) for ls in all_lens]
    total_toks = sum(shard_toks)
    tok_merged = os.path.join(tmp_dir, "merged.u16")
    cat_merged = os.path.join(tmp_dir, "merged.u8")

    if rank == 0:
        with open(tok_merged, "wb") as f_m:
            f_m.truncate(total_toks * 2)
        with open(cat_merged, "wb") as f_m:
            f_m.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    tok_off = sum(shard_toks[:rank])
    if shard_toks[rank] > 0:
        for src_p, dst_p, off_b in (
            (tok_shard, tok_merged, tok_off * 2),
            (cat_shard, cat_merged, tok_off),
        ):
            fd_out = os.open(dst_p, os.O_WRONLY)
            try:
                with open(src_p, "rb") as f_in:
                    cur = off_b
                    while True:
                        buf = f_in.read(16 << 20)
                        if not buf:
                            break
                        os.pwrite(fd_out, buf, cur)
                        cur += len(buf)
            finally:
                os.close(fd_out)
    for p in (tok_shard, cat_shard):
        try:
            os.unlink(p)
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
    offs = np.stack([starts, ends], axis=1)
    toks_mm = np.memmap(tok_merged, dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mm = np.memmap(cat_merged, dtype=np.uint8, mode="r", shape=(total_toks,))
    return toks_mm, cats_mm, offs, doc_indices, tmp_dir, round(time.perf_counter() - t0, 2)


# --------------------------------------------------------------------------- Document Sampling & Window Packing
def build_doc_weights_and_holdout(n_docs: int, offs: np.ndarray, meta_res, args):
    """Selects 16 unseen-repo holdout sessions from `/data/train` and computes sampling probabilities."""
    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    rng = np.random.default_rng(args.seed + 777)

    if meta_res is not None:
        res_arr, repos, insts = meta_res
    else:
        res_arr = np.full(n_docs, -1, dtype=np.int8)
        repos = [""] * n_docs
        insts = [""] * n_docs

    n_hold = min(int(args.holdout_docs), max(1, n_docs // 20))
    holdout_docs = []
    holdout_repos = set()
    cand = np.arange(n_docs)
    rng.shuffle(cand)
    for idx in cand:
        idx = int(idx)
        if len(holdout_docs) >= n_hold:
            break
        if lens[idx] < 2048:
            continue
        rk = repos[idx]
        if (res_arr[idx] == 1 or (res_arr == 1).sum() == 0) and (not rk or rk not in holdout_repos):
            holdout_docs.append(idx)
            if rk:
                holdout_repos.add(rk)
    if len(holdout_docs) < n_hold:
        for idx in cand:
            idx = int(idx)
            if len(holdout_docs) >= n_hold:
                break
            if idx not in holdout_docs and lens[idx] >= 64:
                holdout_docs.append(idx)

    holdout_set = set(holdout_docs)
    train_mask = np.ones(n_docs, dtype=bool)
    for idx in range(n_docs):
        if idx in holdout_set or (repos[idx] and repos[idx] in holdout_repos) or lens[idx] < 16:
            train_mask[idx] = False
    if train_mask.sum() < max(8, n_docs // 4):
        train_mask[:] = True
        for idx in holdout_set:
            train_mask[idx] = False

    repo_cnt = collections.Counter(repos[i] for i in range(n_docs) if train_mask[i] and repos[i])
    inst_cnt = collections.Counter(insts[i] for i in range(n_docs) if train_mask[i] and insts[i])
    w = np.zeros(n_docs, dtype=np.float64)
    for i in range(n_docs):
        if not train_mask[i]:
            continue
        wi = 1.0
        if res_arr[i] == 0:
            wi *= float(args.res0_rel)
        rk = repos[i]
        if rk and repo_cnt[rk] > 1:
            wi *= float(repo_cnt[rk]) ** (-float(args.repo_alpha))
        ik = insts[i]
        if ik and inst_cnt[ik] > 1:
            wi *= (1.0 / inst_cnt[ik]) + float(args.dup_rel) * (1.0 - 1.0 / inst_cnt[ik])
        w[i] = wi
    w_sum = w.sum()
    probs = (w / w_sum) if w_sum > 0 else np.full(n_docs, 1.0 / max(1, n_docs))
    return probs, holdout_docs, int((~train_mask).sum())


class PackedBatchSampler:
    """Packs variable-length coding-agent sessions into exact `seq_len` windows with EOS doc isolation
    and computes strictly causal transducer-suffix features (`copy_ids`, `copy_feats`) on CPU threads.
    """

    def __init__(self, toks: np.ndarray, cats: np.ndarray, offs: np.ndarray, probs: np.ndarray,
                 eos_id: int, bos_id: int, role_tbl: dict, canon_lut: np.ndarray, raw_to_esc: np.ndarray,
                 use_suffix_copy: bool, seed: int, rank: int, worker_id: int = 0):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.probs = probs
        self.eos_id = int(eos_id)
        self.bos_id = int(bos_id)
        self.role_tbl = role_tbl
        self.canon_lut = canon_lut
        self.raw_to_esc = raw_to_esc
        self.use_suffix_copy = bool(use_suffix_copy)
        self.n_docs = len(offs)
        self.rng = np.random.default_rng(seed + 10007 * (rank + 1) + 997 * (worker_id + 1))

    def next_window(self, seq_len: int):
        need = seq_len + 1
        x_buf = np.empty(need, dtype=np.int64)
        c_buf = np.empty(need, dtype=np.uint8)
        pos = 0
        while pos < need:
            doc_i = int(self.rng.choice(self.n_docs, p=self.probs))
            slo, shi = int(self.offs[doc_i, 0]), int(self.offs[doc_i, 1])
            L = shi - slo
            if L <= 1:
                continue
            rem = need - pos
            if pos == 0 and L > need:
                if self.rng.random() < 0.25:
                    st = 0
                else:
                    st = int(self.rng.integers(0, L - need + 1))
                x_buf[:] = self.toks[slo + st:slo + st + need]
                c_buf[:] = self.cats[slo + st:slo + st + need]
                pos = need
            else:
                take = min(L, rem)
                x_buf[pos:pos + take] = self.toks[slo:slo + take]
                c_buf[pos:pos + take] = self.cats[slo:slo + take]
                pos += take
        ids_in = x_buf[:-1]
        tgt = x_buf[1:]
        cat_tgt = c_buf[1:]
        is_cross = ids_in == self.eos_id
        cu, mx, pos_ids, doc_keep = M.doc_boundaries_and_pos_np(ids_in[None, :], eos_id=self.eos_id)

        if self.use_suffix_copy:
            _, _, state_after = M.compute_causal_role_and_reset(ids_in.tolist(), self.role_tbl)
            copy_ids, copy_feats = M.causal_suffix_match_np(
                ids_in, self.canon_lut, self.raw_to_esc, state_after,
                eos_id=self.eos_id, bos_id=self.bos_id,
            )
        else:
            copy_ids, copy_feats = None, None
        return ids_in, tgt, cat_tgt, is_cross, cu, mx, pos_ids, doc_keep, copy_ids, copy_feats


class MultiPrefetcher:
    """Multi-threaded background prefetcher hiding CPU suffix matching behind GPU steps."""

    def __init__(self, samplers: list, seq_len_fn):
        self.samplers = samplers
        self.seq_len_fn = seq_len_fn
        self.q = queue.Queue(maxsize=max(4, len(samplers) * 3))
        self.stop_ev = threading.Event()
        self.threads = []
        for smp in samplers:
            t = threading.Thread(target=self._run, args=(smp,), daemon=True)
            t.start()
            self.threads.append(t)

    def _run(self, smp: PackedBatchSampler):
        while not self.stop_ev.is_set():
            sl = int(self.seq_len_fn())
            item = smp.next_window(sl)
            while not self.stop_ev.is_set():
                try:
                    self.q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def get(self, want_seq_len: int):
        while True:
            item = self.q.get()
            if len(item[0]) == want_seq_len:
                return item

    def close(self):
        self.stop_ev.set()
        try:
            while not self.q.empty():
                self.q.get_nowait()
        except Exception:
            pass


# --------------------------------------------------------------------------- Auxiliary TF-MTP-2 Head (Train-Only)
class MTP2Head(nn.Module):
    """Lightweight 2-step teacher-forcing MTP projection on tool_args tokens (zero inference latency)."""

    def __init__(self, D: int, eps: float = 1e-5):
        super().__init__()
        self.eps = float(eps)
        self.h_norm = nn.Parameter(torch.ones(D))
        self.e_norm = nn.Parameter(torch.ones(D))
        self.fc1 = nn.Linear(2 * D, D, bias=False)
        self.fc2 = nn.Linear(D, D, bias=False)

    @torch.no_grad()
    def init_weights(self, seed: int):
        dev = self.fc1.weight.device
        g = torch.Generator(device=dev).manual_seed(seed + 4242)
        D = self.fc1.weight.shape[0]
        for lin, fan in ((self.fc1, 2 * D), (self.fc2, D)):
            t = torch.empty(lin.weight.shape, device=dev, dtype=torch.float32)
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            lin.weight.copy_(t * (0.5 / math.sqrt(fan)))
        self.h_norm.fill_(1.0)
        self.e_norm.fill_(1.0)

    def forward(self, h_sel: torch.Tensor, e_next_sel: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        hn = M.rms_norm(h_sel, self.h_norm, self.eps)
        en = M.rms_norm(e_next_sel.to(dt), self.e_norm, self.eps)
        z = F.silu(F.linear(torch.cat([hn, en], dim=-1), self.fc1.weight.to(dt)))
        return F.linear(z, self.fc2.weight.to(dt))


# --------------------------------------------------------------------------- Holdout Calibration (Exact 32K Strided BPB)
@torch.no_grad()
def eval_holdout_tool_args_bpb(m_obj: M._M, docs_data: list, device: torch.device,
                               world: int, use_ddp: bool):
    """Exact 32K strided `tool_args` BPB using `nanotb.bpb.token_bits` (100% parity with judge)."""
    from nanotb.bpb import token_bits as _nanotb_token_bits
    t0 = time.perf_counter()
    tot_bits = 0.0
    tot_bytes = 0
    max_w = int(m_obj.context)

    for ids_list, mask_arr, n_bytes in docs_data:
        n = len(ids_list)
        if n <= 1 or n_bytes <= 0:
            continue
        tok_bits = _nanotb_token_bits(m_obj, ids_list, device, max_window=max_w)
        sel = tok_bits[mask_arr]
        tot_bits += float(np.nansum(sel))
        tot_bytes += int(n_bytes)

    elapsed = time.perf_counter() - t0
    if use_ddp:
        vec = torch.tensor([tot_bits, float(tot_bytes), elapsed], dtype=torch.float64, device=device)
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
        tot_bits, tot_bytes, tot_el = float(vec[0].item()), int(vec[1].item()), float(vec[2].item()) / world
    else:
        tot_el = elapsed
    bpb = tot_bits / max(1, tot_bytes)
    return bpb, tot_el


def prepare_holdout_docs(toks_mm, offs, holdout_docs, ctok: M.CopyTikTok, eos_id: int, rank: int, world: int):
    """Decodes this rank's slice of holdout docs and builds exact `tool_args` token masks matching `nanotb.score`."""
    my_indices = holdout_docs[rank::world]
    docs_data = []
    for doc_i in my_indices:
        slo, shi = int(offs[doc_i, 0]), int(offs[doc_i, 1])
        has_eos = (shi > slo) and (int(toks_mm[shi - 1]) == eos_id)
        ids_arr = toks_mm[slo:shi - int(has_eos)]
        ids_list = ids_arr.tolist()
        if len(ids_list) <= 2:
            continue
        text = ctok.decode(ids_list)
        asst = assistant_spans(text)
        tcalls = tool_call_spans(text, asst)
        spans = tool_args_spans(text, tcalls)
        n_bytes = span_bytes(text, spans)
        if n_bytes <= 0:
            continue
        char_offs = ctok.token_offsets(text)
        if len(char_offs) != len(ids_list):
            # Re-encode decoded text so ids & offsets align 1-to-1 identically to nanotb.score
            ids_list = ctok.encode(text)
            char_offs = ctok.token_offsets(text)
        offs_np = np.asarray(char_offs, dtype=np.int64)
        mask = model_output_mask(text, offs_np, spans)
        if int(mask.sum()) == 0:
            continue
        docs_data.append((ids_list, mask, int(n_bytes)))
    return docs_data


# --------------------------------------------------------------------------- Main
def main():
    args = parse()
    t_wall0 = time.perf_counter()

    use_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
        rank = dist.get_rank()
        world = dist.get_world_size()
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
    else:
        rank, world, local_rank = 0, 1, 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    os.makedirs(args.out, exist_ok=True)
    train_dir = os.path.join(args.data, "train")
    src_tok_path = M.resolve_tokenizer_path(None, args.data)
    src_toks = np.memmap(os.path.join(train_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    src_offs = np.load(os.path.join(train_dir, "offsets.npy"))
    n_src_docs = len(src_offs)

    if rank == 0:
        print(f"[exp02] CopyFormer-MoE start: world={world} dev={device} src_docs={n_src_docs} seed={args.seed}", flush=True)

    meta_loader = AsyncMetadataLoader(train_dir, n_src_docs, timeout_s=args.meta_timeout_s) if rank == 0 else None
    src_dec = SourceDecoder(src_tok_path)

    # 1) Fit IsoHomoCopyTikTok on rank 0, save to out_dir/copy_tiktok.json
    ctok_path = os.path.join(args.out, "copy_tiktok.json")
    t_tok0 = time.perf_counter()
    if rank == 0:
        ctok = fit_copy_tokenizer(src_toks, src_offs, src_dec, args)
        ctok.save(ctok_path)
        print(f"[exp02] Fit CopyTikTok V={ctok.vocab_size} in {time.perf_counter() - t_tok0:.1f}s", flush=True)
    if use_ddp:
        dist.barrier()
    ctok = M.CopyTikTok.load(ctok_path)
    tagger = ToolArgsTokenTagger(ctok)
    role_tbl = M.build_vocab_role_tables(ctok, ctok.vocab_size, ctok.bos_id, ctok.eos_id)

    # 2) Fused parallel retokenization + 9-category pretagging across all ranks
    toks_mm, cats_mm, offs, doc_indices, tmp_dir, retok_s = retok_and_pretag_fused(
        src_toks, src_offs, src_dec, ctok, tagger, args, rank, world, use_ddp
    )

    try:
        if rank == 0:
            meta_res, meta_s, meta_err = meta_loader.join()
            print(f"[exp02] Retok+Pretag {len(offs)} docs ({len(toks_mm)/1e6:.1f}M toks) in {retok_s:.1f}s; "
                  f"meta={meta_s:.1f}s err={meta_err}", flush=True)
            if meta_res is not None and len(doc_indices) < n_src_docs:
                r_a, rp, ins = meta_res
                meta_res = (r_a[doc_indices], [rp[i] for i in doc_indices], [ins[i] for i in doc_indices])
            probs, holdout_docs, n_excl = build_doc_weights_and_holdout(len(offs), offs, meta_res, args)
            print(f"[exp02] Holdout={len(holdout_docs)} docs, excluded_same_repo={n_excl}, "
                  f"conj_pairs={tagger.conj_stats}", flush=True)
            bcast = [probs, holdout_docs]
        else:
            bcast = [None, None]
        if use_ddp:
            dist.broadcast_object_list(bcast, src=0)
        probs, holdout_docs = bcast[0], bcast[1]

        # 3) Build CopyFormerMoE + MTP2Head & Optimizer
        win_sched = tuple(int(x) for x in args.window_schedule.split(",") if x.strip())
        m_cfg = dict(
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            eot_id=int(ctok.token_to_id("<|eot_id|>") or -1),
            hidden=int(args.hidden),
            inter_shared=int(args.inter_shared),
            inter_exp=int(args.inter_exp),
            num_experts=int(args.num_experts),
            top_k=int(args.top_k),
            layers=int(args.layers),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            rope_dim=int(args.rope_dim),
            unet_skips=bool(args.unet_skips),
            atom_init=float(args.atom_init),
            window_schedule=win_sched,
            rope_theta=float(args.rope_theta),
            eps=1e-5,
            seq_len=int(args.seq_len),
            use_suffix_copy=bool(args.use_suffix_copy),
            copy_bias_cap=float(args.copy_bias_cap),
        )
        model = M.CopyFormerMoE(m_cfg).to(device)
        model.init_weights(args.seed)
        if device.type == "cuda":
            model = model.to(torch.bfloat16)
            for blk in model.layers:
                blk.register_buffer("expert_bias", blk.expert_bias.float())

        mtp2 = MTP2Head(int(args.hidden), eps=1e-5).to(device) if float(args.mtp2_weight) > 0.0 else None
        if mtp2 is not None:
            mtp2.init_weights(args.seed)
            if device.type == "cuda":
                mtp2 = mtp2.to(torch.bfloat16)

        n_params = sum(p.numel() for p in model.parameters())
        n_trunk = n_params - model.embed.weight.numel() - model.lm_head.weight.numel()
        if rank == 0:
            print(f"[exp02] CopyFormer-MoE params: total={n_params/1e6:.2f}M trunk={n_trunk/1e6:.2f}M "
                  f"D={args.hidden} Ish={args.inter_shared} Iex={args.inter_exp} E={args.num_experts} K={args.top_k} "
                  f"L={args.layers} H={args.heads} win={win_sched} suffix_copy={bool(args.use_suffix_copy)}", flush=True)

        extra_adam = [(f"mtp2.{n}", p) for n, p in mtp2.named_parameters()] if mtp2 is not None else None
        opt = OPT.CopyFormerMuonH(model, rank=rank, world=world, extra_adam_params=extra_adam)
        if args.compile and device.type == "cuda":
            M.compile_blocks(dynamic=True)
            OPT.compile_optim_helpers()

        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=int(args.ce_chunk),
            vocab=ctok.vocab_size,
            hidden=int(args.hidden),
            device=device,
            world=world,
        )
        phi_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        rope_cos, rope_sin = M.rope_tables(int(args.seq_len), int(args.rope_dim), float(args.rope_theta), device)

        cat_w_base = np.array([
            args.w_tool,        # 0: tool_dead
            args.w_sys,         # 1: sys
            args.w_user,        # 2: user
            args.w_think,       # 3: think_dead
            args.w_reply,       # 4: reply
            args.w_tc_shell,    # 5: tc_shell
            args.w_args_synth,  # 6: args_synth
            args.w_args_copy,   # 7: args_copy
            args.w_copy_src,    # 8: copy_src
        ], dtype=np.float32)

        cur_seq_box = [min(int(args.stage1_seq), int(args.seq_len))]
        n_pw = max(1, int(args.prefetch_workers))
        samplers = [
            PackedBatchSampler(
                toks_mm, cats_mm, offs, probs, ctok.eos_id, ctok.bos_id,
                role_tbl, tagger.canon_lut, tagger.raw_to_esc,
                bool(args.use_suffix_copy), args.seed, rank, worker_id=wi,
            )
            for wi in range(n_pw)
        ]
        prefetch = MultiPrefetcher(samplers, lambda: cur_seq_box[0])
        drop_rng = np.random.default_rng(args.seed + 55555 + rank)

        # 4) Main Training Loop
        t_train0 = time.perf_counter()
        step = 0
        total_tokens = 0
        args_nll_acc = 0.0
        args_tok_acc = 0.0
        imb_acc = 0.0
        log_steps = 0
        t_log = time.perf_counter()
        args_stats = torch.zeros(2, dtype=torch.float32, device=device)
        sync_buf = torch.zeros(2, dtype=torch.float64, device=device)
        act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

        try:
            while True:
                if rank == 0:
                    elapsed = time.perf_counter() - t_train0
                    if args.max_steps > 0:
                        done = 1.0 if step >= args.max_steps else 0.0
                        frac = step / max(1, args.max_steps)
                    else:
                        done = 1.0 if elapsed >= args.train_seconds else 0.0
                        frac = min(1.0, elapsed / max(1e-3, args.train_seconds))
                    sync_buf[0] = done
                    sync_buf[1] = frac
                if use_ddp:
                    dist.broadcast(sync_buf, src=0)
                if sync_buf[0].item() >= 0.5:
                    break
                frac = float(sync_buf[1].item())

                # 3-stage 32K-native schedule: 16K ga=1 -> 32K ga=1 -> 32K ga=2
                if frac < args.stage1_frac:
                    stage = 1
                    seq_len = min(int(args.stage1_seq), int(args.seq_len))
                    ga = 1
                elif frac < args.stage2_frac:
                    stage = 2
                    seq_len = int(args.seq_len)
                    ga = 1
                else:
                    stage = 3
                    seq_len = int(args.seq_len)
                    ga = 2 if args.seq_len >= 16384 else 1
                cur_seq_box[0] = seq_len

                batch_mult = (seq_len * ga) / float(min(int(args.stage1_seq), int(args.seq_len)))
                sde_mult = batch_mult ** float(args.sde_exp)

                if step < args.warmup_steps:
                    lr_scale = (step + 1) / float(max(1, args.warmup_steps))
                elif frac < args.stage2_frac:
                    lr_scale = 1.0
                else:
                    d_prog = min(1.0, (frac - args.stage2_frac) / max(1e-6, 1.0 - args.stage2_frac))
                    lr_scale = float(args.min_lr_frac) + (1.0 - float(args.min_lr_frac)) * 0.5 * (1.0 + math.cos(math.pi * d_prog))

                if frac > args.anneal_start:
                    ap = min(1.0, (frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
                    non_arg_mult = 1.0 - ap * (1.0 - float(args.anneal_min))
                    beta_conj = float(args.beta_conj_max) * (1.0 - ap)
                    mtp2_w = float(args.mtp2_weight) * (1.0 - ap)
                else:
                    non_arg_mult = 1.0
                    beta_conj = float(args.beta_conj_max)
                    mtp2_w = float(args.mtp2_weight)

                cw = cat_w_base.copy()
                cw[:6] *= non_arg_mult
                cw[8] *= non_arg_mult
                cw_gpu = torch.from_numpy(cw).to(device=device)

                opt.zero_grad()
                head_g_acc = None
                loss_val = 0.0
                use_copy_drop = (frac < 0.75) and (float(args.copy_drop_prob) > 0.0)

                for _micro in range(ga):
                    (ids_in, tgt, cat_tgt, is_cross, cu_np, mx, pos_np, dk_np,
                     ci_np, cf_np) = prefetch.get(seq_len)
                    ids_g = torch.from_numpy(ids_in).to(device=device, non_blocking=True)
                    tgt_g = torch.from_numpy(tgt).to(device=device, non_blocking=True)
                    cat_g = torch.from_numpy(cat_tgt).to(device=device, non_blocking=True).long()
                    cross_g = torch.from_numpy(is_cross).to(device=device, non_blocking=True)
                    cu_g = torch.from_numpy(cu_np).to(device=device, non_blocking=True)
                    pos_g = torch.from_numpy(pos_np).to(device=device, non_blocking=True)
                    dk_g = torch.from_numpy(dk_np).to(device=device, non_blocking=True)

                    copy_ids_g = copy_feats_g = None
                    if ci_np is not None and cf_np is not None:
                        if use_copy_drop and drop_rng.random() < float(args.copy_drop_prob):
                            copy_ids_g = torch.full((seq_len, M.N_COPY_SLOTS), -1, dtype=torch.int32, device=device)
                            copy_feats_g = torch.zeros((seq_len, M.N_COPY_FEATS), dtype=torch.float32, device=device)
                        else:
                            copy_ids_g = torch.from_numpy(ci_np).to(device=device, non_blocking=True)
                            copy_feats_g = torch.from_numpy(cf_np).to(device=device, non_blocking=True)

                    w_tok = cw_gpu.index_select(0, cat_g).masked_fill(cross_g, 0.0)
                    a_mask = ((cat_g == 6) | (cat_g == 7)) & (~cross_g)
                    a_mask_f = a_mask.float()

                    w_mean = w_tok.sum().clone()
                    if use_ddp:
                        w_work = dist.all_reduce(w_mean, op=dist.ReduceOp.AVG, async_op=True)
                    else:
                        w_work = None

                    cos = rope_cos.index_select(0, pos_g)
                    sin = rope_sin.index_select(0, pos_g)
                    h = model.hidden(ids_g, cos, sin, dk_g, cu_g, mx, copy_ids_g, copy_feats_g)
                    W_head_act = model.lm_head.weight.to(act_dt)
                    conj_tgt = phi_gpu.index_select(0, tgt_g) if beta_conj > 0.0 else None
                    copy_bias = model.compute_copy_bias(h, copy_feats_g) if model.use_suffix_copy else None

                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, W_head_act, tgt_g, w_tok, a_mask_f, w_mean, w_work, 1.0,
                        ce_ws, None, None, args_stats, conj_tgt, beta_conj, True,
                        copy_ids_g, copy_bias,
                    )

                    # Auxiliary TF-MTP-2 loss on tool_args tokens only (~2K toks/step, <0.2ms, annealed to 0)
                    if mtp2 is not None and mtp2_w > 0.0 and seq_len > 2:
                        valid2 = ((cat_g[1:] == 6) | (cat_g[1:] == 7)) & (~cross_g[:-1]) & (~cross_g[1:])
                        idx2 = torch.nonzero(valid2, as_tuple=False).squeeze(-1)
                        if idx2.numel() > 0:
                            # Cap at 4096 rows to bound VRAM even in dense tool_args packs
                            if idx2.numel() > 4096:
                                idx2 = idx2[:4096]
                            h_sel = h.index_select(0, idx2)
                            e_nxt = model.embed(tgt_g.index_select(0, idx2)).detach()
                            h2 = mtp2(h_sel, e_nxt)
                            lg2 = F.linear(h2, model.lm_head.weight.to(act_dt)).float()
                            loss_mtp2 = F.cross_entropy(lg2, tgt_g.index_select(0, idx2 + 1))
                            loss_tot = loss_m + mtp2_w * loss_mtp2
                        else:
                            loss_tot = loss_m + 0.0 * sum(p.sum() for p in mtp2.parameters())
                    else:
                        loss_tot = loss_m

                    (loss_tot / float(ga)).backward()
                    if head_g_acc is None:
                        head_g_acc = ce_ws.gW_fp32.clone()
                    else:
                        head_g_acc.add_(ce_ws.gW_fp32)
                    loss_val += float(loss_m.detach().item()) / float(ga)
                    args_nll_acc += float(args_stats[0].item())
                    args_tok_acc += float(args_stats[1].item())

                if ga > 1:
                    head_g_acc.mul_(1.0 / float(ga))
                if model.lm_head.weight.grad is None:
                    model.lm_head.weight.grad = head_g_acc.to(model.lm_head.weight.dtype)
                else:
                    model.lm_head.weight.grad.add_(head_g_acc.to(model.lm_head.weight.dtype))

                collect_rms = frac >= 0.72
                gnorm = opt.step(
                    lr_muon=args.lr_muon * lr_scale * sde_mult,
                    lr_head=args.lr_head * lr_scale * sde_mult,
                    lr_adam=args.lr_adam * lr_scale * sde_mult,
                    batch_mult=batch_mult,
                    collect_rms=collect_rms,
                )
                imb = M.update_moe_biases(model, world=world, gamma=float(args.moe_bias_gamma))
                imb_acc += imb
                step += 1
                total_tokens += seq_len * ga * world
                log_steps += 1

                if rank == 0 and (step == 1 or step % args.log_every == 0):
                    dt_log = max(1e-3, time.perf_counter() - t_log)
                    ms_step = 1000.0 * dt_log / max(1, log_steps)
                    tok_s = (seq_len * ga * world * log_steps) / dt_log
                    ta_nll = args_nll_acc / max(1.0, args_tok_acc)
                    imb_avg = imb_acc / max(1, log_steps)
                    print(
                        f"[step {step:4d} stg={stage} T={seq_len} ga={ga}] t={time.perf_counter()-t_train0:5.1f}s "
                        f"loss={loss_val:.4f} ta_nll={ta_nll:.4f} gn={gnorm:.2f} imb={imb_avg:.2f} "
                        f"lr={args.lr_muon*lr_scale*sde_mult:.4f} {ms_step:.1f}ms/st {tok_s/1e6:.2f}Mtok/s",
                        flush=True,
                    )
                    args_nll_acc = 0.0
                    args_tok_acc = 0.0
                    imb_acc = 0.0
                    log_steps = 0
                    t_log = time.perf_counter()
        finally:
            prefetch.close()

        train_s = time.perf_counter() - t_train0
        if rank == 0:
            print(f"[exp02] Training done: steps={step} tokens={total_tokens/1e9:.3f}B train_s={train_s:.1f}s", flush=True)

        # 5) Gather Krause-RMS per-row global Fisher prior
        rms_prior = opt.gather_rms_prior()
        if rank == 0:
            torch.save(rms_prior, os.path.join(args.out, "tta_rms.pt"))

        # 6) 8-GPU Parallel Holdout Calibration
        model.eval()
        best_tta_cfg = {"enabled": False, "lr": 0.0}
        best_cache_cfg = {"enabled": False}
        cal_log = []

        if args.calibrate_tta and len(holdout_docs) > 0:
            t_cal0 = time.perf_counter()
            docs_data = prepare_holdout_docs(toks_mm, offs, holdout_docs, ctok, ctok.eos_id, rank, world)
            m_eval = M._M(model, ctok, device, int(args.seq_len), rms_prior=rms_prior)

            def _test_cfg(label: str, tta_c: dict, cache_c: dict):
                m_eval.tta_cfg = dict(tta_c)
                m_eval.cache_cfg = dict(cache_c)
                bpb, el_s = eval_holdout_tool_args_bpb(m_eval, docs_data, device, world, use_ddp)
                cal_log.append((label, bpb, el_s, tta_c, cache_c))
                if rank == 0:
                    print(f"[cal] {label:34s} holdout_ta_bpb={bpb:.5f} ({el_s:.2f}s)", flush=True)
                return bpb

            best_bpb = _test_cfg("static", {"enabled": False, "lr": 0.0}, {"enabled": False})

            for theta, s0 in ((10.0, 10.0), (12.0, 11.5), (14.0, 12.5)):
                cc = {"enabled": True, "theta": theta, "s0": s0, "decay": 0.0, "max_lam": 0.65}
                _test_cfg(f"static+cache(th={theta:.0f},s0={s0:.1f})", {"enabled": False, "lr": 0.0}, cc)

            tta_cands = [
                ("tta_headcopy_c512_lr8e-3", {"enabled": True, "scope": "head_copy_only", "chunk": 512, "lr": 0.008, "head_lr_mult": 1.0, "decay": 0.02}),
                ("tta_tophalf_c512_lr2e-3", {"enabled": True, "scope": "top_half_shared_copy_head", "chunk": 512, "lr": 0.002, "head_lr_mult": 1.5, "decay": 0.02}),
                ("tta_tophalf_c512_lr4e-3", {"enabled": True, "scope": "top_half_shared_copy_head", "chunk": 512, "lr": 0.004, "head_lr_mult": 1.5, "decay": 0.02}),
                ("tta_sharedvo_c512_lr1.5e-3", {"enabled": True, "scope": "shared_vo_copy_head", "chunk": 512, "lr": 0.0015, "head_lr_mult": 1.5, "decay": 0.02}),
                ("tta_sharedvo_c512_lr3e-3", {"enabled": True, "scope": "shared_vo_copy_head", "chunk": 512, "lr": 0.003, "head_lr_mult": 1.5, "decay": 0.02}),
                ("tta_sharedvo_c512_lr5e-3", {"enabled": True, "scope": "shared_vo_copy_head", "chunk": 512, "lr": 0.005, "head_lr_mult": 1.5, "decay": 0.02}),
                ("tta_sharedvo_c1024_lr4e-3", {"enabled": True, "scope": "shared_vo_copy_head", "chunk": 1024, "lr": 0.004, "head_lr_mult": 1.5, "decay": 0.03}),
                ("tta_all_c512_lr2e-3", {"enabled": True, "scope": "all_linear", "chunk": 512, "lr": 0.002, "head_lr_mult": 1.5, "decay": 0.02}),
            ]
            best_tta_only = {"enabled": False, "lr": 0.0}
            best_tta_bpb = best_bpb
            for lbl, tc in tta_cands:
                b = _test_cfg(lbl, tc, {"enabled": False})
                if b < best_tta_bpb:
                    best_tta_bpb = b
                    best_tta_only = tc

            if best_tta_only.get("enabled", False):
                for theta, s0 in ((10.0, 10.5), (12.0, 12.0), (14.0, 13.0)):
                    cc = {"enabled": True, "theta": theta, "s0": s0, "decay": 0.0, "max_lam": 0.65}
                    _test_cfg(f"best_tta+cache(th={theta:.0f},s0={s0:.1f})", best_tta_only, cc)

            winner = min(cal_log, key=lambda x: x[1])
            best_tta_cfg = dict(winner[3])
            best_cache_cfg = dict(winner[4])
            if rank == 0:
                print(f"[cal] Winner: {winner[0]} holdout_ta_bpb={winner[1]:.5f} "
                      f"(cal_total={time.perf_counter()-t_cal0:.1f}s)", flush=True)

        # 7) Save checkpoint matching `model.load()` layout on rank 0
        if rank == 0:
            sd_save = {}
            for k, v in model.state_dict().items():
                vc = v.detach().cpu()
                if vc.dtype == torch.float32 and vc.ndim >= 2:
                    sd_save[k] = vc.to(torch.bfloat16)
                else:
                    sd_save[k] = vc
            torch.save(sd_save, os.path.join(args.out, "model.pt"))
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(m_cfg, f, indent=2)
            with open(os.path.join(args.out, "tta_cfg.json"), "w", encoding="utf-8") as f:
                json.dump(best_tta_cfg, f, indent=2)
            with open(os.path.join(args.out, "cache_cfg.json"), "w", encoding="utf-8") as f:
                json.dump(best_cache_cfg, f, indent=2)
            print(f"[exp02] Saved checkpoint to {args.out} (total_wall={time.perf_counter()-t_wall0:.1f}s)", flush=True)
        if use_ddp:
            dist.barrier()
    finally:
        if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if use_ddp:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
