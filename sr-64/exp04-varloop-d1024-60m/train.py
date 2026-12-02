"""[C][60m] Pure-Trunk Scaled Inkling-VarLoop (D=1024, 212M phys / 291M-436M log, ZERO ptr/TTT/copy)
+ IsoHomoCopyTikTok-32K + Compile-Away SurfaceEmbedding + 9-Cat Role Weights + Train-Only 1-Step MTP
+ Group-D Indexed ChunkedCE & cuBLAS RelBias Backward + Dual-Window Frobenius-Sphere Hyperball SWA
+ Free Shared-Prefix Multi-Depth Recurrent Self-Ensemble (p=3+5) gated on 32 Unseen-Repo Holdout Sessions.

Usage:
    torchrun --standalone --nproc_per_node=8 train.py --data /data --out <out_dir> --seed 0
"""
import os

# Per-rank isolated /tmp JIT caches BEFORE importing torch/triton (avoids GPFS lock races)
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import glob
import hashlib
import json
import math
import queue
import re
import shutil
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

from nanotb import clock
from nanotb.score import assistant_spans, span_bytes, tool_args_spans, tool_call_spans
import lexical as LEX
import model as M

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

LN2 = math.log(2.0)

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

DEFAULT_TOKENIZER_PATHS = (
    "/data/tokenizer/tokenizer.json",
    "/task/tokenizer/tokenizer.json",
)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # Architecture (defaults: 212.5M total / 145.4M physical non-embed / 290.8M@p=3 / 436.2M@p=5 logical)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2560)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--stage1_seq_len", type=int, default=16384)
    ap.add_argument("--stage1_end", type=float, default=0.25)
    # Tokenizer & data
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--retok_max_s", type=float, default=140.0)
    ap.add_argument("--holdout_docs", type=int, default=32)
    ap.add_argument("--seen_probe_docs", type=int, default=32)
    # Optimization & regularization
    ap.add_argument("--peak_lr", type=float, default=0.012)
    ap.add_argument("--peak_alr", type=float, default=0.005)
    ap.add_argument("--wd_emb", type=float, default=0.03)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--plateau_end", type=float, default=0.35)
    ap.add_argument("--min_lr_frac", type=float, default=0.02)
    ap.add_argument("--varloop_cooldown_start", type=float, default=0.75)
    ap.add_argument("--emb_drop", type=float, default=0.02)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--mtp_weight", type=float, default=0.12)
    ap.add_argument("--ce_chunk", type=int, default=4096)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.42)
    # Budget, SWA & logging
    ap.add_argument("--budget_s", type=float, default=0.0, help="Override budget seconds (0=read budget.json or 3600)")
    ap.add_argument("--eval_reserve_s", type=float, default=145.0, help="Seconds reserved for final SWA+eval+save+scoring")
    ap.add_argument("--swa_wide_start", type=float, default=0.80)
    ap.add_argument("--swa_tight_start", type=float, default=0.90)
    ap.add_argument("--swa_every_s", type=float, default=30.0)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=0, help="Cap steps (for local smoke tests)")
    ap.add_argument("--eval_max_tokens", type=int, default=0, help="Cap tokens/doc in holdout eval (0=unlimited)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--no_surface_emb", action="store_true")
    return ap.parse_known_args()[0]


# --------------------------------------------------------------------------------------------- source decoding & repo hash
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


def resolve_source_tokenizer(data_dir: str) -> str:
    candidates = [
        os.path.join(data_dir, "tokenizer", "tokenizer.json"),
        os.path.join(data_dir, "tokenizer.json"),
        os.path.join(os.path.dirname(data_dir.rstrip("/")), "tokenizer", "tokenizer.json"),
        *DEFAULT_TOKENIZER_PATHS,
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    raise FileNotFoundError(f"Could not find source tokenizer.json in {candidates}")


def load_source_tokens(split_dir: str):
    tok_path = os.path.join(split_dir, "tokens.bin")
    npy_path = os.path.join(split_dir, "offsets.npy")
    bin_path = os.path.join(split_dir, "offsets.bin")
    if os.path.isfile(npy_path):
        offs = np.load(npy_path).astype(np.int64, copy=False)
        if offs.ndim == 1:
            offs = np.stack([offs[:-1], offs[1:]], axis=1)
    elif os.path.isfile(bin_path):
        raw_offs = np.fromfile(bin_path, dtype=np.int64)
        if raw_offs.size >= 4 and raw_offs.size % 2 == 0 and raw_offs[2] == raw_offs[1]:
            offs = raw_offs.reshape(-1, 2)
        else:
            offs = np.stack([raw_offs[:-1], raw_offs[1:]], axis=1)
    else:
        offs = None

    dtype = np.uint32
    fsize = os.path.getsize(tok_path)
    if offs is not None and len(offs) > 0 and int(offs[-1, 1]) > 0:
        bpt = fsize // int(offs[-1, 1])
        dtype = np.uint16 if bpt == 2 else np.uint32
    toks = np.memmap(tok_path, dtype=dtype, mode="r")

    if offs is None:
        eos_pos = np.flatnonzero(toks == M.EOS_ID)
        ends = eos_pos + 1
        if len(ends) == 0 or ends[-1] < len(toks):
            ends = np.append(ends, len(toks))
        starts = np.empty_like(ends)
        starts[0] = 0
        if len(ends) > 1:
            starts[1:] = ends[:-1]
        offs = np.stack([starts, ends], axis=1)
    return toks, offs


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


def _extract_repo_hash_str(s: str) -> int:
    scan = s[:24576]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def select_unseen_repo_holdout(src_toks, src_offs: np.ndarray, src_dec: SourceDecoder, n_holdout: int, n_seen_probe: int, seed: int):
    """Selects ~n_holdout sessions from whole held-out repository clusters (never seen in BPE fit or training),
    plus n_seen_probe sessions from the remaining training pool to measure seen-vs-unseen memorization gap.
    """
    n_docs = len(src_offs)
    n_h = min(max(1, n_holdout), max(1, n_docs // 10))
    rng = np.random.default_rng(seed + 424242)

    # Sample up to 2500 docs (or all if smaller) to map repo clusters quickly (<1.5s)
    probe_n = min(n_docs, max(n_h * 25, 2500))
    cand = np.arange(n_docs, dtype=np.int64) if probe_n == n_docs else rng.choice(n_docs, size=probe_n, replace=False)
    repo_to_docs = collections.defaultdict(list)
    for idx in cand:
        slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
        L = shi - slo
        if L < 256:
            continue
        # Decode a slice after system prompt for repo path detection
        a = slo + min(256, L // 4)
        b = min(shi, a + 2048)
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        rh = _extract_repo_hash_str(s)
        repo_to_docs[rh].append(int(idx))

    # Pick whole non-zero repo clusters of moderate size (1..8 docs) until we hit n_h
    holdout_ids = []
    non_zero_repos = [rh for rh in repo_to_docs.keys() if rh != 0]
    rng.shuffle(non_zero_repos)
    for rh in non_zero_repos:
        docs_r = repo_to_docs[rh]
        if len(docs_r) > max(6, n_h // 2):
            continue
        if len(holdout_ids) + len(docs_r) <= n_h + 4:
            holdout_ids.extend(docs_r)
        if len(holdout_ids) >= n_h:
            break
    holdout_ids = sorted(set(holdout_ids))[:n_h]
    # Fallback if corpus is tiny / synthetic
    if len(holdout_ids) < n_h:
        hset = set(holdout_ids)
        rem = [i for i in range(n_docs) if i not in hset and (int(src_offs[i, 1]) - int(src_offs[i, 0])) >= 64]
        rng.shuffle(rem)
        holdout_ids.extend(rem[: n_h - len(holdout_ids)])
        holdout_ids = sorted(set(holdout_ids))

    holdout_set = set(holdout_ids)
    train_pool = [i for i in range(n_docs) if i not in holdout_set and (int(src_offs[i, 1]) - int(src_offs[i, 0])) >= 64]
    n_sp = min(n_seen_probe, len(train_pool))
    seen_probe_ids = sorted(rng.choice(train_pool, size=n_sp, replace=False).tolist()) if n_sp > 0 else []
    return holdout_ids, seen_probe_ids


# --------------------------------------------------------------------------------------------- CopyTikTok fit & parallel retok
def fit_copy_tokenizer(
    src_toks,
    src_offs: np.ndarray,
    src_dec: SourceDecoder,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 48.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    excl = exclude_src_set or set()
    avail = [i for i in range(len(src_offs)) if i not in excl]
    if not avail:
        avail = list(range(len(src_offs)))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(2.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.25, float(tc_frac))))
    sl_toks = max(256, int(slice_toks))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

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
        pat_str=M.ISO_HOMO_COPY_BPE_PAT,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=special_map["<|begin_of_text|>"],
        eos_id=special_map["<|end_of_text|>"],
    )
    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip failed"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok offsets len mismatch"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.5) + (2 << 30)
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_exp04_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_exp04_")


def retokenize_corpus_parallel(src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp):
    t0 = time.perf_counter()
    n_total = len(src_offs)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 4096:
            n_use = min(n_total, max(64, args.max_steps * 8))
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
                n_total, max(1, int(round(n_total * max(0.60, min(1.0, args.retok_max_s / est_wall_s)))))
            )
        est_u16 = int(int(src_offs[-1, 1]) * (n_use / max(1, n_total)) * 2.2) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_u16, args.out)
        meta = [tmp_dir, int(n_use)]
    else:
        meta = [None, 0]

    if use_ddp:
        dist.broadcast_object_list(meta, src=0)
    tmp_dir, n_use = meta[0], int(meta[1])

    doc_indices = (
        np.linspace(0, n_total - 1, n_use, dtype=np.int64) if n_use < n_total else np.arange(n_total, dtype=np.int64)
    )
    bounds = np.linspace(0, len(doc_indices), world + 1, dtype=np.int64)
    my_docs = doc_indices[bounds[rank]:bounds[rank + 1]]
    shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
    my_lens = []
    bos_id, eos_id = ctok.bos_id, ctok.eos_id

    with open(shard_path, "wb") as f_sh:
        for i0 in range(0, len(my_docs), 64):
            batch_idx = my_docs[i0:i0 + 64]
            texts, flags = [], []
            for idx in batch_idx:
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            parts = []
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
                parts.append(arr)
                my_lens.append(n_i)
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
        with open(merged_path, "wb") as f_m:
            f_m.truncate(total_toks * 2)
    if use_ddp:
        dist.barrier()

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
    toks_mm = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(total_toks,))
    return toks_mm, new_offs, doc_indices, tmp_dir, round(time.perf_counter() - t0, 2)


# --------------------------------------------------------------------------------------------- 9-category role tagger
class ToolArgsTokenTagger:
    """Tags tokens into 9 categories:
      0=tool_resp/other, 1=system, 2=user, 3=think, 4=asst_text, 5=tool_call, 6=args_synth, 7=args_copy, 8=copy_src.
    """

    def __init__(self, ctok: M.CopyTikTok, canon_lut: np.ndarray):
        self.pb = ctok.pb
        self.pb_lens = ctok.pb_lens
        self.canon_lut = canon_lut
        self.sh_id = ctok.token_to_id("<|start_header_id|>")
        self.eh_id = ctok.token_to_id("<|end_header_id|>")
        self.eot_id = ctok.token_to_id("<|eot_id|>")
        self.asst_ids = ctok.encode("assistant")
        self.user_ids = ctok.encode("user")
        self.sys_ids = ctok.encode("system")

    @staticmethod
    def _match_role(ids, p, role_ids, eh_id):
        n = len(role_ids)
        if p + 1 + n >= len(ids):
            return False
        for j in range(n):
            if int(ids[p + 1 + j]) != role_ids[j]:
                return False
        return int(ids[p + 1 + n]) == eh_id

    def tag_session(self, ids_no_eos: np.ndarray, total_len: int) -> np.ndarray:
        n_ids = len(ids_no_eos)
        full_cat = np.zeros(total_len, dtype=np.uint8)
        if self.sh_id is None or self.eh_id is None or self.eot_id is None or n_ids == 0:
            return full_cat
        sh, eh, eot = int(self.sh_id), int(self.eh_id), int(self.eot_id)
        starts = np.flatnonzero(ids_no_eos == sh)
        eots = np.flatnonzero(ids_no_eos == eot)
        eot_ptr = 0
        pb, pb_lens = self.pb, self.pb_lens

        for p_raw in starts:
            p = int(p_raw)
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q < c_start:
                    continue
                seg = ids_no_eos[c_start:q + 1]
                loc_cat = np.full(len(seg), 4, dtype=np.uint8)
                has_eot = int(seg[-1]) == eot
                body = seg[:-1] if has_eot else seg
                if len(body) > 0:
                    b_raw = b"".join(pb[int(t)] for t in body)
                    blens = pb_lens[body]
                    b_end = np.cumsum(blens)
                    valid_tok = blens > 0
                    last_b = b_end - 1
                    pos = 0
                    for m in THINK_B.finditer(b_raw):
                        if m.start() <= pos + 4:
                            pos = m.end()
                    body_cat = loc_cat[:-1] if has_eot else loc_cat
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
                        sa = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        ea = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(sa, last_b, side="right") - 1
                        body_cat[is_sc & (j >= 0) & (last_b < ea[np.clip(j, 0, None)])] = 6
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

        # Split tool_args into synthesis (6) vs prequential copy (7) + hindsight copy-source context (8)
        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            canon_ids = self.canon_lut[np.asarray(ids_no_eos, dtype=np.int64)]
            bg = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1
            uniq_k, inv_a = np.unique(bg[i_arg], return_inverse=True)
            U = len(uniq_k)
            last_ia = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_ia, inv_a, i_arg)
            idx_c = np.searchsorted(uniq_k, bg)
            hit_c = (idx_c < U) & (uniq_k[np.minimum(idx_c, U - 1)] == bg)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]
            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)
            full_cat[arg_pos[first_q[inv_a] < i_arg]] = 7
            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                vqc = q_c[(q_c < last_ia[u_c]) & rare_u[u_c]]
                src_mask[vqc] = True
                src_mask[vqc + 1] = True
            cs = full_cat[:n_ids]
            cs[src_mask & ((cs == 0) | (cs == 3))] = 8
        return full_cat


def pretag_corpus_parallel(toks, offs, tagger, eos_id, tmp_dir, rank, world, use_ddp):
    t0 = time.perf_counter()
    total_toks = int(len(toks))
    n_docs = len(offs)
    cats_path = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        with open(cats_path, "wb") as f_c:
            f_c.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    bounds = np.linspace(0, n_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    if d1 > d0 and total_toks > 0:
        fd_out = os.open(cats_path, os.O_WRONLY)
        try:
            parts, buf_start, buf_bytes = [], int(offs[d0, 0]), 0
            for s_idx in range(d0, d1):
                slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
                L = shi - slo
                if L <= 0:
                    continue
                has_eos = int(toks[shi - 1]) == eos_id
                ids_no_eos = np.asarray(toks[slo:shi - int(has_eos)], dtype=np.int64)
                parts.append(tagger.tag_session(ids_no_eos, L))
                buf_bytes += L
                if buf_bytes >= (8 << 20):
                    raw_b = np.concatenate(parts).tobytes()
                    os.pwrite(fd_out, raw_b, buf_start)
                    buf_start += len(raw_b)
                    parts.clear()
                    buf_bytes = 0
            if parts:
                os.pwrite(fd_out, np.concatenate(parts).tobytes(), buf_start)
        finally:
            os.close(fd_out)

    if use_ddp:
        dist.barrier()
    cats_mm = np.memmap(cats_path, dtype=np.uint8, mode="r", shape=(total_toks,))
    return cats_mm, round(time.perf_counter() - t0, 2)


# --------------------------------------------------------------------------------------------- 2-stage unbiased epoch loader
ROLE_WEIGHTS = np.array([0.45, 0.20, 0.45, 0.65, 0.85, 1.05, 1.30, 1.05, 0.80], dtype=np.float32)


class StageWindowLoader:
    """Unbiased 100%-coverage epoch-shuffled window loader keeping CONSTANT `N_per_gpu` tokens per GPU
    across Stage 1 (2 x 16K) -> Stage 2 (1 x 32K) so `torch.compile` NEVER recompiles.
    """

    def __init__(
        self,
        toks: np.ndarray,
        cats: np.ndarray,
        offs: np.ndarray,
        train_doc_ids: list[int],
        n_per_gpu: int,
        stage1_seq: int,
        stage2_seq: int,
        bos_id: int,
        eos_id: int,
        orphan_prefix: int,
        orphan_scale: float,
        rank: int,
        world: int,
        seed: int,
    ):
        self.toks = toks
        self.cats = cats
        self.offs = offs
        self.train_doc_ids = np.asarray(train_doc_ids, dtype=np.int64)
        self.n_per_gpu = int(n_per_gpu)
        self.stage_seqs = (int(stage1_seq), int(stage2_seq))
        assert n_per_gpu % stage1_seq == 0 and n_per_gpu % stage2_seq == 0
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.orphan_prefix = int(orphan_prefix)
        self.orphan_scale = float(orphan_scale)
        self.rank = rank
        self.world = world
        self.seed = int(seed)
        self.stage = 0
        self.epoch = 0
        self.tokens_seen = 0
        self._build_epoch(0, 0)

    def _build_epoch(self, stage: int, epoch: int):
        self.stage = stage
        self.epoch = epoch
        T = self.stage_seqs[stage]
        rng = np.random.default_rng(self.seed + epoch * 100_003 + stage * 7919)
        order = self.train_doc_ids.copy()
        rng.shuffle(order)

        # Build flat list of (doc_idx, win_start_offset_within_doc) covering 100% of docs with random jitter
        # Wait: pack short/adjacent docs into contiguous T-token windows along shuffled doc stream!
        self._doc_order = order
        self._doc_lens = (self.offs[order, 1] - self.offs[order, 0]).astype(np.int64)
        self._cum = np.cumsum(self._doc_lens)
        self._total = int(self._cum[-1]) if len(self._cum) > 0 else 0
        jitter = int(rng.integers(0, T)) if self._total > T else 0
        n_wins = max(1, (self._total - jitter) // T)
        win_starts = jitter + np.arange(n_wins, dtype=np.int64) * T
        rng.shuffle(win_starts)
        self._win_starts = win_starts
        self._T = T
        self._bl = self.n_per_gpu // T
        self._step_wins = self._bl * self.world
        self._ptr = 0

    def set_stage(self, stage: int):
        if stage != self.stage:
            self._build_epoch(stage, self.epoch + 1)

    def _slice_stream(self, gpos: int, T: int):
        """Extracts T tokens & categories starting at virtual stream offset `gpos` across shuffled docs."""
        ids = np.empty(T, dtype=np.int64)
        cat = np.empty(T, dtype=np.uint8)
        written = 0
        cur = gpos % self._total
        while written < T:
            di = int(np.searchsorted(self._cum, cur, side="right"))
            if di >= len(self._doc_order):
                cur = 0
                di = 0
            doc_start_v = int(self._cum[di - 1]) if di > 0 else 0
            in_doc = cur - doc_start_v
            s_idx = int(self._doc_order[di])
            slo, shi = int(self.offs[s_idx, 0]), int(self.offs[s_idx, 1])
            avail = (shi - slo) - in_doc
            take = min(T - written, avail)
            ids[written:written + take] = self.toks[slo + in_doc:slo + in_doc + take]
            cat[written:written + take] = self.cats[slo + in_doc:slo + in_doc + take]
            written += take
            cur += take
            if cur >= self._total:
                cur = 0
        return ids, cat

    def next_batch(self, device: torch.device):
        if self._ptr + self._step_wins > len(self._win_starts):
            self._build_epoch(self.stage, self.epoch + 1)
        base = self._ptr + self.rank * self._bl
        self._ptr += self._step_wins
        T = self._T
        bl = self._bl
        ids_2d = np.empty((bl, T), dtype=np.int64)
        w_2d = np.empty((bl, T), dtype=np.float32)

        for r in range(bl):
            gpos = int(self._win_starts[(base + r) % len(self._win_starts)])
            seq_ids, seq_cat = self._slice_stream(gpos, T)
            ids_2d[r] = seq_ids
            # Position t predicts seq_ids[t+1], so weight at t comes from target category seq_cat[t+1]
            tgt_cat = np.empty_like(seq_cat)
            tgt_cat[:-1] = seq_cat[1:]
            tgt_cat[-1] = 0
            w = ROLE_WEIGHTS[np.minimum(tgt_cat, len(ROLE_WEIGHTS) - 1)].copy()
            # Orphan-prefix damping if window starts mid-session (not at BOS)
            if seq_ids[0] != self.bos_id and self.orphan_prefix > 0:
                # Damp until first EOS or orphan_prefix
                eos_hits = np.flatnonzero(seq_ids[:self.orphan_prefix] == self.eos_id)
                cut = int(eos_hits[0]) if len(eos_hits) > 0 else min(T, self.orphan_prefix)
                w[:cut] *= self.orphan_scale
            # Never score across EOS -> next doc boundary or at window tail
            w[:-1][seq_ids[:-1] == self.eos_id] = 0.0
            w[-1] = 0.0
            w_2d[r] = w

        ids_t = torch.from_numpy(ids_2d)
        cu, mx = M.doc_boundaries(ids_t, eos_id=self.eos_id)
        w_t = torch.from_numpy(w_2d).flatten()
        self.tokens_seen += self.n_per_gpu * self.world
        return (
            ids_t.flatten().to(device, non_blocking=True),
            cu.to(device, non_blocking=True),
            mx,
            w_t.to(device, non_blocking=True),
            T,
        )


# --------------------------------------------------------------------------------------------- Group-D fast indexed ChunkedCE
def _ce_chunk_indexed(h, W, tgt, w, scale):
    """Exact weighted CE + bf16 logit gradient WITHOUT dense one_hot allocation (sr-53 #2f592c3)."""
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    row_idx = torch.arange(tgt.shape[0], device=tgt.device)
    p[row_idx, tgt] = p[row_idx, tgt] - 1.0
    dlogits = (p * (w * scale)[:, None]).to(torch.bfloat16)
    return loss, dlogits


_ce_chunk_c = None


class ChunkedCE(torch.autograd.Function):
    """Chunk-accumulated CE: never materializes [N, V] logits OR [N, V] gradients.
    Accumulates directly into `gW_out` (FP32) scaled by `loss_scale`, enabling seamless main + MTP sharing.
    """

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, loss_scale):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        scale = inv_n * float(loss_scale)
        f = _ce_chunk_c or _ce_chunk_indexed
        gh = torch.empty_like(h)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        N = h.shape[0]
        for i in range(0, N, chunk):
            hi = h[i:i + chunk]
            li, gi = f(hi, W, tgt[i:i + chunk], w[i:i + chunk], scale)
            loss = loss + li
            gW_out.add_((gi.t() @ hi).float())
            gh[i:i + chunk] = gi @ W
        ctx.save_for_backward(gh)
        return (loss * inv_n) * float(loss_scale)

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None


# --------------------------------------------------------------------------------------------- train-only 1-step MTP head
class MTPHead(nn.Module):
    """Lightweight train-only 1-step Multi-Token Prediction projection (discarded at inference, 0.0s scoring cost)."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.h_norm = nn.Parameter(torch.ones(d))
        self.e_norm = nn.Parameter(torch.ones(d))
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.out_norm = nn.Parameter(torch.ones(d))
        nn.init.trunc_normal_(self.proj.weight, 0.0, 1.0 / math.sqrt(2 * d), -3.0 / math.sqrt(2 * d), 3.0 / math.sqrt(2 * d))

    def forward(self, h: torch.Tensor, e_next: torch.Tensor) -> torch.Tensor:
        hn = M.rms_norm(h, self.h_norm, self.eps)
        en = M.rms_norm(e_next, self.e_norm, self.eps)
        x = F.linear(torch.cat([hn, en], dim=-1).to(torch.bfloat16), self.proj.weight.to(torch.bfloat16))
        return M.rms_norm_f32(h.float() + x.float(), self.out_norm, self.eps).to(torch.bfloat16)


# --------------------------------------------------------------------------------------------- MuonH + buffered AdamH + AdamW
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps=5, eps=1e-5):
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads, max_norm):
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm, max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


class MuonH:
    def __init__(self, model, wd_emb=0.03, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-12, max_grad_norm=1.0):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.wd_emb = float(wd_emb)
        mats = [p for blk in model.layers for _, p in blk.named_parameters() if p.ndim == 2]
        self.muon = mats
        self.buf = [torch.zeros_like(p) for p in mats]
        self.groups = {}
        for i, p in enumerate(mats):
            self.groups.setdefault(tuple(sorted(p.shape)), []).append(i)
        self.head = model.lm_head.weight
        self.h_mu, self.h_nu, self.t = torch.zeros_like(self.head), torch.zeros_like(self.head), 0
        self.emb_param = model.embed.weight
        self.other_adam = [p for p in model.parameters() if p.ndim != 2]
        self.adam_params = [self.emb_param] + self.other_adam
        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == n_all
        self._make_adam()

    def _make_adam(self):
        use_fused = self.emb_param.is_cuda
        self.adam = torch.optim.AdamW(
            [
                {"params": [self.emb_param], "weight_decay": self.wd_emb},
                {"params": self.other_adam, "weight_decay": 0.0},
            ],
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            fused=use_fused,
        )

    def reset_state(self):
        for b in self.buf:
            b.zero_()
        self.h_mu.zero_()
        self.h_nu.zero_()
        self.t = 0
        self._make_adam()

    @torch.no_grad()
    def step(self, lr, adam_lr, wait=lambda group: None):
        self.t += 1
        stats = {}
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))
        for _, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)

        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        _adamh_c(
            self.head, gh, self.h_mu, self.h_nu,
            torch.tensor(lr, device=gh.device), self.b1, self.b2,
            torch.tensor(1 - self.b1 ** self.t, device=gh.device),
            torch.tensor(1 - self.b2 ** self.t, device=gh.device),
            1e-20,
        )

        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


def lr_schedule(step: int, frac: float, warmup_steps: int, plateau_end: float, min_lr_frac: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(1e-3, float(step + 1) / float(warmup_steps))
    if frac <= plateau_end:
        return 1.0
    p = min(1.0, max(0.0, (frac - plateau_end) / max(1e-6, 1.0 - plateau_end)))
    return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * p))


# --------------------------------------------------------------------------------------------- Frobenius-sphere Hyperball SWA
class SphereSWA:
    """CPU FP32 running accumulator with exact Frobenius-sphere retraction matching MuonH / AdamH geometry."""

    def __init__(self, sphere_keys: set[str], init_norms: dict[str, float]):
        self.sphere_keys = sphere_keys
        self.init_norms = init_norms
        self.sum_sd = None
        self.count = 0

    @torch.no_grad()
    def add(self, model: nn.Module):
        sd = model.state_dict()
        if self.sum_sd is None:
            self.sum_sd = {k: v.detach().float().cpu().clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                self.sum_sd[k].add_(v.detach().float().cpu())
        self.count += 1

    @torch.no_grad()
    def materialize(self) -> dict[str, torch.Tensor] | None:
        if self.count == 0 or self.sum_sd is None:
            return None
        inv = 1.0 / float(self.count)
        out = {}
        for k, v in self.sum_sd.items():
            avg = v * inv
            if k in self.sphere_keys:
                cur_n = float(torch.linalg.matrix_norm(avg).item())
                tgt_n = self.init_norms[k]
                if cur_n > 1e-10:
                    avg = avg * (tgt_n / cur_n)
            out[k] = avg
        return out


@torch.no_grad()
def blend_sphere_states(sd_a: dict, sd_b: dict, alpha: float, sphere_keys: set[str], init_norms: dict[str, float]):
    out = {}
    for k in sd_a:
        avg = alpha * sd_a[k].float() + (1.0 - alpha) * sd_b[k].float()
        if k in sphere_keys:
            cur_n = float(torch.linalg.matrix_norm(avg).item())
            if cur_n > 1e-10:
                avg = avg * (init_norms[k] / cur_n)
        out[k] = avg
    return out


# --------------------------------------------------------------------------------------------- exact AgenticBPB holdout eval
def prepare_eval_sessions(src_toks, src_offs, src_dec, ctok, doc_indices, max_tokens: int = 0):
    """Builds exact AgenticBPB (tool_args) evaluation items for a list of source doc indices."""
    items = []
    for idx in doc_indices:
        s, hb, he = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
        if not s:
            continue
        asst = assistant_spans(s)
        tcs = tool_call_spans(s, asst)
        spans = tool_args_spans(s, tcs)
        n_bytes = span_bytes(s, spans)
        if n_bytes <= 0:
            continue
        ids = ctok.encode(s)
        offs = ctok.token_offsets(s)
        # Mark tokens overlapping any tool_args char span
        mask = np.zeros(len(ids), dtype=bool)
        if spans and offs:
            si = 0
            for ti, (a, b) in enumerate(offs):
                while si < len(spans) and spans[si][1] <= a:
                    si += 1
                if si < len(spans) and b > spans[si][0] and a < spans[si][1]:
                    mask[ti] = True
        if hb:
            ids = [ctok.bos_id] + ids
            mask = np.concatenate([[False], mask])
        if he:
            ids = ids + [ctok.eos_id]
            mask = np.concatenate([mask, [False]])
        if max_tokens > 0 and len(ids) > max_tokens:
            # Slice around the first scored token for fast smoke tests
            first_m = int(np.flatnonzero(mask[1:])[0]) + 1 if mask[1:].any() else 0
            lo = max(0, first_m - max_tokens // 4)
            hi = min(len(ids), lo + max_tokens)
            ids = ids[lo:hi]
            mask = mask[lo:hi]
        if len(ids) >= 2 and mask[1:].any():
            items.append((np.asarray(ids, dtype=np.int64), mask, int(n_bytes)))
    return items


@torch.no_grad()
def eval_bpb_single(model: M.InklingVarLoop, items, T_win: int, eos_id: int, num_passes: int, rank: int, world: int, device, use_ddp: bool):
    """Evaluates exact AgenticBPB (`bpb_tool_args`) using the judge's 50%-overlap sliding windows."""
    model.eval()
    W = model.lm_head.weight.to(torch.bfloat16)
    bits_sum = 0.0
    bytes_sum = 0.0
    S = max(1, T_win // 2)

    with M.eval_eager_blocks():
        for idx in range(rank, len(items), world):
            ids_np, mask_np, n_bytes = items[idx]
            n = len(ids_np)
            lo, prev = 0, 0
            doc_bits = 0.0
            while True:
                hi = min(n, lo + T_win)
                seg = torch.from_numpy(ids_np[lo:hi]).to(device, dtype=torch.long)
                cu, mx = M.doc_boundaries(seg[None], eos_id=eos_id)
                h = model.hidden(seg, cu, mx, num_passes=num_passes)
                s_eff = max(prev, lo + 1)
                if s_eff < hi:
                    loc_m = mask_np[s_eff:hi]
                    if loc_m.any():
                        pos_idx = np.flatnonzero(loc_m) + (s_eff - lo - 1)
                        tgt_idx = pos_idx + 1
                        pos_t = torch.from_numpy(pos_idx).to(device, dtype=torch.long)
                        tgt_t = seg[torch.from_numpy(tgt_idx).to(device, dtype=torch.long)]
                        for k0 in range(0, pos_t.numel(), 2048):
                            hp = h[pos_t[k0:k0 + 2048]]
                            tt = tgt_t[k0:k0 + 2048]
                            lg = (hp @ W.t()).float()
                            lse = torch.logsumexp(lg, dim=-1)
                            tl = lg.gather(1, tt[:, None])[:, 0]
                            doc_bits += float(((lse - tl) / LN2).double().sum().item())
                if hi >= n:
                    break
                prev = hi
                lo += S
            bits_sum += doc_bits
            bytes_sum += float(n_bytes)

    vec = torch.tensor([bits_sum, bytes_sum], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    return float(vec[0].item() / max(1.0, vec[1].item()))


@torch.no_grad()
def eval_bpb_multi_modes(model: M.InklingVarLoop, items, T_win: int, eos_id: int, modes: list[tuple[str, dict]], rank: int, world: int, device, use_ddp: bool):
    """Evaluates ALL depth / multi-depth self-ensemble modes in ONE shared `hidden_multi` pass per window!"""
    model.eval()
    W = model.lm_head.weight.to(torch.bfloat16)
    pass_list = sorted({int(p) for _, pw in modes for p in pw.keys()})
    bits_acc = np.zeros(len(modes), dtype=np.float64)
    bytes_sum = 0.0
    S = max(1, T_win // 2)

    with M.eval_eager_blocks():
        for idx in range(rank, len(items), world):
            ids_np, mask_np, n_bytes = items[idx]
            n = len(ids_np)
            lo, prev = 0, 0
            while True:
                hi = min(n, lo + T_win)
                seg = torch.from_numpy(ids_np[lo:hi]).to(device, dtype=torch.long)
                cu, mx = M.doc_boundaries(seg[None], eos_id=eos_id)
                h_map = model.hidden_multi(seg, cu, mx, pass_list=pass_list)
                s_eff = max(prev, lo + 1)
                if s_eff < hi:
                    loc_m = mask_np[s_eff:hi]
                    if loc_m.any():
                        pos_idx = np.flatnonzero(loc_m) + (s_eff - lo - 1)
                        tgt_idx = pos_idx + 1
                        pos_t = torch.from_numpy(pos_idx).to(device, dtype=torch.long)
                        tgt_t = seg[torch.from_numpy(tgt_idx).to(device, dtype=torch.long)]
                        for k0 in range(0, pos_t.numel(), 1024):
                            pt = pos_t[k0:k0 + 1024]
                            tt = tgt_t[k0:k0 + 1024]
                            # Compute log_softmax once per pass depth
                            lp_map = {}
                            for p in pass_list:
                                lg = (h_map[p][pt] @ W.t()).float()
                                lp_map[p] = F.log_softmax(lg, dim=-1)
                            for mi, (_, pw) in enumerate(modes):
                                if len(pw) == 1:
                                    p0 = next(iter(pw.keys()))
                                    tl = lp_map[p0].gather(1, tt[:, None])[:, 0]
                                    bits_acc[mi] += float((-tl / LN2).double().sum().item())
                                else:
                                    acc = None
                                    for p, w in pw.items():
                                        term = lp_map[p] + math.log(w)
                                        acc = term if acc is None else torch.logaddexp(acc, term)
                                    tl = acc.gather(1, tt[:, None])[:, 0]
                                    bits_acc[mi] += float((-tl / LN2).double().sum().item())
                if hi >= n:
                    break
                prev = hi
                lo += S
            bytes_sum += float(n_bytes)

    vec = torch.tensor(list(bits_acc) + [bytes_sum], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    tot_b = max(1.0, float(vec[-1].item()))
    return {name: float(vec[i].item() / tot_b) for i, (name, _) in enumerate(modes)}


# --------------------------------------------------------------------------------------------- main
def main():
    t_wall0 = time.perf_counter()
    args = parse()

    use_ddp = "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        world = int(os.environ["WORLD_SIZE"])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            dist.init_process_group("nccl")
        else:
            device = torch.device("cpu")
            dist.init_process_group("gloo")
    else:
        rank, local_rank, world = 0, 0, 1
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    # Determine wall-clock budget
    budget_s = float(args.budget_s)
    if budget_s <= 0.0:
        env_b = os.environ.get("NANOTB_TRAIN_SECONDS", "").strip()
        if env_b:
            try:
                budget_s = float(env_b)
            except ValueError:
                budget_s = 0.0
    if budget_s <= 0.0:
        bjson = os.path.join(HERE, "budget.json")
        if os.path.isfile(bjson):
            try:
                budget_s = float(json.load(open(bjson)).get("seconds", 3600.0))
            except Exception:
                budget_s = 3600.0
        else:
            budget_s = 3600.0

    # 1. Load source /data/train ONLY (never touch /data/dev)
    train_split_dir = os.path.join(args.data, "train")
    src_toks, src_offs = load_source_tokens(train_split_dir)
    src_tok_path = resolve_source_tokenizer(args.data)
    src_dec = SourceDecoder(src_tok_path)

    # 2. Select unseen-repo holdout + seen-train probe BEFORE tokenizer fit
    if rank == 0:
        holdout_src_ids, seen_probe_src_ids = select_unseen_repo_holdout(
            src_toks, src_offs, src_dec, args.holdout_docs, args.seen_probe_docs, args.seed
        )
        t_tok0 = time.perf_counter()
        ctok = fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            exclude_src_set=set(holdout_src_ids),
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
        )
        tok_fit_s = round(time.perf_counter() - t_tok0, 2)
        custom_tok_path = os.path.join(args.out, "custom_tok.json")
        ctok.save(custom_tok_path)
        bcast = [custom_tok_path, holdout_src_ids, seen_probe_src_ids, tok_fit_s]
        print(
            f"[setup] CopyTikTok fitted: V={ctok.vocab_size} bos={ctok.bos_id} eos={ctok.eos_id} "
            f"in {tok_fit_s}s | holdout_docs={len(holdout_src_ids)} seen_probe={len(seen_probe_src_ids)}",
            flush=True,
        )
    else:
        bcast = [None, None, None, 0.0]

    if use_ddp:
        dist.broadcast_object_list(bcast, src=0)
    custom_tok_path, holdout_src_ids, seen_probe_src_ids, tok_fit_s = bcast
    if rank != 0:
        ctok = M.CopyTikTok.load(custom_tok_path)

    # 3. Parallel retokenize & 9-category role-tag /data/train
    retok_toks, retok_offs, doc_indices, tmp_dir, retok_s = retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    canon_lut = M.build_canonical_lut(ctok, ctok.vocab_size)
    tagger = ToolArgsTokenTagger(ctok, canon_lut)
    retok_cats, tag_s = pretag_corpus_parallel(
        retok_toks, retok_offs, tagger, ctok.eos_id, tmp_dir, rank, world, use_ddp
    )

    # Map source holdout set out of retokenized training indices
    holdout_src_set = set(holdout_src_ids)
    train_retok_ids = [i for i, src_i in enumerate(doc_indices.tolist()) if int(src_i) not in holdout_src_set]
    if not train_retok_ids:
        train_retok_ids = list(range(len(retok_offs)))

    # Prepare exact AgenticBPB holdout & seen-probe items (fast: 32 docs each)
    holdout_items = prepare_eval_sessions(
        src_toks, src_offs, src_dec, ctok, holdout_src_ids, max_tokens=args.eval_max_tokens
    )
    seen_probe_items = prepare_eval_sessions(
        src_toks, src_offs, src_dec, ctok, seen_probe_src_ids, max_tokens=args.eval_max_tokens
    )
    if rank == 0:
        print(
            f"[setup] retok={retok_s}s ({len(retok_toks)/1e6:.2f}M toks, {len(retok_offs)} docs) | "
            f"tag={tag_s}s | eval items: unseen={len(holdout_items)} seen={len(seen_probe_items)}",
            flush=True,
        )

    # 4. Build model + SurfaceEmbedding + train-only 1-step MTPHead + MuonH
    mc = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=args.hidden,
        inter=args.inter,
        layers=args.layers,
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        qk_l2_clip_threshold=2.0 * math.sqrt(args.head_dim),
        loop_gate_rank=args.loop_gate_rank,
        seq_len=args.seq_len,
        is_varloop=True,
    )
    model = M.InklingVarLoop(mc).to(device)
    model.init_weights(args.seed)

    if not args.no_surface_emb:
        surf_rows = LEX.surface_rows(ctok.pb, canon_lut, specials=list(ctok.special_tokens.values()))
        model.set_surface_rows(surf_rows)

    mtp_head = MTPHead(args.hidden, eps=mc["eps"]).to(device)
    mtp_opt = torch.optim.AdamW(
        mtp_head.parameters(), lr=0.0, betas=(0.9, 0.98), weight_decay=0.01, fused=device.type == "cuda"
    )

    opt = MuonH(model, wd_emb=args.wd_emb)
    pc = model.param_counts()

    # Record exact initial Frobenius norms for sphere-retracted Hyperball SWA
    sphere_keys = set()
    init_norms = {}
    for name, p in model.named_parameters():
        if name == "lm_head.weight" or (name.startswith("layers.") and p.ndim == 2):
            sphere_keys.add(name)
            init_norms[name] = float(torch.linalg.matrix_norm(p.detach().float()).item())

    global _ce_chunk_c, _adamh_c
    if args.compile and device.type == "cuda":
        M.compile_blocks()
        _ce_chunk_c = torch.compile(_ce_chunk_indexed)
        _adamh_c = torch.compile(_adamh)

    # Async DDP gradient reduction hooks (dense reduce on embed.weight — exact with SurfaceEmbedding!)
    gW = torch.zeros_like(model.lm_head.weight)
    works = {"muon": [], "head": [], "adam": []}
    if use_ddp:
        group_of = {}
        for p in opt.muon:
            group_of[p] = "muon"
        for p in opt.adam_params:
            group_of[p] = "adam"

        def _reduce_hook(p):
            works[group_of[p]].append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))

        for p in group_of:
            p.register_post_accumulate_grad_hook(_reduce_hook)

    def wait(group):
        for wk in works[group]:
            wk.wait()
        works[group] = []

    # 2-stage loader with CONSTANT N_per_gpu = args.seq_len
    s1_seq = min(args.stage1_seq_len, args.seq_len)
    if args.seq_len % s1_seq != 0:
        s1_seq = args.seq_len
    loader = StageWindowLoader(
        retok_toks, retok_cats, retok_offs, train_retok_ids,
        n_per_gpu=args.seq_len,
        stage1_seq=s1_seq,
        stage2_seq=args.seq_len,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        orphan_prefix=args.orphan_prefix,
        orphan_scale=args.orphan_scale,
        rank=rank,
        world=world,
        seed=42 + args.seed,
    )

    def fwd_bwd(ids, cu, mx, w_main, num_passes, emb_drop, head_drop, mtp_w):
        gW.zero_()
        h = model.hidden(ids, cu, mx, num_passes=num_passes, emb_drop=emb_drop)
        tgt1 = torch.roll(ids, -1)
        h_ce = F.dropout(h, p=head_drop, training=True) if head_drop > 0.0 else h
        loss_main = ChunkedCE.apply(h_ce, model.lm_head.weight, tgt1, w_main, args.ce_chunk, gW, 1.0)
        total_loss = loss_main
        if mtp_w > 0.0:
            tgt2 = torch.roll(ids, -2)
            # Valid MTP-2 positions: not crossing EOS at t or t+1, and not last 2 tokens of window
            w2 = w_main.clone()
            w2[tgt1 == ctok.eos_id] = 0.0
            w2 = w2 * torch.roll((w_main > 0).float(), -1)
            e_next = model.embed_lookup(tgt1).detach()
            h_mtp = mtp_head(h, e_next)
            loss_mtp = ChunkedCE.apply(h_mtp, model.lm_head.weight, tgt2, w2, args.ce_chunk, gW, mtp_w)
            total_loss = loss_main + loss_mtp
        total_loss.backward()
        if use_ddp:
            works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
        model.lm_head.weight.grad = gW
        if mtp_w > 0.0 and use_ddp:
            for p in mtp_head.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        return loss_main.detach()

    # 5. Warmup compile (p=5 then p=1) and reset initial weights/optimizer
    t_warm0 = time.perf_counter()
    init_sd = {k: v.clone() for k, v in model.state_dict().items()}
    init_mtp = {k: v.clone() for k, v in mtp_head.state_dict().items()}
    for warm_p in (5, 1):
        ids, cu, mx, wm, _ = loader.next_batch(device)
        fwd_bwd(ids, cu, mx, wm, num_passes=warm_p, emb_drop=args.emb_drop, head_drop=args.head_drop, mtp_w=args.mtp_weight)
        opt.step(0.0, 0.0, wait)
        for p in model.parameters():
            p.grad = None
        for p in mtp_head.parameters():
            p.grad = None
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    else:
        peak_gb = 0.0
    model.load_state_dict(init_sd)
    mtp_head.load_state_dict(init_mtp)
    opt.reset_state()
    del init_sd, init_mtp
    loader._build_epoch(0, 0)
    loader.tokens_seen = 0
    warm_s = round(time.perf_counter() - t_warm0, 2)

    setup_elapsed = time.perf_counter() - t_wall0
    train_budget_s = max(30.0, budget_s - setup_elapsed - args.eval_reserve_s)

    if rank == 0:
        print(
            f"[init] InklingVarLoop D={args.hidden} I={args.inter} L={args.layers} H={args.heads}/KV={args.kv_heads} "
            f"V={ctok.vocab_size} | tot={pc['total_params']/1e6:.2f}M non_emb={pc['non_embed_params']/1e6:.2f}M "
            f"log_p3={pc['logical_non_embed_passes_3']/1e6:.2f}M log_p5={pc['logical_non_embed_passes_5']/1e6:.2f}M | "
            f"warm={warm_s}s peak_vram={peak_gb:.2f}GB | setup={setup_elapsed:.1f}s train_budget={train_budget_s:.1f}s",
            flush=True,
        )

    # 6. Main training loop (rank-0 synchronized time/stage/pass broadcast + nanotb.clock)
    clock.init(args.out)
    swa_wide = SphereSWA(sphere_keys, init_norms)
    swa_tight = SphereSWA(sphere_keys, init_norms)
    last_swa_t = -1e9
    t_train0 = time.perf_counter()
    step = 0
    loss_buf = []
    pass_hist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
    sync_buf = torch.zeros(4, dtype=torch.float64, device=device)
    last_log_t = t_train0
    last_log_toks = 0
    milestone_logged = set()
    clock_ok = True

    while True:
        now = time.perf_counter()
        if rank == 0:
            elapsed = now - t_train0
            if args.max_steps > 0:
                frac = min(1.0, float(step) / float(args.max_steps))
                done = 1.0 if (step >= args.max_steps or not clock_ok) else 0.0
            else:
                frac = min(1.0, elapsed / train_budget_s)
                done = 1.0 if (elapsed >= train_budget_s or not clock_ok) else 0.0
            stage = 0 if (frac < args.stage1_end and s1_seq < args.seq_len) else 1
            n_passes = M.sample_num_passes(args.seed, step, frac=frac, cooldown_start=args.varloop_cooldown_start)
            sync_buf[0] = frac
            sync_buf[1] = float(n_passes)
            sync_buf[2] = float(stage)
            sync_buf[3] = done
        if use_ddp:
            dist.broadcast(sync_buf, src=0)
        frac = float(sync_buf[0].item())
        n_passes = int(sync_buf[1].item())
        stage = int(sync_buf[2].item())
        if sync_buf[3].item() >= 0.5:
            break

        loader.set_stage(stage)
        lrf = lr_schedule(step, frac, args.warmup_steps, args.plateau_end, args.min_lr_frac)
        cur_lr = args.peak_lr * lrf
        cur_alr = args.peak_alr * lrf

        # Anneal dropout and auxiliary MTP cleanly to 0 before final cooldown/SWA
        reg_scale = max(0.0, min(1.0, (0.85 - frac) / 0.15)) if frac > 0.70 else 1.0
        cur_edrop = args.emb_drop * reg_scale
        cur_hdrop = args.head_drop * reg_scale
        cur_mtp = args.mtp_weight * (max(0.0, min(1.0, (0.85 - frac) / 0.10)) if frac > 0.75 else 1.0)

        ids, cu, mx, wm, T_cur = loader.next_batch(device)
        clock.start()
        loss_val = fwd_bwd(ids, cu, mx, wm, n_passes, cur_edrop, cur_hdrop, cur_mtp)
        st = opt.step(cur_lr, cur_alr, wait)
        if cur_mtp > 0.0:
            for grp in mtp_opt.param_groups:
                grp["lr"] = cur_alr
            torch.nn.utils.clip_grad_norm_(mtp_head.parameters(), 1.0)
            mtp_opt.step()

        for p in model.parameters():
            p.grad = None
        for p in mtp_head.parameters():
            p.grad = None
        clock_ok = clock.stop()

        step += 1
        pass_hist[n_passes] += 1
        loss_buf.append(loss_val)

        # Dual-window Frobenius-sphere SWA snapshots (rank 0 only)
        if rank == 0 and frac >= args.swa_wide_start:
            now_s = time.perf_counter()
            take_snap = (args.max_steps > 0 and (step % max(1, args.max_steps // 6) == 0)) or (
                args.max_steps == 0 and (now_s - last_swa_t >= args.swa_every_s)
            )
            if take_snap:
                swa_wide.add(model)
                if frac >= args.swa_tight_start:
                    swa_tight.add(model)
                last_swa_t = now_s

        # Periodic throughput + loss logging
        if step % args.log_every == 0 or step <= 3:
            if rank == 0:
                t_now = time.perf_counter()
                dt = max(1e-3, t_now - last_log_t)
                dtoks = loader.tokens_seen - last_log_toks
                tok_s = dtoks / dt
                mean_l = float(torch.stack(loss_buf).float().mean().item())
                print(
                    f"[step {step:5d}] frac={frac:.3f} T={T_cur} p={n_passes} loss={mean_l:.4f} "
                    f"lr={cur_lr:.5f} mtp={cur_mtp:.3f} tok/s={tok_s/1e3:.1f}K toks={loader.tokens_seen/1e9:.3f}B "
                    f"ep={loader.epoch} wall={t_now - t_wall0:.1f}s",
                    flush=True,
                )
                last_log_t = t_now
                last_log_toks = loader.tokens_seen
            loss_buf.clear()

        # Mid-run memorization-gap probe at 50% (only in full runs)
        if args.max_steps == 0 and 50 not in milestone_logged and frac >= 0.50:
            milestone_logged.add(50)
            u_bpb = eval_bpb_single(model, holdout_items, args.seq_len, ctok.eos_id, 3, rank, world, device, use_ddp)
            s_bpb = eval_bpb_single(model, seen_probe_items, args.seq_len, ctok.eos_id, 3, rank, world, device, use_ddp)
            if rank == 0:
                print(
                    f"[probe@50%] unseen_bpb(p=3)={u_bpb:.5f} seen_bpb(p=3)={s_bpb:.5f} gap={u_bpb - s_bpb:+.5f}",
                    flush=True,
                )
            model.train()

    train_wall_s = time.perf_counter() - t_train0
    if rank == 0:
        swa_wide.add(model)
        swa_tight.add(model)

    # 7. Dual-Window Frobenius-Sphere SWA Selection on 32 Unseen-Repo Holdout Docs
    t_eval0 = time.perf_counter()
    final_sd_cpu = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
    candidates = [("final", final_sd_cpu)]
    if rank == 0:
        w_sd = swa_wide.materialize()
        t_sd = swa_tight.materialize()
        if w_sd is not None and swa_wide.count >= 2:
            candidates.append(("swa_wide", w_sd))
        if t_sd is not None and swa_tight.count >= 2:
            candidates.append(("swa_tight", t_sd))
        if w_sd is not None and t_sd is not None and swa_wide.count >= 2 and swa_tight.count >= 2:
            candidates.append(("swa_blend50", blend_sphere_states(w_sd, t_sd, 0.5, sphere_keys, init_norms)))
        cand_names = [c[0] for c in candidates]
    else:
        cand_names = None

    if use_ddp:
        obj = [cand_names]
        dist.broadcast_object_list(obj, src=0)
        cand_names = obj[0]

    swa_scores = {}
    best_swa_name, best_swa_bpb = "final", 1e9
    cand_dict = dict(candidates) if rank == 0 else {}

    for cname in cand_names:
        if rank == 0:
            model.load_state_dict(cand_dict[cname])
        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
        bpb = eval_bpb_single(model, holdout_items, args.seq_len, ctok.eos_id, 3, rank, world, device, use_ddp)
        swa_scores[cname] = round(bpb, 6)
        if bpb < best_swa_bpb:
            best_swa_bpb = bpb
            best_swa_name = cname

    # Load winning SWA candidate across all ranks
    if rank == 0:
        model.load_state_dict(cand_dict[best_swa_name])
        print(f"[swa] scores(p=3)={swa_scores} -> WINNER={best_swa_name} ({best_swa_bpb:.5f})", flush=True)
    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    # 8. Shared-Prefix Multi-Depth Self-Ensemble Selection in ONE pass across 8 GPUs
    eval_modes = [
        ("p3", {3: 1.0}),
        ("p4", {4: 1.0}),
        ("p5", {5: 1.0}),
        ("ens_3_5_40_60", {3: 0.40, 5: 0.60}),
        ("ens_3_5_25_75", {3: 0.25, 5: 0.75}),
        ("ens_3_4_5", {3: 0.25, 4: 0.30, 5: 0.45}),
    ]
    mode_scores = eval_bpb_multi_modes(
        model, holdout_items, args.seq_len, ctok.eos_id, eval_modes, rank, world, device, use_ddp
    )
    single_best_name = min(("p3", "p4", "p5"), key=lambda k: mode_scores[k])
    single_best_bpb = mode_scores[single_best_name]
    overall_best_name = min(mode_scores.keys(), key=lambda k: mode_scores[k])
    overall_best_bpb = mode_scores[overall_best_name]
    # Adopt ensemble only if it beats best single depth by >= 0.00015 BPB
    if overall_best_name not in ("p3", "p4", "p5") and (single_best_bpb - overall_best_bpb) >= 0.00015:
        chosen_mode_name = overall_best_name
    else:
        chosen_mode_name = single_best_name
    chosen_pw = dict(eval_modes)[chosen_mode_name]

    # Measure final seen-train vs unseen-holdout memorization gap
    seen_bpb_p3 = eval_bpb_single(model, seen_probe_items, args.seq_len, ctok.eos_id, 3, rank, world, device, use_ddp)
    eval_s = round(time.perf_counter() - t_eval0, 2)

    if rank == 0:
        print(
            f"[depth/ens] scores={ {k: round(v, 5) for k, v in mode_scores.items()} } -> "
            f"CHOSEN={chosen_mode_name} ({mode_scores[chosen_mode_name]:.5f}) | "
            f"seen_p3={seen_bpb_p3:.5f} unseen_p3={mode_scores['p3']:.5f} gap={mode_scores['p3'] - seen_bpb_p3:+.5f} | "
            f"eval={eval_s}s",
            flush=True,
        )

        # Fold SurfaceEmbedding into embed.weight -> 0.0s inference overhead!
        model.fold_surface_rows()

        # Save model.pt, config.json, summary.json atomically
        ckpt_tmp = os.path.join(args.out, "model.pt.tmp")
        ckpt_dst = os.path.join(args.out, "model.pt")
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_tmp)
        os.replace(ckpt_tmp, ckpt_dst)

        inf_cfg = (
            {"num_passes": int(next(iter(chosen_pw.keys()))), "pass_weights": None, "mode": chosen_mode_name}
            if len(chosen_pw) == 1
            else {
                "num_passes": int(max(chosen_pw.keys())),
                "pass_weights": {str(k): float(v) for k, v in chosen_pw.items()},
                "mode": chosen_mode_name,
            }
        )
        cfg_out = {
            "arch": "inkling_varloop_scaled",
            "model": mc,
            "inference": inf_cfg,
            "tokenizer": "custom_tok.json",
        }
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(cfg_out, f, indent=2)

        total_wall = round(time.perf_counter() - t_wall0, 2)
        summary = {
            "steps": step,
            "tokens_seen": int(loader.tokens_seen),
            "epochs_completed": int(loader.epoch),
            "pass_hist": pass_hist,
            "params": pc,
            "setup_s": round(setup_elapsed, 2),
            "tok_fit_s": tok_fit_s,
            "retok_s": retok_s,
            "tag_s": tag_s,
            "warm_s": warm_s,
            "train_wall_s": round(train_wall_s, 2),
            "eval_s": eval_s,
            "total_wall_s": total_wall,
            "peak_vram_gb": round(peak_gb, 2),
            "swa_scores_p3": swa_scores,
            "swa_winner": best_swa_name,
            "depth_mode_scores": {k: round(v, 6) for k, v in mode_scores.items()},
            "chosen_inference": inf_cfg,
            "seen_probe_bpb_p3": round(seen_bpb_p3, 6),
            "unseen_holdout_bpb_p3": round(mode_scores["p3"], 6),
            "memorization_gap_p3": round(mode_scores["p3"] - seen_bpb_p3, 6),
        }
        with open(os.path.join(args.out, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[done] saved to {args.out} | total_wall={total_wall}s", flush=True)

    if use_ddp:
        dist.barrier()
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
