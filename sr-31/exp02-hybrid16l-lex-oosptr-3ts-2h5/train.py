"""Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + Inter-Layer Fused IsoCTW U-GAU
+ `IsoHomoCopyTikTok` + 396-CTA Branchless BF16 SMEM `HomoConj-CE` + Sync-Free `TF-MTP-{2,3}`
+ Zero-Padding 2-Bucket ZeRO-1 `ShardedSplitMuonH` + Horizon-b2 SDE Critical-Batch
+ Strictly In-Clock Unified Bijective-Conjugate / Cache-Tilted 3TS Krause-RMS DynEval (`nanotb-16/exp10`).
"""
import os
import tempfile
import time

_PROC_T0 = time.perf_counter()

# Per-rank isolated $TMPDIR JIT caches BEFORE `import torch` / `triton` to avoid GPFS lock races
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = os.path.join(tempfile.gettempdir(), f"nanotb_jit_{os.getuid()}_r{_local_rank_env}")
os.environ.setdefault("TRITON_CACHE_DIR", os.path.join(_jit_root, "triton"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(_jit_root, "inductor"))
os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(_jit_root, "torch_ext"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import collections
import datetime
import gzip
import hashlib
import heapq
import json
import math
import queue
import re
import shutil
import sys
import threading
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
_nanotb_root = os.environ.get("NANOTB_ROOT")
if _nanotb_root and os.path.isdir(os.path.join(_nanotb_root, "nanotb")) and _nanotb_root not in sys.path:
    sys.path.append(_nanotb_root)

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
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
REPO_RE = re.compile(
    r"(?:^|\s|[\"'(/`])(?:testbed/)?([A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+(?:-\d+)?)",
    re.MULTILINE,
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
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.92)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,1024,2048,8192,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_ptr_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # 3-Stage Native-32K Critical-Batch + SDE Step/Beta2 Scaling + Clock-WSD + MomCooldown
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Within-Repo PPS + Golden-Ratio Antithetic 1-Win Rotating FFD (pure fraction, zero split-fitted constants)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=256)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=110.0)
    # IsoHomoCopyTikTok Repo-Stratified `4200 x 4K` + `10% <tool_call>` BPE tokenizer (`V=32,768`)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=4200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=42.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.12)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    ap.add_argument("--fast_tokens_bin", type=int, default=1)
    # 9-Category Transducer-Canonicalized Copy/Hindsight Weights + HomoConj-CE + Sync-Free TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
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
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Gen-10 396-CTA Branchless Pure-BF16 SMEM CE + Strictly In-Clock Unified 3TS DynEval
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=40)
    ap.add_argument("--dyn_chunk", type=int, default=512)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--target_seconds", type=float, default=8650.0,
                    help="target total wall budget in speedrun mode when budget.json omits 'seconds'")
    ap.add_argument("--use_pointer", type=int, default=1)
    ap.add_argument("--use_suffix_resp_ce", type=int, default=0)
    ap.add_argument("--ptr_oos_docs", type=int, default=128)
    ap.add_argument("--ptr_docs_per_rank", type=int, default=48)
    ap.add_argument("--ptr_steps_per_doc", type=int, default=5)
    ap.add_argument("--enable_swiglu_tta", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--emb_wd", type=float, default=0.02)
    ap.add_argument("--emb_drop", type=float, default=0.02)
    ap.add_argument("--head_drop", type=float, default=0.025)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.92)
    ap.add_argument("--swa_snaps", type=int, default=24)
    ap.add_argument("--val_curve_probes", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


# ------------------------------------ /data/train-only parallel session streaming + CopyTikTok BPE fit & retok
_BOS_STR = "<|begin_of_text|>"
_EOS_STR = "<|end_of_text|>"
_EXTRA_SPECIAL_RE = re.compile(r"<\|[A-Za-z0-9_]{1,48}\|>")


def _render_trace_fallback(d: dict) -> str:
    """Renders structured trace records if only traces.jsonl(.gz) is present inside /data/train."""
    if isinstance(d.get("text"), str):
        return d["text"]
    parts = [_BOS_STR]
    sys_s = d.get("system")
    if sys_s:
        parts.append(f"<|start_header_id|>system<|end_header_id|>\n{sys_s}<|eot_id|>")
    for msg in d.get("messages") or ():
        role = msg.get("role") or "user"
        parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n")
        if role == "assistant":
            th = msg.get("thinking")
            if th:
                parts.append(f"<think>\n{th}\n</think>\n")
            cnt = msg.get("content")
            if cnt:
                parts.append(str(cnt))
            for tc in msg.get("tool_calls") or ():
                if cnt or th:
                    parts.append("\n")
                nm = tc.get("name", "")
                ag = tc.get("arguments", "{}")
                parts.append(f'<tool_call>\n{{"name": {json.dumps(nm)}, "arguments": {ag}}}\n</tool_call>')
            parts.append("<|eot_id|>")
        elif role == "tool":
            parts.append(f"<tool_response>{msg.get('content') or ''}</tool_response><|eot_id|>")
        else:
            parts.append(f"{msg.get('content') or ''}<|eot_id|>")
    return "".join(parts)


def _iter_jsonl_bytes(path: str):
    """Fast streaming line iterator over .jsonl.gz or .jsonl inside /data/train."""
    if path.endswith(".gz"):
        try:
            import pyarrow as pa
            rem = bytearray()
            with pa.input_stream(path, compression="gzip") as stream:
                while True:
                    chunk = stream.read(4 << 20)
                    if not chunk:
                        break
                    pos = 0
                    while True:
                        nl = chunk.find(b"\n", pos)
                        if nl < 0:
                            rem.extend(chunk[pos:])
                            break
                        if rem:
                            rem.extend(chunk[pos:nl])
                            yield bytes(rem)
                            rem.clear()
                        else:
                            yield chunk[pos:nl]
                        pos = nl + 1
            if rem:
                yield bytes(rem)
            return
        except Exception:
            pass
        with gzip.open(path, "rb") as gf:
            for line in gf:
                yield line.rstrip(b"\r\n")
    else:
        with open(path, "rb") as fp:
            for line in fp:
                yield line.rstrip(b"\r\n")


def load_train_sessions_parallel(split_dir: str, rank: int, world: int, use_ddp: bool, max_docs: int = 0):
    """Reads session texts and metadata strictly from `--data/train` across DDP ranks (zero external files)."""
    t0 = time.perf_counter()
    src_path = None
    for fn in ("sessions.jsonl.gz", "sessions.jsonl", "traces.jsonl.gz", "traces.jsonl"):
        cand = os.path.join(split_dir, fn)
        if os.path.isfile(cand):
            src_path = cand
            break
    if src_path is None:
        raise FileNotFoundError(f"No sessions.jsonl(.gz) or traces.jsonl(.gz) found in {split_dir}")

    offs_hint_path = os.path.join(split_dir, "offsets.npy")
    expected_n = 0
    if os.path.isfile(offs_hint_path):
        try:
            expected_n = int(len(np.load(offs_hint_path, mmap_mode="r")))
        except Exception:
            expected_n = 0
    if max_docs > 0 and expected_n > max_docs:
        expected_n = int(max_docs)

    use_contig = expected_n >= max(1, world)
    if use_contig:
        bounds = np.linspace(0, expected_n, world + 1, dtype=np.int64)
        lo_idx, hi_idx = int(bounds[rank]), int(bounds[rank + 1])
    else:
        lo_idx, hi_idx = 0, (max_docs if max_docs > 0 else (1 << 60))

    local_docs = {}
    local_meta = []
    line_idx = 0
    for raw_line in _iter_jsonl_bytes(src_path):
        if not raw_line:
            continue
        if max_docs > 0 and line_idx >= max_docs:
            break
        if use_contig:
            if line_idx < lo_idx:
                line_idx += 1
                continue
            if line_idx >= hi_idx:
                break
        elif (line_idx % world) != rank:
            line_idx += 1
            continue

        d = json.loads(raw_line)
        txt = _render_trace_fallback(d)
        hb = txt.startswith(_BOS_STR)
        s0 = len(_BOS_STR) if hb else 0
        he_raw = txt.endswith(_EOS_STR)
        s1 = (len(txt) - len(_EOS_STR)) if (he_raw and len(txt) - len(_EOS_STR) >= s0) else len(txt)
        body = txt[s0:s1]

        rv = d.get("resolved")
        rvi = -1 if rv is None else int(bool(rv))
        rk = str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " ")
        ik = str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " ")
        local_docs[line_idx] = (body, hb, True)
        local_meta.append((line_idx, rvi, rk, ik, len(body)))
        line_idx += 1

    if use_ddp:
        gathered_meta = [None] * world
        dist.all_gather_object(gathered_meta, local_meta)
    else:
        gathered_meta = [local_meta]

    all_rows = [row for part in gathered_meta if part for row in part]
    all_rows.sort(key=lambda x: x[0])
    n_total = len(all_rows)
    res_arr = np.full(n_total, -1, dtype=np.int8)
    repos = [""] * n_total
    insts = [""] * n_total
    char_lens = np.zeros(n_total, dtype=np.int64)

    if n_total > 0 and all_rows[-1][0] == n_total - 1:
        for g_i, rvi, rk, ik, clen in all_rows:
            res_arr[g_i] = rvi
            repos[g_i] = rk
            insts[g_i] = ik
            char_lens[g_i] = clen
    else:
        remap = {}
        for new_i, (old_i, rvi, rk, ik, clen) in enumerate(all_rows):
            remap[old_i] = new_i
            res_arr[new_i] = rvi
            repos[new_i] = rk
            insts[new_i] = ik
            char_lens[new_i] = clen
        local_docs = {remap[k]: v for k, v in local_docs.items() if k in remap}

    elapsed = round(time.perf_counter() - t0, 2)
    return n_total, char_lens, local_docs, (res_arr, repos, insts), elapsed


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


_RE_REPO_PATH_STR = re.compile(
    r"(?:/(?:workspace|testbed|repo|app|src|code|work|projects?|home/[^/\s\"']+)/)([A-Za-z0-9][A-Za-z0-9_.\-]{1,63})(?:/|\b)"
)


def _hash64_nonzero(b: bytes) -> int:
    h = int.from_bytes(hashlib.blake2b(b, digest_size=8).digest(), "little", signed=False) & 0x7FFFFFFFFFFFFFFF
    return h if h != 0 else 1


def _extract_repo_hash_str(s: str, user_start: int = 0) -> int:
    """Zero-gzip repository fingerprint strictly after the shared system header."""
    scan = s[user_start:user_start + 32768] if user_start > 0 else s[:32768]
    c = collections.Counter()
    for m in _RE_REPO_PATH_STR.finditer(scan):
        name = m.group(1).lower()
        if name not in ("tmp", "var", "usr", "bin", "etc", "opt", "lib", "dev", "proc", "root", "venv", "conda"):
            c[name] += 1
    if not c:
        return 0
    return _hash64_nonzero(c.most_common(1)[0][0].encode("utf-8"))


def fit_copy_tokenizer_parallel(
    n_total: int,
    local_docs: dict,
    target_vocab: int,
    fit_docs: int,
    seed: int,
    rank: int,
    world: int,
    use_ddp: bool,
    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,
    exclude_src_set=None,
    slice_toks: int = 4096,
    max_mb: float = 76.0,
    tc_frac: float = 0.10,
) -> M.CopyTikTok:
    """Fits a lossless IsoHomoCopy-Aligned byte-level BPE tokenizer across full repo breadth on `--data/train` ONLY."""
    excl = exclude_src_set or set()
    avail = [i for i in range(n_total) if i not in excl]
    if not avail:
        avail = list(range(n_total))
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(fit_docs)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(max_mb)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(tc_frac))))
    sl_chars = max(2048, int(slice_toks) * 4)

    cand_n = min(n_avail, max(n_fit, int(n_fit * 1.6)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)
    u_draws = rng.random(len(cand_idxs))

    my_slices = []
    for k_i, idx in enumerate(cand_idxs):
        rec = local_docs.get(idx)
        if rec is None:
            continue
        body = rec[0]
        L = len(body)
        if L <= 8:
            continue
        if L <= sl_chars:
            s = body
        elif k_i % 20 == 0:
            s = body[:sl_chars]
        else:
            h_end = min(L, max(sl_chars, L // 4))
            p_eot = body.find("<|eot_id|>", 0, h_end)
            sys_end = (p_eot + 10) if p_eot >= 0 else 0
            sys_skip = min(sys_end, max(0, L - sl_chars))
            max_lo = max(sys_skip, L - sl_chars)
            off_c = sys_skip + int(u_draws[k_i] * (max_lo - sys_skip + 1)) if max_lo > sys_skip else sys_skip
            off_c = min(off_c, max_lo)
            s = body[off_c:off_c + sl_chars]
        if s:
            my_slices.append((k_i, s))

    if use_ddp:
        gathered_slices = [None] * world
        dist.all_gather_object(gathered_slices, my_slices)
    else:
        gathered_slices = [my_slices]
    del my_slices

    if rank != 0:
        return None

    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    ordered_slices = [item for part in gathered_slices if part for item in part]
    ordered_slices.sort(key=lambda x: x[0])
    del gathered_slices

    texts = []
    overflow = []
    seen_repos = set()
    raw_bytes = 0
    for _, s in ordered_slices:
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
    del ordered_slices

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
    for m_sp in _EXTRA_SPECIAL_RE.finditer(sample_join):
        content = m_sp.group(0)
        if content not in special_set and "reserved_special_token" not in content:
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

    bos_id = special_map["<|begin_of_text|>"]
    eos_id = special_map["<|end_of_text|>"]
    ctok = M.CopyTikTok(
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_map,
        vocab_size=vocab_size,
        bos_id=bos_id,
        eos_id=eos_id,
    )

    for s in texts[:min(8, len(texts))]:
        ids = ctok.encode(s)
        assert ctok.decode(ids) == s, "CopyTikTok roundtrip verification failed!"
        offs = ctok.token_offsets(s)
        assert len(offs) == len(ids), "CopyTikTok token_offsets length mismatch!"
        if offs:
            assert offs[0][0] == 0 and offs[-1][1] == len(s), "CopyTikTok token_offsets boundary mismatch!"
    return ctok


def _pick_retok_dir(est_bytes: int, fallback_parent: str) -> str:
    need = int(est_bytes * 2.6) + (4 << 30)  # room for merged.u16 + merged_cats.u8 + temporary shards
    for base in ("/dev/shm", tempfile.gettempdir(), fallback_parent):
        try:
            if os.path.isdir(base) and os.access(base, os.W_OK):
                if shutil.disk_usage(base).free > need:
                    return tempfile.mkdtemp(prefix="nanotb_retok_", dir=base)
        except OSError:
            continue
    return tempfile.mkdtemp(prefix="nanotb_retok_")


def retokenize_corpus_parallel(
    n_total: int,
    char_lens: np.ndarray,
    local_docs: dict,
    ctok: M.CopyTikTok,
    args,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Re-tokenizes `--data/train` across all DDP ranks in parallel into a shared `np.uint16` memmap."""
    t0 = time.perf_counter()
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(12, n_cpu // max(1, world)))

    if rank == 0:
        if 0 < args.max_steps <= 16 and args.seq_len < 8192:
            n_use = min(n_total, max(96, args.max_steps * args.batch * 10))
            cal_mb_s = 0.0
        else:
            loc_keys = sorted(local_docs.keys())
            cal_keys = loc_keys[:min(len(loc_keys), 24)]
            cal_texts = [local_docs[i][0] for i in cal_keys]
            cal_bytes = sum(len(s.encode("utf-8")) for s in cal_texts)
            if cal_texts and cal_bytes > 0:
                tc0 = time.perf_counter()
                ctok.encode_batch(cal_texts, num_threads=threads_per_rank)
                tc = max(1e-3, time.perf_counter() - tc0)
                cal_mb_s = (cal_bytes / 1e6) / tc
                est_total_mb = float(char_lens.sum()) / 1e6
                est_wall_s = est_total_mb / max(0.5, cal_mb_s * world * 0.85)
                if est_wall_s <= args.retok_max_s:
                    n_use = n_total
                else:
                    frac = max(0.55, min(1.0, args.retok_max_s / est_wall_s))
                    n_use = min(n_total, max(1, int(round(n_total * frac))))
            else:
                n_use = n_total
                cal_mb_s = 0.0
        est_toks = max(1 << 20, int(float(char_lens.sum()) * (n_use / max(1, n_total)) * 0.30)) if n_total else (1 << 20)
        tmp_dir = _pick_retok_dir(est_toks * 2, args.out)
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

    my_pairs = [(u_i, int(src_i)) for u_i, src_i in enumerate(doc_indices) if int(src_i) in local_docs]
    is_contig_u = (
        len(my_pairs) == 0
        or (my_pairs[-1][0] - my_pairs[0][0] + 1 == len(my_pairs))
    )
    if use_ddp:
        contig_flags = [None] * world
        dist.all_gather_object(contig_flags, (is_contig_u, my_pairs[0][0] if my_pairs else -1, len(my_pairs)))
        all_contig = all(f[0] for f in contig_flags)
        non_empty = [f for f in contig_flags if f[2] > 0]
        all_ordered = all(a[1] + a[2] == b[1] for a, b in zip(non_empty, non_empty[1:]))
        fast_contig = all_contig and all_ordered
    else:
        fast_contig = is_contig_u

    bos_id, eos_id = ctok.bos_id, ctok.eos_id
    bs_enc = 64

    if fast_contig:
        shard_path = os.path.join(tmp_dir, f"shard_{rank}.u16")
        my_lens = []
        with open(shard_path, "wb") as f_sh:
            for i0 in range(0, len(my_pairs), bs_enc):
                batch_p = my_pairs[i0:i0 + bs_enc]
                texts = []
                flags = []
                for _, src_idx in batch_p:
                    s, hb, he = local_docs[src_idx]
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
        total_toks = max(1, sum(shard_toks))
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
    else:
        my_enc = []
        my_u_lens = []
        for i0 in range(0, len(my_pairs), bs_enc):
            batch_p = my_pairs[i0:i0 + bs_enc]
            texts = [local_docs[src_idx][0] for _, src_idx in batch_p]
            flags = [(local_docs[src_idx][1], local_docs[src_idx][2]) for _, src_idx in batch_p]
            enc_list = ctok.encode_batch(texts, num_threads=threads_per_rank)
            for (u_i, _), ids, (hb, he) in zip(batch_p, enc_list, flags):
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
                my_enc.append((u_i, arr))
                my_u_lens.append((u_i, n_i))
        if use_ddp:
            gathered_ul = [None] * world
            dist.all_gather_object(gathered_ul, my_u_lens)
        else:
            gathered_ul = [my_u_lens]
        flat_lens = np.zeros(len(doc_indices), dtype=np.int64)
        for part in gathered_ul:
            if part:
                for u_i, n_i in part:
                    flat_lens[u_i] = n_i
        total_toks = max(1, int(flat_lens.sum()))
        merged_path = os.path.join(tmp_dir, "merged.u16")
        if rank == 0:
            with open(merged_path, "wb") as f_m:
                f_m.truncate(total_toks * 2)
        if use_ddp:
            dist.barrier()
        ends_tmp = np.cumsum(flat_lens)
        starts_tmp = np.zeros_like(ends_tmp)
        if len(ends_tmp) > 1:
            starts_tmp[1:] = ends_tmp[:-1]
        mm_w = np.memmap(merged_path, dtype=np.uint16, mode="r+", shape=(total_toks,))
        for u_i, arr in my_enc:
            mm_w[starts_tmp[u_i]:ends_tmp[u_i]] = arr
        mm_w.flush()
        del mm_w, my_enc
        if use_ddp:
            dist.barrier()

    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    new_offs = np.stack([starts, ends], axis=1)
    new_toks = np.memmap(merged_path, dtype=np.uint16, mode="r", shape=(int(ends[-1]),))
    elapsed = time.perf_counter() - t0
    return new_toks, new_offs, doc_indices, tmp_dir, {
        "n_docs": int(len(new_offs)),
        "n_total_docs": int(n_total),
        "total_toks": int(ends[-1]),
        "retok_s": round(elapsed, 2),
        "cal_mb_s_per_rank": round(cal_mb_s, 2),
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
    }


# --------- exact 9-category escape-aware prequential + hindsight copy-source tagger (`merged_cats.u8`)
class ToolArgsTokenTagger:
    """Exact byte-level + escape-aware 2-gram 9-category classifier operating on CopyTikTok uint16 slices.

    Categories (`0..8`):
      0: `tool_dead`  (<tool_response> tokens never reused in later tool_args)
      1: `sys`        (system header/prompt)
      2: `user`       (user prompt)
      3: `think_dead` (<think> tokens never reused in later tool_args)
      4: `reply`      (assistant natural-language reply outside <think>/<tool_call>)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose 2-gram was NOT seen earlier raw or RFC-8259-escaped)
      7: `args_copy`  (copied tool_args token whose 2-gram WAS seen earlier raw or RFC-8259-escaped)
      8: `copy_src`   (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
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
        if rl > 1:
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
                    b_raw = b"".join(pb[int(t)] for t in body_ids)
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)
                    last_b = ends - 1
                    valid_tok = lens > 0

                    pos = 0
                    if b_raw.startswith(b"\n"):
                        pos = 1
                    if b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[:len(body_ids)]
                    is_think = valid_tok & (last_b < pos)
                    body_cat[is_think] = 3

                    tc_spans = [(m.start(), m.end()) for m in TOOL_B.finditer(b_raw, pos)]
                    arg_spans = [(m.start(1), m.end(1)) for m in ARGS_B.finditer(b_raw, pos)]
                    is_sc = valid_tok & (last_b >= pos)
                    if tc_spans:
                        ts_arr = np.array([x[0] for x in tc_spans], dtype=np.int64)
                        te_arr = np.array([x[1] for x in tc_spans], dtype=np.int64)
                        jt = np.searchsorted(ts_arr, last_b, side="right") - 1
                        is_tc = is_sc & (jt >= 0) & (last_b < te_arr[np.clip(jt, 0, None)])
                        body_cat[is_tc] = 5
                    if arg_spans:
                        s_arr = np.array([x[0] for x in arg_spans], dtype=np.int64)
                        e_arr = np.array([x[1] for x in arg_spans], dtype=np.int64)
                        j = np.searchsorted(s_arr, last_b, side="right") - 1
                        is_arg = is_sc & (j >= 0) & (last_b < e_arr[np.clip(j, 0, None)])
                        body_cat[is_arg] = 6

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

        # Collision-free transducer-canonicalized prequential split (6 vs 7) + hindsight copy-source tag (8):
        # `canon_lut` maps single/double-escaped JSON tokens -> raw AND `cat -n` gutters (`\n    43\t`) -> `\n`,
        # matching `<tool_args>` lines copied from `cat -n` `<tool_response>` outputs in ONE exact `searchsorted` pass.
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

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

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
    """Tags all sessions in `toks` ONCE across all `world` ranks in parallel before `clock.init()`,
    writing `merged_cats.u8` (`1 byte/tok`, bit-exact to per-step `tag_session_slice`).
    """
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
            buf_parts = []
            buf_start = int(offs[d0, 0])
            buf_bytes = 0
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


def probe_corpus_adaptation(cats_mmap: np.ndarray, offs: np.ndarray, args):
    """9-category corpus probe (`0s` overhead via pre-tagged `cats_mmap`) with dataset-agnostic fallback."""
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


# ---------------------- Within-Repo PPS + Golden-Ratio Epoch Resampler + Unseen Holdout Split + 1-Win Serpentine FFD
def _find_first_asst_pos(head: np.ndarray, tagger) -> int:
    if tagger is None or not getattr(tagger, "enabled", False):
        return -1
    sh_positions = np.flatnonzero(head == tagger.sh_id)
    for p in sh_positions:
        p_i = int(p)
        if tagger._match_role(head, p_i, tagger.asst_ids, tagger.eh_id):
            return p_i
    return -1


def compute_prompt_hashes_and_shards(toks, offs: np.ndarray, tagger, n_shards: int, seed: int):
    """Computes 64-bit prompt hashes, session hashes, and antithetic shard assignments."""
    n = len(offs)
    if n == 0:
        return np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.uint64), np.zeros(0, dtype=np.int32), 0, 1
    eot_id = getattr(tagger, "eot_id", None) if tagger is not None else None
    prompt_hashes = np.empty(n, dtype=np.uint64)
    sess_hashes = np.empty(n, dtype=np.uint64)
    by_prompt = collections.defaultdict(list)
    for s in range(n):
        slo, shi = int(offs[s, 0]), int(offs[s, 1])
        head = np.asarray(toks[slo:min(shi, slo + 4096)])
        end_u = _find_first_asst_pos(head, tagger)
        if end_u < 0 and shi - slo > 4096:
            head = np.asarray(toks[slo:min(shi, slo + 32768)])
            end_u = _find_first_asst_pos(head, tagger)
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
        by_prompt[ph].append(s)

    eff_shards = int(n_shards) if (n_shards > 1 and n >= max(64, int(n_shards) * 4)) else 1
    if eff_shards <= 1:
        return prompt_hashes, sess_hashes, np.zeros(n, dtype=np.int32), len(by_prompt), 1

    rng = np.random.default_rng((seed, 314159))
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
    return prompt_hashes, sess_hashes, shard_of, len(by_prompt), eff_shards


def pick_unseen_holdout_docs(offs: np.ndarray, meta, prompt_hashes: np.ndarray, k_holdout: int, seed: int, seq_len: int):
    """Picks up to `k_holdout` singleton-repo (or singleton-prompt) sessions strictly from `--data/train`."""
    n = len(offs)
    if k_holdout <= 0 or n < max(24, k_holdout * 4):
        return []
    lens = offs[:, 1] - offs[:, 0]
    min_l = int(max(512, min(seq_len // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(seq_len, float(np.quantile(lens, 0.90))))

    if meta is not None:
        _, repos, _ = meta
        rc = collections.Counter(r for r in repos if r)
        singletons = [i for i in range(n) if repos[i] and rc[repos[i]] == 1 and min_l <= lens[i] <= max_l]
    else:
        singletons = []

    if len(singletons) < k_holdout:
        pc = collections.Counter(int(x) for x in prompt_hashes)
        extra = [i for i in range(n) if pc[int(prompt_hashes[i])] == 1 and min_l <= lens[i] <= max_l and i not in set(singletons)]
        singletons.extend(extra)
    if len(singletons) < k_holdout:
        extra2 = [i for i in range(n) if lens[i] >= min_l and i not in set(singletons)]
        singletons.extend(extra2)
    if not singletons:
        return []

    rng = np.random.default_rng((seed, 271828))
    rng.shuffle(singletons)
    return sorted(int(x) for x in singletons[:k_holdout])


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
    """Within-Repo Token-Weighted Normalized Adaptive Selection, excluding `holdout_set`."""
    N = len(offs)
    if N == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.int32), {"n_tot": 0}

    lens = (offs[:, 1] - offs[:, 0]).astype(np.int64)
    eff_L = np.minimum(lens, T).astype(np.float64) if one_win_per_sess else lens.astype(np.float64)
    eff_L = np.maximum(eff_L, 1.0)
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
        use_repo = False
        use_res = False
        use_inst = False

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
            if is_hold[i]:
                continue
            key = insts[i] if insts[i] else f"__h_{int(prompt_hashes[i])}"
            by_inst[key].append(i)
    else:
        for i in range(N):
            if is_hold[i]:
                continue
            by_inst[int(prompt_hashes[i])].append(i)
        use_inst = len(by_inst) < max(1, N - len(holdout_set))

    train_lens = lens[~is_hold]
    med_len = int(np.median(train_lens)) if len(train_lens) > 0 else int(np.median(lens))
    is_prim = np.zeros(N, dtype=bool)
    for grp in by_inst.values():
        if len(grp) == 1:
            is_prim[grp[0]] = True
        else:
            best = max(
                grp,
                key=lambda idx: (
                    (1 if (use_res and res_arr[idx] == 1) else 0),
                    -abs(int(lens[idx]) - med_len),
                    -idx,
                ),
            )
            is_prim[best] = True

    q_raw = np.ones(N, dtype=np.float64)
    if use_res:
        q_raw[res_arr == 0] *= float(res0_rel)
    if use_inst:
        q_raw[~is_prim] *= float(dup_rel)
    q_raw[is_hold] = 0.0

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
        "n_holdout": int(is_hold.sum()),
        "tot_eff_B": round(tot_eff / 1e9, 4),
        "exp_kept_B": round(float(np.sum(p_inc.astype(np.float64) * eff_L_train)) / 1e9, 4),
        "use_repo": bool(use_repo),
        "use_res": bool(use_res),
        "use_inst": bool(use_inst),
        "n_repos_tot": int(n_repos),
    }
    return p_inc, repo_ids, stats


class GoldenEpochResampler:
    """Golden-Ratio Antithetic Cross-Epoch Systematic PPS Sampler (excluding `holdout_set`)."""

    PHI = 0.6180339887498949

    def __init__(self, p_inc: np.ndarray, repo_ids: np.ndarray, holdout_set: set, seed: int):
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
                rem_grp = grp[1:]
            else:
                rem_grp = grp
            u0 = float(rng.random())
            if len(rem_grp) > 0:
                r_idxs = np.asarray(rem_grp, dtype=np.int64)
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


def build_eval_aligned_bins(
    offs: np.ndarray,
    T: int,
    sess_indices=None,
    one_win_per_sess: bool = True,
    sess_hashes: np.ndarray = None,
    ctx_warmup: int = 8192,
    epoch: int = 0,
):
    """Packs `<=T` sessions intact and `>T` sessions via 1-Window Rotating Eval-Aligned FFD (`L=T, S=T//2`)."""
    if sess_indices is None:
        sess_indices = range(len(offs))
    S = max(1, T // 2)
    warm = min(max(0, int(ctx_warmup)), T // 4)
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
    """Exact L-layer causal FA3 attention-area cost (accounting for sliding-window vs global layers)."""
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


def build_serpentine_workmatched_perm(
    shard_bounds, bin_costs: np.ndarray, B: int, bl: int, work_match_block: int, seed: int, epoch: int
) -> np.ndarray:
    """Combines antithetic shard ordering with serpentine intra-GPU pairing + inter-GPU work-matching."""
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
            chunk = perm[off_b:off_b + blk_sz]
            jitter = rng.uniform(0.0, 0.008, size=len(chunk))
            sc = chunk[np.argsort(bin_costs[chunk] + jitter, kind="mergesort")]
            if bl > 1:
                n_bun = blk_sz // bl
                cols = []
                for c_i in range(bl):
                    sl = sc[c_i * n_bun:(c_i + 1) * n_bun]
                    cols.append(sl if (c_i % 2 == 0) else sl[::-1])
                bundles = np.stack(cols, axis=1)
                bun_work = bin_costs[bundles].sum(axis=1)
                bundles = bundles[np.argsort(bun_work, kind="mergesort")]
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
    """Zero-regex O(memcpy) bin assembly reading pre-tagged `cats_mmap` (`100%` bit-exact to `assemble_and_tag_bin`)."""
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


class StageLoader:
    """Event-Synchronized Pre-Pinned Ring-Buffer `StageLoader` (`0` per-step `cudaHostAlloc` / regex tagging)."""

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
                "pos": torch.empty(self.N_loc, dtype=torch.long, pin_memory=self._pin),
                "dk": torch.empty(self.N_loc, dtype=torch.bool, pin_memory=self._pin),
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
        """Computes exact `(cur_ep, ep_frac)` after `steps_consumed` steps from initial cursor."""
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
            self._thr.join(timeout=15.0)
            self._thr = None

    def _run(self):
        ep = self._cur_ep
        pos = self.ep_step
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

                self._load_epoch(ep)
                if pos >= self.n_ep_steps:
                    ep += 1
                    pos = 0
                    self._load_epoch(ep)
                base = pos * self.B + self.lo
                for j in range(self.bl):
                    b_idx = int(self._perm[base + j])
                    ids_1d, cats_1d, elig_1d = assemble_and_tag_bin_fast(
                        self.toks, self.cats_mmap, self.bins[b_idx], T, self.bos_id, self.eos_id
                    )
                    ids_2d[j] = ids_1d
                    cats_2d[j] = cats_1d
                    elig_2d[j] = elig_1d
                tgt_flat, cat_tgt_flat, valid_flat = build_dense_targets(ids_2d, cats_2d, elig_2d, self.eos_id)
                cu_np, mx, pos_np, dk_np = M.doc_boundaries_and_pos_np(ids_2d, eos_id=self.eos_id)

                # Pure NumPy writes into pre-pinned CPU slot — ZERO CUDA API calls in bg thread!
                sl = self._slots[slot_idx]
                cu_len = len(cu_np)
                sl["ids"].numpy()[:] = ids_2d.reshape(-1)
                sl["cu"].numpy()[:cu_len] = cu_np
                sl["pos"].numpy()[:] = pos_np
                sl["dk"].numpy()[:] = dk_np
                sl["tgt"].numpy()[:] = tgt_flat
                sl["cat"].numpy()[:] = cat_tgt_flat
                sl["val"].numpy()[:] = valid_flat

                item = (slot_idx, cu_len, mx)
                while not self._stop_evt.is_set():
                    try:
                        self.q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                pos += 1
        except BaseException as exc:
            self.q.put(exc)

    def next(self, device):
        # Recycle previous step's slot on MAIN THREAD ONLY (H2D DMA finished 1 full step ago -> 0.00ms wait)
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
        )
        self.free_q.put(slot_idx)
        return out




# --------------------- Clock-Fraction WSD Schedule + Multi-Rate 2TS/3TS Krause-RMS DynEval Calibration
class _MTPHorizonHead(torch.nn.Module):
    """Lightweight Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, training-only, zero inference cost)."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


# --------------------- Clock-Fraction WSD + SDE Critical-Batch Scaling + Post-Clock Multi-Rate 3TS Conjugate DynEval
def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.30,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
):
    """Continuous clock-fraction WSD (`stable_end = 1 - wsd_decay`) + smooth SDE critical-batch compensation
    (`R_B ** crit_batch_exp` across the `262K -> 524K` Stage-3 batch-token doubling) + target annealing + MomCooldown.
    """
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog

    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac


@torch.no_grad()
@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
    """Computes empirical-Bayes inverse-RMS Fisher prior `rsqrt(1 + alpha * (nu / med))` from gathered `row_nu` (`[V]`)."""
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and prior_alpha > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        phi_prior = torch.rsqrt(1.0 + float(prior_alpha) * rel)
    else:
        phi_prior = torch.ones_like(row_v)
    return phi_prior.contiguous()


def verify_dyn_causality(model, ctok: M.CopyTikTok, device: torch.device, seq_len: int, dyn_cfg: dict, head_fisher) -> float:
    """Runs exact prefix-perturbation causality check (`nanotb.bpb.causal_check` logic, including `<eos>` multi-doc boundary
    and non-chunk-aligned `cut`) with `dyn_eval` active.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 4 + 73, 640))
    if T_chk < 16:
        return 0.0
    w_wrap = M._M(model, ctok, device, seq_len, dyn_cfg=dyn_cfg, head_fisher=head_fisher)
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 96:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    y = x.clone()
    cut = T_chk // 2 + 17
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    diff = float((lx - ly).abs().max().item())
    return diff


from calibrate import calibrate_dynamic_eval
from fit_pointer import fit as fit_mlmv_pointer
from lexical import surface_rows
from pointer import tables as build_pointer_tables
from suffix_prior import target_odds as compute_suffix_target_odds


def pick_ptr_oos_docs(
    offs: np.ndarray,
    meta,
    prompt_hashes: np.ndarray,
    exclude_set: set,
    k_ptr: int,
    seed: int,
    T: int,
    cats_mmap=None,
) -> list:
    """Selects `k_ptr` out-of-sample `--data/train` sessions disjoint from `exclude_set` (`holdout_docs`)
    and `trunk_train`, prioritizing rare/unseen repos + unique prompts with rich `tool_args` targets for `MLMVPointer`.
    """
    n_docs = len(offs)
    if k_ptr <= 0 or n_docs < 16:
        return []
    doc_lens = offs[:, 1] - offs[:, 0]
    min_l = min(1024, max(64, T // 4))

    _, p_inv, p_cnts = np.unique(prompt_hashes, return_inverse=True, return_counts=True)
    prompt_counts = p_cnts[p_inv]
    if meta is not None:
        _, repos, _ = meta
        _, r_inv, r_cnts = np.unique(np.asarray(repos, dtype=object), return_inverse=True, return_counts=True)
        repo_counts = r_cnts[r_inv]
    else:
        r_inv = np.arange(n_docs, dtype=np.int64)
        repo_counts = np.ones(n_docs, dtype=np.int64)

    def _has_args(i: int, min_args: int = 16) -> bool:
        if cats_mmap is None:
            return True
        a, b = int(offs[i, 0]), int(offs[i, 1])
        if b - a < 16:
            return False
        sub = np.asarray(cats_mmap[a : min(b, a + max(T * 2, 4096))], dtype=np.uint8)
        return int(np.count_nonzero((sub == 6) | (sub == 7))) >= min_args

    rng = np.random.default_rng((seed, 7717))
    tiers = [
        np.flatnonzero((doc_lens >= min_l) & (repo_counts == 1) & (prompt_counts == 1)),
        np.flatnonzero((doc_lens >= min_l) & (repo_counts <= 2) & (prompt_counts == 1)),
        np.flatnonzero((doc_lens >= min_l) & (repo_counts <= 5) & (prompt_counts <= 2)),
        np.flatnonzero(doc_lens >= min_l),
        np.flatnonzero(doc_lens >= 32),
    ]
    picked = []
    picked_set = set(int(x) for x in exclude_set)
    used_repos = set(int(r_inv[int(x)]) for x in exclude_set if 0 <= int(x) < n_docs)
    for allow_dup_repo in (False, True):
        for min_args_req in (16, 0):
            for cand in tiers:
                if len(picked) >= k_ptr:
                    break
                if len(cand) == 0:
                    continue
                order = rng.permutation(cand)
                for idx in order:
                    ii = int(idx)
                    if ii in picked_set:
                        continue
                    ri = int(r_inv[ii])
                    if (not allow_dup_repo) and (ri in used_repos):
                        continue
                    if min_args_req > 0 and not _has_args(ii, min_args_req):
                        continue
                    picked.append(ii)
                    picked_set.add(ii)
                    used_repos.add(ri)
                    if len(picked) >= k_ptr:
                        break
            if len(picked) >= k_ptr:
                break
        if len(picked) >= k_ptr:
            break
    return sorted(picked)


_HOLDOUT_WIN_CACHE = {}


@torch.no_grad()
def eval_static_holdout_bpb(
    model,
    ctok: M.CopyTikTok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    part_filter: str = "all",
    smoke_mode: bool = False,
) -> float:
    """Fast longest-first window-sharded 8-GPU static `tool_args` BPB evaluation (`all`, `cal`, or `val`)."""
    n_docs = len(holdout_texts)
    if n_docs == 0:
        return 0.0
    was_training = model.training
    model.eval()
    model._ws_dirty = True

    cache_key = (id(holdout_texts), int(seq_len), str(part_filter), bool(smoke_mode))
    cached_spec = _HOLDOUT_WIN_CACHE.get(cache_key)
    if cached_spec is None:
        indices = []
        for d_i in range(n_docs):
            is_val = ((d_i % 3) == 0) if n_docs >= 6 else ((d_i % 2) == 1)
            if part_filter == "cal" and is_val:
                continue
            if part_filter == "val" and (not is_val):
                continue
            indices.append(d_i)
        if not indices:
            indices = list(range(n_docs))

        S = max(1, seq_len // 2)
        total_a_bytes = 0.0
        all_wins = []
        for d_idx in indices:
            text = holdout_texts[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > max(65536, seq_len * 24):
                text = text[: max(65536, seq_len * 24)]
            ids_list = ctok.encode(text)
            if len(ids_list) < 16:
                continue
            offs_list = ctok.token_offsets(text)
            asst_sp = assistant_spans(text)
            tc_sp = tool_call_spans(text, asst_sp)
            a_spans = tool_args_spans(text, tc_sp)
            a_bytes = span_bytes(text, a_spans)
            if a_bytes <= 0 or not offs_list:
                continue
            offs_np = np.asarray(offs_list, dtype=np.int64)
            a_mask = model_output_mask(text, offs_np, a_spans)
            total_a_bytes += float(a_bytes)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                win_ids = ids_list[lo:hi]
                win_mask = a_mask[lo:hi]
                if len(win_ids) > sf and bool(win_mask[sf:].any()):
                    q_rel = np.flatnonzero(win_mask[sf : len(win_ids)]).astype(np.int64)
                    if len(q_rel) > 0:
                        all_wins.append((len(win_ids), d_idx, lo, win_ids, sf, q_rel))
                if hi == n_tok:
                    break
                prev = hi
                lo += S
        all_wins.sort(key=lambda item: (-item[0], item[1], item[2]))
        cached_spec = (all_wins, total_a_bytes)
        _HOLDOUT_WIN_CACHE[cache_key] = cached_spec

    all_wins, total_a_bytes = cached_spec
    if total_a_bytes <= 0.0 or not all_wins:
        if was_training:
            model.train()
        return 0.0

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id_h = -1 if eot_tok is None else int(eot_tok)
    ln2 = math.log(2.0)
    Wh = model.lm_head.weight.detach()

    loc_bits = torch.zeros(1, dtype=torch.float64, device=device)
    for _, _, _, win_ids, sf, q_rel in all_wins[rank::max(1, world)]:
        ids_2d = torch.tensor([win_ids], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        h_st = model.hidden(
            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids)),
            log_pos=lp_r, sink_local=sink_r,
        )
        q_pos = torch.as_tensor(q_rel, dtype=torch.long, device=device)
        h_q = h_st.index_select(0, q_pos + (sf - 1))
        tgt_q = ids_1d.index_select(0, q_pos + sf)
        logits_q = F.linear(h_q, Wh.to(h_q.dtype)).float()
        bits = F.cross_entropy(logits_q, tgt_q, reduction="sum") / ln2
        loc_bits[0] += float(bits.double().item())

    if use_ddp:
        dist.all_reduce(loc_bits, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()
    return float(loc_bits[0].item() / total_a_bytes)


@torch.no_grad()
def init_swa_accum(opt) -> dict:
    return {
        "n": 0,
        "P_sum": {k: torch.zeros_like(v) for k, v in opt.P_sh.items()},
        "P_norm_sum": {
            k: torch.zeros((v.shape[0], 1, 1), dtype=torch.float32, device=v.device)
            for k, v in opt.P_sh.items()
        },
        "head_sum": torch.zeros_like(opt.head_sh),
        "head_norm_sum": torch.zeros((opt.head_sh.shape[0], 1), dtype=torch.float32, device=opt.head_sh.device),
        "adam_sum": [torch.zeros_like(p, dtype=torch.float32) for p in opt.adam_params],
        "emb_norm_sum": torch.zeros(
            (opt.adam_params[0].shape[0], 1), dtype=torch.float32, device=opt.adam_params[0].device
        ),
    }


@torch.no_grad()
def accum_swa_snap(opt, swa: dict):
    swa["n"] += 1
    for k, v in opt.P_sh.items():
        swa["P_sum"][k].add_(v)
        swa["P_norm_sum"][k].add_(torch.linalg.vector_norm(v, dim=(-2, -1), keepdim=True))
    swa["head_sum"].add_(opt.head_sh)
    swa["head_norm_sum"].add_(torch.linalg.vector_norm(opt.head_sh, dim=-1, keepdim=True))
    for i, p in enumerate(opt.adam_params):
        pf = p.detach().float()
        swa["adam_sum"][i].add_(pf)
        if i == 0:
            swa["emb_norm_sum"].add_(torch.linalg.vector_norm(pf, dim=-1, keepdim=True))


@torch.no_grad()
def apply_swa_mode(opt, swa: dict, final_snap: dict, mode: str):
    if mode == "final" or swa is None or swa["n"] < 2:
        for k, v in final_snap["P_sh"].items():
            opt.P_sh[k].copy_(v)
        opt.head_sh.copy_(final_snap["head_sh"])
        for p, v in zip(opt.adam_params, final_snap["adam"]):
            p.copy_(v)
        opt.sync_fp32_to_model()
        return

    inv_n = 1.0 / float(swa["n"])
    sph = (mode == "swa_sph")
    for k in opt.P_sh:
        p_avg = swa["P_sum"][k] * inv_n
        if sph:
            r_avg = swa["P_norm_sum"][k] * inv_n
            cur_r = torch.linalg.vector_norm(p_avg, dim=(-2, -1), keepdim=True).clamp(min=1e-12)
            p_avg = p_avg * (r_avg / cur_r)
        opt.P_sh[k].copy_(p_avg)

    h_avg = swa["head_sum"] * inv_n
    if sph:
        hr_avg = swa["head_norm_sum"] * inv_n
        cur_hr = torch.linalg.vector_norm(h_avg, dim=-1, keepdim=True).clamp(min=1e-12)
        h_avg = h_avg * (hr_avg / cur_hr)
    opt.head_sh.copy_(h_avg)

    for i, p in enumerate(opt.adam_params):
        a_avg = swa["adam_sum"][i] * inv_n
        if sph and i == 0:
            er_avg = swa["emb_norm_sum"] * inv_n
            cur_er = torch.linalg.vector_norm(a_avg, dim=-1, keepdim=True).clamp(min=1e-12)
            a_avg = a_avg * (er_avg / cur_er)
        p.copy_(a_avg.to(p.dtype))

    opt.sync_fp32_to_model()

_META_SUBPROC_SCRIPT = r"""
import gzip, json, os, pickle, sys
import numpy as np

sess_path, out_path, max_docs_s = sys.argv[1], sys.argv[2], int(sys.argv[3])

def iter_lines(path):
    if path.endswith(".gz"):
        try:
            import pyarrow as pa
            rem = bytearray()
            with pa.input_stream(path, compression="gzip") as stream:
                while True:
                    chunk = stream.read(4 << 20)
                    if not chunk:
                        break
                    pos = 0
                    while True:
                        nl = chunk.find(b"\n", pos)
                        if nl < 0:
                            rem.extend(chunk[pos:])
                            break
                        if rem:
                            rem.extend(chunk[pos:nl])
                            yield bytes(rem)
                            rem.clear()
                        else:
                            yield chunk[pos:nl]
                        pos = nl + 1
            if rem:
                yield bytes(rem)
            return
        except Exception:
            pass
        with gzip.open(path, "rb") as gf:
            for ln in gf:
                yield ln.rstrip(b"\r\n")
    else:
        with open(path, "rb") as fp:
            for ln in fp:
                yield ln.rstrip(b"\r\n")

res_list, repos, insts = [], [], []
for raw_line in iter_lines(sess_path):
    if not raw_line:
        continue
    if max_docs_s > 0 and len(res_list) >= max_docs_s:
        break
    idx = raw_line.find(b'"text":')
    d = None
    if idx > 1:
        hdr = raw_line[:idx].rstrip()
        if hdr.endswith(b","):
            hdr = hdr[:-1]
        try:
            d = json.loads(hdr + b"}")
        except Exception:
            d = None
    if d is None:
        d = json.loads(raw_line)
    rv = d.get("resolved")
    res_list.append(-1 if rv is None else int(bool(rv)))
    repos.append(str(d.get("repo_key") or d.get("repo") or "").replace("\t", " ").replace("\n", " "))
    insts.append(str(d.get("instance_id") or "").replace("\t", " ").replace("\n", " "))

tmp_p = out_path + ".tmp"
with open(tmp_p, "wb") as f:
    pickle.dump((np.asarray(res_list, dtype=np.int8), repos, insts), f, protocol=5)
os.replace(tmp_p, out_path)
"""


def _load_marin_pb(marin_tok_path: str):
    """Builds exact byte piece table `pb[tid] -> bytes` from `/data/tokenizer/tokenizer.json` in ~0.25s."""
    with open(marin_tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)
    if tj.get("model", {}).get("type") != "BPE":
        return None
    c2b = _bytes_to_unicode()
    vocab = tj["model"]["vocab"]
    added = tj.get("added_tokens") or []
    max_id = max(max(vocab.values(), default=0), max((a["id"] for a in added), default=0))
    pb = [b""] * (max_id + 1)
    for tok_s, tid in vocab.items():
        pb[tid] = bytes(c2b[ch] for ch in tok_s)
    for a in added:
        pb[a["id"]] = a["content"].encode("utf-8")
    return pb


def run_fast_tokens_bin_setup(train_dir: str, args, rank: int, world: int, use_ddp: bool, smoke_doc_cap: int):
    """Overlapped ~30s setup strictly from `--data/train/{tokens.bin,offsets.npy,sessions.jsonl.gz}` + `--data/tokenizer`."""
    import pickle
    import subprocess

    tokens_bin_p = os.path.join(train_dir, "tokens.bin")
    offsets_npy_p = os.path.join(train_dir, "offsets.npy")
    marin_tok_p = os.path.join(args.data, "tokenizer", "tokenizer.json")
    if not (os.path.isfile(tokens_bin_p) and os.path.isfile(offsets_npy_p) and os.path.isfile(marin_tok_p)):
        return None

    marin_pb = _load_marin_pb(marin_tok_p)
    if marin_pb is None:
        return None

    src_offs_all = np.load(offsets_npy_p, mmap_mode="r")
    n_src_docs = min(len(src_offs_all), smoke_doc_cap) if smoke_doc_cap > 0 else len(src_offs_all)
    if n_src_docs <= 0:
        return None
    src_offs = np.asarray(src_offs_all[:n_src_docs], dtype=np.int64)
    src_toks = np.memmap(tokens_bin_p, dtype=np.uint32, mode="r")

    # Sanity-verify Marin piece table on document 0
    s0_0, s1_0 = int(src_offs[0, 0]), int(src_offs[0, 1])
    if s1_0 <= s0_0 or int(src_toks[s0_0]) >= len(marin_pb):
        return None
    if marin_pb[int(src_toks[s0_0])] != b"<|begin_of_text|>":
        return None

    est_toks = int(src_offs[-1, 1] - src_offs[0, 0])
    tmp_dir = _pick_retok_dir(est_toks * 2, args.out) if rank == 0 else None
    if use_ddp:
        tl = [tmp_dir]
        dist.broadcast_object_list(tl, src=0)
        tmp_dir = tl[0]

    # 1. Spawn non-forking background subprocess on Rank 0 to stream header-only metadata while BPE + 8-rank retok run!
    meta_proc = None
    meta_pkl_p = os.path.join(tmp_dir, "fast_meta.pkl")
    meta_t0 = time.perf_counter()
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
        sess_p = None
        for fn in ("sessions.jsonl.gz", "sessions.jsonl"):
            cp = os.path.join(train_dir, fn)
            if os.path.isfile(cp):
                sess_p = cp
                break
        if sess_p is not None:
            meta_proc = subprocess.Popen(
                [sys.executable, "-c", _META_SUBPROC_SCRIPT, sess_p, meta_pkl_p, str(n_src_docs)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )

    # 2. Fit PAT_LINE_HOMO_48 CopyTikTok (`V=32,768`) on Rank 0 directly from `tokens.bin` slices (~4.5s)
    t_tok0 = time.perf_counter()
    marin_get = marin_pb.__getitem__
    eot_marin_id = -1
    for tid_m, b_m in enumerate(marin_pb):
        if b_m == b"<|eot_id|>":
            eot_marin_id = tid_m
            break

    if rank == 0:
        from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

        pre_hold_src = set()
        if args.dyn_eval and args.dyn_holdout_docs > 0 and n_src_docs >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(n_src_docs, size=min(64, n_src_docs // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        avail = [i for i in range(n_src_docs) if i not in pre_hold_src] or list(range(n_src_docs))
        n_avail = len(avail)
        n_fit = min(n_avail, max(8, int(args.tok_fit_docs)))
        rng = np.random.default_rng(args.seed + 1337)
        raw_budget = int(max(4.0, float(args.tok_fit_max_mb)) * 1024 * 1024)
        tc_budget = int(raw_budget * max(0.0, min(0.30, float(args.tok_fit_tc_frac))))
        sl_m_toks = max(512, int(args.tok_fit_slice_toks))

        cand_n = min(n_avail, max(n_fit, int(n_fit * 1.6)))
        if cand_n < n_avail:
            cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
        else:
            cand_idxs = list(avail)
            rng.shuffle(cand_idxs)
        u_draws = rng.random(len(cand_idxs))

        texts = []
        overflow = []
        seen_repos = set()
        raw_bytes = 0
        for k_i, d_idx in enumerate(cand_idxs):
            lo_m, hi_m = int(src_offs[d_idx, 0]), int(src_offs[d_idx, 1])
            if hi_m > lo_m and marin_pb[int(src_toks[lo_m])] == b"<|begin_of_text|>":
                lo_m += 1
            if hi_m > lo_m and marin_pb[int(src_toks[hi_m - 1])] == b"<|end_of_text|>":
                hi_m -= 1
            L_m = hi_m - lo_m
            if L_m <= 4:
                continue
            if L_m <= sl_m_toks or (k_i % 20 == 0):
                sub_m = src_toks[lo_m : min(hi_m, lo_m + sl_m_toks)]
            else:
                sys_skip = 0
                if eot_marin_id >= 0:
                    head_scan = src_toks[lo_m : min(hi_m, lo_m + max(sl_m_toks, L_m // 4))]
                    eots_m = np.flatnonzero(head_scan == eot_marin_id)
                    if len(eots_m) > 0:
                        sys_skip = min(int(eots_m[0]) + 1, max(0, L_m - sl_m_toks))
                max_lo_m = max(sys_skip, L_m - sl_m_toks)
                off_m = sys_skip + int(u_draws[k_i] * (max_lo_m - sys_skip + 1)) if max_lo_m > sys_skip else sys_skip
                off_m = min(off_m, max_lo_m)
                sub_m = src_toks[lo_m + off_m : lo_m + off_m + sl_m_toks]

            s = b"".join(map(marin_get, sub_m.tolist())).decode("utf-8", errors="replace")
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

        specials = list(CANONICAL_SPECIALS)
        special_set = set(specials)
        sample_join = "\n".join(texts[:min(48, len(texts))])
        for m_sp in _EXTRA_SPECIAL_RE.finditer(sample_join):
            content = m_sp.group(0)
            if content not in special_set and "reserved_special_token" not in content:
                specials.append(content)
                special_set.add(content)
                if len(specials) >= 64:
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
                    span = s[p0 + 11 : p1]
                    for st in specials:
                        if st in span:
                            span = span.replace(st, "\n")
                    tc_spans.append(span)
                    tc_bytes += len(span)
                    pos_tc = p1 + 12
                if tc_bytes >= tc_budget:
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

        pat_str = M.ISO_HOMO_COPY_BPE_PAT
        n_bpe = max(256, int(args.target_vocab) - len(specials))
        tok_hf = Tokenizer(models.BPE())
        tok_hf.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tok_hf.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=n_bpe,
            min_frequency=2,
            special_tokens=[],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok_hf.train_from_iterator(chunks, trainer=trainer)

        u2b = _bytes_to_unicode()
        rt = json.loads(tok_hf.to_str())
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
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_map,
            vocab_size=vocab_size,
            bos_id=special_map["<|begin_of_text|>"],
            eos_id=special_map["<|end_of_text|>"],
        )
        for s in texts[:min(8, len(texts))]:
            ids_chk = ctok.encode(s)
            assert ctok.decode(ids_chk) == s, "CopyTikTok roundtrip verification failed!"
            offs_chk = ctok.token_offsets(s)
            assert len(offs_chk) == len(ids_chk), "CopyTikTok token_offsets length mismatch!"
            if offs_chk:
                assert offs_chk[0][0] == 0 and offs_chk[-1][1] == len(s), "CopyTikTok boundary mismatch!"
        ctok.save(os.path.join(args.out, "custom_tok.json"))

    if use_ddp:
        dist.barrier()
    if rank != 0:
        ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
    t_tok_fit = time.perf_counter() - t_tok0

    # 3. Single-pass 8-rank fused `tokens.bin -> marin_pb decode -> ctok.encode_batch -> in-cache ToolArgsTokenTagger`
    t_retok0 = time.perf_counter()
    tagger = ToolArgsTokenTagger(ctok)
    n_cpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    threads_per_rank = max(2, min(14, n_cpu // max(1, world)))

    bounds = np.linspace(0, n_src_docs, world + 1, dtype=np.int64)
    d0, d1 = int(bounds[rank]), int(bounds[rank + 1])
    my_count = max(0, d1 - d0)
    my_lens = np.zeros(my_count, dtype=np.int64)

    part_u16_p = os.path.join(tmp_dir, f"part_r{rank}.u16")
    part_u8_p = os.path.join(tmp_dir, f"part_r{rank}.u8")
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    with open(part_u16_p, "wb", buffering=8 << 20) as f16, open(part_u8_p, "wb", buffering=4 << 20) as f8:
        B_enc = 128
        for b_lo in range(d0, d1, B_enc):
            b_hi = min(b_lo + B_enc, d1)
            bodies = []
            flags = []
            for s_idx in range(b_lo, b_hi):
                lo_m, hi_m = int(src_offs[s_idx, 0]), int(src_offs[s_idx, 1])
                hb = (hi_m > lo_m) and (marin_pb[int(src_toks[lo_m])] == b"<|begin_of_text|>")
                he = (hi_m > lo_m + int(hb)) and (marin_pb[int(src_toks[hi_m - 1])] == b"<|end_of_text|>")
                sub_m = src_toks[lo_m + int(hb) : hi_m - int(he)]
                bodies.append(b"".join(map(marin_get, sub_m.tolist())).decode("utf-8", errors="replace"))
                flags.append((hb, he))
            enc_batch = ctok.encode_batch(bodies, num_threads=threads_per_rank) if bodies else []
            u16_parts = []
            u8_parts = []
            for k_rel, (ids_b, (hb, he)) in enumerate(zip(enc_batch, flags)):
                L_doc = int(hb) + len(ids_b) + int(he)
                my_lens[(b_lo - d0) + k_rel] = L_doc
                if L_doc <= 0:
                    continue
                arr = np.empty(L_doc, dtype=np.uint16)
                p_w = 0
                if hb:
                    arr[0] = bos_id
                    p_w = 1
                if ids_b:
                    arr[p_w : p_w + len(ids_b)] = ids_b
                    p_w += len(ids_b)
                if he:
                    arr[p_w] = eos_id
                ids_no_eos = arr[: L_doc - int(he)].astype(np.int64)
                cat_arr = tagger.tag_session_slice(ids_no_eos, 0, L_doc)
                u16_parts.append(arr)
                u8_parts.append(cat_arr)
            if u16_parts:
                f16.write(np.concatenate(u16_parts).tobytes())
                f8.write(np.concatenate(u8_parts).tobytes())

    if use_ddp:
        gathered_lens = [None] * world
        dist.all_gather_object(gathered_lens, my_lens)
        flat_lens = np.concatenate(gathered_lens) if gathered_lens else my_lens
    else:
        flat_lens = my_lens

    total_toks = max(1, int(flat_lens.sum()))
    merged_u16_p = os.path.join(tmp_dir, "merged.u16")
    merged_u8_p = os.path.join(tmp_dir, "merged_cats.u8")
    if rank == 0:
        with open(merged_u16_p, "wb") as fm16:
            fm16.truncate(total_toks * 2)
        with open(merged_u8_p, "wb") as fm8:
            fm8.truncate(total_toks)
    if use_ddp:
        dist.barrier()

    rank_tok_start = int(flat_lens[:d0].sum()) if d0 > 0 else 0
    my_tok_len = int(my_lens.sum())
    if my_tok_len > 0:
        # Copy contiguous rank shards into merged files at disjoint offsets, freeing each shard immediately
        for src_p, dst_p, byte_off in (
            (part_u16_p, merged_u16_p, rank_tok_start * 2),
            (part_u8_p, merged_u8_p, rank_tok_start),
        ):
            fd_in = os.open(src_p, os.O_RDONLY)
            fd_out = os.open(dst_p, os.O_WRONLY)
            try:
                copied = 0
                while True:
                    buf = os.pread(fd_in, 64 << 20, copied)
                    if not buf:
                        break
                    os.pwrite(fd_out, buf, byte_off + copied)
                    copied += len(buf)
            finally:
                os.close(fd_in)
                os.close(fd_out)
            try:
                os.unlink(src_p)
            except OSError:
                pass
    else:
        for p_rm in (part_u16_p, part_u8_p):
            try:
                os.unlink(p_rm)
            except OSError:
                pass

    if use_ddp:
        dist.barrier()

    ends = np.cumsum(flat_lens)
    starts = np.empty_like(ends)
    starts[0] = 0
    if len(ends) > 1:
        starts[1:] = ends[:-1]
    offs = np.stack([starts, ends], axis=1)
    toks = np.memmap(merged_u16_p, dtype=np.uint16, mode="r", shape=(total_toks,))
    cats_mmap = np.memmap(merged_u8_p, dtype=np.uint8, mode="r", shape=(total_toks,))
    retok_s = round(time.perf_counter() - t_retok0, 2)

    # 4. Collect overlapped Rank 0 header-only metadata subprocess
    raw_meta = None
    meta_err = None
    if rank == 0 and meta_proc is not None:
        rem_wait = max(5.0, float(args.meta_timeout_s) - (time.perf_counter() - meta_t0))
        try:
            meta_proc.wait(timeout=rem_wait)
            if meta_proc.returncode == 0 and os.path.isfile(meta_pkl_p):
                with open(meta_pkl_p, "rb") as mf:
                    raw_meta = pickle.load(mf)
                if len(raw_meta[0]) != n_src_docs:
                    raw_meta = None
                    meta_err = "len_mismatch"
            else:
                meta_err = f"rc={meta_proc.returncode}"
        except Exception as e:
            meta_err = type(e).__name__
            try:
                meta_proc.kill()
            except Exception:
                pass
        try:
            if os.path.isfile(meta_pkl_p):
                os.unlink(meta_pkl_p)
        except OSError:
            pass
    meta_s = round(time.perf_counter() - meta_t0, 2)

    retok_stats = {
        "n_docs": int(len(offs)),
        "n_total_docs": int(n_src_docs),
        "total_toks": int(total_toks),
        "retok_s": retok_s,
        "cal_mb_s_per_rank": 0.0,
        "threads_per_rank": int(threads_per_rank),
        "tmp_dir": tmp_dir,
        "fast_tokens_bin": True,
    }
    doc_indices = np.arange(n_src_docs, dtype=np.int64)
    return ctok, tagger, toks, cats_mmap, offs, doc_indices, tmp_dir, retok_stats, raw_meta, meta_s, meta_err, t_tok_fit


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=300))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=300))
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    loader = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        train_dir = os.path.join(args.data, "train")
        smoke_doc_cap = (max(96, args.max_steps * args.batch * 10) if (0 < args.max_steps <= 16 and args.seq_len < 8192) else 0)

        # 1-3. Fast Overlapped `tokens.bin` + Header-Only Metadata + Fused Retok/Pretag (~30s), with automatic JSONL fallback
        fast_res = (
            run_fast_tokens_bin_setup(train_dir, args, rank, world, use_ddp, smoke_doc_cap)
            if args.fast_tokens_bin
            else None
        )
        if fast_res is not None:
            ctok, tagger, toks, cats_mmap, offs, doc_indices, retok_tmp_dir, retok_stats, raw_meta, meta_s, meta_err, t_tok_fit = fast_res
            n_src_docs = int(retok_stats["n_total_docs"])
            pretag_s = 0.0
            local_docs = None
        else:
            n_src_docs, char_lens, local_docs, raw_meta, meta_s = load_train_sessions_parallel(
                train_dir, rank, world, use_ddp, max_docs=smoke_doc_cap
            )
            meta_err = None
            pre_hold_src = set()
            if args.dyn_eval and args.dyn_holdout_docs > 0 and n_src_docs >= 128:
                rng_h = np.random.default_rng((args.seed, 9911))
                cand_pool = rng_h.choice(n_src_docs, size=min(64, n_src_docs // 8), replace=False)
                pre_hold_src = set(int(x) for x in cand_pool)
            t_tok0 = time.perf_counter()
            if rank == 0:
                os.makedirs(args.out, exist_ok=True)
            ctok = fit_copy_tokenizer_parallel(
                n_src_docs, local_docs,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                exclude_src_set=pre_hold_src,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            if rank == 0:
                ctok.save(os.path.join(args.out, "custom_tok.json"))
            if use_ddp:
                dist.barrier()
            if rank != 0:
                ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
            t_tok_fit = time.perf_counter() - t_tok0
            toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
                n_src_docs, char_lens, local_docs, ctok, args, rank, world, use_ddp
            )
            tagger = ToolArgsTokenTagger(ctok)
            cats_mmap = None
            pretag_s = 0.0

        # 4. Within-Repo PPS (pure fraction) + Unseen Holdout Split
        if rank == 0:
            if raw_meta is not None and len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = raw_meta
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            else:
                meta = raw_meta
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = compute_prompt_hashes_and_shards(
                toks, offs, tagger, args.stratify_shards, args.seed + 1000
            )
            k_hold = int(args.dyn_holdout_docs) if args.dyn_eval else 0
            if 0 < args.max_steps <= 16 and args.dyn_eval:
                k_hold = min(6, max(4, len(offs) // 12))
            holdout_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
            holdout_set = set(holdout_docs)
            k_ptr = int(args.ptr_oos_docs) if (args.use_pointer and int(args.ptr_oos_docs) > 0) else 0
            if 0 < args.max_steps <= 16 and k_ptr > 0:
                k_ptr = min(12, max(6, len(offs) // 8))
            ptr_fit_docs = pick_ptr_oos_docs(
                offs, meta, prompt_hashes, holdout_set, k_ptr, args.seed, args.seq_len, cats_mmap=cats_mmap
            )
            trunk_excl_set = holdout_set | set(ptr_fit_docs)
            p_inc, repo_ids, sel_stats = compute_selection_plan(
                offs, meta, prompt_hashes, trunk_excl_set,
                T=args.seq_len,
                one_win_per_sess=bool(args.one_win_per_sess),
                tier_a_frac=args.tier_a_frac,
                repo_alpha=args.repo_alpha,
                res0_rel=args.res0_rel,
                dup_rel=args.dup_rel,
            )
            sel_stats["ptr_oos_docs"] = len(ptr_fit_docs)
            plan_pkg = (
                sess_hashes, shard_of, n_prompts, eff_shards,
                holdout_docs, ptr_fit_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj_list = [plan_pkg]
            dist.broadcast_object_list(obj_list, src=0)
            plan_pkg = obj_list[0]
        (
            sess_hashes, shard_of, n_prompts, eff_shards,
            holdout_docs, ptr_fit_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err,
        ) = plan_pkg
        holdout_set = set(holdout_docs)
        trunk_excl_set = holdout_set | set(ptr_fit_docs)

        resampler = GoldenEpochResampler(p_inc, repo_ids, trunk_excl_set, seed=args.seed + 777)

        if local_docs is None:
            # Reconstruct exact session text directly from lossless `toks` (zero RAM strings!)
            holdout_texts = []
            eos_id_val = int(ctok.eos_id)
            for d_i in holdout_docs:
                slo, shi = int(offs[d_i, 0]), int(offs[d_i, 1])
                has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id_val)
                holdout_texts.append(ctok.decode(toks[slo : shi - int(has_eos)]))
        else:
            my_hold = []
            for h_pos, d_i in enumerate(holdout_docs):
                src_i = int(doc_indices[d_i])
                if src_i in local_docs:
                    my_hold.append((h_pos, local_docs[src_i][0]))
            if use_ddp:
                gathered_hold = [None] * world
                dist.all_gather_object(gathered_hold, my_hold)
            else:
                gathered_hold = [my_hold]
            holdout_texts = [""] * len(holdout_docs)
            for part in gathered_hold:
                if part:
                    for h_pos, s_txt in part:
                        holdout_texts[h_pos] = s_txt
            local_docs.clear()
            del local_docs, my_hold, gathered_hold
            cats_mmap, pretag_s = pretag_corpus_parallel(
                toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
            )
        probe_counts, w_tc_shell, w_reply, anneal_min = probe_corpus_adaptation(cats_mmap, offs, args)

        # 5. Build 3-Stage Native-32K Critical-Batch + Progressive Context schedule
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            if T_final <= 32768:
                # Native-32K stages: 16K x 16 (262K) -> 32K x 8 (262K) -> 32K x 16 (524K)
                T1 = max(128, T_final // 2)
                B1 = B_final * 2
                T2 = T_final
                B2 = B_final
                T3 = T_final
                B3 = B_final * 2
            else:
                T1 = max(128, T_final // 4)
                B1 = B_final * 2
                T2 = max(256, T_final // 2)
                B2 = B_final
                T3 = T_final
                B3 = B_final
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T2, B2, float(args.stage2_end)),
                (T3, B3, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        win_sched = [int(x.strip()) for x in args.window_schedule.split(",") if x.strip()] if args.window_schedule else None
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        layer_windows = []
        for l_i in range(args.layers):
            if win_sched:
                w_raw = int(win_sched[l_i % len(win_sched)])
                layer_windows.append(-1 if (w_raw < 0 or l_i == args.layers - 1) else w_raw)
            else:
                pat = args.window_pattern.upper()
                is_long = (pat[l_i % len(pat)] == "L") or (l_i == args.layers - 1)
                layer_windows.append(-1 if is_long else int(args.short_window))

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Build Gen-10 Hopper SM90 Parallel-Scan Holo-PPM* + AtomBridge + LexMix-V + IsoCTW U-GAU
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            eot_id=eot_id,
            layers=args.layers,
            hidden=args.hidden,
            mlp_dim=args.mlp_dim,
            heads=args.heads,
            kv_heads=args.kv_heads,
            gate_groups=args.gate_groups,
            head_dim=args.head_dim,
            rope_dim=args.rope_dim,
            seq_len=T_final,
            short_window=args.short_window,
            window_pattern=args.window_pattern,
            window_schedule=win_sched,
            rope_theta=args.rope_theta,
            unet_skips=bool(args.unet_skips),
            global_shift_nope=bool(args.global_shift_nope),
            diag_beta_low=args.diag_beta_low,
            diag_beta_high=args.diag_beta_high,
            use_ctw_isocopy=bool(args.use_ctw_isocopy),
            use_holo=bool(args.use_holo),
            use_lexmix_v=bool(args.use_lexmix_v),
            use_ssmax=bool(args.use_ssmax),
            use_ptr_sink=bool(args.use_ptr_sink),
            use_recency=bool(args.use_recency),
            use_lexsym_init=bool(args.use_lexsym_init),
            s_iso_init=float(args.s_iso_init),
            ctw0_diag_init=float(args.ctw0_diag_init),
            ctw0_bias_init=float(args.ctw0_bias_init),
            holo_gammas=holo_gammas,
            atom_init=float(args.atom_init),
        )
        model = M.MHGAU(mcfg).to(device)
        model.reset_parameters(args.seed)
        if args.use_surface_emb:
            model.surface_rows = surface_rows(
                ctok.pb, tagger.canon_lut, specials=ctok.special_tokens.values()
            ).to(device=device, dtype=torch.long)
        _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, args.hidden, device) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
            OZ.compile_optim_helpers()

        opt = OZ.ShardedSplitMuonH(
            model, rank=rank, world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()
        rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

        # Training-only Detached-Head `<tool_call>` TF-MTP-{2,3} with ZERO-COPY flat grad buffer!
        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(args.hidden, eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_numel = sum(p.numel() for p in mtp_params)
            mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm

            def _make_mtp_opt():
                return torch.optim.AdamW(
                    mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                    fused=torch.cuda.is_available(),
                )

            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        # 9-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src`)
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, True, True, True],
            dtype=torch.bool, device=device,
        )
        if args.use_suffix_resp_ce:
            ptr_canon_cpu, ptr_em_cpu = build_pointer_tables(ctok, tagger.canon_lut)
            ptr_canon_gpu = ptr_canon_cpu.to(device=device, dtype=torch.long)
            ptr_em_gpu = ptr_em_cpu.to(device=device, dtype=torch.long)
        else:
            ptr_canon_gpu = ptr_em_gpu = None
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        conj_stats = tagger.conj_stats
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=args.hidden, device=device, world=world
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

        base_scale = (512.0 / args.hidden) ** 0.5 * args.lr_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        head_works = []
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= args.anneal_start:
                af_dead = 1.0
                af_src = 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args

            if t_frac >= args.stage2_end:
                stg12_scale = 0.0
            elif t_frac <= args.stage1_end:
                stg12_scale = 1.0
            else:
                stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            t_frac_cur: float = 0.0, batch_mult: float = 1.0, prof_tag=None,
        ):
            ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
            do_prof = (prof_tag is not None) and (rank == 0) and (device.type == "cuda")
            if do_prof:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev2 = torch.cuda.Event(enable_timing=True)
                ev3 = torch.cuda.Event(enable_timing=True)
                ev4 = torch.cuda.Event(enable_timing=True)
                ev0.record()

            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf
            if args.use_suffix_resp_ce and ptr_canon_gpu is not None and t_frac_cur > args.stage1_end:
                odds = compute_suffix_target_odds(ids, tgt, pos_ids, ptr_canon_gpu, ptr_em_gpu)
                a_mask = a_mask * (1.0 + odds)

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            w_work = (
                dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                if (use_ddp and world > 1)
                else None
            )

            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            if t_frac_cur <= 0.65:
                drop_scale = 1.0
            elif t_frac_cur >= 0.88:
                drop_scale = 0.0
            else:
                drop_scale = (0.88 - t_frac_cur) / (0.88 - 0.65)
            model._emb_drop_p = float(args.emb_drop) * drop_scale
            head_drop_cur = float(args.head_drop) * drop_scale

            if use_direct_leaf:
                h = model.hidden(
                    ids, cos, sin, doc_keep, cu, mx,
                    log_pos=log_pos, sink_local=sink_local,
                    bf16_layer_views=opt.bf16_layer_views,
                    w_ve_all_leaf=opt.w_ve_all_leaf,
                )
            else:
                h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
            if do_prof:
                ev1.record()

            h_ce = F.dropout(h, p=head_drop_cur, training=True) if (head_drop_cur > 0.0 and model.training) else h
            loss_main = CK.FusedDenseBF16CE.apply(
                h_ce, opt.head_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )

            total_loss = loss_main
            if mtp_active:
                W_det = opt.head_act.detach()
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    with torch.no_grad():
                        e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    with torch.no_grad():
                        e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                        e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False,
                    )
                    total_loss = total_loss + lam3_cur * loss3
            if do_prof:
                ev2.record()

            total_loss.backward()
            if do_prof:
                ev3.record()

            # Overlap zero-copy `mtp_flat_buf` async `all_reduce` under `opt.step()`!
            mtp_work = None
            if mtp_active and use_ddp and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            if not use_direct_leaf:
                for l_idx, blk in enumerate(model.layers):
                    lv = opt.bf16_layer_views[l_idx]
                    w_uvqk_leaf, wo_leaf = lv[0], lv[1]
                    g_uvqk = torch.cat(
                        [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                    )
                    w_uvqk_leaf.grad = g_uvqk
                    wo_leaf.grad = blk.w_o.weight.grad
                    if blk.mlp_dim > 0 and len(lv) >= 4 and lv[2] is not None:
                        lv[2].grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                        lv[3].grad = blk.w_down.weight.grad
                if opt.w_ve_all_leaf is not None:
                    opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                for p in opt.muon_params:
                    p.grad = None

            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            if do_prof:
                ev4.record()
                ev4.synchronize()
                print(
                    f"[prof_cuda_events {prof_tag}] fwd_trunk={ev0.elapsed_time(ev1):.2f}ms "
                    f"ce_mtp={ev1.elapsed_time(ev2):.2f}ms bwd={ev2.elapsed_time(ev3):.2f}ms "
                    f"opt={ev3.elapsed_time(ev4):.2f}ms total={ev0.elapsed_time(ev4):.2f}ms",
                    flush=True,
                )
            if not use_direct_leaf:
                opt.sync_fp32_to_model()
            return loss_main, st

        # 7. Fast unclocked kernel/allocator warmup across distinct stage `(T_s, B_s)` shapes
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        for s_i, (T_s, B_s, _) in enumerate(stages):
            if device.type != "cuda" and s_i > 0:
                break
            n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
            warm_tf = 0.05 if s_i < 2 else 0.80
            warm_loader = StageLoader(
                toks, cats_mmap, T_s, B_s, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            )
            for _ in range(n_warm):
                b_warm = warm_loader.next(device)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
            warm_loader.stop()

        model.load_state_dict(init_sd)
        del init_sd
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B))
        cur_batch_mult = 1.0
        loader = StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
        )
        first_batch = loader.next(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        is_speedrun = (
            os.environ.get("NANOTB_MODE") == "speedrun"
            or os.environ.get("NANOTB_BUDGET_SECONDS") is not None
            or os.path.isfile(os.path.join(HERE, "budget.json"))
        )
        setup_ctrl = torch.zeros(2, dtype=torch.float64, device=device)
        if rank == 0:
            setup_wall_r0 = time.perf_counter() - _PROC_T0
            if is_speedrun:
                # Note: in speedrun mode, `clock.budget_seconds()` is `T` when `budget.json` declares `{"seconds": T}`
                # (which would SIGKILL `train.py` if used directly without subtracting setup + scoring reserve), and
                # `inf` when `budget.json` is omitted (while `NANOTB_BUDGET_SECONDS` holds the 6 h safety cap 21600 s).
                env_b = os.environ.get("NANOTB_BUDGET_SECONDS")
                env_decl = os.environ.get("NANOTB_BUDGET_DECLARED")
                bjson_p = os.path.join(HERE, "budget.json")
                bjson_s = None
                if os.path.isfile(bjson_p):
                    try:
                        with open(bjson_p, "r", encoding="utf-8") as bf:
                            bj = json.load(bf)
                        if isinstance(bj, dict) and isinstance(bj.get("seconds"), (int, float)):
                            bjson_s = float(bj["seconds"])
                    except Exception:
                        bjson_s = None
                cap_s = float(env_b) if (env_b is not None and math.isfinite(float(env_b))) else 21600.0
                cb = float(clock.budget_seconds())
                if env_decl == "1" and env_b is not None:
                    total_budget_s = cap_s
                elif bjson_s is not None and math.isfinite(bjson_s):
                    total_budget_s = min(bjson_s, cap_s)
                elif math.isfinite(cb) and env_decl != "0":
                    total_budget_s = min(cb, cap_s)
                else:
                    total_budget_s = min(float(args.target_seconds), cap_s)
                raw_res = 175.0 if args.enable_swiglu_tta else (140.0 if (args.dyn_eval or args.use_pointer) else 95.0)
                reserve_s = min(raw_res, 0.35 * total_budget_s)
                loop_budget_r0 = max(2.0, total_budget_s - setup_wall_r0 - reserve_s)
            else:
                total_budget_s = float(clock.budget_seconds())
                reserve_s = 0.0
                loop_budget_r0 = total_budget_s
            setup_ctrl[0] = setup_wall_r0
            setup_ctrl[1] = loop_budget_r0
            print(
                f"[setup] wall={setup_wall_r0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s "
                f"({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, {retok_stats['total_toks']/1e9:.3f}B toks) "
                f"meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} conj={conj_stats} "
                f"params={sum(p.numel() for p in model.parameters())/1e6:.2f}M(+mtp={sum(p.numel() for p in mtp_params)/1e6:.2f}M) "
                f"surface_emb={bool(args.use_surface_emb)} emb_wd={args.emb_wd} drop=({args.emb_drop},{args.head_drop}) "
                f"FA3=(glob={fa3_glob},win={fa3_win}) triton_trunk={M.TK._HAS_TRITON} "
                f"smem_ce={smem_ok}(chunk={ce_chunk_eff},fp32_mm={ce_ws.use_mm_fp32_out},addmm={ce_ws.use_addmm_fp32_out}) "
                f"probe9={[int(x) for x in probe_counts.tolist()]} "
                f"budget=({loop_budget_r0:.1f}s/{total_budget_s:.1f}s,res={reserve_s:.1f}s) "
                f"stages={[(t, b, e) for (t, b, e) in stages]} sel={sel_stats}",
                flush=True,
            )
        if use_ddp:
            dist.broadcast(setup_ctrl, src=0)
        setup_wall_s = float(setup_ctrl[0].item())
        budget_s = float(setup_ctrl[1].item())
        has_post_cal = bool(args.dyn_eval or args.use_pointer or args.use_swa)
        raw_lead = (36.0 if args.enable_swiglu_tta else 22.0) if (args.dyn_eval or args.use_pointer) else (4.0 if args.use_swa else 0.0)
        cal_lead_s = min(raw_lead, 0.45 * budget_s)
        trunk_budget_s = max(1.0, budget_s - cal_lead_s) if has_post_cal else max(1.0, budget_s)

        # 8. Speedrun Wall-Bounded Training Loop + Post-Loop Sharded Hyperball-SWA + OOS Pointer + 3TS/SwiGLU Calibration
        model.train()
        smoke_mode = 0 < args.max_steps <= 16
        swa_accum = init_swa_accum(opt) if args.use_swa else None
        swa_milestones = list(np.linspace(float(args.swa_start), 0.992, max(2, int(args.swa_snaps)))) if args.use_swa else []
        swa_next_idx = 0
        last_swa_step = -1
        val_milestones = [0.25, 0.50, 0.75] if (args.val_curve_probes and len(holdout_texts) > 0) else []
        val_probe_idx = 0
        val_curve = []

        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        stage_log = []
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)
        elapsed_s = 0.0
        avg_dt = 0.08
        last_sync_step = 0
        last_sync_tot = 0.0
        dyn_cfg = {"enabled": False, "lr_head": 0.0}
        dyn_info = {"status": "disabled" if not args.dyn_eval else "pending"}
        head_fisher = None
        go = True

        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()

            if args.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
            else:
                est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_tot / trunk_budget_s)

            lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=args.crit_batch_exp,
                sde_ramp_steps=args.sde_ramp_steps,
            )
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            prof_tag = f"stage=S{cur_stage_idx+1} T={cur_T} B={cur_B}" if stage_steps == 25 else None
            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, prof_tag=prof_tag,
            )

            if swa_accum is not None and swa_next_idx < len(swa_milestones) and t_frac_sched >= swa_milestones[swa_next_idx]:
                accum_swa_snap(opt, swa_accum)
                last_swa_step = step
                while swa_next_idx < len(swa_milestones) and t_frac_sched >= swa_milestones[swa_next_idx]:
                    swa_next_idx += 1

            did_val_probe = False
            if val_probe_idx < len(val_milestones) and t_frac_sched >= val_milestones[val_probe_idx]:
                did_val_probe = True
                target_vf = float(val_milestones[val_probe_idx])
                while val_probe_idx < len(val_milestones) and t_frac_sched >= val_milestones[val_probe_idx]:
                    val_probe_idx += 1
                opt.sync_fp32_to_model()
                probe_bpb = eval_static_holdout_bpb(
                    model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                    part_filter="all", smoke_mode=smoke_mode,
                )
                model.train()
                rec_vc = {
                    "milestone": round(target_vf, 2),
                    "t_frac": round(float(t_frac_sched), 4),
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "clock_s": round(float(elapsed_s), 2),
                    "static_holdout_bpb": round(probe_bpb, 6),
                }
                val_curve.append(rec_vc)
                if rank == 0:
                    print(
                        f"[val_curve] m={target_vf:.2f} step={step} toks={total_tokens/1e9:.3f}B "
                        f"t={elapsed_s:.1f}s static_holdout_bpb={probe_bpb:.5f}",
                        flush=True,
                    )

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or did_val_probe
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and elapsed_s >= max(0.0, trunk_budget_s - 6.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = float(
                        max(0.0, (time.perf_counter() - _PROC_T0) - setup_wall_s)
                        if is_speedrun
                        else clock.total()
                    )
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not did_val_probe:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            stop_loop = (
                (not go)
                or (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and elapsed_s >= trunk_budget_s)
            )

            if rank == 0 and (step == 1 or step % args.log_every == 0 or stop_loop):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                tot_r0 = elapsed_s if is_speedrun else clock.total()
                stg_dt = max(1e-6, tot_r0 - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={tot_r0:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} bm={cur_batch_mult:.1f} af={af_cur:.2f} mcd={mom_cd_cur:.2f} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            if stop_loop:
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / trunk_budget_s)
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = float(
                            max(0.0, (time.perf_counter() - _PROC_T0) - setup_wall_s)
                            if is_speedrun
                            else clock.total()
                        )
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = elapsed_s / trunk_budget_s
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(
                            f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} (cursor ep={ep_next}, frac={frac_next:.3f})",
                            flush=True,
                        )

        loader.stop()
        loader = None
        if device.type == "cuda":
            torch.cuda.synchronize()
        trunk_clock_done = float(clock.total()) if rank == 0 else elapsed_s

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if device.type == "cuda":
            torch.cuda.empty_cache()

        model.eval()
        model._emb_drop_p = 0.0
        swa_info = {"mode": "final", "snaps": 0}
        fold_max_diff = 0.0

        if go:
            clock.start()
            row_nu_final = opt.sync_fp32_to_model()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )

            if args.val_curve_probes and len(holdout_texts) > 0:
                fin_bpb = eval_static_holdout_bpb(
                    model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                    part_filter="all", smoke_mode=smoke_mode,
                )
                rec_fin = {
                    "milestone": 1.0,
                    "t_frac": 1.0,
                    "step": int(step),
                    "tokens": int(total_tokens),
                    "clock_s": round(trunk_clock_done, 2),
                    "static_holdout_bpb": round(fin_bpb, 6),
                }
                val_curve.append(rec_fin)
                if rank == 0:
                    print(
                        f"[val_curve] m=1.00 step={step} toks={total_tokens/1e9:.3f}B "
                        f"t={trunk_clock_done:.1f}s static_holdout_bpb={fin_bpb:.5f}",
                        flush=True,
                    )

            if swa_accum is not None:
                if last_swa_step != step:
                    accum_swa_snap(opt, swa_accum)
                    last_swa_step = step
                n_snaps = int(swa_accum["n"])
                if n_snaps >= 2 and len(holdout_texts) > 0:
                    t_swa0 = time.perf_counter()
                    final_snap = {
                        "P_sh": {k: v.clone() for k, v in opt.P_sh.items()},
                        "head_sh": opt.head_sh.clone(),
                        "adam": [p.detach().clone() for p in opt.adam_params],
                    }
                    bpb_fin_cal = eval_static_holdout_bpb(
                        model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                        part_filter="cal", smoke_mode=smoke_mode,
                    )
                    apply_swa_mode(opt, swa_accum, final_snap, "swa_euc")
                    bpb_euc_cal = eval_static_holdout_bpb(
                        model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                        part_filter="cal", smoke_mode=smoke_mode,
                    )
                    apply_swa_mode(opt, swa_accum, final_snap, "swa_sph")
                    bpb_sph_cal = eval_static_holdout_bpb(
                        model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                        part_filter="cal", smoke_mode=smoke_mode,
                    )
                    best_mode = "final"
                    best_cal = bpb_fin_cal
                    for m_name, m_bpb in (("swa_euc", bpb_euc_cal), ("swa_sph", bpb_sph_cal)):
                        if m_bpb > 0.0 and m_bpb < best_cal - 1e-5:
                            best_mode = m_name
                            best_cal = m_bpb
                    if best_mode != "swa_sph":
                        apply_swa_mode(opt, swa_accum, final_snap, best_mode)
                    swa_info = {
                        "mode": best_mode,
                        "snaps": n_snaps,
                        "cal_scores": {
                            "final": round(bpb_fin_cal, 6),
                            "swa_euc": round(bpb_euc_cal, 6),
                            "swa_sph": round(bpb_sph_cal, 6),
                        },
                        "swa_s": round(time.perf_counter() - t_swa0, 2),
                    }
                    if rank == 0:
                        print(f"[swa] {swa_info}", flush=True)
                    del final_snap
                else:
                    swa_info = {"mode": "final", "snaps": n_snaps}
                del swa_accum
                swa_accum = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if model.surface_rows is not None:
                with torch.no_grad():
                    chk_ids = torch.arange(min(128, ctok.vocab_size), dtype=torch.long, device=device)
                    pre_emb = model.embed_tokens(chk_ids).float()
                    model.fold_surface_rows()
                    post_emb = model.embed_tokens(chk_ids).float()
                    fold_max_diff = float((pre_emb - post_emb).abs().max().item())
                    assert fold_max_diff <= 1e-6, f"fold_surface_rows mismatch: {fold_max_diff}"

            ptr_mod = None
            if args.use_pointer:
                ptr_mod = fit_mlmv_pointer(
                    model, ctok, toks, cats_mmap, offs, tagger,
                    rank=rank, world=world, seed=args.seed, holdout=holdout_docs, out_dir=args.out,
                    fit_docs=ptr_fit_docs,
                    n_docs_per_rank=(6 if smoke_mode else int(args.ptr_docs_per_rank)),
                    steps_per_doc=(2 if smoke_mode else int(args.ptr_steps_per_doc)),
                )
            if args.dyn_eval:
                dyn_cfg, dyn_info = calibrate_dynamic_eval(
                    model, ctok, head_fisher, holdout_texts,
                    seq_len=T_final, dyn_chunk=args.dyn_chunk,
                    device=device, rank=rank, world=world, use_ddp=use_ddp,
                    smoke_mode=smoke_mode,
                    pointer=ptr_mod,
                    enable_swiglu_tta=bool(args.enable_swiglu_tta),
                )
            clock.stop()
        else:
            row_nu_final = opt.sync_fp32_to_model()
            head_fisher = build_head_fisher_precond(
                row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha
            )
            if model.surface_rows is not None:
                model.fold_surface_rows()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train_done = float(clock.total()) if rank == 0 else elapsed_s

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            torch.save(head_fisher.cpu(), os.path.join(args.out, "head_fisher.pt"))
            mean_step_s = trunk_clock_done / max(1, step)
            overall_tok_s = total_tokens / max(1e-6, trunk_clock_done)
            cfg_out = {
                "model": mcfg,
                "dyn_eval": dyn_cfg,
                "train_summary": {
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "trunk_clock_s": round(trunk_clock_done, 3),
                    "clock_s": round(t_train_done, 3),
                    "mean_step_s": round(mean_step_s, 5),
                    "tokens_per_s": int(round(overall_tok_s)),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "stages": stage_log,
                    "val_curve": val_curve,
                    "swa": swa_info,
                    "surface_emb": bool(args.use_surface_emb),
                    "fold_max_diff": fold_max_diff,
                    "smem_ce": bool(smem_ok),
                    "ce_chunk": int(ce_chunk_eff),
                    "triton_trunk": bool(M.TK._HAS_TRITON),
                    "conj_stats": conj_stats,
                    "selection": sel_stats,
                    "dyn_calibration": dyn_info,
                    "probe_counts": [int(x) for x in probe_counts.tolist()],
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            dyn_cfg_log = {k: (True if k == "bonus" else v) for k, v in dyn_cfg.items()}
            print(
                f"[done] steps={step} toks={total_tokens/1e9:.3f}B trunk_clock={trunk_clock_done:.2f}s "
                f"clock={t_train_done:.2f}s mean_step_s={mean_step_s:.4f}s tok/s={overall_tok_s/1e6:.2f}M "
                f"wall={time.perf_counter()-t_wall0:.1f}s swa={swa_info.get('mode')} fold_diff={fold_max_diff:.2e} "
                f"stages={stage_log} dyn_cal={dyn_info} dyn_cfg={dyn_cfg_log}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
