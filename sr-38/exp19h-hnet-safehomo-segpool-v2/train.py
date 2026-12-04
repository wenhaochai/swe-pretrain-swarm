"""Trainer for `exp19h_hnet_safehomo_segpool_v2`: Full-Rank Causal-Segment-Pool EOC H-Net
wrapped around the frozen `data_ref` v2 `12L x 1024D` Inkling 2 Mini trunk.

Follows `/opt/start/data_ref/DATA_TRACK.md` and `/task_live/ANNOUNCEMENTS.md`:
  1. 100% byte-identical frozen `data_ref` v2 trunk, kernels, `lexical.py`, `cuda_kernels.py`, and `optim_zero1.py`.
  2. `SAFE_HOMO128_BPE_PAT` (`V = 24,576 = 12 * 2048`) fitted on 160 repo-deduped HMT-24KB training slices
     + 28% round-robin `<tool_call>` spans (`straddle = (0, 0)`, `args_B/tok = 4.364`).
  3. Compile-away 4-channel `DualSurface` (`InSurface` + `SurfHead`) + SM90 100%-SMEM `FusedDenseBF16CE`
     with `HomoConj-CE` (`beta_conj_max = 0.08` annealed `[0.15 -> 0.65]`) and `z_loss = 0.0`.
  4. Full-rank `d_outer = 1024, outer_inter = 2048, n_enc = 2, n_dec = 2`, `hnet_mode = "eoc_segpool"`,
     `target_ratio = 2.0`, `ratio_loss_weight = 0.10`, and fixed-floor `m_floor` bucket + 1-step unclocked
     synthetic compile warmup (undoing weights via `load_state_dict(init_sd)` + `opt.reset_from_model()`
     before `clock.init()`, per `nanotb/clock.py` spec).
  5. 10-state semantic + window-local canonical 2-gram weights (`user` separated from `tool_dead`,
     `args_synth` / `args_copy` / `copy_src`), `[2048, 8192)` CopySafe continuation ramp, `D9` pure-`<tool_args>`
     cooldown (`[0.35, 0.76] -> 0.03`), 96-slot cross-repo reservoir shuffle, and 8-GPU sharded SWA/Power-EMA
     selection + `<tool_args>`-only `1/tau*` temperature fold.
  6. Reads strictly from `--data` (`/data/train` + `/data/train/extra`); zero hardcoded subset/tool/language names.
"""
import argparse
import atexit
import base64
import gc
import gzip
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(_THIS_DIR))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

# Per-PID, per-rank isolated /tmp JIT & tmp dirs BEFORE importing torch/triton/inkling_trunk.
_EARLY_RANK = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
_JIT_ROOT = f"/tmp/nanotb_hnet_{os.getuid()}_p{os.getpid()}_r{_EARLY_RANK}"
for _jit_sub in ("triton", "inductor", "torch_ext", "tmp"):
    os.makedirs(f"{_JIT_ROOT}/{_jit_sub}", mode=0o755, exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = f"{_JIT_ROOT}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_JIT_ROOT}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_JIT_ROOT}/torch_ext"
os.environ["TMPDIR"] = f"{_JIT_ROOT}/tmp"
os.environ["TEMP"] = f"{_JIT_ROOT}/tmp"
os.environ["TMP"] = f"{_JIT_ROOT}/tmp"
os.environ["TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS"] = "1"
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = f"{_JIT_ROOT}/tmp"
atexit.register(shutil.rmtree, _JIT_ROOT, True)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch._inductor.config as _ind_cfg
    _ind_cfg.cpp_cache_precompile_headers = False
except Exception:
    pass

try:
    from nanotb import clock as _ntb_clock
except ImportError:
    _ntb_clock = None

import cuda_kernels as CK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import inkling_trunk as IT
import lexical as LEX
import model as M
import optim_zero1 as OZ
from byte_tagger import tag_utf8_bytes, tag_window_copy_2grams
from extra_stream import (
    CONT_SENTINEL,
    ExtraStreamPool,
    PrimaryStreamPool,
    _open_gz_lines,
    auto_discover_subsets,
    canon_repo_name,
    encode_tagged_doc,
    extract_repo_canon,
    find_primary_gz,
    is_doc_val_fallback,
    is_val_repo,
    resolve_train_dir,
)

# Exact data_ref v2 ISO_HOMO_COPY_BPE_PAT (preserves alphanumeric identifiers for DualSurface + HomoConj-CE)
MICRO_BPE_PAT = IT.ISO_HOMO_COPY_BPE_PAT
_RAW_REPO_RE = re.compile(rb'"(?:repo_key|repo|repository|repo_name)"\s*:\s*"([^"]+)"')


def _resolve_budget_seconds(arg_budget: float) -> float:
    if arg_budget > 0.0:
        return float(arg_budget)
    for k in ("NANOTB_BUDGET_SECONDS", "NANOTB_TRAIN_SECONDS"):
        raw = os.environ.get(k)
        if raw:
            try:
                b = float(raw)
                if math.isfinite(b) and b > 0.0:
                    return b
            except ValueError:
                pass
    bpath = os.path.join(_THIS_DIR, "budget.json")
    if os.path.isfile(bpath):
        try:
            with open(bpath, encoding="utf-8") as f:
                b = float(json.load(f).get("seconds", 0.0))
            if math.isfinite(b) and b > 0.0:
                return b
        except Exception:
            pass
    if _ntb_clock is not None:
        try:
            b = float(_ntb_clock.budget_seconds())
            if math.isfinite(b) and b > 0.0:
                return b
        except Exception:
            pass
    return 900.0


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", "--data_dir", dest="data_dir", type=str, required=True)
    ap.add_argument("--out", "--out_dir", dest="out_dir", type=str, required=True)
    ap.add_argument("--budget", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)

    # H-Net outer encoder/router/decoder & ISO_HOMO_COPY_BPE_PAT V=24576 micro-tokenizer
    ap.add_argument("--tokenizer_type", type=str, default="micro", choices=["byte", "micro"])
    ap.add_argument("--micro_vocab", type=int, default=24576)
    ap.add_argument("--micro_fit_docs", type=int, default=320)
    ap.add_argument("--micro_tc_frac", type=float, default=0.14)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--hnet_mode", type=str, default="eoc_segpool", choices=["eoc", "eoc_segpool", "lhnet_cos"])
    ap.add_argument("--d_outer", type=int, default=1024)
    ap.add_argument("--outer_inter", type=int, default=2048)
    ap.add_argument("--n_enc", type=int, default=2)
    ap.add_argument("--n_dec", type=int, default=2)
    ap.add_argument("--ema_groups", type=int, default=4)
    ap.add_argument("--target_ratio", type=float, default=2.0)
    ap.add_argument("--ratio_loss_weight", type=float, default=0.22)
    ap.add_argument("--trunk_bucket", type=int, default=4096)
    ap.add_argument("--checkpoint_outer", type=int, default=1)
    ap.add_argument("--train_seq_len", type=int, default=32768)
    ap.add_argument("--windows_per_step", type=int, default=1)
    ap.add_argument("--eval_seq_len", type=int, default=32768)

    # Exact frozen data_ref v2 optimizer & WSD/SWA/PEMA constants (DATA_TRACK.md / ANNOUNCEMENTS Rule 2)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--drop_anneal_start", type=float, default=0.82)
    ap.add_argument("--emb_wd", type=float, default=0.04)
    ap.add_argument("--muon_wd", type=float, default=0.0)
    ap.add_argument("--head_wd", type=float, default=0.0)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--conj_anneal_start", type=float, default=0.15)
    ap.add_argument("--conj_anneal_end", type=float, default=0.65)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_late_start", type=float, default=0.88)
    ap.add_argument("--ema_every", type=int, default=4)
    ap.add_argument("--ema_start", type=float, default=0.77)
    ap.add_argument("--ema_beta_fast", type=float, default=0.94)
    ap.add_argument("--ema_beta_slow", type=float, default=0.98)
    ap.add_argument("--power_ema_gamma", type=float, default=2.50)

    # 10-state semantic weights, CopySafe [2730, 8192) continuation ramp & data_ref v2 [0.60, 0.85] -> 0.15 anneal
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.24)
    ap.add_argument("--w_tc_shell", type=float, default=0.38)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tool_dead", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.60)
    ap.add_argument("--anneal_end", type=float, default=0.85)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--anneal_min_src", type=float, default=0.30)
    ap.add_argument("--anneal_min_dead", type=float, default=0.15)
    ap.add_argument("--args_cal_start", type=float, default=0.65)
    ap.add_argument("--args_cal_end", type=float, default=0.85)
    ap.add_argument("--use_qmc", type=int, default=1)
    ap.add_argument("--use_elide", type=int, default=0)
    ap.add_argument("--cont_base_ramp_len", type=int, default=2730)
    ap.add_argument("--cont_copy_zero_len", type=int, default=2730)
    ap.add_argument("--cont_copy_ramp_end", type=int, default=8192)
    ap.add_argument("--res0_rel", type=float, default=0.65)
    ap.add_argument("--primary_workers", type=int, default=2)

    # Async /data/train/extra/ mixing
    ap.add_argument("--enable_extra", type=int, default=1)
    ap.add_argument("--extra_start_frac", type=float, default=0.20)
    ap.add_argument("--extra_ramp_frac", type=float, default=0.06)
    ap.add_argument("--extra_p_max", type=float, default=0.28)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)

    # Runtime / preflight controls
    ap.add_argument("--target_train_wall", type=float, default=0.0)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--val_docs", type=int, default=20)
    ap.add_argument("--val_mod", type=int, default=33)
    ap.add_argument("--fold_val_temp", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--warmup_compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--tiny_smoke", type=int, default=0)
    return ap.parse_args()


def wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int,
    wsd_decay: float,
    min_lr_frac: float,
    mom_cooldown: bool,
):
    if step <= warmup_steps:
        lr = peak_lr * (float(step) / float(max(1, warmup_steps)))
    elif t_frac < wsd_decay:
        lr = peak_lr
    else:
        u = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
        lr = peak_lr * (min_lr_frac + (1.0 - min_lr_frac) * (1.0 - u))

    if mom_cooldown and t_frac >= wsd_decay:
        mom_cd = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
    else:
        mom_cd = 0.0
    return lr, mom_cd


def _lin_interp(t_frac: float, t0: float, t1: float, v0: float, v1: float) -> float:
    if t_frac <= t0:
        return float(v0)
    if t_frac >= t1:
        return float(v1)
    u = (t_frac - t0) / max(1e-6, t1 - t0)
    return float(v0 + (v1 - v0) * u)


def _bytelevel_unicode_to_bytes():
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
    return {chr(c): bytes([b]) for b, c in zip(bs, cs)}


def fit_safe_homo_micro_tokenizer(
    train_dir: str,
    out_path: str,
    vocab_size: int = 24576,
    max_docs: int = 160,
    tc_frac: float = 0.28,
    val_mod: int = 33,
):
    """Fit `SAFE_HOMO128_BPE_PAT` lossless subword tokenizer strictly on non-val `/data/train` repos."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

    gz_path = find_primary_gz(train_dir)
    if gz_path is None:
        raise FileNotFoundError(f"No primary sessions/traces gz found in {train_dir}")

    texts = []
    seen_repos = set()
    fallback_texts = []
    for raw in _open_gz_lines(gz_path):
        if len(texts) >= max_docs:
            break
        m_rep = _RAW_REPO_RE.search(raw[:1024]) or _RAW_REPO_RE.search(raw[-1024:])
        if m_rep is not None:
            rep_fast = canon_repo_name(m_rep.group(1).decode("utf-8", errors="ignore"))
            if rep_fast and is_val_repo(rep_fast, val_mod):
                continue
        try:
            obj = json.loads(raw)
        except Exception:
            continue
        txt = obj.get("text") or ""
        if len(txt) < 128:
            continue
        rep = extract_repo_canon(obj)
        if rep:
            if is_val_repo(rep, val_mod):
                continue
        elif is_doc_val_fallback(txt, val_mod):
            continue

        n_txt = len(txt)
        sliced = (
            txt
            if n_txt <= 24576
            else (txt[:8192] + "\n" + txt[n_txt // 2 - 4096 : n_txt // 2 + 4096] + "\n" + txt[-8192:])
        )
        if rep and rep in seen_repos:
            if len(fallback_texts) < max_docs:
                fallback_texts.append(sliced)
            continue
        if rep:
            seen_repos.add(rep)
        texts.append(sliced)

    if len(texts) < max_docs and fallback_texts:
        texts.extend(fallback_texts[: max_docs - len(texts)])
    if not texts:
        texts = ["def main():\n    return 0\n"]

    raw_bytes = sum(len(s) for s in texts)
    tc_budget = int(max(0.0, float(tc_frac)) * raw_bytes)
    per_doc_spans = []
    max_tc_k = 0
    for s in texts:
        sp_list = []
        pos_tc = 0
        while len(sp_list) < 4:
            p0 = s.find("<tool_call>", pos_tc)
            if p0 < 0:
                break
            p1 = s.find("</tool_call>", p0 + 11)
            if p1 < 0:
                break
            sp_list.append(s[p0 : p1 + 12])
            pos_tc = p1 + 12
        if sp_list:
            per_doc_spans.append(sp_list)
            if len(sp_list) > max_tc_k:
                max_tc_k = len(sp_list)

    tc_spans = []
    tc_bytes = 0
    if per_doc_spans and max_tc_k > 0 and tc_budget > 0:
        while tc_bytes < tc_budget:
            added = False
            for rk in range(max_tc_k):
                for sp_list in per_doc_spans:
                    if rk < len(sp_list):
                        sp = sp_list[rk]
                        tc_spans.append(sp)
                        tc_bytes += len(sp)
                        added = True
                        if tc_bytes >= tc_budget:
                            break
                if tc_bytes >= tc_budget:
                    break
            if not added:
                break

    fit_iter = []
    for s in texts:
        for j in range(0, len(s), 4096):
            fit_iter.append(s[j : j + 4096])
    for sp in tc_spans:
        for j in range(0, len(sp), 4096):
            fit_iter.append(sp[j : j + 4096])

    os.environ.setdefault("RAYON_NUM_THREADS", str(min(32, os.cpu_count() or 16)))
    vocab_size = max(264, ((int(vocab_size) + 7) // 8) * 8)
    min_freq = 4 if raw_bytes >= 250_000 else 2
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(MICRO_BPE_PAT), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    specials = ["<|bos|>", "<|eos|>", "<|pad|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_freq,
        max_token_length=32,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(fit_iter, trainer=trainer)

    u2b = _bytelevel_unicode_to_bytes()
    raw_j = json.loads(tok.to_str())
    vocab = raw_j["model"]["vocab"]
    special_set = {s["content"] for s in raw_j.get("added_tokens", [])}
    non_spec = sorted([(tid, sym) for sym, tid in vocab.items() if sym not in special_set])

    # Place all 256 single bytes + merge-closed BPE pieces in rank order, capped at `vocab_size - 3`
    max_base = vocab_size - 3
    single_bytes_list = []
    multi_bytes_list = []
    seen_bytes = set()
    for _, sym in non_spec:
        bseq = b"".join(u2b[ch] for ch in sym)
        if bseq in seen_bytes:
            continue
        seen_bytes.add(bseq)
        if len(bseq) == 1:
            single_bytes_list.append(bseq)
        else:
            multi_bytes_list.append(bseq)
    for b in range(256):
        bs1 = bytes([b])
        if bs1 not in seen_bytes:
            seen_bytes.add(bs1)
            single_bytes_list.append(bs1)

    keep_multi = max(0, max_base - len(single_bytes_list))
    ordered_bytes = single_bytes_list + multi_bytes_list[:keep_multi]
    vocab_b64 = [base64.b64encode(bseq).decode("ascii") for bseq in ordered_bytes]

    n_base = len(vocab_b64)
    bos_id = n_base
    eos_id = n_base + 1
    pad_id = n_base + 2
    spec_map = {"<|bos|>": bos_id, "<|eos|>": eos_id, "<|pad|>": pad_id}
    tot_v = n_base + len(spec_map)
    extra_pad = (
        (vocab_size - tot_v)
        if (tot_v <= vocab_size and (vocab_size % 2048 == 0))
        else ((-tot_v) % 8)
    )
    for k in range(extra_pad):
        spec_map[f"<|r{k}|>"] = tot_v + k
    tot_v += extra_pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "format": "tiktoken_bpe",
                "pat_str": MICRO_BPE_PAT,
                "vocab_b64": vocab_b64,
                "special_tokens": spec_map,
            },
            f,
        )

    mtok = M.load_micro_tokenizer(out_path)
    for s_chk in texts[: min(4, len(texts))]:
        ids_chk = mtok.encode(s_chk)
        assert mtok.decode(ids_chk) == s_chk, "ISO_HOMO_COPY roundtrip check failed!"
        offs_chk = mtok.token_offsets(s_chk)
        assert offs_chk.shape == (len(ids_chk), 2), "ISO_HOMO_COPY token_offsets shape mismatch!"
    return tot_v, bos_id, eos_id, pad_id


def collect_internal_val_docs(train_dir: str, max_docs: int = 24, max_scan: int = 4000, val_mod: int = 33):
    """Collect `resolved==1` repo-disjoint validation docs strictly from `/data/train` (`is_val_repo`)."""
    gz_path = find_primary_gz(train_dir)
    if gz_path is None or max_docs <= 0 or val_mod <= 1:
        return [], set()
    res1_docs = []
    res0_docs = []
    seen_repos = set()
    val_repos = set()
    try:
        for li, raw in enumerate(_open_gz_lines(gz_path)):
            if li >= max_scan and len(res1_docs) >= max(8, max_docs // 2):
                break
            if li >= max_scan * 2:
                break
            m_rep = _RAW_REPO_RE.search(raw[:1024]) or _RAW_REPO_RE.search(raw[-1024:])
            if m_rep is not None:
                rep_fast = canon_repo_name(m_rep.group(1).decode("utf-8", errors="ignore"))
                if rep_fast and not is_val_repo(rep_fast, val_mod):
                    continue
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text") or ""
            if len(txt) < 256 or "<tool_call>" not in txt:
                continue
            rep = extract_repo_canon(obj)
            is_v = is_val_repo(rep, val_mod) if rep else is_doc_val_fallback(txt, val_mod)
            if not is_v:
                continue
            if rep:
                val_repos.add(rep)
            if obj.get("resolved") in (1, True):
                if rep and rep in seen_repos and len(res1_docs) >= max_docs // 2:
                    continue
                if rep:
                    seen_repos.add(rep)
                res1_docs.append(txt)
                if len(res1_docs) >= max_docs:
                    break
            elif len(res0_docs) < max_docs:
                res0_docs.append(txt)
    except Exception:
        pass
    out = res1_docs[:max_docs]
    if len(out) < max_docs:
        out.extend(res0_docs[: max_docs - len(out)])
    return out, val_repos


@torch.no_grad()
def eval_val_docs_sharded(
    model: M.HNetInkling2Mini,
    val_encoded: list,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    eval_win: int = 32768,
    tok_obj=None,
    collect_temp_grid: bool = False,
):
    """8-GPU sharded `<tool_args>` BPB evaluator (`all`, `args`, `synth`, `copy`) + optional `1/tau*` grid."""
    was_train = model.training
    model.eval()
    try:
        W = model.lm_head.weight
        if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
            W = LEX.compose_vocab(W, model.head_surface_rows)
        W = W.to(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()

        t_grid = (
            [round(0.86 + 0.02 * k, 4) for k in range(7)]
            + [round(1.00 + 0.01 * k, 4) for k in range(36)]
        )
        n_t = len(t_grid) if collect_temp_grid else 0
        inv_ts = [1.0 / t for t in t_grid] if collect_temp_grid else []

        # Longest-first round-robin sharding across ranks
        ordered = sorted(val_encoded, key=lambda x: len(x[0]), reverse=True)
        local_docs = ordered[rank::world] if (use_ddp and world > 1) else ordered

        bos_id = int(model.c["bos_id"])
        eos_id = int(model.c["eos_id"])
        id_lens = getattr(tok_obj, "id_lens", None)

        # [all_nll, all_b, args_nll, args_b, syn_nll, syn_b, cpy_nll, cpy_b, ...temp_nlls]
        acc = torch.zeros(8 + n_t, dtype=torch.float64, device=device)

        for ids_np, cats_np in local_docs:
            dn = len(ids_np)
            if dn < 8:
                continue
            win_slices = [(0, min(dn, eval_win), False)]
            if dn > eval_win:
                pos_a = np.flatnonzero((cats_np[eval_win // 2 :] == 6) | (cats_np[eval_win // 2 :] == 7))
                if len(pos_a) > 0:
                    mid_a = int(pos_a[len(pos_a) // 2]) + (eval_win // 2)
                    st1 = max(1, min(dn - eval_win, mid_a - eval_win // 2))
                else:
                    st1 = dn - eval_win
                win_slices.append((st1, min(dn, st1 + eval_win), True))

            for st0, en0, prep_bos in win_slices:
                s_ids = ids_np[st0:en0]
                s_cats = cats_np[st0:en0]
                if prep_bos:
                    s_ids = np.concatenate([np.array([bos_id], dtype=s_ids.dtype), s_ids])
                    s_cats = np.concatenate([np.array([0], dtype=s_cats.dtype), s_cats])
                L = len(s_ids)
                if L < 8:
                    continue
                tgt_np = s_ids[1:].astype(np.int64)
                ct_np = s_cats[1:].astype(np.int64)
                ids_t = torch.from_numpy(s_ids.astype(np.int64)).to(device)
                cats_t = torch.from_numpy(s_cats.astype(np.int64)).to(device)
                inp = ids_t[:-1]
                tgt = ids_t[1:]
                ct = cats_t[1:]
                cu, _ = M.doc_boundaries_from_ids(inp.unsqueeze(0), bos_id, eos_id)
                h = model.forward_hidden(inp, cu, return_aux=False)
                N = inp.numel()
                score_from = (N // 2) if prep_bos else 0

                for i in range(score_from, N, 4096):
                    j = min(N, i + 4096)
                    lg = F.linear(h[i:j], W).float()
                    tc = tgt[i:j]
                    cc = ct[i:j]
                    ce = F.cross_entropy(lg, tc, reduction="none")
                    vm = (cc > 0) & (tc != bos_id)
                    if vm.any():
                        acc[0] += ce[vm].double().sum()
                    sm = (cc == 6) & (tc != bos_id)
                    cm = (cc == 7) & (tc != bos_id)
                    am = sm | cm
                    if am.any():
                        acc[2] += ce[am].double().sum()
                        if sm.any():
                            acc[4] += ce[sm].double().sum()
                        if cm.any():
                            acc[6] += ce[cm].double().sum()
                        if collect_temp_grid:
                            lg_a = lg[am]
                            tc_a = tc[am]
                            for ti, inv_t in enumerate(inv_ts):
                                acc[8 + ti] += F.cross_entropy(lg_a * inv_t, tc_a, reduction="sum").double()

                tgt_sc = tgt_np[score_from:]
                ct_sc = ct_np[score_from:]
                vm_np = (ct_sc > 0) & (tgt_sc != bos_id)
                sm_np = (ct_sc == 6) & (tgt_sc != bos_id)
                cm_np = (ct_sc == 7) & (tgt_sc != bos_id)
                am_np = sm_np | cm_np
                if id_lens is not None:
                    bl = id_lens[tgt_sc]
                    acc[1] += float(bl[vm_np].sum())
                    acc[3] += float(bl[am_np].sum())
                    acc[5] += float(bl[sm_np].sum())
                    acc[7] += float(bl[cm_np].sum())
                else:
                    b_mask = tgt_sc >= 4
                    acc[1] += float((b_mask & vm_np).sum())
                    acc[3] += float((b_mask & am_np).sum())
                    acc[5] += float((b_mask & sm_np).sum())
                    acc[7] += float((b_mask & cm_np).sum())

        if use_ddp and world > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)

        ln2 = math.log(2.0)
        b_all = max(1.0, float(acc[1].item()))
        b_arg = float(acc[3].item())
        b_syn = float(acc[5].item())
        b_cpy = float(acc[7].item())
        bpb_all = float(acc[0].item()) / (b_all * ln2)
        bpb_args = (float(acc[2].item()) / (b_arg * ln2)) if b_arg > 0.0 else bpb_all
        bpb_syn = (float(acc[4].item()) / (b_syn * ln2)) if b_syn > 0.0 else bpb_args
        bpb_cpy = (float(acc[6].item()) / (b_cpy * ln2)) if b_cpy > 0.0 else bpb_args

        best_temp = 1.0
        temp_gain = 0.0
        if collect_temp_grid and b_arg > 0.0:
            inv_den = 1.0 / (b_arg * ln2)
            bpbs_t = [float(acc[8 + ti].item()) * inv_den for ti in range(n_t)]
            idx_one = t_grid.index(1.0)
            raw_bpb_t = bpbs_t[idx_one]
            best_ti = int(min(range(n_t), key=lambda k: bpbs_t[k]))
            cand_t = float(t_grid[best_ti])
            gain = raw_bpb_t - bpbs_t[best_ti]
            if gain > 5e-5 and abs(cand_t - 1.0) > 1e-6:
                best_temp = cand_t
                temp_gain = gain

        return {
            "val_bpb_all": bpb_all,
            "val_bpb_args": bpb_args,
            "val_bpb_synth": bpb_syn,
            "val_bpb_copy": bpb_cpy,
            "best_temp": best_temp,
            "temp_gain": temp_gain,
        }
    finally:
        if was_train:
            model.train()


def main():
    args = parse_args()
    t_wall0 = time.perf_counter()
    args.budget = _resolve_budget_seconds(float(args.budget))
    train_dir = resolve_train_dir(args.data_dir)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1
    if torch.cuda.is_available():
        dev_idx = local_rank % torch.cuda.device_count()
        torch.cuda.set_device(dev_idx)
        device = torch.device("cuda", dev_idx)
        backend = "nccl"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
        backend = "gloo"
        args.train_seq_len = min(int(args.train_seq_len), 1024)
        args.eval_seq_len = min(int(args.eval_seq_len), 1024)
        args.micro_fit_docs = min(int(args.micro_fit_docs), 24)
        args.val_docs = min(int(args.val_docs), 2)

    if use_ddp and not dist.is_initialized():
        if backend == "nccl":
            dist.init_process_group(backend=backend, rank=rank, world_size=world, device_id=device)
        else:
            dist.init_process_group(backend=backend, rank=rank, world_size=world)

    random.seed(args.seed + rank * 997)
    np.random.seed((args.seed + rank * 997) & 0xFFFFFFFF)
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
    if use_ddp:
        dist.barrier()

    # Launch async `/data/train/extra` subset discovery + internal val doc scan on rank 0 concurrently with tokenizer fit
    extra_disc_box = {"info": None, "done": False}
    extra_disc_thread = None
    want_extra = bool(args.enable_extra) and os.path.isdir(os.path.join(train_dir, "extra"))
    if want_extra and rank == 0:
        def _run_disc():
            t_d0 = time.perf_counter()
            info = auto_discover_subsets(train_dir)
            extra_disc_box["info"] = info
            extra_disc_box["done"] = True
            print(
                f"[extra] async auto_discover_subsets finished in {time.perf_counter() - t_d0:.1f}s: "
                f"weights={info.get('weights', [])}",
                flush=True,
            )
        extra_disc_thread = threading.Thread(target=_run_disc, daemon=True)
        extra_disc_thread.start()

    val_disc_box = {"docs": [], "repos": set()}
    val_disc_thread = None
    if rank == 0 and int(args.val_docs) > 0:
        def _run_val_disc():
            docs, reps = collect_internal_val_docs(
                train_dir, max_docs=int(args.val_docs), max_scan=4000, val_mod=int(args.val_mod)
            )
            val_disc_box["docs"] = docs
            val_disc_box["repos"] = reps
        val_disc_thread = threading.Thread(target=_run_val_disc, daemon=True)
        val_disc_thread.start()

    # 1. Fit SAFE_HOMO128_BPE_PAT micro-tokenizer (V=24,576 = 12 * 2048) strictly on non-val repos
    tok_json_path = None
    phi_lut_gpu = None
    canon_lut_np = None
    if args.tokenizer_type == "byte":
        vocab_size = M.BYTE_VOCAB
        bos_id = M.BOS_ID
        eos_id = M.EOS_ID
        pad_id = M.PAD_ID
        tok_obj = None
    else:
        tok_json_path = os.path.join(args.out_dir, "tokenizer.json")
        meta_tok = [0, 0, 1, 2, None]
        if rank == 0:
            try:
                t_ft0 = time.perf_counter()
                v_sz, b_id, e_id, p_id = fit_safe_homo_micro_tokenizer(
                    train_dir,
                    tok_json_path,
                    vocab_size=int(args.micro_vocab),
                    max_docs=int(args.micro_fit_docs),
                    tc_frac=float(args.micro_tc_frac),
                    val_mod=int(args.val_mod),
                )
                meta_tok = [v_sz, b_id, e_id, p_id, None]
                print(
                    f"[tok] fitted SAFE_HOMO128 micro BPE V={v_sz} (bos={b_id}, eos={e_id}, pad={p_id}) "
                    f"in {time.perf_counter() - t_ft0:.2f}s",
                    flush=True,
                )
            except BaseException as exc:
                meta_tok = [0, 0, 1, 2, repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(meta_tok, src=0)
        if meta_tok[4] is not None:
            raise RuntimeError(f"Tokenizer fit failed on rank 0: {meta_tok[4]}")
        vocab_size, bos_id, eos_id, pad_id = [int(x) for x in meta_tok[:4]]
        tok_obj = M.load_micro_tokenizer(tok_json_path)
        phi_np, _, canon_lut_np, tr_stats = M.build_micro_transducer_tables(tok_obj, vocab_size)
        phi_lut_gpu = torch.from_numpy(phi_np).to(device=device, dtype=torch.long)
        if rank == 0:
            print(f"[tok] transducer tables: {tr_stats}", flush=True)

    # 2. Collect & broadcast repo-disjoint internal validation docs AND launch PrimaryStreamPool early
    #    so background workers fill SharedMemory slots while 1-step GPU compile warmup runs!
    val_encoded = []
    val_repos = set()
    if rank == 0:
        t_v0 = time.perf_counter()
        if val_disc_thread is not None:
            val_disc_thread.join()
        raw_val_docs = val_disc_box["docs"]
        val_repos = val_disc_box["repos"]
        for txt in raw_val_docs:
            enc = encode_tagged_doc(txt, tok_obj, bos_id, eos_id)
            if enc is not None:
                d_ids, d_cats = enc
                d_cats = tag_window_copy_2grams(d_ids, d_cats, canon_lut_np, bos_id=bos_id, max_rare_occ=24)
                val_encoded.append((d_ids, d_cats))
        print(
            f"[val] collected {len(val_encoded)} repo-disjoint internal val docs "
            f"({len(val_repos)} repos) in {time.perf_counter() - t_v0:.2f}s",
            flush=True,
        )
    val_bcast = [val_encoded, sorted(val_repos)]
    if use_ddp:
        dist.broadcast_object_list(val_bcast, src=0)
    val_encoded = val_bcast[0]
    val_repos = set(val_bcast[1])
    has_val = len(val_encoded) > 0

    train_T = int(args.train_seq_len)
    win_per_step = max(1, int(args.windows_per_step))
    N_loc = train_T * win_per_step

    prim_stream = PrimaryStreamPool(
        train_dir,
        target_T=train_T + 1,
        bos_id=bos_id,
        eos_id=eos_id,
        vocab_size=vocab_size,
        rank=rank,
        world=world,
        seed=args.seed,
        val_mod=int(args.val_mod),
        res0_keep_prob=float(args.res0_rel),
        n_slots=24 if device.type == "cuda" else 4,
        n_workers=int(args.primary_workers) if (device.type == "cuda" and not int(args.tiny_smoke)) else 1,
        tok_json_path=tok_json_path,
        use_qmc=bool(args.use_qmc),
        use_elide=bool(args.use_elide),
    )
    extra_stream = None
    extra_launched = False
    extra_stopped = False

    try:
        # 3. Build model config (EXACT frozen data_ref v2 12L x 1024D trunk + full-rank H-Net outer)
        trunk_cfg = dict(M.DATA_REF_V2_TRUNK_CONFIG)
        if int(args.tiny_smoke):
            trunk_cfg.update(
                layers=2, hidden=128, inter=256, heads=4, kv_heads=2, head_dim=32,
                sliding_window_size=64, rel_extent=64, full_attn_every=2, full_attn_offset=1,
                loop_start=1, loop_end=2, loop_num_passes=1, n_layers_per_attn_res_block=1,
                checkpoint_loop=False,
            )
            d_outer = 128
            outer_inter = 256
            n_enc = 1
            n_dec = 1
            trunk_bucket = 64
            ckpt_outer = False
        else:
            d_outer = int(args.d_outer)
            outer_inter = int(args.outer_inter)
            n_enc = int(args.n_enc)
            n_dec = int(args.n_dec)
            trunk_bucket = int(args.trunk_bucket)
            ckpt_outer = bool(args.checkpoint_outer)

        mcfg = dict(
            M.HNET_DEFAULT_CONFIG,
            tokenizer_type=str(args.tokenizer_type),
            vocab=int(vocab_size),
            bos_id=int(bos_id),
            eos_id=int(eos_id),
            pad_id=int(pad_id),
            seq_len=int(args.eval_seq_len),
            d_outer=d_outer,
            outer_inter=outer_inter,
            n_enc=n_enc,
            n_dec=n_dec,
            ema_groups=int(args.ema_groups),
            hnet_mode=str(args.hnet_mode),
            target_ratio=float(args.target_ratio),
            ratio_loss_weight=float(args.ratio_loss_weight),
            trunk_bucket=trunk_bucket,
            checkpoint_outer=ckpt_outer,
            trunk=trunk_cfg,
        )

        # Patch frozen Inkling 2 Mini trunk CUDA/Triton kernels & Inductor hooks
        inkling_sconv.patch(IT)
        inkling_static_sconv.patch(IT)
        if trunk_cfg.get("checkpoint_loop", False):
            inkling_ckpt.patch(IT)
        if args.compile and device.type == "cuda" and not int(args.tiny_smoke):
            IT.compile_blocks()
            OZ.compile_optim_helpers()

        model = M.HNetInkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

        # Compile-away 4-channel DualSurface (`InSurface` + `SurfHead`, zero eval overhead)
        surf_rows_all = None
        if int(args.use_dual_surface) and tok_obj is not None and canon_lut_np is not None:
            surf_specials = (*tok_obj.special_tokens.values(), bos_id, eos_id, pad_id)
            surf_rows_all = LEX.surface_rows(
                tok_obj.pb, canon_lut_np, specials=surf_specials
            ).to(device=device, dtype=torch.long)
            model.surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            model.head_surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        pc = model.param_counts()

        # Verify SM90 100%-SMEM DenseBF16CE kernel (`smem_elems = 24,576` at V=24,576)
        smem_ok = CK.verify_dense_bf16_ce(vocab_size, d_outer, device) if device.type == "cuda" else False

        # Exact frozen data_ref v2 LR & Hyperball WD setup (emb_wd=0.04, muon_wd=0.0, head_wd=0.0)
        trunk_hidden = float(trunk_cfg["hidden"])
        base_scale = ((512.0 / trunk_hidden) ** 0.5) * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale

        opt = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            emb_wd=float(args.emb_wd),
            muon_wd=float(args.muon_wd),
            head_wd=float(args.head_wd),
            head_row_eq=float(args.head_row_eq),
        )
        if args.compile and device.type == "cuda" and not int(args.tiny_smoke):
            opt.warmup_compiled_helpers()

        ce_chunk = min(int(args.ce_chunk), N_loc)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk,
            vocab=vocab_size,
            hidden=d_outer,
            device=device,
            world=world,
            surf_rows=model.head_surface_rows,
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works = []

        # 4. 1-step unclocked synthetic compile warmup at exact `(N_loc, m_floor)` shape,
        #    then restore bit-exact initial weights & optimizer state BEFORE `clock.init()`.
        if int(args.warmup_compile) and args.compile and device.type == "cuda" and not int(args.tiny_smoke):
            t_wc0 = time.perf_counter()
            init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            ids_syn = torch.randint(0, max(4, min(vocab_size - 4, 2048)), (N_loc,), device=device, dtype=torch.long)
            cu_syn_list = [k * train_T for k in range(win_per_step)] + [N_loc]
            cu_syn = torch.tensor(cu_syn_list, device=device, dtype=torch.int32)
            tgt_syn = torch.roll(ids_syn, -1)
            wt_syn = torch.ones(N_loc, device=device, dtype=torch.float32)
            am_syn = torch.zeros(N_loc, device=device, dtype=torch.float32)
            ws_syn = wt_syn.sum()
            w_work_syn = dist.all_reduce(ws_syn, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            opt.zero_grads()
            head_works.clear()
            h_syn, rloss_syn, _ = model.forward_hidden(ids_syn, cu_syn, return_aux=True)
            lce_syn = CK.FusedDenseBF16CE.apply(
                h_syn, opt.head_act, tgt_syn, wt_syn, am_syn,
                ws_syn, w_work_syn, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                None, 0.0, True, float(args.z_loss),
            )
            (lce_syn + float(args.ratio_loss_weight) * rloss_syn).backward()
            opt.step(0.0, 0.0, ce_ws.gW_fp32_pad, head_works)
            torch.cuda.synchronize(device)

            # Undo warmup step completely per nanotb/clock.py spec
            model.load_state_dict(init_sd, strict=True)
            if surf_rows_all is not None:
                model.surface_rows = surf_rows_all
                model.head_surface_rows = surf_rows_all
            opt.reset_from_model()
            opt.zero_grads()
            head_works.clear()
            del init_sd, ids_syn, cu_syn, tgt_syn, wt_syn, am_syn, ws_syn, h_syn, rloss_syn, lce_syn
            gc.collect()
            torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()
            if rank == 0:
                print(
                    f"[warmup] 1-step unclocked Inductor+SMEM-CE warmup & state reset done in "
                    f"{time.perf_counter() - t_wc0:.2f}s (smem_ce={smem_ok})",
                    flush=True,
                )

        # 5. Precompute 10-state semantic LUTs & continuation CopySafe `[2048, 8192)` ramps
        # Categories: 0:pad, 1:sys, 2:user, 3:reply, 4:think, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src, 9:tool_dead
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, args.w_reply, args.w_think, args.w_tc_shell, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0],
            dtype=torch.float32, device=device,
        )
        w_dead_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_tool_dead],
            dtype=torch.float32, device=device,
        )
        # HomoConj-CE applies ONLY outside <tool_args> (never perturbs cats 6, 7 calibration)
        conj_cat_lut = torch.tensor(
            [False, True, True, True, True, True, False, False, True, True],
            dtype=torch.bool, device=device,
        )
        has_conj = (phi_lut_gpu is not None) and bool((phi_lut_gpu >= 0).any().item())

        base_ramp_len = min(train_T, max(0, int(args.cont_base_ramp_len)))
        cont_base_ramp = (
            torch.linspace(0.10, 1.0, base_ramp_len, dtype=torch.float32, device=device)
            if base_ramp_len > 0
            else None
        )
        c_zero = min(train_T, max(0, int(args.cont_copy_zero_len)))
        c_end = min(train_T, max(c_zero, int(args.cont_copy_ramp_end)))
        cont_copy_mult = torch.ones(train_T, dtype=torch.float32, device=device)
        if c_zero > 0:
            cont_copy_mult[:c_zero] = 0.0
        if c_end > c_zero:
            cont_copy_mult[c_zero:c_end] = torch.linspace(0.0, 1.0, c_end - c_zero, dtype=torch.float32, device=device)

        # Compute training wall-clock budget:
        #   - In `smoke: true` mode (`b_tot <= 90s`, 60 clocked seconds inside ~300s cap), run full `b_tot` clocked seconds!
        #   - In scored `speedrun` mode (`900s`+), deduct `startup_so_far` + `reserve_s` so `total_seconds` fits inside `--budget`.
        startup_so_far = max(0.0, time.perf_counter() - t_wall0)
        b_tot = float(args.budget)
        if float(args.target_train_wall) > 0.0:
            train_budget_s = max(15.0, float(args.target_train_wall) - startup_so_far)
        elif b_tot <= 90.0:
            train_budget_s = b_tot
        elif b_tot < 240.0:
            train_budget_s = max(15.0, b_tot - max(8.0, 0.12 * b_tot) - startup_so_far)
        elif b_tot <= 1200.0:
            reserve_s = 92.0
            train_budget_s = max(15.0, b_tot - reserve_s - startup_so_far)
        else:
            reserve_s = 110.0
            train_budget_s = max(15.0, b_tot - reserve_s - startup_so_far)

        if rank == 0:
            print(
                f"[init] HNetInkling2Mini mode={args.hnet_mode} tok={args.tokenizer_type}(V={vocab_size}, surf={surf_rows_all is not None}) "
                f"R={args.target_ratio} r_w={args.ratio_loss_weight} T={train_T}x{win_per_step} world={world} "
                f"global_toks/step={world * N_loc:,} smem_ce={smem_ok} "
                f"params={pc['total_params']/1e6:.2f}M (trunk={pc['trunk_params']/1e6:.2f}M, "
                f"outer={pc['outer_params']/1e6:.2f}M, emb+head={(pc['embed_params']+pc['lm_head_params'])/1e6:.2f}M) "
                f"peak_lr={peak_lr:.5f} adam_lr={peak_adam_lr:.5f} wd=({args.muon_wd},{args.head_wd},{args.emb_wd}) "
                f"startup={startup_so_far:.1f}s train_budget={train_budget_s:.1f}s (budget={b_tot:.1f}s)",
                flush=True,
            )

        def _fetch_one_window(p_extra: float, rng_mix: random.Random):
            arr_pair = None
            if extra_stream is not None and p_extra > 0.0 and rng_mix.random() < p_extra:
                arr_pair = extra_stream.try_get_window(timeout=0.05)
            if arr_pair is None:
                arr_pair = prim_stream.get_window(timeout=60.0)
            ids_np, cats_np = arr_pair
            is_cont = bool(cats_np[0] == CONT_SENTINEL or ids_np[0] != bos_id)
            if cats_np[0] == CONT_SENTINEL:
                cats_np = cats_np.copy()
                cats_np[0] = 0
            ids_t = torch.from_numpy(ids_np.astype(np.int64)).to(device, non_blocking=True)
            cats_t = torch.from_numpy(cats_np.astype(np.int64)).to(device, non_blocking=True)
            inp = ids_t[:-1]
            tgt = ids_t[1:]
            cat_t = cats_t[1:].clamp(min=0, max=9)
            cu, _ = M.doc_boundaries_from_ids(inp.unsqueeze(0), bos_id, eos_id)
            valid = (tgt != bos_id) & (cat_t > 0)
            return inp, cu, tgt, cat_t, valid, is_cont

        def _next_packed_batch(p_extra: float, rng_mix: random.Random, w_lut: torch.Tensor):
            if win_per_step == 1:
                inp, cu, tgt, cat_t, valid, is_cont = _fetch_one_window(p_extra, rng_mix)
                vf = valid.to(torch.float32)
                w_tok = w_lut.index_select(0, cat_t) * vf
                if is_cont:
                    if cont_base_ramp is not None:
                        w_tok[:base_ramp_len] = w_tok[:base_ramp_len] * cont_base_ramp
                    if c_end > 0:
                        is_cpy = (cat_t == 7)
                        w_tok = torch.where(is_cpy, w_tok * cont_copy_mult, w_tok)
                a_mask = ((cat_t == 6) | (cat_t == 7)).to(torch.float32) * vf
                return inp, cu, tgt, cat_t, valid, w_tok, a_mask

            inps, cus, tgts, cats, vals, ws, ams = [], [], [], [], [], [], []
            off = 0
            for wi in range(win_per_step):
                inp, cu, tgt, cat_t, valid, is_cont = _fetch_one_window(p_extra, rng_mix)
                vf = valid.to(torch.float32)
                w_tok = w_lut.index_select(0, cat_t) * vf
                if is_cont:
                    if cont_base_ramp is not None:
                        w_tok[:base_ramp_len] = w_tok[:base_ramp_len] * cont_base_ramp
                    if c_end > 0:
                        is_cpy = (cat_t == 7)
                        w_tok = torch.where(is_cpy, w_tok * cont_copy_mult, w_tok)
                a_mask = ((cat_t == 6) | (cat_t == 7)).to(torch.float32) * vf
                inps.append(inp)
                cus.append(cu if wi == 0 else (cu[1:] + off))
                tgts.append(tgt)
                cats.append(cat_t)
                vals.append(valid)
                ws.append(w_tok)
                ams.append(a_mask)
                off += inp.numel()
            return (
                torch.cat(inps, dim=0),
                torch.cat(cus, dim=0),
                torch.cat(tgts, dim=0),
                torch.cat(cats, dim=0),
                torch.cat(vals, dim=0),
                torch.cat(ws, dim=0),
                torch.cat(ams, dim=0),
            )

        rng_mix = random.Random(args.seed + 7)
        batch_mult = float(world * N_loc) / float(max(1, world * 32768))

        # 6. Synchronized start clock & nanotb.clock.init
        if _ntb_clock is not None:
            _ntb_clock.init(args.out_dir)
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
        t_train0 = time.perf_counter()
        ctrl_t = torch.zeros(1, dtype=torch.float32, device=device)

        step = 0
        total_toks = 0
        p_extra_cur = 0.0
        elapsed_s = 0.0
        avg_dt = 0.30
        last_sync_step = 0
        last_sync_s = 0.0
        last_stats = {"R_emp": float(args.target_ratio), "F_rate": 0.5, "G_rate": 0.5, "ratio_loss": 0.0}
        loss_ema = 0.0
        args_nll_ema = 0.0

        while True:
            step += 1
            total_toks += world * N_loc

            if int(args.max_steps) > 0:
                t_frac = (step - 0.5) / float(max(1, int(args.max_steps)))
            else:
                est_s = last_sync_s + (step - 1 - last_sync_step) * avg_dt
                t_frac = min(1.0, est_s / max(1.0, train_budget_s))

            lr_cur, mom_cd_cur = wsd_schedule(
                step=step,
                t_frac=t_frac,
                peak_lr=peak_lr,
                warmup_steps=int(args.warmup_steps),
                wsd_decay=float(args.wsd_decay),
                min_lr_frac=float(args.min_lr_frac),
                mom_cooldown=bool(args.mom_cooldown),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            # D9 context -> pure <tool_args> cooldown + synth/copy unity calibration + HomoConj-CE anneal
            af_ctx = _lin_interp(t_frac, float(args.anneal_start), float(args.anneal_end), 1.0, float(args.anneal_min))
            af_src = _lin_interp(t_frac, float(args.anneal_start), float(args.anneal_end), 1.0, float(args.anneal_min_src))
            af_dead = _lin_interp(t_frac, float(args.anneal_start), float(args.anneal_end), 1.0, float(args.anneal_min_dead))
            w6_cur = _lin_interp(t_frac, float(args.args_cal_start), float(args.args_cal_end), float(args.w_args_synth), float(args.w_args))
            w7_cur = _lin_interp(t_frac, float(args.args_cal_start), float(args.args_cal_end), float(args.w_args_copy), float(args.w_args))
            beta_conj_cur = (
                _lin_interp(t_frac, float(args.conj_anneal_start), float(args.conj_anneal_end), float(args.beta_conj_max), 0.0)
                if has_conj
                else 0.0
            )
            head_drop_cur = _lin_interp(t_frac, float(args.drop_anneal_start), 1.0, float(args.head_drop), 0.0)

            w_lut_cur = (
                af_ctx * w_ctx_lut
                + af_src * w_src_lut
                + af_dead * w_dead_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )

            inp, cu, tgt, cat_t, valid, w_tok, a_mask = _next_packed_batch(p_extra_cur, rng_mix, w_lut_cur)
            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_t) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            w_sum_tot = w_tok.sum()
            w_work = dist.all_reduce(w_sum_tot, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            if _ntb_clock is not None:
                _ntb_clock.start()

            opt.zero_grads()
            head_works.clear()

            h, ratio_loss, h_stats = model.forward_hidden(inp, cu, return_aux=True)
            if head_drop_cur > 0.0 and model.training:
                h = F.dropout(h, p=head_drop_cur, training=True)

            loss_ce = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt, w_tok, a_mask,
                w_sum_tot, w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, float(args.z_loss),
            )
            total_loss = loss_ce + float(args.ratio_loss_weight) * ratio_loss
            total_loss.backward()

            opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )
            clock_go = bool(_ntb_clock.stop()) if _ntb_clock is not None else True

            lv = float(loss_ce.detach().item())
            anll_v = float((args_stats_out[0] / args_stats_out[1].clamp(min=1.0)).item())
            loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)
            args_nll_ema = anll_v if step == 1 else (0.95 * args_nll_ema + 0.05 * anll_v)
            last_stats = h_stats

            need_sync = (
                step <= 4
                or (not clock_go)
                or (step % 8 == 0)
                or (int(args.swa_every) > 0 and step % int(args.swa_every) == 0)
                or (int(args.ema_every) > 0 and step % int(args.ema_every) == 0)
                or (int(args.max_steps) > 0 and step >= int(args.max_steps))
                or (int(args.max_steps) == 0 and elapsed_s >= max(0.0, train_budget_s - 20.0))
            )
            if need_sync:
                if rank == 0:
                    ctrl_t[0] = float(time.perf_counter() - t_train0)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_s = float(ctrl_t.item())
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_s - last_sync_s) / float(step - last_sync_step))
                last_sync_s = new_s
                last_sync_step = step
                elapsed_s = new_s

                t_sync = (
                    (step / float(max(1, int(args.max_steps))))
                    if int(args.max_steps) > 0
                    else (elapsed_s / max(1.0, train_budget_s))
                )

                # Launch Off-GIL ExtraStreamPool once async discovery finishes & t_sync >= 0.12
                if want_extra and (not extra_launched) and t_sync >= 0.12:
                    disc_obj = [None]
                    if rank == 0:
                        if extra_disc_thread is not None:
                            extra_disc_thread.join(timeout=60.0)
                        disc_obj[0] = extra_disc_box["info"]
                    if use_ddp:
                        dist.broadcast_object_list(disc_obj, src=0)
                    disc_info = disc_obj[0]
                    extra_launched = True
                    if disc_info and disc_info.get("weights"):
                        extra_stream = ExtraStreamPool(
                            train_dir,
                            target_T=train_T + 1,
                            bos_id=bos_id,
                            eos_id=eos_id,
                            vocab_size=vocab_size,
                            rank=rank,
                            world=world,
                            seed=args.seed,
                            val_mod=int(args.val_mod),
                            exclude_repos_canon=sorted(val_repos),
                            n_slots=16 if device.type == "cuda" else 4,
                            discovery_info=disc_info,
                            tok_json_path=tok_json_path,
                            use_qmc=bool(args.use_qmc),
                            use_elide=bool(args.use_elide),
                        )
                        if rank == 0:
                            print(
                                f"[extra] launched Off-GIL SHM stream at step={step} t={t_sync:.3f} "
                                f"subsets={disc_info.get('weights')}",
                                flush=True,
                            )

                if extra_stream is not None and not extra_stopped:
                    ex_s0 = float(args.extra_start_frac)
                    ex_sr = max(0.0, float(args.extra_ramp_frac))
                    ex_a0 = float(args.extra_anneal_start)
                    ex_a1 = max(ex_a0 + 1e-4, float(args.extra_anneal_end))
                    if t_sync >= ex_a1:
                        p_extra_cur = 0.0
                        extra_stream.close()
                        extra_stopped = True
                        if rank == 0:
                            print(
                                f"[extra] stopped at step={step} t={t_sync:.3f} "
                                f"(delivered={extra_stream.delivered}) -> 100% primary",
                                flush=True,
                            )
                    elif t_sync < ex_s0:
                        p_extra_cur = 0.0
                    elif ex_sr > 1e-6 and t_sync < ex_s0 + ex_sr:
                        p_extra_cur = float(args.extra_p_max) * ((t_sync - ex_s0) / ex_sr)
                    elif t_sync > ex_a0:
                        u_ex = min(1.0, max(0.0, (t_sync - ex_a0) / (ex_a1 - ex_a0)))
                        p_extra_cur = float(args.extra_p_max) * 0.5 * (1.0 + math.cos(math.pi * u_ex))
                    else:
                        p_extra_cur = float(args.extra_p_max)

                if int(args.swa_every) > 0 and (step % int(args.swa_every) == 0) and t_sync >= float(args.swa_start):
                    opt.update_swa(include_late=(t_sync >= float(args.swa_late_start)))
                if int(args.ema_every) > 0 and (step % int(args.ema_every) == 0) and t_sync >= float(args.ema_start):
                    opt.update_ema(
                        beta_fast=float(args.ema_beta_fast),
                        beta_slow=float(args.ema_beta_slow),
                        pema_gamma=float(args.power_ema_gamma),
                    )

                if rank == 0 and (step <= 3 or (not clock_go) or step % int(args.log_every) == 0):
                    tok_s = total_toks / max(1e-3, elapsed_s)
                    mr, hr, er = opt.norm_ratios()
                    print(
                        f"[step {step:5d}] t={t_sync:.3f} ({elapsed_s:6.1f}s) "
                        f"ce={lv:.4f} args_nll={anll_v:.4f}(ema={args_nll_ema:.4f}) "
                        f"R_emp={h_stats['R_emp']:.2f} M={h_stats['M']} rloss={h_stats['ratio_loss']:.4f} "
                        f"lr={lr_cur:.5f} af={af_ctx:.2f} bcj={beta_conj_cur:.3f} p_ex={p_extra_cur:.2f} "
                        f"wr=({mr:.3f},{hr:.3f},{er:.3f}) {tok_s/1e6:.2f}M_tok/s",
                        flush=True,
                    )

                if not clock_go:
                    break
                if int(args.max_steps) > 0 and step >= int(args.max_steps):
                    break
                if int(args.max_steps) == 0 and b_tot > 90.0 and (elapsed_s + avg_dt * 1.15) >= train_budget_s:
                    break

        # 7. Free CE workspace & restore eager trunk block hooks before variable-length val scoring
        del ce_ws
        if device.type == "cuda":
            torch.cuda.empty_cache()

        IT._SLIDE_PRE = IT._sliding_attn_pre
        IT._FULL_PRE = IT._full_attn_pre
        IT._ATTN_POST = IT._attn_out_and_sconv
        IT._MLP_POST = IT._mlp_and_sconv
        IT._MLP_POST_NORMED = IT._mlp_normed_and_sconv
        IT._MSG_GATE = IT._msg_gate_fn

        opt.sync_fp32_to_model()
        model.mark_weights_dirty()
        opt._final_adam_backup = [p.detach().clone() for p in opt.adam_params]

        cand_names = []
        if opt.swa_n >= 1:
            cand_names.extend(["swa", "swa_sph", "blend_swa_final"])
        if opt.swa_late_n >= 1:
            cand_names.extend(["swa_late", "swa_late_sph"])
        if opt.ema_n >= 1:
            cand_names.extend(["ema_fast", "ema_slow", "ema_slow_sph"])
            if opt.swa_n >= 1:
                cand_names.extend(["blend_swa_ema", "blend_swa_ema_sph"])

        best_name = "final"
        best_temp = 1.0
        best_metrics = {}
        eval_win = min(32768, int(args.eval_seq_len))

        if has_val and not int(args.tiny_smoke):
            t_sel0 = time.perf_counter()
            m_fin = eval_val_docs_sharded(
                model, val_encoded, device, rank, world, use_ddp, eval_win=eval_win, tok_obj=tok_obj, collect_temp_grid=False
            )
            best_bpb = m_fin["val_bpb_args"]
            best_metrics = dict(m_fin)
            cand_scores = {"final": round(best_bpb, 6)}
            last_loaded = "final"

            for cname in cand_names:
                if opt.sync_avg_to_model(cname):
                    model.mark_weights_dirty()
                    last_loaded = cname
                    mc = eval_val_docs_sharded(
                        model, val_encoded, device, rank, world, use_ddp, eval_win=eval_win, tok_obj=tok_obj, collect_temp_grid=False
                    )
                    cbpb = mc["val_bpb_args"]
                    cand_scores[cname] = round(cbpb, 6)
                    if cbpb < best_bpb - 5e-5:
                        best_bpb = cbpb
                        best_name = cname
                        best_metrics = dict(mc)

            if best_name != last_loaded:
                if best_name == "final":
                    opt.restore_final_to_model()
                else:
                    opt.sync_avg_to_model(best_name)
                model.mark_weights_dirty()
            best_metrics["candidates"] = cand_scores
            if rank == 0:
                c_str = " ".join(f"{k}={v:.4f}" for k, v in cand_scores.items())
                print(
                    f"[select] ({time.perf_counter() - t_sel0:.2f}s) {c_str} -> winner={best_name} "
                    f"(args={best_metrics['val_bpb_args']:.4f}, syn={best_metrics['val_bpb_synth']:.4f}, "
                    f"cpy={best_metrics['val_bpb_copy']:.4f}, all={best_metrics['val_bpb_all']:.4f})",
                    flush=True,
                )
        elif has_val:
            best_metrics = eval_val_docs_sharded(
                model, val_encoded, device, rank, world, use_ddp, eval_win=eval_win, tok_obj=tok_obj, collect_temp_grid=False
            )

        opt.clear_avgs()
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 8. Compile-away DualSurface fold (`diff = 0.0`, 0.000s eval cost) + `<tool_args>`-only `1/tau*` temp fold
        with torch.no_grad():
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.embed.weight.data, model.surface_rows)
                model.surface_rows = None
            if model.head_surface_rows is not None and model.head_surface_rows.numel() > 0:
                LEX.fold_surface_rows_(model.lm_head.weight.data, model.head_surface_rows)
                model.head_surface_rows = None
            model.mark_weights_dirty()

        folded_temp = 1.0
        if has_val and int(args.fold_val_temp):
            tcal = eval_val_docs_sharded(
                model, val_encoded, device, rank, world, use_ddp, eval_win=eval_win, tok_obj=tok_obj, collect_temp_grid=True
            )
            best_temp = float(tcal["best_temp"])
            if abs(best_temp - 1.0) > 1e-6:
                with torch.no_grad():
                    model.lm_head.weight.data.copy_(
                        (model.lm_head.weight.data.float() / best_temp).to(model.lm_head.weight.data.dtype)
                    )
                folded_temp = best_temp
                best_metrics["val_bpb_args_cal"] = round(tcal["val_bpb_args"] - tcal["temp_gain"], 6)
                best_metrics["temp_gain"] = round(tcal["temp_gain"], 6)
                if rank == 0:
                    print(
                        f"[temp_cal] folded T*={folded_temp:.3f} into lm_head "
                        f"(gain={tcal['temp_gain']:+.5f}, cal_args={best_metrics['val_bpb_args_cal']:.4f})",
                        flush=True,
                    )

        # 9. Save checkpoint (`model.pt`, `config.json`, `train_summary.json`) on rank 0
        save_err = [None]
        if rank == 0:
            try:
                sd_out = {}
                save_bf16 = device.type == "cuda"
                for k, v in model.state_dict().items():
                    t = v.detach().cpu()
                    if save_bf16 and t.ndim >= 2 and t.is_floating_point():
                        t = t.to(torch.bfloat16)
                    sd_out[k] = t
                torch.save(sd_out, os.path.join(args.out_dir, "model.pt"))

                cfg_out = {
                    "model": mcfg,
                    "eval_temp": 1.0,
                    "folded_temp": float(folded_temp),
                    "selected_candidate": best_name,
                    "seed": int(args.seed),
                }
                with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)

                summary = {
                    "steps": int(step),
                    "total_tokens": int(total_toks),
                    "train_wall_s": round(float(elapsed_s), 2),
                    "total_wall_s": round(float(time.perf_counter() - t_wall0), 2),
                    "final_loss_ema": round(float(loss_ema), 5),
                    "final_args_nll_ema": round(float(args_nll_ema), 5),
                    "last_R_emp": round(float(last_stats.get("R_emp", 0.0)), 3),
                    "last_F_rate": round(float(last_stats.get("F_rate", 0.0)), 4),
                    "last_G_rate": round(float(last_stats.get("G_rate", 0.0)), 4),
                    "selected_candidate": best_name,
                    "folded_temp": float(folded_temp),
                    "param_counts": pc,
                    "val_metrics": best_metrics,
                    "prim_delivered": int(prim_stream.delivered),
                    "extra_delivered": int(extra_stream.delivered) if extra_stream is not None else 0,
                }
                with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                print(f"[done] saved to {args.out_dir} | {json.dumps(summary)}", flush=True)
            except BaseException as exc:
                save_err = [repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(save_err, src=0)
        if save_err[0] is not None:
            raise RuntimeError(f"Checkpoint save failed on rank 0: {save_err[0]}")
    finally:
        prim_stream.close()
        if extra_stream is not None:
            extra_stream.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
