"""Trainer for Non-Lazy EOC H-Net wrapped around frozen data_ref v2 Inkling 2 Mini.

Follows the 2026-12-03 Owner Data + Tokenizer Track Mandate (`DATA_TRACK.md`):
  - Frozen `12L x 1024D` single-pass Inkling 2 Mini trunk (`inkling_trunk.py`, byte-identical
    to `/opt/start/data_ref/model.py` + exact `data_ref` v2 trunk overrides)
  - Exact `data_ref` v2 ZeRO-1 `ShardedInklingMuonH` + linear WSD + SWA + Power-EMA
  - Zero-GIL multiprocess `SharedMemory` primary & `/data/train/extra` streamers
  - Supports BOTH:
      * `--tokenizer_type byte`  (exp19b: Pure-Byte Non-Lazy EOC H-Net, V=264, R=4.5)
      * `--tokenizer_type micro` (exp19c: Micro-Atom EOC H-Net, V=2048/4096, R=2.2)
  - Strictly reads ONLY `--data_dir`.
"""
import argparse
import atexit
import gc
import gzip
import json
import math
import os
import random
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
# Unconditionally overrides judge TMPDIR/TORCHINDUCTOR_CACHE_DIR to prevent GPFS lock races and
# sandbox PermissionError on header_CxxBuild (nanotb/394).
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

import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import inkling_trunk as IT
import model as M
import optim_zero1 as OZ
from extra_stream import (
    ExtraByteWindowStream,
    PrimaryByteWindowStream,
    auto_discover_subsets,
    collect_val_docs,
    find_primary_gz,
    resolve_train_dir,
)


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

    # H-Net outer encoder/router/decoder & tokenizer mode
    ap.add_argument("--tokenizer_type", type=str, default="micro", choices=["byte", "micro"])
    ap.add_argument("--micro_vocab", type=int, default=16384)
    ap.add_argument("--micro_fit_docs", type=int, default=400)
    ap.add_argument("--hnet_mode", type=str, default="eoc", choices=["eoc", "eoc_segpool", "lhnet_cos"])
    ap.add_argument("--d_outer", type=int, default=512)
    ap.add_argument("--outer_inter", type=int, default=1536)
    ap.add_argument("--n_enc", type=int, default=4)
    ap.add_argument("--n_dec", type=int, default=4)
    ap.add_argument("--ema_groups", type=int, default=4)
    ap.add_argument("--target_ratio", type=float, default=2.0)
    ap.add_argument("--ratio_loss_weight", type=float, default=0.03)
    ap.add_argument("--trunk_bucket", type=int, default=4096)
    ap.add_argument("--checkpoint_outer", type=int, default=1)
    ap.add_argument("--train_seq_len", type=int, default=32768)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--eval_seq_len", type=int, default=32768)

    # Exact data_ref v2 optimizer & WSD/SWA/PEMA schedule constants (frozen per DATA_TRACK.md)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--drop_anneal_start", type=float, default=0.82)
    ap.add_argument("--wd_efolds_per_epoch", type=float, default=0.45)
    ap.add_argument("--wd_emb_mult", type=float, default=0.25)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--swa_late_start", type=float, default=0.88)
    ap.add_argument("--ema_every", type=int, default=4)
    ap.add_argument("--ema_start", type=float, default=0.77)
    ap.add_argument("--ema_beta_fast", type=float, default=0.90)
    ap.add_argument("--ema_beta_slow", type=float, default=0.97)
    ap.add_argument("--power_ema_gamma", type=float, default=2.50)

    # Semantic category weights, QMC windowing & continuation prefix ramp (exp19d H3 2/2-seed validated)
    ap.add_argument("--w_sys", type=float, default=0.02)
    ap.add_argument("--w_user", type=float, default=0.10)
    ap.add_argument("--w_reply", type=float, default=0.24)
    ap.add_argument("--w_think", type=float, default=0.12)
    ap.add_argument("--w_tc_shell", type=float, default=0.30)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--use_qmc", type=int, default=1)
    ap.add_argument("--use_elide", type=int, default=1)
    ap.add_argument("--prefix_ramp_len", type=int, default=512)
    ap.add_argument("--prefix_ramp_min", type=float, default=0.25)
    ap.add_argument("--anneal_start", type=float, default=0.60)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--phase2_frac", type=float, default=0.62)
    ap.add_argument("--p1_res0_rel", type=float, default=0.60)
    ap.add_argument("--res0_rel", type=float, default=0.16)

    ap.add_argument("--enable_extra", type=int, default=1)
    ap.add_argument("--extra_start_frac", type=float, default=0.25)
    ap.add_argument("--extra_ramp_frac", type=float, default=0.08)
    ap.add_argument("--extra_p_max", type=float, default=0.30)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.76)

    # Runtime / preflight controls
    ap.add_argument("--target_train_wall", type=float, default=0.0)
    ap.add_argument("--ce_chunk", type=int, default=4096)
    ap.add_argument("--val_docs", type=int, default=16)
    ap.add_argument("--val_mod", type=int, default=33)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--tiny_smoke", type=int, default=0)
    return ap.parse_args()


# ==============================================================================
# Exact Chunked FP32 Weighted Cross-Entropy (ShardedInklingMuonH compatible)
# ==============================================================================
class _ChunkedWeightedCE(torch.autograd.Function):
    """Exact FP32 chunked weighted CE with direct `gW_fp32_pad` accumulation + async RS."""

    @staticmethod
    def forward(
        ctx,
        h: torch.Tensor,            # [N, D] bf16/fp32
        W_act: torch.Tensor,        # [V, D] bf16/fp32 (opt.head_act)
        tgt: torch.Tensor,          # [N] long
        w_tok: torch.Tensor,        # [N] fp32
        w_denom: torch.Tensor,      # [] fp32 global avg weight sum
        chunk: int,
        gW_fp32_pad: torch.Tensor,  # [V_pad, D] fp32
        g_head_sh: torch.Tensor,    # [V_sh, D] fp32
        head_works: list,
        use_ddp: bool,
        is_gloo: bool,
        zero_gW: bool = True,
        do_sync: bool = True,
    ):
        N, D = h.shape
        V = W_act.shape[0]
        W_dt = W_act.to(h.dtype) if W_act.dtype != h.dtype else W_act
        denom = w_denom.clamp(min=1e-6)
        loss_sum = torch.zeros((), dtype=torch.float32, device=h.device)
        with torch.no_grad():
            for i in range(0, N, chunk):
                j = min(N, i + chunk)
                hc = h[i:j]
                tc = tgt[i:j]
                wc = w_tok[i:j]
                logits = F.linear(hc, W_dt).float()
                ce = F.cross_entropy(logits, tc, reduction="none")
                loss_sum.add_((ce * wc).sum())
        loss = loss_sum / denom
        ctx.save_for_backward(h, W_dt, tgt, w_tok, denom)
        ctx.chunk = int(chunk)
        ctx.V = int(V)
        ctx.gW_fp32_pad = gW_fp32_pad
        ctx.g_head_sh = g_head_sh
        ctx.head_works = head_works
        ctx.use_ddp = bool(use_ddp)
        ctx.is_gloo = bool(is_gloo)
        ctx.zero_gW = bool(zero_gW)
        ctx.do_sync = bool(do_sync)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h, W_dt, tgt, w_tok, denom = ctx.saved_tensors
        N, D = h.shape
        V = ctx.V
        chunk = ctx.chunk
        gW_pad = ctx.gW_fp32_pad
        if ctx.zero_gW:
            gW_pad.zero_()
        gW_v = gW_pad[:V]
        dh = torch.empty_like(h)
        scale = grad_out.float() / denom

        with torch.no_grad():
            for i in range(0, N, chunk):
                j = min(N, i + chunk)
                hc = h[i:j]
                tc = tgt[i:j]
                wc = (w_tok[i:j] * scale)
                logits = F.linear(hc, W_dt).float()
                probs = F.softmax(logits, dim=-1)
                probs[torch.arange(j - i, device=h.device), tc] -= 1.0
                probs.mul_(wc.unsqueeze(-1))
                p_dt = probs.to(h.dtype)
                dh[i:j] = torch.matmul(p_dt, W_dt)
                gW_v.addmm_(probs.t(), hc.float())

            if ctx.use_ddp and ctx.do_sync:
                if ctx.is_gloo:
                    dist.all_reduce(gW_pad, op=dist.ReduceOp.AVG)
                else:
                    wk = dist.reduce_scatter_tensor(
                        ctx.g_head_sh, gW_pad, op=dist.ReduceOp.AVG, async_op=True
                    )
                    ctx.head_works.append(wk)

        return dh, None, None, None, None, None, None, None, None, None, None, None, None


# ==============================================================================
# Exact data_ref v2 Linear WSD Schedule
# ==============================================================================
def wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int,
    wsd_decay: float,
    min_lr_frac: float,
    anneal_start: float,
    anneal_min: float,
    mom_cooldown: bool,
):
    if step <= warmup_steps:
        lr = peak_lr * (float(step) / float(max(1, warmup_steps)))
    elif t_frac < wsd_decay:
        lr = peak_lr
    else:
        u = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
        lr = peak_lr * (min_lr_frac + (1.0 - min_lr_frac) * (1.0 - u))

    if t_frac <= anneal_start:
        af = 1.0
    else:
        u_a = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * u_a

    if mom_cooldown and t_frac >= wsd_decay:
        mom_cd = min(1.0, max(0.0, (t_frac - wsd_decay) / max(1e-6, 1.0 - wsd_decay)))
    else:
        mom_cd = 0.0
    return lr, af, mom_cd


# ==============================================================================
# Optional Fast Micro-Atom BPE Tokenizer Fit (strictly from --data_dir, exp19c)
# ==============================================================================
_GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _bytelevel_unicode_to_bytes():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): bytes([b]) for b, c in zip(bs, cs)}


def fit_micro_tokenizer(train_dir: str, out_path: str, vocab_size: int, max_docs: int = 400):
    import base64
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    gz_path = find_primary_gz(train_dir)
    if gz_path is None:
        raise FileNotFoundError(f"No primary sessions/traces gz found in {train_dir}")

    texts = []
    with gzip.open(gz_path, "rb") as f:
        for raw in f:
            try:
                obj = json.loads(raw)
            except Exception:
                continue
            txt = obj.get("text") or ""
            if len(txt) >= 128:
                # Head-Mid-Tail 24 KB slice (8 KB head + 8 KB mid + 8 KB tail) so BPE learns late-trajectory
                # <tool_args> patch/edit vocabulary instead of system-prompt boilerplate (-0.2338 BPB 2/2 CRN)
                n_txt = len(txt)
                if n_txt <= 24576:
                    texts.append(txt)
                else:
                    mid = n_txt // 2 - 4096
                    texts.append(txt[:8192] + "\n" + txt[mid : mid + 8192] + "\n" + txt[-8192:])
            if len(texts) >= max_docs:
                break

    # Round vocab to multiple of 8 for zero shard padding on 8 GPUs
    vocab_size = ((int(vocab_size) + 7) // 8) * 8
    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    specials = ["<|bos|>", "<|eos|>", "<|pad|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=specials,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)

    # Export to fast Rust tiktoken_bpe format (~8x faster encoding + exact O(N) NumPy byte offsets)
    u2b = _bytelevel_unicode_to_bytes()
    raw_j = json.loads(tok.to_str())
    vocab = raw_j["model"]["vocab"]
    special_set = {s["content"] for s in raw_j.get("added_tokens", [])}
    non_spec = sorted([(tid, sym) for sym, tid in vocab.items() if sym not in special_set])
    vocab_b64 = []
    seen_bytes = set()
    for _, sym in non_spec:
        bseq = b"".join(u2b[ch] for ch in sym)
        if bseq in seen_bytes:
            continue
        seen_bytes.add(bseq)
        vocab_b64.append(base64.b64encode(bseq).decode("ascii"))
    # Ensure all 256 single bytes exist in base vocab for 100% lossless UTF-8 coverage
    for b in range(256):
        bs1 = bytes([b])
        if bs1 not in seen_bytes:
            seen_bytes.add(bs1)
            vocab_b64.append(base64.b64encode(bs1).decode("ascii"))
    # Pad/trim so total vocab (base + specials) is an exact multiple of 8
    n_base = len(vocab_b64)
    bos_id = n_base
    eos_id = n_base + 1
    pad_id = n_base + 2
    spec_map = {"<|bos|>": bos_id, "<|eos|>": eos_id, "<|pad|>": pad_id}
    tot_v = n_base + len(spec_map)
    extra_pad = (-tot_v) % 8
    for k in range(extra_pad):
        spec_map[f"<|r{k}|>"] = tot_v + k
    tot_v += extra_pad

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "format": "tiktoken_bpe",
                "pat_str": _GPT2_PAT,
                "vocab_b64": vocab_b64,
                "special_tokens": spec_map,
            },
            f,
        )
    return tot_v, bos_id, eos_id, pad_id


# ==============================================================================
# Internal Repo-Disjoint Validation & Exact Scalar Temperature Calibration
# ==============================================================================
@torch.no_grad()
def eval_val_docs_bpb(
    model: M.HNetInkling2Mini, val_encoded: list, device: torch.device, eval_win: int = 32768, tok_obj=None
):
    """Evaluate exact UTF-8 byte BPB + raw token log-prob sums on internal held-out /data/train docs."""
    model.eval()
    W = model.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32).contiguous()
    tot_nll = 0.0
    tot_bytes = 0
    args_nll = 0.0
    args_bytes = 0
    # Store sample logits/targets for temperature grid search (up to 32K positions)
    cal_logits = []
    cal_tgts = []
    cal_kept = 0
    cal_cap = 32768

    bos_id = int(model.c["bos_id"])
    eos_id = int(model.c["eos_id"])
    id_lens = getattr(tok_obj, "id_lens", None)

    for ids_np, cats_np, n_utf8_bytes, n_args_bytes in val_encoded:
        dn = len(ids_np)
        if dn < 8:
            continue
        # Select window 0 AND (if doc > eval_win) the densest <tool_args> tail window, matching bpb.py BOS prepend
        win_slices = [(0, min(dn, eval_win), False)]
        if dn > eval_win:
            pos6 = np.flatnonzero(cats_np[eval_win // 2 :] == 6)
            if len(pos6) > 0:
                mid6 = int(pos6[len(pos6) // 2]) + (eval_win // 2)
                st1 = max(1, min(dn - eval_win, mid6 - eval_win // 2))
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
            doc_nll = 0.0
            doc_a_nll = 0.0
            # On continuation window (prep_bos=True), only score the second half (exact bpb.py stride S=L//2)
            score_from = (N // 2) if prep_bos else 0
            for i in range(score_from, N, 4096):
                j = min(N, i + 4096)
                lg = F.linear(h[i:j], W).float()
                tc = tgt[i:j]
                cc = ct[i:j]
                ce = F.cross_entropy(lg, tc, reduction="none")
                valid = (cc > 0)
                doc_nll += float(ce[valid].sum().item())
                am = (cc == 6)
                if am.any():
                    doc_a_nll += float(ce[am].sum().item())
                    if cal_kept < cal_cap:
                        take = min(cal_cap - cal_kept, int(am.sum().item()))
                        cal_logits.append(lg[am][:take].cpu())
                        cal_tgts.append(tc[am][:take].cpu())
                        cal_kept += take
                elif cal_kept < cal_cap and valid.any():
                    take = min(cal_cap - cal_kept, min(512, int(valid.sum().item())))
                    cal_logits.append(lg[valid][:take].cpu())
                    cal_tgts.append(tc[valid][:take].cpu())
                    cal_kept += take

            tgt_sc = tgt_np[score_from:]
            ct_sc = ct_np[score_from:]
            val_m = (ct_sc > 0)
            arg_m = (ct_sc == 6)
            if id_lens is not None:
                bl_sc = id_lens[tgt_sc]
                tot_bytes += int(bl_sc[val_m].sum())
                args_bytes += int(bl_sc[arg_m].sum())
            else:
                tot_bytes += int(((tgt_sc < 256) & val_m).sum())
                args_bytes += int(((tgt_sc < 256) & arg_m).sum())
            tot_nll += doc_nll
            args_nll += doc_a_nll

    bpb_all = (tot_nll / math.log(2.0)) / float(max(1, tot_bytes))
    bpb_args = (args_nll / math.log(2.0)) / float(max(1, args_bytes)) if args_bytes > 0 else bpb_all
    cal_data = (torch.cat(cal_logits, dim=0), torch.cat(cal_tgts, dim=0)) if cal_logits else None
    model.train()
    return bpb_all, bpb_args, cal_data


@torch.no_grad()
def fit_scalar_temp(cal_data) -> float:
    if cal_data is None:
        return 1.0
    lg, tg = cal_data
    if lg.numel() == 0:
        return 1.0
    best_t = 1.0
    best_loss = float(F.cross_entropy(lg, tg).item())
    for t in (0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.10, 1.15, 1.20, 1.25, 1.30):
        v = float(F.cross_entropy(lg / t, tg).item())
        if v < best_loss:
            best_loss = v
            best_t = t
    # Local refinement around best_t
    for dt in (-0.02, -0.01, 0.01, 0.02):
        t = round(best_t + dt, 3)
        if 0.80 <= t <= 1.35:
            v = float(F.cross_entropy(lg / t, tg).item())
            if v < best_loss:
                best_loss = v
                best_t = t
    return float(best_t)


def main():
    args = parse_args()
    t_wall0 = time.perf_counter()
    args.budget = _resolve_budget_seconds(float(args.budget))
    train_dir = resolve_train_dir(args.data_dir)

    # Distributed init (works seamlessly for 8-GPU NCCL, 2-rank static Gloo DDP, or 1-proc CPU/GPU)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank % torch.cuda.device_count())
        device = torch.device("cuda", local_rank % torch.cuda.device_count())
        backend = "nccl"
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if use_ddp and not dist.is_initialized():
        dist.init_process_group(backend=backend, rank=rank, world_size=world)
    is_gloo = use_ddp and dist.get_backend() == "gloo"

    random.seed(args.seed + rank * 997)
    np.random.seed((args.seed + rank * 997) & 0xFFFFFFFF)
    torch.manual_seed(args.seed + rank)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
    if use_ddp:
        dist.barrier()

    # 1. Setup tokenizer (byte V=264 OR micro-atom HF BPE V=2048/4096)
    tok_json_path = None
    if args.tokenizer_type == "byte":
        vocab_size = M.BYTE_VOCAB
        bos_id = M.BOS_ID
        eos_id = M.EOS_ID
        pad_id = M.PAD_ID
        tok_obj = None
    else:
        tok_json_path = os.path.join(args.out_dir, "tokenizer.json")
        meta_tok = [0, 0, 1, 2]
        if rank == 0:
            t_ft0 = time.perf_counter()
            v_sz, b_id, e_id, p_id = fit_micro_tokenizer(
                train_dir, tok_json_path, args.micro_vocab, max_docs=args.micro_fit_docs
            )
            meta_tok = [v_sz, b_id, e_id, p_id]
            print(
                f"[tok] fitted micro BPE V={v_sz} (bos={b_id}, eos={e_id}, pad={p_id}) "
                f"in {time.perf_counter() - t_ft0:.2f}s",
                flush=True,
            )
        if use_ddp:
            dist.broadcast_object_list(meta_tok, src=0)
        vocab_size, bos_id, eos_id, pad_id = [int(x) for x in meta_tok]
        tok_obj = M.load_micro_tokenizer(tok_json_path)

    # 2. Build model config (EXACT frozen data_ref v2 12L x 1024D trunk + H-Net outer)
    trunk_cfg = dict(M.DATA_REF_V2_TRUNK_CONFIG)
    if int(args.tiny_smoke):
        trunk_cfg.update(
            layers=2, hidden=128, inter=256, heads=4, kv_heads=2, head_dim=32,
            sliding_window_size=64, rel_extent=64, full_attn_every=2, full_attn_offset=1,
            loop_start=1, loop_end=2, loop_num_passes=1, n_layers_per_attn_res_block=1,
            checkpoint_loop=False,
        )
        d_outer = 64
        outer_inter = 128
        n_enc = 1
        n_dec = 1
        trunk_bucket = 1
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

    # Patch frozen Inkling 2 Mini trunk custom CUDA/Triton sconv ops & Inductor compile hooks (exact data_ref v2)
    inkling_sconv.patch(IT)
    inkling_static_sconv.patch(IT)
    if trunk_cfg.get("checkpoint_loop", False):
        inkling_ckpt.patch(IT)
    if args.compile and device.type == "cuda" and not int(args.tiny_smoke):
        IT.compile_blocks()
        OZ.compile_optim_helpers()

    model = M.HNetInkling2Mini(mcfg).to(device)
    model.init_weights(args.seed)
    pc = model.param_counts()

    # 3. Exact data_ref v2 LR, WD, and ShardedInklingMuonH setup (lr_mult=0.90 per DATA_TRACK.md)
    trunk_hidden = float(trunk_cfg["hidden"])
    base_scale = ((512.0 / trunk_hidden) ** 0.5) * float(args.lr_mult)
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale

    # Dimensionless epoch-scaled decoupled WD matching data_ref v2
    train_T = int(args.train_seq_len)
    grad_accum = max(1, int(args.grad_accum))
    # Estimate ~1.0B kept primary tokens (micro) or ~3.6B bytes for exact data_ref v2 epoch WD scaling (0.45 e-folds/ep)
    est_ep_toks = max(float(world * train_T * grad_accum * 100), 3.6e9 if args.tokenizer_type == "byte" else 1.0e9)
    steps_per_ep_est = max(1.0, est_ep_toks / float(max(1, world * train_T * grad_accum)))
    wd_efolds = float(args.wd_efolds_per_epoch)
    m_muon_wd = wd_efolds / max(1e-9, peak_lr * steps_per_ep_est) if wd_efolds > 0.0 else 0.0
    m_head_wd = m_muon_wd
    m_emb_wd = float(args.wd_emb_mult) * (wd_efolds / max(1e-9, peak_adam_lr * steps_per_ep_est)) if wd_efolds > 0.0 else 0.0

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        emb_wd=m_emb_wd,
        muon_wd=m_muon_wd,
        head_wd=m_head_wd,
        head_row_eq=float(args.head_row_eq),
    )
    if args.compile and device.type == "cuda" and not int(args.tiny_smoke):
        opt.warmup_compiled_helpers()

    # 4. Collect internal repo-disjoint validation docs on rank 0 (~2s) & async extra/ discovery
    val_encoded = []
    val_repos = set()
    if rank == 0:
        from byte_tagger import tag_utf8_bytes
        from extra_stream import _encode_doc_with_cats

        t_v0 = time.perf_counter()
        raw_val_docs, val_repos = collect_val_docs(
            train_dir, max_docs=int(args.val_docs), max_scan=2500, val_mod=int(args.val_mod)
        )
        for txt in raw_val_docs:
            enc = _encode_doc_with_cats(txt, tok_obj, tag_utf8_bytes, bos_id, eos_id)
            if enc is not None:
                raw_b = txt.encode("utf-8", errors="ignore")
                n_args_b = int((tag_utf8_bytes(raw_b) == 6).sum())
                val_encoded.append((enc[0], enc[1], len(raw_b), n_args_b))
        print(
            f"[val] collected {len(val_encoded)} repo-disjoint internal val docs "
            f"({len(val_repos)} repos) in {time.perf_counter() - t_v0:.2f}s",
            flush=True,
        )
    has_val_box = [1 if val_encoded else 0]
    if use_ddp:
        dist.broadcast_object_list(has_val_box, src=0)
    has_val = bool(has_val_box[0])

    # Async background subset discovery on rank 0 so extra/ costs 0.0s GPU wall-clock!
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

    # 5. Start Zero-GIL PrimaryByteWindowStream on every rank
    prim_stream = PrimaryByteWindowStream(
        train_dir,
        bos_id=bos_id,
        eos_id=eos_id,
        rank=rank,
        world=world,
        seed=args.seed,
        target_T=train_T + 1,  # +1 so inp=[:T], tgt=[1:T+1]
        max_queue=16 if device.type == "cuda" else 4,
        val_mod=int(args.val_mod),
        res0_keep_p=float(args.p1_res0_rel),
        tok_json_path=tok_json_path,
        use_qmc=bool(args.use_qmc),
        use_elide=bool(args.use_elide),
    )
    extra_stream = None
    extra_launched = False
    extra_stopped = False

    # Semantic category base weights & anneal masks (exact data_ref v2 mapping)
    # 0:BOS/pad, 1:sys, 2:user/tool, 3:reply, 4:think, 5:tc_shell, 6:tool_args
    w_ctx_lut = torch.tensor(
        [0.0, args.w_sys, args.w_user, args.w_reply, args.w_think, args.w_tc_shell, 0.0, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    w_args_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_args, args.w_args, 0.0],
        dtype=torch.float32, device=device,
    )
    gW_fp32_pad = torch.zeros((opt.head_vocab_pad, d_outer), dtype=torch.float32, device=device)

    # Compute exact wall-clock training budget (deducting startup wall so total fits cleanly inside --budget)
    startup_so_far = max(0.0, time.perf_counter() - t_wall0)
    if float(args.target_train_wall) > 0.0:
        train_budget_s = max(15.0, float(args.target_train_wall) - startup_so_far)
    else:
        b_tot = float(args.budget)
        if b_tot < 240.0:
            reserve_s = max(8.0, 0.12 * b_tot)
        elif b_tot <= 1200.0:
            reserve_s = 115.0
        else:
            reserve_s = 125.0
        train_budget_s = max(15.0, b_tot - reserve_s - startup_so_far)

    if rank == 0:
        print(
            f"[init] HNetInkling2Mini mode={args.hnet_mode} tok={args.tokenizer_type}(V={vocab_size}) "
            f"R={args.target_ratio} T={train_T} ga={grad_accum} world={world} "
            f"global_toks/step={world*train_T*grad_accum:,} dev={device} "
            f"params={pc['total_params']/1e6:.2f}M (trunk={pc['trunk_params']/1e6:.2f}M, "
            f"outer={pc['outer_params']/1e6:.2f}M, emb+head={(pc['embed_params']+pc['lm_head_params'])/1e6:.2f}M) "
            f"peak_lr={peak_lr:.5f} adam_lr={peak_adam_lr:.5f} wd_muon={m_muon_wd:.4f} "
            f"train_budget={train_budget_s:.1f}s (total_budget={args.budget:.1f}s)",
            flush=True,
        )

    ramp_len = min(train_T, max(0, int(args.prefix_ramp_len)))
    prefix_ramp_vec = (
        torch.linspace(float(args.prefix_ramp_min), 1.0, ramp_len, dtype=torch.float32, device=device)
        if ramp_len > 0
        else None
    )

    def _next_batch(p_extra: float, rng_mix: random.Random):
        arr_pair = None
        if extra_stream is not None and p_extra > 0.0 and rng_mix.random() < p_extra:
            arr_pair = extra_stream.try_get_window(timeout=0.05)
        if arr_pair is None:
            arr_pair = prim_stream.get_window(timeout=60.0)
        ids_np, cats_np = arr_pair
        is_cont = bool(cats_np[0] == 9 or ids_np[0] != bos_id)
        if cats_np[0] == 9:
            cats_np = cats_np.copy()
            cats_np[0] = 0
        ids_t = torch.from_numpy(ids_np.astype(np.int64)).to(device, non_blocking=True)
        cats_t = torch.from_numpy(cats_np.astype(np.int64)).to(device, non_blocking=True)
        inp = ids_t[:-1]
        tgt = ids_t[1:]
        cat_t = cats_t[1:]
        cu, _ = M.doc_boundaries_from_ids(inp.unsqueeze(0), bos_id, eos_id)
        # Do not score across doc boundaries (i.e. when target is BOS)
        valid = (tgt != bos_id) & (cat_t > 0)
        return inp, cu, tgt, cat_t, valid, is_cont

    # Rank-synchronized extra/primary coin (sr-03 #6d09f76): eliminates 94.2% -> 30% KVLO/M DDP stragglers
    rng_mix = random.Random(args.seed + 7)
    head_works = []

    try:
        # Synchronized start clock & nanotb.clock init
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
        p2_switched = False
        p_extra_cur = 0.0
        elapsed_s = 0.0
        avg_dt = 0.25
        last_sync_step = 0
        last_sync_s = 0.0
        last_stats = {"R_emp": float(args.target_ratio), "F_rate": 0.0, "G_rate": 0.0, "ratio_loss": 0.0}
        loss_ema = 0.0
        ce_chunk = min(int(args.ce_chunk), train_T)

        while True:
            step += 1
            total_toks += world * train_T * grad_accum

            if int(args.max_steps) > 0:
                t_frac = (step - 0.5) / float(max(1, int(args.max_steps)))
            else:
                est_s = last_sync_s + (step - 1 - last_sync_step) * avg_dt
                t_frac = min(1.0, est_s / max(1.0, train_budget_s))

            lr_cur, af_cur, mom_cd_cur = wsd_schedule(
                step=step,
                t_frac=t_frac,
                peak_lr=peak_lr,
                warmup_steps=int(args.warmup_steps),
                wsd_decay=float(args.wsd_decay),
                min_lr_frac=float(args.min_lr_frac),
                anneal_start=float(args.anneal_start),
                anneal_min=float(args.anneal_min),
                mom_cooldown=bool(args.mom_cooldown),
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            # Dropout annealing (exact data_ref v2 head_drop=0.03 -> 0.0 after 0.82)
            if t_frac <= float(args.drop_anneal_start):
                head_drop_cur = float(args.head_drop)
            else:
                u_d = min(1.0, max(0.0, (t_frac - args.drop_anneal_start) / max(1e-6, 1.0 - args.drop_anneal_start)))
                head_drop_cur = float(args.head_drop) * (1.0 - u_d)

            w_lut = af_cur * w_ctx_lut + w_args_lut
            mbs = []
            w_sum_tot = torch.zeros((), dtype=torch.float32, device=device)
            for _ in range(grad_accum):
                inp, cu, tgt, cat_t, valid, is_cont = _next_batch(p_extra_cur, rng_mix)
                w_tok = w_lut.index_select(0, cat_t) * valid.float()
                if is_cont and prefix_ramp_vec is not None:
                    w_tok[:ramp_len] = w_tok[:ramp_len] * prefix_ramp_vec
                w_sum_tot.add_(w_tok.sum())
                mbs.append((inp, cu, tgt, w_tok))
            if use_ddp:
                dist.all_reduce(w_sum_tot, op=dist.ReduceOp.AVG)

            if _ntb_clock is not None:
                _ntb_clock.start()

            opt.zero_grads()
            head_works.clear()

            lv = 0.0
            r_sum = 0.0
            m_sum = 0
            rl_sum = 0.0
            f_sum = 0.0
            g_sum = 0.0
            inv_ga = 1.0 / float(grad_accum)
            for ga, (inp, cu, tgt, w_tok) in enumerate(mbs):
                h, ratio_loss, h_stats = model.forward_hidden(inp, cu, return_aux=True)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                loss_ce = _ChunkedWeightedCE.apply(
                    h, opt.head_act, tgt, w_tok, w_sum_tot, ce_chunk,
                    gW_fp32_pad, opt.g_head_sh, head_works, use_ddp, is_gloo,
                    (ga == 0), (ga == grad_accum - 1),
                )
                total_loss = loss_ce + (float(args.ratio_loss_weight) * inv_ga) * ratio_loss
                total_loss.backward()

                lv += float(loss_ce.detach().item())
                r_sum += float(h_stats["R_emp"])
                m_sum += int(h_stats["M"])
                rl_sum += float(h_stats["ratio_loss"])
                f_sum += float(h_stats["F_rate"])
                g_sum += float(h_stats["G_rate"])

            h_stats = {
                "M": int(round(m_sum * inv_ga)),
                "R_emp": r_sum * inv_ga,
                "F_rate": f_sum * inv_ga,
                "G_rate": g_sum * inv_ga,
                "ratio_loss": rl_sum * inv_ga,
            }
            last_stats = h_stats

            opt.step(
                lr_cur, adam_lr_cur, gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=1.0, fball_radius_scale=1.0,
            )
            clock_go = bool(_ntb_clock.stop()) if _ntb_clock is not None else True

            loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)

            # Periodic wall-clock sync, phase-2 transition, extra/ lifecycle, SWA & Power-EMA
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

                # Phase-2 quality curriculum transition (res0_keep_p: 0.60 -> 0.16)
                if (not p2_switched) and t_sync >= float(args.phase2_frac):
                    prim_stream.set_res0_keep_p(float(args.res0_rel))
                    p2_switched = True
                    if rank == 0:
                        print(f"[curriculum] step={step} t={t_sync:.3f} -> phase2 res0_p={args.res0_rel}", flush=True)

                # Launch Off-GIL ExtraByteWindowStream once async discovery finishes & t_sync >= 0.12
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
                        extra_stream = ExtraByteWindowStream(
                            train_dir,
                            bos_id=bos_id,
                            eos_id=eos_id,
                            rank=rank,
                            world=world,
                            seed=args.seed,
                            discovered_info=disc_info,
                            val_mod=int(args.val_mod),
                            max_queue=16 if device.type == "cuda" else 4,
                            target_T=train_T + 1,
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

                # Update extra/ mixing probability (exact data_ref v2 WSD cosine anneal -> 0 at 0.76)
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

                # Shard-local zero-comm SWA + Power-EMA updates
                if int(args.swa_every) > 0 and (step % int(args.swa_every) == 0) and t_sync >= float(args.swa_start):
                    opt.update_swa(include_late=(t_sync >= float(args.swa_late_start)))
                if int(args.ema_every) > 0 and (step % int(args.ema_every) == 0) and t_sync >= float(args.ema_start):
                    opt.update_ema(
                        beta_fast=float(args.ema_beta_fast),
                        beta_slow=float(args.ema_beta_slow),
                        pema_gamma=float(args.power_ema_gamma),
                    )

                # Logging
                if rank == 0 and (step <= 3 or (not clock_go) or step % int(args.log_every) == 0):
                    tok_s = total_toks / max(1e-3, elapsed_s)
                    print(
                        f"[step {step:5d}] t={t_sync:.3f} ({elapsed_s:6.1f}s) "
                        f"ce={lv:.4f} (ema={loss_ema:.4f}) R_emp={h_stats['R_emp']:.2f} "
                        f"M={h_stats['M']} rloss={h_stats['ratio_loss']:.4f} "
                        f"lr={lr_cur:.5f} p_ex={p_extra_cur:.2f} {tok_s/1e6:.2f}M_tok/s",
                        flush=True,
                    )

                # Stopping condition
                if not clock_go:
                    break
                if int(args.max_steps) > 0 and step >= int(args.max_steps):
                    break
                if int(args.max_steps) == 0 and (elapsed_s + avg_dt * 1.15) >= train_budget_s:
                    break

        # 6. Post-training SWA / Power-EMA candidate evaluation + scalar temperature calibration
        # Restore eager trunk block hooks before variable-length val-doc scoring to avoid post-loop recompiles
        IT._SLIDE_PRE = IT._sliding_attn_pre
        IT._FULL_PRE = IT._full_attn_pre
        IT._ATTN_POST = IT._attn_out_and_sconv
        IT._MLP_POST = IT._mlp_and_sconv
        IT._MLP_POST_NORMED = IT._mlp_normed_and_sconv
        IT._MSG_GATE = IT._msg_gate_fn

        opt.sync_fp32_to_model()
        opt._final_adam_backup = [p.detach().clone() for p in opt.adam_params]
        candidates = ["final"]
        if opt.swa_n >= 1:
            candidates.extend(["swa", "swa_sph"])
        if opt.swa_late_n >= 1:
            candidates.append("swa_late")
        if opt.ema_n >= 1:
            candidates.append("ema_slow")
        if opt.swa_n >= 1 and opt.ema_n >= 1:
            candidates.append("blend_swa_ema")

        best_name = "final"
        best_score = float("inf")
        best_temp = 1.0
        best_metrics = {}
        eval_win = min(32768, int(args.eval_seq_len))

        if has_val and not int(args.tiny_smoke):
            for cand in candidates:
                if cand == "final":
                    ok = True
                else:
                    ok = opt.sync_avg_to_model(cand)
                if not ok:
                    continue
                if rank == 0:
                    b_all, b_args, cal = eval_val_docs_bpb(
                        model, val_encoded, device, eval_win=eval_win, tok_obj=tok_obj
                    )
                    temp_c = fit_scalar_temp(cal)
                    score_c = 0.25 * b_all + 0.75 * b_args
                    print(
                        f"[select] cand={cand:14s} val_bpb_all={b_all:.4f} val_bpb_args={b_args:.4f} "
                        f"temp={temp_c:.3f}",
                        flush=True,
                    )
                    if score_c < best_score:
                        best_score = score_c
                        best_name = cand
                        best_temp = temp_c
                        best_metrics = {"val_bpb_all": b_all, "val_bpb_args": b_args}
                if use_ddp:
                    dist.barrier()

            # Load winning candidate collectively across ALL DDP ranks
            pick = [best_name, best_temp]
            if use_ddp:
                dist.broadcast_object_list(pick, src=0)
            best_name, best_temp = pick[0], float(pick[1])
            if best_name == "final":
                opt.restore_final_to_model()
            else:
                opt.sync_avg_to_model(best_name)
        elif rank == 0 and val_encoded:
            b_all, b_args, cal = eval_val_docs_bpb(
                model, val_encoded, device, eval_win=eval_win, tok_obj=tok_obj
            )
            best_temp = fit_scalar_temp(cal)
            best_metrics = {"val_bpb_all": b_all, "val_bpb_args": b_args}

        # 7. Save checkpoint (`model.pt`, `config.json`, `train_summary.json`) on rank 0
        if rank == 0:
            sd_out = {}
            save_bf16 = (device.type == "cuda")
            for k, v in model.state_dict().items():
                t = v.detach().cpu()
                if save_bf16 and t.ndim >= 2 and t.is_floating_point():
                    t = t.to(torch.bfloat16)
                sd_out[k] = t
            torch.save(sd_out, os.path.join(args.out_dir, "model.pt"))

            cfg_out = {
                "model": mcfg,
                "eval_temp": float(best_temp),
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
                "last_R_emp": round(float(last_stats.get("R_emp", 0.0)), 3),
                "last_F_rate": round(float(last_stats.get("F_rate", 0.0)), 4),
                "last_G_rate": round(float(last_stats.get("G_rate", 0.0)), 4),
                "selected_candidate": best_name,
                "eval_temp": float(best_temp),
                "param_counts": pc,
                "val_metrics": best_metrics,
                "prim_delivered": int(prim_stream.delivered),
                "extra_delivered": int(extra_stream.delivered) if extra_stream is not None else 0,
            }
            with open(os.path.join(args.out_dir, "train_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"[done] saved to {args.out_dir} | {json.dumps(summary)}", flush=True)

        if use_ddp:
            dist.barrier()
    finally:
        prim_stream.close()
        if extra_stream is not None:
            extra_stream.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
