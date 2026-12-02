"""Group C Scaled Inkling-2-D1024 Trainer (Clean Pure-Trunk — Zero Pointer / Copy-Mixer / TTT).

Merges Group A + Group B + Group D:
  - Architecture: Inkling-2-D1024 (221M total / 154M phys / 308M logical non-emb, 208 Muon mats, 0% ZeRO-1 pad)
    + IsoHomoCopyTikTok 32K + compile-away SurfaceEmbedding (zero extra params, folded at save)
    + training-only detached-head TF-MTP-2 (stripped at save).
  - Data & Generalization (Group B): Two-phase Broad-Data WSD GoldenEpochResampler + per-epoch window-offset
    jitter + cooldown-annealed dropout (`drop_emb/mlp/head -> 0` over final 15%) + `wd_emb=0.05`
    + unseen-repo `val_res1` vs matched `train_res1` memorization-gap probe + Dual-Window Linear/Sphere SWA.
  - Systems (Group D): 396-CTA Hopper SM90 FusedDenseBF16CE + cuBLAS SGEMM `d_rel_proj_w` + fixed-K compiled
    Block AttnRes + sr-55 ordered-`add_` Message AttnRes + owner-sharded ZeRO-1 ShardedInklingMuonH + constant
    `N_per_gpu = 32,768` curriculum (`2x16K -> 1x32K`, zero torch.compile recompiles) + Step-0 peak-VRAM
    `checkpoint_loop` auto-check.
"""
import argparse
import collections
import copy
import datetime
import gc
import json
import math
import os
import shutil
import sys
import time
import traceback

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from cuda_kernels import DenseBF16CEWorkspace, FusedDenseBF16CE, verify_dense_bf16_ce
from lexical import compute_pmi_svd_factors, install_pmi_init, sample_directed_pairs_from_corpus
from optim_inkling import ShardedInklingMuonH
from tokenizer_util import (
    AsyncMetadataScanner,
    CopyTikTok,
    GoldenEpochResampler,
    ISO_HOMO_COPY_BPE_PAT,
    ORPHAN_DIST_THRESH,
    SourceDecoder,
    ToolArgsTokenTagger,
    build_eval_aligned_bins,
    compute_prompt_hashes_and_shards,
    compute_selection_plan,
    find_source_tokenizer,
    fit_copy_tokenizer,
    load_source_tokens,
    pick_matched_train_probe_docs,
    pick_unseen_holdout_docs,
    pretag_corpus_parallel,
    retokenize_corpus_parallel,
)

# 9-category loss weight table matching ToolArgsTokenTagger categories:
#   0: pad/header, 1: system, 2: user/tool_out, 3: <think>, 4: asst_text,
#   5: <tool_call> wrapper, 6: tool_args (novel), 7: tool_args (2-gram copy), 8: earlier copied src span
W_CAT_DEFAULT = (0.05, 0.04, 0.10, 0.45, 0.65, 1.15, 2.80, 2.50, 0.25)


def _atomic_torch_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_save(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _build_batch_tensors(
    bins: list,
    bin_cursor: int,
    bs: int,
    T: int,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    eos_id: int,
    w_cat_lut: np.ndarray,
    compute_mtp2: bool,
    orphan_scale: float = 0.25,
):
    """Materializes `[bs, T]` packed batch with exact 4-bit causal-orphan damping (0.00% FP) & Copy-Safe args mask."""
    ids = np.full((bs, T), eos_id, dtype=np.int64)
    cat_arr = np.zeros((bs, T), dtype=np.uint8)
    valid_pos = np.zeros((bs, T), dtype=bool)
    score_from = np.zeros((bs, T), dtype=bool)
    seg_rel_pos = np.full((bs, T), 1_000_000, dtype=np.int32)

    n_bins = len(bins)
    for b in range(bs):
        segs = bins[(bin_cursor + b) % n_bins]
        pos = 0
        for (s_idx, a_lo, a_hi, sf) in segs:
            n = min(a_hi - a_lo, T - pos)
            if n <= 0:
                continue
            ids[b, pos:pos + n] = toks[a_lo:a_lo + n]
            cat_arr[b, pos:pos + n] = cats[a_lo:a_lo + n]
            valid_pos[b, pos:pos + n] = True
            if a_lo > int(offs[s_idx, 0]):
                seg_rel_pos[b, pos:pos + n] = np.arange(n, dtype=np.int32)
            sf_clamped = min(max(0, int(sf)), n)
            if sf_clamped < n:
                score_from[b, pos + sf_clamped:pos + n] = True
            pos += n

    # Main next-token targets (t -> t+1)
    tgt1 = np.full((bs, T), eos_id, dtype=np.int64)
    tgt1[:, :-1] = ids[:, 1:]
    raw1 = np.zeros((bs, T), dtype=np.uint8)
    raw1[:, :-1] = cat_arr[:, 1:]
    cat1 = raw1 & 0x0F
    hi1 = raw1 >> 4
    j1 = np.full((bs, T), 1_000_000, dtype=np.int32)
    j1[:, :-1] = seg_rel_pos[:, 1:]

    m1 = np.zeros((bs, T), dtype=bool)
    m1[:, :-1] = valid_pos[:, :-1] & valid_pos[:, 1:] & (ids[:, :-1] != eos_id) & score_from[:, 1:]
    w1 = np.where(m1, w_cat_lut[cat1], 0.0).astype(np.float32)

    is_copy1 = m1 & (cat1 == 7)
    is_orphan1 = is_copy1 & (hi1 > 0) & (ORPHAN_DIST_THRESH[hi1] >= j1)
    if orphan_scale < 1.0 and is_orphan1.any():
        w1 = np.where(is_orphan1, w1 * float(orphan_scale), w1)
    a1 = np.where(m1 & (cat1 == 6), 1.0, np.where(is_copy1, -1.0, 0.0)).astype(np.float32)
    in_cat = (cat_arr & 0x0F).astype(np.uint8)
    n_orphan1 = int(is_orphan1.sum())
    n_copy1 = int(is_copy1.sum())

    if not compute_mtp2:
        return ids, in_cat, tgt1, w1, a1, None, None, None, n_orphan1, n_copy1

    # Detached-head TF-MTP-2 targets (t -> t+2)
    tgt2 = np.full((bs, T), eos_id, dtype=np.int64)
    tgt2[:, :-2] = ids[:, 2:]
    raw2 = np.zeros((bs, T), dtype=np.uint8)
    raw2[:, :-2] = cat_arr[:, 2:]
    cat2 = raw2 & 0x0F
    hi2 = raw2 >> 4
    j2 = np.full((bs, T), 1_000_000, dtype=np.int32)
    j2[:, :-2] = seg_rel_pos[:, 2:]

    m2 = np.zeros((bs, T), dtype=bool)
    m2[:, :-2] = (
        valid_pos[:, :-2]
        & valid_pos[:, 1:-1]
        & valid_pos[:, 2:]
        & (ids[:, :-2] != eos_id)
        & (ids[:, 1:-1] != eos_id)
        & score_from[:, 2:]
    )
    w2 = np.where(m2, w_cat_lut[cat2], 0.0).astype(np.float32)
    is_copy2 = m2 & (cat2 == 7)
    is_orphan2 = is_copy2 & (hi2 > 0) & (ORPHAN_DIST_THRESH[hi2] >= j2)
    if orphan_scale < 1.0 and is_orphan2.any():
        w2 = np.where(is_orphan2, w2 * float(orphan_scale), w2)
    a2 = np.where(m2 & (cat2 == 6), 1.0, np.where(is_copy2, -1.0, 0.0)).astype(np.float32)
    return ids, in_cat, tgt1, w1, a1, tgt2, w2, a2, n_orphan1, n_copy1


@torch.no_grad()
def evaluate_doc_set(
    model: M.Inkling2Mini,
    head_w: torch.Tensor,
    doc_indices: list[int],
    offs: np.ndarray,
    toks: np.ndarray,
    cats: np.ndarray,
    pb_lens: np.ndarray,
    eos_id: int,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    ce_chunk: int = 1024,
    max_windows_per_doc: int = 0,
):
    """Exact byte-weighted `args_bpb` and `all_bpb` on a set of documents (distributed across DDP ranks)."""
    was_training = model.training
    model.eval()
    args_nll = 0.0
    args_bytes = 0.0
    all_nll = 0.0
    all_bytes = 0.0
    args_toks = 0

    my_docs = doc_indices[rank::world]
    W_eval = head_w.to(device=device, dtype=torch.float32)
    pb_lens_t = torch.as_tensor(pb_lens, dtype=torch.float32, device=device)

    with M.eager_blocks():
        for s_idx in my_docs:
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 2:
                continue
            # Match 32K sliding evaluation stride (T/2 overlap, score only tail of overlapping windows)
            stride = max(1, seq_len // 2)
            lo = 0
            prev_end = 0
            n_win_done = 0
            while True:
                hi = min(L, lo + seq_len)
                seg_len = hi - lo
                if seg_len <= 1:
                    break
                ids_np = np.array(toks[slo + lo:slo + hi], dtype=np.int64, copy=True)
                cat_np = np.array(cats[slo + lo:slo + hi], dtype=np.uint8, copy=True) & 0x0F
                ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
                cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(ids_t, cu, mx)

                sf = max(1, prev_end - lo)
                pred_h = h[sf - 1:seg_len - 1]
                tgt = ids_t[sf:seg_len]
                cat_tgt = torch.from_numpy(cat_np[sf:seg_len]).to(device=device)
                is_valid = ids_t[sf - 1:seg_len - 1] != eos_id
                is_args = is_valid & ((cat_tgt == 6) | (cat_tgt == 7))

                n_pred = pred_h.shape[0]
                for i in range(0, n_pred, ce_chunk):
                    j = min(n_pred, i + ce_chunk)
                    logits = F.linear(pred_h[i:j].float(), W_eval)
                    nll = F.cross_entropy(logits, tgt[i:j], reduction="none")
                    b_len = pb_lens_t[tgt[i:j]]
                    vm = is_valid[i:j]
                    am = is_args[i:j]
                    if vm.any():
                        all_nll += float(nll[vm].sum().item())
                        all_bytes += float(b_len[vm].sum().item())
                    if am.any():
                        args_nll += float(nll[am].sum().item())
                        args_bytes += float(b_len[am].sum().item())
                        args_toks += int(am.sum().item())

                n_win_done += 1
                if hi >= L or (max_windows_per_doc > 0 and n_win_done >= max_windows_per_doc):
                    break
                prev_end = hi
                lo += stride

    stats = torch.tensor([args_nll, args_bytes, all_nll, all_bytes, float(args_toks)], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()

    a_nll, a_bytes, tot_nll, tot_bytes, a_toks = [float(x) for x in stats.tolist()]
    ln2 = math.log(2.0)
    args_bpb = (a_nll / (ln2 * max(1.0, a_bytes))) if a_bytes > 0 else float("nan")
    all_bpb = (tot_nll / (ln2 * max(1.0, tot_bytes))) if tot_bytes > 0 else float("nan")
    return {"args_bpb": args_bpb, "all_bpb": all_bpb, "args_bytes": a_bytes, "args_toks": int(a_toks)}


@torch.no_grad()
def calibrate_temperature(
    model: M.Inkling2Mini,
    head_w: torch.Tensor,
    doc_indices: list[int],
    offs: np.ndarray,
    toks: np.ndarray,
    cats: np.ndarray,
    pb_lens: np.ndarray,
    eos_id: int,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    ce_chunk: int = 1024,
    max_windows_per_doc: int = 0,
    taus: tuple[float, ...] = (0.94, 0.97, 1.00, 1.015, 1.03, 1.045, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18, 1.22),
    min_gain_bpb: float = 5e-5,
):
    """Single-pass static temperature calibration on unseen-repo `val_res1` `<tool_args>` (folded into `lm_head.weight`)."""
    was_training = model.training
    model.eval()
    n_t = len(taus)
    nll_sums = torch.zeros((n_t,), dtype=torch.float64, device=device)
    args_bytes = 0.0
    my_docs = doc_indices[rank::world]
    W_eval = head_w.to(device=device, dtype=torch.float32)
    pb_lens_t = torch.as_tensor(pb_lens, dtype=torch.float32, device=device)

    with M.eager_blocks():
        for s_idx in my_docs:
            slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
            L = shi - slo
            if L <= 2:
                continue
            stride = max(1, seq_len // 2)
            lo = 0
            prev_end = 0
            n_win_done = 0
            while True:
                hi = min(L, lo + seq_len)
                seg_len = hi - lo
                if seg_len <= 1:
                    break
                ids_np = np.array(toks[slo + lo:slo + hi], dtype=np.int64, copy=True)
                cat_np = np.array(cats[slo + lo:slo + hi], dtype=np.uint8, copy=True) & 0x0F
                ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
                cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(ids_t, cu, mx)

                sf = max(1, prev_end - lo)
                pred_h = h[sf - 1:seg_len - 1]
                tgt = ids_t[sf:seg_len]
                cat_tgt = torch.from_numpy(cat_np[sf:seg_len]).to(device=device)
                is_args = (ids_t[sf - 1:seg_len - 1] != eos_id) & ((cat_tgt == 6) | (cat_tgt == 7))
                if is_args.any():
                    idx_a = torch.nonzero(is_args, as_tuple=False).squeeze(-1)
                    h_a = pred_h[idx_a]
                    tgt_a = tgt[idx_a]
                    args_bytes += float(pb_lens_t[tgt_a].sum().item())
                    n_a = int(h_a.shape[0])
                    for i in range(0, n_a, ce_chunk):
                        j = min(n_a, i + ce_chunk)
                        logits = F.linear(h_a[i:j].float(), W_eval)
                        tb = tgt_a[i:j]
                        for ti, tau in enumerate(taus):
                            nll_sums[ti] += F.cross_entropy(logits * (1.0 / tau), tb, reduction="sum").double()

                n_win_done += 1
                if hi >= L or (max_windows_per_doc > 0 and n_win_done >= max_windows_per_doc):
                    break
                prev_end = hi
                lo += stride

    stats = torch.cat([nll_sums, torch.tensor([args_bytes], dtype=torch.float64, device=device)])
    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()

    tot_bytes = float(stats[-1].item())
    if tot_bytes < 5000.0:
        return 1.0, float("nan"), float("nan")
    ln2_b = math.log(2.0) * tot_bytes
    bpbs = [float(stats[i].item()) / ln2_b for i in range(n_t)]
    idx_1 = taus.index(1.00)
    bpb_1 = bpbs[idx_1]
    best_i = int(np.argmin(bpbs))
    if math.isfinite(bpbs[best_i]) and (bpb_1 - bpbs[best_i]) >= min_gain_bpb:
        return float(taus[best_i]), bpb_1, bpbs[best_i]
    return 1.0, bpb_1, bpb_1


def _average_state_dicts(
    snaps: list[dict],
    weights: list[float],
    spherical_2d: bool = False,
    row_spherical_head: bool = False,
    device: torch.device | None = None,
) -> dict:
    """Computes linear, hypersphere-retracted, or per-row-head geodesic average of FP32 state_dicts (GPU-accelerated)."""
    assert len(snaps) == len(weights) and len(snaps) > 0
    w_sum = sum(weights)
    wn = [float(w) / w_sum for w in weights]
    dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    out = {}
    keys = list(snaps[0].keys())
    with torch.no_grad():
        for k in keys:
            acc = snaps[0][k].to(device=dev, dtype=torch.float32) * wn[0]
            for s, w in zip(snaps[1:], wn[1:]):
                acc.add_(s[k].to(device=dev, dtype=torch.float32), alpha=w)
            if row_spherical_head and k == "lm_head.weight" and acc.ndim == 2:
                target_rn = torch.zeros((acc.shape[0], 1), dtype=torch.float32, device=dev)
                for s, w in zip(snaps, wn):
                    target_rn.add_(s[k].to(device=dev, dtype=torch.float32).norm(dim=1, keepdim=True), alpha=w)
                cur_rn = acc.norm(dim=1, keepdim=True)
                valid = (cur_rn > 1e-12) & (target_rn > 1e-12)
                acc.mul_(torch.where(valid, target_rn / cur_rn.clamp_min(1e-12), torch.ones_like(cur_rn)))
            elif spherical_2d and acc.ndim == 2 and k != "embed.weight" and min(acc.shape) >= 4:
                # Match Frobenius norm of weighted average of individual norms on the hypersphere
                target_norm = sum(w * float(s[k].to(device=dev, dtype=torch.float32).norm().item()) for s, w in zip(snaps, wn))
                cur_norm = float(acc.norm().item())
                if cur_norm > 1e-12 and target_norm > 1e-12:
                    acc.mul_(target_norm / cur_norm)
            out[k] = acc.cpu() if dev.type == "cuda" else acc
    return out


def _retract_to_ref_norm(
    avg_sd: dict,
    ref_sd: dict,
    include_embed: bool = True,
    device: torch.device | None = None,
    alpha: float = 1.0,
) -> dict:
    """Retracts every 2D weight matrix in `avg_sd` toward `ref_sd`'s Frobenius norm (`(ref_n / cur_n) ** alpha`)."""
    dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    out = {}
    with torch.no_grad():
        for k, v in avg_sd.items():
            t = v.to(device=dev, dtype=torch.float32)
            if t.ndim == 2 and min(t.shape) >= 4 and (include_embed or k != "embed.weight") and k in ref_sd:
                cur_n = float(t.norm().item())
                ref_n = float(ref_sd[k].to(device=dev, dtype=torch.float32).norm().item())
                if cur_n > 1e-12 and ref_n > 1e-12:
                    t = t * ((ref_n / cur_n) ** float(alpha))
            out[k] = t.cpu() if dev.type == "cuda" else t.clone()
    return out


class PowerEMATracker:
    """Rank-0 CPU-only Continuous-Time EDM2 Power-EMA tracker (0 GPU VRAM, step-spacing invariant)."""

    def __init__(self, profiles: tuple[tuple[str, float], ...] = (("pema_015", 2.84), ("pema_020", 1.94))):
        self.profiles = tuple((str(name), float(gamma)) for name, gamma in profiles)
        self.accs: dict[str, dict[str, torch.Tensor]] = {}
        self.last_t: float | None = None
        self.n_updates: int = 0

    def update(self, snap_cpu: dict[str, torch.Tensor], t: float) -> None:
        t_now = float(t)
        if t_now <= 0.0:
            return
        with torch.no_grad():
            if self.last_t is None:
                for name, _ in self.profiles:
                    self.accs[name] = {k: v.detach().to("cpu", dtype=torch.float32).clone() for k, v in snap_cpu.items()}
                self.last_t = t_now
                self.n_updates = 1
                return
            if t_now <= self.last_t:
                t_now = self.last_t + 1e-4
            ratio = self.last_t / t_now
            for name, gamma in self.profiles:
                beta = max(0.0, min(0.999999, ratio ** (gamma + 1.0)))
                alpha = 1.0 - beta
                acc = self.accs[name]
                for k, v in snap_cpu.items():
                    acc[k].mul_(beta).add_(v, alpha=alpha)
            self.last_t = t_now
            self.n_updates += 1


def _lr_schedule(progress: float, warmup_frac: float, cooldown_frac: float, anneal_min: float) -> float:
    """WSD schedule with 1-sqrt cooldown (Haegele et al. 2024): aligns low-LR basin with SWA window [0.78..1.00]."""
    p = max(0.0, min(1.0, float(progress)))
    if warmup_frac > 0.0 and p < warmup_frac:
        return max(1e-3, p / warmup_frac)
    cd_start = max(warmup_frac, 1.0 - cooldown_frac)
    if p <= cd_start or cooldown_frac <= 0.0:
        return 1.0
    t = min(1.0, (p - cd_start) / max(1e-6, 1.0 - cd_start))
    return anneal_min + (1.0 - anneal_min) * (1.0 - math.sqrt(t))


def _dropout_scale(progress: float, anneal_tail: float = 0.15) -> float:
    """Constant 1.0 until `1 - anneal_tail`, then linearly decays to 0.0 over final `anneal_tail`."""
    if anneal_tail <= 0.0:
        return 1.0
    start = 1.0 - anneal_tail
    if progress <= start:
        return 1.0
    return max(0.0, 1.0 - (progress - start) / anneal_tail)


def _fball_scale_schedule(
    progress: float,
    final_scale: float,
    warmup_frac: float,
    cooldown_frac: float,
    anneal_min: float,
) -> float | None:
    """Budget-invariant LR-integral Frobenius-Ball radius schedule: 1.0 -> `final_scale` cleanly, freezing in SWA."""
    fs = float(final_scale)
    if fs >= 0.999999:
        return None
    fs = max(0.25, fs)
    w = max(0.0, float(warmup_frac))
    c = max(0.0, float(cooldown_frac))
    m = max(0.0, float(anneal_min))
    cd = max(w, 1.0 - c)

    def _F(x: float) -> float:
        x = max(0.0, min(1.0, x))
        if w > 0.0 and x <= w:
            return 0.5 * x * x / w
        base = 0.5 * w
        if x <= cd or c <= 0.0:
            return base + max(0.0, x - w)
        t = min(1.0, (x - cd) / max(1e-6, 1.0 - cd))
        return base + max(0.0, cd - w) + (1.0 - cd) * (t - (2.0 / 3.0) * (1.0 - m) * (t ** 1.5))

    f_tot = max(1e-6, _F(1.0))
    frac = _F(float(progress)) / f_tot
    return fs ** frac


def _conf_beta_schedule(progress: float, beta_max: float, anneal_start: float = 0.55, anneal_end: float = 0.76) -> float:
    """Flat `beta_max` until `anneal_start`, linearly annealed to 0 before SWA."""
    if beta_max <= 0.0:
        return 0.0
    if progress <= anneal_start:
        return float(beta_max)
    if progress >= anneal_end:
        return 0.0
    return float(beta_max) * (1.0 - (progress - anneal_start) / max(1e-6, anneal_end - anneal_start))


def _probe_vram_tier(
    model: M.Inkling2Mini,
    opt: ShardedInklingMuonH,
    ce_ws: DenseBF16CEWorkspace,
    seq_len: int,
    bs: int,
    eos_id: int,
    device: torch.device,
    use_mtp2: bool,
    ckpt_loop: bool,
    ckpt_all: bool,
    vram_cap_gb: float,
):
    model.c["checkpoint_loop"] = ckpt_loop
    model.c["checkpoint_all"] = ckpt_all
    ok_local = 0
    peak_gb = 999.0
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        N = bs * seq_len
        V = model.c["vocab"]
        ids = torch.randint(0, max(1, V - 16), (bs, seq_len), dtype=torch.long, device=device)
        tgt1 = torch.randint(0, max(1, V - 16), (N,), dtype=torch.long, device=device)
        w1 = torch.ones((N,), dtype=torch.float32, device=device)
        a1 = torch.ones((N,), dtype=torch.float32, device=device)
        w_mean1 = w1.sum()
        cu, mx = M.doc_boundaries(ids, eos_id=eos_id)
        h = model.hidden(ids.reshape(-1), cu, mx)
        loss = FusedDenseBF16CE.apply(
            h, opt.head_bf16, tgt1, w1, a1, w_mean1, None, 1.0, ce_ws,
            None, None, None, None, 0.0, True,
        )
        if use_mtp2:
            h2 = model.mtp2_hidden(h)
            loss2 = FusedDenseBF16CE.apply(
                h2, opt.head_bf16, tgt1, w1, a1, w_mean1, None, 1.0, ce_ws,
                None, None, None, None, 0.0, False,
            )
            loss = loss + 0.20 * loss2
        loss.backward()
        torch.cuda.synchronize(device)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        ok_local = 1 if peak_gb <= vram_cap_gb else 0
    except torch.cuda.OutOfMemoryError as exc:
        ok_local = 0
        traceback.clear_frames(exc.__traceback__)
    finally:
        opt.zero_grad()
        gc.collect()
        torch.cuda.empty_cache()
    return ok_local, peak_gb


def _auto_check_checkpoint_loop(
    model: M.Inkling2Mini,
    opt: ShardedInklingMuonH,
    ce_ws: DenseBF16CEWorkspace,
    seq_len: int,
    bs: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    use_mtp2: bool,
    vram_cap_gb: float = 56.0,
) -> tuple[bool, bool]:
    """3-tier step-0 worst-case peak-VRAM probe (`none` -> `loop` -> `all`) at `1x32K` to guarantee zero OOM."""
    if device.type != "cuda":
        return bool(model.c.get("checkpoint_loop", True)), bool(model.c.get("checkpoint_all", False))

    tiers = [
        ("none", False, False),
        ("loop", True, False),
        ("all", True, True),
    ]
    chosen = (True, True)
    for name, c_loop, c_all in tiers:
        if name == "all":
            chosen = (True, True)
            model.c["checkpoint_loop"] = True
            model.c["checkpoint_all"] = True
            if rank == 0:
                print(f"[vram-check] N={bs}x{seq_len} falling back to tier=all (cap={vram_cap_gb:.0f}GB)", flush=True)
            break
        ok_local, peak_gb = _probe_vram_tier(
            model, opt, ce_ws, seq_len, bs, eos_id, device, use_mtp2, c_loop, c_all, vram_cap_gb,
        )
        ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
        if use_ddp:
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if rank == 0:
            print(
                f"[vram-check] N={bs}x{seq_len} tier={name} peak={peak_gb:.2f}GB (cap={vram_cap_gb:.0f}GB) "
                f"ok={bool(ok_t.item())}",
                flush=True,
            )
        if bool(ok_t.item()):
            chosen = (c_loop, c_all)
            model.c["checkpoint_loop"] = c_loop
            model.c["checkpoint_all"] = c_all
            break
    return chosen


def _default_budget_from_json() -> float:
    here = os.path.dirname(os.path.abspath(__file__))
    bp = os.path.join(here, "budget.json")
    if os.path.isfile(bp):
        try:
            with open(bp, "r", encoding="utf-8") as f:
                d = json.load(f)
            if "seconds" in d:
                return float(d["seconds"])
        except Exception:
            pass
    return 3450.0


def parse_args():
    p = argparse.ArgumentParser(description="Group C Scaled Inkling-2-D1024 Trainer")
    p.add_argument("--data", type=str, required=True, help="Data root containing train/ (Spec 8.1)")
    p.add_argument("--out", type=str, required=True, help="Output directory for artifacts (Spec 8.1)")
    p.add_argument("--budget", type=float, default=_default_budget_from_json())
    p.add_argument("--seed", type=int, default=0)

    # Architecture overrides (default = Inkling-D1024-32K-wide)
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--inter", type=int, default=3072)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--heads", type=int, default=12)
    p.add_argument("--kv_heads", type=int, default=4)
    p.add_argument("--head_dim", type=int, default=64)
    p.add_argument("--loop_start", type=int, default=3)
    p.add_argument("--loop_end", type=int, default=9)
    p.add_argument("--loop_passes", type=int, default=3)
    p.add_argument("--loop_gate_rank", type=int, default=32)
    p.add_argument("--sliding_window", type=int, default=1024)
    p.add_argument("--rel_extent", type=int, default=1024)
    p.add_argument("--seq_len", type=int, default=32768)
    p.add_argument("--stage1_seq", type=int, default=16384)
    p.add_argument("--stage1_bs", type=int, default=2)
    p.add_argument("--stage2_bs", type=int, default=1)
    p.add_argument("--stage1_frac", type=float, default=0.35)
    p.add_argument("--ctx_warmup", type=int, default=1024)
    p.add_argument("--checkpoint_loop", type=str, default="auto", choices=["auto", "true", "false"])

    # Group A/B/D toggles & hyperparams
    p.add_argument("--no_surface_emb", action="store_true")
    p.add_argument("--no_mtp2", action="store_true")
    p.add_argument("--mtp2_weight", type=float, default=0.20)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--ce_chunk", type=int, default=8192)

    p.add_argument("--pmi_rank", type=int, default=128, help="Directed +1 Positive-PMI SVD init rank on embed & lm_head private slice 0..D//2 (0=off)")
    p.add_argument("--fball_final_scale", type=float, default=0.85, help="Budget-invariant LR-integral Frobenius-Ball final Muon radius (1.0=sphere, <1.0=contracting FBall)")
    p.add_argument("--wd_muon", type=float, default=0.0, help="Optional step-based Muon FBall WD (ignored when fball_final_scale < 1.0)")
    p.add_argument("--ctx_blank_p", type=float, default=0.0, help="Context-only input blanking prob on non-tool-call/args/eos tokens, annealed to 0 before SWA")
    p.add_argument("--beta_conf", type=float, default=0.0, help="Copy-Safe Reverse-KL ConfPenalty-CE coeff (skips cat==7 copy tokens, annealed to 0 before SWA)")
    p.add_argument("--beta_conf_start", type=float, default=0.55)
    p.add_argument("--beta_conf_end", type=float, default=0.76)
    p.add_argument("--orphan_scale", type=float, default=0.25, help="Loss weight multiplier on guaranteed causal orphans")

    p.add_argument("--lr_muon", type=float, default=0.010)
    p.add_argument("--lr_adam", type=float, default=0.004)
    p.add_argument("--lr_head", type=float, default=0.010)
    p.add_argument("--wd_emb", type=float, default=0.05)
    p.add_argument("--warmup_frac", type=float, default=0.04)
    p.add_argument("--cooldown_frac", type=float, default=0.28)
    p.add_argument("--anneal_min", type=float, default=0.015)
    p.add_argument("--drop_emb", type=float, default=0.04)
    p.add_argument("--drop_mlp", type=float, default=0.04)
    p.add_argument("--drop_head", type=float, default=0.04)
    p.add_argument("--drop_anneal_tail", type=float, default=0.15)

    # Data & tokenizer settings
    p.add_argument("--fit_docs", type=int, default=2800)
    p.add_argument("--fit_max_mb", type=float, default=48.0)
    p.add_argument("--meta_timeout_s", type=float, default=240.0)
    p.add_argument("--max_docs", type=int, default=0, help="Debug cap on retokenized docs (0 = full corpus)")
    p.add_argument("--val_docs", type=int, default=32)
    p.add_argument("--val_max_windows", type=int, default=0, help="Debug cap on eval windows/doc (0 = full doc)")
    p.add_argument("--probe_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--swa_start_frac", type=float, default=0.75)
    p.add_argument("--swa_max", type=int, default=10)
    p.add_argument("--pema_start_frac", type=float, default=0.10)
    p.add_argument("--pema_interval", type=float, default=0.025)
    p.add_argument("--target_train_wall", type=float, default=3395.0, help="Self-cap total train.py wall (s) to stay cleanly <= 3600s including scoring even when judge passes --budget 9000")
    p.add_argument("--save_margin", type=float, default=105.0)
    p.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    return p.parse_args()


def main():
    t_wall0 = time.perf_counter()
    args = parse_args()

    # DDP initialization
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    else:
        device = torch.device("cpu")

    if use_ddp:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(
            backend=backend, rank=rank, world_size=world, timeout=datetime.timedelta(minutes=30)
        )

    train_dir = os.path.join(args.data, "train") if os.path.isdir(os.path.join(args.data, "train")) else args.data
    out_dir = args.out
    ce_chunk = int(args.ce_chunk) if device.type == "cuda" else min(int(args.ce_chunk), 1024)

    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    retok_tmp_dir = None
    meta_scanner = None
    try:
        # --------------------------------------------------------- 1. Source data + async metadata + IsoHomoCopyTikTok
        src_toks, src_offs = load_source_tokens(train_dir)
        src_tok_path = find_source_tokenizer(train_dir)
        src_dec = SourceDecoder(src_tok_path)

        if rank == 0:
            meta_scanner = AsyncMetadataScanner(train_dir, expected_n=len(src_offs), timeout_s=args.meta_timeout_s)
            print(
                f"[init] rank={rank}/{world} dev={device} budget={args.budget:.0f}s "
                f"src_docs={len(src_offs)} src_toks={len(src_toks)/1e9:.3f}B",
                flush=True,
            )

        tok_path = os.path.join(out_dir, "copy_tiktok.json")
        if rank == 0:
            t_fit0 = time.perf_counter()
            ctok = fit_copy_tokenizer(
                src_toks=src_toks,
                src_offs=src_offs,
                src_dec=src_dec,
                target_vocab=args.vocab,
                fit_docs=args.fit_docs,
                seed=args.seed,
                pat_str=ISO_HOMO_COPY_BPE_PAT,
                max_mb=args.fit_max_mb,
            )
            ctok.save(tok_path)
            print(
                f"[tok] fitted IsoHomoCopyTikTok vocab={ctok.vocab_size} bos={ctok.bos_id} "
                f"eos={ctok.eos_id} in {time.perf_counter() - t_fit0:.2f}s",
                flush=True,
            )
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = CopyTikTok.load(tok_path)

        # Parallel retokenization across all ranks
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks=src_toks,
            src_offs=src_offs,
            src_dec=src_dec,
            ctok=ctok,
            out_dir=out_dir,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            retok_max_s=180.0,
            max_docs_override=args.max_docs,
        )
        tagger = ToolArgsTokenTagger(ctok)
        cats, pretag_s = pretag_corpus_parallel(
            toks=toks,
            offs=offs,
            tagger=tagger,
            eos_id=ctok.eos_id,
            tmp_dir=retok_tmp_dir,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
        )

        # Join async metadata scanner on rank 0 and align with `doc_indices`
        if rank == 0:
            raw_meta, meta_s, meta_err = meta_scanner.join()
            if raw_meta is not None:
                res_all, repos_all, insts_all, langs_all, srcs_all = raw_meta
                if len(doc_indices) < len(res_all):
                    meta = (
                        res_all[doc_indices],
                        [repos_all[int(i)] for i in doc_indices],
                        [insts_all[int(i)] for i in doc_indices],
                        [langs_all[int(i)] for i in doc_indices],
                        [srcs_all[int(i)] for i in doc_indices],
                    )
                else:
                    meta = raw_meta
            else:
                meta = None
            prompt_hashes, sess_hashes, _, n_uniq_p, _ = compute_prompt_hashes_and_shards(
                toks, offs, tagger, n_shards=1, seed=args.seed
            )
            val_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, args.val_docs, args.seed, args.seq_len)
            train_probe_docs = pick_matched_train_probe_docs(offs, meta, val_docs, len(val_docs), args.seed, args.seq_len)
            holdout_set = set(val_docs)

            # Group B Two-Phase TM-SARS selection plans (strictly excluding unseen-repo holdout)
            # Phase 1: full target-matched pool (exact res=1 language/source mix, max unique Python diversity)
            # Phase 2: cooldown sharpening toward res=1 while preserving exact target language/source mix
            p1_inc, repo_ids, p1_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set, args.seq_len,
                one_win_per_sess=False, tier_a_frac=1.0, repo_alpha=0.25, res0_rel=0.80, dup_rel=0.35,
            )
            p2_inc, _, p2_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set, args.seq_len,
                one_win_per_sess=False, tier_a_frac=0.72, repo_alpha=0.25, res0_rel=0.30, dup_rel=0.25,
            )
            plan_obj = (p1_inc, p2_inc, repo_ids, sess_hashes, val_docs, train_probe_docs)
            print(
                f"[data] retok={retok_stats['retok_s']}s ({retok_stats['total_toks']/1e9:.3f}B toks, "
                f"{retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs) pretag={pretag_s}s "
                f"meta={meta_s:.2f}s(err={meta_err}) uniq_prompts={n_uniq_p} "
                f"val_res1={len(val_docs)} train_probe={len(train_probe_docs)} "
                f"p1_kept={p1_stats.get('exp_kept_B', 0)}B(py={p1_stats.get('py_share', -1)},strata={p1_stats.get('use_strata', False)}/{p1_stats.get('n_strata', 1)}) "
                f"p2_kept={p2_stats.get('exp_kept_B', 0)}B(py={p2_stats.get('py_share', -1)}) "
                f"setup_wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
        else:
            plan_obj = None

        if use_ddp:
            plan_box = [plan_obj]
            dist.broadcast_object_list(plan_box, src=0)
            plan_obj = plan_box[0]
        p1_inc, p2_inc, repo_ids, sess_hashes, val_docs, train_probe_docs = plan_obj
        holdout_set = set(val_docs)

        resampler_p1 = GoldenEpochResampler(p1_inc, repo_ids, holdout_set, seed=args.seed)
        resampler_p2 = GoldenEpochResampler(p2_inc, repo_ids, holdout_set, seed=args.seed + 10007)

        # --------------------------------------------------------- 2. Build Inkling-2-D1024 + ShardedInklingMuonH
        cfg = dict(
            M.CONFIG,
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            hidden=int(args.hidden),
            inter=int(args.inter),
            layers=int(args.layers),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            sliding_window_size=int(args.sliding_window),
            rel_extent=int(args.rel_extent),
            seq_len=int(args.seq_len),
            checkpoint_loop=(args.checkpoint_loop != "false"),
            use_surface_emb=(not args.no_surface_emb),
            use_mtp2=(not args.no_mtp2),
        )
        model = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
        model.init_weights(seed=args.seed)
        if cfg["use_surface_emb"]:
            model.attach_surface_rows(ctok)

        sp_ids_blank = ctok.encode(" ")
        blank_id = int(sp_ids_blank[0]) if sp_ids_blank else 0
        pmi_n_in, pmi_n_out, pmi_r_eff = 0, 0, 0
        if rank == 0 and int(args.pmi_rank) > 0:
            pmi_r_eff = min(int(args.pmi_rank), cfg["hidden"] // 4)
            if pmi_r_eff > 0:
                pairs = sample_directed_pairs_from_corpus(
                    toks, offs, holdout_set, ctok.vocab_size, ctok.eos_id, seed=args.seed + 8301
                )
                pmi_fitted, pmi_stats = compute_pmi_svd_factors(pairs, ctok.vocab_size, pmi_r_eff, seed=args.seed + 8301)
                sp_ids = tuple(ctok.special_tokens.values()) if hasattr(ctok, "special_tokens") else (ctok.bos_id, ctok.eos_id)
                pmi_n_in, pmi_n_out = install_pmi_init(model.embed.weight, model.lm_head.weight, pmi_fitted, special_ids=sp_ids)
                print(
                    f"[pmi] rank={pmi_stats['rank']} nnz={pmi_stats['nnz']} "
                    f"active={pmi_n_in}/{pmi_n_out} elapsed={pmi_stats['elapsed_s']}s blank_id={blank_id}",
                    flush=True,
                )

        # Broadcast exact initial weights from rank 0 so all ranks start bit-identical
        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        opt = ShardedInklingMuonH(
            model=model,
            rank=rank,
            world=world,
            momentum=0.95,
            beta1=0.9,
            beta2=0.98,
            muon_beta2=0.95,
            eps=1e-10,
            max_grad_norm=1.0,
            wd_emb=args.wd_emb,
            wd_muon=args.wd_muon,
            fball_min_scale=0.25,
        )
        opt.sync_head_from_model()

        ce_ws = DenseBF16CEWorkspace(
            chunk=ce_chunk,
            vocab=cfg["vocab"],
            hidden=cfg["hidden"],
            device=device,
            world=world,
            alloc_wgrad=True,
        )
        if rank == 0:
            ok_ce = verify_dense_bf16_ce(cfg["vocab"], cfg["hidden"], device) if device.type == "cuda" else True
            pc = model.param_counts()
            print(
                f"[model] params total={pc['total_params']/1e6:.2f}M inf={pc['inference_params']/1e6:.2f}M "
                f"non_emb={pc['non_embed_params']/1e6:.2f}M logical={pc['logical_non_embed_params']/1e6:.2f}M "
                f"muon_mats={len(opt.muon)} (mod {world}={len(opt.muon)%world}) "
                f"surface_emb={model.surface_rows is not None} pmi_r={pmi_r_eff}({pmi_n_in}/{pmi_n_out}) "
                f"fball_fs={args.fball_final_scale} wd_m={args.wd_muon} blk_p={args.ctx_blank_p} beta_conf={args.beta_conf} "
                f"orphan_scale={args.orphan_scale} mtp2={cfg['use_mtp2']} ce_sm90_ok={ok_ce}",
                flush=True,
            )

        # Step-0 peak-VRAM check for checkpoint_loop auto-selection (before torch.compile)
        if args.checkpoint_loop == "auto" and device.type == "cuda":
            _auto_check_checkpoint_loop(
                model, opt, ce_ws, args.seq_len, args.stage2_bs, ctok.eos_id,
                device, rank, world, use_ddp, cfg["use_mtp2"], vram_cap_gb=58.0,
            )

        if not args.no_compile and device.type == "cuda":
            M.compile_blocks()

        # --------------------------------------------------------- 3. Training Loop (Constant N_per_gpu Curriculum)
        w_cat_lut = np.asarray(W_CAT_DEFAULT, dtype=np.float32)
        stage1_seq = min(int(args.stage1_seq), int(args.seq_len))
        stage1_bs = int(args.stage1_bs)
        stage2_seq = int(args.seq_len)
        stage2_bs = int(args.stage2_bs)

        cur_stage = 1 if (args.stage1_frac > 0.0 and stage1_seq < stage2_seq) else 2
        cur_phase = 1
        cur_epoch = 0

        def _rebuild_bins(stage: int, phase: int, epoch: int):
            T_now = stage1_seq if stage == 1 else stage2_seq
            resampler = resampler_p1 if phase == 1 else resampler_p2
            keep_mask = resampler.sample_mask(epoch)
            keep_idx = np.flatnonzero(keep_mask)
            if len(keep_idx) == 0:
                keep_idx = np.array([i for i in range(len(offs)) if i not in holdout_set], dtype=np.int64)
            warm_now = min(int(args.ctx_warmup), max(64, T_now // 16))
            bins_all = build_eval_aligned_bins(
                offs=offs,
                T=T_now,
                sess_indices=keep_idx,
                one_win_per_sess=False,
                sess_hashes=sess_hashes,
                ctx_warmup=warm_now,
                epoch=epoch,
                jitter_windows=True,
                seed=args.seed + 100 * stage + 17 * phase,
            )
            # Deterministic epoch shuffle shared across all ranks, then shard across ranks
            rng_ep = np.random.default_rng((args.seed, 55555, stage, phase, epoch))
            order = rng_ep.permutation(len(bins_all))
            bins_shuf = [bins_all[int(i)] for i in order]
            my_bins = bins_shuf[rank::world]
            if not my_bins:
                my_bins = bins_shuf
            return my_bins, T_now

        my_bins, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
        cur_bs = stage1_bs if cur_stage == 1 else stage2_bs
        bin_cursor = 0

        # Budget & SWA state (clamp to --target_train_wall so 1h runs stay cleanly <= 3600s even if judge passes 9000s)
        eff_budget = min(float(args.budget), float(args.target_train_wall)) if args.target_train_wall > 0.0 else float(args.budget)
        train_deadline = t_wall0 + max(15.0, eff_budget - float(args.save_margin))
        t_train_start = time.perf_counter()
        train_budget_s = max(10.0, train_deadline - t_train_start)

        swa_snaps: list[dict] = []
        swa_steps: list[int] = []
        n_swa_taken = 0
        swa_next_frac = float(args.swa_start_frac)
        swa_interval = (1.0 - float(args.swa_start_frac)) / max(1, int(args.swa_max))
        pema = PowerEMATracker() if (rank == 0 and float(args.pema_interval) > 0.0) else None
        pema_next_frac = float(args.pema_start_frac) if float(args.pema_interval) > 0.0 else 2.0
        pema_interval = max(1e-4, float(args.pema_interval)) if float(args.pema_interval) > 0.0 else 2.0

        step = 0
        toks_seen = 0
        t_log0 = time.perf_counter()
        toks_log0 = 0
        loss_ema = None
        args_nll_t = torch.zeros((), dtype=torch.float32, device=device)
        args_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
        probe_history = []
        ctrl_buf = torch.zeros(2, dtype=torch.float64, device=device)
        ctrl_every = 1 if (0 < args.max_steps <= 40) else 4
        progress = 0.0

        model.train()
        while True:
            # Rank-0 computes stop_flag & progress every `ctrl_every` steps, then broadcasts to all ranks
            if step % ctrl_every == 0 or (args.max_steps > 0 and step >= args.max_steps):
                if rank == 0:
                    now = time.perf_counter()
                    stop_now = (args.max_steps > 0 and step >= args.max_steps) or (now >= train_deadline)
                    prog_now = max(0.0, min(1.0, (now - t_train_start) / train_budget_s))
                    if args.max_steps > 0:
                        prog_now = max(prog_now, step / max(1, args.max_steps))
                    ctrl_buf[0] = 1.0 if stop_now else 0.0
                    ctrl_buf[1] = prog_now
                if use_ddp:
                    dist.broadcast(ctrl_buf, src=0)
                if float(ctrl_buf[0].item()) > 0.5:
                    break
                progress = float(ctrl_buf[1].item())

            # Stage 1 -> Stage 2 curriculum transition (constant N_per_gpu -> zero recompiles)
            want_stage = 2 if (progress >= args.stage1_frac or stage1_seq >= stage2_seq) else 1
            want_phase = 2 if (progress >= (1.0 - args.cooldown_frac)) else 1
            if want_stage != cur_stage or want_phase != cur_phase:
                cur_stage = want_stage
                cur_phase = want_phase
                cur_epoch += 1
                my_bins, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
                cur_bs = stage1_bs if cur_stage == 1 else stage2_bs
                bin_cursor = 0
                if rank == 0:
                    print(
                        f"[sched] step={step} prog={progress:.3f} -> stage={cur_stage} ({cur_bs}x{cur_T}) "
                        f"phase={cur_phase} my_bins={len(my_bins)}",
                        flush=True,
                    )

            # Epoch rollover with GoldenEpochResampler + per-epoch window-offset jitter
            if bin_cursor + cur_bs > len(my_bins):
                cur_epoch += 1
                my_bins, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
                bin_cursor = 0

            # Anneal detached-head TF-MTP-2 weight to 0.0 before final tight SWA window
            cd_start = max(args.warmup_frac, 1.0 - args.cooldown_frac)
            if not cfg["use_mtp2"] or args.mtp2_weight <= 0.0:
                mtp_w_cur = 0.0
            elif progress <= cd_start:
                mtp_w_cur = float(args.mtp2_weight)
            else:
                mtp_end = max(cd_start + 1e-4, 0.94)
                mtp_w_cur = float(args.mtp2_weight) * max(0.0, 1.0 - (progress - cd_start) / (mtp_end - cd_start))

            beta_conf_cur = _conf_beta_schedule(progress, args.beta_conf, args.beta_conf_start, args.beta_conf_end)
            ctx_blank_cur = _conf_beta_schedule(progress, args.ctx_blank_p, args.beta_conf_start, args.beta_conf_end)

            # Build batch & move to device
            ids_np, in_cat_np, tgt1_np, w1_np, a1_np, tgt2_np, w2_np, a2_np, _n_orph, _n_cpy = _build_batch_tensors(
                my_bins, bin_cursor, cur_bs, cur_T, toks, cats, offs, ctok.eos_id, w_cat_lut,
                mtp_w_cur > 0.0, orphan_scale=args.orphan_scale,
            )
            bin_cursor += cur_bs

            ids_2d = torch.from_numpy(ids_np).to(device=device, dtype=torch.long, non_blocking=True)
            if ctx_blank_cur > 0.0:
                in_cat_2d = torch.from_numpy(in_cat_np).to(device=device, dtype=torch.uint8, non_blocking=True)
                ctx_ok = (in_cat_2d != 5) & (in_cat_2d != 6) & (in_cat_2d != 7) & (ids_2d != ctok.eos_id)
                flip = (torch.rand(ids_2d.shape, device=device) < ctx_blank_cur) & ctx_ok
                ids_in_2d = torch.where(flip, blank_id, ids_2d)
            else:
                ids_in_2d = ids_2d
            tgt1 = torch.from_numpy(tgt1_np.reshape(-1)).to(device=device, dtype=torch.long, non_blocking=True)
            w1 = torch.from_numpy(w1_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
            a1 = torch.from_numpy(a1_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)

            # Overlap scalar denominator all_reduce with trunk forward
            w_mean1 = w1.sum()
            w_work1 = dist.all_reduce(w_mean1, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            if mtp_w_cur > 0.0:
                tgt2 = torch.from_numpy(tgt2_np.reshape(-1)).to(device=device, dtype=torch.long, non_blocking=True)
                w2 = torch.from_numpy(w2_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
                a2 = torch.from_numpy(a2_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
                w_mean2 = w2.sum()
                w_work2 = dist.all_reduce(w_mean2, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            # Update cooldown-annealed dropout (outside compiled kernels -> zero recompiles)
            d_sc = _dropout_scale(progress, args.drop_anneal_tail)
            model.set_dropout(args.drop_emb * d_sc, args.drop_mlp * d_sc, args.drop_head * d_sc)

            # Forward + FusedDenseBF16CE + Detached TF-MTP-2 + Backward
            opt.zero_grad()
            cu, mx = M.doc_boundaries(ids_2d, eos_id=ctok.eos_id)
            h_main = model.hidden(ids_in_2d.reshape(-1), cu, mx)

            head_works = []
            args_stats = [None, None]
            loss_main = FusedDenseBF16CE.apply(
                h_main, opt.head_bf16, tgt1, w1, a1,
                w_mean1, w_work1, 1.0, ce_ws,
                opt.g_head_sh, head_works, args_stats,
                None, 0.0, True, beta_conf_cur,
            )
            if mtp_w_cur > 0.0:
                h_mtp = model.mtp2_hidden(h_main)
                loss_mtp = FusedDenseBF16CE.apply(
                    h_mtp, opt.head_bf16, tgt2, w2, a2,
                    w_mean2, w_work2, 1.0, ce_ws,
                    None, None, None,
                    None, 0.0, False, 0.0,
                )
                loss = loss_main + mtp_w_cur * loss_mtp
            else:
                loss = loss_main

            loss.backward()

            # WSD learning-rate schedule + ShardedInklingMuonH step
            lr_mult = _lr_schedule(progress, args.warmup_frac, args.cooldown_frac, args.anneal_min)
            fb_sc = _fball_scale_schedule(progress, args.fball_final_scale, args.warmup_frac, args.cooldown_frac, args.anneal_min)
            wd_e_sc = max(0.0, 1.0 - progress / max(1e-6, args.swa_start_frac)) if args.swa_start_frac > 0.0 else 1.0
            opt.step(
                lr_muon=args.lr_muon * lr_mult,
                lr_adam=args.lr_adam * lr_mult,
                head_works=head_works,
                lr_head=args.lr_head * lr_mult,
                ce_ws=ce_ws,
                fball_scale=fb_sc,
                wd_emb_scale=wd_e_sc,
            )

            step += 1
            toks_seen += cur_bs * cur_T * world

            # Accumulate device-side scalar stats with zero per-step GPU->CPU sync; sync only on log steps
            if rank == 0:
                if args_stats[0] is not None and args_stats[1] is not None:
                    args_nll_t.add_(args_stats[0].detach())
                    args_cnt_t.add_(args_stats[1].detach())

                if step == 1 or step % args.log_every == 0:
                    lv = float(loss_main.detach().item())
                    loss_ema = lv if loss_ema is None else (0.95 * loss_ema + 0.05 * lv)
                    a_nll = float(args_nll_t.item())
                    a_cnt = float(args_cnt_t.item())
                    args_nll_t.zero_()
                    args_cnt_t.zero_()
                    dt = max(1e-3, time.perf_counter() - t_log0)
                    ktok_s = (toks_seen - toks_log0) / dt / 1e3
                    a_nats = (a_nll / max(1.0, a_cnt)) if a_cnt > 0 else float("nan")
                    elapsed_s = time.perf_counter() - t_wall0
                    print(
                        f"[step {step:5d}] t={elapsed_s:6.1f}s prog={progress:.3f} stg={cur_stage} ph={cur_phase} "
                        f"ep={cur_epoch} lr={lr_mult:.3f} drop={d_sc:.2f} loss={lv:.4f} ema={loss_ema:.4f} "
                        f"args_nats={a_nats:.4f} ktok/s={ktok_s:.1f} toks={toks_seen/1e9:.3f}B",
                        flush=True,
                    )
                    t_log0 = time.perf_counter()
                    toks_log0 = toks_seen

            # Periodic memorization-gap probe: unseen-repo val_res1 vs matched in-train train_res1
            if args.probe_every > 0 and step % args.probe_every == 0 and val_docs:
                v_res = evaluate_doc_set(
                    model, opt.head_bf16, val_docs, offs, toks, cats, ctok.pb_lens,
                    ctok.eos_id, args.seq_len, device, rank, world, use_ddp, ce_chunk, args.val_max_windows,
                )
                t_res = (
                    evaluate_doc_set(
                        model, opt.head_bf16, train_probe_docs, offs, toks, cats, ctok.pb_lens,
                        ctok.eos_id, args.seq_len, device, rank, world, use_ddp, ce_chunk, args.val_max_windows,
                    )
                    if train_probe_docs
                    else {"args_bpb": float("nan"), "all_bpb": float("nan")}
                )
                if rank == 0:
                    gap = v_res["args_bpb"] - t_res["args_bpb"]
                    rec = {
                        "step": step,
                        "wall_s": round(time.perf_counter() - t_wall0, 1),
                        "val_res1_args_bpb": round(v_res["args_bpb"], 5),
                        "train_res1_args_bpb": round(t_res["args_bpb"], 5),
                        "mem_gap": round(gap, 5),
                        "val_all_bpb": round(v_res["all_bpb"], 5),
                    }
                    probe_history.append(rec)
                    print(
                        f"[probe step={step}] val_res1_args_bpb={v_res['args_bpb']:.5f} "
                        f"train_res1_args_bpb={t_res['args_bpb']:.5f} gap={gap:+.5f} "
                        f"val_all_bpb={v_res['all_bpb']:.5f}",
                        flush=True,
                    )

            # Take FP32 Power-EMA & SWA snapshots (progress & triggers strictly synced across all ranks via ctrl_buf!)
            want_pema = float(args.pema_interval) > 0.0 and progress >= pema_next_frac
            want_swa = n_swa_taken < args.swa_max and progress >= swa_next_frac
            if want_pema or want_swa:
                opt.gather_fp32_master_to_rank0()
                if rank == 0:
                    snap_cpu = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.export_inference_state_dict().items()}
                    if want_pema and pema is not None:
                        pema.update(snap_cpu, progress)
                    if want_swa:
                        swa_snaps.append(snap_cpu)
                        swa_steps.append(step)
                        print(f"[swa] captured snap #{len(swa_snaps)} at step={step} prog={progress:.3f}", flush=True)
                if want_pema:
                    while pema_next_frac <= progress + 1e-9:
                        pema_next_frac += pema_interval
                if want_swa:
                    n_swa_taken += 1
                    swa_next_frac += swa_interval

        # --------------------------------------------------------- 4. Dual-Window SWA + Power-EMA Sweep + Atomic Save
        opt.gather_fp32_master_to_rank0()
        param_counts = model.param_counts()
        if rank == 0:
            last_snap = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.export_inference_state_dict().items()}
            if pema is not None and pema.n_updates >= 1:
                pema.update(last_snap, max(1.0, (pema.last_t or 0.0) + 1e-4))
            if not swa_snaps or swa_steps[-1] != step:
                swa_snaps.append(last_snap)
                swa_steps.append(step)

        # Free training model & optimizer before GPU-accelerated SWA & eval_m allocation
        del model, opt, ce_ws
        gc.collect()
        if hasattr(M, "reset_compiled_blocks"):
            M.reset_compiled_blocks()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if rank == 0:
            candidates = [("last", last_snap)]
            n_s = len(swa_snaps)
            if n_s >= 2:
                seen_k = set()
                for k_win, tag in ((4, "w4"), (8, "w8"), (n_s, "all")):
                    k_eff = min(k_win, n_s)
                    if k_eff < 2 or k_eff in seen_k:
                        continue
                    seen_k.add(k_eff)
                    sub = swa_snaps[-k_eff:]
                    w_unif = [1.0] * k_eff
                    candidates.append((f"lin_{tag}", _average_state_dicts(sub, w_unif, spherical_2d=False, device=device)))
                    candidates.append((f"sph_{tag}", _average_state_dicts(sub, w_unif, spherical_2d=True, device=device)))
                w_rec = [float(i + 1) for i in range(n_s)]
                rec_all = _average_state_dicts(swa_snaps, w_rec, spherical_2d=True, device=device)
                candidates.append(("rec_all", rec_all))
                candidates.append(("sph_all_rec", _retract_to_ref_norm(rec_all, last_snap, include_embed=True, device=device, alpha=1.0)))
                candidates.append(("sph07_all_rec", _retract_to_ref_norm(rec_all, last_snap, include_embed=True, device=device, alpha=0.7)))
                candidates.append(
                    ("rowgeo_rec", _average_state_dicts(swa_snaps, w_rec, spherical_2d=True, row_spherical_head=True, device=device))
                )
            if pema is not None and pema.n_updates >= 2:
                for pname, _ in pema.profiles:
                    psd = pema.accs[pname]
                    candidates.append((pname, psd))
                    sph_name = "sph_" + pname.replace("_0", "")
                    candidates.append((sph_name, _retract_to_ref_norm(psd, last_snap, include_embed=True, device=device, alpha=1.0)))
                    candidates.append(("sph07_" + pname.replace("_0", ""), _retract_to_ref_norm(psd, last_snap, include_embed=True, device=device, alpha=0.7)))
        else:
            candidates = []

        # Evaluate SWA candidates across ALL ranks on unseen-repo val_res1 holdout
        best_name = "last"
        best_sd = candidates[0][1] if rank == 0 else None
        best_bpb = float("inf")
        swa_results = {}
        best_tau = 1.0

        if val_docs:
            n_cands = len(candidates) if rank == 0 else 0
            if use_ddp:
                nb_box = [n_cands]
                dist.broadcast_object_list(nb_box, src=0)
                n_cands = int(nb_box[0])

            if n_cands > 0:
                eval_cfg = dict(cfg, use_surface_emb=False, use_mtp2=False)
                eval_m = M.Inkling2Mini(eval_cfg).to(device=device, dtype=torch.float32)
                eval_m.eval()

                for ci in range(n_cands):
                    if rank == 0:
                        cname, csd = candidates[ci]
                        eval_m.load_state_dict(csd, strict=True)
                    else:
                        cname = ""
                    if use_ddp:
                        for p in eval_m.parameters():
                            dist.broadcast(p.data, src=0)
                    res = evaluate_doc_set(
                        eval_m, eval_m.lm_head.weight, val_docs, offs, toks, cats, ctok.pb_lens,
                        ctok.eos_id, args.seq_len, device, rank, world, use_ddp, ce_chunk, args.val_max_windows,
                    )
                    if rank == 0:
                        bpb_c = res["args_bpb"]
                        score_c = bpb_c if math.isfinite(bpb_c) else res["all_bpb"]
                        swa_results[cname] = round(bpb_c, 6) if math.isfinite(bpb_c) else round(res["all_bpb"], 6)
                        print(f"[swa-eval] {cname:10s} val_res1_args_bpb={bpb_c:.5f} all_bpb={res['all_bpb']:.5f}", flush=True)
                        if math.isfinite(score_c) and score_c < best_bpb:
                            best_bpb = score_c
                            best_name = cname
                            best_sd = candidates[ci][1]

                # Single-pass static temperature calibration on unseen-repo val_res1 (folded into lm_head.weight)
                if rank == 0 and best_sd is not None:
                    eval_m.load_state_dict(best_sd, strict=True)
                if use_ddp:
                    for p in eval_m.parameters():
                        dist.broadcast(p.data, src=0)
                best_tau, bpb_t1, bpb_tbest = calibrate_temperature(
                    eval_m, eval_m.lm_head.weight, val_docs, offs, toks, cats, ctok.pb_lens,
                    ctok.eos_id, args.seq_len, device, rank, world, use_ddp, ce_chunk, args.val_max_windows,
                )
                if rank == 0 and best_sd is not None:
                    if best_tau != 1.0:
                        best_sd = dict(best_sd)
                        best_sd["lm_head.weight"] = best_sd["lm_head.weight"].float() / best_tau
                        if math.isfinite(bpb_tbest):
                            best_bpb = bpb_tbest
                    print(
                        f"[temp-calib] best_tau={best_tau:.3f} val_args: {bpb_t1:.5f} -> {bpb_tbest:.5f} "
                        f"(delta={bpb_tbest - bpb_t1:+.5f})",
                        flush=True,
                    )

                del eval_m
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        if rank == 0:
            save_cfg = dict(cfg, use_surface_emb=False, use_mtp2=False)
            _atomic_json_save(save_cfg, os.path.join(out_dir, "config.json"))
            _atomic_torch_save(best_sd, os.path.join(out_dir, "weights.pt"))
            summary = {
                "steps": int(step),
                "toks_seen": int(toks_seen),
                "wall_s": round(time.perf_counter() - t_wall0, 2),
                "best_swa": best_name,
                "best_tau": round(float(best_tau), 4),
                "best_val_res1_args_bpb": round(best_bpb, 6) if math.isfinite(best_bpb) else None,
                "swa_results": swa_results,
                "swa_steps": swa_steps,
                "pema_updates": int(pema.n_updates) if pema is not None else 0,
                "probe_history": probe_history,
                "config": save_cfg,
                "param_counts": param_counts,
            }
            _atomic_json_save(summary, os.path.join(out_dir, "train_summary.json"))
            print(
                f"[done] steps={step} toks={toks_seen/1e9:.3f}B wall={summary['wall_s']}s "
                f"best_swa={best_name} val_res1_args_bpb={summary['best_val_res1_args_bpb']}",
                flush=True,
            )

        if use_ddp:
            dist.barrier()
    finally:
        if meta_scanner is not None and meta_scanner._proc is not None and meta_scanner._proc.poll() is None:
            try:
                meta_scanner._proc.kill()
                meta_scanner._proc.wait(timeout=2.0)
            except Exception:
                pass
        if retok_tmp_dir is not None and rank == 0 and os.path.isdir(retok_tmp_dir):
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
