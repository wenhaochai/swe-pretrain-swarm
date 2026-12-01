"""Group C [C][6h] Flagship: K=2 Pure-Native Inkling-2 Heterogeneous Ensemble (Wide12-D1280-24v + Deep24-D896-48v).

Strictly Rule-1 compliant: ZERO pointer, ZERO copy-mixer, ZERO test-time adaptation (`test_time_adaptation=false`).
Merges Group A + Group B + Group D:
  - Group A / C (K=2 Heterogeneous Pure-Native Inkling-2 — 616.2M phys / 947.2M logical non-emb, ~75s dev score):
      * Member 0 (Wide12-D1280-24v, ~2.9h): D=1280, I=3584, L=12 [3+3x6+3=24v, 4 full-attn], H=16, KV=4, hd=64,
        n_ar=3 -> 312.7M tot / 228.9M phys / 457.7M logical non-emb, 208 Muon mats (%8==0).
      * Member 1 (Deep24-D896-48v, ~2.9h): D=896, I=2688, L=24 [6+3x12+6=48v, 8 full-attn], H=12, KV=4, hd=64,
        n_ar=6 -> 303.5M tot / 244.8M phys / 489.5M logical non-emb, 416 Muon mats (%8==0).
      * Shared IsoHomoCopyTikTok 32K + compile-away SurfaceEmbedding (folded at save) + detached TF-MTP-2 (stripped).
  - Group B (Anti-Memorization & Data Hygiene):
      * Fused ConfPenalty-CE (sr-40 #7672849, Pereyra 2017 Reverse-KL `-beta * H(p)` on all tokens, annealed to 0
        before SWA window -> strictly Bayes-calibrated SWA snapshots, 0 extra HBM traffic).
      * Zero-Extra-Byte 4-Bit ExactCausalOrphanDamp (`ORPHAN_DIST_THRESH` upper nibble of `cats.u8`, 0.00% FP,
        87.3% recall on rotated 32K windows) + `ctx_warmup=1024` (+10% supervised `<tool_args>` tokens) + FFD de-pairing.
      * Two-Phase TM-SARS `(language, task_source)` stratification + `(1,1)` twin preservation + GoldenEpochResampler
        + cooldown-annealed dropout (`drop -> 0`) + `wd_emb=0.05` + unseen-repo `val_res1` vs `train_res1` gap probes
        (tracking `args_synth` vs `args_copy`) + per-member Dual-Window Linear/Spherical SWA + exact 1D convex
        log-prob mixture weight optimization on disjoint unseen-repo `val_res1` -> atomic `models.json`.
  - Group D (Systems):
      * 396-CTA Hopper SM90 FusedDenseBF16CE (with fused Reverse-KL entropy) + cuBLAS SGEMM `d_rel_proj_w` +
        fixed-K compiled Block AttnRes (`K=1..4` for both 1D and 3D queries) + sr-55 ordered-`add_` Message AttnRes +
        owner-sharded ZeRO-1 ShardedInklingMuonH + constant `N_per_gpu=32,768` (`2x16K -> 1x32K`, zero recompiles) +
        clean TorchDynamo reset & VRAM release between K=2 members.
"""
import argparse
import datetime
import gc
import hashlib
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
from cuda_kernels import DenseBF16CEWorkspace, FusedDenseBF16CE, verify_dense_bf16_ce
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

# 9-category loss weight table matching ToolArgsTokenTagger low-nibble categories (cats & 0x0F):
#   0: pad/header/tool_out, 1: system, 2: user, 3: <think>, 4: asst_text,
#   5: <tool_call> wrapper, 6: tool_args (novel/synth), 7: tool_args (2-gram copy), 8: earlier copied src span
W_CAT_DEFAULT = (0.05, 0.04, 0.10, 0.45, 0.65, 1.15, 2.80, 2.50, 0.25)

# Default K=2 Heterogeneous Pure-Native Inkling-2 Flagship Specs (both %8==0 Muon mats!)
DEFAULT_MEMBER_SPECS = [
    dict(
        name="wide12_d1280",
        hidden=1280,
        inter=3584,
        layers=12,
        heads=16,
        kv_heads=4,
        head_dim=64,
        loop_start=3,
        loop_end=9,
        loop_passes=3,
        loop_gate_rank=32,
        n_layers_per_attn_res_block=3,
        lr_muon=0.009,
        lr_adam=0.004,
        lr_head=0.009,
        seed_off=0,
        time_frac=0.50,
    ),
    dict(
        name="deep24_d896",
        hidden=896,
        inter=2688,
        layers=24,
        heads=12,
        kv_heads=4,
        head_dim=64,
        loop_start=6,
        loop_end=18,
        loop_passes=3,
        loop_gate_rank=32,
        n_layers_per_attn_res_block=6,
        lr_muon=0.010,
        lr_adam=0.004,
        lr_head=0.010,
        seed_off=101,
        time_frac=0.50,
    ),
]


def _atomic_torch_save(obj, path: str):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_save(obj, path: str):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def build_bpe_unmerge_tables(ctok: CopyTikTok):
    """Builds byte-exact canonical BPE parent split tables `(split_l, split_r, can_split)` in O(V * L_tok)."""
    V = int(ctok.vocab_size)
    split_l = np.full(V, -1, dtype=np.int32)
    split_r = np.full(V, -1, dtype=np.int32)
    can_split = np.zeros(V, dtype=bool)
    ranks = ctok.mergeable_ranks
    special_ids = (
        set(ctok.special_tokens.values())
        | set(getattr(ctok, "system_bodies", {}).values())
        | {int(ctok.bos_id), int(ctok.eos_id)}
    )
    for b_seq, tid in ranks.items():
        if tid in special_ids or len(b_seq) < 2 or tid >= V:
            continue
        best = None
        for k in range(1, len(b_seq)):
            a = ranks.get(b_seq[:k])
            if a is None or a >= tid:
                continue
            b = ranks.get(b_seq[k:])
            if b is None or b >= tid:
                continue
            score = (max(a, b), min(a, b), k)
            if best is None or score < best[0]:
                best = (score, a, b)
        if best is not None:
            split_l[tid] = best[1]
            split_r[tid] = best[2]
            can_split[tid] = True
    return split_l, split_r, can_split


def _apply_window_consistent_unmerge(
    ids_r: np.ndarray,
    cat_r: np.ndarray,
    val_r: np.ndarray,
    sf_r: np.ndarray,
    rel_r: np.ndarray,
    T: int,
    split_l: np.ndarray,
    split_r: np.ndarray,
    can_split: np.ndarray,
    p_unmerge: float,
    rec_depth: int,
    rng: np.random.Generator,
):
    """Vectorized O(T) Window-Consistent Copy-Preserving BPE-Unmerge: identical vocab mask across entire window."""
    V = len(can_split)
    mask_v = can_split & (rng.random(V) < p_unmerge)
    if not mask_v.any():
        return ids_r, cat_r, val_r, sf_r, rel_r
    orig_idx = None
    for _ in range(max(1, int(rec_depth))):
        spl = mask_v[ids_r]
        if not spl.any():
            break
        reps = spl.astype(np.int8) + 1
        end_pos = np.cumsum(reps, dtype=np.int32)
        # Only need prefix up to output length T
        src_n = int(np.searchsorted(end_pos, T, side="left")) + 1
        src_n = min(src_n, len(ids_r))
        reps_s = reps[:src_n]
        ids_s = ids_r[:src_n]
        spl_s = spl[:src_n]
        end_s = end_pos[:src_n]
        idx = np.repeat(np.arange(src_n, dtype=np.int32), reps_s)
        out_ids = ids_s[idx]
        e_spl = end_s[spl_s]
        s_toks = ids_s[spl_s]
        out_ids[e_spl - 2] = split_l[s_toks]
        out_ids[e_spl - 1] = split_r[s_toks]
        ids_r = out_ids[:T]
        idx_t = idx[:T]
        orig_idx = idx_t if orig_idx is None else orig_idx[idx_t]
    if orig_idx is not None:
        cat_r = cat_r[orig_idx]
        val_r = val_r[orig_idx]
        sf_r = sf_r[orig_idx]
        rel_r = rel_r[orig_idx]
    return ids_r, cat_r, val_r, sf_r, rel_r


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
    copy_safe_conf: bool = True,
    unmerge_tables=None,
    bpe_unmerge_p: float = 0.0,
    bpe_unmerge_rec: int = 2,
    rng: np.random.Generator = None,
):
    """Materializes `[bs, T]` packed batch with exact 4-bit causal-orphan damping + optional Window-Consistent BPE-Unmerge."""
    ids = np.full((bs, T), eos_id, dtype=np.int64)
    cat_arr = np.zeros((bs, T), dtype=np.uint8)
    valid_pos = np.zeros((bs, T), dtype=bool)
    score_from = np.zeros((bs, T), dtype=bool)
    # Local offset within rotated segment (a_lo > offs[s_idx, 0]); intact segments keep sentinel 1_000_000 (never orphan).
    seg_rel_pos = np.full((bs, T), 1_000_000, dtype=np.int32)

    n_bins = len(bins)
    do_unmerge = (bpe_unmerge_p > 0.0 and unmerge_tables is not None and rng is not None)
    if do_unmerge:
        split_l, split_r, can_split = unmerge_tables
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
        if do_unmerge:
            ids[b], cat_arr[b], valid_pos[b], score_from[b], seg_rel_pos[b] = _apply_window_consistent_unmerge(
                ids[b], cat_arr[b], valid_pos[b], score_from[b], seg_rel_pos[b],
                T, split_l, split_r, can_split, bpe_unmerge_p, bpe_unmerge_rec, rng,
            )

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

    # Guaranteed scrolled-out causal orphan: nearest prior 2-gram dist >= ORPHAN_DIST_THRESH[hi1] >= j1 -> pq < a_lo!
    is_copy1 = m1 & (cat1 == 7)
    is_orphan1 = is_copy1 & (hi1 > 0) & (ORPHAN_DIST_THRESH[hi1] >= j1)
    if orphan_scale < 1.0 and is_orphan1.any():
        w1 = np.where(is_orphan1, w1 * float(orphan_scale), w1)
    if copy_safe_conf:
        # Zero-arg Copy-Safe ConfPenalty-CE encoding: cat==7 -> 2.0 (skip ConfPenalty, keep args_nll), cat==6 -> 1.0
        a1 = np.where(is_copy1, 2.0, np.where(m1 & (cat1 == 6), 1.0, 0.0)).astype(np.float32)
    else:
        a1 = np.where(m1 & ((cat1 == 6) | (cat1 == 7)), 1.0, 0.0).astype(np.float32)
    n_orphan1 = int(is_orphan1.sum())
    n_copy1 = int(is_copy1.sum())

    if not compute_mtp2:
        return ids, tgt1, w1, a1, None, None, None, n_orphan1, n_copy1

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
    is_orphan2 = m2 & (cat2 == 7) & (hi2 > 0) & (ORPHAN_DIST_THRESH[hi2] >= j2)
    if orphan_scale < 1.0 and is_orphan2.any():
        w2 = np.where(is_orphan2, w2 * float(orphan_scale), w2)
    a2 = np.where(m2 & ((cat2 == 6) | (cat2 == 7)), 1.0, 0.0).astype(np.float32)
    return ids, tgt1, w1, a1, tgt2, w2, a2, n_orphan1, n_copy1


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
    """Exact byte-weighted `args_bpb` (plus `args_synth` vs `args_copy`) and `all_bpb` across DDP ranks."""
    was_training = model.training
    model.eval()
    args_nll = 0.0
    args_bytes = 0.0
    synth_nll = 0.0
    synth_bytes = 0.0
    copy_nll = 0.0
    copy_bytes = 0.0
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
                is_synth = is_valid & (cat_tgt == 6)
                is_copy = is_valid & (cat_tgt == 7)
                is_args = is_synth | is_copy

                n_pred = pred_h.shape[0]
                for i in range(0, n_pred, ce_chunk):
                    j = min(n_pred, i + ce_chunk)
                    logits = F.linear(pred_h[i:j].float(), W_eval)
                    nll = F.cross_entropy(logits, tgt[i:j], reduction="none")
                    b_len = pb_lens_t[tgt[i:j]]
                    vm = is_valid[i:j]
                    sm = is_synth[i:j]
                    cm = is_copy[i:j]
                    am = is_args[i:j]
                    if vm.any():
                        all_nll += float(nll[vm].sum().item())
                        all_bytes += float(b_len[vm].sum().item())
                    if sm.any():
                        synth_nll += float(nll[sm].sum().item())
                        synth_bytes += float(b_len[sm].sum().item())
                    if cm.any():
                        copy_nll += float(nll[cm].sum().item())
                        copy_bytes += float(b_len[cm].sum().item())
                    if am.any():
                        args_nll += float(nll[am].sum().item())
                        args_bytes += float(b_len[am].sum().item())
                        args_toks += int(am.sum().item())

                n_win_done += 1
                if hi >= L or (max_windows_per_doc > 0 and n_win_done >= max_windows_per_doc):
                    break
                prev_end = hi
                lo += stride

    stats = torch.tensor(
        [args_nll, args_bytes, synth_nll, synth_bytes, copy_nll, copy_bytes, all_nll, all_bytes, float(args_toks)],
        dtype=torch.float64,
        device=device,
    )
    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()

    a_nll, a_b, s_nll, s_b, c_nll, c_b, tot_nll, tot_b, a_toks = [float(x) for x in stats.tolist()]
    ln2 = math.log(2.0)
    return {
        "args_bpb": (a_nll / (ln2 * max(1.0, a_b))) if a_b > 0 else float("nan"),
        "synth_bpb": (s_nll / (ln2 * max(1.0, s_b))) if s_b > 0 else float("nan"),
        "copy_bpb": (c_nll / (ln2 * max(1.0, c_b))) if c_b > 0 else float("nan"),
        "all_bpb": (tot_nll / (ln2 * max(1.0, tot_b))) if tot_b > 0 else float("nan"),
        "args_bytes": a_b,
        "args_toks": int(a_toks),
    }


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


@torch.no_grad()
def collect_member_val_logprobs(
    cfg_path: str,
    w_path: str,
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
    ce_chunk: int = 1024,
    max_windows_per_doc: int = 0,
):
    """Collects exact per-target log_softmax(logits)[tgt] matching `model._M.logits` bit-for-bit on `val_docs`."""
    m = M._load_single_member(cfg_path, w_path, device)
    my_docs = doc_indices[rank::world]
    pb_lens_t = torch.as_tensor(pb_lens, dtype=torch.float32, device=device)

    args_lp_parts = []
    args_b_parts = []
    all_lp_parts = []
    all_b_parts = []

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
                h = m.hidden(ids_t, cu, mx)
                W_m = m.lm_head.weight.to(h.dtype)

                sf = max(1, prev_end - lo)
                pred_h = h[sf - 1:seg_len - 1]
                tgt = ids_t[sf:seg_len]
                cat_tgt = torch.from_numpy(cat_np[sf:seg_len]).to(device=device)
                is_valid = ids_t[sf - 1:seg_len - 1] != eos_id
                is_args = is_valid & ((cat_tgt == 6) | (cat_tgt == 7))

                n_pred = pred_h.shape[0]
                for i in range(0, n_pred, ce_chunk):
                    j = min(n_pred, i + ce_chunk)
                    logits = F.linear(pred_h[i:j], W_m).float()
                    # Exact target log-prob = -F.cross_entropy (identical to F.log_softmax(logits, -1)[tgt])
                    lp_y = -F.cross_entropy(logits, tgt[i:j], reduction="none")
                    b_len = pb_lens_t[tgt[i:j]]
                    vm = is_valid[i:j]
                    am = is_args[i:j]
                    if am.any():
                        args_lp_parts.append(lp_y[am].to("cpu", dtype=torch.float32).numpy())
                        args_b_parts.append(b_len[am].to("cpu", dtype=torch.float32).numpy())
                    if vm.any():
                        all_lp_parts.append(lp_y[vm].to("cpu", dtype=torch.float32).numpy())
                        all_b_parts.append(b_len[vm].to("cpu", dtype=torch.float32).numpy())

                n_win_done += 1
                if hi >= L or (max_windows_per_doc > 0 and n_win_done >= max_windows_per_doc):
                    break
                prev_end = hi
                lo += stride

    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    args_lp = np.concatenate(args_lp_parts) if args_lp_parts else np.zeros(0, dtype=np.float32)
    args_b = np.concatenate(args_b_parts) if args_b_parts else np.zeros(0, dtype=np.float32)
    all_lp = np.concatenate(all_lp_parts) if all_lp_parts else np.zeros(0, dtype=np.float32)
    all_b = np.concatenate(all_b_parts) if all_b_parts else np.zeros(0, dtype=np.float32)
    return args_lp, args_b, all_lp, all_b


def optimize_k2_ensemble_weights(lp0: np.ndarray, lp1: np.ndarray, bytes_arr: np.ndarray):
    """Exact 1D convex log-prob mixture optimization over w0 in [0.00, 1.00] (step 0.025)."""
    tot_b = float(bytes_arr.astype(np.float64).sum())
    if len(lp0) == 0 or tot_b <= 0.0:
        return [0.5, 0.5], {"m0_bpb": float("nan"), "m1_bpb": float("nan"), "ens_50_50_bpb": float("nan"), "ens_opt_bpb": float("nan")}
    ln2_b = math.log(2.0) * tot_b
    a0 = lp0.astype(np.float64)
    a1 = lp1.astype(np.float64)
    m0_bpb = float((-a0.sum()) / ln2_b)
    m1_bpb = float((-a1.sum()) / ln2_b)

    best_w0 = 0.5
    best_bpb = float("inf")
    bpb_50 = float("inf")
    for k in range(41):
        w0 = k / 40.0
        w1 = 1.0 - w0
        if w0 == 0.0:
            mix_lp = a1
        elif w1 == 0.0:
            mix_lp = a0
        else:
            mix_lp = np.logaddexp(a0 + math.log(w0), a1 + math.log(w1))
        bpb = float((-mix_lp.sum()) / ln2_b)
        if k == 20:
            bpb_50 = bpb
        if bpb < best_bpb:
            best_bpb = bpb
            best_w0 = w0

    return [round(best_w0, 4), round(1.0 - best_w0, 4)], {
        "m0_bpb": round(m0_bpb, 6),
        "m1_bpb": round(m1_bpb, 6),
        "ens_50_50_bpb": round(bpb_50, 6),
        "ens_opt_bpb": round(best_bpb, 6),
        "ens_gain_vs_best_single": round(best_bpb - min(m0_bpb, m1_bpb), 6),
    }


def _average_state_dicts(
    snaps: list[dict],
    weights: list[float],
    spherical_2d: bool = False,
    row_spherical_head: bool = False,
    include_embed: bool = False,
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
            elif spherical_2d and acc.ndim == 2 and (include_embed or k != "embed.weight") and min(acc.shape) >= 4:
                target_norm = sum(w * float(s[k].to(device=dev, dtype=torch.float32).norm().item()) for s, w in zip(snaps, wn))
                cur_norm = float(acc.norm().item())
                if cur_norm > 1e-12 and target_norm > 1e-12:
                    acc.mul_(target_norm / cur_norm)
            out[k] = acc.cpu() if dev.type == "cuda" else acc
    return out


def _pema_update_cpu(
    ema_sd: dict | None,
    snap_cpu: dict,
    prev_step: int,
    cur_step: int,
    gamma: float,
) -> dict:
    """Exact continuous-time EDM2 Power-EMA update on CPU FP32 weights: beta_k = (t_{k-1} / t_k)^(gamma + 1)."""
    if ema_sd is None or prev_step <= 0:
        return {k: v.clone() for k, v in snap_cpu.items()}
    if cur_step <= prev_step:
        return ema_sd
    beta = (float(prev_step) / float(cur_step)) ** (float(gamma) + 1.0)
    alpha = max(0.0, min(1.0, 1.0 - beta))
    with torch.no_grad():
        for k, v in snap_cpu.items():
            ema_sd[k].lerp_(v, alpha)
    return ema_sd


def _sphere_retract_state_dict(
    avg_sd: dict,
    ref_sd: dict,
    include_embed: bool = False,
    device: torch.device | None = None,
) -> dict:
    """Retracts 2D matrix norms of a trajectory average (e.g. Power-EMA) onto `ref_sd`'s Frobenius sphere."""
    dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
    out = {}
    with torch.no_grad():
        for k, v in avg_sd.items():
            t = v.to(device=dev, dtype=torch.float32, copy=True)
            if t.ndim == 2 and (include_embed or k != "embed.weight") and min(t.shape) >= 4:
                rn = float(ref_sd[k].to(device=dev, dtype=torch.float32).norm().item())
                cn = float(t.norm().item())
                if cn > 1e-12 and rn > 1e-12:
                    t.mul_(rn / cn)
            out[k] = t.cpu() if dev.type == "cuda" else t
    return out


def _lr_schedule(progress: float, warmup_frac: float, cooldown_frac: float, anneal_min: float) -> float:
    """WSD with 1-sqrt cooldown (Haegele et al. 2024): aligns low-LR basin cleanly with SWA window [0.78..1.00]."""
    p = max(0.0, min(1.0, float(progress)))
    if warmup_frac > 0.0 and p < warmup_frac:
        return max(1e-3, p / warmup_frac)
    cd_start = max(warmup_frac, 1.0 - cooldown_frac)
    if p <= cd_start or cooldown_frac <= 0.0:
        return 1.0
    t = min(1.0, (p - cd_start) / max(1e-6, 1.0 - cd_start))
    return anneal_min + (1.0 - anneal_min) * (1.0 - math.sqrt(t))


def _dropout_scale(progress: float, anneal_tail: float = 0.15) -> float:
    if anneal_tail <= 0.0:
        return 1.0
    start = 1.0 - anneal_tail
    if progress <= start:
        return 1.0
    return max(0.0, 1.0 - (progress - start) / anneal_tail)


def _conf_beta_schedule(progress: float, beta_max: float, anneal_start: float = 0.55, anneal_end: float = 0.76) -> float:
    """Reverse-KL ConfPenalty-CE schedule: flat `beta_max` until `anneal_start`, linearly annealed to 0 before SWA."""
    if beta_max <= 0.0:
        return 0.0
    if progress <= anneal_start:
        return float(beta_max)
    if progress >= anneal_end:
        return 0.0
    return float(beta_max) * (1.0 - (progress - anneal_start) / max(1e-6, anneal_end - anneal_start))


def _sand_strength_schedule(progress: float, start_frac: float = 0.15, end_frac: float = 0.88) -> float:
    """Trapezoidal Repo-SAND schedule: off during warmup, active mid-run, annealed to 0 before SWA."""
    if progress < start_frac or progress >= end_frac:
        return 0.0
    ramp_end = max(start_frac + 1e-4, end_frac - 0.12)
    if progress <= ramp_end:
        return 1.0
    return max(0.0, 1.0 - (progress - ramp_end) / max(1e-6, end_frac - ramp_end))


def _bpe_unmerge_schedule(progress: float, p_max: float, anneal_start: float = 0.68, anneal_end: float = 0.80) -> float:
    """Window-Consistent BPE-Unmerge schedule: flat `p_max` early/mid-run, annealed to 0 before SWA for canonical BPE."""
    if p_max <= 0.0:
        return 0.0
    if progress <= anneal_start:
        return float(p_max)
    if progress >= anneal_end:
        return 0.0
    return float(p_max) * (1.0 - (progress - anneal_start) / max(1e-6, anneal_end - anneal_start))


def _wsd_lr_integral(p: float, warmup_frac: float, cooldown_frac: float, anneal_min: float) -> float:
    """Exact closed-form integral F(p) = int_0^p _lr_schedule(u) du for 1-sqrt(t) WSD."""
    u = max(0.0, min(1.0, float(p)))
    w = max(0.0, float(warmup_frac))
    cd = max(0.0, float(cooldown_frac))
    cd_start = max(w, 1.0 - cd)
    acc = 0.0
    if w > 0.0:
        u1 = min(u, w)
        acc += 0.5 * (u1 * u1) / w
        if u <= w:
            return acc
    if u <= cd_start or cd <= 0.0:
        return acc + max(0.0, u - w)
    acc += max(0.0, cd_start - w)
    span = max(1e-6, 1.0 - cd_start)
    t = min(1.0, (u - cd_start) / span)
    acc += span * (anneal_min * t + (1.0 - anneal_min) * (t - (2.0 / 3.0) * (t ** 1.5)))
    return acc


def _fball_scale_schedule(progress: float, final_scale: float, warmup_frac: float, cooldown_frac: float, anneal_min: float) -> float:
    """Throughput/budget-invariant LR-Integral Contracting Frobenius Ball radius scale (credit sr-33 & sr-57)."""
    fs = float(final_scale)
    if fs >= 1.0 or fs <= 0.0:
        return 1.0
    tot = _wsd_lr_integral(1.0, warmup_frac, cooldown_frac, anneal_min)
    if tot <= 1e-12:
        return 1.0
    frac = _wsd_lr_integral(progress, warmup_frac, cooldown_frac, anneal_min) / tot
    return fs ** max(0.0, min(1.0, frac))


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
            None, None, None, None, 0.0, True, 0.0, None,
        )
        if use_mtp2:
            h2 = model.mtp2_hidden(h)
            loss2 = FusedDenseBF16CE.apply(
                h2, opt.head_bf16, tgt1, w1, a1, w_mean1, None, 1.0, ce_ws,
                None, None, None, None, 0.0, False, 0.0, None,
            )
            loss = loss + 0.20 * loss2
        loss.backward()
        torch.cuda.synchronize(device)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        ok_local = 1 if peak_gb <= vram_cap_gb else 0
    except torch.cuda.OutOfMemoryError:
        ok_local = 0
    finally:
        opt.zero_grad()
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


# ---------------------------------------------------------------------------
# Group B [B][15m-sub10] Fast-Proxy Defaults (1-line diff per paired ablation arm!)
# ---------------------------------------------------------------------------
DEFAULT_BUDGET_S = 835.0
DEFAULT_SAVE_MARGIN_S = 50.0
DEFAULT_N_MEMBERS = 1
DEFAULT_SUB10_PROXY = 1
DEFAULT_VAL_DOCS = 32
DEFAULT_PROBE_EVERY = 400
DEFAULT_SWA_MAX = 8
DEFAULT_BETA_CONF = 0.08
DEFAULT_BPE_UNMERGE_P = 0.10
DEFAULT_MUON_SW_WD = 0.0
DEFAULT_FBALL_FINAL_SCALE = 0.85
DEFAULT_STOCH_LOOP_P = 0.0
DEFAULT_SAND_SCOPE = "none"
DEFAULT_MACRO_TOK = 2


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
    return float(DEFAULT_BUDGET_S)


def parse_args():
    p = argparse.ArgumentParser(description="Group B Pure-Static Inkling-2 Anti-Memorization Trainer")
    p.add_argument("--data", type=str, required=True, help="Data root containing train/ (Spec 8.1)")
    p.add_argument("--out", type=str, required=True, help="Output directory for artifacts (Spec 8.1)")
    p.add_argument("--budget", type=float, default=_default_budget_from_json())
    p.add_argument("--seed", type=int, default=0)

    # Ensemble configuration (default K=2: Wide12-D1280-24v + Deep24-D896-48v; K=1 for 15m screens)
    p.add_argument("--n_members", type=int, default=DEFAULT_N_MEMBERS, choices=[1, 2])
    p.add_argument("--members_json", type=str, default="", help="Optional JSON list overriding DEFAULT_MEMBER_SPECS")

    # Shared tokenizer / context / curriculum settings
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--macro_tok", type=int, default=DEFAULT_MACRO_TOK, choices=[0, 1, 2], help="Train-only lossless scaffold-macro tokenizer level (0=off, 1=sys_body, 2=sys_body+bracketed)")
    p.add_argument("--sliding_window", type=int, default=1024)
    p.add_argument("--rel_extent", type=int, default=1024)
    p.add_argument("--seq_len", type=int, default=32768)
    p.add_argument("--stage1_seq", type=int, default=16384)
    p.add_argument("--stage1_bs", type=int, default=2)
    p.add_argument("--stage2_bs", type=int, default=1)
    p.add_argument("--stage1_frac", type=float, default=0.32)
    p.add_argument("--ctx_warmup", type=int, default=1024)
    p.add_argument("--checkpoint_loop", type=str, default="auto", choices=["auto", "true", "false"])

    # Group A/B/D toggles & hyperparams
    p.add_argument("--no_surface_emb", action="store_true")
    p.add_argument("--no_mtp2", action="store_true")
    p.add_argument("--mtp2_weight", type=float, default=0.20)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--ce_chunk", type=int, default=8192)

    p.add_argument("--beta_conf", type=float, default=DEFAULT_BETA_CONF, help="Reverse-KL ConfPenalty-CE coefficient (annealed to 0 before SWA)")
    p.add_argument("--beta_conf_start", type=float, default=0.58)
    p.add_argument("--beta_conf_end", type=float, default=0.78)
    p.add_argument("--no_copy_safe_conf", action="store_true", help="Disable Copy-Safe (cat!=7) masking on ConfPenalty-CE")
    p.add_argument("--sand_scope", type=str, default=DEFAULT_SAND_SCOPE, choices=["none", "lex", "head", "emb"], help="Uninflated Post-AdamH/AdamW Target-Masked Repo-SAND scope")
    p.add_argument("--sand_start_frac", type=float, default=0.15)
    p.add_argument("--sand_end_frac", type=float, default=0.88)
    p.add_argument("--sand_gamma", type=float, default=1.0)
    p.add_argument("--sand_floor", type=float, default=0.15)
    p.add_argument("--muon_sw_wd", type=float, default=DEFAULT_MUON_SW_WD, help="Step-based Contracting Frobenius Ball Muon-SW WD (0.0 = off)")
    p.add_argument("--fball_final_scale", type=float, default=DEFAULT_FBALL_FINAL_SCALE, help="LR-Integral Contracting Frobenius Ball final radius scale (sr-33/sr-57; 1.0 = exact sphere)")
    p.add_argument("--stoch_loop_p", type=float, default=DEFAULT_STOCH_LOOP_P, help="DDP-synced Stochastic Loop Depth prob of running (loop_passes-1) passes before cooldown (0.0 = off)")
    p.add_argument("--stoch_loop_end", type=float, default=0.72, help="Progress fraction after which Stochastic Loop Depth locks to full loop_passes")
    p.add_argument("--bpe_unmerge_p", type=float, default=DEFAULT_BPE_UNMERGE_P, help="Window-Consistent Copy-Preserving BPE-Unmerge prob (0.0 = off)")
    p.add_argument("--bpe_unmerge_rec", type=int, default=2, help="Window-Consistent BPE-Unmerge recursion depth")
    p.add_argument("--bpe_unmerge_start", type=float, default=0.68)
    p.add_argument("--bpe_unmerge_end", type=float, default=0.80)
    p.add_argument("--orphan_scale", type=float, default=0.25, help="Loss weight multiplier on guaranteed causal orphans")

    p.add_argument("--wd_emb", type=float, default=0.05)
    p.add_argument("--sub10_proxy", type=int, default=DEFAULT_SUB10_PROXY, help="ASSIGNMENTS.md [B][15m-sub10]: train strictly on sha1(repo_key).endswith('0') subset; val from disjoint non-sub10 repos")
    p.add_argument("--warmup_frac", type=float, default=0.035)
    p.add_argument("--cooldown_frac", type=float, default=0.28)
    p.add_argument("--anneal_min", type=float, default=0.015)
    p.add_argument("--drop_emb", type=float, default=0.04)
    p.add_argument("--drop_mlp", type=float, default=0.04)
    p.add_argument("--drop_head", type=float, default=0.04)
    p.add_argument("--drop_anneal_tail", type=float, default=0.16)

    # Data & eval settings
    p.add_argument("--fit_docs", type=int, default=2800)
    p.add_argument("--fit_max_mb", type=float, default=48.0)
    p.add_argument("--meta_timeout_s", type=float, default=360.0)
    p.add_argument("--max_docs", type=int, default=0, help="Debug cap on retokenized docs (0 = full corpus)")
    p.add_argument("--val_docs", type=int, default=DEFAULT_VAL_DOCS)
    p.add_argument("--val_max_windows", type=int, default=0, help="Debug cap on eval windows/doc (0 = full doc)")
    p.add_argument("--probe_every", type=int, default=DEFAULT_PROBE_EVERY)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--swa_start_frac", type=float, default=0.78)
    p.add_argument("--swa_max", type=int, default=DEFAULT_SWA_MAX)
    p.add_argument("--save_margin", type=float, default=DEFAULT_SAVE_MARGIN_S)
    p.add_argument("--member_swa_margin", type=float, default=45.0)
    p.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    return p.parse_args()


def train_single_member(
    mi: int,
    n_members: int,
    spec: dict,
    member_train_deadline: float,
    t_wall0: float,
    args,
    ctok: CopyTikTok,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    p1_inc: np.ndarray,
    p2_inc: np.ndarray,
    repo_ids: np.ndarray,
    sess_hashes: np.ndarray,
    val_docs: list[int],
    train_probe_docs: list[int],
    holdout_set: set,
    ce_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    out_dir: str,
    unmerge_tables=None,
):
    """Trains one heterogeneous Inkling-2 member with full Group B/D stack, Dual-SWA, and atomic checkpointing."""
    m_name = str(spec.get("name", f"m{mi}"))
    m_seed = int(args.seed) + int(spec.get("seed_off", mi * 101))
    torch.manual_seed(m_seed + rank)
    np.random.seed(m_seed + rank)
    batch_rng = np.random.default_rng(m_seed * 1009 + rank * 37 + 13)

    resampler_p1 = GoldenEpochResampler(p1_inc, repo_ids, holdout_set, seed=m_seed)
    resampler_p2 = GoldenEpochResampler(p2_inc, repo_ids, holdout_set, seed=m_seed + 10007)

    cfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        hidden=int(spec["hidden"]),
        inter=int(spec["inter"]),
        layers=int(spec["layers"]),
        heads=int(spec["heads"]),
        kv_heads=int(spec["kv_heads"]),
        head_dim=int(spec["head_dim"]),
        loop_start=int(spec["loop_start"]),
        loop_end=int(spec["loop_end"]),
        loop_num_passes=int(spec["loop_passes"]),
        loop_gate_rank=int(spec["loop_gate_rank"]),
        n_layers_per_attn_res_block=int(spec.get("n_layers_per_attn_res_block", 3)),
        sliding_window_size=int(args.sliding_window),
        rel_extent=int(args.rel_extent),
        seq_len=int(args.seq_len),
        checkpoint_loop=(args.checkpoint_loop != "false"),
        checkpoint_all=(args.checkpoint_loop != "false" and int(spec["layers"]) >= 18),
        use_surface_emb=(not args.no_surface_emb),
        use_mtp2=(not args.no_mtp2),
    )

    M.reset_compiled_blocks()
    model = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    model.init_weights(seed=m_seed)
    if cfg["use_surface_emb"]:
        model.attach_surface_rows(ctok)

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
        sand_scope=args.sand_scope,
        muon_sw_wd=args.muon_sw_wd,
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
    pc = model.param_counts()
    if rank == 0:
        ok_ce = verify_dense_bf16_ce(cfg["vocab"], cfg["hidden"], device) if device.type == "cuda" else True
        print(
            f"[m{mi}:{m_name}] params total={pc['total_params']/1e6:.2f}M inf={pc['inference_params']/1e6:.2f}M "
            f"non_emb={pc['non_embed_params']/1e6:.2f}M logical={pc['logical_non_embed_params']/1e6:.2f}M "
            f"muon_mats={len(opt.muon)} (mod {world}={len(opt.muon)%world}) "
            f"n_ar={cfg['n_layers_per_attn_res_block']} surface_emb={model.surface_rows is not None} "
            f"mtp2={cfg['use_mtp2']} beta_conf={args.beta_conf}(cs={not args.no_copy_safe_conf}) "
            f"sand={args.sand_scope} muon_sw_wd={args.muon_sw_wd} fball={args.fball_final_scale} "
            f"sloop={args.stoch_loop_p} unmerge_p={args.bpe_unmerge_p} "
            f"fused_attn={M._HAS_FUSED_ATTN} orphan_scale={args.orphan_scale} ce_ok={ok_ce}",
            flush=True,
        )

    if args.checkpoint_loop == "auto" and device.type == "cuda":
        _auto_check_checkpoint_loop(
            model, opt, ce_ws, args.seq_len, args.stage2_bs, ctok.eos_id,
            device, rank, world, use_ddp, cfg["use_mtp2"], vram_cap_gb=56.0,
        )

    if not args.no_compile and device.type == "cuda":
        M.compile_blocks()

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
            seed=m_seed + 100 * stage + 17 * phase,
        )
        rng_ep = np.random.default_rng((m_seed, 55555, stage, phase, epoch))
        order = rng_ep.permutation(len(bins_all))
        bins_shuf = [bins_all[int(i)] for i in order]
        my_bins = bins_shuf[rank::world]
        if not my_bins:
            my_bins = bins_shuf
        return my_bins, T_now

    my_bins, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
    cur_bs = stage1_bs if cur_stage == 1 else stage2_bs
    bin_cursor = 0

    t_train_start = time.perf_counter()
    train_budget_s = max(10.0, member_train_deadline - t_train_start)

    swa_snaps: list[dict] = []
    swa_steps: list[int] = []
    n_swa_taken = 0
    swa_next_frac = float(args.swa_start_frac)
    swa_interval = (1.0 - float(args.swa_start_frac)) / max(1, int(args.swa_max))

    pema15_sd: dict | None = None
    pema20_sd: dict | None = None
    pema_last_step = 0
    pema_updates = 0
    pema_next_frac = 0.10
    pema_interval = 0.025

    lr_muon_base = float(spec.get("lr_muon", 0.010))
    lr_adam_base = float(spec.get("lr_adam", 0.004))
    lr_head_base = float(spec.get("lr_head", 0.010))

    step = 0
    toks_seen = 0
    t_log0 = time.perf_counter()
    toks_log0 = 0
    loss_ema = None
    orphan_acc = 0
    copy_acc = 0
    args_nll_t = torch.zeros((), dtype=torch.float32, device=device)
    args_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
    probe_history = []
    ctrl_buf = torch.zeros(2, dtype=torch.float64, device=device)
    ctrl_every = 1 if (0 < args.max_steps <= 40) else 4
    progress = 0.0

    model.train()
    while True:
        if step % ctrl_every == 0 or (args.max_steps > 0 and step >= args.max_steps):
            if rank == 0:
                now = time.perf_counter()
                stop_now = (args.max_steps > 0 and step >= args.max_steps) or (now >= member_train_deadline)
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
                    f"[m{mi}:sched] step={step} prog={progress:.3f} -> stage={cur_stage} ({cur_bs}x{cur_T}) "
                    f"phase={cur_phase} my_bins={len(my_bins)}",
                    flush=True,
                )

        if bin_cursor + cur_bs > len(my_bins):
            cur_epoch += 1
            my_bins, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
            bin_cursor = 0

        cd_start = max(args.warmup_frac, 1.0 - args.cooldown_frac)
        if not cfg["use_mtp2"] or args.mtp2_weight <= 0.0:
            mtp_w_cur = 0.0
        elif progress <= cd_start:
            mtp_w_cur = float(args.mtp2_weight)
        else:
            mtp_end = max(cd_start + 1e-4, 0.94)
            mtp_w_cur = float(args.mtp2_weight) * max(0.0, 1.0 - (progress - cd_start) / (mtp_end - cd_start))

        beta_conf_cur = _conf_beta_schedule(progress, args.beta_conf, args.beta_conf_start, args.beta_conf_end)
        sand_lam_cur = (
            _sand_strength_schedule(progress, args.sand_start_frac, args.sand_end_frac)
            if (use_ddp and args.sand_scope != "none") else 0.0
        )
        unmerge_p_cur = _bpe_unmerge_schedule(
            progress, args.bpe_unmerge_p, args.bpe_unmerge_start, args.bpe_unmerge_end
        )

        ids_np, tgt1_np, w1_np, a1_np, tgt2_np, w2_np, a2_np, n_orph, n_cpy = _build_batch_tensors(
            my_bins, bin_cursor, cur_bs, cur_T, toks, cats, offs, ctok.eos_id, w_cat_lut,
            mtp_w_cur > 0.0, orphan_scale=args.orphan_scale,
            copy_safe_conf=(not args.no_copy_safe_conf),
            unmerge_tables=unmerge_tables,
            bpe_unmerge_p=unmerge_p_cur,
            bpe_unmerge_rec=args.bpe_unmerge_rec,
            rng=batch_rng,
        )
        bin_cursor += cur_bs
        orphan_acc += n_orph
        copy_acc += n_cpy

        ids_2d = torch.from_numpy(ids_np).to(device=device, dtype=torch.long, non_blocking=True)
        tgt1 = torch.from_numpy(tgt1_np.reshape(-1)).to(device=device, dtype=torch.long, non_blocking=True)
        w1 = torch.from_numpy(w1_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
        a1 = torch.from_numpy(a1_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)

        w_mean1 = w1.sum()
        w_work1 = dist.all_reduce(w_mean1, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        if mtp_w_cur > 0.0:
            tgt2 = torch.from_numpy(tgt2_np.reshape(-1)).to(device=device, dtype=torch.long, non_blocking=True)
            w2 = torch.from_numpy(w2_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
            a2 = torch.from_numpy(a2_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
            w_mean2 = w2.sum()
            w_work2 = dist.all_reduce(w_mean2, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        d_sc = _dropout_scale(progress, args.drop_anneal_tail)
        model.set_dropout(args.drop_emb * d_sc, args.drop_mlp * d_sc, args.drop_head * d_sc)

        opt.zero_grad()
        cu, mx = M.doc_boundaries(ids_2d, eos_id=ctok.eos_id)
        n_passes_cur = cfg["loop_num_passes"]
        if args.stoch_loop_p > 0.0 and n_passes_cur > 2 and progress < args.stoch_loop_end:
            # Stateless rank-identical hash of (m_seed, step) so all DDP ranks execute the exact same pass count.
            u_loop = (((step + 1) * 2654435761 ^ (m_seed * 40503 + 1013904223)) & 0xFFFFFFFF) / 4294967296.0
            if u_loop < args.stoch_loop_p:
                n_passes_cur = n_passes_cur - 1
        h_main = model.hidden(ids_2d.reshape(-1), cu, mx, num_passes=n_passes_cur)

        head_works = []
        args_stats = [None, None]
        sand_s_sh = opt.sand_head_s_sh if (sand_lam_cur > 0.0 and opt.sand_use_head) else None
        loss_main = FusedDenseBF16CE.apply(
            h_main, opt.head_bf16, tgt1, w1, a1,
            w_mean1, w_work1, 1.0, ce_ws,
            opt.g_head_sh, head_works, args_stats,
            None, 0.0, True, beta_conf_cur, sand_s_sh,
        )
        if mtp_w_cur > 0.0:
            h_mtp = model.mtp2_hidden(h_main)
            loss_mtp = FusedDenseBF16CE.apply(
                h_mtp, opt.head_bf16, tgt2, w2, a2,
                w_mean2, w_work2, 1.0, ce_ws,
                None, None, None,
                None, 0.0, False, 0.0, None,
            )
            loss = loss_main + mtp_w_cur * loss_mtp
        else:
            loss = loss_main

        loss.backward()

        lr_mult = _lr_schedule(progress, args.warmup_frac, args.cooldown_frac, args.anneal_min)
        fball_scale_cur = _fball_scale_schedule(
            progress, args.fball_final_scale, args.warmup_frac, args.cooldown_frac, args.anneal_min
        )
        wd_emb_scale_cur = max(0.0, 1.0 - progress / max(1e-6, args.swa_start_frac)) if args.swa_start_frac > 0.0 else 1.0
        opt.step(
            lr_muon=lr_muon_base * lr_mult,
            lr_adam=lr_adam_base * lr_mult,
            head_works=head_works,
            lr_head=lr_head_base * lr_mult,
            ce_ws=ce_ws,
            sand_strength=sand_lam_cur,
            sand_gamma=args.sand_gamma,
            sand_floor=args.sand_floor,
            lr_mult=lr_mult,
            fball_scale=fball_scale_cur,
            wd_emb_scale=wd_emb_scale_cur,
        )

        step += 1
        toks_seen += cur_bs * cur_T * world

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
                orph_pct = 100.0 * orphan_acc / max(1, copy_acc)
                orphan_acc = 0
                copy_acc = 0
                elapsed_s = time.perf_counter() - t_wall0
                print(
                    f"[m{mi} step {step:5d}] t={elapsed_s:7.1f}s prog={progress:.3f} stg={cur_stage} ph={cur_phase} "
                    f"ep={cur_epoch} lr={lr_mult:.3f} bc={beta_conf_cur:.3f} orph={orph_pct:.1f}% "
                    f"loss={lv:.4f} ema={loss_ema:.4f} args_nats={a_nats:.4f} ktok/s={ktok_s:.1f} toks={toks_seen/1e9:.3f}B",
                    flush=True,
                )
                t_log0 = time.perf_counter()
                toks_log0 = toks_seen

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
                    "val_synth_bpb": round(v_res["synth_bpb"], 5),
                    "val_copy_bpb": round(v_res["copy_bpb"], 5),
                    "train_res1_args_bpb": round(t_res["args_bpb"], 5),
                    "mem_gap": round(gap, 5),
                    "val_all_bpb": round(v_res["all_bpb"], 5),
                }
                probe_history.append(rec)
                print(
                    f"[m{mi}:probe step={step}] val_args={v_res['args_bpb']:.5f} "
                    f"(synth={v_res['synth_bpb']:.5f} copy={v_res['copy_bpb']:.5f}) "
                    f"train_args={t_res['args_bpb']:.5f} gap={gap:+.5f}",
                    flush=True,
                )

        need_swa = (n_swa_taken < args.swa_max) and (progress >= swa_next_frac)
        need_pema = progress >= pema_next_frac
        if need_swa or need_pema:
            opt.gather_fp32_master_to_rank0()
            if rank == 0:
                snap_cpu = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.export_inference_state_dict().items()}
                if need_pema:
                    pema15_sd = _pema_update_cpu(pema15_sd, snap_cpu, pema_last_step, step, gamma=2.84)
                    pema20_sd = _pema_update_cpu(pema20_sd, snap_cpu, pema_last_step, step, gamma=1.94)
                    pema_last_step = step
                    pema_updates += 1
                if need_swa:
                    swa_snaps.append(snap_cpu)
                    swa_steps.append(step)
                    print(f"[m{mi}:swa] captured snap #{len(swa_snaps)} at step={step} prog={progress:.3f}", flush=True)
            if need_swa:
                n_swa_taken += 1
                swa_next_frac += swa_interval
            if need_pema:
                pema_next_frac = max(pema_next_frac + pema_interval, progress + 1e-6)

    # Dual-Window Linear / Spherical / RowGeo SWA + EDM2 Power-EMA Selection on unseen-repo val_res1
    opt.gather_fp32_master_to_rank0()
    if rank == 0:
        last_snap = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.export_inference_state_dict().items()}
        if step > pema_last_step:
            pema15_sd = _pema_update_cpu(pema15_sd, last_snap, pema_last_step, step, gamma=2.84)
            pema20_sd = _pema_update_cpu(pema20_sd, last_snap, pema_last_step, step, gamma=1.94)
            pema_last_step = step
            pema_updates += 1
        if not swa_snaps or swa_steps[-1] != step:
            swa_snaps.append(last_snap)
            swa_steps.append(step)

    # Release training model & optimizer before GPU-accelerated SWA & eval model (saves ~20 GB VRAM)
    del model, opt, ce_ws
    gc.collect()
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
            candidates.append(("rec_all", _average_state_dicts(swa_snaps, w_rec, spherical_2d=True, device=device)))
            candidates.append(
                ("sph_all_rec", _average_state_dicts(swa_snaps, w_rec, spherical_2d=True, include_embed=True, device=device))
            )
            candidates.append(
                ("rowgeo_rec", _average_state_dicts(swa_snaps, w_rec, spherical_2d=True, row_spherical_head=True, device=device))
            )
        if pema_updates >= 2 and pema15_sd is not None and pema20_sd is not None:
            candidates.append(("pema_015", pema15_sd))
            candidates.append(("sph_pema15", _sphere_retract_state_dict(pema15_sd, last_snap, include_embed=False, device=device)))
            candidates.append(("pema_020", pema20_sd))
            candidates.append(("sph_pema20", _sphere_retract_state_dict(pema20_sd, last_snap, include_embed=False, device=device)))
            pema15_sd = None
            pema20_sd = None
    else:
        candidates = []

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
                    print(
                        f"[m{mi}:swa-eval] {cname:10s} val_args={bpb_c:.5f} "
                        f"(synth={res['synth_bpb']:.5f} copy={res['copy_bpb']:.5f}) all={res['all_bpb']:.5f}",
                        flush=True,
                    )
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
                    f"[m{mi}:temp-calib] best_tau={best_tau:.3f} val_args: {bpb_t1:.5f} -> {bpb_tbest:.5f} "
                    f"(delta={bpb_tbest - bpb_t1:+.5f})",
                    flush=True,
                )

            del eval_m
            if device.type == "cuda":
                torch.cuda.empty_cache()

    save_cfg = dict(cfg, use_surface_emb=False, use_mtp2=False)
    cfg_rel = "config.json" if n_members == 1 else f"m{mi}_config.json"
    w_rel = "weights.pt" if n_members == 1 else f"m{mi}_weights.pt"

    if rank == 0:
        _atomic_json_save(save_cfg, os.path.join(out_dir, cfg_rel))
        _atomic_torch_save(best_sd, os.path.join(out_dir, w_rel))
        if n_members > 1 and mi == 0:
            # Immediate safety fallback so out_dir is always a valid scoreable artifact after Member 0
            _atomic_json_save(
                {"context": int(args.seq_len), "members": [{"name": m_name, "config": cfg_rel, "weights": w_rel, "weight": 1.0}]},
                os.path.join(out_dir, "models.json"),
            )

    del swa_snaps, candidates, best_sd
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if use_ddp:
        dist.barrier()

    return {
        "member_idx": mi,
        "name": m_name,
        "config_file": cfg_rel,
        "weights_file": w_rel,
        "steps": int(step),
        "toks_seen": int(toks_seen),
        "train_wall_s": round(time.perf_counter() - t_train_start, 2),
        "best_swa": best_name,
        "best_tau": round(float(best_tau), 4),
        "best_val_res1_args_bpb": round(best_bpb, 6) if math.isfinite(best_bpb) else None,
        "swa_results": swa_results,
        "swa_steps": swa_steps,
        "probe_history": probe_history,
        "config": save_cfg,
        "param_counts": pc,
    }


def main():
    t_wall0 = time.perf_counter()
    args = parse_args()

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

    if args.members_json:
        specs = json.loads(args.members_json)
    else:
        specs = [dict(s) for s in DEFAULT_MEMBER_SPECS[:args.n_members]]
    n_members = len(specs)

    train_dir = os.path.join(args.data, "train") if os.path.isdir(os.path.join(args.data, "train")) else args.data
    out_dir = args.out
    ce_chunk = int(args.ce_chunk) if device.type == "cuda" else min(int(args.ce_chunk), 1024)

    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    retok_tmp_dir = None
    meta_scanner = None
    try:
        # --------------------------------------------------------- 1. Shared Setup (runs ONCE across K=2 members!)
        src_toks, src_offs = load_source_tokens(train_dir)
        src_tok_path = find_source_tokenizer(train_dir)
        src_dec = SourceDecoder(src_tok_path)

        if rank == 0:
            meta_scanner = AsyncMetadataScanner(train_dir, expected_n=len(src_offs), timeout_s=args.meta_timeout_s)
            print(
                f"[init] rank={rank}/{world} dev={device} budget={args.budget:.0f}s K={n_members} "
                f"src_docs={len(src_offs)} src_toks={len(src_toks)/1e9:.3f}B",
                flush=True,
            )

        tok_path = os.path.join(out_dir, "copy_tiktok.json")
        sub10_doc_indices = None
        if rank == 0:
            excl_tok_set = None
            if getattr(args, "sub10_proxy", False) and meta_scanner is not None:
                raw_m_pre, _, _ = meta_scanner.join()
                if raw_m_pre is not None and len(raw_m_pre[1]) == len(src_offs):
                    repos_all = raw_m_pre[1]
                    sub10_src_mask = np.array(
                        [bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0") for rk in repos_all],
                        dtype=bool,
                    )
                    sub10_idx = np.flatnonzero(sub10_src_mask)
                    if len(sub10_idx) >= 16:
                        non_sub10_idx = np.flatnonzero(~sub10_src_mask)
                        excl_tok_set = set(int(x) for x in non_sub10_idx)
                        k_val_pool = min(len(non_sub10_idx), max(96, int(args.val_docs) * 3))
                        rng_v = np.random.default_rng((args.seed, 10101))
                        perm_ns = non_sub10_idx[rng_v.permutation(len(non_sub10_idx))]
                        res_all_pre = raw_m_pre[0]
                        val_src_pick = []
                        seen_r = set()
                        for only_res1 in (True, False):
                            for di in perm_ns:
                                if only_res1 and (int(res_all_pre[int(di)]) != 1 or int(src_offs[int(di), 1] - src_offs[int(di), 0]) < 2048):
                                    continue
                                rk = repos_all[int(di)]
                                if rk and rk not in seen_r:
                                    seen_r.add(rk)
                                    val_src_pick.append(int(di))
                                    if len(val_src_pick) >= k_val_pool:
                                        break
                            if len(val_src_pick) >= k_val_pool:
                                break
                        if args.max_docs > 0 and len(sub10_idx) > args.max_docs:
                            sub10_idx = sub10_idx[np.linspace(0, len(sub10_idx) - 1, args.max_docs, dtype=np.int64)]
                        if val_src_pick:
                            sub10_doc_indices = np.sort(
                                np.concatenate([sub10_idx, np.array(val_src_pick, dtype=np.int64)])
                            )
                        else:
                            sub10_doc_indices = np.sort(sub10_idx)
            t_fit0 = time.perf_counter()
            ctok = fit_copy_tokenizer(
                src_toks=src_toks,
                src_offs=src_offs,
                src_dec=src_dec,
                target_vocab=args.vocab,
                fit_docs=args.fit_docs,
                seed=args.seed,
                pat_str=ISO_HOMO_COPY_BPE_PAT,
                exclude_src_set=excl_tok_set,
                max_mb=args.fit_max_mb,
                macro_tok=args.macro_tok,
            )
            ctok.save(tok_path)
            print(
                f"[tok] fitted IsoHomoCopyTikTok vocab={ctok.vocab_size} bos={ctok.bos_id} "
                f"eos={ctok.eos_id} macro_tok={args.macro_tok}(sys={len(ctok.system_bodies)},spec={len(ctok.special_tokens)}) "
                f"in {time.perf_counter() - t_fit0:.2f}s",
                flush=True,
            )
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = CopyTikTok.load(tok_path)
        unmerge_tables = build_bpe_unmerge_tables(ctok) if args.bpe_unmerge_p > 0.0 else None
        if rank == 0 and unmerge_tables is not None:
            print(
                f"[tok] built byte-exact BPE unmerge tables: splittable={int(unmerge_tables[2].sum())}/{ctok.vocab_size} "
                f"(p={args.bpe_unmerge_p}, rec={args.bpe_unmerge_rec})",
                flush=True,
            )

        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks=src_toks,
            src_offs=src_offs,
            src_dec=src_dec,
            ctok=ctok,
            out_dir=out_dir,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            retok_max_s=600.0,
            max_docs_override=args.max_docs,
            doc_indices_override=sub10_doc_indices,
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
            sub10_mask = None
            if getattr(args, "sub10_proxy", False) and meta is not None:
                repos_m = meta[1]
                sub10_mask = np.array(
                    [bool(rk) and hashlib.sha1(rk.encode("utf-8")).hexdigest().endswith("0") for rk in repos_m],
                    dtype=bool,
                )
                if int(sub10_mask.sum()) < 16:
                    sub10_mask = None

            if sub10_mask is not None:
                # Strictly disjoint unseen-repo holdout from non-sub10 repos!
                res_m, repos_m, insts_m, langs_m, srcs_m = meta
                val_meta = (
                    np.where(sub10_mask, -1, res_m),
                    ["" if sub10_mask[i] else repos_m[i] for i in range(len(repos_m))],
                    insts_m, langs_m, srcs_m,
                )
                val_docs = pick_unseen_holdout_docs(offs, val_meta, prompt_hashes, args.val_docs, args.seed, args.seq_len)
                val_docs = [i for i in val_docs if not sub10_mask[i]]
                # Matched train probe strictly from sub10 training repos!
                tr_meta = (
                    np.where(sub10_mask, res_m, -1),
                    [repos_m[i] if sub10_mask[i] else "" for i in range(len(repos_m))],
                    insts_m, langs_m, srcs_m,
                )
                train_probe_docs = pick_matched_train_probe_docs(
                    offs, tr_meta, val_docs, min(32, max(1, len(val_docs))), args.seed, args.seq_len
                )
                train_probe_docs = [i for i in train_probe_docs if sub10_mask[i]]
            else:
                val_docs = pick_unseen_holdout_docs(offs, meta, prompt_hashes, args.val_docs, args.seed, args.seq_len)
                train_probe_docs = pick_matched_train_probe_docs(
                    offs, meta, val_docs, min(32, len(val_docs)), args.seed, args.seq_len
                )
            holdout_set = set(val_docs)
            if sub10_mask is not None:
                excl_set = holdout_set | {i for i in range(len(offs)) if not sub10_mask[i]}
            else:
                excl_set = holdout_set

            p1_inc, repo_ids, p1_stats = compute_selection_plan(
                offs, meta, prompt_hashes, excl_set, args.seq_len,
                one_win_per_sess=False, tier_a_frac=1.0, repo_alpha=0.25, res0_rel=0.80, dup_rel=0.35,
            )
            p2_inc, _, p2_stats = compute_selection_plan(
                offs, meta, prompt_hashes, excl_set, args.seq_len,
                one_win_per_sess=False, tier_a_frac=0.72, repo_alpha=0.25, res0_rel=0.30, dup_rel=0.25,
            )
            if sub10_mask is not None:
                p1_inc = np.where(sub10_mask, p1_inc, 0.0).astype(np.float32)
                p2_inc = np.where(sub10_mask, p2_inc, 0.0).astype(np.float32)
                sub10_toks_m = float((offs[sub10_mask, 1] - offs[sub10_mask, 0]).sum()) / 1e6
                print(
                    f"[sub10] ACTIVE: sha1(repo_key).endswith('0') docs={int(sub10_mask.sum())}/{len(offs)} "
                    f"({sub10_toks_m:.1f}M toks) val_non_sub10={len(val_docs)} tr_sub10={len(train_probe_docs)}",
                    flush=True,
                )
            plan_obj = (p1_inc, p2_inc, repo_ids, sess_hashes, val_docs, train_probe_docs, excl_set)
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
        p1_inc, p2_inc, repo_ids, sess_hashes, val_docs, train_probe_docs, excl_set = plan_obj
        holdout_set = excl_set

        # --------------------------------------------------------- 2. Train K Heterogeneous Pure-Native Inkling-2 Members
        final_train_deadline = t_wall0 + max(20.0, float(args.budget) - float(args.save_margin))
        member_summaries = []
        fracs = [float(s.get("time_frac", 1.0)) for s in specs]

        for mi, spec in enumerate(specs):
            now = time.perf_counter()
            rem_s = max(10.0, final_train_deadline - now)
            rem_frac_sum = sum(fracs[mi:])
            my_share = fracs[mi] / max(1e-6, rem_frac_sum)
            if mi < n_members - 1:
                m_deadline = now + max(10.0, rem_s * my_share - float(args.member_swa_margin))
            else:
                m_deadline = final_train_deadline

            if use_ddp:
                dl_t = torch.tensor([m_deadline], dtype=torch.float64, device=device)
                dist.broadcast(dl_t, src=0)
                m_deadline = float(dl_t.item())

            if rank == 0:
                print(
                    f"\n==================== MEMBER {mi}/{n_members}: {spec.get('name', f'm{mi}')} "
                    f"(alloc={max(0.0, m_deadline - time.perf_counter()):.0f}s) ====================",
                    flush=True,
                )

            msum = train_single_member(
                mi=mi,
                n_members=n_members,
                spec=spec,
                member_train_deadline=m_deadline,
                t_wall0=t_wall0,
                args=args,
                ctok=ctok,
                toks=toks,
                cats=cats,
                offs=offs,
                p1_inc=p1_inc,
                p2_inc=p2_inc,
                repo_ids=repo_ids,
                sess_hashes=sess_hashes,
                val_docs=val_docs,
                train_probe_docs=train_probe_docs,
                holdout_set=holdout_set,
                ce_chunk=ce_chunk,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                out_dir=out_dir,
                unmerge_tables=unmerge_tables,
            )
            member_summaries.append(msum)

        # --------------------------------------------------------- 3. Exact 1D Convex Ensemble Weighting -> models.json
        ens_weights = [1.0 / n_members] * n_members
        ens_stats = {}

        if n_members >= 2 and val_docs:
            per_m_args_lp = []
            per_m_all_lp = []
            args_b_ref = None
            all_b_ref = None
            for mi in range(n_members):
                cfg_p = os.path.join(out_dir, member_summaries[mi]["config_file"])
                w_p = os.path.join(out_dir, member_summaries[mi]["weights_file"])
                a_lp, a_b, t_lp, t_b = collect_member_val_logprobs(
                    cfg_p, w_p, val_docs, offs, toks, cats, ctok.pb_lens,
                    ctok.eos_id, args.seq_len, device, rank, world, ce_chunk, args.val_max_windows,
                )
                if use_ddp:
                    g_alp = [None] * world
                    g_ab = [None] * world
                    g_tlp = [None] * world
                    g_tb = [None] * world
                    dist.all_gather_object(g_alp, a_lp)
                    dist.all_gather_object(g_ab, a_b)
                    dist.all_gather_object(g_tlp, t_lp)
                    dist.all_gather_object(g_tb, t_b)
                    if rank == 0:
                        a_lp = np.concatenate(g_alp) if any(len(x) > 0 for x in g_alp) else np.zeros(0, dtype=np.float32)
                        a_b = np.concatenate(g_ab) if any(len(x) > 0 for x in g_ab) else np.zeros(0, dtype=np.float32)
                        t_lp = np.concatenate(g_tlp) if any(len(x) > 0 for x in g_tlp) else np.zeros(0, dtype=np.float32)
                        t_b = np.concatenate(g_tb) if any(len(x) > 0 for x in g_tb) else np.zeros(0, dtype=np.float32)
                if rank == 0:
                    per_m_args_lp.append(a_lp)
                    per_m_all_lp.append(t_lp)
                    if args_b_ref is None:
                        args_b_ref = a_b
                        all_b_ref = t_b

            if rank == 0 and n_members == 2:
                if len(per_m_args_lp[0]) > 0 and float(args_b_ref.sum()) > 0:
                    ens_weights, ens_stats = optimize_k2_ensemble_weights(
                        per_m_args_lp[0], per_m_args_lp[1], args_b_ref
                    )
                    ens_stats["metric"] = "val_res1_args_bpb"
                else:
                    ens_weights, ens_stats = optimize_k2_ensemble_weights(
                        per_m_all_lp[0], per_m_all_lp[1], all_b_ref
                    )
                    ens_stats["metric"] = "val_res1_all_bpb"
                print(
                    f"[ensemble] opt_weights={ens_weights} m0={ens_stats['m0_bpb']:.5f} m1={ens_stats['m1_bpb']:.5f} "
                    f"ens50={ens_stats['ens_50_50_bpb']:.5f} ens_opt={ens_stats['ens_opt_bpb']:.5f} "
                    f"gain={ens_stats.get('ens_gain_vs_best_single', 0.0):+.5f}",
                    flush=True,
                )

        if rank == 0:
            if n_members >= 2:
                models_spec = {
                    "context": int(args.seq_len),
                    "members": [
                        {
                            "name": member_summaries[mi]["name"],
                            "config": member_summaries[mi]["config_file"],
                            "weights": member_summaries[mi]["weights_file"],
                            "weight": float(ens_weights[mi]),
                        }
                        for mi in range(n_members)
                    ],
                }
                _atomic_json_save(models_spec, os.path.join(out_dir, "models.json"))

            summary = {
                "n_members": n_members,
                "wall_s": round(time.perf_counter() - t_wall0, 2),
                "ensemble_weights": ens_weights,
                "ensemble_stats": ens_stats,
                "beta_conf": float(args.beta_conf),
                "bpe_unmerge_p": float(args.bpe_unmerge_p),
                "fball_final_scale": float(args.fball_final_scale),
                "stoch_loop_p": float(args.stoch_loop_p),
                "sub10_proxy": int(args.sub10_proxy),
                "orphan_scale": float(args.orphan_scale),
                "ctx_warmup": int(args.ctx_warmup),
                "members": member_summaries,
            }
            _atomic_json_save(summary, os.path.join(out_dir, "train_summary.json"))
            print(f"[done] K={n_members} total_wall={summary['wall_s']}s weights={ens_weights}", flush=True)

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
