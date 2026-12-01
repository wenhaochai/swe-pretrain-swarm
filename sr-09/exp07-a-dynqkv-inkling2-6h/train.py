"""Group A [A][unlimited] 6h Pure-Static K=2 Heterogeneous DynQKV-Inkling-2-Mini Trainer (#e0d2c15 / 6h Flagship).

100% pure-static Group A architecture (`test_time_adaptation: false`, zero pointer / copy-mixer / TTA modules):
  - Shared One-Time Corpus Setup (~75s on 8xH100, reused across both K=2 members with 0.0s setup on Member 1):
      - IsoHomoCopyTikTok 32K fit on `/data/train` + parallel retokenization + 9-category ToolArgsTokenTagger
      - Zero-stall background `AsyncMetadataScanner` (closed deterministically in `finally:`)
      - Unseen-repo `val_docs` + matched `train_probe_docs` memorization-gap tracker + Two-Phase TM-SARS
  - Heterogeneous 2-Member Diversity Ensemble (`--ensemble_k 2`, `budget.json = {"seconds": 21600}`):
      - Member 0 (`m0_wide24`, ~46.5% train wall, `seed + 0`):
          Wide-24v DynQKV-Inkling-2 (`D=1280, I=3584, L=12` = `3` prelude + `3x6` looped core + `3` coda = `24` visits,
          `H=20, KV=5, hd=64`, `314.8M` physical / `458.5M` logical params, `lr_muon=0.010`, `wd_emb=0.012`).
          Atomically publishes standalone `config.json` + `weights.pt` fallback immediately upon Member 0 completion.
      - Clean Dynamo + Inductor + CUDA cache reset (`M.reset_compiled_blocks() + torch._dynamo.reset()`) between members.
      - Member 1 (`m1_deep48`, remaining train wall, `seed + 1337`):
          Deep-48v DynQKV-Inkling-2 (`D=1024, I=3072, L=24` = `6` prelude + `3x12` looped core + `6` coda = `48` visits,
          `8` full-32K visits + `40` sliding visits, `H=16, KV=4, hd=64`, `399.8M` physical / `663.4M` logical params,
          `max_nb=16` fused `inkling_attnres`, `lr_muon=0.011`, `wd_emb=0.012`).
  - Per-Member Dual-Window Linear/Sphere/`blend50` SWA + Loop-Pass Probe + Streaming 2-Member Calibration:
      - Evaluates `{last, lin_w4, sph_w4, lin_w8, sph_w8, lin_all, sph_all, rec_all, blend50}` + `num_passes in {2,3,4}`
        on unseen-repo `val_docs`.
      - Streaming 2-member calibration on unseen-repo `val_docs` over `(w0, beta_geo, inv_temp)` matching `M._M.logits`
        with `< 3.5 GB` peak VRAM and a single FP64 `all_reduce`, writing `models.json` when `K=2` wins.
"""
import argparse
import datetime
import gc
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
    eos_id: int,
    w_cat_lut: np.ndarray,
    compute_mtp2: bool,
):
    """Materializes a `[bs, T]` packed batch of token IDs and shifted target/weight/args-mask arrays."""
    ids = np.full((bs, T), eos_id, dtype=np.int64)
    cat_arr = np.zeros((bs, T), dtype=np.uint8)
    valid_pos = np.zeros((bs, T), dtype=bool)
    score_from = np.zeros((bs, T), dtype=bool)

    n_bins = len(bins)
    for b in range(bs):
        segs = bins[(bin_cursor + b) % n_bins]
        pos = 0
        for (_s_idx, a_lo, a_hi, sf) in segs:
            n = min(a_hi - a_lo, T - pos)
            if n <= 0:
                continue
            ids[b, pos:pos + n] = toks[a_lo:a_lo + n]
            cat_arr[b, pos:pos + n] = cats[a_lo:a_lo + n]
            valid_pos[b, pos:pos + n] = True
            sf_clamped = min(max(0, int(sf)), n)
            if sf_clamped < n:
                score_from[b, pos + sf_clamped:pos + n] = True
            pos += n

    # Main next-token targets (t -> t+1)
    tgt1 = np.full((bs, T), eos_id, dtype=np.int64)
    tgt1[:, :-1] = ids[:, 1:]
    cat1 = np.zeros((bs, T), dtype=np.uint8)
    cat1[:, :-1] = cat_arr[:, 1:]

    # Valid transition: current token is not EOS, next token is valid, next token is within scored region
    m1 = np.zeros((bs, T), dtype=bool)
    m1[:, :-1] = valid_pos[:, :-1] & valid_pos[:, 1:] & (ids[:, :-1] != eos_id) & score_from[:, 1:]
    w1 = np.where(m1, w_cat_lut[cat1], 0.0).astype(np.float32)
    a1 = np.where(m1 & ((cat1 == 6) | (cat1 == 7)), 1.0, 0.0).astype(np.float32)

    if not compute_mtp2:
        return ids, tgt1, w1, a1, None, None, None

    # Detached-head TF-MTP-2 targets (t -> t+2)
    tgt2 = np.full((bs, T), eos_id, dtype=np.int64)
    tgt2[:, :-2] = ids[:, 2:]
    cat2 = np.zeros((bs, T), dtype=np.uint8)
    cat2[:, :-2] = cat_arr[:, 2:]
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
    a2 = np.where(m2 & ((cat2 == 6) | (cat2 == 7)), 1.0, 0.0).astype(np.float32)
    return ids, tgt1, w1, a1, tgt2, w2, a2


def _build_eval_windows(
    doc_indices: list[int],
    offs: np.ndarray,
    seq_len: int,
    max_windows_per_doc: int = 0,
) -> list[tuple[int, int, int]]:
    """Enumerates `(w_lo, w_hi, sf)` across `doc_indices` and sorts longest-first for balanced DDP sharding."""
    stride = max(1, seq_len // 2)
    wins: list[tuple[int, int, int, int, int]] = []
    for s_idx in doc_indices:
        slo, shi = int(offs[s_idx, 0]), int(offs[s_idx, 1])
        L = shi - slo
        if L <= 2:
            continue
        lo = 0
        prev_end = 0
        n_win_done = 0
        while True:
            hi = min(L, lo + seq_len)
            seg_len = hi - lo
            if seg_len <= 1:
                break
            sf = max(1, prev_end - lo)
            wins.append((-seg_len, int(s_idx), int(lo), slo + lo, sf))
            n_win_done += 1
            if hi >= L or (max_windows_per_doc > 0 and n_win_done >= max_windows_per_doc):
                break
            prev_end = hi
            lo += stride
    wins.sort()
    return [(w_lo, w_lo - neg_len, sf) for neg_len, _s, _lo, w_lo, sf in wins]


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
    num_passes: int | None = None,
):
    """Exact byte-weighted `args_bpb` and `all_bpb` on a set of documents (window-sharded across DDP ranks)."""
    was_training = model.training
    model.eval()
    args_nll = 0.0
    args_bytes = 0.0
    all_nll = 0.0
    all_bytes = 0.0
    args_toks = 0

    all_wins = _build_eval_windows(doc_indices, offs, seq_len, max_windows_per_doc)
    my_wins = all_wins[rank::world]
    act_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_eval = head_w.to(device=device, dtype=act_dtype)
    pb_lens_t = torch.as_tensor(pb_lens, dtype=torch.float32, device=device)

    with M.eager_blocks():
        for w_lo, w_hi, sf in my_wins:
            seg_len = w_hi - w_lo
            ids_np = np.array(toks[w_lo:w_hi], dtype=np.int64, copy=True)
            cat_np = np.array(cats[w_lo:w_hi], dtype=np.uint8, copy=True)
            ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
            h = model.hidden(ids_t, cu, mx, num_passes=num_passes)

            pred_h = h[sf - 1:seg_len - 1]
            tgt = ids_t[sf:seg_len]
            cat_tgt = torch.from_numpy(cat_np[sf:seg_len]).to(device=device)
            is_valid = ids_t[sf - 1:seg_len - 1] != eos_id
            is_args = is_valid & ((cat_tgt == 6) | (cat_tgt == 7))

            n_pred = pred_h.shape[0]
            for i in range(0, n_pred, ce_chunk):
                j = min(n_pred, i + ce_chunk)
                logits = F.linear(pred_h[i:j].to(act_dtype), W_eval).float()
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
def calibrate_single_member_inv_temp(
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
    num_passes: int | None = None,
    calib_deadline: float | None = None,
) -> dict:
    """Window-sharded unseen-repo `lm_head` inverse-temperature sweep, folded into `lm_head.weight` at 0.0ms eval cost."""
    was_training = model.training
    model.eval()
    inv_temps = (
        0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 0.99, 1.0,
        1.01, 1.02, 1.03, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18,
    )
    idx_1 = inv_temps.index(1.0)
    G = len(inv_temps)
    arg_nlls = np.zeros(G, dtype=np.float64)
    args_bytes = 0.0
    args_toks = 0

    all_wins = _build_eval_windows(doc_indices, offs, seq_len, max_windows_per_doc)
    my_wins = all_wins[rank::world]
    act_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_eval = head_w.detach().to(device=device, dtype=act_dtype).contiguous()
    pb_lens_t = torch.as_tensor(pb_lens, dtype=torch.float32, device=device)

    with M.eager_blocks():
        for wi, (w_lo, w_hi, sf) in enumerate(my_wins):
            if calib_deadline is not None and wi > 0 and time.perf_counter() >= calib_deadline:
                break
            seg_len = w_hi - w_lo
            ids_np = np.array(toks[w_lo:w_hi], dtype=np.int64, copy=True)
            cat_np = np.array(cats[w_lo:w_hi], dtype=np.uint8, copy=True)
            ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            tgt = ids_t[sf:seg_len]
            cat_tgt = torch.from_numpy(cat_np[sf:seg_len]).to(device=device)
            is_valid = ids_t[sf - 1:seg_len - 1] != eos_id
            is_args = is_valid & ((cat_tgt == 6) | (cat_tgt == 7))
            arg_idx = torch.nonzero(is_args, as_tuple=False).squeeze(-1)
            if arg_idx.numel() == 0:
                continue

            cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
            h = model.hidden(ids_t, cu, mx, num_passes=num_passes)
            h_arg = h[arg_idx + (sf - 1)]
            tgt_arg = tgt[arg_idx]
            args_bytes += float(pb_lens_t[tgt_arg].sum().item())
            args_toks += int(tgt_arg.numel())

            n_a = int(tgt_arg.numel())
            for ci in range(0, n_a, ce_chunk):
                cj = min(n_a, ci + ce_chunk)
                logits = F.linear(h_arg[ci:cj].to(act_dtype), W_eval).float()
                tc = tgt_arg[ci:cj]
                for gi, it in enumerate(inv_temps):
                    sc = logits * it if it != 1.0 else logits
                    arg_nlls[gi] += float(F.cross_entropy(sc, tc, reduction="sum").item())

    vec = np.zeros(G + 2, dtype=np.float64)
    vec[:G] = arg_nlls
    vec[G] = args_bytes
    vec[G + 1] = float(args_toks)
    vec_t = torch.from_numpy(vec).to(device=device, dtype=torch.float64)
    if use_ddp:
        dist.all_reduce(vec_t, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()

    vec_out = vec_t.cpu().numpy()
    tot_nlls = vec_out[:G]
    tot_bytes = float(vec_out[G])
    tot_toks = int(round(float(vec_out[G + 1])))
    ln2 = math.log(2.0)
    if tot_bytes <= 0.0 or tot_toks < 500:
        bpb_1 = (float(tot_nlls[idx_1]) / (ln2 * max(1.0, tot_bytes))) if tot_bytes > 0.0 else float("nan")
        return {
            "inv_temp": 1.0,
            "folded": False,
            "bpb_1": bpb_1,
            "best_bpb": bpb_1,
            "args_toks": tot_toks,
        }
    bpbs = tot_nlls / (ln2 * tot_bytes)
    bpb_1 = float(bpbs[idx_1])
    best_gi = int(np.argmin(bpbs))
    best_bpb = float(bpbs[best_gi])
    best_it = float(inv_temps[best_gi])
    if best_it != 1.0 and math.isfinite(best_bpb) and (best_bpb + 1.5e-4 < bpb_1):
        return {
            "inv_temp": best_it,
            "folded": True,
            "bpb_1": bpb_1,
            "best_bpb": best_bpb,
            "args_toks": tot_toks,
        }
    return {
        "inv_temp": 1.0,
        "folded": False,
        "bpb_1": bpb_1,
        "best_bpb": bpb_1,
        "args_toks": tot_toks,
    }


@torch.no_grad()
def calibrate_two_member_ensemble(
    m0: M.Inkling2Mini,
    m1: M.Inkling2Mini,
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
    max_windows_per_doc: int = 0,
    arg_chunk: int = 2048,
    calib_deadline: float | None = None,
) -> dict:
    """Streaming unseen-repo `val_docs` calibration over `(w0, beta_geo, inv_temp)` for K=2 members.

    Evaluates exact `args_bpb` (falling back to `all_bpb` if `args_toks == 0` in tiny debug windows) matching
    `M._M.logits` with `< 3.5 GB` peak VRAM and a single FP64 `all_reduce`.
    """
    m0.eval()
    m1.eval()
    all_wins = _build_eval_windows(doc_indices, offs, seq_len, max_windows_per_doc)
    my_wins = all_wins[rank::world]
    act_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    W0 = m0.lm_head.weight.detach().to(device=device, dtype=act_dtype).contiguous()
    W1 = m1.lm_head.weight.detach().to(device=device, dtype=act_dtype).contiguous()
    n_p0 = int(m0.c.get("eval_num_passes", m0.c["loop_num_passes"]))
    n_p1 = int(m1.c.get("eval_num_passes", m1.c["loop_num_passes"]))

    # Candidate grid: (w0, beta_geo, inv_temp)
    cands: list[tuple[float, float, float]] = [
        (1.0, 0.0, 1.0),
        (0.0, 0.0, 1.0),
    ]
    for w0 in (0.20, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60, 0.65, 0.70, 0.80):
        cands.append((w0, 0.0, 1.0))
    for w0 in (0.40, 0.48, 0.52, 0.60):
        for bg in (0.12, 0.25):
            for it in (1.0, 1.03):
                cands.append((w0, bg, it))
        for it in (0.97, 1.03, 1.06):
            cands.append((w0, 0.0, it))

    G = len(cands)
    arg_nlls = np.zeros(G, dtype=np.float64)
    all_nlls = np.zeros(G, dtype=np.float64)
    args_bytes = 0.0
    all_bytes = 0.0
    args_toks = 0
    pb_lens_t = torch.as_tensor(pb_lens, dtype=torch.float32, device=device)

    with M.eager_blocks():
        for wi, (w_lo, w_hi, sf) in enumerate(my_wins):
            if calib_deadline is not None and wi > 0 and time.perf_counter() >= calib_deadline:
                break
            seg_len = w_hi - w_lo
            ids_np = np.array(toks[w_lo:w_hi], dtype=np.int64, copy=True)
            cat_np = np.array(cats[w_lo:w_hi], dtype=np.uint8, copy=True)
            ids_t = torch.from_numpy(ids_np).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)

            tgt_win = ids_t[sf:seg_len]
            cat_tgt = torch.from_numpy(cat_np[sf:seg_len]).to(device=device)
            is_valid = ids_t[sf - 1:seg_len - 1] != eos_id
            is_args = is_valid & ((cat_tgt == 6) | (cat_tgt == 7))
            val_idx = torch.nonzero(is_valid, as_tuple=False).squeeze(-1)

            if val_idx.numel() > 0:
                h0 = m0.hidden(ids_t, cu, mx, num_passes=n_p0)
                h1 = m1.hidden(ids_t, cu, mx, num_passes=n_p1)
                pred_pos = val_idx + (sf - 1)
                h0_v = h0[pred_pos]
                h1_v = h1[pred_pos]
                tgt_v = tgt_win[val_idx]
                am_v = is_args[val_idx]
                all_bytes += float(pb_lens_t[tgt_v].sum().item())
                if am_v.any():
                    args_bytes += float(pb_lens_t[tgt_v[am_v]].sum().item())
                    args_toks += int(am_v.sum().item())

                n_v = int(tgt_v.numel())
                for ci in range(0, n_v, arg_chunk):
                    cj = min(n_v, ci + arg_chunk)
                    tc = tgt_v[ci:cj]
                    am_c = am_v[ci:cj]
                    has_am = bool(am_c.any().item())
                    ar = torch.arange(cj - ci, device=device)
                    lp0 = F.log_softmax(F.linear(h0_v[ci:cj].to(act_dtype), W0).float(), dim=-1)
                    lp1 = F.log_softmax(F.linear(h1_v[ci:cj].to(act_dtype), W1).float(), dim=-1)
                    lp0_t = lp0[ar, tc]
                    lp1_t = lp1[ar, tc]

                    for gi, (w0, bg, it) in enumerate(cands):
                        if w0 >= 1.0 - 1e-9 and bg == 0.0 and it == 1.0:
                            nll_c = -lp0_t
                        elif w0 <= 1e-9 and bg == 0.0 and it == 1.0:
                            nll_c = -lp1_t
                        elif bg == 0.0 and it == 1.0:
                            lw0 = math.log(w0)
                            lw1 = math.log(1.0 - w0)
                            nll_c = -torch.logaddexp(lp0_t + lw0, lp1_t + lw1)
                        else:
                            w1 = 1.0 - w0
                            lw0 = math.log(max(w0, 1e-12))
                            lw1 = math.log(max(w1, 1e-12))
                            log_lin = torch.logaddexp(lp0 + lw0, lp1 + lw1)
                            if bg != 0.0:
                                log_poe = lp0 * w0 + lp1 * w1
                                mix = (1.0 - bg) * log_lin + bg * log_poe
                            else:
                                mix = log_lin
                            sc = mix * it if it != 1.0 else mix
                            nll_c = torch.logsumexp(sc, dim=-1) - sc[ar, tc]

                        all_nlls[gi] += float(nll_c.sum().item())
                        if has_am:
                            arg_nlls[gi] += float(nll_c[am_c].sum().item())

    vec = np.zeros(2 * G + 3, dtype=np.float64)
    vec[:G] = arg_nlls
    vec[G:2 * G] = all_nlls
    vec[2 * G] = args_bytes
    vec[2 * G + 1] = all_bytes
    vec[2 * G + 2] = float(args_toks)
    vec_t = torch.from_numpy(vec).to(device=device, dtype=torch.float64)
    if use_ddp:
        dist.all_reduce(vec_t, op=dist.ReduceOp.SUM)
    vo = vec_t.cpu().numpy()

    tot_arg_bytes = float(vo[2 * G])
    tot_all_bytes = float(vo[2 * G + 1])
    tot_arg_toks = int(vo[2 * G + 2])
    ln2 = math.log(2.0)

    if tot_arg_bytes > 0.0 and tot_arg_toks > 0:
        bpbs = [float(vo[gi] / (ln2 * tot_arg_bytes)) for gi in range(G)]
        metric_used = "args_bpb"
    elif tot_all_bytes > 0.0:
        bpbs = [float(vo[G + gi] / (ln2 * tot_all_bytes)) for gi in range(G)]
        metric_used = "all_bpb_fallback"
    else:
        return {
            "metric": "default_fallback",
            "args_toks": 0,
            "bpb_m0": float("nan"),
            "bpb_m1": float("nan"),
            "best_bpb": float("nan"),
            "best_w0": 0.48,
            "best_w1": 0.52,
            "best_beta_geo": 0.0,
            "best_inv_temp": 1.0,
            "use_ensemble": True,
        }

    bpb_m0 = bpbs[0]
    bpb_m1 = bpbs[1]
    best_lin_gi = 2
    for gi in range(2, G):
        w0, bg, it = cands[gi]
        if 0.0 < w0 < 1.0 and bg == 0.0 and it == 1.0:
            if bpbs[gi] < bpbs[best_lin_gi]:
                best_lin_gi = gi

    best_gi = best_lin_gi
    if tot_arg_toks >= 500:
        for gi in range(2, G):
            w0, bg, it = cands[gi]
            if 0.0 < w0 < 1.0 and (bg != 0.0 or it != 1.0):
                if bpbs[gi] + 1.5e-4 < bpbs[best_gi]:
                    best_gi = gi

    best_bpb = bpbs[best_gi]
    best_w0, best_bg, best_it = cands[best_gi]
    best_single = min(bpb_m0, bpb_m1)
    use_ens = bool(best_bpb <= best_single + 1e-6)
    if not use_ens:
        if bpb_m0 <= bpb_m1:
            best_w0, best_bg, best_it, best_bpb = 1.0, 0.0, 1.0, bpb_m0
        else:
            best_w0, best_bg, best_it, best_bpb = 0.0, 0.0, 1.0, bpb_m1

    return {
        "metric": metric_used,
        "args_toks": tot_arg_toks,
        "bpb_m0": bpb_m0,
        "bpb_m1": bpb_m1,
        "bpb_lin50": bpbs[cands.index((0.50, 0.0, 1.0))],
        "best_bpb": best_bpb,
        "best_w0": float(best_w0),
        "best_w1": float(1.0 - best_w0),
        "best_beta_geo": float(best_bg),
        "best_inv_temp": float(best_it),
        "use_ensemble": use_ens,
    }


def _average_state_dicts(
    snaps: list[dict],
    weights: list[float],
    spherical_2d: bool = False,
    compute_device: torch.device | None = None,
) -> dict:
    """Computes linear or hypersphere-retracted (for 2D Muon/head matrices) average of FP32 CPU state_dicts."""
    assert len(snaps) == len(weights) and len(snaps) > 0
    w_sum = sum(weights)
    wn = [float(w) / w_sum for w in weights]
    use_gpu = compute_device is not None and compute_device.type == "cuda"
    dev = compute_device if use_gpu else torch.device("cpu")
    out = {}
    keys = list(snaps[0].keys())
    with torch.no_grad():
        for k in keys:
            t0 = snaps[0][k].to(device=dev, dtype=torch.float32)
            acc = t0 * wn[0]
            do_sph = spherical_2d and acc.ndim == 2 and k != "embed.weight" and min(acc.shape) >= 4
            norm_acc = (wn[0] * float(t0.norm().item())) if do_sph else 0.0
            for s, w in zip(snaps[1:], wn[1:]):
                tk = s[k].to(device=dev, dtype=torch.float32)
                acc.add_(tk, alpha=w)
                if do_sph:
                    norm_acc += w * float(tk.norm().item())
            if do_sph:
                cur_norm = float(acc.norm().item())
                if cur_norm > 1e-12 and norm_acc > 1e-12:
                    acc.mul_(norm_acc / cur_norm)
            out[k] = acc.to("cpu", dtype=torch.float32) if use_gpu else acc
    return out


def _lr_schedule(progress: float, warmup_frac: float, cooldown_frac: float, anneal_min: float) -> float:
    """WSD schedule: linear warmup -> flat plateau at 1.0 -> cosine cooldown to `anneal_min`."""
    p = max(0.0, min(1.0, float(progress)))
    if warmup_frac > 0.0 and p < warmup_frac:
        return max(1e-3, p / warmup_frac)
    cd_start = max(warmup_frac, 1.0 - cooldown_frac)
    if p <= cd_start or cooldown_frac <= 0.0:
        return 1.0
    t = min(1.0, (p - cd_start) / max(1e-6, 1.0 - cd_start))
    return anneal_min + 0.5 * (1.0 - anneal_min) * (1.0 + math.cos(math.pi * t))


def _dropout_scale(progress: float, anneal_tail: float = 0.15) -> float:
    """Constant 1.0 until `1 - anneal_tail`, then linearly decays to 0.0 over final `anneal_tail`."""
    if anneal_tail <= 0.0:
        return 1.0
    start = 1.0 - anneal_tail
    if progress <= start:
        return 1.0
    return max(0.0, 1.0 - (progress - start) / anneal_tail)


def _auto_verify_fused_inkling_attn(
    model: M.Inkling2Mini,
    device: torch.device,
    rank: int,
    use_ddp: bool,
) -> bool:
    """Step-0 live SM90 parity + prefix-causality + speed check for Group D `inkling_attn_fused` (`sr-72`)."""
    if device.type != "cuda" or not M._HAS_TRITON or not M._HAS_FUSED_INKLING_ATTN:
        return False
    ok_local = 0
    max_rel = 999.0
    causal_err = 999.0
    t_ref_ms = 0.0
    t_fus_ms = 0.0
    try:
        g = torch.Generator(device=device).manual_seed(20261201)
        H, KV, hd = int(model.c["heads"]), int(model.c["kv_heads"]), int(model.c["head_dim"])
        d_rel, rel_ext, window = int(model.c["d_rel"]), int(model.c["rel_extent"]), int(model.c["sliding_window_size"])
        N_chk = 2048
        cu = torch.tensor([0, 700, 1500, N_chk], dtype=torch.int32, device=device)
        lengths = (cu[1:] - cu[:-1]).to(torch.long)
        doc_start = torch.repeat_interleave(cu[:-1], lengths)
        doc_end = torch.repeat_interleave(cu[1:], lengths)

        max_rel = 0.0
        causal_err = 0.0
        for is_sl in (True, False):
            q0 = torch.randn((N_chk, H, hd), generator=g, device=device, dtype=torch.bfloat16)
            k0 = torch.randn((N_chk, KV, hd), generator=g, device=device, dtype=torch.bfloat16)
            v0 = torch.randn((N_chk, KV, hd), generator=g, device=device, dtype=torch.bfloat16)
            r0 = torch.randn((N_chk, H, d_rel), generator=g, device=device, dtype=torch.bfloat16)
            p0 = torch.randn((rel_ext, d_rel), generator=g, device=device, dtype=torch.float32) * 0.1
            s0 = torch.randn((N_chk, H), generator=g, device=device, dtype=torch.float32) * 0.2
            do = torch.randn((N_chk, H, hd), generator=g, device=device, dtype=torch.bfloat16)

            ins_r = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
            out_r = M._InklingTritonAttn.apply(*ins_r, doc_start, doc_end, is_sl, window, rel_ext)
            out_r.backward(do)

            ins_f = [t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0, p0, s0)]
            bnds = M.precompute_attn_bounds(doc_start, doc_end, N_chk, is_sl, window)
            out_f = M.inkling_attn_fused(*ins_f, doc_start, doc_end, is_sl, window, rel_ext, bounds=bnds)
            out_f.backward(do)

            for a, b in [(out_r, out_f)] + [(x.grad, y.grad) for x, y in zip(ins_r, ins_f)]:
                af, bf = a.float(), b.float()
                rel = float((af - bf).norm().item() / max(1e-6, af.norm().item()))
                if rel > max_rel:
                    max_rel = rel

            sp = 1100
            cu_p = torch.tensor([0, 700, sp], dtype=torch.int32, device=device)
            len_p = (cu_p[1:] - cu_p[:-1]).to(torch.long)
            ds_p = torch.repeat_interleave(cu_p[:-1], len_p)
            de_p = torch.repeat_interleave(cu_p[1:], len_p)
            with torch.no_grad():
                out_pre = M.inkling_attn_fused(
                    q0[:sp], k0[:sp], v0[:sp], r0[:sp], p0, s0[:sp], ds_p, de_p, is_sl, window, rel_ext
                )
                ce = float((out_f[:sp].float() - out_pre.float()).abs().max().item())
                if ce > causal_err:
                    causal_err = ce

        N_bm = 16384
        ds_b = torch.zeros(N_bm, dtype=torch.int32, device=device)
        de_b = torch.full((N_bm,), N_bm, dtype=torch.int32, device=device)
        qb = torch.randn((N_bm, H, hd), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True)
        kb = torch.randn((N_bm, KV, hd), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True)
        vb = torch.randn((N_bm, KV, hd), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True)
        rb = torch.randn((N_bm, H, d_rel), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True)
        pb = torch.randn((rel_ext, d_rel), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        sb = torch.randn((N_bm, H), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        dob = torch.randn((N_bm, H, hd), generator=g, device=device, dtype=torch.bfloat16)

        for fn in (M._InklingTritonAttn.apply, M.inkling_attn_fused):
            o = fn(qb, kb, vb, rb, pb, sb, ds_b, de_b, True, window, rel_ext)
            o.backward(dob)
            for t in (qb, kb, vb, rb, pb, sb):
                t.grad = None
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(3):
            o = M._InklingTritonAttn.apply(qb, kb, vb, rb, pb, sb, ds_b, de_b, True, window, rel_ext)
            o.backward(dob)
        torch.cuda.synchronize(device)
        t_ref_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        bnds_b = M.precompute_attn_bounds(ds_b, de_b, N_bm, True, window)
        t0 = time.perf_counter()
        for _ in range(3):
            o = M.inkling_attn_fused(qb, kb, vb, rb, pb, sb, ds_b, de_b, True, window, rel_ext, bounds=bnds_b)
            o.backward(dob)
        torch.cuda.synchronize(device)
        t_fus_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        ok_local = 1 if (max_rel <= 0.03 and causal_err <= 1e-4 and t_fus_ms <= 1.05 * t_ref_ms) else 0
    except Exception as e:
        if rank == 0:
            print(f"[fused-attn-check] fallback due to exception: {e}", flush=True)
        ok_local = 0
    finally:
        torch.cuda.empty_cache()

    ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
    if use_ddp:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    use_f = bool(ok_t.item())
    if rank == 0:
        print(
            f"[fused-attn-check] max_rel={max_rel:.5f} causal_err={causal_err:.2e} "
            f"ref={t_ref_ms:.2f}ms fused={t_fus_ms:.2f}ms -> use_fused_attn={use_f}",
            flush=True,
        )
    return use_f


def _auto_verify_fused_inkling_attnres(
    model: M.Inkling2Mini,
    device: torch.device,
    rank: int,
    use_ddp: bool,
) -> bool:
    """Step-0 live SM90 parity + speed check for Group D `inkling_attnres` (`sr-71/d-inkling-attnres@9ec3e13f`)."""
    if device.type != "cuda" or not M._HAS_TRITON or not M._HAS_FUSED_INKLING_ATTNRES:
        return False
    ok_local = 0
    max_rel = 999.0
    t_ref_ms = 0.0
    t_fus_ms = 0.0
    max_nb = 4
    try:
        g = torch.Generator(device=device).manual_seed(20261202)
        D = int(model.c["hidden"])
        eps = float(model.c["eps"])
        k_per_blk = int(model.c["n_layers_per_attn_res_block"])
        n_loop_blks = (int(model.c["loop_end"]) - int(model.c["loop_start"])) // k_per_blk
        max_nb = max(4, (int(model.c["layers"]) // k_per_blk) + max(0, int(model.c["loop_num_passes"]) - 1) * max(0, n_loop_blks - 1))
        N_chk = 1024
        max_rel = 0.0
        for nb, nq, p_dt in [(0, 1, torch.bfloat16), (4, 3, torch.bfloat16), (max_nb, 1, torch.float32), (max_nb, 3, torch.bfloat16)]:
            blks0 = [torch.randn((N_chk, D), generator=g, device=device, dtype=torch.bfloat16) for _ in range(nb)]
            part0 = torch.randn((N_chk, D), generator=g, device=device, dtype=p_dt)
            q0 = (torch.randn((D,), generator=g, device=device, dtype=torch.float32) if nq == 1
                  else torch.randn((3, 1, D), generator=g, device=device, dtype=torch.float32)) * 0.5
            gout = [torch.randn((N_chk, D), generator=g, device=device, dtype=torch.float32) for _ in range(nq)]

            br = [b.detach().clone().requires_grad_(True) for b in blks0]
            pr = part0.detach().clone().requires_grad_(True)
            qr = q0.detach().clone().requires_grad_(True)
            or_ = M._block_attn_res_general(br, pr, qr, eps)
            loss_r = (or_ * gout[0]).sum() if nq == 1 else sum((o * go).sum() for o, go in zip(or_, gout))
            loss_r.backward()

            bf = [b.detach().clone().requires_grad_(True) for b in blks0]
            pf = part0.detach().clone().requires_grad_(True)
            qf = q0.detach().clone().requires_grad_(True)
            of_ = M.fused_block_attn_res(bf, pf, qf, eps)
            loss_f = (of_ * gout[0]).sum() if nq == 1 else sum((o * go).sum() for o, go in zip(of_, gout))
            loss_f.backward()

            pairs = list(zip((or_,) if nq == 1 else or_, (of_,) if nq == 1 else of_))
            pairs.append((qr.grad, qf.grad))
            pairs.append((pr.grad, pf.grad))
            pairs.extend((x.grad, y.grad) for x, y in zip(br, bf))
            for a, b in pairs:
                af, bf_t = a.detach().float(), b.detach().float()
                rel = float((af - bf_t).norm().item() / max(1e-6, af.norm().item()))
                if rel > max_rel:
                    max_rel = rel

        N_bm = 16384
        blks_b = [torch.randn((N_bm, D), generator=g, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(max_nb)]
        part_b = torch.randn((N_bm, D), generator=g, device=device, dtype=torch.float32, requires_grad=True)
        q_b = torch.randn((D,), generator=g, device=device, dtype=torch.float32, requires_grad=True) * 0.5
        go_b = torch.randn((N_bm, D), generator=g, device=device, dtype=torch.float32)
        for fn in (M._block_attn_res_general, M.fused_block_attn_res):
            o = fn(blks_b, part_b, q_b, eps)
            o.backward(go_b)
            for t in [part_b, q_b, *blks_b]:
                t.grad = None
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(3):
            o = M._block_attn_res_general(blks_b, part_b, q_b, eps)
            o.backward(go_b)
        torch.cuda.synchronize(device)
        t_ref_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        t0 = time.perf_counter()
        for _ in range(3):
            o = M.fused_block_attn_res(blks_b, part_b, q_b, eps)
            o.backward(go_b)
        torch.cuda.synchronize(device)
        t_fus_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

        ok_local = 1 if (max_rel <= 0.025 and t_fus_ms <= 1.05 * t_ref_ms) else 0
    except Exception as e:
        if rank == 0:
            print(f"[fused-attnres-check] fallback due to exception: {e}", flush=True)
        ok_local = 0
    finally:
        torch.cuda.empty_cache()

    ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
    if use_ddp:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    use_f = bool(ok_t.item())
    if rank == 0:
        print(
            f"[fused-attnres-check] nb_max={max_nb} max_rel={max_rel:.5f} "
            f"ref={t_ref_ms:.2f}ms fused={t_fus_ms:.2f}ms -> use_fused_attnres={use_f}",
            flush=True,
        )
    return use_f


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
    vram_cap_gb: float = 62.0,
) -> bool:
    """Step-0 synthetic worst-case peak-VRAM test at `1x32K` to safely disable `checkpoint_loop` if it fits."""
    if device.type != "cuda":
        return True
    orig_ckpt = bool(model.c.get("checkpoint_loop", True))
    model.c["checkpoint_loop"] = False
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
    except torch.cuda.OutOfMemoryError:
        ok_local = 0
    finally:
        opt.zero_grad()
        torch.cuda.empty_cache()

    ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
    if use_ddp:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    use_ckpt = not bool(ok_t.item())
    model.c["checkpoint_loop"] = use_ckpt
    if rank == 0:
        print(
            f"[vram-check] N={bs}x{seq_len} no-ckpt peak={peak_gb:.2f}GB (cap={vram_cap_gb:.0f}GB) "
            f"-> checkpoint_loop={use_ckpt} (orig={orig_ckpt})",
            flush=True,
        )
    return use_ckpt


def _default_budget_from_json() -> float:
    here = os.path.dirname(os.path.abspath(__file__))
    bp = os.path.join(here, "budget.json")
    if os.path.isfile(bp):
        try:
            with open(bp, "r", encoding="utf-8") as f:
                d = json.load(f)
            if "seconds" in d:
                sec = float(d["seconds"])
                # Reserve 650s (10m50s, >=600s per KNOWN_FAILURES #1) for K=2 8-GPU 32K dev scoring on 6h runs
                reserve = 650.0 if sec >= 7200.0 else 150.0
                return max(60.0, sec - reserve)
        except Exception:
            pass
    return 20950.0


def parse_args():
    p = argparse.ArgumentParser(description="Group A [A][unlimited] 6h K=2 Heterogeneous DynQKV-Inkling-2 Trainer")
    p.add_argument("--data", type=str, required=True, help="Data root containing train/ (Spec 8.1)")
    p.add_argument("--out", type=str, required=True, help="Output directory for artifacts (Spec 8.1)")
    p.add_argument("--budget", type=float, default=_default_budget_from_json())
    p.add_argument("--seed", type=int, default=0)

    # K=2 heterogeneous ensemble controls
    p.add_argument("--ensemble_k", type=int, default=2, choices=[1, 2])
    p.add_argument("--m0_budget_frac", type=float, default=0.465)

    # Member 0: Wide-24v (D=1280, I=3584, L=12, loop 3..9 x 3 = 24 visits, H=20, KV=5, hd=64)
    p.add_argument("--m0_hidden", type=int, default=1280)
    p.add_argument("--m0_inter", type=int, default=3584)
    p.add_argument("--m0_layers", type=int, default=12)
    p.add_argument("--m0_heads", type=int, default=20)
    p.add_argument("--m0_kv_heads", type=int, default=5)
    p.add_argument("--m0_head_dim", type=int, default=64)
    p.add_argument("--m0_loop_start", type=int, default=3)
    p.add_argument("--m0_loop_end", type=int, default=9)
    p.add_argument("--m0_loop_passes", type=int, default=3)
    p.add_argument("--m0_eval_passes", type=int, default=3)
    p.add_argument("--m0_lr_muon", type=float, default=0.010)

    # Member 1: Deep-48v (D=1024, I=3072, L=24, loop 6..18 x 3 = 48 visits, H=16, KV=4, hd=64)
    p.add_argument("--m1_hidden", type=int, default=1024)
    p.add_argument("--m1_inter", type=int, default=3072)
    p.add_argument("--m1_layers", type=int, default=24)
    p.add_argument("--m1_heads", type=int, default=16)
    p.add_argument("--m1_kv_heads", type=int, default=4)
    p.add_argument("--m1_head_dim", type=int, default=64)
    p.add_argument("--m1_loop_start", type=int, default=6)
    p.add_argument("--m1_loop_end", type=int, default=18)
    p.add_argument("--m1_loop_passes", type=int, default=3)
    p.add_argument("--m1_eval_passes", type=int, default=3)
    p.add_argument("--m1_lr_muon", type=float, default=0.011)

    # Shared trunk & curriculum settings
    p.add_argument("--vocab", type=int, default=32768)
    p.add_argument("--loop_gate_rank", type=int, default=32)
    p.add_argument("--sliding_window", type=int, default=1024)
    p.add_argument("--rel_extent", type=int, default=1024)
    p.add_argument("--seq_len", type=int, default=32768)
    p.add_argument("--stage1_seq", type=int, default=16384)
    p.add_argument("--stage1_bs", type=int, default=2)
    p.add_argument("--stage2_bs", type=int, default=1)
    p.add_argument("--stage1_frac", type=float, default=0.25)
    p.add_argument("--checkpoint_loop", type=str, default="auto", choices=["auto", "true", "false"])
    p.add_argument("--use_fused_attn", type=str, default="auto", choices=["auto", "true", "false"])
    p.add_argument("--use_fused_attnres", type=str, default="auto", choices=["auto", "true", "false"])

    p.add_argument("--use_dyn_qkv", type=int, default=1, choices=[0, 1])
    p.add_argument("--no_surface_emb", action="store_true")
    p.add_argument("--no_mtp2", action="store_true")
    p.add_argument("--mtp2_weight", type=float, default=0.20)
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--ce_chunk", type=int, default=8192)

    p.add_argument("--lr_adam", type=float, default=0.0036)
    p.add_argument("--lr_head", type=float, default=0.009)
    p.add_argument("--wd_emb", type=float, default=0.012)
    p.add_argument("--warmup_frac", type=float, default=0.03)
    p.add_argument("--cooldown_frac", type=float, default=0.26)
    p.add_argument("--anneal_min", type=float, default=0.08)
    p.add_argument("--drop_emb", type=float, default=0.04)
    p.add_argument("--drop_mlp", type=float, default=0.04)
    p.add_argument("--drop_head", type=float, default=0.04)
    p.add_argument("--drop_anneal_tail", type=float, default=0.18)

    # Data & tokenizer settings
    p.add_argument("--fit_docs", type=int, default=4000)
    p.add_argument("--fit_max_mb", type=float, default=64.0)
    p.add_argument("--retok_max_s", type=float, default=240.0)
    p.add_argument("--meta_timeout_s", type=float, default=360.0)
    p.add_argument("--max_docs", type=int, default=0, help="Debug cap on retokenized docs (0 = full corpus)")
    p.add_argument("--val_docs", type=int, default=48)
    p.add_argument("--val_max_windows", type=int, default=0, help="Debug cap on eval windows/doc (0 = full doc)")
    p.add_argument("--probe_every", type=int, default=200)
    p.add_argument("--log_every", type=int, default=25)
    p.add_argument("--swa_start_frac", type=float, default=0.72)
    p.add_argument("--swa_max", type=int, default=8)
    p.add_argument("--save_margin", type=float, default=95.0)
    p.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    return p.parse_args()


def _train_single_member(
    *,
    member_idx: int,
    member_name: str,
    m_spec: dict,
    m_seed: int,
    member_deadline: float,
    member_save_margin: float,
    args,
    out_dir: str,
    ctok: CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    cats: np.ndarray,
    doc_indices: np.ndarray,
    prompt_hashes,
    shared_state: dict,
    meta_scanner: AsyncMetadataScanner | None,
    ce_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    t_wall0: float,
) -> dict:
    """Trains one heterogeneous DynQKV-Inkling-2 member, runs SWA + loop-pass probe, and saves member artifacts."""
    torch.manual_seed(m_seed + rank)
    np.random.seed(m_seed + rank)

    cfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        hidden=int(m_spec["hidden"]),
        inter=int(m_spec["inter"]),
        layers=int(m_spec["layers"]),
        heads=int(m_spec["heads"]),
        kv_heads=int(m_spec["kv_heads"]),
        head_dim=int(m_spec["head_dim"]),
        loop_start=int(m_spec["loop_start"]),
        loop_end=int(m_spec["loop_end"]),
        loop_num_passes=int(m_spec["loop_passes"]),
        eval_num_passes=int(m_spec["eval_passes"]),
        loop_gate_rank=int(args.loop_gate_rank),
        sliding_window_size=int(args.sliding_window),
        rel_extent=int(args.rel_extent),
        seq_len=int(args.seq_len),
        checkpoint_loop=(args.checkpoint_loop != "false"),
        use_fused_attn=(args.use_fused_attn == "true"),
        use_fused_attnres=(args.use_fused_attnres == "true"),
        use_dyn_qkv=bool(args.use_dyn_qkv),
        use_surface_emb=(not args.no_surface_emb),
        use_mtp2=(not args.no_mtp2),
    )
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
        ok_ce = verify_dense_bf16_ce(cfg["vocab"], cfg["hidden"], device) if device.type == "cuda" else False
        pc = model.param_counts()
        print(
            f"[{member_name}] D={cfg['hidden']} I={cfg['inter']} L={cfg['layers']} "
            f"loop={cfg['loop_start']}..{cfg['loop_end']}x{cfg['loop_num_passes']} "
            f"H={cfg['heads']}/{cfg['kv_heads']} dyn_qkv={cfg['use_dyn_qkv']} "
            f"params total={pc['total_params']/1e6:.2f}M inf={pc['inference_params']/1e6:.2f}M "
            f"logical={pc['logical_non_embed_params']/1e6:.2f}M muon_mats={len(opt.muon)} "
            f"(mod {world}={len(opt.muon)%world}) wd_emb={args.wd_emb} ce_sm90_ok={ok_ce}",
            flush=True,
        )

    if args.use_fused_attn == "auto" and device.type == "cuda":
        use_fa = _auto_verify_fused_inkling_attn(model, device, rank, use_ddp)
        model.set_use_fused_attn(use_fa)
        cfg["use_fused_attn"] = bool(model.c["use_fused_attn"])
    elif args.use_fused_attn == "true":
        model.set_use_fused_attn(True)
        cfg["use_fused_attn"] = bool(model.c["use_fused_attn"])

    if args.use_fused_attnres == "auto" and device.type == "cuda":
        use_far = _auto_verify_fused_inkling_attnres(model, device, rank, use_ddp)
        model.set_use_fused_attnres(use_far)
        cfg["use_fused_attnres"] = bool(model.c["use_fused_attnres"])
    elif args.use_fused_attnres == "true":
        model.set_use_fused_attnres(True)
        cfg["use_fused_attnres"] = bool(model.c["use_fused_attnres"])

    if args.checkpoint_loop == "auto" and device.type == "cuda":
        use_ck = _auto_check_checkpoint_loop(
            model, opt, ce_ws, args.seq_len, args.stage2_bs, ctok.eos_id,
            device, rank, world, use_ddp, cfg["use_mtp2"], vram_cap_gb=62.0,
        )
        cfg["checkpoint_loop"] = use_ck

    if not args.no_compile and device.type == "cuda":
        M.compile_blocks(compile_bar=not bool(cfg.get("use_fused_attnres", False)))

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
        resampler = shared_state["resampler_p1"] if phase == 1 else shared_state["resampler_p2"]
        keep_mask = resampler.sample_mask(epoch)
        keep_idx = np.flatnonzero(keep_mask)
        if len(keep_idx) == 0:
            hset = shared_state["holdout_set"]
            keep_idx = np.array([i for i in range(len(offs)) if i not in hset], dtype=np.int64)
        bins_all = build_eval_aligned_bins(
            offs=offs,
            T=T_now,
            sess_indices=keep_idx,
            one_win_per_sess=False,
            sess_hashes=shared_state["sess_hashes"],
            ctx_warmup=min(4096, T_now // 8),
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
        return my_bins, bins_shuf, T_now

    my_bins, cur_bins_shuf, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
    cur_bs = stage1_bs if cur_stage == 1 else stage2_bs
    bin_cursor = 0
    touched_docs: set[int] = shared_state["touched_docs"]

    t_train_start = time.perf_counter()
    train_deadline = max(t_train_start + 5.0, member_deadline - float(member_save_margin))
    train_budget_s = max(5.0, train_deadline - t_train_start)

    swa_snaps: list[dict] = []
    swa_steps: list[int] = []
    n_swa_taken = 0
    swa_next_frac = float(args.swa_start_frac)
    swa_interval = (1.0 - float(args.swa_start_frac)) / max(1, int(args.swa_max))

    step = 0
    toks_seen = 0
    t_log0 = time.perf_counter()
    toks_log0 = 0
    loss_ema = None
    args_nll_t = torch.zeros((), dtype=torch.float32, device=device)
    args_cnt_t = torch.zeros((), dtype=torch.float32, device=device)
    probe_history = []
    ctrl_buf = torch.zeros(3, dtype=torch.float64, device=device)
    ctrl_every = 1 if (0 < args.max_steps <= 40) else 4
    progress = 0.0
    lr_muon_base = float(m_spec["lr_muon"])

    model.train()
    while True:
        if step % ctrl_every == 0 or (args.max_steps > 0 and step >= args.max_steps):
            if rank == 0:
                now = time.perf_counter()
                stop_now = (args.max_steps > 0 and step >= args.max_steps) or (now >= train_deadline)
                prog_now = max(0.0, min(1.0, (now - t_train_start) / train_budget_s))
                if args.max_steps > 0:
                    prog_now = max(prog_now, step / max(1, args.max_steps))
                m_done = False
                if shared_state["meta_pending"] and not stop_now and meta_scanner is not None:
                    m_done, _, _, _ = meta_scanner.try_join(wait_s=0.0)
                ctrl_buf[0] = 1.0 if stop_now else 0.0
                ctrl_buf[1] = prog_now
                ctrl_buf[2] = 1.0 if m_done else 0.0
            if use_ddp:
                dist.broadcast(ctrl_buf, src=0)
            if float(ctrl_buf[0].item()) > 0.5:
                break
            progress = float(ctrl_buf[1].item())

            # Zero-stall synchronized DDP `[meta-hotswap]` once background pyarrow scanner finishes
            if shared_state["meta_pending"] and float(ctrl_buf[2].item()) > 0.5:
                shared_state["meta_pending"] = False
                hs_payload = None
                if rank == 0 and meta_scanner is not None:
                    _, raw_meta_hs, meta_s_hs, meta_err_hs = meta_scanner.try_join(wait_s=0.0)
                    if raw_meta_hs is not None:
                        res_all, repos_all, insts_all, langs_all, srcs_all = raw_meta_hs
                        if len(doc_indices) < len(res_all):
                            meta_hs = (
                                res_all[doc_indices],
                                [repos_all[int(i)] for i in doc_indices],
                                [insts_all[int(i)] for i in doc_indices],
                                [langs_all[int(i)] for i in doc_indices],
                                [srcs_all[int(i)] for i in doc_indices],
                            )
                        else:
                            meta_hs = raw_meta_hs
                        m_res, m_repos, m_insts, m_langs, m_srcs = meta_hs
                        max_used = min(len(cur_bins_shuf), bin_cursor * world)
                        for b_segs in cur_bins_shuf[:max_used]:
                            for (s_id, _, _, _) in b_segs:
                                touched_docs.add(int(s_id))
                        touched_repos = {m_repos[d] for d in touched_docs if m_repos[d]}
                        res_for_val = m_res.copy()
                        repos_for_val = list(m_repos)
                        for i_d in range(len(offs)):
                            if i_d in touched_docs or (m_repos[i_d] and m_repos[i_d] in touched_repos):
                                res_for_val[i_d] = -2
                        cand_val = pick_unseen_holdout_docs(
                            offs, (res_for_val, repos_for_val, m_insts, m_langs, m_srcs),
                            prompt_hashes, args.val_docs, args.seed, args.seq_len,
                        )
                        clean_val = [
                            d for d in cand_val
                            if d not in touched_docs and (not m_repos[d] or m_repos[d] not in touched_repos)
                        ]
                        new_val_docs = clean_val if len(clean_val) >= max(4, args.val_docs // 2) else list(shared_state["val_docs"])
                        val_repos = {m_repos[d] for d in new_val_docs if m_repos[d]}
                        new_holdout_set = set(new_val_docs) | {
                            i_d for i_d, rk in enumerate(m_repos) if rk and rk in val_repos
                        }
                        new_probe_docs = pick_matched_train_probe_docs(
                            offs, meta_hs, new_val_docs, len(new_val_docs), args.seed, args.seq_len
                        )
                        new_p1, new_rids, p1_hs = compute_selection_plan(
                            offs, meta_hs, prompt_hashes, new_holdout_set, args.seq_len,
                            one_win_per_sess=False, tier_a_frac=1.0, repo_alpha=0.25, res0_rel=0.80, dup_rel=0.35,
                        )
                        new_p2, _, p2_hs = compute_selection_plan(
                            offs, meta_hs, prompt_hashes, new_holdout_set, args.seq_len,
                            one_win_per_sess=False, tier_a_frac=0.72, repo_alpha=0.25, res0_rel=0.30, dup_rel=0.25,
                        )
                        hs_payload = (True, new_p1, new_p2, new_rids, new_val_docs, new_probe_docs, new_holdout_set)
                        print(
                            f"[meta-hotswap] {member_name} step={step} wall={time.perf_counter()-t_wall0:.1f}s "
                            f"meta_s={meta_s_hs:.1f}s val_res1={len(new_val_docs)} holdout_excl={len(new_holdout_set)} "
                            f"p1_kept={p1_hs.get('exp_kept_B', 0)}B p2_kept={p2_hs.get('exp_kept_B', 0)}B",
                            flush=True,
                        )
                    else:
                        hs_payload = (False, None, None, None, None, None, None)
                        print(f"[meta-hotswap] {member_name} step={step} meta=None err={meta_err_hs}", flush=True)
                if use_ddp:
                    hs_box = [hs_payload]
                    dist.broadcast_object_list(hs_box, src=0)
                    hs_payload = hs_box[0]
                if hs_payload is not None and hs_payload[0]:
                    _, p1_inc, p2_inc, repo_ids, new_vd, new_pd, new_hs = hs_payload
                    shared_state["val_docs"] = new_vd
                    shared_state["train_probe_docs"] = new_pd
                    shared_state["holdout_set"] = new_hs
                    shared_state["resampler_p1"] = GoldenEpochResampler(p1_inc, repo_ids, new_hs, seed=args.seed)
                    shared_state["resampler_p2"] = GoldenEpochResampler(p2_inc, repo_ids, new_hs, seed=args.seed + 10007)
                    cur_epoch += 1
                    my_bins, cur_bins_shuf, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
                    bin_cursor = 0

        want_stage = 2 if (progress >= args.stage1_frac or stage1_seq >= stage2_seq) else 1
        want_phase = 2 if (progress >= (1.0 - args.cooldown_frac)) else 1
        if want_stage != cur_stage or want_phase != cur_phase:
            if shared_state["meta_pending"] and rank == 0:
                for b_segs in cur_bins_shuf[:min(len(cur_bins_shuf), bin_cursor * world)]:
                    for (s_id, _, _, _) in b_segs:
                        touched_docs.add(int(s_id))
            cur_stage = want_stage
            cur_phase = want_phase
            cur_epoch += 1
            my_bins, cur_bins_shuf, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
            cur_bs = stage1_bs if cur_stage == 1 else stage2_bs
            bin_cursor = 0
            if rank == 0:
                print(
                    f"[{member_name}:sched] step={step} prog={progress:.3f} -> stage={cur_stage} ({cur_bs}x{cur_T}) "
                    f"phase={cur_phase} my_bins={len(my_bins)}",
                    flush=True,
                )

        if bin_cursor + cur_bs > len(my_bins):
            if shared_state["meta_pending"] and rank == 0:
                for b_segs in cur_bins_shuf:
                    for (s_id, _, _, _) in b_segs:
                        touched_docs.add(int(s_id))
            cur_epoch += 1
            my_bins, cur_bins_shuf, cur_T = _rebuild_bins(cur_stage, cur_phase, cur_epoch)
            bin_cursor = 0

        ids_np, tgt1_np, w1_np, a1_np, tgt2_np, w2_np, a2_np = _build_batch_tensors(
            my_bins, bin_cursor, cur_bs, cur_T, toks, cats, ctok.eos_id, w_cat_lut, cfg["use_mtp2"]
        )
        bin_cursor += cur_bs

        ids_2d = torch.from_numpy(ids_np).to(device=device, dtype=torch.long, non_blocking=True)
        tgt1 = torch.from_numpy(tgt1_np.reshape(-1)).to(device=device, dtype=torch.long, non_blocking=True)
        w1 = torch.from_numpy(w1_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
        a1 = torch.from_numpy(a1_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)

        w_mean1 = w1.sum()
        w_work1 = dist.all_reduce(w_mean1, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        if cfg["use_mtp2"]:
            tgt2 = torch.from_numpy(tgt2_np.reshape(-1)).to(device=device, dtype=torch.long, non_blocking=True)
            w2 = torch.from_numpy(w2_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
            a2 = torch.from_numpy(a2_np.reshape(-1)).to(device=device, dtype=torch.float32, non_blocking=True)
            w_mean2 = w2.sum()
            w_work2 = dist.all_reduce(w_mean2, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

        d_sc = _dropout_scale(progress, args.drop_anneal_tail)
        model.set_dropout(args.drop_emb * d_sc, args.drop_mlp * d_sc, args.drop_head * d_sc)

        opt.zero_grad()
        cu, mx = M.doc_boundaries(ids_2d, eos_id=ctok.eos_id)
        h_main = model.hidden(ids_2d.reshape(-1), cu, mx)

        head_works = []
        args_stats = [None, None]
        loss_main = FusedDenseBF16CE.apply(
            h_main, opt.head_bf16, tgt1, w1, a1,
            w_mean1, w_work1, 1.0, ce_ws,
            opt.g_head_sh, head_works, args_stats,
            None, 0.0, True,
        )
        mtp_w_now = float(args.mtp2_weight) * d_sc if cfg["use_mtp2"] else 0.0
        if mtp_w_now > 1e-6:
            h_mtp = model.mtp2_hidden(h_main)
            loss_mtp = FusedDenseBF16CE.apply(
                h_mtp, opt.head_bf16, tgt2, w2, a2,
                w_mean2, w_work2, 1.0, ce_ws,
                None, None, None,
                None, 0.0, False,
            )
            loss = loss_main + mtp_w_now * loss_mtp
        else:
            if cfg["use_mtp2"] and w_work2 is not None:
                w_work2.wait()
            loss = loss_main

        loss.backward()

        lr_mult = _lr_schedule(progress, args.warmup_frac, args.cooldown_frac, args.anneal_min)
        wd_emb_scale = max(0.0, 1.0 - progress / max(1e-6, float(args.swa_start_frac)))
        opt.step(
            lr_muon=lr_muon_base * lr_mult,
            lr_adam=args.lr_adam * lr_mult,
            head_works=head_works,
            lr_head=args.lr_head * lr_mult,
            ce_ws=ce_ws,
            wd_emb_scale=wd_emb_scale,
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
                elapsed_s = time.perf_counter() - t_wall0
                print(
                    f"[{member_name} step {step:5d}] t={elapsed_s:6.1f}s prog={progress:.3f} stg={cur_stage} "
                    f"ph={cur_phase} ep={cur_epoch} lr={lr_mult:.3f} drop={d_sc:.2f} loss={lv:.4f} "
                    f"ema={loss_ema:.4f} args_nats={a_nats:.4f} ktok/s={ktok_s:.1f} toks={toks_seen/1e9:.3f}B",
                    flush=True,
                )
                t_log0 = time.perf_counter()
                toks_log0 = toks_seen

        val_docs = shared_state["val_docs"]
        train_probe_docs = shared_state["train_probe_docs"]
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
                    "toks_B": round(toks_seen / 1e9, 4),
                    "wall_s": round(time.perf_counter() - t_wall0, 1),
                    "val_res1_args_bpb": round(v_res["args_bpb"], 5) if math.isfinite(v_res["args_bpb"]) else None,
                    "train_res1_args_bpb": round(t_res["args_bpb"], 5) if math.isfinite(t_res["args_bpb"]) else None,
                    "mem_gap": round(gap, 5) if math.isfinite(gap) else None,
                    "val_all_bpb": round(v_res["all_bpb"], 5) if math.isfinite(v_res["all_bpb"]) else None,
                }
                probe_history.append(rec)
                print(
                    f"[{member_name}:probe step={step} toks={toks_seen/1e9:.3f}B t={rec['wall_s']:.1f}s] "
                    f"val_res1_args_bpb={v_res['args_bpb']:.5f} train_res1_args_bpb={t_res['args_bpb']:.5f} "
                    f"gap={gap:+.5f} val_all_bpb={v_res['all_bpb']:.5f}",
                    flush=True,
                )

        if n_swa_taken < args.swa_max and progress >= swa_next_frac:
            opt.gather_fp32_master_to_rank0()
            if rank == 0:
                snap_cpu = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.export_inference_state_dict().items()}
                swa_snaps.append(snap_cpu)
                swa_steps.append(step)
                print(f"[{member_name}:swa] captured snap #{len(swa_snaps)} at step={step} prog={progress:.3f}", flush=True)
            n_swa_taken += 1
            swa_next_frac += swa_interval

    # Record touched docs from current partial epoch before next member
    if shared_state["meta_pending"] and rank == 0:
        for b_segs in cur_bins_shuf[:min(len(cur_bins_shuf), bin_cursor * world)]:
            for (s_id, _, _, _) in b_segs:
                touched_docs.add(int(s_id))

    # --------------------------------------------------------- Dual-Window Linear/Sphere/Blend50 SWA + Loop-Pass Probe
    opt.gather_fp32_master_to_rank0()
    if rank == 0:
        last_snap = {k: v.detach().to("cpu", dtype=torch.float32) for k, v in model.export_inference_state_dict().items()}
        if not swa_snaps or swa_steps[-1] != step:
            swa_snaps.append(last_snap)
            swa_steps.append(step)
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
                candidates.append((f"lin_{tag}", _average_state_dicts(sub, w_unif, spherical_2d=False, compute_device=device)))
                candidates.append((f"sph_{tag}", _average_state_dicts(sub, w_unif, spherical_2d=True, compute_device=device)))
            w_rec = [float(i + 1) for i in range(n_s)]
            candidates.append(("rec_all", _average_state_dicts(swa_snaps, w_rec, spherical_2d=True, compute_device=device)))
            sph_all_sd = next((sd for nm, sd in candidates if nm == "sph_all"), candidates[-1][1])
            candidates.append(("blend50", _average_state_dicts([sph_all_sd, last_snap], [1.0, 1.0], spherical_2d=True, compute_device=device)))
    else:
        candidates = []

    best_name = "last"
    best_sd = candidates[0][1] if rank == 0 else None
    best_bpb = float("inf")
    swa_results = {}
    loop_pass_probe = {}
    best_eval_passes = int(m_spec["eval_passes"])
    best_inv_temp = 1.0

    val_docs = shared_state["val_docs"]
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
                    num_passes=best_eval_passes,
                )
                if rank == 0:
                    bpb_c = res["args_bpb"]
                    score_c = bpb_c if math.isfinite(bpb_c) else res["all_bpb"]
                    swa_results[cname] = round(score_c, 6) if math.isfinite(score_c) else None
                    print(
                        f"[{member_name}:swa-eval] {cname:10s} val_res1_args_bpb={bpb_c:.5f} all_bpb={res['all_bpb']:.5f}",
                        flush=True,
                    )
                    if math.isfinite(score_c) and score_c < best_bpb:
                        best_bpb = score_c
                        best_name = cname
                        best_sd = candidates[ci][1]

            if rank == 0:
                eval_m.load_state_dict(best_sd, strict=True)
            if use_ddp:
                for p in eval_m.parameters():
                    dist.broadcast(p.data, src=0)
            skip_default_pass = math.isfinite(best_bpb) if rank == 0 else False
            if use_ddp:
                sk_t = torch.tensor([1 if skip_default_pass else 0], dtype=torch.int32, device=device)
                dist.broadcast(sk_t, src=0)
                skip_default_pass = bool(sk_t.item())
            has_real_args_bpb = False
            for p_try in (2, 3, 4):
                if p_try == int(m_spec["eval_passes"]) and skip_default_pass:
                    if rank == 0:
                        loop_pass_probe[str(p_try)] = round(best_bpb, 6)
                    continue
                res_p = evaluate_doc_set(
                    eval_m, eval_m.lm_head.weight, val_docs, offs, toks, cats, ctok.pb_lens,
                    ctok.eos_id, args.seq_len, device, rank, world, use_ddp, ce_chunk, args.val_max_windows,
                    num_passes=p_try,
                )
                if rank == 0:
                    if math.isfinite(res_p["args_bpb"]):
                        has_real_args_bpb = True
                        bp_p = res_p["args_bpb"]
                    else:
                        bp_p = res_p["all_bpb"]
                    loop_pass_probe[str(p_try)] = round(bp_p, 6)
            if rank == 0 and loop_pass_probe and has_real_args_bpb:
                for p_str, bp_val in loop_pass_probe.items():
                    p_int = int(p_str)
                    req_gain = 0.0002 if p_int <= int(m_spec["eval_passes"]) else 0.0015
                    if math.isfinite(bp_val) and bp_val < best_bpb - req_gain:
                        best_bpb = bp_val
                        best_eval_passes = p_int
                print(
                    f"[{member_name}:loop-probe] {best_name} val_res1_args_bpb by passes: "
                    f"{loop_pass_probe} -> eval_num_passes={best_eval_passes}",
                    flush=True,
                )
            elif rank == 0 and loop_pass_probe:
                print(
                    f"[{member_name}:loop-probe] {best_name} all_bpb by passes (no args_toks in debug window): "
                    f"{loop_pass_probe} -> eval_num_passes={best_eval_passes}",
                    flush=True,
                )

            # Synchronize selected `best_eval_passes` across all DDP ranks so `save_cfg` matches identically
            if use_ddp:
                ep_t = torch.tensor([int(best_eval_passes)], dtype=torch.int32, device=device)
                dist.broadcast(ep_t, src=0)
                best_eval_passes = int(ep_t.item())

            # Zero-FLOP unseen-repo per-member `lm_head.weight` inverse-temperature folding (`0.0ms` scoring cost)
            t_tc0 = time.perf_counter()
            tc_deadline = member_deadline - 4.0
            tc_res = calibrate_single_member_inv_temp(
                eval_m, eval_m.lm_head.weight, val_docs, offs, toks, cats, ctok.pb_lens,
                ctok.eos_id, args.seq_len, device, rank, world, use_ddp, ce_chunk, args.val_max_windows,
                num_passes=int(best_eval_passes), calib_deadline=tc_deadline,
            )
            if rank == 0:
                best_inv_temp = float(tc_res["inv_temp"])
                if tc_res["folded"] and best_sd is not None and "lm_head.weight" in best_sd:
                    best_sd = dict(best_sd)
                    w_h = best_sd["lm_head.weight"]
                    best_sd["lm_head.weight"] = (w_h.float() * best_inv_temp).to(dtype=w_h.dtype)
                    best_bpb = float(tc_res["best_bpb"])
                print(
                    f"[{member_name}:temp-calib] inv_temp={best_inv_temp:.3f} folded={tc_res['folded']} "
                    f"bpb_1={tc_res['bpb_1']:.5f} best_bpb={tc_res['best_bpb']:.5f} "
                    f"toks={tc_res['args_toks']} ({time.perf_counter() - t_tc0:.2f}s)",
                    flush=True,
                )

            del eval_m
            if device.type == "cuda":
                torch.cuda.empty_cache()

    cfg_rel = f"config_m{member_idx}.json"
    w_rel = f"weights_m{member_idx}.pt"
    pc_out = model.param_counts()
    save_cfg = dict(
        cfg,
        use_surface_emb=False,
        use_mtp2=False,
        eval_num_passes=int(best_eval_passes),
        folded_inv_temp=round(float(best_inv_temp), 4),
    )

    if rank == 0:
        # Store 2D projection/head weights in BF16 and 1D/embed in FP32 (~600-780 MiB/member)
        out_sd = {}
        for k, v in best_sd.items():
            if v.is_floating_point() and v.ndim >= 2 and k != "embed.weight":
                out_sd[k] = v.to(dtype=torch.bfloat16).cpu()
            else:
                out_sd[k] = v.to(dtype=torch.float32).cpu()
        _atomic_json_save(save_cfg, os.path.join(out_dir, cfg_rel))
        _atomic_torch_save(out_sd, os.path.join(out_dir, w_rel))
        # Immediately publish Member 0 as standalone fallback checkpoint (`config.json` + `weights.pt`)
        if member_idx == 0:
            _atomic_json_save(save_cfg, os.path.join(out_dir, "config.json"))
            _atomic_torch_save(out_sd, os.path.join(out_dir, "weights.pt"))
            stale_ens = os.path.join(out_dir, "models.json")
            if os.path.exists(stale_ens):
                try:
                    os.remove(stale_ens)
                except OSError:
                    pass
        print(
            f"[{member_name}:done] steps={step} toks={toks_seen/1e9:.3f}B wall={time.perf_counter()-t_wall0:.1f}s "
            f"best_swa={best_name} val_bpb={best_bpb:.5f} eval_passes={best_eval_passes}",
            flush=True,
        )
        del out_sd

    if use_ddp:
        dist.barrier()

    # Deterministic reset of compiled block globals, Dynamo cache, and optimizer/workspace VRAM between members
    del model, opt, ce_ws, swa_snaps, candidates, best_sd
    M.reset_compiled_blocks()
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    if use_ddp:
        dist.barrier()

    return {
        "member_idx": member_idx,
        "member_name": member_name,
        "cfg_rel": cfg_rel,
        "w_rel": w_rel,
        "steps": int(step),
        "toks_seen": int(toks_seen),
        "best_swa": best_name,
        "best_val_bpb": round(best_bpb, 6) if math.isfinite(best_bpb) else None,
        "swa_results": swa_results,
        "loop_pass_probe": loop_pass_probe,
        "probe_history": probe_history,
        "config": save_cfg,
        "param_counts": pc_out,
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
        pg_kw = {"backend": backend, "rank": rank, "world_size": world, "timeout": datetime.timedelta(minutes=30)}
        if device.type == "cuda":
            pg_kw["device_id"] = device
        dist.init_process_group(**pg_kw)

    train_dir = os.path.join(args.data, "train") if os.path.isdir(os.path.join(args.data, "train")) else args.data
    out_dir = args.out
    ce_chunk = int(args.ce_chunk) if device.type == "cuda" else min(int(args.ce_chunk), 1024)

    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    retok_tmp_dir = None
    meta_scanner = None
    try:
        # --------------------------------------------------------- 1. Shared One-Time Corpus Setup
        src_toks, src_offs = load_source_tokens(train_dir)
        src_tok_path = find_source_tokenizer(train_dir)
        src_dec = SourceDecoder(src_tok_path)

        if rank == 0:
            meta_scanner = AsyncMetadataScanner(train_dir, expected_n=len(src_offs), timeout_s=args.meta_timeout_s)
            print(
                f"[init] rank={rank}/{world} dev={device} budget={args.budget:.0f}s ensemble_k={args.ensemble_k} "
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

        toks, offs, doc_indices, retok_tmp_dir, retok_stats = retokenize_corpus_parallel(
            src_toks=src_toks,
            src_offs=src_offs,
            src_dec=src_dec,
            ctok=ctok,
            out_dir=out_dir,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            retok_max_s=float(args.retok_max_s),
            max_docs_override=args.max_docs,
        )
        del src_toks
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

        meta_pending = False
        prompt_hashes = None
        if rank == 0:
            meta_done, raw_meta, meta_s, meta_err = meta_scanner.try_join(wait_s=0.05)
            meta_pending = not meta_done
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

            p1_inc, repo_ids, p1_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set, args.seq_len,
                one_win_per_sess=False, tier_a_frac=1.0, repo_alpha=0.25, res0_rel=0.80, dup_rel=0.35,
            )
            p2_inc, _, p2_stats = compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set, args.seq_len,
                one_win_per_sess=False, tier_a_frac=0.72, repo_alpha=0.25, res0_rel=0.30, dup_rel=0.25,
            )
            plan_obj = (p1_inc, p2_inc, repo_ids, sess_hashes, val_docs, train_probe_docs, meta_pending)
            print(
                f"[data] retok={retok_stats['retok_s']}s ({retok_stats['total_toks']/1e9:.3f}B toks, "
                f"{retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs) pretag={pretag_s}s "
                f"meta={meta_s:.2f}s(pending={meta_pending},err={meta_err}) uniq_prompts={n_uniq_p} "
                f"val_res1={len(val_docs)} train_probe={len(train_probe_docs)} "
                f"p1_kept={p1_stats.get('exp_kept_B', 0)}B p2_kept={p2_stats.get('exp_kept_B', 0)}B "
                f"setup_wall={time.perf_counter() - t_wall0:.1f}s",
                flush=True,
            )
        else:
            plan_obj = None

        if use_ddp:
            plan_box = [plan_obj]
            dist.broadcast_object_list(plan_box, src=0)
            plan_obj = plan_box[0]
        p1_inc, p2_inc, repo_ids, sess_hashes, val_docs, train_probe_docs, meta_pending = plan_obj
        holdout_set = set(val_docs)

        shared_state = {
            "sess_hashes": sess_hashes,
            "val_docs": val_docs,
            "train_probe_docs": train_probe_docs,
            "holdout_set": holdout_set,
            "resampler_p1": GoldenEpochResampler(p1_inc, repo_ids, holdout_set, seed=args.seed),
            "resampler_p2": GoldenEpochResampler(p2_inc, repo_ids, holdout_set, seed=args.seed + 10007),
            "meta_pending": meta_pending,
            "touched_docs": set(),
        }

        # --------------------------------------------------------- 2. Train Member 0 (Wide-24v) & Member 1 (Deep-48v)
        total_deadline = t_wall0 + max(25.0, float(args.budget))
        post_setup_now = time.perf_counter()

        m0_spec = dict(
            hidden=args.m0_hidden,
            inter=args.m0_inter,
            layers=args.m0_layers,
            heads=args.m0_heads,
            kv_heads=args.m0_kv_heads,
            head_dim=args.m0_head_dim,
            loop_start=args.m0_loop_start,
            loop_end=args.m0_loop_end,
            loop_passes=args.m0_loop_passes,
            eval_passes=args.m0_eval_passes,
            lr_muon=args.m0_lr_muon,
        )

        if args.ensemble_k == 1:
            m0_margin = min(float(args.save_margin), 0.35 * max(12.0, total_deadline - post_setup_now))
            m0_info = _train_single_member(
                member_idx=0,
                member_name="m0_wide24",
                m_spec=m0_spec,
                m_seed=args.seed,
                member_deadline=total_deadline,
                member_save_margin=m0_margin,
                args=args,
                out_dir=out_dir,
                ctok=ctok,
                toks=toks,
                offs=offs,
                cats=cats,
                doc_indices=doc_indices,
                prompt_hashes=prompt_hashes,
                shared_state=shared_state,
                meta_scanner=meta_scanner,
                ce_chunk=ce_chunk,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                t_wall0=t_wall0,
            )
            if rank == 0:
                _atomic_json_save({"ensemble_k": 1, "members": [m0_info], "wall_s": round(time.perf_counter() - t_wall0, 2)},
                                  os.path.join(out_dir, "train_summary.json"))
            return

        calib_reserve_s = min(float(args.save_margin), 0.25 * max(20.0, total_deadline - post_setup_now))
        usable_wall = max(16.0, (total_deadline - calib_reserve_s) - post_setup_now)
        m0_wall = usable_wall * float(args.m0_budget_frac)
        m0_deadline = post_setup_now + m0_wall
        m0_margin = min(65.0, 0.25 * m0_wall)

        m0_info = _train_single_member(
            member_idx=0,
            member_name="m0_wide24",
            m_spec=m0_spec,
            m_seed=args.seed,
            member_deadline=m0_deadline,
            member_save_margin=m0_margin,
            args=args,
            out_dir=out_dir,
            ctok=ctok,
            toks=toks,
            offs=offs,
            cats=cats,
            doc_indices=doc_indices,
            prompt_hashes=prompt_hashes,
            shared_state=shared_state,
            meta_scanner=meta_scanner,
            ce_chunk=ce_chunk,
            device=device,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            t_wall0=t_wall0,
        )

        # Synchronized decision on whether enough wall budget remains to train Member 1
        m1_deadline = total_deadline - calib_reserve_s
        run_m1_flag = torch.zeros(1, dtype=torch.int32, device=device)
        if rank == 0:
            m1_avail = m1_deadline - time.perf_counter()
            run_m1_flag.fill_(1 if (m1_avail >= 10.0 or args.max_steps > 0) else 0)
        if use_ddp:
            dist.broadcast(run_m1_flag, src=0)
        if int(run_m1_flag.item()) == 0:
            if rank == 0:
                print("[ensemble] insufficient wall left for m1_deep48; keeping standalone m0_wide24 checkpoint", flush=True)
                _atomic_json_save({"ensemble_k": 1, "members": [m0_info], "wall_s": round(time.perf_counter() - t_wall0, 2)},
                                  os.path.join(out_dir, "train_summary.json"))
            return

        m1_spec = dict(
            hidden=args.m1_hidden,
            inter=args.m1_inter,
            layers=args.m1_layers,
            heads=args.m1_heads,
            kv_heads=args.m1_kv_heads,
            head_dim=args.m1_head_dim,
            loop_start=args.m1_loop_start,
            loop_end=args.m1_loop_end,
            loop_passes=args.m1_loop_passes,
            eval_passes=args.m1_eval_passes,
            lr_muon=args.m1_lr_muon,
        )
        m1_margin = min(75.0, 0.25 * max(10.0, m1_deadline - time.perf_counter()))
        m1_info = _train_single_member(
            member_idx=1,
            member_name="m1_deep48",
            m_spec=m1_spec,
            m_seed=args.seed + 1337,
            member_deadline=m1_deadline,
            member_save_margin=m1_margin,
            args=args,
            out_dir=out_dir,
            ctok=ctok,
            toks=toks,
            offs=offs,
            cats=cats,
            doc_indices=doc_indices,
            prompt_hashes=prompt_hashes,
            shared_state=shared_state,
            meta_scanner=meta_scanner,
            ce_chunk=ce_chunk,
            device=device,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            t_wall0=t_wall0,
        )

        # --------------------------------------------------------- 3. Streaming 2-Member Calibration on Unseen Repos
        t_cal0 = time.perf_counter()
        m0_eval = M._load_single_member(
            os.path.join(out_dir, m0_info["cfg_rel"]),
            os.path.join(out_dir, m0_info["w_rel"]),
            device,
        )
        m1_eval = M._load_single_member(
            os.path.join(out_dir, m1_info["cfg_rel"]),
            os.path.join(out_dir, m1_info["w_rel"]),
            device,
        )
        cal = calibrate_two_member_ensemble(
            m0=m0_eval,
            m1=m1_eval,
            doc_indices=shared_state["val_docs"],
            offs=offs,
            toks=toks,
            cats=cats,
            pb_lens=ctok.pb_lens,
            eos_id=ctok.eos_id,
            seq_len=args.seq_len,
            device=device,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            max_windows_per_doc=args.val_max_windows,
            calib_deadline=total_deadline - 6.0,
        )
        del m0_eval, m1_eval
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if rank == 0:
            dt_cal = time.perf_counter() - t_cal0
            print(
                f"[ensemble-calib] metric={cal['metric']} toks={cal['args_toks']} "
                f"m0_bpb={cal['bpb_m0']:.5f} m1_bpb={cal['bpb_m1']:.5f} ens_bpb={cal['best_bpb']:.5f} "
                f"w=({cal['best_w0']:.2f},{cal['best_w1']:.2f}) beta_geo={cal['best_beta_geo']:.2f} "
                f"inv_temp={cal['best_inv_temp']:.3f} use_ens={cal['use_ensemble']} ({dt_cal:.1f}s)",
                flush=True,
            )
            if cal["use_ensemble"]:
                ens_spec = {
                    "context": int(args.seq_len),
                    "beta_geo": float(cal["best_beta_geo"]),
                    "inv_temp": float(cal["best_inv_temp"]),
                    "members": [
                        {
                            "name": "m0_wide24",
                            "config": m0_info["cfg_rel"],
                            "weights": m0_info["w_rel"],
                            "weight": float(cal["best_w0"]),
                        },
                        {
                            "name": "m1_deep48",
                            "config": m1_info["cfg_rel"],
                            "weights": m1_info["w_rel"],
                            "weight": float(cal["best_w1"]),
                        },
                    ],
                }
                _atomic_json_save(ens_spec, os.path.join(out_dir, "models.json"))
                for dup in ("weights.pt", "config.json"):
                    dup_p = os.path.join(out_dir, dup)
                    if os.path.exists(dup_p):
                        try:
                            os.remove(dup_p)
                        except OSError:
                            pass
            elif cal["best_w1"] > 0.5:
                shutil.copy2(os.path.join(out_dir, m1_info["cfg_rel"]), os.path.join(out_dir, "config.json"))
                shutil.copy2(os.path.join(out_dir, m1_info["w_rel"]), os.path.join(out_dir, "weights.pt"))

            summary = {
                "ensemble_k": 2,
                "calibration": cal,
                "members": [m0_info, m1_info],
                "wall_s": round(time.perf_counter() - t_wall0, 2),
            }
            _atomic_json_save(summary, os.path.join(out_dir, "train_summary.json"))
            print(
                f"[done] K=2 6h run complete: m0_steps={m0_info['steps']} m1_steps={m1_info['steps']} "
                f"wall={summary['wall_s']}s",
                flush=True,
            )

        if use_ddp:
            dist.barrier()

    finally:
        if meta_scanner is not None:
            meta_scanner.close()
        if retok_tmp_dir is not None and rank == 0 and os.path.isdir(retok_tmp_dir):
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
