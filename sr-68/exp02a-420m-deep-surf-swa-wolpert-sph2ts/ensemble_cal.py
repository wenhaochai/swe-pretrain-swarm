"""Holdout trunk comparison (Final vs SWA) and distributed Probability-Space Ensemble Calibration.

Strictly operates on `/data/train` unseen-repo holdout docs only (zero dev access).
"""
import json
import math
import os
import time
from typing import List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def shard_docs_balanced(doc_ids, offs, rank: int, world: int, max_len: int = 32768):
    """LPT (longest-processing-time-first) greedy sharding of doc_ids across `world` ranks to prevent NCCL skew."""
    items = sorted([int(d) for d in doc_ids], key=lambda d: min(max_len, max(1, int(offs[d, 1]) - int(offs[d, 0]))), reverse=True)
    loads = [0] * max(1, int(world))
    buckets = [[] for _ in range(max(1, int(world)))]
    for d in items:
        r = min(range(len(loads)), key=lambda i: loads[i])
        buckets[r].append(d)
        loads[r] += min(max_len, max(1, int(offs[d, 1]) - int(offs[d, 0])))
    return buckets[int(rank)]


@torch.no_grad()
def eval_trunk_holdout_bpb(
    model,
    ctok,
    toks,
    cats,
    offs,
    holdout,
    rank: int,
    world: int,
) -> Tuple[float, int]:
    """Fast static trunk holdout tool_args BPB over unseen-repo holdout docs (for Final vs SWA check)."""
    import model as M

    device = model.embed.weight.device
    T = int(model.c["seq_len"])
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        tid = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if tid is None else int(tid)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    my_docs = shard_docs_balanced(holdout, offs, rank, world, max_len=T)
    nll_sum = 0.0
    bytes_sum = 0.0
    W = model.lm_head.weight.detach()

    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo = hi - T
        if hi - lo < 4:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        arg_pos_np = np.flatnonzero((tags_np == 6) | (tags_np == 7))
        if len(arg_pos_np) == 0:
            continue
        ids = torch.from_numpy(ids_np).to(device)
        arg_pos = torch.from_numpy(arg_pos_np).to(device=device, dtype=torch.long)
        arg_tgt = ids[arg_pos + 1]
        arg_bytes = float(ctok.pb_lens[ids_np[arg_pos_np + 1]].sum())

        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
        sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
        h = model.hidden(
            ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
            log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
            sink_local=sl,
        )
        hq = h[arg_pos]
        Wd = W.to(hq.dtype)
        for a in range(0, len(arg_pos), 2048):
            b = min(a + 2048, len(arg_pos))
            lg = (hq[a:b] @ Wd.t()).float()
            nll_sum += float(F.cross_entropy(lg, arg_tgt[a:b], reduction="sum").item())
        bytes_sum += arg_bytes

    st = torch.tensor([nll_sum, bytes_sum], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(st)
    ns, bs = float(st[0].item()), float(st[1].item())
    bpb = (ns / math.log(2.0)) / max(1.0, bs)
    return bpb, int(bs)


def calibrate_ensemble_mixture(
    out_dir: str,
    member_rels: List[str],
    ctok,
    toks,
    cats,
    offs,
    holdout,
    device: torch.device,
    rank: int,
    world: int,
    steps: int = 80,
) -> dict:
    """Calibrate convex mixture weights w_k and inverse temperatures inv_T_k across K saved members
    on the unseen-repo /data/train holdout docs (distributed across all ranks).
    """
    import model as M

    t0 = time.perf_counter()
    K = len(member_rels)
    my_docs = shard_docs_balanced(holdout, offs, rank, world, max_len=32768)

    # Collect holdout slices once
    doc_slices = []
    local_tgts = []
    local_bytes = 0.0
    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        # Use max context across members (loaded below) — clip after checking first member
        doc_slices.append((doc, lo, hi))

    member_arg_logits = []  # list of K tensors [N_loc, V] in bf16 (or fp32 on cpu)
    store_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    member_bpbs = []

    for k, rel in enumerate(member_rels):
        mdir = os.path.join(out_dir, rel)
        runner = M._load_single_runner(mdir, device, shared_tok=ctok)
        T_ctx = runner.context
        chunks = []
        if k == 0:
            local_tgts = []
            local_bytes = 0.0
        nll_k = 0.0

        for doc, lo0, hi0 in doc_slices:
            lo, hi = lo0, hi0
            if hi - lo > T_ctx:
                lo = hi - T_ctx
            if hi - lo < 4:
                continue
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
            arg_pos_np = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(arg_pos_np) == 0:
                continue
            ids_2d = torch.from_numpy(ids_np)[None]  # CPU [1, L]
            lg = runner.logits(ids_2d)[0]  # [L, V] float32 on device
            arg_pos = torch.from_numpy(arg_pos_np).to(device=device, dtype=torch.long)
            arg_tgt = torch.from_numpy(ids_np[arg_pos_np + 1]).to(device=device, dtype=torch.long)
            lg_arg = lg[arg_pos]
            nll_k += float(F.cross_entropy(lg_arg, arg_tgt, reduction="sum").item())
            chunks.append(lg_arg.to(store_dt).contiguous())
            if k == 0:
                local_tgts.append(arg_tgt)
                local_bytes += float(ctok.pb_lens[ids_np[arg_pos_np + 1]].sum())
            del lg

        del runner
        if device.type == "cuda":
            torch.cuda.empty_cache()

        st_k = torch.tensor([nll_k, local_bytes], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(st_k)
        bpb_k = (float(st_k[0].item()) / math.log(2.0)) / max(1.0, float(st_k[1].item()))
        member_bpbs.append(round(bpb_k, 6))
        if chunks:
            member_arg_logits.append(torch.cat(chunks, dim=0))
        else:
            member_arg_logits.append(torch.empty((0, ctok.vocab_size), dtype=store_dt, device=device))

    tgts_all = torch.cat(local_tgts, dim=0) if local_tgts else torch.empty(0, dtype=torch.long, device=device)
    tot_stats = torch.tensor([float(tgts_all.numel()), local_bytes], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(tot_stats)
    tot_toks = max(1.0, float(tot_stats[0].item()))
    tot_bytes = max(1.0, float(tot_stats[1].item()))

    def _eval_params(w_vec: List[float], inv_t_vec: List[float]) -> float:
        nll_s = 0.0
        N_loc = int(tgts_all.shape[0])
        lw = [math.log(max(1e-12, x)) for x in w_vec]
        with torch.no_grad():
            for a in range(0, N_loc, 1024):
                b = min(a + 1024, N_loc)
                mix = None
                for k in range(K):
                    row = member_arg_logits[k][a:b].float()
                    if inv_t_vec[k] != 1.0:
                        row = row * inv_t_vec[k]
                    lp = F.log_softmax(row, dim=-1) + lw[k]
                    mix = lp if mix is None else torch.logaddexp(mix, lp)
                nll_s += float(F.nll_loss(mix, tgts_all[a:b], reduction="sum").item())
        t_s = torch.tensor([nll_s], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(t_s)
        return (float(t_s.item()) / math.log(2.0)) / tot_bytes

    unif_w = [1.0 / K] * K
    unif_t = [1.0] * K
    bpb_uniform = _eval_params(unif_w, unif_t)

    # Optimize 2K scalars (alpha, beta) with gentle L2 prior toward uniform (0, 0)
    alpha = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
    beta = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.Adam([alpha, beta], lr=0.08)
    N_loc = int(tgts_all.shape[0])

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        acc_grad_a = torch.zeros_like(alpha)
        acc_grad_b = torch.zeros_like(beta)

        for a in range(0, N_loc, 1024):
            b = min(a + 1024, N_loc)
            w = F.softmax(alpha, dim=0)
            lw = torch.log(w.clamp_min(1e-12))
            inv_t = torch.exp(beta.clamp(-0.35, 0.35))
            mix = None
            for k in range(K):
                row = member_arg_logits[k][a:b].float() * inv_t[k]
                lp = F.log_softmax(row, dim=-1) + lw[k]
                mix = lp if mix is None else torch.logaddexp(mix, lp)
            loss_c = F.nll_loss(mix, tgts_all[a:b], reduction="sum") / tot_toks
            ga, gb = torch.autograd.grad(loss_c, (alpha, beta))
            acc_grad_a.add_(ga)
            acc_grad_b.add_(gb)

        if world > 1 and dist.is_initialized():
            dist.all_reduce(acc_grad_a)
            dist.all_reduce(acc_grad_b)

        # Gentle prior prevents overfitting 2K scalars on 24 holdout docs
        alpha.grad = acc_grad_a + 1e-3 * alpha.detach()
        beta.grad = acc_grad_b + 5e-3 * beta.detach()
        opt.step()

    with torch.no_grad():
        cal_w = [float(x) for x in F.softmax(alpha, dim=0).cpu().tolist()]
        cal_t = [float(x) for x in torch.exp(beta.clamp(-0.35, 0.35)).cpu().tolist()]
    bpb_cal = _eval_params(cal_w, cal_t)

    if bpb_cal <= bpb_uniform:
        best_w, best_t, best_bpb = cal_w, cal_t, bpb_cal
        mode = "calibrated"
    else:
        best_w, best_t, best_bpb = unif_w, unif_t, bpb_uniform
        mode = "uniform"

    best_single = min(member_bpbs)
    ens_cfg = {
        "members": list(member_rels),
        "weights": [round(x, 6) for x in best_w],
        "inv_temps": [round(x, 6) for x in best_t],
        "calibration": {
            "mode": mode,
            "cal_s": round(time.perf_counter() - t0, 2),
            "holdout_docs": len(holdout),
            "holdout_arg_toks": int(tot_toks),
            "holdout_arg_bytes": int(tot_bytes),
            "member_bpbs": member_bpbs,
            "best_single_bpb": round(best_single, 6),
            "uniform_ens_bpb": round(bpb_uniform, 6),
            "calibrated_ens_bpb": round(bpb_cal, 6),
            "ensemble_gain_vs_best_single": round(best_bpb - best_single, 6),
        },
    }
    if rank == 0:
        with open(os.path.join(out_dir, "ensemble.json"), "w") as f:
            json.dump(ens_cfg, f, indent=2)
        print(
            f"[ensemble cal] t={ens_cfg['calibration']['cal_s']:.2f}s K={K} members={member_bpbs} | "
            f"best_single={best_single:.5f} -> unif={bpb_uniform:.5f} cal={bpb_cal:.5f} "
            f"(gain={best_bpb - best_single:+.5f} BPB, mode={mode}) "
            f"w={ens_cfg['weights']} invT={ens_cfg['inv_temps']}",
            flush=True,
        )
    del member_arg_logits
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ens_cfg
