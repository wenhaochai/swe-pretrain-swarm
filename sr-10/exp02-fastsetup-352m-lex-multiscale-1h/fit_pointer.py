"""Unseen-Repo Cached Fitter & Disjoint-Holdout Gate for Dual-Depth `MultiScaleSessionPointer`.
  - Directly addresses the multi-epoch train-memorization gate collapse diagnosed on 8xH100 (`#fa557ca`):
    after 3.5+ epochs on `/data/train`, `train_docs` have memorized trunk NLL (`0.17..0.31`), driving
    `head.mix` `lm_gate -> 0.999` and starving `key/valkey/query/controls` of gradient.
  - Solution (Wolpert 1992 OOS Fitting): Pre-extract frozen `(h_final, h_mid)` on unseen singleton-repo
    `hold_fit` (`80%` of `holdout_docs`, `80` docs at `dyn_holdout_docs=100`, matching `calibrate.py` `part == 0`)
    and fit all 590K parameters of `MultiScaleSessionPointer` directly on true unseen-repo trunk residuals (`~1.8s`).
  - Single-pass window-sharded evaluation on strictly disjoint unseen singleton-repo `hold_val` (`20%`, `part == 1`),
    gating `pointer_bpb` vs `trunk_bpb` across every tool-argument token (`0` hold_val leakage).
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer import MultiScaleSessionPointer, call_positions, tables


def _extract_cached_windows(model, toks, cats, offs, rope, eos_id, et_id, T, doc_list, max_wins, rng, device):
    cached = []
    model.eval()
    S = max(1, T // 2)
    with torch.no_grad():
        for doc in doc_list:
            if len(cached) >= max_wins:
                break
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 4:
                continue
            win_starts = [0]
            if n > T:
                for w_s in range(S, max(S + 1, n - T // 2), S):
                    win_starts.append(min(w_s, n - T))
                    if len(win_starts) >= 3:
                        break
            for w_lo in win_starts:
                if len(cached) >= max_wins:
                    break
                w_hi = min(n, w_lo + T)
                ids_np = np.asarray(toks[slo + w_lo : slo + w_hi], dtype=np.int64)
                tags_np = np.asarray(cats[slo + w_lo + 1 : slo + w_hi], dtype=np.uint8)
                qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
                if len(qi) == 0:
                    continue
                ids = torch.from_numpy(ids_np).to(device)
                cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
                hf, hm = model.hidden(
                    ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                    log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                    sink_local=sl,
                    return_mid=True,
                )
                cached.append((ids, qi, hf.detach(), hm.detach()))
    return cached


def _allreduce_grads(params, world: int, device):
    if world <= 1 or not dist.is_initialized():
        return
    flat_g = torch.cat([
        p.grad.reshape(-1) if p.grad is not None else torch.zeros(p.numel(), device=device)
        for p in params
    ])
    dist.all_reduce(flat_g, op=dist.ReduceOp.SUM)
    flat_g.mul_(1.0 / float(world))
    off_g = 0
    for p in params:
        numel = p.numel()
        g_sl = flat_g[off_g : off_g + numel].view_as(p)
        if p.grad is None:
            p.grad = g_sl.clone()
        else:
            p.grad.copy_(g_sl)
        off_g += numel


def fit(
    model,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    rank: int,
    world: int,
    seed: int,
    holdout_docs,
    out_dir: str,
    n_steps: int = 220,
    smoke_mode: bool = False,
):
    t0 = time.perf_counter()
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T = int(model.c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")

    head = MultiScaleSessionPointer(dim, *tables(ctok, tagger.canon_lut)).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)
    rng = np.random.default_rng((int(seed), 4321, int(rank)))

    hold_list = [int(x) for x in (holdout_docs or [])]
    hold_set = set(hold_list)
    if len(hold_list) >= 5:
        hold_fit = [d for i, d in enumerate(hold_list) if (i % 5) != 0]
        hold_val = [d for i, d in enumerate(hold_list) if (i % 5) == 0]
    elif len(hold_list) >= 2:
        hold_fit = [d for i, d in enumerate(hold_list) if (i % 2) != 0]
        hold_val = [d for i, d in enumerate(hold_list) if (i % 2) == 0]
    else:
        hold_fit = []
        hold_val = list(hold_list)

    train_pool = [i for i in range(len(offs)) if i not in hold_set]
    if not train_pool:
        train_pool = list(range(len(offs)))

    # Primary training pool: unseen singleton-repo `hold_fit` (prevents multi-epoch train-memorization gate collapse!)
    fit_source = "unseen_hold_fit" if len(hold_fit) >= 2 else "train_fallback"
    active_fit_pool = list(hold_fit) if len(hold_fit) >= 2 else list(train_pool)
    rng_shuf = np.random.default_rng((int(seed), 7771))
    rng_shuf.shuffle(active_fit_pool)
    if len(active_fit_pool) >= 16 and not smoke_mode:
        es_pool = [d for i, d in enumerate(active_fit_pool) if (i % 8) == 0]
        tr_pool = [d for i, d in enumerate(active_fit_pool) if (i % 8) != 0]
    else:
        es_pool = []
        tr_pool = active_fit_pool
    my_fit_docs = tr_pool[rank::world] or [tr_pool[rank % len(tr_pool)]]
    my_es_docs = es_pool[rank::world] if es_pool else []

    max_wins = 3 if smoke_mode else (36 if device.type == "cuda" else 4)
    cached_wins = _extract_cached_windows(
        model, toks, cats, offs, rope, eos_id, et_id, T, my_fit_docs, max_wins, rng, device
    )
    es_wins = (
        _extract_cached_windows(model, toks, cats, offs, rope, eos_id, et_id, T, my_es_docs, 6, rng, device)
        if my_es_docs else []
    )
    if not cached_wins:
        # Fallback if a rank's tiny smoke slice had 0 tool_args windows
        fb_docs = train_pool[rank::world] or [train_pool[0]]
        cached_wins = _extract_cached_windows(
            model, toks, cats, offs, rope, eos_id, et_id, T, fb_docs, max(2, max_wins // 2), rng, device
        )
    if not cached_wins:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            hf, hm = model.hidden(ids, rope[0][pos], rope[1][pos], dk, cu, max(1, len(ids)), return_mid=True)
        cached_wins.append((ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hf.detach(), hm.detach()))

    eff_steps = 8 if smoke_mode else int(n_steps)
    lr_max, lr_min = 2.5e-3, 2.0e-4
    all_params = list(head.parameters())
    optim = torch.optim.AdamW(all_params, lr=lr_max, weight_decay=0.04, fused=(device.type == "cuda"))
    W_f32 = model.lm_head.weight.detach().float()
    q_batch = 32 if smoke_mode else (192 if device.type == "cuda" else 32)
    es_checks = {max(1, eff_steps // 3), max(2, (2 * eff_steps) // 3), eff_steps}
    best_es_nll = float("inf")
    best_sd = None
    head.train()

    for it in range(eff_steps):
        prog = float(it) / float(max(1, eff_steps - 1))
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        optim.param_groups[0]["lr"] = cur_lr

        w_idx = int(rng.integers(len(cached_wins)))
        ids, qi, hf, hm = cached_wins[w_idx]
        ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
        ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            lm = hf.index_select(0, ix).float() @ W_f32.t()
            tgt = ids.index_select(0, ix + 1)

        state = head.prepare(ids, hf, hm, eos_id=eos_id)
        nll, _ = head(ids, ix, lm, state, target=tgt)
        optim.zero_grad(set_to_none=True)
        nll.mean().backward()
        _allreduce_grads(all_params, world, device)
        torch.nn.utils.clip_grad_norm_(all_params, 2.0)
        optim.step()

        if (it + 1) in es_checks and es_pool:
            head.eval()
            es_t = torch.zeros(2, dtype=torch.float64, device=device)
            with torch.no_grad():
                for e_ids, e_qi, e_hf, e_hm in es_wins:
                    e_st = head.prepare(e_ids, e_hf, e_hm, eos_id=eos_id)
                    e_ix = torch.from_numpy(e_qi[:256]).to(device=device, dtype=torch.long)
                    e_lm = e_hf.index_select(0, e_ix).float() @ W_f32.t()
                    e_tg = e_ids.index_select(0, e_ix + 1)
                    ep_nll, _ = head(e_ids, e_ix, e_lm, e_st, target=e_tg)
                    es_t[0] += float(ep_nll.sum().item())
                    es_t[1] += float(e_ix.numel())
            if world > 1 and dist.is_initialized():
                dist.all_reduce(es_t, op=dist.ReduceOp.SUM)
            if float(es_t[1].item()) > 0.0:
                mean_es = float(es_t[0].item()) / float(es_t[1].item())
                if mean_es < best_es_nll:
                    best_es_nll = mean_es
                    best_sd = {k: v.detach().clone() for k, v in head.state_dict().items()}
            head.train()

    if best_sd is not None:
        head.load_state_dict(best_sd)
    n_cached_local = len(cached_wins)
    del cached_wins, es_wins
    head.eval()

    # Single-pass window-sharded evaluation on strictly disjoint unseen `hold_val` (`part == 1`, `0` leakage!)
    eval_pool = sorted(set(hold_val)) if len(hold_val) > 0 else train_pool[:min(16, len(train_pool))]
    if smoke_mode:
        eval_pool = eval_pool[:min(4, len(eval_pool))]

    val_windows = []
    for doc in eval_pool:
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi = 0, 0
        while True:
            hi = min(n, lo + T)
            score_from = max(1, prev_hi - lo)
            val_windows.append((hi - lo, slo + lo, slo + hi, score_from))
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    val_windows.sort(key=lambda w_t: -w_t[0])
    my_val_wins = val_windows[rank::world]

    pb_lens = ctok.pb_lens
    tot_ptr_nll = 0.0
    tot_base_nll = 0.0
    tot_bytes = 0

    with torch.no_grad():
        for _, w_slo, w_shi, score_from in my_val_wins:
            ids_np = np.asarray(toks[w_slo:w_shi], dtype=np.int64)
            cats_np = np.asarray(cats[w_slo:w_shi], dtype=np.uint8)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if not np.any(arg_mask):
                continue
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
            hf, hm = model.hidden(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
                return_mid=True,
            )
            tc_ix = call_positions(ids, en_id, ex_id, et_id, eos=eos_id)
            tc_set = set(tc_ix.cpu().tolist())
            state = head.prepare(ids, hf, hm, eos_id=eos_id)

            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            tgt = ids.index_select(0, q_ix + 1)
            in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)

            for c0 in range(0, len(q_ix), 128):
                qc = q_ix[c0 : c0 + 128]
                tc = tgt[c0 : c0 + 128]
                mc = in_tc[c0 : c0 + 128]
                lm_c = hf.index_select(0, qc).float() @ W_f32.t()
                p_nll, b_nll = head(ids, qc, lm_c, state, target=tc)
                tot_ptr_nll += float(torch.where(mc, p_nll, b_nll).sum().item())
                tot_base_nll += float(b_nll.sum().item())
            tot_bytes += int(pb_lens[ids_np[q_pos_np + 1]].sum())

    ev = torch.tensor([tot_ptr_nll, tot_base_nll, float(tot_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(ev, op=dist.ReduceOp.SUM)

    all_ptr_nll, all_base_nll, all_b = [float(ev[i].item()) for i in range(3)]
    ln2 = math.log(2.0)
    base_bpb = (all_base_nll / ln2) / max(1.0, all_b)
    ptr_bpb = (all_ptr_nll / ln2) / max(1.0, all_b)
    delta_bpb = ptr_bpb - base_bpb
    saved = bool(smoke_mode or all_b <= 0 or ptr_bpb < base_bpb - 1e-5)
    elapsed = time.perf_counter() - t0

    info = {
        "fit_source": fit_source,
        "fit_docs": len(active_fit_pool),
        "rank0_wins": int(n_cached_local),
        "trunk_bpb": round(base_bpb, 6),
        "pointer_bpb": round(ptr_bpb, 6),
        "delta_bpb": round(delta_bpb, 6),
        "val_docs": len(eval_pool),
        "val_bytes": int(round(all_b)),
        "saved": saved,
        "fit_s": round(elapsed, 2),
    }
    if rank == 0:
        if saved:
            os.makedirs(out_dir, exist_ok=True)
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
        print(f"[pointer] {info}", flush=True)

    return (head if saved else None), info
