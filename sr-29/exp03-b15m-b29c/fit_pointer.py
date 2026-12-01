"""Fast Cached Post-TTA Unseen-Repo Fitter & Exact All-Token Evaluator for 2-Head Dual-Depth
6-View 10-Order `<eos>`-Isolated `SessionPointer` (and Post-Pointer `RenderCopy+User+t2` Bonus).

Upgrades over exp04 `fit_pointer.py`:
  1. Trains and validates directly on **exact post-TTA ensemble log-probabilities** (zero pre-TTA vs
     post-TTA calibration mismatch) cached in compact FP16 at query rows only.
  2. Uses **dual-depth multi-member representations** (`[h_final, h_mid]` per member via
     `mk.logits_and_h_row(..., return_mid=dual_depth)`) with a 2-head continuous cache (`n_heads=2,
     head_dim=64`) and per-chunk RMSNorm (`norm_chunk=D`).
  3. Passes `eos_id` to both `SessionPointer.prepare()` and `call_positions()` for strict cross-doc
     isolation.
  4. Exact inference-identical all-argument-token validation on disjoint unseen-repo `cal_eval_docs`,
     restoring the best validation checkpoint and saving ONLY if `delta < -1e-4`.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from pointer import SessionPointer, call_positions, tables


@torch.no_grad()
def _post_tta_ens_lp_and_h(members_m, ids_1d, ids_list, ens_w, ens_tau, q_ix, dual_depth: bool):
    """Run all ensemble members with their exact Stage-1 TTA configs on one window and return:
    `(lp_q_fp16 [len(q_ix), V], h_cat_bf16 [T, K*D*(2 if dual_depth else 1)])`.
    """
    hs = []
    lp_q = None
    for mk, wk, tk in zip(members_m, ens_w, ens_tau):
        out_k, h_k = mk.logits_and_h_row(ids_1d, ids_list, return_mid=dual_depth)
        hs.append(h_k.to(torch.bfloat16) if h_k.is_cuda else h_k.float())
        wk_f = float(wk)
        if wk_f <= 1e-9:
            del out_k
            continue
        lk_q = out_k.index_select(0, q_ix).float()
        del out_k
        tk_f = float(tk)
        if abs(tk_f - 1.0) > 1e-4:
            lk_q.mul_(1.0 / tk_f)
        lk_q = F.log_softmax(lk_q, dim=-1)
        lk_q.add_(math.log(wk_f))
        if lp_q is None:
            lp_q = lk_q
        else:
            torch.logaddexp(lp_q, lk_q, out=lp_q)
            del lk_q
    h_cat = hs[0] if len(hs) == 1 else torch.cat(hs, dim=-1)
    del hs
    lp_q_store = lp_q.clamp_min(-60.0).to(torch.float16) if lp_q.is_cuda else lp_q
    return lp_q_store, h_cat


@torch.no_grad()
def _eval_cached_val(head, val_windows, eos_id, device, world):
    """Exact inference-identical all-argument-token BPB evaluation on pre-cached post-TTA `cal_eval_docs`."""
    head.eval()
    tot_ptr_nll = 0.0
    tot_base_nll = 0.0
    tot_bytes = 0.0
    for ids, h_cat, q_ix, lp_q, tgt, in_tc, n_byt in val_windows:
        state = head.prepare(ids, h_cat, eos_id=eos_id)
        for c0 in range(0, len(q_ix), 128):
            qc = q_ix[c0 : c0 + 128]
            tc = tgt[c0 : c0 + 128]
            mc = in_tc[c0 : c0 + 128]
            lm_c = lp_q[c0 : c0 + 128].float()
            p_nll, b_nll = head(ids, h_cat, qc, lm_c, state, target=tc)
            eff_nll = torch.where(mc, p_nll, b_nll)
            tot_ptr_nll += float(eff_nll.double().sum().item())
            tot_base_nll += float(b_nll.double().sum().item())
        tot_bytes += float(n_byt)

    ev = torch.tensor([tot_ptr_nll, tot_base_nll, tot_bytes], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(ev, op=dist.ReduceOp.SUM)
    all_ptr, all_base, all_b = float(ev[0].item()), float(ev[1].item()), float(ev[2].item())
    ln2 = math.log(2.0)
    bpb_base = (all_base / ln2) / max(1.0, all_b)
    bpb_ptr = (all_ptr / ln2) / max(1.0, all_b)
    return bpb_base, bpb_ptr, int(round(all_b))


def fit(
    members_m, ctok, toks, cats, offs, tagger, rank, world, seed,
    holdout, out, ptr_fit_docs=None, n_iters: int = 160,
    ens_w=None, ens_tau=None, save_name: str = "pointer_ens.pt",
    dual_depth: bool = True, n_heads: int = 2, head_dim: int = 64,
):
    """Train 2-head dual-depth 6-view 10-order `<eos>`-isolated SessionPointer on cached post-TTA
    unseen-repo `ptr_fit_docs` with periodic exact all-token validation on disjoint `cal_eval_docs`.
    """
    t0 = time.perf_counter()
    if not isinstance(members_m, (list, tuple)):
        members_m = [members_m]
    K = len(members_m)
    if ens_w is None:
        ens_w = [1.0 / K] * K
    if ens_tau is None:
        ens_tau = [1.0] * K

    device = members_m[0].device
    base_d = int(members_m[0].model.c["hidden"])
    tot_d = sum(int(mk.model.c["hidden"]) for mk in members_m)
    dim = tot_d * (2 if dual_depth else 1)
    T = int(members_m[0].context)
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")
    pb_lens = ctok.pb_lens

    head = SessionPointer(
        dim, *tables(ctok, tagger.canon_lut),
        h_drop=0.15, n_heads=n_heads, head_dim=head_dim, norm_chunk=base_d,
    ).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    proj_params, gate_params = [], []
    for name, p in head.named_parameters():
        if name.startswith(("key.", "valkey.", "query.", "controls.0.")):
            proj_params.append(p)
        else:
            gate_params.append(p)
    lr_max, lr_min = 2.5e-3, 2.5e-4
    optim = torch.optim.AdamW(
        [
            {"params": proj_params, "weight_decay": 0.05},
            {"params": gate_params, "weight_decay": 0.005},
        ],
        lr=lr_max,
        fused=(device.type == "cuda"),
    )

    rng = np.random.default_rng((int(seed), 4321, int(rank)))
    if ptr_fit_docs is not None and len(ptr_fit_docs) > 0:
        fit_pool = list(sorted(set(int(x) for x in ptr_fit_docs)))
        pool_tag = f"unseen_ptr_fit({len(fit_pool)})"
    else:
        fit_pool = list(sorted(set(range(len(offs))) - set(holdout)))
        pool_tag = f"train_fallback({len(fit_pool)})"
    if not fit_pool:
        fit_pool = list(range(len(offs)))

    my_fit_docs = fit_pool[rank::world]
    if not my_fit_docs:
        my_fit_docs = [fit_pool[rank % len(fit_pool)]]

    n_steps = max(1, int(n_iters))
    if rank == 0:
        print(
            f"[pointer] caching post-TTA & fitting 2-head dual-depth={dual_depth} 6-view SessionPointer "
            f"(K={K}, dim={dim}, heads={n_heads}x{head_dim}) on {pool_tag} for {n_steps} steps "
            f"(exact eval on {len(holdout)} unseen cal_eval docs)...",
            flush=True,
        )

    # 1. Pre-cache post-TTA unseen-repo training windows once per rank
    cached_fit = []
    max_fit_wins = 16 if (device.type == "cuda" and K >= 3) else (24 if device.type == "cuda" else 4)
    max_q_fit = 2048 if device.type == "cuda" else 512
    with torch.no_grad():
        for doc in my_fit_docs:
            if len(cached_fit) >= max_fit_wins:
                break
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 4:
                continue
            w_lo = 0 if n <= T else int(rng.integers(0, n - T + 1))
            w_hi = min(n, w_lo + T)
            ids_np = np.asarray(toks[slo + w_lo : slo + w_hi], dtype=np.int64)
            tags_np = np.asarray(cats[slo + w_lo + 1 : slo + w_hi], dtype=np.uint8)
            qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(qi) == 0:
                qi = np.arange(len(ids_np) - 1, dtype=np.int64)
            if len(qi) > max_q_fit:
                qi = np.sort(rng.choice(qi, size=max_q_fit, replace=False))
            ids = torch.from_numpy(ids_np).to(device)
            q_ix = torch.from_numpy(qi).to(device=device, dtype=torch.long)
            lp_q, h_cat = _post_tta_ens_lp_and_h(
                members_m, ids, ids_np.tolist(), ens_w, ens_tau, q_ix, dual_depth=dual_depth
            )
            tgt = ids.index_select(0, q_ix + 1)
            cached_fit.append((ids, q_ix, lp_q, tgt, h_cat))

    if not cached_fit:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids_np = np.asarray(toks[slo:shi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        q_ix = torch.arange(max(1, len(ids) - 1), dtype=torch.long, device=device)
        with torch.no_grad():
            lp_q, h_cat = _post_tta_ens_lp_and_h(
                members_m, ids, ids_np.tolist(), ens_w, ens_tau, q_ix, dual_depth=dual_depth
            )
            tgt = ids.index_select(0, q_ix + 1)
        cached_fit.append((ids, q_ix, lp_q, tgt, h_cat))

    # 2. Pre-cache disjoint unseen-repo `cal_eval_docs` windows sharded BY ARGUMENT-BEARING WINDOW across ranks
    eval_pool = list(holdout) if len(holdout) > 0 else fit_pool[: min(8, len(fit_pool))]
    all_val_specs = []
    for doc_ord, doc in enumerate(eval_pool):
        slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
        has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
        shi_ne = shi - int(has_eos)
        n = shi_ne - slo
        if n < 2:
            continue
        lo, prev_hi, w_ord = 0, 0, 0
        while True:
            hi = min(n, lo + T)
            score_from = max(1, prev_hi - lo)
            c_sl = np.asarray(cats[slo + lo + score_from : slo + hi], dtype=np.uint8)
            if np.any((c_sl == 6) | (c_sl == 7)):
                all_val_specs.append((w_ord, -(hi - lo), doc_ord, int(doc), int(slo), int(lo), int(hi), int(prev_hi)))
                w_ord += 1
            if hi >= n:
                break
            prev_hi = hi
            lo += S
    # Round-robin across unseen `cal_eval_docs` first (`w_ord`), then longest window first (`-(hi - lo)`)
    all_val_specs.sort(key=lambda x: (x[0], x[1], x[2]))
    max_val_total = (24 * max(1, int(world))) if device.type == "cuda" else (4 * max(1, int(world)))
    if len(all_val_specs) > max_val_total:
        all_val_specs = all_val_specs[:max_val_total]
    # Re-sort kept windows longest-first before interleaved rank sharding for equal per-rank work
    all_val_specs.sort(key=lambda x: x[1])
    my_val_specs = all_val_specs[rank::world]

    cached_val = []
    with torch.no_grad():
        for (_word, _neg_wlen, _dord, _doc, slo, lo, hi, prev_hi) in my_val_specs:
            ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
            cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
            score_from = max(1, prev_hi - lo)
            arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
            if np.any(arg_mask):
                q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                ids = torch.from_numpy(ids_np).to(device)
                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                lp_q, h_cat = _post_tta_ens_lp_and_h(
                    members_m, ids, ids_np.tolist(), ens_w, ens_tau, q_ix, dual_depth=dual_depth
                )
                tc_ix = call_positions(ids, en_id, ex_id, et_id, eos_id=eos_id)
                tc_set = set(tc_ix.cpu().tolist())
                tgt = ids.index_select(0, q_ix + 1)
                in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)
                n_byt = int(pb_lens[ids_np[q_pos_np + 1]].sum())
                cached_val.append((ids, h_cat, q_ix, lp_q, tgt, in_tc, n_byt))

    if rank == 0:
        print(
            f"[pointer] cached {len(cached_fit)} fit wins & {len(cached_val)} val wins on rank 0 "
            f"in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # 3. Distributed AdamW training with exact post-TTA validation checkpointing
    q_batch = 192 if device.type == "cuda" else 32
    eval_every = max(1, n_steps // 4)
    eval_steps = sorted(set([min(n_steps, eval_every * m) for m in (1, 2, 3, 4)] + [n_steps]))

    best_ptr_bpb = float("inf")
    base_bpb_ref = float("inf")
    val_bytes_ref = 0
    best_step = 0
    best_sd = None

    for it in range(1, n_steps + 1):
        head.train()
        prog = float(it - 1) / float(max(1, n_steps - 1))
        cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optim.param_groups:
            pg["lr"] = cur_lr

        w_idx = int(rng.integers(len(cached_fit)))
        ids, q_ix, lp_q, tgt_all, h_cat = cached_fit[w_idx]
        nq = int(q_ix.numel())
        sel_np = rng.choice(nq, size=q_batch, replace=(nq < q_batch))
        sel = torch.from_numpy(sel_np).to(device=device, dtype=torch.long)
        ix = q_ix.index_select(0, sel)
        lm = lp_q.index_select(0, sel).float()
        tgt = tgt_all.index_select(0, sel)

        state = head.prepare(ids, h_cat, eos_id=eos_id)
        nll, base = head(ids, h_cat, ix, lm, state, target=tgt)
        optim.zero_grad(set_to_none=True)
        nll.mean().backward()
        if world > 1 and dist.is_initialized():
            grad = torch.cat([p.grad.reshape(-1) for p in head.parameters()])
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            grad.mul_(1.0 / float(world))
            off_g = 0
            for p in head.parameters():
                numel = p.numel()
                p.grad.copy_(grad[off_g : off_g + numel].view_as(p))
                off_g += numel
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        optim.step()

        if it in eval_steps:
            bpb_base, bpb_ptr, n_byt = _eval_cached_val(head, cached_val, eos_id, device, world)
            base_bpb_ref = bpb_base
            val_bytes_ref = n_byt
            if bpb_ptr < best_ptr_bpb:
                best_ptr_bpb = bpb_ptr
                best_step = it
                best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            if rank == 0:
                print(
                    f"[pointer] step={it:3d}/{n_steps} lr={cur_lr:.5f} "
                    f"train_nll={float(nll.detach().mean().item()):.4f}/{float(base.detach().mean().item()):.4f} "
                    f"val_bpb={bpb_base:.5f}->{bpb_ptr:.5f} (delta={bpb_ptr - bpb_base:+.5f}, bytes={n_byt})",
                    flush=True,
                )

    del cached_fit, cached_val
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if best_sd is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    head.eval()

    delta = best_ptr_bpb - base_bpb_ref
    keep_ptr = (val_bytes_ref > 0) and (delta < -1e-4)
    elapsed = time.perf_counter() - t0
    if rank == 0:
        print(
            f"[pointer post-TTA unseen-cal_eval] best_step={best_step} bpb_base={base_bpb_ref:.5f} -> "
            f"bpb_ptr={best_ptr_bpb:.5f} (delta={delta:+.5f}) bytes={val_bytes_ref} "
            f"keep={keep_ptr} elapsed={elapsed:.2f}s",
            flush=True,
        )
        if keep_ptr:
            torch.save(head.state_dict(), os.path.join(out, save_name))
    info = {
        "bpb_base": round(base_bpb_ref, 6),
        "bpb_ptr": round(best_ptr_bpb, 6),
        "delta": round(delta, 6),
        "best_step": int(best_step),
        "val_bytes": int(val_bytes_ref),
        "keep": bool(keep_ptr),
        "n_views": int(head.n_views),
        "n_heads": int(n_heads),
        "head_dim": int(head_dim),
        "dual_depth": bool(dual_depth),
        "ptr_in_dim": int(dim),
        "fit_s": round(elapsed, 2),
    }
    return (head if keep_ptr else None), info
