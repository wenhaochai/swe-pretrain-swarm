"""Fast Cached Unseen-Repo Fitter & Exact All-Token Evaluator for 5-view 10-order `<eos>`-isolated
`SessionPointer` on either a single model or a probability-space ensemble of models.

Fixes the `exp03` multi-epoch overfit failure (768 steps on 128 docs -> +0.00018) via:
  1. Pre-cached unseen-repo `ptr_fit_docs` windows (up to 24 windows/rank = 192 distinct windows on 8 GPUs)
  2. 160 distributed AdamW steps (1 step/batch, q_batch=192/rank = 1,536 queries/step) with
     decoupled weight decay (`wd=0.05` on high-dim `h` projections, `wd=0.005` on low-dim gates)
  3. Exact inference-identical all-argument-token evaluation on disjoint `cal_eval_docs`
     (with `<tool_call>` `call_positions` gating) at checkpoints `{40, 80, 120, 160}`,
     restoring the best validation checkpoint and saving ONLY if `best_ptr_bpb < base_bpb - 1e-4`.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M
from pointer import SessionPointer, call_positions, tables


def _ensemble_log_probs_rows(hs, models, ix, ens_w, ens_tau):
    """Exact probability-space log-mixture at selected row indices `ix`."""
    if len(models) == 1:
        W = models[0].lm_head.weight.to(hs[0].dtype)
        logits = (hs[0].index_select(0, ix) @ W.T).float()
        if abs(float(ens_tau[0]) - 1.0) > 1e-4:
            logits = logits / float(ens_tau[0])
        return F.log_softmax(logits, dim=-1)
    acc = None
    for k, (hk, mk) in enumerate(zip(hs, models)):
        wk = float(ens_w[k])
        if wk <= 1e-9:
            continue
        Wk = mk.lm_head.weight.to(hk.dtype)
        lk = (hk.index_select(0, ix) @ Wk.T).float()
        tk = float(ens_tau[k])
        if abs(tk - 1.0) > 1e-4:
            lk = lk / tk
        lp = F.log_softmax(lk, dim=-1) + math.log(wk)
        acc = lp if acc is None else torch.logaddexp(acc, lp)
    return acc


def _cat_norm_hs(hs):
    """Concatenate member hidden states (per-member RMSNorm is applied inside SessionPointer._norm_h)."""
    return hs[0] if len(hs) == 1 else torch.cat(hs, dim=-1)


@torch.no_grad()
def _eval_cached_val(head, val_windows, models, ens_w, ens_tau, eos_id, pb_lens, device, world):
    """Exact inference-identical all-argument-token BPB evaluation on pre-cached `cal_eval_docs`."""
    head.eval()
    tot_ptr_nll = 0.0
    tot_base_nll = 0.0
    tot_bytes = 0.0
    for ids, hs, h_cat, q_ix, tgt, in_tc, n_byt in val_windows:
        state = head.prepare(ids, h_cat, eos_id=eos_id)
        for c0 in range(0, len(q_ix), 128):
            qc = q_ix[c0 : c0 + 128]
            tc = tgt[c0 : c0 + 128]
            mc = in_tc[c0 : c0 + 128]
            lm_c = _ensemble_log_probs_rows(hs, models, qc, ens_w, ens_tau)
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
    models, ctok, toks, cats, offs, tagger, rank, world, seed,
    holdout, out, ptr_fit_docs=None, n_iters: int = 160,
    ens_w=None, ens_tau=None, save_name: str = "pointer.pt",
):
    """Train 5-view 10-order `<eos>`-isolated SessionPointer on cached unseen-repo `ptr_fit_docs`
    with periodic exact all-token validation checkpoints on disjoint `cal_eval_docs`.
    """
    t0 = time.perf_counter()
    if not isinstance(models, (list, tuple)):
        models = [models]
    K = len(models)
    if ens_w is None:
        ens_w = [1.0 / K] * K
    if ens_tau is None:
        ens_tau = [1.0] * K

    device = models[0].embed.weight.device
    dim = sum(int(m.c["hidden"]) for m in models)
    T = int(models[0].c["seq_len"])
    S = max(1, T // 2)
    eos_id = int(ctok.eos_id)
    en_id = ctok.token_to_id("<tool_call>")
    ex_id = ctok.token_to_id("</tool_call>")
    et_id = ctok.token_to_id("<|eot_id|>")
    pb_lens = ctok.pb_lens

    head = SessionPointer(dim, *tables(ctok, tagger.canon_lut), h_drop=0.15).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    # Decoupled weight decay: strong WD (0.05) on high-dim `h` projections, light WD (0.005) on low-dim heads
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

    ropes = [M.rope_tables(T, int(m.c["rope_dim"]), float(m.c["rope_theta"]), device) for m in models]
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
            f"[pointer] caching & fitting 5-view 10-order SessionPointer (K={K}, dim={dim}) "
            f"on {pool_tag} for {n_steps} steps (exact eval on {len(holdout)} unseen cal_eval docs)...",
            flush=True,
        )

    # 1. Pre-cache unseen-repo training windows once per rank (<= 3.0 GiB VRAM on H100)
    cached_fit = []
    max_fit_wins = 24 if device.type == "cuda" else 4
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
            ids = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
            lp_pos = torch.log1p(pos.float() * (1.0 / 16.0))
            hs = [
                mk.hidden(ids, rk[0][pos], rk[1][pos], dk, cu, len(ids), log_pos=lp_pos, sink_local=sl).detach()
                for mk, rk in zip(models, ropes)
            ]
            h_cat = _cat_norm_hs(hs)
            cached_fit.append((ids, qi, hs, h_cat))

    if not cached_fit:
        slo, shi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
        ids = torch.from_numpy(np.asarray(toks[slo:shi], dtype=np.int64)).to(device)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
            lp_pos = torch.log1p(pos.float() * (1.0 / 16.0))
            hs = [mk.hidden(ids, rk[0][pos], rk[1][pos], dk, cu, max(1, len(ids)), log_pos=lp_pos).detach() for mk, rk in zip(models, ropes)]
            h_cat = _cat_norm_hs(hs)
        cached_fit.append((ids, np.arange(max(1, len(ids) - 1), dtype=np.int64), hs, h_cat))

    # 2. Pre-cache disjoint unseen-repo `cal_eval_docs` windows for fast exact periodic validation
    eval_pool = list(holdout) if len(holdout) > 0 else fit_pool[: min(8, len(fit_pool))]
    my_val = eval_pool[rank::world]
    cached_val = []
    with torch.no_grad():
        for doc in my_val:
            slo, shi = int(offs[doc, 0]), int(offs[doc, 1])
            has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
            shi_ne = shi - int(has_eos)
            n = shi_ne - slo
            if n < 2:
                continue
            lo, prev_hi = 0, 0
            while True:
                hi = min(n, lo + T)
                ids_np = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
                cats_np = np.asarray(cats[slo + lo : slo + hi], dtype=np.uint8)
                score_from = max(1, prev_hi - lo)
                arg_mask = (cats_np[score_from:] == 6) | (cats_np[score_from:] == 7)
                if np.any(arg_mask):
                    q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
                    ids = torch.from_numpy(ids_np).to(device)
                    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], eos_id)
                    sl = (~dk) | (ids == et_id) if (et_id is not None and et_id >= 0) else (~dk)
                    lp_pos = torch.log1p(pos.float() * (1.0 / 16.0))
                    hs = [
                        mk.hidden(ids, rk[0][pos], rk[1][pos], dk, cu, len(ids), log_pos=lp_pos, sink_local=sl).detach()
                        for mk, rk in zip(models, ropes)
                    ]
                    h_cat = _cat_norm_hs(hs)
                    tc_ix = call_positions(ids, en_id, ex_id, et_id)
                    tc_set = set(tc_ix.cpu().tolist())
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    tgt = ids.index_select(0, q_ix + 1)
                    in_tc = torch.tensor([int(p_i) in tc_set for p_i in q_pos_np], dtype=torch.bool, device=device)
                    n_byt = int(pb_lens[ids_np[q_pos_np + 1]].sum())
                    cached_val.append((ids, hs, h_cat, q_ix, tgt, in_tc, n_byt))
                if hi >= n:
                    break
                prev_hi = hi
                lo += S

    # 3. Distributed AdamW training with exact validation checkpointing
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
        ids, qi, hs, h_cat = cached_fit[w_idx]
        ix_np = rng.choice(qi, size=q_batch, replace=(len(qi) < q_batch))
        ix = torch.from_numpy(ix_np).to(device=device, dtype=torch.long)
        with torch.no_grad():
            lm = _ensemble_log_probs_rows(hs, models, ix, ens_w, ens_tau)
            tgt = ids.index_select(0, ix + 1)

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
            bpb_base, bpb_ptr, n_byt = _eval_cached_val(
                head, cached_val, models, ens_w, ens_tau, eos_id, pb_lens, device, world
            )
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
            f"[pointer unseen-cal_eval] best_step={best_step} bpb_base={base_bpb_ref:.5f} -> "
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
        "fit_s": round(elapsed, 2),
    }
    return (head if keep_ptr else None), info
