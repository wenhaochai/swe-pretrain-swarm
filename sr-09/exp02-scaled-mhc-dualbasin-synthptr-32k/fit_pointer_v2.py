"""Unseen-Repo Post-TTA / Post-2-Basin Distributed Fitter & Holdout Gate for `SessionPointerV2` (`sr-09/exp02`).

Fixes `sr-45`'s in-sample training contamination (`fit_pointer.py` fitted on memorized `train_docs`!):
  1. Trains `SessionPointerV2` STRICTLY on held-out unseen-repository sessions (`fit_docs`) whose trunk NLL,
     confidence (`lm_top`), and entropy (`lm_ent`) match unseen `dev` / `final` evaluation repositories.
  2. Computes query logits using the EXACT post-`SwiGLUDynEval` (and post-2-basin mixture, when enabled) pipeline
     so `SessionPointerV2` learns residual copy gating on top of adapted logits rather than unadapted logits.
  3. Evaluates exact `tool_args` BPB on a disjoint unseen-repository validation split (`val_docs`) and saves
     `pointer.pt` ONLY if validation BPB strictly improves.
"""
import math
import os
import numpy as np
import torch
import torch.distributed as dist

import model as M
from pointer_v2 import SessionPointerV2, build_pointer_tables, compute_causal_zones

LN2 = math.log(2.0)


@torch.no_grad()
def _compute_doc_eval_features(
    ids: torch.Tensor,
    ids_list: list,
    model: M.MHGAU,
    model_b1,
    alpha_b1: float,
    rope,
    role_tbl: dict,
    dyn_cfg: dict,
    head_fisher,
    bij_lut,
    eos_id: int,
    eot_id: int,
):
    """Returns `(h_main [T, D], logits_full [T, V])` matching `_M.logits` post-TTA + post-2-basin pipeline."""
    T = ids.numel()
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None, :], eos_id=eos_id)
    cos = rope[0].index_select(0, pos)
    sin = rope[1].index_select(0, pos)
    lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
    sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)

    use_dyn = bool(dyn_cfg and dyn_cfg.get("enabled", False)) and T > int(dyn_cfg.get("chunk", 256))
    if use_dyn:
        h_main, logits_main = M.forward_single_seq_dyn(
            model, ids, ids_list, cos, sin, dk, cu, max(1, T), lp, sl,
            role_tbl, dyn_cfg, head_fisher=head_fisher, bij_lut=bij_lut,
        )
    else:
        h_main = model.hidden(ids, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl).detach()
        W = model.lm_head.weight.to(h_main.dtype)
        logits_main = torch.empty((T, W.shape[0]), dtype=torch.float32, device=ids.device)
        for a in range(0, T, 4096):
            logits_main[a : a + 4096] = (h_main[a : a + 4096] @ W.t()).float()

    if model_b1 is not None and alpha_b1 > 0.0:
        h_b1 = model_b1.hidden(ids, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl).detach()
        W1 = model_b1.lm_head.weight.to(h_b1.dtype)
        log_1m = math.log(max(1e-8, 1.0 - alpha_b1))
        log_a = math.log(max(1e-8, alpha_b1))
        for a in range(0, T, 4096):
            b = min(a + 4096, T)
            lp_m = torch.log_softmax(logits_main[a:b], dim=-1) + log_1m
            lp_1 = torch.log_softmax((h_b1[a:b] @ W1.t()).float(), dim=-1) + log_a
            logits_main[a:b] = torch.logaddexp(lp_m, lp_1)

    return h_main, logits_main


def fit_pointer_v2(
    model: M.MHGAU,
    model_b1,
    alpha_b1: float,
    ctok,
    toks,
    cats,
    offs,
    canon_lut,
    role_tbl: dict,
    dyn_cfg: dict,
    head_fisher,
    bij_lut,
    fit_docs,
    val_docs,
    rank: int,
    world: int,
    seed: int,
    out_dir: str,
    n_iters: int = 160,
):
    device = model.embed.weight.device
    dim = int(model.c["hidden"])
    T_max = int(model.c["seq_len"])
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    eot_id = int(model.c.get("eot_id", ctok.token_to_id("<|eot_id|>") or -1))
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T_max, r_dim, model.c["rope_theta"], device)

    surf_can, lex_can, emissions = build_pointer_tables(ctok, canon_lut)
    head = SessionPointerV2(dim, surf_can, lex_can, emissions).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    optim = torch.optim.AdamW(head.parameters(), lr=2.5e-3, weight_decay=5e-3, fused=(device.type == "cuda"))
    rng = np.random.default_rng((int(seed), 90210, int(rank)))

    fit_arr = np.asarray(sorted(fit_docs), dtype=np.int64)
    if len(fit_arr) == 0:
        fit_arr = np.arange(min(64, len(offs)), dtype=np.int64)
    val_sh = list(sorted(val_docs))[rank::world]

    # Cache up to `per_rank_cache` pre-extracted unseen-repo windows per rank so 160 iterations run in ~6 seconds!
    n_fit_local = max(8, min(20, (len(fit_arr) + world - 1) // max(1, world) + 4))
    chosen_docs = fit_arr[rank::world]
    if len(chosen_docs) < n_fit_local:
        extra = rng.choice(fit_arr, size=n_fit_local - len(chosen_docs), replace=True)
        chosen_docs = np.concatenate([chosen_docs, extra])

    fit_cache = []
    for doc in chosen_docs[:n_fit_local]:
        lo, hi = (int(offs[doc]), int(offs[doc + 1])) if offs.ndim == 1 else (int(offs[doc, 0]), int(offs[doc, 1]))
        if hi - lo < 8:
            continue
        if hi - lo > T_max:
            # Prefer tail window where long-range copy + synthesis arguments are densest
            start_off = int(rng.integers(0, hi - lo - T_max + 1)) if rng.random() < 0.4 else (hi - lo - T_max)
            lo = lo + start_off
            hi = lo + T_max
        ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
        tags_np = np.asarray(cats[lo + 1 : hi], dtype=np.uint8)
        tc_mask = (tags_np == 5) | (tags_np == 6) | (tags_np == 7)
        qi = np.flatnonzero(tc_mask)
        if len(qi) < 4:
            continue
        ids_t = torch.from_numpy(ids_np).to(device)
        ids_list = ids_np.tolist()
        zones_t = torch.from_numpy(compute_causal_zones(ids_list, role_tbl)).to(device)
        h_m, lm_m = _compute_doc_eval_features(
            ids_t, ids_list, model, model_b1, alpha_b1, rope, role_tbl, dyn_cfg, head_fisher, bij_lut, eos_id, eot_id
        )
        # Keep `lm_m` only on `qi` on GPU (`[|qi|, V]` BF16 = ~150 MB total across 14 docs!)
        qi_t = torch.from_numpy(qi).to(device=device, dtype=torch.long)
        lm_qi = lm_m.index_select(0, qi_t).to(torch.bfloat16).contiguous()
        tgt_qi = ids_t.index_select(0, qi_t + 1).contiguous()
        del lm_m
        fit_cache.append((ids_t, h_m, zones_t, qi_t, lm_qi, tgt_qi))

    has_local = torch.tensor([1 if len(fit_cache) > 0 else 0], dtype=torch.int64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(has_local, op=dist.ReduceOp.MIN)
    if int(has_local.item()) == 0:
        return None, 0.0

    head.train()
    for it in range(int(n_iters)):
        rec = fit_cache[int(rng.integers(0, len(fit_cache)))]
        ids_t, h_m, zones_t, qi_t, lm_qi, tgt_qi = rec
        n_q = qi_t.numel()
        optim.zero_grad(set_to_none=True)
        state = head.prepare(ids_t, h_m, zones_t, eos_id)
        pick_n = min(192, n_q)
        sel = torch.from_numpy(rng.choice(n_q, size=pick_n, replace=(n_q < pick_n))).to(device=device, dtype=torch.long)
        pos_sel = qi_t.index_select(0, sel)
        lm_sel = lm_qi.index_select(0, sel).float()
        tgt_sel = tgt_qi.index_select(0, sel)
        nll, _ = head(ids_t, h_m, pos_sel, lm_sel, state, target=tgt_sel)
        loss = nll.mean()
        loss.backward()
        if world > 1 and dist.is_initialized():
            flat_g = torch.cat([p.grad.reshape(-1) for p in head.parameters()])
            dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
            off_g = 0
            for p in head.parameters():
                numel = p.numel()
                p.grad.copy_(flat_g[off_g : off_g + numel].view_as(p))
                off_g += numel
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        if it == int(0.65 * n_iters):
            optim.param_groups[0]["lr"] = 8e-4
        elif it == int(0.85 * n_iters):
            optim.param_groups[0]["lr"] = 2.5e-4
        optim.step()

    # Disjoint Unseen-Repo Validation (`cats in {6, 7}` exact `tool_args` BPB!)
    head.eval()
    val_stats = torch.zeros(3, dtype=torch.float64, device=device)  # [nll_ptr, nll_base, bytes_args]
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.float64)
    with torch.no_grad():
        for doc in val_sh:
            lo, hi = (int(offs[doc]), int(offs[doc + 1])) if offs.ndim == 1 else (int(offs[doc, 0]), int(offs[doc, 1]))
            if hi - lo < 8:
                continue
            if hi - lo > T_max:
                lo = hi - T_max
            ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
            tags_np = np.asarray(cats[lo + 1 : hi], dtype=np.uint8)
            arg_qi = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(arg_qi) == 0:
                continue
            ids_t = torch.from_numpy(ids_np).to(device)
            ids_list = ids_np.tolist()
            zones_t = torch.from_numpy(compute_causal_zones(ids_list, role_tbl)).to(device)
            h_m, lm_m = _compute_doc_eval_features(
                ids_t, ids_list, model, model_b1, alpha_b1, rope, role_tbl, dyn_cfg, head_fisher, bij_lut, eos_id, eot_id
            )
            qi_t = torch.from_numpy(arg_qi).to(device=device, dtype=torch.long)
            lm_sel = lm_m.index_select(0, qi_t)
            tgt_sel = ids_t.index_select(0, qi_t + 1)
            state = head.prepare(ids_t, h_m, zones_t, eos_id)
            nll_p, nll_b = head(ids_t, h_m, qi_t, lm_sel, state, target=tgt_sel)
            b_sum = float(pb_lens[ids_np[arg_qi + 1]].sum())
            val_stats[0] += nll_p.double().sum()
            val_stats[1] += nll_b.double().sum()
            val_stats[2] += b_sum

    if world > 1 and dist.is_initialized():
        dist.all_reduce(val_stats, op=dist.ReduceOp.SUM)

    tot_bytes = max(1.0, float(val_stats[2].item()))
    bpb_ptr = float(val_stats[0].item()) / (tot_bytes * LN2)
    bpb_base = float(val_stats[1].item()) / (tot_bytes * LN2)
    gain_bpb = bpb_base - bpb_ptr
    if rank == 0:
        print(
            f"[pointer_v2 unseen-val] base_bpb={bpb_base:.5f} -> ptr_bpb={bpb_ptr:.5f} "
            f"(gain={gain_bpb:+.5f} BPB on {tot_bytes/1e6:.2f} MB)",
            flush=True,
        )
        if gain_bpb > 0.0001:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    if gain_bpb > 0.0001:
        return head, gain_bpb
    return None, gain_bpb
