"""2-Stage Out-of-Sample Dual-Backbone SessionPointer Fitting (`sr-25/exp02`).

Grounded in Wolpert (1992) Stacked Generalization, Grave et al. (2017), and sr-45 (#fd6d5cd):
  - Jointly reads concatenated final hidden states `h_cat = [h_A || h_B]` (`d_in = sum_m D_m`)
    AND live Level-1 TTA-adapted Ensemble log-probabilities `log_p_ens` (`log(w_A P_A + w_B P_B)`).
  - Stage A (`0 .. 70%` steps): Trains all pointer parameters (`key, valkey, query, controls, mix`)
    on diverse `train_docs` (`disjoint` from `ptr_cal_docs` and `holdout_docs`).
  - Stage B (`70% .. 100%` steps): Freezes `key, valkey, query` and fine-tunes `controls + mix`
    exclusively on unseen singleton-repo `ptr_cal_docs`, eliminating the in-sample neural confidence
    over-optimism bias when transferring to unseen `/data/dev` repositories.
  - Checkpoints after Stage A and after Stage B, selects the better checkpoint on `holdout_fit`
    (`d % 5 != 0`), and reports honest out-of-sample gain on `holdout_val` (`d % 5 == 0`).
"""
import copy
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as M
import swiglu_ttt
from pointer import SessionPointer, call_positions, tables


@torch.no_grad()
def _extract_ensemble_h_and_ix_logp(ens_wrap: M._EnsembleM, ids_1d: torch.Tensor, ix: torch.Tensor):
    """Run all ensemble members (with their calibrated Level-1 TTA) on `ids_1d` (`[T]`)
    and return `(h_cat [T, sum_D], log_p_ix [len(ix), V])` with minimal peak VRAM.
    """
    device = ens_wrap.device
    T = int(ids_1d.shape[0])
    ids_2d = ids_1d.view(1, T)
    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=ens_wrap.eos_id)
    lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
    sl_r = (~dk_r) | (ids_1d == ens_wrap.eot_id) if ens_wrap.eot_id >= 0 else (~dk_r)

    any_dyn = any(
        ens_wrap._member_dyn_flags(mem, T)[0] or ens_wrap._member_dyn_flags(mem, T)[1]
        for mem in ens_wrap.members
    )
    ids_list = ids_1d.cpu().tolist() if any_dyn else None
    role_cache = {}

    n_mem = len(ens_wrap.members)
    h_parts = []
    log_p_ix = None

    for m_idx, mem in enumerate(ens_wrap.members):
        mdl = mem["model"]
        cos_r = mem["rope"][0].index_select(0, pos_r)
        sin_r = mem["rope"][1].index_select(0, pos_r)
        dcfg = mem["dyn_cfg"]
        f_mlp, f_hd = ens_wrap._member_dyn_flags(mem, T)

        if f_mlp or f_hd:
            wti = round(float(dcfg.get("w_think_ident", 0.12)), 4)
            if wti not in role_cache:
                w_np, reset_np = M.compute_causal_role_and_reset(ids_list, ens_wrap._role_tbl, w_think_ident=wti)
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                role_cache[wti] = (w_np, reset_np, w_tgt)
            w_np, reset_np, w_tgt = role_cache[wti]

        if f_mlp:
            xm, hm = mdl.hidden_pre_last_mlp(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
            )
            lg_m, h_m = swiglu_ttt.dyn_swiglu_and_3ts_logits(
                mdl, xm, hm, ids_1d, w_tgt, w_np, reset_np,
                mem["head_fisher"], mem["swiglu_grms"], dcfg,
                M._precompute_chunk_sched, M.dyn_logits_from_h_static,
                bij_lut=ens_wrap._bij_lut, return_hidden=True,
            )
            del xm, hm
            sub_m = F.log_softmax(lg_m.index_select(0, ix).float(), dim=-1)
            del lg_m
        else:
            h_m = mdl.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
            )
            if f_hd:
                lg_m = M.dyn_logits_from_h_static(
                    mem["Wh0"], h_m, ids_1d, w_tgt, w_np, reset_np,
                    mem["head_fisher"], dcfg, bij_lut=ens_wrap._bij_lut,
                )
                sub_m = F.log_softmax(lg_m.index_select(0, ix).float(), dim=-1)
                del lg_m
            else:
                W_dt = mdl.lm_head.weight.to(h_m.dtype)
                sub_raw = (h_m.index_select(0, ix) @ W_dt.t()).float()
                sub_m = F.log_softmax(sub_raw, dim=-1)
                del sub_raw

        h_parts.append(h_m)
        if n_mem == 1:
            log_p_ix = sub_m
        else:
            lw = ens_wrap.log_ens_weights[m_idx]
            sub_m.add_(lw)
            if m_idx == 0:
                log_p_ix = sub_m
            else:
                torch.logaddexp(log_p_ix, sub_m, out=log_p_ix)
                del sub_m

    h_cat = h_parts[0] if len(h_parts) == 1 else torch.cat(h_parts, dim=-1)
    del h_parts
    return h_cat, log_p_ix


def _sample_window_with_calls(toks, offs, doc_pool: np.ndarray, T: int, rng, enter: int, leave: int, et: int, device):
    """Sample a random `<= T` window from `doc_pool`, retrying up to 6 times to hit `tool_call` positions."""
    best_ids = None
    best_ix = None
    for _ in range(6):
        doc = int(rng.choice(doc_pool))
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo += int(rng.integers(0, hi - lo - T + 1))
            hi = lo + T
        if hi - lo < 3:
            continue
        ids = torch.from_numpy(np.asarray(toks[lo:hi], dtype=np.int64)).to(device)
        ix = call_positions(ids, enter, leave, et)
        ix = ix[ix + 1 < len(ids)]
        if len(ix) > 0:
            return ids, ix
        best_ids, best_ix = ids, ix
    if best_ids is None:
        doc = int(doc_pool[0])
        lo, hi = int(offs[doc, 0]), min(int(offs[doc, 1]), int(offs[doc, 0]) + T)
        best_ids = torch.from_numpy(np.asarray(toks[lo:hi], dtype=np.int64)).to(device)
        best_ix = torch.empty(0, dtype=torch.long, device=device)
    return best_ids, best_ix


@torch.no_grad()
def _eval_pointer_on_holdout(
    head: SessionPointer,
    ens_wrap: M._EnsembleM,
    toks,
    offs,
    holdout_docs,
    T: int,
    enter: int,
    leave: int,
    et: int,
    rank: int,
    world: int,
    device,
):
    """Evaluate `(fit_ptr_nll, fit_base_nll, fit_toks, val_ptr_nll, val_base_nll, val_toks)` across `holdout_docs`."""
    head.eval()
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    stride = max(1, T // 2)
    for d_ord in range(rank, len(holdout_docs), world):
        doc = int(holdout_docs[d_ord])
        part_off = 3 if (d_ord % 5 == 0) else 0  # 0..2 = fit (80%), 3..5 = val (20%)
        lo_doc, hi_doc = int(offs[doc, 0]), int(offs[doc, 1])
        if hi_doc - lo_doc < 3:
            continue
        prev = lo_doc
        for lo in range(lo_doc, hi_doc, stride):
            hi = min(lo + T, hi_doc)
            ids = torch.from_numpy(np.asarray(toks[lo:hi], dtype=np.int64)).to(device)
            ix = call_positions(ids, enter, leave, et)
            ix = ix[(ix + 1 < len(ids)) & (ix + lo + 1 >= prev)]
            prev = hi
            if len(ix) > 0:
                h_cat, lp_ix = _extract_ensemble_h_and_ix_logp(ens_wrap, ids, ix)
                state = head.prepare(ids, h_cat)
                for a in range(0, len(ix), 256):
                    b = min(len(ix), a + 256)
                    pos_c = ix[a:b]
                    loss_p, base_p = head(ids, h_cat, pos_c, lp_ix[a:b], state, ids[pos_c + 1])
                    stats[part_off + 0] += loss_p.double().sum()
                    stats[part_off + 1] += base_p.double().sum()
                    stats[part_off + 2] += float(b - a)
                del h_cat, lp_ix
            if hi == hi_doc:
                break
    if world > 1 and dist.is_initialized():
        dist.all_reduce(stats)
    s = stats.cpu().tolist()
    fit_toks = max(1.0, s[2])
    val_toks = max(1.0, s[5])
    return {
        "fit_ptr_nll": s[0] / fit_toks,
        "fit_base_nll": s[1] / fit_toks,
        "fit_gain_nll": (s[1] - s[0]) / fit_toks,
        "fit_toks": int(s[2]),
        "val_ptr_nll": s[3] / val_toks,
        "val_base_nll": s[4] / val_toks,
        "val_gain_nll": (s[4] - s[3]) / val_toks,
        "val_toks": int(s[5]),
    }


def fit_ensemble(
    ens_wrap: M._EnsembleM,
    ctok,
    toks,
    offs: np.ndarray,
    tagger,
    rank: int,
    world: int,
    seed: int,
    ptr_cal_docs,
    holdout_docs,
    out_dir: str,
    smoke_mode: bool = False,
    proj_dim: int = 96,
):
    """Fit 2-Stage Dual-Backbone `SessionPointer` conditioned on `ens_wrap` (`Level-1 Ensemble + TTA`)."""
    t0 = time.perf_counter()
    device = ens_wrap.device
    T = int(ens_wrap.context)
    d_in = sum(int(m["model"].c["hidden"]) for m in ens_wrap.members)

    enter = ctok.token_to_id("<tool_call>")
    leave = ctok.token_to_id("</tool_call>")
    et_raw = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_raw is None else int(et_raw)
    if enter is None or leave is None:
        return None, {"activated": False, "reason": "no_tool_call_tokens"}

    head = SessionPointer(d_in, *tables(ctok, tagger.canon_lut), proj_dim=proj_dim).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    excl = set(int(x) for x in ptr_cal_docs) | set(int(x) for x in holdout_docs)
    train_list = [i for i in range(len(offs)) if (i not in excl) and (int(offs[i, 1] - offs[i, 0]) >= 8)]
    if not train_list:
        train_list = [i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 4]
    train_pool = np.asarray(train_list, dtype=np.int64)
    cal_list = [int(x) for x in ptr_cal_docs if int(offs[int(x), 1] - offs[int(x), 0]) >= 8]
    cal_pool = np.asarray(cal_list, dtype=np.int64) if len(cal_list) > 0 else train_pool

    n_stage_a = 6 if smoke_mode else 180
    n_stage_b = 4 if smoke_mode else (80 if len(cal_list) >= max(4, world) else 0)
    rng = np.random.default_rng((int(seed), 4321, rank))
    max_pos_per_step = 128 if smoke_mode else 384

    def _run_stage(doc_pool: np.ndarray, n_steps: int, lr_hi: float, lr_lo: float, trainable_params: list):
        if n_steps <= 0 or not trainable_params:
            return
        head.train()
        optim = torch.optim.AdamW(
            trainable_params, lr=lr_hi, weight_decay=0.005, fused=(device.type == "cuda")
        )
        for it in range(n_steps):
            frac = it / max(1, n_steps - 1)
            lr_now = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * frac))
            for pg in optim.param_groups:
                pg["lr"] = lr_now

            ids, ix = _sample_window_with_calls(toks, offs, doc_pool, T, rng, enter, leave, et, device)
            optim.zero_grad(set_to_none=True)
            if len(ix) > 0:
                if len(ix) > max_pos_per_step:
                    perm = torch.randperm(len(ix), device=device)[:max_pos_per_step]
                    pos_s, order = torch.sort(ix[perm])
                else:
                    pos_s = ix
                h_cat, lp_pos = _extract_ensemble_h_and_ix_logp(ens_wrap, ids, pos_s)
                with torch.enable_grad():
                    state = head.prepare(ids, h_cat)
                    loss_p, _ = head(ids, h_cat, pos_s, lp_pos, state, ids[pos_s + 1])
                    loss = loss_p.mean()
                    loss.backward()
                del h_cat, lp_pos

            if world > 1 and dist.is_initialized():
                for p in trainable_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optim.step()

    # Stage A: full pointer training on `train_pool`
    all_params = list(head.parameters())
    for p in all_params:
        p.requires_grad_(True)
    _run_stage(train_pool, n_stage_a, lr_hi=2.8e-3, lr_lo=5.0e-4, trainable_params=all_params)

    sd_stage_a = copy.deepcopy(head.state_dict())
    eval_a = _eval_pointer_on_holdout(
        head, ens_wrap, toks, offs, holdout_docs, T, enter, leave, et, rank, world, device
    )

    # Stage B: freeze key/valkey/query, calibrate controls + mix on unseen-repo `cal_pool`
    eval_b = None
    if n_stage_b > 0:
        for p in head.key.parameters():
            p.requires_grad_(False)
        for p in head.valkey.parameters():
            p.requires_grad_(False)
        for p in head.query.parameters():
            p.requires_grad_(False)
        gate_params = list(head.controls.parameters()) + list(head.mix.parameters())
        _run_stage(cal_pool, n_stage_b, lr_hi=8.0e-4, lr_lo=1.2e-4, trainable_params=gate_params)
        for p in all_params:
            p.requires_grad_(True)
        eval_b = _eval_pointer_on_holdout(
            head, ens_wrap, toks, offs, holdout_docs, T, enter, leave, et, rank, world, device
        )

    picked_stage = "stage_a"
    win_eval = eval_a
    if eval_b is not None and eval_b["fit_gain_nll"] >= eval_a["fit_gain_nll"]:
        picked_stage = "stage_b"
        win_eval = eval_b
    else:
        head.load_state_dict(sd_stage_a)

    head.eval()
    min_gain = -1.0 if smoke_mode else 0.0002
    activated = bool(win_eval["fit_gain_nll"] > min_gain and win_eval["val_gain_nll"] > (-1.0 if smoke_mode else 0.0))

    dt_s = round(time.perf_counter() - t0, 2)
    ptr_info = {
        "activated": activated,
        "picked_stage": picked_stage,
        "d_in": d_in,
        "proj_dim": proj_dim,
        "n_stage_a": n_stage_a,
        "n_stage_b": n_stage_b,
        "stage_a": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in eval_a.items()},
        "stage_b": ({k: (round(v, 5) if isinstance(v, float) else v) for k, v in eval_b.items()} if eval_b else None),
        "val_gain_nll": round(float(win_eval["val_gain_nll"]), 5),
        "wall_s": dt_s,
    }
    if rank == 0:
        print(f"[pointer-l2] {ptr_info}", flush=True)
        if activated:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))

    if world > 1 and dist.is_initialized():
        dist.barrier()

    return (head if activated else None), ptr_info


def fit(model, ctok, toks, cats, offs, tagger, rank, world, seed, holdout, out, smoke_mode: bool = False):
    """Single-model backward-compatible entry point."""
    device = model.embed.weight.device
    ens_wrap = M._M(model, ctok, device, int(model.c["seq_len"]))
    ptr, _ = fit_ensemble(
        ens_wrap=ens_wrap,
        ctok=ctok,
        toks=toks,
        offs=offs,
        tagger=tagger,
        rank=rank,
        world=world,
        seed=seed,
        ptr_cal_docs=[],
        holdout_docs=holdout,
        out_dir=out,
        smoke_mode=smoke_mode,
        proj_dim=96,
    )
    return ptr
