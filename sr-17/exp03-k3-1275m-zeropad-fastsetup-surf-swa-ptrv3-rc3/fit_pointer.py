"""Pre-Extracted Out-of-Sample Dual-Depth 2-Head SessionPointer Fitting (`sr-25/exp03`).

Grounded in Wolpert (1992) Stacked Generalization, Grave et al. (2017), sr-42 (#fa557ca), and sr-40 (#d7031a3):
  - Extracts Dual-Depth Ensemble hidden states `[h_A_final || h_A_mid || h_B_final || h_B_mid]` (`d_in = 2 * sum_D`)
    AND live Level-1 TTA-adapted Ensemble log-probabilities `log_p_ens` ONCE across LPT-balanced unseen-repo
    `ptr_cal_docs` and `holdout_docs` windows (~15s total on 8xH100 instead of ~180s of redundant backbone passes).
  - Eliminates memorized `train_docs` `lm_gate -> 0.999` gradient starvation by training all pointer parameters
    directly on unseen singleton-repo `ptr_cal_docs` activations.
  - Selects the best checkpoint across steps `(160, 240, 320, stage_b)` on deterministic fixed windows of
    `holdout_fit` (`d_ord % 5 != 0`) and gates activation strictly on disjoint `holdout_val` (`d_ord % 5 == 0`).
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
def _extract_ensemble_h_and_ix_logp(
    ens_wrap: M._EnsembleM,
    ids_1d: torch.Tensor,
    ix: torch.Tensor,
    dual_depth: bool = True,
):
    """Run all ensemble members (with calibrated Level-1 TTA) on `ids_1d` (`[T]`) and return
    `(h_cat [T, d_in], log_p_ix [len(ix), V])` in exact `_EnsembleM.logits` feature order.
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

        inv_t = ens_wrap.ens_inv_temps[m_idx] if hasattr(ens_wrap, "ens_inv_temps") else 1.0
        if f_mlp:
            if dual_depth:
                xm, hm, h_mid_m = mdl.hidden_pre_last_mlp(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
            else:
                xm, hm = mdl.hidden_pre_last_mlp(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
                )
                h_mid_m = None
            lg_m, h_m = swiglu_ttt.dyn_swiglu_and_3ts_logits(
                mdl, xm, hm, ids_1d, w_tgt, w_np, reset_np,
                mem["head_fisher"], mem["swiglu_grms"], dcfg,
                M._precompute_chunk_sched, M.dyn_logits_from_h_static,
                bij_lut=ens_wrap._bij_lut, return_hidden=True,
            )
            del xm, hm
            sub_raw = lg_m.index_select(0, ix).float()
            del lg_m
            if abs(inv_t - 1.0) > 1e-6:
                sub_raw.mul_(inv_t)
            sub_m = F.log_softmax(sub_raw, dim=-1)
            del sub_raw
        else:
            if dual_depth:
                h_m, h_mid_m = mdl.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T),
                    log_pos=lp_r, sink_local=sl_r, return_mid=True,
                )
            else:
                h_m = mdl.hidden(
                    ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T), log_pos=lp_r, sink_local=sl_r
                )
                h_mid_m = None
            if f_hd:
                lg_m = M.dyn_logits_from_h_static(
                    mem["Wh0"], h_m, ids_1d, w_tgt, w_np, reset_np,
                    mem["head_fisher"], dcfg, bij_lut=ens_wrap._bij_lut,
                )
                sub_raw = lg_m.index_select(0, ix).float()
                del lg_m
                if abs(inv_t - 1.0) > 1e-6:
                    sub_raw.mul_(inv_t)
                sub_m = F.log_softmax(sub_raw, dim=-1)
                del sub_raw
            else:
                sub_raw = M._ieee_fp32_linear_chunked(h_m.index_select(0, ix), mem["Wh0"], chunk=4096)
                if abs(inv_t - 1.0) > 1e-6:
                    sub_raw.mul_(inv_t)
                sub_m = F.log_softmax(sub_raw, dim=-1)
                del sub_raw

        h_parts.append(h_m)
        if dual_depth:
            h_mid_f = h_mid_m.float()
            h_mid_norm = (h_mid_f * torch.rsqrt(h_mid_f.square().mean(dim=-1, keepdim=True) + 1e-5)).to(h_m.dtype)
            del h_mid_m, h_mid_f
            h_parts.append(h_mid_norm)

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


def _build_lpt_window_specs(offs: np.ndarray, doc_indices, T: int, rank: int, world: int, is_holdout: bool = False):
    """Build deterministic stride-`T//2` window specs and assign via LPT load-balancing across `world` ranks."""
    stride = max(1, T // 2)
    all_specs = []
    for d_ord, doc_raw in enumerate(doc_indices):
        doc = int(doc_raw)
        lo_doc, hi_doc = int(offs[doc, 0]), int(offs[doc, 1])
        if hi_doc - lo_doc < 3:
            continue
        is_val = bool(d_ord % 5 == 0) if is_holdout else False
        prev = lo_doc
        for lo in range(lo_doc, hi_doc, stride):
            hi = min(lo + T, hi_doc)
            all_specs.append((hi - lo, lo, hi, prev, is_val))
            prev = hi
            if hi == hi_doc:
                break
    # LPT greedy bin-packing by window token length so all 8 GPUs finish extraction simultaneously
    order = sorted(range(len(all_specs)), key=lambda idx: (-all_specs[idx][0], idx))
    loads = [0] * max(1, world)
    my_specs = []
    for idx in order:
        r_min = min(range(max(1, world)), key=lambda r: (loads[r], r))
        w_len, lo, hi, prev, is_val = all_specs[idx]
        loads[r_min] += w_len
        if r_min == rank:
            my_specs.append((lo, hi, prev, is_val))
    return my_specs


@torch.no_grad()
def _preextract_windows(
    ens_wrap: M._EnsembleM,
    toks,
    specs: list,
    enter: int,
    leave: int,
    et: int,
    eos_id: int,
    dual_depth: bool,
    lp_dtype: torch.dtype,
    max_cache_bytes: int,
    eval_dedup: bool,
):
    """Pre-extract `(ids_cpu, h_cpu_bf16, ix_cpu, lp_cpu, is_val)` once on this rank."""
    device = ens_wrap.device
    cached = []
    used_bytes = 0
    for lo, hi, prev, is_val in specs:
        if used_bytes >= max_cache_bytes:
            break
        ids = torch.from_numpy(np.asarray(toks[lo:hi], dtype=np.int64)).to(device)
        ix = call_positions(ids, enter, leave, et, eos=eos_id)
        if eval_dedup:
            ix = ix[(ix + 1 < len(ids)) & (ix + lo + 1 >= prev)]
        else:
            ix = ix[ix + 1 < len(ids)]
        if ix.numel() == 0:
            continue
        h_cat, lp_ix = _extract_ensemble_h_and_ix_logp(ens_wrap, ids, ix, dual_depth=dual_depth)
        h_store = h_cat.to(dtype=torch.bfloat16).cpu()
        if lp_dtype == torch.float16:
            lp_store = lp_ix.clamp(min=-65000.0).to(dtype=torch.float16).cpu()
        else:
            lp_store = lp_ix.float().cpu()
        ids_store = ids.cpu()
        ix_store = ix.cpu()
        del h_cat, lp_ix, ids, ix
        win_bytes = (
            ids_store.numel() * ids_store.element_size()
            + h_store.numel() * h_store.element_size()
            + ix_store.numel() * ix_store.element_size()
            + lp_store.numel() * lp_store.element_size()
        )
        used_bytes += win_bytes
        cached.append((ids_store, h_store, ix_store, lp_store, bool(is_val)))
    return cached


@torch.no_grad()
def _eval_pointer_on_cached_holdout(
    head: SessionPointer,
    holdout_wins: list,
    eos_id: int,
    world: int,
    device,
):
    """Evaluate `(fit_ptr_nll, fit_base_nll, fit_toks, val_ptr_nll, val_base_nll, val_toks)` on pre-extracted holdout."""
    head.eval()
    stats = torch.zeros(6, dtype=torch.float64, device=device)
    for ids_c, h_c, ix_c, lp_c, is_val in holdout_wins:
        part_off = 3 if is_val else 0
        ids = ids_c.to(device, non_blocking=True)
        h_cat = h_c.to(device, non_blocking=True)
        ix = ix_c.to(device, non_blocking=True)
        state = head.prepare(ids, h_cat, eos_id=eos_id)
        for a in range(0, len(ix), 256):
            b = min(len(ix), a + 256)
            pos_c = ix[a:b]
            lp_chunk = lp_c[a:b].to(device=device, dtype=torch.float32, non_blocking=True)
            loss_p, base_p = head(ids, h_cat, pos_c, lp_chunk, state, ids[pos_c + 1])
            stats[part_off + 0] += loss_p.double().sum()
            stats[part_off + 1] += base_p.double().sum()
            stats[part_off + 2] += float(b - a)
        del ids, h_cat, ix, state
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
    proj_dim: int = 128,
    dual_depth: bool = True,
):
    """Fit Out-of-Sample Dual-Depth 2-Head `SessionPointer` conditioned on `ens_wrap` (`Level-1 Ensemble + TTA`)."""
    t0 = time.perf_counter()
    device = ens_wrap.device
    T = int(ens_wrap.context)
    sum_d = sum(int(m["model"].c["hidden"]) for m in ens_wrap.members)
    d_in = (2 * sum_d) if dual_depth else sum_d

    enter = ctok.token_to_id("<tool_call>")
    leave = ctok.token_to_id("</tool_call>")
    et_raw = ctok.token_to_id("<|eot_id|>")
    et = -1 if et_raw is None else int(et_raw)
    eos_id = int(getattr(ens_wrap, "eos_id", getattr(ctok, "eos_id", -1)))
    if enter is None or leave is None:
        return None, {"activated": False, "reason": "no_tool_call_tokens"}

    torch.manual_seed(int(seed) + 1337)
    head = SessionPointer(d_in, *tables(ctok, tagger.canon_lut), proj_dim=proj_dim).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    # Build unseen-repo OOS calibration doc pool (falling back to train docs only when tiny/smoke)
    cal_list = [int(x) for x in ptr_cal_docs if int(offs[int(x), 1] - offs[int(x), 0]) >= 8]
    if smoke_mode and len(cal_list) > max(4, 2 * world):
        cal_list = cal_list[: max(4, 2 * world)]
    if len(cal_list) < max(2, world):
        excl = set(int(x) for x in holdout_docs) | set(cal_list)
        extra = [i for i in range(len(offs)) if (i not in excl) and (int(offs[i, 1] - offs[i, 0]) >= 8)]
        need = (max(4, 2 * world) if smoke_mode else max(16, 8 * world)) - len(cal_list)
        cal_list = cal_list + extra[: max(0, need)]
    if not cal_list:
        cal_list = [i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 4][: max(2, world)]

    ho_list = list(holdout_docs)[: max(4, 2 * world)] if smoke_mode else list(holdout_docs)

    t_ext0 = time.perf_counter()
    cal_specs = _build_lpt_window_specs(offs, cal_list, T, rank, world, is_holdout=False)
    ho_specs = _build_lpt_window_specs(offs, ho_list, T, rank, world, is_holdout=True)

    max_cal_bytes = (512 * 1024 * 1024) if smoke_mode else (8 * 1024**3)
    max_ho_bytes = (512 * 1024 * 1024) if smoke_mode else (8 * 1024**3)

    cal_wins = _preextract_windows(
        ens_wrap, toks, cal_specs, enter, leave, et, eos_id,
        dual_depth=dual_depth, lp_dtype=torch.float16, max_cache_bytes=max_cal_bytes, eval_dedup=False,
    )
    holdout_wins = _preextract_windows(
        ens_wrap, toks, ho_specs, enter, leave, et, eos_id,
        dual_depth=dual_depth, lp_dtype=torch.float32, max_cache_bytes=max_ho_bytes, eval_dedup=True,
    )

    # Check global window count; if ptr_cal_docs happened to contain zero `<tool_call>` spans, mix in non-val holdout_fit
    win_cnt = torch.tensor([len(cal_wins), len(holdout_wins)], dtype=torch.int64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(win_cnt)
    tot_cal_wins, tot_ho_wins = int(win_cnt[0].item()), int(win_cnt[1].item())
    if tot_cal_wins == 0:
        cal_wins = [w for w in holdout_wins if not w[4]]
        tot_cal_wins = len(cal_wins)
        if world > 1 and dist.is_initialized():
            c_t = torch.tensor([tot_cal_wins], dtype=torch.int64, device=device)
            dist.all_reduce(c_t)
            tot_cal_wins = int(c_t[0].item())

    ext_wall_s = round(time.perf_counter() - t_ext0, 2)
    if tot_cal_wins == 0:
        return None, {"activated": False, "reason": "no_cal_windows", "ext_wall_s": ext_wall_s}

    n_stage_a = 8 if smoke_mode else 320
    ckpt_steps = {n_stage_a} if smoke_mode else {80, 160, 240, 320}
    n_stage_b = 4 if smoke_mode else 60
    max_pos_per_step = 128 if smoke_mode else 384
    rng = np.random.default_rng((int(seed), 4321, rank))

    best_tag = "init"
    best_sd = copy.deepcopy(head.state_dict())
    best_eval = _eval_pointer_on_cached_holdout(head, holdout_wins, eos_id, world, device)
    stage_evals = {"init": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in best_eval.items()}}

    def _run_cached_steps(
        wins_pool: list,
        n_steps: int,
        lr_hi: float,
        lr_lo: float,
        wd_proj: float,
        wd_gate: float,
        trainable_params: list,
        eval_steps: set,
        tag_prefix: str,
    ):
        nonlocal best_tag, best_sd, best_eval
        if n_steps <= 0 or not trainable_params:
            return
        norm_set = {id(p) for p in head.in_norm.parameters()} if hasattr(head, "in_norm") else set()
        proj_set = {id(p) for m in (head.key, head.valkey, head.query, head.controls[0]) for p in m.parameters()}
        pg_norm = [p for p in trainable_params if id(p) in norm_set]
        pg_proj = [p for p in trainable_params if id(p) in proj_set]
        pg_gate = [p for p in trainable_params if (id(p) not in proj_set and id(p) not in norm_set)]
        groups = []
        if pg_norm:
            groups.append({"params": pg_norm, "weight_decay": 0.0})
        if pg_proj:
            groups.append({"params": pg_proj, "weight_decay": wd_proj})
        if pg_gate:
            groups.append({"params": pg_gate, "weight_decay": wd_gate})
        optim = torch.optim.AdamW(groups, lr=lr_hi, fused=(device.type == "cuda"))

        for it in range(1, n_steps + 1):
            head.train()
            frac = (it - 1) / max(1, n_steps - 1)
            lr_now = lr_lo + 0.5 * (lr_hi - lr_lo) * (1.0 + math.cos(math.pi * frac))
            for pg in optim.param_groups:
                pg["lr"] = lr_now

            optim.zero_grad(set_to_none=True)
            has_batch = 0.0
            if len(wins_pool) > 0:
                w_idx = int(rng.integers(0, len(wins_pool)))
                ids_c, h_c, ix_c, lp_c, _ = wins_pool[w_idx]
                n_ix = int(ix_c.numel())
                if n_ix > 0:
                    if n_ix > max_pos_per_step:
                        sel_np = np.sort(rng.choice(n_ix, size=max_pos_per_step, replace=False))
                        sel_t = torch.from_numpy(sel_np)
                        pos_s = ix_c.index_select(0, sel_t).to(device, non_blocking=True)
                        lp_s = lp_c.index_select(0, sel_t).to(device=device, dtype=torch.float32, non_blocking=True)
                    else:
                        pos_s = ix_c.to(device, non_blocking=True)
                        lp_s = lp_c.to(device=device, dtype=torch.float32, non_blocking=True)
                    ids = ids_c.to(device, non_blocking=True)
                    h_cat = h_c.to(device, non_blocking=True)
                    with torch.enable_grad():
                        state = head.prepare(ids, h_cat, eos_id=eos_id)
                        loss_p, _ = head(ids, h_cat, pos_s, lp_s, state, ids[pos_s + 1])
                        loss = loss_p.mean()
                        loss.backward()
                    has_batch = 1.0
                    del ids, h_cat, pos_s, lp_s, state

            if world > 1 and dist.is_initialized():
                cnt_t = torch.tensor([has_batch], dtype=torch.float32, device=device)
                dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
                denom = max(1.0, float(cnt_t[0].item()))
                for p in trainable_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.mul_(1.0 / denom)
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optim.step()

            if it in eval_steps:
                ev = _eval_pointer_on_cached_holdout(head, holdout_wins, eos_id, world, device)
                t_name = f"{tag_prefix}_{it}"
                stage_evals[t_name] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in ev.items()}
                if ev["fit_gain_nll"] > best_eval["fit_gain_nll"]:
                    best_tag = t_name
                    best_eval = ev
                    best_sd = copy.deepcopy(head.state_dict())

    # Stage A: full OOS pointer training on unseen-repo `cal_wins`
    all_params = list(head.parameters())
    for p in all_params:
        p.requires_grad_(True)
    _run_cached_steps(
        cal_wins,
        n_steps=n_stage_a,
        lr_hi=2.6e-3,
        lr_lo=2.5e-4,
        wd_proj=0.04,
        wd_gate=0.002,
        trainable_params=all_params,
        eval_steps=ckpt_steps,
        tag_prefix="oos_a",
    )

    # Restore best Stage-A checkpoint, then Stage-B fine-tune `controls + mix` gates with low LR
    head.load_state_dict(best_sd)
    if n_stage_b > 0:
        for p in head.in_norm.parameters():
            p.requires_grad_(False)
        for p in head.key.parameters():
            p.requires_grad_(False)
        for p in head.valkey.parameters():
            p.requires_grad_(False)
        for p in head.query.parameters():
            p.requires_grad_(False)
        gate_params = list(head.controls.parameters()) + list(head.mix.parameters())
        _run_cached_steps(
            cal_wins,
            n_steps=n_stage_b,
            lr_hi=5.0e-4,
            lr_lo=8.0e-5,
            wd_proj=0.01,
            wd_gate=0.001,
            trainable_params=gate_params,
            eval_steps={n_stage_b},
            tag_prefix="oos_b",
        )
        for p in all_params:
            p.requires_grad_(True)

    head.load_state_dict(best_sd)
    head.eval()

    min_gain = -1.0 if smoke_mode else 0.0002
    activated = bool(
        best_eval["fit_gain_nll"] > min_gain and best_eval["val_gain_nll"] > (-1.0 if smoke_mode else 0.0)
    )

    dt_s = round(time.perf_counter() - t0, 2)
    ptr_info = {
        "activated": activated,
        "picked_stage": best_tag,
        "d_in": d_in,
        "proj_dim": proj_dim,
        "dual_depth": dual_depth,
        "tot_cal_wins": tot_cal_wins,
        "tot_ho_wins": tot_ho_wins,
        "ext_wall_s": ext_wall_s,
        "evals": stage_evals,
        "fit_gain_nll": round(float(best_eval["fit_gain_nll"]), 5),
        "val_gain_nll": round(float(best_eval["val_gain_nll"]), 5),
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
        proj_dim=128,
        dual_depth=True,
    )
    return ptr
