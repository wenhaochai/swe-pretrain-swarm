"""2-Stage Unseen-Repo Wolpert-Stacked Fitter & Holdout Gate for `SessionPointerV2` + `RenderCopyV2` (`sr-09/exp03`).

Pipeline:
  1. Computes exact post-TTA (`SwiGLUDynEval`) + post-Ensemble (`model` + `model_b1`, including `dyn_eval_b1`) logits
     and balanced static hidden representations `h_ptr = fuse_ptr_hidden(h_0, h_1, ptr_dual_hidden)` (`h_static`,
     never `h_adapted`, eliminating late-chunk coordinate drift).
  2. Stage 1 (Projection Representation Learning): Fits `SessionPointerV2` across both diverse training sessions
     (`repr_docs`, with mild LM temperature smoothing `1.12` + `0.08` hidden dropout to prevent confidence memorization)
     and unseen-repository calibration sessions (`fit_docs`).
  3. Stage 2 (Pure Unseen-Repo Calibration): Freezes `valkey, key_p1, key_p2, query` and fine-tunes ONLY `controls` +
     `mix` strictly on unseen-repository `fit_docs` (`temp=1.0, dropout=0.0`), gated on disjoint unseen-repo `val_docs`.
  4. Stage 3 (`RenderCopyV2` Post-Pointer Residual): Without re-running trunk forwards, extracts causal multi-transducer
     rendered copy candidates (`cat -n`, pipe, `grep -n`, `git diff`) on top of post-pointer log-probs, fits `RenderBonus`
     on `fit_docs`, and saves `render_bonus.pt` ONLY if disjoint `val_docs` `tool_args` BPB strictly improves.
"""
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist

import model as M
from pointer_v2 import SessionPointerV2, build_pointer_tables, call_positions, compute_causal_zones
from rendercopy_v2 import enrich_render_features, extract_render_candidates, fit_render_bonus_samples

LN2 = math.log(2.0)


@torch.no_grad()
def _compute_doc_eval_features(
    ids: torch.Tensor,
    ids_list: list,
    model: M.MHGAU,
    model_b1,
    alpha_b1: float,
    rope,
    rope_b1,
    role_tbl: dict,
    dyn_cfg: dict,
    head_fisher,
    dyn_cfg_b1: dict,
    head_fisher_b1,
    bij_lut,
    eos_id: int,
    eot_id: int,
    ptr_dual_hidden: bool = False,
):
    """Returns `(h_ptr [T, D_ptr], logits_full [T, V])` matching `_M.logits` post-TTA + post-Ensemble pipeline."""
    T = ids.numel()
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None, :], eos_id=eos_id)
    cos = rope[0].index_select(0, pos)
    sin = rope[1].index_select(0, pos)
    lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
    sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)

    use_dyn = (
        bool(dyn_cfg and dyn_cfg.get("enabled", False))
        and M._dyn_eta_sum(dyn_cfg) > 0.0
        and T > int(dyn_cfg.get("chunk", 256))
    )
    if use_dyn:
        h_main, logits_main = M.forward_single_seq_dyn(
            model, ids, ids_list, cos, sin, dk, cu, max(1, T), lp, sl,
            role_tbl, dyn_cfg, head_fisher=head_fisher, bij_lut=bij_lut,
            return_ptr_hidden=True,
        )
        h_main = h_main.detach()
    else:
        if len(model.layers) > 0:
            h_st, h_mid = model.hidden(
                ids, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl, return_mid_hidden=True
            )
            h_main = M.blend_mid_final_ptr(h_st.detach(), h_mid.detach())
        else:
            h_st = model.hidden(ids, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sl)
            h_main = h_st.detach()
        W = model.lm_head.weight.to(h_st.dtype)
        logits_main = torch.empty((T, W.shape[0]), dtype=torch.float32, device=ids.device)
        for a in range(0, T, 4096):
            logits_main[a : a + 4096] = (h_st[a : a + 4096] @ W.t()).float()

    h_b1 = None
    if model_b1 is not None and alpha_b1 > 0.0:
        r_b1 = rope_b1 if rope_b1 is not None else rope
        cos_b1 = r_b1[0].index_select(0, pos)
        sin_b1 = r_b1[1].index_select(0, pos)
        use_dyn_b1 = (
            bool(dyn_cfg_b1 and dyn_cfg_b1.get("enabled", False))
            and M._dyn_eta_sum(dyn_cfg_b1) > 0.0
            and T > int(dyn_cfg_b1.get("chunk", 256))
        )
        log_1m = math.log(max(1e-8, 1.0 - alpha_b1))
        log_a = math.log(max(1e-8, alpha_b1))
        if use_dyn_b1:
            h_b1, logits_b1 = M.forward_single_seq_dyn(
                model_b1, ids, ids_list, cos_b1, sin_b1, dk, cu, max(1, T), lp, sl,
                role_tbl, dyn_cfg_b1, head_fisher=head_fisher_b1, bij_lut=bij_lut,
                return_ptr_hidden=ptr_dual_hidden,
            )
            h_b1 = h_b1.detach()
            for a in range(0, T, 4096):
                b = min(a + 4096, T)
                lp_m = torch.log_softmax(logits_main[a:b], dim=-1) + log_1m
                lp_1 = torch.log_softmax(logits_b1[a:b], dim=-1) + log_a
                logits_main[a:b] = torch.logaddexp(lp_m, lp_1)
            del logits_b1
        else:
            if ptr_dual_hidden and len(model_b1.layers) > 0:
                h_st1, h_mid1 = model_b1.hidden(
                    ids, cos_b1, sin_b1, dk, cu, max(1, T), log_pos=lp, sink_local=sl, return_mid_hidden=True
                )
                h_b1 = M.blend_mid_final_ptr(h_st1.detach(), h_mid1.detach())
            else:
                h_st1 = model_b1.hidden(ids, cos_b1, sin_b1, dk, cu, max(1, T), log_pos=lp, sink_local=sl)
                h_b1 = h_st1.detach()
            W1 = model_b1.lm_head.weight.to(h_st1.dtype)
            for a in range(0, T, 4096):
                b = min(a + 4096, T)
                lp_m = torch.log_softmax(logits_main[a:b], dim=-1) + log_1m
                lp_1 = torch.log_softmax((h_st1[a:b] @ W1.t()).float(), dim=-1) + log_a
                logits_main[a:b] = torch.logaddexp(lp_m, lp_1)

    h_ptr = M.fuse_ptr_hidden(h_main, h_b1, ptr_dual_hidden=ptr_dual_hidden)
    return h_ptr, logits_main


def _extract_doc_window_record(
    doc: int,
    is_unseen: bool,
    prefer_tail: bool,
    rng,
    toks,
    cats,
    offs,
    T_max: int,
    device,
    model: M.MHGAU,
    model_b1,
    alpha_b1: float,
    rope,
    rope_b1,
    role_tbl: dict,
    dyn_cfg: dict,
    head_fisher,
    dyn_cfg_b1: dict,
    head_fisher_b1,
    bij_lut,
    enter_tc: int,
    leave_tc: int,
    eos_id: int,
    eot_id: int,
    ptr_dual_hidden: bool,
):
    lo, hi = (int(offs[doc]), int(offs[doc + 1])) if offs.ndim == 1 else (int(offs[doc, 0]), int(offs[doc, 1]))
    if hi - lo < 8:
        return None
    if hi - lo > T_max:
        if prefer_tail:
            lo = hi - T_max
        else:
            start_off = int(rng.integers(0, hi - lo - T_max + 1)) if rng.random() < 0.4 else (hi - lo - T_max)
            lo = lo + start_off
            hi = lo + T_max
    ids_np = np.asarray(toks[lo:hi], dtype=np.int64)
    tags_np = np.asarray(cats[lo + 1 : hi], dtype=np.uint8)
    ids_t = torch.from_numpy(ids_np).to(device)
    ids_list = ids_np.tolist()
    zones_np = compute_causal_zones(ids_list, role_tbl)
    if enter_tc >= 0 and leave_tc >= 0:
        pos_tc_t = call_positions(ids_t, enter_tc, leave_tc, eot_id, eos_id)
        pos_tc_np = pos_tc_t.detach().cpu().numpy()
    else:
        pos_tc_np = np.flatnonzero((tags_np == 5) | (tags_np == 6) | (tags_np == 7) | (tags_np == 9))
        pos_tc_t = torch.from_numpy(pos_tc_np).to(device=device, dtype=torch.long)
    # Valid next-token targets exist up to len(ids_np) - 2
    valid_m = pos_tc_np < (len(ids_np) - 1)
    pos_tc_np = pos_tc_np[valid_m]
    if len(pos_tc_np) < 4:
        return None
    pos_tc_t = torch.from_numpy(pos_tc_np).to(device=device, dtype=torch.long)
    tc_tags = tags_np[pos_tc_np]
    arg_sub = np.flatnonzero((tc_tags == 6) | (tc_tags == 7) | (tc_tags == 9))

    zones_t = torch.from_numpy(zones_np).to(device=device, dtype=torch.long)
    h_ptr, lm_m = _compute_doc_eval_features(
        ids_t, ids_list, model, model_b1, alpha_b1, rope, rope_b1,
        role_tbl, dyn_cfg, head_fisher, dyn_cfg_b1, head_fisher_b1,
        bij_lut, eos_id, eot_id, ptr_dual_hidden=ptr_dual_hidden,
    )
    lm_tc = lm_m.index_select(0, pos_tc_t).to(torch.bfloat16).contiguous()
    tgt_tc = ids_t.index_select(0, pos_tc_t + 1).contiguous()
    del lm_m
    return {
        "ids_np": ids_np,
        "ids_list": ids_list,
        "tags_np": tags_np,
        "ids_t": ids_t,
        "h_ptr": h_ptr,
        "zones_t": zones_t,
        "pos_tc_np": pos_tc_np,
        "pos_tc_t": pos_tc_t,
        "arg_sub": arg_sub,
        "lm_tc": lm_tc,
        "tgt_tc": tgt_tc,
        "is_unseen": bool(is_unseen),
    }


def _all_gather_varlen_2d(x_local: torch.Tensor, world: int, device) -> torch.Tensor:
    if world <= 1 or not dist.is_initialized():
        return x_local
    n_loc = torch.tensor([x_local.shape[0]], dtype=torch.int64, device=device)
    counts = [torch.zeros(1, dtype=torch.int64, device=device) for _ in range(world)]
    dist.all_gather(counts, n_loc)
    cnts = [int(c.item()) for c in counts]
    max_n = max(cnts) if cnts else 0
    if max_n == 0:
        return x_local
    pad_shape = (max_n,) + tuple(x_local.shape[1:])
    buf = torch.zeros(pad_shape, dtype=x_local.dtype, device=device)
    if x_local.shape[0] > 0:
        buf[: x_local.shape[0]].copy_(x_local)
    gathered = [torch.empty_like(buf) for _ in range(world)]
    dist.all_gather(gathered, buf)
    parts = [gathered[r][: cnts[r]] for r in range(world) if cnts[r] > 0]
    return torch.cat(parts, dim=0) if parts else x_local


def fit_pointer_and_render_v2(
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
    n_iters: int = 260,
    repr_docs=None,
    dyn_cfg_b1: dict = None,
    head_fisher_b1=None,
    enable_render_bonus: bool = True,
):
    device = model.embed.weight.device
    use_dual_h = (model_b1 is not None) and (alpha_b1 > 0.0)
    ptr_dim = int(model.c["hidden"]) + (int(model_b1.c["hidden"]) if use_dual_h else 0)
    T_max = int(model.c["seq_len"])
    bos_id = int(model.c.get("bos_id", getattr(ctok, "bos_id", -1)))
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    eot_id = int(model.c.get("eot_id", ctok.token_to_id("<|eot_id|>") or -1))
    t_enter = ctok.token_to_id("<tool_call>")
    t_leave = ctok.token_to_id("</tool_call>")
    enter_tc = -1 if t_enter is None else int(t_enter)
    leave_tc = -1 if t_leave is None else int(t_leave)

    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(T_max, r_dim, model.c["rope_theta"], device)
    rope_b1 = None
    if use_dual_h:
        r_dim_1 = int(model_b1.c.get("rope_dim", model_b1.c["head_dim"] // 2))
        theta_1 = float(model_b1.c["rope_theta"])
        rope_b1 = rope if (r_dim_1 == r_dim and theta_1 == float(model.c["rope_theta"])) else M.rope_tables(T_max, r_dim_1, theta_1, device)

    surf_can, lex_can, emissions = build_pointer_tables(ctok, canon_lut)
    head = SessionPointerV2(ptr_dim, surf_can, lex_can, emissions).to(device)
    if world > 1 and dist.is_initialized():
        for p in head.parameters():
            dist.broadcast(p.data, src=0)

    def _doc_win_len(d_i: int) -> int:
        lo_d, hi_d = (int(offs[d_i]), int(offs[d_i + 1])) if offs.ndim == 1 else (int(offs[d_i, 0]), int(offs[d_i, 1]))
        return min(T_max, max(0, hi_d - lo_d))

    rng = np.random.default_rng((int(seed), 90210, int(rank)))
    fit_sorted = sorted(fit_docs, key=lambda d: (-_doc_win_len(int(d)), int(d)))
    fit_arr = np.asarray(fit_sorted, dtype=np.int64)
    if len(fit_arr) == 0:
        fit_arr = np.arange(min(64, len(offs)), dtype=np.int64)
    val_sorted = sorted(val_docs, key=lambda d: (-_doc_win_len(int(d)), int(d)))
    val_sh = val_sorted[rank::world]

    # Unseen-repo calibration cache (`fit_docs`)
    n_unseen_local = max(6, min(20, (len(fit_arr) + world - 1) // max(1, world) + 2))
    unseen_chosen = fit_arr[rank::world]
    if len(unseen_chosen) < n_unseen_local:
        extra = rng.choice(fit_arr, size=n_unseen_local - len(unseen_chosen), replace=True)
        unseen_chosen = np.concatenate([unseen_chosen, extra])

    # Diverse representation cache (`repr_docs`, disjoint from `fit_docs` and `val_docs`)
    repr_chosen = np.zeros(0, dtype=np.int64)
    if repr_docs is not None and len(repr_docs) > 0:
        repr_sorted = sorted(repr_docs, key=lambda d: (-_doc_win_len(int(d)), int(d)))
        repr_arr = np.asarray(repr_sorted, dtype=np.int64)
        sh_repr = repr_arr[rank::world]
        n_repr_local = min(14, len(sh_repr))
        if n_repr_local > 0:
            repr_chosen = rng.choice(sh_repr, size=n_repr_local, replace=False)
            repr_chosen = np.asarray(sorted(repr_chosen.tolist(), key=lambda d: (-_doc_win_len(int(d)), int(d))), dtype=np.int64)

    unseen_cache = []
    for doc in unseen_chosen[:n_unseen_local]:
        rec = _extract_doc_window_record(
            int(doc), True, False, rng, toks, cats, offs, T_max, device,
            model, model_b1, alpha_b1, rope, rope_b1, role_tbl,
            dyn_cfg, head_fisher, dyn_cfg_b1, head_fisher_b1, bij_lut,
            enter_tc, leave_tc, eos_id, eot_id, use_dual_h,
        )
        if rec is not None:
            unseen_cache.append(rec)

    repr_cache = []
    for doc in repr_chosen:
        rec = _extract_doc_window_record(
            int(doc), False, False, rng, toks, cats, offs, T_max, device,
            model, model_b1, alpha_b1, rope, rope_b1, role_tbl,
            dyn_cfg, head_fisher, dyn_cfg_b1, head_fisher_b1, bij_lut,
            enter_tc, leave_tc, eos_id, eot_id, use_dual_h,
        )
        if rec is not None:
            repr_cache.append(rec)

    val_cache = []
    for doc in val_sh:
        rec = _extract_doc_window_record(
            int(doc), True, True, rng, toks, cats, offs, T_max, device,
            model, model_b1, alpha_b1, rope, rope_b1, role_tbl,
            dyn_cfg, head_fisher, dyn_cfg_b1, head_fisher_b1, bij_lut,
            enter_tc, leave_tc, eos_id, eot_id, use_dual_h,
        )
        if rec is not None and len(rec["arg_sub"]) > 0:
            val_cache.append(rec)

    stage1_cache = unseen_cache + repr_cache
    has_local = torch.tensor([1 if len(stage1_cache) > 0 else 0], dtype=torch.int64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(has_local, op=dist.ReduceOp.MIN)
    if int(has_local.item()) == 0:
        return None, 0.0, use_dual_h, ptr_dim, None, 0.0

    def _sync_grads(params):
        if world > 1 and dist.is_initialized():
            flat_g = torch.cat([p.grad.reshape(-1) for p in params if p.grad is not None])
            dist.all_reduce(flat_g, op=dist.ReduceOp.AVG)
            off_g = 0
            for p in params:
                if p.grad is not None:
                    numel = p.numel()
                    p.grad.copy_(flat_g[off_g : off_g + numel].view_as(p))
                    off_g += numel

    # Stage 1: Full-parameter representation learning (`valkey, key_p1, key_p2, query, controls, mix`)
    head.train()
    all_params = list(head.parameters())
    opt1 = torch.optim.AdamW(all_params, lr=2.5e-3, weight_decay=5e-3, fused=(device.type == "cuda"))
    s1_iters = int(n_iters)
    for it in range(s1_iters):
        if unseen_cache and repr_cache:
            use_u = (rng.random() < 0.80)
            pool = unseen_cache if use_u else repr_cache
        else:
            pool = stage1_cache
        rec = pool[int(rng.integers(0, len(pool)))]
        ids_t, h_ptr, zones_t = rec["ids_t"], rec["h_ptr"], rec["zones_t"]
        pos_tc_t, lm_tc, tgt_tc = rec["pos_tc_t"], rec["lm_tc"], rec["tgt_tc"]
        n_q = pos_tc_t.numel()
        opt1.zero_grad(set_to_none=True)
        h_in = F.dropout(h_ptr, p=0.08, training=True) if not rec["is_unseen"] else h_ptr
        state = head.prepare(ids_t, h_in, zones_t, eos_id)
        pick_n = min(224, n_q)
        sel = torch.from_numpy(rng.choice(n_q, size=pick_n, replace=(n_q < pick_n))).to(device=device, dtype=torch.long)
        pos_sel = pos_tc_t.index_select(0, sel)
        lm_sel = lm_tc.index_select(0, sel).float()
        if not rec["is_unseen"]:
            lm_sel = lm_sel * (1.0 / 1.45)
        tgt_sel = tgt_tc.index_select(0, sel)
        nll, _ = head(ids_t, h_in, pos_sel, lm_sel, state, target=tgt_sel)
        loss = nll.mean()
        loss.backward()
        if not rec["is_unseen"]:
            for p_mix in head.mix.parameters():
                if p_mix.grad is not None:
                    p_mix.grad.zero_()
        _sync_grads(all_params)
        torch.nn.utils.clip_grad_norm_(all_params, 2.0)
        if it == int(0.65 * s1_iters):
            opt1.param_groups[0]["lr"] = 9e-4
        elif it == int(0.85 * s1_iters):
            opt1.param_groups[0]["lr"] = 3e-4
        opt1.step()

    # Stage 2: Pure Unseen-Repo Calibration of `controls` + `mix` (freezing `valkey, key_p1, key_p2, query`)
    has_both = torch.tensor(
        [1 if (len(unseen_cache) > 0 and len(repr_cache) > 0) else 0], dtype=torch.int64, device=device
    )
    if world > 1 and dist.is_initialized():
        dist.all_reduce(has_both, op=dist.ReduceOp.MIN)
    if int(has_both.item()) > 0:
        for proj_mod in (head.valkey, head.key_p1, head.key_p2, head.query):
            for p in proj_mod.parameters():
                p.requires_grad_(False)
        cal_params = [p for p in head.parameters() if p.requires_grad]
        opt2 = torch.optim.AdamW(cal_params, lr=1.0e-3, weight_decay=2e-3, fused=(device.type == "cuda"))
        s2_iters = max(60, s1_iters // 2)
        for it in range(s2_iters):
            rec = unseen_cache[int(rng.integers(0, len(unseen_cache)))]
            ids_t, h_ptr, zones_t = rec["ids_t"], rec["h_ptr"], rec["zones_t"]
            pos_tc_t, lm_tc, tgt_tc = rec["pos_tc_t"], rec["lm_tc"], rec["tgt_tc"]
            n_q = pos_tc_t.numel()
            opt2.zero_grad(set_to_none=True)
            state = head.prepare(ids_t, h_ptr, zones_t, eos_id)
            pick_n = min(256, n_q)
            sel = torch.from_numpy(rng.choice(n_q, size=pick_n, replace=(n_q < pick_n))).to(device=device, dtype=torch.long)
            pos_sel = pos_tc_t.index_select(0, sel)
            lm_sel = lm_tc.index_select(0, sel).float()
            tgt_sel = tgt_tc.index_select(0, sel)
            nll, _ = head(ids_t, h_ptr, pos_sel, lm_sel, state, target=tgt_sel)
            loss = nll.mean()
            loss.backward()
            _sync_grads(cal_params)
            torch.nn.utils.clip_grad_norm_(cal_params, 1.5)
            if it == int(0.65 * s2_iters):
                opt2.param_groups[0]["lr"] = 3e-4
            opt2.step()
        for p in head.parameters():
            p.requires_grad_(True)

    # Disjoint Unseen-Repo Validation (`cats in {6, 7}` exact `tool_args` BPB!)
    head.eval()
    val_stats = torch.zeros(3, dtype=torch.float64, device=device)  # [nll_ptr, nll_base, bytes_args]
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.float64)
    with torch.no_grad():
        for rec in val_cache:
            arg_sub_t = torch.from_numpy(rec["arg_sub"]).to(device=device, dtype=torch.long)
            pos_arg = rec["pos_tc_t"].index_select(0, arg_sub_t)
            lm_arg = rec["lm_tc"].index_select(0, arg_sub_t).float()
            tgt_arg = rec["tgt_tc"].index_select(0, arg_sub_t)
            state = head.prepare(rec["ids_t"], rec["h_ptr"], rec["zones_t"], eos_id)
            nll_p, nll_b = head(rec["ids_t"], rec["h_ptr"], pos_arg, lm_arg, state, target=tgt_arg)
            arg_pos_np = rec["pos_tc_np"][rec["arg_sub"]]
            b_sum = float(pb_lens[rec["ids_np"][arg_pos_np + 1]].sum())
            val_stats[0] += nll_p.double().sum()
            val_stats[1] += nll_b.double().sum()
            val_stats[2] += b_sum

    if world > 1 and dist.is_initialized():
        dist.all_reduce(val_stats, op=dist.ReduceOp.SUM)

    tot_bytes = max(1.0, float(val_stats[2].item()))
    bpb_ptr = float(val_stats[0].item()) / (tot_bytes * LN2)
    bpb_base = float(val_stats[1].item()) / (tot_bytes * LN2)
    gain_bpb = bpb_base - bpb_ptr
    saved_ptr = gain_bpb > 0.0001
    if rank == 0:
        print(
            f"[pointer_v2 unseen-val] base_bpb={bpb_base:.5f} -> ptr_bpb={bpb_ptr:.5f} "
            f"(gain={gain_bpb:+.5f} BPB on {tot_bytes/1e6:.2f} MB, dual_h={int(use_dual_h)} dim={ptr_dim})",
            flush=True,
        )
        if saved_ptr:
            torch.save(head.state_dict(), os.path.join(out_dir, "pointer.pt"))
    active_ptr = head if saved_ptr else None

    # Stage 3: Post-Pointer `RenderCopyV2` (`RenderBonus`) OOS fitting & disjoint `val_docs` BPB gate
    rb_net = None
    rb_gain_bpb = 0.0
    if enable_render_bonus and isinstance(ctok, M.CopyTikTok):
        fe_list, lp_list, yb_list, hc_list, vm_list = [], [], [], [], []
        with torch.no_grad():
            for is_val_split, pool in ((False, unseen_cache), (True, val_cache)):
                for rec in pool:
                    r_pos, r_cc, r_ff = extract_render_candidates(
                        rec["ids_list"], ctok, bos_id=bos_id, eos_id=eos_id, eot_id=eot_id
                    )
                    if len(r_pos) == 0:
                        continue
                    valid_m = r_pos < len(rec["tags_np"])
                    if not bool(valid_m.any()):
                        continue
                    r_pos = r_pos[valid_m]
                    r_cc = r_cc[valid_m]
                    r_ff = r_ff[valid_m]
                    # Restrict strictly to `tool_args` (`tags_np in {6, 7}`) so objective == exact `dev_bpb_tool_args`
                    r_tags = rec["tags_np"][r_pos]
                    arg_m = (r_tags == 6) | (r_tags == 7)
                    if not bool(arg_m.any()):
                        continue
                    r_pos = r_pos[arg_m]
                    r_cc = r_cc[arg_m]
                    r_ff = r_ff[arg_m]

                    # Map `r_pos` into cached `pos_tc_np` via binary search (`pos_tc_np` is strictly sorted)
                    tc_np = rec["pos_tc_np"]
                    idx_in_tc = np.searchsorted(tc_np, r_pos)
                    in_bounds = (idx_in_tc < len(tc_np)) & (tc_np[np.minimum(idx_in_tc, len(tc_np) - 1)] == r_pos)
                    if not bool(in_bounds.any()):
                        continue
                    r_pos = r_pos[in_bounds]
                    r_cc = r_cc[in_bounds]
                    r_ff = r_ff[in_bounds]
                    idx_in_tc = idx_in_tc[in_bounds]

                    sub_t = torch.from_numpy(idx_in_tc).to(device=device, dtype=torch.long)
                    pos_q = rec["pos_tc_t"].index_select(0, sub_t)
                    lm_q = rec["lm_tc"].index_select(0, sub_t).float()
                    if active_ptr is not None:
                        state = active_ptr.prepare(rec["ids_t"], rec["h_ptr"], rec["zones_t"], eos_id)
                        rows_logp = active_ptr(rec["ids_t"], rec["h_ptr"], pos_q, lm_q, state)
                    else:
                        rows_logp = torch.log_softmax(lm_q, dim=-1)

                    cn_t = torch.from_numpy(r_cc).to(device=device, dtype=torch.long)
                    fn_t = torch.from_numpy(r_ff).to(device=device, dtype=torch.float32)
                    f_enr, lse, lp_c = enrich_render_features(rows_logp, cn_t, fn_t)
                    tgt_q = rec["ids_t"].index_select(0, pos_q + 1)
                    yb = (rows_logp.gather(1, tgt_q.unsqueeze(1)) - lse).squeeze(1)

                    good_c = fn_t[:, :, 0] != 0.0
                    eq_m = (cn_t == tgt_q.unsqueeze(1)) & good_c
                    has_h = eq_m.any(dim=1)
                    h_col = torch.where(has_h, eq_m.float().argmax(dim=1), torch.full_like(tgt_q, -1))

                    fe_list.append(f_enr)
                    lp_list.append(lp_c)
                    yb_list.append(yb)
                    hc_list.append(h_col)
                    vm_list.append(torch.full((len(r_pos),), 1 if is_val_split else 0, dtype=torch.int64, device=device))

        n_loc_q = sum(x.shape[0] for x in fe_list)
        fe_loc = torch.cat(fe_list, dim=0) if n_loc_q > 0 else torch.zeros((0, 12, 19), dtype=torch.float32, device=device)
        lp_loc = torch.cat(lp_list, dim=0) if n_loc_q > 0 else torch.zeros((0, 12), dtype=torch.float32, device=device)
        yb_loc = torch.cat(yb_list, dim=0) if n_loc_q > 0 else torch.zeros((0,), dtype=torch.float32, device=device)
        hc_loc = torch.cat(hc_list, dim=0) if n_loc_q > 0 else torch.zeros((0,), dtype=torch.long, device=device)
        vm_loc = torch.cat(vm_list, dim=0) if n_loc_q > 0 else torch.zeros((0,), dtype=torch.int64, device=device)

        fe_all = _all_gather_varlen_2d(fe_loc, world, device)
        lp_all = _all_gather_varlen_2d(lp_loc, world, device)
        yb_all = _all_gather_varlen_2d(yb_loc, world, device)
        hc_all = _all_gather_varlen_2d(hc_loc, world, device)
        vm_all = _all_gather_varlen_2d(vm_loc, world, device)
        val_m_bool = vm_all == 1
        n_val_rb = int(val_m_bool.sum().item())
        n_tr_rb = int((~val_m_bool).sum().item())

        if n_tr_rb >= 32 and n_val_rb >= 16:
            w_ones = torch.ones_like(yb_all)
            rb_cand, rb_gain_nats_per_q = fit_render_bonus_samples(
                fe_all, lp_all, yb_all, hc_all, w_ones, val_m_bool,
                steps=260, lr=1.5e-2, seed=int(seed) + 77,
            )
            # Exact `tool_args` BPB delta across ALL `val_docs` `tool_args` bytes:
            rb_gain_bpb = (rb_gain_nats_per_q * float(n_val_rb)) / (tot_bytes * LN2)
            if rank == 0:
                base_after_ptr = bpb_ptr if saved_ptr else bpb_base
                print(
                    f"[render_copy_v2 unseen-val] pre_rb_bpb={base_after_ptr:.5f} -> "
                    f"post_rb_bpb={base_after_ptr - rb_gain_bpb:.5f} "
                    f"(gain={rb_gain_bpb:+.5f} BPB across {n_val_rb:,} val render queries / {n_tr_rb:,} fit queries)",
                    flush=True,
                )
                if rb_cand is not None and rb_gain_bpb > 0.0001:
                    torch.save(rb_cand.state_dict(), os.path.join(out_dir, "render_bonus.pt"))
            if rb_cand is not None and rb_gain_bpb > 0.0001:
                rb_net = rb_cand

    return active_ptr, gain_bpb, use_dual_h, ptr_dim, rb_net, rb_gain_bpb


def fit_pointer_v2(*args, **kwargs):
    """Backwards-compatible wrapper returning `(ptr_head, gain_bpb)`."""
    active_ptr, gain_bpb, _, _, _, _ = fit_pointer_and_render_v2(*args, **kwargs)
    return active_ptr, gain_bpb
