"""Out-of-Sample 4-Stage Calibration & Post-Training Ensemble Selection (`sr-21/exp02`).

Strictly leak-free calibration on unseen `/data/train` singleton-repo sessions (`fit_texts` -> fit, `val_texts` -> gate):
  1. Weight snapshot selection: `Final` vs `Tail-EMA` vs `Cooldown-SWA` (re-folding `SurfaceEmbedding` every sync).
  2. Stage-2 `DynEvalV2` calibration: 3TS Conjugate Krause-RMS `lm_head` + `layers[-1].w_down` causal adaptation.
  3. Stage-3 `DualCopyPointerHead` + bounded causal cache (`ptr_cal`) calibration.
  4. `/dev/shm` compact feature handoff + `dist.destroy_process_group()` BEFORE rank-0 fitting (`KNOWN_FAILURES` #2).
  5. Stage-4 out-of-sample AdamW fitting of `SessionPointerV2` (`pointer.pt`) + `RenderCopyV2` (`rendercopy.pt`),
     with per-stage validation gating on `val_texts` and exact end-to-end `_M.logits` verification.
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.bpb import plan as bpb_plan, window_len as bpb_window_len
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import dual_copy as DC
import dyneval as DE
import lexical as LX
import model as M
import pointer as PTR
import rendercopy as RC


BASE_PTR_CAL = {
    "name": "base",
    "tau_lm": 1.0,
    "tau_ptr": 1.0,
    "ptr_bias": 0.0,
    "cache_weight": 0.0,
    "cache_inv_temp": 18.0,
    "cache_win": 4096,
}


def sync_weights_and_fold(
    opt,
    raw_model,
    source: str,
    surface_rows: torch.Tensor = None,
    final_adam_snap: list = None,
):
    """Syncs FP32 optimizer/EMA/SWA shards to `raw_model`, re-folds `SurfaceEmbedding`, and refreshes BF16 views."""
    if source == "ema":
        opt.sync_ema_fp32_to_model()
    elif source == "swa":
        opt.sync_swa_fp32_to_model()
    else:
        opt.sync_fp32_to_model()
        if final_adam_snap is not None:
            with torch.no_grad():
                for p, fp in zip(opt.adam_params, final_adam_snap):
                    p.copy_(fp.to(device=p.device, dtype=p.dtype))
    if surface_rows is not None:
        LX.fold_surface_weight(raw_model.embed.weight, surface_rows)
        raw_model.set_surface_rows(None)
    raw_model._refresh_packed_bf16()


def _parse_split_windows(texts: list, w_helper: M._M, L_win: int, smoke_mode: bool, max_wins_smoke: int):
    """Deterministically parses `texts` into exact `nanotb` `<tool_call>` argument windows sorted longest-first."""
    wins = []
    doc_bytes_map = {}
    for d_idx, text in enumerate(texts):
        if not text:
            continue
        if smoke_mode and len(text) > max(49152, L_win * 24):
            text = text[: max(49152, L_win * 24)]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) < 16:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        n_tok = len(ids_list)
        wins_d = []
        for w_idx, (lo, hi, s, prepend) in enumerate(bpb_plan(n_tok, L_win, w_helper.bos_id, int(ids_list[0]))):
            off = 1 if prepend else 0
            s_eff = max(s, lo + 1 - off)
            if s_eff >= hi:
                continue
            seg_mask = a_mask[s_eff:hi]
            if not bool(seg_mask.any()):
                continue
            seg = ids_list[lo:hi]
            win_ids = ([int(w_helper.bos_id)] + seg) if prepend else seg
            rel_idx = np.flatnonzero(seg_mask)
            pred_pos_np = (s_eff - lo + off - 1) + rel_idx
            tgt_sel_np = np.asarray(ids_list[s_eff:hi], dtype=np.int64)[rel_idx]
            wins_d.append(
                {
                    "doc_idx": int(d_idx),
                    "win_idx": int(w_idx),
                    "win_ids": np.asarray(win_ids, dtype=np.int32),
                    "pred_pos": np.asarray(pred_pos_np, dtype=np.int32),
                    "tgt_sel": np.asarray(tgt_sel_np, dtype=np.int32),
                }
            )
            if smoke_mode and len(wins) + len(wins_d) >= max_wins_smoke:
                break
        if wins_d:
            doc_bytes_map[int(d_idx)] = float(a_bytes)
            wins.extend(wins_d)
        if smoke_mode and len(wins) >= max_wins_smoke:
            break

    # Sort longest-first before strided rank sharding (`KNOWN_FAILURES.md` Item 2)
    wins.sort(key=lambda w: (-int(w["win_ids"].shape[0]), w["doc_idx"], w["win_idx"]))
    tot_bytes = float(sum(doc_bytes_map.values()))
    return wins, tot_bytes


def _dyn_candidates(smoke_mode: bool):
    base_kw = {
        "enabled": True,
        "mode": "dyneval_v2",
        "chunk": 128,
        "decay_fast": 0.75,
        "decay_mid": 0.94,
        "bij_alpha": 0.22,
    }
    cands = [
        {"name": "off", "enabled": False, "mode": "off"},
        {**base_kw, "name": "de_head_cons", "eta_fast": 0.012, "eta_mid": 0.005, "eta_slow": 0.0015, "eta_mlp": 0.0},
        {**base_kw, "name": "de_head_std", "eta_fast": 0.022, "eta_mid": 0.009, "eta_slow": 0.0025, "eta_mlp": 0.0},
        {**base_kw, "name": "de_joint_mild", "eta_fast": 0.018, "eta_mid": 0.007, "eta_slow": 0.0020, "eta_mlp": 0.004},
        {**base_kw, "name": "de_joint_std", "eta_fast": 0.028, "eta_mid": 0.011, "eta_slow": 0.0030, "eta_mlp": 0.008},
        {**base_kw, "name": "de_joint_strong", "eta_fast": 0.040, "eta_mid": 0.015, "eta_slow": 0.0045, "eta_mlp": 0.012},
    ]
    return [cands[0], cands[3]] if smoke_mode else cands


def _ptr_cal_candidates(smoke_mode: bool):
    cands = [
        dict(BASE_PTR_CAL),
        {"name": "sharp_lm96", "tau_lm": 0.96, "tau_ptr": 1.00, "ptr_bias": 0.00, "cache_weight": 0.0, "cache_inv_temp": 18.0, "cache_win": 4096},
        {"name": "sharp_both96", "tau_lm": 0.96, "tau_ptr": 0.95, "ptr_bias": 0.05, "cache_weight": 0.0, "cache_inv_temp": 18.0, "cache_win": 4096},
        {"name": "ptr_up08", "tau_lm": 0.98, "tau_ptr": 0.94, "ptr_bias": 0.10, "cache_weight": 0.0, "cache_inv_temp": 18.0, "cache_win": 4096},
        {"name": "ptr_down08", "tau_lm": 0.98, "tau_ptr": 1.04, "ptr_bias": -0.08, "cache_weight": 0.0, "cache_inv_temp": 18.0, "cache_win": 4096},
        {"name": "cache_w025", "tau_lm": 0.98, "tau_ptr": 0.96, "ptr_bias": 0.04, "cache_weight": 0.025, "cache_inv_temp": 18.0, "cache_win": 4096},
        {"name": "cache_w045", "tau_lm": 0.96, "tau_ptr": 0.96, "ptr_bias": 0.05, "cache_weight": 0.045, "cache_inv_temp": 20.0, "cache_win": 4096},
        {"name": "cache_w070", "tau_lm": 0.96, "tau_ptr": 0.95, "ptr_bias": 0.06, "cache_weight": 0.070, "cache_inv_temp": 22.0, "cache_win": 4096},
    ]
    return [cands[0], cands[2], cands[5]] if smoke_mode else cands


def run_post_train_calibration(
    raw_model: M.MHGAU,
    opt,
    surface_rows: torch.Tensor,
    ctok: M.CopyTikTok,
    fit_texts: list,
    val_texts: list,
    inv_rms_row: torch.Tensor,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    shm_prefix: str,
    hard_budget_s: float = 150.0,
    smoke_mode: bool = False,
):
    """Runs 4-stage post-training calibration; destroys PG cleanly before rank-0 out-of-sample head fitting.

    Returns on `rank == 0`: `(dyn_cfg, ptr_cal, session_ptr_or_None, rc_bonus_or_None, cal_report_dict)`.
    Returns on `rank > 0`: `None` (with `dist.destroy_process_group()` already called).
    """
    t0 = time.perf_counter()
    ln2 = math.log(2.0)
    raw_model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    final_adam_snap = [p.detach().float().clone() for p in getattr(opt, "adam_params", [])]
    w_helper = M._M(raw_model, ctok, device, seq_len, ptr_cal=dict(BASE_PTR_CAL))
    L_win = bpb_window_len(w_helper, max_window=seq_len)
    fit_wins, fit_bytes = _parse_split_windows(fit_texts, w_helper, L_win, smoke_mode, max_wins_smoke=8)
    val_wins, val_bytes = _parse_split_windows(val_texts, w_helper, L_win, smoke_mode, max_wins_smoke=4)

    if len(fit_wins) == 0 or fit_bytes <= 0.0 or len(val_wins) == 0 or val_bytes <= 0.0:
        sync_weights_and_fold(opt, raw_model, "final", surface_rows, final_adam_snap=final_adam_snap)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        if rank != 0:
            return None
        return (
            {"name": "off", "enabled": False, "mode": "off"},
            dict(BASE_PTR_CAL),
            None,
            None,
            {"status": "empty_holdout", "weight_source": "final", "cal_s": round(time.perf_counter() - t0, 3)},
        )

    my_fit = fit_wins[rank::world]
    my_val = val_wins[rank::world]

    r_dim = int(raw_model.c.get("rope_dim", raw_model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, raw_model.c["rope_theta"], device)
    eos_id = int(raw_model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    V = int(raw_model.c["vocab"])
    max_win = max(1, int(seq_len) - 1)
    ptr_meta = PTR.build_pointer_meta(ctok, V, eos_id)
    rc_tables = RC.build_rendercopy_tables(ctok, V, eos_id)
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = (
        torch.from_numpy(bij_np).to(device=device, dtype=torch.long)
        if bool((bij_np >= 0).any())
        else None
    )
    inv_rms_dev = inv_rms_row.to(device=device, dtype=torch.float32) if inv_rms_row is not None else None

    @torch.no_grad()
    def _eval_base_bits(win_list):
        W_lm = raw_model.lm_head.weight
        bits_sum = 0.0
        for w in win_list:
            ids_np = w["win_ids"]
            T_w = int(ids_np.shape[0])
            ids_2d = torch.from_numpy(ids_np.astype(np.int64, copy=False)).unsqueeze(0).to(device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            cand_ids, cand_feats = DC.extract_dual_suffix_candidates(ids_1d, cu_r, w_helper._copy_tables, max_win_dist=max_win)
            h_r = raw_model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                log_pos=lp_r, sink_local=sl_r, cand_ids=cand_ids, cand_feats=cand_feats,
            )
            pred_pos = torch.from_numpy(w["pred_pos"].astype(np.int64, copy=False)).to(device)
            tgt_sel = torch.from_numpy(w["tgt_sel"].astype(np.int64, copy=False)).to(device)
            h_sel = h_r.index_select(0, pred_pos)
            cids_sel = cand_ids.index_select(0, pred_pos)
            cfeats_sel = cand_feats.index_select(0, pred_pos)
            cz_sel = DC.cand_logit_dot(h_sel, W_lm, cids_sel)
            la_sel = raw_model.ptr_head(h_sel, cids_sel, cfeats_sel, cz_sel, V, copy_drop_prob=0.0, ptr_cal=BASE_PTR_CAL)
            lg_sel = DC.apply_pointer_and_cache_logits(
                h_sel, W_lm, ids_1d, cu_r, dk_r, cids_sel, la_sel, ptr_cal=BASE_PTR_CAL,
            ).float()
            lse = torch.logsumexp(lg_sel, dim=-1)
            tl = lg_sel.gather(1, tgt_sel[:, None])[:, 0]
            bits_sum += float(((lse - tl) / ln2).double().sum().item())
        return bits_sum

    # -------------------- Phase 1: Weight Snapshot Selection (`final` vs `ema` vs `swa`) --------------------
    sources = ["final"]
    if getattr(opt, "ema_updates", 0) >= 2:
        sources.append("ema")
    if getattr(opt, "swa_updates", 0) >= 2:
        sources.append("swa")

    snap_vec = torch.zeros((len(sources), 2), dtype=torch.float64, device=device)
    for si, src in enumerate(sources):
        sync_weights_and_fold(opt, raw_model, src, surface_rows, final_adam_snap=final_adam_snap)
        snap_vec[si, 0] = _eval_base_bits(my_fit)
        snap_vec[si, 1] = _eval_base_bits(my_val)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(snap_vec, op=dist.ReduceOp.SUM)

    snap_scores = {}
    best_src = "final"
    fin_fit_bpb = float(snap_vec[0, 0].item() / fit_bytes)
    fin_val_bpb = float(snap_vec[0, 1].item() / val_bytes)
    best_src_fit = fin_fit_bpb
    best_src_val = fin_val_bpb
    for si, src in enumerate(sources):
        fb = float(snap_vec[si, 0].item() / fit_bytes)
        vb = float(snap_vec[si, 1].item() / val_bytes)
        snap_scores[src] = {"fit_bpb": round(fb, 6), "val_bpb": round(vb, 6)}
        if src != "final" and fb < best_src_fit - 0.00008 and vb <= fin_val_bpb + 1e-6:
            best_src = src
            best_src_fit = fb
            best_src_val = vb

    sync_weights_and_fold(opt, raw_model, best_src, surface_rows, final_adam_snap=final_adam_snap)

    # -------------------- Phase 2: Cache Trunk Outputs on CPU RAM & Calibrate `DynEvalV2` --------------------
    @torch.no_grad()
    def _cache_trunk_cpu(win_list):
        cached = []
        for w in win_list:
            ids_np = w["win_ids"]
            T_w = int(ids_np.shape[0])
            ids_2d = torch.from_numpy(ids_np.astype(np.int64, copy=False)).unsqueeze(0).to(device)
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos_r = rope_cos.index_select(0, pos_r)
            sin_r = rope_sin.index_select(0, pos_r)
            ids_1d = ids_2d.reshape(-1)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
            cand_ids, cand_feats = DC.extract_dual_suffix_candidates(ids_1d, cu_r, w_helper._copy_tables, max_win_dist=max_win)
            h_r, xm_last, act_last = raw_model.hidden(
                ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, T_w),
                log_pos=lp_r, sink_local=sl_r, cand_ids=cand_ids, cand_feats=cand_feats,
                return_last_mlp_inputs=True,
            )
            _, _, _, zone_np = PTR.scan_positions_and_zones(ids_np, ptr_meta)
            cached.append(
                {
                    "w": w,
                    "cu_cpu": cu_r.cpu(),
                    "dk_cpu": dk_r.cpu(),
                    "zone_cpu": torch.from_numpy(zone_np),
                    "cand_ids_cpu": cand_ids.to(torch.int32).cpu(),
                    "cand_feats_cpu": cand_feats.to(torch.bfloat16).cpu(),
                    "h_cpu": h_r.to(torch.bfloat16).cpu(),
                    "xm_cpu": xm_last.to(torch.bfloat16).cpu(),
                    "act_cpu": act_last.to(torch.bfloat16).cpu(),
                }
            )
        return cached

    fit_trunk = _cache_trunk_cpu(my_fit)
    val_trunk = _cache_trunk_cpu(my_val)

    @torch.no_grad()
    def _eval_dyn_cfg_bits(trunk_list, d_cfg):
        W_lm = raw_model.lm_head.weight
        last_blk = raw_model.layers[-1]
        W_down_0 = last_blk.w_down.weight if getattr(last_blk, "w_down", None) is not None else None
        eps_m = float(raw_model.c["eps"])
        use_de = bool(d_cfg.get("enabled", False)) and (d_cfg.get("mode", "off") == "dyneval_v2")
        bits_sum = 0.0
        for item in trunk_list:
            w = item["w"]
            ids_1d = torch.from_numpy(w["win_ids"].astype(np.int64, copy=False)).to(device)
            cu_r = item["cu_cpu"].to(device)
            dk_r = item["dk_cpu"].to(device)
            cand_ids = item["cand_ids_cpu"].to(device=device, dtype=torch.long)
            cand_feats = item["cand_feats_cpu"].to(device=device, dtype=torch.float32)
            h_r = item["h_cpu"].to(device=device, dtype=raw_model.embed.weight.dtype)
            pred_pos = torch.from_numpy(w["pred_pos"].astype(np.int64, copy=False)).to(device)
            tgt_sel = torch.from_numpy(w["tgt_sel"].astype(np.int64, copy=False)).to(device)

            if use_de:
                zone_r = item["zone_cpu"].to(device)
                xm_r = item["xm_cpu"].to(device=device, dtype=h_r.dtype)
                act_r = item["act_cpu"].to(device=device, dtype=h_r.dtype)
                h_eff, lg_base = DE.causal_dyneval_window(
                    ids_1d, cu_r, h_r, W_lm, d_cfg,
                    inv_rms_row=inv_rms_dev, bij_lut=bij_lut, zone_id=zone_r,
                    x_mid_last=xm_r, act_last=act_r, W_down_0=W_down_0,
                    post_mlp_ln=last_blk.post_mlp_layernorm, final_ln=raw_model.norm, eps=eps_m,
                )
                h_sel = h_eff.index_select(0, pred_pos)
                lg_b_sel = lg_base.index_select(0, pred_pos)
                cids_sel = cand_ids.index_select(0, pred_pos)
                cfeats_sel = cand_feats.index_select(0, pred_pos)
                cz_sel = DC.gather_cand_logits(lg_b_sel, cids_sel, V)
                la_sel = raw_model.ptr_head(h_sel, cids_sel, cfeats_sel, cz_sel, V, copy_drop_prob=0.0, ptr_cal=BASE_PTR_CAL)
                lg_sel = DC.apply_pointer_and_cache_logits(
                    h_sel, W_lm, ids_1d, cu_r, dk_r, cids_sel, la_sel,
                    ptr_cal=BASE_PTR_CAL, precomputed_logits=lg_b_sel,
                ).float()
            else:
                h_sel = h_r.index_select(0, pred_pos)
                cids_sel = cand_ids.index_select(0, pred_pos)
                cfeats_sel = cand_feats.index_select(0, pred_pos)
                cz_sel = DC.cand_logit_dot(h_sel, W_lm, cids_sel)
                la_sel = raw_model.ptr_head(h_sel, cids_sel, cfeats_sel, cz_sel, V, copy_drop_prob=0.0, ptr_cal=BASE_PTR_CAL)
                lg_sel = DC.apply_pointer_and_cache_logits(
                    h_sel, W_lm, ids_1d, cu_r, dk_r, cids_sel, la_sel, ptr_cal=BASE_PTR_CAL,
                ).float()

            lse = torch.logsumexp(lg_sel, dim=-1)
            tl = lg_sel.gather(1, tgt_sel[:, None])[:, 0]
            bits_sum += float(((lse - tl) / ln2).double().sum().item())
        return bits_sum

    dyn_cands = _dyn_candidates(smoke_mode)
    if time.perf_counter() - t0 > hard_budget_s * 0.45:
        dyn_cands = dyn_cands[:2]
    dyn_fit_vec = torch.zeros((len(dyn_cands),), dtype=torch.float64, device=device)
    for di, d_cfg in enumerate(dyn_cands):
        dyn_fit_vec[di] = _eval_dyn_cfg_bits(fit_trunk, d_cfg)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(dyn_fit_vec, op=dist.ReduceOp.SUM)

    dyn_fit_bpbs = [float(dyn_fit_vec[i].item() / fit_bytes) for i in range(len(dyn_cands))]
    best_di = int(np.argmin(dyn_fit_bpbs))
    chosen_dyn = dict(dyn_cands[0])
    dyn_val_bpb = best_src_val
    if best_di > 0 and dyn_fit_bpbs[best_di] < dyn_fit_bpbs[0] - 0.00010:
        dv = torch.tensor([_eval_dyn_cfg_bits(val_trunk, dyn_cands[best_di])], dtype=torch.float64, device=device)
        if use_ddp and dist.is_initialized():
            dist.all_reduce(dv, op=dist.ReduceOp.SUM)
        cand_dyn_val = float(dv[0].item() / val_bytes)
        if cand_dyn_val < best_src_val - 0.00005:
            chosen_dyn = dict(dyn_cands[best_di])
            dyn_val_bpb = cand_dyn_val

    # -------------------- Phase 3: Calibrate Stage-3 `ptr_cal` & Materialize Post-Stage-2 States --------------------
    @torch.no_grad()
    def _materialize_stage2(trunk_list, d_cfg):
        W_lm = raw_model.lm_head.weight
        last_blk = raw_model.layers[-1]
        W_down_0 = last_blk.w_down.weight if getattr(last_blk, "w_down", None) is not None else None
        eps_m = float(raw_model.c["eps"])
        use_de = bool(d_cfg.get("enabled", False)) and (d_cfg.get("mode", "off") == "dyneval_v2")
        out = []
        for item in trunk_list:
            w = item["w"]
            ids_1d = torch.from_numpy(w["win_ids"].astype(np.int64, copy=False)).to(device)
            cu_r = item["cu_cpu"].to(device)
            h_r = item["h_cpu"].to(device=device, dtype=raw_model.embed.weight.dtype)
            cand_ids = item["cand_ids_cpu"].to(device=device, dtype=torch.long)
            if use_de:
                zone_r = item["zone_cpu"].to(device)
                xm_r = item["xm_cpu"].to(device=device, dtype=h_r.dtype)
                act_r = item["act_cpu"].to(device=device, dtype=h_r.dtype)
                h_eff, lg_base = DE.causal_dyneval_window(
                    ids_1d, cu_r, h_r, W_lm, d_cfg,
                    inv_rms_row=inv_rms_dev, bij_lut=bij_lut, zone_id=zone_r,
                    x_mid_last=xm_r, act_last=act_r, W_down_0=W_down_0,
                    post_mlp_ln=last_blk.post_mlp_layernorm, final_ln=raw_model.norm, eps=eps_m,
                )
                cz = DC.gather_cand_logits(lg_base, cand_ids, V)
                lg_base_cpu = lg_base.to(torch.bfloat16).cpu()
            else:
                h_eff = h_r
                cz = DC.cand_logit_dot(h_eff, W_lm, cand_ids)
                lg_base_cpu = None
            out.append(
                {
                    "w": w,
                    "cu_cpu": item["cu_cpu"],
                    "dk_cpu": item["dk_cpu"],
                    "zone_cpu": item["zone_cpu"],
                    "cand_ids_cpu": item["cand_ids_cpu"],
                    "cand_feats_cpu": item["cand_feats_cpu"],
                    "h_eff_cpu": h_eff.to(torch.bfloat16).cpu(),
                    "cz_cpu": cz.to(torch.float32).cpu(),
                    "lg_base_cpu": lg_base_cpu,
                }
            )
        return out

    fit_s2 = _materialize_stage2(fit_trunk, chosen_dyn)
    val_s2 = _materialize_stage2(val_trunk, chosen_dyn)
    del fit_trunk, val_trunk

    @torch.no_grad()
    def _eval_ptr_cal_bits(s2_list, p_cfg):
        W_lm = raw_model.lm_head.weight
        use_cache = float(p_cfg.get("cache_weight", 0.0)) > 0.0
        bits_sum = 0.0
        for item in s2_list:
            w = item["w"]
            ids_1d = torch.from_numpy(w["win_ids"].astype(np.int64, copy=False)).to(device)
            cu_r = item["cu_cpu"].to(device)
            dk_r = item["dk_cpu"].to(device)
            cand_ids = item["cand_ids_cpu"].to(device=device, dtype=torch.long)
            cand_feats = item["cand_feats_cpu"].to(device=device, dtype=torch.float32)
            h_eff = item["h_eff_cpu"].to(device=device, dtype=raw_model.embed.weight.dtype)
            cz = item["cz_cpu"].to(device=device, dtype=torch.float32)
            pred_pos = torch.from_numpy(w["pred_pos"].astype(np.int64, copy=False)).to(device)
            tgt_sel = torch.from_numpy(w["tgt_sel"].astype(np.int64, copy=False)).to(device)
            lg_b = item["lg_base_cpu"].to(device) if item["lg_base_cpu"] is not None else None

            if not use_cache:
                h_sel = h_eff.index_select(0, pred_pos)
                cids_sel = cand_ids.index_select(0, pred_pos)
                cfeats_sel = cand_feats.index_select(0, pred_pos)
                cz_sel = cz.index_select(0, pred_pos)
                lg_b_sel = lg_b.index_select(0, pred_pos) if lg_b is not None else None
                la_sel = raw_model.ptr_head(h_sel, cids_sel, cfeats_sel, cz_sel, V, copy_drop_prob=0.0, ptr_cal=p_cfg)
                lg_sel = DC.apply_pointer_and_cache_logits(
                    h_sel, W_lm, ids_1d, cu_r, dk_r, cids_sel, la_sel,
                    ptr_cal=p_cfg, precomputed_logits=lg_b_sel,
                ).float()
            else:
                la_all = raw_model.ptr_head(h_eff, cand_ids, cand_feats, cz, V, copy_drop_prob=0.0, ptr_cal=p_cfg)
                lg_all = DC.apply_pointer_and_cache_logits(
                    h_eff, W_lm, ids_1d, cu_r, dk_r, cand_ids, la_all,
                    ptr_cal=p_cfg, precomputed_logits=lg_b,
                )
                lg_sel = lg_all.index_select(0, pred_pos).float()

            lse = torch.logsumexp(lg_sel, dim=-1)
            tl = lg_sel.gather(1, tgt_sel[:, None])[:, 0]
            bits_sum += float(((lse - tl) / ln2).double().sum().item())
        return bits_sum

    ptr_cands = _ptr_cal_candidates(smoke_mode)
    ptr_fit_vec = torch.zeros((len(ptr_cands),), dtype=torch.float64, device=device)
    for pi, p_cfg in enumerate(ptr_cands):
        ptr_fit_vec[pi] = _eval_ptr_cal_bits(fit_s2, p_cfg)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(ptr_fit_vec, op=dist.ReduceOp.SUM)

    ptr_fit_bpbs = [float(ptr_fit_vec[i].item() / fit_bytes) for i in range(len(ptr_cands))]
    best_pi = int(np.argmin(ptr_fit_bpbs))
    chosen_ptr_cal = dict(ptr_cands[0])
    s3_val_bpb = dyn_val_bpb
    if best_pi > 0 and ptr_fit_bpbs[best_pi] < ptr_fit_bpbs[0] - 0.00005:
        pv = torch.tensor([_eval_ptr_cal_bits(val_s2, ptr_cands[best_pi])], dtype=torch.float64, device=device)
        if use_ddp and dist.is_initialized():
            dist.all_reduce(pv, op=dist.ReduceOp.SUM)
        cand_ptr_val = float(pv[0].item() / val_bytes)
        if cand_ptr_val < dyn_val_bpb - 0.00003:
            chosen_ptr_cal = dict(ptr_cands[best_pi])
            s3_val_bpb = cand_ptr_val

    # -------------------- Phase 4: Build Compact Shards -> `/dev/shm` -> `dist.destroy_process_group()` --------------------
    @torch.no_grad()
    def _extract_compact_shard(s2_list, split_name: str):
        W_lm = raw_model.lm_head.weight
        use_cache = float(chosen_ptr_cal.get("cache_weight", 0.0)) > 0.0
        recs = []
        for item in s2_list:
            w = item["w"]
            ids_np = w["win_ids"]
            ids_1d = torch.from_numpy(ids_np.astype(np.int64, copy=False)).to(device)
            cu_r = item["cu_cpu"].to(device)
            dk_r = item["dk_cpu"].to(device)
            cand_ids = item["cand_ids_cpu"].to(device=device, dtype=torch.long)
            cand_feats = item["cand_feats_cpu"].to(device=device, dtype=torch.float32)
            h_eff = item["h_eff_cpu"].to(device=device, dtype=raw_model.embed.weight.dtype)
            cz = item["cz_cpu"].to(device=device, dtype=torch.float32)
            pred_pos_np = w["pred_pos"]
            tgt_sel_np = w["tgt_sel"]
            pred_pos = torch.from_numpy(pred_pos_np.astype(np.int64, copy=False)).to(device)
            tgt_sel = torch.from_numpy(tgt_sel_np.astype(np.int64, copy=False)).to(device)
            lg_b = item["lg_base_cpu"].to(device) if item["lg_base_cpu"] is not None else None

            if not use_cache:
                h_sel = h_eff.index_select(0, pred_pos)
                cids_sel = cand_ids.index_select(0, pred_pos)
                cfeats_sel = cand_feats.index_select(0, pred_pos)
                cz_sel = cz.index_select(0, pred_pos)
                lg_b_sel = lg_b.index_select(0, pred_pos) if lg_b is not None else None
                la_sel = raw_model.ptr_head(h_sel, cids_sel, cfeats_sel, cz_sel, V, copy_drop_prob=0.0, ptr_cal=chosen_ptr_cal)
                lg_sel = DC.apply_pointer_and_cache_logits(
                    h_sel, W_lm, ids_1d, cu_r, dk_r, cids_sel, la_sel,
                    ptr_cal=chosen_ptr_cal, precomputed_logits=lg_b_sel,
                )
            else:
                la_all = raw_model.ptr_head(h_eff, cand_ids, cand_feats, cz, V, copy_drop_prob=0.0, ptr_cal=chosen_ptr_cal)
                lg_all = DC.apply_pointer_and_cache_logits(
                    h_eff, W_lm, ids_1d, cu_r, dk_r, cand_ids, la_all,
                    ptr_cal=chosen_ptr_cal, precomputed_logits=lg_b,
                )
                lg_sel = lg_all.index_select(0, pred_pos)

            lp_sel = F.log_softmax(lg_sel.float(), dim=-1)  # [P, V] normalized Stage-3 log-probs
            p_lm = lp_sel.exp()
            lm_ent = -(p_lm * lp_sel).sum(dim=-1, keepdim=True) * 0.25
            lm_max = lp_sel.max(dim=-1, keepdim=True).values * 0.25
            lm_stats = torch.cat([lm_ent, lm_max], dim=-1).cpu()  # [P, 2]
            s3_tgt_lp = lp_sel.gather(1, tgt_sel[:, None]).squeeze(-1).cpu()  # [P]

            # Extract RenderCopyV2 candidates intersected with scored `<tool_call>` positions `pred_pos`
            rc_rows_all, rc_cand_all, rc_mask_all, rc_feat_all = RC.candidates(ids_np, rc_tables)
            rc_pack = None
            if rc_rows_all.numel() > 0:
                pos_lookup = {int(p): idx for idx, p in enumerate(pred_pos_np.tolist())}
                keep_rc = []
                keep_pidx = []
                for r_i, r_pos in enumerate(rc_rows_all.tolist()):
                    p_idx = pos_lookup.get(int(r_pos))
                    if p_idx is not None:
                        keep_rc.append(r_i)
                        keep_pidx.append(p_idx)
                if keep_rc:
                    kr_t = torch.tensor(keep_rc, dtype=torch.long)
                    kp_t = torch.tensor(keep_pidx, dtype=torch.long, device=device)
                    rc_cand_k = rc_cand_all.index_select(0, kr_t)
                    rc_cand_dev = rc_cand_k.to(device)
                    lp_rc = lp_sel.index_select(0, kp_t)  # [M, V]
                    k_top = min(16, V)
                    top_lp_k, top_id_k = torch.topk(lp_rc, k=k_top, dim=-1)
                    rc_pack = {
                        "rc_pos": rc_rows_all.index_select(0, kr_t).to(torch.int32),
                        "rc_pidx": torch.tensor(keep_pidx, dtype=torch.int32),
                        "rc_tgt": torch.from_numpy(tgt_sel_np[keep_pidx]).to(torch.int32),
                        "rc_cand": rc_cand_k.to(torch.int32),
                        "rc_mask": rc_mask_all.index_select(0, kr_t),
                        "rc_feat": rc_feat_all.index_select(0, kr_t),
                        "rc_s3_cand_lp": lp_rc.gather(1, rc_cand_dev).cpu(),
                        "rc_s3_tgt_lp": s3_tgt_lp.index_select(0, torch.tensor(keep_pidx, dtype=torch.long)),
                        "rc_top_ids": top_id_k.to(torch.int32).cpu(),
                        "rc_s3_top_lp": top_lp_k.cpu(),
                    }

            _, doc_np, seg_np, zone_np = PTR.scan_positions_and_zones(ids_np, ptr_meta)
            recs.append(
                {
                    "split": split_name,
                    "doc_idx": w["doc_idx"],
                    "win_idx": w["win_idx"],
                    "win_ids": torch.from_numpy(ids_np),
                    "doc_id": torch.from_numpy(doc_np),
                    "seg_starts": torch.from_numpy(seg_np),
                    "zone_id": torch.from_numpy(zone_np),
                    "h_eff": item["h_eff_cpu"],
                    "pred_pos": torch.from_numpy(pred_pos_np),
                    "tgt_sel": torch.from_numpy(tgt_sel_np),
                    "lm_stats": lm_stats,
                    "s3_tgt_lp": s3_tgt_lp,
                    "rc": rc_pack,
                }
            )
        return recs

    my_shard = _extract_compact_shard(fit_s2, "fit") + _extract_compact_shard(val_s2, "val")
    del fit_s2, val_s2
    if device.type == "cuda":
        torch.cuda.empty_cache()

    shard_path = f"{shm_prefix}_r{rank}.pt"
    all_shard_paths = [f"{shm_prefix}_r{r}.pt" for r in range(world)]
    try:
        torch.save(my_shard, shard_path)
        del my_shard
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        if rank != 0:
            return None

        # -------------------- Phase 5 (Rank 0 Only, PG Destroyed!): Fit `SessionPointerV2` & `RenderCopyV2` --------------------
        all_fit = []
        all_val = []
        for sp in all_shard_paths:
            if os.path.exists(sp):
                recs = torch.load(sp, map_location="cpu", weights_only=False)
                for r_item in recs:
                    if r_item["split"] == "fit":
                        all_fit.append(r_item)
                    else:
                        all_val.append(r_item)
                try:
                    os.unlink(sp)
                except OSError:
                    pass
    finally:
        if rank == 0:
            for sp in all_shard_paths:
                if os.path.exists(sp):
                    try:
                        os.unlink(sp)
                    except OSError:
                        pass

    all_fit.sort(key=lambda r_item: (r_item["doc_idx"], r_item["win_idx"]))
    all_val.sort(key=lambda r_item: (r_item["doc_idx"], r_item["win_idx"]))

    # Fit `SessionPointerV2` on `all_fit`, gated strictly on `all_val`
    session_ptr_final = None
    ptr_val_bpb = s3_val_bpb
    if len(all_fit) > 0 and len(all_val) > 0 and (time.perf_counter() - t0) < hard_budget_s - 18.0:
        d_hidden = int(raw_model.c["hidden"])
        sptr = PTR.SessionPointerV2(
            d_hidden,
            ptr_meta["canonical"],
            ptr_meta["emissions"],
            d_qk=96,
            gate_hid=96,
        ).to(device)
        n_ep = 2 if smoke_mode else 7
        total_steps = max(1, n_ep * len(all_fit))
        opt_ptr = torch.optim.AdamW(sptr.parameters(), lr=3.0e-3, weight_decay=1.0e-2)
        rng = np.random.default_rng(202621)
        best_ptr_sd = None
        best_ptr_vb = s3_val_bpb

        @torch.no_grad()
        def _eval_sptr_val():
            sptr.eval()
            bits = 0.0
            for r_item in all_val:
                ids_d = r_item["win_ids"].to(device=device, dtype=torch.long)
                h_d = r_item["h_eff"].to(device=device, dtype=torch.float32)
                pos_d = r_item["pred_pos"].to(device=device, dtype=torch.long)
                tgt_d = r_item["tgt_sel"].to(device=device, dtype=torch.long)
                st_d = r_item["lm_stats"].to(device=device, dtype=torch.float32)
                bt_d = r_item["s3_tgt_lp"].to(device=device, dtype=torch.float32)
                doc_d = r_item["doc_id"].to(device)
                seg_d = r_item["seg_starts"].to(device)
                zon_d = r_item["zone_id"].to(device)
                lp_out = sptr.forward_targets(
                    ids_d, h_d, None, pos_d, tgt_d, doc_d, seg_d, zon_d, eos_id,
                    lm_stats=st_d, base_tgt_lp_all=bt_d,
                )
                bits += float((-lp_out.double() / ln2).sum().item())
            return float(bits / val_bytes)

        step_i = 0
        for ep in range(n_ep):
            if (time.perf_counter() - t0) > hard_budget_s - 12.0:
                break
            sptr.train()
            order = rng.permutation(len(all_fit))
            for idx_w in order:
                if (time.perf_counter() - t0) > hard_budget_s - 12.0:
                    break
                r_item = all_fit[int(idx_w)]
                pos_d = r_item["pred_pos"].to(device=device, dtype=torch.long)
                if pos_d.numel() == 0:
                    continue
                lr_cur = 3.0e-3 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, step_i / float(total_steps))))
                for pg in opt_ptr.param_groups:
                    pg["lr"] = max(1.5e-4, lr_cur)
                ids_d = r_item["win_ids"].to(device=device, dtype=torch.long)
                h_d = r_item["h_eff"].to(device=device, dtype=torch.float32)
                tgt_d = r_item["tgt_sel"].to(device=device, dtype=torch.long)
                st_d = r_item["lm_stats"].to(device=device, dtype=torch.float32)
                bt_d = r_item["s3_tgt_lp"].to(device=device, dtype=torch.float32)
                doc_d = r_item["doc_id"].to(device)
                seg_d = r_item["seg_starts"].to(device)
                zon_d = r_item["zone_id"].to(device)

                opt_ptr.zero_grad(set_to_none=True)
                lp_out = sptr.forward_targets(
                    ids_d, h_d, None, pos_d, tgt_d, doc_d, seg_d, zon_d, eos_id,
                    lm_stats=st_d, base_tgt_lp_all=bt_d,
                )
                loss = -lp_out.mean()
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(sptr.parameters(), 1.0)
                    opt_ptr.step()
                step_i += 1

            vb_ep = _eval_sptr_val()
            if math.isfinite(vb_ep) and vb_ep < best_ptr_vb - 0.00008:
                best_ptr_vb = vb_ep
                best_ptr_sd = {k: v.detach().cpu().clone() for k, v in sptr.state_dict().items()}

        if best_ptr_sd is not None:
            sptr.load_state_dict(best_ptr_sd)
            sptr.eval()
            session_ptr_final = sptr
            ptr_val_bpb = best_ptr_vb

    # Fit `RenderCopyV2` (`RC.Bonus`) on post-`SessionPointerV2` sparse log-probs, gated strictly on `all_val`
    rc_bonus_final = None
    rc_val_bpb = ptr_val_bpb

    @torch.no_grad()
    def _collect_rc_tensors(rec_list):
        cand_l, mask_l, feat_l, tgt_l, cand_lp_l, tgt_lp_l, top_lp_l = [], [], [], [], [], [], []
        for r_item in rec_list:
            rc = r_item["rc"]
            if rc is None or rc["rc_pos"].numel() == 0:
                continue
            cand_k = rc["rc_cand"].to(device=device, dtype=torch.long)
            mask_k = rc["rc_mask"].to(device=device)
            feat_k = rc["rc_feat"].to(device=device, dtype=torch.float32)
            tgt_k = rc["rc_tgt"].to(device=device, dtype=torch.long)
            s3_cand_lp = rc["rc_s3_cand_lp"].to(device=device, dtype=torch.float32)
            s3_tgt_lp = rc["rc_s3_tgt_lp"].to(device=device, dtype=torch.float32)
            top_ids = rc["rc_top_ids"].to(device=device, dtype=torch.long)
            s3_top_lp = rc["rc_s3_top_lp"].to(device=device, dtype=torch.float32)

            if session_ptr_final is not None:
                ids_d = r_item["win_ids"].to(device=device, dtype=torch.long)
                h_d = r_item["h_eff"].to(device=device, dtype=torch.float32)
                rc_pos_d = rc["rc_pos"].to(device=device, dtype=torch.long)
                pidx_d = rc["rc_pidx"].to(device=device, dtype=torch.long)
                st_rc = r_item["lm_stats"].to(device=device, dtype=torch.float32).index_select(0, pidx_d)
                col_ids = torch.cat([cand_k, tgt_k[:, None], top_ids], dim=1)
                col_s3_lp = torch.cat([s3_cand_lp, s3_tgt_lp[:, None], s3_top_lp], dim=1)
                col_post_lp = session_ptr_final.eval_sparse_cols(
                    ids_d, h_d, rc_pos_d, st_rc, col_ids, col_s3_lp,
                    r_item["doc_id"].to(device), r_item["seg_starts"].to(device), r_item["zone_id"].to(device), eos_id,
                )
                Kc = cand_k.shape[1]
                cand_lp = col_post_lp[:, :Kc]
                tgt_lp = col_post_lp[:, Kc]
                top_lp = col_post_lp.max(dim=-1, keepdim=True).values
            else:
                cand_lp = s3_cand_lp
                tgt_lp = s3_tgt_lp
                top_lp = s3_top_lp[:, 0:1]

            cand_l.append(cand_k)
            mask_l.append(mask_k)
            feat_l.append(feat_k)
            tgt_l.append(tgt_k)
            cand_lp_l.append(cand_lp)
            tgt_lp_l.append(tgt_lp)
            top_lp_l.append(top_lp)

        if not cand_l:
            return None
        return (
            torch.cat(cand_l, dim=0),
            torch.cat(mask_l, dim=0),
            torch.cat(feat_l, dim=0),
            torch.cat(tgt_l, dim=0),
            torch.cat(cand_lp_l, dim=0),
            torch.cat(tgt_lp_l, dim=0),
            torch.cat(top_lp_l, dim=0),
        )

    def _rc_delta_bits(rc_net: RC.Bonus, pack_t):
        cand_t, mask_t, feat_t, tgt_t, cand_lp_t, tgt_lp_t, top_lp_t = pack_t
        b = torch.where(mask_t, rc_net(feat_t, cand_lp_t, top_lp_t), torch.zeros_like(cand_lp_t))
        p_cands = (mask_t.float() * cand_lp_t.exp()).sum(dim=-1, keepdim=True)
        log_p_rest = (1.0 - p_cands).clamp(min=1e-12).log()
        log_Z = torch.logsumexp(
            torch.cat([log_p_rest, (cand_lp_t + b).masked_fill(~mask_t, -1e30)], dim=-1),
            dim=-1,
        )
        tgt_b = torch.where(mask_t & (cand_t == tgt_t[:, None]), b, torch.zeros_like(b)).sum(dim=-1)
        new_tgt_lp = tgt_lp_t + tgt_b - log_Z
        # Negative bits saved relative to `tgt_lp_t` (`< 0` means improvement)
        return new_tgt_lp, (tgt_lp_t - new_tgt_lp) / ln2

    if (time.perf_counter() - t0) < hard_budget_s - 6.0:
        rc_fit_pack = _collect_rc_tensors(all_fit)
        rc_val_pack = _collect_rc_tensors(all_val)
        if rc_fit_pack is not None and rc_val_pack is not None and rc_fit_pack[0].shape[0] >= 16:
            rc_net = RC.Bonus(hidden=32).to(device)
            opt_rc = torch.optim.AdamW(rc_net.parameters(), lr=1.5e-2, weight_decay=1.0e-3)
            n_rc_steps = 24 if smoke_mode else 120
            best_rc_sd = None
            best_rc_vb = ptr_val_bpb
            for st in range(n_rc_steps):
                if (time.perf_counter() - t0) > hard_budget_s - 4.0:
                    break
                rc_net.train()
                opt_rc.zero_grad(set_to_none=True)
                new_lp_f, _ = _rc_delta_bits(rc_net, rc_fit_pack)
                loss_rc = -new_lp_f.mean()
                if torch.isfinite(loss_rc):
                    loss_rc.backward()
                    torch.nn.utils.clip_grad_norm_(rc_net.parameters(), 1.0)
                    opt_rc.step()
                if (st + 1) % 8 == 0 or st == n_rc_steps - 1:
                    rc_net.eval()
                    with torch.no_grad():
                        _, delta_b_v = _rc_delta_bits(rc_net, rc_val_pack)
                        cand_vb = ptr_val_bpb + float(delta_b_v.double().sum().item() / val_bytes)
                    if math.isfinite(cand_vb) and cand_vb < best_rc_vb - 0.00004:
                        best_rc_vb = cand_vb
                        best_rc_sd = {k: v.detach().cpu().clone() for k, v in rc_net.state_dict().items()}
            if best_rc_sd is not None:
                rc_net.load_state_dict(best_rc_sd)
                rc_net.eval()
                rc_bonus_final = rc_net
                rc_val_bpb = best_rc_vb

    # -------------------- Phase 6: Exact End-to-End `_M.logits` Verification Gate --------------------
    chk_wins = all_val[: (2 if smoke_mode else min(6, len(all_val)))]
    if chk_wins:
        w_full = M._M(
            raw_model, ctok, device, seq_len,
            ptr_cal=chosen_ptr_cal, dyn_cfg=chosen_dyn, head_inv_rms=inv_rms_dev,
            session_ptr=session_ptr_final, rc_bonus=rc_bonus_final,
        )
        w_s3 = M._M(
            raw_model, ctok, device, seq_len,
            ptr_cal=chosen_ptr_cal, dyn_cfg={"name": "off", "enabled": False, "mode": "off"},
        )
        bits_full = 0.0
        bits_s3 = 0.0
        finite_ok = True
        with torch.no_grad():
            for r_item in chk_wins:
                x_in = r_item["win_ids"].to(device=device, dtype=torch.long).unsqueeze(0)
                pos_d = r_item["pred_pos"].to(device=device, dtype=torch.long)
                tgt_d = r_item["tgt_sel"].to(device=device, dtype=torch.long)
                lg_f = w_full.logits(x_in)[0].index_select(0, pos_d).float()
                lg_b = w_s3.logits(x_in)[0].index_select(0, pos_d).float()
                if not torch.isfinite(lg_f).all():
                    finite_ok = False
                    break
                bits_full += float(((torch.logsumexp(lg_f, dim=-1) - lg_f.gather(1, tgt_d[:, None])[:, 0]) / ln2).double().sum().item())
                bits_s3 += float(((torch.logsumexp(lg_b, dim=-1) - lg_b.gather(1, tgt_d[:, None])[:, 0]) / ln2).double().sum().item())
        if not finite_ok or bits_full > bits_s3 + 1e-3 * max(1.0, abs(bits_s3)):
            # Graceful fallback to verified Stage-3 pipeline if full wrapper degraded on exact end-to-end check
            chosen_dyn = {"name": "off", "enabled": False, "mode": "off"}
            session_ptr_final = None
            rc_bonus_final = None

    cal_report = {
        "status": "ok",
        "weight_source": best_src,
        "snapshots": snap_scores,
        "dyn_selected": chosen_dyn.get("name", chosen_dyn.get("mode", "off")),
        "dyn_fit_bpbs": {c["name"]: round(b, 6) for c, b in zip(dyn_cands, dyn_fit_bpbs)},
        "dyn_val_bpb": round(dyn_val_bpb, 6),
        "ptr_cal_selected": chosen_ptr_cal.get("name", "base"),
        "ptr_fit_bpbs": {c["name"]: round(b, 6) for c, b in zip(ptr_cands, ptr_fit_bpbs)},
        "s3_val_bpb": round(s3_val_bpb, 6),
        "session_ptr_enabled": session_ptr_final is not None,
        "ptr_val_bpb": round(ptr_val_bpb, 6),
        "rendercopy_enabled": rc_bonus_final is not None,
        "final_val_bpb": round(rc_val_bpb, 6),
        "fit_docs": len(fit_texts),
        "val_docs": len(val_texts),
        "fit_wins": len(fit_wins),
        "val_wins": len(val_wins),
        "cal_s": round(time.perf_counter() - t0, 3),
    }
    return chosen_dyn, chosen_ptr_cal, session_ptr_final, rc_bonus_final, cal_report
