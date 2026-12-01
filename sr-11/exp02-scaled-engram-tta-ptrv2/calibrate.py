"""In-Clock Unseen-Repo Holdout SWA Selection + Sequential Additive Post-Backbone Calibration & Ablation.

All steps run strictly inside `clock.start() ... clock.stop()` across 8 GPUs on unseen singleton-repo
sessions (`holdout_texts`) sampled strictly from `--data/train` (never trained on by backbone or copy heads).

Logs an exact 5-step additive holdout `tool_args` BPB cascade (`DIGEST_01` / `03:55 UTC` ablation requirement):
  Step 0: Final iterate static backbone
  Step 1: Cooldown Spherical SWA vs Final iterate (selects strictly better weights before fitting copy heads)
  Step 2: + Zero-Staleness Post-Attention Top-SwiGLU + Multi-Rate `3TS` Spherical `lm_head` Krause DynEval
  Step 3: + `SessionPointerV2` (2-head semantic + 6 contiguous + 3 Levenshtein-1 edit-shadow + 4 transducers)
  Step 4: + `RenderCopyV2` (completed `<tool_response>`, `<think>`, and `user`-turn JSON-escaped retrieval)
  Step 5: + CoCoLex-Gated `CorpusPPM` (`5/3`-gram resolved-corpus `<tool_call>` phrasebook)
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import corpus_ppm
import model as M
import pointer
import rendercopy


def _prepare_holdout_windows(w_helper, holdout_texts: list, seq_len: int, min_doc_toks: int, rank: int, world: int, smoke_mode: bool):
    """Slices rank-local unseen holdout documents into exact `nanotb.score` sliding windows."""
    n_docs = len(holdout_texts)
    doc_bytes_local = np.zeros(n_docs, dtype=np.float64)
    my_docs = list(range(rank, n_docs, world))
    win_specs = []
    S = max(1, seq_len // 2)
    for d_idx in my_docs:
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            text = text[:seq_len * 16]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= min_doc_toks:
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
        doc_bytes_local[d_idx] = float(a_bytes)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                win_specs.append((d_idx, sf, win_ids_list, win_mask_np[sf:len(win_ids_list)].copy()))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    return win_specs, doc_bytes_local


@torch.no_grad()
def _score_static_backbone_windows(model, win_specs, n_docs: int, doc_bytes_local: np.ndarray, eot_id: int, device: torch.device, use_ddp: bool):
    seq_len = int(model.c["seq_len"])
    eos_id = int(model.c["eos_id"])
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    ln2 = math.log(2.0)

    doc_bits = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    doc_bytes = torch.from_numpy(doc_bytes_local).to(device=device, dtype=torch.float64)
    W = model.lm_head.weight

    for d_idx, sf, win_ids_list, sel_mask_np in win_specs:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        ids_1d = ids_2d.reshape(-1)
        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
        h = model.hidden(ids_1d, cos, sin, dk, cu, max(1, len(win_ids_list)), log_pos=lp, sink_local=sl)
        W_dt = W.to(h.dtype)
        T_w = int(ids_1d.numel())
        sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
        # Score only positions `[sf-1 : T_w-1]` where `sel_mask` is True!
        q_idx = torch.nonzero(sel_mask).reshape(-1)
        if q_idx.numel() > 0:
            pos_pred = (sf - 1) + q_idx
            tgt_pred = ids_1d.index_select(0, sf + q_idx)
            logits_q = (h.index_select(0, pos_pred) @ W_dt.t()).float()
            bits_q = F.cross_entropy(logits_q, tgt_pred, reduction="sum") / ln2
            doc_bits[d_idx] += float(bits_q.double().item())

    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
    return doc_bits, doc_bytes


@torch.no_grad()
def select_swa_or_final_on_holdout(
    model,
    opt,
    ctok,
    holdout_texts: list,
    build_fisher_fn,
    fisher_prior_alpha: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """Compares Final Iterate vs Cooldown Spherical SWA on unseen holdout sessions strictly inside clock."""
    t0 = time.perf_counter()
    model.eval()
    row_nu_final = opt.sync_fp32_to_model()
    head_fisher = build_fisher_fn(row_nu_final, opt.cum_b2_head, prior_alpha=fisher_prior_alpha)
    swa_cnt = int(getattr(opt, "swa_count", 0))
    if swa_cnt <= 0 or len(holdout_texts) == 0:
        return "final", head_fisher, {"swa_count": swa_cnt, "selected": "final", "swa_s": round(time.perf_counter() - t0, 2)}

    seq_len = int(model.c["seq_len"])
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False}, head_fisher=head_fisher)
    win_specs, doc_bytes_local = _prepare_holdout_windows(
        w_helper, holdout_texts, seq_len, min_doc_toks=64, rank=rank, world=world, smoke_mode=smoke_mode
    )
    bits_fin, bytes_tot = _score_static_backbone_windows(
        model, win_specs, len(holdout_texts), doc_bytes_local, int(w_helper.eot_id), device, use_ddp
    )
    valid = bytes_tot > 0
    tot_b = float(bytes_tot[valid].sum().item())
    if tot_b <= 0:
        return "final", head_fisher, {"swa_count": swa_cnt, "selected": "final", "status": "zero_bytes"}

    bpb_final = float(bits_fin[valid].sum().item() / tot_b)
    per_doc_fin = (bits_fin[valid] / bytes_tot[valid]).cpu().numpy()

    final_sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    opt.apply_swa_to_model()
    model.eval()
    bits_swa, _ = _score_static_backbone_windows(
        model, win_specs, len(holdout_texts), doc_bytes_local, int(w_helper.eot_id), device, use_ddp
    )
    bpb_swa = float(bits_swa[valid].sum().item() / tot_b)
    per_doc_swa = (bits_swa[valid] / bytes_tot[valid]).cpu().numpy()
    gain_swa = bpb_final - bpb_swa
    win_rate = float(np.mean(per_doc_swa <= per_doc_fin))

    if gain_swa >= 0.00004 and win_rate >= 0.50:
        selected = "swa"
    else:
        model.load_state_dict({k: v.to(device) for k, v in final_sd_cpu.items()})
        model.mark_weights_dirty()
        model.eval()
        selected = "final"
    del final_sd_cpu

    return selected, head_fisher, {
        "swa_count": swa_cnt,
        "bpb_final_static": round(bpb_final, 6),
        "bpb_swa_static": round(bpb_swa, 6),
        "swa_gain_bpb": round(gain_swa, 6),
        "swa_win_rate": round(win_rate, 3),
        "selected": selected,
        "swa_s": round(time.perf_counter() - t0, 2),
    }


@torch.no_grad()
def verify_full_stack_causality(
    model,
    ctok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fisher,
    post_cfg: dict = None,
    ptr_mod=None,
    rc_mod=None,
    ppm_table=None,
    ppm_gate=None,
) -> float:
    """Perturbs suffix `y[:, cut:]` (including `<tool_call>`, `<tool_response>`, `user`, and `<eos>` tokens)
    and verifies exact prefix invariance `max(|logits(x)[:, :cut] - logits(y)[:, :cut]|)` across the full stack.
    """
    c_sz = max(64, int(dyn_cfg.get("chunk", 128)))
    T_chk = min(int(seq_len), max(c_sz * 3 + 53, 480))
    if T_chk < 24:
        return 0.0
    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg=dyn_cfg, head_fisher=head_fisher,
        post_cfg=post_cfg, ptr_mod=ptr_mod, rc_mod=rc_mod,
        ppm_table=ppm_table, ppm_gate=ppm_gate,
    )
    g = torch.Generator().manual_seed(4242)
    V = int(model.c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    starts = getattr(ctok, "special_tokens", None) or {}
    tc_in = int(starts.get("<tool_call>", -1))
    tc_out = int(starts.get("</tool_call>", -1))
    tr_in = int(starts.get("<tool_response>", -1))
    tr_out = int(starts.get("</tool_response>", -1))
    eos_id = int(model.c["eos_id"])

    if T_chk >= 160:
        if tr_in >= 0 and tr_out >= 0:
            x[0, 12] = tr_in
            x[0, 48] = tr_out
        if tc_in >= 0 and tc_out >= 0:
            x[0, 60] = tc_in
            x[0, 96] = tc_out
        x[0, T_chk // 3] = eos_id
        if tr_in >= 0 and tr_out >= 0:
            x[0, T_chk // 3 + 10] = tr_in
            x[0, T_chk // 3 + 35] = tr_out
        if tc_in >= 0:
            x[0, T_chk // 2 + 4] = tc_in

    cut = T_chk // 2 + 19
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    if cut + 3 < T_chk:
        y[0, cut] = eos_id  # Stress-test exact `cut` boundary when `ids[cut]` flips to `<eos>`!
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    # Also verify statelessness across consecutive calls on `x`
    lx2 = w_wrap.logits(x)[:, :cut]
    diff_cau = float((lx.float() - ly.float()).abs().max().item())
    diff_state = float((lx.float() - lx2.float()).abs().max().item())
    return max(diff_cau, diff_state)


@torch.no_grad()
def calibrate_full_stack_on_holdout(
    model,
    ctok,
    head_fisher: torch.Tensor,
    holdout_texts: list,
    seq_len: int,
    dyn_chunk: int,
    post_mods: dict,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    force_enable_all: bool = False,
):
    """8-GPU sequential additive calibration of DynEval (`Post-Attn Top-SwiGLU + 3TS`), `SessionPointerV2`,
    `RenderCopyV2`, and `CorpusPPM` on unseen holdout sessions strictly inside clock.
    """
    t0 = time.perf_counter()
    static_dyn = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "adapt_top_mlp": False,
        "lr_mlp": 0.0,
        "mlp_decay": 0.05,
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "lr_head": 0.0,
    }
    post_cfg = {
        "use_pointer": False,
        "ptr_scale": 1.0,
        "use_rendercopy": False,
        "rc_scale": 1.0,
        "use_ppm": False,
        "ppm_scale": 1.0,
    }
    ptr_mod = post_mods.get("pointer") if post_mods else None
    rc_mod = post_mods.get("rendercopy") if post_mods else None
    ppm_table = post_mods.get("ppm_table") if post_mods else None
    ppm_gate = post_mods.get("ppm_gate") if post_mods else None

    n_docs = len(holdout_texts)
    if n_docs == 0:
        if force_enable_all:
            post_cfg["use_pointer"] = ptr_mod is not None
            post_cfg["use_rendercopy"] = rc_mod is not None
            post_cfg["use_ppm"] = (ppm_table is not None) and (ppm_gate is not None)
        return static_dyn, post_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    dyn_candidates = [
        static_dyn,
        {"name": "3ts_256_head_conj", "enabled": True, "adapt_top_mlp": False, "lr_mlp": 0.0, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.38, "dec_fast": 0.10, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_head_conj", "enabled": True, "adapt_top_mlp": False, "lr_mlp": 0.0, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.32, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "3ts_128_head_tilt_conj", "enabled": True, "adapt_top_mlp": False, "lr_mlp": 0.0, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.32, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.72, "r0_pow": 0.90},
        {"name": "post_swiglu_256_conserv", "enabled": True, "adapt_top_mlp": True, "lr_mlp": 0.012, "mlp_decay": 0.06, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.26, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.38, "dec_fast": 0.10, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "post_swiglu_256_mid", "enabled": True, "adapt_top_mlp": True, "lr_mlp": 0.022, "mlp_decay": 0.05, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.38, "dec_fast": 0.10, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
        {"name": "post_swiglu_256_tilt", "enabled": True, "adapt_top_mlp": True, "lr_mlp": 0.020, "mlp_decay": 0.05, "head_mode": "sph_multits", "chunk": 256, "eta_ultra": 0.28, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.38, "dec_fast": 0.10, "dec_slow": 0.008, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 0.74, "r0_pow": 0.90},
        {"name": "post_swiglu_128_mid", "enabled": True, "adapt_top_mlp": True, "lr_mlp": 0.016, "mlp_decay": 0.04, "head_mode": "sph_multits", "chunk": 128, "eta_ultra": 0.30, "eta_fast": 0.32, "eta_slow": 0.14, "dec_ultra": 0.28, "dec_fast": 0.065, "dec_slow": 0.005, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0},
    ]
    if smoke_mode:
        dyn_candidates = [dyn_candidates[0], dyn_candidates[2], dyn_candidates[5]]

    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_dyn, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    starts = getattr(ctok, "special_tokens", None) or {}
    tc_enter = int(starts.get("<tool_call>", -2))
    tc_leave = int(starts.get("</tool_call>", -2))
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    min_doc_toks = 64 if smoke_mode else max(64, min(int(dyn_chunk), 128))

    win_specs, doc_bytes_local = _prepare_holdout_windows(
        w_helper, holdout_texts, seq_len, min_doc_toks=min_doc_toks, rank=rank, world=world, smoke_mode=smoke_mode
    )
    doc_bytes = torch.from_numpy(doc_bytes_local).to(device=device, dtype=torch.float64)
    if use_ddp:
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_dyn, post_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    # Cache `(x_mid, h_mlp, h_static)` once per holdout window on each rank (zero trunk recomputation!)
    cached_windows = []
    for d_idx, sf, win_ids_list, sel_mask_np in win_specs:
        ids_2d = torch.tensor([win_ids_list], dtype=torch.long, device=device)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        ids_1d = ids_2d.reshape(-1)
        log_pos_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sink_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
        x_mid, h_mlp = model.hidden(
            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(win_ids_list)),
            log_pos=log_pos_r, sink_local=sink_r, return_pre_top=True,
        )
        h_static = model.top_mlp_static(x_mid, h_mlp)
        w_np, reset_np = M.compute_causal_role_and_reset(win_ids_list, w_helper._role_tbl)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
        call_pos = pointer.call_positions(ids_1d, tc_enter, tc_leave, eot_id_h, eos_id=eos_id)
        cached_windows.append({
            "d_idx": d_idx,
            "sf": sf,
            "ids_list": win_ids_list,
            "ids_1d": ids_1d,
            "sel_mask": sel_mask,
            "x_mid": x_mid,
            "h_mlp": h_mlp,
            "h_static": h_static,
            "w_tgt": w_tgt,
            "w_np": w_np,
            "reset_np": reset_np,
            "call_pos": call_pos,
        })

    def _score_window_logits_fn(eval_fn, n_c: int):
        bits_mat = torch.zeros((n_c, n_docs), dtype=torch.float64, device=device)
        for c_i in range(n_c):
            for w_rec in cached_windows:
                lg = eval_fn(c_i, w_rec)
                T_w = int(w_rec["ids_1d"].numel())
                sf = w_rec["sf"]
                nll_bits = F.cross_entropy(lg[sf - 1:T_w - 1], w_rec["ids_1d"][sf:T_w], reduction="none") / ln2
                bits_mat[c_i, w_rec["d_idx"]] += float(nll_bits[w_rec["sel_mask"]].double().sum().item())
        if use_ddp:
            dist.all_reduce(bits_mat, op=dist.ReduceOp.SUM)
        bpb_list = (bits_mat[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
        per_doc = (bits_mat[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
        return bpb_list, per_doc

    cascade = []

    # -------------------------------------------------------------------------
    # Step 2: Calibrate DynEval (`Static` vs `Head-3TS` vs `Post-Attn SwiGLU + 3TS`)
    # -------------------------------------------------------------------------
    n_dyn = len(dyn_candidates)
    dyn_bpb, dyn_per_doc = _score_window_logits_fn(
        lambda c_i, w_r: M.dyn_logits_post_attn(
            model, Wh0, w_r["x_mid"], w_r["h_mlp"], w_r["h_static"],
            w_r["ids_1d"], w_r["w_tgt"], w_r["w_np"], w_r["reset_np"],
            head_fisher, dyn_candidates[c_i], bij_lut=w_helper._bij_lut,
        ),
        n_dyn,
    )
    cur_bpb = dyn_bpb[0]
    cur_per_doc = dyn_per_doc[0]
    cascade.append({"stage": "backbone_static", "bpb": round(cur_bpb, 6)})

    best_dyn_idx = 0
    best_dyn_gain = 0.0
    for c_i in range(1, n_dyn):
        gain = cur_bpb - dyn_bpb[c_i]
        wins = float(np.mean(dyn_per_doc[c_i] < cur_per_doc - 1e-6))
        if (force_enable_all and c_i == n_dyn - 1) or (gain >= 0.00012 and wins >= 0.55 and gain > best_dyn_gain):
            best_dyn_idx = c_i
            best_dyn_gain = gain

    if best_dyn_idx > 0:
        chosen_dyn = dict(dyn_candidates[best_dyn_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "lr_mlp"):
            if k_lr in chosen_dyn and float(chosen_dyn[k_lr]) > 0.0:
                chosen_dyn[k_lr] = round(float(chosen_dyn[k_lr]) * shrink, 6)
        cau_d = verify_full_stack_causality(model, ctok, device, seq_len, chosen_dyn, head_fisher)
        if math.isfinite(cau_d) and cau_d <= 1e-4:
            cur_bpb = dyn_bpb[best_dyn_idx]
            cur_per_doc = dyn_per_doc[best_dyn_idx]
        else:
            chosen_dyn = static_dyn
    else:
        chosen_dyn = static_dyn
    cascade.append({
        "stage": "+dyneval",
        "enabled": bool(chosen_dyn.get("enabled", False)),
        "variant": str(chosen_dyn.get("name", "static")),
        "bpb": round(cur_bpb, 6),
    })

    # Materialize current logits per window for sequential post-backbone calibration
    for w_rec in cached_windows:
        w_rec["cur_logits"] = M.dyn_logits_post_attn(
            model, Wh0, w_rec["x_mid"], w_rec["h_mlp"], w_rec["h_static"],
            w_rec["ids_1d"], w_rec["w_tgt"], w_rec["w_np"], w_rec["reset_np"],
            head_fisher, chosen_dyn, bij_lut=w_helper._bij_lut,
        )
        # `x_mid` and `h_mlp` are no longer needed once `cur_logits` and `h_static` are computed
        w_rec["x_mid"] = None
        w_rec["h_mlp"] = None

    # -------------------------------------------------------------------------
    # Step 3: Calibrate `+ SessionPointerV2` (`ptr_scale in (1.0, 0.85)`)
    # -------------------------------------------------------------------------
    if ptr_mod is not None:
        ptr_scales = [1.0, 0.85] if not smoke_mode else [1.0]

        def _eval_ptr(s_i, w_r):
            lg = w_r["cur_logits"].clone()
            qp = w_r["call_pos"]
            if qp.numel() > 0:
                st_p = ptr_mod.prepare(w_r["ids_1d"], w_r["h_static"], eos_id=eos_id)
                sc = ptr_scales[s_i]
                for a in range(0, int(qp.numel()), 512):
                    q_sl = qp[a:a + 512]
                    lg[q_sl] = ptr_mod(w_r["ids_1d"], w_r["h_static"], q_sl, lg.index_select(0, q_sl), st_p, scale=sc)
            return lg

        p_bpbs, p_docs = _score_window_logits_fn(_eval_ptr, len(ptr_scales))
        best_p_i = int(np.argmin(p_bpbs))
        p_gain = cur_bpb - p_bpbs[best_p_i]
        p_wins = float(np.mean(p_docs[best_p_i] <= cur_per_doc))
        if force_enable_all or (p_gain >= 0.00005 and p_wins >= 0.50):
            post_cfg["use_pointer"] = True
            post_cfg["ptr_scale"] = float(ptr_scales[best_p_i])
            for w_rec in cached_windows:
                w_rec["cur_logits"] = _eval_ptr(best_p_i, w_rec)
            cur_bpb = p_bpbs[best_p_i]
            cur_per_doc = p_docs[best_p_i]
        cascade.append({
            "stage": "+pointer_v2",
            "enabled": bool(post_cfg["use_pointer"]),
            "scale": post_cfg["ptr_scale"],
            "cand_bpbs": [round(x, 6) for x in p_bpbs],
            "bpb": round(cur_bpb, 6),
        })
    for w_rec in cached_windows:
        w_rec["h_static"] = None

    # -------------------------------------------------------------------------
    # Step 4: Calibrate `+ RenderCopyV2` (`rc_scale in (1.0, 0.80)`)
    # -------------------------------------------------------------------------
    if rc_mod is not None:
        rc_scales = [1.0, 0.80] if not smoke_mode else [1.0]

        def _eval_rc(s_i, w_r):
            lg = w_r["cur_logits"].clone()
            rendercopy.apply_bonus(w_r["ids_list"], ctok, lg, rc_mod, eos_id=eos_id, scale=rc_scales[s_i])
            return lg

        r_bpbs, r_docs = _score_window_logits_fn(_eval_rc, len(rc_scales))
        best_r_i = int(np.argmin(r_bpbs))
        r_gain = cur_bpb - r_bpbs[best_r_i]
        r_wins = float(np.mean(r_docs[best_r_i] <= cur_per_doc))
        if force_enable_all or (r_gain >= 0.00003 and r_wins >= 0.50):
            post_cfg["use_rendercopy"] = True
            post_cfg["rc_scale"] = float(rc_scales[best_r_i])
            for w_rec in cached_windows:
                w_rec["cur_logits"] = _eval_rc(best_r_i, w_rec)
            cur_bpb = r_bpbs[best_r_i]
            cur_per_doc = r_docs[best_r_i]
        cascade.append({
            "stage": "+rendercopy_v2",
            "enabled": bool(post_cfg["use_rendercopy"]),
            "scale": post_cfg["rc_scale"],
            "cand_bpbs": [round(x, 6) for x in r_bpbs],
            "bpb": round(cur_bpb, 6),
        })

    # -------------------------------------------------------------------------
    # Step 5: Calibrate `+ CorpusPPM` (`ppm_scale in (1.0, 0.75)`)
    # -------------------------------------------------------------------------
    if ppm_table is not None and ppm_gate is not None and ppm_table.n_keys > 0:
        ppm_scales = [1.0, 0.75] if not smoke_mode else [1.0]

        def _eval_ppm(s_i, w_r):
            lg = w_r["cur_logits"].clone()
            corpus_ppm.apply_ppm_bonus(w_r["ids_1d"], w_r["call_pos"], lg, ppm_table, ppm_gate, eos_id=eos_id, scale=ppm_scales[s_i])
            return lg

        m_bpbs, m_docs = _score_window_logits_fn(_eval_ppm, len(ppm_scales))
        best_m_i = int(np.argmin(m_bpbs))
        m_gain = cur_bpb - m_bpbs[best_m_i]
        m_wins = float(np.mean(m_docs[best_m_i] <= cur_per_doc))
        if force_enable_all or (m_gain >= 0.00003 and m_wins >= 0.50):
            post_cfg["use_ppm"] = True
            post_cfg["ppm_scale"] = float(ppm_scales[best_m_i])
            cur_bpb = m_bpbs[best_m_i]
            cur_per_doc = m_docs[best_m_i]
        cascade.append({
            "stage": "+corpus_ppm",
            "enabled": bool(post_cfg["use_ppm"]),
            "scale": post_cfg["ppm_scale"],
            "cand_bpbs": [round(x, 6) for x in m_bpbs],
            "bpb": round(cur_bpb, 6),
        })

    del cached_windows
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # Step 6: Strict Full-Stack Causality & Statelessness Verification
    # -------------------------------------------------------------------------
    cau_final = verify_full_stack_causality(
        model, ctok, device, seq_len, chosen_dyn, head_fisher,
        post_cfg=post_cfg, ptr_mod=ptr_mod, rc_mod=rc_mod,
        ppm_table=ppm_table, ppm_gate=ppm_gate,
    )
    smoke_all_cau = 0.0
    if smoke_mode:
        # In smoke mode, ALWAYS verify causality with ALL 4 post-backbone pillars forced active!
        all_on_post = {
            "use_pointer": ptr_mod is not None,
            "ptr_scale": 1.0,
            "use_rendercopy": rc_mod is not None,
            "rc_scale": 1.0,
            "use_ppm": (ppm_table is not None) and (ppm_gate is not None),
            "ppm_scale": 1.0,
        }
        smoke_all_cau = verify_full_stack_causality(
            model, ctok, device, seq_len, dyn_candidates[-1], head_fisher,
            post_cfg=all_on_post, ptr_mod=ptr_mod, rc_mod=rc_mod,
            ppm_table=ppm_table, ppm_gate=ppm_gate,
        )

    if not (math.isfinite(cau_final) and cau_final <= 1e-4):
        chosen_dyn = static_dyn
        post_cfg = {k: (False if k.startswith("use_") else 1.0) for k in post_cfg}
        status = f"fallback_causality:{cau_final:.3e}"
    else:
        status = "ok"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "dyn_cand_scores": {str(c.get("name", i)): round(dyn_bpb[i], 6) for i, c in enumerate(dyn_candidates)},
        "ablation_cascade": cascade,
        "final_holdout_bpb": round(cur_bpb, 6),
        "total_gain_vs_static": round(dyn_bpb[0] - cur_bpb, 6),
        "causal_max_diff": float(max(cau_final, smoke_all_cau)),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen_dyn, post_cfg, info
