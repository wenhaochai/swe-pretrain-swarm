"""Unseen-repo Pure-Static Ensemble Weighting, Temperature & Hybrid Linear/PoE Calibration.

Strictly repo-disjoint splits:
  - Fitting:  `fit_texts` (unseen repos, excluded from backbone training)
  - Gating:   `val_texts` (separate unseen repos, excluded from BOTH backbone and calibration)
"""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M


@torch.no_grad()
def calibrate_ensemble_weights(
    models: list,
    ctok,
    fit_texts: list,
    val_texts: list,
    head_fishers: list,
    dyn_cfgs: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    smoke_mode: bool = False,
):
    """Fit probability-space simplex weights & temperatures on unseen-repo `fit_texts`,
    verify exact AgenticBPB on untouched unseen-repo `val_texts`, and pick strict winner."""
    K = len(models)
    if K <= 1:
        return [1.0], [1.0], {"k": K, "weights": [1.0], "temps": [1.0]}

    t0 = time.perf_counter()
    assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask = span_fns
    eos_id = int(models[0].c["eos_id"])
    V = int(models[0].c["vocab"])
    role_tbl = M.build_vocab_role_tables(ctok, V, models[0].c.get("bos_id", M.BOS_ID), eos_id)
    eot_id = int(models[0].c.get("eot_id", role_tbl.get("eot_id", -1)))
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None
    ropes = [
        M.rope_tables(seq_len, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]

    # Collect per-model target log-probs & inverse-temperature NLL grid on fit_texts (up to 40 unseen docs)
    tau_grid = [0.70, 0.74, 0.78, 0.82, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 1.00, 1.02, 1.05, 1.08, 1.12, 1.16]
    n_tau = len(tau_grid)
    tau_unit_idx = tau_grid.index(1.00)
    tau_nll = torch.zeros((K, n_tau), dtype=torch.float64, device=device)
    tau_tok = torch.zeros((1,), dtype=torch.float64, device=device)

    fit_sub = fit_texts[: (4 if smoke_mode else min(40, len(fit_texts)))]
    local_lps_grid = []  # each item: [N_s, K, n_tau] float16 on CPU
    for d_idx in range(rank, len(fit_sub), world):
        text = fit_sub[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            text = text[: seq_len * 16]
        ids_list = ctok.encode(text)
        if len(ids_list) < 32:
            continue
        offs_list = ctok.token_offsets(text)
        a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        if span_bytes(text, a_spans) <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            w_ids = ids_list[lo:hi]
            w_mask = a_mask[lo:hi]
            if len(w_ids) > sf and bool(w_mask[sf:].any()):
                ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
                sel = torch.from_numpy(w_mask[sf:]).to(device=device, dtype=torch.bool)
                pos_s = torch.nonzero(sel).flatten() + (sf - 1)
                tgt_s = ids_1d[pos_s + 1]
                tau_tok[0] += float(tgt_s.numel())
                row_lps_m = []
                for m_i in range(K):
                    out_m, _ = M.single_model_row_logits_and_h(
                        models[m_i], ropes[m_i], ids_1d, w_ids,
                        eos_id, eot_id, role_tbl, head_fishers[m_i], bij_lut, dyn_cfgs[m_i],
                        need_h=False,
                    )
                    sub_m = out_m[pos_s]
                    t_cols = []
                    for ti, tau_v in enumerate(tau_grid):
                        z_t = sub_m if ti == tau_unit_idx else (sub_m * tau_v)
                        nll_v = F.cross_entropy(z_t, tgt_s, reduction="none")
                        tau_nll[m_i, ti] += float(nll_v.sum().item())
                        t_cols.append((-nll_v).to(torch.float16).cpu())
                    row_lps_m.append(torch.stack(t_cols, dim=1))  # [N_s, n_tau]
                    del out_m, sub_m
                local_lps_grid.append(torch.stack(row_lps_m, dim=1))  # [N_s, K, n_tau]
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if use_ddp and world > 1:
        dist.all_reduce(tau_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(tau_tok, op=dist.ReduceOp.SUM)
    fit_temps = [1.0] * K
    fit_ti = [tau_unit_idx] * K
    if float(tau_tok[0].item()) > 0.0:
        n_tk_f = float(tau_tok[0].item())
        for m_i in range(K):
            base_nll = float(tau_nll[m_i, tau_unit_idx].item()) / n_tk_f
            best_ti = int(torch.argmin(tau_nll[m_i]).item())
            best_nll = float(tau_nll[m_i, best_ti].item()) / n_tk_f
            if base_nll - best_nll >= 5e-4:
                fit_temps[m_i] = float(tau_grid[best_ti])
                fit_ti[m_i] = best_ti
    has_nonunit_temp = any(abs(t - 1.0) > 1e-6 for t in fit_temps)

    if local_lps_grid:
        g_cat = torch.cat(local_lps_grid, dim=0)  # [N_tot, K, n_tau]
        loc_mat = g_cat[:, :, tau_unit_idx].float()
        loc_tmat = torch.stack([g_cat[:, m_i, fit_ti[m_i]].float() for m_i in range(K)], dim=1)
        del g_cat
    else:
        loc_mat = torch.empty((0, K), dtype=torch.float32)
        loc_tmat = torch.empty((0, K), dtype=torch.float32)

    gathered = [None] * world if (use_ddp and world > 1) else [(loc_mat, loc_tmat)]
    if use_ddp and world > 1:
        dist.all_gather_object(gathered, (loc_mat, loc_tmat))

    def _fit_simplex_weights(mats_list):
        if not mats_list:
            return [1.0 / K] * K
        L_all = torch.cat(mats_list, dim=0).to(device=device, dtype=torch.float64)
        logits_w = torch.zeros(K, dtype=torch.float64, device=device, requires_grad=True)
        opt_w = torch.optim.LBFGS([logits_w], lr=0.5, max_iter=60)
        with torch.enable_grad():
            def _closure():
                opt_w.zero_grad()
                lw = F.log_softmax(logits_w, dim=0)
                mix_lp = torch.logsumexp(L_all + lw[None, :], dim=1)
                loss = -mix_lp.mean() + 1e-4 * (logits_w.square().sum())
                loss.backward()
                return loss
            opt_w.step(_closure)
        w_opt = F.softmax(logits_w.detach(), dim=0).cpu().tolist()
        w_cl = [max(0.02, float(x)) for x in w_opt]
        s_w = sum(w_cl)
        return [x / s_w for x in w_cl]

    fit_w = [1.0 / K] * K
    fit_w_temp = [1.0 / K] * K
    if rank == 0:
        mats_raw = [pair[0] for pair in gathered if pair is not None and pair[0].numel() > 0]
        mats_tmp = [pair[1] for pair in gathered if pair is not None and pair[1].numel() > 0]
        fit_w = _fit_simplex_weights(mats_raw)
        fit_w_temp = _fit_simplex_weights(mats_tmp) if has_nonunit_temp else list(fit_w)
    if use_ddp and world > 1:
        box = [(fit_w, fit_w_temp)]
        dist.broadcast_object_list(box, src=0)
        fit_w, fit_w_temp = box[0]

    # Exact sliding-window AgenticBPB verification on untouched unseen-repo `val_texts`
    unif_w = [1.0 / K] * K
    beta_grid = (0.25, 0.50, 0.75, 1.00)
    hyb_specs = []
    for b in beta_grid:
        bi = int(round(b * 100))
        hyb_specs.append((f"ens_unif_b{bi}", unif_w, [1.0] * K, b, "unif"))
        hyb_specs.append((f"ens_fit_b{bi}", fit_w, [1.0] * K, b, "fit"))
        if has_nonunit_temp:
            hyb_specs.append((f"ens_unif_temp_b{bi}", unif_w, fit_temps, b, "unif_t"))
            hyb_specs.append((f"ens_fit_temp_b{bi}", fit_w_temp, fit_temps, b, "fit_t"))

    arm_names = [f"m{i}" for i in range(K)] + ["ens_unif", "ens_fit", "ens_unif_temp", "ens_fit_temp"] + [s[0] for s in hyb_specs]
    n_arm = len(arm_names)
    n_docs = len(val_texts)
    doc_bits = torch.zeros((n_arm, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    ln2 = math.log(2.0)
    log_unif = torch.full((K,), -math.log(K), dtype=torch.float32, device=device)
    log_fit = torch.tensor([math.log(max(1e-8, w)) for w in fit_w], dtype=torch.float32, device=device)
    log_fit_t = torch.tensor([math.log(max(1e-8, w)) for w in fit_w_temp], dtype=torch.float32, device=device)
    hyb_store_dtype = torch.float16 if device.type == "cuda" else torch.float32

    for d_idx in range(rank, n_docs, world):
        text = val_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            text = text[: seq_len * 16]
        ids_list = ctok.encode(text)
        if len(ids_list) < 32:
            continue
        offs_list = ctok.token_offsets(text)
        a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
        doc_bytes[d_idx] = float(a_bytes)

        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            w_ids = ids_list[lo:hi]
            w_mask = a_mask[lo:hi]
            if len(w_ids) > sf and bool(w_mask[sf:].any()):
                ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
                sel = torch.from_numpy(w_mask[sf:]).to(device=device, dtype=torch.bool)
                pos_s = torch.nonzero(sel).flatten() + (sf - 1)
                tgt_s = ids_1d[pos_s + 1]
                lps = []
                lps_temp = []
                full_lps = []
                full_lps_t = []
                for m_i in range(K):
                    out_m, _ = M.single_model_row_logits_and_h(
                        models[m_i], ropes[m_i], ids_1d, w_ids,
                        eos_id, eot_id, role_tbl, head_fishers[m_i], bij_lut, dyn_cfgs[m_i],
                        need_h=False,
                    )
                    sub_m = out_m[pos_s]
                    lp_full = F.log_softmax(sub_m, dim=-1)
                    lp_t = lp_full.gather(1, tgt_s[:, None]).squeeze(1)
                    doc_bits[m_i, d_idx] += float((-lp_t).sum().item()) / ln2
                    lps.append(lp_t)
                    full_lps.append(lp_full.to(hyb_store_dtype))
                    if has_nonunit_temp and abs(fit_temps[m_i] - 1.0) > 1e-6:
                        lp_full_t = F.log_softmax(sub_m * fit_temps[m_i], dim=-1)
                        lp_tt = lp_full_t.gather(1, tgt_s[:, None]).squeeze(1)
                        lps_temp.append(lp_tt)
                        full_lps_t.append(lp_full_t.to(hyb_store_dtype))
                        del lp_full_t
                    else:
                        lps_temp.append(lp_t)
                        if has_nonunit_temp:
                            full_lps_t.append(full_lps[-1])
                    del out_m, sub_m, lp_full
                L_stk = torch.stack(lps, dim=1)
                L_tstk = torch.stack(lps_temp, dim=1)
                doc_bits[K, d_idx] += float((-torch.logsumexp(L_stk + log_unif[None, :], dim=1)).sum().item()) / ln2
                doc_bits[K + 1, d_idx] += float((-torch.logsumexp(L_stk + log_fit[None, :], dim=1)).sum().item()) / ln2
                doc_bits[K + 2, d_idx] += float((-torch.logsumexp(L_tstk + log_unif[None, :], dim=1)).sum().item()) / ln2
                doc_bits[K + 3, d_idx] += float((-torch.logsumexp(L_tstk + log_fit_t[None, :], dim=1)).sum().item()) / ln2

                n_s = int(tgt_s.numel())
                log_u_val = float(log_unif[0].item())
                u_val = 1.0 / K
                for c0 in range(0, n_s, 1024):
                    c1 = min(n_s, c0 + 1024)
                    tgt_c = tgt_s[c0:c1]
                    acc_lin_u, acc_poe_u = None, None
                    acc_lin_f, acc_poe_f = None, None
                    for m_i in range(K):
                        lp_c = full_lps[m_i][c0:c1].float()
                        acc_poe_u = (lp_c * u_val) if acc_poe_u is None else (acc_poe_u + lp_c * u_val)
                        lp_wu = lp_c + log_u_val
                        acc_lin_u = lp_wu if acc_lin_u is None else torch.logaddexp(acc_lin_u, lp_wu)
                        acc_poe_f = (lp_c * fit_w[m_i]) if acc_poe_f is None else (acc_poe_f + lp_c * fit_w[m_i])
                        lp_wf = lp_c + float(log_fit[m_i].item())
                        acc_lin_f = lp_wf if acc_lin_f is None else torch.logaddexp(acc_lin_f, lp_wf)
                    acc_lin_ut, acc_poe_ut = None, None
                    acc_lin_ft, acc_poe_ft = None, None
                    if has_nonunit_temp:
                        for m_i in range(K):
                            lp_c = full_lps_t[m_i][c0:c1].float()
                            acc_poe_ut = (lp_c * u_val) if acc_poe_ut is None else (acc_poe_ut + lp_c * u_val)
                            lp_wu = lp_c + log_u_val
                            acc_lin_ut = lp_wu if acc_lin_ut is None else torch.logaddexp(acc_lin_ut, lp_wu)
                            acc_poe_ft = (lp_c * fit_w_temp[m_i]) if acc_poe_ft is None else (acc_poe_ft + lp_c * fit_w_temp[m_i])
                            lp_wf = lp_c + float(log_fit_t[m_i].item())
                            acc_lin_ft = lp_wf if acc_lin_ft is None else torch.logaddexp(acc_lin_ft, lp_wf)
                    mode_map = {
                        "unif": (acc_lin_u, acc_poe_u),
                        "fit": (acc_lin_f, acc_poe_f),
                        "unif_t": (acc_lin_ut, acc_poe_ut),
                        "fit_t": (acc_lin_ft, acc_poe_ft),
                    }
                    for h_i, (_, _, _, b_val, mode_k) in enumerate(hyb_specs):
                        al, ap = mode_map[mode_k]
                        hyb = ap if b_val >= 1.0 else (al * (1.0 - b_val) + ap * b_val)
                        doc_bits[K + 4 + h_i, d_idx] += float(F.cross_entropy(hyb, tgt_c, reduction="sum").item()) / ln2
                    del acc_lin_u, acc_poe_u, acc_lin_f, acc_poe_f, acc_lin_ut, acc_poe_ut, acc_lin_ft, acc_poe_ft
                del full_lps, full_lps_t
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if use_ddp and world > 1:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid = doc_bytes > 0
    tot_b = float(doc_bytes[valid].sum().item())
    scores = {nm: float(doc_bits[i, valid].sum().item()) / max(1.0, tot_b) for i, nm in enumerate(arm_names)}
    if scores["ens_fit"] <= scores["ens_unif"]:
        chosen_w = fit_w
        chosen_t = [1.0] * K
        chosen_name = "ens_fit"
    else:
        chosen_w = [1.0 / K] * K
        chosen_t = [1.0] * K
        chosen_name = "ens_unif"
    chosen_beta = 0.0
    if has_nonunit_temp:
        best_temp_name = "ens_fit_temp" if scores["ens_fit_temp"] <= scores["ens_unif_temp"] else "ens_unif_temp"
        best_temp_w = fit_w_temp if best_temp_name == "ens_fit_temp" else ([1.0 / K] * K)
        if scores[chosen_name] - scores[best_temp_name] >= 5e-5:
            chosen_w = best_temp_w
            chosen_t = fit_temps
            chosen_name = best_temp_name

    best_hyb_spec = None
    best_hyb_score = float("inf")
    for spec in hyb_specs:
        sc = scores[spec[0]]
        if sc < best_hyb_score:
            best_hyb_score = sc
            best_hyb_spec = spec
    if best_hyb_spec is not None and (scores[chosen_name] - best_hyb_score) >= 5e-5:
        chosen_name = best_hyb_spec[0]
        chosen_w = list(best_hyb_spec[1])
        chosen_t = list(best_hyb_spec[2])
        chosen_beta = float(best_hyb_spec[3])

    best_single = min(scores[f"m{i}"] for i in range(K))
    info = {
        "k": K,
        "chosen": chosen_name,
        "weights": [round(x, 4) for x in chosen_w],
        "temps": [round(x, 4) for x in chosen_t],
        "beta_geo": round(chosen_beta, 4),
        "fit_weights": [round(x, 4) for x in fit_w],
        "fit_weights_temp": [round(x, 4) for x in fit_w_temp],
        "fit_temps": [round(x, 4) for x in fit_temps],
        "scores_bpb": {k: round(v, 6) for k, v in scores.items()},
        "gain_vs_best_single_bpb": round(best_single - scores[chosen_name], 6),
        "calib_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[ensemble calibration] {info}", flush=True)
    return chosen_w, chosen_t, info
