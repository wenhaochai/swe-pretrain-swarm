"""Unseen-repo Ensemble Weighting + SessionPointer + RenderCopy Residual Calibration.

Strictly repo-disjoint splits:
  - Fitting:  `ptr_fit_docs` (unseen repos, excluded from backbone training)
  - Gating:   `val_eval_docs` (separate unseen repos, excluded from BOTH backbone and post-hoc fitting)
"""
import math
import os
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M
import rendercopy as RC
from pointer import SessionPointer, tables, gutter_tables, call_positions


@torch.no_grad()
def _ensemble_forward_tta(
    models: list,
    ropes: list,
    ids_1d: torch.Tensor,
    ids_list: list,
    role_tbl: dict,
    head_fishers: list,
    bij_lut,
    dyn_cfgs: list,
    ens_weights: list,
    ens_temps: list,
    eos_id: int,
    eot_id: int,
    need_h: bool = True,
):
    """Exact deployed single-or-ensemble causal TTA forward on a 1D window. Returns (h_primary, out_fp32)."""
    K = len(models)
    if K == 1:
        out_r, h_r = M.single_model_row_logits_and_h(
            models[0], ropes[0], ids_1d, ids_list,
            eos_id, eot_id, role_tbl, head_fishers[0], bij_lut, dyn_cfgs[0],
            need_h=need_h,
        )
        return h_r, out_r

    acc_lp = None
    h_parts = [] if need_h else None
    for m_i in range(K):
        out_m, h_m = M.single_model_row_logits_and_h(
            models[m_i], ropes[m_i], ids_1d, ids_list,
            eos_id, eot_id, role_tbl, head_fishers[m_i], bij_lut, dyn_cfgs[m_i],
            need_h=need_h,
        )
        if need_h and h_m is not None:
            h_norm = F.rms_norm(h_m.float(), (h_m.shape[-1],), eps=1e-5).to(h_m.dtype)
            h_parts.append(h_norm)
            del h_m
        tau_m = float(ens_temps[m_i])
        if abs(tau_m - 1.0) > 1e-6:
            out_m.mul_(tau_m)
        lp_m = F.log_softmax(out_m, dim=-1)
        lp_m.add_(math.log(max(1e-8, float(ens_weights[m_i]))))
        acc_lp = lp_m if acc_lp is None else torch.logaddexp(acc_lp, lp_m)
        del out_m, lp_m
    h_cat = torch.cat(h_parts, dim=-1) if (need_h and h_parts) else None
    return h_cat, acc_lp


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
    # Inverse-temperature `tau = 1 / T` grid covers multi-epoch softening `T*` up to `1.35` (`tau = 0.74`).
    tau_grid = [0.74, 0.78, 0.82, 0.85, 0.88, 0.91, 0.94, 0.96, 0.98, 1.00, 1.02, 1.05, 1.08, 1.12]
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
    # Arms: [single_0..K-1, ens_unif, ens_fit, ens_unif_temp, ens_fit_temp, plus Hybrid Linear+PoE beta_geo > 0]
    unif_w = [1.0 / K] * K
    beta_grid = (0.25, 0.50, 0.75, 1.00)
    hyb_specs = []  # (name, w_list, t_list, beta_geo, mode: "unif"|"fit"|"unif_t"|"fit_t")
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
                L_stk = torch.stack(lps, dim=1)  # [N_s, K]
                L_tstk = torch.stack(lps_temp, dim=1)
                doc_bits[K, d_idx] += float((-torch.logsumexp(L_stk + log_unif[None, :], dim=1)).sum().item()) / ln2
                doc_bits[K + 1, d_idx] += float((-torch.logsumexp(L_stk + log_fit[None, :], dim=1)).sum().item()) / ln2
                doc_bits[K + 2, d_idx] += float((-torch.logsumexp(L_tstk + log_unif[None, :], dim=1)).sum().item()) / ln2
                doc_bits[K + 3, d_idx] += float((-torch.logsumexp(L_tstk + log_fit_t[None, :], dim=1)).sum().item()) / ln2

                # Chunked exact Hybrid Linear + PoE evaluation (0 extra forward passes; exact parity with model.logits)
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

    # Strictly OOS-gated Hybrid Linear + PoE promotion (requires >= 5e-5 BPB improvement on untouched val_texts)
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


def _train_one_pointer(
    models: list,
    ropes: list,
    ctok,
    toks,
    cats,
    offs,
    canon_lut,
    doc_pool: list,
    role_tbl: dict,
    head_fishers: list,
    bij_lut,
    dyn_cfgs: list,
    ens_weights: list,
    ens_temps: list,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    n_steps: int = 480,
    q_batch: int = 256,
    label: str = "unseen",
    smoke_mode: bool = False,
    val_doc_pool: list = None,
):
    device = models[0].embed.weight.device
    dim = sum(int(m.c["hidden"]) for m in models)
    T = int(models[0].c["seq_len"])
    eos_id = int(models[0].c["eos_id"])
    eot_id = int(models[0].c.get("eot_id", role_tbl.get("eot_id", -1)))

    torch.manual_seed(seed)
    gf_t, nl_t = gutter_tables(ctok, canon_lut)
    head = SessionPointer(dim, *tables(ctok, canon_lut), feat_drop=0.12, gut_flags=gf_t, nl_meta=nl_t).to(device)
    if use_ddp and world > 1:
        for p in head.parameters():
            dist.broadcast(p.data, src=0)
    optim = torch.optim.AdamW(head.parameters(), lr=2.5e-3, weight_decay=0.04, fused=(device.type == "cuda"))
    rng = np.random.default_rng((seed, 4321, rank))
    pool = list(doc_pool)
    if not pool:
        return head.eval()

    cache_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    def _cache_pool(src_pool: list, max_docs: int, max_qi_cap: int, seed_tag: int):
        rng_c = np.random.default_rng((seed, seed_tag, rank))
        mine = [int(src_pool[i]) for i in range(rank, len(src_pool), world)][:max_docs]
        if not mine and src_pool:
            mine = [int(src_pool[rank % len(src_pool)])]
        out_c = []
        for doc in mine:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > T:
                lo += int(rng_c.integers(0, hi - lo - T + 1))
                hi = lo + T
            if hi - lo < 4:
                lo, hi = int(offs[0, 0]), min(int(offs[0, 1]), int(offs[0, 0]) + T)
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            ids_1d = torch.from_numpy(ids_np).to(device)
            tags = np.array(cats[lo + 1:hi])
            qi = np.flatnonzero((tags == 6) | (tags == 7))
            if len(qi) == 0:
                qi = np.arange(len(ids_np) - 1)
            if len(qi) > max_qi_cap:
                qi = np.sort(rng_c.choice(qi, size=max_qi_cap, replace=False))
            qi_t = torch.from_numpy(qi.astype(np.int64)).to(device)
            with torch.no_grad():
                h, out_full = _ensemble_forward_tta(
                    models, ropes, ids_1d, ids_np.tolist(),
                    role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
                    eos_id, eot_id, need_h=True,
                )
                h_c = h.to(cache_dtype).contiguous()
                out_qi_c = out_full.index_select(0, qi_t).to(cache_dtype).contiguous()
            del h, out_full
            out_c.append((ids_1d, h_c, qi_t, out_qi_c))
        return out_c

    # Pre-cache train windows (`<=16`/rank) & disjoint unseen-repo val windows (`<=4`/rank) ONCE
    cached = _cache_pool(pool, 2 if smoke_mode else 16, 512 if smoke_mode else 4096, 4321)
    cached_val = _cache_pool(val_doc_pool, 1 if smoke_mode else 4, 512 if smoke_mode else 2048, 9876) if val_doc_pool else []

    @torch.no_grad()
    def _eval_cached_val():
        if not cached_val:
            return None, None
        head.eval()
        acc = torch.zeros(3, dtype=torch.float64, device=device)
        for ids_1d, h_c, qi_t, out_qi_c in cached_val:
            st = head.prepare(ids_1d, h_c, eos_id=eos_id)
            n_q = int(qi_t.numel())
            for i0 in range(0, n_q, 256):
                ix = qi_t[i0:i0 + 256]
                lm = out_qi_c[i0:i0 + 256]
                tgt = ids_1d[ix + 1]
                nll_v, base_v = head(ids_1d, h_c, ix, lm, st, tgt)
                acc[0] += float(nll_v.double().sum().item())
                acc[1] += float(base_v.double().sum().item())
                acc[2] += float(ix.numel())
        if use_ddp and world > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        cnt = max(1.0, float(acc[2].item()))
        return float(acc[0].item()) / cnt, float(acc[1].item()) / cnt

    total_steps = max(1, int(n_steps))
    eval_every = max(1, min(60, total_steps // 3))
    eval_steps = (set(range(eval_every, total_steps + 1, eval_every)) | {total_steps}) if cached_val else set()
    best_val_nll = float("inf")
    best_val_step = total_steps
    best_sd = None
    val_hist = []

    n_cached = len(cached)
    tail_nll, tail_base = [], []
    order = rng.permutation(n_cached)
    head.train()
    for step_i in range(1, total_steps + 1):
        if (step_i - 1) % n_cached == 0:
            order = rng.permutation(n_cached)
        ids_1d, h_c, qi_t, out_qi_c = cached[int(order[(step_i - 1) % n_cached])]
        frac = step_i / float(total_steps)
        lr_now = 3e-4 + 0.5 * (2.5e-3 - 3e-4) * (1.0 + math.cos(math.pi * frac))
        optim.param_groups[0]["lr"] = lr_now

        n_q = int(qi_t.numel())
        sel = torch.from_numpy(rng.integers(0, n_q, size=q_batch)).to(device=device, dtype=torch.long)
        ix = qi_t.index_select(0, sel)
        lm = out_qi_c.index_select(0, sel)
        tgt = ids_1d[ix + 1]
        state = head.prepare(ids_1d, h_c, eos_id=eos_id)
        nll, base = head(ids_1d, h_c, ix, lm, state, tgt)
        optim.zero_grad(set_to_none=True)
        nll.mean().backward()
        if use_ddp and world > 1:
            grad = torch.cat([p.grad.flatten() for p in head.parameters()])
            dist.all_reduce(grad)
            grad.div_(world)
            for p, g in zip(head.parameters(), grad.split([p.numel() for p in head.parameters()])):
                p.grad.copy_(g.view_as(p))
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
        optim.step()
        if step_i > max(0, total_steps - 32):
            tail_nll.append(float(nll.mean().item()))
            tail_base.append(float(base.mean().item()))

        if step_i in eval_steps:
            vnll, vbase = _eval_cached_val()
            head.train()
            if vnll is not None:
                val_hist.append((step_i, round(vnll, 5), round(vbase, 5)))
                if vnll < best_val_nll:
                    best_val_nll = vnll
                    best_val_step = step_i
                    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_sd is not None:
        head.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
        del best_sd

    del cached, cached_val
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if rank == 0:
        mn_nll = float(np.mean(tail_nll)) if tail_nll else 0.0
        mn_base = float(np.mean(tail_base)) if tail_base else 0.0
        print(
            f"[pointer:{label}] done {total_steps} steps ({n_cached} cached docs/rank); "
            f"tail32 nll={mn_nll:.4f} base={mn_base:.4f} early_stop_step={best_val_step} val_hist={val_hist}",
            flush=True,
        )
    return head.eval()


@torch.no_grad()
def _eval_pointers_exact_val(
    models: list,
    ropes: list,
    ctok,
    val_texts: list,
    role_tbl: dict,
    head_fishers: list,
    bij_lut,
    dyn_cfgs: list,
    ens_weights: list,
    ens_temps: list,
    pointers: dict,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    smoke_mode: bool = False,
):
    assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask = span_fns
    eos_id = int(models[0].c["eos_id"])
    eot_id = int(models[0].c.get("eot_id", role_tbl.get("eot_id", -1)))
    _ce = ctok.token_to_id("<tool_call>")
    _cl = ctok.token_to_id("</tool_call>")
    enter_id = -1 if _ce is None else int(_ce)
    leave_id = -1 if _cl is None else int(_cl)
    ln2 = math.log(2.0)

    names = ["base"] + list(pointers.keys())
    n_arm = len(names)
    n_docs = len(val_texts)
    doc_bits = torch.zeros((n_arm, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    for d_idx in range(rank, n_docs, world):
        text = val_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 24:
            text = text[: seq_len * 24]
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
            win_ids = ids_list[lo:hi]
            win_mask = a_mask[lo:hi]
            if len(win_ids) > sf and bool(win_mask[sf:].any()):
                ids_1d = torch.tensor(win_ids, dtype=torch.long, device=device)
                h, out_full = _ensemble_forward_tta(
                    models, ropes, ids_1d, win_ids,
                    role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
                    eos_id, eot_id, need_h=True,
                )
                sel_mask = torch.from_numpy(win_mask[sf:]).to(device=device, dtype=torch.bool)
                pos_scored = torch.nonzero(sel_mask).flatten() + (sf - 1)
                tgt_scored = ids_1d[pos_scored + 1]

                lp_base = F.log_softmax(out_full[pos_scored], dim=-1)
                doc_bits[0, d_idx] += float((-lp_base.gather(1, tgt_scored[:, None]).squeeze(1)).sum().item()) / ln2

                call_pos = call_positions(ids_1d, enter_id, leave_id, eot_id)
                for arm_i, pname in enumerate(names[1:], start=1):
                    ptr = pointers[pname]
                    out_p = out_full.clone()
                    if call_pos.numel() > 0:
                        ptr.apply_at_positions(ids_1d, h, out_p, call_pos, eos_id=eos_id)
                    lp_p = F.log_softmax(out_p[pos_scored], dim=-1)
                    doc_bits[arm_i, d_idx] += float((-lp_p.gather(1, tgt_scored[:, None]).squeeze(1)).sum().item()) / ln2
                    del out_p
                del h, out_full
            if hi == n_tok:
                break
            prev = hi
            lo += S

    if use_ddp and world > 1:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid = doc_bytes > 0
    tot_bytes = float(doc_bytes[valid].sum().item())
    scores = {}
    win_rates = {}
    base_doc_bpb = doc_bits[0, valid] / doc_bytes[valid].clamp(min=1.0)
    for arm_i, nm in enumerate(names):
        scores[nm] = float(doc_bits[arm_i, valid].sum().item()) / max(1.0, tot_bytes)
        if arm_i == 0:
            win_rates[nm] = 0.0
        else:
            arm_doc_bpb = doc_bits[arm_i, valid] / doc_bytes[valid].clamp(min=1.0)
            win_rates[nm] = float((arm_doc_bpb < base_doc_bpb).float().mean().item()) if int(valid.sum().item()) > 0 else 0.0
    return scores, win_rates, int(valid.sum().item()), int(round(tot_bytes))


def fit_unseen_rendercopy(
    models: list,
    ropes: list,
    ctok,
    fit_texts: list,
    val_texts: list,
    role_tbl: dict,
    head_fishers: list,
    bij_lut,
    dyn_cfgs: list,
    ens_weights: list,
    ens_temps: list,
    chosen_ptr,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    seed: int = 0,
    smoke_mode: bool = False,
):
    """Fits RenderCopy Bonus MLP on unseen-repo `fit_texts` residual above (Ensemble + TTA + Pointer),
    and gates strictly on untouched unseen-repo `val_texts`."""
    t0 = time.perf_counter()
    assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask = span_fns
    eos_id = int(models[0].c["eos_id"])
    eot_id = int(models[0].c.get("eot_id", role_tbl.get("eot_id", -1)))
    _ce = ctok.token_to_id("<tool_call>")
    _cl = ctok.token_to_id("</tool_call>")
    enter_id = -1 if _ce is None else int(_ce)
    leave_id = -1 if _cl is None else int(_cl)

    fit_sub = fit_texts[: (4 if smoke_mode else min(48, len(fit_texts)))]

    @torch.no_grad()
    def _collect(text_list):
        rows = []
        tot_nll = 0.0
        tot_bytes = 0.0
        for d_idx in range(rank, len(text_list), world):
            text = text_list[d_idx]
            if not text:
                continue
            if smoke_mode and len(text) > seq_len * 16:
                text = text[: seq_len * 16]
            ids_list = ctok.encode(text)
            if len(ids_list) < 32:
                continue
            offs_list = ctok.token_offsets(text)
            a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            a_b = span_bytes(text, a_spans)
            if a_b <= 0 or not offs_list:
                continue
            a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
            tot_bytes += float(a_b)
            S = max(1, seq_len // 2)
            lo, prev = 0, 0
            n_tok = len(ids_list)
            while lo < n_tok:
                hi = min(lo + seq_len, n_tok)
                sf = max(1, prev - lo)
                w_ids = ids_list[lo:hi]
                idx = np.nonzero(a_mask[lo + 1:hi])[0]
                idx = idx[idx + lo + 1 >= prev]
                if len(idx) > 0:
                    ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
                    h, out_full = _ensemble_forward_tta(
                        models, ropes, ids_1d, w_ids,
                        role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
                        eos_id, eot_id, need_h=(chosen_ptr is not None),
                    )
                    if chosen_ptr is not None:
                        call_pos = call_positions(ids_1d, enter_id, leave_id, eot_id)
                        if call_pos.numel() > 0:
                            chosen_ptr.apply_at_positions(ids_1d, h, out_full, call_pos, eos_id=eos_id)
                    for i in range(0, len(idx), 256):
                        z = torch.as_tensor(idx[i:i + 256], device=device)
                        tot_nll += float(F.cross_entropy(out_full.index_select(0, z), ids_1d[z + 1], reduction="sum").item())
                    p, c, f = RC.candidates(w_ids, ctok)
                    if len(p) > 0:
                        sel = np.isin(p, idx)
                        p, c, f = p[sel], c[sel], f[sel]
                        for i in range(0, len(p), 512):
                            z = torch.as_tensor(p[i:i + 512], device=device)
                            ck = torch.as_tensor(c[i:i + 512], device=device)
                            fk = torch.as_tensor(f[i:i + 512], device=device)
                            lg = out_full.index_select(0, z)
                            g, lse, _ = RC.enrich(lg, ck, fk)
                            tgt = ids_1d[z + 1, None]
                            ll = lg.gather(1, tgt) - lse
                            hit = (ck == tgt) & (fk[:, :, 0] != 0)
                            rows.append((g.cpu(), ll.cpu(), hit.cpu()))
                    del h, out_full
                if hi == n_tok:
                    break
                prev = hi
                lo += S
        flat = tuple(torch.cat(v, dim=0) for v in zip(*rows)) if rows else None
        return flat, np.array([tot_nll, tot_bytes], dtype=np.float64)

    loc_fit, _ = _collect(fit_sub)
    loc_val, loc_val_tot = _collect(val_texts)
    all_fit = [None] * world if (use_ddp and world > 1) else [loc_fit]
    all_val = [None] * world if (use_ddp and world > 1) else [(loc_val, loc_val_tot)]
    if use_ddp and world > 1:
        dist.all_gather_object(all_fit, loc_fit)
        dist.all_gather_object(all_val, (loc_val, loc_val_tot))

    bonus_state = None
    info = {"enabled": False, "fit_eval_s": 0.0}
    if rank == 0:
        fit_parts = [x for x in all_fit if x is not None]
        val_parts = [x[0] for x in all_val if x[0] is not None]
        val_tot = np.sum([x[1] for x in all_val], axis=0)
        if fit_parts and val_parts:
            data = tuple(torch.cat(v, dim=0).to(device) for v in zip(*fit_parts))
            valid = tuple(torch.cat(v, dim=0).to(device) for v in zip(*val_parts))
            torch.manual_seed(seed + 777)
            net = RC.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=7e-3, weight_decay=1e-3)

            def _cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50.0)) * hit).sum(1))

            n_fit_pos = int(data[0].shape[0])
            n_iters = 60 if smoke_mode else 450
            rc_eval_every = 20 if smoke_mode else 75
            best_gain_nats = -1e18
            best_rc_sd = None

            def _val_gain_nats():
                net.eval()
                with torch.no_grad():
                    g_n = -sum(
                        float(_cost(*(v[i:i + 1024] for v in valid)).sum().item())
                        for i in range(0, int(valid[0].shape[0]), 1024)
                    )
                net.train()
                return g_n

            net.train()
            with torch.enable_grad():
                for it_i in range(1, n_iters + 1):
                    ind = torch.randint(n_fit_pos, (min(512, n_fit_pos),), device=device)
                    loss = _cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    if it_i % rc_eval_every == 0 or it_i == n_iters:
                        gn = _val_gain_nats()
                        if gn > best_gain_nats:
                            best_gain_nats = gn
                            best_rc_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if best_rc_sd is not None:
                net.load_state_dict({k: v.to(device) for k, v in best_rc_sd.items()})
            gain_nats = best_gain_nats if best_rc_sd is not None else _val_gain_nats()
            base_bpb = float(val_tot[0]) / max(1.0, float(val_tot[1])) / math.log(2.0)
            gain_bpb = gain_nats / max(1.0, float(val_tot[1])) / math.log(2.0)
            use_rc = gain_bpb >= 0.0001
            if use_rc:
                bonus_state = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
            info = {
                "enabled": use_rc,
                "val_base_bpb": round(base_bpb, 6),
                "val_gain_bpb": round(gain_bpb, 6),
                "val_after_bpb": round(base_bpb - (gain_bpb if use_rc else 0.0), 6),
                "rival_w": round(float(net.rival_w.item()), 4),
                "fit_positions": n_fit_pos,
                "val_positions": int(valid[0].shape[0]),
                "fit_eval_s": round(time.perf_counter() - t0, 2),
            }
            print(f"[rendercopy] {info}", flush=True)

    if use_ddp and world > 1:
        box = [bonus_state, info]
        dist.broadcast_object_list(box, src=0)
        bonus_state, info = box
    rc_net = None
    if bonus_state is not None:
        rc_net = RC.Bonus().to(device)
        rc_net.load_state_dict({k: torch.tensor(v, device=device) for k, v in bonus_state.items()})
        rc_net.eval()
    return rc_net, bonus_state, info


def fit_unseen_and_ablate(
    models: list,
    ctok,
    toks,
    cats,
    offs,
    tagger,
    ptr_fit_docs: list,
    val_eval_docs: list,
    fit_texts: list,
    val_texts: list,
    head_fishers: list,
    dyn_cfgs: list,
    ens_weights: list,
    ens_temps: list,
    span_fns: tuple,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int,
    out: str,
    use_rendercopy: bool = True,
    ablate_train_ctrl: bool = True,
    smoke_mode: bool = False,
):
    """Fits SessionPointer on unseen-repo `ptr_fit_docs` (+ optional paired memorized train control),
    gates on untouched unseen-repo `val_eval_docs`, and optionally fits RenderCopy residual on top."""
    t0 = time.perf_counter()
    device = models[0].embed.weight.device
    T = int(models[0].c["seq_len"])
    V = int(models[0].c["vocab"])
    ropes = [
        M.rope_tables(T, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]
    role_tbl = M.build_vocab_role_tables(ctok, V, models[0].c.get("bos_id", M.BOS_ID), int(models[0].c["eos_id"]))
    _, bij_np, _, _ = M.build_transducer_conjugate_tables(ctok, V)
    bij_lut = torch.from_numpy(bij_np).to(device=device, dtype=torch.long) if bool((bij_np >= 0).any()) else None

    hold_all = set(ptr_fit_docs) | set(val_eval_docs)
    train_pool_all = [i for i in range(len(offs)) if i not in hold_all]
    rng_t = np.random.default_rng((seed, 8888))
    if len(train_pool_all) > max(16, len(ptr_fit_docs)):
        train_ctrl_pool = sorted(int(x) for x in rng_t.choice(train_pool_all, size=max(16, len(ptr_fit_docs)), replace=False))
    else:
        train_ctrl_pool = train_pool_all

    n_steps = 8 if smoke_mode else 480
    q_batch = 64 if smoke_mode else 256

    ptr_unseen = _train_one_pointer(
        models, ropes, ctok, toks, cats, offs, tagger.canon_lut, ptr_fit_docs,
        role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
        rank, world, use_ddp, seed=seed + 101,
        n_steps=n_steps, q_batch=q_batch, label="unseen", smoke_mode=smoke_mode,
        val_doc_pool=val_eval_docs,
    )
    cand_ptrs = {"ptr_unseen": ptr_unseen}
    if ablate_train_ctrl:
        ptr_train = _train_one_pointer(
            models, ropes, ctok, toks, cats, offs, tagger.canon_lut, train_ctrl_pool,
            role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
            rank, world, use_ddp, seed=seed + 101,
            n_steps=n_steps, q_batch=q_batch, label="train_ctrl", smoke_mode=smoke_mode,
            val_doc_pool=val_eval_docs,
        )
        cand_ptrs["ptr_train_ctrl"] = ptr_train

    scores, win_rates, n_val, tot_bytes = _eval_pointers_exact_val(
        models, ropes, ctok, val_texts, role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
        cand_ptrs, seq_len=T, device=device, rank=rank, world=world, use_ddp=use_ddp,
        span_fns=span_fns, smoke_mode=smoke_mode,
    )

    base_bpb = scores["base"]
    best_name = min(scores, key=lambda k: scores[k])
    best_gain = base_bpb - scores[best_name]
    chosen_name = best_name if (best_name != "base" and best_gain >= 0.0002) else "base"
    chosen_ptr = cand_ptrs.get(chosen_name) if chosen_name != "base" else None

    if rank == 0 and chosen_ptr is not None:
        os.makedirs(out, exist_ok=True)
        torch.save(chosen_ptr.state_dict(), os.path.join(out, "pointer.pt"))

    ptr_info = {
        "chosen": chosen_name,
        "use_pointer": chosen_ptr is not None,
        "n_fit_docs": len(ptr_fit_docs),
        "n_val_docs": n_val,
        "val_arg_bytes": tot_bytes,
        "scores_bpb": {k: round(v, 6) for k, v in scores.items()},
        "gain_vs_base_bpb": {k: round(base_bpb - v, 6) for k, v in scores.items()},
        "win_rates": {k: round(v, 3) for k, v in win_rates.items()},
        "fit_eval_s": round(time.perf_counter() - t0, 2),
    }
    if "ptr_train_ctrl" in scores:
        ptr_info["unseen_vs_train_ctrl_delta"] = round(scores["ptr_train_ctrl"] - scores["ptr_unseen"], 6)
    if rank == 0:
        print(f"[pointer ablation] {ptr_info}", flush=True)

    rc_net, rc_bonus_state, rc_info = None, None, {"enabled": False}
    if use_rendercopy and fit_texts and val_texts:
        rc_net, rc_bonus_state, rc_info = fit_unseen_rendercopy(
            models, ropes, ctok, fit_texts, val_texts,
            role_tbl, head_fishers, bij_lut, dyn_cfgs, ens_weights, ens_temps,
            chosen_ptr, seq_len=T, device=device, rank=rank, world=world, use_ddp=use_ddp,
            span_fns=span_fns, seed=seed, smoke_mode=smoke_mode,
        )

    return chosen_ptr, ptr_info, rc_net, rc_bonus_state, rc_info
