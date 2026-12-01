"""8-GPU Flattened-Window Joint Holdout Calibration, Disjoint-Holdout RenderCopy Fitting, & Causality Verification
for Probability-Space Ensembles (`_EnsembleM`).
"""
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _build_simplex_grid(K: int, smoke_mode: bool):
    """Returns `(grid, single_indices)` where each item of `grid` is `(weights, temps)` and `single_indices[k]`
    is the index of member `k` alone (`temp=1.0`).
    """
    temps_grid = (0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10) if not smoke_mode else (1.00,)
    grid = []
    single_indices = []
    for k in range(K):
        wk = [1.0 if j == k else 0.0 for j in range(K)]
        single_indices.append(len(grid))
        grid.append((wk, [1.0] * K))

    if K == 2:
        for w0 in (0.20, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80):
            for tau in temps_grid:
                grid.append(([w0, round(1.0 - w0, 4)], [tau, tau]))
    elif K == 3:
        # Clean 3-simplex grid covering equal mix, 2-member mixes, and asymmetric 3-member mixes
        pts = set()
        pts.add((round(1.0 / 3.0, 6), round(1.0 / 3.0, 6), round(1.0 - 2.0 * round(1.0 / 3.0, 6), 6)))
        step_vals = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70]
        for w0 in step_vals:
            for w1 in step_vals:
                w2 = round(1.0 - w0 - w1, 4)
                if w2 < -1e-6 or w2 > 1.0 + 1e-6:
                    continue
                w2 = max(0.0, w2)
                if (w0 > 0.999) or (w1 > 0.999) or (w2 > 0.999):
                    continue
                pts.add((round(w0, 4), round(w1, 4), round(w2, 4)))
        for ws in sorted(pts):
            for tau in temps_grid:
                grid.append((list(ws), [tau, tau, tau]))
    else:
        for tau in temps_grid:
            grid.append(([1.0 / K] * K, [tau] * K))
    return grid, single_indices, temps_grid


def _extract_doc_windows(docs, w_helper, seq_len: int, smoke_mode: bool, assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask):
    specs = []
    tot_b = 0.0
    for d_idx, text in enumerate(docs):
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            tc_pos = text.find("<tool_call>")
            lo_c = max(0, tc_pos - seq_len * 6) if tc_pos >= 0 else 0
            text = text[lo_c:lo_c + seq_len * 16]
        ids_list = w_helper.tokenize(text)
        offs_list = w_helper.token_offsets(text)
        if len(ids_list) <= 64 or not offs_list:
            continue
        a_sp = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_b = span_bytes(text, a_sp)
        if a_b <= 0:
            continue
        tot_b += float(a_b)
        a_m = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_sp)
        S = max(1, seq_len // 2)
        lo, prev, n_tok = 0, 0, len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            wm = a_m[lo:hi]
            if hi - lo > sf and bool(wm[sf:].any()):
                specs.append((d_idx, sf, ids_list[lo:hi], wm[sf:hi - lo].copy()))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    return specs, tot_b


def _exact_bonus_nll_delta(net, f_enr: torch.Tensor, lp: torch.Tensor, good: torch.Tensor, hit_k: torch.Tensor):
    """Exact per-row change in NLL (`new_nll - base_nll`) from `rendercopy.apply_bonus`.
    Uses the exact partition-function identity `log(Z'/Z) = logaddexp(0, logsumexp(b_valid))`,
    valid because candidate IDs per row in `rendercopy.candidates()` are strictly unique.
    """
    b = net(f_enr)  # [N, K]
    b_masked = b.masked_fill(~good, -1e9)
    log_sum_eb = torch.logsumexp(b_masked, dim=-1)
    log_z_ratio = torch.logaddexp(torch.zeros_like(log_sum_eb), log_sum_eb)  # >= 0

    has_hit = hit_k >= 0
    k_safe = hit_k.clamp(min=0)
    idx = torch.arange(f_enr.shape[0], device=f_enr.device)
    lp_hit = lp[idx, k_safe]
    b_hit = b[idx, k_safe]
    # Delta in target log-prob if hit: logaddexp(lp_hit, b_hit) - lp_hit = softplus(b_hit - lp_hit)
    gain_hit = torch.where(has_hit, F.softplus(b_hit - lp_hit), torch.zeros_like(log_z_ratio))
    # new_nll - base_nll = log_z_ratio - gain_hit
    return log_z_ratio - gain_hit


def _fit_rendercopy_on_ensemble(
    ens_base,
    ctok,
    fit_docs: list,
    val_docs: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool,
    assistant_spans,
    tool_call_spans,
    tool_args_spans,
    span_bytes,
    model_output_mask,
):
    """Extracts compact RenderCopy features from `_EnsembleM` logits across 8 GPUs on disjoint held-out docs,
    fits `rendercopy.Bonus` (609 params) on `fit_docs`, and validates on `val_docs` with a strict BPB gate.
    """
    import rendercopy as RC

    t0 = time.perf_counter()
    fit_specs, fit_bytes = _extract_doc_windows(
        fit_docs, ens_base, seq_len, smoke_mode,
        assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask,
    )
    val_specs, val_bytes = _extract_doc_windows(
        val_docs, ens_base, seq_len, smoke_mode,
        assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask,
    )
    if not fit_specs or not val_specs or val_bytes <= 0.0:
        return None, {
            "enabled": False,
            "reason": f"insufficient_windows(fit={len(fit_specs)},val={len(val_specs)})",
            "fit_s": round(time.perf_counter() - t0, 2),
        }

    def _collect_split(specs):
        my_specs = specs[rank::world]
        f_list, lp_list, good_list, hit_list = [], [], [], []
        base_nll_sum = 0.0
        with torch.no_grad():
            for (_, sf, win_ids_list, sel_mask_np) in my_specs:
                ids_2d = torch.tensor(win_ids_list, dtype=torch.long, device=device)[None]
                T_w = ids_2d.shape[1]
                # Ensemble logits (already float32 log-probs, shape [T_w, V])
                lg = ens_base.logits(ids_2d)[0]
                sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
                # Base NLL over ALL scored tool_args tokens in this window
                q_all = torch.arange(sf - 1, T_w - 1, device=device)[sel_mask]
                if q_all.numel() == 0:
                    del lg
                    continue
                tgt_all = ids_2d[0, q_all + 1]
                rows_all = lg.index_select(0, q_all)
                lse_all = torch.logsumexp(rows_all, dim=-1)
                lp_tgt_all = rows_all.gather(1, tgt_all[:, None]).squeeze(1) - lse_all
                base_nll_sum += float((-lp_tgt_all.double()).sum().item())
                del rows_all, lse_all, lp_tgt_all

                # Candidate extraction on CPU (strictly causal)
                pos_np, cc_np, ff_np = RC.candidates(win_ids_list, ctok, eos_id=int(getattr(ctok, "eos_id", -1)))
                if len(pos_np) == 0:
                    del lg
                    continue
                # Keep only candidate query positions that are scored tool_args positions (`sf - 1 <= pos <= T_w - 2` and `sel_mask[pos - (sf - 1)]`)
                rel = pos_np - (sf - 1)
                in_rng = (rel >= 0) & (rel < len(sel_mask_np))
                keep = np.zeros(len(pos_np), dtype=np.bool_)
                if in_rng.any():
                    keep[in_rng] = sel_mask_np[rel[in_rng]]
                if not keep.any():
                    del lg
                    continue
                pos_k = pos_np[keep]
                cc_k = cc_np[keep]
                ff_k = ff_np[keep]

                z = torch.as_tensor(pos_k, device=device, dtype=torch.long)
                c = torch.as_tensor(cc_k, device=device, dtype=torch.long)
                f = torch.as_tensor(ff_k, device=device, dtype=torch.float32)
                rows = lg.index_select(0, z)
                f_enr, _, lp = RC.enrich(rows, c, f)
                tgt = ids_2d[0, z + 1]
                good = f[:, :, 0] != 0.0
                hit_mat = (c == tgt[:, None]) & good
                has_hit = hit_mat.any(dim=-1)
                hit_k = torch.where(has_hit, hit_mat.to(torch.long).argmax(dim=-1), torch.full_like(tgt, -1))

                f_list.append(f_enr.cpu().to(torch.float16))
                lp_list.append(lp.cpu().to(torch.float32))
                good_list.append(good.cpu())
                hit_list.append(hit_k.cpu().to(torch.int16))
                del lg, rows, f_enr, lp
        if f_list:
            pkg = (
                torch.cat(f_list, dim=0),
                torch.cat(lp_list, dim=0),
                torch.cat(good_list, dim=0),
                torch.cat(hit_list, dim=0),
                base_nll_sum,
            )
        else:
            pkg = (
                torch.zeros((0, RC.K, RC.NF + 2), dtype=torch.float16),
                torch.zeros((0, RC.K), dtype=torch.float32),
                torch.zeros((0, RC.K), dtype=torch.bool),
                torch.zeros((0,), dtype=torch.int16),
                base_nll_sum,
            )
        if use_ddp:
            gathered = [None for _ in range(world)] if rank == 0 else None
            dist.gather_object(pkg, gathered, dst=0)
            if rank != 0:
                return None
            fs = [g[0] for g in gathered if g[0].shape[0] > 0]
            lps = [g[1] for g in gathered if g[1].shape[0] > 0]
            gs = [g[2] for g in gathered if g[2].shape[0] > 0]
            hs = [g[3] for g in gathered if g[3].shape[0] > 0]
            tot_nll = sum(g[4] for g in gathered)
            if not fs:
                return None
            return (
                torch.cat(fs, dim=0),
                torch.cat(lps, dim=0),
                torch.cat(gs, dim=0),
                torch.cat(hs, dim=0),
                tot_nll,
            )
        if pkg[0].shape[0] == 0:
            return None
        return pkg

    fit_data = _collect_split(fit_specs)
    val_data = _collect_split(val_specs)

    rc_state = None
    rc_info = {"enabled": False}
    ln2 = math.log(2.0)

    if rank == 0:
        if fit_data is None or val_data is None or fit_data[0].shape[0] < 32 or val_data[0].shape[0] < 16:
            rc_info = {
                "enabled": False,
                "reason": "no_candidates",
                "fit_rows": 0 if fit_data is None else int(fit_data[0].shape[0]),
                "val_rows": 0 if val_data is None else int(val_data[0].shape[0]),
                "fit_s": round(time.perf_counter() - t0, 2),
            }
        else:
            f_tr = fit_data[0].to(device=device, dtype=torch.float32)
            lp_tr = fit_data[1].to(device=device, dtype=torch.float32)
            g_tr = fit_data[2].to(device=device, dtype=torch.bool)
            h_tr = fit_data[3].to(device=device, dtype=torch.long)
            tr_base_nll = float(fit_data[4])

            f_va = val_data[0].to(device=device, dtype=torch.float32)
            lp_va = val_data[1].to(device=device, dtype=torch.float32)
            g_va = val_data[2].to(device=device, dtype=torch.bool)
            h_va = val_data[3].to(device=device, dtype=torch.long)
            va_base_nll = float(val_data[4])

            torch.manual_seed(42)
            net = RC.Bonus().to(device)
            n_steps = 80 if smoke_mode else 320
            opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=1e-2)
            best_val_delta_nll = 0.0
            best_sd = None
            N_tr = f_tr.shape[0]
            bs = min(N_tr, 4096)

            for step in range(1, n_steps + 1):
                lr_cur = 4e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / n_steps)))
                for pg in opt.param_groups:
                    pg["lr"] = lr_cur
                net.train()
                if N_tr <= bs:
                    loss = _exact_bonus_nll_delta(net, f_tr, lp_tr, g_tr, h_tr).mean()
                else:
                    perm = torch.randint(0, N_tr, (bs,), device=device)
                    loss = _exact_bonus_nll_delta(net, f_tr[perm], lp_tr[perm], g_tr[perm], h_tr[perm]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()

                if step % 20 == 0 or step == n_steps:
                    net.eval()
                    with torch.no_grad():
                        vd = float(_exact_bonus_nll_delta(net, f_va, lp_va, g_va, h_va).double().sum().item())
                    if vd < best_val_delta_nll:
                        best_val_delta_nll = vd
                        best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

            base_val_bpb = va_base_nll / (ln2 * val_bytes)
            val_gain_bpb = (-best_val_delta_nll) / (ln2 * val_bytes)
            min_gate = 0.0 if smoke_mode else 0.00015
            if best_sd is not None and val_gain_bpb > min_gate:
                net.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
                net.eval()
                with torch.no_grad():
                    tr_delta_nll = float(_exact_bonus_nll_delta(net, f_tr, lp_tr, g_tr, h_tr).double().sum().item())
                tr_gain_bpb = (-tr_delta_nll) / (ln2 * max(1.0, fit_bytes))
                rc_state = best_sd
                rc_info = {
                    "enabled": True,
                    "fit_docs": len(fit_docs),
                    "val_docs": len(val_docs),
                    "fit_rows": int(N_tr),
                    "val_rows": int(f_va.shape[0]),
                    "fit_hit_rate": round(float((h_tr >= 0).float().mean().item()), 4),
                    "val_hit_rate": round(float((h_va >= 0).float().mean().item()), 4),
                    "base_val_bpb": round(base_val_bpb, 6),
                    "val_bpb": round(base_val_bpb - val_gain_bpb, 6),
                    "val_gain_bpb": round(val_gain_bpb, 6),
                    "fit_gain_bpb": round(tr_gain_bpb, 6),
                    "fit_s": round(time.perf_counter() - t0, 2),
                }
            else:
                rc_info = {
                    "enabled": False,
                    "reason": f"below_gate({val_gain_bpb:+.6f} <= {min_gate:.6f})",
                    "fit_rows": int(N_tr),
                    "val_rows": int(f_va.shape[0]),
                    "base_val_bpb": round(base_val_bpb, 6),
                    "val_gain_bpb": round(val_gain_bpb, 6),
                    "fit_s": round(time.perf_counter() - t0, 2),
                }

    if use_ddp:
        obj = [rc_info]
        dist.broadcast_object_list(obj, src=0)
        rc_info = obj[0]
    return rc_state, rc_info


def calibrate_and_save_ensemble(
    out_dir: str,
    member_names: list,
    ctok,
    holdout_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    max_cal_docs: int = 16,
    enable_rendercopy: bool = True,
):
    """Evaluates each trained member (`m0`, `m1`, ...) with its calibrated SessionPointer + Upper-TTT on
    unseen-repo held-out `/data/train` sessions:
      1. Optimizes exact `logaddexp` 3-simplex mixture weights & per-member temperatures on `holdout_texts[:max_cal_docs]`.
      2. Fits & validates causal `RenderCopy` (`rendercopy.Bonus`) once on top of `_EnsembleM` logits using
         disjoint held-out docs (`holdout_texts[16:44]` fit, `holdout_texts[44:60]` val).
      3. Verifies exact causality (`causal_max_diff == 0.0`) & statelessness (`stateless_max_diff == 0.0`) on
         real `<tool_response>`/`<tool_call>` text, and saves `out_dir/config.json` (+ `rendercopy_bonus.pt`).
    """
    import model as M
    import rendercopy as RC
    from train import assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask

    t0 = time.perf_counter()
    if use_ddp:
        dist.barrier()

    K = len(member_names)
    assert K >= 2, "Expected >= 2 ensemble members"
    members = [M._load_single(os.path.join(out_dir, nm), device, tok_override=ctok) for nm in member_names]
    w_helper = members[0]

    n_ens_docs = min(len(holdout_texts), 4 if smoke_mode else int(max_cal_docs))
    ens_docs = holdout_texts[:n_ens_docs]
    all_win_specs, tb_local = _extract_doc_windows(
        ens_docs, w_helper, seq_len, smoke_mode,
        assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask,
    )
    tot_bytes = torch.tensor([tb_local if rank == 0 else 0.0], dtype=torch.float64, device=device)
    my_specs = all_win_specs[rank::world]

    grid, single_indices, temps_grid = _build_simplex_grid(K, smoke_mode)
    n_cand = len(grid)
    cand_bits = torch.zeros(n_cand, dtype=torch.float64, device=device)
    ln2 = math.log(2.0)

    # Also cache per-window target log-probs for optional zero-cost per-member temperature refinement
    tau_set = sorted(set(temps_grid) | {1.0})
    cached_lp_windows = []

    with torch.no_grad():
        for (_, sf, win_ids_list, sel_mask_np) in my_specs:
            ids_2d = torch.tensor(win_ids_list, dtype=torch.long, device=device)[None]
            T_w = ids_2d.shape[1]
            sel_mask = torch.from_numpy(sel_mask_np).to(device=device, dtype=torch.bool)
            tgt_sel = ids_2d[0, sf:T_w][sel_mask]
            if tgt_sel.numel() == 0:
                continue

            lp_by_tau = {tau: [] for tau in tau_set}
            for m in members:
                lg_full = m.logits(ids_2d)[0]  # [T_w, V]
                lg_sel = lg_full[sf - 1:T_w - 1][sel_mask].float()
                del lg_full
                for tau in tau_set:
                    s = lg_sel if tau == 1.0 else (lg_sel / tau)
                    lse = torch.logsumexp(s, dim=-1)
                    lp_t = s.gather(1, tgt_sel[:, None]).squeeze(1) - lse
                    lp_by_tau[tau].append(lp_t)
                del lg_sel

            for c_idx, (ws, taus) in enumerate(grid):
                acc = None
                for m_idx, (w_m, tau_m) in enumerate(zip(ws, taus)):
                    if w_m <= 0.0:
                        continue
                    term = lp_by_tau[tau_m][m_idx] + math.log(w_m)
                    acc = term if acc is None else torch.logaddexp(acc, term)
                cand_bits[c_idx] += float((-acc.double().sum().item()) / ln2)

            # Store lightweight [N_sel] tensors on CPU for per-member temperature refinement
            cached_lp_windows.append({tau: [t.cpu() for t in lp_by_tau[tau]] for tau in tau_set})

    if use_ddp:
        dist.all_reduce(cand_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)

    tb = float(tot_bytes[0].item())
    best_ws = [1.0 / K] * K
    best_taus = [1.0] * K
    member_bpbs = {}
    ens_bpb = None
    best_single = None

    if tb > 0.0:
        bpbs = [float(cand_bits[i].item()) / tb for i in range(n_cand)]
        for k in range(K):
            member_bpbs[member_names[k]] = round(bpbs[single_indices[k]], 6)
        best_single = min(member_bpbs.values())
        best_i = int(np.argmin(bpbs))
        best_ws, best_taus = list(grid[best_i][0]), list(grid[best_i][1])
        ens_bpb = round(bpbs[best_i], 6)

        # Zero-cost per-member temperature refinement at winning simplex weights (K <= 3)
        if (not smoke_mode) and K <= 3 and len(tau_set) > 1 and sum(1 for w in best_ws if w > 1e-6) >= 2:
            import itertools
            tau_combos = list(itertools.product(tau_set, repeat=K))
            t_bits = torch.zeros(len(tau_combos), dtype=torch.float64, device=device)
            for win_lps in cached_lp_windows:
                for tc_idx, t_tup in enumerate(tau_combos):
                    acc = None
                    for m_idx, (w_m, tau_m) in enumerate(zip(best_ws, t_tup)):
                        if w_m <= 0.0:
                            continue
                        term = win_lps[tau_m][m_idx] + math.log(w_m)
                        acc = term if acc is None else torch.logaddexp(acc, term)
                    t_bits[tc_idx] += float((-acc.double().sum().item()) / ln2)
            if use_ddp:
                dist.all_reduce(t_bits, op=dist.ReduceOp.SUM)
            t_bpbs = [float(t_bits[i].item()) / tb for i in range(len(tau_combos))]
            best_ti = int(np.argmin(t_bpbs))
            if t_bpbs[best_ti] < ens_bpb - 1e-6:
                best_taus = list(tau_combos[best_ti])
                ens_bpb = round(t_bpbs[best_ti], 6)
    del cached_lp_windows

    # Drop any 0-weight member so we don't waste scoring time on it
    active_names, active_ws, active_taus, active_members = [], [], [], []
    for nm, m_obj, w_m, t_m in zip(member_names, members, best_ws, best_taus):
        if w_m > 1e-6:
            active_names.append(nm)
            active_ws.append(float(w_m))
            active_taus.append(float(t_m))
            active_members.append(m_obj)

    ens_base = M._EnsembleM(active_members, active_ws, active_taus, ctok, seq_len, render_bonus=None)

    # Stage B: Disjoint-Holdout RenderCopy fitting & validation on top of `_EnsembleM`
    rc_state = None
    rc_info = {"enabled": False, "reason": "disabled"}
    if enable_rendercopy:
        if smoke_mode:
            rem = holdout_texts[n_ens_docs:] if len(holdout_texts) > n_ens_docs + 1 else holdout_texts
            mid = max(1, len(rem) // 2)
            fit_docs = rem[:mid]
            val_docs = rem[mid:] if len(rem) > mid else rem[:1]
        else:
            rem = holdout_texts[n_ens_docs:]
            if len(rem) >= 16:
                # Use up to 28 disjoint docs for fit and up to 16 completely unseen docs for val
                n_val = min(16, max(6, len(rem) // 3))
                n_fit = min(28, len(rem) - n_val)
                fit_docs = rem[:n_fit]
                val_docs = rem[n_fit:n_fit + n_val]
            else:
                fit_docs, val_docs = [], []
        if fit_docs and val_docs:
            rc_state, rc_info = _fit_rendercopy_on_ensemble(
                ens_base, ctok, fit_docs, val_docs, seq_len, device, rank, world, use_ddp, smoke_mode,
                assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask,
            )

    # Causality + statelessness check on rank 0 using real `<tool_response>`/`<tool_call>` tokens
    cau_diff = 0.0
    stateless_diff = 0.0
    if rank == 0:
        rc_eval = None
        if rc_state is not None and bool(rc_info.get("enabled", False)):
            rc_eval = RC.Bonus().to(device)
            rc_eval.load_state_dict({k: v.to(device) for k, v in rc_state.items()})
            rc_eval.eval()
        ens_wrap = M._EnsembleM(active_members, active_ws, active_taus, ctok, seq_len, render_bonus=rc_eval)
        V = int(active_members[0].model.lm_head.weight.shape[0])
        T_chk = min(seq_len, 256 if smoke_mode else 1600)
        # Prefer a real holdout doc prefix containing `<tool_call>` so RenderCopy + Pointer + TTT all execute
        x = None
        for txt in holdout_texts:
            if "<tool_call>" in txt and "<tool_response>" in txt:
                ids_t = ens_wrap.tokenize(txt)
                if len(ids_t) >= T_chk:
                    # Center around a `<tool_call>` occurrence
                    tc_id = RC._tok_helpers(ctok)[4]
                    pos_tc = next((i for i, v in enumerate(ids_t) if v == tc_id and i >= T_chk // 3), T_chk // 2)
                    lo_c = max(0, min(len(ids_t) - T_chk, pos_tc - T_chk // 2))
                    x = torch.tensor(ids_t[lo_c:lo_c + T_chk], dtype=torch.long)[None]
                    break
        if x is None:
            g = torch.Generator(device="cpu").manual_seed(2026)
            x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
        g2 = torch.Generator(device="cpu").manual_seed(2027)
        y = x.clone()
        cut = T_chk // 2 + 13
        y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g2, dtype=torch.long)
        x_dev = x.to(device)
        y_dev = y.to(device)
        lx1 = ens_wrap.logits(x_dev)
        ly = ens_wrap.logits(y_dev)
        lx2 = ens_wrap.logits(x_dev)
        cau_diff = float((lx1[:, :cut] - ly[:, :cut]).abs().max().item())
        stateless_diff = float((lx1 - lx2).abs().max().item())
        if int(getattr(ens_wrap, "eos_id", -1)) >= 0 and cut >= 8:
            x_eos = x.clone()
            x_eos[0, cut // 2] = int(ens_wrap.eos_id)
            y_eos = x_eos.clone()
            y_eos[:, cut:] = y[:, cut:]
            lx_eos = ens_wrap.logits(x_eos.to(device))
            ly_eos = ens_wrap.logits(y_eos.to(device))
            cau_diff = max(cau_diff, float((lx_eos[:, :cut] - ly_eos[:, :cut]).abs().max().item()))
            del lx_eos, ly_eos
        del ens_wrap, rc_eval, lx1, ly, lx2, x_dev, y_dev

    if use_ddp:
        ct = torch.tensor([cau_diff, stateless_diff], dtype=torch.float64, device=device)
        dist.broadcast(ct, src=0)
        cau_diff = float(ct[0].item())
        stateless_diff = float(ct[1].item())

    rc_enabled = bool(rc_info.get("enabled", False)) and (cau_diff <= 8e-4) and (stateless_diff <= 8e-4)
    if bool(rc_info.get("enabled", False)) and not rc_enabled:
        rc_info["enabled"] = False
        rc_info["reason"] = f"causality_or_stateless_fail(cau={cau_diff:.3e},st={stateless_diff:.3e})"
        rc_state = None

    cal_info = {
        "member_bpbs": member_bpbs,
        "best_single_bpb": best_single,
        "ensemble_bpb": ens_bpb,
        "gain_vs_best_single": round((best_single - ens_bpb), 6) if (best_single is not None and ens_bpb is not None) else 0.0,
        "active_members": active_names,
        "weights": active_ws,
        "temps": active_taus,
        "rendercopy": rc_info,
        "causal_max_diff": cau_diff,
        "stateless_max_diff": stateless_diff,
        "n_wins": len(all_win_specs),
        "bytes": int(round(tb)),
        "cal_s": round(time.perf_counter() - t0, 2),
    }

    if rank == 0:
        if rc_enabled and rc_state is not None:
            torch.save(rc_state, os.path.join(out_dir, "rendercopy_bonus.pt"))
        cfg_root = {
            "ensemble": active_names,
            "ensemble_weights": active_ws,
            "ensemble_temps": active_taus,
            "rendercopy_enabled": rc_enabled,
            "ensemble_cal": cal_info,
        }
        with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_root, f, indent=2)
        print(
            f"[ensemble_cal] members={member_bpbs} ens_bpb={ens_bpb} "
            f"gain={cal_info['gain_vs_best_single']:+.6f} active={active_names} "
            f"w={active_ws} tau={active_taus} rc={rc_info} "
            f"cau={cau_diff:.3e} st={stateless_diff:.3e} ({cal_info['cal_s']}s)",
            flush=True,
        )

    del ens_base, active_members, members
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cal_info
