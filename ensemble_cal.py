"""Distributed 3-stage 2-fold repo-disjoint OOF calibration for pure-static cross-family ensembles.

Zero `/data/dev` access: operates strictly on `hold_repos`-disjoint validation docs from `/data/train`.
  - Stage 1: Exact vectorized `(w_k, inv_tau_k)` simplex + per-member temperature calibration,
             50/50 repo-disjoint OOF-gated (`>= 1e-4` BPB gain vs uniform).
  - Stage 2: Exact vectorized Hybrid Linear + Product-of-Experts (`beta_geo in [0, 1]`),
             50/50 repo-disjoint OOF-gated (`>= 5e-5` BPB gain on both fit and verify folds).
  - Stage 3: Streaming 2-fold repo-disjoint OOF post-blend strictly-causal `id_inv_tau[ids[t]]`
             and static unigram residual bias `eb_resbias`, gated by `>= 1e-4` BPB OOF gain.
"""
import itertools
import json
import math
import os
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as EM


def _doc_folds(val_eval_docs: list, doc_repos: list) -> list:
    """Deterministic 2-fold repo-disjoint assignment (every repo lives in exactly one fold)."""
    repo_to_docs = {}
    for d in val_eval_docs:
        r = str(doc_repos[d]) if (doc_repos is not None and d < len(doc_repos) and doc_repos[d]) else f"__doc_{d}"
        repo_to_docs.setdefault(r, []).append(d)
    # Greedy balanced assignment by doc count so folds have ~equal bytes
    repo_items = sorted(repo_to_docs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    f_cnt = [0, 0]
    doc_fold = {}
    for _, ds in repo_items:
        f = 0 if f_cnt[0] <= f_cnt[1] else 1
        for d in ds:
            doc_fold[d] = f
        f_cnt[f] += len(ds)
    return [doc_fold[d] for d in val_eval_docs]


def _iter_doc_windows(d: int, toks, cats_mmap, offs: np.ndarray, ctx: int, eos_id: int):
    slo, shi = int(offs[d, 0]), int(offs[d, 1])
    has_eos = (shi > slo) and (int(toks[shi - 1]) == eos_id)
    n = (shi - int(has_eos)) - slo
    if n < 2:
        return
    S = max(1, ctx // 2)
    lo, prev_hi = 0, 0
    while True:
        hi = min(n, lo + ctx)
        arr = np.asarray(toks[slo + lo : slo + hi], dtype=np.int64)
        cats = np.asarray(cats_mmap[slo + lo : slo + hi], dtype=np.uint8)
        score_from = max(1, prev_hi - lo)
        arg_mask = (cats[score_from:] == 6) | (cats[score_from:] == 7)
        if np.any(arg_mask):
            q_pos_np = np.flatnonzero(arg_mask) + (score_from - 1)
            yield arr, q_pos_np
        if hi >= n:
            break
        prev_hi = hi
        lo += S


def _blend_selected_rows(loaded, ids_t, q_ix, weights, inv_taus, beta_geo: float) -> torch.Tensor:
    """Returns blended FP32 log-probs `[M, V]` for selected query rows `q_ix`."""
    K = len(loaded)
    use_geo = (K >= 2) and (beta_geo > 1e-7)
    use_lin = (not use_geo) or (beta_geo < 1.0 - 1e-7)
    acc_lin = None
    acc_geo = None
    for k_i, (m, wk, itk) in enumerate(zip(loaded, weights, inv_taus)):
        if wk <= 1e-8:
            continue
        lg = m.logits(ids_t)
        if lg.dim() == 3:
            lg = lg[0]
        lg_sel = lg.index_select(0, q_ix).float()
        del lg
        if abs(itk - 1.0) > 1e-6:
            lg_sel.mul_(itk)
        lp = F.log_softmax(lg_sel, dim=-1)
        del lg_sel
        if use_lin:
            lp_w = lp + math.log(wk)
            acc_lin = lp_w if acc_lin is None else torch.logaddexp(acc_lin, lp_w)
            del lp_w
        if use_geo:
            if acc_geo is None:
                acc_geo = lp.mul_(wk)
            else:
                acc_geo.add_(lp, alpha=wk)
                del lp
        else:
            del lp
    if use_geo:
        lp_geo = F.log_softmax(acc_geo, dim=-1)
        del acc_geo
        if use_lin:
            acc_lin.add_(math.log(1.0 - beta_geo))
            lp_geo.add_(math.log(beta_geo))
            torch.logaddexp(acc_lin, lp_geo, out=acc_lin)
            del lp_geo
            return acc_lin
        return lp_geo
    return acc_lin


@torch.no_grad()
def fit_3stage_oof_calibration(
    *,
    out_dir: str,
    member_specs: list,
    ctok,
    toks,
    cats_mmap,
    offs: np.ndarray,
    val_eval_docs: list,
    doc_repos: list,
    rank: int,
    world: int,
    device: torch.device,
    enable_stage3: bool = True,
):
    """Runs distributed 3-stage repo-disjoint OOF calibration and returns `(cal_summary, cal_tensors)`."""
    K = len(member_specs)
    if K == 0 or len(val_eval_docs) == 0:
        w_eq = [1.0 / max(1, K)] * K
        return {"calibrated": False, "weights": w_eq, "inv_taus": [1.0] * K, "beta_geo": 0.0}, {}

    t0 = time.perf_counter()
    use_dist = (world > 1) and dist.is_initialized()
    ln2 = math.log(2.0)
    V = int(ctok.vocab_size)
    eos_id = int(ctok.eos_id)
    pb_lens = ctok.pb_lens

    loaded = [EM._load_member(spec, out_dir, ctok, device) for spec in member_specs]
    ctx = min(int(m.context) for m in loaded)
    folds = _doc_folds(val_eval_docs, doc_repos)
    use_oos = (len(set(folds)) == 2) and (len(val_eval_docs) >= 4)

    # ------------------------------------------------------------------
    # Stage 1: Exact vectorized `(w_k, inv_tau_k)` grid (2-fold OOF)
    # ------------------------------------------------------------------
    inv_tau_grid = (0.90, 0.95, 1.00, 1.05, 1.11)
    nT = len(inv_tau_grid)
    t1_i = inv_tau_grid.index(1.00)

    if K == 1:
        w_grid = [(1.0,)]
        eq_wi = 0
    elif K == 2:
        w0_vals = (0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85)
        w_grid = [(w0, round(1.0 - w0, 6)) for w0 in w0_vals]
        eq_wi = w0_vals.index(0.50)
    elif K == 3:
        w_grid = [(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)]
        eq_wi = 0
        vals = (15, 20, 25, 30, 35, 40, 45, 50, 55, 60)
        for a in vals:
            for b in vals:
                c = 100 - a - b
                if 15 <= c <= 60:
                    w_grid.append((a / 100.0, b / 100.0, c / 100.0))
    else:
        w_grid = [tuple(1.0 / K for _ in range(K))]
        eq_wi = 0

    nW = len(w_grid)
    t_combos = list(itertools.product(range(nT), repeat=K))
    nTC = len(t_combos)
    eq_tc_i = t_combos.index(tuple([t1_i] * K))
    log_w_t = torch.tensor(
        [[math.log(max(1e-9, float(x))) for x in ws] for ws in w_grid],
        device=device, dtype=torch.float32,
    )

    nll_f0 = torch.zeros((nW, nTC), device=device, dtype=torch.float64)
    nll_f1 = torch.zeros((nW, nTC), device=device, dtype=torch.float64)
    indiv_nll = torch.zeros((K, nT), device=device, dtype=torch.float64)
    bytes_f = torch.zeros((2,), device=device, dtype=torch.float64)

    for idx, (d, fld) in enumerate(zip(val_eval_docs, folds)):
        if (idx % world) != rank:
            continue
        for arr, q_pos_np in _iter_doc_windows(d, toks, cats_mmap, offs, ctx, eos_id):
            q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
            ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long).unsqueeze(0)
            y_sel = ids_t[0].index_select(0, q_ix + 1)
            bytes_f[fld] += float(pb_lens[arr[q_pos_np + 1]].sum())

            member_lps = []
            for k_i, m in enumerate(loaded):
                lg = m.logits(ids_t)
                if lg.dim() == 3:
                    lg = lg[0]
                lg_sel = lg.index_select(0, q_ix).float()
                del lg
                lps_k = torch.empty((nT, y_sel.shape[0]), device=device, dtype=torch.float32)
                for ti, itv in enumerate(inv_tau_grid):
                    lg_t = lg_sel if abs(itv - 1.0) < 1e-6 else (lg_sel * itv)
                    lp_t = F.log_softmax(lg_t, dim=-1).gather(1, y_sel.unsqueeze(1)).squeeze(1)
                    lps_k[ti] = lp_t
                    indiv_nll[k_i, ti] += float((-lp_t.sum()).item())
                member_lps.append(lps_k)
                del lg_sel

            tgt_g = nll_f1 if fld == 1 else nll_f0
            lw_u = log_w_t.unsqueeze(-1)
            for tc_i, t_tup in enumerate(t_combos):
                lp_stack = torch.stack([member_lps[k_i][t_tup[k_i]] for k_i in range(K)], dim=0)
                mix = torch.logsumexp(lp_stack.unsqueeze(0) + lw_u, dim=1)
                tgt_g[:, tc_i] += (-mix.sum(dim=1)).to(torch.float64)

    if use_dist:
        dist.all_reduce(nll_f0, op=dist.ReduceOp.SUM)
        dist.all_reduce(nll_f1, op=dist.ReduceOp.SUM)
        dist.all_reduce(indiv_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_f, op=dist.ReduceOp.SUM)

    b0 = float(bytes_f[0].item())
    b1 = float(bytes_f[1].item())
    tot_b = max(1.0, b0 + b1)
    nll_tot = nll_f0 + nll_f1
    bpb_tot = (nll_tot / (tot_b * ln2)).cpu().numpy()
    eq_bpb = float(bpb_tot[eq_wi, eq_tc_i])
    indiv_bpbs = [float((indiv_nll[k_i, t1_i] / (tot_b * ln2)).item()) for k_i in range(K)]

    if (b0 + b1) <= 0.0:
        w_best = [1.0 / K] * K
        it_best = [1.0] * K
        cur_bpb = 0.0
        s1_gain = 0.0
        s1_accepted = False
    elif use_oos and b0 > 0.0 and b1 > 0.0:
        # True 2-fold OOF: fit on fold0 -> eval on fold1, fit on fold1 -> eval on fold0
        nll0_np = nll_f0.cpu().numpy()
        nll1_np = nll_f1.cpu().numpy()
        i0 = np.unravel_index(int(np.argmin(nll0_np)), nll0_np.shape)
        i1 = np.unravel_index(int(np.argmin(nll1_np)), nll1_np.shape)
        oof_nll = float(nll1_np[i0] + nll0_np[i1])
        oof_bpb = oof_nll / (tot_b * ln2)
        s1_gain = eq_bpb - oof_bpb
        s1_accepted = (s1_gain >= 1e-4)
        best_flat = int(np.argmin(bpb_tot))
        bi, btc = np.unravel_index(best_flat, bpb_tot.shape)
        if s1_accepted:
            w_best = [float(x) for x in w_grid[bi]]
            it_best = [float(inv_tau_grid[ti]) for ti in t_combos[btc]]
            cur_bpb = float(bpb_tot[bi, btc])
        else:
            w_best = [float(x) for x in w_grid[eq_wi]]
            it_best = [1.0] * K
            cur_bpb = eq_bpb
    else:
        best_flat = int(np.argmin(bpb_tot))
        bi, btc = np.unravel_index(best_flat, bpb_tot.shape)
        w_best = [float(x) for x in w_grid[bi]]
        it_best = [float(inv_tau_grid[ti]) for ti in t_combos[btc]]
        cur_bpb = float(bpb_tot[bi, btc])
        s1_gain = eq_bpb - cur_bpb
        s1_accepted = True

    # ------------------------------------------------------------------
    # Stage 2: Exact Hybrid Linear + PoE (`beta_geo`) (2-fold OOF)
    # ------------------------------------------------------------------
    beta_grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0)
    nB = len(beta_grid)
    best_beta_geo = 0.0
    s2_info = {"accepted": False, "beta_geo": 0.0}
    if K >= 2 and (b0 + b1) > 0.0 and sum(1 for x in w_best if x > 1e-7) >= 2:
        b_f0 = torch.zeros((nB,), device=device, dtype=torch.float64)
        b_f1 = torch.zeros((nB,), device=device, dtype=torch.float64)
        for idx, (d, fld) in enumerate(zip(val_eval_docs, folds)):
            if (idx % world) != rank:
                continue
            for arr, q_pos_np in _iter_doc_windows(d, toks, cats_mmap, offs, ctx, eos_id):
                q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long).unsqueeze(0)
                y_sel = ids_t[0].index_select(0, q_ix + 1)

                acc_lin = None
                acc_geo = None
                for m, wk, itk in zip(loaded, w_best, it_best):
                    if wk <= 1e-8:
                        continue
                    lg = m.logits(ids_t)
                    if lg.dim() == 3:
                        lg = lg[0]
                    lg_sel = lg.index_select(0, q_ix).float()
                    del lg
                    if abs(itk - 1.0) > 1e-6:
                        lg_sel.mul_(itk)
                    lp_raw = F.log_softmax(lg_sel, dim=-1)
                    del lg_sel
                    lp_w = lp_raw + math.log(wk)
                    acc_lin = lp_w if acc_lin is None else torch.logaddexp(acc_lin, lp_w)
                    del lp_w
                    lp_g = lp_raw.mul_(wk)
                    acc_geo = lp_g if acc_geo is None else acc_geo.add_(lp_g)
                lp_geo = F.log_softmax(acc_geo, dim=-1)
                del acc_geo
                lin_t = acc_lin.gather(1, y_sel.unsqueeze(1)).squeeze(1)
                geo_t = lp_geo.gather(1, y_sel.unsqueeze(1)).squeeze(1)
                del acc_lin, lp_geo

                tgt_b = b_f1 if fld == 1 else b_f0
                for bi_g, bg in enumerate(beta_grid):
                    if bg <= 1e-7:
                        lp_mix = lin_t
                    elif bg >= 1.0 - 1e-7:
                        lp_mix = geo_t
                    else:
                        lp_mix = torch.logaddexp(lin_t + math.log(1.0 - bg), geo_t + math.log(bg))
                    tgt_b[bi_g] += float((-lp_mix.sum()).item())

        if use_dist:
            dist.all_reduce(b_f0, op=dist.ReduceOp.SUM)
            dist.all_reduce(b_f1, op=dist.ReduceOp.SUM)

        b_tot_np = ((b_f0 + b_f1) / (tot_b * ln2)).cpu().numpy()
        if use_oos and b0 > 0.0 and b1 > 0.0:
            bf0 = (b_f0 / (b0 * ln2)).cpu().numpy()
            bf1 = (b_f1 / (b1 * ln2)).cpu().numpy()
            i0 = int(np.argmin(bf0))
            i1 = int(np.argmin(bf1))
            oof_bpb_s2 = float((b_f1[i0].item() + b_f0[i1].item()) / (tot_b * ln2))
            lin_bpb_s2 = float(b_tot_np[0])
            s2_gain = lin_bpb_s2 - oof_bpb_s2
            best_i = int(np.argmin(b_tot_np))
            if best_i > 0 and s2_gain >= 5e-5 and bf0[best_i] < bf0[0] and bf1[best_i] < bf1[0]:
                best_beta_geo = float(beta_grid[best_i])
                cur_bpb = float(b_tot_np[best_i])
                s2_info = {
                    "accepted": True, "beta_geo": best_beta_geo,
                    "lin_bpb": round(lin_bpb_s2, 6), "oof_bpb": round(oof_bpb_s2, 6),
                    "oof_gain": round(s2_gain, 6), "tot_bpb": round(cur_bpb, 6),
                }
            else:
                s2_info = {
                    "accepted": False, "beta_geo": 0.0, "cand_beta": float(beta_grid[best_i]),
                    "lin_bpb": round(lin_bpb_s2, 6), "oof_gain": round(s2_gain, 6),
                }
        else:
            best_i = int(np.argmin(b_tot_np))
            if best_i > 0 and (b_tot_np[0] - b_tot_np[best_i]) >= 5e-5:
                best_beta_geo = float(beta_grid[best_i])
                cur_bpb = float(b_tot_np[best_i])
                s2_info = {"accepted": True, "beta_geo": best_beta_geo, "tot_bpb": round(cur_bpb, 6)}

    # ------------------------------------------------------------------
    # Stage 3: Streaming 2-fold repo-disjoint OOF `id_inv_tau` + `eb_resbias`
    # with rank-invariant per-repo effective count capping (`rcap = 8.0`)
    # and strict both-fold OOF consistency gating.
    # ------------------------------------------------------------------
    cal_tensors = {}
    s3_info = {"enabled": bool(enable_stage3), "id_inv_tau_accepted": False, "eb_resbias_accepted": False}
    if enable_stage3 and use_oos and b0 > 0.0 and b1 > 0.0:
        # Group calibration docs by (repo, fold) so every repo executes on a single rank
        # and per-repo effective count capping (`rcap = 8.0`) is bit-exact across 1..N ranks.
        rcap = 8.0
        repo_groups = []
        repo_to_gi = {}
        for d, fld in zip(val_eval_docs, folds):
            rkey = (doc_repos[d] if d < len(doc_repos) and doc_repos[d] else f"__doc_{d}", int(fld))
            gi = repo_to_gi.get(rkey)
            if gi is None:
                gi = len(repo_groups)
                repo_to_gi[rkey] = gi
                repo_groups.append((rkey[1], [d]))
            else:
                repo_groups[gi][1].append(d)

        # Pass A: accumulate per-repo capped sufficient stats for `id_inv_tau` and `eb_resbias`.
        id_grad = torch.zeros((2, V), device=device, dtype=torch.float64)
        id_hess = torch.zeros((2, V), device=device, dtype=torch.float64)
        id_cnt = torch.zeros((2, V), device=device, dtype=torch.float64)
        eb_emp = torch.zeros((2, V), device=device, dtype=torch.float64)
        eb_exp = torch.zeros((2, V), device=device, dtype=torch.float64)
        s3_base_nll = torch.zeros((2,), device=device, dtype=torch.float64)

        r_g = torch.zeros((V,), device=device, dtype=torch.float64)
        r_h = torch.zeros((V,), device=device, dtype=torch.float64)
        r_c = torch.zeros((V,), device=device, dtype=torch.float64)
        r_emp = torch.zeros((V,), device=device, dtype=torch.float64)
        r_exp = torch.zeros((V,), device=device, dtype=torch.float64)

        for gi, (fld, r_docs) in enumerate(repo_groups):
            if (gi % world) != rank:
                continue
            r_g.zero_(); r_h.zero_(); r_c.zero_(); r_emp.zero_(); r_exp.zero_()
            for d in r_docs:
                for arr, q_pos_np in _iter_doc_windows(d, toks, cats_mmap, offs, ctx, eos_id):
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long).unsqueeze(0)
                    x_prev = ids_t[0].index_select(0, q_ix).clamp(0, V - 1)
                    y_sel = ids_t[0].index_select(0, q_ix + 1).clamp(0, V - 1)

                    lp = _blend_selected_rows(loaded, ids_t, q_ix, w_best, it_best, best_beta_geo)  # [M, V]
                    p = lp.exp()
                    lp_y = lp.gather(1, y_sel.unsqueeze(1)).squeeze(1)
                    s3_base_nll[fld] += float((-lp_y.sum()).item())

                    ep1 = (p * lp).sum(dim=-1)
                    ep2 = (p * (lp * lp)).sum(dim=-1)
                    g_row = (ep1 - lp_y).to(torch.float64)
                    h_row = (ep2 - ep1 * ep1).clamp_min(0.0).to(torch.float64)
                    ones_row = torch.ones_like(g_row)
                    r_g.index_add_(0, x_prev, g_row)
                    r_h.index_add_(0, x_prev, h_row)
                    r_c.index_add_(0, x_prev, ones_row)

                    r_emp.index_add_(0, y_sel, ones_row)
                    r_exp.add_(p.sum(dim=0).to(torch.float64))
                    del lp, p

            # Per-(repo, token) effective count cap (`rcap = 8.0`) prevents single-repo dominance.
            sc_id = (rcap / r_c.clamp_min(1e-12)).clamp_max(1.0)
            id_grad[fld].add_(r_g * sc_id)
            id_hess[fld].add_(r_h * sc_id)
            id_cnt[fld].add_(r_c * sc_id)
            sc_eb = (rcap / torch.maximum(r_emp, r_exp).clamp_min(1e-12)).clamp_max(1.0)
            eb_emp[fld].add_(r_emp * sc_eb)
            eb_exp[fld].add_(r_exp * sc_eb)

        del r_g, r_h, r_c, r_emp, r_exp

        if use_dist:
            for t_red in (id_grad, id_hess, id_cnt, eb_emp, eb_exp, s3_base_nll):
                dist.all_reduce(t_red, op=dist.ReduceOp.SUM)

        def _fit_id_tau(g_vec, h_vec, c_vec, prior_h: float = 40.0):
            # Damped Newton step with empirical-Bayes prior towards 1.0
            delta = -g_vec / (h_vec + prior_h)
            tau = (1.0 + delta).clamp(0.84, 1.16)
            tau = torch.where(c_vec >= 8.0, tau, torch.ones_like(tau))
            return tau.to(torch.float32)

        def _fit_eb_bias(emp_vec, exp_vec, prior_n: float = 30.0):
            ratio = (emp_vec + prior_n) / (exp_vec + prior_n)
            b = torch.log(ratio.clamp_min(1e-6)).clamp(-0.65, 0.65)
            b = b - b.mean()
            return b.to(torch.float32)

        tau_f0 = _fit_id_tau(id_grad[0], id_hess[0], id_cnt[0])
        tau_f1 = _fit_id_tau(id_grad[1], id_hess[1], id_cnt[1])
        eb_f0 = _fit_eb_bias(eb_emp[0], eb_exp[0])
        eb_f1 = _fit_eb_bias(eb_emp[1], eb_exp[1])

        # Pass B: exact 2-fold OOF evaluation of [tau_only, eb_only, tau+eb] tracked per fold
        oof_nll_s3 = torch.zeros((2, 3), device=device, dtype=torch.float64)
        for gi, (fld, r_docs) in enumerate(repo_groups):
            if (gi % world) != rank:
                continue
            tau_eval = tau_f0 if fld == 1 else tau_f1
            eb_eval = eb_f0 if fld == 1 else eb_f1
            for d in r_docs:
                for arr, q_pos_np in _iter_doc_windows(d, toks, cats_mmap, offs, ctx, eos_id):
                    q_ix = torch.from_numpy(q_pos_np).to(device=device, dtype=torch.long)
                    ids_t = torch.from_numpy(arr).to(device=device, dtype=torch.long).unsqueeze(0)
                    x_prev = ids_t[0].index_select(0, q_ix).clamp(0, V - 1)
                    y_sel = ids_t[0].index_select(0, q_ix + 1).clamp(0, V - 1)

                    lp = _blend_selected_rows(loaded, ids_t, q_ix, w_best, it_best, best_beta_geo)
                    t_row = tau_eval.index_select(0, x_prev).unsqueeze(-1)
                    lp_tau = lp * t_row
                    nll_tau = F.cross_entropy(lp_tau, y_sel, reduction="sum")
                    nll_eb = F.cross_entropy(lp + eb_eval.unsqueeze(0), y_sel, reduction="sum")
                    nll_both = F.cross_entropy(lp_tau + eb_eval.unsqueeze(0), y_sel, reduction="sum")
                    oof_nll_s3[fld, 0] += float(nll_tau.item())
                    oof_nll_s3[fld, 1] += float(nll_eb.item())
                    oof_nll_s3[fld, 2] += float(nll_both.item())
                    del lp, lp_tau

        if use_dist:
            dist.all_reduce(oof_nll_s3, op=dist.ReduceOp.SUM)

        base_f0 = float(s3_base_nll[0].item())
        base_f1 = float(s3_base_nll[1].item())
        base_bpb_s3 = float((base_f0 + base_f1) / (tot_b * ln2))
        bpb_tau = float(oof_nll_s3[:, 0].sum().item() / (tot_b * ln2))
        bpb_eb = float(oof_nll_s3[:, 1].sum().item() / (tot_b * ln2))
        bpb_both = float(oof_nll_s3[:, 2].sum().item() / (tot_b * ln2))
        cands = [
            ("none", base_bpb_s3, False, False, True),
            ("id_tau", bpb_tau, True, False, bool(oof_nll_s3[0, 0].item() < base_f0 and oof_nll_s3[1, 0].item() < base_f1)),
            ("eb_bias", bpb_eb, False, True, bool(oof_nll_s3[0, 1].item() < base_f0 and oof_nll_s3[1, 1].item() < base_f1)),
            ("both", bpb_both, True, True, bool(oof_nll_s3[0, 2].item() < base_f0 and oof_nll_s3[1, 2].item() < base_f1)),
        ]
        elig_cands = [c for c in cands if c[4]]
        best_name, best_s3_bpb, use_tau, use_eb, _ = min(elig_cands, key=lambda x: x[1])
        s3_gain = base_bpb_s3 - best_s3_bpb
        if s3_gain >= 1e-4 and best_name != "none":
            if use_tau:
                cal_tensors["id_inv_tau"] = _fit_id_tau(id_grad.sum(0), id_hess.sum(0), id_cnt.sum(0)).cpu()
            if use_eb:
                cal_tensors["eb_resbias"] = _fit_eb_bias(eb_emp.sum(0), eb_exp.sum(0)).cpu()
            cur_bpb = best_s3_bpb
        else:
            use_tau = False
            use_eb = False
        s3_info = {
            "enabled": True,
            "rcap": rcap,
            "base_bpb": round(base_bpb_s3, 6),
            "oof_tau_bpb": round(bpb_tau, 6),
            "oof_eb_bpb": round(bpb_eb, 6),
            "oof_both_bpb": round(bpb_both, 6),
            "selected": best_name if (s3_gain >= 1e-4 and best_name != "none") else "none",
            "oof_gain": round(s3_gain, 6),
            "id_inv_tau_accepted": bool(use_tau),
            "eb_resbias_accepted": bool(use_eb),
        }

    del loaded
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "calibrated": True,
        "weights": [round(x, 6) for x in w_best],
        "inv_taus": [round(x, 6) for x in it_best],
        "temps": [round(1.0 / x, 6) for x in it_best],
        "beta_geo": round(best_beta_geo, 4),
        "indiv_bpbs": [round(x, 6) for x in indiv_bpbs],
        "eq_bpb": round(eq_bpb, 6),
        "final_bpb": round(cur_bpb, 6),
        "ens_gain_vs_best_member": round(min(indiv_bpbs) - cur_bpb, 6),
        "stage1_accepted": bool(s1_accepted),
        "stage1_oof_gain": round(s1_gain, 6),
        "stage2": s2_info,
        "stage3": s3_info,
        "val_bytes": int(round(tot_b)),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        if cal_tensors:
            torch.save(cal_tensors, os.path.join(out_dir, "cal.pt"))
        print(
            f"[ens_cal] indiv={summary['indiv_bpbs']} eq={summary['eq_bpb']:.6f} -> final={summary['final_bpb']:.6f} "
            f"(gain={summary['ens_gain_vs_best_member']:+.6f}) w={summary['weights']} inv_tau={summary['inv_taus']} "
            f"beta_geo={summary['beta_geo']} s3={s3_info.get('selected', 'off')} ({summary['wall_s']}s)",
            flush=True,
        )
    return summary, cal_tensors
