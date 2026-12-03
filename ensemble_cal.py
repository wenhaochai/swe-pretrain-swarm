"""Pure-Static Cross-Family Ensemble Joint Calibration & Evaluation (`sr-35/exp17`).

Strictly repo-disjoint 2-fold OOF CV on held-out `val_sel_docs` (0 overlap with train & extra/):
  Stage 1: Exact probability-mixture simplex weights `w_0..w_{K-1}` + per-member `inv_tau_k`
           via `< 5 MiB` scalar true-class log-prob grids (zero `[K, N, V]` VRAM blowup).
  Stage 2: Streaming post-blend static `EB_resbias` + strictly-causal `id_inv_tau[ids[t]]`
           gated by strict `>= 1e-4` BPB 2-fold OOF CV improvement.
"""
import math
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import data_utils as DU
import model as ENS_M


def _enumerate_windows(doc_slices, seq_len: int, doc_folds=None):
    stride = max(1, seq_len // 2)
    wins = []
    for d_idx, (toks_d, cats_d) in enumerate(doc_slices):
        f_id = int(doc_folds[d_idx]) if doc_folds is not None else 0
        n = len(toks_d)
        if n <= 1:
            continue
        start = 0
        prev = 0
        while start < n:
            end = min(n, start + seq_len)
            T_w = end - start
            lo_pos = max(1, prev - start)
            if lo_pos < T_w:
                wins.append((T_w, start, prev, toks_d[start:end], cats_d[start:end], f_id))
            prev = end
            if end >= n:
                break
            start += stride
    wins.sort(key=lambda x: -x[0])
    return wins


def _extract_args_positions(w_toks, w_cats, lo_pos: int, eos_id: int, device):
    T_w = len(w_toks)
    ids_1d = torch.from_numpy(np.asarray(w_toks, dtype=np.int64)).to(device=device, dtype=torch.long)
    cats_t = torch.from_numpy(np.asarray(w_cats[lo_pos:T_w], dtype=np.int64)).to(device=device, dtype=torch.long)
    tgt_all = ids_1d[lo_pos:T_w]
    inp_prev = ids_1d[lo_pos - 1 : T_w - 1]
    valid = (inp_prev != eos_id) & (tgt_all != eos_id)
    idx_a = torch.nonzero(valid & ((cats_t == 6) | (cats_t == 7)), as_tuple=False).squeeze(-1)
    return ids_1d, idx_a, tgt_all, inp_prev


@torch.no_grad()
def eval_ensemble_docs_bpb(
    ens_m,
    doc_slices,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
):
    """Evaluate calibrated pure-static `_EnsembleM` on held-out docs (8-rank DDP doc-parallel)."""
    stats = torch.zeros(6, dtype=torch.float64, device=device)  # [a_nll, a_b, s_nll, s_b, c_nll, c_b]
    wins = _enumerate_windows(doc_slices, seq_len)
    for T_w, start, prev, w_toks, w_cats, _ in wins[rank :: max(1, world)]:
        lo_pos = max(1, prev - start)
        ids_1d = torch.from_numpy(np.asarray(w_toks, dtype=np.int64)).to(device=device, dtype=torch.long)
        cats_t = torch.from_numpy(np.asarray(w_cats[lo_pos:T_w], dtype=np.int64)).to(device=device, dtype=torch.long)
        tgt_all = ids_1d[lo_pos:T_w]
        inp_prev = ids_1d[lo_pos - 1 : T_w - 1]
        valid = (inp_prev != eos_id) & (tgt_all != eos_id)
        idx_a = torch.nonzero(valid & ((cats_t == 6) | (cats_t == 7)), as_tuple=False).squeeze(-1)
        if idx_a.numel() == 0:
            continue
        lg_full = ens_m.logits(ids_1d.view(1, T_w))[0]
        lg_a = lg_full[lo_pos - 1 : T_w - 1].index_select(0, idx_a).float()
        tgt_a = tgt_all.index_select(0, idx_a)
        cat_a = cats_t.index_select(0, idx_a)
        nll = F.cross_entropy(lg_a, tgt_a, reduction="none").to(torch.float64)
        bts = pb_lens_gpu.index_select(0, tgt_a).to(torch.float64)
        stats[0] += nll.sum()
        stats[1] += bts.sum()
        ms = (cat_a == 6)
        mc = (cat_a == 7)
        if ms.any():
            stats[2] += nll[ms].sum()
            stats[3] += bts[ms].sum()
        if mc.any():
            stats[4] += nll[mc].sum()
            stats[5] += bts[mc].sum()

    if use_ddp and world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    s = stats.cpu().tolist()
    inv_ln2 = 1.0 / math.log(2.0)
    return {
        "args_bpb": (s[0] * inv_ln2 / max(1.0, s[1])) if s[1] > 0 else float("nan"),
        "synth_bpb": (s[2] * inv_ln2 / max(1.0, s[3])) if s[3] > 0 else float("nan"),
        "copy_bpb": (s[4] * inv_ln2 / max(1.0, s[5])) if s[5] > 0 else float("nan"),
        "args_bytes": s[1],
    }


@torch.no_grad()
def fit_ensemble_post_cal(
    member_specs,
    out_dir: str,
    tok,
    val_sel_docs,
    val_sel_rids,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    do_eb_resbias: bool = True,
    do_id_temp: bool = True,
):
    """Fit exact 2-fold repo-disjoint OOF simplex weights, per-member inv_taus, and post-blend EB + ID_temp."""
    K = len(member_specs)
    V = int(tok.vocab_size)
    inv_tau_grid = [0.90, 0.95, 0.98, 1.00, 1.02, 1.05, 1.10]
    G_t = len(inv_tau_grid)
    idx_one = inv_tau_grid.index(1.00)

    uniq_r = sorted(set(int(r) for r in val_sel_rids))
    fold0_r = set(uniq_r[::2])
    doc_folds = [0 if int(r) in fold0_r else 1 for r in val_sel_rids]
    has_2fold = (len(uniq_r) >= 2) and (0 in doc_folds) and (1 in doc_folds)

    ink_mod = ENS_M._load_sibling("inkling_model")
    mhg_mod = None
    members = []
    for sp in member_specs:
        mdir = os.path.join(out_dir, sp["subdir"])
        if sp["arch"] == "inkling":
            members.append(ink_mod.load(mdir, device, tok=tok))
        else:
            if mhg_mod is None:
                mhg_mod = ENS_M._load_sibling("mhgau_model")
            members.append(mhg_mod.load(mdir, device, tok=tok))

    # Stage 1: Collect exact scalar true-class log-probs `[K, G_t, N_loc]` on rank's windows (< 5 MiB)
    wins = _enumerate_windows(val_sel_docs, seq_len, doc_folds=doc_folds)
    lp_chunks = [[] for _ in range(K)]
    fold_chunks = []
    byte_chunks = []

    for T_w, start, prev, w_toks, w_cats, f_id in wins[rank :: max(1, world)]:
        lo_pos = max(1, prev - start)
        ids_1d, idx_a, tgt_all, _ = _extract_args_positions(w_toks, w_cats, lo_pos, eos_id, device)
        if idx_a.numel() == 0:
            continue
        tgt_a = tgt_all.index_select(0, idx_a)
        bts_a = pb_lens_gpu.index_select(0, tgt_a).to(torch.float32)
        na = int(tgt_a.numel())
        fold_chunks.append(torch.full((na,), int(f_id), dtype=torch.uint8, device="cpu"))
        byte_chunks.append(bts_a.cpu())

        ids_2d = ids_1d.view(1, T_w)
        for k, m in enumerate(members):
            lg_a = m.logits(ids_2d)[0][lo_pos - 1 : T_w - 1].index_select(0, idx_a).float()
            mat = torch.empty((G_t, na), dtype=torch.float32, device="cpu")
            for gi, itau in enumerate(inv_tau_grid):
                # True-class log_prob = -CE(lg * itau, tgt_a)
                mat[gi] = (-F.cross_entropy(lg_a * itau, tgt_a, reduction="none")).cpu()
            lp_chunks[k].append(mat)
            del lg_a

    # Gather compact scalar arrays on rank 0 for exact 2-fold OOF simplex + inv_tau search
    if len(fold_chunks) > 0:
        loc_lps = torch.stack([torch.cat(lp_chunks[k], dim=1) for k in range(K)], dim=0).numpy()  # [K, G_t, N_loc]
        loc_folds = torch.cat(fold_chunks, dim=0).numpy()
        loc_bytes = torch.cat(byte_chunks, dim=0).numpy()
    else:
        loc_lps = np.zeros((K, G_t, 0), dtype=np.float32)
        loc_folds = np.zeros((0,), dtype=np.uint8)
        loc_bytes = np.zeros((0,), dtype=np.float32)

    if use_ddp and world > 1:
        gathered = [None for _ in range(world)] if rank == 0 else None
        dist.gather_object((loc_lps, loc_folds, loc_bytes), gathered, dst=0)
    else:
        gathered = [(loc_lps, loc_folds, loc_bytes)]

    weights = [1.0 / K] * K
    inv_taus = [1.0] * K
    stage1_info = {"member_raw_bpbs": [], "uniform_bpb": float("nan"), "opt_oof_bpb": float("nan")}

    if rank == 0:
        all_lps = np.concatenate([g[0] for g in gathered if g[0].shape[2] > 0], axis=2) if any(g[0].shape[2] > 0 for g in gathered) else np.zeros((K, G_t, 0), dtype=np.float32)
        all_folds = np.concatenate([g[1] for g in gathered if g[1].shape[0] > 0], axis=0) if any(g[1].shape[0] > 0 for g in gathered) else np.zeros((0,), dtype=np.uint8)
        all_bytes = np.concatenate([g[2] for g in gathered if g[2].shape[0] > 0], axis=0) if any(g[2].shape[0] > 0 for g in gathered) else np.zeros((0,), dtype=np.float32)
        tot_b = float(all_bytes.sum())
        inv_ln2 = 1.0 / math.log(2.0)

        if tot_b > 0.0:
            lps_t = torch.from_numpy(all_lps)  # [K, G_t, N]
            folds_t = torch.from_numpy(all_folds)
            member_bpbs = [float((-lps_t[k, idx_one]).double().sum().item()) * inv_ln2 / tot_b for k in range(K)]
            stage1_info["member_raw_bpbs"] = [round(x, 6) for x in member_bpbs]

            def _mix_nll(w_vec, itau_idxs, mask=None):
                acc = None
                for k in range(K):
                    lp_k = lps_t[k, itau_idxs[k]] if mask is None else lps_t[k, itau_idxs[k]][mask]
                    term = lp_k + math.log(max(1e-6, float(w_vec[k])))
                    acc = term if acc is None else torch.logaddexp(acc, term)
                return float((-acc).double().sum().item())

            unif_w = [1.0 / K] * K
            unif_it = [idx_one] * K
            unif_bpb = _mix_nll(unif_w, unif_it) * inv_ln2 / tot_b
            stage1_info["uniform_bpb"] = round(unif_bpb, 6)

            # Candidate simplex grid (with >= 0.05 floor per member so cross-family diversity is preserved)
            w_cands = []
            if K == 1:
                w_cands = [[1.0]]
            elif K == 2:
                for w0 in np.linspace(0.10, 0.90, 33):
                    w_cands.append([float(w0), float(1.0 - w0)])
            elif K == 3:
                for w0 in np.linspace(0.10, 0.70, 13):
                    for w1 in np.linspace(0.10, 0.80 - w0, 13):
                        w2 = 1.0 - w0 - w1
                        if w2 >= 0.10 - 1e-6:
                            w_cands.append([float(w0), float(w1), float(max(0.10, w2))])
            else:
                w_cands = [unif_w]

            def _fit_on_mask(mask):
                best_w = list(unif_w)
                best_it = list(unif_it)
                best_v = _mix_nll(best_w, best_it, mask)
                # 2 rounds of alternating simplex + per-member inv_tau coordinate descent
                for _ in range(2):
                    for wc in w_cands:
                        v = _mix_nll(wc, best_it, mask)
                        if v < best_v:
                            best_v = v
                            best_w = list(wc)
                    for k in range(K):
                        for gi in range(G_t):
                            cand_it = list(best_it)
                            cand_it[k] = gi
                            v = _mix_nll(best_w, cand_it, mask)
                            if v < best_v:
                                best_v = v
                                best_it = cand_it
                return best_w, best_it

            if has_2fold:
                m0 = (folds_t == 0)
                m1 = (folds_t == 1)
                w_f0, it_f0 = _fit_on_mask(m0)
                w_f1, it_f1 = _fit_on_mask(m1)
                oof_nll = _mix_nll(w_f0, it_f0, m1) + _mix_nll(w_f1, it_f1, m0)
                oof_bpb = oof_nll * inv_ln2 / tot_b
                stage1_info["opt_oof_bpb"] = round(oof_bpb, 6)
                if oof_bpb < unif_bpb - 5e-5:
                    w_full, it_full = _fit_on_mask(None)
                    weights = [round(float(x), 6) for x in w_full]
                    inv_taus = [float(inv_tau_grid[gi]) for gi in it_full]
                else:
                    weights = list(unif_w)
                    inv_taus = [1.0] * K
            else:
                w_full, it_full = _fit_on_mask(None)
                weights = [round(float(x), 6) for x in w_full]
                inv_taus = [float(inv_tau_grid[gi]) for gi in it_full]
                stage1_info["opt_oof_bpb"] = round(_mix_nll(weights, it_full) * inv_ln2 / tot_b, 6)

    if use_ddp and world > 1:
        bcast = [weights, inv_taus, stage1_info] if rank == 0 else [None, None, None]
        dist.broadcast_object_list(bcast, src=0)
        weights, inv_taus, stage1_info = bcast

    # Stage 2: Streaming 2-fold OOF CV post-blend static EB_resbias + strictly-causal ID_temp
    ens_base = ENS_M._EnsembleM(
        members=members, weights=weights, member_inv_taus=inv_taus,
        tok=tok, device=device, context=seq_len,
    )
    eb_resbias = None
    id_inv_tau = None
    stage2_info = {
        "eb_applied": False, "eb_cfg": None, "eb_cv_delta": 0.0,
        "id_applied": False, "id_cfg": None, "id_cv_delta": 0.0, "id_n_overrides": 0,
    }

    if has_2fold and (do_eb_resbias or do_id_temp):
        tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)
        n_emp_f = torch.zeros((2, V), dtype=torch.float64, device=device)
        n_mod_f = torch.zeros((2, V), dtype=torch.float64, device=device)
        n_cnt_f = torch.zeros(2, dtype=torch.float64, device=device)

        # Pass 2a: collect EB counts `[2, V]` (128 KiB)
        for T_w, start, prev, w_toks, w_cats, f_id in wins[rank :: max(1, world)]:
            lo_pos = max(1, prev - start)
            ids_1d, idx_a, tgt_all, _ = _extract_args_positions(w_toks, w_cats, lo_pos, eos_id, device)
            if idx_a.numel() == 0:
                continue
            tgt_a = tgt_all.index_select(0, idx_a)
            tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
            if do_eb_resbias:
                lp_a = ens_base.logits(ids_1d.view(1, T_w))[0][lo_pos - 1 : T_w - 1].index_select(0, idx_a).float()
                pr = F.softmax(lp_a, dim=-1)
                n_cnt_f[f_id] += float(tgt_a.numel())
                n_emp_f[f_id] += torch.bincount(tgt_a, minlength=V).to(torch.float64)
                n_mod_f[f_id] += pr.sum(dim=0, dtype=torch.float64)
                del lp_a, pr

        if use_ddp and world > 1:
            dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_emp_f, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_mod_f, op=dist.ReduceOp.SUM)
            dist.all_reduce(n_cnt_f, op=dist.ReduceOp.SUM)

        tb = float(tot_bytes[0].item())
        inv_ln2 = 1.0 / math.log(2.0)

        if do_eb_resbias and tb > 0.0 and float(n_cnt_f[0].item()) > 0.0 and float(n_cnt_f[1].item()) > 0.0:
            kappas = (20.0, 60.0, 150.0, 400.0)
            gammas = (0.0, 0.10, 0.25, 0.45, 0.70, 1.00)

            def _eb_db(ne, nm, N_tot, kappa):
                p_mod = (nm / max(1.0, N_tot)).clamp_min(1e-9)
                prior = float(kappa) * p_mod
                return (torch.log((ne + prior).clamp_min(1e-9)) - torch.log((nm + prior).clamp_min(1e-9))).clamp(-1.5, 1.5).float()

            db_pair = [
                (_eb_db(n_emp_f[0], n_mod_f[0], float(n_cnt_f[0].item()), kp),
                 _eb_db(n_emp_f[1], n_mod_f[1], float(n_cnt_f[1].item()), kp))
                for kp in kappas
            ]
            cv_nll = torch.zeros((len(kappas), len(gammas)), dtype=torch.float64, device=device)
            for T_w, start, prev, w_toks, w_cats, f_id in wins[rank :: max(1, world)]:
                lo_pos = max(1, prev - start)
                ids_1d, idx_a, tgt_all, _ = _extract_args_positions(w_toks, w_cats, lo_pos, eos_id, device)
                if idx_a.numel() == 0:
                    continue
                tgt_a = tgt_all.index_select(0, idx_a)
                lp_a = ens_base.logits(ids_1d.view(1, T_w))[0][lo_pos - 1 : T_w - 1].index_select(0, idx_a).float()
                for ki in range(len(kappas)):
                    db_other = db_pair[ki][1 - f_id]
                    for gi, gm in enumerate(gammas):
                        if gm == 0.0:
                            if ki == 0:
                                cv_nll[ki, gi] += F.cross_entropy(lp_a, tgt_a, reduction="sum").to(torch.float64)
                        else:
                            cv_nll[ki, gi] += F.cross_entropy(lp_a + gm * db_other, tgt_a, reduction="sum").to(torch.float64)
                del lp_a

            if use_ddp and world > 1:
                dist.all_reduce(cv_nll, op=dist.ReduceOp.SUM)
            cv_cpu = cv_nll.cpu().numpy()
            base_cv = float(cv_cpu[0, 0]) * inv_ln2 / tb
            best_cv = base_cv
            best_kg = (0.0, kappas[0])
            for ki, kp in enumerate(kappas):
                for gi, gm in enumerate(gammas):
                    if gm == 0.0:
                        continue
                    v_bpb = float(cv_cpu[ki, gi]) * inv_ln2 / tb
                    if v_bpb < best_cv:
                        best_cv = v_bpb
                        best_kg = (float(gm), float(kp))
            stage2_info["eb_cv_delta"] = round(best_cv - base_cv, 6)
            if best_kg[0] > 0.0 and (base_cv - best_cv) >= 1e-4:
                eb_resbias = (best_kg[0] * _eb_db(
                    n_emp_f[0] + n_emp_f[1], n_mod_f[0] + n_mod_f[1],
                    float((n_cnt_f[0] + n_cnt_f[1]).item()), best_kg[1],
                )).detach()
                stage2_info["eb_applied"] = True
                stage2_info["eb_cfg"] = {"gamma": best_kg[0], "kappa": best_kg[1]}

        # Pass 2b: Streaming 2-fold OOF strictly-causal per-input-token `id_inv_tau[ids[t]]`
        if do_id_temp and tb > 0.0:
            id_grid = [0.80, 0.86, 0.91, 0.96, 1.00, 1.04, 1.09, 1.15, 1.22]
            g_one = id_grid.index(1.00)
            G_i = len(id_grid)
            id_nll = torch.zeros((2, G_i, V), dtype=torch.float64, device=device)
            id_cnt = torch.zeros((2, V), dtype=torch.float64, device=device)
            glob_nll = torch.zeros((2, G_i), dtype=torch.float64, device=device)

            for T_w, start, prev, w_toks, w_cats, f_id in wins[rank :: max(1, world)]:
                lo_pos = max(1, prev - start)
                ids_1d, idx_a, tgt_all, inp_prev = _extract_args_positions(w_toks, w_cats, lo_pos, eos_id, device)
                if idx_a.numel() == 0:
                    continue
                tgt_a = tgt_all.index_select(0, idx_a)
                prev_a = inp_prev.index_select(0, idx_a)
                lp_a = ens_base.logits(ids_1d.view(1, T_w))[0][lo_pos - 1 : T_w - 1].index_select(0, idx_a).float()
                id_cnt[f_id] += torch.bincount(prev_a, minlength=V).to(torch.float64)
                for gi, g_val in enumerate(id_grid):
                    lg_g = lp_a * g_val
                    if eb_resbias is not None:
                        lg_g = lg_g + eb_resbias
                    nll_tok = F.cross_entropy(lg_g, tgt_a, reduction="none").to(torch.float64)
                    glob_nll[f_id, gi] += nll_tok.sum()
                    id_nll[f_id, gi].scatter_add_(0, prev_a, nll_tok)
                del lp_a

            if use_ddp and world > 1:
                dist.all_reduce(id_nll, op=dist.ReduceOp.SUM)
                dist.all_reduce(id_cnt, op=dist.ReduceOp.SUM)
                dist.all_reduce(glob_nll, op=dist.ReduceOp.SUM)

            n0 = float(id_cnt[0].sum().item())
            n1 = float(id_cnt[1].sum().item())
            if n0 > 0.0 and n1 > 0.0:
                id_nll_c = id_nll.cpu()
                id_cnt_c = id_cnt.cpu()
                gmean = torch.stack([glob_nll[0].cpu() / n0, glob_nll[1].cpu() / n1], dim=0)
                grid_t = torch.tensor(id_grid, dtype=torch.float32)

                def _pick_gi(nll_gv, cnt_v, gm_g, prior_n, min_cnt):
                    eb = nll_gv + float(prior_n) * gm_g[:, None]
                    gi_best = eb.argmin(dim=0)
                    return torch.where(cnt_v >= float(min_cnt), gi_best, torch.full_like(gi_best, g_one))

                base_id_cv = float((glob_nll[0, g_one] + glob_nll[1, g_one]).item()) * inv_ln2 / tb
                best_id_cv = base_id_cv
                best_pm = (64.0, 8)
                ar = torch.arange(V)
                for prior_n in (16.0, 32.0, 64.0, 128.0, 256.0, 512.0):
                    for min_cnt in (8, 16):
                        gi0 = _pick_gi(id_nll_c[0], id_cnt_c[0], gmean[0], prior_n, min_cnt)
                        gi1 = _pick_gi(id_nll_c[1], id_cnt_c[1], gmean[1], prior_n, min_cnt)
                        cv_bpb = float((id_nll_c[1, gi0, ar].sum() + id_nll_c[0, gi1, ar].sum()).item()) * inv_ln2 / tb
                        if cv_bpb < best_id_cv:
                            best_id_cv = cv_bpb
                            best_pm = (float(prior_n), int(min_cnt))

                stage2_info["id_cv_delta"] = round(best_id_cv - base_id_cv, 6)
                if (base_id_cv - best_id_cv) >= 1e-4:
                    prior_s, minc_s = best_pm
                    gmean_full = (glob_nll[0].cpu() + glob_nll[1].cpu()) / (n0 + n1)
                    gi_full = _pick_gi(id_nll_c[0] + id_nll_c[1], id_cnt_c[0] + id_cnt_c[1], gmean_full, prior_s, minc_s)
                    id_inv_tau = grid_t[gi_full].to(device=device, dtype=torch.float32)
                    n_ovr = int((gi_full != g_one).sum().item())
                    stage2_info["id_applied"] = True
                    stage2_info["id_cfg"] = {"prior_n": prior_s, "min_cnt": minc_s}
                    stage2_info["id_n_overrides"] = n_ovr

    cal_info = {**stage1_info, **stage2_info}
    ens_final = ENS_M._EnsembleM(
        members=members, weights=weights, member_inv_taus=inv_taus,
        tok=tok, device=device, context=seq_len,
        eb_resbias=eb_resbias, id_inv_tau=id_inv_tau,
    )
    return ens_final, weights, inv_taus, eb_resbias, id_inv_tau, cal_info
