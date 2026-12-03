"""Pure-static unseen-repo sliding-window evaluation and ensemble convex-weight calibration utilities."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _iter_doc_windows(lo: int, hi: int, T_win: int, stride: int):
    """Yield `(w_lo, w_hi, score_start_rel)` matching 32K/16K sliding-window scoring."""
    L = hi - lo
    if L <= 1:
        return
    if L <= T_win:
        yield lo, hi, 0
        return
    pos = 0
    while pos < L:
        end = min(L, pos + T_win)
        sc_start = 0 if pos == 0 else (T_win - stride)
        yield lo + pos, lo + end, sc_start
        if end >= L:
            break
        pos += stride


def _eval_doc_sliding(
    run_fn,
    toks_np,
    cats_np,
    lo: int,
    hi: int,
    T_win: int,
    stride: int,
    pb_lens: np.ndarray,
    device,
    max_windows: int = 2,
):
    """Score up to `max_windows` sliding windows of a holdout doc with exact tool_args BPB."""
    tot_nll = 0.0
    tot_bytes = 0
    n_w = 0
    for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
        if n_w >= max_windows:
            break
        ids_1d = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
        cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8)
        logits_w, _ = run_fn(ids_1d)
        T = int(ids_1d.numel())
        if T < 2:
            continue
        tgt_cats = cats_w[1:T]
        mask_np = (tgt_cats == 6) | (tgt_cats == 7)
        if sc_start > 0:
            mask_np[: max(0, sc_start - 1)] = False
        if bool(mask_np.any()):
            pos = torch.from_numpy(np.flatnonzero(mask_np)).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
            tot_nll += float((-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
            tot_bytes += int(pb_lens[tgt.detach().cpu().numpy()].sum())
        n_w += 1
    return tot_nll, tot_bytes


def _filter_docs_with_args(doc_ids, cats_np, offs, T_win: int, stride: int, max_windows: int = 3, min_arg_toks: int = 16):
    """Return subset of `doc_ids` that contain at least `min_arg_toks` tool_args tokens in first `max_windows` windows."""
    out = []
    for doc_id in doc_ids:
        lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
        if hi - lo < 4:
            continue
        lim = min(hi, lo + T_win + max(0, max_windows - 1) * stride)
        c = np.asarray(cats_np[lo + 1 : lim], dtype=np.uint8)
        if int(((c == 6) | (c == 7)).sum()) >= min_arg_toks:
            out.append(int(doc_id))
    return out if len(out) >= 2 else [int(d) for d in doc_ids]


def calibrate_ensemble_weights(
    runner,
    ctok,
    toks_np,
    cats_np,
    offs,
    val_doc_ids,
    rank: int = 0,
    world: int = 1,
    smoke_mode: bool = False,
):
    """Grid-search convex log-prob ensemble weights on unseen-repo `val_doc_ids`."""
    n_m = len(runner.models)
    if n_m < 2:
        return [1.0], [1.0], {"enabled": False}
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 32)]
    my_docs = eval_docs[rank::world]

    per_m_lps = [[] for _ in range(n_m)]
    tot_bytes = 0
    with torch.no_grad():
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            nw = 0
            for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
                if nw >= 2:
                    break
                if w_hi - w_lo < 4:
                    continue
                tags = np.asarray(cats_np[w_lo + 1 : w_hi], dtype=np.uint8)
                mask_np = (tags == 6) | (tags == 7)
                if sc_start > 0:
                    mask_np[: max(0, sc_start - 1)] = False
                qi = np.flatnonzero(mask_np)
                if len(qi) == 0:
                    nw += 1
                    continue
                ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
                pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                tgt = ids[pos + 1]
                tot_bytes += int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                for m_idx in range(n_m):
                    out_m = runner._run_one_seq(m_idx, ids)
                    lp_m = F.log_softmax(out_m.index_select(0, pos), dim=-1)
                    tgt_lp = lp_m.gather(1, tgt.unsqueeze(1)).squeeze(1).float()
                    per_m_lps[m_idx].append(tgt_lp)
                    del out_m
                nw += 1

    inv_ln2 = 1.0 / math.log(2.0)
    if n_m == 2:
        w_grid = [0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 1.0]
        scores = torch.zeros((len(w_grid), 2), dtype=torch.float64, device=device)
        if len(per_m_lps[0]) > 0:
            lp0 = torch.cat(per_m_lps[0], dim=0)
            lp1 = torch.cat(per_m_lps[1], dim=0)
            for wi, w0 in enumerate(w_grid):
                w1 = 1.0 - w0
                if w0 <= 0.0:
                    mix_lp = lp1
                elif w1 <= 0.0:
                    mix_lp = lp0
                else:
                    mix_lp = torch.logaddexp(lp0 + math.log(w0), lp1 + math.log(w1))
                scores[wi, 0] = float((-mix_lp).sum().item())
                scores[wi, 1] = float(tot_bytes)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(scores, op=dist.ReduceOp.SUM)
        bpb_m0 = float(scores[-1, 0].item()) / max(1.0, float(scores[-1, 1].item())) * inv_ln2
        bpb_m1 = float(scores[0, 0].item()) / max(1.0, float(scores[0, 1].item())) * inv_ln2
        best_wi = int(torch.argmin(scores[:, 0]).item())
        best_w0 = w_grid[best_wi]
        best_bpb = float(scores[best_wi, 0].item()) / max(1.0, float(scores[best_wi, 1].item())) * inv_ln2
        weights = [best_w0, 1.0 - best_w0]
        if best_w0 == 0.0 or best_w0 == 1.0:
            mid_bpb = float(scores[4, 0].item()) / max(1.0, float(scores[4, 1].item())) * inv_ln2
            if mid_bpb <= best_bpb + 0.0005:
                weights = [0.5, 0.5]
                best_bpb = mid_bpb
        report = {
            "enabled": True,
            "m0_bpb": round(bpb_m0, 6),
            "m1_bpb": round(bpb_m1, 6),
            "ens_bpb": round(best_bpb, 6),
            "gain_vs_best_single": round(min(bpb_m0, bpb_m1) - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "val_bytes": int(scores[0, 1].item()),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, [1.0, 1.0], report

    if n_m == 3:
        grid3 = []
        for i in range(21):
            for j in range(21 - i):
                k = 20 - i - j
                grid3.append((i / 20.0, j / 20.0, k / 20.0))
        scores3 = torch.zeros((len(grid3), 2), dtype=torch.float64, device=device)
        corner_idx = [grid3.index((1.0, 0.0, 0.0)), grid3.index((0.0, 1.0, 0.0)), grid3.index((0.0, 0.0, 1.0))]
        eq_idx = min(range(len(grid3)), key=lambda gi: sum((grid3[gi][m] - (1.0 / 3.0)) ** 2 for m in range(3)))
        if len(per_m_lps[0]) > 0:
            lps = [torch.cat(per_m_lps[m], dim=0) for m in range(3)]
            for gi, wv in enumerate(grid3):
                mix_lp = None
                for m in range(3):
                    if wv[m] > 0.0:
                        term = lps[m] + math.log(wv[m])
                        mix_lp = term if mix_lp is None else torch.logaddexp(mix_lp, term)
                scores3[gi, 0] = float((-mix_lp).sum().item())
                scores3[gi, 1] = float(tot_bytes)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(scores3, op=dist.ReduceOp.SUM)
        denom_b = max(1.0, float(scores3[0, 1].item()))
        single_bpbs = [float(scores3[ci, 0].item()) / denom_b * inv_ln2 for ci in corner_idx]
        best_gi = int(torch.argmin(scores3[:, 0]).item())
        best_bpb = float(scores3[best_gi, 0].item()) / denom_b * inv_ln2
        weights = list(grid3[best_gi])
        if max(weights) >= 0.999:
            eq_bpb = float(scores3[eq_idx, 0].item()) / denom_b * inv_ln2
            if eq_bpb <= best_bpb + 0.0005:
                weights = list(grid3[eq_idx])
                best_bpb = eq_bpb
        report = {
            "enabled": True,
            "m0_bpb": round(single_bpbs[0], 6),
            "m1_bpb": round(single_bpbs[1], 6),
            "m2_bpb": round(single_bpbs[2], 6),
            "ens_bpb": round(best_bpb, 6),
            "gain_vs_best_single": round(min(single_bpbs) - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "val_bytes": int(scores3[0, 1].item()),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, [1.0, 1.0, 1.0], report

    weights = [1.0 / n_m] * n_m
    return weights, [1.0] * n_m, {"enabled": True, "weights": weights}


def _make_repo_disjoint_folds(eval_docs, repo_ids):
    """Partition `eval_docs` into 2 balanced, strictly repo-disjoint folds `{0, 1}`."""
    by_repo = {}
    for d in eval_docs:
        rid = int(repo_ids[d]) if (repo_ids is not None and 0 <= int(d) < len(repo_ids)) else int(d)
        by_repo.setdefault(rid, []).append(int(d))
    if len(by_repo) < 2:
        # Fallback for tiny synthetic fixtures with 1 repo: alternating doc split
        return {int(d): (i & 1) for i, d in enumerate(eval_docs)}
    groups = sorted(by_repo.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    counts = [0, 0]
    doc_fold = {}
    for _rid, docs_r in groups:
        f = 0 if counts[0] <= counts[1] else 1
        for d in docs_r:
            doc_fold[d] = f
        counts[f] += len(docs_r)
    return doc_fold


def _collect_doc_arg_windows(doc_id, toks_np, cats_np, offs, T_win: int, stride: int, max_windows: int = 2):
    """Yield `(w_lo, w_hi, qi)` for each window of `doc_id` that contains at least 1 tool_args target."""
    lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
    nw = 0
    for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
        if nw >= max_windows:
            break
        if w_hi - w_lo < 4:
            continue
        tags = np.asarray(cats_np[w_lo + 1 : w_hi], dtype=np.uint8)
        mask_np = (tags == 6) | (tags == 7)
        if sc_start > 0:
            mask_np[: max(0, sc_start - 1)] = False
        qi = np.flatnonzero(mask_np)
        if len(qi) > 0:
            yield w_lo, w_hi, qi
        nw += 1


def _build_fold_repo_x_counts(eval_docs, doc_fold, repo_ids, toks_np, cats_np, offs, T_win: int, stride: int, max_windows: int = 2):
    """Count `(fold, repo_id, x_in)` occurrences across ALL `eval_docs` deterministically for `rcap` weighting."""
    counts = ({}, {})
    for d in eval_docs:
        f = int(doc_fold[d])
        rid = int(repo_ids[d]) if (repo_ids is not None and 0 <= int(d) < len(repo_ids)) else int(d)
        cf = counts[f]
        for w_lo, w_hi, qi in _collect_doc_arg_windows(d, toks_np, cats_np, offs, T_win, stride, max_windows=max_windows):
            x_in_np = np.asarray(toks_np[w_lo + qi], dtype=np.int64)
            uniq, cnt = np.unique(x_in_np, return_counts=True)
            for u, c in zip(uniq.tolist(), cnt.tolist()):
                k = (rid, int(u))
                cf[k] = cf.get(k, 0) + int(c)
    return counts


def _accum_newton_id_stats_(
    logits_f32: torch.Tensor,
    x_in: torch.Tensor,
    tgt: torch.Tensor,
    w_obs: torch.Tensor,
    beta0: float,
    g_buf: torch.Tensor,
    h_buf: torch.Tensor,
    chunk: int = 1024,
):
    """Exact 1-step Newton-Raphson gradient & Hessian of NLL(beta * z) w.r.t. beta per current token ID `x_in`."""
    n = int(logits_f32.shape[0])
    tok_tot = 0.0
    h_tot = 0.0
    for i in range(0, n, chunk):
        z = logits_f32[i : i + chunk].float()
        xi = x_in[i : i + chunk]
        yi = tgt[i : i + chunk]
        wi = w_obs[i : i + chunk].to(torch.float64)
        p = F.softmax(z * beta0 if abs(beta0 - 1.0) > 1e-6 else z, dim=-1)
        ez = (p * z).sum(dim=-1)
        z_diff = z - ez.unsqueeze(-1)
        var = (p * z_diff * z_diff).sum(dim=-1)
        zy = z.gather(1, yi.unsqueeze(1)).squeeze(1)
        g = (ez - zy).to(torch.float64) * wi
        h = var.clamp_min(0.0).to(torch.float64) * wi
        g_buf.scatter_add_(0, xi, g)
        h_buf.scatter_add_(0, xi, h)
        tok_tot += float(wi.sum().item())
        h_tot += float(h.sum().item())
    return tok_tot, h_tot


def _solve_eb_id_inv_tau(
    g_buf: torch.Tensor,
    h_buf: torch.Tensor,
    tok_tot: float,
    h_tot: float,
    beta0: float = 1.0,
    prior_n: float = 64.0,
    beta_min: float = 0.45,
    beta_max: float = 1.65,
) -> torch.Tensor:
    """Flat Empirical-Bayes shrinkage of per-token inverse temperature toward `beta0`."""
    mean_h = h_tot / max(1.0, tok_tot)
    prior_h = max(1e-6, float(prior_n) * mean_h)
    step = g_buf / (h_buf + prior_h)
    beta = torch.clamp(float(beta0) - step, min=float(beta_min), max=float(beta_max))
    return beta.to(torch.float32)


@torch.no_grad()
def calibrate_dual_id_inv_tau(
    runner,
    ctok,
    toks_np,
    cats_np,
    offs,
    val_doc_ids,
    repo_ids,
    ens_weights,
    ens_temps,
    rank: int = 0,
    world: int = 1,
    smoke_mode: bool = False,
    rcap: float = 8.0,
    prior_n: float = 64.0,
    beta_min: float = 0.45,
    beta_max: float = 1.65,
):
    """Zero-leakage strictly repo-disjoint split-half OOS Dual-Stage Flat-EB `id_inv_tau[x_t]` calibration.

    Stage 1: Per-member pure-static `[V]` FP32 `member_id_inv_tau[m][x_t]` applied to member logits before softmax.
    Stage 2 (K >= 2): Strictly OOS-gated log-linear/linear blend `ens_beta_geom` + post-ensemble `[V]` FP32 `ens_id_inv_tau[x_t]`.
    Every table is accepted ONLY if it improves BPB strictly out-of-sample on BOTH disjoint repo folds.
    """
    t0 = time.perf_counter()
    device = runner.device
    n_m = len(runner.models)
    V = int(runner.models[0].c["vocab"])
    T_win = int(runner.context)
    stride = max(1, T_win // 2)
    max_w = 1 if smoke_mode else 2
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=max_w)
    eval_docs = list(filt_val)[: (8 if smoke_mode else 64)]
    if len(eval_docs) < 2:
        return [None] * n_m, None, 0.0, {"enabled": False, "reason": "too_few_docs"}

    doc_fold = _make_repo_disjoint_folds(eval_docs, repo_ids)
    fold_counts = _build_fold_repo_x_counts(
        eval_docs, doc_fold, repo_ids, toks_np, cats_np, offs, T_win, stride, max_windows=max_w,
    )
    my_docs = eval_docs[rank::world]
    inv_t = [1.0 / max(0.05, float(t)) for t in ens_temps]
    active_m = [m_i for m_i, w_i in enumerate(ens_weights) if float(w_i) > 0.0]
    if not active_m:
        active_m = [0]

    def _obs_weights(f: int, rid: int, x_in_np: np.ndarray) -> torch.Tensor:
        cf = fold_counts[f]
        w_np = np.empty(len(x_in_np), dtype=np.float32)
        rc = float(rcap)
        for idx_i, tok_id in enumerate(x_in_np.tolist()):
            c = cf.get((rid, int(tok_id)), 1)
            w_np[idx_i] = 1.0 if c <= rc else (rc / float(c))
        return torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Pass 1: Stage 1 per-member Newton stats on fold 0 and fold 1
    # ------------------------------------------------------------------
    g1 = torch.zeros((n_m, 2, V), dtype=torch.float64, device=device)
    h1 = torch.zeros((n_m, 2, V), dtype=torch.float64, device=device)
    s1_meta = torch.zeros((n_m, 2, 2), dtype=torch.float64, device=device)  # [tok_tot, h_tot]

    for doc in my_docs:
        f = int(doc_fold[doc])
        rid = int(repo_ids[doc]) if (repo_ids is not None and 0 <= int(doc) < len(repo_ids)) else int(doc)
        for w_lo, w_hi, qi in _collect_doc_arg_windows(doc, toks_np, cats_np, offs, T_win, stride, max_windows=max_w):
            ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
            pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
            x_in_np = np.asarray(toks_np[w_lo + qi], dtype=np.int64)
            x_in = ids.index_select(0, pos)
            tgt = ids.index_select(0, pos + 1)
            w_obs = _obs_weights(f, rid, x_in_np)
            for m_i in active_m:
                out_m = runner._run_one_seq(m_i, ids)
                z_m = out_m.index_select(0, pos)
                if abs(inv_t[m_i] - 1.0) > 1e-6:
                    z_m = z_m * inv_t[m_i]
                tt, ht = _accum_newton_id_stats_(z_m, x_in, tgt, w_obs, 1.0, g1[m_i, f], h1[m_i, f])
                s1_meta[m_i, f, 0] += tt
                s1_meta[m_i, f, 1] += ht
                del out_m, z_m

    if world > 1 and dist.is_initialized():
        dist.all_reduce(g1, op=dist.ReduceOp.SUM)
        dist.all_reduce(h1, op=dist.ReduceOp.SUM)
        dist.all_reduce(s1_meta, op=dist.ReduceOp.SUM)

    tau1_f = [[None, None] for _ in range(n_m)]
    tau1_full = [None for _ in range(n_m)]
    for m_i in active_m:
        for f in (0, 1):
            tau1_f[m_i][f] = _solve_eb_id_inv_tau(
                g1[m_i, f], h1[m_i, f],
                float(s1_meta[m_i, f, 0].item()), float(s1_meta[m_i, f, 1].item()),
                beta0=1.0, prior_n=prior_n, beta_min=beta_min, beta_max=beta_max,
            )
        tau1_full[m_i] = _solve_eb_id_inv_tau(
            g1[m_i, 0] + g1[m_i, 1], h1[m_i, 0] + h1[m_i, 1],
            float((s1_meta[m_i, 0, 0] + s1_meta[m_i, 1, 0]).item()),
            float((s1_meta[m_i, 0, 1] + s1_meta[m_i, 1, 1]).item()),
            beta0=1.0, prior_n=prior_n, beta_min=beta_min, beta_max=beta_max,
        )

    # ------------------------------------------------------------------
    # Pass 2: Strictly OOS Stage 1 evaluation per member on fold 0 & 1
    # ------------------------------------------------------------------
    s1_eval = torch.zeros((n_m, 2, 3), dtype=torch.float64, device=device)  # [nll_base, nll_s1, bytes]
    for doc in my_docs:
        f = int(doc_fold[doc])
        other = 1 - f
        for w_lo, w_hi, qi in _collect_doc_arg_windows(doc, toks_np, cats_np, offs, T_win, stride, max_windows=max_w):
            ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
            pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
            x_in = ids.index_select(0, pos)
            tgt = ids.index_select(0, pos + 1)
            n_b = float(int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum()))
            for m_i in active_m:
                out_m = runner._run_one_seq(m_i, ids)
                z_m = out_m.index_select(0, pos)
                if abs(inv_t[m_i] - 1.0) > 1e-6:
                    z_m = z_m * inv_t[m_i]
                lp_base = F.log_softmax(z_m, dim=-1)
                nll_base = float((-lp_base.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
                t_oof = tau1_f[m_i][other].index_select(0, x_in).unsqueeze(-1)
                lp_s1 = F.log_softmax(z_m * t_oof, dim=-1)
                nll_s1 = float((-lp_s1.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
                s1_eval[m_i, f, 0] += nll_base
                s1_eval[m_i, f, 1] += nll_s1
                s1_eval[m_i, f, 2] += n_b
                del out_m, z_m, lp_base, lp_s1

    if world > 1 and dist.is_initialized():
        dist.all_reduce(s1_eval, op=dist.ReduceOp.SUM)

    inv_ln2 = 1.0 / math.log(2.0)
    min_fold_gain = 1e-4
    min_tot_gain = 2e-4
    member_id_inv_tau = [None] * n_m
    member_s1_accepted = [False] * n_m
    s1_reports = []
    for m_i in range(n_m):
        if m_i not in active_m:
            s1_reports.append({"m": m_i, "accepted": False, "reason": "zero_weight"})
            continue
        b0 = max(1.0, float(s1_eval[m_i, 0, 2].item()))
        b1 = max(1.0, float(s1_eval[m_i, 1, 2].item()))
        bt = max(1.0, b0 + b1)
        base0 = float(s1_eval[m_i, 0, 0].item()) / b0 * inv_ln2
        s1_0 = float(s1_eval[m_i, 0, 1].item()) / b0 * inv_ln2
        base1 = float(s1_eval[m_i, 1, 0].item()) / b1 * inv_ln2
        s1_1 = float(s1_eval[m_i, 1, 1].item()) / b1 * inv_ln2
        base_t = float((s1_eval[m_i, 0, 0] + s1_eval[m_i, 1, 0]).item()) / bt * inv_ln2
        s1_t = float((s1_eval[m_i, 0, 1] + s1_eval[m_i, 1, 1]).item()) / bt * inv_ln2
        g0 = base0 - s1_0
        g1_v = base1 - s1_1
        gt = base_t - s1_t
        acc = (g0 >= min_fold_gain) and (g1_v >= min_fold_gain) and (gt >= min_tot_gain)
        if acc:
            member_id_inv_tau[m_i] = tau1_full[m_i].detach().cpu()
            member_s1_accepted[m_i] = True
        s1_reports.append({
            "m": m_i,
            "accepted": bool(acc),
            "oof_base_bpb": round(base_t, 6),
            "oof_s1_bpb": round(s1_t, 6),
            "oof_gain": round(gt, 6),
            "fold0_gain": round(g0, 6),
            "fold1_gain": round(g1_v, 6),
            "tau_min": round(float(tau1_full[m_i].min().item()), 4),
            "tau_max": round(float(tau1_full[m_i].max().item()), 4),
            "val_bytes": int(bt),
        })

    ens_beta_geom = 0.0
    ens_id_inv_tau = None
    s2_report = {"enabled": False}

    # ------------------------------------------------------------------
    # Pass 3 & 4 (K >= 2): OOS beta_geom grid + Stage 2 post-ensemble id_inv_tau
    # ------------------------------------------------------------------
    if len(active_m) >= 2:
        bg_grid = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
        bg_scores = torch.zeros((2, len(bg_grid), 2), dtype=torch.float64, device=device)
        g2 = torch.zeros((2, V), dtype=torch.float64, device=device)
        h2 = torch.zeros((2, V), dtype=torch.float64, device=device)
        s2_meta = torch.zeros((2, 2), dtype=torch.float64, device=device)

        def _mix_member_lps(ids_1d, pos_t, x_in_t, other_fold: int):
            lp_lin = None
            lp_geo = None
            for m_i in active_m:
                w_i = float(ens_weights[m_i])
                out_m = runner._run_one_seq(m_i, ids_1d)
                z_m = out_m.index_select(0, pos_t)
                if abs(inv_t[m_i] - 1.0) > 1e-6:
                    z_m = z_m * inv_t[m_i]
                if member_s1_accepted[m_i]:
                    z_m = z_m * tau1_f[m_i][other_fold].index_select(0, x_in_t).unsqueeze(-1)
                lp_m = F.log_softmax(z_m, dim=-1)
                term_lin = lp_m + math.log(w_i)
                lp_lin = term_lin if lp_lin is None else torch.logaddexp(lp_lin, term_lin)
                term_geo = lp_m * w_i
                lp_geo = term_geo if lp_geo is None else (lp_geo + term_geo)
                del out_m, z_m, lp_m
            return lp_lin, lp_geo

        for doc in my_docs:
            f = int(doc_fold[doc])
            other = 1 - f
            rid = int(repo_ids[doc]) if (repo_ids is not None and 0 <= int(doc) < len(repo_ids)) else int(doc)
            for w_lo, w_hi, qi in _collect_doc_arg_windows(doc, toks_np, cats_np, offs, T_win, stride, max_windows=max_w):
                ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
                pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                x_in_np = np.asarray(toks_np[w_lo + qi], dtype=np.int64)
                x_in = ids.index_select(0, pos)
                tgt = ids.index_select(0, pos + 1)
                n_b = float(int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum()))
                lp_lin, lp_geo = _mix_member_lps(ids, pos, x_in, other)
                for bi, bg in enumerate(bg_grid):
                    if bg <= 0.0:
                        lp_b = lp_lin
                    else:
                        lp_b = F.log_softmax((1.0 - bg) * lp_lin + bg * lp_geo, dim=-1)
                    nll_b = float((-lp_b.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
                    bg_scores[f, bi, 0] += nll_b
                    bg_scores[f, bi, 1] += n_b
                # Accumulate Stage 2 Newton stats on normalized linear mixture (beta0=1.0)
                w_obs = _obs_weights(f, rid, x_in_np)
                tt, ht = _accum_newton_id_stats_(lp_lin, x_in, tgt, w_obs, 1.0, g2[f], h2[f])
                s2_meta[f, 0] += tt
                s2_meta[f, 1] += ht
                del lp_lin, lp_geo

        if world > 1 and dist.is_initialized():
            dist.all_reduce(bg_scores, op=dist.ReduceOp.SUM)
            dist.all_reduce(g2, op=dist.ReduceOp.SUM)
            dist.all_reduce(h2, op=dist.ReduceOp.SUM)
            dist.all_reduce(s2_meta, op=dist.ReduceOp.SUM)

        # Strictly OOS gate for beta_geom (choose on fold 1 -> test on fold 0, choose on fold 0 -> test on fold 1)
        bi_fit0 = int(torch.argmin(bg_scores[0, :, 0]).item())
        bi_fit1 = int(torch.argmin(bg_scores[1, :, 0]).item())
        b0_bg = max(1.0, float(bg_scores[0, 0, 1].item()))
        b1_bg = max(1.0, float(bg_scores[1, 0, 1].item()))
        bg_g0 = (float(bg_scores[0, 0, 0].item()) - float(bg_scores[0, bi_fit1, 0].item())) / b0_bg * inv_ln2
        bg_g1 = (float(bg_scores[1, 0, 0].item()) - float(bg_scores[1, bi_fit0, 0].item())) / b1_bg * inv_ln2
        bi_full = int(torch.argmin(bg_scores[0, :, 0] + bg_scores[1, :, 0]).item())
        if bg_g0 >= 5e-5 and bg_g1 >= 5e-5 and bg_grid[bi_full] > 0.0:
            ens_beta_geom = float(bg_grid[bi_full])

        tau2_f = [
            _solve_eb_id_inv_tau(
                g2[f], h2[f], float(s2_meta[f, 0].item()), float(s2_meta[f, 1].item()),
                beta0=1.0, prior_n=prior_n, beta_min=beta_min, beta_max=beta_max,
            )
            for f in (0, 1)
        ]
        tau2_full = _solve_eb_id_inv_tau(
            g2[0] + g2[1], h2[0] + h2[1],
            float((s2_meta[0, 0] + s2_meta[1, 0]).item()),
            float((s2_meta[0, 1] + s2_meta[1, 1]).item()),
            beta0=1.0, prior_n=prior_n, beta_min=beta_min, beta_max=beta_max,
        )

        # Pass 4: Strictly OOS Stage 2 verification on fold 0 & 1
        s2_eval = torch.zeros((2, 3), dtype=torch.float64, device=device)  # [nll_pre_s2, nll_s2, bytes]
        for doc in my_docs:
            f = int(doc_fold[doc])
            other = 1 - f
            for w_lo, w_hi, qi in _collect_doc_arg_windows(doc, toks_np, cats_np, offs, T_win, stride, max_windows=max_w):
                ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
                pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                x_in = ids.index_select(0, pos)
                tgt = ids.index_select(0, pos + 1)
                n_b = float(int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum()))
                lp_lin, lp_geo = _mix_member_lps(ids, pos, x_in, other)
                if ens_beta_geom > 0.0:
                    lp_pre = F.log_softmax((1.0 - ens_beta_geom) * lp_lin + ens_beta_geom * lp_geo, dim=-1)
                else:
                    lp_pre = lp_lin
                nll_pre = float((-lp_pre.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
                t2_oof = tau2_f[other].index_select(0, x_in).unsqueeze(-1)
                lp_s2 = F.log_softmax(lp_pre * t2_oof, dim=-1)
                nll_s2 = float((-lp_s2.gather(1, tgt.unsqueeze(1)).squeeze(1)).sum().item())
                s2_eval[f, 0] += nll_pre
                s2_eval[f, 1] += nll_s2
                s2_eval[f, 2] += n_b
                del lp_lin, lp_geo, lp_pre, lp_s2

        if world > 1 and dist.is_initialized():
            dist.all_reduce(s2_eval, op=dist.ReduceOp.SUM)

        b2_0 = max(1.0, float(s2_eval[0, 2].item()))
        b2_1 = max(1.0, float(s2_eval[1, 2].item()))
        b2_t = max(1.0, b2_0 + b2_1)
        pre0 = float(s2_eval[0, 0].item()) / b2_0 * inv_ln2
        s2_0 = float(s2_eval[0, 1].item()) / b2_0 * inv_ln2
        pre1 = float(s2_eval[1, 0].item()) / b2_1 * inv_ln2
        s2_1 = float(s2_eval[1, 1].item()) / b2_1 * inv_ln2
        pre_t = float((s2_eval[0, 0] + s2_eval[1, 0]).item()) / b2_t * inv_ln2
        s2_t = float((s2_eval[0, 1] + s2_eval[1, 1]).item()) / b2_t * inv_ln2
        s2_g0 = pre0 - s2_0
        s2_g1 = pre1 - s2_1
        s2_gt = pre_t - s2_t
        acc2 = (s2_g0 >= min_fold_gain) and (s2_g1 >= min_fold_gain) and (s2_gt >= min_tot_gain)
        if acc2:
            ens_id_inv_tau = tau2_full.detach().cpu()
        s2_report = {
            "enabled": True,
            "beta_geom": round(float(ens_beta_geom), 4),
            "beta_geom_oof_gains": [round(bg_g0, 6), round(bg_g1, 6)],
            "accepted": bool(acc2),
            "oof_pre_bpb": round(pre_t, 6),
            "oof_s2_bpb": round(s2_t, 6),
            "oof_gain": round(s2_gt, 6),
            "fold0_gain": round(s2_g0, 6),
            "fold1_gain": round(s2_g1, 6),
            "val_bytes": int(b2_t),
        }

    report = {
        "enabled": True,
        "n_docs": int(len(eval_docs)),
        "rcap": float(rcap),
        "prior_n": float(prior_n),
        "stage1": s1_reports,
        "stage2": s2_report,
        "ens_beta_geom": round(float(ens_beta_geom), 4),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[id_inv_tau] {report}", flush=True)
    return member_id_inv_tau, ens_id_inv_tau, ens_beta_geom, report

