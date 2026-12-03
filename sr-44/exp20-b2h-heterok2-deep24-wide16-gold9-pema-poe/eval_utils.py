"""Pure-static unseen-repo sliding-window evaluation and Dual-Stage A3_rcap8_refit ensemble calibration."""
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
    return_split: bool = False,
):
    """Score up to `max_windows` sliding windows of a holdout doc with exact tool_args BPB."""
    tot_nll = 0.0
    tot_bytes = 0
    syn_nll = 0.0
    syn_bytes = 0
    cop_nll = 0.0
    cop_bytes = 0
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
        mask_np = ((tgt_cats == 6) | (tgt_cats == 7))
        if sc_start > 0:
            mask_np[: max(0, sc_start - 1)] = False
        if bool(mask_np.any()):
            pos_np = np.flatnonzero(mask_np)
            pos = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
            nll_v = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).detach().cpu().numpy()
            b_v = pb_lens[tgt.detach().cpu().numpy()]
            tot_nll += float(nll_v.sum())
            tot_bytes += int(b_v.sum())
            if return_split:
                c_pos = tgt_cats[pos_np]
                ms = (c_pos == 6)
                mc = (c_pos == 7)
                if bool(ms.any()):
                    syn_nll += float(nll_v[ms].sum())
                    syn_bytes += int(b_v[ms].sum())
                if bool(mc.any()):
                    cop_nll += float(nll_v[mc].sum())
                    cop_bytes += int(b_v[mc].sum())
        n_w += 1
    if return_split:
        return tot_nll, tot_bytes, syn_nll, syn_bytes, cop_nll, cop_bytes
    return tot_nll, tot_bytes


def _filter_docs_with_args(
    doc_ids,
    cats_np,
    offs,
    T_win: int,
    stride: int,
    max_windows: int = 3,
    min_arg_toks: int = 16,
):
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


def _partition_eval_docs_by_repo(eval_docs: list, repo_ids=None):
    """Deterministic strictly repo-disjoint 3-way split: sp=0 (fit ~50%), sp=1 (ver_even ~25%), sp=2 (ver_odd ~25%).

    Returns `(doc_split_map, doc_repo_idx_map, n_repos)` where every rank computes the identical mapping.
    """
    groups = {}
    for d in eval_docs:
        if repo_ids is not None and 0 <= int(d) < len(repo_ids) and int(repo_ids[int(d)]) >= 0:
            rk = int(repo_ids[int(d)])
        else:
            rk = -(int(d) + 1)
        groups.setdefault(rk, []).append(int(d))

    # Deterministic largest-first greedy bin packing into targets [0.50, 0.25, 0.25]
    sorted_repos = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    repo_to_idx = {}
    for idx, (rk, _) in enumerate(sorted_repos):
        repo_to_idx[rk] = idx % 128  # bounded [R, V] int32 all_reduce (<= 16 MiB at V=32768)
    n_repos = min(len(sorted_repos), 128)

    # Target weights: fit gets 2x the capacity of ver_even / ver_odd (50% / 25% / 25%)
    loads = [0.0, 0.0, 0.0]
    scales = [0.5, 1.0, 1.0]
    doc_split = {}
    doc_repo = {}
    for rk, docs in sorted_repos:
        # Pick bucket with smallest normalized load (tie-break: 0 -> 1 -> 2)
        sp = min((0, 1, 2), key=lambda b: (loads[b] * scales[b], b))
        loads[sp] += float(len(docs))
        r_idx = repo_to_idx[rk]
        for d in docs:
            doc_split[d] = sp
            doc_repo[d] = r_idx
    return doc_split, doc_repo, max(1, n_repos)


def _compute_rcap_weights(
    prev_np: np.ndarray,
    repo_np: np.ndarray,
    active_mask: np.ndarray,
    n_repos: int,
    V: int,
    rcap: float,
    device,
    world: int,
) -> np.ndarray:
    """Exact distributed per-(repo, prev_id) observation cap weights: w_i = min(1.0, rcap / count[repo, prev_id])."""
    cnt_cpu = np.zeros((n_repos, V), dtype=np.int32)
    idx_act = np.flatnonzero(active_mask)
    if len(idx_act) > 0:
        np.add.at(cnt_cpu, (repo_np[idx_act], prev_np[idx_act]), 1)
    if world > 1 and dist.is_initialized():
        cnt_t = torch.from_numpy(cnt_cpu).to(device=device)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        cnt_cpu = cnt_t.cpu().numpy()
        del cnt_t
    w = np.zeros(len(prev_np), dtype=np.float32)
    if len(idx_act) > 0:
        c_act = np.maximum(1, cnt_cpu[repo_np[idx_act], prev_np[idx_act]]).astype(np.float32)
        w[idx_act] = np.minimum(1.0, float(rcap) / c_act)
    return w


def _eval_vec_bpb_splits(
    logits_cpu: torch.Tensor,
    prev_np: np.ndarray,
    tgt_np: np.ndarray,
    sp_np: np.ndarray,
    bytes_np: np.ndarray,
    g_vec: torch.Tensor,
    device,
    world: int,
    chunk: int = 2048,
):
    """Exact distributed unweighted <tool_args> NLL & byte totals on splits (0=fit, 1=ver_even, 2=ver_odd)."""
    nll_sp = torch.zeros((3,), dtype=torch.float64, device=device)
    byt_sp = torch.zeros((3,), dtype=torch.float64, device=device)
    N = int(logits_cpu.shape[0])
    if N > 0:
        g_dev = g_vec.to(device=device, dtype=torch.float32) if g_vec is not None else None
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            z = logits_cpu[i0:i1].to(device=device, dtype=torch.float32)
            if g_dev is not None:
                p_idx = torch.from_numpy(prev_np[i0:i1]).to(device=device, dtype=torch.long)
                z.mul_(g_dev.index_select(0, p_idx).unsqueeze(1))
            t_idx = torch.from_numpy(tgt_np[i0:i1]).to(device=device, dtype=torch.long)
            lsm = F.log_softmax(z, dim=-1)
            nll_c = (-lsm.gather(1, t_idx.unsqueeze(1)).squeeze(1)).double()
            sp_c = sp_np[i0:i1]
            by_c = bytes_np[i0:i1]
            for s in (0, 1, 2):
                m_s = (sp_c == s)
                if bool(m_s.any()):
                    idx_s = torch.from_numpy(np.flatnonzero(m_s)).to(device=device, dtype=torch.long)
                    nll_sp[s] += nll_c.index_select(0, idx_s).sum()
                    byt_sp[s] += float(by_c[m_s].sum())
    if world > 1 and dist.is_initialized():
        dist.all_reduce(nll_sp, op=dist.ReduceOp.SUM)
        dist.all_reduce(byt_sp, op=dist.ReduceOp.SUM)
    return nll_sp.cpu().numpy(), byt_sp.cpu().numpy()


def _newton_fit_id_inv_tau(
    logits_cpu: torch.Tensor,
    prev_np: np.ndarray,
    tgt_np: np.ndarray,
    w_np: np.ndarray,
    active_mask: np.ndarray,
    V: int,
    pseudo_m: float,
    g0: float,
    h_bar: float,
    device,
    world: int,
    n_iters: int = 5,
    chunk: int = 2048,
    g_min: float = 0.45,
    g_max: float = 2.20,
) -> torch.Tensor:
    """Exact distributed penalized convex 1D Newton solver for per-prev_id inverse temperature g[V]."""
    g_d = torch.full((V,), float(g0), dtype=torch.float64, device=device)
    lam = float(pseudo_m) * max(1e-6, float(h_bar))
    act_idx = np.flatnonzero(active_mask)
    n_act = len(act_idx)

    for _ in range(n_iters):
        G_x = torch.zeros((V,), dtype=torch.float64, device=device)
        H_x = torch.zeros((V,), dtype=torch.float64, device=device)
        if n_act > 0:
            g_f = g_d.float()
            for j0 in range(0, n_act, chunk):
                sl = act_idx[j0 : min(n_act, j0 + chunk)]
                z = logits_cpu[sl].to(device=device, dtype=torch.float32)
                # Shift-invariant centering prevents floating-point cancellation in Var_p(z)
                z.sub_(z.max(dim=-1, keepdim=True).values)
                p_idx = torch.from_numpy(prev_np[sl]).to(device=device, dtype=torch.long)
                t_idx = torch.from_numpy(tgt_np[sl]).to(device=device, dtype=torch.long)
                w_c = torch.from_numpy(w_np[sl]).to(device=device, dtype=torch.float32)

                g_row = g_f.index_select(0, p_idx).unsqueeze(1)
                prob = torch.softmax(z * g_row, dim=-1)
                mu = (prob * z).sum(dim=-1)
                var = (prob * (z - mu.unsqueeze(1)).square()).sum(dim=-1)
                zy = z.gather(1, t_idx.unsqueeze(1)).squeeze(1)

                G_x.index_add_(0, p_idx, (w_c * (mu - zy)).double())
                H_x.index_add_(0, p_idx, (w_c * var).double())
        if world > 1 and dist.is_initialized():
            dist.all_reduce(G_x, op=dist.ReduceOp.SUM)
            dist.all_reduce(H_x, op=dist.ReduceOp.SUM)
        num = G_x + lam * (g_d - float(g0))
        den = H_x + lam + 1e-8
        step = (num / den).clamp(-0.35, 0.35)
        g_d = (g_d - step).clamp(float(g_min), float(g_max))
    return g_d.float().cpu()


def _fit_global_g0_and_hbar(
    logits_cpu: torch.Tensor,
    tgt_np: np.ndarray,
    w_np: np.ndarray,
    active_mask: np.ndarray,
    device,
    world: int,
    chunk: int = 2048,
):
    """Fit global scalar prior g0 (3 Newton steps) and weighted mean Fisher curvature h_bar."""
    act_idx = np.flatnonzero(active_mask)
    n_act = len(act_idx)
    g0 = 1.0
    h_bar = 1.0
    for it in range(4):
        stats = torch.zeros((3,), dtype=torch.float64, device=device)  # [G, H, W_sum]
        if n_act > 0:
            for j0 in range(0, n_act, chunk):
                sl = act_idx[j0 : min(n_act, j0 + chunk)]
                z = logits_cpu[sl].to(device=device, dtype=torch.float32)
                z.sub_(z.max(dim=-1, keepdim=True).values)
                t_idx = torch.from_numpy(tgt_np[sl]).to(device=device, dtype=torch.long)
                w_c = torch.from_numpy(w_np[sl]).to(device=device, dtype=torch.float32)
                prob = torch.softmax(z * float(g0), dim=-1)
                mu = (prob * z).sum(dim=-1)
                var = (prob * (z - mu.unsqueeze(1)).square()).sum(dim=-1)
                zy = z.gather(1, t_idx.unsqueeze(1)).squeeze(1)
                stats[0] += (w_c * (mu - zy)).double().sum()
                stats[1] += (w_c * var).double().sum()
                stats[2] += w_c.double().sum()
        if world > 1 and dist.is_initialized():
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        G_tot = float(stats[0].item())
        H_tot = float(stats[1].item())
        W_tot = float(stats[2].item())
        if W_tot <= 0.0 or H_tot <= 1e-8:
            return 1.0, 1.0
        h_bar = H_tot / W_tot
        if it < 3:
            step = max(-0.25, min(0.25, G_tot / (H_tot + 1e-8)))
            g0 = max(0.55, min(1.80, g0 - step))
    return float(g0), float(max(1e-4, h_bar))


def _fit_eb_id_inv_tau_a3(
    logits_cpu: torch.Tensor,
    prev_np: np.ndarray,
    tgt_np: np.ndarray,
    repo_np: np.ndarray,
    sp_np: np.ndarray,
    bytes_np: np.ndarray,
    n_repos: int,
    V: int,
    device,
    world: int,
    rcap: float = 8.0,
    pseudo_grid=(12.0, 32.0, 80.0, 200.0),
    smoke_mode: bool = False,
    do_refit: bool = True,
):
    """A3_rcap8_refit: repo-capped Flat-EB id_inv_tau with repo-disjoint split-half OOS gate + fit+ver refit.

    Returns `(vec_fit_or_None, vec_final_or_None, report_dict)`.
    """
    inv_ln2 = 1.0 / math.log(2.0)
    fit_mask = (sp_np == 0)
    all_mask = np.ones(len(sp_np), dtype=bool)

    # Baseline g = 1.0 on all 3 repo-disjoint splits
    base_nll, base_byt = _eval_vec_bpb_splits(
        logits_cpu, prev_np, tgt_np, sp_np, bytes_np, None, device, world
    )
    b_fit = float(base_byt[0])
    b_even = float(base_byt[1])
    b_odd = float(base_byt[2])
    b_ver = b_even + b_odd
    if b_fit <= 0.0 or b_ver <= 0.0:
        return None, None, {"accepted": False, "reason": "insufficient_splits"}

    base_even_bpb = float(base_nll[1]) / max(1.0, b_even) * inv_ln2 if b_even > 0 else 0.0
    base_odd_bpb = float(base_nll[2]) / max(1.0, b_odd) * inv_ln2 if b_odd > 0 else 0.0
    base_ver_bpb = float(base_nll[1] + base_nll[2]) / b_ver * inv_ln2

    w_fit = _compute_rcap_weights(prev_np, repo_np, fit_mask, n_repos, V, rcap, device, world)
    g0_fit, hbar_fit = _fit_global_g0_and_hbar(logits_cpu, tgt_np, w_fit, fit_mask, device, world)

    best_pm = None
    best_vec_fit = None
    best_g_full = -1e9
    best_g_even = 0.0
    best_g_odd = 0.0
    cand_logs = []

    use_half_gate = (b_even > 0.0 and b_odd > 0.0 and not smoke_mode)
    for pm in pseudo_grid:
        g_cand = _newton_fit_id_inv_tau(
            logits_cpu, prev_np, tgt_np, w_fit, fit_mask, V, pm, g0_fit, hbar_fit, device, world
        )
        nll_c, _ = _eval_vec_bpb_splits(
            logits_cpu, prev_np, tgt_np, sp_np, bytes_np, g_cand, device, world
        )
        ver_bpb = float(nll_c[1] + nll_c[2]) / b_ver * inv_ln2
        g_full = base_ver_bpb - ver_bpb
        g_even = (base_even_bpb - float(nll_c[1]) / b_even * inv_ln2) if b_even > 0 else g_full
        g_odd = (base_odd_bpb - float(nll_c[2]) / b_odd * inv_ln2) if b_odd > 0 else g_full
        passed = (
            (g_full >= 2e-4 and g_even >= 1e-4 and g_odd >= 1e-4)
            if use_half_gate
            else (g_full >= 2e-4)
        )
        cand_logs.append({
            "pm": float(pm),
            "g_full": round(g_full, 6),
            "g_even": round(g_even, 6),
            "g_odd": round(g_odd, 6),
            "pass": bool(passed),
        })
        if passed and g_full > best_g_full:
            best_g_full = g_full
            best_g_even = g_even
            best_g_odd = g_odd
            best_pm = float(pm)
            best_vec_fit = g_cand

    if best_vec_fit is None:
        return None, None, {
            "accepted": False,
            "g0_fit": round(g0_fit, 4),
            "base_ver_bpb": round(base_ver_bpb, 6),
            "cands": cand_logs,
        }

    # Refit winning pseudo_m on fit+ver_even+ver_odd with recomputed rcap=8.0 counts
    if do_refit:
        w_all = _compute_rcap_weights(prev_np, repo_np, all_mask, n_repos, V, rcap, device, world)
        g0_all, hbar_all = _fit_global_g0_and_hbar(logits_cpu, tgt_np, w_all, all_mask, device, world)
        vec_final = _newton_fit_id_inv_tau(
            logits_cpu, prev_np, tgt_np, w_all, all_mask, V, best_pm, g0_all, hbar_all, device, world
        )
    else:
        g0_all = g0_fit
        vec_final = best_vec_fit.clone()

    n_nonunit = int((vec_final - 1.0).abs().gt(1e-3).sum().item())
    report = {
        "accepted": True,
        "best_pm": best_pm,
        "g0_fit": round(g0_fit, 4),
        "g0_all": round(g0_all, 4),
        "base_ver_bpb": round(base_ver_bpb, 6),
        "g_full": round(best_g_full, 6),
        "g_even": round(best_g_even, 6),
        "g_odd": round(best_g_odd, 6),
        "n_nonunit": n_nonunit,
        "vec_min": round(float(vec_final.min().item()), 4),
        "vec_max": round(float(vec_final.max().item()), 4),
    }
    return best_vec_fit, vec_final, report


def _materialize_ensemble_logprobs_cpu(
    logits_list: list,
    prev_np: np.ndarray,
    id_taus: list,
    weights: list,
    beta_geo: float,
    device,
    chunk: int = 2048,
) -> torch.Tensor:
    """Compute exact combined ensemble log-probabilities on CPU FP16 in bounded GPU chunks."""
    n_m = len(logits_list)
    N, V = int(logits_list[0].shape[0]), int(logits_list[0].shape[1])
    out_cpu = torch.empty((N, V), dtype=torch.float16)
    if N == 0:
        return out_cpu

    use_geo = beta_geo > 1e-7
    use_lin = beta_geo < 1.0 - 1e-7
    g_devs = [
        (g.to(device=device, dtype=torch.float32) if g is not None else None)
        for g in id_taus
    ]
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        p_idx = torch.from_numpy(prev_np[i0:i1]).to(device=device, dtype=torch.long)
        lp_acc = None
        geo_acc = None
        for m_i in range(n_m):
            wm = float(weights[m_i])
            if wm <= 1e-9:
                continue
            z = logits_list[m_i][i0:i1].to(device=device, dtype=torch.float32)
            if g_devs[m_i] is not None:
                z.mul_(g_devs[m_i].index_select(0, p_idx).unsqueeze(1))
            lsm = F.log_softmax(z, dim=-1)
            if use_geo:
                if geo_acc is None:
                    geo_acc = lsm * wm
                else:
                    geo_acc.add_(lsm, alpha=wm)
            if use_lin:
                lp_m = lsm + math.log(wm)
                if lp_acc is None:
                    lp_acc = lp_m
                else:
                    lp_acc = torch.logaddexp(lp_acc, lp_m)
        if use_geo:
            lp_g = F.log_softmax(geo_acc, dim=-1)
            if use_lin:
                res = torch.logaddexp(
                    lp_acc + math.log(1.0 - beta_geo),
                    lp_g + math.log(beta_geo),
                )
            else:
                res = lp_g
        else:
            res = lp_acc
        out_cpu[i0:i1] = res.to(dtype=torch.float16).cpu()
    return out_cpu


def calibrate_ensemble_weights(
    runner,
    ctok,
    toks_np,
    cats_np,
    offs,
    val_doc_ids,
    rank: int,
    world: int,
    smoke_mode: bool = False,
    repo_ids=None,
    use_id_inv_tau: bool = True,
    rcap: float = 8.0,
):
    """Repo-disjoint Dual-Stage A3_rcap8_refit id_inv_tau + 2-stage OOS Hybrid Linear+PoE ensemble calibration.

    Supports K = 1, 2, 3 members with a single cached forward pass per member (CPU FP16, < 0.5 GB GPU VRAM).
    Returns `(weights, temps, report, ens_id_inv_taus, post_id_inv_tau)`.
    """
    n_m = len(runner.models)
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    V = int(runner.model.lm_head.weight.shape[0])

    if not val_doc_ids:
        return [1.0 / n_m] * n_m, [1.0] * n_m, {"enabled": False, "beta_geo": 0.0}, [None] * n_m, None

    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (6 if smoke_mode else 64)]
    doc_split, doc_repo, n_repos = _partition_eval_docs_by_repo(eval_docs, repo_ids=repo_ids)
    my_docs = [doc for idx, doc in enumerate(eval_docs) if (idx % world) == rank]

    # 1. Single forward pass per member, caching <tool_args> logits on CPU FP16
    max_cache_toks = 4096 if smoke_mode else 48000
    prev_chunks = []
    tgt_chunks = []
    repo_chunks = []
    sp_chunks = []
    byt_chunks = []
    logits_chunks = [[] for _ in range(n_m)]
    cached_n = 0

    with torch.no_grad():
        for doc in my_docs:
            if cached_n >= max_cache_toks:
                break
            sp = doc_split[doc]
            r_idx = doc_repo[doc]
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            nw = 0
            for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
                if nw >= 2 or cached_n >= max_cache_toks:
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
                if cached_n + len(qi) > max_cache_toks:
                    qi = qi[: max(0, max_cache_toks - cached_n)]
                    if len(qi) == 0:
                        break
                ids = torch.from_numpy(np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)).to(device)
                pos = torch.from_numpy(qi).to(device=device, dtype=torch.long)
                prev_np_w = np.clip(np.asarray(toks_np[w_lo + qi], dtype=np.int64), 0, V - 1)
                tgt_np_w = np.clip(np.asarray(toks_np[w_lo + qi + 1], dtype=np.int64), 0, V - 1)
                byt_np_w = np.asarray(ctok.pb_lens[tgt_np_w], dtype=np.float32)

                for m_i in range(n_m):
                    out_m = runner._run_one_seq(m_i, ids)
                    logits_chunks[m_i].append(out_m.index_select(0, pos).to(dtype=torch.float16).cpu())
                    del out_m

                n_here = len(qi)
                prev_chunks.append(prev_np_w)
                tgt_chunks.append(tgt_np_w)
                repo_chunks.append(np.full(n_here, r_idx, dtype=np.int32))
                sp_chunks.append(np.full(n_here, sp, dtype=np.int8))
                byt_chunks.append(byt_np_w)
                cached_n += n_here
                nw += 1

    if cached_n > 0:
        prev_np = np.concatenate(prev_chunks, axis=0)
        tgt_np = np.concatenate(tgt_chunks, axis=0)
        repo_np = np.concatenate(repo_chunks, axis=0)
        sp_np = np.concatenate(sp_chunks, axis=0)
        bytes_np = np.concatenate(byt_chunks, axis=0)
        logits_list = [torch.cat(ch, dim=0) for ch in logits_chunks]
    else:
        prev_np = np.zeros((0,), dtype=np.int64)
        tgt_np = np.zeros((0,), dtype=np.int64)
        repo_np = np.zeros((0,), dtype=np.int32)
        sp_np = np.zeros((0,), dtype=np.int8)
        bytes_np = np.zeros((0,), dtype=np.float32)
        logits_list = [torch.empty((0, V), dtype=torch.float16) for _ in range(n_m)]
    del prev_chunks, tgt_chunks, repo_chunks, sp_chunks, byt_chunks, logits_chunks
    t_fwd = time.perf_counter() - t0

    # 2. Stage A: Per-member A3_rcap8_refit id_inv_tau (keeping fit-only vec_fit for zero-leakage Stage B/C!)
    vec_fit_list = [None] * n_m
    vec_final_list = [None] * n_m
    stage_a_reports = []
    if use_id_inv_tau:
        for m_i in range(n_m):
            vf, vfin, rep_a = _fit_eb_id_inv_tau_a3(
                logits_list[m_i], prev_np, tgt_np, repo_np, sp_np, bytes_np,
                n_repos=n_repos, V=V, device=device, world=world,
                rcap=rcap, smoke_mode=smoke_mode, do_refit=True,
            )
            vec_fit_list[m_i] = vf
            vec_final_list[m_i] = vfin
            stage_a_reports.append(rep_a)

    if n_m == 1:
        report = {
            "enabled": True,
            "beta_geo": 0.0,
            "n_repos": n_repos,
            "stage_a": stage_a_reports,
            "fwd_s": round(t_fwd, 2),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[single-cal] {report}", flush=True)
        return [1.0], [1.0], report, vec_final_list, None

    # 3. Stage B: Zero-leakage OOS Hybrid Linear + PoE (w, beta_geo) evaluated on FIT-ONLY vec_fit_list!
    inv_ln2 = 1.0 / math.log(2.0)
    if n_m == 2:
        w_grid = [
            (1.0, 0.0), (0.0, 1.0), (0.50, 0.50),
            (0.25, 0.75), (0.35, 0.65), (0.40, 0.60), (0.45, 0.55),
            (0.55, 0.45), (0.60, 0.40), (0.65, 0.35), (0.75, 0.25),
        ]
        beta_grid = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0]
        unif_idx = 2
        n_single = 2
    elif n_m == 3:
        w_grid = [
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0),
            (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
            (0.40, 0.35, 0.25),
            (0.40, 0.30, 0.30),
            (0.45, 0.30, 0.25),
            (0.45, 0.35, 0.20),
            (0.50, 0.30, 0.20),
            (0.50, 0.25, 0.25),
            (0.35, 0.40, 0.25),
            (0.35, 0.35, 0.30),
            (0.30, 0.40, 0.30),
            (0.30, 0.35, 0.35),
            (0.25, 0.45, 0.30),
            (0.35, 0.25, 0.40),
            (0.25, 0.35, 0.40),
        ]
        beta_grid = [0.0, 0.10, 0.20, 0.30, 0.40, 0.45, 0.50, 0.60, 0.75, 1.0]
        unif_idx = 3
        n_single = 3
    else:
        weights = [1.0 / n_m] * n_m
        return weights, [1.0] * n_m, {"enabled": True, "weights": weights, "beta_geo": 0.0}, vec_final_list, None

    n_w, n_b = len(w_grid), len(beta_grid)
    # split 0 = fit (sp == 0), split 1 = ver (sp in (1, 2))
    nll_grid = torch.zeros((2, n_w, n_b), dtype=torch.float64, device=device)
    bytes_split = torch.zeros((2,), dtype=torch.float64, device=device)
    g_fit_devs = [
        (g.to(device=device, dtype=torch.float32) if g is not None else None)
        for g in vec_fit_list
    ]

    with torch.no_grad():
        N = cached_n
        chunk = 2048
        for i0 in range(0, N, chunk):
            i1 = min(N, i0 + chunk)
            p_idx = torch.from_numpy(prev_np[i0:i1]).to(device=device, dtype=torch.long)
            t_col = torch.from_numpy(tgt_np[i0:i1]).to(device=device, dtype=torch.long).unsqueeze(1)
            sp_c = sp_np[i0:i1]
            by_c = bytes_np[i0:i1]
            m_fit_np = (sp_c == 0)
            m_ver_np = (sp_c != 0)
            idx_fit = torch.from_numpy(np.flatnonzero(m_fit_np)).to(device=device, dtype=torch.long) if bool(m_fit_np.any()) else None
            idx_ver = torch.from_numpy(np.flatnonzero(m_ver_np)).to(device=device, dtype=torch.long) if bool(m_ver_np.any()) else None
            if idx_fit is not None:
                bytes_split[0] += float(by_c[m_fit_np].sum())
            if idx_ver is not None:
                bytes_split[1] += float(by_c[m_ver_np].sum())

            lps = []
            t_lps = []
            for m_i in range(n_m):
                z = logits_list[m_i][i0:i1].to(device=device, dtype=torch.float32)
                if g_fit_devs[m_i] is not None:
                    z.mul_(g_fit_devs[m_i].index_select(0, p_idx).unsqueeze(1))
                lp_m = F.log_softmax(z, dim=-1)
                t_lps.append(lp_m.gather(1, t_col).squeeze(1))
                lps.append(lp_m)

            for wi, w_tup in enumerate(w_grid):
                if wi < n_single:
                    nll_v = -t_lps[wi]
                    if idx_fit is not None:
                        nll_grid[0, wi, :] += nll_v.index_select(0, idx_fit).double().sum()
                    if idx_ver is not None:
                        nll_grid[1, wi, :] += nll_v.index_select(0, idx_ver).double().sum()
                    continue

                # Linear mixture target log-prob
                tgt_lin = t_lps[0] + math.log(w_tup[0])
                for m_i in range(1, n_m):
                    tgt_lin = torch.logaddexp(tgt_lin, t_lps[m_i] + math.log(w_tup[m_i]))

                # Exact PoE target log-prob
                z_poe = lps[0] * w_tup[0]
                t_poe_num = t_lps[0] * w_tup[0]
                for m_i in range(1, n_m):
                    z_poe = z_poe + lps[m_i] * w_tup[m_i]
                    t_poe_num = t_poe_num + t_lps[m_i] * w_tup[m_i]
                tgt_poe = t_poe_num - torch.logsumexp(z_poe, dim=-1)

                for bi, bg in enumerate(beta_grid):
                    if bg <= 0.0:
                        mlp = tgt_lin
                    elif bg >= 1.0:
                        mlp = tgt_poe
                    else:
                        mlp = torch.logaddexp(tgt_lin + math.log(1.0 - bg), tgt_poe + math.log(bg))
                    nll_v = -mlp
                    if idx_fit is not None:
                        nll_grid[0, wi, bi] += nll_v.index_select(0, idx_fit).double().sum()
                    if idx_ver is not None:
                        nll_grid[1, wi, bi] += nll_v.index_select(0, idx_ver).double().sum()
            del lps, t_lps

    if world > 1 and dist.is_initialized():
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(bytes_split, op=dist.ReduceOp.SUM)

    b_fit = float(bytes_split[0].item())
    b_ver = float(bytes_split[1].item())
    b_tot = max(1.0, b_fit + b_ver)
    tot_grid = nll_grid[0] + nll_grid[1]

    single_bpbs = [float(tot_grid[m_i, 0].item()) / b_tot * inv_ln2 for m_i in range(n_m)]
    use_split = (b_fit > 0.0 and b_ver > 0.0 and not smoke_mode)
    sel_vec = nll_grid[0, :, 0] if use_split else tot_grid[:, 0]
    best_wi = int(torch.argmin(sel_vec).item())
    lin_bpb = float(tot_grid[best_wi, 0].item()) / b_tot * inv_ln2
    if best_wi < n_single:
        unif_bpb = float(tot_grid[unif_idx, 0].item()) / b_tot * inv_ln2
        if unif_bpb <= lin_bpb + 0.0005:
            best_wi = unif_idx
            lin_bpb = unif_bpb
    weights = [float(x) for x in w_grid[best_wi]]

    best_beta = 0.0
    poe_gain_ver = 0.0
    best_bpb = lin_bpb
    if best_wi >= n_single:
        fit_b = nll_grid[0, best_wi, :] if use_split else tot_grid[best_wi, :]
        cand_bi = int(torch.argmin(fit_b).item())
        if cand_bi > 0:
            if use_split:
                ver_lin = float(nll_grid[1, best_wi, 0].item()) / b_ver * inv_ln2
                ver_hyb = float(nll_grid[1, best_wi, cand_bi].item()) / b_ver * inv_ln2
                poe_gain_ver = ver_lin - ver_hyb
                if poe_gain_ver >= 1e-4:
                    best_beta = float(beta_grid[cand_bi])
                    best_bpb = float(tot_grid[best_wi, cand_bi].item()) / b_tot * inv_ln2
            else:
                tot_hyb = float(tot_grid[best_wi, cand_bi].item()) / b_tot * inv_ln2
                poe_gain_ver = lin_bpb - tot_hyb
                if poe_gain_ver >= 1e-4:
                    best_beta = float(beta_grid[cand_bi])
                    best_bpb = tot_hyb

    # 4. Stage C: Post-ensemble A3_rcap8_refit ens_id_inv_tau (gated on fit-only Stage A vectors, refit on final!)
    post_vec_final = None
    stage_c_report = {"accepted": False, "disabled": not use_id_inv_tau}
    if use_id_inv_tau:
        ens_lp_fit = _materialize_ensemble_logprobs_cpu(
            logits_list, prev_np, vec_fit_list, weights, best_beta, device
        )
        _, _, stage_c_report = _fit_eb_id_inv_tau_a3(
            ens_lp_fit, prev_np, tgt_np, repo_np, sp_np, bytes_np,
            n_repos=n_repos, V=V, device=device, world=world,
            rcap=rcap, smoke_mode=smoke_mode, do_refit=False,
        )
        del ens_lp_fit
        if stage_c_report.get("accepted", False):
            best_pm_c = float(stage_c_report["best_pm"])
            ens_lp_final = _materialize_ensemble_logprobs_cpu(
                logits_list, prev_np, vec_final_list, weights, best_beta, device
            )
            all_mask = np.ones(len(sp_np), dtype=bool)
            w_all_c = _compute_rcap_weights(prev_np, repo_np, all_mask, n_repos, V, rcap, device, world)
            g0_all_c, hbar_all_c = _fit_global_g0_and_hbar(
                ens_lp_final, tgt_np, w_all_c, all_mask, device, world
            )
            post_vec_final = _newton_fit_id_inv_tau(
                ens_lp_final, prev_np, tgt_np, w_all_c, all_mask, V,
                best_pm_c, g0_all_c, hbar_all_c, device, world,
            )
            del ens_lp_final
            stage_c_report["g0_all"] = round(g0_all_c, 4)
            stage_c_report["n_nonunit"] = int((post_vec_final - 1.0).abs().gt(1e-3).sum().item())
            stage_c_report["vec_min"] = round(float(post_vec_final.min().item()), 4)
            stage_c_report["vec_max"] = round(float(post_vec_final.max().item()), 4)

    del logits_list
    report = {
        "enabled": True,
        "n_members": n_m,
        "n_repos": n_repos,
        "member_bpbs": [round(b, 6) for b in single_bpbs],
        "lin_bpb": round(lin_bpb, 6),
        "ens_bpb": round(best_bpb, 6),
        "beta_geo": round(best_beta, 4),
        "poe_gain_ver": round(poe_gain_ver, 6),
        "gain_vs_best_single": round(min(single_bpbs) - best_bpb, 6),
        "weights": [round(w, 4) for w in weights],
        "val_bytes": int(b_tot),
        "stage_a": stage_a_reports,
        "stage_c": stage_c_report,
        "fwd_s": round(t_fwd, 2),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[ensemble-cal] {report}", flush=True)
    return weights, [1.0] * n_m, report, vec_final_list, post_vec_final
