"""Pure-static sliding-window evaluation and K>=2 cross-architecture ensemble calibration helpers."""
import itertools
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
        tgt_cats = cats_w[1:T] & 0x0F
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


def _eval_doc_sliding_decomposed(
    run_fn,
    toks_np,
    cats_np,
    lo: int,
    hi: int,
    T_win: int,
    stride: int,
    pb_lens: np.ndarray,
    device,
    is_rare_tok_np: np.ndarray = None,
    max_windows: int = 2,
):
    """Score sliding windows with exact tool_args BPB decomposed by rare-in-args & causal match depth."""
    res = [0.0] * 8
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
        raw_tgt_cats = cats_w[1:T]
        tgt_cats = raw_tgt_cats & 0x0F
        tgt_code = raw_tgt_cats >> 4
        mask_np = (tgt_cats == 6) | (tgt_cats == 7)
        if sc_start > 0:
            mask_np[: max(0, sc_start - 1)] = False
        if bool(mask_np.any()):
            pos_np = np.flatnonzero(mask_np)
            pos = torch.from_numpy(pos_np).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
            nll_vec = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).detach().cpu().numpy().astype(np.float64)
            tgt_np = tgt.detach().cpu().numpy()
            b_vec = pb_lens[tgt_np].astype(np.float64)
            res[0] += float(nll_vec.sum())
            res[1] += float(b_vec.sum())
            if is_rare_tok_np is not None:
                rm = is_rare_tok_np[tgt_np]
                if bool(rm.any()):
                    res[2] += float(nll_vec[rm].sum())
                    res[3] += float(b_vec[rm].sum())
            c_sub = tgt_code[pos_np]
            lo_m = c_sub <= 2
            hi_m = c_sub >= 4
            if bool(lo_m.any()):
                res[4] += float(nll_vec[lo_m].sum())
                res[5] += float(b_vec[lo_m].sum())
            if bool(hi_m.any()):
                res[6] += float(nll_vec[hi_m].sum())
                res[7] += float(b_vec[hi_m].sum())
        n_w += 1
    return tuple(res)


def _filter_docs_with_args(doc_ids, cats_np, offs, T_win: int, stride: int, max_windows: int = 3, min_arg_toks: int = 16):
    """Return subset of `doc_ids` that contain at least `min_arg_toks` tool_args tokens in first `max_windows` windows."""
    out = []
    for doc_id in doc_ids:
        lo, hi = int(offs[doc_id, 0]), int(offs[doc_id, 1])
        if hi - lo < 4:
            continue
        lim = min(hi, lo + T_win + max(0, max_windows - 1) * stride)
        c = np.asarray(cats_np[lo + 1 : lim], dtype=np.uint8) & 0x0F
        if int(((c == 6) | (c == 7)).sum()) >= min_arg_toks:
            out.append(int(doc_id))
    return out if len(out) >= 2 else [int(d) for d in doc_ids]


def _build_simplex_grid(n_m: int, step: float = 0.025, min_w: float = 0.10):
    """Build simplex candidate matrix `[M, n_m]` with `w_m >= min_w` plus uniform `[1/n_m, ...]`."""
    n_units = int(round(1.0 / step))
    min_u = max(0, int(round(min_w / step)))
    rows = []

    def _rec(idx: int, rem: int, cur: list):
        if idx == n_m - 1:
            if rem >= min_u:
                rows.append([u / float(n_units) for u in (cur + [rem])])
            return
        max_u = rem - min_u * (n_m - 1 - idx)
        for u in range(min_u, max_u + 1):
            _rec(idx + 1, rem - u, cur + [u])

    _rec(0, n_units, [])
    unif = [1.0 / n_m] * n_m
    rows.append(unif)
    return rows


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
):
    """Two-pass exact OOS calibration of `(weights, temps, beta_geom)` for any `K >= 2` ensemble on Split B (`val_doc_ids`)."""
    n_m = len(runner.models)
    if n_m < 2:
        return [1.0], [1.0], 0.0, {"enabled": False}
    t0 = time.perf_counter()
    device = runner.device
    use_dist = (world > 1) and dist.is_initialized()
    is_gloo = use_dist and dist.get_backend() == "gloo"
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 24)]
    my_docs = eval_docs[rank::world]

    t_grid = [0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.16, 1.22]
    n_t = len(t_grid)
    t1_idx = t_grid.index(1.00)
    per_m_lps = [[[] for _ in range(n_t)] for _ in range(n_m)]
    tot_bytes_local = 0

    with torch.no_grad():
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            nw = 0
            for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
                if nw >= 2:
                    break
                if w_hi - w_lo < 4:
                    continue
                tags = np.asarray(cats_np[w_lo + 1 : w_hi], dtype=np.uint8) & 0x0F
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
                tot_bytes_local += int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                for m_idx in range(n_m):
                    out_m = runner._run_one_seq(m_idx, ids)
                    q_logits = out_m.index_select(0, pos)
                    for ti, tau in enumerate(t_grid):
                        lp_m = F.log_softmax(q_logits if tau == 1.0 else (q_logits * (1.0 / tau)), dim=-1)
                        tgt_lp = lp_m.gather(1, tgt.unsqueeze(1)).squeeze(1).float()
                        per_m_lps[m_idx][ti].append(tgt_lp)
                    del out_m, q_logits
                nw += 1

    n_local = sum(int(x.numel()) for x in per_m_lps[0][0]) if per_m_lps[0][0] else 0
    if n_local > 0:
        lp_local = torch.empty((n_m, n_t, n_local), dtype=torch.float32, device=device)
        for m_idx in range(n_m):
            for ti in range(n_t):
                lp_local[m_idx, ti] = torch.cat(per_m_lps[m_idx][ti], dim=0)
    else:
        lp_local = torch.empty((n_m, n_t, 0), dtype=torch.float32, device=device)

    meta_local = torch.tensor([n_local, tot_bytes_local], dtype=torch.int64, device=device)
    if use_dist:
        meta_list = [torch.zeros(2, dtype=torch.int64, device=device) for _ in range(world)]
        dist.all_gather(meta_list, meta_local)
        counts = [int(x[0].item()) for x in meta_list]
        tot_bytes = sum(int(x[1].item()) for x in meta_list)
        max_n = max(counts) if counts else 0
        if max_n > 0:
            pad_local = torch.zeros((n_m, n_t, max_n), dtype=torch.float32, device=device)
            if n_local > 0:
                pad_local[:, :, :n_local] = lp_local
            if is_gloo:
                gathered = [torch.zeros_like(pad_local) for _ in range(world)]
                dist.all_gather(gathered, pad_local)
            else:
                gathered_flat = torch.empty((world, n_m, n_t, max_n), dtype=torch.float32, device=device)
                dist.all_gather_into_tensor(gathered_flat, pad_local.unsqueeze(0))
                gathered = [gathered_flat[r] for r in range(world)]
            chunks = [gathered[r][:, :, : counts[r]] for r in range(world) if counts[r] > 0]
            lp_all = torch.cat(chunks, dim=-1) if chunks else torch.empty((n_m, n_t, 0), dtype=torch.float32, device=device)
        else:
            lp_all = torch.empty((n_m, n_t, 0), dtype=torch.float32, device=device)
    else:
        tot_bytes = tot_bytes_local
        lp_all = lp_local

    inv_ln2 = 1.0 / math.log(2.0)
    n_global = int(lp_all.shape[-1])
    if n_global == 0 or tot_bytes <= 0:
        unif = [1.0 / n_m] * n_m
        return unif, [1.0] * n_m, 0.0, {"enabled": True, "weights": unif, "temps": [1.0] * n_m, "beta_geom": 0.0, "val_bytes": 0}

    # Individual member NLLs across temperatures (`[n_m, n_t]` in float64)
    indiv_nll = (-lp_all.double()).sum(dim=-1)  # [n_m, n_t]
    member_tau1_bpb = [
        float(indiv_nll[m_idx, t1_idx].item()) / float(tot_bytes) * inv_ln2
        for m_idx in range(n_m)
    ]
    top_t_per_m = []
    for m_idx in range(n_m):
        order = torch.argsort(indiv_nll[m_idx]).tolist()
        cand_t = []
        for idx_t in order:
            if idx_t not in cand_t:
                cand_t.append(int(idx_t))
            if len(cand_t) >= (4 if n_m <= 2 else 3):
                break
        if t1_idx not in cand_t:
            cand_t.append(t1_idx)
        top_t_per_m.append(cand_t)

    min_w = 0.10 if n_m >= 3 else 0.15
    w_rows = _build_simplex_grid(n_m, step=(0.025 if n_m <= 3 else 0.05), min_w=min_w)
    W_mat = torch.tensor(w_rows, dtype=torch.float64, device=device)  # [M_cand, n_m]
    unif_idx = len(w_rows) - 1

    # Evaluate raw tau=1.0 simplex first
    P_tau1 = torch.exp(lp_all[:, t1_idx, :].double())  # [n_m, N_global]
    nll_tau1_vec = -torch.log((W_mat @ P_tau1).clamp_min(1e-300)).sum(dim=-1)
    raw_best_wi = int(torch.argmin(nll_tau1_vec).item())
    raw_best_bpb = float(nll_tau1_vec[raw_best_wi].item()) / float(tot_bytes) * inv_ln2
    unif_tau1_bpb = float(nll_tau1_vec[unif_idx].item()) / float(tot_bytes) * inv_ln2

    best_nll = float("inf")
    best_t_tuple = tuple([t1_idx] * n_m)
    best_wi = unif_idx
    best_unif_nll_at_best_t = float(nll_tau1_vec[unif_idx].item())

    for t_tuple in itertools.product(*top_t_per_m):
        P_cur = torch.stack([torch.exp(lp_all[m_idx, t_tuple[m_idx], :].double()) for m_idx in range(n_m)], dim=0)
        nll_vec = -torch.log((W_mat @ P_cur).clamp_min(1e-300)).sum(dim=-1)
        wi = int(torch.argmin(nll_vec).item())
        val_nll = float(nll_vec[wi].item())
        if val_nll < best_nll:
            best_nll = val_nll
            best_t_tuple = t_tuple
            best_wi = wi
            best_unif_nll_at_best_t = float(nll_vec[unif_idx].item())

    weights = list(w_rows[best_wi])
    best_temps = [t_grid[ti] for ti in best_t_tuple]
    best_bpb = best_nll / float(tot_bytes) * inv_ln2

    # Mild 5% shrinkage toward uniform if within 0.00005 BPB to prevent holdout overfitting
    w_shrunk = [0.95 * w + 0.05 * (1.0 / n_m) for w in weights]
    P_best = torch.stack([torch.exp(lp_all[m_idx, best_t_tuple[m_idx], :].double()) for m_idx in range(n_m)], dim=0)
    w_sh_t = torch.tensor(w_shrunk, dtype=torch.float64, device=device).unsqueeze(0)
    shrunk_nll = float((-torch.log((w_sh_t @ P_best).clamp_min(1e-300)).sum()).item())
    shrunk_bpb = shrunk_nll / float(tot_bytes) * inv_ln2
    if shrunk_bpb <= best_bpb + 0.00005:
        weights = w_shrunk
        best_bpb = shrunk_bpb

    # Pass 2: Check exact hybrid probability-mixture + geometric logit-pool `beta_geom` on `tool_args` rows
    beta_grid = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00]
    beta_nll_local = torch.zeros(len(beta_grid), dtype=torch.float64, device=device)
    with torch.no_grad():
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            nw = 0
            for w_lo, w_hi, sc_start in _iter_doc_windows(lo, hi, T_win, stride):
                if nw >= 2:
                    break
                if w_hi - w_lo < 4:
                    continue
                tags = np.asarray(cats_np[w_lo + 1 : w_hi], dtype=np.uint8) & 0x0F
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
                lp_arith = None
                lp_geom = None
                for m_idx in range(n_m):
                    out_m = runner._run_one_seq(m_idx, ids)
                    q_logits = out_m.index_select(0, pos)
                    inv_t = 1.0 / best_temps[m_idx]
                    lp_m = F.log_softmax(q_logits * inv_t if inv_t != 1.0 else q_logits, dim=-1)
                    w_m = weights[m_idx]
                    lw = math.log(max(1e-12, w_m))
                    if lp_arith is None:
                        lp_arith = lp_m + lw
                        lp_geom = lp_m * w_m
                    else:
                        lp_arith = torch.logaddexp(lp_arith, lp_m + lw)
                        lp_geom.add_(lp_m, alpha=w_m)
                    del out_m, q_logits, lp_m
                for bi, b_val in enumerate(beta_grid):
                    if b_val == 0.0:
                        lp_b = lp_arith
                    elif b_val == 1.0:
                        lp_b = F.log_softmax(lp_geom, dim=-1)
                    else:
                        z_b = lp_arith * (1.0 - b_val) + lp_geom * b_val
                        lp_b = F.log_softmax(z_b, dim=-1)
                    nll_b = float((-lp_b.gather(1, tgt.unsqueeze(1)).squeeze(1)).double().sum().item())
                    beta_nll_local[bi] += nll_b
                del lp_arith, lp_geom
                nw += 1

    if use_dist:
        dist.all_reduce(beta_nll_local, op=dist.ReduceOp.SUM)
    beta_bpbs = [float(beta_nll_local[bi].item()) / float(tot_bytes) * inv_ln2 for bi in range(len(beta_grid))]
    best_bi = int(np.argmin(beta_bpbs))
    # Require >= 0.0001 BPB improvement over pure probability mixture (beta_geom = 0.0)
    if best_bi > 0 and beta_bpbs[best_bi] <= beta_bpbs[0] - 0.0001:
        best_beta_geom = float(beta_grid[best_bi])
        best_bpb = beta_bpbs[best_bi]
    else:
        best_beta_geom = 0.0
        best_bpb = beta_bpbs[0]

    report = {
        "enabled": True,
        "n_members": n_m,
        "member_tau1_bpb": [round(x, 6) for x in member_tau1_bpb],
        "unif_tau1_bpb": round(unif_tau1_bpb, 6),
        "ens_raw_tau1_bpb": round(raw_best_bpb, 6),
        "ens_arith_bpb": round(beta_bpbs[0], 6),
        "ens_geom_bpb": round(beta_bpbs[-1], 6),
        "ens_bpb": round(best_bpb, 6),
        "gain_vs_best_single": round(min(member_tau1_bpb) - best_bpb, 6),
        "weights": [round(w, 4) for w in weights],
        "temps": [round(t, 4) for t in best_temps],
        "beta_geom": round(best_beta_geom, 4),
        "val_docs": len(eval_docs),
        "val_bytes": int(tot_bytes),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[ensemble-cal] {report}", flush=True)
    return weights, best_temps, best_beta_geom, report
