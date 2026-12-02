"""Pure-static sliding-window evaluation and ensemble weight/temperature calibration helpers."""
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
        mask_np = ((tgt_cats == 6) | (tgt_cats == 7))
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
    """Score sliding windows with exact tool_args BPB decomposed by rare-in-args & causal match depth.

    Returns 8-tuple of floats:
      (tot_nll, tot_bytes, rare_nll, rare_bytes, lo_nll, lo_bytes, hi_nll, hi_bytes)
    where `lo` = causal prefix match bucket <= 2 (L_match < 6) and `hi` = bucket >= 4 (L_match >= 8).
    """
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
    """Calibrate convex ensemble weights and temperatures on disjoint unseen-repo val docs."""
    n_m = len(runner.models)
    if n_m < 2:
        return [1.0], [1.0], {"enabled": False}
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 16)]
    my_docs = eval_docs[rank::world]

    t_grid = [0.94, 0.98, 1.00, 1.03, 1.06, 1.10, 1.14, 1.18, 1.24]
    n_t = len(t_grid)
    per_m_lps = [[[] for _ in range(n_t)] for _ in range(n_m)]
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
                tot_bytes += int(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                for m_idx in range(n_m):
                    out_m = runner._run_one_seq(m_idx, ids)
                    q_logits = out_m.index_select(0, pos)
                    for ti, tau in enumerate(t_grid):
                        lp_m = F.log_softmax(q_logits if tau == 1.0 else (q_logits * (1.0 / tau)), dim=-1)
                        tgt_lp = lp_m.gather(1, tgt.unsqueeze(1)).squeeze(1).float()
                        per_m_lps[m_idx][ti].append(tgt_lp)
                    del out_m, q_logits
                nw += 1

    inv_ln2 = 1.0 / math.log(2.0)
    if n_m == 2:
        w_grid = [0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 1.0]
        n_w = len(w_grid)
        scores = torch.zeros((n_t, n_t, n_w, 2), dtype=torch.float64, device=device)
        if len(per_m_lps[0][0]) > 0:
            lp0_all = [torch.cat(per_m_lps[0][ti], dim=0) for ti in range(n_t)]
            lp1_all = [torch.cat(per_m_lps[1][ti], dim=0) for ti in range(n_t)]
            for t0i in range(n_t):
                lp0 = lp0_all[t0i]
                for t1i in range(n_t):
                    lp1 = lp1_all[t1i]
                    for wi, w0 in enumerate(w_grid):
                        w1 = 1.0 - w0
                        if w0 <= 0.0:
                            mix_lp = lp1
                        elif w1 <= 0.0:
                            mix_lp = lp0
                        else:
                            mix_lp = torch.logaddexp(lp0 + math.log(w0), lp1 + math.log(w1))
                        scores[t0i, t1i, wi, 0] = float((-mix_lp).sum().item())
                        scores[t0i, t1i, wi, 1] = float(tot_bytes)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(scores, op=dist.ReduceOp.SUM)
        t1_idx = t_grid.index(1.00)
        bpb_m0 = float(scores[t1_idx, t1_idx, -1, 0].item()) / max(1.0, float(scores[t1_idx, t1_idx, -1, 1].item())) * inv_ln2
        bpb_m1 = float(scores[t1_idx, t1_idx, 0, 0].item()) / max(1.0, float(scores[t1_idx, t1_idx, 0, 1].item())) * inv_ln2
        raw_best_wi = int(torch.argmin(scores[t1_idx, t1_idx, :, 0]).item())
        raw_best_bpb = float(scores[t1_idx, t1_idx, raw_best_wi, 0].item()) / max(1.0, float(scores[t1_idx, t1_idx, raw_best_wi, 1].item())) * inv_ln2
        flat_nll = scores[..., 0].reshape(-1)
        best_flat = int(torch.argmin(flat_nll).item())
        best_t0i = best_flat // (n_t * n_w)
        rem_f = best_flat % (n_t * n_w)
        best_t1i = rem_f // n_w
        best_wi = rem_f % n_w
        best_w0 = w_grid[best_wi]
        best_temps = [t_grid[best_t0i], t_grid[best_t1i]]
        best_bpb = float(scores[best_t0i, best_t1i, best_wi, 0].item()) / max(1.0, float(scores[best_t0i, best_t1i, best_wi, 1].item())) * inv_ln2
        weights = [best_w0, 1.0 - best_w0]
        if (best_w0 == 0.0 or best_w0 == 1.0):
            mid_bpb = float(scores[best_t0i, best_t1i, 4, 0].item()) / max(1.0, float(scores[best_t0i, best_t1i, 4, 1].item())) * inv_ln2
            if mid_bpb <= best_bpb + 0.0005:
                weights = [0.5, 0.5]
                best_bpb = mid_bpb
        report = {
            "enabled": True,
            "m0_bpb": round(bpb_m0, 6),
            "m1_bpb": round(bpb_m1, 6),
            "ens_raw_tau1_bpb": round(raw_best_bpb, 6),
            "ens_bpb": round(best_bpb, 6),
            "gain_vs_best_single": round(min(bpb_m0, bpb_m1) - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "temps": [round(t, 4) for t in best_temps],
            "val_bytes": int(scores[0, 0, 0, 1].item()),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, best_temps, report

    weights = [1.0 / n_m] * n_m
    return weights, [1.0] * n_m, {"enabled": True, "weights": weights}
