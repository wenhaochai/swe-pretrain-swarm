"""Pure-static sliding-window validation and temperature/ensemble calibration utilities."""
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
    max_windows: int = 2,
):
    """Exact sliding-window tool_args NLL & byte counts split into total, args_synth (cat=6), and args_copy (cat=7)."""
    tot_nll = synth_nll = copy_nll = 0.0
    tot_b = synth_b = copy_b = 0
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
            idx_np = np.flatnonzero(mask_np)
            pos = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
            tgt = ids_1d[pos + 1]
            lp = F.log_softmax(logits_w.index_select(0, pos), dim=-1)
            per_nll = (-lp.gather(1, tgt.unsqueeze(1)).squeeze(1)).detach().cpu().numpy().astype(np.float64)
            per_b = pb_lens[tgt.detach().cpu().numpy()].astype(np.int64)
            cats_sel = tgt_cats[idx_np]
            is_s = cats_sel == 6
            is_c = cats_sel == 7
            tot_nll += float(per_nll.sum())
            tot_b += int(per_b.sum())
            if bool(is_s.any()):
                synth_nll += float(per_nll[is_s].sum())
                synth_b += int(per_b[is_s].sum())
            if bool(is_c.any()):
                copy_nll += float(per_nll[is_c].sum())
                copy_b += int(per_b[is_c].sum())
        n_w += 1
    return tot_nll, tot_b, synth_nll, synth_b, copy_nll, copy_b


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
    rank: int,
    world: int,
    smoke_mode: bool = False,
    cal_temp: bool = True,
):
    """Calibrate pure-static logit temperature(s) and convex ensemble weights on disjoint unseen-repo val docs."""
    n_m = len(runner.models)
    if n_m < 1 or (n_m == 1 and not cal_temp):
        return [1.0] * max(1, n_m), [1.0] * max(1, n_m), {"enabled": False}
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 24)]
    my_docs = eval_docs[rank::world]

    t_grid = [0.92, 0.96, 1.00, 1.03, 1.06, 1.09, 1.12, 1.16, 1.20, 1.25, 1.32] if cal_temp else [1.00]
    t1_idx = t_grid.index(1.00)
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
                    q_logits = out_m.index_select(0, pos).float()
                    del out_m
                    for ti, tau in enumerate(t_grid):
                        lp_m = F.log_softmax(q_logits * (1.0 / tau), dim=-1)
                        tgt_lp = lp_m.gather(1, tgt.unsqueeze(1)).squeeze(1)
                        per_m_lps[m_idx][ti].append(tgt_lp)
                    del q_logits
                nw += 1

    inv_ln2 = 1.0 / math.log(2.0)
    b_tot = torch.tensor([float(tot_bytes)], dtype=torch.float64, device=device)
    if world > 1 and dist.is_initialized():
        dist.all_reduce(b_tot, op=dist.ReduceOp.SUM)
    val_bytes = max(1.0, float(b_tot.item()))

    if n_m == 1:
        t_nll = torch.zeros((n_t,), dtype=torch.float64, device=device)
        if len(per_m_lps[0][0]) > 0:
            for ti in range(n_t):
                t_nll[ti] = float((-torch.cat(per_m_lps[0][ti], dim=0)).sum().item())
        if world > 1 and dist.is_initialized():
            dist.all_reduce(t_nll, op=dist.ReduceOp.SUM)
        bpb_raw = float(t_nll[t1_idx].item()) / val_bytes * inv_ln2
        best_ti = int(torch.argmin(t_nll).item())
        bpb_best = float(t_nll[best_ti].item()) / val_bytes * inv_ln2
        if bpb_best < bpb_raw - 2e-4:
            tau_sel = float(t_grid[best_ti])
            bpb_sel = bpb_best
        else:
            tau_sel = 1.0
            bpb_sel = bpb_raw
        report = {
            "enabled": True,
            "raw_bpb": round(bpb_raw, 6),
            "cal_bpb": round(bpb_sel, 6),
            "gain_bpb": round(bpb_raw - bpb_sel, 6),
            "temps": [round(tau_sel, 4)],
            "val_bytes": int(val_bytes),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[temp-cal] {report}", flush=True)
        return [1.0], [tau_sel], report

    if n_m == 2:
        w_grid = [0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 1.0]
        n_w = len(w_grid)
        scores = torch.zeros((n_w, n_t, n_t), dtype=torch.float64, device=device)
        if len(per_m_lps[0][0]) > 0:
            lp0_all = [torch.cat(per_m_lps[0][ti], dim=0) for ti in range(n_t)]
            lp1_all = [torch.cat(per_m_lps[1][ti], dim=0) for ti in range(n_t)]
            for wi, w0 in enumerate(w_grid):
                w1 = 1.0 - w0
                for t0i in range(n_t):
                    for t1j in range(n_t):
                        if w0 <= 0.0:
                            mix_lp = lp1_all[t1j]
                        elif w1 <= 0.0:
                            mix_lp = lp0_all[t0i]
                        else:
                            mix_lp = torch.logaddexp(lp0_all[t0i] + math.log(w0), lp1_all[t1j] + math.log(w1))
                        scores[wi, t0i, t1j] = float((-mix_lp).sum().item())
        if world > 1 and dist.is_initialized():
            dist.all_reduce(scores, op=dist.ReduceOp.SUM)
        bpb_m0_raw = float(scores[-1, t1_idx, t1_idx].item()) / val_bytes * inv_ln2
        bpb_m1_raw = float(scores[0, t1_idx, t1_idx].item()) / val_bytes * inv_ln2
        s_t1 = scores[:, t1_idx, t1_idx]
        best_wi_t1 = int(torch.argmin(s_t1).item())
        bpb_t1 = float(s_t1[best_wi_t1].item()) / val_bytes * inv_ln2
        flat_idx = int(torch.argmin(scores).item())
        best_wi = flat_idx // (n_t * n_t)
        rem = flat_idx % (n_t * n_t)
        best_t0i = rem // n_t
        best_t1j = rem % n_t
        bpb_joint = float(scores[best_wi, best_t0i, best_t1j].item()) / val_bytes * inv_ln2
        if cal_temp and (bpb_joint < bpb_t1 - 2e-4):
            sel_wi, sel_t0, sel_t1, best_bpb = best_wi, float(t_grid[best_t0i]), float(t_grid[best_t1j]), bpb_joint
        else:
            sel_wi, sel_t0, sel_t1, best_bpb = best_wi_t1, 1.0, 1.0, bpb_t1
        best_w0 = w_grid[sel_wi]
        weights = [best_w0, 1.0 - best_w0]
        temps = [sel_t0, sel_t1]
        if best_w0 == 0.0 or best_w0 == 1.0:
            ti0 = t_grid.index(sel_t0)
            ti1 = t_grid.index(sel_t1)
            mid_bpb = float(scores[4, ti0, ti1].item()) / val_bytes * inv_ln2
            if mid_bpb <= best_bpb + 0.0005:
                weights = [0.5, 0.5]
                best_bpb = mid_bpb
        report = {
            "enabled": True,
            "m0_bpb": round(bpb_m0_raw, 6),
            "m1_bpb": round(bpb_m1_raw, 6),
            "ens_t1_bpb": round(bpb_t1, 6),
            "ens_bpb": round(best_bpb, 6),
            "gain_vs_best_single": round(min(bpb_m0_raw, bpb_m1_raw) - best_bpb, 6),
            "temp_gain": round(bpb_t1 - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "temps": [round(t, 4) for t in temps],
            "val_bytes": int(val_bytes),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, temps, report

    weights = [1.0 / n_m] * n_m
    return weights, [1.0] * n_m, {"enabled": True, "weights": weights}
