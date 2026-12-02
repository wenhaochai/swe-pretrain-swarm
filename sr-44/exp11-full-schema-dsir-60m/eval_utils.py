"""Pure-static unseen-repo sliding-window evaluation and ensemble weight calibration."""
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
):
    """Calibrate convex ensemble weights on disjoint unseen-repo val docs."""
    n_m = len(runner.models)
    if n_m < 2:
        return [1.0], [1.0], {"enabled": False}
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 48)]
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
        w_grid = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 1.0]
        mid_idx = w_grid.index(0.50)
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
            mid_bpb = float(scores[mid_idx, 0].item()) / max(1.0, float(scores[mid_idx, 1].item())) * inv_ln2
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

    weights = [1.0 / n_m] * n_m
    return weights, [1.0] * n_m, {"enabled": True, "weights": weights}
