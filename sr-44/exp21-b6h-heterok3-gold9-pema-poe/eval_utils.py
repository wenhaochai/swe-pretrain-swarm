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
    """2-stage 50/50 OOS-gated Hybrid Linear + PoE (`beta_geo`) ensemble calibration on unseen-repo val docs."""
    n_m = len(runner.models)
    if n_m < 2:
        return [1.0], [1.0], {"enabled": False, "beta_geo": 0.0}
    t0 = time.perf_counter()
    device = runner.device
    T_win = runner.context
    stride = max(1, T_win // 2)
    filt_val = _filter_docs_with_args(val_doc_ids, cats_np, offs, T_win, stride, max_windows=2)
    eval_docs = list(filt_val)[: (4 if smoke_mode else 48)]
    my_items = [(idx, doc) for idx, doc in enumerate(eval_docs) if (idx % world) == rank]

    inv_ln2 = 1.0 / math.log(2.0)
    if n_m == 2:
        w_grid = [0.0, 0.25, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.75, 1.0]
        beta_grid = [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.75, 1.0]
        mid_idx = w_grid.index(0.50)
        n_w, n_b = len(w_grid), len(beta_grid)
        # [split (0=fit, 1=ver), wi, bi]
        nll_grid = torch.zeros((2, n_w, n_b), dtype=torch.float64, device=device)
        bytes_split = torch.zeros((2,), dtype=torch.float64, device=device)

        with torch.no_grad():
            for doc_idx, doc in my_items:
                sp = 0 if (doc_idx % 2 == 0) else 1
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
                    b_here = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                    bytes_split[sp] += b_here

                    out0 = runner._run_one_seq(0, ids)
                    lp0 = F.log_softmax(out0.index_select(0, pos), dim=-1)
                    del out0
                    out1 = runner._run_one_seq(1, ids)
                    lp1 = F.log_softmax(out1.index_select(0, pos), dim=-1)
                    del out1

                    tgt_col = tgt.unsqueeze(1)
                    t0_lp = lp0.gather(1, tgt_col).squeeze(1).float()
                    t1_lp = lp1.gather(1, tgt_col).squeeze(1).float()

                    for wi, w0 in enumerate(w_grid):
                        w1 = 1.0 - w0
                        if w0 <= 0.0:
                            nll_s = float((-t1_lp).sum().item())
                            nll_grid[sp, wi, :] += nll_s
                            continue
                        if w1 <= 0.0:
                            nll_s = float((-t0_lp).sum().item())
                            nll_grid[sp, wi, :] += nll_s
                            continue
                        tgt_lin = torch.logaddexp(t0_lp + math.log(w0), t1_lp + math.log(w1))
                        # Chunked PoE normalization to keep peak VRAM small even for dense windows
                        lse_chunks = []
                        n_q = int(pos.numel())
                        for q0 in range(0, n_q, 2048):
                            q1 = min(n_q, q0 + 2048)
                            z_c = lp0[q0:q1] * w0 + lp1[q0:q1] * w1
                            lse_chunks.append(torch.logsumexp(z_c, dim=-1))
                        lse_poe = torch.cat(lse_chunks, dim=0)
                        tgt_poe = (w0 * t0_lp + w1 * t1_lp) - lse_poe
                        for bi, bg in enumerate(beta_grid):
                            if bg <= 0.0:
                                mlp = tgt_lin
                            elif bg >= 1.0:
                                mlp = tgt_poe
                            else:
                                mlp = torch.logaddexp(tgt_lin + math.log(1.0 - bg), tgt_poe + math.log(bg))
                            nll_grid[sp, wi, bi] += float((-mlp).sum().item())
                    del lp0, lp1
                    nw += 1

        if world > 1 and dist.is_initialized():
            dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
            dist.all_reduce(bytes_split, op=dist.ReduceOp.SUM)

        b_fit = float(bytes_split[0].item())
        b_ver = float(bytes_split[1].item())
        b_tot = max(1.0, b_fit + b_ver)
        tot_grid = nll_grid[0] + nll_grid[1]

        bpb_m0 = float(tot_grid[-1, 0].item()) / b_tot * inv_ln2
        bpb_m1 = float(tot_grid[0, 0].item()) / b_tot * inv_ln2

        # Stage 1: fit convex weight w0 at beta_geo=0.0 on fit half (fallback to total if ver empty)
        use_split = (b_fit > 0.0 and b_ver > 0.0 and not smoke_mode)
        sel_vec = nll_grid[0, :, 0] if use_split else tot_grid[:, 0]
        best_wi = int(torch.argmin(sel_vec).item())
        best_w0 = w_grid[best_wi]
        lin_bpb = float(tot_grid[best_wi, 0].item()) / b_tot * inv_ln2
        if best_w0 == 0.0 or best_w0 == 1.0:
            mid_bpb = float(tot_grid[mid_idx, 0].item()) / b_tot * inv_ln2
            if mid_bpb <= lin_bpb + 0.0005:
                best_wi = mid_idx
                best_w0 = 0.5
                lin_bpb = mid_bpb
        weights = [best_w0, 1.0 - best_w0]

        # Stage 2: 50/50 OOS-gated Hybrid Linear + PoE beta_geo selection
        best_beta = 0.0
        poe_gain_ver = 0.0
        best_bpb = lin_bpb
        if 0.0 < best_w0 < 1.0:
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

        report = {
            "enabled": True,
            "m0_bpb": round(bpb_m0, 6),
            "m1_bpb": round(bpb_m1, 6),
            "lin_bpb": round(lin_bpb, 6),
            "ens_bpb": round(best_bpb, 6),
            "beta_geo": round(best_beta, 4),
            "poe_gain_ver": round(poe_gain_ver, 6),
            "gain_vs_best_single": round(min(bpb_m0, bpb_m1) - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "val_bytes": int(b_tot),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, [1.0, 1.0], report

    if n_m == 3:
        w_triples = [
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
        n_w, n_b = len(w_triples), len(beta_grid)
        nll_grid = torch.zeros((2, n_w, n_b), dtype=torch.float64, device=device)
        bytes_split = torch.zeros((2,), dtype=torch.float64, device=device)

        with torch.no_grad():
            for doc_idx, doc in my_items:
                sp = 0 if (doc_idx % 2 == 0) else 1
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
                    b_here = float(ctok.pb_lens[tgt.detach().cpu().numpy()].sum())
                    bytes_split[sp] += b_here

                    lps = []
                    t_lps = []
                    tgt_col = tgt.unsqueeze(1)
                    for m_i in range(3):
                        out_m = runner._run_one_seq(m_i, ids)
                        lp_m = F.log_softmax(out_m.index_select(0, pos), dim=-1)
                        del out_m
                        t_lps.append(lp_m.gather(1, tgt_col).squeeze(1).float())
                        lps.append(lp_m)

                    n_q = int(pos.numel())
                    for wi, (w0, w1, w2) in enumerate(w_triples):
                        if w0 >= 1.0 - 1e-9:
                            nll_grid[sp, wi, :] += float((-t_lps[0]).sum().item())
                            continue
                        if w1 >= 1.0 - 1e-9:
                            nll_grid[sp, wi, :] += float((-t_lps[1]).sum().item())
                            continue
                        if w2 >= 1.0 - 1e-9:
                            nll_grid[sp, wi, :] += float((-t_lps[2]).sum().item())
                            continue
                        tgt_lin = torch.logaddexp(
                            torch.logaddexp(t_lps[0] + math.log(w0), t_lps[1] + math.log(w1)),
                            t_lps[2] + math.log(w2),
                        )
                        lse_chunks = []
                        for q0 in range(0, n_q, 2048):
                            q1 = min(n_q, q0 + 2048)
                            z_c = lps[0][q0:q1] * w0 + lps[1][q0:q1] * w1 + lps[2][q0:q1] * w2
                            lse_chunks.append(torch.logsumexp(z_c, dim=-1))
                        lse_poe = torch.cat(lse_chunks, dim=0)
                        tgt_poe = (w0 * t_lps[0] + w1 * t_lps[1] + w2 * t_lps[2]) - lse_poe
                        for bi, bg in enumerate(beta_grid):
                            if bg <= 0.0:
                                mlp = tgt_lin
                            elif bg >= 1.0:
                                mlp = tgt_poe
                            else:
                                mlp = torch.logaddexp(tgt_lin + math.log(1.0 - bg), tgt_poe + math.log(bg))
                            nll_grid[sp, wi, bi] += float((-mlp).sum().item())
                    del lps, t_lps
                    nw += 1

        if world > 1 and dist.is_initialized():
            dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
            dist.all_reduce(bytes_split, op=dist.ReduceOp.SUM)

        b_fit = float(bytes_split[0].item())
        b_ver = float(bytes_split[1].item())
        b_tot = max(1.0, b_fit + b_ver)
        tot_grid = nll_grid[0] + nll_grid[1]

        bpb_m0 = float(tot_grid[0, 0].item()) / b_tot * inv_ln2
        bpb_m1 = float(tot_grid[1, 0].item()) / b_tot * inv_ln2
        bpb_m2 = float(tot_grid[2, 0].item()) / b_tot * inv_ln2

        use_split = (b_fit > 0.0 and b_ver > 0.0 and not smoke_mode)
        sel_vec = nll_grid[0, :, 0] if use_split else tot_grid[:, 0]
        best_wi = int(torch.argmin(sel_vec).item())
        lin_bpb = float(tot_grid[best_wi, 0].item()) / b_tot * inv_ln2
        if best_wi < 3:
            unif_bpb = float(tot_grid[unif_idx, 0].item()) / b_tot * inv_ln2
            if unif_bpb <= lin_bpb + 0.0005:
                best_wi = unif_idx
                lin_bpb = unif_bpb
        weights = list(w_triples[best_wi])

        best_beta = 0.0
        poe_gain_ver = 0.0
        best_bpb = lin_bpb
        if best_wi >= 3:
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

        report = {
            "enabled": True,
            "m0_bpb": round(bpb_m0, 6),
            "m1_bpb": round(bpb_m1, 6),
            "m2_bpb": round(bpb_m2, 6),
            "lin_bpb": round(lin_bpb, 6),
            "ens_bpb": round(best_bpb, 6),
            "beta_geo": round(best_beta, 4),
            "poe_gain_ver": round(poe_gain_ver, 6),
            "gain_vs_best_single": round(min(bpb_m0, bpb_m1, bpb_m2) - best_bpb, 6),
            "weights": [round(w, 4) for w in weights],
            "val_bytes": int(b_tot),
            "cal_s": round(time.perf_counter() - t0, 2),
        }
        if rank == 0:
            print(f"[ensemble-cal] {report}", flush=True)
        return weights, [1.0, 1.0, 1.0], report

    weights = [1.0 / n_m] * n_m
    return weights, [1.0] * n_m, {"enabled": True, "weights": weights, "beta_geo": 0.0}
