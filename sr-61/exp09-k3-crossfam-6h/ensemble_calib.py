"""Unseen-repo Pure-Static Cross-Family Ensemble Weighting, Temperature, Hybrid Linear/PoE,
and Dual-Stage Flat-EB `id_inv_tau` Calibration (`rcap=8.0` + Split-Half OOS Gate + `fit+val` Refit).

Strictly repo-disjoint splits:
  - Fitting:  `fit_texts` (unseen repos, excluded from ALL members' training)
  - Gating:   `val_texts` (separate unseen repos, excluded from BOTH training and calibration fitting)

Zero-leakage Dual-Stage protocol (credit `sr-68` `1cedc5f` `A3_rcap8_refit`):
  - Stage A: Fit per-member `id_inv_tau[m]` on `fit_texts` with per-`(repo, prev_id)` capping `rcap=8.0`,
             gate each member independently on `val_texts` via exact full-vocab split-half OOS gate
             (`g_full >= 2e-4, g_even >= 1e-4, g_odd >= 1e-4`). Keep fit-only vectors `member_fit[m]`
             for Stages B & C gating (zero leakage!), and refit winning `pseudo_m` on `fit + val`
             into `member_final[m]` for export.
  - Stage B: Fit simplex weights, residual scalar temps, and linear/PoE hybrid `beta_geo` on top of `member_fit`.
  - Stage C: Fit post-ensemble `ens_id_inv_tau` on `fit_texts` (using `member_fit`) with `rcap=8.0`,
             gate on `val_texts` via split-half OOS gate. If accepted, refit winning `pseudo_m` on
             `fit + val` using `member_final` (matching exact inference path in `model.py`) for export.
"""
import contextlib
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M


def _eval_ensemble_row_logits_chunk(full_lps: list, c0: int, c1: int, weights: list, log_w: list, beta_geo: float) -> torch.Tensor:
    """Combine per-member log-probs `[N, V]` over `[c0:c1]` identically to `_CrossFamEnsemble.logits`."""
    K = len(full_lps)
    acc_lin = None
    acc_poe = None
    for m_i in range(K):
        lp_c = full_lps[m_i][c0:c1].float()
        if beta_geo > 0.0:
            acc_poe = (lp_c * weights[m_i]) if acc_poe is None else acc_poe.add_(lp_c, alpha=weights[m_i])
        if beta_geo < 1.0:
            lp_w = (lp_c + log_w[m_i]) if beta_geo > 0.0 else lp_c.add_(log_w[m_i])
            acc_lin = lp_w if acc_lin is None else torch.logaddexp(acc_lin, lp_w)
    if beta_geo <= 0.0:
        return acc_lin
    if beta_geo >= 1.0:
        return acc_poe
    return acc_lin.mul_(1.0 - beta_geo).add_(acc_poe, alpha=beta_geo)


def _remap_repo_ids(raw_rids: list | None, n_docs: int, prefix: str) -> list:
    if raw_rids is not None and len(raw_rids) == n_docs:
        return [str(x) for x in raw_rids]
    return [f"{prefix}{i}" for i in range(n_docs)]


def _index_repos(repo_keys: list) -> tuple:
    uniq = sorted(set(repo_keys))
    lut = {k: i for i, k in enumerate(uniq)}
    return [lut[k] for k in repo_keys], len(uniq)


def _empty_summary_lists():
    return {"prev": [], "repo": [], "tgt_z": [], "z_top": [], "lw_tail": [], "z_tail": [], "var": []}


def _append_top_tail_chunk(buf: dict, z: torch.Tensor, tc: torch.Tensor, pc: torch.Tensor, repo_idx: int, k_top: int):
    """Extract exact 1st-moment-matched top-K + tail summary for one chunk of FP32 logits `[C, V]`."""
    tz = z.gather(1, tc[:, None]).squeeze(1)
    lse = torch.logsumexp(z, dim=-1)
    p = torch.exp(z - lse[:, None])
    mu = (p * z).sum(dim=-1)
    var = (p * (z - mu[:, None]).square()).sum(dim=-1)
    top_v, top_i = torch.topk(z, k=k_top, dim=-1)
    p_top = p.gather(1, top_i)
    m_tail = (1.0 - p_top.sum(dim=-1)).clamp(min=1e-12)
    mu_top = (p_top * top_v).sum(dim=-1)
    z_min = z.amin(dim=-1)
    z_tail = torch.where(
        m_tail > 1e-7,
        ((mu - mu_top) / m_tail).clamp(min=z_min, max=top_v[:, -1]),
        top_v[:, -1] - 1.0,
    )
    lw_tail = lse + torch.log(m_tail) - z_tail
    buf["prev"].append(pc.to(torch.int32).cpu())
    buf["repo"].append(torch.full((int(pc.numel()),), int(repo_idx), dtype=torch.int32))
    buf["tgt_z"].append(tz.float().cpu())
    buf["z_top"].append(top_v.to(torch.float16).cpu())
    buf["lw_tail"].append(lw_tail.float().cpu())
    buf["z_tail"].append(z_tail.float().cpu())
    buf["var"].append(var.float().cpu())


def _concat_summary_bufs(bufs: list, k_top: int, device: torch.device):
    prev_l, repo_l, tz_l, zt_l, lwt_l, ztl_l, var_l = [], [], [], [], [], [], []
    for b in bufs:
        if b and b["prev"]:
            prev_l.extend(b["prev"])
            repo_l.extend(b["repo"])
            tz_l.extend(b["tgt_z"])
            zt_l.extend(b["z_top"])
            lwt_l.extend(b["lw_tail"])
            ztl_l.extend(b["z_tail"])
            var_l.extend(b["var"])
    if prev_l:
        return (
            torch.cat(prev_l, dim=0).to(device=device, dtype=torch.long),
            torch.cat(repo_l, dim=0).to(device=device, dtype=torch.long),
            torch.cat(tz_l, dim=0).to(device=device, dtype=torch.float32),
            torch.cat(zt_l, dim=0).to(device=device, dtype=torch.float32),
            torch.cat(lwt_l, dim=0).to(device=device, dtype=torch.float32),
            torch.cat(ztl_l, dim=0).to(device=device, dtype=torch.float32),
            torch.cat(var_l, dim=0).to(device=device, dtype=torch.float32),
        )
    return (
        torch.empty((0,), dtype=torch.long, device=device),
        torch.empty((0,), dtype=torch.long, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
        torch.empty((0, k_top), dtype=torch.float32, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
    )


@torch.no_grad()
def _solve_newton_id_inv_tau(
    bufs: list,
    n_repos: int,
    V: int,
    k_top: int,
    pseudo_ms: tuple,
    rcap: float,
    device: torch.device,
    world: int,
    use_ddp: bool,
):
    """6-step exact convex 1D Newton per token ID with exact distributed per-`(repo, prev_id)` capping `rcap`."""
    all_prev, all_repo, all_tgt_z, all_z_top, all_lw_tail, all_z_tail, all_var = _concat_summary_bufs(bufs, k_top, device)
    n_loc = int(all_prev.numel())

    if rcap > 0.0 and n_repos > 0:
        if n_loc > 0:
            flat_idx = all_repo * int(V) + all_prev
            cnt_flat = torch.bincount(flat_idx, minlength=int(n_repos) * int(V)).to(torch.int64)
        else:
            flat_idx = None
            cnt_flat = torch.zeros((int(n_repos) * int(V),), dtype=torch.int64, device=device)
        if use_ddp and world > 1:
            dist.all_reduce(cnt_flat, op=dist.ReduceOp.SUM)
        if n_loc > 0:
            w_obs = (float(rcap) / cnt_flat[flat_idx].float().clamp(min=1.0)).clamp(max=1.0)
        else:
            w_obs = torch.empty((0,), dtype=torch.float32, device=device)
        del cnt_flat
    else:
        w_obs = torch.ones((n_loc,), dtype=torch.float32, device=device)

    var_sum = torch.zeros(2, dtype=torch.float64, device=device)
    if n_loc > 0:
        var_sum[0] = (w_obs.double() * all_var.double()).sum()
        var_sum[1] = w_obs.double().sum()
    if use_ddp and world > 1:
        dist.all_reduce(var_sum, op=dist.ReduceOp.SUM)
    eff_n = float(var_sum[1].item())
    if eff_n < 32.0:
        del all_prev, all_repo, all_tgt_z, all_z_top, all_lw_tail, all_z_tail, all_var, w_obs
        return None, 0.0, eff_n
    c0_prior = max(0.25, float(var_sum[0].item()) / eff_n)

    cand_inv_taus = []
    for pm in pseudo_ms:
        inv_tau = torch.ones((V,), dtype=torch.float64, device=device)
        prior_h = float(pm) * c0_prior
        for _ in range(6):
            g_acc = torch.zeros((V,), dtype=torch.float64, device=device)
            h_acc = torch.zeros((V,), dtype=torch.float64, device=device)
            for c0 in range(0, n_loc, 2048):
                c1 = min(n_loc, c0 + 2048)
                pc = all_prev[c0:c1]
                wc = w_obs[c0:c1]
                g_row = inv_tau[pc].float()
                zt = all_z_top[c0:c1]
                ztl = all_z_tail[c0:c1]
                lwt = all_lw_tail[c0:c1]
                vals = torch.cat([zt, ztl[:, None]], dim=1)
                scores = torch.cat([zt * g_row[:, None], (lwt + g_row * ztl)[:, None]], dim=1)
                p = F.softmax(scores, dim=1)
                mu = (p * vals).sum(dim=1)
                var = (p * (vals - mu[:, None]).square()).sum(dim=1)
                g_acc.scatter_add_(0, pc, (wc * (mu - all_tgt_z[c0:c1])).double())
                h_acc.scatter_add_(0, pc, (wc * var).double())
            if use_ddp and world > 1:
                dist.all_reduce(g_acc, op=dist.ReduceOp.SUM)
                dist.all_reduce(h_acc, op=dist.ReduceOp.SUM)
            g_tot = g_acc + prior_h * (inv_tau - 1.0)
            h_tot = h_acc + prior_h
            inv_tau = (inv_tau - g_tot / h_tot.clamp(min=1e-6)).clamp(0.72, 1.38)
        cand_inv_taus.append(inv_tau.float())

    del all_prev, all_repo, all_tgt_z, all_z_top, all_lw_tail, all_z_tail, all_var, w_obs
    return cand_inv_taus, c0_prior, eff_n


def _split_half_oos_gate(doc_bits: torch.Tensor, doc_bytes: torch.Tensor, pseudo_ms: tuple):
    """Exact split-half OOS gate: requires `g_full >= 2e-4`, `g_even >= 1e-4`, `g_odd >= 1e-4`."""
    valid_idx = torch.nonzero(doc_bytes > 0).flatten()
    if int(valid_idx.numel()) < 4:
        return -1, 0.0, 0.0, {}, int(valid_idx.numel())
    even_idx = valid_idx[0::2]
    odd_idx = valid_idx[1::2]
    b_full = float(doc_bytes[valid_idx].sum().item())
    b_even = float(doc_bytes[even_idx].sum().item())
    b_odd = float(doc_bytes[odd_idx].sum().item())
    base_full = float(doc_bits[0, valid_idx].sum().item()) / b_full
    base_even = float(doc_bits[0, even_idx].sum().item()) / b_even
    base_odd = float(doc_bits[0, odd_idx].sum().item()) / b_odd

    cand_stats = {}
    best_ci = -1
    best_gain = 0.0
    for ci, pm in enumerate(pseudo_ms):
        sc_f = float(doc_bits[1 + ci, valid_idx].sum().item()) / b_full
        sc_e = float(doc_bits[1 + ci, even_idx].sum().item()) / b_even
        sc_o = float(doc_bits[1 + ci, odd_idx].sum().item()) / b_odd
        gf = base_full - sc_f
        ge = base_even - sc_e
        go = base_odd - sc_o
        ok = (gf >= 2e-4) and (ge >= 1e-4) and (go >= 1e-4)
        cand_stats[f"m{int(pm)}"] = {
            "bpb": round(sc_f, 6), "g_full": round(gf, 6),
            "g_even": round(ge, 6), "g_odd": round(go, 6), "pass": bool(ok),
        }
        if ok and gf > best_gain:
            best_gain = gf
            best_ci = ci
    return best_ci, best_gain, base_full, cand_stats, int(valid_idx.numel())


def _iter_doc_windows(text: str, ctok, seq_len: int, span_fns: tuple, smoke_mode: bool):
    """Yield `(w_ids, pos_s_np, a_bytes)` for `<tool_args>` windows of one document."""
    assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask = span_fns
    if not text:
        return 0, []
    ids_list = ctok.encode(text)
    if len(ids_list) < 32:
        return 0, []
    offs_list = ctok.token_offsets(text)
    a_spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
    a_bytes = span_bytes(text, a_spans)
    if a_bytes <= 0 or len(offs_list) == 0:
        return 0, []
    a_mask = model_output_mask(text, np.asarray(offs_list, dtype=np.int64), a_spans)
    S = max(1, seq_len // 2)
    lo, prev = 0, 0
    n_tok = len(ids_list)
    wins = []
    while lo < n_tok:
        hi = min(lo + seq_len, n_tok)
        sf = max(1, prev - lo)
        w_ids = ids_list[lo:hi]
        w_mask = a_mask[lo:hi]
        if len(w_ids) > sf and bool(w_mask[sf:].any()):
            wins.append((w_ids, w_mask[sf:], sf))
            if smoke_mode and len(wins) >= 2:
                break
        if hi == n_tok:
            break
        prev = hi
        lo += S
    return int(a_bytes), wins


@torch.no_grad()
def _stage_a_member_id_inv_tau(
    models: list,
    ctok,
    fit_sub: list,
    fit_repo_idx: list,
    val_texts: list,
    val_repo_idx: list,
    n_repos_fit: int,
    n_repos_all: int,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    rcap: float = 8.0,
    pseudo_ms: tuple = (24.0, 48.0, 96.0, 192.0),
    smoke_mode: bool = False,
):
    """Stage A: Per-member `id_inv_tau[m]` with `rcap=8.0`, split-half OOS gate, and zero-extra-forward `fit+val` refit."""
    t0 = time.perf_counter()
    K = len(models)
    V = int(models[0].c["vocab"])
    eos_id = int(models[0].c["eos_id"])
    k_top = min(128, max(1, V - 1))
    ln2 = math.log(2.0)

    # Pass A1: collect per-member top-K + tail summaries on fit_sub (single forward per member)
    fit_bufs = [_empty_summary_lists() for _ in range(K)]
    for d_idx in range(rank, len(fit_sub), world):
        _, wins = _iter_doc_windows(fit_sub[d_idx], ctok, seq_len, span_fns, smoke_mode)
        r_idx = int(fit_repo_idx[d_idx])
        for w_ids, w_sel_np, sf in wins:
            ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
            sel = torch.from_numpy(w_sel_np).to(device=device, dtype=torch.bool)
            pos_s = torch.nonzero(sel).flatten() + (sf - 1)
            prev_s = ids_1d[pos_s]
            tgt_s = ids_1d[pos_s + 1]
            n_s = int(tgt_s.numel())
            for m_i in range(K):
                out_m = M.member_row_logits(models[m_i], ids_1d, eos_id)
                sub_m = out_m[pos_s]
                for c0 in range(0, n_s, 1024):
                    c1 = min(n_s, c0 + 1024)
                    _append_top_tail_chunk(fit_bufs[m_i], sub_m[c0:c1], tgt_s[c0:c1], prev_s[c0:c1], r_idx, k_top)
                del out_m, sub_m

    cand_vecs = [None] * K
    c0_priors = [0.0] * K
    eff_n_fits = [0.0] * K
    for m_i in range(K):
        cv, c0p, enf = _solve_newton_id_inv_tau(
            [fit_bufs[m_i]], n_repos_fit, V, k_top, pseudo_ms, rcap, device, world, use_ddp
        )
        cand_vecs[m_i] = cv
        c0_priors[m_i] = c0p
        eff_n_fits[m_i] = enf

    if all(cv is None for cv in cand_vecs):
        return [None] * K, [None] * K, {"enabled": True, "accepted_count": 0, "reason": "insufficient_fit_tokens", "dt_s": round(time.perf_counter() - t0, 2)}

    # Pass A2: evaluate exact full-vocab OOS CE on val_texts AND collect val_bufs in the SAME forward!
    n_cand = len(pseudo_ms)
    n_docs = len(val_texts)
    doc_bits = torch.zeros((K, 1 + n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    val_bufs = [_empty_summary_lists() for _ in range(K)]

    for d_idx in range(rank, n_docs, world):
        a_bytes, wins = _iter_doc_windows(val_texts[d_idx], ctok, seq_len, span_fns, smoke_mode)
        if a_bytes <= 0:
            continue
        doc_bytes[d_idx] = float(a_bytes)
        r_idx = int(val_repo_idx[d_idx])
        for w_ids, w_sel_np, sf in wins:
            ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
            sel = torch.from_numpy(w_sel_np).to(device=device, dtype=torch.bool)
            pos_s = torch.nonzero(sel).flatten() + (sf - 1)
            prev_s = ids_1d[pos_s]
            tgt_s = ids_1d[pos_s + 1]
            n_s = int(tgt_s.numel())
            for m_i in range(K):
                if cand_vecs[m_i] is None:
                    continue
                out_m = M.member_row_logits(models[m_i], ids_1d, eos_id)
                sub_m = out_m[pos_s]
                for c0 in range(0, n_s, 1024):
                    c1 = min(n_s, c0 + 1024)
                    z = sub_m[c0:c1]
                    tc = tgt_s[c0:c1]
                    pc = prev_s[c0:c1]
                    doc_bits[m_i, 0, d_idx] += float(F.cross_entropy(z, tc, reduction="sum").item()) / ln2
                    for ci, it_vec in enumerate(cand_vecs[m_i]):
                        zc = z * it_vec[pc][:, None]
                        doc_bits[m_i, 1 + ci, d_idx] += float(F.cross_entropy(zc, tc, reduction="sum").item()) / ln2
                    _append_top_tail_chunk(val_bufs[m_i], z, tc, pc, r_idx, k_top)
                del out_m, sub_m

    if use_ddp and world > 1:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    member_fit = [None] * K
    member_final = [None] * K
    per_member_info = []
    n_acc = 0
    for m_i in range(K):
        if cand_vecs[m_i] is None:
            per_member_info.append({"member": m_i, "accepted": False, "reason": "insufficient_fit_tokens"})
            continue
        best_ci, best_gain, base_full, cand_stats, n_val = _split_half_oos_gate(doc_bits[m_i], doc_bytes, pseudo_ms)
        if best_ci >= 0:
            n_acc += 1
            win_pm = float(pseudo_ms[best_ci])
            v_fit = cand_vecs[m_i][best_ci].detach().to(device=device, dtype=torch.float32)
            member_fit[m_i] = v_fit
            # Zero-extra-forward refit of winning pseudo_m on fit + val with rcap
            refit_l, _, eff_n_all = _solve_newton_id_inv_tau(
                [fit_bufs[m_i], val_bufs[m_i]], n_repos_all, V, k_top, (win_pm,), rcap, device, world, use_ddp
            )
            v_fin = refit_l[0].detach().to(device=device, dtype=torch.float32) if refit_l else v_fit
            member_final[m_i] = v_fin
            per_member_info.append({
                "member": m_i, "accepted": True, "chosen_m": int(win_pm), "rcap": float(rcap),
                "base_bpb": round(base_full, 6), "gain_bpb": round(best_gain, 6),
                "eff_n_fit": round(eff_n_fits[m_i], 1), "eff_n_refit": round(eff_n_all, 1),
                "n_val_docs": n_val, "min_val": round(float(v_fin.min().item()), 4),
                "max_val": round(float(v_fin.max().item()), 4),
                "candidates": cand_stats,
            })
        else:
            per_member_info.append({
                "member": m_i, "accepted": False, "reason": "too_few_val_docs" if n_val < 4 else "oos_gate_reject",
                "n_val_docs": n_val, "candidates": cand_stats,
            })

    del fit_bufs, val_bufs, cand_vecs
    summary = {
        "enabled": True,
        "rcap": float(rcap),
        "accepted_count": int(n_acc),
        "members": per_member_info,
        "dt_s": round(time.perf_counter() - t0, 2),
    }
    return member_fit, member_final, summary


@torch.no_grad()
def _collect_ens_summaries(
    models: list,
    ctok,
    texts: list,
    repo_idx: list,
    member_id_taus: list,
    chosen_w: list,
    chosen_t: list,
    chosen_beta: float,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    span_fns: tuple,
    smoke_mode: bool,
):
    """Collect ensemble top-K + tail summaries on `texts` using `member_id_taus` + `(w, t, beta)`."""
    K = len(models)
    V = int(models[0].c["vocab"])
    eos_id = int(models[0].c["eos_id"])
    k_top = min(128, max(1, V - 1))
    log_w = [math.log(max(1e-12, float(w))) for w in chosen_w]
    hyb_store_dtype = torch.float16 if device.type == "cuda" else torch.float32
    buf = _empty_summary_lists()

    for d_idx in range(rank, len(texts), world):
        _, wins = _iter_doc_windows(texts[d_idx], ctok, seq_len, span_fns, smoke_mode)
        r_idx = int(repo_idx[d_idx])
        for w_ids, w_sel_np, sf in wins:
            ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
            sel = torch.from_numpy(w_sel_np).to(device=device, dtype=torch.bool)
            pos_s = torch.nonzero(sel).flatten() + (sf - 1)
            prev_s = ids_1d[pos_s]
            tgt_s = ids_1d[pos_s + 1]
            full_lps = []
            for m_i in range(K):
                out_m = M.member_row_logits(models[m_i], ids_1d, eos_id)
                sub_m = out_m[pos_s]
                mit_m = member_id_taus[m_i]
                if mit_m is not None:
                    sub_m = sub_m * mit_m[prev_s][:, None]
                if abs(chosen_t[m_i] - 1.0) > 1e-6:
                    sub_m = sub_m * chosen_t[m_i]
                full_lps.append(F.log_softmax(sub_m, dim=-1).to(hyb_store_dtype))
                del out_m, sub_m
            n_s = int(tgt_s.numel())
            for c0 in range(0, n_s, 1024):
                c1 = min(n_s, c0 + 1024)
                z = _eval_ensemble_row_logits_chunk(full_lps, c0, c1, chosen_w, log_w, chosen_beta)
                _append_top_tail_chunk(buf, z, tgt_s[c0:c1], prev_s[c0:c1], r_idx, k_top)
                del z
            del full_lps
    return buf


@torch.no_grad()
def _stage_c_post_ens_id_inv_tau(
    models: list,
    ctok,
    fit_sub: list,
    fit_repo_idx: list,
    val_texts: list,
    val_repo_idx: list,
    n_repos_fit: int,
    n_repos_all: int,
    member_fit: list,
    member_final: list,
    chosen_w: list,
    chosen_t: list,
    chosen_beta: float,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    rcap: float = 8.0,
    pseudo_ms: tuple = (24.0, 48.0, 96.0, 192.0),
    smoke_mode: bool = False,
):
    """Stage C: Split-Half OOS-Gated Post-Ensemble `ens_id_inv_tau` with `rcap=8.0` and consistent `fit+val` refit."""
    t0 = time.perf_counter()
    K = len(models)
    V = int(models[0].c["vocab"])
    eos_id = int(models[0].c["eos_id"])
    k_top = min(128, max(1, V - 1))
    log_w = [math.log(max(1e-12, float(w))) for w in chosen_w]
    hyb_store_dtype = torch.float16 if device.type == "cuda" else torch.float32
    ln2 = math.log(2.0)

    # Pass C1: collect fit_sub summaries using zero-leakage member_fit
    fit_buf = _collect_ens_summaries(
        models, ctok, fit_sub, fit_repo_idx, member_fit, chosen_w, chosen_t, chosen_beta,
        seq_len, device, rank, world, span_fns, smoke_mode,
    )
    cand_inv_taus, c0_prior, eff_n_fit = _solve_newton_id_inv_tau(
        [fit_buf], n_repos_fit, V, k_top, pseudo_ms, rcap, device, world, use_ddp
    )
    if cand_inv_taus is None:
        return None, {"enabled": True, "accepted": False, "reason": "insufficient_fit_tokens", "eff_n_fit": round(eff_n_fit, 1)}

    # Pass C2: exact full-vocab split-half OOS gate on val_texts (using zero-leakage member_fit)
    n_cand = len(pseudo_ms)
    n_docs = len(val_texts)
    doc_bits = torch.zeros((1 + n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    has_member_refit = any(m is not None for m in member_final)
    val_buf_same = _empty_summary_lists() if not has_member_refit else None

    for d_idx in range(rank, n_docs, world):
        a_bytes, wins = _iter_doc_windows(val_texts[d_idx], ctok, seq_len, span_fns, smoke_mode)
        if a_bytes <= 0:
            continue
        doc_bytes[d_idx] = float(a_bytes)
        r_idx = int(val_repo_idx[d_idx])
        for w_ids, w_sel_np, sf in wins:
            ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
            sel = torch.from_numpy(w_sel_np).to(device=device, dtype=torch.bool)
            pos_s = torch.nonzero(sel).flatten() + (sf - 1)
            prev_s = ids_1d[pos_s]
            tgt_s = ids_1d[pos_s + 1]
            full_lps = []
            for m_i in range(K):
                out_m = M.member_row_logits(models[m_i], ids_1d, eos_id)
                sub_m = out_m[pos_s]
                mit_m = member_fit[m_i]
                if mit_m is not None:
                    sub_m = sub_m * mit_m[prev_s][:, None]
                if abs(chosen_t[m_i] - 1.0) > 1e-6:
                    sub_m = sub_m * chosen_t[m_i]
                full_lps.append(F.log_softmax(sub_m, dim=-1).to(hyb_store_dtype))
                del out_m, sub_m
            n_s = int(tgt_s.numel())
            for c0 in range(0, n_s, 1024):
                c1 = min(n_s, c0 + 1024)
                z = _eval_ensemble_row_logits_chunk(full_lps, c0, c1, chosen_w, log_w, chosen_beta)
                tc = tgt_s[c0:c1]
                pc = prev_s[c0:c1]
                doc_bits[0, d_idx] += float(F.cross_entropy(z, tc, reduction="sum").item()) / ln2
                for ci, it_vec in enumerate(cand_inv_taus):
                    zc = z * it_vec[pc][:, None]
                    doc_bits[1 + ci, d_idx] += float(F.cross_entropy(zc, tc, reduction="sum").item()) / ln2
                if val_buf_same is not None:
                    _append_top_tail_chunk(val_buf_same, z, tc, pc, r_idx, k_top)
                del z
            del full_lps

    if use_ddp and world > 1:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    best_ci, best_gain, base_full, cand_stats, n_val = _split_half_oos_gate(doc_bits, doc_bytes, pseudo_ms)
    accepted = best_ci >= 0
    if not accepted:
        del fit_buf, val_buf_same, cand_inv_taus
        return None, {
            "enabled": True, "accepted": False,
            "reason": "too_few_val_docs" if n_val < 4 else "oos_gate_reject",
            "n_val_docs": n_val, "candidates": cand_stats,
            "dt_s": round(time.perf_counter() - t0, 2),
        }

    win_pm = float(pseudo_ms[best_ci])
    if has_member_refit:
        # Refit Stage C on fit + val using the final exported member_final vectors for exact inference consistency
        del fit_buf
        all_texts = list(fit_sub) + list(val_texts)
        all_ridx = list(fit_repo_idx) + list(val_repo_idx)
        refit_buf = _collect_ens_summaries(
            models, ctok, all_texts, all_ridx, member_final, chosen_w, chosen_t, chosen_beta,
            seq_len, device, rank, world, span_fns, smoke_mode,
        )
        refit_l, _, eff_n_refit = _solve_newton_id_inv_tau(
            [refit_buf], n_repos_all, V, k_top, (win_pm,), rcap, device, world, use_ddp
        )
        del refit_buf
    else:
        refit_l, _, eff_n_refit = _solve_newton_id_inv_tau(
            [fit_buf, val_buf_same], n_repos_all, V, k_top, (win_pm,), rcap, device, world, use_ddp
        )
        del fit_buf, val_buf_same

    chosen_vec = (refit_l[0] if refit_l else cand_inv_taus[best_ci]).detach().cpu().float()
    del cand_inv_taus
    summary = {
        "enabled": True,
        "accepted": True,
        "rcap": float(rcap),
        "chosen_m": int(win_pm),
        "base_bpb": round(base_full, 6),
        "gain_bpb": round(best_gain, 6),
        "c0_prior": round(c0_prior, 4),
        "eff_n_fit": round(eff_n_fit, 1),
        "eff_n_refit": round(eff_n_refit, 1),
        "n_val_docs": n_val,
        "min_val": round(float(chosen_vec.min().item()), 4),
        "max_val": round(float(chosen_vec.max().item()), 4),
        "n_nonunit": int((chosen_vec - 1.0).abs().gt(1e-3).sum().item()),
        "candidates": cand_stats,
        "dt_s": round(time.perf_counter() - t0, 2),
    }
    return chosen_vec, summary


@torch.no_grad()
def calibrate_ensemble_weights(
    models: list,
    ctok,
    fit_texts: list,
    val_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    smoke_mode: bool = False,
    fit_id_inv_tau: bool = True,
    fit_repo_ids: list | None = None,
    val_repo_ids: list | None = None,
    rcap: float = 8.0,
):
    """Dual-Stage Pure-Static Ensemble Calibration:
      Stage A: Per-member `id_inv_tau` (`rcap=8.0` + split-half OOS gate + `fit+val` refit)
      Stage B: Simplex weights + residual scalar temps + Hybrid Linear/PoE (`beta_geo`)
      Stage C: Post-ensemble `ens_id_inv_tau` (`rcap=8.0` + split-half OOS gate + consistent `fit+val` refit)
    """
    K = len(models)
    if K <= 1:
        return [1.0], [1.0], 0.0, [None] * K, None, {"k": K, "weights": [1.0], "temps": [1.0], "beta_geo": 0.0}

    with contextlib.ExitStack() as _es:
        for _m in models:
            _m.eval()
            if hasattr(_m, "uncompiled_blocks"):
                _es.enter_context(_m.uncompiled_blocks())
        return _calibrate_ensemble_weights_impl(
            models, ctok, fit_texts, val_texts, seq_len, device, rank, world, use_ddp,
            span_fns, smoke_mode=smoke_mode, fit_id_inv_tau=fit_id_inv_tau,
            fit_repo_ids=fit_repo_ids, val_repo_ids=val_repo_ids, rcap=rcap,
        )


def _calibrate_ensemble_weights_impl(
    models: list,
    ctok,
    fit_texts: list,
    val_texts: list,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    span_fns: tuple,
    smoke_mode: bool = False,
    fit_id_inv_tau: bool = True,
    fit_repo_ids: list | None = None,
    val_repo_ids: list | None = None,
    rcap: float = 8.0,
):
    K = len(models)
    t0 = time.perf_counter()
    eos_id = int(models[0].c["eos_id"])

    n_fit_use = 4 if smoke_mode else min(48, len(fit_texts))
    fit_sub = fit_texts[:n_fit_use]
    fit_rkeys = _remap_repo_ids(fit_repo_ids[:n_fit_use] if fit_repo_ids is not None else None, len(fit_sub), "f")
    val_rkeys = _remap_repo_ids(val_repo_ids, len(val_texts), "v")

    fit_repo_idx_only, n_repos_fit = _index_repos(fit_rkeys)
    all_repo_idx, n_repos_all = _index_repos(fit_rkeys + val_rkeys)
    fit_repo_idx_all = all_repo_idx[: len(fit_sub)]
    val_repo_idx_all = all_repo_idx[len(fit_sub) :]
    # Notice: because fit and val are repo-disjoint, fit_repo_idx_all has values in [0, n_repos_all).
    # We pass fit_repo_idx_all + val_repo_idx_all so combined [fit_buf, val_buf] share a single consistent repo index space.
    # For fit-only solves we use n_repos_all (extra zero rows in bincount have zero effect on non-empty repos).

    # Stage A: Per-member id_inv_tau (zero leakage: member_fit used in B & C gating; member_final exported)
    member_fit = [None] * K
    member_final = [None] * K
    stage_a_info = {"enabled": False}
    if fit_id_inv_tau:
        member_fit, member_final, stage_a_info = _stage_a_member_id_inv_tau(
            models, ctok, fit_sub, fit_repo_idx_all, val_texts, val_repo_idx_all,
            n_repos_fit=n_repos_all, n_repos_all=n_repos_all,
            seq_len=seq_len, device=device, rank=rank, world=world, use_ddp=use_ddp,
            span_fns=span_fns, rcap=rcap, smoke_mode=smoke_mode,
        )

    # Stage B: Simplex weights, residual scalar temps, and Hybrid Linear/PoE beta_geo on top of member_fit
    tau_grid = [0.76, 0.80, 0.84, 0.88, 0.91, 0.94, 0.97, 1.00, 1.03, 1.06, 1.10, 1.15]
    n_tau = len(tau_grid)
    tau_unit_idx = tau_grid.index(1.00)
    tau_nll = torch.zeros((K, n_tau), dtype=torch.float64, device=device)
    tau_tok = torch.zeros((1,), dtype=torch.float64, device=device)

    local_lps_grid = []
    for d_idx in range(rank, len(fit_sub), world):
        _, wins = _iter_doc_windows(fit_sub[d_idx], ctok, seq_len, span_fns, smoke_mode)
        for w_ids, w_sel_np, sf in wins:
            ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
            sel = torch.from_numpy(w_sel_np).to(device=device, dtype=torch.bool)
            pos_s = torch.nonzero(sel).flatten() + (sf - 1)
            prev_s = ids_1d[pos_s]
            tgt_s = ids_1d[pos_s + 1]
            tau_tok[0] += float(tgt_s.numel())
            row_lps_m = []
            for m_i in range(K):
                out_m = M.member_row_logits(models[m_i], ids_1d, eos_id)
                sub_m = out_m[pos_s]
                if member_fit[m_i] is not None:
                    sub_m = sub_m * member_fit[m_i][prev_s][:, None]
                t_cols = []
                for ti, tau_v in enumerate(tau_grid):
                    z_t = sub_m if ti == tau_unit_idx else (sub_m * tau_v)
                    nll_v = F.cross_entropy(z_t, tgt_s, reduction="none")
                    tau_nll[m_i, ti] += float(nll_v.sum().item())
                    t_cols.append((-nll_v).to(torch.float16).cpu())
                row_lps_m.append(torch.stack(t_cols, dim=1))
                del out_m, sub_m
            local_lps_grid.append(torch.stack(row_lps_m, dim=1))

    if use_ddp and world > 1:
        dist.all_reduce(tau_nll, op=dist.ReduceOp.SUM)
        dist.all_reduce(tau_tok, op=dist.ReduceOp.SUM)
    fit_temps = [1.0] * K
    fit_ti = [tau_unit_idx] * K
    if float(tau_tok[0].item()) > 0.0:
        n_tk_f = float(tau_tok[0].item())
        for m_i in range(K):
            base_nll = float(tau_nll[m_i, tau_unit_idx].item()) / n_tk_f
            best_ti = int(torch.argmin(tau_nll[m_i]).item())
            best_nll = float(tau_nll[m_i, best_ti].item()) / n_tk_f
            if base_nll - best_nll >= 5e-4:
                fit_temps[m_i] = float(tau_grid[best_ti])
                fit_ti[m_i] = best_ti
    has_nonunit_temp = any(abs(t - 1.0) > 1e-6 for t in fit_temps)

    if local_lps_grid:
        g_cat = torch.cat(local_lps_grid, dim=0)
        loc_mat = g_cat[:, :, tau_unit_idx].float()
        loc_tmat = torch.stack([g_cat[:, m_i, fit_ti[m_i]].float() for m_i in range(K)], dim=1)
        del g_cat
    else:
        loc_mat = torch.empty((0, K), dtype=torch.float32)
        loc_tmat = torch.empty((0, K), dtype=torch.float32)

    gathered = [None] * world if (use_ddp and world > 1) else [(loc_mat, loc_tmat)]
    if use_ddp and world > 1:
        dist.all_gather_object(gathered, (loc_mat, loc_tmat))

    def _fit_simplex_weights(mats_list):
        if not mats_list:
            return [1.0 / K] * K
        L_all = torch.cat(mats_list, dim=0).to(device=device, dtype=torch.float64)
        logits_w = torch.zeros(K, dtype=torch.float64, device=device, requires_grad=True)
        opt_w = torch.optim.LBFGS([logits_w], lr=0.5, max_iter=60)
        with torch.enable_grad():
            def _closure():
                opt_w.zero_grad()
                lw = F.log_softmax(logits_w, dim=0)
                mix_lp = torch.logsumexp(L_all + lw[None, :], dim=1)
                loss = -mix_lp.mean() + 1e-4 * (logits_w.square().sum())
                loss.backward()
                return loss
            opt_w.step(_closure)
        w_opt = F.softmax(logits_w.detach(), dim=0).cpu().tolist()
        w_cl = [max(0.02, float(x)) for x in w_opt]
        s_w = sum(w_cl)
        return [x / s_w for x in w_cl]

    fit_w = [1.0 / K] * K
    fit_w_temp = [1.0 / K] * K
    if rank == 0:
        mats_raw = [pair[0] for pair in gathered if pair is not None and pair[0].numel() > 0]
        mats_tmp = [pair[1] for pair in gathered if pair is not None and pair[1].numel() > 0]
        fit_w = _fit_simplex_weights(mats_raw)
        fit_w_temp = _fit_simplex_weights(mats_tmp) if has_nonunit_temp else list(fit_w)
    if use_ddp and world > 1:
        box = [(fit_w, fit_w_temp)]
        dist.broadcast_object_list(box, src=0)
        fit_w, fit_w_temp = box[0]

    unif_w = [1.0 / K] * K
    beta_grid = (0.25, 0.50, 0.75, 1.00)
    hyb_specs = []
    for b in beta_grid:
        bi = int(round(b * 100))
        hyb_specs.append((f"ens_unif_b{bi}", unif_w, [1.0] * K, b, "unif"))
        hyb_specs.append((f"ens_fit_b{bi}", fit_w, [1.0] * K, b, "fit"))
        if has_nonunit_temp:
            hyb_specs.append((f"ens_unif_temp_b{bi}", unif_w, fit_temps, b, "unif_t"))
            hyb_specs.append((f"ens_fit_temp_b{bi}", fit_w_temp, fit_temps, b, "fit_t"))

    arm_names = [f"m{i}" for i in range(K)] + ["ens_unif", "ens_fit", "ens_unif_temp", "ens_fit_temp"] + [s[0] for s in hyb_specs]
    n_arm = len(arm_names)
    n_docs = len(val_texts)
    doc_bits = torch.zeros((n_arm, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    ln2 = math.log(2.0)
    log_unif = torch.full((K,), -math.log(K), dtype=torch.float32, device=device)
    log_fit = torch.tensor([math.log(max(1e-8, w)) for w in fit_w], dtype=torch.float32, device=device)
    log_fit_t = torch.tensor([math.log(max(1e-8, w)) for w in fit_w_temp], dtype=torch.float32, device=device)
    hyb_store_dtype = torch.float16 if device.type == "cuda" else torch.float32

    for d_idx in range(rank, n_docs, world):
        a_bytes, wins = _iter_doc_windows(val_texts[d_idx], ctok, seq_len, span_fns, smoke_mode)
        if a_bytes <= 0:
            continue
        doc_bytes[d_idx] = float(a_bytes)
        for w_ids, w_sel_np, sf in wins:
            ids_1d = torch.tensor(w_ids, dtype=torch.long, device=device)
            sel = torch.from_numpy(w_sel_np).to(device=device, dtype=torch.bool)
            pos_s = torch.nonzero(sel).flatten() + (sf - 1)
            prev_s = ids_1d[pos_s]
            tgt_s = ids_1d[pos_s + 1]
            lps, lps_temp, full_lps, full_lps_t = [], [], [], []
            for m_i in range(K):
                out_m = M.member_row_logits(models[m_i], ids_1d, eos_id)
                sub_m = out_m[pos_s]
                if member_fit[m_i] is not None:
                    sub_m = sub_m * member_fit[m_i][prev_s][:, None]
                lp_full = F.log_softmax(sub_m, dim=-1)
                lp_t = lp_full.gather(1, tgt_s[:, None]).squeeze(1)
                doc_bits[m_i, d_idx] += float((-lp_t).sum().item()) / ln2
                lps.append(lp_t)
                full_lps.append(lp_full.to(hyb_store_dtype))
                if has_nonunit_temp and abs(fit_temps[m_i] - 1.0) > 1e-6:
                    lp_full_t = F.log_softmax(sub_m * fit_temps[m_i], dim=-1)
                    lp_tt = lp_full_t.gather(1, tgt_s[:, None]).squeeze(1)
                    lps_temp.append(lp_tt)
                    full_lps_t.append(lp_full_t.to(hyb_store_dtype))
                    del lp_full_t
                else:
                    lps_temp.append(lp_t)
                    if has_nonunit_temp:
                        full_lps_t.append(full_lps[-1])
                del out_m, sub_m, lp_full
            L_stk = torch.stack(lps, dim=1)
            L_tstk = torch.stack(lps_temp, dim=1)
            doc_bits[K, d_idx] += float((-torch.logsumexp(L_stk + log_unif[None, :], dim=1)).sum().item()) / ln2
            doc_bits[K + 1, d_idx] += float((-torch.logsumexp(L_stk + log_fit[None, :], dim=1)).sum().item()) / ln2
            doc_bits[K + 2, d_idx] += float((-torch.logsumexp(L_tstk + log_unif[None, :], dim=1)).sum().item()) / ln2
            doc_bits[K + 3, d_idx] += float((-torch.logsumexp(L_tstk + log_fit_t[None, :], dim=1)).sum().item()) / ln2

            n_s = int(tgt_s.numel())
            log_u_val = float(log_unif[0].item())
            u_val = 1.0 / K
            for c0 in range(0, n_s, 1024):
                c1 = min(n_s, c0 + 1024)
                tgt_c = tgt_s[c0:c1]
                acc_lin_u = acc_poe_u = acc_lin_f = acc_poe_f = None
                for m_i in range(K):
                    lp_c = full_lps[m_i][c0:c1].float()
                    acc_poe_u = (lp_c * u_val) if acc_poe_u is None else (acc_poe_u + lp_c * u_val)
                    lp_wu = lp_c + log_u_val
                    acc_lin_u = lp_wu if acc_lin_u is None else torch.logaddexp(acc_lin_u, lp_wu)
                    acc_poe_f = (lp_c * fit_w[m_i]) if acc_poe_f is None else (acc_poe_f + lp_c * fit_w[m_i])
                    lp_wf = lp_c + float(log_fit[m_i].item())
                    acc_lin_f = lp_wf if acc_lin_f is None else torch.logaddexp(acc_lin_f, lp_wf)
                acc_lin_ut = acc_poe_ut = acc_lin_ft = acc_poe_ft = None
                if has_nonunit_temp:
                    for m_i in range(K):
                        lp_c = full_lps_t[m_i][c0:c1].float()
                        acc_poe_ut = (lp_c * u_val) if acc_poe_ut is None else (acc_poe_ut + lp_c * u_val)
                        lp_wu = lp_c + log_u_val
                        acc_lin_ut = lp_wu if acc_lin_ut is None else torch.logaddexp(acc_lin_ut, lp_wu)
                        acc_poe_ft = (lp_c * fit_w_temp[m_i]) if acc_poe_ft is None else (acc_poe_ft + lp_c * fit_w_temp[m_i])
                        lp_wf = lp_c + float(log_fit_t[m_i].item())
                        acc_lin_ft = lp_wf if acc_lin_ft is None else torch.logaddexp(acc_lin_ft, lp_wf)
                mode_map = {
                    "unif": (acc_lin_u, acc_poe_u),
                    "fit": (acc_lin_f, acc_poe_f),
                    "unif_t": (acc_lin_ut, acc_poe_ut),
                    "fit_t": (acc_lin_ft, acc_poe_ft),
                }
                for h_i, (_, _, _, b_val, mode_k) in enumerate(hyb_specs):
                    al, ap = mode_map[mode_k]
                    hyb = ap if b_val >= 1.0 else (al * (1.0 - b_val) + ap * b_val)
                    doc_bits[K + 4 + h_i, d_idx] += float(F.cross_entropy(hyb, tgt_c, reduction="sum").item()) / ln2
                del acc_lin_u, acc_poe_u, acc_lin_f, acc_poe_f, acc_lin_ut, acc_poe_ut, acc_lin_ft, acc_poe_ft
            del full_lps, full_lps_t

    if use_ddp and world > 1:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid = doc_bytes > 0
    tot_b = float(doc_bytes[valid].sum().item())
    member_final_cpu = [m.detach().cpu().float() if m is not None else None for m in member_final]
    if tot_b <= 0.0:
        return (
            [1.0 / K] * K, [1.0] * K, 0.0, member_final_cpu, None,
            {"k": K, "chosen": "fallback_unif", "weights": [round(1.0 / K, 4)] * K, "temps": [1.0] * K, "beta_geo": 0.0, "member_id_inv_tau": stage_a_info, "calib_s": round(time.perf_counter() - t0, 2)},
        )

    scores = {nm: float(doc_bits[i, valid].sum().item()) / tot_b for i, nm in enumerate(arm_names)}
    if scores["ens_fit"] <= scores["ens_unif"]:
        chosen_w, chosen_t, chosen_name = fit_w, [1.0] * K, "ens_fit"
    else:
        chosen_w, chosen_t, chosen_name = [1.0 / K] * K, [1.0] * K, "ens_unif"
    chosen_beta = 0.0
    if has_nonunit_temp:
        best_temp_name = "ens_fit_temp" if scores["ens_fit_temp"] <= scores["ens_unif_temp"] else "ens_unif_temp"
        best_temp_w = fit_w_temp if best_temp_name == "ens_fit_temp" else ([1.0 / K] * K)
        if scores[chosen_name] - scores[best_temp_name] >= 5e-5:
            chosen_w, chosen_t, chosen_name = best_temp_w, fit_temps, best_temp_name

    best_hyb_spec, best_hyb_score = None, float("inf")
    for spec in hyb_specs:
        sc = scores[spec[0]]
        if sc < best_hyb_score:
            best_hyb_score, best_hyb_spec = sc, spec
    if best_hyb_spec is not None and (scores[chosen_name] - best_hyb_score) >= 5e-5:
        chosen_name = best_hyb_spec[0]
        chosen_w = list(best_hyb_spec[1])
        chosen_t = list(best_hyb_spec[2])
        chosen_beta = float(best_hyb_spec[3])

    # Stage C: Post-ensemble id_inv_tau (zero-leakage gated with member_fit, refit with member_final)
    ens_id_inv_tau = None
    id_inv_tau_info = {"enabled": False}
    if fit_id_inv_tau:
        ens_id_inv_tau, id_inv_tau_info = _stage_c_post_ens_id_inv_tau(
            models, ctok, fit_sub, fit_repo_idx_all, val_texts, val_repo_idx_all,
            n_repos_fit=n_repos_all, n_repos_all=n_repos_all,
            member_fit=member_fit, member_final=member_final,
            chosen_w=chosen_w, chosen_t=chosen_t, chosen_beta=chosen_beta,
            seq_len=seq_len, device=device, rank=rank, world=world, use_ddp=use_ddp,
            span_fns=span_fns, rcap=rcap, smoke_mode=smoke_mode,
        )

    best_single = min(scores[f"m{i}"] for i in range(K))
    info = {
        "k": K,
        "chosen": chosen_name,
        "weights": [round(x, 4) for x in chosen_w],
        "temps": [round(x, 4) for x in chosen_t],
        "beta_geo": round(chosen_beta, 4),
        "fit_weights": [round(x, 4) for x in fit_w],
        "fit_weights_temp": [round(x, 4) for x in fit_w_temp],
        "fit_temps": [round(x, 4) for x in fit_temps],
        "scores_bpb": {k: round(v, 6) for k, v in scores.items()},
        "gain_vs_best_single_bpb": round(best_single - scores[chosen_name], 6),
        "member_id_inv_tau": stage_a_info,
        "id_inv_tau": id_inv_tau_info,
        "calib_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(f"[ensemble calibration] {info}", flush=True)
    return chosen_w, chosen_t, chosen_beta, member_final_cpu, ens_id_inv_tau, info
