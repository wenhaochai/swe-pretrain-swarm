"""
head_map_cal.py — Post-hoc 2-fold repo-disjoint CV joint convex MAP `(beta*, db*)` calibration (`J8`).

Strictly fitted on `/data/train` OOS holdout slices only, zero eval-time overhead (`0.000 s`: folds `(beta*, db*)` directly
into `lm_head.weight` and `head_bias` before `save_pretrained`), and pure-static scoring compliance.

Given unseen-repo OOS `val_sel` `<tool_args>` hidden rows `H_val` (`[N_tok, D]`, collected after
`model.fold_surface_weights_()`) and ground-truth token ids `y_val` (`[N_tok]`):
  - Fits `(beta, db)` (`beta = exp(log_beta)`, `db in R^V`, `sum(db) == 0`) minimizing:
        L_MAP(beta, db; mu) = NLL_val(beta*(H @ W^T + b0) + db, y_val) + (mu / (2 * N_tok)) * ||db||_2^2
    via diagonally-preconditioned FP64 L-BFGS (plus exact 1D Newton `tau_only` and `id` safety gates).
  - Selects `mu*` from `mu_grid = (None, 1.0, 2.0, 5.0, 15.0, 50.0)` by 2-fold repo-disjoint OOF CV
    on `val_sel_docs` (`fold_A -> fold_B`, `fold_B -> fold_A`), requiring strict OOF gain over `id` (`beta=1, db=0`).
  - Refits `(beta*, db*)` on `fold_A + fold_B` at `mu*` (`tau_only` when `mu* is None`).
"""
from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F
import torch.distributed as dist

import model as M


@torch.no_grad()
def _eval_map_obj_and_grad(
    H_local: torch.Tensor,
    y_local: torch.Tensor,
    W_base: torch.Tensor,
    b0_f32: torch.Tensor,
    beta_f: float,
    db_f64: torch.Tensor,
    mu: float,
    n_tot: float,
    chunk_tok: int,
    use_ddp: bool,
    device: torch.device,
    logits_cache: torch.Tensor | None = None,
) -> tuple[float, float, torch.Tensor]:
    V = int(W_base.shape[0])
    total_nll = torch.zeros(1, device=device, dtype=torch.float64)
    g_beta_num = torch.zeros(1, device=device, dtype=torch.float64)
    sum_p = torch.zeros(V, device=device, dtype=torch.float64)
    hist_y = torch.zeros(V, device=device, dtype=torch.float64)

    n_loc = int(H_local.shape[0])
    if n_loc > 0:
        hist_y.scatter_add_(0, y_local, torch.ones_like(y_local, dtype=torch.float64))
        b_eff_f32 = (beta_f * b0_f32 + db_f64.to(torch.float32)).unsqueeze(0)
        W_scaled = None if logits_cache is not None else (W_base * beta_f)

        for s in range(0, n_loc, chunk_tok):
            e = min(s + chunk_tok, n_loc)
            yc = y_local[s:e]
            if logits_cache is not None:
                z0_w = logits_cache[s:e].to(torch.float32)
                z0 = z0_w + b0_f32.unsqueeze(0)
                logits = z0_w * beta_f + b_eff_f32
            else:
                hc = H_local[s:e].to(W_scaled.dtype)
                logits = F.linear(hc, W_scaled).to(torch.float32) + b_eff_f32
                z0 = (logits - db_f64.to(torch.float32).unsqueeze(0)) / max(beta_f, 1e-12)

            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            p = torch.exp(logits - lse)
            zy = z0.gather(1, yc.unsqueeze(1)).squeeze(1)
            ly = logits.gather(1, yc.unsqueeze(1)).squeeze(1)

            total_nll += (lse.squeeze(1) - ly).to(torch.float64).sum()
            ez = (p * z0).sum(dim=-1)
            g_beta_num += (ez - zy).to(torch.float64).sum()
            sum_p += p.to(torch.float64).sum(dim=0)

    if use_ddp:
        pack = torch.cat([total_nll, g_beta_num, sum_p, hist_y], dim=0)
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)
        total_nll = pack[0:1]
        g_beta_num = pack[1:2]
        sum_p = pack[2 : 2 + V]
        hist_y = pack[2 + V : 2 + 2 * V]

    nll_mean = float(total_nll.item()) / n_tot
    pen = 0.5 * (float(mu) / n_tot) * float((db_f64 * db_f64).sum().item())
    obj = nll_mean + pen

    g_log_beta = beta_f * (float(g_beta_num.item()) / n_tot)
    g_db = (sum_p - hist_y + float(mu) * db_f64) / n_tot
    g_db = g_db - g_db.mean()
    return obj, g_log_beta, g_db


@torch.no_grad()
def _maybe_build_logit_cache(
    H_local: torch.Tensor,
    W_base: torch.Tensor,
    chunk_tok: int = 1024,
    max_cache_bytes: int = 1536 * 1024 * 1024,
) -> torch.Tensor | None:
    n_loc = int(H_local.shape[0])
    V = int(W_base.shape[0])
    if n_loc <= 0 or (n_loc * V * 2) > int(max_cache_bytes):
        return None
    cache_dt = torch.bfloat16 if H_local.device.type == "cuda" else torch.float32
    try:
        z_cache = torch.empty((n_loc, V), device=H_local.device, dtype=cache_dt)
        for s in range(0, n_loc, chunk_tok):
            e = min(s + chunk_tok, n_loc)
            z_cache[s:e] = F.linear(H_local[s:e].to(W_base.dtype), W_base).to(cache_dt)
        return z_cache
    except RuntimeError:
        return None


@torch.no_grad()
def solve_distributed_map_tau_bias(
    H_local: torch.Tensor,
    y_local: torch.Tensor,
    W_base: torch.Tensor,
    b0_base: torch.Tensor | None,
    mu: float | None = 5.0,
    max_iter: int = 32,
    chunk_tok: int = 1024,
    beta_bounds: tuple[float, float] = (0.65, 1.45),
    lbfgs_m: int = 8,
    logits_cache: torch.Tensor | None = None,
) -> tuple[float, torch.Tensor, dict]:
    device = W_base.device
    V = int(W_base.shape[0])
    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    b0_f32 = (
        torch.zeros(V, device=device, dtype=torch.float32)
        if b0_base is None
        else b0_base.detach().to(device=device, dtype=torch.float32).reshape(V)
    )

    n_loc = torch.tensor([int(H_local.shape[0])], device=device, dtype=torch.float64)
    if use_ddp:
        dist.all_reduce(n_loc, op=dist.ReduceOp.SUM)
    n_tot = float(n_loc.item())
    if n_tot < 8.0:
        return 1.0, torch.zeros(V, device=device, dtype=torch.float32), {
            "n_tok": int(n_tot),
            "mu": mu,
            "beta": 1.0,
            "db_rms": 0.0,
            "db_max": 0.0,
            "nll_init": 0.0,
            "nll_final": 0.0,
        }

    lo_lb = math.log(float(beta_bounds[0]))
    hi_lb = math.log(float(beta_bounds[1]))
    zero_db = torch.zeros(V, device=device, dtype=torch.float64)

    if logits_cache is None and max_iter > 2:
        logits_cache = _maybe_build_logit_cache(H_local, W_base, chunk_tok=chunk_tok)

    nll_id, _, _ = _eval_map_obj_and_grad(
        H_local, y_local, W_base, b0_f32, 1.0, zero_db, 0.0, n_tot,
        chunk_tok, use_ddp, device, logits_cache=logits_cache,
    )

    # Exact 1D damped Newton on `log_beta` (`db == 0`).
    lb = 0.0
    for _ in range(8):
        beta_f = math.exp(lb)
        g1 = torch.zeros(1, device=device, dtype=torch.float64)
        h1 = torch.zeros(1, device=device, dtype=torch.float64)
        if H_local.shape[0] > 0:
            b_eff = (beta_f * b0_f32).unsqueeze(0)
            W_sc = None if logits_cache is not None else (W_base * beta_f)
            for s in range(0, H_local.shape[0], chunk_tok):
                e = min(s + chunk_tok, H_local.shape[0])
                yc = y_local[s:e]
                if logits_cache is not None:
                    z0 = logits_cache[s:e].to(torch.float32) + b0_f32.unsqueeze(0)
                    logits = z0 * beta_f
                else:
                    logits = F.linear(H_local[s:e].to(W_sc.dtype), W_sc).to(torch.float32) + b_eff
                    z0 = logits / max(beta_f, 1e-12)
                lse = torch.logsumexp(logits, dim=-1, keepdim=True)
                p = torch.exp(logits - lse)
                zy = z0.gather(1, yc.unsqueeze(1)).squeeze(1)
                ez = (p * z0).sum(dim=-1)
                ez2 = (p * (z0 * z0)).sum(dim=-1)
                var_z = torch.clamp(ez2 - ez * ez, min=0.0)
                g1 += (beta_f * (ez - zy)).to(torch.float64).sum()
                h1 += (beta_f * (ez - zy) + (beta_f * beta_f) * var_z).to(torch.float64).sum()
        if use_ddp:
            pk = torch.cat([g1, h1], dim=0)
            dist.all_reduce(pk, op=dist.ReduceOp.SUM)
            g1, h1 = pk[0:1], pk[1:2]
        grad_lb = float(g1.item()) / n_tot
        hess_lb = max(float(h1.item()) / n_tot, 1e-6)
        step_lb = max(-0.25, min(0.25, grad_lb / hess_lb))
        lb = max(lo_lb, min(hi_lb, lb - step_lb))
        if abs(step_lb) < 1e-5:
            break

    beta_tau = math.exp(lb)
    nll_tau, g_lb0, g_db0 = _eval_map_obj_and_grad(
        H_local, y_local, W_base, b0_f32, beta_tau, zero_db, 0.0 if mu is None else float(mu),
        n_tot, chunk_tok, use_ddp, device, logits_cache=logits_cache,
    )
    if nll_tau > nll_id:
        beta_tau = 1.0
        lb = 0.0
        nll_tau = nll_id
        _, g_lb0, g_db0 = _eval_map_obj_and_grad(
            H_local, y_local, W_base, b0_f32, 1.0, zero_db, 0.0 if mu is None else float(mu),
            n_tot, chunk_tok, use_ddp, device, logits_cache=logits_cache,
        )

    if mu is None:
        return beta_tau, torch.zeros(V, device=device, dtype=torch.float32), {
            "n_tok": int(n_tot),
            "mu": None,
            "beta": beta_tau,
            "db_rms": 0.0,
            "db_max": 0.0,
            "nll_init": nll_id,
            "nll_final": nll_tau,
        }

    mu_f = float(mu)
    sum_p0 = torch.zeros(V, device=device, dtype=torch.float64)
    if H_local.shape[0] > 0:
        b_eff0 = (beta_tau * b0_f32).unsqueeze(0)
        W_sc0 = None if logits_cache is not None else (W_base * beta_tau)
        for s in range(0, H_local.shape[0], chunk_tok):
            e = min(s + chunk_tok, H_local.shape[0])
            if logits_cache is not None:
                logits = logits_cache[s:e].to(torch.float32) * beta_tau + b_eff0
            else:
                logits = F.linear(H_local[s:e].to(W_sc0.dtype), W_sc0).to(torch.float32) + b_eff0
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            sum_p0 += torch.exp(logits - lse).to(torch.float64).sum(dim=0)
    if use_ddp:
        dist.all_reduce(sum_p0, op=dist.ReduceOp.SUM)
    p_bar = sum_p0 / n_tot
    diag_db = torch.clamp(p_bar * (1.0 - p_bar) + (mu_f / n_tot), min=max(mu_f / n_tot, 1e-6))
    inv_diag = torch.empty(1 + V, device=device, dtype=torch.float64)
    inv_diag[0] = 1.0 / 0.5
    inv_diag[1:] = 1.0 / diag_db

    x = torch.zeros(1 + V, device=device, dtype=torch.float64)
    x[0] = lb
    obj = nll_tau
    g = torch.empty(1 + V, device=device, dtype=torch.float64)
    g[0] = g_lb0
    g[1:] = g_db0

    s_hist: list[torch.Tensor] = []
    y_hist: list[torch.Tensor] = []
    rho_hist: list[float] = []

    for _ in range(max_iter):
        g_inf = float(g.abs().max().item())
        if g_inf < 1e-6:
            break

        q = g.clone()
        alphas = [0.0] * len(s_hist)
        for i in range(len(s_hist) - 1, -1, -1):
            a_i = rho_hist[i] * float(torch.dot(s_hist[i], q).item())
            alphas[i] = a_i
            q.add_(y_hist[i], alpha=-a_i)
        r = q * inv_diag
        for i in range(len(s_hist)):
            b_i = rho_hist[i] * float(torch.dot(y_hist[i], r).item())
            r.add_(s_hist[i], alpha=(alphas[i] - b_i))
        d = -r
        d[1:] -= d[1:].mean()
        if float(torch.dot(d, g).item()) >= 0.0:
            d = -(g * inv_diag)
            d[1:] -= d[1:].mean()

        dg = float(torch.dot(d, g).item())
        step = 1.0
        accepted = False
        x_new = x
        obj_new = obj
        g_new = g
        for _ls in range(8):
            x_try = x + step * d
            x_try[0] = torch.clamp(x_try[0], min=lo_lb, max=hi_lb)
            x_try[1:] -= x_try[1:].mean()
            beta_try = math.exp(float(x_try[0].item()))
            obj_try, g_lb_try, g_db_try = _eval_map_obj_and_grad(
                H_local, y_local, W_base, b0_f32, beta_try, x_try[1:], mu_f,
                n_tot, chunk_tok, use_ddp, device, logits_cache=logits_cache,
            )
            if obj_try <= obj + 1e-4 * step * dg:
                x_new = x_try
                obj_new = obj_try
                g_new = torch.empty_like(g)
                g_new[0] = g_lb_try
                g_new[1:] = g_db_try
                accepted = True
                break
            step *= 0.5

        if not accepted:
            break

        s_vec = x_new - x
        y_vec = g_new - g
        sy = float(torch.dot(s_vec, y_vec).item())
        rel_imp = (obj - obj_new) / max(abs(obj), 1e-8)
        x, obj, g = x_new, obj_new, g_new
        if sy > 1e-12:
            if len(s_hist) >= lbfgs_m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_vec)
            y_hist.append(y_vec)
            rho_hist.append(1.0 / sy)
        if rel_imp < 1e-7:
            break

    beta_fin = math.exp(float(x[0].item()))
    db_fin = x[1:] - x[1:].mean()
    nll_fin, _, _ = _eval_map_obj_and_grad(
        H_local, y_local, W_base, b0_f32, beta_fin, db_fin, 0.0,
        n_tot, chunk_tok, use_ddp, device, logits_cache=logits_cache,
    )
    db_rms = float(torch.sqrt((db_fin * db_fin).mean()).item())
    db_max = float(db_fin.abs().max().item())
    return beta_fin, db_fin.to(torch.float32), {
        "n_tok": int(n_tot),
        "mu": mu_f,
        "beta": beta_fin,
        "db_rms": db_rms,
        "db_max": db_max,
        "nll_init": nll_id,
        "nll_final": nll_fin,
    }


@torch.no_grad()
def calibrate_head_map_cv(
    H_fold_a: torch.Tensor,
    y_fold_a: torch.Tensor,
    H_fold_b: torch.Tensor,
    y_fold_b: torch.Tensor,
    W_base: torch.Tensor,
    b0_base: torch.Tensor | None,
    mu_grid: tuple = (None, 1.0, 2.0, 5.0, 15.0, 50.0),
    max_iter: int = 32,
    chunk_tok: int = 1024,
) -> tuple[float, torch.Tensor, dict]:
    """2-fold repo-disjoint OOF CV over `mu_grid` + refit on `A + B`."""
    t0 = time.perf_counter()
    device = W_base.device
    V = int(W_base.shape[0])
    use_ddp = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    b0_f32 = (
        torch.zeros(V, device=device, dtype=torch.float32)
        if b0_base is None
        else b0_base.detach().to(device=device, dtype=torch.float32).reshape(V)
    )

    cnt = torch.tensor([int(H_fold_a.shape[0]), int(H_fold_b.shape[0])], device=device, dtype=torch.float64)
    if use_ddp:
        dist.all_reduce(cnt, op=dist.ReduceOp.SUM)
    na, nb = float(cnt[0].item()), float(cnt[1].item())
    ntot = na + nb
    if na < 8.0 or nb < 8.0:
        H_all = torch.cat([H_fold_a, H_fold_b], dim=0)
        y_all = torch.cat([y_fold_a, y_fold_b], dim=0)
        beta_s, db_s, st = solve_distributed_map_tau_bias(
            H_all, y_all, W_base, b0_f32, mu=None, max_iter=max_iter, chunk_tok=chunk_tok,
        )
        st["cv_selected"] = "fallback_tau_only"
        st["wall_s"] = round(time.perf_counter() - t0, 3)
        return beta_s, db_s, st

    z_cache_a = _maybe_build_logit_cache(H_fold_a, W_base, chunk_tok=chunk_tok)
    z_cache_b = _maybe_build_logit_cache(H_fold_b, W_base, chunk_tok=chunk_tok)

    zero_db = torch.zeros(V, device=device, dtype=torch.float64)
    nll_id_a, _, _ = _eval_map_obj_and_grad(
        H_fold_a, y_fold_a, W_base, b0_f32, 1.0, zero_db, 0.0, na,
        chunk_tok, use_ddp, device, logits_cache=z_cache_a,
    )
    nll_id_b, _, _ = _eval_map_obj_and_grad(
        H_fold_b, y_fold_b, W_base, b0_f32, 1.0, zero_db, 0.0, nb,
        chunk_tok, use_ddp, device, logits_cache=z_cache_b,
    )
    oof_id = (na * nll_id_a + nb * nll_id_b) / ntot

    oof_scores: dict[str, float] = {"id": round(oof_id, 6)}
    best_oof = oof_id
    best_mu: str | float | None = "id"

    for mu in mu_grid:
        tag = "tau_only" if mu is None else f"mu={mu:g}"
        ba, dba, _ = solve_distributed_map_tau_bias(
            H_fold_a, y_fold_a, W_base, b0_f32, mu=mu, max_iter=max_iter,
            chunk_tok=chunk_tok, logits_cache=z_cache_a,
        )
        nll_b, _, _ = _eval_map_obj_and_grad(
            H_fold_b, y_fold_b, W_base, b0_f32, ba, dba.to(torch.float64), 0.0, nb,
            chunk_tok, use_ddp, device, logits_cache=z_cache_b,
        )

        bb, dbb, _ = solve_distributed_map_tau_bias(
            H_fold_b, y_fold_b, W_base, b0_f32, mu=mu, max_iter=max_iter,
            chunk_tok=chunk_tok, logits_cache=z_cache_b,
        )
        nll_a, _, _ = _eval_map_obj_and_grad(
            H_fold_a, y_fold_a, W_base, b0_f32, bb, dbb.to(torch.float64), 0.0, na,
            chunk_tok, use_ddp, device, logits_cache=z_cache_a,
        )

        oof_mu = (na * nll_a + nb * nll_b) / ntot
        oof_scores[tag] = round(oof_mu, 6)
        if oof_mu < best_oof - 1e-6:
            best_oof = oof_mu
            best_mu = mu

    if best_mu == "id":
        return 1.0, torch.zeros(V, device=device, dtype=torch.float32), {
            "cv_selected": "id",
            "oof_id_nll": round(oof_id, 6),
            "oof_best_nll": round(oof_id, 6),
            "oof_gain_nats": 0.0,
            "oof_scores": oof_scores,
            "beta": 1.0,
            "db_rms": 0.0,
            "db_max": 0.0,
            "n_tok": int(ntot),
            "nll_init": oof_id,
            "nll_final": oof_id,
            "wall_s": round(time.perf_counter() - t0, 3),
        }

    H_all = torch.cat([H_fold_a, H_fold_b], dim=0)
    y_all = torch.cat([y_fold_a, y_fold_b], dim=0)
    z_cache_all = (
        torch.cat([z_cache_a, z_cache_b], dim=0)
        if (z_cache_a is not None and z_cache_b is not None)
        else None
    )
    del z_cache_a, z_cache_b

    beta_star, db_star, st = solve_distributed_map_tau_bias(
        H_all, y_all, W_base, b0_f32, mu=best_mu, max_iter=max_iter,
        chunk_tok=chunk_tok, logits_cache=z_cache_all,
    )
    st.update({
        "cv_selected": "tau_only" if best_mu is None else f"mu={best_mu:g}",
        "oof_id_nll": round(oof_id, 6),
        "oof_best_nll": round(best_oof, 6),
        "oof_gain_nats": round(oof_id - best_oof, 6),
        "oof_scores": oof_scores,
        "wall_s": round(time.perf_counter() - t0, 3),
    })
    return beta_star, db_star, st


def split_val_sel_slices_two_folds(doc_slices: list, doc_repos: list | None = None) -> tuple[list, list]:
    """Deterministically splits `(ids_np, cats_np)` slices into two repo-disjoint token-balanced folds."""
    by_repo: dict[str, list] = {}
    for idx, sl in enumerate(doc_slices):
        rk = str(doc_repos[idx]) if (doc_repos is not None and idx < len(doc_repos) and doc_repos[idx]) else f"__doc_{idx}"
        by_repo.setdefault(rk, []).append(sl)
    repo_groups = sorted(
        by_repo.items(),
        key=lambda kv: (-sum(len(d[0]) for d in kv[1]), kv[0]),
    )
    fold_a: list = []
    fold_b: list = []
    tok_a = 0
    tok_b = 0
    for _rk, docs in repo_groups:
        grp_tok = sum(len(d[0]) for d in docs)
        if tok_a <= tok_b:
            fold_a.extend(docs)
            tok_a += grp_tok
        else:
            fold_b.extend(docs)
            tok_b += grp_tok
    if not fold_a or not fold_b:
        mid = max(1, len(doc_slices) // 2)
        return list(doc_slices[:mid]), list(doc_slices[mid:])
    return fold_a, fold_b


@torch.no_grad()
def collect_fold_args_hy(
    model: M.Inkling2Mini,
    doc_slices: list,
    pb_lens_gpu: torch.Tensor,
    seq_len: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Collects local rank's `<tool_args>` hidden rows `H` (`[N_loc, D]`), targets `y` (`[N_loc]`), and global `tot_bytes`."""
    D = int(model.c["hidden"])
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    was_train = model.training
    model.eval()
    S = max(1, int(seq_len) // 2)

    h_chunks: list[torch.Tensor] = []
    y_chunks: list[torch.Tensor] = []
    tot_bytes = torch.zeros(1, dtype=torch.float64, device=device)

    for j in range(rank, len(doc_slices), max(1, world)):
        d_toks, d_cats = doc_slices[j]
        L_doc = len(d_toks)
        if L_doc < 2:
            continue
        prev = 0
        start = 0
        while True:
            end = min(L_doc, start + seq_len)
            w_toks = d_toks[start:end]
            w_cats = d_cats[start:end]
            T_w = len(w_toks)
            if T_w >= 2:
                ids_t = torch.from_numpy(w_toks).to(device=device, dtype=torch.long)
                cats_t = torch.from_numpy(w_cats).to(device=device, dtype=torch.long)
                cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(ids_t, cu, max(1, mx))
                lo_pos = max(1, prev - start)
                if lo_pos < T_w:
                    tgt_all = ids_t[lo_pos:T_w]
                    cat_all = cats_t[lo_pos:T_w]
                    inp_prev = ids_t[lo_pos - 1 : T_w - 1]
                    valid_m = (inp_prev != eos_id) & (tgt_all != eos_id)
                    idx_a = torch.nonzero(valid_m & ((cat_all == 6) | (cat_all == 7)), as_tuple=False).squeeze(-1)
                    if idx_a.numel() > 0:
                        h_a = h[lo_pos - 1 : T_w - 1].index_select(0, idx_a).to(act_dt).contiguous()
                        tgt_a = tgt_all.index_select(0, idx_a)
                        tot_bytes[0] += pb_lens_gpu.index_select(0, tgt_a).to(torch.float64).sum()
                        h_chunks.append(h_a)
                        y_chunks.append(tgt_a)
            prev = end
            if end >= L_doc:
                break
            start += S

    if use_ddp and world > 1:
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()

    if not h_chunks:
        return (
            torch.empty((0, D), device=device, dtype=act_dt),
            torch.empty((0,), device=device, dtype=torch.long),
            float(tot_bytes[0].item()),
        )
    return torch.cat(h_chunks, dim=0), torch.cat(y_chunks, dim=0), float(tot_bytes[0].item())
