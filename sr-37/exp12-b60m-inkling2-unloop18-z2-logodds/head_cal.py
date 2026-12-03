"""Zero-autograd, DDP bit-exact Round-18 `J8` globally convex MAP head calibration (`0.000s` eval overhead).

Solves on strictly repo-disjoint held-out unseen `<tool_args>` tokens:
    min_{beta in [0.50, 1.50], db in R^V}  sum_t CE(beta * z_t + db, y_t) + 0.5 * mu * ||db||_2^2
with 2-fold repo-disjoint cross-validation over `mu_grid = (None, 1.0, 2.0, 5.0, 15.0, 50.0)`,
strict CV safety gates against identity and `tau_only`, and full `A+B` refit folded directly
into `(lm_head.weight, head_bias)` before checkpoint save (100% Pure-Static Group B).
"""

import math
import time
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist


@torch.no_grad()
def _eval_map_obj_and_grad(
    H_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    W: torch.Tensor,
    b0: Optional[torch.Tensor],
    beta: float,
    db: Optional[torch.Tensor],
    Z_cache: Optional[torch.Tensor] = None,
    chunk_size: int = 512,
    want_grad: bool = True,
    want_hbb: bool = False,
    group=None,
) -> Tuple[float, float, Optional[torch.Tensor], float, int]:
    """Evaluate exact distributed data NLL and gradients w.r.t. `(beta, db)` in FP64 with zero autograd."""
    device = W.device
    V = int(W.shape[0])
    n_loc = 0 if (Y_local is None) else int(Y_local.numel())
    use_cuda_mm = (device.type == "cuda") and (Z_cache is None)
    W_t = (W.to(torch.bfloat16).t() if use_cuda_mm else W.float().t()) if Z_cache is None else None
    b0_f = b0.float() if (b0 is not None and Z_cache is None) else None
    db_f = db.float() if (db is not None) else None

    nll_loc = torch.zeros((), dtype=torch.float64, device=device)
    g_beta_loc = torch.zeros((), dtype=torch.float64, device=device)
    h_bb_loc = torch.zeros((), dtype=torch.float64, device=device)
    g_db_loc = torch.zeros(V, dtype=torch.float64, device=device) if (want_grad and db is not None) else None

    if n_loc > 0:
        for c0 in range(0, n_loc, chunk_size):
            c1 = min(n_loc, c0 + chunk_size)
            yc = Y_local[c0:c1]
            if Z_cache is not None:
                zc = Z_cache[c0:c1].float()
            else:
                hc = H_local[c0:c1]
                if use_cuda_mm:
                    zc = torch.mm(hc.to(torch.bfloat16), W_t, out_dtype=torch.float32)
                else:
                    zc = hc.float() @ W_t
                if b0_f is not None:
                    zc.add_(b0_f)

            uc = zc * float(beta)
            if db_f is not None:
                uc.add_(db_f)
            lse = torch.logsumexp(uc, dim=-1)
            u_y = uc.gather(1, yc[:, None])[:, 0]
            nll_loc.add_((lse - u_y).sum(dtype=torch.float64))

            if want_grad or want_hbb:
                probs = torch.softmax(uc, dim=-1)
                ez = (probs * zc).sum(dim=-1)
                z_y = zc.gather(1, yc[:, None])[:, 0]
                if want_grad:
                    g_beta_loc.add_((ez - z_y).sum(dtype=torch.float64))
                    if g_db_loc is not None:
                        g_db_loc.add_(probs.sum(dim=0, dtype=torch.float64))
                        g_db_loc.scatter_add_(0, yc, -torch.ones_like(yc, dtype=torch.float64))
                if want_hbb:
                    ez2 = (probs * (zc * zc)).sum(dim=-1)
                    h_bb_loc.add_((ez2 - ez * ez).clamp(min=0.0).sum(dtype=torch.float64))

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    if g_db_loc is not None:
        buf = torch.empty(V + 4, dtype=torch.float64, device=device)
        buf[0] = nll_loc
        buf[1] = g_beta_loc
        buf[2] = h_bb_loc
        buf[3] = float(n_loc)
        buf[4:] = g_db_loc
        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(buf, src=0, group=group)
        return float(buf[0].item()), float(buf[1].item()), buf[4:], float(buf[2].item()), int(round(float(buf[3].item())))
    else:
        buf = torch.stack([nll_loc, g_beta_loc, h_bb_loc, torch.tensor(float(n_loc), dtype=torch.float64, device=device)])
        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(buf, src=0, group=group)
        return float(buf[0].item()), float(buf[1].item()), None, float(buf[2].item()), int(round(float(buf[3].item())))


@torch.no_grad()
def _maybe_build_logit_cache(
    H_local: Optional[torch.Tensor],
    W: torch.Tensor,
    b0: Optional[torch.Tensor],
    chunk_size: int,
    max_logit_cache_bytes: int,
) -> Optional[torch.Tensor]:
    if H_local is None or H_local.numel() == 0:
        return None
    n_loc = int(H_local.shape[0])
    V = int(W.shape[0])
    if (n_loc * V * 4) > int(max_logit_cache_bytes):
        return None
    device = W.device
    use_cuda_mm = (device.type == "cuda")
    W_t = W.to(torch.bfloat16).t() if use_cuda_mm else W.float().t()
    b0_f = b0.float() if (b0 is not None) else None
    Z_cache = torch.empty((n_loc, V), dtype=torch.float32, device=device)
    for c0 in range(0, n_loc, chunk_size):
        c1 = min(n_loc, c0 + chunk_size)
        hc = H_local[c0:c1]
        zc = torch.mm(hc.to(torch.bfloat16), W_t, out_dtype=torch.float32) if use_cuda_mm else (hc.float() @ W_t)
        if b0_f is not None:
            zc.add_(b0_f)
        Z_cache[c0:c1] = zc
    return Z_cache


@torch.no_grad()
def solve_distributed_map_tau_bias(
    H_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    W: torch.Tensor,
    b0: Optional[torch.Tensor] = None,
    mu: Optional[float] = 2.0,
    beta_bounds: Tuple[float, float] = (0.50, 1.50),
    max_iter: int = 25,
    history_size: int = 10,
    chunk_size: int = 512,
    max_logit_cache_bytes: int = 512 * 1024 * 1024,
    Z_cache: Optional[torch.Tensor] = None,
    group=None,
) -> Tuple[float, Optional[torch.Tensor]]:
    """Solve exact globally convex distributed MAP calibration `(beta, db)`."""
    device = W.device
    V = int(W.shape[0])
    b_lo, b_hi = float(beta_bounds[0]), float(beta_bounds[1])
    fit_bias = (mu is not None) and math.isfinite(float(mu)) and (float(mu) > 0.0)
    mu_f = float(mu) if fit_bias else 0.0

    if Z_cache is None:
        Z_cache = _maybe_build_logit_cache(H_local, W, b0, chunk_size, max_logit_cache_bytes)

    if not fit_bias:
        beta = 1.0
        for _ in range(max_iter):
            f0, gb, _, hbb, n_tot = _eval_map_obj_and_grad(
                H_local, Y_local, W, b0, beta, None, Z_cache=Z_cache,
                chunk_size=chunk_size, want_grad=True, want_hbb=True, group=group,
            )
            if n_tot <= 0 or abs(gb) < 1e-6 * max(1.0, float(n_tot)):
                break
            step = max(-0.35, min(0.35, -gb / max(1e-6, hbb)))
            alpha = 1.0
            accepted = False
            for _ls in range(8):
                cand = max(b_lo, min(b_hi, beta + alpha * step))
                if abs(cand - beta) < 1e-9:
                    break
                f1, _, _, _, _ = _eval_map_obj_and_grad(
                    H_local, Y_local, W, b0, cand, None, Z_cache=Z_cache,
                    chunk_size=chunk_size, want_grad=False, want_hbb=False, group=group,
                )
                if f1 <= f0 + 1e-4 * gb * (cand - beta):
                    beta = cand
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                break
        if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
            bt = torch.tensor([beta], dtype=torch.float64, device=device)
            dist.broadcast(bt, src=0, group=group)
            beta = float(bt.item())
        return float(max(b_lo, min(b_hi, beta))), None

    db = torch.zeros(V, dtype=torch.float64, device=device)
    beta = 1.0
    f0, gb0, gdb0, hbb0, n_tot = _eval_map_obj_and_grad(
        H_local, Y_local, W, b0, beta, db, Z_cache=Z_cache,
        chunk_size=chunk_size, want_grad=True, want_hbb=True, group=group,
    )
    if n_tot <= 0:
        return 1.0, torch.zeros(V, dtype=torch.float32, device=device)

    s_beta = math.sqrt(mu_f / max(mu_f, hbb0, 1.0))
    x = torch.empty(V + 1, dtype=torch.float64, device=device)
    x[0] = 0.0
    x[1:] = db

    def _f_and_g(xv: torch.Tensor) -> Tuple[float, torch.Tensor]:
        bt = max(b_lo, min(b_hi, 1.0 + s_beta * float(xv[0].item())))
        dbv = xv[1:]
        fd, gb, gdb, _, _ = _eval_map_obj_and_grad(
            H_local, Y_local, W, b0, bt, dbv, Z_cache=Z_cache,
            chunk_size=chunk_size, want_grad=True, want_hbb=False, group=group,
        )
        f_tot = fd + 0.5 * mu_f * float((dbv * dbv).sum().item())
        g = torch.empty(V + 1, dtype=torch.float64, device=device)
        g[0] = s_beta * gb
        g[1:] = gdb + mu_f * dbv
        return f_tot, g

    f_cur = f0 + 0.5 * mu_f * float((db * db).sum().item())
    g_cur = torch.empty(V + 1, dtype=torch.float64, device=device)
    g_cur[0] = s_beta * gb0
    g_cur[1:] = gdb0 + mu_f * db

    s_hist, y_hist, rho_hist = [], [], []
    h0_scale = 1.0 / max(mu_f, 1.0)
    tol = 1e-4 * math.sqrt(float(max(1, n_tot)))

    for _it in range(max_iter):
        gnorm = float(torch.linalg.vector_norm(g_cur).item())
        if gnorm < tol:
            break
        q = g_cur.clone()
        alphas = []
        for s_k, y_k, rho_k in zip(reversed(s_hist), reversed(y_hist), reversed(rho_hist)):
            a_k = rho_k * float(torch.dot(s_k, q).item())
            alphas.append(a_k)
            q.add_(y_k, alpha=-a_k)
        r = q * h0_scale
        for s_k, y_k, rho_k, a_k in zip(s_hist, y_hist, rho_hist, reversed(alphas)):
            b_k = rho_k * float(torch.dot(y_k, r).item())
            r.add_(s_k, alpha=(a_k - b_k))
        d = -r

        dg = float(torch.dot(d, g_cur).item())
        if dg >= 0.0:
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()
            d = -g_cur * h0_scale
            dg = float(torch.dot(d, g_cur).item())
            if dg >= 0.0:
                break

        step_a = 1.0
        accepted = False
        for _ls in range(10):
            x_new = x + step_a * d
            bt_clamped = max(b_lo, min(b_hi, 1.0 + s_beta * float(x_new[0].item())))
            x_new[0] = (bt_clamped - 1.0) / s_beta
            f_new, g_new = _f_and_g(x_new)
            if f_new <= f_cur + 1e-4 * float(torch.dot(g_cur, x_new - x).item()):
                s_k = x_new - x
                y_k = g_new - g_cur
                sy = float(torch.dot(s_k, y_k).item())
                yy = float(torch.dot(y_k, y_k).item())
                if sy > 1e-12 and yy > 1e-18:
                    if len(s_hist) >= history_size:
                        s_hist.pop(0)
                        y_hist.pop(0)
                        rho_hist.pop(0)
                    s_hist.append(s_k)
                    y_hist.append(y_k)
                    rho_hist.append(1.0 / sy)
                    h0_scale = sy / yy
                x, f_cur, g_cur = x_new, f_new, g_new
                accepted = True
                break
            step_a *= 0.5
        if not accepted:
            break

    beta_out = float(max(b_lo, min(b_hi, 1.0 + s_beta * float(x[0].item()))))
    db_out = x[1:]
    db_out = (db_out - db_out.mean()).clamp(-4.0, 4.0).to(dtype=torch.float32)

    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        bt = torch.tensor([beta_out], dtype=torch.float32, device=device)
        dist.broadcast(bt, src=0, group=group)
        dist.broadcast(db_out, src=0, group=group)
        beta_out = float(bt.item())
    return beta_out, db_out


@torch.no_grad()
def calibrate_head_map_cv(
    H_A: Optional[torch.Tensor],
    Y_A: Optional[torch.Tensor],
    bytes_A_local: int,
    H_B: Optional[torch.Tensor],
    Y_B: Optional[torch.Tensor],
    bytes_B_local: int,
    W: torch.Tensor,
    b0: Optional[torch.Tensor] = None,
    mu_grid: Sequence[Optional[float]] = (None, 1.0, 2.0, 5.0, 15.0, 50.0),
    beta_bounds: Tuple[float, float] = (0.50, 1.50),
    min_gain_tau: float = 2e-5,
    min_gain_db: float = 5e-5,
    min_total_bytes: int = 2048,
    max_iter: int = 25,
    chunk_size: int = 512,
    max_logit_cache_bytes: int = 512 * 1024 * 1024,
    group=None,
) -> Tuple[float, Optional[torch.Tensor], dict]:
    """2-fold repo-disjoint CV selection + full `A+B` refit of Round-18 `J8` MAP `(beta*, db*)`."""
    t0 = time.perf_counter()
    device = W.device
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    b_t = torch.tensor([float(bytes_A_local), float(bytes_B_local)], dtype=torch.float64, device=device)
    if is_dist:
        dist.all_reduce(b_t, op=dist.ReduceOp.SUM, group=group)
        dist.broadcast(b_t, src=0, group=group)
    tot_bytes = int(round(float((b_t[0] + b_t[1]).item())))
    if tot_bytes <= 0:
        return 1.0, None, {"active_tau": False, "active_db": False, "reason": "zero_bytes"}

    scale_bpb = 1.0 / (math.log(2.0) * float(tot_bytes))
    Z_A = _maybe_build_logit_cache(H_A, W, b0, chunk_size, max_logit_cache_bytes)
    Z_B = _maybe_build_logit_cache(H_B, W, b0, chunk_size, max_logit_cache_bytes)

    nll_id_A, _, _, _, nA = _eval_map_obj_and_grad(
        H_A, Y_A, W, b0, 1.0, None, Z_cache=Z_A, chunk_size=chunk_size, want_grad=False, group=group
    )
    nll_id_B, _, _, _, nB = _eval_map_obj_and_grad(
        H_B, Y_B, W, b0, 1.0, None, Z_cache=Z_B, chunk_size=chunk_size, want_grad=False, group=group
    )
    if nA < 64 or nB < 64:
        return 1.0, None, {"active_tau": False, "active_db": False, "reason": "too_few_arg_toks", "nA": nA, "nB": nB, "bytes": tot_bytes}

    id_cv_bpb = (nll_id_A + nll_id_B) * scale_bpb
    cand_cv = {"id": round(id_cv_bpb, 6)}
    tau_only_bpb = id_cv_bpb
    best_mu = None
    best_bpb = id_cv_bpb
    tau_only_found = False

    for mu in mu_grid:
        tag = "tau_only" if (mu is None or not math.isfinite(float(mu))) else f"mu_{float(mu):g}"
        beta_A, db_A = solve_distributed_map_tau_bias(
            H_A, Y_A, W, b0, mu=mu, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_A, group=group,
        )
        beta_B, db_B = solve_distributed_map_tau_bias(
            H_B, Y_B, W, b0, mu=mu, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_B, group=group,
        )
        nll_on_B, _, _, _, _ = _eval_map_obj_and_grad(
            H_B, Y_B, W, b0, beta_A, db_A, Z_cache=Z_B, chunk_size=chunk_size, want_grad=False, group=group
        )
        nll_on_A, _, _, _, _ = _eval_map_obj_and_grad(
            H_A, Y_A, W, b0, beta_B, db_B, Z_cache=Z_A, chunk_size=chunk_size, want_grad=False, group=group
        )
        cv_bpb = (nll_on_A + nll_on_B) * scale_bpb
        cand_cv[tag] = round(cv_bpb, 6)
        if tag == "tau_only":
            tau_only_bpb = cv_bpb
            tau_only_found = True
        if cv_bpb < best_bpb:
            best_bpb = cv_bpb
            best_mu = mu

    H_all = Y_all = Z_all = None
    parts_H = [t for t in (H_A, H_B) if (t is not None and t.numel() > 0)]
    parts_Y = [t for t in (Y_A, Y_B) if (t is not None and t.numel() > 0)]
    if parts_H and parts_Y:
        H_all = torch.cat(parts_H, dim=0)
        Y_all = torch.cat(parts_Y, dim=0)
        if Z_A is not None and Z_B is not None:
            Z_all = torch.cat([Z_A, Z_B], dim=0)
        elif Z_A is not None and (H_B is None or H_B.numel() == 0):
            Z_all = Z_A
        elif Z_B is not None and (H_A is None or H_A.numel() == 0):
            Z_all = Z_B
    del Z_A, Z_B

    info = {
        "active_tau": False,
        "active_db": False,
        "nA": nA,
        "nB": nB,
        "bytes": tot_bytes,
        "id_cv_bpb": round(id_cv_bpb, 6),
        "tau_cv_bpb": round(tau_only_bpb, 6),
        "best_cv_bpb": round(best_bpb, 6),
        "delta_vs_id": round(best_bpb - id_cv_bpb, 6),
        "delta_vs_tau": round(best_bpb - tau_only_bpb, 6),
        "chosen_mu": None,
        "cv_cands": cand_cv,
    }

    if tot_bytes < int(min_total_bytes):
        info["eval_s"] = round(time.perf_counter() - t0, 2)
        info["reason"] = "below_min_total_bytes"
        return 1.0, None, info

    if (
        best_mu is not None
        and math.isfinite(float(best_mu))
        and best_bpb < min(id_cv_bpb, tau_only_bpb) - float(min_gain_db)
    ):
        beta_full, db_full = solve_distributed_map_tau_bias(
            H_all, Y_all, W, b0, mu=best_mu, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_all, group=group,
        )
        info["active_tau"] = True
        info["active_db"] = True
        info["chosen_mu"] = float(best_mu)
        info["beta_full"] = round(beta_full, 5)
        info["db_std"] = round(float(db_full.std().item()), 4)
        info["db_max_abs"] = round(float(db_full.abs().max().item()), 4)
        info["eval_s"] = round(time.perf_counter() - t0, 2)
        return beta_full, db_full, info

    if tau_only_found and tau_only_bpb < id_cv_bpb - float(min_gain_tau):
        beta_full, _ = solve_distributed_map_tau_bias(
            H_all, Y_all, W, b0, mu=None, beta_bounds=beta_bounds, max_iter=max_iter,
            chunk_size=chunk_size, Z_cache=Z_all, group=group,
        )
        info["active_tau"] = True
        info["chosen_mu"] = "tau_only"
        info["beta_full"] = round(beta_full, 5)
        info["eval_s"] = round(time.perf_counter() - t0, 2)
        return beta_full, None, info

    info["eval_s"] = round(time.perf_counter() - t0, 2)
    return 1.0, None, info
