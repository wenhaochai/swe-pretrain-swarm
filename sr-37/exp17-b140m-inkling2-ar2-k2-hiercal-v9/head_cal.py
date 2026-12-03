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


@torch.no_grad()
def _eval_id_scale_obj_and_grad(
    U_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    K_local: Optional[torch.Tensor],
    alpha: torch.Tensor,
    chunk_size: int = 512,
    want_grad: bool = True,
    group=None,
) -> Tuple[float, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Exact distributed FP64 NLL and decoupled per-key (G, H) for logits = alpha[K] * U (K < 0 -> scale 1.0)."""
    device = alpha.device
    V = int(alpha.numel())
    n_loc = 0 if (U_local is None or Y_local is None or K_local is None) else int(Y_local.numel())
    alpha_f = alpha.float()

    nll_loc = torch.zeros((), dtype=torch.float64, device=device)
    g_loc = torch.zeros(V, dtype=torch.float64, device=device) if want_grad else None
    h_loc = torch.zeros(V, dtype=torch.float64, device=device) if want_grad else None

    if n_loc > 0:
        for c0 in range(0, n_loc, chunk_size):
            c1 = min(n_loc, c0 + chunk_size)
            uc = U_local[c0:c1].float()
            yc = Y_local[c0:c1].long()
            kc = K_local[c0:c1].long()
            valid = kc >= 0
            if bool(valid.all()):
                sc = alpha_f.index_select(0, kc)
            else:
                sc = torch.ones(c1 - c0, dtype=torch.float32, device=device)
                if bool(valid.any()):
                    sc[valid] = alpha_f.index_select(0, kc[valid])
            logits = uc * sc.unsqueeze(-1)
            lse = torch.logsumexp(logits, dim=-1)
            uy = logits.gather(1, yc[:, None])[:, 0]
            nll_loc.add_((lse - uy).sum(dtype=torch.float64))

            if want_grad and bool(valid.any()):
                probs = torch.softmax(logits, dim=-1)
                ez = (probs * uc).sum(dim=-1)
                zy = uc.gather(1, yc[:, None])[:, 0]
                ez2 = (probs * (uc * uc)).sum(dim=-1)
                g_pos = (ez - zy).double()
                h_pos = (ez2 - ez * ez).clamp(min=0.0).double()
                if bool(valid.all()):
                    g_loc.scatter_add_(0, kc, g_pos)
                    h_loc.scatter_add_(0, kc, h_pos)
                else:
                    kv = kc[valid]
                    g_loc.scatter_add_(0, kv, g_pos[valid])
                    h_loc.scatter_add_(0, kv, h_pos[valid])

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    if want_grad:
        buf = torch.empty(2 * V + 1, dtype=torch.float64, device=device)
        buf[0] = nll_loc
        buf[1 : 1 + V] = g_loc
        buf[1 + V :] = h_loc
        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(buf, src=0, group=group)
        return float(buf[0].item()), buf[1 : 1 + V], buf[1 + V :]
    else:
        buf = torch.stack([nll_loc])
        if is_dist:
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(buf, src=0, group=group)
        return float(buf[0].item()), None, None


@torch.no_grad()
def solve_distributed_id_scale(
    U_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    K_local: Optional[torch.Tensor],
    V: int,
    lam: float,
    device: torch.device,
    bounds: Tuple[float, float] = (0.55, 1.55),
    n_iter: int = 10,
    chunk_size: int = 512,
    group=None,
    prior: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact decoupled 1D damped Newton solver for per-key scale `alpha[k]` regularized toward `prior` (default 1.0)."""
    lo, hi = float(bounds[0]), float(bounds[1])
    lam_f = float(lam)
    if prior is not None:
        prior_d = prior.to(device=device, dtype=torch.float64).clamp(lo, hi)
        alpha = prior_d.clone()
    else:
        prior_d = None
        alpha = torch.ones(V, dtype=torch.float64, device=device)
    for _ in range(int(n_iter)):
        _, g_data, h_data = _eval_id_scale_obj_and_grad(
            U_local, Y_local, K_local, alpha, chunk_size=chunk_size, want_grad=True, group=group
        )
        g_tot = g_data + lam_f * (alpha - (prior_d if prior_d is not None else 1.0))
        h_tot = h_data + lam_f
        step = (g_tot / h_tot.clamp(min=1e-8)).clamp(-0.35, 0.35)
        alpha = (alpha - step).clamp(lo, hi)
        if float(step.abs().max().item()) < 1e-6:
            break
    out = alpha.to(dtype=torch.float32)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1:
        dist.broadcast(out, src=0, group=group)
    return out


def build_lexical_hierarchy(vocab_bytes: Sequence[bytes]) -> Tuple[torch.Tensor, int, torch.Tensor, int, torch.Tensor]:
    """Data-free 3-level lexical hierarchy over token bytes (zero hardcoded tool/arg/path names).

    Level 1 (`role_map[v]`): ByteLenBucket (4) x CharRoleClass (8) = 32 coarse classes.
    Level 2 (`canon_map[v]`): Canonical case/whitespace-folded subword surface class.
    Returns `(role_map[V], n_roles, canon_map[V], n_canon, canon_to_role[n_canon])`.
    """
    V = len(vocab_bytes)
    role_ids = [0] * V
    canon_ids = [0] * V
    canon_dict = {}
    canon_to_role_list = []

    for tid, raw in enumerate(vocab_bytes):
        b = bytes(raw) if raw is not None else b""
        n = len(b)
        if n <= 1:
            lb = 0
        elif n <= 3:
            lb = 1
        elif n <= 7:
            lb = 2
        else:
            lb = 3

        if n == 0:
            rc = 0
        elif all(c in (9, 10, 13, 32) for c in b):
            rc = 1  # pure whitespace / newline
        elif all(48 <= c <= 57 for c in b):
            rc = 2  # pure digits
        elif all((65 <= c <= 90) or (97 <= c <= 122) or c == 95 for c in b):
            rc = 3  # pure identifier letters/_
        elif b[0] in (9, 10, 13, 32) and any((65 <= c <= 90) or (97 <= c <= 122) for c in b):
            rc = 4  # leading-space word
        elif all(c < 48 or (57 < c < 65) or (90 < c < 95) or c == 96 or (122 < c < 128) for c in b):
            rc = 5  # pure ASCII punctuation/delimiters
        elif any(c >= 128 for c in b):
            rc = 6  # non-ASCII / high bytes
        else:
            rc = 7  # mixed alnum/punct
        r_id = lb * 8 + rc
        role_ids[tid] = r_id

        key = b.strip().lower()
        if not key:
            key = b
        cid = canon_dict.get(key)
        if cid is None:
            cid = len(canon_dict)
            canon_dict[key] = cid
            canon_to_role_list.append(r_id)
        canon_ids[tid] = cid

    return (
        torch.tensor(role_ids, dtype=torch.long),
        32,
        torch.tensor(canon_ids, dtype=torch.long),
        max(1, len(canon_to_role_list)),
        torch.tensor(canon_to_role_list, dtype=torch.long),
    )


def _map_keys_nonneg(K_local: Optional[torch.Tensor], lut: torch.Tensor) -> Optional[torch.Tensor]:
    if K_local is None:
        return None
    kc = K_local.long()
    out = torch.full_like(kc, -1)
    valid = kc >= 0
    if bool(valid.any()):
        out[valid] = lut.index_select(0, kc[valid])
    return out


@torch.no_grad()
def solve_distributed_hier_id_scale(
    U_local: Optional[torch.Tensor],
    Y_local: Optional[torch.Tensor],
    K_local: Optional[torch.Tensor],
    V: int,
    lam1: float,
    lam2: float,
    lam3: float,
    role_map: torch.Tensor,
    n_roles: int,
    canon_map: torch.Tensor,
    n_canon: int,
    canon_to_role: torch.Tensor,
    device: torch.device,
    bounds: Tuple[float, float] = (0.55, 1.55),
    n_iter: int = 10,
    chunk_size: int = 512,
    group=None,
) -> torch.Tensor:
    """3-level convex Empirical-Bayes Newton solver: Role (L1) -> CanonSubword (L2) -> TokenID (L3)."""
    K_r = _map_keys_nonneg(K_local, role_map)
    a_r = solve_distributed_id_scale(
        U_local, Y_local, K_r, n_roles, lam1, device,
        bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group, prior=None,
    )
    prior_c = a_r.index_select(0, canon_to_role)
    K_c = _map_keys_nonneg(K_local, canon_map)
    a_c = solve_distributed_id_scale(
        U_local, Y_local, K_c, n_canon, lam2, device,
        bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group, prior=prior_c,
    )
    prior_v = a_c.index_select(0, canon_map)
    return solve_distributed_id_scale(
        U_local, Y_local, K_local, V, lam3, device,
        bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group, prior=prior_v,
    )


def _cat_nonempty(a: Optional[torch.Tensor], b: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    parts = [t for t in (a, b) if (t is not None and t.numel() > 0)]
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


@torch.no_grad()
def _scale_logits_by_key(
    U: Optional[torch.Tensor],
    K: Optional[torch.Tensor],
    alpha: torch.Tensor,
) -> Optional[torch.Tensor]:
    if U is None or K is None or U.numel() == 0:
        return U
    out = U.clone()
    kc = K.long()
    valid = kc >= 0
    if bool(valid.all()):
        out.mul_(alpha.index_select(0, kc).to(dtype=out.dtype).unsqueeze(-1))
    elif bool(valid.any()):
        out[valid] *= alpha.index_select(0, kc[valid]).to(dtype=out.dtype).unsqueeze(-1)
    return out


@torch.no_grad()
def calibrate_post_id_tau_cv(
    H_A: Optional[torch.Tensor],
    Y_A: Optional[torch.Tensor],
    X_A: Optional[torch.Tensor],
    XP_A: Optional[torch.Tensor],
    bytes_A_local: int,
    H_B: Optional[torch.Tensor],
    Y_B: Optional[torch.Tensor],
    X_B: Optional[torch.Tensor],
    XP_B: Optional[torch.Tensor],
    bytes_B_local: int,
    W_folded: torch.Tensor,
    b_folded: Optional[torch.Tensor] = None,
    lam_grid: Sequence[float] = (15.0, 50.0, 150.0, 450.0, 1200.0, 3000.0),
    enable_2lag: bool = True,
    bounds: Tuple[float, float] = (0.55, 1.55),
    min_gain_fold: float = 5e-5,
    min_gain_cv: float = 1e-4,
    min_total_bytes: int = 2048,
    n_iter: int = 10,
    chunk_size: int = 512,
    max_logit_cache_bytes: int = 512 * 1024 * 1024,
    group=None,
    vocab_bytes: Optional[Sequence[bytes]] = None,
    hier_lam_triples: Sequence[Tuple[float, float, float]] = (
        (30.0, 100.0, 300.0),
        (50.0, 200.0, 600.0),
        (100.0, 400.0, 1200.0),
    ),
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], dict]:
    """2-fold repo-disjoint CV with strict BOTH-folds gate for post-J8 `id_inv_tau[x_t]` + nested `id_inv_tau_prev[x_{t-1}]`.

    When `vocab_bytes` is provided, flat Empirical-Bayes (`lam_grid`) and 3-level data-free lexical
    Hierarchical Empirical-Bayes (`Role -> CanonSubword -> TokenID`, `hier_lam_triples`) compete
    head-to-head on exact 2-fold repo-disjoint CV so the stronger prior wins automatically.
    """
    t0 = time.perf_counter()
    device = W_folded.device
    V = int(W_folded.shape[0])
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    b_t = torch.tensor([float(bytes_A_local), float(bytes_B_local)], dtype=torch.float64, device=device)
    if is_dist:
        dist.all_reduce(b_t, op=dist.ReduceOp.SUM, group=group)
        dist.broadcast(b_t, src=0, group=group)
    bA_tot = float(b_t[0].item())
    bB_tot = float(b_t[1].item())
    tot_bytes = int(round(bA_tot + bB_tot))
    if tot_bytes < int(min_total_bytes) or bA_tot <= 0.0 or bB_tot <= 0.0:
        return None, None, {"active_id0": False, "active_id1": False, "reason": "insufficient_bytes", "bytes": tot_bytes}

    U_A = _maybe_build_logit_cache(H_A, W_folded, b_folded, chunk_size, max_logit_cache_bytes)
    U_B = _maybe_build_logit_cache(H_B, W_folded, b_folded, chunk_size, max_logit_cache_bytes)
    # Synchronize cache availability across ranks (if any rank couldn't cache, skip cleanly without hang)
    has_cache = torch.tensor(
        [1.0 if ((H_A is None or U_A is not None) and (H_B is None or U_B is not None)) else 0.0],
        dtype=torch.float32, device=device,
    )
    if is_dist:
        dist.all_reduce(has_cache, op=dist.ReduceOp.MIN, group=group)
    if float(has_cache.item()) < 0.5:
        return None, None, {"active_id0": False, "active_id1": False, "reason": "logit_cache_oom", "bytes": tot_bytes}

    hier_maps = None
    if vocab_bytes is not None and len(vocab_bytes) == V and len(hier_lam_triples) > 0:
        r_map, n_roles, c_map, n_canon, c2r = build_lexical_hierarchy(vocab_bytes)
        hier_maps = (r_map.to(device), n_roles, c_map.to(device), n_canon, c2r.to(device))

    ln2 = math.log(2.0)
    ones = torch.ones(V, dtype=torch.float32, device=device)
    nll0_A, _, _ = _eval_id_scale_obj_and_grad(U_A, Y_A, X_A, ones, chunk_size=chunk_size, want_grad=False, group=group)
    nll0_B, _, _ = _eval_id_scale_obj_and_grad(U_B, Y_B, X_B, ones, chunk_size=chunk_size, want_grad=False, group=group)
    ref_A = nll0_A / (ln2 * bA_tot)
    ref_B = nll0_B / (ln2 * bB_tot)
    ref_cv = (nll0_A + nll0_B) / (ln2 * (bA_tot + bB_tot))

    best0_cv = ref_cv
    best0_spec = None  # ("flat", lam) or ("hier", (l1, l2, l3))
    best0_oos_A, best0_oos_B = ref_A, ref_B
    best0_aA, best0_aB = ones, ones
    cands0 = {}
    for lam in lam_grid:
        aA = solve_distributed_id_scale(U_A, Y_A, X_A, V, lam, device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group)
        aB = solve_distributed_id_scale(U_B, Y_B, X_B, V, lam, device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group)
        nll_on_B, _, _ = _eval_id_scale_obj_and_grad(U_B, Y_B, X_B, aA, chunk_size=chunk_size, want_grad=False, group=group)
        nll_on_A, _, _ = _eval_id_scale_obj_and_grad(U_A, Y_A, X_A, aB, chunk_size=chunk_size, want_grad=False, group=group)
        oos_A = nll_on_A / (ln2 * bA_tot)
        oos_B = nll_on_B / (ln2 * bB_tot)
        cv = (nll_on_A + nll_on_B) / (ln2 * (bA_tot + bB_tot))
        cands0[f"lam_{float(lam):g}"] = round(cv, 6)
        if cv < best0_cv:
            best0_cv, best0_spec, best0_oos_A, best0_oos_B = cv, ("flat", float(lam)), oos_A, oos_B
            best0_aA, best0_aB = aA, aB

    if hier_maps is not None:
        r_map, n_roles, c_map, n_canon, c2r = hier_maps
        for l1, l2, l3 in hier_lam_triples:
            aA = solve_distributed_hier_id_scale(
                U_A, Y_A, X_A, V, l1, l2, l3, r_map, n_roles, c_map, n_canon, c2r,
                device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group,
            )
            aB = solve_distributed_hier_id_scale(
                U_B, Y_B, X_B, V, l1, l2, l3, r_map, n_roles, c_map, n_canon, c2r,
                device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group,
            )
            nll_on_B, _, _ = _eval_id_scale_obj_and_grad(U_B, Y_B, X_B, aA, chunk_size=chunk_size, want_grad=False, group=group)
            nll_on_A, _, _ = _eval_id_scale_obj_and_grad(U_A, Y_A, X_A, aB, chunk_size=chunk_size, want_grad=False, group=group)
            oos_A = nll_on_A / (ln2 * bA_tot)
            oos_B = nll_on_B / (ln2 * bB_tot)
            cv = (nll_on_A + nll_on_B) / (ln2 * (bA_tot + bB_tot))
            cands0[f"hier_{l1:g}_{l2:g}_{l3:g}"] = round(cv, 6)
            if cv < best0_cv:
                best0_cv, best0_spec, best0_oos_A, best0_oos_B = cv, ("hier", (float(l1), float(l2), float(l3))), oos_A, oos_B
                best0_aA, best0_aB = aA, aB

    active_id0 = (
        best0_spec is not None
        and best0_oos_A < ref_A - float(min_gain_fold)
        and best0_oos_B < ref_B - float(min_gain_fold)
        and best0_cv < ref_cv - float(min_gain_cv)
    )

    U_all = _cat_nonempty(U_A, U_B)
    Y_all = _cat_nonempty(Y_A, Y_B)
    X_all = _cat_nonempty(X_A, X_B)
    XP_all = _cat_nonempty(XP_A, XP_B)

    a0_full = None
    if active_id0:
        if best0_spec[0] == "hier":
            l1, l2, l3 = best0_spec[1]
            r_map, n_roles, c_map, n_canon, c2r = hier_maps
            a0_full = solve_distributed_hier_id_scale(
                U_all, Y_all, X_all, V, l1, l2, l3, r_map, n_roles, c_map, n_canon, c2r,
                device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group,
            )
        else:
            a0_full = solve_distributed_id_scale(
                U_all, Y_all, X_all, V, best0_spec[1], device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group
            )
        uA_in = _scale_logits_by_key(U_A, X_A, best0_aA)
        uB_in = _scale_logits_by_key(U_B, X_B, best0_aB)
        uB_oos = _scale_logits_by_key(U_B, X_B, best0_aA)
        uA_oos = _scale_logits_by_key(U_A, X_A, best0_aB)
        uAll_s = _scale_logits_by_key(U_all, X_all, a0_full)
        del U_A, U_B, U_all
        ref1_A, ref1_B, ref1_cv = best0_oos_A, best0_oos_B, best0_cv
    else:
        uA_in, uB_in, uA_oos, uB_oos, uAll_s = U_A, U_B, U_A, U_B, U_all
        ref1_A, ref1_B, ref1_cv = ref_A, ref_B, ref_cv

    active_id1 = False
    a1_full = None
    best1_spec = None
    best1_cv = ref1_cv
    cands1 = {}
    if enable_2lag and (XP_A is not None or XP_B is not None):
        best1_oos_A, best1_oos_B = ref1_A, ref1_B
        for lam in lam_grid:
            a1A = solve_distributed_id_scale(uA_in, Y_A, XP_A, V, lam, device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group)
            a1B = solve_distributed_id_scale(uB_in, Y_B, XP_B, V, lam, device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group)
            nll_on_B, _, _ = _eval_id_scale_obj_and_grad(uB_oos, Y_B, XP_B, a1A, chunk_size=chunk_size, want_grad=False, group=group)
            nll_on_A, _, _ = _eval_id_scale_obj_and_grad(uA_oos, Y_A, XP_A, a1B, chunk_size=chunk_size, want_grad=False, group=group)
            oos_A = nll_on_A / (ln2 * bA_tot)
            oos_B = nll_on_B / (ln2 * bB_tot)
            cv = (nll_on_A + nll_on_B) / (ln2 * (bA_tot + bB_tot))
            cands1[f"lam_{float(lam):g}"] = round(cv, 6)
            if cv < best1_cv:
                best1_cv, best1_spec, best1_oos_A, best1_oos_B = cv, ("flat", float(lam)), oos_A, oos_B

        if hier_maps is not None:
            r_map, n_roles, c_map, n_canon, c2r = hier_maps
            for l1, l2, l3 in hier_lam_triples:
                a1A = solve_distributed_hier_id_scale(
                    uA_in, Y_A, XP_A, V, l1, l2, l3, r_map, n_roles, c_map, n_canon, c2r,
                    device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group,
                )
                a1B = solve_distributed_hier_id_scale(
                    uB_in, Y_B, XP_B, V, l1, l2, l3, r_map, n_roles, c_map, n_canon, c2r,
                    device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group,
                )
                nll_on_B, _, _ = _eval_id_scale_obj_and_grad(uB_oos, Y_B, XP_B, a1A, chunk_size=chunk_size, want_grad=False, group=group)
                nll_on_A, _, _ = _eval_id_scale_obj_and_grad(uA_oos, Y_A, XP_A, a1B, chunk_size=chunk_size, want_grad=False, group=group)
                oos_A = nll_on_A / (ln2 * bA_tot)
                oos_B = nll_on_B / (ln2 * bB_tot)
                cv = (nll_on_A + nll_on_B) / (ln2 * (bA_tot + bB_tot))
                cands1[f"hier_{l1:g}_{l2:g}_{l3:g}"] = round(cv, 6)
                if cv < best1_cv:
                    best1_cv, best1_spec, best1_oos_A, best1_oos_B = cv, ("hier", (float(l1), float(l2), float(l3))), oos_A, oos_B

        active_id1 = (
            best1_spec is not None
            and best1_oos_A < ref1_A - float(min_gain_fold)
            and best1_oos_B < ref1_B - float(min_gain_fold)
            and best1_cv < ref1_cv - float(min_gain_cv)
        )
        if active_id1:
            if best1_spec[0] == "hier":
                l1, l2, l3 = best1_spec[1]
                r_map, n_roles, c_map, n_canon, c2r = hier_maps
                a1_full = solve_distributed_hier_id_scale(
                    uAll_s, Y_all, XP_all, V, l1, l2, l3, r_map, n_roles, c_map, n_canon, c2r,
                    device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group,
                )
            else:
                a1_full = solve_distributed_id_scale(
                    uAll_s, Y_all, XP_all, V, best1_spec[1], device, bounds=bounds, n_iter=n_iter, chunk_size=chunk_size, group=group
                )

    info = {
        "active_id0": bool(active_id0),
        "active_id1": bool(active_id1),
        "ref_cv_bpb": round(ref_cv, 6),
        "id0_cv_bpb": round(best0_cv if active_id0 else ref_cv, 6),
        "id1_cv_bpb": round(best1_cv if active_id1 else (best0_cv if active_id0 else ref_cv), 6),
        "delta_id0": round((best0_cv - ref_cv) if active_id0 else 0.0, 6),
        "delta_id1": round((best1_cv - ref1_cv) if active_id1 else 0.0, 6),
        "lam0": best0_spec if active_id0 else None,
        "lam1": best1_spec if active_id1 else None,
        "id0_std": round(float(a0_full.std().item()), 4) if a0_full is not None else 0.0,
        "id1_std": round(float(a1_full.std().item()), 4) if a1_full is not None else 0.0,
        "cands0": cands0,
        "cands1": cands1,
        "eval_s": round(time.perf_counter() - t0, 2),
    }
    return a0_full, a1_full, info


@torch.no_grad()
def _eval_ens_fold_nll(
    H_list: Sequence[Optional[torch.Tensor]],
    Y_local: Optional[torch.Tensor],
    S_list: Sequence[Optional[torch.Tensor]],
    W_t_list: Sequence[torch.Tensor],
    b_list: Sequence[Optional[torch.Tensor]],
    weights: Sequence[float],
    beta_geo: float,
    tau_ens: float = 1.0,
    chunk_size: int = 256,
    group=None,
) -> float:
    """Exact distributed FP64 NLL of Hybrid Linear + PoE + tau_ens over `K` members in bounded VRAM."""
    device = W_t_list[0].device
    n_loc = 0 if (Y_local is None) else int(Y_local.numel())
    active = [(k, float(w)) for k, w in enumerate(weights) if float(w) > 0.0]
    w_sum = sum(w for _, w in active)
    active = [(k, w / w_sum) for k, w in active]
    bg = min(1.0, max(0.0, float(beta_geo)))
    inv_tau = (1.0 / float(tau_ens)) if (float(tau_ens) > 0.0 and float(tau_ens) != 1.0) else 1.0
    log_1mbg = math.log(max(1e-12, 1.0 - bg)) if (0.0 < bg < 1.0) else 0.0
    log_bg = math.log(max(1e-12, bg)) if (0.0 < bg < 1.0) else 0.0
    use_cuda_mm = (device.type == "cuda")

    nll_loc = torch.zeros((), dtype=torch.float64, device=device)
    if n_loc > 0:
        for c0 in range(0, n_loc, chunk_size):
            c1 = min(n_loc, c0 + chunk_size)
            yc = Y_local[c0:c1].long()
            lp_lin = None
            logit_poe = None
            for k, wk in active:
                hk = H_list[k][c0:c1]
                W_t = W_t_list[k]
                if use_cuda_mm and W_t.dtype == torch.bfloat16:
                    cur = torch.mm(hk.to(torch.bfloat16), W_t, out_dtype=torch.float32)
                else:
                    cur = (hk.float() @ W_t.float())
                bk = b_list[k]
                if bk is not None:
                    cur.add_(bk)
                sk = S_list[k]
                if sk is not None:
                    cur.mul_(sk[c0:c1].unsqueeze(-1))
                lp_k = torch.log_softmax(cur, dim=-1)
                if bg < 1.0:
                    term = lp_k + math.log(wk)
                    lp_lin = term if lp_lin is None else torch.logaddexp(lp_lin, term)
                if bg > 0.0:
                    if logit_poe is None:
                        logit_poe = lp_k * wk
                    else:
                        logit_poe.add_(lp_k, alpha=wk)
            if bg <= 0.0:
                mix = lp_lin
            elif bg >= 1.0:
                mix = torch.log_softmax(logit_poe, dim=-1)
            else:
                lp_poe = torch.log_softmax(logit_poe, dim=-1)
                mix = torch.logaddexp(lp_lin + log_1mbg, lp_poe + log_bg)
            if inv_tau != 1.0:
                mix = mix * inv_tau
                lse = torch.logsumexp(mix, dim=-1)
                uy = mix.gather(1, yc[:, None])[:, 0]
                nll_loc.add_((lse - uy).sum(dtype=torch.float64))
            else:
                uy = mix.gather(1, yc[:, None])[:, 0]
                nll_loc.add_((-uy).sum(dtype=torch.float64))

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    buf = torch.stack([nll_loc])
    if is_dist:
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
        dist.broadcast(buf, src=0, group=group)
    return float(buf[0].item())


@torch.no_grad()
def _fit_simplex_linear_em(
    LP_y_local: Optional[torch.Tensor],
    K: int,
    device: torch.device,
    n_iter: int = 35,
    group=None,
) -> list:
    """Exact distributed EM on the simplex maximizing sum_t log(sum_k w_k exp(LP_y[t, k]))."""
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    w = torch.full((K,), 1.0 / float(K), dtype=torch.float64, device=device)
    for _ in range(int(n_iter)):
        acc = torch.zeros(K + 1, dtype=torch.float64, device=device)
        if LP_y_local is not None and LP_y_local.numel() > 0:
            log_w = torch.log(w.clamp(min=1e-12)).unsqueeze(0)
            lw = LP_y_local.double() + log_w
            resp = torch.softmax(lw, dim=-1)
            acc[:K] = resp.sum(dim=0)
            acc[K] = float(LP_y_local.shape[0])
        if is_dist:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(acc, src=0, group=group)
        n_tot = float(acc[K].item())
        if n_tot <= 0.0:
            break
        w = (acc[:K] / n_tot).clamp(min=1e-4)
        w = w / w.sum()
    return [float(x) for x in w.tolist()]


@torch.no_grad()
def calibrate_ensemble_hybrid_cv(
    H_A_list: Sequence[Optional[torch.Tensor]],
    Y_A: Optional[torch.Tensor],
    S_A_list: Sequence[Optional[torch.Tensor]],
    bytes_A_local: int,
    H_B_list: Sequence[Optional[torch.Tensor]],
    Y_B: Optional[torch.Tensor],
    S_B_list: Sequence[Optional[torch.Tensor]],
    bytes_B_local: int,
    W_t_list: Sequence[torch.Tensor],
    b_list: Sequence[Optional[torch.Tensor]],
    beta_geo_grid: Sequence[float] = (0.0, 0.20, 0.40, 0.65, 1.0),
    tau_grid: Sequence[float] = (0.94, 0.97, 1.00, 1.03, 1.06),
    min_gain_fold: float = 2e-5,
    min_total_bytes: int = 2048,
    chunk_size: int = 256,
    group=None,
) -> Tuple[list, float, float, dict]:
    """2-fold repo-disjoint CV selector for `(weights, beta_geo, tau_ens)` with best-single-member safety gate."""
    t0 = time.perf_counter()
    K = len(W_t_list)
    device = W_t_list[0].device
    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size(group) > 1
    b_t = torch.tensor([float(bytes_A_local), float(bytes_B_local)], dtype=torch.float64, device=device)
    if is_dist:
        dist.all_reduce(b_t, op=dist.ReduceOp.SUM, group=group)
        dist.broadcast(b_t, src=0, group=group)
    bA_tot = float(b_t[0].item())
    bB_tot = float(b_t[1].item())
    tot_bytes = int(round(bA_tot + bB_tot))
    if K <= 1 or tot_bytes < int(min_total_bytes) or bA_tot <= 0.0 or bB_tot <= 0.0:
        return [1.0 / max(1, K)] * K, 0.0, 1.0, {"reason": "fallback_equal", "bytes": tot_bytes}

    ln2 = math.log(2.0)

    def _collect_lpy(H_list, Y_loc, S_list):
        if Y_loc is None or Y_loc.numel() == 0:
            return None
        n_loc = int(Y_loc.numel())
        use_cuda_mm = (device.type == "cuda")
        out = torch.empty((n_loc, K), dtype=torch.float32, device=device)
        for c0 in range(0, n_loc, chunk_size):
            c1 = min(n_loc, c0 + chunk_size)
            yc = Y_loc[c0:c1].long()
            for k in range(K):
                hk = H_list[k][c0:c1]
                W_t = W_t_list[k]
                cur = torch.mm(hk.to(torch.bfloat16), W_t, out_dtype=torch.float32) if (use_cuda_mm and W_t.dtype == torch.bfloat16) else (hk.float() @ W_t.float())
                if b_list[k] is not None:
                    cur.add_(b_list[k])
                if S_list[k] is not None:
                    cur.mul_(S_list[k][c0:c1].unsqueeze(-1))
                lse = torch.logsumexp(cur, dim=-1)
                uy = cur.gather(1, yc[:, None])[:, 0]
                out[c0:c1, k] = uy - lse
        return out

    LPy_A = _collect_lpy(H_A_list, Y_A, S_A_list)
    LPy_B = _collect_lpy(H_B_list, Y_B, S_B_list)
    LPy_all = _cat_nonempty(LPy_A, LPy_B)

    # 1. Evaluate every individual member on folds A & B
    single_A, single_B, single_cv = [], [], []
    for k in range(K):
        nA = float((-LPy_A[:, k].double()).sum().item()) if LPy_A is not None else 0.0
        nB = float((-LPy_B[:, k].double()).sum().item()) if LPy_B is not None else 0.0
        st = torch.tensor([nA, nB], dtype=torch.float64, device=device)
        if is_dist:
            dist.all_reduce(st, op=dist.ReduceOp.SUM, group=group)
            dist.broadcast(st, src=0, group=group)
        sA = float(st[0].item()) / (ln2 * bA_tot)
        sB = float(st[1].item()) / (ln2 * bB_tot)
        sCV = float((st[0] + st[1]).item()) / (ln2 * (bA_tot + bB_tot))
        single_A.append(sA); single_B.append(sB); single_cv.append(sCV)
    best_single_k = min(range(K), key=lambda k: single_cv[k])
    best_single_cv = single_cv[best_single_k]
    best_single_A = single_A[best_single_k]
    best_single_B = single_B[best_single_k]

    # 2. Candidate weight vectors: equal + fold-fitted EM simplex (OOS) + shrunk EM
    w_eq = [1.0 / float(K)] * K
    w_em_A = _fit_simplex_linear_em(LPy_A, K, device, group=group)
    w_em_B = _fit_simplex_linear_em(LPy_B, K, device, group=group)
    w_em_full = _fit_simplex_linear_em(LPy_all, K, device, group=group)
    w_shrunk_A = [0.5 * a + 0.5 * e for a, e in zip(w_em_A, w_eq)]
    w_shrunk_B = [0.5 * b + 0.5 * e for b, e in zip(w_em_B, w_eq)]
    w_shrunk_full = [0.5 * f + 0.5 * e for f, e in zip(w_em_full, w_eq)]

    weight_modes = [
        ("equal", w_eq, w_eq, w_eq),
        ("em_simplex", w_em_A, w_em_B, w_em_full),
        ("em_shrunk", w_shrunk_A, w_shrunk_B, w_shrunk_full),
    ]

    best_cv = best_single_cv
    best_oos_A = best_single_A
    best_oos_B = best_single_B
    best_choice = ("single", [1.0 if i == best_single_k else 0.0 for i in range(K)], 0.0)
    cand_cv = {f"member_{k}": round(single_cv[k], 6) for k in range(K)}

    for wname, wA, wB, wFull in weight_modes:
        for bg in beta_geo_grid:
            nll_on_B = _eval_ens_fold_nll(H_B_list, Y_B, S_B_list, W_t_list, b_list, wA, bg, 1.0, chunk_size=chunk_size, group=group)
            nll_on_A = _eval_ens_fold_nll(H_A_list, Y_A, S_A_list, W_t_list, b_list, wB, bg, 1.0, chunk_size=chunk_size, group=group)
            oos_A = nll_on_A / (ln2 * bA_tot)
            oos_B = nll_on_B / (ln2 * bB_tot)
            cv = (nll_on_A + nll_on_B) / (ln2 * (bA_tot + bB_tot))
            cand_cv[f"{wname}_bg{bg:.2f}"] = round(cv, 6)
            if cv < best_cv:
                best_cv, best_oos_A, best_oos_B = cv, oos_A, oos_B
                best_choice = (wname, wFull, float(bg))

    use_ens = (
        best_choice[0] != "single"
        and best_oos_A < best_single_A - float(min_gain_fold)
        and best_oos_B < best_single_B - float(min_gain_fold)
        and best_cv < best_single_cv - float(min_gain_fold)
    )
    if use_ens:
        chosen_mode, chosen_w, chosen_bg = best_choice
    else:
        chosen_mode = f"single_{best_single_k}"
        chosen_w = [1.0 if i == best_single_k else 0.0 for i in range(K)]
        chosen_bg = 0.0
        best_cv, best_oos_A, best_oos_B = best_single_cv, best_single_A, best_single_B

    # 3. Optional post-mix global tau_ens 2-fold CV check
    chosen_tau = 1.0
    tau_cv_best = best_cv
    if use_ens and len(tau_grid) > 1:
        best_tau_A = min(
            tau_grid,
            key=lambda t: _eval_ens_fold_nll(H_A_list, Y_A, S_A_list, W_t_list, b_list, chosen_w, chosen_bg, t, chunk_size=chunk_size, group=group),
        )
        best_tau_B = min(
            tau_grid,
            key=lambda t: _eval_ens_fold_nll(H_B_list, Y_B, S_B_list, W_t_list, b_list, chosen_w, chosen_bg, t, chunk_size=chunk_size, group=group),
        )
        tA_on_B = _eval_ens_fold_nll(H_B_list, Y_B, S_B_list, W_t_list, b_list, chosen_w, chosen_bg, best_tau_A, chunk_size=chunk_size, group=group) / (ln2 * bB_tot)
        tB_on_A = _eval_ens_fold_nll(H_A_list, Y_A, S_A_list, W_t_list, b_list, chosen_w, chosen_bg, best_tau_B, chunk_size=chunk_size, group=group) / (ln2 * bA_tot)
        t_cv = (tB_on_A * bA_tot + tA_on_B * bB_tot) / (bA_tot + bB_tot)
        if tB_on_A < best_oos_A - float(min_gain_fold) and tA_on_B < best_oos_B - float(min_gain_fold) and t_cv < best_cv - float(min_gain_fold):
            chosen_tau = 0.5 * (float(best_tau_A) + float(best_tau_B))
            tau_cv_best = t_cv

    info = {
        "active_ens": bool(use_ens),
        "chosen_mode": chosen_mode,
        "weights": [round(w, 4) for w in chosen_w],
        "beta_geo": round(chosen_bg, 4),
        "tau_ens": round(chosen_tau, 4),
        "single_cv_bpbs": [round(x, 6) for x in single_cv],
        "best_single_k": int(best_single_k),
        "best_single_cv": round(best_single_cv, 6),
        "ens_cv_bpb": round(tau_cv_best, 6),
        "delta_vs_best_single": round(tau_cv_best - best_single_cv, 6),
        "cands": cand_cv,
        "bytes": tot_bytes,
        "eval_s": round(time.perf_counter() - t0, 2),
    }
    return chosen_w, chosen_bg, chosen_tau, info
