"""Zero-Staleness Last-Layer SwiGLU + Norms + 3TS Conjugate-Head Causal Dynamic Evaluation.

Exploits the Hybrid Copy-GAU + SwiGLU architecture (sr-40): Layer L-1's nonlinear SwiGLU FFN
(w_gate, w_up, w_down, post_mlp_layernorm) + final_norm + lm_head sit strictly AFTER the last
attention layer (`x_mid, h_mlp`). Adapting these 39.8M parameters causally per 32K session incurs:
- ZERO KV-cache staleness
- ZERO attention recomputation
- EXACT causal_max_diff == 0.0 (chunk [a, b) emits outputs strictly before updating on ids[a+1:b+1])
- Exact single-chunk RMS preconditioning (`v_chunk`) eliminating the ~45x batch-vs-chunk mismatch
  and rare-row explosion diagnosed by sr-38 (#5f4b2b5) and sr-44 (#ef92280).
"""
import math
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.no_grad()
def static_final_mlp_and_norm(model, x_mid: torch.Tensor, h_mlp: torch.Tensor) -> torch.Tensor:
    """Exact static Layer L-1 SwiGLU + post_mlp_layernorm + final_norm from (x_mid, h_mlp)."""
    blk = model.layers[-1]
    dt = h_mlp.dtype
    D = x_mid.shape[-1]
    eps = float(blk.eps)
    if blk.mlp_dim > 0:
        g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        u = F.linear(h_mlp, blk.w_up.weight.to(dt))
        act = (F.silu(g.float()) * u.float()).to(dt)
        o_mlp = F.linear(act, blk.w_down.weight.to(dt))
        x_out = x_mid + F.rms_norm(o_mlp.float(), (D,), weight=blk.post_mlp_layernorm.float(), eps=eps).to(dt)
    else:
        x_out = x_mid
    return F.rms_norm(x_out.float(), (D,), weight=model.norm.float(), eps=eps).to(dt)


def measure_swiglu_chunk_rms(
    model,
    toks,
    offs: np.ndarray,
    train_docs: np.ndarray,
    ctok,
    role_tbl: dict,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    seed: int = 0,
    ref_chunk: int = 256,
    n_chunks_total: int = 64,
    w_think_ident: float = 0.12,
):
    """Measures exact per-parameter single-chunk (`ref_chunk`) gradient mean-square `v_chunk`
    for Layer L-1 SwiGLU + norms strictly on training docs (`train_docs`, excluding holdout).
    """
    import model as M

    blk = model.layers[-1]
    if blk.mlp_dim <= 0:
        return None

    T_max = int(model.c["seq_len"])
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(T_max, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    D = int(model.c["hidden"])
    eps = float(blk.eps)

    wg0 = blk.w_gate.weight.detach().float()
    wu0 = blk.w_up.weight.detach().float()
    wd0 = blk.w_down.weight.detach().float()
    lnp0 = blk.post_mlp_layernorm.detach().float()
    lnf0 = model.norm.detach().float()
    Wh0 = model.lm_head.weight.detach().float()

    acc = [
        torch.zeros_like(wg0, dtype=torch.float64),
        torch.zeros_like(wu0, dtype=torch.float64),
        torch.zeros_like(wd0, dtype=torch.float64),
        torch.zeros_like(lnp0, dtype=torch.float64),
        torch.zeros_like(lnf0, dtype=torch.float64),
    ]
    n_found = 0
    per_rank = max(2, (int(n_chunks_total) + max(1, world) - 1) // max(1, world))
    rng = np.random.default_rng((int(seed), 77113, int(rank)))
    n_avail = len(train_docs)
    if n_avail == 0:
        return None

    neg_ones = torch.full((ref_chunk, 1), -1.0, dtype=torch.float32, device=device)

    for _ in range(per_rank * 2):
        if n_found >= per_rank:
            break
        doc = int(train_docs[int(rng.integers(n_avail))])
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo <= ref_chunk + 2:
            continue
        if hi - lo > T_max:
            lo += int(rng.integers(hi - lo - T_max + 1))
            hi = lo + T_max
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        T = len(ids_np)
        w_np, reset_np = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=w_think_ident)
        # Find chunks with meaningful causal role weight
        valid_starts = []
        for a in range(0, T - ref_chunk - 1, ref_chunk):
            b = a + ref_chunk
            if reset_np[a + 1:b + 1].any():
                continue
            if float(w_np[a + 1:b + 1].sum()) > 4.0:
                valid_starts.append(a)
        if not valid_starts:
            continue

        ids_1d = torch.from_numpy(ids_np).to(device)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
            cos = rope_cos.index_select(0, pos)
            sin = rope_sin.index_select(0, pos)
            lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
            sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
            x_mid, h_mlp = model.hidden(
                ids_1d, cos, sin, dk, cu, max(1, T),
                log_pos=lp, sink_local=sl, return_pre_final_mlp=True,
            )
            dt = h_mlp.dtype
            Wh_dt = Wh0.to(dt)

        # Sample up to 2 active chunks per doc to save forward time
        pick_k = min(2, len(valid_starts), per_rank - n_found)
        chosen = rng.choice(valid_starts, size=pick_k, replace=False)
        for a in chosen:
            a = int(a)
            b = a + ref_chunk
            with torch.enable_grad():
                wg = wg0.detach().clone().requires_grad_(True)
                wu = wu0.detach().clone().requires_grad_(True)
                wd = wd0.detach().clone().requires_grad_(True)
                lnp = lnp0.detach().clone().requires_grad_(True)
                lnf = lnf0.detach().clone().requires_grad_(True)
                hm = h_mlp[a:b].detach()
                xm = x_mid[a:b].detach()
                g_act = F.linear(hm, wg.to(dt))
                u_act = F.linear(hm, wu.to(dt))
                act = (F.silu(g_act.float()) * u_act.float()).to(dt)
                o_mlp = F.linear(act, wd.to(dt))
                x_out = xm + F.rms_norm(o_mlp.float(), (D,), weight=lnp, eps=eps).to(dt)
                h_c = F.rms_norm(x_out.float(), (D,), weight=lnf, eps=eps).to(dt)

                with torch.no_grad():
                    logits_c = (h_c.detach() @ Wh_dt.t()).float()
                    tgt_c = ids_1d[a + 1:b + 1]
                    wc = w_tgt[a + 1:b + 1]
                    dl = torch.softmax(logits_c, dim=-1)
                    dl.scatter_add_(1, tgt_c[:, None], neg_ones)
                    dl.mul_((wc * (1.0 / float(ref_chunk)))[:, None])
                    dh_c = torch.mm(dl.to(dt), Wh_dt)

                grads = torch.autograd.grad(h_c, (wg, wu, wd, lnp, lnf), grad_outputs=dh_c)
            for idx_p, gp in enumerate(grads):
                acc[idx_p].add_(gp.detach().double().square())
            n_found += 1

    cnt_t = torch.tensor([float(n_found)], dtype=torch.float64, device=device)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        for t in acc:
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
    tot_n = float(cnt_t.item())
    if tot_n < 1.0:
        return {
            "v_gate": torch.ones_like(wg0),
            "v_up": torch.ones_like(wu0),
            "v_down": torch.ones_like(wd0),
            "v_lnp": torch.ones_like(lnp0),
            "v_lnf": torch.ones_like(lnf0),
            "ref_chunk": int(ref_chunk),
            "n_chunks": 0,
        }
    inv_n = 1.0 / tot_n
    return {
        "v_gate": (acc[0] * inv_n).float().clamp(min=1e-20),
        "v_up": (acc[1] * inv_n).float().clamp(min=1e-20),
        "v_down": (acc[2] * inv_n).float().clamp(min=1e-20),
        "v_lnp": (acc[3] * inv_n).float().clamp(min=1e-20),
        "v_lnf": (acc[4] * inv_n).float().clamp(min=1e-20),
        "ref_chunk": int(ref_chunk),
        "n_chunks": int(round(tot_n)),
    }


def dyn_swiglu_head_eval(
    model,
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    mlp_v_chunk: dict,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
    return_hidden: bool = False,
):
    """Zero-Staleness Causal Dynamic Evaluation over Layer L-1 SwiGLU + Norms + 3TS Conjugate-Head.

    Strictly causal (`causal_max_diff == 0.0`): chunk [a, b) emits `logits[a:b]` and `h[a:b]`
    strictly before taking any gradient step on targets `ids_1d[a+1 : b+1]`.
    Never mutates `model` parameters (100% stateless across `M.logits` calls).
    """
    import model as M

    T, D = x_mid.shape
    dt = h_mlp.dtype
    dev = x_mid.device
    Wh0 = model.lm_head.weight.detach().float()
    V = Wh0.shape[0]
    blk = model.layers[-1]

    chunk = max(64, int(dyn_cfg.get("chunk", 256)))
    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.0)) if (blk.mlp_dim > 0 and mlp_v_chunk is not None) else 0.0
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    use_head = (eta_u + eta_f + eta_s) > 0.0
    use_mlp = lr_mlp > 0.0

    # Fast path 1: static
    if (not use_mlp and not use_head) or T <= chunk:
        h_static = static_final_mlp_and_norm(model, x_mid, h_mlp)
        out = torch.empty((T, V), dtype=torch.float32, device=dev)
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            out[i:i + 4096] = (h_static[i:i + 4096] @ W_dt.t()).float()
        return (out, h_static) if return_hidden else out

    # Fast path 2: head-only 3TS (reuse fast zero-autograd kernel)
    if not use_mlp:
        h_static = static_final_mlp_and_norm(model, x_mid, h_mlp)
        out = M.dyn_logits_from_h_static(
            Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
        )
        return (out, h_static) if return_hidden else out

    # Full Zero-Staleness SwiGLU_11 + Norms (+ optional 3TS Head) causal loop
    eps = float(blk.eps)
    dec_mlp = float(dyn_cfg.get("dec_mlp", 0.015))
    c_damp = float(dyn_cfg.get("mlp_damp", 0.5))
    step_clip_mlp = float(dyn_cfg.get("step_clip_mlp", 0.025))
    max_drift_mlp = float(dyn_cfg.get("max_drift_mlp", 0.15))
    ln_lr_mult = float(dyn_cfg.get("ln_lr_mult", 0.25))

    p0_list = [
        blk.w_gate.weight.detach().float(),
        blk.w_up.weight.detach().float(),
        blk.w_down.weight.detach().float(),
        blk.post_mlp_layernorm.detach().float(),
        model.norm.detach().float(),
    ]
    v_keys = ("v_gate", "v_up", "v_down", "v_lnp", "v_lnf")
    ref_chunk = float(mlp_v_chunk.get("ref_chunk", 256))
    scale_c = math.sqrt(ref_chunk / float(chunk))

    denoms = []
    lr_scales = []
    p0_norms = []
    deltas = []
    for idx_p, (p0, vk) in enumerate(zip(p0_list, v_keys)):
        vp = mlp_v_chunk[vk].to(device=dev, dtype=torch.float32)
        v_mean = vp.mean().clamp(min=1e-20)
        denom = torch.sqrt(vp + c_damp * v_mean) * scale_c
        denoms.append(denom.clamp(min=1e-12))
        w_rms = float(p0.square().mean().sqrt().clamp(min=1e-6).item())
        p_norm = float(torch.linalg.vector_norm(p0).clamp(min=1e-8).item())
        lr_mult = ln_lr_mult if idx_p >= 3 else 1.0
        lr_scales.append(lr_mlp * lr_mult * w_rms)
        p0_norms.append(p_norm)
        deltas.append(torch.zeros_like(p0))

    # Optional 3TS spherical escape-conjugate head state
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))
    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = use_head and (gamma_conj > 0.0) and (bij_lut is not None)

    W_cur = Wh0.clone() if use_head else Wh0
    if use_head:
        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0 / r0_head
        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    sched = M._precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev) if return_hidden else None

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        need_grad = (b < T) and do_upd
        if need_grad:
            with torch.enable_grad():
                wg = (p0_list[0] + deltas[0]).detach().requires_grad_(True)
                wu = (p0_list[1] + deltas[1]).detach().requires_grad_(True)
                wd = (p0_list[2] + deltas[2]).detach().requires_grad_(True)
                lnp = (p0_list[3] + deltas[3]).detach().requires_grad_(True)
                lnf = (p0_list[4] + deltas[4]).detach().requires_grad_(True)
                hm = h_mlp[a:b].detach()
                xm = x_mid[a:b].detach()
                g_act = F.linear(hm, wg.to(dt))
                u_act = F.linear(hm, wu.to(dt))
                act = (F.silu(g_act.float()) * u_act.float()).to(dt)
                o_mlp = F.linear(act, wd.to(dt))
                x_out = xm + F.rms_norm(o_mlp.float(), (D,), weight=lnp, eps=eps).to(dt)
                h_c = F.rms_norm(x_out.float(), (D,), weight=lnf, eps=eps).to(dt)
        else:
            with torch.no_grad():
                hm = h_mlp[a:b]
                xm = x_mid[a:b]
                g_act = F.linear(hm, (p0_list[0] + deltas[0]).to(dt))
                u_act = F.linear(hm, (p0_list[1] + deltas[1]).to(dt))
                act = (F.silu(g_act.float()) * u_act.float()).to(dt)
                o_mlp = F.linear(act, (p0_list[2] + deltas[2]).to(dt))
                x_out = xm + F.rms_norm(o_mlp.float(), (D,), weight=(p0_list[3] + deltas[3]), eps=eps).to(dt)
                h_c = F.rms_norm(x_out.float(), (D,), weight=(p0_list[4] + deltas[4]), eps=eps).to(dt)

        h_c_det = h_c.detach()
        W_dt = W_cur.to(dt)
        logits_c = (h_c_det @ W_dt.t()).float()
        out[a:b] = logits_c
        if h_out is not None:
            h_out[a:b] = h_c_det

        if b >= T:
            break

        if has_rst:
            for d_p in deltas:
                d_p.zero_()
            if use_head:
                if delta_u is not None:
                    delta_u.zero_()
                if delta_f is not None:
                    delta_f.zero_()
                if delta_s is not None:
                    delta_s.zero_()
                acc_g2.zero_()
                if not do_upd:
                    W_cur.copy_(Wh0)
                    continue
        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1:b + 1]
        wc = w_tgt[a + 1:b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0
        inv_m = 1.0 / float(max(1, m))
        scale_w = (wc * inv_m)[:, None]

        probs_c = torch.softmax(logits_c, dim=-1)
        # Pure CE gradient for SwiGLU_11 + Norms
        if use_head and (use_conj or abs(gamma_neg - 1.0) > 1e-6):
            dl_ce = probs_c.clone()
        else:
            dl_ce = probs_c
        dl_ce.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
        dl_ce.mul_(scale_w)

        dh_c = torch.mm(dl_ce.to(dt), W_dt)
        with torch.enable_grad():
            grads = torch.autograd.grad(h_c, (wg, wu, wd, lnp, lnf), grad_outputs=dh_c)

        dec_keep = max(0.0, 1.0 - dec_mlp * eff_gate)
        for idx_p, gp in enumerate(grads):
            step_p = (gp.detach().float() / denoms[idx_p]) * lr_scales[idx_p]
            s_norm = torch.linalg.vector_norm(step_p)
            step_p.mul_(torch.clamp((step_clip_mlp * p0_norms[idx_p]) / s_norm.clamp(min=1e-12), max=1.0))
            d_p = deltas[idx_p]
            d_p.mul_(dec_keep).sub_(step_p)
            d_norm = torch.linalg.vector_norm(d_p)
            d_p.mul_(torch.clamp((max_drift_mlp * p0_norms[idx_p]) / d_norm.clamp(min=1e-12), max=1.0))

        # Optional 3TS spherical escape-conjugate head update
        if use_head:
            if use_conj or abs(gamma_neg - 1.0) > 1e-6:
                dl_h = probs_c
                if abs(gamma_neg - 1.0) > 1e-6:
                    dl_h.mul_(gamma_neg)
                if use_conj:
                    ct_c = bij_lut.index_select(0, tgt_c)
                    has_c = ct_c >= 0
                    tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                    conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                    dl_h.scatter_add_(1, tgt_c[:, None], tgt_sub)
                    dl_h.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
                else:
                    dl_h.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                dl_h.mul_(scale_w)
            else:
                dl_h = dl_ce

            g_raw = torch.mm(dl_h.to(dt).t(), h_c_det).float()
            h_rms = h_c_det.float().square().mean().sqrt().clamp(min=1e-6)
            g = g_raw / h_rms

            acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
            row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
            u_h = (g * row_pre[:, None]) * r0_step

            u_perp = u_h - (u_h * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
            u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
            u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

            delta_tot = None
            if delta_u is not None:
                delta_u.mul_(max(0.0, 1.0 - dec_u * eff_gate)).add_(u_perp, alpha=-eta_u)
                delta_tot = delta_u.clone()
            if delta_f is not None:
                delta_f.mul_(max(0.0, 1.0 - dec_f * eff_gate)).add_(u_perp, alpha=-eta_f)
                delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
            if delta_s is not None:
                delta_s.mul_(max(0.0, 1.0 - dec_s * eff_gate)).add_(u_perp, alpha=-eta_s)
                delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

            delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
            d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
            delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
            W_new = Wh0 + delta_tot
            W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return (out, h_out) if return_hidden else out
