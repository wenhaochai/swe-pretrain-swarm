"""Pure-FP32 Strictly Causal Test-Time Adaptation for `InklingVarLoop`:
  1. `dyn_logits_from_h_static`: Zero-autograd 2TS/3TS Spherical-Conjugate Head DynEval (`causal_diff == 0.0`).
  2. `coda_swiglu_dyn_logits`: Zero-Stale Pure-FP32 Coda-SwiGLU TTT on `layers[-1]`'s Softcapped SwiGLU
     with exact 3-token causal `post_mlp_sconv` carryover, `_BLOCK_AR(final_input_query)`, `rms_norm`,
     and Frobenius-sphere contractive updates anchored to `W0` (zero KV-cache staleness, zero model mutation).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


def _damped_hyperball_step(W_cur, W0, pn_ref, g, lr: float, decay: float, gn_floor: float = 0.04, max_drift: float = 0.0):
    """Contractive Frobenius-sphere geodesic step anchored to prior `W0` with optional max-drift clamp."""
    W_base = W0 + (1.0 - decay) * (W_cur - W0)
    gn = torch.linalg.matrix_norm(g, keepdim=True)
    step_dir = g / (gn + gn_floor)
    W_new = W_base - (lr * pn_ref) * step_dir
    if max_drift > 0.0:
        diff = W_new - W0
        dn = torch.linalg.matrix_norm(diff, keepdim=True)
        W_new = W0 + diff * torch.clamp((max_drift * pn_ref) / dn.clamp(min=1e-12), max=1.0)
    return W_new * (pn_ref / torch.linalg.matrix_norm(W_new, keepdim=True).clamp(min=1e-8))


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int,
                            ids_list=None, flush_ids=None, min_flush_gap: int = 32):
    """Pure-CPU O(T) strictly causal chunk schedule builder (zero GPU->CPU syncs in the hot loop).
    Optional `flush_ids`: ends chunk `[a, b)` right after `ids_list[b-1] in flush_ids` (depends ONLY on `ids[:b]`,
    so any prefix `ids[:cut]` sees identical chunk boundaries up to `cut`).
    """
    flush_set = set(int(x) for x in flush_ids) if (flush_ids and ids_list is not None) else None
    sched = []
    a = 0
    while a < T:
        b = min(a + chunk, T)
        if flush_set is not None and b - a > min_flush_gap:
            # Scan strictly within [a + min_flush_gap - 1, b - 1]
            for pos in range(a + min_flush_gap - 1, b - 1):
                if int(ids_list[pos]) in flush_set:
                    b = pos + 1
                    break
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            break
        r_sl = reset_np[a + 1 : b + 1]
        has_rst = bool(r_sl.any())
        rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
        w_sl = w_np[a + 1 + rst_pos : b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        do_upd = w_sum > 1e-6
        sched.append((a, b, has_rst, rst_pos, eff_gate, do_upd))
        a = b
    return sched


def dyn_logits_from_h_static(
    Wh0: torch.Tensor,
    h_static: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    dyn_cfg: dict,
    bij_lut: torch.Tensor = None,
) -> torch.Tensor:
    """Zero-autograd, pure-FP32 chunked causal dynamic evaluation on cached `h_static` (`[T, D]`).
    Guaranteed `causal_max_diff <= 1e-6` and zero mutation of model parameters.
    """
    T, D = h_static.shape
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    chunk = max(64, int(dyn_cfg.get("chunk", 128)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_head = float(dyn_cfg.get("lr_head", 0.0))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))

    active_sph = (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)
    active_frob = (head_mode == "frob") and (lr_head > 0.0)

    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if (not active_sph and not active_frob) or T <= chunk:
            for i in range(0, T, 4096):
                out[i : i + 4096] = F.linear(h_static[i : i + 4096].float(), Wh0)
            return out

        sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
        neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

        if active_frob:
            decay = float(dyn_cfg.get("decay", 0.05))
            min_w_denom = float(dyn_cfg.get("min_w_denom", 8.0))
            Wh = Wh0.clone()
            pn_Wh = torch.linalg.matrix_norm(Wh0, keepdim=True).clamp(min=1e-8)
            frob_fsh = (head_fisher * 2.236068).clamp(0.40, 2.00) if head_fisher is not None else None
            for a, b, has_rst, rst_pos, _, do_upd in sched:
                m = b - a
                h_c = h_static[a:b].float()
                logits_c = F.linear(h_c, Wh)
                out[a:b] = logits_c
                if b < T:
                    if has_rst:
                        Wh.copy_(Wh0)
                    if do_upd:
                        tgt_c = ids_1d[a + 1 : b + 1]
                        wc = w_tgt[a + 1 : b + 1]
                        if rst_pos > 0:
                            wc = wc.clone()
                            wc[:rst_pos] = 0.0
                        w_sum = wc.sum().clamp(min=min_w_denom)
                        dl = torch.softmax(logits_c, dim=-1)
                        dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                        dl.mul_((wc / w_sum)[:, None])
                        g_Wh = torch.mm(dl.t(), h_c)
                        if frob_fsh is not None:
                            g_Wh.mul_(frob_fsh[:, None])
                        Wh = _damped_hyperball_step(Wh, Wh0, pn_Wh, g_Wh, lr_head, decay)
            return out

        dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
        dec_f = float(dyn_cfg.get("dec_fast", 0.065))
        dec_s = float(dyn_cfg.get("dec_slow", 0.005))
        max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
        step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)
        use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0 / r0_head
        W_cur = Wh0.clone()

        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            h_c = h_static[a:b].float()
            logits_c = F.linear(h_c, W_cur)
            out[a:b] = logits_c
            if b >= T:
                break

            if has_rst:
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

            tgt_c = ids_1d[a + 1 : b + 1]
            wc = w_tgt[a + 1 : b + 1]
            if rst_pos > 0:
                wc = wc.clone()
                wc[:rst_pos] = 0.0

            inv_m = 1.0 / float(max(1, m))
            probs_c = torch.softmax(logits_c, dim=-1)
            if abs(gamma_neg - 1.0) > 1e-6:
                probs_c.mul_(gamma_neg)
            if use_conj:
                ct_c = bij_lut.index_select(0, tgt_c)
                has_c = ct_c >= 0
                tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], tgt_sub)
                dl.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
            else:
                dl = probs_c
                dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
            dl.mul_((wc * inv_m)[:, None])

            g_raw = torch.mm(dl.t(), h_c)
            h_rms = h_c.square().mean().sqrt().clamp(min=1e-6)
            g = g_raw / h_rms

            acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
            row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
            u = (g * row_pre[:, None]) * r0_step

            u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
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

        return out
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def coda_swiglu_dyn_logits(
    model,
    coda_ctx: dict,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    ttt_cfg: dict,
    ids_list=None,
    flush_ids=None,
    return_logits: bool = True,
):
    """Zero-Stale Pure-FP32 Coda-SwiGLU TTT on `model.layers[-1]`'s Softcapped SwiGLU + optional `lm_head`.
    Exact 3-token causal `post_mlp_sconv` carryover matches full-sequence forward when `eta_mlp == 0`.
    Returns `(h_adapted [T, D] fp32, logits [T, V] fp32 or None)`. Never mutates model parameters.
    """
    h_mlp_in = coda_ctx["h_mlp_in"]          # [T, D] fp32
    residual = coda_ctx["residual"]          # [T, D] fp32
    normed_blocks = coda_ctx["normed_blocks"]  # list of [T, D]
    same1 = coda_ctx["same1"]
    same2 = coda_ctx["same2"]
    same3 = coda_ctx["same3"]
    T, D = h_mlp_in.shape
    dev = h_mlp_in.device
    blk = model.layers[-1]
    V = model.lm_head.weight.shape[0]
    eps = float(model.c["eps"])
    gate_cap = float(blk.gate_cap)
    up_cap = float(blk.up_cap)
    inv_sqrt5 = 1.0 / math.sqrt(5.0)

    chunk = max(64, int(ttt_cfg.get("chunk", 512)))
    eta_mlp = float(ttt_cfg.get("eta_mlp", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    decay = float(ttt_cfg.get("decay", 0.04))
    max_drift = float(ttt_cfg.get("max_drift", 0.04))
    gn_floor = float(ttt_cfg.get("gn_floor", 0.04))
    use_flush = bool(ttt_cfg.get("flush_calls", True))

    sconv_w = blk.post_mlp_sconv.detach().squeeze(1).float()  # [4, D]
    final_q = model.final_input_query.detach().float() * (D ** -0.5)  # [D]
    final_norm = model.norm.detach().float()                  # [D]
    wg0 = blk.gate_proj.weight.detach().float()
    wu0 = blk.up_proj.weight.detach().float()
    wd0 = blk.down_proj.weight.detach().float()
    Wh0 = model.lm_head.weight.detach().float()

    # Precompute full-length causal same-doc masks [T]
    s1_full = F.pad(same1[:, 0].float(), (1, 0), value=0.0) if T > 1 else torch.zeros(T, dtype=torch.float32, device=dev)
    s2_full = F.pad(same2[:, 0].float(), (2, 0), value=0.0) if T > 2 else torch.zeros(T, dtype=torch.float32, device=dev)
    s3_full = F.pad(same3[:, 0].float(), (3, 0), value=0.0) if T > 3 else torch.zeros(T, dtype=torch.float32, device=dev)
    nb_f32 = [b.detach().float() for b in normed_blocks]
    nb_scores = [(b * final_q).sum(dim=-1) for b in nb_f32]   # each [T], static across TTT!

    h_out = torch.empty((T, D), dtype=torch.float32, device=dev)
    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev) if return_logits else None
    if T == 0:
        return h_out, out_logits

    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        wg = wg0.clone()
        wu = wu0.clone()
        wd = wd0.clone()
        Wh = Wh0.clone()

        pn_wg = torch.linalg.matrix_norm(wg0, keepdim=True).clamp(min=1e-8)
        pn_wu = torch.linalg.matrix_norm(wu0, keepdim=True).clamp(min=1e-8)
        pn_wd = torch.linalg.matrix_norm(wd0, keepdim=True).clamp(min=1e-8)
        pn_Wh = torch.linalg.matrix_norm(Wh0, keepdim=True).clamp(min=1e-8)

        sched = _precompute_chunk_sched(
            w_np, reset_np, T, chunk,
            ids_list=(ids_list if use_flush else None),
            flush_ids=(flush_ids if use_flush else None),
        )
        mlp_hist = torch.zeros((3, D), dtype=torch.float32, device=dev)
        need_grad_any = (eta_mlp > 0.0) or (eta_head > 0.0)

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            will_step = need_grad_any and (b < T) and do_upd
            with torch.enable_grad() if will_step else torch.no_grad():
                if will_step:
                    if eta_mlp > 0.0:
                        wg.requires_grad_(True)
                        wu.requires_grad_(True)
                        wd.requires_grad_(True)
                    if eta_head > 0.0:
                        Wh.requires_grad_(True)

                x_in = h_mlp_in[a:b]
                gate = F.linear(x_in, wg)
                up = F.linear(x_in, wu)
                act = (torch.tanh(gate / gate_cap) * gate_cap) * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)
                out_mlp = F.linear(act, wd)

                x_cat = torch.cat([mlp_hist, out_mlp], dim=0)  # [3+m, D]
                y_c = (
                    out_mlp * sconv_w[0]
                    + x_cat[2 : 2 + m] * (s1_full[a:b, None] * sconv_w[1])
                    + x_cat[1 : 1 + m] * (s2_full[a:b, None] * sconv_w[2])
                    + x_cat[0:m] * (s3_full[a:b, None] * sconv_w[3])
                )
                m_f32 = (y_c + out_mlp) * inv_sqrt5
                hid_c = residual[a:b] + m_f32

                # Exact _BLOCK_AR(normed_blocks, hid_c, final_input_query, eps)
                p_norm = F.rms_norm(hid_c, (D,), eps=eps)
                p_score = (p_norm * final_q).sum(dim=-1)
                scores = torch.stack([*[sc[a:b] for sc in nb_scores], p_score], dim=-1)  # [m, K+1]
                probs = F.softmax(scores, dim=-1)
                fin_h = probs[:, -1:] * p_norm
                for k, nbk in enumerate(nb_f32):
                    fin_h = fin_h + probs[:, k : k + 1] * nbk[a:b]
                h_c = F.rms_norm(fin_h, (D,), weight=final_norm, eps=eps)
                h_out[a:b] = h_c.detach()

                logits_c = None
                if return_logits or will_step:
                    logits_c = F.linear(h_c, Wh)
                    if return_logits:
                        out_logits[a:b] = logits_c.detach()

                # Update causal 3-token history strictly from evaluated out_mlp
                mlp_hist = x_cat.detach()[-3:].clone()

                if b >= T:
                    break

                if will_step:
                    tgt_c = ids_1d[a + 1 : b + 1]
                    wc = w_tgt[a + 1 : b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    w_denom = wc.sum().clamp(min=8.0)
                    ce = F.cross_entropy(logits_c, tgt_c, reduction="none")
                    loss = (ce * wc).sum() / w_denom

                    adapt_ps = []
                    if eta_mlp > 0.0:
                        adapt_ps.extend([wg, wu, wd])
                    if eta_head > 0.0:
                        adapt_ps.append(Wh)
                    grads = torch.autograd.grad(loss, adapt_ps)

            with torch.no_grad():
                if has_rst:
                    wg = wg0.clone()
                    wu = wu0.clone()
                    wd = wd0.clone()
                    Wh = Wh0.clone()
                if will_step:
                    dec_eff = decay * eff_gate
                    gi = 0
                    if eta_mlp > 0.0:
                        wg = _damped_hyperball_step(wg.detach(), wg0, pn_wg, grads[gi], eta_mlp, dec_eff, gn_floor, max_drift)
                        wu = _damped_hyperball_step(wu.detach(), wu0, pn_wu, grads[gi + 1], eta_mlp, dec_eff, gn_floor, max_drift)
                        wd = _damped_hyperball_step(wd.detach(), wd0, pn_wd, grads[gi + 2], eta_mlp, dec_eff, gn_floor, max_drift)
                        gi += 3
                    if eta_head > 0.0:
                        Wh = _damped_hyperball_step(Wh.detach(), Wh0, pn_Wh, grads[gi], eta_head, dec_eff, gn_floor, max_drift)
                else:
                    wg = wg.detach()
                    wu = wu.detach()
                    wd = wd.detach()
                    Wh = Wh.detach()

        return h_out, out_logits
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
