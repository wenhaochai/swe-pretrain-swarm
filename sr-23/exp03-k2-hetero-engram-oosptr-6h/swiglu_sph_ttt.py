"""Zero-KV-Staleness Analytical `Final-SwiGLU + Out-LazyEngram + Triton Spherical 2TS/3TS` TTT (`sr-23/exp03`).

Matches each fast-weight component to its exact pretraining manifold (`#0772e80`, `#c2848ad`, `#3bed7bc`, `#11789fb`):
  1. `layers[-1]` SwiGLU (`w_gate, w_up, w_down`): Contractive Frobenius-Hyperball geodesic step anchored to
     `(Wg0, Wu0, Wd0)` — zero KV cache, zero KV staleness, single SM90 trunk pass (`~12ms / 32K` window).
  2. `out_engram` (`de_buf`): Session-local sparse canonical n-gram residual delta with analytical Jacobian
     backpropagating into `dh_trunk`.
  3. `lm_head`: 1-pass Triton per-row spherical-tangent 2TS/3TS (`gamma_neg=1.0, r0_pow=1.0`) with bijective
     escape-conjugate margin coupling (`gamma_conj`), resetting cleanly on `<eos>` boundaries (`causal_max_diff == 0.0`).
  4. Multi-member calibrated probability-space mixture (`logsumexp(log w_m + log_softmax(logits_m / T_m))`) +
     Jensen-Shannon epistemic disagreement `ens_jsd` (`[Q, 1]`) for `SessionPointer`.
"""
import math
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import triton_kernels as TK


def _damped_hyperball_step(
    W_cur: torch.Tensor,
    W0: torch.Tensor,
    pn_ref: torch.Tensor,
    g: torch.Tensor,
    lr: float,
    decay: float,
    gn_floor: float = 0.04,
) -> torch.Tensor:
    """Contractive Frobenius-Hyperball geodesic step anchored to `W0` with soft-damped gradient norm."""
    W_base = W0 + (1.0 - decay) * (W_cur - W0)
    gn = torch.linalg.matrix_norm(g, keepdim=True)
    step_dir = g / (gn + gn_floor)
    W_new = W_base - (lr * pn_ref) * step_dir
    return W_new * (pn_ref / torch.linalg.matrix_norm(W_new, keepdim=True).clamp(min=1e-8))


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    """Pure-CPU O(T/chunk) schedule of `<eos>` resets and role-gated activity (`max_idx == b` for chunk `[a, b)`)."""
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1 : b + 1]
        has_rst = bool(r_sl.any())
        rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
        w_sl = w_np[a + 1 + rst_pos : b + 1]
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        sched.append((a, b, has_rst, rst_pos, eff_gate, w_sum > 1e-6))
    return sched


def _triton_pow2_ok(D: int) -> bool:
    if not TK._HAS_TRITON:
        return False
    p = 1
    while p < D:
        p <<= 1
    return p <= 2048


def eval_member_ttt_logits(
    model,
    h_static: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: Optional[torch.Tensor],
    dyn_cfg: dict,
    bij_lut: Optional[torch.Tensor] = None,
    last_mlp_aux: Optional[tuple] = None,
) -> torch.Tensor:
    """Zero-autograd causal TTT over `(Final-SwiGLU, Out-LazyEngram, Per-Row Spherical 2TS/3TS lm_head)`.

    `last_mlp_aux` (from `model.hidden(..., return_last_pre_mlp=True)`):
        `(x_mid, h_mlp, e_sum, idx_4)` — all `[T, ...]` static tensors from the single SM90 trunk pass.
    Never mutates `model` parameters; chunk `[a, b)` emits `out[a:b]` strictly before reading `ids_1d[a+1:b+1]`.
    """
    T, D = h_static.shape
    dt = h_static.dtype
    Wh0 = model.lm_head.weight.detach().float()
    V = Wh0.shape[0]
    dev = h_static.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    chunk = max(64, int(dyn_cfg.get("chunk", 256)))
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    dec_mlp = float(dyn_cfg.get("dec_mlp", 0.03))
    eta_engram = float(dyn_cfg.get("eta_engram", 0.0))
    dec_engram = float(dyn_cfg.get("dec_engram", 0.04))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    dec_u = float(dyn_cfg.get("dec_ultra", 0.28))
    dec_f = float(dyn_cfg.get("dec_fast", 0.065))
    dec_s = float(dyn_cfg.get("dec_slow", 0.005))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = float(dyn_cfg.get("sat_scale", 0.5 * float(D)))

    blk_last = model.layers[-1]
    use_mlp_ttt = (eta_mlp > 0.0) and (last_mlp_aux is not None) and (getattr(blk_last, "mlp_dim", 0) > 0)
    use_eng_ttt = (
        (eta_engram > 0.0)
        and getattr(model, "use_engram", False)
        and (last_mlp_aux is not None)
        and (last_mlp_aux[3] is not None)
    )
    do_head_upd = (eta_u + eta_f + eta_s) > 0.0

    if (not bool(dyn_cfg.get("enabled", True))) or (not (use_mlp_ttt or use_eng_ttt or do_head_upd)) or T <= chunk:
        W_dt = Wh0.to(dt)
        for i in range(0, T, 4096):
            out[i : i + 4096] = (h_static[i : i + 4096] @ W_dt.t()).float()
        return out

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)
    inv_D = 1.0 / float(D)

    # 1. Per-row spherical 2TS/3TS `lm_head` fast state
    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)
    use_triton_sph = (
        do_head_upd and dt == torch.bfloat16 and TK._HAS_TRITON and Wh0.is_cuda and _triton_pow2_ok(D)
    )
    if use_triton_sph:
        Wh0_bf16 = Wh0.to(torch.bfloat16).contiguous()
        W_cur_bf16 = Wh0_bf16.clone()
        r0_1d = r0_head.squeeze(1).contiguous()
        r0_step_1d = r0_step.squeeze(1).contiguous()
        phi_1d = phi_prior.contiguous()
        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0)
        delta_s = torch.zeros_like(Wh0)
        w0_unit = None
        W_cur = None
    else:
        Wh0_bf16 = Wh0.to(dt).contiguous()
        W_cur_bf16 = None
        w0_unit = (Wh0 / r0_head) if do_head_upd else None
        W_cur = Wh0.clone() if do_head_upd else None
        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev) if do_head_upd else None

    # 2. Final-layer SwiGLU fast state (`w_gate, w_up, w_down` on Frobenius Hyperball)
    if last_mlp_aux is not None:
        x_mid_all, h_mlp_all, e_sum_all, idx_4_all = last_mlp_aux
    else:
        x_mid_all = h_mlp_all = e_sum_all = idx_4_all = None

    if use_mlp_ttt:
        F_dim = int(blk_last.mlp_dim)
        eps = float(blk_last.eps)
        Wg0 = blk_last.w_gate.weight.detach().float()
        Wu0 = blk_last.w_up.weight.detach().float()
        Wd0 = blk_last.w_down.weight.detach().float()
        pn_Wg = torch.linalg.matrix_norm(Wg0, keepdim=True).clamp(min=1e-8)
        pn_Wu = torch.linalg.matrix_norm(Wu0, keepdim=True).clamp(min=1e-8)
        pn_Wd = torch.linalg.matrix_norm(Wd0, keepdim=True).clamp(min=1e-8)
        Wg_cur = Wg0.clone()
        Wu_cur = Wu0.clone()
        Wd_cur = Wd0.clone()
        W_gu_f = torch.empty((2 * F_dim, D), dtype=torch.float32, device=dev)
        W_gu_f[:F_dim].copy_(Wg0)
        W_gu_f[F_dim:].copy_(Wu0)
        post_mlp_ln_f = blk_last.post_mlp_layernorm.detach().float()
        final_norm_f = model.norm.detach().float()
    else:
        F_dim = 0
        eps = 1e-6
        Wg0 = Wu0 = Wd0 = pn_Wg = pn_Wu = pn_Wd = Wg_cur = Wu_cur = Wd_cur = None
        W_gu_f = post_mlp_ln_f = final_norm_f = None

    # 3. Late LazyEngram readout/TTT fast state
    model_has_engram = bool(getattr(model, "use_engram", False)) and (e_sum_all is not None)
    if model_has_engram:
        engram_gg = int(model.engram_gg)
        D_g = D // engram_gg
        late_wg_dt = model.engram_late_wg.detach().to(dt).contiguous()
        late_bg_dt = model.engram_late_bg.detach().to(dt).contiguous()
        late_wg_f = model.engram_late_wg.detach().float()
        late_pw_dt = model.engram_late_proj.weight.detach().to(dt).contiguous()
        E_DIM = int(late_pw_dt.shape[1])
    else:
        engram_gg = D_g = E_DIM = 0
        late_wg_dt = late_bg_dt = late_wg_f = late_pw_dt = None

    if use_eng_ttt:
        E_MOD = int(dyn_cfg.get("engram_ttt_buckets", 65536))
        de_buf = torch.zeros((E_MOD, E_DIM), dtype=torch.float32, device=dev)
        slot_4 = (idx_4_all.to(torch.long) & (E_MOD - 1)).contiguous()
        # Static h_trunk only needed when use_mlp_ttt is False; otherwise h_trunk_c is dynamic!
        if not use_mlp_ttt:
            # Recover static h_trunk via x_mid + post_mlp_ln(SwiGLU(h_mlp)) -> final_norm once if needed
            static_gate_all = None
        else:
            static_gate_all = None
    else:
        E_MOD = 0
        de_buf = slot_4 = static_gate_all = None

    if use_eng_ttt and not use_mlp_ttt:
        # Compute static h_trunk once in chunks to gate Out-Engram TTT when SwiGLU is frozen
        F_s = int(blk_last.mlp_dim)
        eps_s = float(blk_last.eps)
        w_gu_s = torch.cat([blk_last.w_gate.weight.detach().to(dt), blk_last.w_up.weight.detach().to(dt)], dim=0)
        w_dn_s = blk_last.w_down.weight.detach().to(dt)
        pln_s = blk_last.post_mlp_layernorm.detach().float()
        fn_s = model.norm.detach().float()
        gate_chunks = []
        for s_a in range(0, T, 4096):
            s_b = min(T, s_a + 4096)
            gu_s = h_mlp_all[s_a:s_b] @ w_gu_s.t()
            act_s = (F.silu(gu_s[:, :F_s].float()) * gu_s[:, F_s:].float()).to(dt)
            om_s = (act_s @ w_dn_s.t()).float()
            xf_s = x_mid_all[s_a:s_b].float() + om_s * torch.rsqrt(om_s.square().mean(-1, keepdim=True) + eps_s) * pln_s
            ht_s = (xf_s * torch.rsqrt(xf_s.square().mean(-1, keepdim=True) + eps_s) * fn_s).to(dt)
            gate_chunks.append(torch.sigmoid(F.linear(ht_s, late_wg_dt, late_bg_dt)))
        static_gate_all = torch.cat(gate_chunks, dim=0)

    has_any_mlp_upd = False
    has_any_eng_upd = False

    def _run_mlp_fwd_chunk(a: int, b: int):
        xm_c = x_mid_all[a:b]
        hm_f = h_mlp_all[a:b].float()
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
        if dev.type == "cuda" and prev_tf32:
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            gu_c = hm_f @ W_gu_f.t()
            g_c = gu_c[:, :F_dim]
            u_c = gu_c[:, F_dim:]
            sig_g = torch.sigmoid(g_c)
            silu_g = g_c * sig_g
            act_c = silu_g * u_c
            o_mlp = act_c @ Wd_cur.t()
        finally:
            if dev.type == "cuda" and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        inv_r1 = torch.rsqrt(o_mlp.square().mean(dim=-1, keepdim=True) + eps)
        o_hat1 = o_mlp * inv_r1
        x_fin = xm_c.float() + o_hat1 * post_mlp_ln_f
        inv_r2 = torch.rsqrt(x_fin.square().mean(dim=-1, keepdim=True) + eps)
        x_hat2 = x_fin * inv_r2
        ht_c = (x_hat2 * final_norm_f).to(dt)
        return hm_f, g_c, u_c, sig_g, silu_g, act_c, inv_r1, o_hat1, inv_r2, x_hat2, ht_c

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        mlp_cache = None

        # --- CAUSAL READOUT ON CHUNK [a, b) ---
        if use_mlp_ttt and has_any_mlp_upd:
            mlp_cache = _run_mlp_fwd_chunk(a, b)
            ht_c = mlp_cache[-1]
            if model_has_engram:
                e_tot_c = e_sum_all[a:b]
                if use_eng_ttt and has_any_eng_upd:
                    de_c = de_buf.index_select(0, slot_4[a:b].reshape(-1)).view(m, 4, E_DIM).sum(dim=1).to(dt)
                    e_tot_c = e_tot_c + de_c
                gate_c = torch.sigmoid(F.linear(ht_c, late_wg_dt, late_bg_dt))
                val_c = F.linear(e_tot_c, late_pw_dt).view(m, engram_gg, D_g)
                h_eff_c = ht_c + (val_c * gate_c.unsqueeze(-1)).reshape(m, D)
            else:
                gate_c = val_c = None
                h_eff_c = ht_c
        elif use_eng_ttt and has_any_eng_upd:
            gate_c = static_gate_all[a:b]
            de_c = de_buf.index_select(0, slot_4[a:b].reshape(-1)).view(m, 4, E_DIM).sum(dim=1).to(dt)
            dh_c = (F.linear(de_c, late_pw_dt).view(m, engram_gg, D_g) * gate_c.unsqueeze(-1)).reshape(m, D)
            val_c = None
            h_eff_c = h_static[a:b] + dh_c
        else:
            gate_c = val_c = None
            h_eff_c = h_static[a:b]

        if use_triton_sph:
            W_eff_dt = W_cur_bf16
        elif do_head_upd:
            W_eff_dt = W_cur.to(dt)
        else:
            W_eff_dt = Wh0_bf16

        logits_c = (h_eff_c @ W_eff_dt.t()).float()
        out[a:b] = logits_c
        if b >= T:
            break

        # --- STRICT `<eos>` DOCUMENT BOUNDARY RESET ---
        if has_rst:
            if do_head_upd:
                if delta_u is not None:
                    delta_u.zero_()
                if delta_f is not None:
                    delta_f.zero_()
                if delta_s is not None:
                    delta_s.zero_()
                acc_g2.zero_()
            if use_mlp_ttt and has_any_mlp_upd:
                Wg_cur.copy_(Wg0)
                Wu_cur.copy_(Wu0)
                Wd_cur.copy_(Wd0)
                W_gu_f[:F_dim].copy_(Wg0)
                W_gu_f[F_dim:].copy_(Wu0)
                has_any_mlp_upd = False
                mlp_cache = None
            if use_eng_ttt and has_any_eng_upd:
                de_buf.zero_()
                has_any_eng_upd = False
            if not do_upd:
                if use_triton_sph:
                    W_cur_bf16.copy_(Wh0_bf16)
                elif do_head_upd:
                    W_cur.copy_(Wh0)
                continue

        if not do_upd:
            continue

        # --- ANALYTICAL GRADIENT ON OBSERVED TARGETS `ids_1d[a+1 : b+1]` ---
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
        dl_dt = dl.to(dt)

        if use_mlp_ttt or use_eng_ttt:
            dh_dt = torch.mm(dl_dt, W_eff_dt)  # [m, D] BF16 (evaluated BEFORE updating W_eff_dt)
        else:
            dh_dt = None

        # 1) Update Out-LazyEngram fast residual buffer `de_buf` + backprop through late Engram gate
        if use_mlp_ttt:
            if mlp_cache is None:
                mlp_cache = _run_mlp_fwd_chunk(a, b)
            hm_c, g_c, u_c, sig_g, silu_g, act_c, inv_r1, o_hat1, inv_r2, x_hat2, ht_c = mlp_cache
            if model_has_engram:
                if gate_c is None:
                    gate_c = torch.sigmoid(F.linear(ht_c, late_wg_dt, late_bg_dt))
                    e_tot_c = e_sum_all[a:b]
                    val_c = F.linear(e_tot_c, late_pw_dt).view(m, engram_gg, D_g)
                dh_f = dh_dt.float()
                gf = gate_c.float()
                d_gate = (dh_f.view(m, engram_gg, D_g) * val_c.float()).sum(dim=-1) * gf * (1.0 - gf)
                dh_trunk = dh_f + torch.mm(d_gate, late_wg_f)
            else:
                dh_trunk = dh_dt.float()
        else:
            dh_trunk = None

        if use_eng_ttt:
            g_eng = gate_c if gate_c is not None else static_gate_all[a:b]
            de_buf.mul_(max(0.0, 1.0 - dec_engram * eff_gate))
            dval = (dh_dt.view(m, engram_gg, D_g) * g_eng.unsqueeze(-1)).reshape(m, D)
            dde = torch.mm(dval, late_pw_dt).float()
            dde_rms = dde.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-5)
            active_tok = (wc > 0.0).float().unsqueeze(1)
            step_e = (dde / dde_rms) * (active_tok * (-eta_engram * 0.25))
            s4_upd = slot_4[a:b].reshape(-1)
            de_buf.index_add_(0, s4_upd, step_e.unsqueeze(1).expand(m, 4, E_DIM).reshape(m * 4, E_DIM))
            has_any_eng_upd = True

        # 2) Analytical SwiGLU backward + Contractive Frobenius-Hyperball step on `(w_gate, w_up, w_down)`
        if use_mlp_ttt:
            u2 = dh_trunk * final_norm_f
            dx_fin = inv_r2 * (u2 - x_hat2 * (u2 * x_hat2).mean(dim=-1, keepdim=True))
            u1 = dx_fin * post_mlp_ln_f
            do_mlp = inv_r1 * (u1 - o_hat1 * (u1 * o_hat1).mean(dim=-1, keepdim=True))

            prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
            if dev.type == "cuda" and prev_tf32:
                torch.backends.cuda.matmul.allow_tf32 = False
            try:
                g_down = torch.mm(do_mlp.t(), act_c)
                d_act = torch.mm(do_mlp, Wd_cur)
                d_u = d_act * silu_g
                d_g = d_act * u_c * (sig_g * (1.0 + g_c * (1.0 - sig_g)))
                d_gu = torch.cat([d_g, d_u], dim=-1)
                g_gu = torch.mm(d_gu.t(), hm_c)
            finally:
                if dev.type == "cuda" and prev_tf32:
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32

            dec_m_eff = min(1.0, dec_mlp * eff_gate)
            lr_m_eff = eta_mlp * min(1.25, max(0.25, eff_gate))
            Wg_cur = _damped_hyperball_step(Wg_cur, Wg0, pn_Wg, g_gu[:F_dim], lr_m_eff, dec_m_eff)
            Wu_cur = _damped_hyperball_step(Wu_cur, Wu0, pn_Wu, g_gu[F_dim:], lr_m_eff, dec_m_eff)
            Wd_cur = _damped_hyperball_step(Wd_cur, Wd0, pn_Wd, g_down, lr_m_eff, dec_m_eff)
            W_gu_f[:F_dim].copy_(Wg_cur)
            W_gu_f[F_dim:].copy_(Wu_cur)
            has_any_mlp_upd = True

        # 3) 1-Pass Triton Per-Row Spherical-Tangent 2TS/3TS step on `lm_head`
        if do_head_upd:
            h_rms = float(h_eff_c.float().square().mean().sqrt().clamp(min=1e-6).item())
            mul_u = max(0.0, 1.0 - dec_u * eff_gate)
            mul_f = max(0.0, 1.0 - dec_f * eff_gate)
            mul_s = max(0.0, 1.0 - dec_s * eff_gate)
            if use_triton_sph:
                g_raw_bf16 = torch.mm(dl_dt.t(), h_eff_c)
                TK.fused_sph_multits_readout_update(
                    Wh0_bf16,
                    g_raw_bf16,
                    delta_f,
                    delta_s,
                    delta_u,
                    W_cur_bf16,
                    acc_g2,
                    r0_1d,
                    r0_step_1d,
                    phi_1d,
                    1.0 / h_rms,
                    sat_scale,
                    step_clip_rel,
                    max_rel_tan,
                    mul_f,
                    eta_f,
                    mul_s,
                    eta_s,
                    mul_u=mul_u,
                    eta_u=eta_u,
                )
            else:
                g = torch.mm(dl_dt.t(), h_eff_c).float() * (1.0 / h_rms)
                acc_g2.add_(g.square().sum(dim=-1), alpha=inv_D)
                row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
                u = (g * row_pre[:, None]) * r0_step
                u_perp = u - (u * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
                u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
                u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

                delta_tot = None
                if delta_u is not None:
                    delta_u.mul_(mul_u).add_(u_perp, alpha=-eta_u)
                    delta_tot = delta_u.clone()
                if delta_f is not None:
                    delta_f.mul_(mul_f).add_(u_perp, alpha=-eta_f)
                    delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
                if delta_s is not None:
                    delta_s.mul_(mul_s).add_(u_perp, alpha=-eta_s)
                    delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

                delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
                d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
                W_new = Wh0 + delta_tot
                W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return out


def combine_ensemble_logprobs(
    logits_list: Sequence[torch.Tensor],
    weights: Optional[Sequence[float]] = None,
    temps: Optional[Sequence[float]] = None,
    compute_jsd: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Combine `K >= 1` member `[Q, V]` logits in probability space (`logsumexp(log w_m + lp_m)`).

    Also computes Jensen-Shannon epistemic disagreement `ens_jsd` (`[Q, 1]` in `[0, log K]`) when `compute_jsd=True`.
    """
    K = len(logits_list)
    if K == 1:
        t0 = float(temps[0]) if (temps and len(temps) >= 1) else 1.0
        lp0 = F.log_softmax(logits_list[0].float() * (1.0 / max(0.25, t0)), dim=-1)
        jsd0 = torch.zeros((lp0.shape[0], 1), dtype=torch.float32, device=lp0.device) if compute_jsd else None
        return lp0, jsd0

    dev = logits_list[0].device
    if weights is None or len(weights) != K:
        w = [1.0 / float(K)] * K
    else:
        s = sum(max(1e-6, float(x)) for x in weights)
        w = [max(1e-6, float(x)) / s for x in weights]
    t_list = [float(temps[m]) if (temps and len(temps) == K) else 1.0 for m in range(K)]

    acc_lp = None
    ent_weighted = None
    for m in range(K):
        inv_t = 1.0 / max(0.25, t_list[m])
        lp_m = F.log_softmax(logits_list[m].float() * inv_t, dim=-1)
        if compute_jsd:
            ent_m = -(lp_m.exp() * lp_m).sum(dim=-1, keepdim=True)
            ent_weighted = (w[m] * ent_m) if ent_weighted is None else (ent_weighted + w[m] * ent_m)
        shifted = lp_m + math.log(w[m])
        acc_lp = shifted if acc_lp is None else torch.logaddexp(acc_lp, shifted)

    if not compute_jsd:
        return acc_lp, None
    p_mix = acc_lp.exp()
    ent_mix = -(p_mix * acc_lp).sum(dim=-1, keepdim=True)
    jsd = (ent_mix - ent_weighted).clamp_min(0.0)
    return acc_lp, jsd


def calibrate_member_ttt(
    model,
    ctok,
    toks,
    cats,
    offs,
    holdout_docs: Sequence[int],
    head_fisher: torch.Tensor,
    bij_lut: Optional[torch.Tensor],
    role_tbl: dict,
    device: torch.device,
    rank: int,
    world: int,
    max_len: int = 32768,
) -> dict:
    """LPT-sharded unseen-repo holdout tournament over static + analytical `(SwiGLU, Out-Engram, Spherical-Head)` TTT."""
    import model as M
    from fit_pointer import shard_docs_lpt

    t0 = time.perf_counter()
    eos_id = int(model.c.get("eos_id", ctok.eos_id))
    eot_id = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id is None else int(eot_id)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope = M.rope_tables(max_len, r_dim, model.c["rope_theta"], device)

    my_docs = shard_docs_lpt(holdout_docs, offs, rank, world, max_len=max_len)
    cached_windows = []
    local_arg_bytes = 0.0
    model.eval()
    with torch.no_grad():
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > max_len:
                lo = hi - max_len
            if hi - lo < 64:
                continue
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
            arg_idx = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(arg_idx) == 0:
                continue
            local_arg_bytes += float(ctok.pb_lens[ids_np[arg_idx + 1]].sum())
            ids_1d = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
            sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)
            h_static, x_mid, h_mlp, e_sum, idx_4 = model.hidden(
                ids_1d,
                rope[0].index_select(0, pos),
                rope[1].index_select(0, pos),
                dk,
                cu,
                len(ids_1d),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
                return_last_pre_mlp=True,
            )
            w_np, rst_np = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl, w_think_ident=0.12)
            w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
            arg_t = torch.from_numpy(arg_idx).to(device=device, dtype=torch.long)
            cached_windows.append(
                (ids_1d, arg_t, h_static.detach(), (x_mid.detach(), h_mlp.detach(), e_sum, idx_4), w_tgt, w_np, rst_np)
            )

    has_eng = bool(getattr(model, "use_engram", False))
    candidates = [
        {"name": "static", "enabled": False, "chunk": 256, "eta_mlp": 0.0, "eta_engram": 0.0, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0},
        # 1. Clean zero-conjugate `chunk=512` 2TS + Out-Engram (`#fa557ca` / `#31ed580` fast H100 winner)
        {
            "name": "sph2ts_c512_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.0,
            "eta_engram": 0.06 if has_eng else 0.0,
            "dec_engram": 0.05,
            "eta_ultra": 0.0,
            "dec_ultra": 0.30,
            "eta_fast": 0.14,
            "dec_fast": 0.08,
            "eta_slow": 0.05,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        # 2. Gentle `xlow` SwiGLU + Out-Engram + Clean 2TS (`chunk=512`, tailored for converged multi-hour trunks)
        {
            "name": "swiglu007_sph2ts_c512_xlow",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.007,
            "dec_mlp": 0.04,
            "eta_engram": 0.05 if has_eng else 0.0,
            "dec_engram": 0.05,
            "eta_ultra": 0.0,
            "dec_ultra": 0.30,
            "eta_fast": 0.09,
            "dec_fast": 0.08,
            "eta_slow": 0.035,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        # 3. Medium SwiGLU + Out-Engram + Clean 2TS (`chunk=512`)
        {
            "name": "swiglu014_sph2ts_c512_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_mlp": 0.014,
            "dec_mlp": 0.045,
            "eta_engram": 0.07 if has_eng else 0.0,
            "dec_engram": 0.05,
            "eta_ultra": 0.0,
            "dec_ultra": 0.30,
            "eta_fast": 0.12,
            "dec_fast": 0.08,
            "eta_slow": 0.045,
            "dec_slow": 0.008,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        # 4. Clean 1-pass Triton per-row spherical 3TS (`chunk=256`, zero conjugate noise)
        {
            "name": "sph3ts_c256_clean",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.0,
            "eta_engram": 0.07 if has_eng else 0.0,
            "dec_engram": 0.04,
            "eta_ultra": 0.06,
            "dec_ultra": 0.30,
            "eta_fast": 0.13,
            "dec_fast": 0.065,
            "eta_slow": 0.045,
            "dec_slow": 0.005,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        # 5. Conservative SwiGLU + Out-Engram + Spherical 3TS (`chunk=256`)
        {
            "name": "swiglu012_sph3ts_c256",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.012,
            "dec_mlp": 0.03,
            "eta_engram": 0.08 if has_eng else 0.0,
            "dec_engram": 0.04,
            "eta_ultra": 0.06,
            "dec_ultra": 0.30,
            "eta_fast": 0.12,
            "dec_fast": 0.065,
            "eta_slow": 0.045,
            "dec_slow": 0.005,
            "gamma_conj": 0.03,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
        # 6. Stronger SwiGLU + Out-Engram + Clean Spherical 3TS (`chunk=256`, matching `sr-68` SwiGLU dominance)
        {
            "name": "swiglu022_sph3ts_c256",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_mlp": 0.022,
            "dec_mlp": 0.035,
            "eta_engram": 0.09 if has_eng else 0.0,
            "dec_engram": 0.04,
            "eta_ultra": 0.06,
            "dec_ultra": 0.30,
            "eta_fast": 0.11,
            "dec_fast": 0.065,
            "eta_slow": 0.04,
            "dec_slow": 0.005,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
            "w_think_ident": 0.12,
        },
    ]

    scores = []
    with torch.no_grad():
        for cand in candidates:
            nll_loc = 0.0
            for ids_1d, arg_t, h_s, mlp_aux, w_tgt, w_np, rst_np in cached_windows:
                lg = eval_member_ttt_logits(
                    model, h_s, ids_1d, w_tgt, w_np, rst_np, head_fisher, cand, bij_lut=bij_lut, last_mlp_aux=mlp_aux
                )
                lp_arg = F.log_softmax(lg.index_select(0, arg_t), dim=-1)
                nll_loc += float(F.nll_loss(lp_arg, ids_1d.index_select(0, arg_t + 1), reduction="sum").item())
            st = torch.tensor([nll_loc, local_arg_bytes], dtype=torch.float64, device=device)
            if world > 1 and dist.is_initialized():
                dist.all_reduce(st)
            bpb = (float(st[0].item()) / math.log(2.0)) / max(1.0, float(st[1].item()))
            scores.append((cand["name"], bpb, cand))

    static_bpb = scores[0][1]
    best_name, best_bpb, best_cfg = min(scores, key=lambda x: x[1])
    if (static_bpb - best_bpb) < 0.00010:
        best_name, best_bpb, best_cfg = scores[0]
    if world > 1 and dist.is_initialized():
        win_idx = torch.tensor([next(i for i, s in enumerate(scores) if s[0] == best_name)], dtype=torch.int32, device=device)
        dist.broadcast(win_idx, src=0)
        best_name, best_bpb, best_cfg = scores[int(win_idx.item())]

    out_cfg = dict(best_cfg)
    out_cfg["cal_s"] = round(time.perf_counter() - t0, 2)
    out_cfg["static_bpb"] = round(static_bpb, 6)
    out_cfg["best_bpb"] = round(best_bpb, 6)
    out_cfg["delta_bpb"] = round(best_bpb - static_bpb, 6)
    if rank == 0:
        cand_str = ", ".join(f"{n}:{v:.5f}" for n, v, _ in scores)
        print(
            f"[ttt cal] t={out_cfg['cal_s']:.2f}s winner={best_name} ({static_bpb:.5f} -> {best_bpb:.5f}, "
            f"delta={best_bpb - static_bpb:+.5f} BPB) [{cand_str}]",
            flush=True,
        )
    del cached_windows
    return out_cfg


def calibrate_ensemble_weights(
    member_eval_fns: Sequence,
    ctok,
    toks,
    cats,
    offs,
    holdout_docs: Sequence[int],
    device: torch.device,
    rank: int,
    world: int,
    max_len: int = 32768,
) -> dict:
    """Calibrate probability-space mixture weights `w_m` and temperatures `T_m` across `K >= 2` members."""
    from fit_pointer import shard_docs_lpt

    t0 = time.perf_counter()
    K = len(member_eval_fns)
    if K <= 1:
        return {"num_members": 1, "weights": [1.0], "temps": [1.0], "delta_bpb": 0.0}

    my_docs = shard_docs_lpt(holdout_docs, offs, rank, world, max_len=max_len)
    per_m_logits: List[List[torch.Tensor]] = [[] for _ in range(K)]
    tgt_list: List[torch.Tensor] = []
    local_bytes = 0.0

    with torch.no_grad():
        for doc in my_docs:
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            if hi - lo > max_len:
                lo = hi - max_len
            if hi - lo < 64:
                continue
            ids_np = np.array(toks[lo:hi], dtype=np.int64)
            tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
            arg_idx = np.flatnonzero((tags_np == 6) | (tags_np == 7))
            if len(arg_idx) == 0:
                continue
            local_bytes += float(ctok.pb_lens[ids_np[arg_idx + 1]].sum())
            ids_1d = torch.from_numpy(ids_np).to(device)
            arg_t = torch.from_numpy(arg_idx).to(device=device, dtype=torch.long)
            for m_i, fn in enumerate(member_eval_fns):
                lg_m = fn(ids_1d)
                per_m_logits[m_i].append(lg_m.index_select(0, arg_t).detach())
            tgt_list.append(ids_1d.index_select(0, arg_t + 1).detach())

    M_lg = [
        torch.cat(rows, dim=0) if rows else torch.empty((0, ctok.vocab_size), dtype=torch.float32, device=device)
        for rows in per_m_logits
    ]
    T_gt = torch.cat(tgt_list, dim=0) if tgt_list else torch.empty((0,), dtype=torch.long, device=device)
    n_loc = int(T_gt.numel())

    def _eval_wt(w_vec: Sequence[float], t_vec: Sequence[float]) -> Tuple[float, float]:
        nll_s = 0.0
        with torch.no_grad():
            for a in range(0, n_loc, 1024):
                b = min(n_loc, a + 1024)
                lp_mix, _ = combine_ensemble_logprobs([M_lg[m][a:b] for m in range(K)], w_vec, t_vec, compute_jsd=False)
                nll_s += float(F.nll_loss(lp_mix, T_gt[a:b], reduction="sum").item())
        st = torch.tensor([nll_s, local_bytes, float(n_loc)], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(st)
        tot_nll, tot_b, tot_n = [float(x) for x in st.tolist()]
        return (tot_nll / math.log(2.0)) / max(1.0, tot_b), tot_n

    indiv_bpbs = []
    for m in range(K):
        w_one = [1.0 if j == m else 0.0 for j in range(K)]
        b_m, tot_n = _eval_wt(w_one, [1.0] * K)
        indiv_bpbs.append(b_m)
    unif_w = [1.0 / float(K)] * K
    unif_bpb, tot_n = _eval_wt(unif_w, [1.0] * K)

    log_w = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
    log_t = torch.zeros(K, dtype=torch.float32, device=device, requires_grad=True)
    if tot_n >= 32.0:
        opt = torch.optim.Adam([log_w, log_t], lr=0.04)
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            g_w = torch.zeros_like(log_w)
            g_t = torch.zeros_like(log_t)
            for a in range(0, n_loc, 1024):
                b = min(n_loc, a + 1024)
                w_prob = torch.softmax(log_w, dim=0)
                temps = torch.exp(log_t).clamp(0.75, 1.35)
                acc = None
                for m in range(K):
                    lp_m = F.log_softmax(M_lg[m][a:b] / temps[m], dim=-1) + torch.log(w_prob[m].clamp_min(1e-6))
                    acc = lp_m if acc is None else torch.logaddexp(acc, lp_m)
                loss = F.nll_loss(acc, T_gt[a:b], reduction="sum") / max(1.0, tot_n)
                gw_c, gt_c = torch.autograd.grad(loss, (log_w, log_t))
                g_w.add_(gw_c)
                g_t.add_(gt_c)
            if world > 1 and dist.is_initialized():
                flat = torch.cat([g_w, g_t])
                dist.all_reduce(flat)
                g_w, g_t = flat[:K].clone(), flat[K:].clone()
            log_w.grad = g_w
            log_t.grad = g_t
            opt.step()
            with torch.no_grad():
                log_t.clamp_(math.log(0.75), math.log(1.35))

    with torch.no_grad():
        if world > 1 and dist.is_initialized():
            dist.broadcast(log_w.data, src=0)
            dist.broadcast(log_t.data, src=0)
        cand_w = [float(x) for x in torch.softmax(log_w, dim=0).tolist()]
        cand_t = [float(x) for x in torch.exp(log_t).clamp(0.75, 1.35).tolist()]
    cal_bpb, _ = _eval_wt(cand_w, cand_t)

    if (unif_bpb - cal_bpb) >= 0.00005:
        final_w, final_t, final_bpb = cand_w, cand_t, cal_bpb
    else:
        final_w, final_t, final_bpb = unif_w, [1.0] * K, unif_bpb

    info = {
        "num_members": K,
        "indiv_bpbs": [round(x, 6) for x in indiv_bpbs],
        "uniform_bpb": round(unif_bpb, 6),
        "calibrated_bpb": round(final_bpb, 6),
        "delta_vs_best_indiv": round(final_bpb - min(indiv_bpbs), 6),
        "weights": [round(x, 6) for x in final_w],
        "temps": [round(x, 6) for x in final_t],
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    if rank == 0:
        print(
            f"[ens cal] K={K} t={info['cal_s']:.2f}s indiv={[round(x,5) for x in indiv_bpbs]} "
            f"unif={unif_bpb:.5f} -> cal={final_bpb:.5f} (vs_best_indiv={info['delta_vs_best_indiv']:+.5f} BPB) "
            f"w={[round(x,3) for x in final_w]} T={[round(x,3) for x in final_t]}",
            flush=True,
        )
    return info
