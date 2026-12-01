"""Zero-Staleness Layer-(L-1) SwiGLU + Spherical-Tangent 3TS Krause-RMS `lm_head` PR-TTT.

Key design (citations in forum #5f0dd0e, #8ddb01d, DIGEST_01.md, sr-18 #4f206be):
  - Zero KV-cache staleness: adapts ONLY Layer-(L-1) SwiGLU (`w_gate, w_up, w_down`, 6.3M-9.4M nonlinear params)
    and Spherical-Tangent 3-Timescale (Ultra-Fast / Fast / Slow) `lm_head` (33.5M params), sitting strictly AFTER
    all GAU attention layers. Attention layers 0..L-1 execute ONCE per window; zero trunk recomputation.
  - Spherical-Tangent 3TS Krause-RMS `lm_head` adaptation:
    * `h_rms` gradient normalization + Empirical-Bayes Fisher prior `phi_prior = rsqrt(1 + alpha * rel_fisher)`
      + online Krause saturation `rsqrt(1 + 0.5*D * acc_g2)` (no `row_sq_mean` dilution on sparse vocab updates!).
    * Tangent-plane projection onto each row's prior unit sphere `w0_unit`, per-row relative step clip,
      3-timescale traces (`delta_u` immediate turn, `delta_f` current file/tool, `delta_s` repo-wide),
      and exact spherical retraction preserving `||W_head[v]||_2 = r0_head[v]` (zero logit temperature drift!).
    * Optional Bijective Escape-Conjugate Margin Coupling (`gamma_conj`, `bij_lut`: raw <-> JSON-escaped pairs)
      and Cache-Tilted negative-gradient damping (`gamma_neg`, `r0_pow`).
  - Layer-(L-1) SwiGLU adaptation:
    * Pure analytic backward through `final_norm -> post_mlp_layernorm -> W_down -> SiLU(g)*u -> W_gate/W_up`,
      with global-floor RMS preconditioning and elastic L2 anchor to `theta_0`.
  - Pointer-Responsibility Weighting (`pr_alpha`): downweights tokens already explained by exact causal
    4-gram copies `(1 - pr_alpha * is_copy)`, focusing fast-weight capacity on uncopied session structure.
  - Pure `@torch.no_grad()` on cloned local tensors: zero autograd, zero GPU->CPU syncs,
    100% stateless (`max_diff == 0.0`), 100% strictly causal (`max_diff == 0.0`).
"""
import torch
import torch.nn.functional as F


DEFAULT_PRTTT_CFG = dict(
    enabled=False,
    chunk_size=128,
    # Spherical-Tangent 3TS Krause-RMS lm_head hyperparameters
    eta_ultra=0.0,
    eta_fast=0.0,
    eta_slow=0.0,
    dec_ultra=0.28,
    dec_fast=0.065,
    dec_slow=0.005,
    max_rel_tan=0.30,
    step_clip_rel=0.35,
    fisher_prior_alpha=4.0,
    gamma_conj=0.0,
    gamma_neg=1.0,
    r0_pow=1.0,
    # Layer-(L-1) SwiGLU PR-TTT hyperparameters
    lr_mlp=0.0,
    decay_mlp=0.025,
    rms_floor_mlp=0.10,
    rms_beta2=0.90,
    max_grad_norm_mlp=1.5,
    # Causal role & pointer-responsibility weights
    pr_alpha=0.5,
    w_tool_call=1.5,
    w_tool_resp=1.0,
    w_think=0.75,
    w_user=0.75,
    w_sys=0.25,
)


def causal_4gram_is_copy(ids: torch.Tensor) -> torch.Tensor:
    """Returns float32 `[T]` where `is_copy[j] = 1.0` iff 4-gram `(ids[j-2..j+1])` appeared at some earlier `r < j`.
    Strictly causal in `ids[:j+2]`.
    """
    T = int(ids.numel())
    out = torch.zeros(T, dtype=torch.float32, device=ids.device)
    if T < 5:
        return out
    x = ids.to(torch.int64)
    p1 = 1000003
    p2 = 1000033
    p3 = 1000037
    h4 = ((x[:-3] * p1) ^ x[1:-2]) * p2
    h4 = ((h4 ^ x[2:-1]) * p3) ^ x[3:]
    order = torch.argsort(h4, stable=True)
    sh = h4.index_select(0, order)
    dup_sorted = torch.zeros_like(sh, dtype=torch.bool)
    dup_sorted[1:] = sh[1:] == sh[:-1]
    out_slice = torch.zeros(h4.numel(), dtype=torch.float32, device=ids.device)
    out_slice.scatter_(0, order, dup_sorted.to(torch.float32))
    out[2 : T - 1] = out_slice
    return out


def build_causal_role_weights(
    role_ids: torch.Tensor,
    in_tool_call: torch.Tensor,
    is_copy: torch.Tensor,
    cfg: dict,
) -> torch.Tensor:
    """Strictly causal per-position PR-TTT training weights `[T]`."""
    w_sys = float(cfg.get("w_sys", 0.25))
    w_user = float(cfg.get("w_user", 0.75))
    w_resp = float(cfg.get("w_tool_resp", 1.0))
    w_think = float(cfg.get("w_think", 0.75))
    w_tc = float(cfg.get("w_tool_call", 1.5))
    lut = torch.tensor([w_sys, w_user, w_resp, w_think, w_tc], dtype=torch.float32, device=role_ids.device)
    w = lut.index_select(0, role_ids.clamp(0, 4))
    if in_tool_call is not None:
        w = torch.where(in_tool_call, torch.full_like(w, w_tc), w)
    pr_alpha = float(cfg.get("pr_alpha", 0.5))
    if pr_alpha > 0.0 and is_copy is not None:
        w = w * (1.0 - pr_alpha * is_copy)
    return w


def static_last_mlp_and_norm(
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    gamma_p: torch.Tensor,
    gamma_f: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Exact pure-IEEE-FP32 static Layer-(L-1) SwiGLU + post_mlp_layernorm + final_norm -> `h_out` (`[T, D]`)."""
    dev = h_mlp.device
    _prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if _prev_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        hm_f = h_mlp.float()
        gf = F.linear(hm_f, W_gate.float())
        uf = F.linear(hm_f, W_up.float())
        act_f = F.silu(gf) * uf
        of = F.linear(act_f, W_down.float())
        r_p = torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + eps)
        xf = x_mid.float() + of * r_p * gamma_p.float()
        r_f = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        h_out = xf * r_f * gamma_f.float()
        return h_out
    finally:
        if _prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = _prev_tf32


@torch.no_grad()
def run_pr_ttt(
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    ids: torch.Tensor,
    W_gate_0: torch.Tensor,
    W_up_0: torch.Tensor,
    W_down_0: torch.Tensor,
    gamma_p: torch.Tensor,
    gamma_f: torch.Tensor,
    W_head_0: torch.Tensor,
    eps: float,
    cfg: dict,
    role_ids: torch.Tensor,
    in_tool_call: torch.Tensor,
    head_fisher: torch.Tensor = None,
    bij_lut: torch.Tensor = None,
    return_adapted_h: bool = False,
):
    """Run strictly-causal, stateless Layer-(L-1) SwiGLU + Spherical-Tangent 3TS Krause-RMS `lm_head` PR-TTT."""
    T, D = x_mid.shape
    V = W_head_0.shape[0]
    dev = x_mid.device
    act_dt = x_mid.dtype

    C = max(16, int(cfg.get("chunk_size", 128)))
    eta_u = float(cfg.get("eta_ultra", 0.0))
    eta_f = float(cfg.get("eta_fast", cfg.get("lr_head_fast", 0.0)))
    eta_s = float(cfg.get("eta_slow", cfg.get("lr_head", 0.0)))
    use_u = eta_u > 0.0
    use_f = eta_f > 0.0
    use_s = eta_s > 0.0
    adapt_head = use_u or use_f or use_s
    lr_mlp = float(cfg.get("lr_mlp", 0.0))
    adapt_mlp = (lr_mlp > 0.0) and (W_gate_0 is not None)

    dec_u = float(cfg.get("dec_ultra", 0.28))
    dec_f = float(cfg.get("dec_fast", cfg.get("decay_head_fast", 0.065)))
    dec_s = float(cfg.get("dec_slow", cfg.get("decay_head", 0.005)))
    max_rel_tan = float(cfg.get("max_rel_tan", 0.30))
    step_clip_rel = float(cfg.get("step_clip_rel", 0.35))
    prior_alpha = float(cfg.get("fisher_prior_alpha", 4.0))
    gamma_conj = float(cfg.get("gamma_conj", 0.0))
    gamma_neg = float(cfg.get("gamma_neg", 1.0))
    r0_pow = float(cfg.get("r0_pow", 1.0))
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)
    if use_conj:
        bij_lut = bij_lut.to(device=dev, dtype=torch.long)

    decay_mlp = float(cfg.get("decay_mlp", 0.025))
    rms_floor_mlp = float(cfg.get("rms_floor_mlp", 0.10))
    rms_beta2 = float(cfg.get("rms_beta2", 0.90))
    mgn_mlp = float(cfg.get("max_grad_norm_mlp", 1.5))

    # Local cloned FP32 working weights + compute-dtype views (100% stateless!)
    # Keep lm_head strictly in FP32 to eliminate the BF16 0.25 ULP rounding cliff on high-magnitude logits.
    Wh0 = W_head_0.detach().float()
    W_head_f = Wh0
    if adapt_head:
        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0 / r0_head
        delta_u = torch.zeros_like(Wh0) if use_u else None
        delta_f = torch.zeros_like(Wh0) if use_f else None
        delta_s = torch.zeros_like(Wh0) if use_s else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)
        if head_fisher is not None and head_fisher.numel() == V:
            hf = head_fisher.to(device=dev, dtype=torch.float32).clamp_min(0.0)
            phi_prior = torch.rsqrt(1.0 + prior_alpha * hf)
        else:
            phi_prior = torch.ones(V, dtype=torch.float32, device=dev)

    has_mlp = W_gate_0 is not None
    if has_mlp:
        W_gate_f0 = W_gate_0.detach().float()
        W_up_f0 = W_up_0.detach().float()
        W_down_f0 = W_down_0.detach().float()
        W_gate_f = W_gate_f0.clone() if adapt_mlp else W_gate_f0
        W_up_f = W_up_f0.clone() if adapt_mlp else W_up_f0
        W_down_f = W_down_f0.clone() if adapt_mlp else W_down_f0
        gp_f = gamma_p.detach().float()
    gf_f = gamma_f.detach().float()

    if adapt_mlp:
        v_gate = torch.zeros_like(W_gate_f)
        v_up = torch.zeros_like(W_up_f)
        v_down = torch.zeros_like(W_down_f)
        w_rms_gate = W_gate_f0.square().mean().sqrt().clamp_min(1e-4)
        w_rms_up = W_up_f0.square().mean().sqrt().clamp_min(1e-4)
        w_rms_down = W_down_f0.square().mean().sqrt().clamp_min(1e-4)
        mlp_step_idx = 0

    # Strictly causal weights (`w[j]` depends only on `ids[:j+2]`)
    is_copy = causal_4gram_is_copy(ids) if float(cfg.get("pr_alpha", 0.5)) > 0.0 else None
    tok_w = build_causal_role_weights(role_ids, in_tool_call, is_copy, cfg)
    neg_ones = torch.full((C, 1), -1.0, dtype=torch.float32, device=dev)

    logits_out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out_buf = torch.empty((T, D), dtype=act_dt, device=dev) if return_adapted_h else None

    _prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else None
    if _prev_tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for s in range(0, T, C):
            e = min(s + C, T)
            c_len = e - s
            xm = x_mid[s:e]

            # ---- 1. Forward predict chunk [s:e] in pure IEEE FP32 BEFORE seeing targets in [s+1:e+1] ----
            if has_mlp:
                hm_f = h_mlp[s:e].float()
                gf = F.linear(hm_f, W_gate_f)
                uf = F.linear(hm_f, W_up_f)
                sg = torch.sigmoid(gf)
                silu_g = gf * sg
                act_f = silu_g * uf
                of = F.linear(act_f, W_down_f)
                r_p = torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + eps)
                o_hat = of * r_p
                xf = xm.float() + o_hat * gp_f
            else:
                xf = xm.float()

            r_f = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
            x_hat = xf * r_f
            h_out_f = x_hat * gf_f
            lg = F.linear(h_out_f, W_head_f)
            logits_out[s:e] = lg
            if h_out_buf is not None:
                h_out_buf[s:e] = h_out_f.to(act_dt)

            # ---- 2. Causal update on completed chunk [s:e] (only if future positions >= e exist!) ----
            if e >= T:
                break
            tgt = ids[s + 1 : e + 1]
            wc = tok_w[s:e]
            inv_c = 1.0 / float(c_len)
            probs = F.softmax(lg, dim=-1)

            # Clean CE gradient for Layer-(L-1) SwiGLU backprop
            if adapt_mlp:
                if adapt_head and (use_conj or abs(gamma_neg - 1.0) > 1e-6):
                    dl_mlp = probs.clone()
                else:
                    dl_mlp = probs
                dl_mlp.scatter_add_(1, tgt.unsqueeze(1), neg_ones[:c_len])
                dl_mlp.mul_((wc * inv_c).unsqueeze(1))
                dh_out = dl_mlp @ W_head_f

            # Spherical-Tangent 3TS Krause-RMS lm_head update (+ optional conjugate coupling & cache tilt)
            if adapt_head:
                if adapt_mlp and (not use_conj) and abs(gamma_neg - 1.0) <= 1e-6:
                    dl_head = dl_mlp
                else:
                    dl_head = probs
                    if abs(gamma_neg - 1.0) > 1e-6:
                        dl_head.mul_(gamma_neg)
                    if use_conj:
                        ct_c = bij_lut.index_select(0, tgt)
                        has_c = ct_c >= 0
                        tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                        conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                        dl_head.scatter_add_(1, tgt.unsqueeze(1), tgt_sub)
                        dl_head.scatter_add_(1, ct_c.clamp(min=0).unsqueeze(1), conj_sub)
                    else:
                        dl_head.scatter_add_(1, tgt.unsqueeze(1), neg_ones[:c_len])
                    dl_head.mul_((wc * inv_c).unsqueeze(1))

                g_raw = dl_head.T @ h_out_f
                h_rms = h_out_f.square().mean().sqrt().clamp(min=1e-6)
                g_n = g_raw / h_rms

                acc_g2.add_(g_n.square().sum(dim=-1), alpha=inv_D)
                row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_g2)
                u_h = (g_n * row_pre.unsqueeze(1)) * r0_step

                u_perp = u_h - (u_h * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
                u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
                u_perp.mul_(torch.clamp((step_clip_rel * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

                # Pure GPU-side activity gate (zero GPU->CPU syncs!)
                eff_gate = wc.mean().clamp(0.0, 1.5)
                delta_tot = None
                if delta_u is not None:
                    delta_u.mul_(torch.clamp(1.0 - dec_u * eff_gate, min=0.0)).add_(u_perp, alpha=-eta_u)
                    delta_tot = delta_u.clone()
                if delta_f is not None:
                    delta_f.mul_(torch.clamp(1.0 - dec_f * eff_gate, min=0.0)).add_(u_perp, alpha=-eta_f)
                    delta_tot = delta_f.clone() if delta_tot is None else delta_tot.add_(delta_f)
                if delta_s is not None:
                    delta_s.mul_(torch.clamp(1.0 - dec_s * eff_gate, min=0.0)).add_(u_perp, alpha=-eta_s)
                    delta_tot = delta_s.clone() if delta_tot is None else delta_tot.add_(delta_s)

                delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
                d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
                W_new = Wh0 + delta_tot
                W_head_f = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

            # Layer-(L-1) SwiGLU update in pure IEEE FP32 with global-floor RMS + elastic L2 anchor
            if adapt_mlp:
                y_f = dh_out * gf_f
                dx_out = r_f * (y_f - x_hat * (y_f * x_hat).mean(dim=-1, keepdim=True))
                y_p = dx_out * gp_f
                do_f = r_p * (y_p - o_hat * (y_p * o_hat).mean(dim=-1, keepdim=True))

                dW_down = do_f.T @ act_f
                dact_f = do_f @ W_down_f
                du_f = dact_f * silu_g
                dg_f = dact_f * uf * (sg * (1.0 + gf * (1.0 - sg)))
                dW_up = du_f.T @ hm_f
                dW_gate = dg_f.T @ hm_f

                tot_sq = dW_down.square().sum() + dW_up.square().sum() + dW_gate.square().sum()
                gn_m = tot_sq.sqrt().clamp_min(1e-12)
                sc = torch.clamp(mgn_mlp / gn_m, max=1.0)
                dW_down.mul_(sc)
                dW_up.mul_(sc)
                dW_gate.mul_(sc)

                mlp_step_idx += 1
                bc2 = 1.0 - (rms_beta2 ** mlp_step_idx)
                for W_f, W_f0, dW, v_buf, w_rms in (
                    (W_gate_f, W_gate_f0, dW_gate, v_gate, w_rms_gate),
                    (W_up_f, W_up_f0, dW_up, v_up, w_rms_up),
                    (W_down_f, W_down_f0, dW_down, v_down, w_rms_down),
                ):
                    v_buf.mul_(rms_beta2).add_(dW.square(), alpha=1.0 - rms_beta2)
                    v_hat = v_buf / bc2
                    v_floor = rms_floor_mlp * v_hat.mean().clamp_min(1e-12)
                    step_mat = dW * torch.rsqrt(v_hat + v_floor)
                    step_rms = step_mat.square().mean().sqrt()
                    scale = (-(lr_mlp) * w_rms) / torch.clamp(step_rms, min=1.0)
                    if decay_mlp > 0.0:
                        W_f.lerp_(W_f0, decay_mlp)
                    W_f.add_(step_mat * scale)
    finally:
        if _prev_tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = _prev_tf32

    if return_adapted_h:
        return logits_out, h_out_buf
    return logits_out
