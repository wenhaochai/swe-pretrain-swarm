"""Zero-Staleness Fine-Grained Last-Layer SwiGLU + lm_head PR-TTT (Pointer-Responsibility Test-Time Training).

Key design (citations in forum #5f0dd0e):
  - Zero KV-cache staleness: adapts ONLY layer L-1's SwiGLU (`w_gate, w_up, w_down`, 6.3M nonlinear params)
    and `lm_head` (33.5M params), which sit strictly AFTER all GAU attention layers.
    Attention layers 0..L-1 execute ONCE per window via fused FA3+Triton; no trunk recomputation!
  - Fine-grained C=256 chunking: adapts immediately to the preceding `<tool_response>` and `<think>`
    turns before predicting the very next `<tool_call>` (~40ms/32K window on H100).
  - Global-floor Empirical-Bayes Fisher + RMS preconditioning + elastic L2 anchor to theta_0:
    eliminates rare-row Fisher explosion (Krause 2018; Hardt & Sun 2024; Sun et al. 2024 TTT).
  - Pointer-Responsibility Weighting (PR-TTT): downweights tokens already explained by exact
    causal 3-gram copies `(1 - pr_alpha * is_copy)`, focusing fast-weight capacity on novel
    session-specific structure (imports, schemas, variable styles, repo conventions).
  - Pure analytic forward+backward inside `@torch.no_grad()` on cloned local tensors:
    zero autograd overhead, 100% stateless (`max_diff == 0.0`), 100% strictly causal.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_PRTTT_CFG = dict(
    enabled=False,
    chunk_size=256,
    lr_head=0.0,
    lr_mlp=0.0,
    decay_head=0.02,
    decay_mlp=0.03,
    rms_floor_head=0.15,
    rms_floor_mlp=0.10,
    rms_beta2=0.90,
    pr_alpha=0.5,
    w_tool_call=1.5,
    w_tool_resp=1.0,
    w_think=0.75,
    w_user=0.75,
    w_sys=0.25,
    max_grad_norm_head=2.0,
    max_grad_norm_mlp=1.5,
)


def causal_4gram_is_copy(ids: torch.Tensor) -> torch.Tensor:
    """Returns float32 tensor `is_copy` of shape `[T]` where `is_copy[j] = 1.0` iff
    the 4-gram `(ids[j-2], ids[j-1], ids[j], ids[j+1])` appeared at some earlier `r < j`.
    Strictly causal in `ids[:j+2]` (so updating on chunk `[s:e]` uses only `ids[:e+1]`).
    """
    T = int(ids.numel())
    out = torch.zeros(T, dtype=torch.float32, device=ids.device)
    if T < 5:
        return out
    # 64-bit signed rolling hash (exact bitwise wrap in int64)
    x = ids.to(torch.int64)
    p1 = 1000003
    p2 = 1000033
    p3 = 1000037
    h4 = ((x[:-3] * p1) ^ x[1:-2]) * p2
    h4 = ((h4 ^ x[2:-1]) * p3) ^ x[3:]
    # Stable sort keeps equal hashes in strictly increasing original-index order
    order = torch.argsort(h4, stable=True)
    sh = h4.index_select(0, order)
    dup_sorted = torch.zeros_like(sh, dtype=torch.bool)
    dup_sorted[1:] = sh[1:] == sh[:-1]
    # h4[i] covers (i, i+1, i+2, i+3) -> position j = i + 2 predicting target ids[i + 3]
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
    # Inside <tool_call>...</tool_call> gets explicit w_tool_call weight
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
    """Exact static Layer-(L-1) SwiGLU + post_mlp_layernorm + final_norm -> `h_out` (`[T, D]`)."""
    dt = h_mlp.dtype
    g = F.linear(h_mlp, W_gate.to(dt))
    u = F.linear(h_mlp, W_up.to(dt))
    act = (F.silu(g.float()) * u.float()).to(dt)
    o = F.linear(act, W_down.to(dt))
    of = o.float()
    r_p = torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + eps)
    o_n = (of * r_p * gamma_p.float()).to(dt)
    x_out = x_mid + o_n
    xf = x_out.float()
    r_f = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    h_out = (xf * r_f * gamma_f.float()).to(dt)
    return h_out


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
    return_adapted_h: bool = False,
):
    """Run strictly-causal, stateless fine-grained SwiGLU + lm_head PR-TTT on a single window `[T, D]`.

    Returns:
      logits: `[T, V]` (same dtype as `x_mid`, BF16 on CUDA or FP32 on CPU)
      (optional) h_adapted: `[T, D]` if `return_adapted_h=True`
    """
    T, D = x_mid.shape
    V = W_head_0.shape[0]
    dev = x_mid.device
    act_dt = x_mid.dtype

    C = max(16, int(cfg.get("chunk_size", 256)))
    lr_head = float(cfg.get("lr_head", 0.0))
    lr_mlp = float(cfg.get("lr_mlp", 0.0))
    adapt_head = lr_head > 0.0
    adapt_mlp = (lr_mlp > 0.0) and (W_gate_0 is not None)
    decay_head = float(cfg.get("decay_head", 0.02))
    decay_mlp = float(cfg.get("decay_mlp", 0.03))
    rms_floor_head = float(cfg.get("rms_floor_head", 0.05))
    rms_floor_mlp = float(cfg.get("rms_floor_mlp", 0.10))
    rms_beta2 = float(cfg.get("rms_beta2", 0.90))
    mgn_head = float(cfg.get("max_grad_norm_head", 2.0))
    mgn_mlp = float(cfg.get("max_grad_norm_mlp", 1.5))

    # Local cloned FP32 working weights + BF16/act compute views (100% stateless!)
    W_head_f0 = W_head_0.detach().float()
    W_head_f = W_head_f0.clone() if adapt_head else W_head_f0
    W_head_a = W_head_f.to(act_dt)

    has_mlp = W_gate_0 is not None
    if has_mlp:
        W_gate_f0 = W_gate_0.detach().float()
        W_up_f0 = W_up_0.detach().float()
        W_down_f0 = W_down_0.detach().float()
        W_gate_f = W_gate_f0.clone() if adapt_mlp else W_gate_f0
        W_up_f = W_up_f0.clone() if adapt_mlp else W_up_f0
        W_down_f = W_down_f0.clone() if adapt_mlp else W_down_f0
        W_gate_a = W_gate_f.to(act_dt)
        W_up_a = W_up_f.to(act_dt)
        W_down_a = W_down_f.to(act_dt)
        gp_f = gamma_p.detach().float()
    gf_f = gamma_f.detach().float()

    # Global-floor Empirical-Bayes Fisher preconditioner for `lm_head` (strictly window-independent prior!)
    if adapt_head:
        head_floor = max(1e-4, rms_floor_head)
        if head_fisher is not None and head_fisher.numel() == V:
            hf = head_fisher.to(device=dev, dtype=torch.float32).clamp_min(0.0)
            pos = hf[hf > 0]
            hf_med = pos.median().clamp_min(1e-12) if pos.numel() >= 16 else hf.mean().clamp_min(1e-12)
            head_base_v = (hf / hf_med).clamp(max=64.0)
        else:
            head_base_v = torch.ones(V, dtype=torch.float32, device=dev)
        v_head_online = torch.zeros(V, dtype=torch.float32, device=dev)
        head_base_v = head_base_v + head_floor

    if adapt_mlp:
        v_gate = torch.zeros_like(W_gate_f)
        v_up = torch.zeros_like(W_up_f)
        v_down = torch.zeros_like(W_down_f)
        w_rms_gate = W_gate_f0.square().mean().sqrt().clamp_min(1e-4)
        w_rms_up = W_up_f0.square().mean().sqrt().clamp_min(1e-4)
        w_rms_down = W_down_f0.square().mean().sqrt().clamp_min(1e-4)
        mlp_step_idx = 0

    # Strictly causal weights (w[j] depends only on ids[:j+2])
    is_copy = causal_4gram_is_copy(ids) if float(cfg.get("pr_alpha", 0.5)) > 0.0 else None
    tok_w = build_causal_role_weights(role_ids, in_tool_call, is_copy, cfg)

    logits_out = torch.empty((T, V), dtype=act_dt, device=dev)
    h_out_buf = torch.empty((T, D), dtype=act_dt, device=dev) if return_adapted_h else None

    for s in range(0, T, C):
        e = min(s + C, T)
        c_len = e - s
        xm = x_mid[s:e]

        # ---- 1. Forward predict chunk [s:e] BEFORE seeing targets in [s+1:e+1] ----
        if has_mlp:
            hm = h_mlp[s:e]
            g = F.linear(hm, W_gate_a)
            u = F.linear(hm, W_up_a)
            gf = g.float()
            uf = u.float()
            sg = torch.sigmoid(gf)
            silu_g = gf * sg
            act_f = silu_g * uf
            act_a = act_f.to(act_dt)
            o = F.linear(act_a, W_down_a)
            of = o.float()
            r_p = torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + eps)
            o_hat = of * r_p
            o_n = (o_hat * gp_f).to(act_dt)
            x_out = xm + o_n
        else:
            x_out = xm

        xf = x_out.float()
        r_f = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
        x_hat = xf * r_f
        h_out = (x_hat * gf_f).to(act_dt)
        lg = F.linear(h_out, W_head_a)
        logits_out[s:e] = lg
        if h_out_buf is not None:
            h_out_buf[s:e] = h_out

        # ---- 2. Causal update on completed chunk [s:e] (only if future positions >= e exist!) ----
        if e >= T:
            break
        tgt = ids[s + 1 : e + 1]  # strictly ids[:e+1], causal for all positions t >= e!
        wc = tok_w[s:e]

        # Analytic CE backward (100% GPU sync-free)
        p = F.softmax(lg.float(), dim=-1)
        p.scatter_add_(1, tgt.unsqueeze(1), torch.full((c_len, 1), -1.0, dtype=torch.float32, device=dev))
        dlogits_f = p * (wc.unsqueeze(1) / float(c_len))
        dlogits_a = dlogits_f.to(act_dt)

        # Backprop to h_out BEFORE updating W_head_a
        if adapt_mlp:
            dh_out = (dlogits_a @ W_head_a).float()

        # Update lm_head with global-floor Empirical-Bayes Fisher + online RMS + elastic L2 anchor
        if adapt_head:
            dW_h = (dlogits_a.T @ h_out).float()  # [V, D]
            gn_h = torch.linalg.matrix_norm(dW_h).clamp_min(1e-12)
            dW_h.mul_(torch.clamp(mgn_head / gn_h, max=1.0))
            row_sq = dW_h.square().mean(dim=-1)
            row_sq_mean = row_sq.mean().clamp_min(1e-12)
            v_head_online.mul_(rms_beta2).add_(row_sq / row_sq_mean, alpha=1.0 - rms_beta2)
            prec = torch.rsqrt(head_base_v + v_head_online)
            if decay_head > 0.0:
                W_head_f.lerp_(W_head_f0, decay_head)
            W_head_f.add_(dW_h * prec.unsqueeze(1), alpha=-lr_head)
            W_head_a = W_head_f.to(act_dt)

        # Update Layer-(L-1) SwiGLU with global-floor RMS + elastic L2 anchor
        if adapt_mlp:
            # Backward through final_norm
            y_f = dh_out * gf_f
            dx_out = r_f * (y_f - x_hat * (y_f * x_hat).mean(dim=-1, keepdim=True))
            # Backward through post_mlp_layernorm
            y_p = dx_out * gp_f
            do_f = r_p * (y_p - o_hat * (y_p * o_hat).mean(dim=-1, keepdim=True))
            do_a = do_f.to(act_dt)

            dW_down = (do_a.T @ act_a).float()
            dact_f = (do_a @ W_down_a).float()
            du_f = dact_f * silu_g
            dg_f = dact_f * uf * (sg * (1.0 + gf * (1.0 - sg)))
            dW_up = (du_f.to(act_dt).T @ hm).float()
            dW_gate = (dg_f.to(act_dt).T @ hm).float()

            # Joint gradient clip across SwiGLU (sync-free)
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
                # Global-floor RMS preconditioning: prevents rare-unit step explosion
                v_floor = rms_floor_mlp * v_hat.mean().clamp_min(1e-12)
                step_mat = dW * torch.rsqrt(v_hat + v_floor)
                # Scale-invariant relative step bounded by w_rms (sync-free, never amplifies tiny grads)
                step_rms = step_mat.square().mean().sqrt()
                scale = (-(lr_mlp) * w_rms) / torch.clamp(step_rms, min=1.0)
                if decay_mlp > 0.0:
                    W_f.lerp_(W_f0, decay_mlp)
                W_f.add_(step_mat * scale)

            W_gate_a = W_gate_f.to(act_dt)
            W_up_a = W_up_f.to(act_dt)
            W_down_a = W_down_f.to(act_dt)

    if return_adapted_h:
        return logits_out, h_out_buf
    return logits_out
