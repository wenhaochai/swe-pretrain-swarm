"""Zero-Staleness, Zero-Autograd Analytic Last-Layer SwiGLU + 3TS Spherical Head Causal TTT (`sr-25/exp02`).

Grounded in Krause et al. 2018/2019 (arXiv:1904.08378), Sun et al. 2024 (arXiv:2407.04620),
Rannen-Triki et al. 2024 (arXiv:2403.01518), and sr-18 (#4f206be) / sr-44 (#ef92280):
  - All attention layers execute ONCE in a single fused SM90 Triton + FA3 pass (`model.hidden_pre_last_mlp`),
    returning `(x_mid_last, h_mlp_last)` (`[T, D]`).
  - Zero KV cache, zero KV staleness, zero autograd!
  - Adapts BOTH:
      (1) Layer `L-1`'s nonlinear SwiGLU MLP (`w_gate, w_up, w_down`) via exact analytic backward
          with Krause global-RMS preconditioning (`clip_rms=2.0`) and exponential anchor decay;
      (2) Multi-rate 3TS Spherical Tangent `lm_head` with Bijective Escape-Conjugate Margin Coupling
          (`gamma_conj`) and Empirical-Bayes Fisher prior (`phi_prior`).
  - Strictly causal (`causal_max_diff == 0.0`) and stateless across window calls.
"""
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _rms_norm_fwd_cache(x: torch.Tensor, w: torch.Tensor, eps: float):
    xf = x.float()
    r = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    u = xf * r
    return u * w.float(), u, r


def _rms_norm_bwd(dy: torch.Tensor, u: torch.Tensor, r: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    dy_w = dy.float() * w.float()
    dot_mean = (dy_w * u).mean(dim=-1, keepdim=True)
    return r * (dy_w - u * dot_mean)


def last_swiglu_forward_with_cache(
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    W_gate: torch.Tensor,
    W_up: torch.Tensor,
    W_down: torch.Tensor,
    w_post: torch.Tensor,
    w_final: torch.Tensor,
    eps: float,
):
    dt = h_mlp.dtype
    hm_f = h_mlp.float()
    g = F.linear(hm_f, W_gate.float())
    up = F.linear(hm_f, W_up.float())
    sig = torch.sigmoid(g)
    silu_g = g * sig
    act = silu_g * up
    o = F.linear(act, W_down.float())
    o_norm, u_p, r_p = _rms_norm_fwd_cache(o, w_post, eps)
    x_out = x_mid.float() + o_norm
    h_out_f, u_f, r_f = _rms_norm_fwd_cache(x_out, w_final, eps)
    h_out = h_out_f.to(dt)
    cache = (g, up, sig, silu_g, act, u_p, r_p, u_f, r_f)
    return h_out, cache


def last_swiglu_analytic_grads(
    dh_out: torch.Tensor,
    h_mlp: torch.Tensor,
    W_down: torch.Tensor,
    w_post: torch.Tensor,
    w_final: torch.Tensor,
    cache,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g, up, sig, silu_g, act, u_p, r_p, u_f, r_f = cache
    hm_f = h_mlp.float()
    dx_out = _rms_norm_bwd(dh_out, u_f, r_f, w_final)
    do = _rms_norm_bwd(dx_out, u_p, r_p, w_post)

    dW_down = torch.mm(do.t(), act)
    dact = torch.mm(do, W_down.float())

    dup = dact * silu_g
    dsilu_g = dact * up
    dg = dsilu_g * (sig * (1.0 + g * (1.0 - sig)))

    dW_gate = torch.mm(dg.t(), hm_f)
    dW_up = torch.mm(dup.t(), hm_f)
    return dW_gate, dW_up, dW_down


def _krause_tensor_step(
    W: torch.Tensor,
    W0: torch.Tensor,
    g: torch.Tensor,
    g_rms: float,
    eta: float,
    decay: float,
    eff_gate: float,
    clip_rms: float = 2.0,
):
    g_norm = g * (1.0 / max(float(g_rms), 1e-8))
    cur_rms = g_norm.square().mean().sqrt().clamp(min=1e-12)
    step_scale = torch.clamp(float(clip_rms) / cur_rms, max=1.0) * (-float(eta))
    dec_eff = min(0.5, max(0.0, decay * eff_gate))
    if dec_eff > 0.0:
        W.lerp_(W0, dec_eff)
    W.add_(g_norm * step_scale)


@torch.no_grad()
def compute_swiglu_grms(
    model,
    ctok,
    toks,
    offs: np.ndarray,
    exclude_set: set,
    device,
    rank: int,
    world: int,
    use_ddp: bool,
    doc_boundaries_fn,
    rope_tables_fn,
    seed: int = 0,
    n_chunks_per_rank: int = 4,
    chunk_len: int = 256,
) -> Tuple[Dict[str, float], float]:
    t0 = time.perf_counter()
    blk = model.layers[-1]
    if getattr(blk, "mlp_dim", 0) <= 0:
        return {}, 0.0

    rng = np.random.default_rng((int(seed), 91827, rank))
    train_docs = np.asarray(
        [i for i in range(len(offs)) if (i not in exclude_set) and (int(offs[i, 1] - offs[i, 0]) >= 16)],
        dtype=np.int64,
    )
    if len(train_docs) == 0:
        train_docs = np.asarray([i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) >= 4], dtype=np.int64)
    if len(train_docs) == 0:
        return {"w_gate": 1e-3, "w_up": 1e-3, "w_down": 1e-3}, 0.0

    T_max = int(model.c["seq_len"])
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = rope_tables_fn(T_max, r_dim, float(model.c["rope_theta"]), device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))
    Wh = model.lm_head.weight.detach()
    Wg = blk.w_gate.weight.detach()
    Wu = blk.w_up.weight.detach()
    Wd = blk.w_down.weight.detach()
    w_post = blk.post_mlp_layernorm.detach()
    w_final = model.norm.detach()
    eps = float(blk.eps)

    acc = torch.zeros(3, dtype=torch.float64, device=device)
    n_done = 0
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for _ in range(int(n_chunks_per_rank)):
            doc = int(rng.choice(train_docs))
            lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
            win = min(hi - lo, min(T_max, max(32, chunk_len * 2)))
            if hi - lo > win:
                lo += int(rng.integers(0, hi - lo - win + 1))
            hi = lo + win
            if hi - lo < 3:
                continue
            ids = torch.from_numpy(np.asarray(toks[lo:hi], dtype=np.int64)).to(device)
            cu, mx, pos, dk = doc_boundaries_fn(ids[None], eos_id=eos_id)
            lp = torch.log1p(pos.float() * (1.0 / 16.0))
            sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
            x_mid, h_mlp = model.hidden_pre_last_mlp(
                ids, rope_cos[pos], rope_sin[pos], dk, cu, max(1, len(ids)), log_pos=lp, sink_local=sl
            )
            m = min(chunk_len, len(ids) - 1)
            if m <= 0:
                continue
            h_c, cache = last_swiglu_forward_with_cache(
                x_mid[:m], h_mlp[:m], Wg, Wu, Wd, w_post, w_final, eps
            )
            logits_c = F.linear(h_c.float(), Wh.float())
            probs = torch.softmax(logits_c, dim=-1)
            tgt = ids[1 : m + 1]
            probs.scatter_add_(1, tgt[:, None], torch.full((m, 1), -1.0, dtype=torch.float32, device=device))
            probs.mul_(1.0 / float(max(1, m)))
            dh = torch.mm(probs.to(h_c.dtype), Wh.to(h_c.dtype)).float()
            dWg, dWu, dWd = last_swiglu_analytic_grads(dh, h_mlp[:m], Wd, w_post, w_final, cache)
            acc[0] += float(dWg.square().mean().item())
            acc[1] += float(dWu.square().mean().item())
            acc[2] += float(dWd.square().mean().item())
            n_done += 1
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    if n_done > 0:
        acc /= float(n_done)
    if use_ddp and dist.is_initialized() and world > 1:
        dist.all_reduce(acc, op=dist.ReduceOp.AVG)
    vals = acc.clamp(min=1e-16).sqrt().tolist()
    if n_done == 0:
        return {"w_gate": 1e-3, "w_up": 1e-3, "w_down": 1e-3}, 0.0
    out = {"w_gate": float(vals[0]), "w_up": float(vals[1]), "w_down": float(vals[2])}
    return out, round(time.perf_counter() - t0, 2)


@torch.no_grad()
def finish_static_last_swiglu(model, x_mid_last: torch.Tensor, h_mlp_last: torch.Tensor) -> torch.Tensor:
    T, D = x_mid_last.shape
    dt = x_mid_last.dtype
    dev = x_mid_last.device
    if T == 0:
        return torch.empty((0, D), dtype=dt, device=dev)
    blk = model.layers[-1]
    Wg_f = blk.w_gate.weight.detach().float()
    Wu_f = blk.w_up.weight.detach().float()
    Wd_f = blk.w_down.weight.detach().float()
    w_post = blk.post_mlp_layernorm.detach()
    w_final = model.norm.detach()
    eps = float(blk.eps)
    h_static = torch.empty((T, D), dtype=dt, device=dev)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for i in range(0, T, 4096):
            j = min(T, i + 4096)
            h_c, _ = last_swiglu_forward_with_cache(
                x_mid_last[i:j], h_mlp_last[i:j], Wg_f, Wu_f, Wd_f, w_post, w_final, eps
            )
            h_static[i:j] = h_c
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    return h_static


@torch.no_grad()
def dyn_swiglu_and_3ts_logits(
    model,
    x_mid_last: torch.Tensor,
    h_mlp_last: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: Optional[torch.Tensor],
    swiglu_grms: Optional[Dict[str, float]],
    dyn_cfg: dict,
    precompute_sched_fn,
    dyn_head_only_fn,
    bij_lut: Optional[torch.Tensor] = None,
    return_hidden: bool = False,
    h_static_precomputed: Optional[torch.Tensor] = None,
):
    T, D = x_mid_last.shape
    dt = x_mid_last.dtype
    dev = x_mid_last.device
    blk = model.layers[-1]
    Wh0 = model.lm_head.weight.detach().float()
    V = Wh0.shape[0]
    if T == 0:
        empty_l = torch.empty((0, V), dtype=torch.float32, device=dev)
        return (empty_l, torch.empty((0, D), dtype=dt, device=dev)) if return_hidden else empty_l

    dyn_cfg = dyn_cfg or {}
    eta_mlp = float(dyn_cfg.get("eta_mlp", 0.0))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_head = float(dyn_cfg.get("lr_head", 0.0))
    head_mode = str(dyn_cfg.get("head_mode", "sph_multits"))
    enabled = bool(dyn_cfg.get("enabled", False))
    active_mlp = enabled and (eta_mlp > 0.0) and (getattr(blk, "mlp_dim", 0) > 0)
    active_head = enabled and (
        ((head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0))
        or ((head_mode == "frob") and (lr_head > 0.0))
    )
    chunk = max(64, int(dyn_cfg.get("chunk", 256)))

    if (not active_mlp) or (T <= chunk):
        h_st = (
            h_static_precomputed
            if h_static_precomputed is not None
            else finish_static_last_swiglu(model, x_mid_last, h_mlp_last)
        )
        if active_head and T > chunk:
            logits = dyn_head_only_fn(
                Wh0, h_st, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
            )
        else:
            logits = torch.empty((T, V), dtype=torch.float32, device=dev)
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
            if dev.type == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = False
            try:
                for i in range(0, T, chunk):
                    logits[i : i + chunk] = F.linear(h_st[i : i + chunk].float(), Wh0)
            finally:
                if dev.type == "cuda":
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return (logits, h_st) if return_hidden else logits

    Wg0 = blk.w_gate.weight.detach().float()
    Wu0 = blk.w_up.weight.detach().float()
    Wd0 = blk.w_down.weight.detach().float()
    w_post = blk.post_mlp_layernorm.detach()
    w_final = model.norm.detach()
    eps = float(blk.eps)

    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev) if return_hidden else None

    sched = precompute_sched_fn(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    Wg = Wg0.clone()
    Wu = Wu0.clone()
    Wd = Wd0.clone()
    grms = swiglu_grms or {}
    grms_g = float(grms.get("w_gate", 1e-3))
    grms_u = float(grms.get("w_up", 1e-3))
    grms_d = float(grms.get("w_down", 1e-3))
    decay_mlp = float(dyn_cfg.get("decay_mlp", 0.02))
    clip_rms = float(dyn_cfg.get("clip_rms", 2.0))

    active_3ts = enabled and (head_mode == "sph_multits") and ((eta_u + eta_f + eta_s) > 0.0)
    dec_u = float(dyn_cfg.get("dec_ultra", 0.42))
    dec_f = float(dyn_cfg.get("dec_fast", 0.12))
    dec_s = float(dyn_cfg.get("dec_slow", 0.010))
    gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
    gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
    r0_pow = float(dyn_cfg.get("r0_pow", 1.0))
    max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.30))
    step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = active_3ts and (gamma_conj > 0.0) and (bij_lut is not None)

    W_cur = Wh0.clone()
    if active_3ts:
        r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0 / r0_head
        delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)
    else:
        r0_head = r0_step = w0_unit = delta_u = delta_f = delta_s = acc_g2 = phi_prior = None

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            h_c, cache = last_swiglu_forward_with_cache(
                x_mid_last[a:b], h_mlp_last[a:b], Wg, Wu, Wd, w_post, w_final, eps
            )
            if h_out is not None:
                h_out[a:b] = h_c
            logits_c = F.linear(h_c.float(), W_cur)
            out[a:b] = logits_c
            if b >= T:
                break

            if has_rst:
                Wg.copy_(Wg0)
                Wu.copy_(Wu0)
                Wd.copy_(Wd0)
                if active_3ts:
                    if delta_u is not None:
                        delta_u.zero_()
                    if delta_f is not None:
                        delta_f.zero_()
                    if delta_s is not None:
                        delta_s.zero_()
                    acc_g2.zero_()
                    W_cur.copy_(Wh0)
                if not do_upd:
                    continue

            if not do_upd:
                continue

            tgt_c = ids_1d[a + 1 : b + 1]
            wc = w_tgt[a + 1 : b + 1]
            if rst_pos > 0:
                wc = wc.clone()
                wc[:rst_pos] = 0.0

            inv_m = 1.0 / float(max(1, m))
            probs_raw = torch.softmax(logits_c, dim=-1)

            dl_mlp = probs_raw.clone()
            dl_mlp.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
            dl_mlp.mul_((wc * inv_m)[:, None])
            dh_c = torch.mm(dl_mlp, W_cur)
            dWg, dWu, dWd = last_swiglu_analytic_grads(dh_c, h_mlp_last[a:b], Wd, w_post, w_final, cache)
            _krause_tensor_step(Wg, Wg0, dWg, grms_g, eta_mlp, decay_mlp, eff_gate, clip_rms)
            _krause_tensor_step(Wu, Wu0, dWu, grms_u, eta_mlp, decay_mlp, eff_gate, clip_rms)
            _krause_tensor_step(Wd, Wd0, dWd, grms_d, eta_mlp, decay_mlp, eff_gate, clip_rms)

            if active_3ts:
                probs_c = probs_raw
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

                g_raw = torch.mm(dl.t(), h_c.float())
                h_rms = h_c.float().square().mean().sqrt().clamp(min=1e-6)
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
                W_cur.copy_(W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10)))
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    return (out, h_out) if return_hidden else out
