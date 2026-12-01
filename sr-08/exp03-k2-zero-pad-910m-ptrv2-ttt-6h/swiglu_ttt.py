"""Zero-Sync L2-Resident Joint SwiGLU + 3TS Escape-Conjugate Causal Test-Time Adaptation & RenderCopy Calibration.

Synthesizes:
  - `Krause et al. 2018` / `Krause et al. 2019` (Dynamic Evaluation of Transformer LMs)
  - `Sun et al. 2020` / `Sun et al. 2024` (Test-Time Training with Self-Supervision)
  - `sr-68/exp01-hybrid-ptrv2-swigluttt-900s`: adapting last-layer SwiGLU MLP (`w_gate, w_up, w_down`) jointly with `lm_head`
  - `sr-08` (`exp01`/`exp02`) Multi-Rate 3TS Fisher-Preconditioned Spherical-Tangent + RFC-8259 Bijective Escape-Conjugate
    (`gamma_conj`) adaptation — upgraded here to zero CUDA-CPU syncs (`.item()`-free) and exact `MuonH` Frobenius-sphere
    retraction on `(w_gate, w_up, w_down)` across all `K` ensemble trunks.
  - Window-length-sorted DDP sharding (`KNOWN_FAILURES.md` #2) so all ranks run balanced work before collectives.
"""
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

import rendercopy as R
from pointer_v2 import (
    call_positions,
    combine_ensemble_logits_chunked,
    concat_ensemble_hidden,
    extract_special_ids,
)
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans


def static_last_mlp_and_norm(
    model: nn.Module,
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
) -> torch.Tensor:
    """Computes unadapted final normalized hidden state `h_static` (`[T, D]`) from `(x_mid, h_mlp)` (`0` trunk attention passes)."""
    blk = model.layers[-1]
    eps = float(blk.eps)
    f_eps = float(model.c["eps"])
    dt = x_mid.dtype
    wg0 = blk.w_gate.weight.detach().to(dt)
    wu0 = blk.w_up.weight.detach().to(dt)
    wd0 = blk.w_down.weight.detach().to(dt)
    post_mlp_ln = blk.post_mlp_layernorm.detach().to(dt)
    final_ln = model.norm.detach().to(dt)

    act = (F.silu(F.linear(h_mlp, wg0).float()) * F.linear(h_mlp, wu0).float()).to(dt)
    o_mlp = F.linear(act, wd0)
    of = o_mlp.float()
    o_norm = (of * torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + eps)).to(dt) * post_mlp_ln
    x_out = x_mid + o_norm
    xf = x_out.float()
    return (xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + f_eps)).to(dt) * final_ln


def _frob_tangent_retract(
    W_cur: torch.Tensor,
    W0_f32: torch.Tensor,
    pn0: torch.Tensor,
    grad: torch.Tensor,
    lr_mlp: float,
    dec_mlp: float,
    eff_gate: float,
    max_rel_mlp: float,
) -> torch.Tensor:
    """Zero-CPU-sync pure-FP32 damped Frobenius-sphere tangent step preserving `MuonH`'s exact matrix norm `||W||_F == ||W0||_F`."""
    gf = grad.float()
    g_rms = gf.square().mean().sqrt().clamp(min=1e-8)
    u = gf / g_rms
    w_anc = W_cur.float().lerp(W0_f32, min(1.0, dec_mlp * eff_gate))
    proj = (u * w_anc).sum() / pn0.square()
    u_tan = u - proj * w_anc
    step_scale = lr_mlp * (pn0 / math.sqrt(float(W0_f32.numel())))
    w_prop = w_anc - step_scale * u_tan
    delta = w_prop - W0_f32
    d_norm = torch.linalg.matrix_norm(delta).clamp(min=1e-12)
    delta.mul_(torch.clamp((max_rel_mlp * pn0) / d_norm, max=1.0))
    w_ret = W0_f32 + delta
    return w_ret * (pn0 / torch.linalg.matrix_norm(w_ret).clamp(min=1e-10))


def swiglu_dyn_logits_from_pre_mlp(
    model: nn.Module,
    x_pre: torch.Tensor,
    m_in: torch.Tensor,
    h_static: torch.Tensor,
    Wh0: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: Optional[torch.Tensor],
    dyn_cfg: dict,
    bij_lut: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync pure-IEEE-FP32 (`allow_tf32=False`) causal chunked test-time adaptation of `(last_layer.mlp, lm_head)`.

    - Eliminates all BF16/TF32 rounding jumps inside dynamic adaptation (`#5b6ef1a`) so Hopper FA3 `3.8e-6` prefix noise
      remains strictly smooth across `causal_check`.
    - When `lr_mlp <= 0.0`, bypasses SwiGLU autograd completely and runs pure-FP32 2TS/3TS on cached `h_static`.
    - When `lr_mlp > 0.0`, differentiates through FP32 `(w_gate, w_up, w_down)` and retracts `(w_gate, w_up, w_down)`
      onto `MuonH`'s Frobenius spheres while adapting `lm_head` on `AdamH`'s row spheres.
    """
    import model as M

    T, D = x_pre.shape
    V = Wh0.shape[0]
    dev = x_pre.device
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    if T == 0:
        return out

    enabled = bool(dyn_cfg.get("enabled", False))
    chunk = max(64, int(dyn_cfg.get("chunk", 256)))
    eta_u = float(dyn_cfg.get("eta_ultra", 0.0))
    eta_f = float(dyn_cfg.get("eta_fast", 0.0))
    eta_s = float(dyn_cfg.get("eta_slow", 0.0))
    lr_mlp = float(dyn_cfg.get("lr_mlp", 0.0))
    active_head = (eta_u + eta_f + eta_s) > 0.0
    active_mlp = lr_mlp > 0.0

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        Wh0_f32 = Wh0.float()
        if (not enabled) or ((not active_head) and (not active_mlp)) or T <= chunk:
            Wh0_t = Wh0_f32.t().contiguous()
            for i in range(0, T, 4096):
                out[i : i + 4096] = torch.mm(h_static[i : i + 4096].float(), Wh0_t)
            return out

        if not active_mlp:
            return M.dyn_logits_from_h_static(
                Wh0_f32, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
            )

        blk = model.layers[-1]
        if blk.mlp_dim <= 0:
            return M.dyn_logits_from_h_static(
                Wh0_f32, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, dyn_cfg, bij_lut=bij_lut
            )

        sched = M._precompute_chunk_sched(w_np, reset_np, T, chunk)
        neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

        gamma_conj = float(dyn_cfg.get("gamma_conj", 0.0))
        gamma_neg = float(dyn_cfg.get("gamma_neg", 1.0))
        r0_pow = float(dyn_cfg.get("r0_pow", 1.0))
        dec_u = float(dyn_cfg.get("dec_ultra", 0.42))
        dec_f = float(dyn_cfg.get("dec_fast", 0.12))
        dec_s = float(dyn_cfg.get("dec_slow", 0.010))
        max_rel_tan = float(dyn_cfg.get("max_rel_tan", 0.28))
        step_clip_rel = float(dyn_cfg.get("step_clip_rel", 0.35))
        dec_mlp = float(dyn_cfg.get("dec_mlp", 0.08))
        max_rel_mlp = float(dyn_cfg.get("max_rel_mlp", 0.08))

        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)
        use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

        r0_head = torch.linalg.vector_norm(Wh0_f32, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0_f32 / r0_head
        W_cur = Wh0_f32.clone()

        delta_u = torch.zeros_like(Wh0_f32) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0_f32) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0_f32) if eta_s > 0.0 else None
        acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

        eps = float(blk.eps)
        f_eps = float(model.c["eps"])
        post_mlp_ln_f32 = blk.post_mlp_layernorm.detach().float()
        norm_w_f32 = model.norm.detach().float()

        wg0_f32 = blk.w_gate.weight.detach().float()
        wu0_f32 = blk.w_up.weight.detach().float()
        wd0_f32 = blk.w_down.weight.detach().float()
        pn_wg = torch.linalg.matrix_norm(wg0_f32).clamp(min=1e-8)
        pn_wu = torch.linalg.matrix_norm(wu0_f32).clamp(min=1e-8)
        pn_wd = torch.linalg.matrix_norm(wd0_f32).clamp(min=1e-8)

        wg_cur = wg0_f32.clone()
        wu_cur = wu0_f32.clone()
        wd_cur = wd0_f32.clone()

        def _mlp_fwd_fp32(x_cf, m_cf, wg_in, wu_in, wd_in):
            act = F.silu(F.linear(m_cf, wg_in)) * F.linear(m_cf, wu_in)
            o_mlp = F.linear(act, wd_in)
            o_norm = (o_mlp * torch.rsqrt(o_mlp.square().mean(dim=-1, keepdim=True) + eps)) * post_mlp_ln_f32
            x_out = x_cf + o_norm
            return (x_out * torch.rsqrt(x_out.square().mean(dim=-1, keepdim=True) + f_eps)) * norm_w_f32

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            x_cf = x_pre[a:b].float()
            m_cf = m_in[a:b].float()

            need_bwd = (b < T) and do_upd
            if need_bwd and not has_rst:
                with torch.enable_grad():
                    wg_p = wg_cur.detach().requires_grad_(True)
                    wu_p = wu_cur.detach().requires_grad_(True)
                    wd_p = wd_cur.detach().requires_grad_(True)
                    h_c = _mlp_fwd_fp32(x_cf, m_cf, wg_p, wu_p, wd_p)
                logits_c = torch.mm(h_c.detach(), W_cur.t())
                out[a:b] = logits_c
            else:
                with torch.no_grad():
                    h_c_det = _mlp_fwd_fp32(x_cf, m_cf, wg_cur, wu_cur, wd_cur)
                    logits_c = torch.mm(h_c_det, W_cur.t())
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
                    W_cur.copy_(Wh0_f32)
                    wg_cur.copy_(wg0_f32)
                    wu_cur.copy_(wu0_f32)
                    wd_cur.copy_(wd0_f32)
                    if not do_upd:
                        continue
                    with torch.enable_grad():
                        wg_p = wg_cur.detach().requires_grad_(True)
                        wu_p = wu_cur.detach().requires_grad_(True)
                        wd_p = wd_cur.detach().requires_grad_(True)
                        h_c = _mlp_fwd_fp32(x_cf, m_cf, wg_p, wu_p, wd_p)
                    logits_c = torch.mm(h_c.detach(), W_cur.t())
                elif not do_upd:
                    continue

            tgt_c = ids_1d[a + 1 : b + 1]
            wc = w_tgt[a + 1 : b + 1]
            if rst_pos > 0:
                wc = wc.clone()
                wc[:rst_pos] = 0.0

            with torch.no_grad():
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
                dh_c = torch.mm(dl, W_cur)

            torch.autograd.backward(h_c, dh_c)

            with torch.no_grad():
                h_det = h_c.detach()
                if active_head:
                    g_raw = torch.mm(dl.t(), h_det)
                    h_rms = h_det.square().mean().sqrt().clamp(min=1e-6)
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
                    W_new = Wh0_f32 + delta_tot
                    W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

                wg_cur = _frob_tangent_retract(wg_cur, wg0_f32, pn_wg, wg_p.grad, lr_mlp, dec_mlp, eff_gate, max_rel_mlp)
                wu_cur = _frob_tangent_retract(wu_cur, wu0_f32, pn_wu, wu_p.grad, lr_mlp, dec_mlp, eff_gate, max_rel_mlp)
                wd_cur = _frob_tangent_retract(wd_cur, wd0_f32, pn_wd, wd_p.grad, lr_mlp, dec_mlp, eff_gate, max_rel_mlp)

        return out
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def eval_ensemble_window_from_cached(
    models: Sequence[nn.Module],
    x_pres: Sequence[torch.Tensor],
    m_ins: Sequence[torch.Tensor],
    h_statics: Sequence[torch.Tensor],
    h_cat_static: torch.Tensor,
    Wh0s: Sequence[torch.Tensor],
    head_fishers: Sequence[Optional[torch.Tensor]],
    y_t: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    c_cfg: dict,
    bij_lut: Optional[torch.Tensor],
    inv_temps: Sequence[float],
    mix_weights: Sequence[float],
    pointer: Optional[nn.Module],
    sids: dict,
) -> torch.Tensor:
    """Evaluates all `K` models' (SwiGLU+3TS-Conj) TTT logits -> temperature-calibrated mixture -> SessionPointerV2."""
    w_tgt = torch.from_numpy(w_np).to(device=y_t.device, dtype=torch.float32)
    lgs_k = []
    for k_m, m in enumerate(models):
        lg_k = swiglu_dyn_logits_from_pre_mlp(
            m,
            x_pres[k_m],
            m_ins[k_m],
            h_statics[k_m],
            Wh0s[k_m],
            y_t,
            w_tgt,
            w_np,
            reset_np,
            head_fishers[k_m],
            c_cfg,
            bij_lut=bij_lut,
        )
        lgs_k.append(lg_k)

    out = combine_ensemble_logits_chunked(lgs_k, inv_temps, mix_weights, chunk_rows=4096)
    del lgs_k

    if pointer is not None:
        with torch.no_grad():
            state = pointer.prepare(y_t, h_cat_static, sids)
            all_ix = call_positions(
                y_t, sids["call_en"], sids["call_ex"], sids["eot"], sids["eos"]
            )
            for ix in all_ix.split(128):
                n = ix.numel()
                if n:
                    lm = out.index_select(0, ix)
                    m_lp = pointer(y_t, h_cat_static, ix, lm, state)
                    out.index_copy_(0, ix, m_lp)
    return out


@torch.no_grad()
def verify_ensemble_causality(
    models: Sequence[nn.Module],
    ctok,
    device: torch.device,
    seq_len: int,
    dyn_cfg: dict,
    head_fishers: Sequence[Optional[torch.Tensor]],
    inv_temps: Sequence[float],
    mix_weights: Sequence[float],
    pointer: Optional[nn.Module],
    sample_ids: Sequence[int],
) -> float:
    """Verifies strict causality (`max_diff <= 1e-4`) on both suffix perturbation and prefix truncation (`#a301b9d`, `#5b6ef1a`)."""
    import model as M

    T_chk = min(len(sample_ids), max(512, min(seq_len, 4096)))
    if T_chk < 16:
        return 0.0
    x = torch.as_tensor(sample_ids[:T_chk], dtype=torch.long, device=device)
    runner = M._EnsembleM(
        models=list(models),
        tok=ctok,
        device=device,
        context=seq_len,
        dyn_cfg=dyn_cfg,
        head_fishers=list(head_fishers),
        inv_temps=list(inv_temps),
        mix_weights=list(mix_weights),
        pointer=pointer,
    )
    base = runner.logits(x[None])[0]
    worst = 0.0
    for frac in (0.20, 0.55, 0.85):
        p = max(2, min(T_chk - 2, int(T_chk * frac)))
        x2 = x.clone()
        x2[p + 1 :] = x[torch.remainder(torch.arange(T_chk - p - 1, device=device) * 7 + 3, T_chk)]
        if bool((x2[p + 1 :] == x[p + 1 :]).all()):
            x2[p + 1] = (x[p + 1] + 1) % ctok.vocab_size
        out = runner.logits(x2[None])[0]
        d_pert = float((out[: p + 1].float() - base[: p + 1].float()).abs().max().item())
        out_trunc = runner.logits(x[: p + 1][None])[0]
        d_trunc = float((out_trunc.float() - base[: p + 1].float()).abs().max().item())
        worst = max(worst, d_pert, d_trunc)
    return worst


def calibrate_ensemble_ttt_and_rendercopy(
    models: Sequence[nn.Module],
    ctok,
    head_fishers: Sequence[Optional[torch.Tensor]],
    holdout_texts: Sequence[str],
    seq_len: int,
    dyn_chunk: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    inv_temps: Sequence[float],
    mix_weights: Sequence[float],
    pointer: Optional[nn.Module] = None,
    smoke_mode: bool = False,
) -> Tuple[dict, dict]:
    """Window-balanced out-of-fold calibration of Joint SwiGLU + 2TS/3TS TTT and RenderCopy `Bonus` net."""
    import model as M

    t0 = time.perf_counter()
    K = len(models)
    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": int(dyn_chunk),
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "lr_mlp": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
    }
    dyn_candidates = [
        static_cfg,
        {
            "name": "head_2ts_512_mid",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.0,
            "eta_fast": 0.32,
            "eta_slow": 0.14,
            "dec_ultra": 0.58,
            "dec_fast": 0.18,
            "dec_slow": 0.018,
            "max_rel_tan": 0.28,
            "lr_mlp": 0.0,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "head_2ts_256_mid",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_ultra": 0.0,
            "eta_fast": 0.28,
            "eta_slow": 0.12,
            "dec_ultra": 0.42,
            "dec_fast": 0.10,
            "dec_slow": 0.010,
            "max_rel_tan": 0.28,
            "lr_mlp": 0.0,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "mlp_only_256_010",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_ultra": 0.0,
            "eta_fast": 0.0,
            "eta_slow": 0.0,
            "lr_mlp": 0.010,
            "dec_mlp": 0.08,
            "max_rel_mlp": 0.06,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "joint_swiglu_2ts_512_conserv",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.0,
            "eta_fast": 0.28,
            "eta_slow": 0.12,
            "dec_ultra": 0.58,
            "dec_fast": 0.18,
            "dec_slow": 0.018,
            "max_rel_tan": 0.28,
            "lr_mlp": 0.008,
            "dec_mlp": 0.10,
            "max_rel_mlp": 0.06,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "joint_swiglu_2ts_256_conserv",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 256,
            "eta_ultra": 0.0,
            "eta_fast": 0.25,
            "eta_slow": 0.11,
            "dec_ultra": 0.42,
            "dec_fast": 0.10,
            "dec_slow": 0.010,
            "max_rel_tan": 0.28,
            "lr_mlp": 0.008,
            "dec_mlp": 0.08,
            "max_rel_mlp": 0.06,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "joint_swiglu_2ts_512_bal",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.0,
            "eta_fast": 0.32,
            "eta_slow": 0.14,
            "dec_ultra": 0.58,
            "dec_fast": 0.18,
            "dec_slow": 0.018,
            "max_rel_tan": 0.28,
            "lr_mlp": 0.014,
            "dec_mlp": 0.09,
            "max_rel_mlp": 0.08,
            "gamma_conj": 0.0,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
        {
            "name": "head_3ts_512_conserv_conj",
            "enabled": True,
            "head_mode": "sph_multits",
            "chunk": 512,
            "eta_ultra": 0.16,
            "eta_fast": 0.28,
            "eta_slow": 0.12,
            "dec_ultra": 0.58,
            "dec_fast": 0.18,
            "dec_slow": 0.018,
            "max_rel_tan": 0.28,
            "lr_mlp": 0.0,
            "gamma_conj": 0.08,
            "gamma_neg": 1.0,
            "r0_pow": 1.0,
        },
    ]
    if smoke_mode:
        dyn_candidates = [dyn_candidates[0], dyn_candidates[1], dyn_candidates[4]]
    if any(hf is None for hf in head_fishers):
        dyn_candidates = [static_cfg]

    n_cand = len(dyn_candidates)
    eos_id = int(models[0].c["eos_id"])
    eot_id = int(models[0].c.get("eot_id", -1))
    sids = extract_special_ids(ctok, eos_id, eot_id)
    bos_align = bool(models[0].c.get("use_bos_align", True))
    bos_id = int(ctok.bos_id)

    role_tbl = M.build_vocab_role_tables(ctok, int(models[0].c["vocab"]), bos_id, eos_id)
    bij_tr = M.build_transducer_conjugate_tables(ctok, int(models[0].c["vocab"]))[1]
    bij_lut = torch.from_numpy(bij_tr).to(device=device, dtype=torch.long) if bool((bij_tr >= 0).any()) else None
    ropes = [
        M.rope_tables(seq_len, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
        for m in models
    ]
    Wh0s = [m.lm_head.weight.detach().float() for m in models]

    # Deterministically build & length-sort all scored 32K windows across all `holdout_texts` BEFORE sharding by rank
    # (`KNOWN_FAILURES.md` #2: guarantees identical window counts & sequence lengths across all 8 ranks!).
    byte_totals_all = np.zeros((2,), dtype=np.float64)
    all_windows = []
    sample_ids_any = None

    for d_idx, raw_txt in enumerate(holdout_texts):
        if not raw_txt:
            continue
        if smoke_mode:
            tc_end = raw_txt.find("</tool_call>")
            cut_hi = min(len(raw_txt), max(seq_len * 16, (tc_end + 64) if tc_end >= 0 else 0))
            txt = raw_txt[:cut_hi]
        else:
            txt = raw_txt
        spans = tool_args_spans(txt, tool_call_spans(txt, assistant_spans(txt)))
        sb = span_bytes(txt, spans)
        if sb <= 0:
            continue
        ids = ctok.encode(txt)
        if len(ids) < 8:
            continue
        offs_tok = np.asarray(ctok.token_offsets(txt))
        if sample_ids_any is None or len(ids) > len(sample_ids_any):
            sample_ids_any = ids[:seq_len]
        mask = model_output_mask(txt, offs_tok, spans)
        part = int(d_idx % 4 == 0) if len(holdout_texts) >= 4 else int(d_idx % 2 == 0)
        byte_totals_all[part] += float(sb)

        L_win = (seq_len - 1) if bos_align else seq_len
        S_win = max(1, L_win // 2)
        lo, prev = 0, 0
        first_id = int(ids[0])
        n_ids = len(ids)
        while True:
            hi = min(n_ids, lo + L_win)
            prepend = bos_align and not (lo == 0 and first_id == bos_id)
            off = 1 if prepend else 0
            y = ([bos_id] + ids[lo:hi]) if prepend else ids[lo:hi]
            s_eff = max(prev, lo + 1 - off)
            if s_eff < hi:
                scored_t = np.nonzero(mask[s_eff:hi])[0] + s_eff
                if len(scored_t) > 0:
                    # Position in `y` that predicts `ids[t]` (which equals `y[pos + 1]`):
                    idx = (scored_t - lo + off - 1).astype(np.int64)
                    all_windows.append((len(y), d_idx, lo, part, y, idx))
            if hi >= n_ids:
                break
            prev = hi
            lo += S_win

    all_windows.sort(key=lambda r: (-r[0], r[1], r[2]))
    my_windows = all_windows[rank::world]

    ce_totals = torch.zeros((n_cand, 2), dtype=torch.float64, device=device)
    win_cache_cpu = []

    for _, _, _, part, y, idx in my_windows:
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        z_all = torch.as_tensor(idx, dtype=torch.long, device=device)
        w_np, reset_np = M.compute_causal_role_and_reset(y, role_tbl)

        with torch.no_grad():
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(y_t[None], eos_id=eos_id)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (y_t == sids["eot"]) if sids["eot"] >= 0 else (~dk_r)

            x_pres = []
            m_ins = []
            h_statics = []
            for k_m, m in enumerate(models):
                cos_r = ropes[k_m][0].index_select(0, pos_r)
                sin_r = ropes[k_m][1].index_select(0, pos_r)
                xp_raw, mi_raw = m.hidden(
                    y_t, cos_r, sin_r, dk_r, cu_r, max(1, len(y)),
                    log_pos=lp_r, sink_local=sl_r, return_last_pre_mlp=True,
                )
                xp = xp_raw.detach()
                mi = mi_raw.detach()
                hs = static_last_mlp_and_norm(m, xp, mi)
                x_pres.append(xp)
                m_ins.append(mi)
                h_statics.append(hs)
            h_cat_s = concat_ensemble_hidden(h_statics)

        for c_i, c_cfg in enumerate(dyn_candidates):
            lg = eval_ensemble_window_from_cached(
                models, x_pres, m_ins, h_statics, h_cat_s, Wh0s, head_fishers,
                y_t, w_np, reset_np, c_cfg, bij_lut, inv_temps, mix_weights, pointer, sids,
            )
            with torch.no_grad():
                nll_sum = 0.0
                for i in range(0, len(z_all), 256):
                    zi = z_all[i : i + 256]
                    nll_sum += F.cross_entropy(lg.index_select(0, zi), y_t[zi + 1], reduction="sum").item()
                ce_totals[c_i, part] += nll_sum
            del lg

        win_cache_cpu.append((
            part,
            y,
            idx,
            [xp.cpu() for xp in x_pres],
            [mi.cpu() for mi in m_ins],
            [hs.cpu() for hs in h_statics],
            h_cat_s.cpu(),
            w_np,
            reset_np,
        ))
        del x_pres, m_ins, h_statics, h_cat_s

    if use_ddp:
        dist.all_reduce(ce_totals, op=dist.ReduceOp.SUM)

    ln2 = math.log(2.0)
    fit_bytes = max(1.0, float(byte_totals_all[0]))
    val_bytes = max(1.0, float(byte_totals_all[1]))
    fit_bpb = (ce_totals[:, 0] / fit_bytes / ln2).cpu().tolist()
    val_bpb = (ce_totals[:, 1] / val_bytes / ln2).cpu().tolist()

    best_c_idx = 0
    best_score = 0.0
    for c_i in range(1, n_cand):
        fg = fit_bpb[0] - fit_bpb[c_i]
        vg = val_bpb[0] - val_bpb[c_i]
        min_fg = -1.0 if smoke_mode else 0.00010
        min_vg = -1.0 if smoke_mode else 0.00004
        # Select candidate maximizing blended 70% fit + 30% val BPB gain subject to positive gain on both splits
        blend = 0.70 * fg + 0.30 * vg
        if fg >= min_fg and vg >= min_vg and blend > best_score:
            best_c_idx = c_i
            best_score = blend

    chosen_cfg = dict(dyn_candidates[best_c_idx])
    if best_c_idx > 0:
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_mlp"):
            if k_lr in chosen_cfg and float(chosen_cfg[k_lr]) > 0.0:
                chosen_cfg[k_lr] = round(float(chosen_cfg[k_lr]) * 0.94, 6)
        if rank == 0 and sample_ids_any is not None:
            cdiff = verify_ensemble_causality(
                models, ctok, device, seq_len, chosen_cfg, head_fishers, inv_temps, mix_weights, pointer, sample_ids_any
            )
        else:
            cdiff = 0.0
        cdiff_t = torch.tensor([cdiff], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(cdiff_t, src=0)
        if not (math.isfinite(float(cdiff_t.item())) and float(cdiff_t.item()) <= 1e-4):
            chosen_cfg = dict(static_cfg)
            best_c_idx = 0

    # Stage 2: Extract RenderCopy features on top of winning `(SwiGLU-TTT + Ensemble + PointerV2)` logits (`0` trunk passes!)
    samples = [[], []]
    raw_nll = torch.zeros((2,), dtype=torch.float64, device=device)

    for (part, y, idx, xps_cpu, mis_cpu, hss_cpu, hcat_cpu, w_np, reset_np) in win_cache_cpu:
        y_t = torch.as_tensor(y, dtype=torch.long, device=device)
        xps = [t.to(device) for t in xps_cpu]
        mis = [t.to(device) for t in mis_cpu]
        hss = [t.to(device) for t in hss_cpu]
        hcat = hcat_cpu.to(device)

        logits = eval_ensemble_window_from_cached(
            models, xps, mis, hss, hcat, Wh0s, head_fishers,
            y_t, w_np, reset_np, chosen_cfg, bij_lut, inv_temps, mix_weights, pointer, sids,
        )
        with torch.no_grad():
            for i in range(0, len(idx), 256):
                z = torch.as_tensor(idx[i : i + 256], dtype=torch.long, device=device)
                lg = logits.index_select(0, z)
                raw_nll[part] += F.cross_entropy(lg, y_t[z + 1], reduction="sum").item()
            p, c, f = R.candidates(y, ctok)
            sel = np.isin(p, idx)
            p, c, f = p[sel], c[sel], f[sel]
            for i in range(0, len(p), 512):
                z = torch.as_tensor(p[i : i + 512], dtype=torch.long, device=device)
                ck = torch.as_tensor(c[i : i + 512], dtype=torch.long, device=device)
                fk = torch.as_tensor(f[i : i + 512], dtype=torch.float32, device=device)
                lg = logits.index_select(0, z)
                g, lse, _ = R.enrich(lg, ck, fk)
                tgt = y_t[z + 1, None]
                ll = lg.gather(1, tgt) - lse
                hit = (ck == tgt) & (fk[:, :, 0] != 0)
                samples[part].append((g.cpu(), ll.cpu(), hit.cpu()))
        del logits, xps, mis, hss, hcat
    del win_cache_cpu

    if use_ddp:
        dist.all_reduce(raw_nll, op=dist.ReduceOp.SUM)

    def _flatten(rows):
        if not rows:
            return None
        return tuple(torch.cat(v) for v in zip(*rows))

    local = (_flatten(samples[0]), _flatten(samples[1]))
    allparts = [None] * world
    if use_ddp:
        dist.all_gather_object(allparts, local)
    else:
        allparts = [local]

    cfg = dict(chosen_cfg)
    info = {
        "ensemble_K": K,
        "cal_windows_total": len(all_windows),
        "dyn_selected": str(chosen_cfg.get("name", "static")),
        "dyn_fit_bpb": {str(c.get("name", i)): round(fit_bpb[i], 6) for i, c in enumerate(dyn_candidates)},
        "dyn_val_bpb": {str(c.get("name", i)): round(val_bpb[i], 6) for i, c in enumerate(dyn_candidates)},
    }
    if rank == 0:
        train_s = _flatten([s[0] for s in allparts if s[0] is not None])
        val_s = _flatten([s[1] for s in allparts if s[1] is not None])
        if train_s is not None and val_s is not None and len(train_s[0]) > 0 and len(val_s[0]) > 0:
            data = tuple(v.to(device) for v in train_s)
            valid = tuple(v.to(device) for v in val_s)
            net = R.Bonus().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.007)

            def cost(features, ll, hit):
                b = net(features)
                return torch.log1p(torch.exp(b).sum(1)) - torch.log1p((torch.exp((b - ll).clamp(max=50)) * hit).sum(1))

            n_steps = 40 if smoke_mode else 450
            bsz = min(512, len(data[0]))
            with torch.enable_grad():
                for _ in range(n_steps):
                    ind = torch.randint(len(data[0]), (bsz,), device=device)
                    loss = cost(*(v[ind] for v in data)).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                gain = -sum(
                    cost(*(v[i : i + 1024] for v in valid)).sum().item()
                    for i in range(0, len(valid[0]), 1024)
                )
            rc_info = {
                "val_ttt_ptr_bpb": round(float(raw_nll[1].item()) / val_bytes / ln2, 6),
                "val_rc_gain_bpb": round(float(gain) / val_bytes / ln2, 6),
                "val_final_oof_bpb": round((float(raw_nll[1].item()) - max(0.0, float(gain))) / val_bytes / ln2, 6),
                "fit_positions": int(len(data[0])),
                "val_positions": int(len(valid[0])),
                "cal_s": round(time.perf_counter() - t0, 2),
            }
            info.update(rc_info)
            if gain > 0 or smoke_mode:
                cand_cfg = dict(cfg)
                cand_cfg["bonus"] = {k: v.detach().cpu().tolist() for k, v in net.state_dict().items()}
                cdiff_full = (
                    verify_ensemble_causality(
                        models, ctok, device, seq_len, cand_cfg, head_fishers, inv_temps, mix_weights, pointer, sample_ids_any
                    )
                    if sample_ids_any is not None
                    else 0.0
                )
                info["causal_max_diff"] = round(float(cdiff_full), 8)
                if math.isfinite(cdiff_full) and cdiff_full <= 1e-4 and (gain > 0 or smoke_mode):
                    cfg = cand_cfg
        else:
            info["cal_s"] = round(time.perf_counter() - t0, 2)
        print("[swiglu_ttt calibrate]", info, flush=True)

    if use_ddp:
        cfg_box = [cfg if rank == 0 else None]
        dist.broadcast_object_list(cfg_box, src=0)
        cfg = cfg_box[0]
    return cfg, info
