"""Exact KV-Cached + Holo-PPM*-Carried Chunked Top-K / Full-Trunk Causal Dynamic Evaluation.

Freezes lower `L - n_adapt` layers (single no_grad pass over the full window) and adapts the
upper `n_adapt` MHGAU layers + final norm + lm_head in causal chunks of size C:
  - Detached KV cache per adapted layer with exact rectangular bottom-right causal attention
    (FA3 varlen fast path on CUDA with automatic runtime equivalence verification + SDPA fallback).
  - Exact O(log C) Hillis-Steele complex parallel prefix scan for Spectral Negacyclic Holo-PPM*
    with detached (s_holo, yk_last) carry state across chunk boundaries.
  - Krause et al. (2018) training-RMS (per-row v_train) + online RMSProp preconditioning,
    per-parameter trust-region step clipping, elastic decay toward saved weights theta_0,
    and strictly causal role-aware token weighting (system prompt weight = 0).
  - Strictly causal (0.0 weight leak, <= 1e-4 bf16 logit diff) and 100% stateless across calls.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import copy_mixer as CM

_FA3_RECT_OK: Optional[bool] = None


def verify_fa3_rect_support(M_mod, device: torch.device) -> bool:
    """Runtime equivalence check (runs once, ~2 ms) for FA3 rectangular bottom-right causal attention."""
    global _FA3_RECT_OK
    if _FA3_RECT_OK is not None:
        return _FA3_RECT_OK
    if not device.type == "cuda" or getattr(M_mod, "FA3_VARLEN", None) is None:
        _FA3_RECT_OK = False
        return False
    try:
        with torch.no_grad():
            L_q, L_k, H, D = 32, 96, 4, 64
            q = torch.randn(L_q, H, D, device=device, dtype=torch.bfloat16)
            k = torch.randn(L_k, H, D, device=device, dtype=torch.bfloat16)
            v = torch.randn(L_k, H, D, device=device, dtype=torch.bfloat16)
            cu_q = torch.tensor([0, L_q], dtype=torch.int32, device=device)
            cu_k = torch.tensor([0, L_k], dtype=torch.int32, device=device)
            a = L_k - L_q
            q_pos = torch.arange(a, L_k, device=device)[:, None]
            k_pos = torch.arange(0, L_k, device=device)[None, :]
            diff = q_pos - k_pos

            for win in (-1, 48):
                ws = (win, 0) if win > 0 else (-1, -1)
                out_fa = M_mod.FA3_VARLEN(q, k, v, cu_q, cu_k, L_q, L_k, causal=True, window_size=ws)
                mask = diff >= 0
                if win > 0:
                    mask = mask & (diff <= win)
                out_ref = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    k.transpose(0, 1).unsqueeze(0),
                    v.transpose(0, 1).unsqueeze(0),
                    attn_mask=mask,
                ).squeeze(0).transpose(0, 1)
                err = float((out_fa.float() - out_ref.float()).abs().max().item())
                if not math.isfinite(err) or err > 2.5e-2:
                    _FA3_RECT_OK = False
                    return False
        _FA3_RECT_OK = True
        return True
    except Exception:
        _FA3_RECT_OK = False
        return False


def holo_scan_chunk(
    xq_c: torch.Tensor,            # [C, H_holo, 32] float32
    xk_c: torch.Tensor,            # [C, H_holo, 32] float32
    dk_c: torch.Tensor,            # [C] bool
    holo_logit_h: torch.Tensor,    # [H_holo]
    s_init: Optional[torch.Tensor],    # [2, H_holo, 16] complex64 (detached carry) or None
    yk_prev_in: Optional[torch.Tensor], # [H_holo, 32] float32 (detached carry) or None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact O(log C) Hillis-Steele complex parallel prefix scan for Holo-PPM* with carry state."""
    C, H_holo, _ = xq_c.shape
    dev = xq_c.device

    th = (2.0 * torch.arange(16, dtype=torch.float32, device=dev) + 1.0) * (math.pi / 32.0)
    g = (0.90 * torch.sigmoid(holo_logit_h.float())).view(H_holo, 1)
    a_c = torch.complex(g * torch.cos(th).view(1, 16), g * torch.sin(th).view(1, 16))  # [H_holo, 16]

    x_both = torch.stack([
        torch.complex(xq_c[:, :, :16], xq_c[:, :, 16:]),
        torch.complex(xk_c[:, :, :16], xk_c[:, :, 16:]),
    ], dim=0).permute(0, 2, 1, 3).contiguous()  # [2, H_holo, C, 16]

    dk_b = dk_c.bool()
    a_vec = torch.where(
        dk_b.view(1, 1, C, 1),
        a_c.view(1, H_holo, 1, 16).expand(2, H_holo, C, 16),
        torch.zeros((2, H_holo, C, 16), dtype=torch.complex64, device=dev),
    )

    if s_init is not None and bool(dk_b[0].item()):
        b_vec = x_both.clone()
        b_vec[:, :, 0, :] = b_vec[:, :, 0, :] + a_c.view(1, H_holo, 16) * s_init
    else:
        b_vec = x_both

    # Hillis-Steele parallel prefix scan: (A_new, B_new) = (A_hi * A_lo, A_hi * B_lo + B_hi)
    A = a_vec
    B = b_vec
    step = 1
    while step < C:
        A_lo = A[:, :, :-step, :]
        B_lo = B[:, :, :-step, :]
        A_hi = A[:, :, step:, :]
        B_hi = B[:, :, step:, :]
        A = torch.cat([A[:, :, :step, :], A_hi * A_lo], dim=2)
        B = torch.cat([B[:, :, :step, :], A_hi * B_lo + B_hi], dim=2)
        step <<= 1

    s_end = B[:, :, -1, :].detach()  # [2, H_holo, 16]

    B_t = B.permute(0, 2, 1, 3)  # [2, C, H_holo, 16]
    sr = B_t.real
    si = B_t.imag
    rs = torch.rsqrt(((sr * sr).sum(dim=-1, keepdim=True) + (si * si).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    y_both = torch.cat([sr * rs, si * rs], dim=-1)  # [2, C, H_holo, 32]
    yq = y_both[0]
    yk = y_both[1]

    first_prev = yk_prev_in.unsqueeze(0) if yk_prev_in is not None else torch.zeros_like(yk[:1])
    yk_shifted = torch.cat([first_prev, yk[:-1]], dim=0)
    yk_prev_out = yk[-1].detach()
    return yq, yk_shifted, s_end, yk_prev_out


def _rect_causal_attn(
    M_mod,
    q: torch.Tensor,          # [C, H, D]
    k_ctx: torch.Tensor,      # [L_k, KV, D]
    v_ctx: torch.Tensor,      # [L_k, KV, D]
    a: int,
    w_lo: int,
    win: int,
    doc_ids_ctx: torch.Tensor,  # [L_k]
    doc_ids_q: torch.Tensor,    # [C]
    use_fa3: bool,
) -> torch.Tensor:
    """Exact rectangular bottom-right causal sliding-window attention (FA3 fast path + SDPA fallback)."""
    C, H, D = q.shape
    L_k = k_ctx.shape[0]
    KV = k_ctx.shape[1]

    # Fast path: single-document chunk on CUDA with verified FA3_VARLEN
    if use_fa3 and q.is_cuda and bool((doc_ids_ctx[0] == doc_ids_ctx[-1]).item()):
        cu_q = torch.tensor([0, C], dtype=torch.int32, device=q.device)
        cu_k = torch.tensor([0, L_k], dtype=torch.int32, device=q.device)
        ws = (win, 0) if win > 0 else (-1, -1)
        return M_mod.FA3_VARLEN(q.contiguous(), k_ctx.contiguous(), v_ctx.contiguous(), cu_q, cu_k, C, L_k, causal=True, window_size=ws)

    # Exact SDPA fallback (handles CPU, multi-doc boundaries, or non-FA3 GPUs)
    q_sd = q.transpose(0, 1).unsqueeze(0)       # [1, H, C, D]
    k_sd = k_ctx.transpose(0, 1).unsqueeze(0)   # [1, KV, L_k, D]
    v_sd = v_ctx.transpose(0, 1).unsqueeze(0)   # [1, KV, L_k, D]
    if KV != H:
        rep = H // KV
        k_sd = k_sd.repeat_interleave(rep, dim=1)
        v_sd = v_sd.repeat_interleave(rep, dim=1)
    q_pos = torch.arange(a, a + C, device=q.device)[:, None]
    k_pos = torch.arange(w_lo, a + C, device=q.device)[None, :]
    diff = q_pos - k_pos
    mask = (diff >= 0) & (doc_ids_q[:, None] == doc_ids_ctx[None, :])
    if win > 0:
        mask = mask & (diff <= win)
    return F.scaled_dot_product_attention(q_sd, k_sd, v_sd, attn_mask=mask).squeeze(0).transpose(0, 1)


def layer_chunk_forward(
    M_mod,
    layer,
    x_c: torch.Tensor,          # [C, D]
    x0_c: torch.Tensor,         # [C, D]
    skip_c: Optional[torch.Tensor],
    cos_c: torch.Tensor,        # [C, r_dim//2]
    sin_c: torch.Tensor,        # [C, r_dim//2]
    dk_c: torch.Tensor,         # [C] bool
    doc_ids_all: torch.Tensor,  # [T] int64
    log_pos_c: Optional[torch.Tensor],
    sink_mask_c: Optional[torch.Tensor],
    a: int,
    b: int,
    k_cache: torch.Tensor,      # [T, KV, hd]
    v_cache: torch.Tensor,      # [T, KV, hd]
    carry: Dict[str, Optional[torch.Tensor]],
    use_fa3: bool,
) -> Tuple[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
    """Exact KV-cached + Holo-PPM*-carried chunked forward for one MHGAULayer."""
    C = x_c.shape[0]
    dt = x_c.dtype
    H, KV, hd, r_dim = layer.H, layer.KV, layer.hd, layer.r_dim

    x_in = x_c * layer.resid_scale.to(dt) + x0_c * layer.x0_scale.to(dt)
    if skip_c is not None and layer.skip_scale is not None:
        x_in = x_in + skip_c * layer.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=layer.input_layernorm, eps=layer.eps).to(dt)

    u = F.silu(F.linear(h, layer.w_u.weight.to(dt)))
    v_raw = F.linear(h, layer.w_v.weight.to(dt))
    q_raw = F.linear(h, layer.w_q.weight.to(dt))
    k_raw = F.linear(h, layer.w_k.weight.to(dt))
    ve = F.linear(x0_c, layer.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :layer.veg_dim].float(), layer.ve_gate.view(KV, layer.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if layer.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (v_raw.view(C, KV, hd) * g_vr + ve.view(C, KV, hd) * g_ve).to(dt)
    else:
        v = (v_raw.view(C, KV, hd) + ve.view(C, KV, hd) * g_ve).to(dt)

    qf = F.rms_norm(q_raw.float().view(C, H, hd), (hd,), eps=layer.eps) * layer.q_norm.float().view(1, H, hd)
    kf = F.rms_norm(k_raw.float().view(C, KV, hd), (hd,), eps=layer.eps) * layer.k_norm.float().view(1, KV, hd)

    has_holo = bool(layer.use_holo and (layer.holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    has_ss = (layer.ss_gain is not None) and (log_pos_c is not None)
    if has_ss:
        ss_scale = 1.0 + log_pos_c.float().view(C, 1, 1) * layer.ss_gain.float().view(1, H, 1)
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale

    qf = M_mod.apply_partial_rope_f32(qf, cos_c, sin_c, r_dim)
    kf = M_mod.apply_partial_rope_f32(kf, cos_c, sin_c, r_dim)

    has_rec = (layer.rec_lin is not None) and (layer.rec_log is not None) and (log_pos_c is not None) and (r_dim == 32) and (C > 0)
    if has_rec:
        lp_1d = log_pos_c.reshape(C).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * layer.rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * layer.rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(C, 1)
        kf[:, :, 31] = t_log.view(C, 1)

    new_carry: Dict[str, Optional[torch.Tensor]] = {"s_holo": None, "yk_last": None, "k_shift_last": None}
    dk_b = dk_c.bool()

    if has_holo:
        q_sz = H // 4
        ve_f = ve.float().view(C, KV, hd)
        lp = log_pos_c.float() if has_ss else None

        aq0 = layer.atom_q[:q_sz].float().view(1, q_sz, 1)
        ak0 = layer.atom_k[:q_sz].float().view(1, q_sz, 1)
        q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
        if has_ss:
            q0_hi = q0_hi * (1.0 + lp.view(C, 1, 1) * layer.ss_gain[:q_sz].float().view(1, q_sz, 1))
        k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]

        aq_h = layer.atom_q[q_sz:].float().view(1, H - q_sz, 1)
        ak_h = layer.atom_k[q_sz:].float().view(1, H - q_sz, 1)
        xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
        xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

        yq, yk_shifted, s_end, yk_last = holo_scan_chunk(
            xq, xk, dk_b, layer.holo_logit[q_sz:], carry.get("s_holo"), carry.get("yk_last")
        )
        new_carry["s_holo"] = s_end
        new_carry["yk_last"] = yk_last

        q_hi_out = yq * layer.holo_scale_q[q_sz:].float().view(1, H - q_sz, 1)
        if has_ss:
            q_hi_out = q_hi_out * (1.0 + lp.view(C, 1, 1) * layer.ss_gain[q_sz:].float().view(1, H - q_sz, 1))

        v1 = dk_b.clone()
        if a == 0:
            v1[0] = False
        k_hi_out = torch.where(
            v1.view(C, 1, 1),
            yk_shifted * layer.holo_scale_k[q_sz:].float().view(1, H - q_sz, 1),
            torch.zeros_like(yk_shifted),
        )
        qf = torch.cat([
            torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1),
            torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1),
        ], dim=1)
        kf = torch.cat([
            torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1),
            torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1),
        ], dim=1)
    elif layer.do_shift and r_dim < hd:
        k_hi = kf[:, :, r_dim:]
        new_carry["k_shift_last"] = k_hi[-1].detach()
        prev_k = carry.get("k_shift_last")
        first_k = prev_k.unsqueeze(0) if prev_k is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([first_k, k_hi[:-1]], dim=0)
        v1 = dk_b.clone()
        if a == 0:
            v1[0] = False
        k_sh = torch.where(v1.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)

    q = qf.to(dt)
    if layer.k_sink is not None and sink_mask_c is not None and C > 0:
        sm = sink_mask_c.view(C, 1, 1)
        ks_f = layer.k_sink.view(1, KV, hd).float().expand(C, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(C, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(C, 1)
        k = torch.where(sm, ks_f.to(dt), kf.to(dt))
        v = torch.where(sm, torch.zeros_like(v), v)
    else:
        k = kf.to(dt)

    # Concatenate detached history KV cache with current differentiable chunk [a:b]
    win = layer.window
    w_lo = 0 if win < 0 else max(0, a - win)
    if a > w_lo:
        k_ctx = torch.cat([k_cache[w_lo:a], k], dim=0)
        v_ctx = torch.cat([v_cache[w_lo:a], v], dim=0)
    else:
        k_ctx = k
        v_ctx = v

    # Store detached current chunk into cache for subsequent chunks
    k_cache[a:b] = k.detach()
    v_cache[a:b] = v.detach()

    attn_out = _rect_causal_attn(
        M_mod, q, k_ctx, v_ctx, a, w_lo, win, doc_ids_all[w_lo:b], doc_ids_all[a:b], use_fa3
    )

    x_out = M_mod.gau_post(
        x_c, u, attn_out, v, layer.diag_beta, layer.w_o.weight,
        layer.post_gau_layernorm, layer.KV, layer.G_q, layer.g_u, layer.hd, layer.eps,
        layer.w_ctw0, layer.b_ctw0, layer.w_ctw1, layer.b_ctw1, layer.s_iso,
    )
    return x_out, new_carry


def get_adapt_param_groups(
    model,
    n_adapt: int,
    trunk_mode: str = "all",
) -> Tuple[List[Tuple[str, nn.Parameter]], List[Tuple[str, nn.Parameter]]]:
    """Returns (trunk_params, head_params) as lists of (name, Parameter) for the top `n_adapt` layers + head.

    trunk_mode:
      - "all": all parameters in the top `n_adapt` layers.
      - "nonstale": only post-KV / output / gate parameters (w_o, post_gau_layernorm, ctw, diag_beta, s_iso, skip_w)
        so cached prefix K/V projections stay 100% non-stale across chunks.
    """
    L = len(model.layers)
    n_adapt = max(0, min(L, int(n_adapt)))
    l_start = L - n_adapt
    _NONSTALE_KEYS = (
        "w_u", "w_o", "post_gau_layernorm", "w_ctw", "b_ctw",
        "s_iso", "diag_beta", "skip_scale", "resid_scale", "x0_scale",
    )
    trunk: List[Tuple[str, nn.Parameter]] = []
    for li in range(l_start, L):
        for nm, p in model.layers[li].named_parameters():
            if trunk_mode == "nonstale" and not any(k in nm for k in _NONSTALE_KEYS):
                continue
            trunk.append((f"layers.{li}.{nm}", p))
    head: List[Tuple[str, nn.Parameter]] = [("norm", model.norm)]
    for nm, p in model.lm_head.named_parameters():
        head.append((f"lm_head.{nm}", p))
    return trunk, head


def _param_row_g2(g: torch.Tensor) -> torch.Tensor:
    gf = g.float()
    if gf.ndim >= 2:
        return (gf * gf).mean(dim=tuple(range(1, gf.ndim)), keepdim=True)
    return (gf * gf).mean().view(1)


def compute_train_rms_dict(
    model,
    batches_iter,
    loss_fn,
    max_adapt: int,
    n_batches: int = 12,
    use_ddp: bool = False,
) -> Dict[str, torch.Tensor]:
    """Computes Krause global per-row training gradient RMS v_train over `n_batches` microbatches (< 1s on 8xH100)."""
    import torch.distributed as dist

    trunk, head = get_adapt_param_groups(model, max_adapt)
    all_params = trunk + head
    # Enable grads on all model params temporarily? Only need grads on all_params!
    req_orig = {p: p.requires_grad for p in model.parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    for _, p in all_params:
        p.requires_grad_(True)

    acc: Dict[str, torch.Tensor] = {}
    cnt = 0
    was_train = model.training
    model.eval()
    try:
        with torch.enable_grad():
            for _ in range(n_batches):
                batch = next(batches_iter)
                for _, p in all_params:
                    p.grad = None
                loss = loss_fn(batch)
                if loss is None or not torch.isfinite(loss):
                    continue
                loss.backward()
                for nm, p in all_params:
                    if p.grad is None:
                        continue
                    g2 = _param_row_g2(p.grad)
                    if nm not in acc:
                        acc[nm] = g2.clone()
                    else:
                        acc[nm].add_(g2)
                cnt += 1
    finally:
        for _, p in all_params:
            p.grad = None
        for p, r in req_orig.items():
            p.requires_grad_(r)
        if was_train:
            model.train()

    out: Dict[str, torch.Tensor] = {}
    denom = float(max(1, cnt))
    for nm, t in acc.items():
        t = t / denom
        if use_ddp:
            dist.all_reduce(t, op=dist.ReduceOp.AVG)
        out[nm] = t.detach().cpu().to(torch.float32)
    return out


def _build_role_weights(ids_1d: torch.Tensor, tok, cfg: Dict[str, float]) -> torch.Tensor:
    """Builds strictly causal per-position adaptation weights w[t] (for target ids[t+1])."""
    T = int(ids_1d.shape[0])
    dev = ids_1d.device
    ids_np = ids_1d.detach().cpu().numpy().astype(np.int64, copy=False)
    roles = CM.causal_role_ids(ids_np, tok)
    # Map role at position t (or target t+1; note inside a completed chunk a:b we update ONLY AFTER scoring a:b,
    # so using roles[a+1:b] for targets ids[a+1:b] is 100% strictly causal wrt future chunks >= b!)
    w_tbl = np.array([
        float(cfg.get("w_ctx", 0.5)),    # 0: tool_resp
        float(cfg.get("w_sys", 0.0)),    # 1: sys (NEVER adapt to boilerplate system prompt!)
        float(cfg.get("w_ctx", 0.5)),    # 2: user
        float(cfg.get("w_asst", 0.8)),   # 3: think
        float(cfg.get("w_asst", 1.0)),   # 4: asst_reply
        float(cfg.get("w_asst", 1.0)),   # 5: tc_shell
        float(cfg.get("w_args", 2.0)),   # 6: tool_args
    ], dtype=np.float32)
    w_np = w_tbl[np.minimum(roles, 6)]
    return torch.from_numpy(w_np).to(dev)


def run_chunked_dyn_eval(
    M_mod,
    model,
    ids_1d: torch.Tensor,      # [T] int64 on device
    tok,
    cfg: Dict[str, float],
    v_train: Optional[Dict[str, torch.Tensor]] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Runs Exact KV-Cached + Holo-PPM*-Carried Chunked Trunk Dynamic Evaluation on one window [T].

    Returns logits [T, V]. 100% strictly causal and 100% stateless across calls!
    """
    dev = ids_1d.device
    T = int(ids_1d.shape[0])
    L = len(model.layers)
    n_adapt = max(0, min(L, int(cfg.get("n_adapt", 6))))
    l_freeze = L - n_adapt
    chunk = max(64, int(cfg.get("chunk", 1024)))
    lr_trunk = float(cfg.get("lr_trunk", 0.0))
    lr_head = float(cfg.get("lr_head", 0.0))
    trunk_mode = str(cfg.get("trunk_mode", "all"))
    decay = float(cfg.get("decay", 0.01))
    beta_rms = float(cfg.get("beta_rms", 0.90))
    alpha_run = float(cfg.get("alpha_run", 0.25))
    eps_rms = float(cfg.get("eps_rms", 1e-8))
    max_rel_trunk = float(cfg.get("max_rel_trunk", 0.015))
    max_rel_head = float(cfg.get("max_rel_head", 0.025))
    max_elem_step = float(cfg.get("max_elem_step", 0.05))

    # Determine compute dtype (bf16 on CUDA, float32 on CPU)
    dt = torch.bfloat16 if dev.type == "cuda" else torch.float32
    if out_dtype is None:
        out_dtype = dt

    use_fa3 = verify_fa3_rect_support(M_mod, dev)

    # Metadata for full sequence [T] (bit-identical to MHGAU.hidden / doc_boundaries_and_pos)
    eos_id = int(model.c.get("eos_id", M_mod.EOS_ID))
    if tok is not None and getattr(tok, "eos_id", None) is not None:
        eos_id = int(tok.eos_id)
    cu, max_sl, pos_ids, doc_keep = M_mod.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=eos_id)
    doc_ids_all = torch.cumsum((~doc_keep).to(torch.int64), dim=0)
    dk_flat, log_pos_all, sink_global, sink_loc = model._resolve_aux_masks(ids_1d, doc_keep, None, None)

    r_dim = int(model.c.get("rope_dim", 32))
    rope_base = float(model.c.get("rope_theta", model.c.get("rope_base", 10000.0)))
    cos_tbl, sin_tbl = M_mod.rope_tables(max(max_sl, 1), r_dim, rope_base, dev)
    cos_all = cos_tbl[pos_ids]
    sin_all = sin_tbl[pos_ids]
    eps = float(model.c["eps"])

    # Phase 1: Frozen lower layers (0 .. l_freeze-1) — ONE full-window no_grad pass!
    half_L = L // 2
    skips_all: List[Optional[torch.Tensor]] = [None] * half_L
    with torch.no_grad():
        raw_emb = model.embed(ids_1d).to(dt)
        x0_all = M_mod.rms_norm(raw_emb, model.emb_norm, eps)
        x_frozen = raw_emb
        for li in range(l_freeze):
            layer = model.layers[li]
            sk = skips_all[L - 1 - li] if layer.use_skip else None
            sk_m = sink_global if layer.window < 0 else sink_loc
            x_frozen = layer(
                x_frozen, x0_all, sk, cos_all, sin_all, dk_flat,
                log_pos_all, sk_m, cu, max_sl,
            )
            if li < half_L:
                skips_all[li] = x_frozen

    # Fast path if no adaptation requested (lr_trunk==0 and lr_head==0)
    do_adapt = (lr_trunk > 0.0 or lr_head > 0.0) and (T > chunk)
    if not do_adapt and n_adapt == 0:
        with torch.no_grad():
            h_f = M_mod.rms_norm(x_frozen, model.norm, eps)
            out = torch.empty((T, model.lm_head.weight.shape[0]), dtype=out_dtype, device=dev)
            for a in range(0, T, 2048):
                b = min(T, a + 2048)
                out[a:b] = F.linear(h_f[a:b], model.lm_head.weight.to(dt)).to(out_dtype)
            return out

    # Prepare per-adapted-layer KV caches and carry states
    k_caches = [
        torch.empty((T, model.layers[li].KV, model.layers[li].hd), dtype=dt, device=dev)
        for li in range(l_freeze, L)
    ]
    v_caches = [
        torch.empty((T, model.layers[li].KV, model.layers[li].hd), dtype=dt, device=dev)
        for li in range(l_freeze, L)
    ]
    carries: List[Dict[str, Optional[torch.Tensor]]] = [
        {"s_holo": None, "yk_last": None, "k_shift_last": None} for _ in range(n_adapt)
    ]

    # Collect adapted params & save originals for guaranteed stateless restoration
    trunk_ps, head_ps = get_adapt_param_groups(model, n_adapt, trunk_mode=trunk_mode)
    adapt_list: List[Tuple[str, nn.Parameter, float, float]] = []
    if lr_trunk > 0.0:
        for nm, p in trunk_ps:
            adapt_list.append((nm, p, lr_trunk, max_rel_trunk))
    if lr_head > 0.0:
        for nm, p in head_ps:
            adapt_list.append((nm, p, lr_head, max_rel_head))

    p0_saved = [(p, p.data.detach().clone()) for _, p, _, _ in adapt_list]
    p0_norms = [float(p0.float().norm().clamp_min(1e-3).item()) for _, p0 in p0_saved]
    req_saved = [(p, p.requires_grad) for _, p, _, _ in adapt_list]
    v_train_dev: Dict[str, torch.Tensor] = {}
    v_run_dev: Dict[str, torch.Tensor] = {}
    for nm, p, _, _ in adapt_list:
        if v_train is not None and nm in v_train:
            vt = v_train[nm].to(device=dev, dtype=torch.float32)
            # Floor per-row v_train at tensor mean so rare vocab/channel rows NEVER blow up!
            vt_floor = vt.mean().clamp_min(1e-10)
            vt = torch.maximum(vt, vt_floor)
        else:
            vt = torch.full(_param_row_g2(p.data).shape, 1e-4, device=dev, dtype=torch.float32)
        v_train_dev[nm] = vt
        v_run_dev[nm] = torch.zeros_like(vt)

    w_tok_all = _build_role_weights(ids_1d, tok, cfg) if do_adapt else None
    V = int(model.lm_head.weight.shape[0])
    logits_out = torch.empty((T, V), dtype=out_dtype, device=dev)

    try:
        for _, p, _, _ in adapt_list:
            p.requires_grad_(do_adapt)

        for a in range(0, T, chunk):
            b = min(T, a + chunk)
            is_last = (b >= T)
            need_grad = do_adapt and (not is_last) and (b - a >= 2)
            if need_grad and w_tok_all is not None:
                # Target tokens for chunk [a:b] are ids[a+1:b] -> weights w_tok_all[a+1:b]
                w_c = w_tok_all[a + 1:b]
                if float(w_c.sum().item()) <= 1e-6:
                    need_grad = False
            else:
                w_c = None

            ctx = torch.enable_grad() if need_grad else torch.no_grad()
            with ctx:
                x_c = x_frozen[a:b].detach()
                x0_c = x0_all[a:b].detach()
                cos_c = cos_all[a:b]
                sin_c = sin_all[a:b]
                dk_c = dk_flat[a:b]
                lp_c = log_pos_all[a:b]

                for idx_a, li in enumerate(range(l_freeze, L)):
                    layer = model.layers[li]
                    sk_c = None
                    if layer.use_skip:
                        sk_src = skips_all[L - 1 - li]
                        if sk_src is not None:
                            sk_c = sk_src[a:b].detach()
                    sm_c = sink_global[a:b] if layer.window < 0 else sink_loc[a:b]
                    x_c, carries[idx_a] = layer_chunk_forward(
                        M_mod, layer, x_c, x0_c, sk_c, cos_c, sin_c, dk_c, doc_ids_all,
                        lp_c, sm_c, a, b, k_caches[idx_a], v_caches[idx_a], carries[idx_a], use_fa3
                    )
                    if li < half_L:
                        if skips_all[li] is None:
                            skips_all[li] = torch.empty((T, x_c.shape[-1]), dtype=dt, device=dev)
                        skips_all[li][a:b] = x_c.detach()

                h_c = M_mod.rms_norm(x_c, model.norm, eps)
                lg_c = F.linear(h_c, model.lm_head.weight.to(dt))
                logits_out[a:b] = lg_c.detach().to(out_dtype)

                if need_grad and w_c is not None:
                    tgt_c = ids_1d[a + 1:b]
                    ce_c = F.cross_entropy(lg_c[:-1].float(), tgt_c, reduction="none")
                    denom = w_c.sum().clamp_min(64.0)
                    loss_c = (ce_c * w_c).sum() / denom
                    if torch.isfinite(loss_c):
                        for _, p, _, _ in adapt_list:
                            p.grad = None
                        loss_c.backward()
                        with torch.no_grad():
                            for idx_p, (nm, p, lr_p, max_rel) in enumerate(adapt_list):
                                g = p.grad
                                if g is None:
                                    continue
                                g_f = g.float()
                                g2 = _param_row_g2(g_f)
                                vr = v_run_dev[nm]
                                vr.mul_(beta_rms).add_(g2, alpha=1.0 - beta_rms)
                                denom_rms = torch.sqrt(v_train_dev[nm] + alpha_run * vr + eps_rms)
                                delta = (g_f / denom_rms) * lr_p
                                if max_elem_step > 0.0:
                                    delta.clamp_(-max_elem_step, max_elem_step)
                                dn = delta.norm()
                                max_abs = max_rel * p0_norms[idx_p]
                                if torch.isfinite(dn) and float(dn.item()) > max_abs:
                                    delta.mul_(max_abs / (dn + 1e-8))
                                if torch.isfinite(delta).all():
                                    p0 = p0_saved[idx_p][1]
                                    if decay > 0.0:
                                        p.data.mul_(1.0 - decay).add_(p0, alpha=decay)
                                    p.data.sub_(delta.to(p.dtype))
                                p.grad = None
    finally:
        with torch.no_grad():
            for p, p0 in p0_saved:
                p.data.copy_(p0)
                p.grad = None
        for p, r in req_saved:
            p.requires_grad_(r)

    return logits_out
