"""Frozen-Lower / Upper-Decoder KV-Cached Krause Dynamic Evaluation (Online TTT) for Hybrid Copy-GAU + SwiGLU.

Guarantees:
  1. Strictly causal (`causal_max_diff == 0.0`): chunk `[a, b)` emits `out[a:b]` and `h_out[a:b]` strictly
     BEFORE updating local cloned weights from `ids[a+1 : b+1]` (max index `b`).
  2. Stateless across `M.logits()` calls: operates strictly on local FP32 clones of adapted parameters;
     never mutates `model` weights in-place.
  3. Bit-exact equivalence when `eta == 0`: chunked upper-decoder forward (KV cache + Holo-PPM* Hillis-Steele
     parallel prefix scan + SwiGLU MLP) matches full-sequence `MHGAU.hidden()` to BF16/FP32 numerical precision.
  4. Numerically rock-solid Krause-RMS preconditioning:
       - Per-tensor fixed training gradient RMS `sigma_W` measured at the exact test chunk size & causal role weights
         (so boring/predictable chunks take small proportional steps, avoiding sr-38's unit-RMS drift).
       - Soft global clip (`c_max = 3.0`) on normalized gradients.
       - Mean-floored per-row `lm_head` preconditioning (`alpha_floor = 0.25 * mean(row_nu)`, clamped in `[0.35, 2.0]`)
         plus per-row relative step cap (eliminating sr-44's rare-row median explosion).
       - Elastic spring decay toward `W0` + Frobenius trust-region ball projection.
  5. Composes cleanly with `SessionPointer` (evaluated jointly end-to-end during held-out unseen-repo calibration).
"""
import math
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from pointer import call_positions


def _get_model_mod():
    m = sys.modules.get("model") or sys.modules.get("nanotb_submission_model")
    if m is not None:
        return m
    import model as m
    return m


def apply_pointer_to_logits(pointer, tok, eot_id: int, ids_1d: torch.Tensor, h_1d: torch.Tensor, logits_2d: torch.Tensor):
    """Applies canonical `SessionPointer` in-place at `<tool_call>` positions of a single sequence."""
    if pointer is None:
        return logits_2d
    enter = tok.token_to_id("<tool_call>")
    leave = tok.token_to_id("</tool_call>")
    if enter is None or leave is None:
        return logits_2d
    all_ix = call_positions(ids_1d, int(enter), int(leave), int(eot_id))
    if all_ix.numel() == 0:
        return logits_2d
    state = pointer.prepare(ids_1d, h_1d)
    for ix in all_ix.split(128):
        if ix.numel() > 0:
            lm = logits_2d.index_select(0, ix)
            m = pointer(ids_1d, h_1d, ix, lm, state)
            logits_2d.index_copy_(0, ix, m.to(logits_2d.dtype))
    return logits_2d


def _apply_holo_chunk_scan(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: Optional[torch.Tensor],
    ss_gain: Optional[torch.Tensor],
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    prev_state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
):
    """Exact differentiable O(log C) Hillis-Steele parallel prefix scan for Spectral Negacyclic Holo-PPM*
    + AtomBridge + 1-hop KeyShift across chunk length `N`.
    """
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, prev_state
    q_sz = H // 4
    dk = dk_c.reshape(N).bool()
    has_ss = (ss_gain is not None) and (lp_c is not None)
    lp = lp_c.reshape(N).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_q0 = torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)
    k_q0 = torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    zq = torch.complex(xq[:, :, :16], xq[:, :, 16:])
    zk = torch.complex(xk[:, :, :16], xk[:, :, 16:])
    a_base = torch.complex(ar, ai)

    if prev_state is not None:
        prev_sq, prev_sk, prev_yk_last = prev_state
        dk0 = dk[:1].to(torch.float32).view(1, 1, 1)
        zq0 = zq[:1] + (a_base * prev_sq).unsqueeze(0) * dk0
        zk0 = zk[:1] + (a_base * prev_sk).unsqueeze(0) * dk0
        if N > 1:
            zq = torch.cat([zq0, zq[1:]], dim=0)
            zk = torch.cat([zk0, zk[1:]], dim=0)
        else:
            zq, zk = zq0, zk0
    else:
        prev_yk_last = None

    if N > 1:
        mask_t = dk.clone()
        mask_t[0] = False
        a_cur = a_base.unsqueeze(0) * mask_t.to(torch.float32).view(N, 1, 1)
        sq, sk = zq, zk
        step = 1
        while step < N:
            sq = torch.cat([sq[:step], sq[step:] + a_cur[step:] * sq[:-step]], dim=0)
            sk = torch.cat([sk[:step], sk[step:] + a_cur[step:] * sk[:-step]], dim=0)
            a_cur = torch.cat([a_cur[:step], a_cur[step:] * a_cur[:-step]], dim=0)
            step <<= 1
    else:
        sq, sk = zq, zk

    rsq = torch.rsqrt((sq.real.square() + sq.imag.square()).sum(dim=-1, keepdim=True) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt((sk.real.square() + sk.imag.square()).sum(dim=-1, keepdim=True) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sq.real * rsq, sq.imag * rsq], dim=-1)
    yk = torch.cat([sk.real * rsk, sk.imag * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    yk_0 = prev_yk_last.unsqueeze(0) if prev_yk_last is not None else torch.zeros_like(yk[:1])
    yk_prev = torch.cat([yk_0, yk[:-1]], dim=0) if N > 1 else yk_0
    k_hi_out = torch.where(dk.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_rest = torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1)
    k_rest = torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1)
    next_state = (sq[-1].detach(), sk[-1].detach(), yk[-1].detach())
    return torch.cat([q_q0, q_rest], dim=1), torch.cat([k_q0, k_rest], dim=1), next_state


def _sdpa_rect_causal(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int) -> torch.Tensor:
    Sq, Sk = q.shape[0], k.shape[0]
    off = Sk - Sq
    qi = q.transpose(0, 1).unsqueeze(0).float()
    ki = k.transpose(0, 1).unsqueeze(0).float()
    vi = v.transpose(0, 1).unsqueeze(0).float()
    iq = torch.arange(Sq, device=q.device)[:, None] + off
    ik = torch.arange(Sk, device=q.device)[None, :]
    mask = ik <= iq
    if window > 0:
        mask = mask & ((iq - ik) <= window)
    yi = F.scaled_dot_product_attention(
        qi, ki, vi, attn_mask=mask, enable_gqa=(q.shape[1] != k.shape[1])
    )
    return yi.squeeze(0).transpose(0, 1).to(q.dtype)


def _rect_varlen_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, get_fa3_caps_fn) -> torch.Tensor:
    M = _get_model_mod()
    Sq, Sk = q.shape[0], k.shape[0]
    if q.is_cuda:
        fa3, glob_ok, win_ok = get_fa3_caps_fn(q.shape[1], k.shape[1], q.shape[2])
        if fa3 is not None and ((window < 0 and glob_ok) or (window > 0 and win_ok)):
            cu_q = torch.tensor([0, Sq], dtype=torch.int32, device=q.device)
            cu_k = torch.tensor([0, Sk], dtype=torch.int32, device=q.device)
            if window < 0:
                o = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, Sq, Sk, causal=True)
            else:
                o = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, Sq, Sk, causal=True, window_size=(window, 0))
            return M._EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
    return _sdpa_rect_causal(q, k, v, window)


def _gau_kv_chunk_attn(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    s: int,
    seg_start: int,
    dk_c_np: np.ndarray,
    window: int,
    get_fa3_caps_fn,
) -> torch.Tensor:
    """Exact chunked bottom-right causal attention with detached prefix KV cache and mid-chunk EOS handling."""
    L_c = q_c.shape[0]
    resets = np.flatnonzero(~dk_c_np)
    if len(resets) == 0 or (len(resets) == 1 and int(resets[0]) == 0):
        seg_s = s if (len(resets) == 1 and int(resets[0]) == 0) else seg_start
        k_lo = seg_s if window < 0 else max(seg_s, s - window)
        if k_lo < s:
            K_cat = torch.cat([k_cache[k_lo:s], k_c], dim=0).contiguous()
            V_cat = torch.cat([v_cache[k_lo:s], v_c], dim=0).contiguous()
        else:
            K_cat, V_cat = k_c.contiguous(), v_c.contiguous()
        return _rect_varlen_attn(q_c.contiguous(), K_cat, V_cat, window, get_fa3_caps_fn)

    bounds = list(map(int, resets))
    if bounds[0] != 0:
        bounds = [0] + bounds
    bounds.append(L_c)
    outs = []
    for idx_b in range(len(bounds) - 1):
        a0, b0 = bounds[idx_b], bounds[idx_b + 1]
        if b0 <= a0:
            continue
        qi = q_c[a0:b0].contiguous()
        ki = k_c[a0:b0].contiguous()
        vi = v_c[a0:b0].contiguous()
        if a0 == 0 and bool(dk_c_np[0]):
            k_lo = seg_start if window < 0 else max(seg_start, s - window)
            if k_lo < s:
                ki = torch.cat([k_cache[k_lo:s], ki], dim=0).contiguous()
                vi = torch.cat([v_cache[k_lo:s], vi], dim=0).contiguous()
        outs.append(_rect_varlen_attn(qi, ki, vi, window, get_fa3_caps_fn))
    return torch.cat(outs, dim=0)


@torch.no_grad()
def hidden_prefix_frozen(
    model,
    ids_flat: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    stop_layer: int,
    log_pos=None,
    sink_local=None,
    stop_before_last_mlp: bool = False,
):
    """Runs frozen lower layers `0..stop_layer-1` ONCE at full Triton+FA3 speed.

    Requires `stop_layer >= L // 2` (or `stop_before_last_mlp=True` with `stop_layer == L`).
    Returns dict with:
      - `x`: `[T, D]` residual entering `layers[stop_layer]` (or `x_mid` before last MLP if `stop_before_last_mlp`)
      - `h_mlp_last`: `[T, D]` if `stop_before_last_mlp` else None
      - `x0`: `[T, D]`
      - `skips_upper`: list of `[T, D]` (or None) for each `l in range(stop_layer, L)`
      - `ve_upper`: list of `[T, EKV]` precomputed value embeddings for each `l in range(stop_layer, L)`
      - `dk_flat, lp_flat, sink_global, sink_loc`
    """
    M = _get_model_mod()
    TK = M.TK

    L = len(model.layers)
    n_enc = L // 2
    assert stop_before_last_mlp or (stop_layer >= n_enc and stop_layer <= L), (
        f"stop_layer={stop_layer} must be in [{n_enc}, {L}]"
    )
    use_bf16 = ids_flat.is_cuda or (TK._TRITON_CPU and TK._HAS_TRITON)
    dt = torch.bfloat16 if use_bf16 else torch.float32
    raw = model.embed(ids_flat).to(dt)
    dk_flat, lp_flat, sink_global, sink_loc = model._resolve_aux_masks(ids_flat, doc_keep, log_pos, sink_local)

    use_triton_fast = (
        L > 0
        and TK._use_triton(raw)
        and dt == torch.bfloat16
        and model.c["head_dim"] == 64
        and int(model.c.get("rope_dim", 32)) in (0, 32)
        and int(model.c.get("gate_groups", 2)) in (1, 2)
        and all(not (blk.do_shift and not blk.use_holo) for blk in model.layers)
    )

    enc_outs: List[Optional[torch.Tensor]] = [None] * n_enc
    h_mlp_last = None

    if use_triton_fast:
        if model._ws_dirty or model._packed_ws is None:
            ws = model._refresh_packed_bf16()
        else:
            ws = model._packed_ws
        w_ve_all = ws["w_ve_all"]
        w_ve_params = ws["w_ve_params"]
        holo_cs = TK.get_holo_cs(raw.device)
        x0 = TK.fused_rms_norm(raw, model.emb_norm, model.c["eps"])
        ve_all = TK._VEAllProjFn.apply(x0, w_ve_all, model.layers[0].EKV, False, *w_ve_params)
        ve_all_det = ve_all.detach()
        dve_box = [None]
        skips = []
        x = raw
        b0 = model.layers[0]
        h = TK.fused_gg_res_mix_norm(
            x, x0, None, b0.resid_scale, b0.x0_scale, None, b0.input_layernorm, b0.eps
        )
        run_layers = L if stop_before_last_mlp else stop_layer
        for i in range(run_layers):
            blk = model.layers[i]
            sk_mask = sink_global if blk.window < 0 else sink_loc
            W_uvqk_l, W_o_l = ws["w_uvqk"][i], ws["w_o"][i]
            W_gu_l, W_down_l = ws["w_gu"][i], ws["w_down"][i]

            proj, q, k, v = TK._GGPreFn.apply(
                h, ve_all if i == 0 else None, ve_all_det, dve_box,
                W_uvqk_l, blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight,
                blk.ve_gate, blk.q_norm, blk.k_norm,
                blk.ss_gain, blk.rec_lin, blk.rec_log,
                blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                blk.use_holo, blk.use_lexmix_v, False, blk.eps,
            )
            av = M.gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)

            if blk.mlp_dim > 0:
                x_mid, h_mlp = TK._GGPostPreFusedFn.apply(
                    x, proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    W_o_l, blk.w_o.weight, blk.post_gau_layernorm,
                    x0, None, model._const_one, model._const_zero, None, blk.mlp_layernorm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, False, False, blk.eps,
                )
                if stop_before_last_mlp and i == L - 1:
                    x = x_mid
                    h_mlp_last = h_mlp
                    break
                if i < L - 1:
                    nxt = model.layers[i + 1]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next = None
                            skip_is_self = True
                        elif skips:
                            skip_next = skips.pop()
                            skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False
                    else:
                        skip_next = None
                        skip_is_self = False
                    x, h = TK._SwiGLUPostPreFusedFn.apply(
                        x_mid, h_mlp,
                        W_gu_l, blk.w_gate.weight, blk.w_up.weight, W_down_l, blk.w_down.weight,
                        blk.post_mlp_layernorm, x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale,
                        nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm, skip_is_self, False, blk.eps,
                    )
                    if i < n_enc:
                        enc_outs[i] = x
                        if not skip_is_self:
                            skips.append(x)
                else:
                    x = TK._SwiGLUPostFinalNormFn.apply(
                        x_mid, h_mlp,
                        W_gu_l, blk.w_gate.weight, blk.w_up.weight, W_down_l, blk.w_down.weight,
                        blk.post_mlp_layernorm, model.norm, False, blk.eps,
                    )
            else:
                if i < L - 1:
                    nxt = model.layers[i + 1]
                    if nxt.use_skip:
                        if i < n_enc:
                            skip_next = None
                            skip_is_self = True
                        elif skips:
                            skip_next = skips.pop()
                            skip_is_self = False
                        else:
                            skip_next = None
                            skip_is_self = False
                    else:
                        skip_next = None
                        skip_is_self = False
                    x, h = TK._GGPostPreFusedFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, blk.w_o.weight, blk.post_gau_layernorm,
                        x0, skip_next,
                        nxt.resid_scale, nxt.x0_scale,
                        nxt.skip_scale if (skip_is_self or skip_next is not None) else None,
                        nxt.input_layernorm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, skip_is_self, False, blk.eps,
                    )
                    if i < n_enc:
                        enc_outs[i] = x
                        if not skip_is_self:
                            skips.append(x)
                else:
                    x = TK._GGPostFinalNormFn.apply(
                        x, proj, av, v, blk.diag_beta,
                        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                        W_o_l, blk.w_o.weight, blk.post_gau_layernorm, model.norm,
                        blk.H, blk.KV, blk.g_u, blk.use_ctw, False, blk.eps,
                    )
    else:
        x0 = M.rms_norm(raw, model.emb_norm, model.c["eps"])
        skips = []
        x = raw
        run_layers = L if stop_before_last_mlp else stop_layer
        for i in range(run_layers):
            blk = model.layers[i]
            sk = skips.pop() if (blk.use_skip and skips) else None
            sk_mask = sink_global if blk.window < 0 else sink_loc
            if stop_before_last_mlp and i == L - 1 and blk.mlp_dim > 0:
                u, v, q, k = M._PRE(
                    x, x0, sk, blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
                    blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_ve.weight,
                    blk.ve_gate, blk.q_norm, blk.k_norm,
                    blk.ss_gain, blk.rec_lin, blk.rec_log,
                    blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                    cos, sin, dk_flat, lp_flat, sk_mask,
                    blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
                    blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
                )
                av = M.gau_varlen_attn(q, k, v, cu_seqlens, max_seqlen, blk.window)
                x = M._POST(
                    x, u, av, v, blk.diag_beta, blk.w_o.weight, blk.post_gau_layernorm,
                    blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                )
                h_mlp_last = M.rms_norm(x, blk.mlp_layernorm, blk.eps)
                break
            x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu_seqlens, max_seqlen)
            if i < n_enc:
                enc_outs[i] = x
                skips.append(x)

    skips_upper = []
    ve_upper = []
    if not stop_before_last_mlp and stop_layer < L:
        for l_idx in range(stop_layer, L):
            blk = model.layers[l_idx]
            if blk.use_skip:
                enc_i = L - 1 - l_idx
                skips_upper.append(enc_outs[enc_i] if 0 <= enc_i < n_enc else None)
            else:
                skips_upper.append(None)
            ve_upper.append(F.linear(x0, blk.w_ve.weight.to(dt)))

    return {
        "x": x,
        "h_mlp_last": h_mlp_last,
        "x0": x0,
        "skips_upper": skips_upper,
        "ve_upper": ve_upper,
        "dk_flat": dk_flat,
        "lp_flat": lp_flat,
        "sink_global": sink_global,
        "sink_loc": sink_loc,
        "dt": dt,
    }


def _gau_pre_chunk_upper(
    x: torch.Tensor,
    x0: torch.Tensor,
    skip: Optional[torch.Tensor],
    ve_c: torch.Tensor,
    blk,
    wu: torch.Tensor,
    wv: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    sink_mask: torch.Tensor,
    prev_holo_state,
    prev_k_hi_last,
    apply_partial_rope_fn,
):
    N = x.shape[0]
    dt = x.dtype
    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, wu.to(dt)))
    v_raw = F.linear(h, wv.to(dt))
    q_raw = F.linear(h, wq.to(dt))
    k_raw = F.linear(h, wk.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, blk.KV, blk.hd) + g_ve * ve_c.view(N, blk.KV, blk.hd)).contiguous()
    else:
        v = (v_raw.view(N, blk.KV, blk.hd) + g_ve * ve_c.view(N, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(N, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
    if blk.ss_gain is not None and lp_c is not None:
        ss_scale = 1.0 + lp_c.view(N, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = apply_partial_rope_fn(qf, cos_c, sin_c, blk.r_dim)
    kf = apply_partial_rope_fn(kf, cos_c, sin_c, blk.r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp_c is not None) and (blk.r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = lp_c.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    next_holo_state = prev_holo_state
    next_k_hi_last = prev_k_hi_last
    if has_holo:
        qf, kf, next_holo_state = _apply_holo_chunk_scan(
            qf, kf, ve_c.view(N, blk.KV, blk.hd).float(), dk_c,
            lp_c, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
            prev_holo_state,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and N > 0:
        k_hi = kf[:, :, blk.r_dim:]
        next_k_hi_last = k_hi[-1].detach()
        k0 = prev_k_hi_last.unsqueeze(0) if prev_k_hi_last is not None else torch.zeros_like(k_hi[:1])
        k_prev = torch.cat([k0, k_hi[:-1]], dim=0) if N > 1 else k0
        k_sh = torch.where(dk_c.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(N, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, next_holo_state, next_k_hi_last


def _forward_upper_chunk(
    model,
    prefix_pkg: dict,
    a: int,
    b: int,
    seg_start: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk_np: np.ndarray,
    stop_layer: int,
    k_caches: List[torch.Tensor],
    v_caches: List[torch.Tensor],
    holo_states: List,
    k_hi_states: List,
    ov: Dict[str, torch.Tensor],
):
    """Differentiable forward pass for chunk `[a, b)` through upper layers `stop_layer..L-1` + final norm + lm_head."""
    M = _get_model_mod()

    L = len(model.layers)
    dt = prefix_pkg["dt"]
    x_c = prefix_pkg["x"][a:b]
    x0_c = prefix_pkg["x0"][a:b]
    dk_c = prefix_pkg["dk_flat"][a:b]
    dk_c_np = dk_np[a:b]
    lp_c = prefix_pkg["lp_flat"][a:b]
    sg_c = prefix_pkg["sink_global"][a:b]
    sl_c = prefix_pkg["sink_loc"][a:b]
    cos_c = cos[a:b]
    sin_c = sin[a:b]

    for idx_u, l_idx in enumerate(range(stop_layer, L)):
        blk = model.layers[l_idx]
        pfx = f"layers.{l_idx}."
        wu = ov.get(pfx + "w_u.weight", blk.w_u.weight)
        wv = ov.get(pfx + "w_v.weight", blk.w_v.weight)
        wq = ov.get(pfx + "w_q.weight", blk.w_q.weight)
        wk = ov.get(pfx + "w_k.weight", blk.w_k.weight)
        wo = ov.get(pfx + "w_o.weight", blk.w_o.weight)

        sk_full = prefix_pkg["skips_upper"][idx_u]
        sk_c = sk_full[a:b] if sk_full is not None else None
        ve_c = prefix_pkg["ve_upper"][idx_u][a:b]
        sk_mask = sg_c if blk.window < 0 else sl_c

        u_c, v_c, q_c, k_c, nxt_h, nxt_k = _gau_pre_chunk_upper(
            x_c, x0_c, sk_c, ve_c, blk, wu, wv, wq, wk,
            cos_c, sin_c, dk_c, lp_c, sk_mask,
            holo_states[idx_u], k_hi_states[idx_u],
            M.apply_partial_rope_f32,
        )
        holo_states[idx_u] = nxt_h
        k_hi_states[idx_u] = nxt_k

        av_c = _gau_kv_chunk_attn(
            q_c, k_c, v_c, k_caches[idx_u], v_caches[idx_u],
            a, seg_start, dk_c_np, blk.window, M.get_fa3_caps,
        )
        k_caches[idx_u][a:b] = k_c.detach()
        v_caches[idx_u][a:b] = v_c.detach()

        x_mid = M.gau_post(
            x_c, u_c, av_c, v_c, blk.diag_beta, wo, blk.post_gau_layernorm,
            blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
            blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
        )
        if blk.mlp_dim > 0:
            w_gate = ov.get(pfx + "w_gate.weight", blk.w_gate.weight)
            w_up = ov.get(pfx + "w_up.weight", blk.w_up.weight)
            w_down = ov.get(pfx + "w_down.weight", blk.w_down.weight)
            h_mlp = M.rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
            mlp_out = F.linear(
                F.silu(F.linear(h_mlp, w_gate.to(dt))) * F.linear(h_mlp, w_up.to(dt)),
                w_down.to(dt),
            )
            x_c = x_mid + M.rms_norm(mlp_out, blk.post_mlp_layernorm, blk.eps)
        else:
            x_c = x_mid

    h_c = M.rms_norm(x_c, model.norm, model.c["eps"])
    wh = ov.get("lm_head.weight", model.lm_head.weight)
    logits_c = F.linear(h_c, wh.to(dt)).float()
    return h_c, logits_c


def _collect_adapted_spec(model, mode: str, top_k: int, adapt_kv: bool = True) -> List[Tuple[str, torch.Tensor, str]]:
    """Returns list of `(param_name, orig_tensor, group)` where group in {'mlp', 'attn_qo', 'attn_kv', 'head'}."""
    L = len(model.layers)
    n_enc = L // 2
    specs: List[Tuple[str, torch.Tensor, str]] = []
    if mode == "head_only":
        specs.append(("lm_head.weight", model.lm_head.weight, "head"))
        return specs
    if mode == "last_mlp":
        l_idx = L - 1
        blk = model.layers[l_idx]
        if blk.mlp_dim > 0:
            specs.append((f"layers.{l_idx}.w_gate.weight", blk.w_gate.weight, "mlp"))
            specs.append((f"layers.{l_idx}.w_up.weight", blk.w_up.weight, "mlp"))
            specs.append((f"layers.{l_idx}.w_down.weight", blk.w_down.weight, "mlp"))
        specs.append(("lm_head.weight", model.lm_head.weight, "head"))
        return specs
    if mode == "upper":
        start_layer = max(n_enc, L - max(1, int(top_k)))
        for l_idx in range(start_layer, L):
            blk = model.layers[l_idx]
            pfx = f"layers.{l_idx}."
            if blk.mlp_dim > 0:
                specs.append((pfx + "w_gate.weight", blk.w_gate.weight, "mlp"))
                specs.append((pfx + "w_up.weight", blk.w_up.weight, "mlp"))
                specs.append((pfx + "w_down.weight", blk.w_down.weight, "mlp"))
            specs.append((pfx + "w_o.weight", blk.w_o.weight, "attn_qo"))
            specs.append((pfx + "w_u.weight", blk.w_u.weight, "attn_qo"))
            specs.append((pfx + "w_q.weight", blk.w_q.weight, "attn_qo"))
            if adapt_kv:
                specs.append((pfx + "w_v.weight", blk.w_v.weight, "attn_kv"))
                specs.append((pfx + "w_k.weight", blk.w_k.weight, "attn_kv"))
        specs.append(("lm_head.weight", model.lm_head.weight, "head"))
        return specs
    return specs


def build_safe_head_precond(row_nu: Optional[torch.Tensor], V: int, device: torch.device, alpha_floor: float = 0.25) -> torch.Tensor:
    """Mean-floored per-row `lm_head` preconditioner clamped in `[0.35, 2.0]` with unit RMS.
    Eliminates rare-row explosion caused by median-based flooring.
    """
    if row_nu is None or row_nu.numel() != V:
        return torch.ones(V, dtype=torch.float32, device=device)
    nu = row_nu.detach().float().to(device).clamp(min=0.0)
    mu = float(nu.mean().item())
    if not (math.isfinite(mu) and mu > 0.0):
        return torch.ones(V, dtype=torch.float32, device=device)
    nu_norm = nu / mu
    pre = torch.rsqrt(nu_norm + float(alpha_floor))
    pre = pre / pre.square().mean().sqrt().clamp(min=1e-8)
    return pre.clamp(0.35, 2.0).contiguous()


def measure_upper_grad_rms(
    model,
    ctok,
    toks,
    offs: np.ndarray,
    holdout_set: set,
    role_tbl: dict,
    row_nu: Optional[torch.Tensor],
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    chunk: int = 512,
    n_docs: int = 8,
    seed: int = 0,
):
    """Measures exact chunk-level training gradient RMS `sigma_W` across `n_docs` non-holdout training windows
    for all upper-half (`layers[L//2..L-1]` + `lm_head`) matrices. Takes ~1-2s on 8xH100.
    """
    M = _get_model_mod()

    t0 = time.perf_counter()
    L = len(model.layers)
    n_enc = L // 2
    V = model.lm_head.weight.shape[0]
    head_precond = build_safe_head_precond(row_nu, V, device)

    specs = _collect_adapted_spec(model, mode="upper", top_k=L - n_enc, adapt_kv=True)
    names = [s[0] for s in specs]
    n_p = len(names)
    sum_g2 = torch.zeros(n_p, dtype=torch.float64, device=device)
    cnt_chunks = torch.zeros(1, dtype=torch.float64, device=device)

    train_docs = [i for i in range(len(offs)) if i not in holdout_set and int(offs[i, 1] - offs[i, 0]) > chunk + 32]
    if not train_docs:
        train_docs = [i for i in range(len(offs)) if int(offs[i, 1] - offs[i, 0]) > 4]
    rng = np.random.default_rng(seed + 5511)
    if len(train_docs) > n_docs:
        chosen_docs = [train_docs[int(i)] for i in rng.choice(len(train_docs), size=n_docs, replace=False)]
    else:
        chosen_docs = list(train_docs)

    my_docs = chosen_docs[rank::world]
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_raw = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id_raw is None else int(eot_id_raw)

    params_clone = [s[1].detach().float().clone().requires_grad_(True) for s in specs]
    ov = {nm: p for nm, p in zip(names, params_clone)}

    for d_i in my_docs:
        lo, hi = int(offs[d_i, 0]), int(offs[d_i, 1])
        if hi - lo > seq_len:
            hi = lo + seq_len
        T = hi - lo
        if T <= chunk:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids_1d = torch.from_numpy(ids_np).to(device)
        cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
        dk_np = dk.detach().cpu().numpy()
        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sl = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

        prefix_pkg = hidden_prefix_frozen(
            model, ids_1d, cos, sin, dk, cu, T, stop_layer=n_enc, log_pos=lp, sink_local=sl
        )
        w_np, reset_np = M.compute_causal_role_and_reset(ids_np.tolist(), role_tbl)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
        sched = M._precompute_chunk_sched(w_np, reset_np, T, chunk)

        dt = prefix_pkg["dt"]
        n_up = L - n_enc
        k_caches = [torch.empty((T, model.layers[n_enc + u].KV, model.layers[n_enc + u].hd), dtype=dt, device=device) for u in range(n_up)]
        v_caches = [torch.empty((T, model.layers[n_enc + u].KV, model.layers[n_enc + u].hd), dtype=dt, device=device) for u in range(n_up)]
        holo_states = [None] * n_up
        k_hi_states = [None] * n_up
        seg_start = 0

        # Sample up to 12 active chunks per doc to stay < 1.5s wall time
        n_measured_doc = 0
        for a, b, has_rst, rst_pos, _, do_upd in sched:
            dk_c_np = dk_np[a:b]
            if b >= T or not do_upd or n_measured_doc >= 12:
                with torch.no_grad():
                    _forward_upper_chunk(
                        model, prefix_pkg, a, b, seg_start, cos, sin, dk_np, n_enc,
                        k_caches, v_caches, holo_states, k_hi_states, ov,
                    )
            else:
                with torch.enable_grad():
                    _, logits_c = _forward_upper_chunk(
                        model, prefix_pkg, a, b, seg_start, cos, sin, dk_np, n_enc,
                        k_caches, v_caches, holo_states, k_hi_states, ov,
                    )
                    tgt_c = ids_1d[a + 1:b + 1]
                    wc = w_tgt[a + 1:b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    w_denom = wc.sum().clamp(min=8.0)
                    loss_c = (F.cross_entropy(logits_c, tgt_c, reduction="none") * wc).sum() / w_denom
                    grads = torch.autograd.grad(loss_c, params_clone, allow_unused=True)
                with torch.no_grad():
                    for p_i, g in enumerate(grads):
                        if g is not None:
                            sum_g2[p_i] += float(g.detach().float().square().mean().item())
                    cnt_chunks[0] += 1.0
                    n_measured_doc += 1
            resets_c = np.flatnonzero(~dk_c_np)
            if len(resets_c) > 0:
                seg_start = a + int(resets_c[-1])

    if use_ddp:
        dist.all_reduce(sum_g2, op=dist.ReduceOp.SUM)
        dist.all_reduce(cnt_chunks, op=dist.ReduceOp.SUM)

    c_tot = max(1.0, float(cnt_chunks[0].item()))
    ttt_rms: Dict[str, float] = {}
    for p_i, nm in enumerate(names):
        g2_mean = float(sum_g2[p_i].item()) / c_tot
        ttt_rms[nm] = max(1e-8, math.sqrt(max(0.0, g2_mean)))
    meas_s = round(time.perf_counter() - t0, 2)
    return ttt_rms, head_precond, {"meas_s": meas_s, "n_chunks": int(round(c_tot)), "n_params": n_p}


@torch.no_grad()
def verify_kv_equivalence(model, ctok, device: torch.device, seq_len: int, top_k: int = 4) -> float:
    """Verifies exact numerical equivalence between `upper_ttt_logits(..., eta=0)` and static `model.hidden()`."""
    M = _get_model_mod()

    V = model.lm_head.weight.shape[0]
    T_chk = min(seq_len, 1024)
    g = torch.Generator(device="cpu").manual_seed(1234)
    ids = torch.randint(0, max(2, V - 8), (T_chk,), generator=g, dtype=torch.long)
    eos_id = int(model.c["eos_id"])
    if T_chk >= 400:
        ids[T_chk // 3] = eos_id
    ids_dev = ids.to(device)
    cu, _, pos, dk = M.doc_boundaries_and_pos(ids_dev[None], eos_id=eos_id)
    dk_np = dk.detach().cpu().numpy()
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rc, rs = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    cos, sin = rc.index_select(0, pos), rs.index_select(0, pos)
    lp = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
    eot_raw = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_raw is None else int(eot_raw)
    sl = (~dk) | (ids_dev == eot_id) if eot_id >= 0 else (~dk)

    h_ref = model.hidden(ids_dev, cos, sin, dk, cu, T_chk, log_pos=lp, sink_local=sl)
    logits_ref = (h_ref @ model.lm_head.weight.to(h_ref.dtype).t()).float()

    L = len(model.layers)
    stop_layer = max(L // 2, L - top_k)
    prefix_pkg = hidden_prefix_frozen(model, ids_dev, cos, sin, dk, cu, T_chk, stop_layer=stop_layer, log_pos=lp, sink_local=sl)
    dt = prefix_pkg["dt"]
    n_up = L - stop_layer
    k_caches = [torch.empty((T_chk, model.layers[stop_layer + u].KV, model.layers[stop_layer + u].hd), dtype=dt, device=device) for u in range(n_up)]
    v_caches = [torch.empty((T_chk, model.layers[stop_layer + u].KV, model.layers[stop_layer + u].hd), dtype=dt, device=device) for u in range(n_up)]
    holo_states = [None] * n_up
    k_hi_states = [None] * n_up
    seg_start = 0
    outs = []
    chunk = min(256, max(32, T_chk // 4))
    for a in range(0, T_chk, chunk):
        b = min(a + chunk, T_chk)
        _, lc = _forward_upper_chunk(
            model, prefix_pkg, a, b, seg_start, cos, sin, dk_np, stop_layer,
            k_caches, v_caches, holo_states, k_hi_states, {},
        )
        outs.append(lc)
        resets_c = np.flatnonzero(~dk_np[a:b])
        if len(resets_c) > 0:
            seg_start = a + int(resets_c[-1])
    logits_chk = torch.cat(outs, dim=0)
    return float((logits_ref - logits_chk).abs().max().item())


def upper_ttt_logits(
    model,
    ids_1d: torch.Tensor,
    ids_list: list,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    dk_np: np.ndarray,
    cu: torch.Tensor,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    role_tbl: dict,
    ttt_rms: Optional[Dict[str, float]],
    head_precond: Optional[torch.Tensor],
    ttt_cfg: dict,
    pointer=None,
    tok=None,
    eot_id: int = -1,
) -> torch.Tensor:
    """Strictly causal, stateless chunked Upper-Decoder KV-Cached Krause Dynamic Evaluation + SessionPointer."""
    M = _get_model_mod()

    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    dev = ids_1d.device
    if T == 0:
        return torch.empty((0, V), dtype=torch.float32, device=dev)

    mode = str(ttt_cfg.get("mode", "static"))
    chunk = max(32, int(ttt_cfg.get("chunk", 512)))
    eta_trunk = float(ttt_cfg.get("eta_trunk", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    enabled = bool(ttt_cfg.get("enabled", False)) and (mode != "static") and ((eta_trunk > 0.0) or (eta_head > 0.0))

    if (not enabled) or T <= chunk:
        with torch.no_grad():
            h = model.hidden(ids_1d, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local)
            W = model.lm_head.weight.to(h.dtype)
            out = torch.empty((T, V), dtype=torch.float32, device=dev)
            for i in range(0, T, 4096):
                out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()
            apply_pointer_to_logits(pointer, tok, eot_id, ids_1d, h, out)
        return out

    decay = float(ttt_cfg.get("decay", 0.025))
    kv_scale = float(ttt_cfg.get("kv_scale", 0.35))
    adapt_kv = kv_scale > 0.0
    top_k = int(ttt_cfg.get("top_k", 4))
    clip_rms = float(ttt_cfg.get("clip_rms", 3.0))
    tr_trunk = float(ttt_cfg.get("tr_trunk", 0.08))
    tr_head = float(ttt_cfg.get("tr_head", 0.18))
    max_row_rel = float(ttt_cfg.get("max_row_rel", 0.08))
    min_w_denom = float(ttt_cfg.get("min_w_denom", 8.0))
    w_think_ident = float(ttt_cfg.get("w_think_ident", 0.12))
    w_tool_ident = float(ttt_cfg.get("w_tool_ident", 0.90))
    w_tool_other = float(ttt_cfg.get("w_tool_other", 0.50))

    w_np, reset_np = M.compute_causal_role_and_reset(
        ids_list, role_tbl,
        w_think_ident=w_think_ident,
        w_tool_ident=w_tool_ident,
        w_tool_other=w_tool_other,
    )
    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    sched = M._precompute_chunk_sched(w_np, reset_np, T, chunk)

    rms_map = ttt_rms or {}
    h_pre = head_precond.to(device=dev, dtype=torch.float32) if head_precond is not None else torch.ones(V, dtype=torch.float32, device=dev)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)

    # Fast analytical path for head_only (0 autograd, 0 trunk recompute)
    if mode == "head_only":
        with torch.no_grad():
            h_static = model.hidden(ids_1d, cos, sin, doc_keep, cu, max(1, T), log_pos=log_pos, sink_local=sink_local)
            dt = h_static.dtype
            Wh0 = model.lm_head.weight.detach().float()
            Wh = Wh0.clone()
            sigma_h = float(rms_map.get("lm_head.weight", 1e-4))
            wh_rms = float(Wh0.square().mean().sqrt().clamp(min=1e-6).item())
            wh_fnorm = float(torch.linalg.matrix_norm(Wh0).clamp(min=1e-6).item())
            row_r0 = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-6)
            neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)
            for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
                m = b - a
                h_c = h_static[a:b]
                logits_c = (h_c @ Wh.to(dt).t()).float()
                out[a:b] = logits_c
                if b >= T:
                    break
                if has_rst:
                    Wh.copy_(Wh0)
                if do_upd:
                    tgt_c = ids_1d[a + 1:b + 1]
                    wc = w_tgt[a + 1:b + 1]
                    if rst_pos > 0:
                        wc = wc.clone()
                        wc[:rst_pos] = 0.0
                    w_sum = wc.sum().clamp(min=min_w_denom)
                    dl = torch.softmax(logits_c, dim=-1)
                    dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    dl.mul_((wc / w_sum)[:, None])
                    g = torch.mm(dl.to(dt).t(), h_c).float()
                    g_norm = g / (sigma_h + 1e-12)
                    g_rms = float(g_norm.square().mean().sqrt().item())
                    sc = min(1.0, clip_rms / (g_rms + 1e-12))
                    gate = min(1.0, eff_gate / 0.35)
                    step_g = (eta_head * wh_rms * gate * sc) * (g_norm * h_pre[:, None])
                    # Per-row safety cap
                    rn = torch.linalg.vector_norm(step_g, dim=-1, keepdim=True).clamp(min=1e-12)
                    step_g.mul_(torch.clamp((max_row_rel * row_r0) / rn, max=1.0))
                    Wh.sub_(Wh0).mul_(1.0 - decay * gate).sub_(step_g)
                    dn = float(torch.linalg.matrix_norm(Wh).item())
                    if dn > tr_head * wh_fnorm:
                        Wh.mul_((tr_head * wh_fnorm) / max(dn, 1e-12))
                    Wh.add_(Wh0)
            apply_pointer_to_logits(pointer, tok, eot_id, ids_1d, h_static, out)
        return out

    # Differentiable paths: `last_mlp` (zero KV cache) or `upper` (KV-cached top-K layers)
    L = len(model.layers)
    n_enc = L // 2
    stop_before_last_mlp = (mode == "last_mlp")
    stop_layer = L if stop_before_last_mlp else max(n_enc, L - max(1, top_k))

    prefix_pkg = hidden_prefix_frozen(
        model, ids_1d, cos, sin, doc_keep, cu, max(1, T),
        stop_layer=stop_layer, log_pos=log_pos, sink_local=sink_local,
        stop_before_last_mlp=stop_before_last_mlp,
    )
    dt = prefix_pkg["dt"]
    h_out = torch.empty((T, D), dtype=dt, device=dev)

    specs = _collect_adapted_spec(model, mode=mode, top_k=top_k, adapt_kv=adapt_kv)
    adapted_meta = []
    ov: Dict[str, torch.Tensor] = {}
    params_cur: List[torch.Tensor] = []
    for nm, orig_w, grp in specs:
        w0 = orig_w.detach().float()
        w_cur = w0.clone().requires_grad_(True)
        ov[nm] = w_cur
        params_cur.append(w_cur)
        w_rms = float(w0.square().mean().sqrt().clamp(min=1e-6).item())
        w_fnorm = float(torch.linalg.matrix_norm(w0).clamp(min=1e-6).item())
        sigma = float(rms_map.get(nm, 1e-4))
        if grp == "head":
            eta_p = eta_head
            tr_p = tr_head
            row_r0 = torch.linalg.vector_norm(w0, dim=-1, keepdim=True).clamp(min=1e-6)
        elif grp == "attn_kv":
            eta_p = eta_trunk * kv_scale
            tr_p = tr_trunk * 0.75
            row_r0 = None
        else:
            eta_p = eta_trunk
            tr_p = tr_trunk
            row_r0 = None
        adapted_meta.append((nm, grp, w0, w_cur, w_rms, w_fnorm, sigma, eta_p, tr_p, row_r0))

    if not stop_before_last_mlp:
        n_up = L - stop_layer
        k_caches = [torch.empty((T, model.layers[stop_layer + u].KV, model.layers[stop_layer + u].hd), dtype=dt, device=dev) for u in range(n_up)]
        v_caches = [torch.empty((T, model.layers[stop_layer + u].KV, model.layers[stop_layer + u].hd), dtype=dt, device=dev) for u in range(n_up)]
        holo_states = [None] * n_up
        k_hi_states = [None] * n_up
    else:
        blk_last = model.layers[L - 1]
        pfx_last = f"layers.{L - 1}."
        x_mid_all = prefix_pkg["x"]
        h_mlp_all = prefix_pkg["h_mlp_last"]

    seg_start = 0
    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        need_grad = (b < T) and do_upd
        with torch.set_grad_enabled(need_grad):
            if stop_before_last_mlp:
                x_mid_c = x_mid_all[a:b]
                if blk_last.mlp_dim > 0:
                    h_mlp_c = h_mlp_all[a:b]
                    wg = ov[pfx_last + "w_gate.weight"]
                    wu = ov[pfx_last + "w_up.weight"]
                    wd = ov[pfx_last + "w_down.weight"]
                    mlp_out = F.linear(
                        F.silu(F.linear(h_mlp_c, wg.to(dt))) * F.linear(h_mlp_c, wu.to(dt)),
                        wd.to(dt),
                    )
                    x_c = x_mid_c + M.rms_norm(mlp_out, blk_last.post_mlp_layernorm, blk_last.eps)
                else:
                    x_c = x_mid_c
                h_c = M.rms_norm(x_c, model.norm, model.c["eps"])
                logits_c = F.linear(h_c, ov["lm_head.weight"].to(dt)).float()
            else:
                h_c, logits_c = _forward_upper_chunk(
                    model, prefix_pkg, a, b, seg_start, cos, sin, dk_np, stop_layer,
                    k_caches, v_caches, holo_states, k_hi_states, ov,
                )

            # Emit strictly BEFORE any parameter update -> guaranteed causal_max_diff == 0.0
            out[a:b] = logits_c.detach()
            h_out[a:b] = h_c.detach()

            if b >= T:
                break

            grads = None
            if need_grad:
                tgt_c = ids_1d[a + 1:b + 1]
                wc = w_tgt[a + 1:b + 1]
                if rst_pos > 0:
                    wc = wc.clone()
                    wc[:rst_pos] = 0.0
                w_denom = wc.sum().clamp(min=min_w_denom)
                loss_c = (F.cross_entropy(logits_c, tgt_c, reduction="none") * wc).sum() / w_denom
                grads = torch.autograd.grad(loss_c, params_cur, allow_unused=True)

        with torch.no_grad():
            if has_rst:
                for _, _, w0, w_cur, *_ in adapted_meta:
                    w_cur.copy_(w0)
            if grads is not None:
                gate = min(1.0, eff_gate / 0.35)
                dec_eff = decay * gate
                for (nm, grp, w0, w_cur, w_rms, w_fnorm, sigma, eta_p, tr_p, row_r0), g in zip(adapted_meta, grads):
                    if g is None or eta_p <= 0.0:
                        continue
                    g_norm = g.float() / (sigma + 1e-12)
                    g_rms = float(g_norm.square().mean().sqrt().item())
                    sc = min(1.0, clip_rms / (g_rms + 1e-12))
                    if grp == "head":
                        step_g = (eta_p * w_rms * gate * sc) * (g_norm * h_pre[:, None])
                        rn = torch.linalg.vector_norm(step_g, dim=-1, keepdim=True).clamp(min=1e-12)
                        step_g.mul_(torch.clamp((max_row_rel * row_r0) / rn, max=1.0))
                    else:
                        step_g = (eta_p * w_rms * gate * sc) * g_norm
                    w_cur.sub_(w0).mul_(1.0 - dec_eff).sub_(step_g)
                    dn = float(torch.linalg.matrix_norm(w_cur).item())
                    if dn > tr_p * w_fnorm:
                        w_cur.mul_((tr_p * w_fnorm) / max(dn, 1e-12))
                    w_cur.add_(w0)

        resets_c = np.flatnonzero(~dk_np[a:b])
        if len(resets_c) > 0:
            seg_start = a + int(resets_c[-1])

    with torch.no_grad():
        apply_pointer_to_logits(pointer, tok, eot_id, ids_1d, h_out, out)
    return out


def verify_upper_ttt_causality(
    model, pointer, ctok, device: torch.device, seq_len: int,
    ttt_rms: Dict[str, float], head_precond: torch.Tensor, ttt_cfg: dict,
) -> float:
    """Exact prefix-perturbation causality check matching `nanotb.bpb.causal_check`."""
    M = _get_model_mod()

    w_wrap = M._M(
        model, ctok, device, seq_len,
        dyn_cfg={"enabled": False},
        ttt_cfg=ttt_cfg,
        ttt_rms=ttt_rms,
        head_precond=head_precond,
        pointer=pointer,
    )
    V = model.lm_head.weight.shape[0]
    chunk = max(32, int(ttt_cfg.get("chunk", 512)))
    T_chk = min(seq_len, max(chunk * 3 + 37, 256))
    g = torch.Generator(device="cpu").manual_seed(2026)
    x = torch.randint(0, max(2, V - 8), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > chunk + 40:
        x[0, T_chk // 3] = int(model.c["eos_id"])
    y = x.clone()
    cut = chunk + 23 if T_chk > chunk + 40 else T_chk // 2 + 7
    y[:, cut:] = torch.randint(0, max(2, V - 8), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


def calibrate_upper_ttt(
    model,
    pointer,
    ctok,
    holdout_texts: list,
    ttt_rms: Dict[str, float],
    head_precond: torch.Tensor,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
    max_cal_docs: int = 16,
    max_score_overhead_ms_per_win: float = 1100.0,
):
    """8-GPU parallel end-to-end calibration of Upper-Decoder KV-Cached Krause Dynamic Evaluation
    WITH `SessionPointer` active on unseen-repo held-out `/data/train` trajectories.
    """
    M = _get_model_mod()
    from train import assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask

    t0 = time.perf_counter()
    static_cfg = {"name": "static", "enabled": False, "mode": "static", "chunk": 512, "eta_trunk": 0.0, "eta_head": 0.0}
    n_docs = min(len(holdout_texts), int(max_cal_docs))
    if n_docs == 0:
        return static_cfg, {"status": "no_holdout_docs", "cal_s": 0.0}

    # Verify exact KV equivalence once on rank 0
    kv_eq_diff = verify_kv_equivalence(model, ctok, device, seq_len, top_k=min(4, len(model.layers) // 2 or 1)) if rank == 0 else 0.0

    candidates = [
        static_cfg,
        {"name": "head_mid", "enabled": True, "mode": "head_only", "chunk": 512, "eta_trunk": 0.0, "eta_head": 1.5e-3, "decay": 0.025},
        {"name": "head_hi", "enabled": True, "mode": "head_only", "chunk": 512, "eta_trunk": 0.0, "eta_head": 3.5e-3, "decay": 0.035},
        {"name": "last_mlp_mid", "enabled": True, "mode": "last_mlp", "chunk": 512, "eta_trunk": 8.0e-4, "eta_head": 1.8e-3, "decay": 0.025},
        {"name": "last_mlp_hi", "enabled": True, "mode": "last_mlp", "chunk": 512, "eta_trunk": 2.0e-3, "eta_head": 3.5e-3, "decay": 0.035},
        {"name": "top4_lo", "enabled": True, "mode": "upper", "top_k": 4, "chunk": 512, "eta_trunk": 3.0e-4, "eta_head": 8.0e-4, "kv_scale": 0.35, "decay": 0.025},
        {"name": "top4_mid", "enabled": True, "mode": "upper", "top_k": 4, "chunk": 512, "eta_trunk": 7.5e-4, "eta_head": 1.8e-3, "kv_scale": 0.35, "decay": 0.025},
        {"name": "top4_hi", "enabled": True, "mode": "upper", "top_k": 4, "chunk": 512, "eta_trunk": 1.6e-3, "eta_head": 3.2e-3, "kv_scale": 0.35, "decay": 0.035},
        {"name": "top4_c256", "enabled": True, "mode": "upper", "top_k": 4, "chunk": 256, "eta_trunk": 5.0e-4, "eta_head": 1.2e-3, "kv_scale": 0.35, "decay": 0.020},
        {"name": "top6_mid", "enabled": True, "mode": "upper", "top_k": 6, "chunk": 512, "eta_trunk": 5.5e-4, "eta_head": 1.5e-3, "kv_scale": 0.35, "decay": 0.025},
    ]
    if smoke_mode:
        c_sm = min(64, max(32, seq_len // 4))
        candidates = [
            static_cfg,
            {"name": "head_mid", "enabled": True, "mode": "head_only", "chunk": c_sm, "eta_trunk": 0.0, "eta_head": 1.5e-3, "decay": 0.025},
            {"name": "last_mlp_mid", "enabled": True, "mode": "last_mlp", "chunk": c_sm, "eta_trunk": 8.0e-4, "eta_head": 1.8e-3, "decay": 0.025},
            {"name": "top4_mid", "enabled": True, "mode": "upper", "top_k": 2, "chunk": c_sm, "eta_trunk": 7.5e-4, "eta_head": 1.8e-3, "kv_scale": 0.35, "decay": 0.025},
        ]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg={"enabled": False})
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)
    cand_time_ms = torch.zeros((n_cand,), dtype=torch.float64, device=device)
    n_wins_local = torch.zeros((1,), dtype=torch.float64, device=device)

    my_docs = list(range(rank, n_docs, world))
    win_items = []
    for d_idx in my_docs:
        text = holdout_texts[d_idx]
        if not text:
            continue
        if smoke_mode and len(text) > seq_len * 16:
            tc_pos = text.find("<tool_call>")
            if tc_pos >= 0:
                lo_c = max(0, tc_pos - seq_len * 6)
                text = text[lo_c:lo_c + seq_len * 16]
            else:
                text = text[:seq_len * 16]
        ids_list = w_helper.tokenize(text)
        if len(ids_list) <= 64:
            continue
        offs_list = w_helper.token_offsets(text)
        asst_sp = assistant_spans(text)
        tc_sp = tool_call_spans(text, asst_sp)
        a_spans = tool_args_spans(text, tc_sp)
        a_bytes = span_bytes(text, a_spans)
        if a_bytes <= 0 or not offs_list:
            continue
        offs_np = np.asarray(offs_list, dtype=np.int64)
        a_mask = model_output_mask(text, offs_np, a_spans)
        doc_bytes[d_idx] = float(a_bytes)

        S = max(1, seq_len // 2)
        lo, prev = 0, 0
        n_tok = len(ids_list)
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            win_ids_list = ids_list[lo:hi]
            win_mask_np = a_mask[lo:hi]
            if len(win_ids_list) > sf and bool(win_mask_np[sf:].any()):
                ids_1d = torch.tensor(win_ids_list, dtype=torch.long, device=device)
                cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
                dk_np = dk_r.detach().cpu().numpy()
                cos_r = rope_cos.index_select(0, pos_r)
                sin_r = rope_sin.index_select(0, pos_r)
                lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                sel_mask = torch.from_numpy(win_mask_np[sf:len(win_ids_list)]).to(device=device, dtype=torch.bool)
                win_items.append((d_idx, sf, ids_1d, win_ids_list, cos_r, sin_r, dk_r, dk_np, cu_r, lp_r, sl_r, sel_mask))
                n_wins_local[0] += 1.0
            if hi == n_tok:
                break
            prev = hi
            lo += S

    for c_idx, c_cfg in enumerate(candidates):
        if device.type == "cuda":
            torch.cuda.synchronize()
        tc0 = time.perf_counter()
        for (d_idx, sf, ids_1d, win_ids_list, cos_r, sin_r, dk_r, dk_np, cu_r, lp_r, sl_r, sel_mask) in win_items:
            logits = upper_ttt_logits(
                model, ids_1d, win_ids_list, cos_r, sin_r, dk_r, dk_np, cu_r, lp_r, sl_r,
                w_helper._role_tbl, ttt_rms, head_precond, c_cfg,
                pointer=pointer, tok=ctok, eot_id=eot_id_h,
            )
            T_w = ids_1d.shape[0]
            with torch.no_grad():
                nll_bits = F.cross_entropy(logits[sf - 1:T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
                doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())
        if device.type == "cuda":
            torch.cuda.synchronize()
        cand_time_ms[c_idx] = (time.perf_counter() - tc0) * 1000.0

    del win_items
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)
        dist.all_reduce(cand_time_ms, op=dist.ReduceOp.SUM)
        dist.all_reduce(n_wins_local, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    n_wins_tot = max(1.0, float(n_wins_local[0].item()))
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "kv_eq_diff": kv_eq_diff, "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    ms_per_win = (cand_time_ms / n_wins_tot).cpu().tolist()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    table_rows = []
    for c_idx, c_cfg in enumerate(candidates):
        gain = base_bpb - cand_bpb[c_idx]
        wins = float(np.mean(per_doc_bpb[c_idx] < per_doc_bpb[0] - 1e-6)) if c_idx > 0 else 0.0
        table_rows.append((c_cfg["name"], cand_bpb[c_idx], -gain, wins, ms_per_win[c_idx]))
        if c_idx > 0 and gain >= 0.00020 and wins >= 0.56 and ms_per_win[c_idx] <= max_score_overhead_ms_per_win:
            if gain > best_gain:
                best_idx = c_idx
                best_gain = gain
                best_win_rate = wins

    if rank == 0:
        print(f"[upper_ttt_cal] kv_eq_diff={kv_eq_diff:.3e} docs={n_valid} wins={int(n_wins_tot)} bytes={int(total_bytes)}", flush=True)
        for nm, bpb_v, d_v, wr, ms_v in table_rows:
            print(f"  {nm:14s} bpb={bpb_v:.6f} delta={d_v:+.6f} wins={wr:.2f} ms/win={ms_v:6.1f}", flush=True)

    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        cau_diff = verify_upper_ttt_causality(model, pointer, ctok, device, seq_len, ttt_rms, head_precond, chosen) if rank == 0 else 0.0
        if use_ddp:
            ct = torch.tensor([cau_diff], dtype=torch.float64, device=device)
            dist.broadcast(ct, src=0)
            cau_diff = float(ct.item())
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = static_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen['name']}"
    else:
        chosen = static_cfg
        cau_diff = 0.0
        status = "kept_static"

    info = {
        "status": status,
        "kv_eq_diff": float(kv_eq_diff),
        "n_valid_docs": n_valid,
        "n_windows": int(round(n_wins_tot)),
        "total_arg_bytes": int(round(total_bytes)),
        "base_bpb": round(base_bpb, 6),
        "best_name": str(candidates[best_idx]["name"]),
        "best_gain_bpb": round(best_gain, 6),
        "best_win_rate": round(best_win_rate, 3),
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
        "table": {
            nm: {"bpb": round(bpb_v, 6), "delta": round(d_v, 6), "win_rate": round(wr, 3), "ms_per_win": round(ms_v, 1)}
            for nm, bpb_v, d_v, wr, ms_v in table_rows
        },
    }
    return chosen, info
