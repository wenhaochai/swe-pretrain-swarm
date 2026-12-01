"""Strictly causal, stateless Non-Stale Upper-Trunk Dynamic Evaluation (`DeepCausalTTT`) for Hybrid Copy-GAU + SwiGLU.

Two verified modes (both return adapted `(h_out, logits)` so SessionPointer v2 can stack cleanly on top):
  1. `last_mlp`: Runs layers `0..L-1` GAU once at full 32K Triton/FA3 speed -> `(x_mid, h_mlp)`, then runs
     causal chunked adaptation over Layer `L-1` SwiGLU (`w_gate, w_up, w_down`) + `lm_head`.
     Zero KV cache, zero KV staleness, zero attention recompute (~12 ms / 32K window on H100).
  2. `top_k`: Runs layers `0..L-K-1` once at full 32K Triton/FA3 speed -> `(x, x0, skips)`, then runs exact
     KV-cached + O(log C) parallel-scan Holo-PPM* carry chunked adaptation over layers `L-K..L-1`
     (`w_o, w_gate, w_up, w_down`) + `lm_head`, keeping `w_u, w_v, w_q, w_k, w_ve` frozen for non-stale KV projections.

Update stability (grounded in Krause et al. 2018/2019, Rannen-Triki et al. 2024, Bansal et al. 2025,
and peer findings sr-38 #5f4b2b5 & sr-44 #ef92280):
  - Global scalar per-tensor training-RMS preconditioning `denom = sqrt(g_ref^2 + g_rms_cur^2 + 1e-10)`:
    no rare-row `lm_head` spikes, automatic unit-RMS spike clipping, small steps when gradient is small.
  - Prior-anchored decay `p_dec = p0 + (1 - lam * eff_gate) * (p - p0)` + hard Frobenius trust-region
    `||p - p0||_F <= max_drift * ||p0||_F`.
  - Strictly causal `<tool_call>` / `</think>` / `</tool_response>` boundary-aligned chunking (0 lookahead).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

import model as M


def precompute_causal_chunks(
    ids_list,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    chunk_max: int,
    flush_ids=None,
    min_flush: int = 48,
):
    """Strictly causal O(T) chunk schedule with optional boundary flushes (e.g. `<tool_call>`).

    Causality proof:
      - Chunk `[a, b)` ends at `b` based ONLY on `ids_list[a : b]` (specifically `b - a >= chunk_max`
        or `(b - a >= min_flush and ids_list[b - 1] in flush_set)`).
      - Predictions `out[a : b]` use weights from BEFORE chunk `[a, b)` (depending only on `ids_list[:a+1]`).
      - Update after `[a, b)` uses targets `ids_list[a+1 : b+1]` (max index `b`), affecting ONLY `out[b:]`.
      - For any perturbation at `cut`:
          * If `cut >= b`, `ids_list[:b]` is unchanged so `b` and `out[a:b]` are bit-identical.
          * If `a < cut < b`, `out[a:cut]` depends only on weights at `a` (`<= a < cut`) and causal inputs `[:cut]`,
            and even if perturbation triggers an earlier flush at `cut + 1`, `out[:cut]` is strictly unaffected.
    """
    T = len(ids_list)
    if T == 0:
        return []
    cmax = max(32, int(chunk_max))
    mfl = max(16, int(min_flush))
    fset = set(int(x) for x in flush_ids if x is not None and int(x) >= 0) if flush_ids else set()

    sched = []
    a = 0
    while a < T:
        b_lim = min(a + cmax, T)
        b = b_lim
        if fset and b_lim < T:
            scan_lo = a + mfl - 1
            for j in range(scan_lo, b_lim):
                if int(ids_list[j]) in fset:
                    b = j + 1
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
        eff_gate = min(1.0, w_sum / float(max(1, m)))
        do_upd = w_sum > 1e-6
        sched.append((a, b, has_rst, rst_pos, eff_gate, do_upd))
        a = b
    return sched


def _complex_parallel_scan(xr: torch.Tensor, xi: torch.Tensor, ar: torch.Tensor, ai: torch.Tensor, dk: torch.Tensor, sr_prev: torch.Tensor, si_prev: torch.Tensor):
    """Exact O(log C) associative parallel scan for complex recurrence:
        s[t] = (ar + i*ai) * s[t-1] + (xr[t] + i*xi[t])  if dk[t] else (xr[t] + i*xi[t])
    Shapes: xr, xi `[C, H_h, 16]`; ar, ai `[H_h, 16]`; dk `[C]` bool; sr_prev, si_prev `[H_h, 16]`.
    Returns `(sr, si)` of shape `[C, H_h, 16]`, matching sequential recurrence to `< 1e-6`.
    """
    C = xr.shape[0]
    if C == 0:
        return xr, xi
    dk_f = dk.to(xr.dtype).view(C, 1, 1)
    A_r = ar.unsqueeze(0) * dk_f
    A_i = ai.unsqueeze(0) * dk_f
    X_r = xr.clone()
    X_i = xi.clone()
    # Inject carry from previous chunk at t = 0 if dk[0] is True
    X_r[0] = X_r[0] + (A_r[0] * sr_prev - A_i[0] * si_prev)
    X_i[0] = X_i[0] + (A_i[0] * sr_prev + A_r[0] * si_prev)

    stride = 1
    while stride < C:
        # Combine (A_hi, X_hi) with (A_lo, X_lo):
        # X_new = X_hi + A_hi * X_lo; A_new = A_hi * A_lo
        ar_hi = A_r[stride:]
        ai_hi = A_i[stride:]
        xr_lo = X_r[:-stride]
        xi_lo = X_i[:-stride]
        ar_lo = A_r[:-stride]
        ai_lo = A_i[:-stride]

        nx_r = X_r[stride:] + (ar_hi * xr_lo - ai_hi * xi_lo)
        nx_i = X_i[stride:] + (ai_hi * xr_lo + ar_hi * xi_lo)
        na_r = ar_hi * ar_lo - ai_hi * ai_lo
        na_i = ai_hi * ar_lo + ar_hi * ai_lo

        X_r = torch.cat([X_r[:stride], nx_r], dim=0)
        X_i = torch.cat([X_i[:stride], nx_i], dim=0)
        A_r = torch.cat([A_r[:stride], na_r], dim=0)
        A_i = torch.cat([A_i[:stride], na_i], dim=0)
        stride <<= 1
    return X_r, X_i


def _apply_holo_chunk(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    ss_gain,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    state: dict,
    is_first_chunk: bool,
):
    """Exact chunked Holo-PPM* + AtomBridge with carried state `(sqr, sqi, skr, ski, yk_last)`."""
    C, H, _ = qf.shape
    q_sz = H // 4
    H_holo = H - q_sz
    has_ss = (ss_gain is not None) and (lp_c is not None)

    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp_c.view(C, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]

    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    sqr, sqi = _complex_parallel_scan(
        xq[:, :, :16], xq[:, :, 16:], ar, ai, dk_c, state["sqr"], state["sqi"]
    )
    skr, ski = _complex_parallel_scan(
        xk[:, :, :16], xk[:, :, 16:], ar, ai, dk_c, state["skr"], state["ski"]
    )

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp_c.view(C, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K with chunk-boundary carry `yk_last`
    v1 = dk_c.clone()
    if is_first_chunk:
        v1[0] = False
    yk_prev = torch.cat([state["yk_last"].unsqueeze(0), yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(C, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    new_state = {
        "sqr": sqr[-1].detach(),
        "sqi": sqi[-1].detach(),
        "skr": skr[-1].detach(),
        "ski": ski[-1].detach(),
        "yk_last": yk[-1].detach(),
    }
    q_out = torch.cat([
        torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1),
        torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1),
    ], dim=1)
    k_out = torch.cat([
        torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1),
        torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1),
    ], dim=1)
    return q_out, k_out, new_state


def _kv_chunk_attn(q_c, k_ctx, v_ctx, a: int, b: int, k_lo: int, doc_id: torch.Tensor, window: int):
    """Exact causal + sliding-window + doc-masked attention for chunk `[a, b)` against `[k_lo, b)`.
    Uses FA3 single-doc fast path on H100 when `[k_lo, b)` is within a single document, else exact SDPA mask.
    """
    C = b - a
    K_len = b - k_lo
    enable_gqa = q_c.shape[1] != k_ctx.shape[1]
    single_doc = bool((doc_id[k_lo] == doc_id[b - 1]).item())

    if q_c.is_cuda and single_doc:
        fa3, glob_ok, win_ok = M.get_fa3_caps(q_c.shape[1], k_ctx.shape[1], q_c.shape[2])
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_func(q_c.unsqueeze(0), k_ctx.unsqueeze(0), v_ctx.unsqueeze(0), causal=True)
                return (o[0] if isinstance(o, tuple) else o).squeeze(0)
            if window > 0 and win_ok:
                o = fa3.flash_attn_func(
                    q_c.unsqueeze(0), k_ctx.unsqueeze(0), v_ctx.unsqueeze(0),
                    causal=True, window_size=(window, 0),
                )
                return (o[0] if isinstance(o, tuple) else o).squeeze(0)

    q_idx = torch.arange(a, b, device=q_c.device)
    k_idx = torch.arange(k_lo, b, device=q_c.device)
    mask = k_idx[None, :] <= q_idx[:, None]
    if window > 0:
        mask = mask & ((q_idx[:, None] - k_idx[None, :]) <= window)
    if not single_doc:
        mask = mask & (doc_id[a:b, None] == doc_id[None, k_lo:b])

    qi = q_c.transpose(0, 1).unsqueeze(0)
    ki = k_ctx.transpose(0, 1).unsqueeze(0)
    vi = v_ctx.transpose(0, 1).unsqueeze(0)
    if not q_c.is_cuda:
        yi = F.scaled_dot_product_attention(qi.float(), ki.float(), vi.float(), attn_mask=mask, enable_gqa=enable_gqa)
        return yi.squeeze(0).transpose(0, 1).to(q_c.dtype)
    yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return yi.squeeze(0).transpose(0, 1).to(q_c.dtype)


def _apply_trust_region_step(
    cur_params: list,
    base_params: list,
    p0_norms: list,
    p0_rms: list,
    g_refs: list,
    etas: list,
    lam: float,
    max_drift: float,
    eff_gate: float,
    head_row_scale: torch.Tensor = None,
):
    """Prior-anchored, global-RMS-preconditioned Frobenius trust-region step (zero rare-row spikes)."""
    with torch.no_grad():
        dec_keep = max(0.0, 1.0 - lam * eff_gate)
        for idx, (p, p0, pn, prms, gref, eta) in enumerate(
            zip(cur_params, base_params, p0_norms, p0_rms, g_refs, etas)
        ):
            if p.grad is None or eta <= 0.0:
                continue
            g = p.grad.float()
            if idx == len(cur_params) - 1 and head_row_scale is not None:
                # Bounded <= 1.0 damping on high-frequency rows only; NEVER amplifies rare rows
                g = g * head_row_scale[:, None]
            g_rms_cur = torch.sqrt((g * g).mean().clamp_min(1e-20))
            denom = math.sqrt(gref * gref + float(g_rms_cur.item()) ** 2 + 1e-12)
            # Decay toward base prior p0
            p.sub_(p0).mul_(dec_keep).add_(p0)
            # Bounded step: ||step||_F <= (eta * eff_gate) * ||p0||_F
            p.add_(g, alpha=-(eta * eff_gate * prms / denom))
            # Hard Frobenius trust-region clamp
            if max_drift > 0.0:
                delta = p - p0
                dn = float(delta.norm().item())
                lim = max_drift * pn
                if dn > lim and dn > 1e-12:
                    p.copy_(p0 + delta * (lim / dn))
            p.grad = None


def _reset_params_to_base(cur_params: list, base_params: list):
    with torch.no_grad():
        for p, p0 in zip(cur_params, base_params):
            p.copy_(p0)
            p.grad = None


def run_last_mlp_ttt(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk: torch.Tensor,
    cu: torch.Tensor,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    ids_list,
    ttt_cfg: dict,
    g_ref_map: dict = None,
    head_row_scale: torch.Tensor = None,
    flush_ids=None,
    return_static_h: bool = False,
    return_mid: bool = False,
):
    """Zero-KV-recompute Last-Layer SwiGLU + `lm_head` Causal Dynamic Evaluation.
    Returns `(h_out, logits)`, or `(h_out, logits, h_static)` if `return_static_h=True`,
    or `(h_out, logits, h_static, h_mid)` if `return_mid=True`.
    Strictly stateless and causal (`max_diff == 0.0`), and exact for both `use_engram=False` and `use_engram=True`.
    """
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    dev = ids_1d.device

    with torch.no_grad():
        if return_mid:
            x_mid, h_mlp, e_sum, h_mid_trunk = model.hidden_pre_last_mlp(
                ids_1d, cos, sin, dk, cu, max(1, T), log_pos=log_pos, sink_local=sink_local, return_mid=True,
            )
        else:
            x_mid, h_mlp, e_sum = model.hidden_pre_last_mlp(
                ids_1d, cos, sin, dk, cu, max(1, T), log_pos=log_pos, sink_local=sink_local,
            )
            h_mid_trunk = None
    dt = x_mid.dtype
    last_blk = model.layers[-1]
    eps = float(last_blk.eps)
    post_ln = last_blk.post_mlp_layernorm.detach().float()
    final_ln = model.norm.detach().float()

    chunk_max = max(64, int(ttt_cfg.get("chunk", 256)))
    min_flush = int(ttt_cfg.get("min_flush", 48))
    eta_mlp = float(ttt_cfg.get("eta_mlp", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    lam = float(ttt_cfg.get("decay", 0.04))
    max_drift = float(ttt_cfg.get("max_drift", 0.04))
    min_w_denom = float(ttt_cfg.get("min_w_denom", 32.0))
    use_flush = bool(ttt_cfg.get("flush_calls", True))

    gmap = g_ref_map or {}
    li = len(model.layers) - 1
    base_wg = last_blk.w_gate.weight.detach().float()
    base_wu = last_blk.w_up.weight.detach().float()
    base_wd = last_blk.w_down.weight.detach().float()
    base_wh = model.lm_head.weight.detach().float()

    h_static = None
    prev_tf32 = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        if return_static_h and eta_mlp > 0.0:
            with torch.no_grad():
                hm_f = h_mlp.float()
                g0 = F.linear(hm_f, base_wg)
                u0 = F.linear(hm_f, base_wu)
                o0 = F.linear(F.silu(g0) * u0, base_wd)
                x0_out = x_mid.float() + F.rms_norm(o0, (D,), weight=post_ln, eps=eps)
                h_static = F.rms_norm(x0_out, (D,), weight=final_ln, eps=eps).to(dt)
                if e_sum is not None:
                    h_static = model._apply_engram_late(h_static, e_sum, dt)

        p_wg = base_wg.clone().requires_grad_(eta_mlp > 0.0)
        p_wu = base_wu.clone().requires_grad_(eta_mlp > 0.0)
        p_wd = base_wd.clone().requires_grad_(eta_mlp > 0.0)
        p_wh = base_wh.clone().requires_grad_(eta_head > 0.0)

        cur_params = [p_wg, p_wu, p_wd, p_wh]
        base_params = [base_wg, base_wu, base_wd, base_wh]
        p0_norms = [max(1e-8, float(p.norm().item())) for p in base_params]
        p0_rms = [pn / math.sqrt(float(p.numel())) for pn, p in zip(p0_norms, base_params)]
        g_refs = [
            float(gmap.get(f"l{li}.w_gate", 1e-4)),
            float(gmap.get(f"l{li}.w_up", 1e-4)),
            float(gmap.get(f"l{li}.w_down", 1e-4)),
            float(gmap.get("lm_head", 1e-4)),
        ]
        etas = [eta_mlp, eta_mlp, eta_mlp, eta_head]

        sched = precompute_causal_chunks(
            ids_list, w_np, reset_np, chunk_max,
            flush_ids=(flush_ids if use_flush else None), min_flush=min_flush,
        )
        out_h = torch.empty((T, D), dtype=dt, device=dev)
        out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)

        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            xm_c = x_mid[a:b].float()
            hm_c = h_mlp[a:b].float()
            need_grad = (b < T) and do_upd and ((eta_mlp > 0.0) or (eta_head > 0.0)) and (not has_rst or rst_pos < (b - a))
            with torch.set_grad_enabled(need_grad):
                g_c = F.linear(hm_c, p_wg)
                u_c = F.linear(hm_c, p_wu)
                act = F.silu(g_c) * u_c
                o_mlp = F.linear(act, p_wd)
                x_out = xm_c + F.rms_norm(o_mlp, (D,), weight=post_ln, eps=eps)
                h_out_f = F.rms_norm(x_out, (D,), weight=final_ln, eps=eps)
                if e_sum is not None:
                    h_out_f = model._apply_engram_late(h_out_f.to(dt), e_sum[a:b], dt).float()
                logits_c = F.linear(h_out_f, p_wh)

                out_h[a:b] = h_out_f.detach().to(dt)
                out_logits[a:b] = logits_c.detach()

                if b < T:
                    if has_rst:
                        _reset_params_to_base(cur_params, base_params)
                        # If tokens exist strictly after reset inside this chunk, compute post-reset loss from base weights
                        if do_upd and rst_pos < (b - a) and ((eta_mlp > 0.0) or (eta_head > 0.0)):
                            xm_p = x_mid[a + rst_pos : b].float()
                            hm_p = h_mlp[a + rst_pos : b].float()
                            g_p = F.linear(hm_p, p_wg)
                            u_p = F.linear(hm_p, p_wu)
                            act_p = F.silu(g_p) * u_p
                            o_p = F.linear(act_p, p_wd)
                            x_p = xm_p + F.rms_norm(o_p, (D,), weight=post_ln, eps=eps)
                            h_p_f = F.rms_norm(x_p, (D,), weight=final_ln, eps=eps)
                            if e_sum is not None:
                                h_p_f = model._apply_engram_late(h_p_f.to(dt), e_sum[a + rst_pos : b], dt).float()
                            lg_p = F.linear(h_p_f, p_wh)
                            tgt_p = ids_1d[a + rst_pos + 1 : b + 1]
                            wc_p = w_tgt[a + rst_pos + 1 : b + 1]
                            denom_w = wc_p.sum().clamp_min(min_w_denom)
                            loss = (F.cross_entropy(lg_p, tgt_p, reduction="none") * wc_p).sum() / denom_w
                            loss.backward()
                            _apply_trust_region_step(
                                cur_params, base_params, p0_norms, p0_rms, g_refs, etas,
                                lam, max_drift, eff_gate, head_row_scale=head_row_scale,
                            )
                    elif need_grad:
                        tgt_c = ids_1d[a + 1 : b + 1]
                        wc = w_tgt[a + 1 : b + 1]
                        denom_w = wc.sum().clamp_min(max(min_w_denom, 0.25 * (b - a)))
                        loss = (F.cross_entropy(logits_c, tgt_c, reduction="none") * wc).sum() / denom_w
                        loss.backward()
                        _apply_trust_region_step(
                            cur_params, base_params, p0_norms, p0_rms, g_refs, etas,
                            lam, max_drift, eff_gate, head_row_scale=head_row_scale,
                        )
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    if return_mid:
        return out_h, out_logits, (h_static if h_static is not None else out_h), h_mid_trunk
    if return_static_h:
        return out_h, out_logits, (h_static if h_static is not None else out_h)
    return out_h, out_logits


def run_topk_kv_ttt(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk: torch.Tensor,
    cu: torch.Tensor,
    log_pos: torch.Tensor,
    sink_local: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    ids_list,
    ttt_cfg: dict,
    g_ref_map: dict = None,
    head_row_scale: torch.Tensor = None,
    flush_ids=None,
    return_static_h: bool = False,
    return_mid: bool = False,
):
    """Exact KV-Cached + Parallel-Scan Holo-PPM* Top-K Layer Causal Dynamic Evaluation.
    Freezes layers `0..L-K-1` AND keeps `w_u, w_v, w_q, w_k, w_ve` frozen inside top-K layers
    while adapting `{w_o, w_gate, w_up, w_down}` (layers `L-K..L-1`) + `lm_head`.
    Returns `(h_out [T, D] dt, logits [T, V] float32)`. Strictly stateless and causal (`max_diff == 0.0`).
    """
    L = len(model.layers)
    K = max(1, min(L // 2, int(ttt_cfg.get("top_k", 3))))
    stop_layer = L - K
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    dev = ids_1d.device

    with torch.no_grad():
        x_pref, x0, skips_rem, e_sum = model.hidden_prefix(
            ids_1d, cos, sin, dk, cu, max(1, T), stop_layer=stop_layer,
            log_pos=log_pos, sink_local=sink_local,
        )
        dk_flat, lp_flat, sink_global, sink_loc = model._resolve_aux_masks(ids_1d, dk, log_pos, sink_local)
        dt = x_pref.dtype
        doc_id = torch.cumsum((~dk_flat).to(torch.long), dim=0)

        # Pop skips in exact order matching layers[stop_layer .. L-1]
        layer_skips = []
        sk_stack = list(skips_rem)
        for li in range(stop_layer, L):
            blk = model.layers[li]
            sk = sk_stack.pop() if (blk.use_skip and sk_stack) else None
            layer_skips.append(sk)

        # Precompute static VE projections for top-K layers (x0 & w_ve are frozen!)
        ve_static = [
            F.linear(x0, model.layers[li].w_ve.weight.detach().to(dt))
            for li in range(stop_layer, L)
        ]

        # Preallocate KV caches & Holo-PPM* carry states per top-K layer
        K_bufs = []
        V_bufs = []
        holo_states = []
        for li in range(stop_layer, L):
            blk = model.layers[li]
            K_bufs.append(torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev))
            V_bufs.append(torch.empty((T, blk.KV, blk.hd), dtype=dt, device=dev))
            if blk.use_holo:
                H_h = blk.H - (blk.H // 4)
                holo_states.append({
                    "sqr": torch.zeros((H_h, 16), dtype=torch.float32, device=dev),
                    "sqi": torch.zeros((H_h, 16), dtype=torch.float32, device=dev),
                    "skr": torch.zeros((H_h, 16), dtype=torch.float32, device=dev),
                    "ski": torch.zeros((H_h, 16), dtype=torch.float32, device=dev),
                    "yk_last": torch.zeros((H_h, 32), dtype=torch.float32, device=dev),
                })
            else:
                holo_states.append(None)

    chunk_max = max(64, int(ttt_cfg.get("chunk", 512)))
    min_flush = int(ttt_cfg.get("min_flush", 64))
    eta_trunk = float(ttt_cfg.get("eta_trunk", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    lam = float(ttt_cfg.get("decay", 0.04))
    max_drift = float(ttt_cfg.get("max_drift", 0.04))
    min_w_denom = float(ttt_cfg.get("min_w_denom", 32.0))
    use_flush = bool(ttt_cfg.get("flush_calls", True))

    gmap = g_ref_map or {}
    cur_params, base_params, g_refs, etas = [], [], [], []
    layer_param_refs = []
    for k_i, li in enumerate(range(stop_layer, L)):
        blk = model.layers[li]
        p_wo = blk.w_o.weight.detach().float().clone().requires_grad_(eta_trunk > 0.0)
        b_wo = blk.w_o.weight.detach().float()
        cur_params.append(p_wo); base_params.append(b_wo)
        g_refs.append(float(gmap.get(f"l{li}.w_o", 1e-4))); etas.append(eta_trunk)
        if blk.mlp_dim > 0:
            p_wg = blk.w_gate.weight.detach().float().clone().requires_grad_(eta_trunk > 0.0)
            p_wu = blk.w_up.weight.detach().float().clone().requires_grad_(eta_trunk > 0.0)
            p_wd = blk.w_down.weight.detach().float().clone().requires_grad_(eta_trunk > 0.0)
            cur_params.extend([p_wg, p_wu, p_wd])
            base_params.extend([blk.w_gate.weight.detach().float(), blk.w_up.weight.detach().float(), blk.w_down.weight.detach().float()])
            g_refs.extend([
                float(gmap.get(f"l{li}.w_gate", 1e-4)),
                float(gmap.get(f"l{li}.w_up", 1e-4)),
                float(gmap.get(f"l{li}.w_down", 1e-4)),
            ])
            etas.extend([eta_trunk, eta_trunk, eta_trunk])
            layer_param_refs.append((p_wo, p_wg, p_wu, p_wd))
        else:
            layer_param_refs.append((p_wo, None, None, None))

    b_wh = model.lm_head.weight.detach().float()
    p_wh = b_wh.clone().requires_grad_(eta_head > 0.0)
    cur_params.append(p_wh); base_params.append(b_wh)
    g_refs.append(float(gmap.get("lm_head", 1e-4))); etas.append(eta_head)

    p0_norms = [max(1e-8, float(p.norm().item())) for p in base_params]
    p0_rms = [pn / math.sqrt(float(p.numel())) for pn, p in zip(p0_norms, base_params)]
    final_ln = model.norm.detach().float()
    final_eps = float(model.c["eps"])

    sched = precompute_causal_chunks(
        ids_list, w_np, reset_np, chunk_max,
        flush_ids=(flush_ids if use_flush else None), min_flush=min_flush,
    )
    out_h = torch.empty((T, D), dtype=dt, device=dev)
    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)

    def _forward_chunk(a: int, b: int, update_cache: bool, need_grad: bool):
        C = b - a
        x_c = x_pref[a:b]
        x0_c = x0[a:b]
        cos_c = cos[a:b]
        sin_c = sin[a:b]
        dk_c = dk_flat[a:b]
        lp_c = lp_flat[a:b]
        is_first = (a == 0)

        with torch.set_grad_enabled(need_grad):
            for k_i, li in enumerate(range(stop_layer, L)):
                blk = model.layers[li]
                sk_c = layer_skips[k_i][a:b] if layer_skips[k_i] is not None else None
                ve_c = ve_static[k_i][a:b]
                p_wo, p_wg, p_wu, p_wd = layer_param_refs[k_i]

                x_in = x_c * blk.resid_scale.detach().to(dt) + x0_c * blk.x0_scale.detach().to(dt)
                if sk_c is not None:
                    x_in = x_in + sk_c * blk.skip_scale.detach().to(dt)
                h = F.rms_norm(x_in.float(), (D,), weight=blk.input_layernorm.detach().float(), eps=blk.eps).to(dt)

                u = F.silu(F.linear(h, blk.w_u.weight.detach().to(dt)))
                v_raw = F.linear(h, blk.w_v.weight.detach().to(dt))
                q_raw = F.linear(h, blk.w_q.weight.detach().to(dt))
                k_raw = F.linear(h, blk.w_k.weight.detach().to(dt))

                sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.detach().view(blk.KV, blk.veg_dim)))
                g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
                if blk.use_lexmix_v:
                    g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
                    v_c = (g_vr * v_raw.view(C, blk.KV, blk.hd) + g_ve * ve_c.view(C, blk.KV, blk.hd)).contiguous()
                else:
                    v_c = (v_raw.view(C, blk.KV, blk.hd) + g_ve * ve_c.view(C, blk.KV, blk.hd)).contiguous()

                qf = F.rms_norm(q_raw.view(C, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.detach().view(1, blk.H, blk.hd)
                kf = F.rms_norm(k_raw.view(C, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.detach().view(1, blk.KV, blk.hd)
                if blk.ss_gain is not None:
                    ss_sc = 1.0 + lp_c.view(C, 1, 1) * blk.ss_gain.detach().view(1, blk.H, 1).float()
                    qf = torch.cat([qf[:, :, :32] * ss_sc, qf[:, :, 32:]], dim=-1) if blk.use_holo else (qf * ss_sc)
                qf = M.apply_partial_rope_f32(qf, cos_c, sin_c, blk.r_dim)
                kf = M.apply_partial_rope_f32(kf, cos_c, sin_c, blk.r_dim)

                if blk.rec_lin is not None and blk.rec_log is not None and blk.r_dim == 32:
                    t_lin = (torch.exp(lp_c.float()) - 1.0) * (16.0 / 65536.0)
                    t_log = lp_c.float() * (1.0 / 8.31801025)
                    qf = qf.clone(); kf = kf.clone()
                    qf[:, :, 15] = 8.0 * blk.rec_lin.detach().float().view(1, blk.H)
                    qf[:, :, 31] = 8.0 * blk.rec_log.detach().float().view(1, blk.H)
                    kf[:, :, 15] = t_lin.view(C, 1)
                    kf[:, :, 31] = t_log.view(C, 1)

                if blk.use_holo:
                    qf, kf, new_st = _apply_holo_chunk(
                        qf, kf, ve_c.view(C, blk.KV, blk.hd).float(), dk_c, lp_c,
                        blk.ss_gain.detach() if blk.ss_gain is not None else None,
                        blk.holo_logit.detach(), blk.holo_scale_q.detach(), blk.holo_scale_k.detach(),
                        blk.atom_q.detach(), blk.atom_k.detach(), holo_states[k_i], is_first,
                    )
                    if update_cache:
                        holo_states[k_i] = new_st
                elif blk.do_shift and blk.r_dim < blk.hd and C > 0:
                    k_hi = kf[:, :, blk.r_dim:]
                    prev_hi = holo_states[k_i] if (holo_states[k_i] is not None and not is_first) else torch.zeros_like(k_hi[:1])
                    k_prev = torch.cat([prev_hi, k_hi[:-1]], dim=0) if C > 1 else prev_hi
                    k_sh = torch.where(dk_c.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
                    if update_cache:
                        holo_states[k_i] = k_hi[-1:].detach()
                    kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)

                q_c = qf.to(dt).contiguous()
                k_c = kf.to(dt).contiguous()

                if update_cache:
                    K_bufs[k_i][a:b].copy_(k_c.detach())
                    V_bufs[k_i][a:b].copy_(v_c.detach())

                k_lo = max(0, a - blk.window) if blk.window > 0 else 0
                if a > k_lo:
                    k_ctx = torch.cat([K_bufs[k_i][k_lo:a], k_c], dim=0)
                    v_ctx = torch.cat([V_bufs[k_i][k_lo:a], v_c], dim=0)
                else:
                    k_ctx, v_ctx = k_c, v_c

                av_c = _kv_chunk_attn(q_c, k_ctx, v_ctx, a, b, k_lo, doc_id, blk.window)

                x_mid = M.gau_post(
                    x_c, u, av_c, v_c, blk.diag_beta.detach(), p_wo,
                    blk.post_gau_layernorm.detach().float(), blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                    blk.w_ctw0.detach() if blk.w_ctw0 is not None else None,
                    blk.b_ctw0.detach() if blk.b_ctw0 is not None else None,
                    blk.w_ctw1.detach() if blk.w_ctw1 is not None else None,
                    blk.b_ctw1.detach() if blk.b_ctw1 is not None else None,
                    blk.s_iso.detach() if blk.s_iso is not None else None,
                )
                if blk.mlp_dim > 0:
                    hm = F.rms_norm(x_mid.float(), (D,), weight=blk.mlp_layernorm.detach().float(), eps=blk.eps).to(dt)
                    act = (F.silu(F.linear(hm, p_wg.to(dt)).float()) * F.linear(hm, p_wu.to(dt)).float()).to(dt)
                    o_m = F.linear(act, p_wd.to(dt))
                    x_c = x_mid + F.rms_norm(o_m.float(), (D,), weight=blk.post_mlp_layernorm.detach().float(), eps=blk.eps).to(dt)
                else:
                    x_c = x_mid

            h_out = F.rms_norm(x_c.float(), (D,), weight=final_ln, eps=final_eps).to(dt)
            if e_sum is not None:
                h_out = model._apply_engram_late(h_out, e_sum[a:b], dt)
            logits_c = F.linear(h_out.float(), p_wh)
            return h_out, logits_c

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        need_grad = (b < T) and do_upd and ((eta_trunk > 0.0) or (eta_head > 0.0)) and (not has_rst)
        h_out, logits_c = _forward_chunk(a, b, update_cache=True, need_grad=need_grad)
        out_h[a:b] = h_out.detach()
        out_logits[a:b] = logits_c.detach()

        if b < T:
            if has_rst:
                _reset_params_to_base(cur_params, base_params)
            elif need_grad:
                with torch.enable_grad():
                    tgt_c = ids_1d[a + 1 : b + 1]
                    wc = w_tgt[a + 1 : b + 1]
                    denom_w = wc.sum().clamp_min(max(min_w_denom, 0.25 * (b - a)))
                    loss = (F.cross_entropy(logits_c, tgt_c, reduction="none") * wc).sum() / denom_w
                    loss.backward()
                _apply_trust_region_step(
                    cur_params, base_params, p0_norms, p0_rms, g_refs, etas,
                    lam, max_drift, eff_gate, head_row_scale=head_row_scale,
                )

    if return_mid:
        return out_h, out_logits, None, None
    if return_static_h:
        return out_h, out_logits, None
    return out_h, out_logits


def run_ttt(
    model, ids_1d, cos, sin, dk, cu, log_pos, sink_local, w_tgt, w_np, reset_np, ids_list, ttt_cfg,
    g_ref_map=None, head_row_scale=None, flush_ids=None, return_static_h: bool = False, return_mid: bool = False,
):
    mode = str(ttt_cfg.get("mode", "last_mlp"))
    if mode == "top_k":
        return run_topk_kv_ttt(
            model, ids_1d, cos, sin, dk, cu, log_pos, sink_local,
            w_tgt, w_np, reset_np, ids_list, ttt_cfg,
            g_ref_map=g_ref_map, head_row_scale=head_row_scale, flush_ids=flush_ids,
            return_static_h=return_static_h, return_mid=return_mid,
        )
    return run_last_mlp_ttt(
        model, ids_1d, cos, sin, dk, cu, log_pos, sink_local,
        w_tgt, w_np, reset_np, ids_list, ttt_cfg,
        g_ref_map=g_ref_map, head_row_scale=head_row_scale, flush_ids=flush_ids,
        return_static_h=return_static_h, return_mid=return_mid,
    )
