"""Full-Model Causal KV-Cached + Holo-State-Cached Boundary-Aligned Test-Time Training (Dynamic Evaluation).

Strictly causal (`causal_max_diff == 0.0`) and strictly stateless across `M.logits(ids)` calls:
- Restores saved parameters `W_0` via `torch._foreach_copy_` at the start of every call.
- Processes each sequence left-to-right in causal boundary-aligned chunks `[a, b)` (flushing
  immediately after `<tool_call>` when chunk >= `min_chunk`, or at `max_chunk`).
- Maintains detached per-layer KV caches `(K_cache, V_cache)` and exact recurrent `Holo-PPM*` /
  1-hop `KeyShift` boundary states so attention and holographic copy match full-sequence forward
  with `0` prefix recomputation (`1.0x` linear token complexity).
- Updates adapted weights (`embed`, trunk `layers[adapt_start:]`, `lm_head`) after scoring each
  chunk using causal role-weighted NLL (excluding future tokens `>= b`), training-time per-row
  RMS preconditioning (Krause et al., 2018), global norm clipping, and prior-anchored decay to `W_0`.
"""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F


def _holo_parallel_scan_chunk(
    xr: torch.Tensor,
    xi: torch.Tensor,
    dk: torch.Tensor,
    ar: torch.Tensor,
    ai: torch.Tensor,
    s0r: torch.Tensor,
    s0i: torch.Tensor,
):
    """Exact differentiable parallel-doubling complex recurrence scan over chunk length C.

    Computes for t = 0..C-1:
        s[t] = x[t] + (a * s[t-1] if dk[t] else 0), with s[-1] = s0.
    Shapes:
        xr, xi: [C, H_h, 16] float32
        dk:     [C] bool
        ar, ai: [1, H_h, 16] float32
        s0r, s0i: [H_h, 16] float32 (detached carried state from previous chunk)
    Returns:
        sr, si: [C, H_h, 16] float32, plus (sr[-1].detach(), si[-1].detach())
    """
    C = xr.shape[0]
    if C == 0:
        return xr, xi, s0r, s0i

    dk_f = dk.to(torch.float32).view(C, 1, 1)
    a_r = ar * dk_f
    a_i = ai * dk_f

    # Fold initial state s0 into t = 0 when dk[0] is True
    b0_r = xr[:1] + (a_r[:1] * s0r.unsqueeze(0) - a_i[:1] * s0i.unsqueeze(0))
    b0_i = xi[:1] + (a_i[:1] * s0r.unsqueeze(0) + a_r[:1] * s0i.unsqueeze(0))
    if C == 1:
        return b0_r, b0_i, b0_r[0].detach(), b0_i[0].detach()

    b_r = torch.cat([b0_r, xr[1:]], dim=0)
    b_i = torch.cat([b0_i, xi[1:]], dim=0)

    stride = 1
    while stride < C:
        ar_p = a_r[stride:]
        ai_p = a_i[stride:]
        br_prev = b_r[:-stride]
        bi_prev = b_i[:-stride]
        ar_prev = a_r[:-stride]
        ai_prev = a_i[:-stride]

        nb_r = b_r[stride:] + (ar_p * br_prev - ai_p * bi_prev)
        nb_i = b_i[stride:] + (ai_p * br_prev + ar_p * bi_prev)
        na_r = ar_p * ar_prev - ai_p * ai_prev
        na_i = ai_p * ar_prev + ar_p * ai_prev

        b_r = torch.cat([b_r[:stride], nb_r], dim=0)
        b_i = torch.cat([b_i[:stride], nb_i], dim=0)
        a_r = torch.cat([a_r[:stride], na_r], dim=0)
        a_i = torch.cat([a_i[:stride], na_i], dim=0)
        stride <<= 1

    return b_r, b_i, b_r[-1].detach(), b_i[-1].detach()


def _apply_holo_chunk(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain: torch.Tensor,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    state,
):
    """Exact differentiable chunked Spectral Negacyclic Holo-PPM* + AtomBridge with carried state."""
    C, H, _ = qf.shape
    if C == 0:
        return qf, kf, state
    q_sz = H // 4
    H_holo = H - q_sz
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(C).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(C, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    # Quarters 1..3: Spectral Negacyclic Holo-PPM*
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 1, 16), torch.sin(th).view(1, 1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(1, H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    if state is None:
        z16 = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
        sqr0 = sqi0 = skr0 = ski0 = z16
        prev_yk = torch.zeros((1, H_holo, 32), dtype=torch.float32, device=qf.device)
    else:
        sqr0, sqi0, skr0, ski0, prev_yk = state

    sqr, sqi, sqr_end, sqi_end = _holo_parallel_scan_chunk(
        xq[:, :, :16], xq[:, :, 16:], dk, ar, ai, sqr0, sqi0
    )
    skr, ski, skr_end, ski_end = _holo_parallel_scan_chunk(
        xk[:, :, :16], xk[:, :, 16:], dk, ar, ai, skr0, ski0
    )

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(C, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    yk_prev = torch.cat([prev_yk, yk[:-1]], dim=0)
    k_hi_out = torch.where(dk.view(C, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    new_state = (sqr_end, sqi_end, skr_end, ski_end, yk[-1:].detach())
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), new_state


def _chunk_kv_attn(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    dk_chunk: torch.Tensor,
    last_doc_start: int,
    chunk_start: int,
    window: int,
    fa3_fn=None,
    fa3_glob: bool = False,
    fa3_win: bool = False,
):
    """Exact KV-cached causal (+ sliding window + doc boundary) attention for chunk `[chunk_start, chunk_start + C)`.

    `k_cache, v_cache` hold detached keys/values for `[0, chunk_start)`.
    Returns `(av [C, H, hd], new_last_doc_start)`.
    """
    C, H, hd = q.shape
    KV = k_new.shape[1]
    dev = q.device

    # Identify any document restarts inside this chunk (dk_chunk[i] == False)
    # Note: at chunk_start == 0, dk_chunk[0] is always False (start of doc 0).
    resets = torch.nonzero(~dk_chunk, as_tuple=False).reshape(-1).tolist()
    if chunk_start == 0 and resets and resets[0] == 0:
        resets_mid = resets[1:]
        starts_new_doc_at_0 = True
    else:
        resets_mid = resets
        starts_new_doc_at_0 = (chunk_start == 0) or (len(resets) > 0 and resets[0] == 0)

    def _run_single_seg(q_s, k_prev, v_prev, k_s, v_s):
        lq = q_s.shape[0]
        if k_prev is not None and k_prev.shape[0] > 0:
            k_all = torch.cat([k_prev, k_s], dim=0)
            v_all = torch.cat([v_prev, v_s], dim=0)
        else:
            k_all = k_s
            v_all = v_s
        lk = k_all.shape[0]
        use_fa3 = (
            fa3_fn is not None
            and q_s.is_cuda
            and q_s.dtype in (torch.bfloat16, torch.float16)
            and ((window < 0 and fa3_glob) or (window > 0 and fa3_win))
        )
        if use_fa3:
            cu_q = torch.tensor([0, lq], dtype=torch.int32, device=dev)
            cu_k = torch.tensor([0, lk], dtype=torch.int32, device=dev)
            if window > 0:
                o = fa3_fn(q_s, k_all, v_all, cu_q, cu_k, lq, lk, causal=True, window_size=(window, 0))
            else:
                o = fa3_fn(q_s, k_all, v_all, cu_q, cu_k, lq, lk, causal=True)
            return o[0] if isinstance(o, tuple) else o

        # Exact SDPA fallback (CPU or non-FA3)
        l_prev = lk - lq
        qi = torch.arange(lq, device=dev)[:, None] + l_prev
        kj = torch.arange(lk, device=dev)[None, :]
        mask = kj <= qi
        if window > 0:
            mask = mask & ((qi - kj) <= window)
        qh = q_s.transpose(0, 1).unsqueeze(0)  # [1, H, lq, hd]
        kh = k_all.transpose(0, 1).unsqueeze(0)
        vh = v_all.transpose(0, 1).unsqueeze(0)
        if H != KV:
            rep = H // KV
            kh = kh.repeat_interleave(rep, dim=1)
            vh = vh.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
        return out.squeeze(0).transpose(0, 1).contiguous()

    # Fast path (99.99% of dev windows): no mid-chunk EOS
    if not resets_mid:
        cur_doc_start = chunk_start if starts_new_doc_at_0 else last_doc_start
        if cur_doc_start < chunk_start and k_cache is not None:
            k_lo = cur_doc_start
            if window > 0:
                k_lo = max(k_lo, chunk_start - window)
            k_prev = k_cache[k_lo:chunk_start]
            v_prev = v_cache[k_lo:chunk_start]
        else:
            k_prev = v_prev = None
        av = _run_single_seg(q, k_prev, v_prev, k_new, v_new)
        return av, cur_doc_start

    # Multi-document path (handles arbitrary EOS positions inside chunk)
    seg_bounds = sorted(set([0] + resets + [C]))
    out_parts = []
    cur_doc_start = last_doc_start
    for s0, s1 in zip(seg_bounds[:-1], seg_bounds[1:]):
        if s1 <= s0:
            continue
        is_reset = (s0 in resets) or (chunk_start + s0 == 0)
        if is_reset:
            cur_doc_start = chunk_start + s0
        if s0 == 0 and (not is_reset) and cur_doc_start < chunk_start and k_cache is not None:
            k_lo = cur_doc_start
            if window > 0:
                k_lo = max(k_lo, chunk_start - window)
            k_prev = k_cache[k_lo:chunk_start]
            v_prev = v_cache[k_lo:chunk_start]
        else:
            k_prev = v_prev = None
        out_parts.append(_run_single_seg(q[s0:s1], k_prev, v_prev, k_new[s0:s1], v_new[s0:s1]))
    return torch.cat(out_parts, dim=0), cur_doc_start


def forward_mhbau_chunk(
    model,
    ids_chunk: torch.Tensor,
    cos_chunk: torch.Tensor,
    sin_chunk: torch.Tensor,
    dk_chunk: torch.Tensor,
    lp_chunk: torch.Tensor,
    sink_local_chunk: torch.Tensor,
    sink_global_chunk: torch.Tensor,
    chunk_start: int,
    last_doc_start: int,
    kv_caches: list,
    holo_states: list,
    shift_states: list,
    adapt_start_layer: int,
    fa3_fn,
    fa3_glob: bool,
    fa3_win: bool,
    apply_partial_rope_f32_fn,
    gau_post_fn,
    prefix_x: torch.Tensor = None,
    prefix_x0: torch.Tensor = None,
    prefix_skips: dict = None,
    start_layer: int = 0,
):
    """Exact KV-cached + Holo-state-cached forward pass of `MHGAU` on chunk `[chunk_start, chunk_start + C)`.

    When `prefix_x is not None` and `start_layer > 0`, skips frozen prefix layers `0 .. start_layer - 1`
    (already computed in one full-sequence Triton+FA3 pass via `model.hidden_prefix`), giving ~10-20x speedup
    for top-K-layer TTT while remaining numerically identical and strictly causal.
    Returns `(h_chunk [C, D], new_last_doc_start)`.
    """
    L = len(model.layers)
    n_enc = L // 2
    C = ids_chunk.shape[0]
    dt = torch.bfloat16 if ids_chunk.is_cuda else torch.float32
    eps = model.c["eps"]
    start_layer = max(0, min(L, int(start_layer)))

    if prefix_x is not None and start_layer > 0:
        x = prefix_x.to(dt)
        x0 = prefix_x0.to(dt)
        if start_layer == L:
            return x, last_doc_start
        skips = None
        dyn_skips = dict(prefix_skips) if prefix_skips is not None else {}
    else:
        start_layer = 0
        with torch.set_grad_enabled(adapt_start_layer == 0):
            raw = model.embed(ids_chunk).to(dt)
            x0 = F.rms_norm(raw.float(), (raw.shape[-1],), weight=model.emb_norm, eps=eps).to(dt)
        if adapt_start_layer > 0:
            raw = raw.detach()
            x0 = x0.detach()
        x = raw
        skips = []
        dyn_skips = None

    new_last_doc_start = last_doc_start

    for i in range(start_layer, L):
        blk = model.layers[i]
        grad_on = (i >= adapt_start_layer)
        if skips is None:
            sk = dyn_skips.get(i, None) if blk.use_skip else None
            if sk is not None:
                sk = sk.to(dt)
        else:
            sk = skips.pop() if (blk.use_skip and skips) else None
        if not grad_on and sk is not None:
            sk = sk.detach()
        sink_mask = sink_global_chunk if blk.window < 0 else sink_local_chunk

        with torch.set_grad_enabled(grad_on):
            x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
            if sk is not None:
                x_in = x_in + sk * blk.skip_scale.to(dt)
            h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=eps).to(dt)

            u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
            v_raw = F.linear(h, blk.w_v.weight.to(dt))
            q_raw = F.linear(h, blk.w_q.weight.to(dt))
            k_raw = F.linear(h, blk.w_k.weight.to(dt))
            ve = F.linear(x0, blk.w_ve.weight.to(dt))

            sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
            g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
            if blk.use_lexmix_v:
                g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
                v = (g_vr * v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()
            else:
                v = (v_raw.view(C, blk.KV, blk.hd) + g_ve * ve.view(C, blk.KV, blk.hd)).contiguous()

            qf = F.rms_norm(q_raw.view(C, blk.H, blk.hd).float(), (blk.hd,), eps=eps) * blk.q_norm.view(1, blk.H, blk.hd)
            kf = F.rms_norm(k_raw.view(C, blk.KV, blk.hd).float(), (blk.hd,), eps=eps) * blk.k_norm.view(1, blk.KV, blk.hd)

            has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
            if blk.ss_gain is not None and lp_chunk is not None:
                ss_scale = 1.0 + lp_chunk.view(C, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
                if has_holo:
                    qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
                else:
                    qf = qf * ss_scale

            qf = apply_partial_rope_f32_fn(qf, cos_chunk, sin_chunk, blk.r_dim)
            kf = apply_partial_rope_f32_fn(kf, cos_chunk, sin_chunk, blk.r_dim)

            has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp_chunk is not None) and (blk.r_dim == 32) and (C > 0)
            if has_rec:
                lp_1d = lp_chunk.reshape(C).float()
                t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
                t_log = lp_1d * (1.0 / 8.31801025)
                qf = qf.clone()
                kf = kf.clone()
                qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
                qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
                kf[:, :, 15] = t_lin.view(C, 1)
                kf[:, :, 31] = t_log.view(C, 1)

            if has_holo:
                qf, kf, holo_states[i] = _apply_holo_chunk(
                    qf, kf, ve.view(C, blk.KV, blk.hd).float(), dk_chunk,
                    lp_chunk, blk.ss_gain, blk.holo_logit,
                    blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
                    holo_states[i],
                )
            elif blk.do_shift and blk.r_dim < blk.hd and C > 0:
                k_hi = kf[:, :, blk.r_dim:]
                prev_k = shift_states[i]
                if prev_k is None:
                    prev_k = torch.zeros_like(k_hi[:1])
                k_prev = torch.cat([prev_k, k_hi[:-1]], dim=0)
                k_sh = torch.where(dk_chunk.view(C, 1, 1), k_prev, torch.zeros_like(k_hi))
                shift_states[i] = k_hi[-1:].detach()
                kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)

            q_out = qf.to(dt).contiguous()
            if blk.k_sink is not None and sink_mask is not None and C > 0:
                sm = sink_mask.view(C, 1, 1)
                ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(C, blk.KV, blk.hd)
                if has_rec:
                    ks_f = ks_f.clone()
                    ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(C, 1)
                    ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(C, 1)
                k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
                v = torch.where(sm, torch.zeros_like(v), v).contiguous()
            else:
                k_out = kf.to(dt).contiguous()

            kc, vc = kv_caches[i]
            k_hist = kc[:chunk_start] if (kc is not None and chunk_start > 0) else None
            v_hist = vc[:chunk_start] if (vc is not None and chunk_start > 0) else None
            av, cur_doc_start = _chunk_kv_attn(
                q_out, k_out, v, k_hist, v_hist, dk_chunk,
                last_doc_start, chunk_start, blk.window,
                fa3_fn=fa3_fn, fa3_glob=fa3_glob, fa3_win=fa3_win,
            )
            if i == start_layer:
                new_last_doc_start = cur_doc_start

            # Write detached K, V into preallocated cache slice (zero O(T^2/C) reallocation!)
            k_det = k_out.detach()
            v_det = v.detach()
            if kc is not None:
                kc[chunk_start : chunk_start + C].copy_(k_det)
                vc[chunk_start : chunk_start + C].copy_(v_det)
            else:
                kv_caches[i] = (k_det, v_det)

            x = gau_post_fn(
                x, u, av, v, blk.diag_beta, blk.w_o.weight,
                blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, eps,
                blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
            )

        if not grad_on:
            x = x.detach()
        if i < n_enc:
            if skips is not None:
                skips.append(x)
            else:
                dyn_skips[L - 1 - i] = x

    h_out = F.rms_norm(x.float(), (x.shape[-1],), weight=model.norm, eps=eps).to(dt)
    return h_out, new_last_doc_start


def build_causal_ttt_schedule(ids_list, role_tbl: dict, ttt_cfg: dict):
    """Strictly causal left-to-right token role weight & boundary-aligned chunk split builder.

    Chunk boundaries depend ONLY on tokens <= t, so perturbing ids[cut:] NEVER alters any
    chunk boundary < cut or any gradient step < cut (`causal_max_diff == 0.0`).
    Returns:
        weights_np: float32 [T] weight for predicting token ids[t] from ids[:t] (used at pos t-1)
        chunks: list of `(a, b)` intervals partitioning `[0, T)`.
    """
    T = len(ids_list)
    if T == 0:
        return np.zeros(0, dtype=np.float32), []

    pb = role_tbl["pb"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    eos_id = role_tbl["eos_id"]
    bos_id = role_tbl["bos_id"]
    specials = role_tbl["specials"]
    tc_open_id = role_tbl.get("tc_open_id", None)
    think_close_id = role_tbl.get("think_close_id", None)

    w_sys = float(ttt_cfg.get("w_sys", 0.0))
    w_user = float(ttt_cfg.get("w_user", 0.5))
    w_tool = float(ttt_cfg.get("w_tool", 0.8))
    w_think = float(ttt_cfg.get("w_think", 0.7))
    w_reply = float(ttt_cfg.get("w_reply", 0.5))
    w_tc_shell = float(ttt_cfg.get("w_tc_shell", 0.5))
    w_args = float(ttt_cfg.get("w_args", 2.0))
    max_chunk = int(ttt_cfg.get("max_chunk", 1024))
    min_chunk = int(ttt_cfg.get("min_chunk", 64))
    align_tc = bool(ttt_cfg.get("align_tool_call", True))

    weights = np.zeros(T, dtype=np.float32)
    chunks = []
    c_start = 0

    # Causal turn-state machine (depends strictly on ids[0..t])
    role = 2  # default user/unknown
    in_hdr = False
    hdr_buf = bytearray()
    in_think = False
    in_tc = False
    in_args = False
    tail_buf = bytearray()

    for t in range(T):
        tid = int(ids_list[t])
        # Assign weight for predicting ids[t] based on state AFTER seeing ids[0..t-1]
        if tid == eos_id or (bos_id is not None and tid == bos_id):
            weights[t] = 0.0
        elif role == 1:  # system
            weights[t] = w_sys
        elif role == 2:  # user
            weights[t] = w_user
        elif role == 0:  # tool response
            weights[t] = w_tool
        else:  # assistant
            if in_args:
                weights[t] = w_args
            elif in_tc:
                weights[t] = w_tc_shell
            elif in_think:
                weights[t] = w_think
            else:
                weights[t] = w_reply

        # Update causal state machine with ids[t]
        b = pb[tid] if 0 <= tid < len(pb) else b""
        flush_now = False

        if tid == eos_id or tid == eot_id:
            in_hdr = False
            hdr_buf.clear()
            in_think = False
            in_tc = False
            in_args = False
            tail_buf.clear()
            if tid == eos_id:
                role = 2
        elif b == b"<|start_header_id|>":
            in_hdr = True
            hdr_buf.clear()
            in_think = False
            in_tc = False
            in_args = False
            tail_buf.clear()
        elif tid == eh_id:
            in_hdr = False
            h_s = bytes(hdr_buf).strip()
            if h_s == b"system":
                role = 1
            elif h_s == b"user":
                role = 2
            elif h_s == b"tool":
                role = 0
            elif h_s == b"assistant":
                role = 3
            else:
                role = 2
            hdr_buf.clear()
            tail_buf.clear()
        elif in_hdr:
            if len(hdr_buf) < 32:
                hdr_buf.extend(b)
        else:
            if role == 3:
                if tc_open_id is not None and tid == tc_open_id:
                    in_tc = True
                    in_args = False
                    if align_tc and (t + 1 - c_start) >= min_chunk:
                        flush_now = True
                elif think_close_id is not None and tid == think_close_id:
                    in_think = False
                    if align_tc and (t + 1 - c_start) >= min_chunk:
                        flush_now = True
                else:
                    if b:
                        tail_buf.extend(b)
                        if len(tail_buf) > 48:
                            del tail_buf[:-48]
                        tb = bytes(tail_buf)
                        if not in_think and tb.endswith(b"<think>"):
                            in_think = True
                        elif in_think and b"</think>" in tb[-16:]:
                            in_think = False
                            if align_tc and (t + 1 - c_start) >= min_chunk:
                                flush_now = True
                        elif not in_tc and b"<tool_call>" in tb[-20:]:
                            in_tc = True
                            in_args = False
                            if align_tc and (t + 1 - c_start) >= min_chunk:
                                flush_now = True
                        elif in_tc and not in_args and b'"arguments":' in tb[-24:]:
                            in_args = True
                        elif in_tc and b"</tool_call>" in tb[-20:]:
                            in_tc = False
                            in_args = False
                            if align_tc and (t + 1 - c_start) >= min_chunk:
                                flush_now = True
            elif role == 0 and align_tc:
                if b and (t + 1 - c_start) >= min_chunk:
                    tail_buf.extend(b)
                    if len(tail_buf) > 24:
                        del tail_buf[:-24]
                    if b"</tool_response>" in bytes(tail_buf):
                        flush_now = True

        if (t + 1 - c_start) >= max_chunk or flush_now or t == T - 1:
            chunks.append((c_start, t + 1))
            c_start = t + 1

    return weights, chunks


def collect_adapted_params(model, adapt_start_layer: int, adapt_embed: bool, adapt_head: bool, precond: dict = None):
    """Collects trainable parameter list, group labels, W_0 snapshots, and weight-norm-matched RMS preconditioners.

    Weight-norm-matched RMS preconditioning (Krause et al., 2018 + Muon-style relative scaling):
        P_row = w_rms / (r_train + eps_d * med(r_train))
    clamped within `[0.2, 5.0] * (w_rms / med(r_train))`, so `lr` directly controls the relative
    perturbation `||ΔW||_RMS / ||W||_RMS` uniformly across all layers and heterogeneous matrix shapes.
    """
    params = []
    groups = []  # 0=trunk, 1=head, 2=embed
    p0s = []
    inv_rms = []
    w_rms_list = []

    L = len(model.layers)
    adapt_start = max(0, min(L, int(adapt_start_layer)))
    eps_d = 0.1

    def _add(name: str, p: torch.nn.Parameter, grp: int):
        params.append(p)
        groups.append(grp)
        p0s.append(p.detach().clone())
        w_rms = max(float(p.detach().float().square().mean().sqrt().item()), 1e-4)
        w_rms_list.append(w_rms)
        if precond is not None and name in precond:
            r = precond[name].to(device=p.device, dtype=torch.float32)
            med = float(torch.median(r).item()) if r.numel() > 0 else 1.0
            med = max(med, 1e-7)
            base_scale = w_rms / med
            inv = (w_rms / (r + eps_d * med)).clamp(min=0.2 * base_scale, max=5.0 * base_scale)
            inv_rms.append(inv.to(p.dtype))
        else:
            inv_rms.append(None)

    if adapt_embed and adapt_start == 0:
        _add("embed.weight", model.embed.weight, 2)

    for i in range(adapt_start, L):
        blk = model.layers[i]
        for attr in ("w_u", "w_v", "w_q", "w_k", "w_o", "w_ve"):
            lin = getattr(blk, attr, None)
            if lin is not None:
                _add(f"layers.{i}.{attr}.weight", lin.weight, 0)

    if adapt_head:
        _add("lm_head.weight", model.lm_head.weight, 1)

    return params, groups, p0s, inv_rms, w_rms_list


def full_ttt_logits_single(
    model,
    ids_1d: torch.Tensor,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eos_id: int,
    eot_id: int,
    role_tbl: dict,
    ttt_cfg: dict,
    precond: dict,
    fa3_fn,
    fa3_glob: bool,
    fa3_win: bool,
    doc_boundaries_and_pos_fn,
    apply_partial_rope_f32_fn,
    gau_post_fn,
    cached_W0=None,
    cached_prefix=None,
):
    """Runs strictly causal Triton-Prefix KV-Cached Boundary-Aligned TTT on a single sequence `[T]`.

    When `adapt_start_layer > 0 and not adapt_embed`, runs frozen layers `0 .. adapt_start_layer - 1`
    ONCE in full-sequence Triton+FA3 via `model.hidden_prefix` (or reuses `cached_prefix`), and runs
    chunked KV-cached TTT only on `layers[adapt_start_layer:] + lm_head` (~10-20x faster!).
    Returns `logits [T, V]` float32 and restores model weights to `W_0` before returning.
    """
    T = int(ids_1d.shape[0])
    dev = ids_1d.device
    V = model.lm_head.weight.shape[0]
    if T == 0:
        return torch.empty((0, V), dtype=torch.float32, device=dev)

    L = len(model.layers)
    adapt_start = max(0, min(L, int(ttt_cfg.get("adapt_start_layer", 0))))
    adapt_embed = bool(ttt_cfg.get("adapt_embed", False))
    adapt_head = bool(ttt_cfg.get("adapt_head", True))
    lr_trunk = float(ttt_cfg.get("lr_trunk", 0.0))
    lr_head = float(ttt_cfg.get("lr_head", 0.0))
    lr_embed = float(ttt_cfg.get("lr_embed", 0.0))
    decay = float(ttt_cfg.get("decay", 0.02))
    grad_clip = float(ttt_cfg.get("grad_clip", 1.0))
    mom_beta = float(ttt_cfg.get("momentum", 0.0))
    min_w_sum = float(ttt_cfg.get("min_w_sum", 1.0))

    do_adapt = (lr_trunk > 0.0) or (lr_head > 0.0) or (lr_embed > 0.0)

    # Precompute causal boundaries & positional tables for the full window (all strictly causal!)
    ids_2d = ids_1d.unsqueeze(0)
    cu_all, _, pos_all, dk_all = doc_boundaries_and_pos_fn(ids_2d, eos_id=eos_id)
    cos_all = rope_cos.index_select(0, pos_all)
    sin_all = rope_sin.index_select(0, pos_all)
    lp_all = torch.log1p(pos_all.to(torch.float32) * (1.0 / 16.0))
    sink_loc_all = (~dk_all) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_all)
    sink_glob_all = ~dk_all

    # Triton-Prefix Fast Path: run frozen prefix layers 0..adapt_start-1 ONCE in full-seq Triton+FA3!
    use_prefix = (adapt_start > 0) and (not adapt_embed) and hasattr(model, "hidden_prefix")
    x_mid_all = x0_all = skip_map_all = None
    if use_prefix:
        if cached_prefix is not None and cached_prefix[3] == adapt_start:
            x_mid_all, x0_all, skip_map_all, _ = cached_prefix
        else:
            with torch.no_grad():
                x_mid_all, x0_all, skip_map_all = model.hidden_prefix(
                    ids_1d, cos_all, sin_all, dk_all, cu_all, max(1, T),
                    stop_layer=adapt_start, log_pos=lp_all, sink_local=sink_loc_all,
                )

    ids_list = ids_1d.detach().cpu().tolist()
    w_np, chunks = build_causal_ttt_schedule(ids_list, role_tbl, ttt_cfg)
    w_all = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)

    if cached_W0 is not None:
        params, groups, p0s, inv_rms, w_rms_list = cached_W0
    else:
        params, groups, p0s, inv_rms, w_rms_list = collect_adapted_params(
            model, adapt_start, adapt_embed, adapt_head, precond
        )

    # Ensure clean W_0 state at start
    with torch.no_grad():
        if params:
            torch._foreach_copy_(params, p0s)

    # Freeze non-adapted parameters during TTT to skip unnecessary grad computation
    orig_req = [p.requires_grad for p in model.parameters()]
    adapted_set = set(id(p) for p in params)
    for p in model.parameters():
        p.requires_grad_(do_adapt and (id(p) in adapted_set))

    m_bufs = [torch.zeros_like(p) for p in params] if (do_adapt and mom_beta > 0.0) else None
    grp_lrs = (lr_trunk, lr_head, lr_embed)
    ref_chunk = float(max(1, int(ttt_cfg.get("max_chunk", 512))))
    max_rel_step = float(ttt_cfg.get("max_rel_step", 0.05))

    dt_kv = torch.bfloat16 if ids_1d.is_cuda else torch.float32
    kv_start = adapt_start if use_prefix else 0
    kv_caches = [
        (
            torch.empty((T, model.layers[i].KV, model.layers[i].hd), dtype=dt_kv, device=dev),
            torch.empty((T, model.layers[i].KV, model.layers[i].hd), dtype=dt_kv, device=dev),
        ) if i >= kv_start else (None, None)
        for i in range(L)
    ]
    holo_states = [None for _ in range(L)]
    shift_states = [None for _ in range(L)]
    last_doc_start = 0

    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)

    # Precompute CPU doc_keep bools for zero-sync chunk weighting check
    dk_np = dk_all.detach().cpu().numpy()

    try:
        with torch.enable_grad():
            for c_idx, (a, b) in enumerate(chunks):
                C = b - a
                if C <= 0:
                    continue
                is_last_chunk = (c_idx == len(chunks) - 1)
                if C > 1:
                    w_eff_np = np.where(dk_np[a + 1:b], w_np[a + 1:b], 0.0)
                    w_sum_val = float(w_eff_np.sum())
                else:
                    w_sum_val = 0.0
                need_step = do_adapt and (not is_last_chunk) and (C > 1) and (w_sum_val >= min_w_sum)

                with torch.set_grad_enabled(need_step):
                    if use_prefix and adapt_start == L:
                        h_c = x_mid_all[a:b]
                    else:
                        p_sk = {k: v[a:b] for k, v in skip_map_all.items()} if (use_prefix and skip_map_all) else None
                        h_c, last_doc_start = forward_mhbau_chunk(
                            model,
                            ids_1d[a:b],
                            cos_all[a:b],
                            sin_all[a:b],
                            dk_all[a:b],
                            lp_all[a:b],
                            sink_loc_all[a:b],
                            sink_glob_all[a:b],
                            chunk_start=a,
                            last_doc_start=last_doc_start,
                            kv_caches=kv_caches,
                            holo_states=holo_states,
                            shift_states=shift_states,
                            adapt_start_layer=adapt_start if need_step else L,
                            fa3_fn=fa3_fn,
                            fa3_glob=fa3_glob,
                            fa3_win=fa3_win,
                            apply_partial_rope_f32_fn=apply_partial_rope_f32_fn,
                            gau_post_fn=gau_post_fn,
                            prefix_x=x_mid_all[a:b] if use_prefix else None,
                            prefix_x0=x0_all[a:b] if use_prefix else None,
                            prefix_skips=p_sk,
                            start_layer=adapt_start if use_prefix else 0,
                        )
                    W_head = model.lm_head.weight.to(h_c.dtype)
                    logits_c = F.linear(h_c, W_head).float()
                    out_logits[a:b] = logits_c.detach()

                    if need_step:
                        tgt_c = ids_1d[a + 1:b]
                        w_eff = torch.where(dk_all[a + 1:b], w_all[a + 1:b], torch.zeros_like(w_all[a + 1:b]))
                        nll = F.cross_entropy(logits_c[:-1], tgt_c, reduction="none")
                        loss = (nll * w_eff).sum() / max(1.0, w_sum_val)
                        grads = torch.autograd.grad(loss, params, allow_unused=True)

                        with torch.no_grad():
                            # Per-token-invariant prior decay (independent of boundary-aligned chunk length)
                            decay_c = (1.0 - (1.0 - decay) ** (C / ref_chunk)) if decay > 0.0 else 0.0

                            # Weight-norm-matched preconditioning + per-parameter relative step clip (ZERO CUDA syncs!)
                            for idx_p, (p, p0, g, ir, w_rms, grp) in enumerate(zip(params, p0s, grads, inv_rms, w_rms_list, groups)):
                                lr_g = grp_lrs[grp]
                                if lr_g <= 0.0:
                                    continue
                                if decay_c > 0.0:
                                    p.mul_(1.0 - decay_c).add_(p0, alpha=decay_c)
                                if g is None:
                                    continue
                                if ir is not None:
                                    gp = g * ir
                                else:
                                    g_rms = g.float().square().mean().sqrt().clamp(min=1e-8)
                                    gp = g * (w_rms / g_rms).to(g.dtype)
                                if grad_clip > 0.0:
                                    gp_rms = gp.float().square().mean().sqrt().clamp(min=1e-8)
                                    step_cap = max_rel_step * w_rms
                                    scale = (step_cap / gp_rms).clamp(max=lr_g).to(p.dtype)
                                else:
                                    scale = lr_g
                                if m_bufs is not None:
                                    mb = m_bufs[idx_p]
                                    mb.mul_(mom_beta).add_(gp * scale)
                                    p.sub_(mb)
                                else:
                                    p.sub_(gp * scale)
    finally:
        # Always restore exact W_0 and original requires_grad (strict statelessness!)
        with torch.no_grad():
            if params:
                torch._foreach_copy_(params, p0s)
        for p, rq in zip(model.parameters(), orig_req):
            p.requires_grad_(rq)

    return out_logits


@torch.no_grad()
def compute_training_row_rms_precond(
    model,
    loader,
    device,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    eot_id: int,
    n_batches: int = 8,
    use_ddp: bool = False,
):
    """Collects per-row gradient RMS over `n_batches` of training data right before saving (~2s).

    Returns dict `{param_name: tensor([d_out, 1], float32 cpu)}` (~0.8 MB total for 201M model).
    """
    import torch.distributed as dist

    was_train = model.training
    model.eval()
    target_params = {}
    target_params["embed.weight"] = model.embed.weight
    for i, blk in enumerate(model.layers):
        for attr in ("w_u", "w_v", "w_q", "w_k", "w_o", "w_ve"):
            lin = getattr(blk, attr, None)
            if lin is not None:
                target_params[f"layers.{i}.{attr}.weight"] = lin.weight
    target_params["lm_head.weight"] = model.lm_head.weight

    acc = {k: torch.zeros((p.shape[0], 1), dtype=torch.float32, device=device) for k, p in target_params.items()}
    orig_req = [p.requires_grad for p in model.parameters()]
    t_set = set(id(p) for p in target_params.values())
    for p in model.parameters():
        p.requires_grad_(id(p) in t_set)

    count = 0
    try:
        with torch.enable_grad():
            for _ in range(n_batches):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = loader.next(device)
                # Subsample up to 8192 tokens for fast exact RMS estimation
                N_use = min(int(ids.shape[0]), 8192)
                ids_s = ids[:N_use]
                pos_s = pos_ids[:N_use]
                dk_s = doc_keep[:N_use]
                tgt_s = tgt[:N_use]
                val_s = valid[:N_use]
                if not bool(val_s.any().item()):
                    continue
                # Build fresh cu_seqlens for prefix slice
                s_flat = ~dk_s.clone()
                s_flat[0] = True
                pos_starts = torch.nonzero(s_flat, as_tuple=False).reshape(-1).to(torch.int32)
                cu_s = torch.cat([pos_starts, torch.tensor([N_use], dtype=torch.int32, device=device)])
                mx_s = int((cu_s[1:] - cu_s[:-1]).max().item())
                cos_s = rope_cos.index_select(0, pos_s)
                sin_s = rope_sin.index_select(0, pos_s)
                lp_s = torch.log1p(pos_s.to(torch.float32) * (1.0 / 16.0))
                sink_s = (~dk_s) | (ids_s == eot_id) if eot_id >= 0 else (~dk_s)

                h = model.hidden(ids_s, cos_s, sin_s, dk_s, cu_s, mx_s, log_pos=lp_s, sink_local=sink_s)
                logits = F.linear(h, model.lm_head.weight.to(h.dtype)).float()
                nll = F.cross_entropy(logits, tgt_s, reduction="none")
                vf = val_s.to(torch.float32)
                loss = (nll * vf).sum() / vf.sum().clamp(min=1.0)
                names = list(target_params.keys())
                plist = [target_params[k] for k in names]
                grads = torch.autograd.grad(loss, plist, allow_unused=True)
                for k, g in zip(names, grads):
                    if g is not None:
                        acc[k].add_(g.float().square().mean(dim=-1, keepdim=True))
                count += 1
    finally:
        for p, rq in zip(model.parameters(), orig_req):
            p.requires_grad_(rq)
        if was_train:
            model.train()

    out = {}
    denom = max(1, count)
    for k, v in acc.items():
        if use_ddp and dist.is_initialized():
            dist.all_reduce(v, op=dist.ReduceOp.AVG)
        out[k] = (v / denom).sqrt().cpu()
    return out
