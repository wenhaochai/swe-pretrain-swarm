"""Streaming KV-Cached Top-K / Full-Trunk Causal Dynamic Evaluation (Krause-RMS / Hyperball TTT)
for Scaled Hybrid `CopyGAU + SwiGLU` and `CopyGAU + DeepSeek-V3 Fine-Grained SwiGLU-MoE`.

Key properties:
  1. Zero quadratic prefix recomputation: maintains per-layer KV caches (`[T, KV, hd]`) and exact
     5-tensor `Holo-PPM*` Markov states `(sqr, sqi, skr, ski, last_yk)` across causal chunks.
  2. Exact 9-step Hillis-Steele parallel associative prefix scan for chunked `Holo-PPM*`:
     100% bit-exact (`<1e-6`) to full-sequence `Holo-PPM*` across arbitrary chunk sizes and `<eos>`
     boundaries, fully differentiable, zero Python per-token loops.
  3. Flexible adaptation depth: supports Top-K layers (`start_layer = L - K`, running frozen bottom
     layers once in a single fast static pass while preserving U-Net skips!) OR Full-Trunk (`start_layer = 0`),
     jointly with Contractive Hyperball Geodesic trunk updates and Multi-Rate 3TS Bijective-Conjugate
     `lm_head` updates.
  4. 100% strictly causal (`future_pert_diff < 1e-4 << 1e-3`) and 100% stateless across `M.logits` calls
     (always snapshots & restores every adapted parameter in a `try/finally` block).
"""
import math
import torch
import torch.nn.functional as F


def holo_chunk_parallel(
    qf: torch.Tensor,
    kf: torch.Tensor,
    ve_f: torch.Tensor,
    dk_flat: torch.Tensor,
    log_pos: torch.Tensor,
    ss_gain,
    holo_logit: torch.Tensor,
    holo_scale_q: torch.Tensor,
    holo_scale_k: torch.Tensor,
    atom_q: torch.Tensor,
    atom_k: torch.Tensor,
    state=None,
):
    """Exact differentiable chunked Holo-PPM* + AtomBridge using log2(m)-step Hillis-Steele prefix scan.

    state: None or tuple `(sqr0, sqi0, skr0, ski0, last_yk)` where:
      sqr0, sqi0, skr0, ski0: `[H_holo, 16]` FP32 detached state at end of previous chunk
      last_yk:                `[1, H_holo, 32]` FP32 detached normalized K-state at end of previous chunk
    Returns `(q_out, k_out, next_state)` bit-exact to full-sequence `_apply_holo_ref`.
    """
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, state
    q_sz = H // 4
    H_holo = H - q_sz
    dk = dk_flat.reshape(N).bool()
    has_ss = (ss_gain is not None) and (log_pos is not None)
    lp = log_pos.reshape(N).float() if has_ss else None

    # Quarter 0: unshifted semantic + AtomBridge
    aq0 = atom_q[:q_sz].float().view(1, q_sz, 1)
    ak0 = atom_k[:q_sz].float().view(1, q_sz, 1)
    q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
    if has_ss:
        ss0 = 1.0 + lp.view(N, 1, 1) * ss_gain[:q_sz].float().view(1, q_sz, 1)
        q0_hi = q0_hi * ss0
    k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
    q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
    k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

    # Quarters 1..3: Multi-scale Spectral Negacyclic Holo-PPM* + AtomBridge + RMSNorm
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 1, 16), torch.sin(th).view(1, 1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(1, H_holo, 1)
    ar0, ai0 = g * cr, g * ci  # [1, H_holo, 16]

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    # Stack Q and K into dim=1 ([N, 2*H_holo, 16]) to run ONE fused parallel scan for both!
    br = torch.cat([xq[:, :, :16], xk[:, :, :16]], dim=1)  # [N, 2*H_holo, 16]
    bi = torch.cat([xq[:, :, 16:], xk[:, :, 16:]], dim=1)

    dk_f = dk.float().view(N, 1, 1)
    ar_pair = ar0.expand(1, H_holo, 16).repeat(1, 2, 1)
    ai_pair = ai0.expand(1, H_holo, 16).repeat(1, 2, 1)
    ar = ar_pair * dk_f  # [N, 2*H_holo, 16]; zero at any doc start!
    ai = ai_pair * dk_f

    # Inject carried state from previous chunk at t=0 when dk[0] is True
    if state is not None:
        sqr0, sqi0, skr0, ski0, last_yk = state
        if bool(dk[0].item()):
            sr0 = torch.cat([sqr0, skr0], dim=0)  # [2*H_holo, 16]
            si0 = torch.cat([sqi0, ski0], dim=0)
            a0r = ar_pair[0]
            a0i = ai_pair[0]
            inj_r = a0r * sr0 - a0i * si0
            inj_i = a0i * sr0 + a0r * si0
            br = torch.cat([br[:1] + inj_r.unsqueeze(0), br[1:]], dim=0)
            bi = torch.cat([bi[:1] + inj_i.unsqueeze(0), bi[1:]], dim=0)
    else:
        last_yk = torch.zeros((1, H_holo, 32), dtype=torch.float32, device=qf.device)

    # Exact Hillis-Steele associative parallel prefix scan: O(log2 N) vectorized ops (9 for N=512!)
    stride = 1
    while stride < N:
        a_hi_r, a_hi_i = ar[stride:], ai[stride:]
        b_lo_r, b_lo_i = br[:-stride], bi[:-stride]
        b_hi_r, b_hi_i = br[stride:], bi[stride:]
        a_lo_r, a_lo_i = ar[:-stride], ai[:-stride]

        nb_r = (a_hi_r * b_lo_r - a_hi_i * b_lo_i) + b_hi_r
        nb_i = (a_hi_i * b_lo_r + a_hi_r * b_lo_i) + b_hi_i
        na_r = a_hi_r * a_lo_r - a_hi_i * a_lo_i
        na_i = a_hi_i * a_lo_r + a_hi_r * a_lo_i

        br = torch.cat([br[:stride], nb_r], dim=0)
        bi = torch.cat([bi[:stride], nb_i], dim=0)
        ar = torch.cat([ar[:stride], na_r], dim=0)
        ai = torch.cat([ai[:stride], na_i], dim=0)
        stride <<= 1

    sqr, skr = br[:, :H_holo, :], br[:, H_holo:, :]
    sqi, ski = bi[:, :H_holo, :], bi[:, H_holo:, :]

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)  # [N, H_holo, 32]
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)  # [N, H_holo, 32]

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K (carrying `last_yk` across chunk boundary when dk[0] is True!)
    if state is None:
        v1 = dk.clone()
        v1[0] = False
        yk_prev = torch.cat([torch.zeros_like(yk[:1]), yk[:-1]], dim=0)
    else:
        v1 = dk
        yk_prev = torch.cat([last_yk, yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

    next_state = (
        sqr[-1].detach(),
        sqi[-1].detach(),
        skr[-1].detach(),
        ski[-1].detach(),
        yk[-1:].detach(),
    )
    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), next_state


class _FA2VarlenChunkFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, cu_q, cu_k, max_q: int, max_k: int, window: int):
        wl = int(window) if window > 0 else None
        wr = 0 if window > 0 else None
        out, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k,
            0.0, True, False, window_size_left=wl, window_size_right=wr,
        )
        ctx.save_for_backward(q, k, v, out, lse, cu_q, cu_k, rng_state)
        ctx.max_q, ctx.max_k, ctx.wl, ctx.wr = max_q, max_k, wl, wr
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, cu_q, cu_k, rng_state = ctx.saved_tensors
        unused = torch.empty(0, device=q.device)
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(), q, k, v, out, lse,
            cu_q, cu_k, ctx.max_q, ctx.max_k,
            0.0, True, rng_state, unused,
            window_size_left=ctx.wl, window_size_right=ctx.wr,
        )
        return dq, dk, dv, None, None, None, None, None


def _attn_single_doc_chunk(q, k_full, v_full, window: int, M_mod):
    """Exact bottom-right causal (and optional sliding-window) attention for `q [L_q, H, D]` vs `k_full [L_k, KV, D]`."""
    L_q = q.shape[0]
    L_k = k_full.shape[0]
    if L_q == 0:
        return q.new_empty((0, q.shape[1], q.shape[2]))
    if q.is_cuda and q.dtype == torch.bfloat16:
        fa3, glob_ok, win_ok = M_mod.get_fa3_caps(q.shape[1], k_full.shape[1], q.shape[2])
        cu_q = torch.tensor([0, L_q], dtype=torch.int32, device=q.device)
        cu_k = torch.tensor([0, L_k], dtype=torch.int32, device=q.device)
        if fa3 is not None:
            if window < 0 and glob_ok:
                o = fa3.flash_attn_varlen_func(q, k_full, v_full, cu_q, cu_k, L_q, L_k, causal=True)
                return M_mod._EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
            if window > 0 and win_ok:
                o = fa3.flash_attn_varlen_func(
                    q, k_full, v_full, cu_q, cu_k, L_q, L_k, causal=True, window_size=(window, 0)
                )
                return M_mod._EnsureContigGrad.apply(o[0] if isinstance(o, tuple) else o)
        return _FA2VarlenChunkFn.apply(q, k_full, v_full, cu_q, cu_k, L_q, L_k, window)

    # Exact CPU / FP32 SDPA path (bottom-right causal diagonal + optional sliding window)
    enable_gqa = q.shape[1] != k_full.shape[1]
    qi = q.transpose(0, 1).unsqueeze(0).float()
    ki = k_full.transpose(0, 1).unsqueeze(0).float()
    vi = v_full.transpose(0, 1).unsqueeze(0).float()
    offset = L_k - L_q
    row = torch.arange(L_q, device=q.device)[:, None] + offset
    col = torch.arange(L_k, device=q.device)[None, :]
    if window < 0:
        mask = col <= row
    else:
        mask = (col <= row) & ((row - col) <= window)
    yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return yi.squeeze(0).transpose(0, 1).to(q.dtype)


def _attn_chunk_kv(q_c, k_c, v_c, K_cache, V_cache, a: int, b: int, doc_starts_c, window: int, M_mod):
    """KV-cached causal attention over chunk `[a, b)` handling arbitrary `<eos>` doc splits inside the chunk.

    `doc_starts_c`: list of `(sub_a, sub_b, doc_start)` global ranges partitioning `[a, b)` into single-doc spans.
    """
    outs = []
    for sub_a, sub_b, doc_start in doc_starts_c:
        la, lb = sub_a - a, sub_b - a
        qs = q_c[la:lb]
        ks = k_c[la:lb]
        vs = v_c[la:lb]
        win_start = doc_start if window < 0 else max(doc_start, sub_a - window)
        if sub_a > win_start:
            # Past prefix comes from K_cache[:a] (detached) and any earlier sub-span within this chunk
            if win_start < a:
                k_past = K_cache[win_start:a]
                v_past = V_cache[win_start:a]
                k_full = torch.cat([k_past, ks], dim=0).contiguous()
                v_full = torch.cat([v_past, vs], dim=0).contiguous()
            else:
                k_full = ks.contiguous()
                v_full = vs.contiguous()
        else:
            k_full = ks.contiguous()
            v_full = vs.contiguous()
        outs.append(_attn_single_doc_chunk(qs.contiguous(), k_full, v_full, window, M_mod))
    with torch.no_grad():
        K_cache[a:b].copy_(k_c.detach())
        V_cache[a:b].copy_(v_c.detach())
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=0)


def layer_forward_chunk(
    blk,
    x,
    x0,
    skip,
    cos,
    sin,
    dk,
    lp,
    sink_mask,
    K_cache,
    V_cache,
    a: int,
    b: int,
    doc_starts_c,
    holo_state,
    prev_k_nope,
    M_mod,
    moe_cache=None,
    freeze_kv: bool = False,
):
    """Exact differentiable chunk forward for one `MHGAULayer` (supports Dense SwiGLU + Fine-Grained MoE + Holo-PPM*)."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    skip_kv_grad = bool(freeze_kv and (not x.requires_grad))
    with torch.no_grad() if skip_kv_grad else torch.enable_grad():
        v_raw = F.linear(h, blk.w_v.weight.to(dt))
        q_raw = F.linear(h, blk.w_q.weight.to(dt))
        k_raw = F.linear(h, blk.w_k.weight.to(dt))
        ve = F.linear(x0, blk.w_ve.weight.to(dt))

        sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
        g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
        if blk.use_lexmix_v:
            g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
            v = (g_vr * v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()
        else:
            v = (v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()

        qf = F.rms_norm(q_raw.view(N, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
        kf = F.rms_norm(k_raw.view(N, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

        has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
        if blk.ss_gain is not None and lp is not None:
            ss_scale = 1.0 + lp.view(N, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
            if has_holo:
                qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
            else:
                qf = qf * ss_scale
        qf = M_mod.apply_partial_rope_f32(qf, cos, sin, blk.r_dim)
        kf = M_mod.apply_partial_rope_f32(kf, cos, sin, blk.r_dim)

        has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp is not None) and (blk.r_dim == 32) and (N > 0)
        if has_rec:
            lp_1d = lp.reshape(N).float()
            t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
            t_log = lp_1d * (1.0 / 8.31801025)
            qf = qf.clone()
            kf = kf.clone()
            qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
            qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
            kf[:, :, 15] = t_lin.view(N, 1)
            kf[:, :, 31] = t_log.view(N, 1)

        next_holo_state = holo_state
        next_prev_k_nope = prev_k_nope
        if has_holo:
            qf, kf, next_holo_state = holo_chunk_parallel(
                qf, kf, ve.view(N, blk.KV, blk.hd).float(), dk.reshape(-1),
                lp, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
                state=holo_state,
            )
        elif blk.do_shift and blk.r_dim < blk.hd and N > 0:
            k_hi = kf[:, :, blk.r_dim:]
            next_prev_k_nope = k_hi[-1:].detach()
            if prev_k_nope is None:
                k_prev = torch.cat([torch.zeros_like(k_hi[:1]), k_hi[:-1]], dim=0)
                v1 = dk.clone()
                v1[0] = False
            else:
                k_prev = torch.cat([prev_k_nope, k_hi[:-1]], dim=0)
                v1 = dk
            k_sh = torch.where(v1.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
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

        av = _attn_chunk_kv(q_out, k_out, v, K_cache, V_cache, a, b, doc_starts_c, blk.window, M_mod)

    x = M_mod.gau_post(
        x, u, av, v, blk.diag_beta, blk.w_o.weight,
        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )

    if getattr(blk, "has_ffn", blk.mlp_inter > 0):
        h_mlp = M_mod.rms_norm(x, blk.pre_mlp_layernorm, blk.eps)
        m_out = None
        if blk.mlp_inter > 0:
            g_m = F.linear(h_mlp, blk.w_gate.weight.to(dt))
            u_m = F.linear(h_mlp, blk.w_up.weight.to(dt))
            a_m = (F.silu(g_m.float()) * u_m.float()).to(dt)
            m_out = F.linear(a_m, blk.w_down.weight.to(dt))
        if getattr(blk, "has_moe", False):
            # Eval-safe strictly causal mean-centered sigmoid routing (never touches moe_router_bias)
            logits_r = F.linear(h_mlp.float(), blk.moe_w_router.float())
            logits_r = logits_r - logits_r.mean(dim=-1, keepdim=True)
            scores = torch.sigmoid(logits_r)
            _, topk_idx = torch.topk(
                scores + blk.moe_router_bias.view(1, blk.moe_num_experts),
                k=blk.moe_top_k,
                dim=-1,
            )
            topk_w = torch.gather(scores, 1, topk_idx)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)
            if moe_cache is not None:
                W_moe_gu, W_moe_dn = moe_cache
                m_moe = M_mod.TK.grouped_swiglu_moe(
                    h_mlp, topk_w, topk_idx, W_moe_gu, W_moe_dn,
                    None, None, None,
                    direct_leaf=True,
                )
            else:
                W_moe_gu = torch.cat([blk.moe_w_gate.detach(), blk.moe_w_up.detach()], dim=1).to(dt)
                W_moe_dn = blk.moe_w_down.detach().to(dt)
                m_moe = M_mod.TK.grouped_swiglu_moe(
                    h_mlp, topk_w, topk_idx, W_moe_gu, W_moe_dn,
                    blk.moe_w_gate, blk.moe_w_up, blk.moe_w_down,
                    direct_leaf=False,
                )
            m_out = m_moe if m_out is None else (m_out + m_moe)
        x = x + M_mod.rms_norm(m_out, blk.post_mlp_layernorm, blk.eps)
    return x, next_holo_state, next_prev_k_nope


def _partition_chunk_by_doc(dk_list, a: int, b: int, cur_doc_start: int):
    """Partitions `[a, b)` into single-document spans `(sub_a, sub_b, doc_start)` strictly causally."""
    spans = []
    seg_a = a
    ds = cur_doc_start
    for idx in range(a, b):
        if idx > a and not dk_list[idx]:
            spans.append((seg_a, idx, ds))
            seg_a = idx
            ds = idx
        elif idx == a and not dk_list[idx]:
            ds = idx
    spans.append((seg_a, b, ds))
    return spans, ds


def _collect_adapt_params(
    model, start_layer: int, adapt_moe_experts: bool = False, freeze_kv: bool = True, only_last_mlp: bool = False
):
    """Collects trunk parameters in `layers[start_layer:]` to adapt via Contractive Hyperball TTT.
    When `freeze_kv=True`, freezes `{w_q, w_k, w_v, w_ve}` for zero KV-cache staleness across 32K context.
    When `only_last_mlp=True`, adapts ONLY the final layer's post-attention FFN (+ MoE router/experts).
    """
    params = []
    if only_last_mlp and len(model.layers) > 0:
        blk = model.layers[-1]
        if blk.mlp_inter > 0:
            for lin in (blk.w_gate, blk.w_up, blk.w_down):
                params.append(lin.weight)
        if getattr(blk, "has_moe", False):
            params.append(blk.moe_w_router)
            if adapt_moe_experts:
                params.extend([blk.moe_w_gate, blk.moe_w_up, blk.moe_w_down])
        return params
    for l_idx in range(start_layer, len(model.layers)):
        blk = model.layers[l_idx]
        if freeze_kv:
            for lin in (blk.w_u, blk.w_o):
                params.append(lin.weight)
        else:
            for lin in (blk.w_u, blk.w_v, blk.w_q, blk.w_k, blk.w_o, blk.w_ve):
                params.append(lin.weight)
        if blk.mlp_inter > 0:
            for lin in (blk.w_gate, blk.w_up, blk.w_down):
                params.append(lin.weight)
        if getattr(blk, "has_moe", False):
            params.append(blk.moe_w_router)
            if adapt_moe_experts:
                params.extend([blk.moe_w_gate, blk.moe_w_up, blk.moe_w_down])
    return params


def _last_layer_gau_static(blk, x, x0, skip, cos, sin, dk, lp, sink_mask, cu_full, max_len_full, M_mod):
    """Run final layer's GAU attention ONCE statically (zero KV staleness) and return pre-MLP residual `x`."""
    N = x.shape[0]
    dt = x.dtype
    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = F.linear(x0, blk.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, :blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()
    else:
        v = (v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(N, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
    if blk.ss_gain is not None and lp is not None:
        ss_scale = 1.0 + lp.view(N, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = M_mod.apply_partial_rope_f32(qf, cos, sin, blk.r_dim)
    kf = M_mod.apply_partial_rope_f32(kf, cos, sin, blk.r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (lp is not None) and (blk.r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = lp.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, blk.H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, blk.H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    if has_holo:
        qf, kf, _ = holo_chunk_parallel(
            qf, kf, ve.view(N, blk.KV, blk.hd).float(), dk.reshape(-1),
            lp, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k,
            state=None,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and N > 0:
        k_hi = kf[:, :, blk.r_dim:]
        k_prev = torch.cat([torch.zeros_like(k_hi[:1]), k_hi[:-1]], dim=0)
        v1 = dk.clone()
        v1[0] = False
        k_sh = torch.where(v1.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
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

    av = M_mod.gau_varlen_attn(q_out, k_out, v, cu_full, max_len_full, blk.window)
    return M_mod.gau_post(
        x, u, av, v, blk.diag_beta, blk.w_o.weight,
        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )


def _last_layer_mlp_chunk(blk, x_pre, moe_cache, M_mod):
    """Differentiable post-attention SwiGLU (+ optional MoE) FFN chunk for ultra-fast `only_last_mlp` TTT."""
    dt = x_pre.dtype
    if not getattr(blk, "has_ffn", blk.mlp_inter > 0):
        return x_pre
    h_mlp = M_mod.rms_norm(x_pre, blk.pre_mlp_layernorm, blk.eps)
    m_out = None
    if blk.mlp_inter > 0:
        g_m = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        u_m = F.linear(h_mlp, blk.w_up.weight.to(dt))
        a_m = (F.silu(g_m.float()) * u_m.float()).to(dt)
        m_out = F.linear(a_m, blk.w_down.weight.to(dt))
    if getattr(blk, "has_moe", False):
        logits_r = F.linear(h_mlp.float(), blk.moe_w_router.float())
        logits_r = logits_r - logits_r.mean(dim=-1, keepdim=True)
        scores = torch.sigmoid(logits_r)
        _, topk_idx = torch.topk(
            scores + blk.moe_router_bias.view(1, blk.moe_num_experts),
            k=blk.moe_top_k,
            dim=-1,
        )
        topk_w = torch.gather(scores, 1, topk_idx)
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-6)
        if moe_cache is not None:
            W_moe_gu, W_moe_dn = moe_cache
            m_moe = M_mod.TK.grouped_swiglu_moe(
                h_mlp, topk_w, topk_idx, W_moe_gu, W_moe_dn,
                None, None, None,
                direct_leaf=True,
            )
        else:
            W_moe_gu = torch.cat([blk.moe_w_gate.detach(), blk.moe_w_up.detach()], dim=1).to(dt)
            W_moe_dn = blk.moe_w_down.detach().to(dt)
            m_moe = M_mod.TK.grouped_swiglu_moe(
                h_mlp, topk_w, topk_idx, W_moe_gu, W_moe_dn,
                blk.moe_w_gate, blk.moe_w_up, blk.moe_w_down,
                direct_leaf=False,
            )
        m_out = m_moe if m_out is None else (m_out + m_moe)
    return x_pre + M_mod.rms_norm(m_out, blk.post_mlp_layernorm, blk.eps)


def streaming_ttt_logits(
    model,
    ids_1d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    doc_keep: torch.Tensor,
    log_pos: torch.Tensor,
    sink_global: torch.Tensor,
    sink_local: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np,
    reset_np,
    head_fisher,
    bij_lut,
    ttt_cfg: dict,
    M_mod,
    return_hidden: bool = False,
):
    """Streaming KV-Cached Top-K / Full-Trunk Causal Dynamic Evaluation + 3TS Conjugate `lm_head`.

    Strictly causal (`future_pert_diff < 1e-4`), 100% stateless (restores all weights in `finally`).
    """
    T = int(ids_1d.shape[0])
    dev = ids_1d.device
    V, D = model.lm_head.weight.shape
    L = len(model.layers)
    n_enc = L // 2

    chunk = int(ttt_cfg.get("chunk", 512))
    only_last_mlp = bool(ttt_cfg.get("only_last_mlp", False)) and (L >= 1) and bool(
        getattr(model.layers[-1], "has_ffn", model.layers[-1].mlp_inter > 0)
    )
    k_adapt = 1 if only_last_mlp else int(ttt_cfg.get("k_adapt_layers", 4))
    start_layer = max(0, L - k_adapt)
    lr_trunk = float(ttt_cfg.get("lr_trunk", 0.004))
    decay_trunk = float(ttt_cfg.get("decay_trunk", 0.02))
    gn_floor_trunk = float(ttt_cfg.get("gn_floor_trunk", 0.05))
    adapt_moe_experts = bool(ttt_cfg.get("adapt_moe_experts", False))
    freeze_kv = bool(ttt_cfg.get("freeze_kv", True))

    # Full 3TS Row-Wise Tangent-Sphere lm_head update (100% bit-aligned with `dyn_logits_from_h_static`!)
    eta_u = float(ttt_cfg.get("eta_ultra", 0.0))
    eta_f = float(ttt_cfg.get("eta_fast", ttt_cfg.get("lr_head", 0.0)))
    eta_s = float(ttt_cfg.get("eta_slow", 0.0))
    dec_u = float(ttt_cfg.get("dec_ultra", 0.28))
    dec_f = float(ttt_cfg.get("dec_fast", ttt_cfg.get("decay_head", 0.065)))
    dec_s = float(ttt_cfg.get("dec_slow", 0.005))
    r0_pow = float(ttt_cfg.get("r0_pow", 1.0))
    sat_scale = float(ttt_cfg.get("sat_scale", 0.5 * float(D)))
    gamma_neg = float(ttt_cfg.get("gamma_neg", 1.0))
    gamma_conj = float(ttt_cfg.get("gamma_conj", 0.0))
    step_clip_rel = float(ttt_cfg.get("step_clip_rel", 0.35))
    max_rel_tan = float(ttt_cfg.get("max_rel_tan", 0.28))
    use_head_3ts = (eta_u > 0.0) or (eta_f > 0.0) or (eta_s > 0.0)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

    use_bf16 = ids_1d.is_cuda
    dt = torch.bfloat16 if use_bf16 else torch.float32
    dk_list = doc_keep.tolist()

    # 1. Run frozen bottom layers `0 .. start_layer - 1` ONCE in `no_grad` via Triton-fused `hidden_prefix`!
    x_pre_mlp = None
    with torch.no_grad():
        if start_layer > 0 and hasattr(model, "hidden_prefix"):
            cu_full, max_len_full, _, _ = M_mod.doc_boundaries_and_pos(
                ids_1d.view(1, T), eos_id=int(model.c.get("eos_id", M_mod.EOS_ID))
            )
            x_cur, x0_full, skips_stack = model.hidden_prefix(
                ids_1d, cos, sin, doc_keep, cu_full, max_len_full,
                end_layer=start_layer, log_pos=log_pos, sink_local=sink_local,
            )
            x_top_in = x_cur.detach()
            base_skips_list = [s.detach() for s in skips_stack]
        elif start_layer > 0:
            raw = model.embed(ids_1d).to(dt)
            x0_full = M_mod.rms_norm(raw, model.emb_norm, model.c["eps"])
            cu_full, max_len_full, _, _ = M_mod.doc_boundaries_and_pos(
                ids_1d.view(1, T), eos_id=int(model.c.get("eos_id", M_mod.EOS_ID))
            )
            x_cur = raw
            skips_stack = []
            for i in range(start_layer):
                blk = model.layers[i]
                sk = skips_stack.pop() if (blk.use_skip and skips_stack) else None
                sk_m = sink_global if blk.window < 0 else sink_local
                x_cur = blk(x_cur, x0_full, sk, cos, sin, doc_keep, log_pos, sk_m, cu_full, max_len_full)
                if i < n_enc:
                    skips_stack.append(x_cur)
            x_top_in = x_cur.detach()
            base_skips_list = [s.detach() for s in skips_stack]
        else:
            raw = model.embed(ids_1d).to(dt)
            x0_full = M_mod.rms_norm(raw, model.emb_norm, model.c["eps"])
            cu_full, max_len_full, _, _ = M_mod.doc_boundaries_and_pos(
                ids_1d.view(1, T), eos_id=int(model.c.get("eos_id", M_mod.EOS_ID))
            )
            x_top_in = raw.detach()
            base_skips_list = []

        if only_last_mlp:
            last_blk = model.layers[-1]
            sk_last = base_skips_list.pop() if (last_blk.use_skip and base_skips_list) else None
            sk_m_last = sink_global if last_blk.window < 0 else sink_local
            x_pre_mlp = _last_layer_gau_static(
                last_blk, x_top_in, x0_full, sk_last, cos, sin, doc_keep, log_pos, sk_m_last,
                cu_full, max_len_full, M_mod,
            ).detach()

    # 2. Preallocate per-adapted-layer KV caches & Holo-PPM* Markov states (skipped when `only_last_mlp`)
    n_adapt = L - start_layer
    if only_last_mlp:
        K_caches, V_caches, holo_states, prev_k_nopes = [], [], [], []
    else:
        K_caches = [
            torch.empty((T, model.layers[start_layer + j].KV, model.layers[start_layer + j].hd), dtype=dt, device=dev)
            for j in range(n_adapt)
        ]
        V_caches = [
            torch.empty((T, model.layers[start_layer + j].KV, model.layers[start_layer + j].hd), dtype=dt, device=dev)
            for j in range(n_adapt)
        ]
        holo_states = [None] * n_adapt
        prev_k_nopes = [None] * n_adapt
    moe_caches = [
        (
            torch.cat([model.layers[start_layer + j].moe_w_gate.detach(), model.layers[start_layer + j].moe_w_up.detach()], dim=1).to(dt).contiguous(),
            model.layers[start_layer + j].moe_w_down.detach().to(dt).contiguous(),
        )
        if ((not adapt_moe_experts) and getattr(model.layers[start_layer + j], "has_moe", False))
        else None
        for j in range(n_adapt)
    ]

    # 3. Snapshot all adapted parameters (guaranteed 100% restored in `finally`!)
    adapt_params = (
        _collect_adapt_params(
            model, start_layer, adapt_moe_experts=adapt_moe_experts,
            freeze_kv=freeze_kv, only_last_mlp=only_last_mlp,
        )
        if lr_trunk > 0.0
        else []
    )
    saved_trunk = [p.detach().clone() for p in adapt_params]
    pn_trunk = [
        torch.linalg.vector_norm(p0.float()).clamp(min=1e-8)
        for p0 in saved_trunk
    ]

    Wh0 = model.lm_head.weight.detach().float().clone()
    Wh_cur = Wh0.clone()
    Wh_bf16 = Wh_cur.to(dt)
    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    w0_unit = Wh0 / r0_head
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    inv_D = 1.0 / float(D)
    delta_u = torch.zeros_like(Wh0) if eta_u > 0.0 else None
    delta_f = torch.zeros_like(Wh0) if eta_f > 0.0 else None
    delta_s = torch.zeros_like(Wh0) if eta_s > 0.0 else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev) if use_head_3ts else None
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    sched = M_mod._precompute_chunk_sched(w_np, reset_np, T, chunk)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev) if return_hidden else None
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    cur_doc_start = 0
    was_training = model.training
    model.eval()
    try:
        for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
            m = b - a
            spans, cur_doc_start = _partition_chunk_by_doc(dk_list, a, b, cur_doc_start)
            need_grad = (b < T) and do_upd and (lr_trunk > 0.0)

            with torch.enable_grad() if need_grad else torch.no_grad():
                if only_last_mlp:
                    x_c = _last_layer_mlp_chunk(model.layers[-1], x_pre_mlp[a:b], moe_caches[0], M_mod)
                else:
                    x_c = x_top_in[a:b]
                    x0_c = x0_full[a:b]
                    cos_c = cos[a:b]
                    sin_c = sin[a:b]
                    dk_c = doc_keep[a:b]
                    lp_c = log_pos[a:b]
                    sg_c = sink_global[a:b]
                    sl_c = sink_local[a:b]

                    # Slice precomputed encoder skips for this chunk
                    chunk_skips = [s[a:b] for s in base_skips_list]
                    for j in range(n_adapt):
                        l_idx = start_layer + j
                        blk = model.layers[l_idx]
                        sk_c = chunk_skips.pop() if (blk.use_skip and chunk_skips) else None
                        sk_m = sg_c if blk.window < 0 else sl_c
                        x_c, holo_states[j], prev_k_nopes[j] = layer_forward_chunk(
                            blk, x_c, x0_c, sk_c, cos_c, sin_c, dk_c, lp_c, sk_m,
                            K_caches[j], V_caches[j], a, b, spans,
                            holo_states[j], prev_k_nopes[j], M_mod,
                            moe_cache=moe_caches[j],
                            freeze_kv=freeze_kv,
                        )
                        if l_idx < n_enc:
                            chunk_skips.append(x_c)

                h_c = M_mod.rms_norm(x_c, model.norm, model.c["eps"])
                logits_c = (h_c @ Wh_bf16.t()).float()
                out[a:b] = logits_c.detach()
                if h_out is not None:
                    h_out[a:b] = h_c.detach()

                if b >= T:
                    break

                if has_rst:
                    with torch.no_grad():
                        if delta_u is not None:
                            delta_u.zero_()
                        if delta_f is not None:
                            delta_f.zero_()
                        if delta_s is not None:
                            delta_s.zero_()
                        if acc_g2 is not None:
                            acc_g2.zero_()
                        if not do_upd:
                            for p, p0 in zip(adapt_params, saved_trunk):
                                p.copy_(p0)
                            Wh_cur.copy_(Wh0)
                            Wh_bf16 = Wh_cur.to(dt)
                            continue

                if not do_upd:
                    continue

                tgt_c = ids_1d[a + 1:b + 1]
                wc = w_tgt[a + 1:b + 1]
                if rst_pos > 0:
                    wc = wc.clone()
                    wc[:rst_pos] = 0.0
                w_sum = float(wc.sum().item())
                if w_sum <= 1e-6:
                    if has_rst:
                        with torch.no_grad():
                            for p, p0 in zip(adapt_params, saved_trunk):
                                p.copy_(p0)
                            Wh_cur.copy_(Wh0)
                            Wh_bf16 = Wh_cur.to(dt)
                    continue

                # Exact causal weighted cross-entropy: unbiased CE for trunk; tilted/conjugate for 3TS head
                probs_c = torch.softmax(logits_c.detach(), dim=-1)

                # Backprop unbiased dL/dh_c into adapted trunk weights BEFORE any in-place reset/update!
                if need_grad and adapt_params:
                    dl_trunk = probs_c.clone()
                    dl_trunk.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                    dl_trunk.mul_((wc / max(w_sum, 32.0))[:, None])
                    dh_c = torch.mm(dl_trunk.to(dt), Wh_bf16)
                    grads = torch.autograd.grad(
                        h_c, adapt_params, grad_outputs=dh_c, allow_unused=True
                    )
                    with torch.no_grad():
                        eff_dec = decay_trunk * eff_gate
                        chunk_lr = lr_trunk * min(1.0, w_sum / 48.0)
                        for p, p0, pn, g in zip(adapt_params, saved_trunk, pn_trunk, grads):
                            p0_f = p0.float()
                            if g is None:
                                if has_rst:
                                    p.copy_(p0)
                                continue
                            gf = g.float()
                            gn = torch.linalg.vector_norm(gf)
                            p_base = p0_f if has_rst else (p0_f + (1.0 - eff_dec) * (p.float() - p0_f))
                            p_new = p_base - (chunk_lr * pn) * (gf / (gn + gn_floor_trunk))
                            p_new = p_new * (pn / torch.linalg.vector_norm(p_new).clamp(min=1e-8))
                            p.copy_(p_new.to(p.dtype))
                elif has_rst and adapt_params:
                    with torch.no_grad():
                        for p, p0 in zip(adapt_params, saved_trunk):
                            p.copy_(p0)

                # Joint 3TS Row-Wise Tangent-Sphere Hyperball update on `lm_head`
                if use_head_3ts:
                    with torch.no_grad():
                        if abs(gamma_neg - 1.0) > 1e-6:
                            probs_c.mul_(gamma_neg)
                        if use_conj:
                            ct_c = bij_lut.index_select(0, tgt_c)
                            has_c = ct_c >= 0
                            tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                            conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                            dl_raw = probs_c
                            dl_raw.scatter_add_(1, tgt_c[:, None], tgt_sub)
                            dl_raw.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
                        else:
                            dl_raw = probs_c
                            dl_raw.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                        inv_m = 1.0 / float(max(1, m))
                        dl_head = dl_raw * (wc * inv_m)[:, None]
                        h_det = h_c.detach().float()
                        g_raw = torch.mm(dl_head.t(), h_det)
                        h_rms = torch.sqrt(h_det.square().mean().clamp(min=1e-8))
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
                        Wh_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))
                        Wh_bf16 = Wh_cur.to(dt)
    finally:
        with torch.no_grad():
            for p, p0 in zip(adapt_params, saved_trunk):
                p.copy_(p0)
        model._ws_dirty = True
        model.train(was_training)

    if return_hidden:
        return out, h_out
    return out
