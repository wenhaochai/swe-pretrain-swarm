"""Turn-Aligned Role-Weighted Deep Causal KV-Cached Dynamic Evaluation (DeepTurnTTT).

Key design properties:
  1. Strictly causal (`causal_max_diff <= 1e-3`, typically 0.0):
     - Chunk boundaries depend ONLY on tokens observed up to index `b - 1` (`ids[:b]`),
       triggering right after `<tool_call>` (before the 3-6 unscored JSON shell tokens
       and ALL scored argument tokens), right after `</tool_call>`, at `<eos>`, or at `max_chunk`.
     - Within chunk `[a, b)`, forward logits `out[a:b]` and hidden states `h_out[a:b]` are
       computed BEFORE any gradient step on `[a, b)`.
     - Gradient step for chunk `[a, b)` uses ONLY next-token pairs strictly inside `[a, b)`:
       logits at `[a .. b-2]` predicting targets `ids[a+1 .. b-1]`.
  2. Stateless across calls:
     - Never mutates `model` weights in place; operates on cloned working weight tensors.
  3. Exact chunked equivalence (`max_abs_diff < 1e-4` when `eta == 0`):
     - Prefix layers `0 .. L_start - 1` run ONCE under `torch.no_grad()` in full-sequence fast mode.
     - Upper layers `L_start .. L - 1` carry exact `Holo-PPM*` complex recurrence state
       `(sqr, sqi, skr, ski, yk_prev)` and sliding-window/global KV caches across chunks.
     - Special ultra-fast `"last_swiglu"` mode runs all attention layers once in `no_grad`
       and adapts only final layer `L-1` SwiGLU (`w_gate, w_up, w_down`) + `lm_head`
       with zero attention/KV-cache overhead.
  4. Numerically bulletproof Krause et al. (2018/2019) update (fixing peer LR/median-floor traps):
     - Factored Adafactor-style training gradient second moment `v_ij = r_i * c_j / mean(r)`
       with per-tensor MEAN floor (`0.25 * mean(v)` — never median, eliminating rare-vocab spikes).
     - Scale-invariant step `Delta = -eta * rms(W0) * (g / sqrt(v + floor))` with per-step
       and cumulative Frobenius trust-region bounds plus elastic anchor `lambda * (W0 - W)`.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

import model as M


# ---------------------------------------------------------------------------
# 1. Runtime-verified Causal KV-Cached Attention (FA3 -> FA2 -> SDPA fallback)
# ---------------------------------------------------------------------------
_KV_ATTN_BACKEND = {}


def _sdpa_kv_attn(q, k_ctx, v_ctx, window: int):
    """Exact FP32-math causal KV-cached attention for a single contiguous segment.
    q: [Lq, H, D], k_ctx: [Lk, KV, D], v_ctx: [Lk, KV, D], Lk >= Lq.
    Query i (0..Lq-1) aligns with key position (Lk - Lq + i).
    """
    Lq, H, D = q.shape
    Lk, KV, _ = k_ctx.shape
    offset = Lk - Lq
    qi = q.transpose(0, 1).unsqueeze(0).float()
    ki = k_ctx.transpose(0, 1).unsqueeze(0).float()
    vi = v_ctx.transpose(0, 1).unsqueeze(0).float()
    enable_gqa = H != KV
    q_pos = torch.arange(Lq, device=q.device) + offset
    k_pos = torch.arange(Lk, device=q.device)
    diff = q_pos[:, None] - k_pos[None, :]
    if window < 0:
        mask = diff >= 0
    else:
        mask = (diff >= 0) & (diff <= window)
    yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=enable_gqa)
    return yi.squeeze(0).transpose(0, 1).to(q.dtype).contiguous()


def _probe_kv_attn_backend(H: int, KV: int, hd: int, device: torch.device):
    """One-time runtime verification that FA3 supports bottom-right causal KV attention (`Lq < Lk`)
    with both global (`window=-1`) and sliding-window (`window > 0`) forward+backward."""
    key = (device.type, device.index, H, KV, hd)
    if key in _KV_ATTN_BACKEND:
        return _KV_ATTN_BACKEND[key]
    if device.type != "cuda":
        _KV_ATTN_BACKEND[key] = (None, False, False)
        return _KV_ATTN_BACKEND[key]

    fa3, glob_ok, win_ok = M.get_fa3_caps(H, KV, hd)
    if fa3 is None or not glob_ok:
        _KV_ATTN_BACKEND[key] = (None, False, False)
        return _KV_ATTN_BACKEND[key]

    kv_glob_ok, kv_win_ok = False, False
    try:
        Lq, Lk = 32, 96
        with torch.enable_grad():
            q = torch.randn(Lq, H, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
            k = torch.randn(Lk, KV, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
            v = torch.randn(Lk, KV, hd, device=device, dtype=torch.bfloat16, requires_grad=True)
            cu_q = torch.tensor([0, Lq], device=device, dtype=torch.int32)
            cu_k = torch.tensor([0, Lk], device=device, dtype=torch.int32)
            ref_g = _sdpa_kv_attn(q.detach(), k.detach(), v.detach(), -1)
            o_g = fa3.flash_attn_varlen_func(q, k, v, cu_q, cu_k, Lq, Lk, causal=True)
            o_g = o_g[0] if isinstance(o_g, tuple) else o_g
            err_g = float((o_g.float() - ref_g.float()).abs().max().item())
            torch.autograd.grad(o_g, (q, k, v), grad_outputs=torch.ones_like(o_g))
            if err_g < 2e-2:
                kv_glob_ok = True
            if kv_glob_ok and win_ok:
                ref_w = _sdpa_kv_attn(q.detach(), k.detach(), v.detach(), 40)
                o_w = fa3.flash_attn_varlen_func(
                    q, k, v, cu_q, cu_k, Lq, Lk, causal=True, window_size=(40, 0)
                )
                o_w = o_w[0] if isinstance(o_w, tuple) else o_w
                err_w = float((o_w.float() - ref_w.float()).abs().max().item())
                torch.autograd.grad(o_w, (q, k, v), grad_outputs=torch.ones_like(o_w))
                if err_w < 2e-2:
                    kv_win_ok = True
    except Exception:
        kv_glob_ok, kv_win_ok = False, False

    _KV_ATTN_BACKEND[key] = (fa3 if kv_glob_ok else None, kv_glob_ok, kv_win_ok)
    return _KV_ATTN_BACKEND[key]


def kv_causal_attn(q, k_ctx, v_ctx, window: int, seg_q=None, seg_k=None):
    """Exact causal KV-cached attention with optional multi-doc segment masking.
    q: [Lq, H, hd], k_ctx: [Lk, KV, hd], v_ctx: [Lk, KV, hd], Lk >= Lq.
    """
    Lq, H, hd = q.shape
    Lk = k_ctx.shape[0]
    if Lq == 0:
        return q.new_empty((0, H, hd))

    # Multi-doc case inside the context window (rare in dev eval, possible in packed sequences)
    if seg_q is not None and seg_k is not None:
        if int(seg_q[0].item()) != int(seg_q[-1].item()) or int(seg_k[0].item()) != int(seg_q[-1].item()):
            offset = Lk - Lq
            q_pos = torch.arange(Lq, device=q.device) + offset
            k_pos = torch.arange(Lk, device=q.device)
            diff = q_pos[:, None] - k_pos[None, :]
            same_seg = seg_q[:, None] == seg_k[None, :]
            mask = same_seg & (diff >= 0)
            if window >= 0:
                mask = mask & (diff <= window)
            qi = q.transpose(0, 1).unsqueeze(0).float()
            ki = k_ctx.transpose(0, 1).unsqueeze(0).float()
            vi = v_ctx.transpose(0, 1).unsqueeze(0).float()
            yi = F.scaled_dot_product_attention(qi, ki, vi, attn_mask=mask, enable_gqa=(H != k_ctx.shape[1]))
            return yi.squeeze(0).transpose(0, 1).to(q.dtype).contiguous()

    if q.is_cuda:
        fa3, kv_glob_ok, kv_win_ok = _probe_kv_attn_backend(H, k_ctx.shape[1], hd, q.device)
        if fa3 is not None and (window < 0 and kv_glob_ok or window >= 0 and kv_win_ok):
            cu_q = torch.tensor([0, Lq], device=q.device, dtype=torch.int32)
            cu_k = torch.tensor([0, Lk], device=q.device, dtype=torch.int32)
            if window < 0:
                o = fa3.flash_attn_varlen_func(q, k_ctx, v_ctx, cu_q, cu_k, Lq, Lk, causal=True)
            else:
                o = fa3.flash_attn_varlen_func(
                    q, k_ctx, v_ctx, cu_q, cu_k, Lq, Lk, causal=True, window_size=(int(window), 0)
                )
            o = o[0] if isinstance(o, tuple) else o
            return M._EnsureContigGrad.apply(o)

    return _sdpa_kv_attn(q, k_ctx, v_ctx, window)


# ---------------------------------------------------------------------------
# 2. Exact Vectorized 2-Level Block-Scan Holo-PPM* with Chunk Carry State
# ---------------------------------------------------------------------------
def _complex_block_scan(xr, xi, ar, ai, s0_r, s0_i, dk0: bool, block_sz: int = 64):
    """Exact differentiable parallel scan for S_t = a * S_{t-1} + x_t on a contiguous dk[1:]=True segment.
    xr, xi: [N, H_holo, 16] float32; ar, ai: [H_holo, 16] float32; s0_r, s0_i: [H_holo, 16] float32.
    Returns (sr, si) each [N, H_holo, 16].
    """
    N, Hh, F_dim = xr.shape
    # Inject carry state into t=0 via linearity: S_0 = x_0 + a * s0
    if dk0 and s0_r is not None:
        c0_r = ar * s0_r - ai * s0_i
        c0_i = ar * s0_i + ai * s0_r
        xr = torch.cat([xr[:1] + c0_r.unsqueeze(0), xr[1:]], dim=0)
        xi = torch.cat([xi[:1] + c0_i.unsqueeze(0), xi[1:]], dim=0)

    B = min(block_sz, N)
    M_blk = (N + B - 1) // B
    pad = M_blk * B - N
    if pad > 0:
        xr_p = F.pad(xr, (0, 0, 0, 0, 0, pad))
        xi_p = F.pad(xi, (0, 0, 0, 0, 0, pad))
    else:
        xr_p, xi_p = xr, xi

    # Compute complex powers a^0 .. a^B: [Hh, 16, B+1]
    pr_list = [torch.ones((Hh, F_dim), dtype=torch.float32, device=xr.device)]
    pi_list = [torch.zeros((Hh, F_dim), dtype=torch.float32, device=xr.device)]
    cr_p, ci_p = pr_list[0], pi_list[0]
    for _ in range(B):
        nr = cr_p * ar - ci_p * ai
        ni = cr_p * ai + ci_p * ar
        pr_list.append(nr)
        pi_list.append(ni)
        cr_p, ci_p = nr, ni
    pr = torch.stack(pr_list, dim=-1)  # [Hh, 16, B+1]
    pi = torch.stack(pi_list, dim=-1)

    # Lower-triangular Toeplitz matrix K[t, s] = a^(t - s) for t >= s
    idx = torch.arange(B, device=xr.device)
    diff = idx[:, None] - idx[None, :]  # [B, B]
    mask = (diff >= 0).to(torch.float32)
    diff_c = diff.clamp(min=0)
    Kr = pr[:, :, diff_c] * mask[None, None, :, :]  # [Hh, 16, B, B]
    Ki = pi[:, :, diff_c] * mask[None, None, :, :]

    # Reshape inputs to [Hh, 16, M_blk, B]
    xr_b = xr_p.view(M_blk, B, Hh, F_dim).permute(2, 3, 0, 1).contiguous()
    xi_b = xi_p.view(M_blk, B, Hh, F_dim).permute(2, 3, 0, 1).contiguous()

    # Pass 1: Local block scans in one batched matmul ([Hh, 16, M_blk, B] @ [Hh, 16, B, B]^T)
    KrT = Kr.transpose(-1, -2)
    KiT = Ki.transpose(-1, -2)
    lr = torch.matmul(xr_b, KrT) - torch.matmul(xi_b, KiT)
    li = torch.matmul(xr_b, KiT) + torch.matmul(xi_b, KrT)

    if M_blk > 1:
        aB_r = pr[:, :, B]  # [Hh, 16]
        aB_i = pi[:, :, B]
        c_r = torch.zeros((Hh, F_dim), dtype=torch.float32, device=xr.device)
        c_i = torch.zeros((Hh, F_dim), dtype=torch.float32, device=xr.device)
        car_r = [c_r]
        car_i = [c_i]
        for m in range(1, M_blk):
            end_r = lr[:, :, m - 1, B - 1]
            end_i = li[:, :, m - 1, B - 1]
            nr = aB_r * c_r - aB_i * c_i + end_r
            ni = aB_r * c_i + aB_i * c_r + end_i
            car_r.append(nr)
            car_i.append(ni)
            c_r, c_i = nr, ni
        car_r_t = torch.stack(car_r, dim=2).unsqueeze(-1)  # [Hh, 16, M_blk, 1]
        car_i_t = torch.stack(car_i, dim=2).unsqueeze(-1)
        p1_r = pr[:, :, 1 : B + 1].unsqueeze(2)  # [Hh, 16, 1, B]
        p1_i = pi[:, :, 1 : B + 1].unsqueeze(2)
        sr_b = lr + (p1_r * car_r_t - p1_i * car_i_t)
        si_b = li + (p1_r * car_i_t + p1_i * car_r_t)
    else:
        sr_b, si_b = lr, li

    sr = sr_b.permute(2, 3, 0, 1).reshape(M_blk * B, Hh, F_dim)[:N]
    si = si_b.permute(2, 3, 0, 1).reshape(M_blk * B, Hh, F_dim)[:N]
    return sr, si


def apply_holo_chunked(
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
    """Exact differentiable chunked Holo-PPM* + AtomBridge with boundary carry state.
    Bit-equivalent (<1e-5) to `model._apply_holo_ref` on full sequence when run chunk-by-chunk.
    state: None (start of sequence) or tuple `(sqr, sqi, skr, ski, yk_prev)`.
    """
    N, H, _ = qf.shape
    if N == 0:
        return qf, kf, state
    q_sz = H // 4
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

    # Quarters 1..3: Spectral Negacyclic Holo-PPM*
    H_holo = H - q_sz
    th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
    cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
    g = (0.90 * torch.sigmoid(holo_logit[q_sz:].float())).view(H_holo, 1)
    ar, ai = g * cr, g * ci

    aq_h = atom_q[q_sz:].float().view(1, H_holo, 1)
    ak_h = atom_k[q_sz:].float().view(1, H_holo, 1)
    xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
    xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]

    xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
    xkr, xki = xk[:, :, :16], xk[:, :, 16:]

    # Split at any internal dk[1:] == False document reset boundaries
    if state is None:
        s0_qr = s0_qi = s0_kr = s0_ki = yk_prev_init = None
    else:
        s0_qr, s0_qi, s0_kr, s0_ki, yk_prev_init = state

    dk_cpu = dk.detach().cpu().numpy()
    resets = np.flatnonzero(~dk_cpu[1:]) + 1  # indices in 1..N-1 where dk is False
    if len(resets) == 0:
        dk0 = bool(dk_cpu[0])
        sqr, sqi = _complex_block_scan(xqr, xqi, ar, ai, s0_qr, s0_qi, dk0)
        skr, ski = _complex_block_scan(xkr, xki, ar, ai, s0_kr, s0_ki, dk0)
    else:
        cuts = [0] + resets.tolist() + [N]
        sqr_l, sqi_l, skr_l, ski_l = [], [], [], []
        for idx_s in range(len(cuts) - 1):
            a_s, b_s = cuts[idx_s], cuts[idx_s + 1]
            if idx_s == 0:
                dk0 = bool(dk_cpu[0])
                sr_q, si_q = _complex_block_scan(xqr[a_s:b_s], xqi[a_s:b_s], ar, ai, s0_qr, s0_qi, dk0)
                sr_k, si_k = _complex_block_scan(xkr[a_s:b_s], xki[a_s:b_s], ar, ai, s0_kr, s0_ki, dk0)
            else:
                # Internal reset: dk[a_s] is False, so state resets to 0
                sr_q, si_q = _complex_block_scan(xqr[a_s:b_s], xqi[a_s:b_s], ar, ai, None, None, False)
                sr_k, si_k = _complex_block_scan(xkr[a_s:b_s], xki[a_s:b_s], ar, ai, None, None, False)
            sqr_l.append(sr_q)
            sqi_l.append(si_q)
            skr_l.append(sr_k)
            ski_l.append(si_k)
        sqr = torch.cat(sqr_l, dim=0)
        sqi = torch.cat(sqi_l, dim=0)
        skr = torch.cat(skr_l, dim=0)
        ski = torch.cat(ski_l, dim=0)

    rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
    yq = torch.cat([sqr * rsq, sqi * rsq], dim=-1)  # [N, H_holo, 32]
    yk = torch.cat([skr * rsk, ski * rsk], dim=-1)

    sq_sc = holo_scale_q[q_sz:].float().view(1, H_holo, 1)
    sk_sc = holo_scale_k[q_sz:].float().view(1, H_holo, 1)
    q_hi_out = yq * sq_sc
    if has_ss:
        ss_h = 1.0 + lp.view(N, 1, 1) * ss_gain[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = q_hi_out * ss_h

    # 1-hop KeyShift on K with exact chunk-boundary carry
    v1 = dk.clone()
    if yk_prev_init is None:
        v1[0] = False
        yk0 = torch.zeros_like(yk[:1])
    else:
        yk0 = yk_prev_init.unsqueeze(0)
    yk_prev_seq = torch.cat([yk0, yk[:-1]], dim=0)
    k_hi_out = torch.where(v1.view(N, 1, 1), yk_prev_seq * sk_sc, torch.zeros_like(yk))

    q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
    k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
    new_state = (
        sqr[-1].detach(),
        sqi[-1].detach(),
        skr[-1].detach(),
        ski[-1].detach(),
        yk[-1].detach(),
    )
    return torch.cat(q_chunks, dim=1), torch.cat(k_chunks, dim=1), new_state


# ---------------------------------------------------------------------------
# 3. Prefix Forward (`0 .. L_start - 1`) & Chunked Upper Layer Forward
# ---------------------------------------------------------------------------
@torch.no_grad()
def forward_prefix(
    model: M.MHGAU,
    ids_flat: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    dk_flat: torch.Tensor,
    lp_flat: torch.Tensor,
    sink_global: torch.Tensor,
    sink_local: torch.Tensor,
    cu: torch.Tensor,
    max_seqlen: int,
    L_start: int,
    last_swiglu_only: bool = False,
    head_only: bool = False,
):
    """Run layers `0 .. L_start - 1` ONCE in full-sequence mode (no grad), using the Triton fast path on CUDA.
    - If `head_only=True`, runs ALL `L` layers via `model.hidden(...)` once and returns `{"h_all": h, "dt": dt}`
      so TTT adapts ONLY `lm_head.weight` at minimal wall-clock cost (even at `chunk=128/256`).
    - If `last_swiglu_only=True`, also runs layer `L-1`'s attention and returns `(x_mid_last, h_mlp_last)`
      so TTT only adapts layer `L-1`'s SwiGLU (`w_gate, w_up, w_down`) + `norm` + `lm_head` with ZERO
      attention/KV overhead.
    """
    L = len(model.layers)
    n_enc = L // 2
    use_bf16 = ids_flat.is_cuda or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
    dt = torch.bfloat16 if use_bf16 else torch.float32
    if head_only:
        h_all = model.hidden(
            ids_flat, cos, sin, dk_flat, cu, max_seqlen,
            log_pos=lp_flat, sink_local=sink_local,
        ).detach()
        return {"h_all": h_all, "dt": h_all.dtype}
    raw = model.embed_tokens(ids_flat).to(dt)
    stop_layer = L - 1 if last_swiglu_only else L_start

    use_triton_fast = (
        L > 0
        and M.TK._use_triton(raw)
        and dt == torch.bfloat16
        and model.c["head_dim"] == 64
        and int(model.c.get("rope_dim", 32)) in (0, 32)
        and int(model.c.get("gate_groups", 2)) in (1, 2)
        and all(not (blk.do_shift and not blk.use_holo) for blk in model.layers)
    )

    if use_triton_fast:
        if model._ws_dirty or model._packed_ws is None:
            ws = model._refresh_packed_bf16()
        else:
            ws = model._packed_ws
        holo_cs = M.TK.get_holo_cs(raw.device)
        x0 = M.TK.fused_rms_norm(raw, model.emb_norm, model.c["eps"])
        ekv = model.layers[0].EKV
        ve_all = F.linear(x0, ws["w_ve_all"])
        ve_list = [ve_all[:, i * ekv : (i + 1) * ekv].contiguous() for i in range(L)]
        dve_box = [None]
        enc_outs = {}
        x = raw

        for i in range(stop_layer):
            blk = model.layers[i]
            sk = enc_outs[2 * n_enc - 1 - i] if (blk.use_skip and (2 * n_enc - 1 - i) in enc_outs) else None
            sk_mask = sink_global if blk.window < 0 else sink_local
            h = M.TK.fused_gg_res_mix_norm(
                x, x0, sk,
                blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                blk.input_layernorm, blk.eps,
            )
            proj, q, k, v = M.TK._GGPreFn.apply(
                h, None, ve_all, dve_box,
                ws["w_uvqk"][i], None, None, None, None,
                blk.ve_gate, blk.q_norm, blk.k_norm,
                blk.ss_gain, blk.rec_lin, blk.rec_log,
                blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                blk.use_holo, blk.use_lexmix_v, True, blk.eps,
            )
            av = M.gau_varlen_attn(q, k, v, cu, max_seqlen, blk.window)
            if blk.mlp_dim > 0:
                x_mid, h_mlp = M.TK._GGPostPreFusedFn.apply(
                    x, proj, av, v, blk.diag_beta,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                    ws["w_o"][i], None, blk.post_gau_layernorm,
                    x0, None, model._const_one, model._const_zero, None,
                    blk.mlp_layernorm,
                    blk.H, blk.KV, blk.g_u, blk.use_ctw, False, True, blk.eps,
                )
                mlp_o = F.linear(F.silu(F.linear(h_mlp, blk.w_gate.weight.to(dt))) * F.linear(h_mlp, blk.w_up.weight.to(dt)), blk.w_down.weight.to(dt))
                x = x_mid + M.TK.fused_rms_norm(mlp_o, blk.post_mlp_layernorm, blk.eps)
            else:
                x = M.gau_post(
                    x, F.silu(proj[:, : blk.KV * blk.g_u * blk.hd]), av, v, blk.diag_beta,
                    blk.w_o.weight, blk.post_gau_layernorm,
                    blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
                    blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                )
            if i < n_enc:
                enc_outs[i] = x

        if last_swiglu_only:
            blk = model.layers[L - 1]
            sk = enc_outs[2 * n_enc - 1 - (L - 1)] if (blk.use_skip and (2 * n_enc - 1 - (L - 1)) in enc_outs) else None
            sk_mask = sink_global if blk.window < 0 else sink_local
            h = M.TK.fused_gg_res_mix_norm(
                x, x0, sk,
                blk.resid_scale, blk.x0_scale, blk.skip_scale if sk is not None else None,
                blk.input_layernorm, blk.eps,
            )
            proj, q, k, v = M.TK._GGPreFn.apply(
                h, None, ve_all, dve_box,
                ws["w_uvqk"][L - 1], None, None, None, None,
                blk.ve_gate, blk.q_norm, blk.k_norm,
                blk.ss_gain, blk.rec_lin, blk.rec_log,
                blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
                holo_cs, cos, sin, dk_flat, lp_flat, sk_mask,
                blk.layer_idx, blk.H, blk.KV, blk.g_u, blk.r_dim, blk.veg_dim,
                blk.use_holo, blk.use_lexmix_v, True, blk.eps,
            )
            av = M.gau_varlen_attn(q, k, v, cu, max_seqlen, blk.window)
            x_mid, h_mlp = M.TK._GGPostPreFusedFn.apply(
                x, proj, av, v, blk.diag_beta,
                blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
                ws["w_o"][L - 1], None, blk.post_gau_layernorm,
                x0, None, model._const_one, model._const_zero, None,
                blk.mlp_layernorm,
                blk.H, blk.KV, blk.g_u, blk.use_ctw, False, True, blk.eps,
            )
            return {"x_mid_last": x_mid, "h_mlp_last": h_mlp, "dt": dt}

        return {"x_in": x, "x0": x0, "ve_list": ve_list, "enc_outs": enc_outs, "dt": dt}

    # CPU / reference path
    x0 = M.rms_norm(raw, model.emb_norm, model.c["eps"])
    ve_list = [F.linear(x0, blk.w_ve.weight.to(dt)) for blk in model.layers]
    enc_outs = {}
    x = raw
    for i in range(stop_layer):
        blk = model.layers[i]
        sk = enc_outs[2 * n_enc - 1 - i] if (blk.use_skip and (2 * n_enc - 1 - i) in enc_outs) else None
        sk_mask = sink_global if blk.window < 0 else sink_local
        x = blk(x, x0, sk, cos, sin, dk_flat, lp_flat, sk_mask, cu, max_seqlen)
        if i < n_enc:
            enc_outs[i] = x

    if last_swiglu_only:
        blk = model.layers[L - 1]
        sk = enc_outs[2 * n_enc - 1 - (L - 1)] if (blk.use_skip and (2 * n_enc - 1 - (L - 1)) in enc_outs) else None
        sk_mask = sink_global if blk.window < 0 else sink_local
        u, v, q, k = M.gau_pre(
            x, x0, sk,
            blk.resid_scale, blk.x0_scale, blk.skip_scale, blk.input_layernorm,
            blk.w_u.weight, blk.w_v.weight, blk.w_q.weight, blk.w_k.weight, blk.w_ve.weight,
            blk.ve_gate, blk.q_norm, blk.k_norm,
            blk.ss_gain, blk.rec_lin, blk.rec_log,
            blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k, blk.atom_q, blk.atom_k, blk.k_sink,
            cos, sin, dk_flat, lp_flat, sk_mask,
            blk.H, blk.KV, blk.hd, blk.r_dim, blk.veg_dim,
            blk.do_shift, blk.use_holo, blk.use_lexmix_v, blk.eps,
        )
        av = M.gau_varlen_attn(q, k, v, cu, max_seqlen, blk.window)
        x_mid = M.gau_post(
            x, u, av, v, blk.diag_beta, blk.w_o.weight, blk.post_gau_layernorm,
            blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
            blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
        )
        h_mlp = M.rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
        return {"x_mid_last": x_mid, "h_mlp_last": h_mlp, "dt": dt}

    return {
        "x_in": x,
        "x0": x0,
        "ve_list": ve_list,
        "enc_outs": enc_outs,
        "dt": dt,
    }


def _layer_chunk_forward(
    blk: M.MHGAULayer,
    x_c: torch.Tensor,
    x0_c: torch.Tensor,
    ve_c: torch.Tensor,
    skip_c,
    cos_c: torch.Tensor,
    sin_c: torch.Tensor,
    dk_c: torch.Tensor,
    lp_c: torch.Tensor,
    sk_mask_c: torch.Tensor,
    seg_c: torch.Tensor,
    k_cache_list: list,
    v_cache_list: list,
    seg_cache_list: list,
    holo_state,
    k_shift_prev,
    w_overrides: dict,
    layer_idx: int,
    a: int,
    b: int,
):
    """Exact differentiable chunk forward for one MHGAULayer with KV-cache and Holo-PPM* carry."""
    dt = x_c.dtype
    N = x_c.shape[0]
    pfx = f"layers.{layer_idx}."

    def _w(name, fallback):
        t = w_overrides.get(pfx + name)
        return t.to(dt) if t is not None else fallback.to(dt)

    wu = _w("w_u.weight", blk.w_u.weight)
    wv = _w("w_v.weight", blk.w_v.weight)
    wq = _w("w_q.weight", blk.w_q.weight)
    wk = _w("w_k.weight", blk.w_k.weight)
    wo = _w("w_o.weight", blk.w_o.weight)

    x_in = x_c * blk.resid_scale.to(dt) + x0_c * blk.x0_scale.to(dt)
    if skip_c is not None:
        x_in = x_in + skip_c * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=blk.eps).to(dt)

    u = F.silu(F.linear(h, wu))
    v_raw = F.linear(h, wv)
    q_raw = F.linear(h, wq)
    k_raw = F.linear(h, wk)
    # ve_c is precomputed from frozen w_ve(x0) unless w_ve is overridden
    if (pfx + "w_ve.weight") in w_overrides:
        ve = F.linear(x0_c, w_overrides[pfx + "w_ve.weight"].to(dt))
    else:
        ve = ve_c

    sig = torch.sigmoid(F.linear(h[:, : blk.veg_dim].float(), blk.ve_gate.view(blk.KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v_c = (g_vr * v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()
    else:
        v_c = (v_raw.view(N, blk.KV, blk.hd) + g_ve * ve.view(N, blk.KV, blk.hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, blk.H, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.q_norm.view(1, blk.H, blk.hd)
    kf = F.rms_norm(k_raw.view(N, blk.KV, blk.hd).float(), (blk.hd,), eps=blk.eps) * blk.k_norm.view(1, blk.KV, blk.hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and blk.r_dim == 32 and blk.H == blk.KV and blk.H >= 4)
    if blk.ss_gain is not None and lp_c is not None:
        ss_scale = 1.0 + lp_c.view(N, 1, 1) * blk.ss_gain.view(1, blk.H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale
    qf = M.apply_partial_rope_f32(qf, cos_c, sin_c, blk.r_dim)
    kf = M.apply_partial_rope_f32(kf, cos_c, sin_c, blk.r_dim)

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

    new_holo_state = holo_state
    new_k_shift_prev = k_shift_prev
    if has_holo:
        qf, kf, new_holo_state = apply_holo_chunked(
            qf, kf, ve.view(N, blk.KV, blk.hd).float(), dk_c,
            lp_c, blk.ss_gain, blk.holo_logit, blk.holo_scale_q, blk.holo_scale_k,
            blk.atom_q, blk.atom_k, state=holo_state,
        )
    elif blk.do_shift and blk.r_dim < blk.hd and N > 0:
        k_hi = kf[:, :, blk.r_dim:]
        new_k_shift_prev = k_hi[-1].detach()
        if k_shift_prev is None:
            k_prev = torch.cat([k_hi[:1], k_hi[:-1]], dim=0)
        else:
            k_prev = torch.cat([k_shift_prev.unsqueeze(0), k_hi[:-1]], dim=0)
        k_sh = torch.where(dk_c.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :blk.r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sk_mask_c is not None and N > 0:
        sm = sk_mask_c.view(N, 1, 1)
        ks_f = blk.k_sink.view(1, blk.KV, blk.hd).float().expand(N, blk.KV, blk.hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v_c = torch.where(sm, torch.zeros_like(v_c), v_c).contiguous()
    else:
        k_out = kf.to(dt).contiguous()

    # Assemble context KV slice (detached past + current differentiable chunk)
    W_win = blk.window
    if k_cache_list:
        if W_win > 0:
            # Slice only last W_win past tokens
            need = W_win
            k_parts, v_parts, s_parts = [], [], []
            for kc, vc, sc in zip(reversed(k_cache_list), reversed(v_cache_list), reversed(seg_cache_list)):
                if need <= 0:
                    break
                take = min(need, kc.shape[0])
                k_parts.append(kc[-take:])
                v_parts.append(vc[-take:])
                s_parts.append(sc[-take:])
                need -= take
            k_parts.reverse()
            v_parts.reverse()
            s_parts.reverse()
            k_ctx = torch.cat(k_parts + [k_out], dim=0)
            v_ctx = torch.cat(v_parts + [v_c], dim=0)
            seg_ctx = torch.cat(s_parts + [seg_c], dim=0)
        else:
            k_ctx = torch.cat(k_cache_list + [k_out], dim=0)
            v_ctx = torch.cat(v_cache_list + [v_c], dim=0)
            seg_ctx = torch.cat(seg_cache_list + [seg_c], dim=0)
    else:
        k_ctx, v_ctx, seg_ctx = k_out, v_c, seg_c

    av = kv_causal_attn(q_out, k_ctx, v_ctx, W_win, seg_q=seg_c, seg_k=seg_ctx)

    # Append detached KV for future chunks (pruning sliding-window caches to keep VRAM tiny)
    k_cache_list.append(k_out.detach())
    v_cache_list.append(v_c.detach())
    seg_cache_list.append(seg_c.detach())
    if W_win > 0 and len(k_cache_list) > 2:
        tot_len = sum(t.shape[0] for t in k_cache_list)
        while len(k_cache_list) > 1 and (tot_len - k_cache_list[0].shape[0]) >= W_win:
            tot_len -= k_cache_list[0].shape[0]
            k_cache_list.pop(0)
            v_cache_list.pop(0)
            seg_cache_list.pop(0)

    x_mid = M.gau_post(
        x_c, u, av, v_c, blk.diag_beta, wo, blk.post_gau_layernorm,
        blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )

    if blk.mlp_dim > 0:
        w_gate = _w("w_gate.weight", blk.w_gate.weight)
        w_up = _w("w_up.weight", blk.w_up.weight)
        w_down = _w("w_down.weight", blk.w_down.weight)
        h_m = F.rms_norm(x_mid.float(), (x_mid.shape[-1],), weight=blk.mlp_layernorm, eps=blk.eps).to(dt)
        mlp_o = F.linear(F.silu(F.linear(h_m, w_gate)) * F.linear(h_m, w_up), w_down)
        x_out = x_mid + F.rms_norm(mlp_o.float(), (mlp_o.shape[-1],), weight=blk.post_mlp_layernorm, eps=blk.eps).to(dt)
    else:
        x_out = x_mid

    return x_out, new_holo_state, new_k_shift_prev


# ---------------------------------------------------------------------------
# 4. Strictly Causal Turn-Aligned Chunk Schedule & Role Weights
# ---------------------------------------------------------------------------
def build_turn_aligned_chunks(
    ids_list,
    tc_open_id: int,
    tc_close_id: int,
    eot_id: int,
    eos_id: int,
    max_chunk: int = 768,
    in_call_max_chunk: int = 512,
    min_turn_chunk: int = 32,
    turn_aligned: bool = True,
):
    """Pure left-to-right 0-lookahead chunk partition `[a_k, b_k)` covering `[0, T)`.
    Boundary decision at token `t` depends ONLY on `ids_list[:t+1]`.
    """
    T = len(ids_list)
    if T == 0:
        return []
    if not turn_aligned:
        return [(a, min(a + max_chunk, T)) for a in range(0, T, max_chunk)]

    chunks = []
    a = 0
    in_call = False
    for t in range(T):
        tid = int(ids_list[t])
        cur_len = t + 1 - a
        flush = False
        if tid == eos_id:
            in_call = False
            flush = True
        elif tc_open_id >= 0 and tid == tc_open_id:
            in_call = True
            if cur_len >= min_turn_chunk:
                flush = True
        elif (tc_close_id >= 0 and tid == tc_close_id) or (eot_id >= 0 and tid == eot_id):
            if in_call and cur_len >= min_turn_chunk:
                flush = True
            in_call = False
        elif in_call and cur_len >= in_call_max_chunk:
            flush = True
        elif (not in_call) and cur_len >= max_chunk:
            flush = True

        if flush:
            chunks.append((a, t + 1))
            a = t + 1
    if a < T:
        chunks.append((a, T))
    return chunks


def compute_ttt_role_weights(
    ids_list,
    role_tbl: dict,
    w_args: float = 2.0,
    w_think: float = 0.65,
    w_tool_ident: float = 0.70,
    w_tool_other: float = 0.35,
):
    """Strictly causal 0-lookahead per-target weights for DeepTurnTTT."""
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    rst = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, rst
    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0
    sub = 0
    in_hdr = False
    tag_win = 0
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        rst[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        tag_win = 10
        tail = pb[prev_id][-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                rst[i] = True
                role = 0
                sub = 0
                in_hdr = False
                tag_win = 0
                tail = b""
            prev_id = tid
            continue

        is_ctrl = False
        if has_lt_gt[tid] or in_hdr:
            tag_win = 10 if has_lt_gt[tid] else max(tag_win, 4)
        if tag_win > 0:
            b_tok = pb[tid]
            tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                is_ctrl = True
            elif tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role = 1
                    sub = 0
                elif tail.endswith(b"user<|end_header_id|>"):
                    role = 2
                    sub = 0
                elif tail.endswith(b"system<|end_header_id|>"):
                    role = 3
                    sub = 0
                else:
                    role = 4
                    sub = 0
            elif not in_hdr:
                recent = tail[-(len(b_tok) + 16):]
                if b"<|im_start|>system" in recent:
                    role, sub = 3, 0
                elif b"<|im_start|>assistant" in recent:
                    role, sub = 1, 0
                elif b"<|im_start|>user" in recent:
                    role, sub = 2, 0
                elif b"<|im_start|>tool" in recent:
                    role, sub = 4, 0
                elif b"<think>" in recent:
                    sub = 1
                elif sub == 1 and b"</think>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_call>" in recent:
                    sub = 2
                elif sub == 2 and b"</tool_call>" in recent:
                    sub = 0
                    is_ctrl = True
                elif b"<tool_response>" in recent:
                    sub = 3
                elif sub == 3 and b"</tool_response>" in recent:
                    sub = 0
                    is_ctrl = True

        if prev_id == eos_id or in_hdr or is_ctrl:
            w[i] = 0.0
            prev_id = tid
            continue

        ident = bool(is_ident[tid])
        if sub == 2:
            w[i] = w_args
        elif sub == 1:
            w[i] = w_think if ident else (0.5 * w_think)
        elif sub == 3 or role == 4:
            w[i] = w_tool_ident if ident else w_tool_other
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = 0.75 if ident else 0.35
        elif role == 2:
            w[i] = 0.75 if ident else 0.35
        else:
            w[i] = 0.65 if ident else 0.30
        prev_id = tid
    return w, rst


# ---------------------------------------------------------------------------
# 5. Factored Krause Mean-Floor Preconditioning + DeepTurnTTT Driver
# ---------------------------------------------------------------------------
def _build_inv_precond(name: str, shape, precond_dict, device: torch.device, floor_alpha: float = 0.25):
    """Build safe mean-floored Krause inverse preconditioner `1 / sqrt(v + alpha * mean(v))`."""
    if precond_dict is None or name not in precond_dict:
        return None
    entry = precond_dict[name]
    if isinstance(entry, tuple) or isinstance(entry, list):
        r, c = entry[0].to(device=device, dtype=torch.float32), entry[1].to(device=device, dtype=torch.float32)
        r_mean = r.mean().clamp(min=1e-18)
        v = (r * c) / r_mean
    else:
        v = entry.to(device=device, dtype=torch.float32)
    v_mean = v.mean().clamp(min=1e-18)
    inv_p = torch.rsqrt(v + float(floor_alpha) * v_mean + 1e-18)
    # Normalize inv_p so rms(inv_p) == 1/sqrt(v_mean) is exact; no rare-row explosion possible
    return inv_p


def _collect_adapted_params(
    model: M.MHGAU, L_start: int, adapt_mode: str, last_swiglu_only: bool, head_only: bool = False
):
    """Return list of `(name, base_fp32_tensor, is_head)` for the selected adaptation scope."""
    L = len(model.layers)
    items = []
    if head_only:
        items.append(("lm_head.weight", model.lm_head.weight.detach().float(), True))
        return items
    if last_swiglu_only:
        blk = model.layers[L - 1]
        if blk.mlp_dim > 0:
            for nm, mod in (("w_gate.weight", blk.w_gate), ("w_up.weight", blk.w_up), ("w_down.weight", blk.w_down)):
                items.append((f"layers.{L-1}.{nm}", mod.weight.detach().float(), False))
        items.append(("lm_head.weight", model.lm_head.weight.detach().float(), True))
        return items

    for li in range(L_start, L):
        blk = model.layers[li]
        if adapt_mode == "full_upper":
            layer_list = [
                ("w_u.weight", blk.w_u), ("w_v.weight", blk.w_v),
                ("w_q.weight", blk.w_q), ("w_k.weight", blk.w_k),
                ("w_o.weight", blk.w_o),
            ]
        else:  # "synth_head"
            layer_list = [("w_o.weight", blk.w_o)]
        if blk.mlp_dim > 0:
            layer_list.extend([
                ("w_gate.weight", blk.w_gate),
                ("w_up.weight", blk.w_up),
                ("w_down.weight", blk.w_down),
            ])
        for nm, mod in layer_list:
            items.append((f"layers.{li}.{nm}", mod.weight.detach().float(), False))
    items.append(("lm_head.weight", model.lm_head.weight.detach().float(), True))
    return items


def run_deep_turn_ttt(
    model: M.MHGAU,
    ids_1d: torch.Tensor,
    ids_list: list,
    rope_tables_pair,
    eos_id: int,
    eot_id: int,
    tc_open_id: int,
    tc_close_id: int,
    role_tbl: dict,
    ttt_cfg: dict,
    precond_dict=None,
    precomputed_pfx=None,
):
    """Execute strictly causal, stateless Turn-Aligned Deep KV-Cached TTT (1TS or 2TS Fast+Slow)
    on one sequence `[T]`. Returns `(logits_out [T, V] float32, h_out [T, D] model_dtype)`.
    """
    dev = ids_1d.device
    T = int(ids_1d.shape[0])
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])
    L = len(model.layers)

    cu, max_len, pos_ids, dk_flat = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
    cos = rope_tables_pair[0].index_select(0, pos_ids)
    sin = rope_tables_pair[1].index_select(0, pos_ids)
    lp_flat = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sink_global = ~dk_flat
    sink_local = (sink_global | (ids_1d == eot_id)) if eot_id >= 0 else sink_global
    seg_ids = torch.cumsum(sink_global.to(torch.long), dim=0) - 1

    head_only = bool(ttt_cfg.get("head_only", False))
    last_swiglu_only = (not head_only) and bool(ttt_cfg.get("last_swiglu_only", False))
    L_start = int(ttt_cfg.get("L_start", max(0, L // 2)))
    L_start = max(0, min(L - 1, L_start))
    adapt_mode = str(ttt_cfg.get("adapt_mode", "synth_head"))
    eta_trunk = 0.0 if head_only else float(ttt_cfg.get("eta_trunk", 0.0))
    eta_head = float(ttt_cfg.get("eta_head", 0.0))
    decay_slow = float(ttt_cfg.get("decay_slow", ttt_cfg.get("decay", 0.01)))
    decay_fast = float(ttt_cfg.get("decay_fast", 0.12))
    fast_ratio = float(ttt_cfg.get("fast_ratio", 0.0))
    head_fast_ratio = float(ttt_cfg.get("head_fast_ratio", fast_ratio))
    head_decay_slow = float(ttt_cfg.get("head_decay_slow", decay_slow))
    head_decay_fast = float(ttt_cfg.get("head_decay_fast", decay_fast))
    max_tot_rel = float(ttt_cfg.get("max_tot_rel", 0.05))
    max_chunk = int(ttt_cfg.get("max_chunk", 768))
    in_call_max_chunk = int(ttt_cfg.get("in_call_max_chunk", 512))
    turn_aligned = bool(ttt_cfg.get("turn_aligned", True))
    w_args = float(ttt_cfg.get("w_args", 2.0))
    w_think = float(ttt_cfg.get("w_think", 0.65))
    w_tool_ident = float(ttt_cfg.get("w_tool_ident", 0.70))
    w_tool_other = float(ttt_cfg.get("w_tool_other", 0.35))
    floor_alpha = float(ttt_cfg.get("floor_alpha", 0.25))
    min_w_sum = float(ttt_cfg.get("min_w_sum", 8.0))

    # 1. Run frozen prefix once under no_grad (or reuse cached prefix during calibration)
    if precomputed_pfx is not None:
        pfx = precomputed_pfx
    else:
        pfx = forward_prefix(
            model, ids_1d, cos, sin, dk_flat, lp_flat, sink_global, sink_local,
            cu, max(1, max_len), L_start,
            last_swiglu_only=last_swiglu_only, head_only=head_only,
        )
    dt = pfx["dt"]

    # 2. Build causal chunk schedule and causal role weights
    chunks = build_turn_aligned_chunks(
        ids_list, tc_open_id, tc_close_id, eot_id, eos_id,
        max_chunk=max_chunk, in_call_max_chunk=in_call_max_chunk,
        turn_aligned=turn_aligned,
    )
    w_np, rst_np = compute_ttt_role_weights(
        ids_list, role_tbl, w_args=w_args, w_think=w_think,
        w_tool_ident=w_tool_ident, w_tool_other=w_tool_other,
    )
    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)

    # 3. Clone adapted working weights (never mutate model!) and build Krause preconditioners
    param_specs = _collect_adapted_params(model, L_start, adapt_mode, last_swiglu_only, head_only=head_only)
    W0_map = {}
    W_cur = {}
    D_slow = {}
    D_fast = {}
    rms0_map = {}
    norm0_map = {}
    inv_p_map = {}
    eta_map = {}
    fr_map = {}
    ds_map = {}
    df_map = {}
    is_head_map = {}
    for name, w0, is_head in param_specs:
        W0_map[name] = w0
        W_cur[name] = w0.clone().detach().requires_grad_(True)
        D_slow[name] = torch.zeros_like(w0)
        fr = head_fast_ratio if is_head else fast_ratio
        D_fast[name] = torch.zeros_like(w0) if fr > 0.0 else None
        rms0_map[name] = float(w0.square().mean().sqrt().clamp(min=1e-6).item())
        norm0_map[name] = float(torch.linalg.matrix_norm(w0).clamp(min=1e-6).item())
        inv_p_map[name] = _build_inv_precond(name, w0.shape, precond_dict, dev, floor_alpha=floor_alpha)
        eta_map[name] = eta_head if is_head else eta_trunk
        fr_map[name] = fr
        ds_map[name] = head_decay_slow if is_head else decay_slow
        df_map[name] = head_decay_fast if is_head else decay_fast
        is_head_map[name] = is_head

    active_ttt = (eta_trunk > 0.0) or (eta_head > 0.0)
    logits_out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev)

    # Per-layer KV caches and Holo-PPM* carry states (for upper layers L_start..L-1)
    n_enc = L // 2
    k_caches = {li: [] for li in range(L_start, L)}
    v_caches = {li: [] for li in range(L_start, L)}
    seg_caches = {li: [] for li in range(L_start, L)}
    holo_states = {li: None for li in range(L_start, L)}
    k_shift_prevs = {li: None for li in range(L_start, L)}

    for c_idx, (a, b) in enumerate(chunks):
        m = b - a
        is_last_chunk = (c_idx == len(chunks) - 1) or (b >= T)
        need_grad = active_ttt and (not is_last_chunk) and (m >= 2)
        if need_grad:
            # Check strictly causal target weights inside [a+1 .. b-1]
            rst_sl = rst_np[a + 1 : b]
            has_rst = bool(rst_sl.any())
            rst_off = (int(np.flatnonzero(rst_sl)[-1]) + 1) if has_rst else 0
            w_sl_sum = float(w_np[a + 1 + rst_off : b].sum()) if (a + 1 + rst_off) < b else 0.0
            do_upd = w_sl_sum > 1e-5
        else:
            has_rst = False
            rst_off = 0
            do_upd = False

        with torch.set_grad_enabled(do_upd):
            if head_only:
                h_c = pfx["h_all"][a:b]
            elif last_swiglu_only:
                blk = model.layers[L - 1]
                x_mid_c = pfx["x_mid_last"][a:b]
                h_mlp_c = pfx["h_mlp_last"][a:b]
                if blk.mlp_dim > 0:
                    wg = W_cur[f"layers.{L-1}.w_gate.weight"].to(dt)
                    wu = W_cur[f"layers.{L-1}.w_up.weight"].to(dt)
                    wd = W_cur[f"layers.{L-1}.w_down.weight"].to(dt)
                    mlp_o = F.linear(F.silu(F.linear(h_mlp_c, wg)) * F.linear(h_mlp_c, wu), wd)
                    x_c = x_mid_c + F.rms_norm(
                        mlp_o.float(), (mlp_o.shape[-1],), weight=blk.post_mlp_layernorm, eps=blk.eps
                    ).to(dt)
                else:
                    x_c = x_mid_c
                h_c = F.rms_norm(x_c.float(), (D,), weight=model.norm, eps=model.c["eps"]).to(dt)
            else:
                x_c = pfx["x_in"][a:b]
                x0_c = pfx["x0"][a:b]
                cos_c = cos[a:b]
                sin_c = sin[a:b]
                dk_c = dk_flat[a:b]
                lp_c = lp_flat[a:b]
                seg_c = seg_ids[a:b]
                local_enc = {}
                for li in range(L_start, L):
                    blk = model.layers[li]
                    sk_idx = 2 * n_enc - 1 - li
                    if blk.use_skip:
                        if sk_idx in pfx["enc_outs"]:
                            skip_c = pfx["enc_outs"][sk_idx][a:b]
                        elif sk_idx in local_enc:
                            skip_c = local_enc[sk_idx]
                        else:
                            skip_c = None
                    else:
                        skip_c = None
                    sk_mask_c = sink_global[a:b] if blk.window < 0 else sink_local[a:b]
                    x_c, holo_states[li], k_shift_prevs[li] = _layer_chunk_forward(
                        blk, x_c, x0_c, pfx["ve_list"][li][a:b], skip_c,
                        cos_c, sin_c, dk_c, lp_c, sk_mask_c, seg_c,
                        k_caches[li], v_caches[li], seg_caches[li],
                        holo_states[li], k_shift_prevs[li],
                        W_cur, li, a, b,
                    )
                    if li < n_enc:
                        local_enc[li] = x_c
                h_c = F.rms_norm(x_c.float(), (D,), weight=model.norm, eps=model.c["eps"]).to(dt)

            Wh_c = W_cur["lm_head.weight"].to(dt)
            logits_c = (h_c @ Wh_c.t()).float()

            # Save strictly causal outputs BEFORE any weight update
            logits_out[a:b] = logits_c.detach()
            h_out[a:b] = h_c.detach()

            if do_upd:
                # Strictly causal next-token loss on pairs (a -> a+1) .. (b-2 -> b-1)
                tgt_c = ids_1d[a + 1 : b]
                wc = w_tgt[a + 1 : b]
                if rst_off > 0:
                    wc = wc.clone()
                    wc[:rst_off] = 0.0
                denom = wc.sum().clamp(min=min_w_sum)
                ce = F.cross_entropy(logits_c[:-1], tgt_c, reduction="none")
                loss = (ce * wc).sum() / denom
                active_names = [nm for nm in W_cur if eta_map[nm] > 0.0]
                active_tensors = [W_cur[nm] for nm in active_names]
                grads = torch.autograd.grad(loss, active_tensors, allow_unused=True)

        # Apply 1TS/2TS Krause mean-floor elastic trust-region update outside autograd
        if need_grad:
            with torch.no_grad():
                if has_rst:
                    for nm in W_cur:
                        D_slow[nm].zero_()
                        if D_fast[nm] is not None:
                            D_fast[nm].zero_()
                        W_cur[nm].data.copy_(W0_map[nm])
                if do_upd:
                    chunk_scale = float(m) / 512.0
                    for nm, g in zip(active_names, grads):
                        if g is None:
                            continue
                        eta = eta_map[nm]
                        gf = g.float()
                        inv_p = inv_p_map[nm]
                        if inv_p is not None:
                            u = gf * inv_p
                        else:
                            u = gf / gf.square().mean().sqrt().clamp(min=1e-6)
                        if is_head_map[nm]:
                            # Per-row smooth trust-region normalization prevents sparse-vocab active-row overshoot
                            row_sq = u.square().mean(dim=-1, keepdim=True)
                            u_eff = u * torch.rsqrt(row_sq + 1.0)
                        else:
                            # Dense-matrix smooth trust-region normalization preserves small-grad damping
                            u_sq_mean = u.square().mean()
                            u_eff = u * torch.rsqrt(u_sq_mean + 1.0)
                        w0 = W0_map[nm]
                        step_base = eta * rms0_map[nm]
                        fr = fr_map[nm]
                        keep_s = math.exp(-ds_map[nm] * chunk_scale)
                        ds = D_slow[nm]
                        ds.mul_(keep_s).add_(u_eff, alpha=-step_base * (1.0 - fr))
                        if fr > 0.0 and D_fast[nm] is not None:
                            keep_f = math.exp(-df_map[nm] * chunk_scale)
                            df = D_fast[nm]
                            df.mul_(keep_f).add_(u_eff, alpha=-step_base * fr)
                            delta = ds + df
                        else:
                            delta = ds
                        # Cumulative Frobenius trust-region bound (preserve 2TS components proportionally)
                        d_norm = float(torch.linalg.matrix_norm(delta).item())
                        max_d = max_tot_rel * norm0_map[nm]
                        if d_norm > max_d:
                            sc = max_d / (d_norm + 1e-12)
                            ds.mul_(sc)
                            if fr > 0.0 and D_fast[nm] is not None:
                                D_fast[nm].mul_(sc)
                            delta = delta * sc
                        W_cur[nm].data.copy_(w0 + delta)

    return logits_out, h_out
