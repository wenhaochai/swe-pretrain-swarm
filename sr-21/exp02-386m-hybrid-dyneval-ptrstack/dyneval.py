"""Zero-Stale-KV Causal Dynamic Evaluation: Last-SwiGLU `W_down` + 3TS Conjugate Krause-RMS Spherical Head.

Properties:
  1. Zero KV Staleness: adapts ONLY post-all-attention parameters (`layers[-1].w_down` on cached `(x_mid_last, act_last)`
     + `lm_head.weight`), so attention KV caches across all 16 layers remain 100% exact.
  2. Strict Prefix Causality (`causal_max_diff == 0.0`):
     - Resets adapted state cleanly at every `<eos>` session start (`cu_seqlens`).
     - Emits chunk `[s, e)` BEFORE reading targets `ids[s + 1 : e + 1]`, and only updates when `e < doc_hi`
       (so max token index read is `e`, the input token of the next chunk starting at `e`).
  3. Contractive Global-RMS Frobenius Hyperball Updates + Bounded Empirical-Bayes Fisher + Conjugate `bij_lut` Scatter:
     - Prevents single-row overshoot (`sr-44` `#ef92280`) while running BF16 WGMMA GEMMs in ~9-12ms per 32K window.
"""
import torch
import torch.nn.functional as F


def _rms_norm_fwd_with_rstd(x: torch.Tensor, w: torch.Tensor, eps: float):
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = (xf * rstd) * w.float()
    return y, rstd


def _rms_norm_bwd_analytic(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    dyw = dy.float() * w.float()
    y_unit = xf * rstd
    dot = (dyw * y_unit).mean(dim=-1, keepdim=True)
    return rstd * (dyw - y_unit * dot)


def _sphere_retract(W: torch.Tensor, target_norm: torch.Tensor) -> torch.Tensor:
    cur = torch.linalg.matrix_norm(W).clamp(min=1e-12)
    return W * (target_norm / cur)


def build_head_inv_rms(head_fisher: torch.Tensor, vocab_size: int, device: torch.device, alpha: float = 4.0) -> torch.Tensor:
    """Computes bounded, unit-mean inverse-RMS row preconditioner `[V]` from optimizer `head_fisher`."""
    if head_fisher is None or head_fisher.numel() != vocab_size:
        return torch.ones(vocab_size, dtype=torch.float32, device=device)
    nu = head_fisher.to(device=device, dtype=torch.float32).clamp(min=0.0)
    pos = nu[nu > 0]
    prior = float(pos.median().item()) if pos.numel() > 0 else 1.0
    prior = max(prior, 1e-12)
    inv = torch.rsqrt(nu + float(alpha) * prior)
    med = inv.median().clamp(min=1e-12)
    inv = (inv / med).clamp(0.45, 2.25)
    return inv / inv.mean().clamp(min=1e-12)


@torch.no_grad()
def causal_dyneval_window(
    ids_1d: torch.Tensor,
    cu_seqlens: torch.Tensor,
    h_static: torch.Tensor,
    W_head_0: torch.Tensor,
    cfg: dict,
    inv_rms_row: torch.Tensor = None,
    bij_lut: torch.Tensor = None,
    zone_id: torch.Tensor = None,
    x_mid_last: torch.Tensor = None,
    act_last: torch.Tensor = None,
    W_down_0: torch.Tensor = None,
    post_mlp_ln: torch.Tensor = None,
    final_ln: torch.Tensor = None,
    eps: float = 1e-6,
):
    """Runs chunk-wise `<eos>`-isolated causal dynamic evaluation on a single 1D sequence `ids_1d [T]`.

    Returns `(h_adapted [T, D], logits_adapted [T, V])` (`logits_adapted` in `float32`).
    """
    T = int(ids_1d.shape[0])
    V, D = W_head_0.shape
    dev = h_static.device
    dt_mm = torch.bfloat16 if (dev.type == "cuda" or h_static.dtype == torch.bfloat16) else torch.float32

    if T == 0 or cfg is None or not bool(cfg.get("enabled", False)):
        W_dt = W_head_0.to(dt_mm)
        lg = (h_static.to(dt_mm) @ W_dt.t()).float()
        return h_static, lg

    chunk = max(64, int(cfg.get("chunk", 256)))
    eta_fast = float(cfg.get("eta_fast", 0.0))
    decay_fast = float(cfg.get("decay_fast", 0.70))
    eta_mid = float(cfg.get("eta_mid", 0.0))
    decay_mid = float(cfg.get("decay_mid", 0.92))
    eta_slow = float(cfg.get("eta_slow", 0.0))
    eta_mlp = float(cfg.get("eta_mlp", 0.0))
    bij_alpha = float(cfg.get("bij_alpha", 0.25))

    do_mlp = (
        eta_mlp > 0.0
        and x_mid_last is not None
        and act_last is not None
        and W_down_0 is not None
        and post_mlp_ln is not None
        and final_ln is not None
    )
    do_head = (eta_fast > 0.0) or (eta_mid > 0.0) or (eta_slow > 0.0)
    if not do_mlp and not do_head:
        W_dt = W_head_0.to(dt_mm)
        return h_static, (h_static.to(dt_mm) @ W_dt.t()).float()

    W0_f = W_head_0.detach().float()
    w0_norm = torch.linalg.matrix_norm(W0_f).clamp(min=1e-8)
    if do_mlp:
        Wd0_f = W_down_0.detach().float()
        wd0_norm = torch.linalg.matrix_norm(Wd0_f).clamp(min=1e-8)

    # Zone token weights (`0=other/sys: 0.20, 1=user: 0.85, 2=think: 0.75, 3=tool_call: 1.50, 4=tool_response: 0.90`)
    zone_w_lut = torch.tensor([0.20, 0.85, 0.75, 1.50, 0.90], dtype=torch.float32, device=dev)

    h_out = h_static.clone() if do_mlp else h_static
    logits_out = torch.empty((T, V), dtype=torch.float32, device=dev)

    # Reusable per-document FP32 buffers (allocated once per window, reset per `<eos>` segment)
    W_slow = torch.empty_like(W0_f)
    dW_fast = torch.empty_like(W0_f) if eta_fast > 0.0 else None
    dW_mid = torch.empty_like(W0_f) if eta_mid > 0.0 else None
    Wd_cur = torch.empty_like(Wd0_f) if do_mlp else None

    cu_list = cu_seqlens.detach().cpu().tolist()
    for d_idx in range(len(cu_list) - 1):
        doc_lo = int(cu_list[d_idx])
        doc_hi = int(cu_list[d_idx + 1])
        if doc_lo >= doc_hi:
            continue
        if doc_hi - doc_lo <= chunk:
            # Single-chunk document: zero updates ever fire before `doc_hi`, so static forward is 100% exact!
            hc = h_static[doc_lo:doc_hi]
            logits_out[doc_lo:doc_hi] = (hc.to(dt_mm) @ W_head_0.to(dt_mm).t()).float()
            continue

        W_slow.copy_(W0_f)
        if dW_fast is not None:
            dW_fast.zero_()
        if dW_mid is not None:
            dW_mid.zero_()
        W_eff_dt = W0_f.to(dt_mm)

        if do_mlp:
            Wd_cur.copy_(Wd0_f)
            Wd_dt = Wd0_f.to(dt_mm)

        for s in range(doc_lo, doc_hi, chunk):
            e = min(doc_hi, s + chunk)
            if do_mlp:
                act_c = act_last[s:e]
                xm_c = x_mid_last[s:e]
                o_mlp = (act_c.to(dt_mm) @ Wd_dt.t()).float()
                mlp_n, rstd_m = _rms_norm_fwd_with_rstd(o_mlp, post_mlp_ln, eps)
                x_end = xm_c.float() + mlp_n
                h_f, rstd_f = _rms_norm_fwd_with_rstd(x_end, final_ln, eps)
                hc_dt = h_f.to(dt_mm)
                h_out[s:e] = hc_dt.to(h_out.dtype)
            else:
                hc_dt = h_static[s:e].to(dt_mm)

            lg_c = (hc_dt @ W_eff_dt.t()).float()
            logits_out[s:e] = lg_c

            # Strict causality boundary: only update if another chunk follows inside THIS `<eos>` document!
            if e >= doc_hi:
                break

            m = e - s
            y = ids_1d[s + 1 : e + 1]
            probs = F.softmax(lg_c, dim=-1)
            probs[torch.arange(m, device=dev), y] -= 1.0

            if zone_id is not None:
                wt = zone_w_lut[zone_id[s:e].clamp(0, 4)]
                w_sum = wt.sum().clamp(min=1e-6)
                dlogits = probs * (wt[:, None] / w_sum)
            else:
                dlogits = probs * (1.0 / float(m))

            dlg_dt = dlogits.to(dt_mm)

            if do_mlp:
                # Compute `dh` BEFORE updating `W_eff_dt` (true gradient wrt forward `W_eff_dt`!)
                dh = (dlg_dt @ W_eff_dt).float()
                dx_end = _rms_norm_bwd_analytic(dh, x_end, final_ln, rstd_f)
                grad_o_mlp = _rms_norm_bwd_analytic(dx_end, o_mlp, post_mlp_ln, rstd_m)
                G_down = (grad_o_mlp.to(dt_mm).t() @ act_c.to(dt_mm)).float()
                gd_norm = torch.linalg.matrix_norm(G_down).clamp(min=1e-8)
                Wd_cur.add_(G_down, alpha=-float(eta_mlp) * float((wd0_norm / gd_norm).item()))
                Wd_cur.copy_(_sphere_retract(Wd_cur, wd0_norm))
                Wd_dt = Wd_cur.to(dt_mm)

            if do_head:
                G_h = (dlg_dt.t() @ hc_dt).float()
                if bij_lut is not None and bij_alpha > 0.0:
                    valid_bij = bij_lut >= 0
                    if bool(valid_bij.any()):
                        safe_bij = bij_lut.clamp(min=0, max=V - 1)
                        G_conj = G_h.index_select(0, safe_bij) * valid_bij.float().unsqueeze(-1)
                        G_h.add_(G_conj, alpha=bij_alpha)

                if inv_rms_row is not None:
                    U_h = G_h * inv_rms_row[:, None]
                else:
                    U_h = G_h
                uh_norm = torch.linalg.matrix_norm(U_h).clamp(min=1e-8)
                U_unit = U_h * (w0_norm / uh_norm)

                if eta_slow > 0.0:
                    W_slow.add_(U_unit, alpha=-eta_slow)
                    W_slow.copy_(_sphere_retract(W_slow, w0_norm))
                W_comb = W_slow
                if dW_mid is not None:
                    dW_mid.mul_(decay_mid).add_(U_unit, alpha=-eta_mid)
                    W_comb = W_comb + dW_mid
                if dW_fast is not None:
                    dW_fast.mul_(decay_fast).add_(U_unit, alpha=-eta_fast)
                    W_comb = W_comb + dW_fast
                W_eff_dt = _sphere_retract(W_comb, w0_norm).to(dt_mm)

    return h_out, logits_out
