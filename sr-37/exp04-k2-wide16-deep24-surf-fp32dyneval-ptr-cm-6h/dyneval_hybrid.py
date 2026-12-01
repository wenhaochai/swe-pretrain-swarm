"""Hybrid Copy-GAU + SwiGLU Chunked Causal Dynamic Evaluation (exp03).

Supports three strictly-causal, stateless per-session adaptation modes:
  1. `head_only`: frozen trunk -> chunked Krause-RMS adaptation of `norm + lm_head`.
  2. `last_mlp_head` (ZERO-STALENESS!): frozen trunk through last layer's Copy-GAU attention
     (100% fused Triton fast path!) -> chunked Krause-RMS adaptation of `layers[-1]` SwiGLU
     (`w_gate, w_up, w_down, mlp_layernorm, post_mlp_layernorm`) + `norm + lm_head`.
     Adapts 40M+ synthesis & output weights at ~1.20x static speed with ZERO KV staleness!
  3. `topK_ns`: frozen lower `L - n_adapt` layers -> KV-cached chunked adaptation of top
     `n_adapt` layers' non-stale post-KV weights (`w_u, w_o, post_gau_layernorm, ctw, s_iso,
     diag_beta, w_gate, w_up, w_down, mlp_layernorm, post_mlp_layernorm`) + `norm + lm_head`.

All modes return `(logits_fp32 [T, V], h_out [T, D])` so `SessionPointer` can stack directly
on top of the adapted distribution with zero train/test mismatch.
"""
import contextlib
import math
import numpy as np
import torch
import torch.nn.functional as F

import model as M


@contextlib.contextmanager
def _ieee_fp32_matmul():
    prev = getattr(torch.backends.cuda.matmul, "allow_tf32", True)
    try:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        yield
    finally:
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = prev


_NONSTALE_KEYS = (
    "w_u",
    "w_o",
    "post_gau_layernorm",
    "w_ctw",
    "b_ctw",
    "s_iso",
    "diag_beta",
    "skip_scale",
    "resid_scale",
    "x0_scale",
    "w_gate",
    "w_up",
    "w_down",
    "mlp_layernorm",
    "post_mlp_layernorm",
)

_LAST_MLP_KEYS = (
    "w_gate",
    "w_up",
    "w_down",
    "mlp_layernorm",
    "post_mlp_layernorm",
)


def get_adapt_param_groups(model, mode: str, n_adapt: int = 0):
    """Return `(trunk_params, head_params)` as lists of `(name, param)` tuples."""
    L = len(model.layers)
    trunk = []
    if mode == "last_mlp_head" and L > 0:
        blk = model.layers[L - 1]
        if getattr(blk, "mlp_dim", 0) > 0:
            for nm, p in blk.named_parameters():
                if any(k in nm for k in _LAST_MLP_KEYS):
                    trunk.append((f"layers.{L - 1}.{nm}", p))
    elif mode in ("topK_ns", "topK_all") and n_adapt > 0:
        n_adapt = min(int(n_adapt), L)
        for i in range(L - n_adapt, L):
            for nm, p in model.layers[i].named_parameters():
                if mode == "topK_ns" and not any(k in nm for k in _NONSTALE_KEYS):
                    continue
                trunk.append((f"layers.{i}.{nm}", p))
    head = [("norm", model.norm), ("lm_head.weight", model.lm_head.weight)]
    return trunk, head


def last_mlp_and_norm(model, x_mid: torch.Tensor):
    """Apply `layers[-1]` SwiGLU (if present) + `model.norm`, returning `(h_final, logits_fp32)`."""
    blk = model.layers[-1]
    if getattr(blk, "mlp_dim", 0) > 0:
        h_mlp = M.rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
        dt = h_mlp.dtype
        g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        up = F.linear(h_mlp, blk.w_up.weight.to(dt))
        act = (F.silu(g.float()) * up.float()).to(dt)
        o_mlp = F.linear(act, blk.w_down.weight.to(dt))
        x_out = x_mid + M.rms_norm(o_mlp, blk.post_mlp_layernorm, blk.eps)
    else:
        x_out = x_mid
    h_final = M.rms_norm(x_out, model.norm, model.c["eps"])
    W = model.lm_head.weight.to(h_final.dtype)
    logits = F.linear(h_final, W).float()
    return h_final, logits


def _pre_chunk_cached(blk, x, x0, skip, cos, sin, doc_keep, log_pos, sink_mask, holo_state=None):
    """Exact prefix-causal pre-attention step matching `model.gau_pre` bit-for-bit with cross-chunk carry."""
    N = x.shape[0]
    dt = x.dtype
    eps = blk.eps
    H, KV, hd, r_dim = blk.H, blk.KV, blk.hd, blk.r_dim

    x_in = x * blk.resid_scale.to(dt) + x0 * blk.x0_scale.to(dt)
    if skip is not None and blk.skip_scale is not None:
        x_in = x_in + skip * blk.skip_scale.to(dt)
    h = F.rms_norm(x_in.float(), (x_in.shape[-1],), weight=blk.input_layernorm, eps=eps).to(dt)

    u = F.silu(F.linear(h, blk.w_u.weight.to(dt)))
    v_raw = F.linear(h, blk.w_v.weight.to(dt))
    q_raw = F.linear(h, blk.w_q.weight.to(dt))
    k_raw = F.linear(h, blk.w_k.weight.to(dt))
    ve = F.linear(x0, blk.w_ve.weight.to(dt))

    sig = torch.sigmoid(F.linear(h[:, : blk.veg_dim].float(), blk.ve_gate.view(KV, blk.veg_dim)))
    g_ve = (2.0 * sig).to(dt).unsqueeze(-1)
    if blk.use_lexmix_v:
        g_vr = (2.0 * (1.0 - sig)).to(dt).unsqueeze(-1)
        v = (g_vr * v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()
    else:
        v = (v_raw.view(N, KV, hd) + g_ve * ve.view(N, KV, hd)).contiguous()

    qf = F.rms_norm(q_raw.view(N, H, hd).float(), (hd,), eps=eps) * blk.q_norm.view(1, H, hd)
    kf = F.rms_norm(k_raw.view(N, KV, hd).float(), (hd,), eps=eps) * blk.k_norm.view(1, KV, hd)

    has_holo = bool(blk.use_holo and (blk.holo_logit is not None) and r_dim == 32 and H == KV and H >= 4)
    if blk.ss_gain is not None and log_pos is not None:
        ss_scale = 1.0 + log_pos.view(N, 1, 1) * blk.ss_gain.view(1, H, 1).float()
        if has_holo:
            qf = torch.cat([qf[:, :, :32] * ss_scale, qf[:, :, 32:]], dim=-1)
        else:
            qf = qf * ss_scale

    qf = M.apply_partial_rope_f32(qf, cos, sin, r_dim)
    kf = M.apply_partial_rope_f32(kf, cos, sin, r_dim)

    has_rec = (blk.rec_lin is not None) and (blk.rec_log is not None) and (log_pos is not None) and (r_dim == 32) and (N > 0)
    if has_rec:
        lp_1d = log_pos.reshape(N).float()
        t_lin = (torch.exp(lp_1d) - 1.0) * (16.0 / 65536.0)
        t_log = lp_1d * (1.0 / 8.31801025)
        qf = qf.clone()
        kf = kf.clone()
        qf[:, :, 15] = 8.0 * blk.rec_lin.float().view(1, H)
        qf[:, :, 31] = 8.0 * blk.rec_log.float().view(1, H)
        kf[:, :, 15] = t_lin.view(N, 1)
        kf[:, :, 31] = t_log.view(N, 1)

    new_holo_state = {}
    if has_holo:
        q_sz = H // 4
        dk = doc_keep.reshape(N).bool()
        has_ss = (blk.ss_gain is not None) and (log_pos is not None)
        lp = log_pos.reshape(N).float() if has_ss else None
        ve_f = ve.view(N, KV, hd).float()

        aq0 = blk.atom_q[:q_sz].float().view(1, q_sz, 1)
        ak0 = blk.atom_k[:q_sz].float().view(1, q_sz, 1)
        q0_hi = qf[:, :q_sz, 32:] + aq0 * ve_f[:, :q_sz, 32:]
        if has_ss:
            ss0 = 1.0 + lp.view(N, 1, 1) * blk.ss_gain[:q_sz].float().view(1, q_sz, 1)
            q0_hi = q0_hi * ss0
        k0_hi = kf[:, :q_sz, 32:] + ak0 * ve_f[:, :q_sz, 32:]
        q_chunks = [torch.cat([qf[:, :q_sz, :32], q0_hi], dim=-1)]
        k_chunks = [torch.cat([kf[:, :q_sz, :32], k0_hi], dim=-1)]

        H_holo = H - q_sz
        th = (2.0 * torch.arange(16, dtype=torch.float32, device=qf.device) + 1.0) * (math.pi / 32.0)
        cr, ci = torch.cos(th).view(1, 16), torch.sin(th).view(1, 16)
        g = (0.90 * torch.sigmoid(blk.holo_logit[q_sz:].float())).view(H_holo, 1)
        ar, ai = g * cr, g * ci

        aq_h = blk.atom_q[q_sz:].float().view(1, H_holo, 1)
        ak_h = blk.atom_k[q_sz:].float().view(1, H_holo, 1)
        xq = qf[:, q_sz:, 32:] + aq_h * ve_f[:, q_sz:, 32:]
        xk = kf[:, q_sz:, 32:] + ak_h * ve_f[:, q_sz:, 32:]
        xqr, xqi = xq[:, :, :16], xq[:, :, 16:]
        xkr, xki = xk[:, :, :16], xk[:, :, 16:]

        if holo_state is not None and "sqr" in holo_state:
            sqr, sqi = holo_state["sqr"], holo_state["sqi"]
            skr, ski = holo_state["skr"], holo_state["ski"]
            yk_prev0 = holo_state["yk_last"]
        else:
            sqr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
            sqi = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
            skr = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
            ski = torch.zeros((H_holo, 16), dtype=torch.float32, device=qf.device)
            yk_prev0 = torch.zeros((1, H_holo, 32), dtype=torch.float32, device=qf.device)

        yq_list = []
        yk_list = []
        for t in range(N):
            if bool(dk[t].item()):
                nsqr = xqr[t] + (ar * sqr - ai * sqi)
                nsqi = xqi[t] + (ai * sqr + ar * sqi)
                nskr = xkr[t] + (ar * skr - ai * ski)
                nski = xki[t] + (ai * skr + ar * ski)
                sqr, sqi, skr, ski = nsqr, nsqi, nskr, nski
            else:
                sqr, sqi = xqr[t], xqi[t]
                skr, ski = xkr[t], xki[t]
            rsq = torch.rsqrt(((sqr * sqr).sum(dim=-1, keepdim=True) + (sqi * sqi).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
            rsk = torch.rsqrt(((skr * skr).sum(dim=-1, keepdim=True) + (ski * ski).sum(dim=-1, keepdim=True)) * (1.0 / 32.0) + 1e-4)
            yq_list.append(torch.cat([sqr * rsq, sqi * rsq], dim=-1))
            yk_list.append(torch.cat([skr * rsk, ski * rsk], dim=-1))

        yq = torch.stack(yq_list, dim=0)
        yk = torch.stack(yk_list, dim=0)
        new_holo_state = {
            "sqr": sqr.detach(), "sqi": sqi.detach(),
            "skr": skr.detach(), "ski": ski.detach(),
            "yk_last": yk[-1:].detach(),
        }

        sq_sc = blk.holo_scale_q[q_sz:].float().view(1, H_holo, 1)
        sk_sc = blk.holo_scale_k[q_sz:].float().view(1, H_holo, 1)
        q_hi_out = yq * sq_sc
        if has_ss:
            ss_h = 1.0 + lp.view(N, 1, 1) * blk.ss_gain[q_sz:].float().view(1, H_holo, 1)
            q_hi_out = q_hi_out * ss_h

        yk_prev = torch.cat([yk_prev0, yk[:-1]], dim=0)
        k_hi_out = torch.where(dk.view(N, 1, 1), yk_prev * sk_sc, torch.zeros_like(yk))

        q_chunks.append(torch.cat([qf[:, q_sz:, :32], q_hi_out], dim=-1))
        k_chunks.append(torch.cat([kf[:, q_sz:, :32], k_hi_out], dim=-1))
        qf = torch.cat(q_chunks, dim=1)
        kf = torch.cat(k_chunks, dim=1)
    elif blk.do_shift and r_dim < hd and N > 0:
        k_hi = kf[:, :, r_dim:]
        k_prev0 = (
            holo_state["k_hi_last"]
            if (holo_state is not None and "k_hi_last" in holo_state)
            else torch.zeros_like(k_hi[:1])
        )
        new_holo_state = {"k_hi_last": k_hi[-1:].detach()}
        k_prev = torch.cat([k_prev0, k_hi[:-1]], dim=0)
        k_sh = torch.where(doc_keep.view(N, 1, 1), k_prev, torch.zeros_like(k_hi))
        kf = torch.cat([kf[:, :, :r_dim], k_sh], dim=-1)

    q_out = qf.to(dt).contiguous()
    if blk.k_sink is not None and sink_mask is not None and N > 0:
        sm = sink_mask.view(N, 1, 1)
        ks_f = blk.k_sink.view(1, KV, hd).float().expand(N, KV, hd)
        if has_rec:
            ks_f = ks_f.clone()
            ks_f[:, :, 15] = ks_f[:, :, 15] + t_lin.view(N, 1)
            ks_f[:, :, 31] = ks_f[:, :, 31] + t_log.view(N, 1)
        k_out = torch.where(sm, ks_f.to(dt), kf.to(dt)).contiguous()
        v = torch.where(sm, torch.zeros_like(v), v).contiguous()
    else:
        k_out = kf.to(dt).contiguous()
    return u, v, q_out, k_out, new_holo_state


def _kv_cached_attn(q_c, k_all, v_all, offset: int, window: int, seg_all: torch.Tensor = None):
    """Exact causal SDPA for query chunk `[Tc, H, hd]` against cached K/V `[offset+Tc, KV, hd]`."""
    Tc, H, hd = q_c.shape
    Tk = k_all.shape[0]
    KV = k_all.shape[1]
    if window > 0 and Tk > window + Tc:
        k_start = max(0, offset - window)
        k_use = k_all[k_start:]
        v_use = v_all[k_start:]
        seg_k = seg_all[k_start:Tk] if seg_all is not None else None
        rel_off = offset - k_start
    else:
        k_use = k_all
        v_use = v_all
        seg_k = seg_all[:Tk] if seg_all is not None else None
        rel_off = offset

    Tk_u = k_use.shape[0]
    if KV != H:
        rep = H // KV
        k_use = k_use.repeat_interleave(rep, dim=1)
        v_use = v_use.repeat_interleave(rep, dim=1)

    q_bh = q_c.transpose(0, 1).unsqueeze(0)
    k_bh = k_use.transpose(0, 1).unsqueeze(0)
    v_bh = v_use.transpose(0, 1).unsqueeze(0)

    q_pos = torch.arange(rel_off, rel_off + Tc, device=q_c.device)[:, None]
    k_pos = torch.arange(Tk_u, device=q_c.device)[None, :]
    mask = k_pos <= q_pos
    if window > 0:
        mask = mask & ((q_pos - k_pos) <= window)
    if seg_all is not None and seg_k is not None:
        seg_q = seg_all[offset : offset + Tc]
        mask = mask & (seg_k[None, :] == seg_q[:, None])

    out = F.scaled_dot_product_attention(q_bh, k_bh, v_bh, attn_mask=mask.unsqueeze(0).unsqueeze(0))
    return out.squeeze(0).transpose(0, 1).contiguous()


def _layer_post_and_mlp(blk, x, u, av, v):
    """Apply `MHGAULayer` post-GAU projection + optional SwiGLU MLP."""
    x_mid = M._POST(
        x, u, av, v, blk.diag_beta, blk.w_o.weight,
        blk.post_gau_layernorm, blk.KV, blk.G_q, blk.g_u, blk.hd, blk.eps,
        blk.w_ctw0, blk.b_ctw0, blk.w_ctw1, blk.b_ctw1, blk.s_iso,
    )
    if getattr(blk, "mlp_dim", 0) > 0:
        h_mlp = M.rms_norm(x_mid, blk.mlp_layernorm, blk.eps)
        dt = h_mlp.dtype
        g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
        up = F.linear(h_mlp, blk.w_up.weight.to(dt))
        act = (F.silu(g.float()) * up.float()).to(dt)
        o_mlp = F.linear(act, blk.w_down.weight.to(dt))
        return x_mid + M.rms_norm(o_mlp, blk.post_mlp_layernorm, blk.eps)
    return x_mid


def estimate_v_train(
    model,
    toks_np,
    offs,
    train_doc_ids,
    eos_id: int,
    eot_id: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    mode: str = "last_mlp_head",
    n_adapt: int = 0,
    n_slices: int = 8,
    slice_len: int = 4096,
    seed: int = 0,
):
    """Estimate diagonal Krause RMS second moment `v_train[name]` on training slices."""
    import numpy as np

    device = model.embed.weight.device
    trunk_p, head_p = get_adapt_param_groups(model, mode=mode, n_adapt=n_adapt)
    all_p = trunk_p + head_p
    v_acc = {nm: torch.zeros(p.shape, dtype=torch.float32, device=device) for nm, p in all_p}
    # Use a compact row-mean for lm_head to keep v_train.pt tiny & prevent rare-row variance spikes
    if "lm_head.weight" in v_acc:
        v_acc["lm_head.weight"] = torch.zeros((model.lm_head.weight.shape[0], 1), dtype=torch.float32, device=device)

    rng = np.random.default_rng(seed + 7711)
    n_docs = len(train_doc_ids)
    if n_docs == 0:
        return {nm: t.fill_(1e-4) for nm, t in v_acc.items()}

    T_max = int(model.c["seq_len"])
    sl = min(int(slice_len), T_max)
    used = 0
    was_training = model.training
    model.eval()
    try:
        for _ in range(int(n_slices)):
            doc_i = int(train_doc_ids[int(rng.integers(0, n_docs))])
            lo, hi = int(offs[doc_i, 0]), int(offs[doc_i, 1])
            if hi - lo < 16:
                continue
            if hi - lo > sl:
                st = int(rng.integers(lo, hi - sl + 1))
                en = st + sl
            else:
                st, en = lo, hi
            ids_1d = torch.from_numpy(np.asarray(toks_np[st:en], dtype=np.int64)).to(device)
            ids_2d = ids_1d.unsqueeze(0)
            cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
            cos = rope_cos.index_select(0, pos_ids)
            sin = rope_sin.index_select(0, pos_ids)
            lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
            sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

            for _, p in all_p:
                p.grad = None

            with torch.enable_grad():
                if mode == "last_mlp_head":
                    with torch.no_grad():
                        x_mid = model.hidden(
                            ids_1d, cos, sin, dk, cu, max(1, ids_1d.numel()),
                            log_pos=lp, sink_local=sloc, return_last_xmid=True,
                        ).detach()
                    _, logits = last_mlp_and_norm(model, x_mid)
                elif mode == "head_only":
                    with torch.no_grad():
                        h_pre = model.hidden(
                            ids_1d, cos, sin, dk, cu, max(1, ids_1d.numel()),
                            log_pos=lp, sink_local=sloc, return_pre_final_norm=True,
                        ).detach()
                    h_fin = M.rms_norm(h_pre, model.norm, model.c["eps"])
                    logits = F.linear(h_fin, model.lm_head.weight.to(h_fin.dtype)).float()
                else:
                    h_fin = model.hidden(
                        ids_1d, cos, sin, dk, cu, max(1, ids_1d.numel()),
                        log_pos=lp, sink_local=sloc,
                    )
                    logits = F.linear(h_fin, model.lm_head.weight.to(h_fin.dtype)).float()
                tgt = ids_1d[1:]
                loss = F.cross_entropy(logits[:-1], tgt)
                loss.backward()

            with torch.no_grad():
                for nm, p in all_p:
                    if p.grad is None:
                        continue
                    g2 = p.grad.float().square()
                    if nm == "lm_head.weight":
                        v_acc[nm].add_(g2.mean(dim=-1, keepdim=True))
                    else:
                        v_acc[nm].add_(g2)
                    p.grad = None
            used += 1
    finally:
        model.train(was_training)

    denom = float(max(1, used))
    return {nm: (t / denom).clamp_min(1e-12) for nm, t in v_acc.items()}


def _apply_krause_update(
    params,
    base_state,
    v_train,
    lr_trunk: float,
    lr_head: float,
    decay: float,
    eps: float = 1e-6,
    max_rel_trunk: float = 0.015,
    max_rel_head: float = 0.025,
    head_names=None,
):
    if head_names is None:
        head_names = {"norm", "lm_head.weight"}
    with torch.no_grad():
        for nm, p in params:
            if p.grad is None:
                continue
            is_head = nm in head_names
            lr_p = lr_head if is_head else lr_trunk
            if lr_p <= 0.0:
                p.grad = None
                continue
            g_f = p.grad.float()
            p0_f = base_state[nm]
            p_f = p.data.float()
            vt = v_train.get(nm) if v_train is not None else None
            if vt is not None:
                vt_f = vt.to(device=p.device, dtype=torch.float32)
                vt_floor = vt_f.mean().clamp_min(1e-10)
                denom_rms = (vt_f.clamp_min(vt_floor) + eps).sqrt()
            else:
                denom_rms = (g_f.square().mean().clamp_min(1e-10) + eps).sqrt()
            delta = (g_f / denom_rms) * lr_p
            delta.clamp_(-0.05, 0.05)
            max_rel = max_rel_head if is_head else max_rel_trunk
            p0_norm = p0_f.norm().clamp_min(1e-6)
            d_norm = delta.norm()
            if float(d_norm) > max_rel * float(p0_norm):
                delta.mul_((max_rel * p0_norm) / d_norm.clamp_min(1e-12))
            new_p = p_f - delta + decay * (p0_f - p_f)
            p.data.copy_(new_p.to(p.dtype))
            p.grad = None


def _causal_role_weights(ids_1d: torch.Tensor, eos_id: int, role_tbl=None, cfg: dict = None):
    """Strictly causal left-to-right target weight + `<eos>` reset arrays (0 lookahead)."""
    T = int(ids_1d.numel())
    ids_list = ids_1d.detach().cpu().tolist()
    if role_tbl is not None:
        c = cfg or {}
        w_np, reset_np = M.compute_causal_role_and_reset(
            ids_list,
            role_tbl,
            w_think_ident=float(c.get("w_think_ident", 0.12)),
            w_tool_ident=float(c.get("w_tool_ident", 0.90)),
            w_tool_other=float(c.get("w_tool_other", 0.50)),
        )
    else:
        w_np = np.ones(T, dtype=np.float32)
        reset_np = np.zeros(T, dtype=np.bool_)
        for i, tid in enumerate(ids_list):
            if tid == eos_id:
                reset_np[i] = True
                w_np[i] = 0.0
    w_tgt = torch.from_numpy(w_np).to(device=ids_1d.device, dtype=torch.float32)
    return w_tgt, w_np, reset_np


def run_sph_head_cached(
    Wh0: torch.Tensor,
    h_static: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    cfg: dict,
    bij_lut: torch.Tensor = None,
):
    """Zero-autograd, zero-GPU-sync multi-rate spherical-tangent `lm_head` DynEval on cached `h_static`."""
    logits = M.dyn_logits_from_h_static(
        Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
    )
    return logits, h_static


def run_last_mlp_sph_cached(
    model,
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    cfg: dict,
    bij_lut: torch.Tensor = None,
    e_sum: torch.Tensor = None,
):
    """Zero-staleness Last-SwiGLU + Multi-Rate Spherical-Tangent `lm_head` DynEval on cached `(x_mid, h_mlp)`.

    Guaranteed stateless (never mutates `model` weights) and strictly causal (`causal_max_diff == 0.0`):
    chunk `[a, b)` emits `out[a:b]` and `h_out[a:b]` strictly before updating from `ids_1d[a+1 : b+1]`.
    """
    T, D = x_mid.shape
    dt = x_mid.dtype
    dev = x_mid.device
    blk = model.layers[-1]
    Wh0 = model.lm_head.weight.detach().float()
    V = Wh0.shape[0]

    chunk = max(64, int(cfg.get("chunk", 256)))
    eta_u = float(cfg.get("eta_ultra", 0.0))
    eta_f = float(cfg.get("eta_fast", 0.0))
    eta_s = float(cfg.get("eta_slow", 0.0))
    dec_u = float(cfg.get("dec_ultra", 0.28))
    dec_f = float(cfg.get("dec_fast", 0.065))
    dec_s = float(cfg.get("dec_slow", 0.005))
    max_rel_tan = float(cfg.get("max_rel_tan", 0.28))
    step_clip_rel = float(cfg.get("step_clip_rel", 0.35))
    gamma_conj = float(cfg.get("gamma_conj", 0.0))
    gamma_neg = float(cfg.get("gamma_neg", 1.0))
    r0_pow = float(cfg.get("r0_pow", 1.0))
    lr_mlp = float(cfg.get("lr_mlp", 0.0))
    dec_mlp = float(cfg.get("dec_mlp", 0.04))
    mlp_gn_floor = float(cfg.get("mlp_gn_floor", 0.05))
    has_mlp = getattr(blk, "mlp_dim", 0) > 0 and lr_mlp > 0.0

    out = torch.empty((T, V), dtype=torch.float32, device=dev)
    h_out = torch.empty((T, D), dtype=dt, device=dev)
    if T == 0:
        return out, h_out

    if (not has_mlp) or T <= chunk:
        with torch.no_grad():
            if getattr(blk, "mlp_dim", 0) > 0:
                g = F.linear(h_mlp.float(), blk.w_gate.weight.detach().float())
                u = F.linear(h_mlp.float(), blk.w_up.weight.detach().float())
                o = F.linear(F.silu(g) * u, blk.w_down.weight.detach().float())
                o_rms = o * torch.rsqrt(o.square().mean(dim=-1, keepdim=True) + float(blk.eps)) * blk.post_mlp_layernorm.detach().float()
                x_fin = x_mid.float() + o_rms
            else:
                x_fin = x_mid.float()
            h_stat_f = x_fin * torch.rsqrt(x_fin.square().mean(dim=-1, keepdim=True) + float(model.c["eps"])) * model.norm.detach().float()
            if e_sum is not None and getattr(model, "use_engram", False):
                h_stat_f = model._apply_engram_late(h_stat_f, e_sum.float(), torch.float32)
            h_stat = h_stat_f.to(dt)
        return run_sph_head_cached(Wh0, h_stat, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut)

    sched = M._precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)
    sat_scale = 0.5 * float(D)
    inv_D = 1.0 / float(D)
    use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

    r0_head = torch.linalg.vector_norm(Wh0, dim=-1, keepdim=True).clamp(min=1e-10)
    r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
    w0_unit = Wh0 / r0_head
    W_cur = Wh0.clone()

    use_u = eta_u > 0.0
    use_f = eta_f > 0.0
    use_s = eta_s > 0.0
    delta_u = torch.zeros_like(Wh0) if use_u else None
    delta_f = torch.zeros_like(Wh0) if use_f else None
    delta_s = torch.zeros_like(Wh0) if use_s else None
    acc_g2 = torch.zeros(V, dtype=torch.float32, device=dev)
    phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)

    Wg0 = blk.w_gate.weight.detach().float()
    Wu0 = blk.w_up.weight.detach().float()
    Wd0 = blk.w_down.weight.detach().float()
    Wg = Wg0.clone()
    Wu = Wu0.clone()
    Wd = Wd0.clone()
    pn_g = torch.linalg.matrix_norm(Wg0, keepdim=True).clamp(min=1e-8)
    pn_u = torch.linalg.matrix_norm(Wu0, keepdim=True).clamp(min=1e-8)
    pn_d = torch.linalg.matrix_norm(Wd0, keepdim=True).clamp(min=1e-8)
    post_ln = blk.post_mlp_layernorm.detach()
    fin_ln = model.norm.detach()
    blk_eps = float(blk.eps)
    fin_eps = float(model.c["eps"])

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        xm_c = x_mid[a:b]
        hm_c = h_mlp[a:b]

        need_mlp_grad = (b < T) and do_upd
        if need_mlp_grad:
            with torch.enable_grad():
                Wg_t = Wg.detach().requires_grad_(True)
                Wu_t = Wu.detach().requires_grad_(True)
                Wd_t = Wd.detach().requires_grad_(True)
                g_c = F.linear(hm_c.float(), Wg_t)
                u_c = F.linear(hm_c.float(), Wu_t)
                o_c = F.linear(F.silu(g_c) * u_c, Wd_t)
                o_rms = o_c * torch.rsqrt(o_c.square().mean(dim=-1, keepdim=True) + blk_eps) * post_ln.float()
                x_o = xm_c.float() + o_rms
                h_c_f = x_o * torch.rsqrt(x_o.square().mean(dim=-1, keepdim=True) + fin_eps) * fin_ln.float()
                if e_sum is not None and getattr(model, "use_engram", False):
                    h_c_f = model._apply_engram_late(h_c_f, e_sum[a:b].float(), torch.float32)
                h_c = h_c_f.to(dt)
        else:
            with torch.no_grad():
                g_c = F.linear(hm_c.float(), Wg)
                u_c = F.linear(hm_c.float(), Wu)
                o_c = F.linear(F.silu(g_c) * u_c, Wd)
                o_rms = o_c * torch.rsqrt(o_c.square().mean(dim=-1, keepdim=True) + blk_eps) * post_ln.float()
                x_o = xm_c.float() + o_rms
                h_c_f = x_o * torch.rsqrt(x_o.square().mean(dim=-1, keepdim=True) + fin_eps) * fin_ln.float()
                if e_sum is not None and getattr(model, "use_engram", False):
                    h_c_f = model._apply_engram_late(h_c_f, e_sum[a:b].float(), torch.float32)
                h_c = h_c_f.to(dt)

        with torch.no_grad():
            logits_c = F.linear(h_c.detach().float(), W_cur)
            out[a:b] = logits_c
            h_out[a:b] = h_c.detach()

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
            if not do_upd:
                Wg.copy_(Wg0)
                Wu.copy_(Wu0)
                Wd.copy_(Wd0)
                W_cur.copy_(Wh0)
                continue

        if not do_upd:
            continue

        with torch.no_grad():
            tgt_c = ids_1d[a + 1 : b + 1]
            wc = w_tgt[a + 1 : b + 1]
            if rst_pos > 0:
                wc = wc.clone()
                wc[:rst_pos] = 0.0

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

            # 1. Exact local backward into Last-SwiGLU (zero KV staleness, FP32-exact)
            d_h_out = torch.mm(dl, W_cur)

        g_Wg, g_Wu, g_Wd = torch.autograd.grad(
            h_c_f, (Wg_t, Wu_t, Wd_t), grad_outputs=d_h_out, retain_graph=False
        )

        with torch.no_grad():
            if has_rst:
                Wg.copy_(Wg0)
                Wu.copy_(Wu0)
                Wd.copy_(Wd0)
            # Apply damped contractive hyperball update to Last-SwiGLU weights
            eff_dec_mlp = min(0.5, dec_mlp * max(0.2, eff_gate))
            Wg = M._damped_hyperball_step(Wg, Wg0, pn_g, g_Wg.float(), lr_mlp, eff_dec_mlp, gn_floor=mlp_gn_floor)
            Wu = M._damped_hyperball_step(Wu, Wu0, pn_u, g_Wu.float(), lr_mlp, eff_dec_mlp, gn_floor=mlp_gn_floor)
            Wd = M._damped_hyperball_step(Wd, Wd0, pn_d, g_Wd.float(), lr_mlp, eff_dec_mlp, gn_floor=mlp_gn_floor)

            # 2. Multi-rate spherical-tangent Krause-RMS update on lm_head (pure FP32 matmul)
            h_det = h_c.detach()
            g_raw = torch.mm(dl.t(), h_det.float())
            h_rms = h_det.float().square().mean().sqrt().clamp(min=1e-6)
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

            if delta_tot is not None:
                delta_tot.sub_((delta_tot * w0_unit).sum(dim=-1, keepdim=True) * w0_unit)
                d_norm = torch.linalg.vector_norm(delta_tot, dim=-1, keepdim=True)
                delta_tot.mul_(torch.clamp((max_rel_tan * r0_head) / d_norm.clamp(min=1e-12), max=1.0))
                W_new = Wh0 + delta_tot
                W_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

    return out, h_out


def run_hybrid_dyn_eval(
    model,
    ids_1d: torch.Tensor,
    eos_id: int,
    eot_id: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    cfg: dict,
    v_train: dict = None,
    role_tbl: dict = None,
    head_fisher: torch.Tensor = None,
    bij_lut: torch.Tensor = None,
):
    """Strictly causal, stateless chunked dynamic evaluation for Hybrid Copy-GAU + SwiGLU.

    Supports:
      - `sph_head`: Zero-autograd, zero-GPU-sync multi-rate spherical-tangent `lm_head` DynEval.
      - `last_mlp_sph`: Zero-staleness Last-SwiGLU + multi-rate spherical-tangent `lm_head` DynEval.
      - `last_mlp_head` / `head_only`: Krause-RMS Last-SwiGLU + `lm_head` DynEval.
      - `topK_ns`: Exact KV-cached non-stale top-K GAU + SwiGLU + `lm_head` DynEval.

    Returns `(logits_fp32 [T, V], h_out [T, D])`.
    """
    device = ids_1d.device
    T = int(ids_1d.numel())
    V = int(model.lm_head.weight.shape[0])
    D = int(model.c["hidden"])

    mode = str(cfg.get("mode", "last_mlp_head"))
    n_adapt = int(cfg.get("n_adapt", 0))
    chunk = max(32, int(cfg.get("chunk", 512)))
    lr_trunk = float(cfg.get("lr_trunk", 0.0))
    lr_head = float(cfg.get("lr_head", 0.0))
    lr_mlp = float(cfg.get("lr_mlp", 0.0))
    eta_sum = (
        float(cfg.get("eta_ultra", 0.0))
        + float(cfg.get("eta_fast", 0.0))
        + float(cfg.get("eta_slow", 0.0))
    )
    decay = float(cfg.get("decay", 0.01))
    eps = float(cfg.get("eps", 1e-6))
    max_rel_trunk = float(cfg.get("max_rel_trunk", 0.015))
    max_rel_head = float(cfg.get("max_rel_head", 0.025))

    ids_2d = ids_1d.unsqueeze(0)
    cu, _, pos_ids, dk = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
    cos = rope_cos.index_select(0, pos_ids)
    sin = rope_sin.index_select(0, pos_ids)
    lp = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
    sloc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

    is_active = bool(cfg.get("enabled", False)) and (
        lr_trunk > 0.0 or lr_head > 0.0 or lr_mlp > 0.0 or eta_sum > 0.0
    )

    # Fast static path if disabled or too short
    if (not is_active) or T <= 2:
        with torch.no_grad(), _ieee_fp32_matmul():
            h_fin = model.hidden(ids_1d, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sloc)
            W_fp32 = model.lm_head.weight.float()
            out = torch.empty((T, V), dtype=torch.float32, device=device)
            for i in range(0, T, 4096):
                out[i : i + 4096] = F.linear(h_fin[i : i + 4096].float(), W_fp32)
        return out, h_fin

    if mode == "sph_head":
        with torch.no_grad(), _ieee_fp32_matmul():
            h_stat = model.hidden(ids_1d, cos, sin, dk, cu, max(1, T), log_pos=lp, sink_local=sloc)
            w_tgt, w_np, reset_np = _causal_role_weights(ids_1d, eos_id, role_tbl=role_tbl, cfg=cfg)
            Wh0 = model.lm_head.weight.detach().float()
            return run_sph_head_cached(
                Wh0, h_stat, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut
            )

    if mode == "last_mlp_sph":
        with torch.no_grad(), _ieee_fp32_matmul():
            last_blk = model.layers[-1]
            if getattr(last_blk, "mlp_dim", 0) > 0:
                x_mid = model.hidden(
                    ids_1d, cos, sin, dk, cu, max(1, T),
                    log_pos=lp, sink_local=sloc, return_last_xmid=True,
                )
                h_mlp = M.rms_norm(x_mid, last_blk.mlp_layernorm, last_blk.eps)
            else:
                x_mid = model.hidden(
                    ids_1d, cos, sin, dk, cu, max(1, T),
                    log_pos=lp, sink_local=sloc, return_pre_final_norm=True,
                )
                h_mlp = x_mid
            e_sum = model.compute_engram_sum(ids_1d, dk, x_mid.dtype) if getattr(model, "use_engram", False) else None
            w_tgt, w_np, reset_np = _causal_role_weights(ids_1d, eos_id, role_tbl=role_tbl, cfg=cfg)
        return run_last_mlp_sph_cached(
            model, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np, head_fisher, cfg, bij_lut=bij_lut, e_sum=e_sum
        )

    trunk_p, head_p = get_adapt_param_groups(model, mode=mode, n_adapt=n_adapt)
    all_p = trunk_p + head_p
    head_names = {nm for nm, _ in head_p}

    # Snapshot original weights in FP32 so `finally:` ALWAYS restores exact stateless model
    base_state = {nm: p.detach().float().clone() for nm, p in all_p}
    orig_req = {nm: p.requires_grad for nm, p in all_p}
    for _, p in all_p:
        p.requires_grad_(True)
        p.grad = None

    logits_out = torch.empty((T, V), dtype=torch.float32, device=device)
    dt_h = torch.bfloat16 if device.type == "cuda" else torch.float32
    h_out = torch.empty((T, D), dtype=dt_h, device=device)

    try:
        if mode in ("last_mlp_head", "head_only"):
            # 100% fused Triton frozen trunk ONCE! Zero KV staleness!
            with torch.no_grad():
                if mode == "last_mlp_head":
                    feat = model.hidden(
                        ids_1d, cos, sin, dk, cu, max(1, T),
                        log_pos=lp, sink_local=sloc, return_last_xmid=True,
                    ).detach()
                else:
                    feat = model.hidden(
                        ids_1d, cos, sin, dk, cu, max(1, T),
                        log_pos=lp, sink_local=sloc, return_pre_final_norm=True,
                    ).detach()

            eos_mask = (ids_1d == eos_id)
            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                # Reset weights if a new document began inside the previous chunk boundary
                if s > 0 and bool(eos_mask[s - 1].item()):
                    with torch.no_grad():
                        for nm, p in all_p:
                            p.data.copy_(base_state[nm].to(p.dtype))
                f_c = feat[s:e]
                with torch.enable_grad():
                    if mode == "last_mlp_head":
                        h_c, lg_c = last_mlp_and_norm(model, f_c)
                    else:
                        h_c = M.rms_norm(f_c, model.norm, model.c["eps"])
                        lg_c = F.linear(h_c, model.lm_head.weight.to(h_c.dtype)).float()
                    logits_out[s:e].copy_(lg_c.detach())
                    h_out[s:e].copy_(h_c.detach().to(dt_h))

                    if e < T and (e - s) >= 2:
                        tgt = ids_1d[s + 1 : e]
                        valid = (tgt != eos_id) & (ids_1d[s : e - 1] != eos_id)
                        if bool(valid.any().item()):
                            loss = F.cross_entropy(lg_c[:-1][valid], tgt[valid])
                            loss.backward()
                            _apply_krause_update(
                                all_p, base_state, v_train,
                                lr_trunk=lr_trunk, lr_head=lr_head, decay=decay,
                                eps=eps, max_rel_trunk=max_rel_trunk, max_rel_head=max_rel_head,
                                head_names=head_names,
                            )
                        else:
                            for _, p in all_p:
                                p.grad = None
                if bool(eos_mask[s:e].any().item()) and e < T:
                    with torch.no_grad():
                        for nm, p in all_p:
                            p.data.copy_(base_state[nm].to(p.dtype))
        else:
            # KV-cached top-K non-stale trunk adaptation
            L = len(model.layers)
            n_frozen = max(0, L - min(n_adapt, L))
            with torch.no_grad():
                x_frozen, x0_all, skips_saved = model.hidden_prefix_layers(
                    ids_1d, cos, sin, dk, cu, max(1, T), n_frozen, log_pos=lp, sink_local=sloc
                )
            n_enc = L // 2
            kv_caches = [{"k": None, "v": None, "holo": None} for _ in range(n_frozen, L)]
            eos_mask = (ids_1d == eos_id)
            seg_all = torch.cumsum(~dk, dim=0)
            sink_glob_all = ~dk
            sink_loc_all = sloc

            for s in range(0, T, chunk):
                e = min(T, s + chunk)
                if s > 0 and bool(eos_mask[max(0, s - chunk) : s].any().item()):
                    with torch.no_grad():
                        for nm, p in all_p:
                            p.data.copy_(base_state[nm].to(p.dtype))

                x_c = x_frozen[s:e]
                x0_c = x0_all[s:e]
                cos_c, sin_c = cos[s:e], sin[s:e]
                dk_c, lp_c = dk[s:e], lp[s:e]
                sk_pool = [sk[s:e] for sk in skips_saved]

                with torch.enable_grad():
                    x_cur = x_c
                    for idx_rel, l_i in enumerate(range(n_frozen, L)):
                        blk = model.layers[l_i]
                        sk_in = sk_pool.pop() if (blk.use_skip and sk_pool) else None
                        cache = kv_caches[idx_rel]
                        sm_c = sink_glob_all[s:e] if blk.window < 0 else sink_loc_all[s:e]
                        u, v, q, k, new_holo = _pre_chunk_cached(
                            blk, x_cur, x0_c, sk_in, cos_c, sin_c, dk_c, lp_c, sm_c, cache["holo"]
                        )
                        k_det = k.detach()
                        v_det = v.detach()
                        if cache["k"] is None:
                            k_all = k_det
                            v_all = v_det
                            off_c = 0
                        else:
                            off_c = cache["k"].shape[0]
                            k_all = torch.cat([cache["k"], k_det], dim=0)
                            v_all = torch.cat([cache["v"], v_det], dim=0)
                        if mode == "topK_all":
                            k_attn = k if cache["k"] is None else torch.cat([cache["k"], k], dim=0)
                            v_attn = v if cache["v"] is None else torch.cat([cache["v"], v], dim=0)
                        else:
                            k_attn, v_attn = k_all, v_all

                        av = _kv_cached_attn(q, k_attn, v_attn, off_c, blk.window, seg_all=seg_all)
                        x_cur = _layer_post_and_mlp(blk, x_cur, u, av, v)
                        cache["k"] = k_all
                        cache["v"] = v_all
                        cache["holo"] = new_holo
                        if l_i < n_enc:
                            sk_pool.append(x_cur)

                    h_c = M.rms_norm(x_cur, model.norm, model.c["eps"])
                    lg_c = F.linear(h_c, model.lm_head.weight.to(h_c.dtype)).float()
                    logits_out[s:e].copy_(lg_c.detach())
                    h_out[s:e].copy_(h_c.detach().to(dt_h))

                    if e < T and (e - s) >= 2:
                        tgt = ids_1d[s + 1 : e]
                        valid = (tgt != eos_id) & (ids_1d[s : e - 1] != eos_id)
                        if bool(valid.any().item()):
                            loss = F.cross_entropy(lg_c[:-1][valid], tgt[valid])
                            loss.backward()
                            _apply_krause_update(
                                all_p, base_state, v_train,
                                lr_trunk=lr_trunk, lr_head=lr_head, decay=decay,
                                eps=eps, max_rel_trunk=max_rel_trunk, max_rel_head=max_rel_head,
                                head_names=head_names,
                            )
                        else:
                            for _, p in all_p:
                                p.grad = None
    finally:
        with torch.no_grad():
            for nm, p in all_p:
                p.data.copy_(base_state[nm].to(p.dtype))
                p.grad = None
                p.requires_grad_(orig_req[nm])
        model.mark_weights_dirty()

    return logits_out, h_out
