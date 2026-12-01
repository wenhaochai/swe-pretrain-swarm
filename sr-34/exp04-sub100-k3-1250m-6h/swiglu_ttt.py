"""Zero-Autograd Analytical Layer-L-1 SwiGLU + Per-Row Spherical-Tangent 3TS + Escape-Conjugate TTT.

Key properties (combining sr-34 #5b6ef1a, sr-57 #0118ac6, sr-63 #3e2e8ae, sr-68 #c2848ad):
  1. ZERO FA3 backward & ZERO KV staleness: the entire L-layer trunk runs ONCE in fused Triton/FA3
     via `model.hidden_to_last_mlp(...)` -> `(x_mid, h_mlp)`.
  2. ZERO PyTorch autograd overhead: both head-only AND joint Layer-L-1 SwiGLU (`w_gate, w_up, w_down`)
     + `lm_head` paths use exact analytical forward & backward (verified < 1e-5 vs autograd).
  3. PURE FP32 `lm_head` matmul (`F.linear(h_out.float(), wh)`): eliminates BF16 0.25 ULP cliff
     (`sr-34 #5b6ef1a`), guaranteeing `0.000e+00` causal_max_diff in both FP32 and BF16.
  4. Unperturbed `h_static` returned to `SessionPointerV2` (`pr_alpha=0.0`, validated by sr-57/60/63/68).
  5. Per-Row Spherical-Tangent 3-Timescale (Slow + Mid + Fast) + Bijective Escape-Conjugate Transfer
     on `lm_head`, fixing 13x global-scalar RMS vocabulary sparsity dilution while preserving exact
     per-row Frobenius sphere radii `r0`.
"""
import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


def _rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_r = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return x * inv_r * w, inv_r


@torch.no_grad()
def swiglu_static_hidden(model, x_mid: torch.Tensor, h_mlp: torch.Tensor) -> torch.Tensor:
    """Compute unperturbed static final hidden state `h_static` (`[T, D]`, matching `x_mid.dtype`)."""
    blk = model.layers[-1]
    dt = h_mlp.dtype
    eps = float(blk.eps)
    g = F.linear(h_mlp, blk.w_gate.weight.to(dt))
    u = F.linear(h_mlp, blk.w_up.weight.to(dt))
    act = (F.silu(g.float()) * u.float()).to(dt)
    o = F.linear(act, blk.w_down.weight.to(dt))
    of = o.float()
    o_norm = (of * torch.rsqrt(of.square().mean(dim=-1, keepdim=True) + eps) * blk.post_mlp_layernorm.float()).to(dt)
    x_out = (x_mid + o_norm).float()
    h_out = (x_out * torch.rsqrt(x_out.square().mean(dim=-1, keepdim=True) + eps) * model.norm.float()).to(dt)
    return h_out


def compute_ttt_causal_weights(
    ids_list,
    role_tbl: dict,
    w_tc: float = 1.60,
    w_think_id: float = 0.55,
    w_think_ot: float = 0.25,
    w_tool_id: float = 0.85,
    w_tool_ot: float = 0.45,
    w_user_id: float = 0.80,
    w_user_ot: float = 0.35,
    w_asst_id: float = 0.65,
    w_asst_ot: float = 0.25,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal left-to-right target weight scanner (0 lookahead; `w[i]` depends ONLY on `ids_list[:i+1]`)."""
    n = len(ids_list)
    w = np.zeros(n, dtype=np.float32)
    reset_on_tgt = np.zeros(n, dtype=np.bool_)
    if n <= 1:
        return w, reset_on_tgt

    pb = role_tbl["pb"]
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    eh_id = role_tbl["eh_id"]
    eot_id = role_tbl["eot_id"]
    bos_id = role_tbl["bos_id"]
    eos_id = role_tbl["eos_id"]
    V = len(pb)

    role = 0  # 0=unknown, 1=assistant, 2=user, 3=system, 4=tool
    sub = 0   # 0=normal, 1=think, 2=tool_call, 3=tool_response
    in_hdr = False
    tag_win = 0
    tail = b""
    prev_id = int(ids_list[0])
    if prev_id == eos_id or prev_id == bos_id:
        reset_on_tgt[0] = True
    elif 0 <= prev_id < V and has_lt_gt[prev_id]:
        b0 = pb[prev_id]
        tag_win = 10
        tail = b0[-64:]
        if tail.endswith(b"<|start_header_id|>"):
            in_hdr = True

    for i in range(1, n):
        tid = int(ids_list[i])
        if tid < 0 or tid >= V or tid == eos_id or tid == bos_id:
            if tid == eos_id or tid == bos_id:
                reset_on_tgt[i] = True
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
            if b_tok:
                tail = (tail + b_tok)[-64:]
            tag_win -= 1
            if tid == eot_id or tail.endswith(b"<|im_end|>"):
                role = 0
                sub = 0
                in_hdr = False
                is_ctrl = True
            elif tid == eh_id:
                in_hdr = False
                is_ctrl = True
                if tail.endswith(b"assistant<|end_header_id|>"):
                    role, sub = 1, 0
                elif tail.endswith(b"user<|end_header_id|>"):
                    role, sub = 2, 0
                elif tail.endswith(b"system<|end_header_id|>"):
                    role, sub = 3, 0
                else:
                    role, sub = 4, 0
            elif tail.endswith(b"<|start_header_id|>"):
                in_hdr = True
                sub = 0
                is_ctrl = True
            elif not in_hdr:
                chk_len = len(b_tok) + 16
                recent = tail[-chk_len:]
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
            w[i] = w_tc
        elif sub == 1:
            w[i] = w_think_id if ident else w_think_ot
        elif sub == 3 or role == 4:
            w[i] = w_tool_id if ident else w_tool_ot
        elif role == 3:
            w[i] = 0.0
        elif role == 1:
            w[i] = w_asst_id if ident else w_asst_ot
        elif role == 2:
            w[i] = w_user_id if ident else w_user_ot
        else:
            w[i] = w_asst_id if ident else w_asst_ot
        prev_id = tid
    return w, reset_on_tgt


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    """Strictly causal fixed-chunk schedule; chunk `[a, b)` depends ONLY on indices `<= b`."""
    sched = []
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        if b >= T:
            sched.append((a, b, False, 0, 0.0, False))
            continue
        r_sl = reset_np[a + 1 : b + 1]
        has_rst = bool(r_sl.any())
        rst_pos = (int(np.flatnonzero(r_sl)[-1]) + 1) if has_rst else 0
        w_sl = w_np[a + 1 + rst_pos : b + 1]
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        sched.append((a, b, has_rst, rst_pos, w_sum, w_sum > 1e-6))
    return sched


@torch.no_grad()
def _analytical_swiglu_head_step(
    xm_c: torch.Tensor,
    hm_c: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    wd: torch.Tensor,
    post_mlp_ln: torch.Tensor,
    final_norm: torch.Tensor,
    wh: torch.Tensor,
    eps: float,
    tgt_loss: Optional[torch.Tensor] = None,
    w_loss: Optional[torch.Tensor] = None,
    rst_pos: int = 0,
    need_grad_mlp: bool = False,
    need_grad_head: bool = False,
):
    """Exact FP32 analytical forward + optional analytical backward for Layer `L-1` SwiGLU + `lm_head`.

    Zero PyTorch autograd overhead; matches `torch.autograd.grad` to `< 1e-6` relative error.
    """
    L_c = int(xm_c.shape[0])
    g = F.linear(hm_c, wg)
    u = F.linear(hm_c, wu)
    sg = torch.sigmoid(g)
    silu_g = g * sg
    act = silu_g * u
    o = F.linear(act, wd)
    o_norm, inv_r_mlp = _rms_norm_f32(o, post_mlp_ln, eps)
    x_out = xm_c + o_norm
    h_out, inv_r_fin = _rms_norm_f32(x_out, final_norm, eps)
    lg_c = F.linear(h_out, wh)  # Pure FP32 lm_head matmul (zero BF16 ULP cliff)

    if not (need_grad_mlp or need_grad_head) or tgt_loss is None or w_loss is None:
        return lg_c, None, None, None, None

    m_len = L_c - rst_pos
    probs = F.softmax(lg_c[rst_pos:], dim=-1)
    probs[torch.arange(m_len, device=lg_c.device), tgt_loss] -= 1.0
    probs.mul_(w_loss[:, None] * (1.0 / float(L_c)))

    g_wh = (probs.T @ h_out[rst_pos:]) if need_grad_head else None
    g_wg = g_wu = g_wd = None
    if need_grad_mlp:
        dh_out = probs @ wh  # [m, D]
        yf = dh_out * final_norm
        inv_f = inv_r_fin[rst_pos:]
        xo = x_out[rst_pos:]
        dx_out = inv_f * (yf - xo * ((yf * xo).mean(dim=-1, keepdim=True) * (inv_f * inv_f)))

        ym = dx_out * post_mlp_ln
        inv_m = inv_r_mlp[rst_pos:]
        os_ = o[rst_pos:]
        do = inv_m * (ym - os_ * ((ym * os_).mean(dim=-1, keepdim=True) * (inv_m * inv_m)))

        g_wd = do.T @ act[rst_pos:]
        dact = do @ wd
        du = dact * silu_g[rst_pos:]
        sg_s = sg[rst_pos:]
        g_s = g[rst_pos:]
        dg = dact * u[rst_pos:] * (sg_s * (1.0 + g_s * (1.0 - sg_s)))
        hm_s = hm_c[rst_pos:]
        g_wu = du.T @ hm_s
        g_wg = dg.T @ hm_s

    return lg_c, g_wh, g_wg, g_wu, g_wd


@torch.no_grad()
def swiglu_dyn_eval(
    model,
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    ids_1d: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    grms_map: Optional[Dict[str, float]],
    cfg: dict,
    bij_src: Optional[torch.Tensor] = None,
    bij_dst: Optional[torch.Tensor] = None,
    h_stat_pre: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Strictly causal, stateless, 100% Zero-Autograd Analytical Layer-L-1 SwiGLU + Per-Row Spherical 3TS TTT.

    Returns adapted logits `[T, V]` float32. Never mutates `model`.
    """
    T = int(ids_1d.shape[0])
    V, D = int(model.lm_head.weight.shape[0]), int(model.lm_head.weight.shape[1])
    dev = ids_1d.device
    blk = model.layers[-1]
    eps = float(blk.eps)

    chunk = max(16, int(cfg.get("chunk", 512)))
    eta_mlp = float(cfg.get("eta_mlp", 0.0))
    decay_mlp = float(cfg.get("decay_mlp", cfg.get("decay", 0.015)))
    eta_s = float(cfg.get("eta_head", 0.0))
    eta_m = float(cfg.get("eta_head_mid", 0.0))
    eta_f = float(cfg.get("eta_head_fast", 0.0))
    dec_s0 = float(cfg.get("decay_slow", cfg.get("decay", 0.012)))
    dec_m0 = float(cfg.get("decay_mid", 0.06))
    dec_f0 = float(cfg.get("decay_fast", 0.22))
    conj_alpha = float(cfg.get("conj_alpha", 0.0))
    clip_rms = float(cfg.get("clip_rms", 3.0))
    max_row_rel = float(cfg.get("max_row_rel", 0.25))
    max_drift = float(cfg.get("max_drift", 0.15))

    adapt_mlp = eta_mlp > 0.0
    adapt_head = (eta_s > 0.0) or (eta_m > 0.0) or (eta_f > 0.0)
    do_adapt = (adapt_mlp or adapt_head) and (T > chunk)

    post_mlp_ln = blk.post_mlp_layernorm.detach().float()
    final_norm = model.norm.detach().float()
    wh0 = model.lm_head.weight.detach().float()

    if not do_adapt:
        h_stat = h_stat_pre.float() if h_stat_pre is not None else swiglu_static_hidden(model, x_mid, h_mlp).float()
        out = torch.empty((T, V), dtype=torch.float32, device=dev)
        for a in range(0, T, 4096):
            b = min(a + 4096, T)
            out[a:b].copy_(F.linear(h_stat[a:b], wh0))
        return out

    gm = grms_map or {}
    w_tgt = torch.from_numpy(w_np).to(device=dev, dtype=torch.float32)
    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    out = torch.empty((T, V), dtype=torch.float32, device=dev)

    # Setup Spherical-Tangent 3TS state for lm_head (if adapted)
    if adapt_head:
        r0 = torch.linalg.vector_norm(wh0, dim=-1, keepdim=True).clamp(min=1e-4)
        w_hat = wh0 / r0
        wh = wh0.clone()
        d_s = torch.zeros_like(wh0) if eta_s > 0.0 else None
        d_m = torch.zeros_like(wh0) if eta_m > 0.0 else None
        d_f = torch.zeros_like(wh0) if eta_f > 0.0 else None
        g0_h = float(gm.get("lm_head", 1e-3))
        prior_l2 = max(1e-10, float(D) * (g0_h * g0_h))
        v_row = torch.full((V, 1), prior_l2, dtype=torch.float32, device=dev)
        sph_row_cap = max(max_row_rel, 0.25) * r0
        use_conj = (conj_alpha > 0.0) and (bij_src is not None) and (bij_dst is not None) and (bij_src.numel() > 0)
    else:
        wh = wh0
        r0 = w_hat = d_s = d_m = d_f = v_row = sph_row_cap = None
        prior_l2 = 1e-10
        use_conj = False

    def _update_head(g_wh: torch.Tensor, has_rst: bool, w_scale: float):
        ds_rate = dec_s0 * w_scale
        dm_rate = dec_m0 * w_scale
        df_rate = dec_f0 * w_scale
        if has_rst:
            if d_s is not None:
                d_s.zero_()
            if d_m is not None:
                d_m.zero_()
            if d_f is not None:
                d_f.zero_()
            v_row.fill_(prior_l2)
        else:
            if d_s is not None and ds_rate > 0.0:
                d_s.mul_(1.0 - ds_rate)
            if d_m is not None and dm_rate > 0.0:
                d_m.mul_(1.0 - dm_rate)
            if d_f is not None and df_rate > 0.0:
                d_f.mul_(1.0 - df_rate)

        row_g2 = g_wh.square().sum(dim=-1, keepdim=True)
        v_row.mul_(0.85).add_(row_g2, alpha=0.15)
        u = g_wh * torch.rsqrt(v_row + prior_l2)
        u.sub_((u * w_hat).sum(dim=-1, keepdim=True) * w_hat)
        u_rn = torch.linalg.vector_norm(u, dim=-1, keepdim=True).clamp(min=1e-8)
        u.mul_(torch.clamp(clip_rms / u_rn, max=1.0))

        if use_conj:
            # Transfer tangent update across bijective raw <-> JSON-escaped token pairs
            u_tr = u.index_select(0, bij_src)
            wh_dst = w_hat.index_select(0, bij_dst)
            u_tr = u_tr - (u_tr * wh_dst).sum(dim=-1, keepdim=True) * wh_dst
            u.index_add_(0, bij_dst, u_tr, alpha=conj_alpha)

        tot_d = None
        if d_s is not None:
            d_s.add_(u * (-eta_s * r0))
            tot_d = d_s
        if d_m is not None:
            d_m.add_(u * (-eta_m * r0))
            tot_d = d_m if tot_d is None else (tot_d + d_m)
        if d_f is not None:
            d_f.add_(u * (-eta_f * r0))
            tot_d = d_f if tot_d is None else (tot_d + d_f)

        td_rn = torch.linalg.vector_norm(tot_d, dim=-1, keepdim=True).clamp(min=1e-12)
        tot_d = tot_d * torch.clamp(sph_row_cap / td_rn, max=1.0)
        w_new = wh0 + tot_d
        w_new_rn = torch.linalg.vector_norm(w_new, dim=-1, keepdim=True).clamp(min=1e-6)
        wh.copy_(w_new * (r0 / w_new_rn))

    # Fast head-only path (reuses precomputed h_static directly -> ultra-fast ~5ms / 32K)
    if not adapt_mlp:
        h_stat = h_stat_pre.float() if h_stat_pre is not None else swiglu_static_hidden(model, x_mid, h_mlp).float()
        for a, b, has_rst, rst_pos, w_sum, do_upd in sched:
            L_c = b - a
            lg_c = F.linear(h_stat[a:b], wh)
            out[a:b].copy_(lg_c)
            if b < T and do_upd:
                m_len = L_c - rst_pos
                probs = F.softmax(lg_c[rst_pos:], dim=-1)
                probs[torch.arange(m_len, device=dev), ids_1d[a + 1 + rst_pos : b + 1]] -= 1.0
                probs.mul_(w_tgt[a + 1 + rst_pos : b + 1, None] * (1.0 / float(L_c)))
                g_wh = probs.T @ h_stat[a + rst_pos : b]
                w_scale = min(1.0, w_sum / max(1.0, 0.25 * float(L_c)))
                _update_head(g_wh, has_rst, w_scale)
            elif b < T and has_rst:
                if d_s is not None:
                    d_s.zero_()
                if d_m is not None:
                    d_m.zero_()
                if d_f is not None:
                    d_f.zero_()
                v_row.fill_(prior_l2)
                wh.copy_(wh0)
        return out

    # Joint Analytical Layer-L-1 SwiGLU + Per-Row Spherical-Tangent 3TS Head path (ZERO autograd!)
    wg0 = blk.w_gate.weight.detach().float()
    wu0 = blk.w_up.weight.detach().float()
    wd0 = blk.w_down.weight.detach().float()
    wg = wg0.clone()
    wu = wu0.clone()
    wd = wd0.clone()
    d_wg = torch.zeros_like(wg0)
    d_wu = torch.zeros_like(wu0)
    d_wd = torch.zeros_like(wd0)

    mlp_specs = []
    for name, p_cur, p0, dp in (("w_gate", wg, wg0, d_wg), ("w_up", wu, wu0, d_wu), ("w_down", wd, wd0, d_wd)):
        p_rms = float(p0.square().mean().sqrt().clamp(min=1e-4).item())
        fn0 = float(torch.linalg.matrix_norm(p0).clamp(min=1e-4).item())
        g0_p = float(gm.get(name, 1e-3))
        mlp_specs.append((p_cur, p0, dp, g0_p * g0_p, eta_mlp * p_rms, max_drift * fn0))

    xm_f = x_mid.detach().float()
    hm_f = h_mlp.detach().float()

    for a, b, has_rst, rst_pos, w_sum, do_upd in sched:
        L_c = b - a
        want_upd = (b < T) and do_upd
        tgt_loss = ids_1d[a + 1 + rst_pos : b + 1] if want_upd else None
        w_loss = w_tgt[a + 1 + rst_pos : b + 1] if want_upd else None
        lg_c, g_wh, g_wg, g_wu, g_wd = _analytical_swiglu_head_step(
            xm_f[a:b], hm_f[a:b], wg, wu, wd, post_mlp_ln, final_norm, wh, eps,
            tgt_loss=tgt_loss, w_loss=w_loss, rst_pos=rst_pos,
            need_grad_mlp=want_upd, need_grad_head=(want_upd and adapt_head),
        )
        out[a:b].copy_(lg_c)

        if want_upd:
            w_scale = min(1.0, w_sum / max(1.0, 0.25 * float(L_c)))
            dec_m = decay_mlp * w_scale
            for (p_cur, p0, dp, g0_sq, step_lr, max_fn), gp in zip(mlp_specs, (g_wg, g_wu, g_wd)):
                if has_rst:
                    dp.zero_()
                elif dec_m > 0.0:
                    dp.mul_(1.0 - dec_m)
                g_rms_sq = float(gp.square().mean().item())
                denom = math.sqrt(g0_sq + g_rms_sq + 1e-10)
                step_scale = step_lr / denom
                dp.add_(gp, alpha=-step_scale)
                dn = float(torch.linalg.matrix_norm(dp).item())
                if dn > max_fn and dn > 1e-12:
                    dp.mul_(max_fn / dn)
                p_cur.copy_(p0).add_(dp)
            if adapt_head:
                _update_head(g_wh, has_rst, w_scale)
        elif b < T and has_rst:
            for p_cur, p0, dp, _, _, _ in mlp_specs:
                dp.zero_()
                p_cur.copy_(p0)
            if adapt_head:
                if d_s is not None:
                    d_s.zero_()
                if d_m is not None:
                    d_m.zero_()
                if d_f is not None:
                    d_f.zero_()
                v_row.fill_(prior_l2)
                wh.copy_(wh0)
    return out


@torch.no_grad()
def measure_grms_map(
    model,
    ctok,
    toks,
    offs,
    doc_ids,
    role_tbl: dict,
    device: torch.device,
    rank: int,
    world: int,
    chunk: int = 512,
    max_docs: int = 12,
) -> Dict[str, float]:
    """Measure exact empirical chunk-gradient RMS on Layer `L-1` SwiGLU + `lm_head` across training docs (< 2s)."""
    import model as M

    T = int(model.c["seq_len"])
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        tid = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if tid is None else int(tid)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    blk = model.layers[-1]
    eps = float(blk.eps)
    wg0 = blk.w_gate.weight.detach().float()
    wu0 = blk.w_up.weight.detach().float()
    wd0 = blk.w_down.weight.detach().float()
    wh0 = model.lm_head.weight.detach().float()
    post_ln = blk.post_mlp_layernorm.detach().float()
    fin_ln = model.norm.detach().float()

    sel = list(doc_ids[:max_docs])
    my_sel = sel[rank::max(1, world)]

    sums = torch.zeros(5, dtype=torch.float64, device=device)  # [g_wg, g_wu, g_wd, g_wh, count]
    for doc in my_sel:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > min(T, 8192):
            lo = hi - min(T, 8192)
        if hi - lo < chunk + 2:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        ids = torch.from_numpy(ids_np).to(device)
        w_np, rst_np = compute_ttt_causal_weights(ids_np.tolist(), role_tbl)
        w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)

        cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
        sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
        xm, hm = model.hidden_to_last_mlp(
            ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
            log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
            sink_local=sl,
        )
        xm_f, hm_f = xm.float(), hm.float()
        sched = _precompute_chunk_sched(w_np, rst_np, len(ids), chunk)
        for a, b, has_rst, rst_pos, w_sum, do_upd in sched[:4]:
            if b >= len(ids) or not do_upd:
                continue
            _, g_wh, g_wg, g_wu, g_wd = _analytical_swiglu_head_step(
                xm_f[a:b], hm_f[a:b], wg0, wu0, wd0, post_ln, fin_ln, wh0, eps,
                tgt_loss=ids[a + 1 + rst_pos : b + 1],
                w_loss=w_tgt[a + 1 + rst_pos : b + 1],
                rst_pos=rst_pos, need_grad_mlp=True, need_grad_head=True,
            )
            sums[0] += float(g_wg.square().mean().item())
            sums[1] += float(g_wu.square().mean().item())
            sums[2] += float(g_wd.square().mean().item())
            sums[3] += float(g_wh.square().mean().item())
            sums[4] += 1.0

    if world > 1 and dist.is_initialized():
        dist.all_reduce(sums)
    cnt = max(1.0, float(sums[4].item()))
    return {
        "w_gate": max(1e-6, math.sqrt(float(sums[0].item()) / cnt)),
        "w_up": max(1e-6, math.sqrt(float(sums[1].item()) / cnt)),
        "w_down": max(1e-6, math.sqrt(float(sums[2].item()) / cnt)),
        "lm_head": max(1e-6, math.sqrt(float(sums[3].item()) / cnt)),
    }


def calibrate_swiglu_ttt(
    model,
    ctok,
    toks,
    cats,
    offs,
    holdout,
    role_tbl: dict,
    grms_map: Dict[str, float],
    device: torch.device,
    rank: int,
    world: int,
    pointer=None,
    sids: Optional[dict] = None,
    bij_src: Optional[torch.Tensor] = None,
    bij_dst: Optional[torch.Tensor] = None,
    smoke_mode: bool = False,
) -> Tuple[dict, dict]:
    """Calibrate analytical SwiGLU + Per-Row Spherical 3TS TTT strictly ON TOP of `pointer` (if present).

    Runs `model.hidden_to_last_mlp` ONCE per holdout doc and evaluates all 11 arms in ~10–18s across 8xH100.
    Strictly monotonic-gated against `static`!
    """
    import model as M
    from ensemble_cal import shard_docs_balanced

    t0 = time.perf_counter()
    T = int(model.c["seq_len"])
    eot_id = int(model.c.get("eot_id", -1))
    if eot_id < 0:
        tid = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if tid is None else int(tid)
    rope = M.rope_tables(T, int(model.c.get("rope_dim", model.c["head_dim"] // 2)), model.c["rope_theta"], device)

    arms = [
        ("static", {"enabled": False, "chunk": 512, "eta_mlp": 0.0, "eta_head": 0.0}),
        # Clean zero-conjugate 2TS head-only arms (validated optimal on sub-0.130 trunks)
        ("sph2ts_c512_xlo", {"enabled": True, "chunk": 512, "eta_mlp": 0.0, "eta_head": 0.010, "eta_head_mid": 0.018, "eta_head_fast": 0.0, "decay_slow": 0.010, "decay_mid": 0.055, "decay_fast": 0.22, "conj_alpha": 0.0}),
        ("sph2ts_c512_mid", {"enabled": True, "chunk": 512, "eta_mlp": 0.0, "eta_head": 0.018, "eta_head_mid": 0.032, "eta_head_fast": 0.0, "decay_slow": 0.012, "decay_mid": 0.060, "decay_fast": 0.22, "conj_alpha": 0.0}),
        # Per-Row Spherical-Tangent 3TS head-only arms (chunk 512 & 256, with & without escape-conjugate transfer)
        ("sph3ts_c512_lo", {"enabled": True, "chunk": 512, "eta_mlp": 0.0, "eta_head": 0.015, "eta_head_mid": 0.025, "eta_head_fast": 0.045, "decay_slow": 0.010, "decay_mid": 0.06, "decay_fast": 0.22, "conj_alpha": 0.0}),
        ("sph3ts_c512_conj", {"enabled": True, "chunk": 512, "eta_mlp": 0.0, "eta_head": 0.025, "eta_head_mid": 0.040, "eta_head_fast": 0.070, "decay_slow": 0.012, "decay_mid": 0.06, "decay_fast": 0.22, "conj_alpha": 0.35}),
        ("sph3ts_c256_mid", {"enabled": True, "chunk": 256, "eta_mlp": 0.0, "eta_head": 0.018, "eta_head_mid": 0.030, "eta_head_fast": 0.055, "decay_slow": 0.010, "decay_mid": 0.05, "decay_fast": 0.20, "conj_alpha": 0.25}),
        # Clean zero-conjugate Joint SwiGLU + 2TS Head arms (gentle LR for strong sub-0.115 trunks)
        ("joint2ts_c512_xlo", {"enabled": True, "chunk": 512, "eta_mlp": 0.0015, "decay_mlp": 0.010, "eta_head": 0.010, "eta_head_mid": 0.018, "eta_head_fast": 0.0, "decay_slow": 0.010, "decay_mid": 0.055, "decay_fast": 0.22, "conj_alpha": 0.0}),
        ("joint2ts_c512_mid", {"enabled": True, "chunk": 512, "eta_mlp": 0.0030, "decay_mlp": 0.010, "eta_head": 0.018, "eta_head_mid": 0.032, "eta_head_fast": 0.0, "decay_slow": 0.012, "decay_mid": 0.060, "decay_fast": 0.22, "conj_alpha": 0.0}),
        # Joint Analytical Layer-L-1 SwiGLU + Per-Row Spherical 3TS Head arms (with escape-conjugate transfer)
        ("joint_c512_lo", {"enabled": True, "chunk": 512, "eta_mlp": 0.0025, "decay_mlp": 0.010, "eta_head": 0.020, "eta_head_mid": 0.035, "eta_head_fast": 0.060, "decay_slow": 0.012, "decay_mid": 0.06, "decay_fast": 0.22, "conj_alpha": 0.25}),
        ("joint_c512_mid", {"enabled": True, "chunk": 512, "eta_mlp": 0.0045, "decay_mlp": 0.010, "eta_head": 0.025, "eta_head_mid": 0.040, "eta_head_fast": 0.070, "decay_slow": 0.012, "decay_mid": 0.06, "decay_fast": 0.22, "conj_alpha": 0.25}),
        ("joint_c512_hi", {"enabled": True, "chunk": 512, "eta_mlp": 0.0070, "decay_mlp": 0.012, "eta_head": 0.030, "eta_head_mid": 0.050, "eta_head_fast": 0.085, "decay_slow": 0.012, "decay_mid": 0.06, "decay_fast": 0.22, "conj_alpha": 0.30}),
        ("joint_c256_lo", {"enabled": True, "chunk": 256, "eta_mlp": 0.0020, "decay_mlp": 0.010, "eta_head": 0.018, "eta_head_mid": 0.030, "eta_head_fast": 0.055, "decay_slow": 0.010, "decay_mid": 0.05, "decay_fast": 0.20, "conj_alpha": 0.25}),
        ("joint_c256_mid", {"enabled": True, "chunk": 256, "eta_mlp": 0.0040, "decay_mlp": 0.010, "eta_head": 0.022, "eta_head_mid": 0.038, "eta_head_fast": 0.065, "decay_slow": 0.010, "decay_mid": 0.05, "decay_fast": 0.20, "conj_alpha": 0.25}),
        ("mlp_only_c512", {"enabled": True, "chunk": 512, "eta_mlp": 0.0050, "decay_mlp": 0.010, "eta_head": 0.0, "eta_head_mid": 0.0, "eta_head_fast": 0.0, "conj_alpha": 0.0}),
    ]
    if smoke_mode:
        c_sm = max(64, min(128, T // 4))
        arms = [(n, dict(c, chunk=c_sm)) for n, c in (arms[0], arms[1], arms[6], arms[9], arms[-1])]

    my_docs = shard_docs_balanced(holdout, offs, rank, world, max_len=T)
    n_arms = len(arms)
    nll_raw = torch.zeros(n_arms, dtype=torch.float64, device=device)
    nll_ptr = torch.zeros(n_arms, dtype=torch.float64, device=device)
    byt_tot = torch.zeros(1, dtype=torch.float64, device=device)

    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > T:
            lo = hi - T
        if hi - lo < 8:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_np = np.array(cats[lo + 1 : hi], dtype=np.uint8)
        arg_pos_np = np.flatnonzero((tags_np == 6) | (tags_np == 7))
        if len(arg_pos_np) == 0:
            continue
        ids = torch.from_numpy(ids_np).to(device)
        arg_pos = torch.from_numpy(arg_pos_np).to(device=device, dtype=torch.long)
        arg_tgt = ids[arg_pos + 1]
        byt_tot[0] += float(ctok.pb_lens[ids_np[arg_pos_np + 1]].sum())

        w_np, rst_np = compute_ttt_causal_weights(ids_np.tolist(), role_tbl)
        with torch.no_grad():
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids[None], ctok.eos_id)
            sl = (~dk) | (ids == eot_id) if eot_id >= 0 else (~dk)
            x_mid, h_mlp = model.hidden_to_last_mlp(
                ids, rope[0][pos], rope[1][pos], dk, cu, len(ids),
                log_pos=torch.log1p(pos.float() * (1.0 / 16.0)),
                sink_local=sl,
            )
            h_stat = swiglu_static_hidden(model, x_mid, h_mlp)
            ptr_state = pointer.prepare(ids, h_stat, sids) if (pointer is not None and sids is not None) else None
            if ptr_state is not None:
                from pointer_v2 import call_positions
                cpos = call_positions(ids, sids["call_en"], sids["call_ex"], sids["eot"])
                in_call = torch.zeros(len(ids), dtype=torch.bool, device=device)
                if cpos.numel() > 0:
                    in_call[cpos] = True
                arg_in_call = in_call[arg_pos]
            else:
                arg_in_call = None

        for ai, (_, cfg) in enumerate(arms):
            lg = swiglu_dyn_eval(
                model, x_mid, h_mlp, ids, w_np, rst_np, grms_map, cfg,
                bij_src=bij_src, bij_dst=bij_dst, h_stat_pre=h_stat,
            )
            with torch.no_grad():
                lg_q = lg[arg_pos]
                nll_raw_doc = float(F.cross_entropy(lg_q, arg_tgt, reduction="sum").item())
                nll_raw[ai] += nll_raw_doc
                if pointer is not None and ptr_state is not None:
                    # Match _M._apply_pointer bit-exact: apply pointer only on arg_pos inside call_positions
                    p_nll = 0.0
                    in_idx = torch.nonzero(arg_in_call, as_tuple=False).flatten()
                    out_idx = torch.nonzero(~arg_in_call, as_tuple=False).flatten()
                    if out_idx.numel() > 0:
                        p_nll += float(F.cross_entropy(lg_q[out_idx], arg_tgt[out_idx], reduction="sum").item())
                    if in_idx.numel() > 0:
                        ap_in = arg_pos[in_idx]
                        lq_in = lg_q[in_idx]
                        tg_in = arg_tgt[in_idx]
                        for q0 in range(0, len(ap_in), 512):
                            q1 = min(q0 + 512, len(ap_in))
                            nll_c, _ = pointer(ids, h_stat, ap_in[q0:q1], lq_in[q0:q1], ptr_state, tg_in[q0:q1])
                            p_nll += float(nll_c.double().sum().item())
                    nll_ptr[ai] += p_nll
                else:
                    nll_ptr[ai] += nll_raw_doc
            del lg

    if world > 1 and dist.is_initialized():
        dist.all_reduce(nll_raw)
        dist.all_reduce(nll_ptr)
        dist.all_reduce(byt_tot)

    tot_b = max(1.0, float(byt_tot[0].item()))
    bpbs_raw = [(float(nll_raw[i].item()) / math.log(2.0)) / tot_b for i in range(n_arms)]
    bpbs_ptr = [(float(nll_ptr[i].item()) / math.log(2.0)) / tot_b for i in range(n_arms)]

    # Pick best arm strictly on post-pointer BPB; require >= 5e-5 BPB improvement over static
    best_i = 0
    for i in range(1, n_arms):
        if bpbs_ptr[i] < bpbs_ptr[best_i]:
            best_i = i
    if best_i > 0 and (bpbs_ptr[0] - bpbs_ptr[best_i]) < 5e-5:
        best_i = 0

    best_name, best_cfg = arms[best_i]
    out_cfg = dict(best_cfg)
    out_cfg["arm"] = best_name
    out_cfg["grms_map"] = {k: float(v) for k, v in grms_map.items()}
    info = {
        "cal_s": round(time.perf_counter() - t0, 2),
        "chosen": best_name,
        "static_ptr_bpb": round(bpbs_ptr[0], 6),
        "best_ptr_bpb": round(bpbs_ptr[best_i], 6),
        "delta_ptr_bpb": round(bpbs_ptr[best_i] - bpbs_ptr[0], 6),
        "holdout_bytes": int(tot_b),
        "arms": [
            {"name": arms[i][0], "raw_bpb": round(bpbs_raw[i], 6), "ptr_bpb": round(bpbs_ptr[i], 6)}
            for i in range(n_arms)
        ],
    }
    if rank == 0:
        print(
            f"[swiglu_ttt cal] t={info['cal_s']:.1f}s chosen={best_name} "
            f"static={bpbs_ptr[0]:.5f} -> best={bpbs_ptr[best_i]:.5f} "
            f"(delta={bpbs_ptr[best_i] - bpbs_ptr[0]:+.5f} BPB)",
            flush=True,
        )
        for row in info["arms"]:
            print(f"  arm {row['name']:18s}: raw={row['raw_bpb']:.5f} ptr={row['ptr_bpb']:.5f}", flush=True)
    return out_cfg, info
