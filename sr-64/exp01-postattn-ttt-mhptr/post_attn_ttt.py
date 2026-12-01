"""Zero-Staleness Post-Attention SwiGLU + Multi-Rate Spherical Head Causal Dynamic Evaluation (`PostAttnSwiGLUTTT`).

Adapts ONLY the strictly post-final-attention tokenwise synthesis stack on the Hybrid Copy-GAU+SwiGLU backbone:
  - `layers[-1].{w_gate, w_up, w_down}` (nonlinear SwiGLU FFN, 6.29M params at D=1024, dff=2048)
  - `lm_head` (33.55M params at D=1024, V=32768)

Key properties:
  1. Zero KV-cache staleness by construction: layers[0..L-1] attention runs once -> cached (x_mid, h_mlp).
  2. Zero autograd overhead: analytical FP32/BF16 forward + backward in `@torch.no_grad()`.
  3. Scale-invariant, explosion-proof Krause RMSProp + spring decay + Frobenius trust-region norm caps on SwiGLU,
     paired with proven Multi-Rate Spherical Tangent-Space Krause-RMS on `lm_head`.
  4. Strictly causal (`causal_max_diff == 0.0`): chunk [a, b) emits logits[a:b] and h_post[a:b] strictly before
     reading targets ids[a+1:b+1] (max token index b). Completely stateless across calls.
"""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F


def compute_causal_ttt_roles_and_weights(
    ids_seq,
    role_tbl: dict,
    w_tool_resp: float = 0.70,
    w_user: float = 0.45,
    w_think: float = 0.25,
    w_reply: float = 0.85,
    w_tool_call: float = 1.00,
    w_sys: float = 0.00,
):
    """Strictly causal O(T) left-to-right finite-state scanner producing:
      - `w_np` (`float32[T]`): per-target TTT adaptation weight
      - `reset_np` (`bool[T]`): True at `<eos>` boundaries (resets adapted weights to W0)
      - `src_role_np` (`int64[T]`): 5-class source turn role for Multi-Role SessionPointer
            0 = system / header / other
            1 = user
            2 = think
            3 = assistant reply / tool_call
            4 = tool_response
    Every output at index `t` depends ONLY on `ids_seq[:t+1]`.
    """
    n = len(ids_seq)
    w = np.empty(n, dtype=np.float32)
    rst = np.zeros(n, dtype=bool)
    src_role = np.zeros(n, dtype=np.int64)

    sh_id = int(role_tbl["sh_id"])
    eh_id = int(role_tbl["eh_id"])
    eot_id = int(role_tbl["eot_id"])
    bos_id = int(role_tbl["bos_id"])
    eos_id = int(role_tbl["eos_id"])
    th_open = int(role_tbl["th_open"])
    th_close = int(role_tbl["th_close"])
    tc_open = int(role_tbl["tc_open"])
    tc_close = int(role_tbl["tc_close"])
    tr_open = int(role_tbl.get("tr_open", -1))
    tr_close = int(role_tbl.get("tr_close", -1))
    is_ident = role_tbl["is_ident"]
    has_lt_gt = role_tbl["has_lt_gt"]
    pb = role_tbl["pb"]
    v_sz = len(pb)

    # role: 0=other/unknown, 1=system, 2=user, 3=assistant, 4=tool
    role = 0
    in_hdr = False
    in_think = False
    in_tc = False
    in_tr = False
    hdr_buf = bytearray()
    tail = b""

    for t in range(n):
        tid = int(ids_seq[t])
        if tid == eos_id:
            rst[t] = True
            role = 0
            in_hdr = False
            in_think = False
            in_tc = False
            in_tr = False
            hdr_buf.clear()
            tail = b""
            w[t] = 0.0
            src_role[t] = 0
            continue

        if tid == bos_id:
            w[t] = 0.0
            src_role[t] = 0
            continue

        if tid == sh_id:
            in_hdr = True
            in_think = False
            in_tc = False
            in_tr = False
            hdr_buf.clear()
            tail = b""
            w[t] = 0.0
            src_role[t] = 0
            continue

        if tid == eh_id and in_hdr:
            in_hdr = False
            s = bytes(hdr_buf).strip()
            if s == b"system":
                role = 1
            elif s == b"user":
                role = 2
            elif s == b"assistant":
                role = 3
            elif s == b"tool":
                role = 4
            else:
                role = 0
            hdr_buf.clear()
            tail = b""
            w[t] = 0.0
            src_role[t] = 0
            continue

        if in_hdr:
            if 0 <= tid < v_sz and len(hdr_buf) < 32:
                hdr_buf.extend(pb[tid])
            w[t] = 0.0
            src_role[t] = 0
            continue

        if tid == eot_id:
            in_think = False
            in_tc = False
            in_tr = False
            tail = b""
            w[t] = w_reply if role == 3 else 0.0
            src_role[t] = 3 if role == 3 else (4 if role == 4 else (1 if role == 2 else 0))
            role = 0
            continue

        if tid == th_open:
            in_think = True
            tail = b""
            w[t] = w_think
            src_role[t] = 2
            continue
        if tid == th_close:
            in_think = False
            tail = b""
            w[t] = w_think
            src_role[t] = 2
            continue
        if tid == tc_open:
            in_tc = True
            in_think = False
            tail = b""
            w[t] = w_tool_call
            src_role[t] = 3
            continue
        if tid == tc_close:
            in_tc = False
            tail = b""
            w[t] = w_tool_call
            src_role[t] = 3
            continue
        if tr_open >= 0 and tid == tr_open:
            in_tr = True
            tail = b""
            w[t] = w_tool_resp
            src_role[t] = 4
            continue
        if tr_close >= 0 and tid == tr_close:
            in_tr = False
            tail = b""
            w[t] = w_tool_resp
            src_role[t] = 4
            continue

        if 0 <= tid < v_sz and has_lt_gt[tid]:
            tb = pb[tid]
            if tb:
                tail = (tail + tb)[-20:]
                if b"<think>" in tail:
                    in_think = True
                elif b"</think>" in tail:
                    in_think = False
                if b"<tool_call>" in tail:
                    in_tc = True
                    in_think = False
                elif b"</tool_call>" in tail:
                    in_tc = False
                if b"<tool_response>" in tail:
                    in_tr = True
                elif b"</tool_response>" in tail:
                    in_tr = False

        if role == 1:
            w[t] = w_sys
            src_role[t] = 0
        elif role == 2:
            w[t] = w_user
            src_role[t] = 1
        elif role == 4 or in_tr:
            w[t] = w_tool_resp
            src_role[t] = 4
        elif role == 3:
            if in_tc:
                w[t] = w_tool_call
                src_role[t] = 3
            elif in_think:
                w[t] = w_think if (0 <= tid < v_sz and is_ident[tid]) else (0.5 * w_think)
                src_role[t] = 2
            else:
                w[t] = w_reply
                src_role[t] = 3
        else:
            w[t] = w_tool_resp * 0.5
            src_role[t] = 0

    return w, rst, src_role


def _precompute_chunk_sched(w_np: np.ndarray, reset_np: np.ndarray, T: int, chunk: int):
    """Pure-CPU O(T/chunk) precomputation of per-chunk `<eos>` reset offsets and activity gates.
    Chunk `[a, b)` (`b < T`) inspects ONLY `w_np[a+1 : b+1]` and `reset_np[a+1 : b+1]` (`max_idx == b`).
    """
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
        m = b - a
        w_sum = float(w_sl.sum()) if len(w_sl) > 0 else 0.0
        eff_gate = w_sum / float(max(1, m))
        do_upd = w_sum > 1e-6
        sched.append((a, b, has_rst, rst_pos, eff_gate, do_upd))
    return sched


def _rms_norm_fwd(x: torch.Tensor, gamma: torch.Tensor, eps: float):
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    x_hat = xf * rstd
    y = x_hat * gamma.float()
    return y, x_hat, rstd


def _rms_norm_bwd_x(dy: torch.Tensor, x_hat: torch.Tensor, rstd: torch.Tensor, gamma: torch.Tensor):
    dy_g = dy.float() * gamma.float()
    dot = (dy_g * x_hat).mean(dim=-1, keepdim=True)
    return rstd * (dy_g - x_hat * dot)


def static_post_attn_forward(
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    W_gate0: torch.Tensor,
    W_up0: torch.Tensor,
    W_down0: torch.Tensor,
    gamma_post: torch.Tensor,
    gamma_final: torch.Tensor,
    Wh0: torch.Tensor,
    eps: float,
    chunk: int = 2048,
):
    """Exact static forward through layers[-1].SwiGLU + post_mlp_ln + final_norm + lm_head."""
    T, D = x_mid.shape
    V = Wh0.shape[0]
    dev = x_mid.device
    dt = x_mid.dtype
    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)
    out_h = torch.empty((T, D), dtype=dt, device=dev)
    if T == 0:
        return out_logits, out_h
    Wg_dt = W_gate0.to(dt)
    Wu_dt = W_up0.to(dt)
    Wd_dt = W_down0.to(dt)
    Wh_dt = Wh0.to(dt)
    gp_f = gamma_post.float()
    gf_f = gamma_final.float()
    for a in range(0, T, chunk):
        b = min(a + chunk, T)
        hc = h_mlp[a:b]
        xc = x_mid[a:b]
        g = torch.mm(hc, Wg_dt.t()).float()
        u = torch.mm(hc, Wu_dt.t()).float()
        act = (F.silu(g) * u).to(dt)
        o_mlp = torch.mm(act, Wd_dt.t()).float()
        rstd_o = torch.rsqrt(o_mlp.square().mean(dim=-1, keepdim=True) + eps)
        x_out = xc.float() + (o_mlp * rstd_o) * gp_f
        rstd_f = torch.rsqrt(x_out.square().mean(dim=-1, keepdim=True) + eps)
        h_fin = ((x_out * rstd_f) * gf_f).to(dt)
        out_h[a:b] = h_fin
        out_logits[a:b] = torch.mm(h_fin, Wh_dt.t()).float()
    return out_logits, out_h


@torch.no_grad()
def measure_post_attn_grad_scales(
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    W_gate0: torch.Tensor,
    W_up0: torch.Tensor,
    W_down0: torch.Tensor,
    gamma_post: torch.Tensor,
    gamma_final: torch.Tensor,
    Wh0: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    eps: float,
    chunk: int = 128,
):
    """Measures natural per-matrix gradient RMS `(s_gate, s_up, s_down)` on a calibration window
    so `PostAttnSwiGLUTTT` is 100% scale-invariant across widths, depths, and training horizons.
    """
    T = x_mid.shape[0]
    dt = x_mid.dtype
    dev = x_mid.device
    if T <= chunk:
        return (1e-3, 1e-3, 1e-3), 0
    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    Wg_dt = W_gate0.to(dt)
    Wu_dt = W_up0.to(dt)
    Wd_dt = W_down0.to(dt)
    Wh_dt = Wh0.to(dt)
    gp_f = gamma_post.float()
    gf_f = gamma_final.float()
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    s_g = 0.0
    s_u = 0.0
    s_d = 0.0
    cnt = 0
    for a, b, has_rst, rst_pos, _, do_upd in sched:
        if b >= T or not do_upd:
            continue
        m = b - a
        hc = h_mlp[a:b]
        xc = x_mid[a:b]
        g = torch.mm(hc, Wg_dt.t()).float()
        u = torch.mm(hc, Wu_dt.t()).float()
        sig_g = torch.sigmoid(g)
        silu_g = g * sig_g
        act = (silu_g * u).to(dt)
        o_mlp = torch.mm(act, Wd_dt.t()).float()
        o_norm, o_hat, rstd_o = _rms_norm_fwd(o_mlp, gp_f, eps)
        x_out = xc.float() + o_norm
        h_fin_f, x_hat, rstd_f = _rms_norm_fwd(x_out, gf_f, eps)
        h_fin = h_fin_f.to(dt)
        logits_c = torch.mm(h_fin, Wh_dt.t()).float()

        tgt_c = ids_1d[a + 1 : b + 1]
        wc = w_tgt[a + 1 : b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0
        dl = torch.softmax(logits_c, dim=-1)
        dl.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
        dl.mul_((wc * (1.0 / float(max(1, m))))[:, None])

        dh_fin = torch.mm(dl.to(dt), Wh_dt).float()
        dx_out = _rms_norm_bwd_x(dh_fin, x_hat, rstd_f, gf_f)
        do_mlp = _rms_norm_bwd_x(dx_out, o_hat, rstd_o, gp_f)
        g_Wd = torch.mm(do_mlp.to(dt).t(), act).float()
        d_act = torch.mm(do_mlp.to(dt), Wd_dt).float()
        d_u = d_act * silu_g
        d_g = d_act * u * (sig_g * (1.0 + g * (1.0 - sig_g)))
        g_Wu = torch.mm(d_u.to(dt).t(), hc).float()
        g_Wg = torch.mm(d_g.to(dt).t(), hc).float()

        s_g += float(g_Wg.square().mean().item())
        s_u += float(g_Wu.square().mean().item())
        s_d += float(g_Wd.square().mean().item())
        cnt += 1
    if cnt == 0:
        return (1e-3, 1e-3, 1e-3), 0
    return (math.sqrt(max(s_g / cnt, 1e-12)), math.sqrt(max(s_u / cnt, 1e-12)), math.sqrt(max(s_d / cnt, 1e-12))), cnt


@torch.no_grad()
def post_attn_swiglu_head_ttt(
    x_mid: torch.Tensor,
    h_mlp: torch.Tensor,
    W_gate0: torch.Tensor,
    W_up0: torch.Tensor,
    W_down0: torch.Tensor,
    gamma_post: torch.Tensor,
    gamma_final: torch.Tensor,
    Wh0: torch.Tensor,
    ids_1d: torch.Tensor,
    w_tgt: torch.Tensor,
    w_np: np.ndarray,
    reset_np: np.ndarray,
    head_fisher: torch.Tensor,
    ttt_cfg: dict,
    eps: float = 1e-5,
    bij_lut: torch.Tensor = None,
):
    """Zero-staleness, zero-autograd causal dynamic evaluation over `layers[-1].SwiGLU` + `lm_head`.

    Returns `(out_logits [T, V] float32, out_h [T, D] x_mid.dtype)`.
    `causal_max_diff == 0.0` bit-exact; model parameters are never mutated.
    """
    T, D = x_mid.shape
    V = Wh0.shape[0]
    dev = x_mid.device
    dt = x_mid.dtype
    if T == 0:
        return torch.empty((0, V), dtype=torch.float32, device=dev), torch.empty((0, D), dtype=dt, device=dev)

    enabled = bool(ttt_cfg.get("enabled", False))
    chunk = max(64, int(ttt_cfg.get("chunk", 128)))
    eta_mlp = float(ttt_cfg.get("eta_mlp", 0.0))
    eta_f = float(ttt_cfg.get("eta_fast", 0.0))
    eta_s = float(ttt_cfg.get("eta_slow", 0.0))
    eta_u = float(ttt_cfg.get("eta_ultra", 0.0))

    active_mlp = enabled and (eta_mlp > 0.0) and (T > chunk)
    active_head = enabled and ((eta_u + eta_f + eta_s) > 0.0) and (T > chunk)

    if not active_mlp and not active_head:
        return static_post_attn_forward(
            x_mid, h_mlp, W_gate0, W_up0, W_down0, gamma_post, gamma_final, Wh0, eps
        )

    out_logits = torch.empty((T, V), dtype=torch.float32, device=dev)
    out_h = torch.empty((T, D), dtype=dt, device=dev)

    sched = _precompute_chunk_sched(w_np, reset_np, T, chunk)
    neg_ones = torch.full((chunk, 1), -1.0, dtype=torch.float32, device=dev)

    gp_f = gamma_post.float()
    gf_f = gamma_final.float()

    # Fast path when only lm_head is adapting: compute static h_final once, then adapt Wh
    if not active_mlp:
        _, h_static = static_post_attn_forward(
            x_mid, h_mlp, W_gate0, W_up0, W_down0, gamma_post, gamma_final, Wh0, eps
        )
        out_h.copy_(h_static)
    else:
        Wg0_f = W_gate0.detach().float()
        Wu0_f = W_up0.detach().float()
        Wd0_f = W_down0.detach().float()
        Wg_cur = Wg0_f.clone()
        Wu_cur = Wu0_f.clone()
        Wd_cur = Wd0_f.clone()
        dWg = torch.zeros_like(Wg0_f)
        dWu = torch.zeros_like(Wu0_f)
        dWd = torch.zeros_like(Wd0_f)

        n0_g = float(torch.linalg.matrix_norm(Wg0_f).clamp(min=1e-8).item())
        n0_u = float(torch.linalg.matrix_norm(Wu0_f).clamp(min=1e-8).item())
        n0_d = float(torch.linalg.matrix_norm(Wd0_f).clamp(min=1e-8).item())
        rms0_g = n0_g / math.sqrt(float(Wg0_f.numel()))
        rms0_u = n0_u / math.sqrt(float(Wu0_f.numel()))
        rms0_d = n0_d / math.sqrt(float(Wd0_f.numel()))

        g_scales = ttt_cfg.get("mlp_g_scale", [1e-3, 1e-3, 1e-3])
        vf_g = max(float(g_scales[0]) ** 2, 1e-12)
        vf_u = max(float(g_scales[1]) ** 2, 1e-12)
        vf_d = max(float(g_scales[2]) ** 2, 1e-12)

        acc_g = torch.zeros((Wg0_f.shape[0], 1), dtype=torch.float32, device=dev)
        acc_u = torch.zeros((Wu0_f.shape[0], 1), dtype=torch.float32, device=dev)
        acc_d = torch.zeros((Wd0_f.shape[0], 1), dtype=torch.float32, device=dev)

        lam_mlp = float(ttt_cfg.get("lam_mlp", 0.04))
        step_clip_rel = float(ttt_cfg.get("mlp_step_clip_rel", 0.008))
        max_rel_mlp = float(ttt_cfg.get("mlp_max_rel", 0.06))
        acc_decay = float(ttt_cfg.get("mlp_acc_decay", 0.99))

    # Head state (multi-rate spherical tangent-space Krause-RMS)
    Wh0_f = Wh0.detach().float()
    Wh_cur = Wh0_f.clone()
    if active_head:
        dec_u = float(ttt_cfg.get("dec_ultra", 0.28))
        dec_f = float(ttt_cfg.get("dec_fast", 0.065))
        dec_s = float(ttt_cfg.get("dec_slow", 0.005))
        max_rel_tan = float(ttt_cfg.get("max_rel_tan", 0.28))
        step_clip_h = float(ttt_cfg.get("step_clip_rel", 0.35))
        gamma_conj = float(ttt_cfg.get("gamma_conj", 0.0))
        gamma_neg = float(ttt_cfg.get("gamma_neg", 1.0))
        r0_pow = float(ttt_cfg.get("r0_pow", 1.0))
        sat_scale = 0.5 * float(D)
        inv_D = 1.0 / float(D)
        use_conj = (gamma_conj > 0.0) and (bij_lut is not None)

        r0_head = torch.linalg.vector_norm(Wh0_f, dim=-1, keepdim=True).clamp(min=1e-10)
        r0_step = r0_head if abs(r0_pow - 1.0) < 1e-6 else r0_head.pow(r0_pow)
        w0_unit = Wh0_f / r0_head

        delta_u = torch.zeros_like(Wh0_f) if eta_u > 0.0 else None
        delta_f = torch.zeros_like(Wh0_f) if eta_f > 0.0 else None
        delta_s = torch.zeros_like(Wh0_f) if eta_s > 0.0 else None
        acc_h2 = torch.zeros(V, dtype=torch.float32, device=dev)
        phi_prior = head_fisher if head_fisher is not None else torch.ones(V, dtype=torch.float32, device=dev)
    else:
        Wh_dt_static = Wh0_f.to(dt)

    def _update_mlp_mat(W0_f, W_cur, dW, g_mat, acc, v_floor, n0, rms0, eff_gate):
        row_g2 = g_mat.square().mean(dim=-1, keepdim=True)
        acc.mul_(acc_decay).add_(row_g2)
        u_mat = g_mat * torch.rsqrt(v_floor + acc)
        step = u_mat.mul_(eta_mlp * rms0)
        st_norm = torch.linalg.matrix_norm(step).clamp(min=1e-12)
        step.mul_(torch.clamp((step_clip_rel * n0) / st_norm, max=1.0))
        dW.mul_(max(0.0, 1.0 - lam_mlp * eff_gate)).sub_(step)
        d_norm = torch.linalg.matrix_norm(dW).clamp(min=1e-12)
        dW.mul_(torch.clamp((max_rel_mlp * n0) / d_norm, max=1.0))
        W_cur.copy_(W0_f).add_(dW)

    for a, b, has_rst, rst_pos, eff_gate, do_upd in sched:
        m = b - a
        Wh_dt = Wh_cur.to(dt) if active_head else Wh_dt_static

        if active_mlp:
            hc = h_mlp[a:b]
            xc = x_mid[a:b]
            Wg_dt = Wg_cur.to(dt)
            Wu_dt = Wu_cur.to(dt)
            Wd_dt = Wd_cur.to(dt)

            g = torch.mm(hc, Wg_dt.t()).float()
            u = torch.mm(hc, Wu_dt.t()).float()
            sig_g = torch.sigmoid(g)
            silu_g = g * sig_g
            act = (silu_g * u).to(dt)
            o_mlp = torch.mm(act, Wd_dt.t()).float()
            o_norm, o_hat, rstd_o = _rms_norm_fwd(o_mlp, gp_f, eps)
            x_out = xc.float() + o_norm
            h_fin_f, x_hat, rstd_f = _rms_norm_fwd(x_out, gf_f, eps)
            h_fin = h_fin_f.to(dt)
            out_h[a:b] = h_fin
            logits_c = torch.mm(h_fin, Wh_dt.t()).float()
            out_logits[a:b] = logits_c
        else:
            h_fin = out_h[a:b]
            logits_c = torch.mm(h_fin, Wh_dt.t()).float()
            out_logits[a:b] = logits_c

        if b >= T:
            break

        if has_rst:
            if active_mlp:
                dWg.zero_()
                dWu.zero_()
                dWd.zero_()
                acc_g.zero_()
                acc_u.zero_()
                acc_d.zero_()
                Wg_cur.copy_(Wg0_f)
                Wu_cur.copy_(Wu0_f)
                Wd_cur.copy_(Wd0_f)
            if active_head:
                if delta_u is not None:
                    delta_u.zero_()
                if delta_f is not None:
                    delta_f.zero_()
                if delta_s is not None:
                    delta_s.zero_()
                acc_h2.zero_()
                Wh_cur.copy_(Wh0_f)
            if not do_upd:
                continue

        if not do_upd:
            continue

        tgt_c = ids_1d[a + 1 : b + 1]
        wc = w_tgt[a + 1 : b + 1]
        if rst_pos > 0:
            wc = wc.clone()
            wc[:rst_pos] = 0.0

        inv_m = 1.0 / float(max(1, m))
        probs_c = torch.softmax(logits_c, dim=-1)

        # Exact CE gradient for SwiGLU (pure un-tilted cross-entropy)
        if active_mlp:
            dl_mlp = probs_c.clone() if (active_head and (abs(gamma_neg - 1.0) > 1e-6 or use_conj)) else probs_c
            dl_mlp.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
            dl_mlp.mul_((wc * inv_m)[:, None])

            dh_fin = torch.mm(dl_mlp.to(dt), Wh_dt).float()
            dx_out = _rms_norm_bwd_x(dh_fin, x_hat, rstd_f, gf_f)
            do_mlp = _rms_norm_bwd_x(dx_out, o_hat, rstd_o, gp_f)
            g_Wd = torch.mm(do_mlp.to(dt).t(), act).float()
            d_act = torch.mm(do_mlp.to(dt), Wd_dt).float()
            d_u = d_act * silu_g
            d_g = d_act * u * (sig_g * (1.0 + g * (1.0 - sig_g)))
            g_Wu = torch.mm(d_u.to(dt).t(), hc).float()
            g_Wg = torch.mm(d_g.to(dt).t(), hc).float()

        # Head gradient (optionally conjugate-coupled / cache-tilted)
        if active_head:
            if active_mlp and not (abs(gamma_neg - 1.0) > 1e-6 or use_conj):
                dl_h = dl_mlp
            else:
                dl_h = probs_c
                if abs(gamma_neg - 1.0) > 1e-6:
                    dl_h.mul_(gamma_neg)
                if use_conj:
                    ct_c = bij_lut.index_select(0, tgt_c)
                    has_c = ct_c >= 0
                    tgt_sub = torch.where(has_c, -(1.0 - gamma_conj), -1.0).unsqueeze(1)
                    conj_sub = torch.where(has_c, -gamma_conj, 0.0).unsqueeze(1)
                    dl_h.scatter_add_(1, tgt_c[:, None], tgt_sub)
                    dl_h.scatter_add_(1, ct_c.clamp(min=0)[:, None], conj_sub)
                else:
                    dl_h.scatter_add_(1, tgt_c[:, None], neg_ones[:m])
                dl_h.mul_((wc * inv_m)[:, None])

            g_raw = torch.mm(dl_h.to(dt).t(), h_fin).float()
            h_rms = h_fin.float().square().mean().sqrt().clamp(min=1e-6)
            g_h = g_raw / h_rms

            acc_h2.add_(g_h.square().sum(dim=-1), alpha=inv_D)
            row_pre = phi_prior * torch.rsqrt(1.0 + sat_scale * acc_h2)
            u_h = (g_h * row_pre[:, None]) * r0_step

            u_perp = u_h - (u_h * w0_unit).sum(dim=-1, keepdim=True) * w0_unit
            u_norm = torch.linalg.vector_norm(u_perp, dim=-1, keepdim=True)
            u_perp.mul_(torch.clamp((step_clip_h * r0_head) / u_norm.clamp(min=1e-12), max=1.0))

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
            W_new = Wh0_f + delta_tot
            Wh_cur = W_new * (r0_head / torch.linalg.vector_norm(W_new, dim=-1, keepdim=True).clamp(min=1e-10))

        # Apply SwiGLU updates AFTER computing head gradient using current chunk's weights
        if active_mlp:
            _update_mlp_mat(Wg0_f, Wg_cur, dWg, g_Wg, acc_g, vf_g, n0_g, rms0_g, eff_gate)
            _update_mlp_mat(Wu0_f, Wu_cur, dWu, g_Wu, acc_u, vf_u, n0_u, rms0_u, eff_gate)
            _update_mlp_mat(Wd0_f, Wd_cur, dWd, g_Wd, acc_d, vf_d, n0_d, rms0_d, eff_gate)

    return out_logits, out_h
